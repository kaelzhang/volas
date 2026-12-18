//! Tight structural working-set lower bounds for pre-allocation refusal.

use std::sync::OnceLock;

use volas_core::{Buffer, Column, DType, MemoryBudget, Reduction, Validity};

use super::super::order;
use super::super::sliding_reduction::SlidingReduction;
use super::{
    converted_pair, dense_reduction_operands, distinct_buckets, forward_padding, span_rows,
    WindowMetric, WindowRequest,
};

pub(super) struct OwnerOverhead {
    pub(super) buffer: u128,
    pub(super) validity: u128,
    pub(super) spill: u128,
}

pub(super) fn owner_overhead() -> &'static OwnerOverhead {
    static OVERHEAD: OnceLock<OwnerOverhead> = OnceLock::new();
    OVERHEAD.get_or_init(|| {
        let budget = MemoryBudget::host_default();
        let ws = budget.workspace("overhead");
        let buffer = ws
            .vec::<f64>(1)
            .and_then(|v| Buffer::from_admitted(v, &ws))
            .map_or(0, |_| budget.committed().saturating_sub(size_of::<f64>() as u128));

        let budget = MemoryBudget::host_default();
        let ws = budget.workspace("overhead");
        let validity = ws
            .vec::<u64>(1)
            .and_then(|mut v| {
                v.try_push(1, &ws)?;
                Validity::from_admitted_words(v, 2, &ws)
            })
            .map_or(0, |_| budget.committed().saturating_sub(size_of::<u64>() as u128));

        let budget = MemoryBudget::host_default();
        let ws = budget.workspace("overhead");
        let spill = ws.admit_wide_spill().map_or(0, |_| budget.committed());

        OwnerOverhead { buffer, validity, spill }
    })
}

pub(super) fn bitmap_bytes(len: usize) -> u128 {
    (len.div_ceil(64) as u128).saturating_mul(size_of::<u64>() as u128)
}

fn dense_without_scan(column: &Column) -> bool {
    column.dtype().is_float()
        && !column.validity().has_nulls()
        && column
            .known_input_fact()
            .is_none_or(|fact| fact <= volas_core::missing::InputFact::Finite)
}

fn converted_pair_types(metric: WindowMetric, source: &Column, other: Option<&Column>) -> bool {
    let widen = |column: &Column| matches!(column.dtype(), DType::I32 | DType::F32 | DType::F64);
    metric.paired() && widen(source) && other.is_some_and(widen)
}

fn guaranteed_dense(column: &Column) -> bool {
    !column.validity().has_nulls()
        && (!column.dtype().is_float()
            || column
                .known_input_fact()
                .is_some_and(|fact| fact <= volas_core::missing::InputFact::Finite))
}

pub(super) fn has_trailing_null(n: usize, window: usize, forward: usize, min_periods: usize) -> bool {
    if n == 0 || forward == 0 || min_periods == 0 {
        return false;
    }
    let max_covered = window.min(n);
    let last_left = (n as u128 + forward as u128).saturating_sub(window as u128);
    let last_covered = (n as u128).saturating_sub(last_left) as usize;
    min_periods <= max_covered && last_covered < min_periods
}

pub(super) fn gather_output_bytes(
    source: &Column,
    has_interior_null: bool,
    overhead: &OwnerOverhead,
) -> u128 {
    let n = source.len();
    if n == 0 {
        return 0;
    }
    let values = match source.dtype() {
        DType::F64 | DType::I64 | DType::Datetime => {
            (n as u128).saturating_mul(size_of::<i64>() as u128)
        }
        DType::F32 | DType::I32 => (n as u128).saturating_mul(size_of::<i32>() as u128),
        DType::Bool => n as u128,
        DType::Utf8 => (n.saturating_add(1) as u128).saturating_mul(size_of::<i64>() as u128),
    };
    let validity = if has_interior_null {
        bitmap_bytes(n).saturating_add(overhead.validity)
    } else {
        0
    };
    values.saturating_add(validity).saturating_add(overhead.buffer)
}

pub(super) fn nunique_table_bytes(n: usize, window: usize) -> u128 {
    (distinct_buckets(n, window) as u128).saturating_mul(size_of::<(u64, usize)>() as u128)
}

pub(super) fn nunique_structural_bytes(
    n: usize,
    window: usize,
    has_interior_null: bool,
    overhead: &OwnerOverhead,
) -> u128 {
    if n == 0 {
        return 0;
    }
    let values = (n as u128).saturating_mul(size_of::<i64>() as u128);
    let table = nunique_table_bytes(n, window);
    let validity = if has_interior_null {
        bitmap_bytes(n).saturating_add(overhead.validity)
    } else {
        0
    };
    values
        .saturating_add(table)
        .max(values.saturating_add(validity).saturating_add(overhead.buffer))
}

impl WindowRequest {
    pub(super) fn retained_output_bytes(self, source: &Column) -> u128 {
        let len = source.len();
        if len == 0 {
            return 0;
        }
        let n = len as u128;
        let overhead = owner_overhead();
        match self {
            Self::Trailing {
                span,
                min_periods,
                center,
                metric: WindowMetric::First | WindowMetric::Last,
                options,
            } => {
                let window = span_rows(span);
                let forward = forward_padding(len, window, center);
                let trailing = has_trailing_null(
                    len,
                    window,
                    forward,
                    min_periods.0.max(options.min_count).max(1),
                );
                gather_output_bytes(source, trailing && guaranteed_dense(source), overhead)
            }
            Self::Trailing {
                span,
                min_periods,
                center,
                metric: WindowMetric::Count,
                options,
            } => {
                let window = span_rows(span);
                let forward = forward_padding(len, window, center);
                let trailing = has_trailing_null(
                    len,
                    window,
                    forward,
                    min_periods.0.max(options.min_count),
                );
                let guaranteed = trailing && (options.min_count == 0 || source.null_count() == 0);
                integer_output_structural_bytes(len, guaranteed)
            }
            Self::Trailing {
                span,
                min_periods,
                center,
                metric: WindowMetric::Nunique,
                options,
            } => {
                let window = span_rows(span);
                let forward = forward_padding(len, window, center);
                let trailing = has_trailing_null(
                    len,
                    window,
                    forward,
                    min_periods.0.max(options.min_count),
                );
                integer_output_structural_bytes(len, trailing && guaranteed_dense(source))
            }
            _ => n
                .saturating_mul(size_of::<f64>() as u128)
                .saturating_add(overhead.buffer),
        }
    }

    /// Metadata-only `(floor, quote)` preflight bounds that never read borrowed column values.
    /// When `floor > budget.remaining()`, refusing with `quote` avoids any value scan or allocation.
    pub(super) fn preflight_bounds(self, source: &Column, other: Option<&Column>) -> (u128, u128) {
        let n = source.len();
        if n == 0 {
            return (0, 0);
        }
        let overhead = owner_overhead();
        match self {
            Self::Ewm { metric, .. } => {
                let is_dense_f64 = |col: &Column| col.dtype() == DType::F64 && dense_without_scan(col);
                if is_dense_f64(source) && (!metric.paired() || other.is_some_and(is_dense_f64)) {
                    let bytes = (n as u128)
                        .saturating_mul(size_of::<f64>() as u128)
                        .saturating_add(overhead.buffer);
                    return (bytes, bytes);
                }
                let right = other.filter(|r| metric.paired() && !std::ptr::eq(source, *r));
                let x_bytes = if source.null_count() == 0 && source.as_f64().is_some() {
                    0
                } else {
                    (n as u128).saturating_mul(size_of::<f64>() as u128)
                };
                let y_bytes = right.map_or(0, |col| {
                    if col.null_count() == 0 && col.as_f64().is_some() {
                        0
                    } else {
                        (n as u128).saturating_mul(size_of::<f64>() as u128)
                    }
                });
                let values = (n as u128).saturating_mul(size_of::<f64>() as u128);
                let bytes = x_bytes
                    .saturating_add(y_bytes)
                    .saturating_add(values)
                    .max(values.saturating_add(overhead.buffer));
                (bytes, bytes)
            }
            Self::Trailing { span, min_periods, center, metric, options } => {
                let window = span_rows(span);
                let forward = forward_padding(n, window, center);
                let padded = n + forward;
                match metric {
                    WindowMetric::First | WindowMetric::Last => {
                        let effective_min = min_periods.0.max(options.min_count).max(1);
                        let trailing = has_trailing_null(n, window, forward, effective_min);
                        let quote = gather_output_bytes(source, trailing, overhead);
                        let floor = if trailing && !guaranteed_dense(source) {
                            gather_output_bytes(source, false, overhead)
                        } else {
                            quote
                        };
                        return (floor, quote);
                    }
                    WindowMetric::Count => {
                        let effective_min = min_periods.0.max(options.min_count);
                        let trailing = has_trailing_null(n, window, forward, effective_min);
                        let quote = integer_output_structural_bytes(n, trailing);
                        let floor = if trailing && options.min_count > 0 && source.null_count() > 0 {
                            integer_output_structural_bytes(n, false)
                        } else {
                            quote
                        };
                        return (floor, quote);
                    }
                    WindowMetric::Nunique => {
                        let effective_min = min_periods.0.max(options.min_count);
                        let trailing = has_trailing_null(n, window, forward, effective_min);
                        let quote = nunique_structural_bytes(n, window, trailing, overhead);
                        let floor = if trailing && !guaranteed_dense(source) {
                            nunique_structural_bytes(n, window, false, overhead)
                        } else {
                            quote
                        };
                        return (floor, quote);
                    }
                    _ => {}
                }
                if self.can_borrow_statistic(source) && dense_without_scan(source) {
                    let bytes = borrowed_statistic_structural_bytes(n);
                    return (bytes, bytes);
                }
                if let Some(reduction) = metric.reduction() {
                    let f32_sum = source.dtype() == DType::F32 && matches!(metric, WindowMetric::Sum);
                    let right = if metric.paired() { other } else { Some(source) };
                    let dense_pair = !f32_sum
                        && dense_without_scan(source)
                        && right.is_some_and(|r| std::ptr::eq(source, r) || dense_without_scan(r));
                    if dense_pair {
                        let quote = dense_structural_bytes(metric, source, right.unwrap(), forward, window);
                        let floor = if !metric.paired() && source.known_input_fact().is_none() {
                            quote.min(sliding_structural_bytes(reduction, source, other, window.min(n), n))
                        } else {
                            quote
                        };
                        return (floor, quote);
                    }
                    if !converted_pair_types(metric, source, other) {
                        let bytes = sliding_structural_bytes(reduction, source, other, window.min(n), n);
                        return (bytes, bytes);
                    }
                }
                let right = other.filter(|r| metric.paired() && !std::ptr::eq(source, *r));
                let x_bytes = if source.null_count() == 0 && forward == 0 && source.as_f64().is_some() {
                    0
                } else {
                    (padded as u128).saturating_mul(size_of::<f64>() as u128)
                };
                let y_bytes = right.map_or(0, |col| {
                    if col.null_count() == 0 && forward == 0 && col.as_f64().is_some() {
                        0
                    } else {
                        (padded as u128).saturating_mul(size_of::<f64>() as u128)
                    }
                });
                let out_bytes = (padded as u128).saturating_mul(size_of::<f64>() as u128);
                let work = x_bytes
                    .saturating_add(y_bytes)
                    .saturating_add(out_bytes)
                    .saturating_add(metric_workspace_bytes(metric, padded, window, false));
                let publish = (n as u128)
                    .saturating_mul(size_of::<f64>() as u128)
                    .saturating_add(overhead.buffer);
                let bytes = work.max(publish);
                (bytes, bytes)
            }
        }
    }

    pub(super) fn column_structural_bytes(self, source: &Column, other: Option<&Column>) -> u128 {
        let n = source.len();
        if n == 0 {
            return 0;
        }
        let overhead = owner_overhead();
        match self {
            Self::Ewm { metric, .. } => {
                let y = other.filter(|_| metric.paired()).and_then(crate::missing::dense_f64);
                if crate::missing::dense_f64(source).is_some() && (!metric.paired() || y.is_some()) {
                    return (n as u128)
                        .saturating_mul(size_of::<f64>() as u128)
                        .saturating_add(overhead.buffer);
                }
                let right = other.filter(|r| metric.paired() && !std::ptr::eq(source, *r));
                let x_bytes = if source.null_count() == 0 && source.as_f64().is_some() {
                    0
                } else {
                    (n as u128).saturating_mul(size_of::<f64>() as u128)
                };
                let y_bytes = right.map_or(0, |col| {
                    if col.null_count() == 0 && col.as_f64().is_some() {
                        0
                    } else {
                        (n as u128).saturating_mul(size_of::<f64>() as u128)
                    }
                });
                let values = (n as u128).saturating_mul(size_of::<f64>() as u128);
                x_bytes
                    .saturating_add(y_bytes)
                    .saturating_add(values)
                    .max(values.saturating_add(overhead.buffer))
            }
            Self::Trailing { span, min_periods, center, metric, options } => {
                let window = span_rows(span);
                let forward = forward_padding(n, window, center);
                let padded = n + forward;
                match metric {
                    WindowMetric::First | WindowMetric::Last => {
                        let trailing = has_trailing_null(
                            n,
                            window,
                            forward,
                            min_periods.0.max(options.min_count).max(1),
                        );
                        return gather_output_bytes(source, trailing, overhead);
                    }
                    WindowMetric::Nunique => {
                        let trailing = has_trailing_null(
                            n,
                            window,
                            forward,
                            min_periods.0.max(options.min_count),
                        );
                        return nunique_structural_bytes(n, window, trailing, overhead);
                    }
                    WindowMetric::Count => {
                        let trailing = has_trailing_null(
                            n,
                            window,
                            forward,
                            min_periods.0.max(options.min_count),
                        );
                        return integer_output_structural_bytes(n, trailing);
                    }
                    _ => {}
                }
                if let Some(reduction) = metric.reduction().filter(|_| !converted_pair(metric, source, other)) {
                    if let Some((src, rhs)) = dense_reduction_operands(metric, source, other) {
                        return dense_structural_bytes(metric, src, rhs, forward, window);
                    }
                    let active = window.min(n);
                    return sliding_structural_bytes(reduction, source, other, active, n);
                }
                let right = other.filter(|r| metric.paired() && !std::ptr::eq(source, *r));
                let x_bytes = if source.null_count() == 0 && forward == 0 && source.as_f64().is_some() {
                    0
                } else {
                    (padded as u128).saturating_mul(size_of::<f64>() as u128)
                };
                let y_bytes = right.map_or(0, |col| {
                    if col.null_count() == 0 && forward == 0 && col.as_f64().is_some() {
                        0
                    } else {
                        (padded as u128).saturating_mul(size_of::<f64>() as u128)
                    }
                });
                let out_bytes = (padded as u128).saturating_mul(size_of::<f64>() as u128);
                let work = x_bytes
                    .saturating_add(y_bytes)
                    .saturating_add(out_bytes)
                    .saturating_add(metric_workspace_bytes(metric, padded, window, false));
                let publish = (n as u128)
                    .saturating_mul(size_of::<f64>() as u128)
                    .saturating_add(overhead.buffer);
                work.max(publish)
            }
        }
    }
}

pub(super) fn dense_structural_bytes(
    metric: WindowMetric,
    source: &Column,
    right: &Column,
    forward: usize,
    window: usize,
) -> u128 {
    let n = source.len();
    let padded = n + forward;
    let overhead = owner_overhead();
    let x_bytes = if forward == 0 && source.as_f64().is_some() {
        0
    } else {
        (padded as u128).saturating_mul(size_of::<f64>() as u128)
    };
    let y_bytes = if std::ptr::eq(source, right) || (forward == 0 && right.as_f64().is_some()) {
        0
    } else {
        (padded as u128).saturating_mul(size_of::<f64>() as u128)
    };
    let out_bytes = (padded as u128).saturating_mul(size_of::<f64>() as u128);
    let work = x_bytes
        .saturating_add(y_bytes)
        .saturating_add(out_bytes)
        .saturating_add(metric_workspace_bytes(metric, padded, window, forward == 0));
    let publish = (n as u128)
        .saturating_mul(size_of::<f64>() as u128)
        .saturating_add(overhead.buffer);
    work.max(publish)
}

pub(super) fn sliding_structural_bytes(
    reduction: Reduction,
    source: &Column,
    other: Option<&Column>,
    active: usize,
    n: usize,
) -> u128 {
    let overhead = owner_overhead();
    let values = (n as u128).saturating_mul(size_of::<f64>() as u128);
    let needs_spill = matches!(
        reduction,
        Reduction::Sum
            | Reduction::Mean
            | Reduction::Cov { .. }
            | Reduction::Corr
            | Reduction::Skew
            | Reduction::Kurt
    );
    let spill = if needs_spill { overhead.spill } else { 0 };
    let state = SlidingReduction::structural_bytes(reduction, source, active).saturating_add(spill);
    let has_interior_null = source.null_count() > 0 || other.is_some_and(|col| col.null_count() > 0);
    let bitmap = if has_interior_null { bitmap_bytes(n) } else { 0 };
    let val_owner = if has_interior_null { overhead.validity } else { 0 };
    let live_loop = state.saturating_add(values).saturating_add(bitmap);
    let publish = values
        .saturating_add(bitmap)
        .saturating_add(val_owner)
        .saturating_add(overhead.buffer);
    live_loop.max(publish)
}

pub(super) fn borrowed_statistic_structural_bytes(n: usize) -> u128 {
    if n == 0 {
        return 0;
    }
    (n as u128)
        .saturating_mul(size_of::<f64>() as u128)
        .saturating_add(owner_overhead().buffer)
}

pub(super) fn integer_output_structural_bytes(n: usize, has_interior_null: bool) -> u128 {
    if n == 0 {
        return 0;
    }
    let overhead = owner_overhead();
    let validity = if has_interior_null {
        bitmap_bytes(n).saturating_add(overhead.validity)
    } else {
        0
    };
    (n as u128)
        .saturating_mul(size_of::<i64>() as u128)
        .saturating_add(validity)
        .saturating_add(overhead.buffer)
}

fn metric_workspace_bytes(metric: WindowMetric, rows: usize, window: usize, finite: bool) -> u128 {
    let active = window.min(rows) as u128;
    let spill = owner_overhead().spill;
    match metric {
        WindowMetric::Var(_) | WindowMetric::Std(_) | WindowMetric::Sem(_) => 0,
        WindowMetric::Min | WindowMetric::Max => {
            spill.saturating_add(active.saturating_mul(size_of::<usize>() as u128))
        }
        WindowMetric::Median | WindowMetric::Quantile { .. } | WindowMetric::Rank { .. } => {
            spill.saturating_add(order::order_structural_bytes(rows, window, false))
        }
        WindowMetric::Mode => spill.saturating_add(order::order_structural_bytes(rows, window, true)),
        WindowMetric::Dev => spill.saturating_add(order::dev_structural_bytes(rows, window)),
        WindowMetric::Skew | WindowMetric::Kurt => spill.saturating_add(
            active
                .saturating_mul(size_of::<f64>() as u128)
                .saturating_mul(if finite { 1 } else { 2 }),
        ),
        WindowMetric::Cov(_) | WindowMetric::Corr if !finite => {
            spill.saturating_add(active.saturating_mul(size_of::<(f64, f64)>() as u128))
        }
        WindowMetric::Sum | WindowMetric::Mean | WindowMetric::Cov(_) | WindowMetric::Corr => spill,
        _ => 0,
    }
}
