//! Single-owner window execution plan driving both `planned_bytes` and `execute_in`.

use volas_core::materialization::{
    buffer_bytes, utf8_buffer_bytes, validity_bytes, vec_bytes, wide_spill_bytes, AllocSink,
};
use volas_core::{Column, DType, Reduction, ReductionOptions, Result};
use volas_numeric::SpillBudget;

use crate::missing::{classify_row, KernelRow, ObservationPlan};
use super::super::order;
use super::super::sliding_reduction::SlidingReduction;
use super::execute::{
    converted_pair, dense_reduction, dense_reduction_operands, execute_borrowed_statistic,
    execute_ewm_dense, execute_general, reduction_needs_spill, sliding_values,
};
use super::presence::{
    column_presence, distinct_buckets, distinct_values, has_trailing_null, integer_output,
    optional_gather_in, positions, PresenceRows,
};
use super::{forward_padding, span_rows, WindowMetric, WindowRequest};

#[derive(Debug)]
enum WindowRoute<'a> {
    Empty,
    EwmDense {
        x: &'a [f64],
        y: Option<&'a [f64]>,
    },
    EwmGeneral,
    FirstLast {
        window: usize,
        forward: usize,
        last: bool,
        has_interior_null: bool,
        prefix_missing: usize,
        utf8_payload_bytes: usize,
    },
    Count {
        window: usize,
        forward: usize,
        has_interior_null: bool,
    },
    Nunique {
        window: usize,
        forward: usize,
    },
    BorrowedStatistic {
        data: &'a [f64],
        window: usize,
        minimum: usize,
    },
    DenseReduction {
        right: &'a Column,
        window: usize,
        forward: usize,
        minimum: usize,
    },
    SlidingReduction {
        window: usize,
        forward: usize,
        reduction: Reduction,
        effective_min: usize,
    },
    GeneralTrailing {
        forward: usize,
    },
}

/// Validated, single-owner execution plan for a [`WindowRequest`] bound to its operands.
///
/// Both [`WindowPlan::planned_bytes`] and [`WindowPlan::execute_in`] dispatch from
/// the same resolved route and bound operands so pricing and execution cannot drift
/// or mismatch.
#[derive(Debug)]
pub struct WindowPlan<'a> {
    request: WindowRequest,
    source: &'a Column,
    other: Option<&'a Column>,
    route: WindowRoute<'a>,
    planned_bytes: u128,
    retained_bytes: u128,
}

impl<'a> WindowPlan<'a> {
    /// Validate `req` against `source` (and optional `other`) and build a bound execution plan.
    pub fn build(
        req: &WindowRequest,
        source: &'a Column,
        other: Option<&'a Column>,
    ) -> Result<Self> {
        req.validate_parameters()?;
        req.validate_operand_shapes(source, other)?;
        Ok(Self::plan_unchecked(*req, source, other))
    }

    pub(super) fn plan_unchecked(
        request: WindowRequest,
        source: &'a Column,
        other: Option<&'a Column>,
    ) -> Self {
        let n = source.len();
        if n == 0 {
            return Self {
                request,
                source,
                other,
                route: WindowRoute::Empty,
                planned_bytes: 0,
                retained_bytes: 0,
            };
        }
        match request {
            WindowRequest::Ewm { metric, nan_policy, .. } => {
                let y = other
                    .filter(|_| metric.paired())
                    .and_then(crate::missing::dense_f64);
                if let Some(x) = crate::missing::dense_f64(source) {
                    if !metric.paired() || y.is_some() {
                        let bytes = buffer_bytes::<f64>(n);
                        return Self {
                            request,
                            source,
                            other,
                            route: WindowRoute::EwmDense { x, y },
                            planned_bytes: bytes,
                            retained_bytes: bytes,
                        };
                    }
                }
                let right = other.filter(|r| metric.paired() && !std::ptr::eq(source, *r));
                let inputs = [source, right.unwrap_or(source)];
                let inputs = &inputs[..if right.is_some() { 2 } else { 1 }];
                let obs = ObservationPlan::structural_bytes(0..n, |row| {
                    classify_row(inputs, row, nan_policy)
                });
                let x_bytes = if source.null_count() == 0 && source.as_f64().is_some() {
                    0
                } else {
                    vec_bytes::<f64>(n)
                };
                let y_bytes = right.map_or(0, |col| {
                    if col.null_count() == 0 && col.as_f64().is_some() {
                        0
                    } else {
                        vec_bytes::<f64>(n)
                    }
                });
                let values = vec_bytes::<f64>(n);
                let retained = buffer_bytes::<f64>(n);
                let planned = obs
                    .saturating_add(x_bytes)
                    .saturating_add(y_bytes)
                    .saturating_add(values)
                    .max(retained);
                Self {
                    request,
                    source,
                    other,
                    route: WindowRoute::EwmGeneral,
                    planned_bytes: planned,
                    retained_bytes: retained,
                }
            }
            WindowRequest::Trailing { span, min_periods, center, metric, options } => {
                let window = span_rows(span);
                let forward = forward_padding(n, window, center);
                let padded = n + forward;
                match metric {
                    WindowMetric::First | WindowMetric::Last => {
                        let last = matches!(metric, WindowMetric::Last);
                        let pos = positions(source, window, min_periods.0, forward, last, options);
                        let mut saw_valid = false;
                        let mut prefix_missing = 0usize;
                        let mut has_interior_null = false;
                        let mut utf8_payload_bytes = 0usize;
                        let is_utf8 = source.dtype() == DType::Utf8;
                        for p in pos {
                            if let Some(i) = p.filter(|&i| source.is_valid(i)) {
                                saw_valid = true;
                                if is_utf8 {
                                    if let Some(s) = source.str_at(i) {
                                        utf8_payload_bytes =
                                            utf8_payload_bytes.saturating_add(s.len());
                                    }
                                }
                            } else if !saw_valid {
                                prefix_missing += 1;
                            } else {
                                has_interior_null = true;
                            }
                        }
                        let bytes = gather_output_bytes(source, has_interior_null, utf8_payload_bytes);
                        return Self {
                            request,
                            source,
                            other,
                            route: WindowRoute::FirstLast {
                                window,
                                forward,
                                last,
                                has_interior_null,
                                prefix_missing,
                                utf8_payload_bytes,
                            },
                            planned_bytes: bytes,
                            retained_bytes: bytes,
                        };
                    }
                    WindowMetric::Count => {
                        let has_interior_null = if options.min_count == 0 || source.null_count() == 0 {
                            has_trailing_null(
                                n,
                                window,
                                forward,
                                min_periods.0.max(options.min_count),
                            )
                        } else {
                            let mut saw_valid = false;
                            column_presence(source, window, forward).any(|row| {
                                if row.covered >= min_periods.0 && row.count >= options.min_count {
                                    saw_valid = true;
                                    false
                                } else {
                                    saw_valid
                                }
                            })
                        };
                        let bytes = integer_output_structural_bytes(n, has_interior_null);
                        return Self {
                            request,
                            source,
                            other,
                            route: WindowRoute::Count {
                                window,
                                forward,
                                has_interior_null,
                            },
                            planned_bytes: bytes,
                            retained_bytes: bytes,
                        };
                    }
                    WindowMetric::Nunique => {
                        let observed = |row| {
                            classify_row(&[source], row, options.nan_policy) != KernelRow::Gap
                        };
                        let mut saw_valid = false;
                        let mut has_interior_null = false;
                        for (actual, selected) in column_presence(source, window, forward)
                            .zip(PresenceRows::new(n, window, forward, observed))
                        {
                            let empty =
                                selected.count == 0 && min_periods.0 == 0 && options.min_count <= 1;
                            let present = (empty
                                || selected.count >= min_periods.0.max(options.min_count))
                                && (options.skipna || actual.count == actual.covered);
                            if present {
                                saw_valid = true;
                            } else if saw_valid {
                                has_interior_null = true;
                                break;
                            }
                        }
                        let planned = nunique_structural_bytes(n, window, has_interior_null);
                        let retained = integer_output_structural_bytes(n, has_interior_null);
                        return Self {
                            request,
                            source,
                            other,
                            route: WindowRoute::Nunique { window, forward },
                            planned_bytes: planned,
                            retained_bytes: retained,
                        };
                    }
                    _ => {}
                }
                if let Some(data) = request.borrowed_statistic_input(source) {
                    let minimum = metric
                        .mathematical_minimum()
                        .max(min_periods.0)
                        .max(options.min_count);
                    let bytes = buffer_bytes::<f64>(n);
                    return Self {
                        request,
                        source,
                        other,
                        route: WindowRoute::BorrowedStatistic {
                            data,
                            window,
                            minimum,
                        },
                        planned_bytes: bytes,
                        retained_bytes: bytes,
                    };
                }
                if let Some(reduction) =
                    metric.reduction().filter(|_| !converted_pair(metric, source, other))
                {
                    let effective_min = min_periods.0.max(options.min_count);
                    if forward == 0 {
                        if let Some((src, rhs)) = dense_reduction_operands(metric, source, other) {
                            let minimum = metric.mathematical_minimum().max(effective_min);
                            let (batch_peak, metric_ws) =
                                dense_batch_and_ws_bytes(metric, src, rhs, forward, window, minimum);
                            return Self {
                                request,
                                source,
                                other,
                                route: WindowRoute::DenseReduction {
                                    right: rhs,
                                    window,
                                    forward,
                                    minimum,
                                },
                                planned_bytes: batch_peak.saturating_add(metric_ws),
                                retained_bytes: buffer_bytes::<f64>(n),
                            };
                        }
                    }
                    let has_interior_null = sliding_has_interior_null(
                        reduction,
                        source,
                        other,
                        window,
                        forward,
                        effective_min,
                        options,
                    );
                    let planned = sliding_structural_bytes(
                        reduction,
                        source,
                        window,
                        n,
                        has_interior_null,
                    );
                    let val_bytes = if has_interior_null { validity_bytes(n) } else { 0 };
                    return Self {
                        request,
                        source,
                        other,
                        route: WindowRoute::SlidingReduction {
                            window,
                            forward,
                            reduction,
                            effective_min,
                        },
                        planned_bytes: planned,
                        retained_bytes: buffer_bytes::<f64>(n).saturating_add(val_bytes),
                    };
                }
                let right = other.filter(|r| metric.paired() && !std::ptr::eq(source, *r));
                let inputs = [source, right.unwrap_or(source)];
                let inputs = &inputs[..if right.is_some() { 2 } else { 1 }];
                let obs = ObservationPlan::structural_bytes(0..n, |row| {
                    classify_row(inputs, row, request.effective_nan_policy())
                });
                let x_bytes =
                    if source.null_count() == 0 && forward == 0 && source.as_f64().is_some() {
                        0
                    } else {
                        vec_bytes::<f64>(padded)
                    };
                let y_bytes = right.map_or(0, |col| {
                    if col.null_count() == 0 && forward == 0 && col.as_f64().is_some() {
                        0
                    } else {
                        vec_bytes::<f64>(padded)
                    }
                });
                let out_bytes = vec_bytes::<f64>(padded);
                let spill_bytes = if metric.uses_spill_in_execute() {
                    wide_spill_bytes()
                } else {
                    0
                };
                let work = obs
                    .saturating_add(x_bytes)
                    .saturating_add(y_bytes)
                    .saturating_add(out_bytes)
                    .saturating_add(metric_workspace_bytes(metric, padded, window, false));
                let has_interior_null = general_has_interior_null(
                    inputs,
                    window,
                    forward,
                    metric,
                    options,
                    min_periods.0,
                    request.effective_nan_policy(),
                );
                let val_bytes = if has_interior_null {
                    validity_bytes(n)
                } else {
                    0
                };
                let validity_phase = spill_bytes
                    .saturating_add(obs)
                    .saturating_add(out_bytes)
                    .saturating_add(val_bytes);
                let copy = if forward > 0 {
                    spill_bytes
                        .saturating_add(out_bytes)
                        .saturating_add(val_bytes)
                        .saturating_add(vec_bytes::<f64>(n))
                } else {
                    0
                };
                let publish = spill_bytes
                    .saturating_add(buffer_bytes::<f64>(n))
                    .saturating_add(val_bytes);
                let retained = buffer_bytes::<f64>(n).saturating_add(val_bytes);
                Self {
                    request,
                    source,
                    other,
                    route: WindowRoute::GeneralTrailing { forward },
                    planned_bytes: work.max(validity_phase).max(copy).max(publish),
                    retained_bytes: retained,
                }
            }
        }
    }

    /// Scan-free lower bound on both `planned_bytes` and `retained_bytes`,
    /// derived strictly from column metadata so admission precedes value reads.
    pub(super) fn admission_floor(
        request: WindowRequest,
        source: &Column,
        other: Option<&Column>,
    ) -> u128 {
        let n = source.len();
        if n == 0 {
            return 0;
        }
        match request {
            WindowRequest::Trailing {
                metric: WindowMetric::First | WindowMetric::Last,
                ..
            } => gather_output_bytes(source, false, 0),
            WindowRequest::Trailing {
                span,
                min_periods,
                center,
                metric: WindowMetric::Count,
                options,
            } => {
                let window = span_rows(span);
                let forward = forward_padding(n, window, center);
                let has_null = source.null_count() == 0
                    && has_trailing_null(n, window, forward, min_periods.0.max(options.min_count));
                integer_output_structural_bytes(n, has_null)
            }
            WindowRequest::Trailing {
                span,
                min_periods,
                center,
                metric: WindowMetric::Nunique,
                options,
            } => {
                let window = span_rows(span);
                let forward = forward_padding(n, window, center);
                let min_obs = min_periods.0.max(options.min_count);
                let has_null = source.null_count() == 0
                    && (options.nan_policy != volas_core::NanPolicy::Omit
                        || !source.dtype().is_float())
                    && n >= window
                    && window >= min_obs
                    && has_trailing_null(n, window, forward, min_obs);
                integer_output_structural_bytes(n, has_null)
            }
            WindowRequest::Trailing {
                span,
                min_periods,
                center,
                metric,
                options,
            } => {
                let window = span_rows(span);
                let forward = forward_padding(n, window, center);
                let min_obs = metric
                    .mathematical_minimum()
                    .max(min_periods.0)
                    .max(options.min_count);
                let base = buffer_bytes::<f64>(n);
                if forward > 0
                    && metric.reduction().is_some()
                    && has_trailing_null(n, window, forward, min_obs)
                {
                    let sliding_floor = base.saturating_add(validity_bytes(n));
                    // Metadata-only check matching `converted_pair` without scanning float values.
                    let widen = |col: &Column| {
                        matches!(col.dtype(), DType::I32 | DType::F32 | DType::F64)
                    };
                    if metric.paired() && widen(source) && other.is_some_and(widen) {
                        // A paired widened input either takes `SlidingReduction` (floor =
                        // `sliding_floor`) or `GeneralTrailing` (work >= x + out + metric_ws,
                        // publish >= base). Take the scan-free minimum across both routes.
                        let padded = n.saturating_add(forward);
                        let general_floor = vec_bytes::<f64>(padded)
                            .saturating_mul(2)
                            .saturating_add(metric_workspace_bytes(metric, padded, window, false))
                            .max(base);
                        sliding_floor.min(general_floor)
                    } else {
                        sliding_floor
                    }
                } else {
                    base
                }
            }
            WindowRequest::Ewm { .. } => buffer_bytes::<f64>(n),
        }
    }

    /// Exact structural working-set peak in bytes for this plan.
    #[inline]
    pub fn planned_bytes(&self) -> u128 {
        self.planned_bytes
    }

    /// Retained output column bytes for this plan.
    #[inline]
    pub fn retained_bytes(&self) -> u128 {
        self.retained_bytes
    }

    pub(super) fn includes_spill_header(&self) -> bool {
        match self.route {
            WindowRoute::DenseReduction { .. } | WindowRoute::GeneralTrailing { .. } => {
                matches!(self.request, WindowRequest::Trailing { metric, .. } if metric.uses_spill_in_execute())
            }
            WindowRoute::SlidingReduction { reduction, .. } => reduction_needs_spill(reduction),
            _ => false,
        }
    }

    pub(super) fn is_borrowed_moment(&self) -> bool {
        matches!(
            (&self.route, self.request),
            (
                WindowRoute::BorrowedStatistic { .. },
                WindowRequest::Trailing {
                    metric: WindowMetric::Skew | WindowMetric::Kurt,
                    ..
                }
            )
        )
    }

    /// Execute this plan into `sink`, allocating every scratch and output buffer through it.
    pub fn execute_in(&self, sink: &mut AllocSink<'_, '_>) -> Result<Column> {
        self.execute_with_spill(sink, None)
    }

    pub(super) fn execute_with_spill(
        &self,
        sink: &mut AllocSink<'_, '_>,
        spill: Option<&SpillBudget>,
    ) -> Result<Column> {
        match self.route {
            WindowRoute::Empty => match self.request {
                WindowRequest::Trailing {
                    metric: WindowMetric::First | WindowMetric::Last,
                    ..
                } => self.source.slice_in(0, 0, sink),
                WindowRequest::Trailing {
                    metric: WindowMetric::Count | WindowMetric::Nunique,
                    ..
                } => Ok(Column::i64(Vec::new())),
                _ => Ok(Column::f64(Vec::new())),
            },
            WindowRoute::EwmDense { x, y } => {
                let WindowRequest::Ewm {
                    alpha,
                    adjust,
                    clock,
                    min_periods,
                    metric,
                    ..
                } = self.request
                else {
                    unreachable!("EwmDense route requires Ewm request");
                };
                execute_ewm_dense(x, y, alpha, adjust, clock, min_periods, metric, sink)
            }
            WindowRoute::EwmGeneral => {
                execute_general(self.request, self.source, self.other, 0, spill, sink)
            }
            WindowRoute::FirstLast {
                window,
                forward,
                last,
                has_interior_null,
                prefix_missing,
                utf8_payload_bytes,
            } => {
                let WindowRequest::Trailing { min_periods, options, .. } = self.request else {
                    unreachable!("FirstLast route requires Trailing request");
                };
                let pos = positions(self.source, window, min_periods.0, forward, last, options);
                optional_gather_in(
                    self.source,
                    pos,
                    has_interior_null,
                    prefix_missing,
                    utf8_payload_bytes,
                    sink,
                )
            }
            WindowRoute::Count {
                window,
                forward,
                has_interior_null,
            } => {
                let WindowRequest::Trailing { min_periods, options, .. } = self.request else {
                    unreachable!("Count route requires Trailing request");
                };
                let rows = column_presence(self.source, window, forward);
                let cells = rows.map(|row| {
                    (row.covered >= min_periods.0 && row.count >= options.min_count)
                        .then_some(row.count as i64)
                });
                integer_output(cells, has_interior_null, sink)
            }
            WindowRoute::Nunique { window, forward } => {
                let WindowRequest::Trailing { min_periods, options, .. } = self.request else {
                    unreachable!("Nunique route requires Trailing request");
                };
                distinct_values(self.source, window, forward, min_periods.0, options, sink)
            }
            WindowRoute::BorrowedStatistic {
                data,
                window,
                minimum,
            } => {
                let WindowRequest::Trailing { metric, .. } = self.request else {
                    unreachable!("BorrowedStatistic route requires Trailing request");
                };
                execute_borrowed_statistic(metric, data, window, minimum, spill, sink)
            }
            WindowRoute::DenseReduction {
                right,
                window,
                forward,
                minimum,
            } => {
                let WindowRequest::Trailing { metric, .. } = self.request else {
                    unreachable!("DenseReduction route requires Trailing request");
                };
                dense_reduction(
                    metric,
                    self.source,
                    right,
                    forward,
                    window,
                    minimum,
                    spill,
                    sink,
                )
            }
            WindowRoute::SlidingReduction {
                window,
                forward,
                reduction,
                effective_min,
            } => {
                let WindowRequest::Trailing { metric, options, .. } = self.request else {
                    unreachable!("SlidingReduction route requires Trailing request");
                };
                let options = ReductionOptions {
                    min_count: effective_min,
                    ..options
                };
                sliding_values(
                    self.source,
                    self.other.filter(|_| metric.paired()),
                    forward,
                    window,
                    reduction,
                    options,
                    spill,
                    sink,
                )
            }
            WindowRoute::GeneralTrailing { forward } => {
                execute_general(self.request, self.source, self.other, forward, spill, sink)
            }
        }
    }
}

pub(super) fn gather_output_bytes(
    source: &Column,
    has_interior_null: bool,
    utf8_payload_bytes: usize,
) -> u128 {
    let n = source.len();
    if n == 0 {
        return 0;
    }
    let values = match source.dtype() {
        DType::F64 => buffer_bytes::<f64>(n),
        DType::I64 | DType::Datetime => buffer_bytes::<i64>(n),
        DType::F32 => buffer_bytes::<f32>(n),
        DType::I32 => buffer_bytes::<i32>(n),
        DType::Bool => buffer_bytes::<bool>(n),
        DType::Utf8 => utf8_buffer_bytes(n, utf8_payload_bytes),
    };
    let validity = if has_interior_null { validity_bytes(n) } else { 0 };
    values.saturating_add(validity)
}

pub(super) fn integer_output_structural_bytes(n: usize, has_interior_null: bool) -> u128 {
    if n == 0 {
        return 0;
    }
    let validity = if has_interior_null { validity_bytes(n) } else { 0 };
    buffer_bytes::<i64>(n).saturating_add(validity)
}

pub(super) fn nunique_structural_bytes(n: usize, window: usize, has_interior_null: bool) -> u128 {
    if n == 0 {
        return 0;
    }
    let values = vec_bytes::<i64>(n);
    let table = vec_bytes::<(u64, usize)>(distinct_buckets(n, window));
    let validity = if has_interior_null { validity_bytes(n) } else { 0 };
    values
        .saturating_add(table)
        .max(buffer_bytes::<i64>(n).saturating_add(validity))
}

pub(super) fn dense_batch_and_ws_bytes(
    metric: WindowMetric,
    source: &Column,
    right: &Column,
    forward: usize,
    window: usize,
    minimum: usize,
) -> (u128, u128) {
    let n = source.len();
    if n == 0 {
        return (0, 0);
    }
    let padded = n + forward;
    let x_bytes = if forward == 0 && source.as_f64().is_some() {
        0
    } else {
        vec_bytes::<f64>(padded)
    };
    let y_bytes = if std::ptr::eq(source, right) || (forward == 0 && right.as_f64().is_some()) {
        0
    } else {
        vec_bytes::<f64>(padded)
    };
    let out_bytes = vec_bytes::<f64>(padded);
    let val_bytes = if forward > 0 && has_trailing_null(n, window, forward, minimum) {
        validity_bytes(n)
    } else {
        0
    };
    let values_bytes = if forward > 0 { vec_bytes::<f64>(n) } else { 0 };
    let phase1 = x_bytes.saturating_add(y_bytes).saturating_add(out_bytes);
    let phase2_copy = out_bytes.saturating_add(val_bytes).saturating_add(values_bytes);
    let phase2_publish = val_bytes.saturating_add(buffer_bytes::<f64>(n));
    let batch_peak = phase1.max(phase2_copy).max(phase2_publish);
    let metric_ws = metric_workspace_bytes(metric, padded, window, forward == 0);
    (batch_peak, metric_ws)
}

fn sliding_has_interior_null(
    reduction: Reduction,
    source: &Column,
    other: Option<&Column>,
    window: usize,
    forward: usize,
    minimum: usize,
    options: ReductionOptions,
) -> bool {
    let n = source.len();
    let trailing = has_trailing_null(
        n,
        window,
        forward,
        reduction.minimum_observations().max(minimum),
    );
    let omit_nan = matches!(options.nan_policy, volas_core::NanPolicy::Omit)
        && ((source.dtype().is_float()
            && source.input_fact() == volas_core::missing::InputFact::NonFinite)
            || other.is_some_and(|col| {
                col.dtype().is_float()
                    && col.input_fact() == volas_core::missing::InputFact::NonFinite
            }));
    trailing
        || source.null_count() > 0
        || other.is_some_and(|col| col.null_count() > 0)
        || omit_nan
}

fn general_has_interior_null(
    inputs: &[&Column],
    window: usize,
    forward: usize,
    metric: WindowMetric,
    options: ReductionOptions,
    min_periods: usize,
    policy: volas_core::NanPolicy,
) -> bool {
    let n = inputs[0].len();
    let eff_options = ReductionOptions {
        min_count: min_periods.max(options.min_count),
        ..options
    };
    let mathematical = metric.mathematical_minimum();
    let is_rank = matches!(metric, WindowMetric::Rank { .. });
    let mut present = 0usize;
    let mut gaps = 0usize;
    let mut nans = 0usize;
    let mut start = 0usize;
    let mut end = 0usize;
    let mut saw_valid = false;
    let update = |row: usize,
                  entering: bool,
                  present: &mut usize,
                  gaps: &mut usize,
                  nans: &mut usize| {
        let fact = crate::missing::column_facts(inputs, row);
        let row_class = crate::missing::participation(fact, policy);
        let delta = |count: &mut usize| {
            if entering {
                *count += 1;
            } else {
                *count -= 1;
            }
        };
        if fact == volas_core::missing::JointCellFact::Na {
            delta(gaps);
        } else if row_class != KernelRow::Gap {
            delta(present);
            if fact == volas_core::missing::JointCellFact::Nan {
                delta(nans);
            }
        }
    };
    for row in 0..n {
        let right = row + forward + 1;
        let left = right.saturating_sub(window);
        while end < right.min(n) {
            update(end, true, &mut present, &mut gaps, &mut nans);
            end += 1;
        }
        while start < left {
            update(start, false, &mut present, &mut gaps, &mut nans);
            start += 1;
        }
        let rank_gap = is_rank && classify_row(inputs, end - 1, policy) == KernelRow::Gap;
        let is_valid = !rank_gap
            && !matches!(
                super::super::classify::float_special(
                    present,
                    gaps != 0,
                    nans != 0 && !is_rank,
                    eff_options,
                    mathematical,
                ),
                Ok(Some(None))
            );
        if is_valid {
            saw_valid = true;
        } else if saw_valid {
            return true;
        }
    }
    false
}

pub(super) fn sliding_structural_bytes(
    reduction: Reduction,
    source: &Column,
    window: usize,
    n: usize,
    has_interior_null: bool,
) -> u128 {
    if n == 0 {
        return 0;
    }
    let active = window.min(n);
    let values = vec_bytes::<f64>(n);
    let spill = if reduction_needs_spill(reduction) {
        wide_spill_bytes()
    } else {
        0
    };
    let state = SlidingReduction::structural_bytes(reduction, source, active).saturating_add(spill);
    let bitmap = if has_interior_null {
        vec_bytes::<u64>(n.div_ceil(64))
    } else {
        0
    };
    let val_full = if has_interior_null { validity_bytes(n) } else { 0 };
    let live_loop = state.saturating_add(values).saturating_add(bitmap);
    let publish = buffer_bytes::<f64>(n)
        .saturating_add(val_full)
        .saturating_add(spill);
    live_loop.max(publish)
}

pub(super) fn metric_workspace_bytes(
    metric: WindowMetric,
    rows: usize,
    window: usize,
    finite: bool,
) -> u128 {
    let active = window.min(rows);
    let spill = wide_spill_bytes();
    match metric {
        WindowMetric::Var(_) | WindowMetric::Std(_) | WindowMetric::Sem(_) => 0,
        WindowMetric::Min | WindowMetric::Max => {
            let deque_cap = if active == 0 {
                0
            } else {
                active.max(4).next_power_of_two()
            };
            spill.saturating_add(vec_bytes::<usize>(deque_cap))
        }
        WindowMetric::Median | WindowMetric::Quantile { .. } | WindowMetric::Rank { .. } => {
            spill.saturating_add(order::order_structural_bytes(rows, window, false))
        }
        WindowMetric::Mode => {
            spill.saturating_add(order::order_structural_bytes(rows, window, true))
        }
        WindowMetric::Dev => spill.saturating_add(order::dev_structural_bytes(rows, window)),
        WindowMetric::Skew | WindowMetric::Kurt => spill.saturating_add(
            vec_bytes::<f64>(active).saturating_mul(if finite { 1 } else { 2 }),
        ),
        WindowMetric::Cov(_) | WindowMetric::Corr if !finite => {
            spill.saturating_add(vec_bytes::<(f64, f64)>(active))
        }
        WindowMetric::Sum | WindowMetric::Mean | WindowMetric::Cov(_) | WindowMetric::Corr => spill,
        _ => 0,
    }
}
