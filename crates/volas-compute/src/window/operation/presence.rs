//! Window positions and present-row counts for native column kernels.

use volas_core::materialization::{
    buffer_bytes, utf8_buffer_bytes, validity_bytes, vec_bytes, wide_spill_bytes,
};
use volas_core::{AdmittedValidityBuilder, NanPolicy, Reduction, Scalar};
use volas_core::column::reduce::reduction_special;
use volas_core::missing::JointCellFact;

use crate::missing::{column_facts, ObservationPlan};
use super::super::order;
use super::super::sliding_reduction::SlidingReduction;
use super::{
    converted_pair, dense_reduction_operands, forward_padding, span_rows, AdmittedWorkspace,
    Column, KernelRow, ReductionOptions, Result, WindowMetric, WindowRequest, classify_row,
};

#[derive(Default)]
pub(super) struct Samples {
    pub(super) present: usize,
    pub(super) gaps: usize,
    pub(super) nans: usize,
    positive_infinity: usize,
    negative_infinity: usize,
}

impl Samples {
    pub(super) fn update(&mut self, inputs: &[&Column], rows: &ObservationPlan, row: usize, entering: bool) {
        self.update_class(column_facts(inputs, row), rows.row(row) != KernelRow::Gap, entering);
    }

    fn update_class(&mut self, class: JointCellFact, present: bool, entering: bool) {
        let update = |count: &mut usize| {
            if entering { *count += 1; } else { *count -= 1; }
        };
        if class == JointCellFact::Na {
            update(&mut self.gaps);
        } else if present {
            update(&mut self.present);
            match class {
                JointCellFact::Nan => update(&mut self.nans),
                JointCellFact::PositiveInfinity => update(&mut self.positive_infinity),
                JointCellFact::NegativeInfinity => update(&mut self.negative_infinity),
                JointCellFact::MixedInfinity => {
                    update(&mut self.positive_infinity);
                    update(&mut self.negative_infinity);
                }
                _ => {}
            }
        }
    }

    pub(super) fn read(&self, metric: WindowMetric, finite: f64) -> f64 {
        use WindowMetric::*;
        if matches!(metric, Rank { .. }) {
            return finite;
        }
        match (self.positive_infinity != 0, self.negative_infinity != 0) {
            (false, false) => finite,
            (pos, neg) => match metric {
                Sum | Mean if pos && neg => f64::NAN,
                Sum | Mean if pos => f64::INFINITY,
                Sum | Mean => f64::NEG_INFINITY,
                Min | Max | Median | Quantile { .. } | Mode | Rank { .. } => finite,
                _ => f64::NAN,
            },
        }
    }
}

#[derive(Clone)]
pub(super) struct PresenceRows<P> {
    rows: usize,
    present: P,
    window: usize,
    forward: usize,
    row: usize,
    start: usize,
    end: usize,
    count: usize,
    first: usize,
    last: Option<usize>,
}

pub(super) struct Presence {
    pub(super) covered: usize,
    pub(super) count: usize,
    first: Option<usize>,
    last: Option<usize>,
}

impl Presence {
    fn position(&self, minimum: usize, last: bool) -> Option<usize> {
        if self.count < minimum {
            None
        } else if last {
            self.last
        } else {
            self.first
        }
    }
}

pub(super) fn column_presence(source: &Column, window: usize, forward: usize) -> PresenceRows<impl Fn(usize) -> bool + Clone + '_> {
    PresenceRows::new(source.len(), window, forward, move |row| source.is_valid(row))
}

impl<P: Fn(usize) -> bool> PresenceRows<P> {
    fn new(rows: usize, window: usize, forward: usize, present: P) -> Self {
        Self { rows, present, window, forward, row: 0, start: 0, end: 0, count: 0, first: 0, last: None }
    }
}

impl<P: Fn(usize) -> bool> Iterator for PresenceRows<P> {
    type Item = Presence;

    fn next(&mut self) -> Option<Self::Item> {
        if self.row == self.rows {
            return None;
        }
        let right = self.row + self.forward + 1;
        let left = right.saturating_sub(self.window);
        let end = right.min(self.rows);
        while self.end < end {
            if (self.present)(self.end) {
                self.count += 1;
                self.last = Some(self.end);
            }
            self.end += 1;
        }
        while self.start < left {
            if (self.present)(self.start) {
                self.count -= 1;
            }
            self.start += 1;
        }
        self.first = self.first.max(left);
        while self.first < end && !(self.present)(self.first) {
            self.first += 1;
        }
        self.row += 1;
        Some(Presence {
            covered: end - left,
            count: self.count,
            first: (self.first < end).then_some(self.first),
            last: self.last.filter(|&row| row >= left),
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.rows - self.row;
        (remaining, Some(remaining))
    }
}

impl<P: Fn(usize) -> bool> ExactSizeIterator for PresenceRows<P> {}

pub(super) fn positions(
    source: &Column, window: usize, minimum: usize, forward: usize, last: bool, options: ReductionOptions,
) -> impl ExactSizeIterator<Item = Option<usize>> + Clone + '_ {
    let actual = column_presence(source, window, forward);
    let selected = PresenceRows::new(source.len(), window, forward, move |row| {
        classify_row(&[source], row, options.nan_policy) != KernelRow::Gap
    });
    let nan = PresenceRows::new(source.len(), window, forward, move |row| {
        source.dtype().is_float() && classify_row(&[source], row, NanPolicy::Propagate) == KernelRow::NaN
    });
    // Raise is checked before layout and allocation, with the absolute row.
    let options = ReductionOptions {
        min_count: minimum.max(options.min_count),
        nan_policy: if options.nan_policy == NanPolicy::Raise { NanPolicy::Propagate } else { options.nan_policy },
        ..options
    };
    selected.zip(actual).zip(nan).map(move |((row, actual), nan)| {
        match reduction_special(
            source.dtype(), row.count, actual.count != actual.covered,
            options.nan_policy == NanPolicy::Propagate && nan.count != 0, options, 1,
        ).expect("raise checked during operand validation") {
            Some(Scalar::NA(_)) => None,
            Some(_) => nan.first,
            None => row.position(1, last),
        }
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn distinct_values(source: &Column, window: usize, forward: usize, minimum: usize,
    options: ReductionOptions, workspace: &AdmittedWorkspace,
) -> Result<Column> {
    let rows = source.len();
    let observed = |row| classify_row(&[source], row, options.nan_policy) != KernelRow::Gap;
    let is_present = |actual: Presence, selected: Presence| {
        // An explicitly ready empty window has a distinct count of zero.
        let empty = selected.count == 0 && minimum == 0 && options.min_count <= 1;
        (empty || selected.count >= minimum.max(options.min_count))
            && (options.skipna || actual.count == actual.covered)
    };
    let mut saw_valid = false;
    let mut has_interior_null = false;
    for (actual, selected) in column_presence(source, window, forward)
        .zip(PresenceRows::new(rows, window, forward, observed))
    {
        if is_present(actual, selected) {
            saw_valid = true;
        } else if saw_valid {
            has_interior_null = true;
            break;
        }
    }
    let preflight = nunique_structural_bytes(rows, window, has_interior_null);
    if preflight > 0 {
        drop(workspace.reserve(rows, preflight)?);
    }
    let buckets = distinct_buckets(rows, window);
    let mut counts = super::super::DistinctCounts::new(buckets, workspace)?;
    let get = |row| (row < rows && observed(row)).then(|| source.get_f64(row));
    let mut out = workspace.vec::<i64>(rows)?;
    super::super::nunique_into(rows + forward, window, forward, get, &mut out, &mut counts, workspace)?;
    drop(counts);
    let actual = column_presence(source, window, forward);
    let selected = PresenceRows::new(rows, window, forward, observed);
    let mut validity = AdmittedValidityBuilder::new(rows, workspace)?;
    for (value, (actual, selected)) in out.as_mut_slice().iter_mut().zip(actual.zip(selected)) {
        let present = is_present(actual, selected);
        if !present {
            *value = 0;
        }
        validity.push(present)?;
    }
    let validity = validity.finish()?;
    let buffer = volas_core::Buffer::from_admitted(out, workspace)?;
    Column::from_i64_buffer(buffer, validity)
}

pub(super) fn optional_gather_in_workspace(
    source: &Column,
    positions: impl ExactSizeIterator<Item = Option<usize>> + Clone,
    workspace: &AdmittedWorkspace,
) -> Result<Column> {
    use volas_core::{DType, StrBuffer, Validity};
    let len = positions.len();
    if len == 0 {
        return source.slice(0, 0);
    }
    let mut saw_valid = false;
    let mut prefix_missing = 0usize;
    let mut has_interior_null = false;
    for pos in positions.clone() {
        if pos.is_some_and(|i| source.is_valid(i)) {
            saw_valid = true;
        } else if !saw_valid {
            prefix_missing += 1;
        } else {
            has_interior_null = true;
            break;
        }
    }
    let utf8_payload_bytes = if source.dtype() == DType::Utf8 {
        positions
            .clone()
            .filter_map(|p| {
                p.filter(|&i| source.is_valid(i))
                    .and_then(|i| source.str_at(i))
                    .map(str::len)
            })
            .sum()
    } else {
        0
    };
    let peak = gather_output_bytes(source, has_interior_null, utf8_payload_bytes);
    let mut batch = workspace.admit_batch(len, peak)?;
    let role = "windowed column bytes";
    macro_rules! build_fixed {
        ($ty:ty, $zero:expr, $ctor:expr, $read:expr) => {{
            let mut values = batch.take_vec::<$ty>(len, role)?;
            let validity = if has_interior_null {
                let mut valid = batch.take_validity(len)?;
                for pos in positions {
                    if let Some(i) = pos.filter(|&i| source.is_valid(i)) {
                        values.try_push(($read)(i)?, workspace)?;
                        valid.push(true)?;
                    } else {
                        values.try_push($zero, workspace)?;
                        valid.push(false)?;
                    }
                }
                valid.finish()?
            } else {
                for pos in positions {
                    if let Some(i) = pos.filter(|&i| source.is_valid(i)) {
                        values.try_push(($read)(i)?, workspace)?;
                    } else {
                        values.try_push($zero, workspace)?;
                    }
                }
                if prefix_missing == 0 {
                    Validity::dense()
                } else {
                    Validity::missing_prefix(len, prefix_missing)
                }
            };
            let buffer = batch.take_buffer(values)?;
            $ctor(buffer, validity)
        }};
    }
    match source.dtype() {
        DType::F64 => build_fixed!(f64, 0.0, Column::from_f64_buffer, |i| {
            Ok::<f64, volas_core::VolasError>(source.get_f64(i))
        }),
        DType::F32 => build_fixed!(f32, 0.0, Column::from_f32_buffer, |i| {
            Ok::<f32, volas_core::VolasError>(match source.numeric_scalar_at(i)? {
                Scalar::F32(v) => v,
                _ => source.get_f64(i) as f32,
            })
        }),
        DType::I64 => {
            let src = source.as_i64().expect("I64 column");
            build_fixed!(i64, 0, Column::from_i64_buffer, |i| {
                Ok::<i64, volas_core::VolasError>(src[i])
            })
        }
        DType::I32 => build_fixed!(i32, 0, Column::from_i32_buffer, |i| {
            Ok::<i32, volas_core::VolasError>(match source.numeric_scalar_at(i)? {
                Scalar::I32(v) => v,
                _ => source.get_f64(i) as i32,
            })
        }),
        DType::Bool => {
            let src = source.as_bool().expect("Bool column");
            build_fixed!(bool, false, Column::from_bool_buffer, |i| {
                Ok::<bool, volas_core::VolasError>(src[i])
            })
        }
        DType::Datetime => {
            let src = source.as_datetime().expect("Datetime column");
            build_fixed!(i64, 0, Column::from_datetime_buffer, |i| {
                Ok::<i64, volas_core::VolasError>(src[i])
            })
        }
        DType::Utf8 => {
            let mut offsets = batch.take_vec::<i64>(len + 1, role)?;
            let mut data = batch.take_vec::<u8>(utf8_payload_bytes, role)?;
            offsets.try_push(0, workspace)?;
            let validity = if has_interior_null {
                let mut valid = batch.take_validity(len)?;
                for pos in positions {
                    if let Some(s) = pos
                        .filter(|&i| source.is_valid(i))
                        .and_then(|i| source.str_at(i))
                    {
                        data.try_extend_from_slice(s.as_bytes(), workspace)?;
                        valid.push(true)?;
                    } else {
                        valid.push(false)?;
                    }
                    offsets.try_push(data.len() as i64, workspace)?;
                }
                valid.finish()?
            } else {
                for pos in positions {
                    if let Some(s) = pos
                        .filter(|&i| source.is_valid(i))
                        .and_then(|i| source.str_at(i))
                    {
                        data.try_extend_from_slice(s.as_bytes(), workspace)?;
                    }
                    offsets.try_push(data.len() as i64, workspace)?;
                }
                if prefix_missing == 0 {
                    Validity::dense()
                } else {
                    Validity::missing_prefix(len, prefix_missing)
                }
            };
            let offsets_buf = batch.take_buffer(offsets)?;
            let data_buf = batch.take_buffer(data)?;
            let str_buf = StrBuffer::try_from_buffers(offsets_buf, data_buf, &validity)?;
            Column::from_str_buffer(str_buf, validity)
        }
    }
}

pub(super) fn distinct_buckets(rows: usize, window: usize) -> usize {
    let active = window.min(rows);
    if active == 0 {
        0
    } else {
        active
            .saturating_mul(2)
            .checked_next_power_of_two()
            .unwrap_or(usize::MAX)
            .max(4)
    }
}

pub(super) fn integer_output(
    cells: impl ExactSizeIterator<Item = Option<i64>> + Clone,
    has_interior_null: bool,
    workspace: &AdmittedWorkspace,
) -> Result<Column> {
    let len = cells.len();
    let preflight = integer_output_structural_bytes(len, has_interior_null);
    if preflight > 0 {
        drop(workspace.reserve(len, preflight)?);
    }
    let mut values = workspace.vec(len)?;
    let mut valid = AdmittedValidityBuilder::new(len, workspace)?;
    for cell in cells {
        values.try_push(cell.unwrap_or_default(), workspace)?;
        valid.push(cell.is_some())?;
    }
    let validity = valid.finish()?;
    let buffer = volas_core::Buffer::from_admitted(values, workspace)?;
    Column::from_i64_buffer(buffer, validity)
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
    utf8_payload_bytes: usize,
) -> u128 {
    use volas_core::DType;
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

pub(super) fn gather_plan_bytes(
    source: &Column,
    window: usize,
    minimum: usize,
    forward: usize,
    last: bool,
    options: ReductionOptions,
) -> u128 {
    if source.is_empty() {
        return 0;
    }
    let pos = positions(source, window, minimum, forward, last, options);
    let mut saw_valid = false;
    let mut has_interior_null = false;
    let mut utf8_payload_bytes = 0usize;
    let is_utf8 = source.dtype() == volas_core::DType::Utf8;
    for p in pos {
        if let Some(i) = p.filter(|&i| source.is_valid(i)) {
            saw_valid = true;
            if is_utf8 {
                if let Some(s) = source.str_at(i) {
                    utf8_payload_bytes = utf8_payload_bytes.saturating_add(s.len());
                }
            }
        } else if saw_valid {
            has_interior_null = true;
        }
    }
    gather_output_bytes(source, has_interior_null, utf8_payload_bytes)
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

pub(super) fn sliding_structural_bytes(
    reduction: Reduction,
    source: &Column,
    other: Option<&Column>,
    window: usize,
    forward: usize,
    minimum: usize,
    n: usize,
) -> u128 {
    if n == 0 {
        return 0;
    }
    let active = window.min(n);
    let values = vec_bytes::<f64>(n);
    let needs_spill = matches!(
        reduction,
        Reduction::Sum
            | Reduction::Mean
            | Reduction::Cov { .. }
            | Reduction::Corr
            | Reduction::Skew
            | Reduction::Kurt
    );
    let spill = if needs_spill { wide_spill_bytes() } else { 0 };
    let state = SlidingReduction::structural_bytes(reduction, source, active).saturating_add(spill);
    let trailing = has_trailing_null(n, window, forward, reduction.minimum_observations().max(minimum));
    let has_interior_null =
        trailing || source.null_count() > 0 || other.is_some_and(|col| col.null_count() > 0);
    let bitmap = if has_interior_null { vec_bytes::<u64>(n.div_ceil(64)) } else { 0 };
    let val_full = if has_interior_null { validity_bytes(n) } else { 0 };
    let live_loop = state.saturating_add(values).saturating_add(bitmap);
    let publish = buffer_bytes::<f64>(n).saturating_add(val_full);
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
        WindowMetric::Min | WindowMetric::Max => spill.saturating_add(vec_bytes::<usize>(active)),
        WindowMetric::Median | WindowMetric::Quantile { .. } | WindowMetric::Rank { .. } => {
            spill.saturating_add(order::order_structural_bytes(rows, window, false))
        }
        WindowMetric::Mode => spill.saturating_add(order::order_structural_bytes(rows, window, true)),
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

pub(super) fn observation_plan_bytes(inputs: &[&Column], policy: NanPolicy) -> u128 {
    let n = inputs[0].len();
    if n == 0 {
        return 0;
    }
    let mut count = 0usize;
    let mut participating = n..n;
    let mut all_values = true;
    for row in 0..n {
        let class = classify_row(inputs, row, policy);
        all_values &= class == KernelRow::Value;
        if class != KernelRow::Gap {
            if count == 0 {
                participating.start = row;
            }
            count += 1;
            participating.end = row + 1;
        }
    }
    let classes_bytes = if all_values { 0 } else { vec_bytes::<KernelRow>(n) };
    let selected_bytes = if count == participating.len() { 0 } else { vec_bytes::<usize>(count) };
    classes_bytes.saturating_add(selected_bytes)
}

pub(super) fn request_planned_bytes(
    request: WindowRequest,
    source: &Column,
    other: Option<&Column>,
) -> u128 {
    let n = source.len();
    if n == 0 {
        return 0;
    }
    match request {
        WindowRequest::Ewm { metric, nan_policy, .. } => {
            let y = other.filter(|_| metric.paired()).and_then(crate::missing::dense_f64);
            if crate::missing::dense_f64(source).is_some() && (!metric.paired() || y.is_some()) {
                return buffer_bytes::<f64>(n);
            }
            let right = other.filter(|r| metric.paired() && !std::ptr::eq(source, *r));
            let inputs = [source, right.unwrap_or(source)];
            let inputs = &inputs[..if right.is_some() { 2 } else { 1 }];
            let obs = observation_plan_bytes(inputs, nan_policy);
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
            obs.saturating_add(x_bytes)
                .saturating_add(y_bytes)
                .saturating_add(values)
                .max(buffer_bytes::<f64>(n))
        }
        WindowRequest::Trailing { span, min_periods, center, metric, options } => {
            let window = span_rows(span);
            let forward = forward_padding(n, window, center);
            let padded = n + forward;
            match metric {
                WindowMetric::First | WindowMetric::Last => {
                    return gather_plan_bytes(
                        source,
                        window,
                        min_periods.0,
                        forward,
                        matches!(metric, WindowMetric::Last),
                        options,
                    );
                }
                WindowMetric::Count => {
                    let has_interior_null = if options.min_count == 0 || source.null_count() == 0 {
                        has_trailing_null(n, window, forward, min_periods.0.max(options.min_count))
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
                    return integer_output_structural_bytes(n, has_interior_null);
                }
                WindowMetric::Nunique => {
                    let observed = |row| classify_row(&[source], row, options.nan_policy) != KernelRow::Gap;
                    let mut saw_valid = false;
                    let mut has_interior_null = false;
                    for (actual, selected) in column_presence(source, window, forward)
                        .zip(PresenceRows::new(n, window, forward, observed))
                    {
                        let empty = selected.count == 0 && min_periods.0 == 0 && options.min_count <= 1;
                        let present = (empty || selected.count >= min_periods.0.max(options.min_count))
                            && (options.skipna || actual.count == actual.covered);
                        if present {
                            saw_valid = true;
                        } else if saw_valid {
                            has_interior_null = true;
                            break;
                        }
                    }
                    return nunique_structural_bytes(n, window, has_interior_null);
                }
                _ => {}
            }
            if request.borrowed_statistic_input(source).is_some() {
                return buffer_bytes::<f64>(n);
            }
            if let Some(reduction) = metric.reduction().filter(|_| !converted_pair(metric, source, other)) {
                let effective_min = min_periods.0.max(options.min_count);
                if let Some((src, rhs)) = dense_reduction_operands(metric, source, other) {
                    let minimum = metric.mathematical_minimum().max(effective_min);
                    let (batch_peak, metric_ws) =
                        dense_batch_and_ws_bytes(metric, src, rhs, forward, window, minimum);
                    return batch_peak.saturating_add(metric_ws);
                }
                return sliding_structural_bytes(reduction, source, other, window, forward, effective_min, n);
            }
            let right = other.filter(|r| metric.paired() && !std::ptr::eq(source, *r));
            let inputs = [source, right.unwrap_or(source)];
            let inputs = &inputs[..if right.is_some() { 2 } else { 1 }];
            let obs = observation_plan_bytes(inputs, request.effective_nan_policy());
            let x_bytes = if source.null_count() == 0 && forward == 0 && source.as_f64().is_some() {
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
            let work = obs
                .saturating_add(x_bytes)
                .saturating_add(y_bytes)
                .saturating_add(out_bytes)
                .saturating_add(metric_workspace_bytes(metric, padded, window, false));
            let minimum = metric.mathematical_minimum().max(min_periods.0.max(options.min_count));
            let val_bytes = if forward > 0 && has_trailing_null(n, window, forward, minimum) {
                validity_bytes(n)
            } else {
                0
            };
            let copy = if forward > 0 {
                out_bytes.saturating_add(val_bytes).saturating_add(vec_bytes::<f64>(n))
            } else {
                0
            };
            let publish = buffer_bytes::<f64>(n).saturating_add(val_bytes);
            work.max(copy).max(publish)
        }
    }
}

pub(super) fn request_retained_output_bytes(request: WindowRequest, source: &Column) -> u128 {
    let len = source.len();
    if len == 0 {
        return 0;
    }
    match request {
        WindowRequest::Trailing {
            span,
            min_periods,
            center,
            metric: metric @ (WindowMetric::First | WindowMetric::Last),
            options,
        } => {
            let window = span_rows(span);
            let forward = forward_padding(len, window, center);
            gather_plan_bytes(
                source,
                window,
                min_periods.0,
                forward,
                matches!(metric, WindowMetric::Last),
                options,
            )
        }
        WindowRequest::Trailing {
            span,
            min_periods,
            center,
            metric: WindowMetric::Count | WindowMetric::Nunique,
            options,
        } => {
            let window = span_rows(span);
            let forward = forward_padding(len, window, center);
            let trailing = has_trailing_null(len, window, forward, min_periods.0.max(options.min_count));
            integer_output_structural_bytes(len, trailing && source.null_count() == 0)
        }
        _ => buffer_bytes::<f64>(len),
    }
}

fn dense_without_scan(column: &Column) -> bool {
    column.dtype().is_float()
        && !column.validity().has_nulls()
        && column
            .known_input_fact()
            .is_none_or(|fact| fact <= volas_core::missing::InputFact::Finite)
}

fn guaranteed_dense(column: &Column) -> bool {
    !column.validity().has_nulls()
        && (!column.dtype().is_float()
            || column
                .known_input_fact()
                .is_some_and(|fact| fact <= volas_core::missing::InputFact::Finite))
}

fn converted_pair_types(metric: WindowMetric, source: &Column, other: Option<&Column>) -> bool {
    use volas_core::DType;
    let widen = |column: &Column| matches!(column.dtype(), DType::I32 | DType::F32 | DType::F64);
    metric.paired() && widen(source) && other.is_some_and(widen)
}

/// Non-scanning structural `(floor, quote)` bounds used for admission before operand reads.
/// `floor` is the guaranteed lower bound across all possible data values (used to decide
/// whether the operation definitely exceeds remaining budget); `quote` is the expected
/// peak for dense data (used in the refusal error when `floor > remaining`).
pub(super) fn request_admission_bounds(
    request: WindowRequest,
    source: &Column,
    other: Option<&Column>,
) -> (u128, u128) {
    use volas_core::DType;
    let n = source.len();
    if n == 0 {
        return (0, 0);
    }
    match request {
        WindowRequest::Ewm { metric, .. } => {
            let y_dense = other
                .filter(|_| metric.paired())
                .is_some_and(|col| col.as_f64().is_some() && dense_without_scan(col));
            if source.as_f64().is_some() && dense_without_scan(source) && (!metric.paired() || y_dense) {
                let bytes = buffer_bytes::<f64>(n);
                return (bytes, bytes);
            }
            let right = other.filter(|r| metric.paired() && !std::ptr::eq(source, *r));
            let x_bytes = if source.null_count() == 0 && source.as_f64().is_some() { 0 } else { vec_bytes::<f64>(n) };
            let y_bytes = right.map_or(0, |col| {
                if col.null_count() == 0 && col.as_f64().is_some() { 0 } else { vec_bytes::<f64>(n) }
            });
            let bytes = x_bytes
                .saturating_add(y_bytes)
                .saturating_add(vec_bytes::<f64>(n))
                .max(buffer_bytes::<f64>(n));
            (bytes, bytes)
        }
        WindowRequest::Trailing { span, min_periods, center, metric, options } => {
            let window = span_rows(span);
            let forward = forward_padding(n, window, center);
            let padded = n + forward;
            let effective_min = min_periods.0.max(options.min_count);
            match metric {
                WindowMetric::First | WindowMetric::Last => {
                    let trailing = has_trailing_null(n, window, forward, effective_min.max(1));
                    let floor = gather_output_bytes(source, trailing && guaranteed_dense(source), 0);
                    let quote = gather_output_bytes(source, trailing || source.null_count() > 0, 0);
                    return (floor, quote);
                }
                WindowMetric::Count => {
                    let trailing = has_trailing_null(n, window, forward, effective_min);
                    let floor = integer_output_structural_bytes(
                        n,
                        trailing && (options.min_count == 0 || source.null_count() == 0),
                    );
                    let quote = integer_output_structural_bytes(
                        n,
                        trailing || (options.min_count > 0 && source.null_count() > 0),
                    );
                    return (floor, quote);
                }
                WindowMetric::Nunique => {
                    let trailing = has_trailing_null(n, window, forward, effective_min);
                    let floor = nunique_structural_bytes(n, window, trailing && guaranteed_dense(source));
                    let quote = nunique_structural_bytes(n, window, trailing || source.null_count() > 0);
                    return (floor, quote);
                }
                _ => {}
            }
            if request.can_borrow_statistic(source) && dense_without_scan(source) {
                let bytes = buffer_bytes::<f64>(n);
                return (bytes, bytes);
            }
            if let Some(reduction) = metric.reduction() {
                let f32_sum = source.dtype() == DType::F32 && matches!(metric, WindowMetric::Sum);
                let right = if metric.paired() { other } else { Some(source) };
                let dense_pair = !f32_sum
                    && dense_without_scan(source)
                    && right.is_some_and(|r| std::ptr::eq(source, r) || dense_without_scan(r));
                if dense_pair {
                    let minimum = metric.mathematical_minimum().max(effective_min);
                    let (batch_peak, metric_ws) =
                        dense_batch_and_ws_bytes(metric, source, right.unwrap(), forward, window, minimum);
                    let quote = batch_peak.saturating_add(metric_ws);
                    let floor = if !metric.paired() && source.known_input_fact().is_none() {
                        quote.min(sliding_structural_bytes(reduction, source, other, window, forward, effective_min, n))
                    } else {
                        quote
                    };
                    return (floor, quote);
                }
                if !converted_pair_types(metric, source, other) {
                    let bytes = sliding_structural_bytes(reduction, source, other, window, forward, effective_min, n);
                    return (bytes, bytes);
                }
            }
            let right = other.filter(|r| metric.paired() && !std::ptr::eq(source, *r));
            let x_bytes = if source.null_count() == 0 && forward == 0 && source.as_f64().is_some() {
                0
            } else {
                vec_bytes::<f64>(padded)
            };
            let y_bytes = right.map_or(0, |col| {
                if col.null_count() == 0 && forward == 0 && col.as_f64().is_some() { 0 } else { vec_bytes::<f64>(padded) }
            });
            let out_bytes = vec_bytes::<f64>(padded);
            let work = x_bytes
                .saturating_add(y_bytes)
                .saturating_add(out_bytes)
                .saturating_add(metric_workspace_bytes(metric, padded, window, false));
            let bytes = work.max(buffer_bytes::<f64>(n));
            (bytes, bytes)
        }
    }
}

pub(super) fn request_admission_floor(
    request: WindowRequest,
    source: &Column,
    other: Option<&Column>,
) -> u128 {
    request_admission_bounds(request, source, other).0
}

/// Non-scanning lower bound on the retained output column bytes.
pub(super) fn request_retained_floor(request: WindowRequest, source: &Column) -> u128 {
    let len = source.len();
    if len == 0 {
        return 0;
    }
    match request {
        WindowRequest::Trailing {
            span,
            min_periods,
            center,
            metric: WindowMetric::First | WindowMetric::Last,
            options,
        } => {
            let window = span_rows(span);
            let forward = forward_padding(len, window, center);
            let trailing = has_trailing_null(len, window, forward, min_periods.0.max(options.min_count).max(1));
            gather_output_bytes(source, trailing && guaranteed_dense(source), 0)
        }
        _ => request_retained_output_bytes(request, source),
    }
}
