//! Execution routines for resolved [`WindowPlan`](super::WindowPlan) routes.

use crate::buf::{f64_column_from_admitted, missing_prefix_validity, ContiguousSlice};
use crate::missing::{classify_row, KernelRow, ObservationPlan};
use crate::{Clock, ObsCount};
use volas_core::materialization::{AdmittedVec, AllocSink};
use volas_core::{
    Buffer, Column, DType, Reduction, ReductionOptions, Result, Scalar, Validity, VolasError,
};
use volas_numeric::window::PairStatistic;
use volas_numeric::SpillBudget;

use super::super::sliding_reduction::{project, SlidingObservation, SlidingReduction};
use super::super::{ewm, moments, order, pair, EwmMetric};
use super::presence::{has_trailing_null, Samples};
use super::{span_rows, WindowMetric, WindowRequest};

fn ensure_publish_credit(
    sink: &mut AllocSink<'_, '_>,
    count: usize,
    needed: u128,
) -> Result<()> {
    if let Some(remaining) = sink.remaining_credit() {
        if needed > remaining {
            sink.extend_credit(count, needed - remaining)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_ewm_dense(
    x: &[f64],
    y: Option<&[f64]>,
    alpha: f64,
    adjust: bool,
    clock: Clock,
    min_periods: ObsCount,
    metric: EwmMetric,
    sink: &mut AllocSink<'_, '_>,
) -> Result<Column> {
    let n = x.len();
    let mut values = alloc_zeroed_f64(n, sink)?;
    ewm::ewm_into(
        x,
        y,
        alpha,
        adjust,
        clock == Clock::Observations,
        min_periods.0,
        metric,
        values.as_mut_slice(),
    )?;
    let missing = metric.first_present(min_periods.0, alpha).unwrap_or(n).min(n);
    let validity = missing_prefix_validity(n, missing, sink)?;
    f64_column_from_admitted(values, validity, sink)
}

pub(super) fn execute_borrowed_statistic(
    metric: WindowMetric,
    data: &[f64],
    window: usize,
    minimum: usize,
    spill: Option<&SpillBudget>,
    sink: &mut AllocSink<'_, '_>,
) -> Result<Column> {
    let n = data.len();
    let mut out = alloc_zeroed_f64(n, sink)?;
    if matches!(metric, WindowMetric::Skew | WindowMetric::Kurt) {
        if let Some(spill) = spill {
            metric.moment_values::<true>(
                data,
                window,
                minimum,
                out.as_mut_slice(),
                &mut [],
                &mut [],
                spill,
                sink,
            )?;
        } else {
            match metric.moment_values::<true>(
                data,
                window,
                minimum,
                out.as_mut_slice(),
                &mut [],
                &mut [],
                &crate::buf::INLINE_SPILL,
                sink,
            ) {
                Ok(()) => {}
                Err(VolasError::Memory(_)) => {
                    let owned = sink.admit_wide_spill()?;
                    metric.moment_values::<true>(
                        data,
                        window,
                        minimum,
                        out.as_mut_slice(),
                        &mut [],
                        &mut [],
                        &owned,
                        sink,
                    )?;
                }
                Err(err) => return Err(err),
            }
        }
    } else {
        metric.variance_values((n, |row| data[row]), window, minimum, out.as_mut_slice());
    }
    let missing = if minimum > window { n } else { minimum.saturating_sub(1) };
    let validity = missing_prefix_validity(n, missing, sink)?;
    f64_column_from_admitted(out, validity, sink)
}

pub(super) fn execute_general(
    request: WindowRequest,
    source: &Column,
    other: Option<&Column>,
    forward: usize,
    spill: Option<&SpillBudget>,
    sink: &mut AllocSink<'_, '_>,
) -> Result<Column> {
    let n = source.len();
    let (pair, policy) = match request {
        WindowRequest::Trailing { metric, .. } => (metric.paired(), request.effective_nan_policy()),
        WindowRequest::Ewm { metric, nan_policy, .. } => (metric.paired(), nan_policy),
    };
    let right = other.filter(|right| pair && !std::ptr::eq(source, *right));
    let inputs = [source, right.unwrap_or(source)];
    let inputs = &inputs[..if right.is_some() { 2 } else { 1 }];
    let rows = ObservationPlan::classify(0..n, sink, |row| classify_row(inputs, row, policy))?;
    let x = numeric_input(source, forward, &rows, sink)?;
    let y = right
        .map(|col| numeric_input(col, forward, &rows, sink))
        .transpose()?;
    let right_values: &[f64] = y.as_deref().unwrap_or(&x);
    match request {
        WindowRequest::Ewm { alpha, adjust, clock, min_periods, metric, .. } => {
            let mut values = alloc_zeroed_f64(n, sink)?;
            let validity = {
                let mut valid = sink.validity(n)?;
                ewm::evaluate(
                    &x,
                    right_values,
                    &rows,
                    alpha,
                    adjust,
                    clock,
                    min_periods.0,
                    metric,
                    values.as_mut_slice(),
                    &mut valid,
                )?;
                valid.finish()?
            };
            if let ContiguousSlice::Owned(vec) = x {
                sink.reclaim_scratch(vec)?;
            }
            if let Some(ContiguousSlice::Owned(vec)) = y {
                sink.reclaim_scratch(vec)?;
            }
            rows.reclaim_in(sink)?;
            ensure_publish_credit(sink, n, Buffer::<f64>::VEC_OWNER_BYTES as u128)?;
            f64_column_from_admitted(values, validity, sink)
        }
        WindowRequest::Trailing { span, min_periods, metric, options, .. } => {
            let window = span_rows(span);
            let options = ReductionOptions {
                min_count: min_periods.0.max(options.min_count),
                ..options
            };
            let mathematical = metric.mathematical_minimum();
            let minimum = mathematical.max(options.min_count);
            let mut output = alloc_zeroed_f64(x.len(), sink)?;
            metric.execute(
                &x,
                right_values,
                n,
                window,
                minimum,
                output.as_mut_slice(),
                spill,
                sink,
                false,
            )?;
            if let ContiguousSlice::Owned(vec) = x {
                sink.reclaim_scratch(vec)?;
            }
            if let Some(ContiguousSlice::Owned(vec)) = y {
                sink.reclaim_scratch(vec)?;
            }
            let validity = {
                let mut valid = sink.validity(n)?;
                let mut samples = Samples::default();
                let mut start = 0;
                let mut end = 0;
                for (row, value) in output.as_mut_slice().iter_mut().skip(forward).enumerate() {
                    let right = row + forward + 1;
                    let left = right.saturating_sub(window);
                    while end < right.min(n) {
                        samples.update(inputs, &rows, end, true);
                        end += 1;
                    }
                    while start < left {
                        samples.update(inputs, &rows, start, false);
                        start += 1;
                    }
                    let rank_gap = matches!(metric, WindowMetric::Rank { .. })
                        && rows.row(end - 1) == KernelRow::Gap;
                    let result = if rank_gap {
                        None
                    } else if let Some(special) = super::super::classify::float_special(
                        samples.present,
                        samples.gaps != 0,
                        samples.nans != 0 && !matches!(metric, WindowMetric::Rank { .. }),
                        options,
                        mathematical,
                    )? {
                        special
                    } else {
                        Some(samples.read(metric, *value))
                    };
                    if let Some(result) = result {
                        *value = result;
                    }
                    valid.push(result.is_some())?;
                }
                valid.finish()?
            };
            rows.reclaim_in(sink)?;
            let values = if forward == 0 {
                output
            } else {
                let mut values = sink.vec(n)?;
                values.try_extend_from_slice(&output.as_slice()[forward..forward + n], sink)?;
                sink.reclaim_scratch(output)?;
                values
            };
            ensure_publish_credit(sink, n, Buffer::<f64>::VEC_OWNER_BYTES as u128)?;
            f64_column_from_admitted(values, validity, sink)
        }
    }
}

pub(super) fn alloc_zeroed_f64(len: usize, sink: &mut AllocSink<'_, '_>) -> Result<AdmittedVec<f64>> {
    let mut values = sink.vec::<f64>(len)?;
    for _ in 0..len {
        values.try_push(0.0, sink)?;
    }
    Ok(values)
}

pub(super) fn converted_pair(metric: WindowMetric, source: &Column, other: Option<&Column>) -> bool {
    let widen = |column: &Column| matches!(column.dtype(), DType::I32 | DType::F32 | DType::F64);
    metric.paired()
        && widen(source)
        && other.is_some_and(widen)
        && dense_reduction_operands(metric, source, other).is_none()
}

pub(super) fn dense_reduction_operands<'a>(
    metric: WindowMetric,
    source: &'a Column,
    other: Option<&'a Column>,
) -> Option<(&'a Column, &'a Column)> {
    use crate::missing::is_dense_float;
    if source.dtype() == DType::F32 && matches!(metric, WindowMetric::Sum) {
        return None;
    }
    let right = if metric.paired() { other? } else { source };
    (is_dense_float(source) && (std::ptr::eq(source, right) || is_dense_float(right)))
        .then_some((source, right))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dense_reduction(
    metric: WindowMetric,
    source: &Column,
    right: &Column,
    forward: usize,
    window: usize,
    minimum: usize,
    spill: Option<&SpillBudget>,
    sink: &mut AllocSink<'_, '_>,
) -> Result<Column> {
    let n = source.len();
    if n == 0 {
        return Ok(Column::f64(Vec::new()));
    }
    let padded = n + forward;
    let minimum = metric.mathematical_minimum().max(minimum);
    let x = dense_input_from_sink(source, forward, sink)?;
    let y = (!std::ptr::eq(source, right))
        .then(|| dense_input_from_sink(right, forward, sink))
        .transpose()?;
    let right_values: &[f64] = y.as_deref().unwrap_or(&x);
    let mut out = alloc_zeroed_f64(padded, sink)?;
    metric.execute(
        &x,
        right_values,
        n,
        window,
        minimum,
        out.as_mut_slice(),
        spill,
        sink,
        forward == 0,
    )?;
    if let ContiguousSlice::Owned(x) = x {
        sink.reclaim_scratch(x)?;
    }
    if let Some(ContiguousSlice::Owned(y)) = y {
        sink.reclaim_scratch(y)?;
    }
    let validity = if forward == 0 {
        let missing = if minimum > window { n } else { minimum.saturating_sub(1) };
        missing_prefix_validity(n, missing, sink)?
    } else if has_trailing_null(n, window, forward, minimum) {
        let mut valid = sink.validity(n)?;
        for row in 0..n {
            let end = row + forward + 1;
            valid.push(end.min(n) - end.saturating_sub(window) >= minimum)?;
        }
        valid.finish()?
    } else {
        let missing = (0..n)
            .take_while(|&row| {
                let end = row + forward + 1;
                end.min(n) - end.saturating_sub(window) < minimum
            })
            .count();
        missing_prefix_validity(n, missing, sink)?
    };
    let values = if forward == 0 {
        out
    } else {
        let mut values = sink.vec::<f64>(n)?;
        values.try_extend_from_slice(&out.as_slice()[forward..forward + n], sink)?;
        sink.reclaim_scratch(out)?;
        values
    };
    ensure_publish_credit(sink, n, Buffer::<f64>::VEC_OWNER_BYTES as u128)?;
    let buffer = sink.buffer(values)?;
    Column::from_f64_buffer(buffer, validity)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sliding_values(
    source: &Column,
    other: Option<&Column>,
    forward: usize,
    window: usize,
    reduction: Reduction,
    options: ReductionOptions,
    spill: Option<&SpillBudget>,
    sink: &mut AllocSink<'_, '_>,
) -> Result<Column> {
    let n = source.len();
    if n == 0 {
        return Ok(Column::f64(Vec::new()));
    }
    let active = window.min(n);
    let needs_spill = reduction_needs_spill(reduction);
    let owned_spill = if needs_spill && spill.is_none() {
        Some(sink.admit_wide_spill()?)
    } else {
        None
    };
    let spill = spill
        .or(owned_spill.as_ref())
        .unwrap_or(&crate::buf::INLINE_SPILL);
    let mut state = SlidingReduction::new(
        reduction,
        options,
        source.dtype(),
        other.map(Column::dtype),
        active,
        sink,
        spill,
        Some(source),
    )?;
    let mut values = sink.vec(n)?;
    let mut saw_valid = false;
    let mut prefix_missing = 0usize;
    let mut words: Option<AdmittedVec<u64>> = None;
    let observation = |row| -> Result<SlidingObservation> {
        let left = source.numeric_scalar_at(row)?;
        Ok(if let Some(other) = other {
            SlidingObservation::Pair(left, other.numeric_scalar_at(row)?)
        } else {
            SlidingObservation::Single(left)
        })
    };
    let (mut start, mut end) = (0, 0);
    for row in 0..n {
        let right = row + forward + 1;
        let left = right.saturating_sub(window);
        while start < left && start < end {
            state.remove(start, observation(start)?, sink)?;
            start += 1;
        }
        while end < right.min(n) {
            state.insert(end, observation(end)?, sink)?;
            end += 1;
        }
        let value = state.current(sink)?;
        let valid = !matches!(value, Scalar::NA(_));
        values.try_push(if valid { project(value)? } else { 0.0 }, sink)?;
        if let Some(bits) = &mut words {
            if valid {
                bits.as_mut_slice()[row / 64] |= 1u64 << (row % 64);
            }
        } else if valid {
            saw_valid = true;
        } else if !saw_valid {
            prefix_missing += 1;
        } else {
            let word_count = n.div_ceil(64);
            let mut bits = sink.with_role("validity words").vec::<u64>(word_count)?;
            for _ in 0..word_count {
                bits.try_push(0u64, &mut sink.with_role("validity words"))?;
            }
            for prev in prefix_missing..row {
                bits.as_mut_slice()[prev / 64] |= 1u64 << (prev % 64);
            }
            words = Some(bits);
        }
    }
    state.reclaim_in(sink)?;
    drop(owned_spill);
    let header_needed = (Buffer::<f64>::VEC_OWNER_BYTES as u128)
        .saturating_add(if words.is_some() {
            Validity::OWNER_BYTES as u128
        } else {
            0
        });
    ensure_publish_credit(sink, n, header_needed)?;
    let validity = if let Some(bits) = words {
        Validity::from_admitted_words(bits, n, sink)?
    } else if prefix_missing == 0 {
        Validity::dense()
    } else {
        Validity::missing_prefix(n, prefix_missing)
    };
    f64_column_from_admitted(values, validity, sink)
}

pub(super) fn reduction_needs_spill(reduction: Reduction) -> bool {
    matches!(
        reduction,
        Reduction::Sum
            | Reduction::Mean
            | Reduction::Cov { .. }
            | Reduction::Corr
            | Reduction::Skew
            | Reduction::Kurt
    )
}

fn dense_input_from_sink<'a>(
    source: &'a Column,
    forward: usize,
    sink: &mut AllocSink<'_, '_>,
) -> Result<ContiguousSlice<'a>> {
    if forward == 0 {
        if let Some(data) = source.as_f64() {
            return Ok(ContiguousSlice::Borrowed(data));
        }
    }
    let rows = source.len() + forward;
    let mut values = sink.vec::<f64>(rows)?;
    if let Some(data) = source.as_f64() {
        values.try_extend_from_slice(data, sink)?;
    } else {
        for row in 0..source.len() {
            values.try_push(source.get_f64(row), sink)?;
        }
    }
    for _ in source.len()..rows {
        values.try_push(f64::NAN, sink)?;
    }
    Ok(ContiguousSlice::Owned(values))
}

fn numeric_input<'a>(
    col: &'a Column,
    forward: usize,
    rows: &ObservationPlan,
    sink: &mut AllocSink<'_, '_>,
) -> Result<ContiguousSlice<'a>> {
    if col.null_count() == 0 && forward == 0 {
        if let Some(values) = col.as_f64() {
            return Ok(ContiguousSlice::Borrowed(values));
        }
    }
    let len = col.len() + forward;
    let mut values = sink.vec(len)?;
    for i in 0..col.len() {
        let value = if rows.row(i) != KernelRow::Gap {
            col.get_f64(i)
        } else {
            f64::NAN
        };
        values.try_push(value, sink)?;
    }
    for _ in col.len()..len {
        values.try_push(f64::NAN, sink)?;
    }
    Ok(ContiguousSlice::Owned(values))
}

impl WindowMetric {
    pub(super) fn uses_spill_in_execute(self) -> bool {
        !matches!(
            self,
            Self::Var(_)
                | Self::Std(_)
                | Self::Sem(_)
                | Self::Count
                | Self::Nunique
                | Self::First
                | Self::Last
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute(
        self,
        x: &[f64],
        y: &[f64],
        labels: usize,
        window: usize,
        minimum: usize,
        out: &mut [f64],
        spill: Option<&SpillBudget>,
        sink: &mut AllocSink<'_, '_>,
        finite: bool,
    ) -> Result<()> {
        let rows = x.len();
        if matches!(self, Self::Var(_) | Self::Std(_) | Self::Sem(_)) {
            self.variance_values((rows, |row| x[row]), window, minimum, out);
            return Ok(());
        }
        let owned_budget = if spill.is_none() {
            Some(sink.admit_wide_spill()?)
        } else {
            None
        };
        let spill = spill.or(owned_budget.as_ref()).expect("spill budget");
        match self {
            Self::Sum => super::super::sum_into(x, window, minimum, out, spill)
                .map_err(|_| sink.over_budget_for_spill("window expansion scratch"))?,
            Self::Mean => super::super::mean_into(x, window, minimum, out, spill)
                .map_err(|_| sink.over_budget_for_spill("window expansion scratch"))?,
            Self::Var(_) | Self::Std(_) | Self::Sem(_) => {
                unreachable!("dispersion handled before spill admission")
            }
            Self::Median | Self::Quantile { .. } | Self::Rank { .. } | Self::Mode => {
                let storage =
                    order::Order::admitted(rows, window, matches!(self, Self::Mode), sink, spill)?;
                match self {
                    Self::Median => order::slide_into(
                        order::OrderMode::Plain,
                        x,
                        window,
                        minimum,
                        |tree, _| tree.median(),
                        out,
                        storage,
                        sink,
                    )?,
                    Self::Mode => order::slide_into(
                        order::OrderMode::Mode,
                        x,
                        window,
                        minimum,
                        |tree, _| tree.mode(),
                        out,
                        storage,
                        sink,
                    )?,
                    Self::Quantile { q, interpolation } => order::slide_into(
                        order::OrderMode::Plain,
                        x,
                        window,
                        minimum,
                        |tree, _| interpolation.project_sorted(tree.len(), q, |rank| tree.select(rank)),
                        out,
                        storage,
                        sink,
                    )?,
                    Self::Rank { method, ascending, pct } => order::slide_into(
                        order::OrderMode::Plain,
                        x,
                        window,
                        1,
                        |tree, i| {
                            super::super::rank_value(
                                tree,
                                x[i.min(labels.saturating_sub(1))],
                                method,
                                ascending,
                                pct,
                            )
                        },
                        out,
                        storage,
                        sink,
                    )?,
                    _ => unreachable!(),
                }
            }
            Self::Min | Self::Max => {
                let mut indices = sink.deque::<usize>(window.min(rows))?;
                super::super::extremum(
                    x,
                    window,
                    minimum,
                    matches!(self, Self::Min),
                    out,
                    &mut indices,
                    sink,
                )?;
            }
            Self::Skew | Self::Kurt => {
                let active = window.min(rows);
                if finite {
                    let mut normalized = alloc_zeroed_f64(active, sink)?;
                    self.moment_values::<true>(
                        x,
                        window,
                        minimum,
                        out,
                        &mut [],
                        normalized.as_mut_slice(),
                        spill,
                        sink,
                    )?;
                    sink.reclaim_scratch(normalized)?;
                } else {
                    let mut present = alloc_zeroed_f64(active, sink)?;
                    let mut normalized = alloc_zeroed_f64(active, sink)?;
                    self.moment_values::<false>(
                        x,
                        window,
                        minimum,
                        out,
                        present.as_mut_slice(),
                        normalized.as_mut_slice(),
                        spill,
                        sink,
                    )?;
                    sink.reclaim_scratch(present)?;
                    sink.reclaim_scratch(normalized)?;
                }
            }
            Self::Cov(_) | Self::Corr => {
                let capacity = window.min(rows);
                let statistic = match self {
                    Self::Cov(ddof) => PairStatistic::Covariance(ddof),
                    _ => PairStatistic::Correlation,
                };
                if finite {
                    pair::slide_into::<true>(x, y, window, minimum, statistic, out, &mut [], spill)
                        .map_err(|_| sink.over_budget_for_spill("window expansion scratch"))?;
                } else {
                    let mut present = sink.vec::<(f64, f64)>(capacity)?;
                    for _ in 0..capacity {
                        present.try_push((0.0, 0.0), sink)?;
                    }
                    pair::slide_into::<false>(
                        x,
                        y,
                        window,
                        minimum,
                        statistic,
                        out,
                        present.as_mut_slice(),
                        spill,
                    )
                    .map_err(|_| sink.over_budget_for_spill("window expansion scratch"))?;
                    sink.reclaim_scratch(present)?;
                }
            }
            Self::Dev => {
                let storage = order::DevStorage::admitted(rows, window, sink, spill)?;
                order::dev_into(x, window, minimum, out, storage, sink)?;
            }
            Self::Count | Self::Nunique | Self::First | Self::Last => {
                unreachable!("column-native window metric")
            }
        }
        Ok(())
    }

    fn variance_values(
        self,
        x: (usize, impl Fn(usize) -> f64),
        window: usize,
        minimum: usize,
        out: &mut [f64],
    ) {
        use volas_numeric::moments::Dispersion;
        let (ddof, kind) = match self {
            Self::Var(ddof) => (ddof, Dispersion::Variance),
            Self::Std(ddof) => (ddof, Dispersion::StandardDeviation),
            Self::Sem(ddof) => (ddof, Dispersion::StandardError),
            _ => unreachable!("variance metric"),
        };
        super::super::present_var(x, window, minimum, ddof, kind, out);
    }

    #[allow(clippy::too_many_arguments)]
    fn moment_values<const FINITE: bool>(
        self,
        x: &[f64],
        window: usize,
        minimum: usize,
        out: &mut [f64],
        present: &mut [f64],
        normalized: &mut [f64],
        spill: &SpillBudget,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<()> {
        match self {
            Self::Skew => {
                moments::slide_into::<false, FINITE>(x, window, minimum, out, present, normalized, spill)
            }
            Self::Kurt => {
                moments::slide_into::<true, FINITE>(x, window, minimum, out, present, normalized, spill)
            }
            _ => unreachable!("moment metric"),
        }
        .map_err(|_| sink.over_budget_for_spill("window expansion scratch"))
    }
}
