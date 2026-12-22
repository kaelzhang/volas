//! AR7 reservation-backed execution routines for resolved [`WindowPlan`](super::WindowPlan) routes.

use crate::buf::{
    drop_deque, drop_vec, dynamic_spill, f64_column_from_vec, ContiguousSlice, LazyValidity,
};
use crate::missing::{classify_row, KernelRow, ObservationPlan};
use crate::{Clock, ObsCount};
use volas_core::budget::{
    try_alloc_exact_deque, try_alloc_exact_vec, FundedValidityBuilder, MemoryReservation,
};
use volas_core::{
    Column, DType, Reduction, ReductionOptions, Result, Scalar, Validity, VolasError,
};
use volas_numeric::window::PairStatistic;
use volas_numeric::SpillBudget;

use super::super::sliding_reduction::{project, SlidingObservation, SlidingReduction};
use super::super::{ewm, moments, order, pair, EwmMetric};
use super::presence::Samples;
use super::{span_rows, WindowMetric, WindowRequest};

pub(super) fn metric_workspace_bytes(
    metric: WindowMetric,
    rows: usize,
    window: usize,
    finite: bool,
) -> Result<u128> {
    let active = window.min(rows) as u128;
    Ok(match metric {
        WindowMetric::Var(_)
        | WindowMetric::Std(_)
        | WindowMetric::Sem(_)
        | WindowMetric::Count
        | WindowMetric::Nunique
        | WindowMetric::First
        | WindowMetric::Last
        | WindowMetric::Sum
        | WindowMetric::Mean => 0,
        WindowMetric::Min | WindowMetric::Max => {
            active.saturating_mul(std::mem::size_of::<usize>() as u128)
        }
        WindowMetric::Median | WindowMetric::Quantile { .. } | WindowMetric::Rank { .. } => {
            order::order_workspace_bytes(rows, window, false)?
        }
        WindowMetric::Mode => order::order_workspace_bytes(rows, window, true)?,
        WindowMetric::Dev => order::dev_workspace_bytes(rows, window)?,
        WindowMetric::Skew | WindowMetric::Kurt => {
            let one = active.saturating_mul(std::mem::size_of::<f64>() as u128);
            if finite { one } else { one.saturating_mul(2) }
        }
        WindowMetric::Cov(_) | WindowMetric::Corr if !finite => {
            active.saturating_mul(std::mem::size_of::<(f64, f64)>() as u128)
        }
        WindowMetric::Cov(_) | WindowMetric::Corr => 0,
    })
}

fn ensure_spill<'s>(
    res: &MemoryReservation,
    shared_spill: &'s mut Option<SpillBudget>,
) -> Result<&'s SpillBudget> {
    if shared_spill.is_none() {
        *shared_spill = Some(dynamic_spill(res, "window expansion scratch")?);
    }
    Ok(shared_spill.as_ref().expect("spill just created"))
}

#[inline]
pub(super) fn missing_prefix_validity_inline(len: usize, missing: usize) -> Validity {
    if missing == 0 {
        Validity::dense()
    } else {
        Validity::missing_prefix(len, missing.min(len))
    }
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
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<Column> {
    let n = x.len();
    let mut values = try_alloc_exact_vec::<f64>(n, res, role)?;
    values.resize(n, 0.0);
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
    let validity = missing_prefix_validity_inline(n, missing);
    f64_column_from_vec(values, validity, res, role)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_borrowed_statistic(
    metric: WindowMetric,
    data: &[f64],
    window: usize,
    minimum: usize,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<Column> {
    let n = data.len();
    let mut out = try_alloc_exact_vec::<f64>(n, res, role)?;
    out.resize(n, 0.0);
    if matches!(metric, WindowMetric::Skew | WindowMetric::Kurt) {
        match metric.moment_values::<true>(
            data,
            window,
            minimum,
            out.as_mut_slice(),
            &mut [],
            &mut [],
            &crate::buf::INLINE_SPILL,
            res,
        ) {
            Ok(()) => {}
            Err(VolasError::Memory(_)) => {
                let owned = dynamic_spill(res, "window expansion scratch")?;
                metric.moment_values::<true>(
                    data,
                    window,
                    minimum,
                    out.as_mut_slice(),
                    &mut [],
                    &mut [],
                    &owned,
                    res,
                )?;
            }
            Err(err) => return Err(err),
        }
    } else {
        metric.variance_values((n, |row| data[row]), window, minimum, out.as_mut_slice());
    }
    let missing = if minimum > window { n } else { minimum.saturating_sub(1) };
    let validity = missing_prefix_validity_inline(n, missing);
    f64_column_from_vec(out, validity, res, role)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_ewm_general(
    request: WindowRequest,
    source: &Column,
    other: Option<&Column>,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<Column> {
    let WindowRequest::Ewm { alpha, adjust, clock, min_periods, metric, nan_policy } = request else {
        unreachable!("EwmGeneral requires Ewm request");
    };
    let n = source.len();
    let right = other.filter(|right| metric.paired() && !std::ptr::eq(source, *right));
    let inputs = [source, right.unwrap_or(source)];
    let inputs = &inputs[..if right.is_some() { 2 } else { 1 }];
    let mut values = try_alloc_exact_vec::<f64>(n, res, role)?;
    values.resize(n, 0.0);
    let mut prefix_missing = 0usize;
    let mut saw_valid = false;
    {
        let rows = ObservationPlan::classify(0..n, res, |row| {
            classify_row(inputs, row, nan_policy)
        })?;
        let x = numeric_input_funded(source, 0, &rows, res, role)?;
        let y = right
            .map(|col| numeric_input_funded(col, 0, &rows, res, role))
            .transpose()?;
        let right_values: &[f64] = y.as_deref().unwrap_or(&x);
        ewm::evaluate(
            &x,
            right_values,
            |row| rows.row(row),
            alpha,
            adjust,
            clock,
            min_periods.0,
            metric,
            values.as_mut_slice(),
            |is_valid| {
                if is_valid {
                    saw_valid = true;
                } else if !saw_valid {
                    prefix_missing += 1;
                }
            },
        )?;
        if let Some(y) = y {
            y.drop_in(res);
        }
        x.drop_in(res);
        rows.drop_in(res);
    }
    let validity = missing_prefix_validity_inline(n, prefix_missing);
    f64_column_from_vec(values, validity, res, role)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_general_trailing(
    request: WindowRequest,
    source: &Column,
    other: Option<&Column>,
    forward: usize,
    res: &mut MemoryReservation,
    role: &'static str,
    shared_spill: &mut Option<SpillBudget>,
) -> Result<Column> {
    let WindowRequest::Trailing { span, min_periods, metric, options, .. } = request else {
        unreachable!("GeneralTrailing requires Trailing request");
    };
    let n = source.len();
    let policy = request.effective_nan_policy();
    let right = other.filter(|right| metric.paired() && !std::ptr::eq(source, *right));
    let inputs = [source, right.unwrap_or(source)];
    let inputs = &inputs[..if right.is_some() { 2 } else { 1 }];
    let window = span_rows(span);
    let options = ReductionOptions {
        min_count: min_periods.0.max(options.min_count),
        ..options
    };
    let mathematical = metric.mathematical_minimum();
    let minimum = mathematical.max(options.min_count);

    let rows = ObservationPlan::classify(0..n, res, |row| {
        classify_row(inputs, row, policy)
    })?;

    if forward == 0 {
        let mut output = try_alloc_exact_vec::<f64>(n, res, role)?;
        output.resize(n, 0.0);
        {
            let x = numeric_input_funded(source, 0, &rows, res, role)?;
            let y = right
                .map(|col| numeric_input_funded(col, 0, &rows, res, role))
                .transpose()?;
            let right_values: &[f64] = y.as_deref().unwrap_or(&x);
            metric.execute_funded(
                &x,
                right_values,
                n,
                window,
                minimum,
                output.as_mut_slice(),
                res,
                shared_spill,
                false,
            )?;
            if let Some(y) = y {
                y.drop_in(res);
            }
            x.drop_in(res);
        }
        let validity = finish_general_validity(
            inputs,
            &rows,
            output.as_mut_slice(),
            0,
            window,
            metric,
            options,
            mathematical,
            res,
        )?;
        rows.drop_in(res);
        f64_column_from_vec(output, validity, res, role)
    } else {
        let padded = n + forward;
        let mut padded_out = try_alloc_exact_vec::<f64>(padded, res, role)?;
        padded_out.resize(padded, 0.0);
        {
            let x = numeric_input_funded(source, forward, &rows, res, role)?;
            let y = right
                .map(|col| numeric_input_funded(col, forward, &rows, res, role))
                .transpose()?;
            let right_values: &[f64] = y.as_deref().unwrap_or(&x);
            metric.execute_funded(
                &x,
                right_values,
                n,
                window,
                minimum,
                padded_out.as_mut_slice(),
                res,
                shared_spill,
                false,
            )?;
            if let Some(y) = y {
                y.drop_in(res);
            }
            x.drop_in(res);
        }
        let validity = finish_general_validity(
            inputs,
            &rows,
            padded_out.as_mut_slice(),
            forward,
            window,
            metric,
            options,
            mathematical,
            res,
        )?;
        rows.drop_in(res);
        let mut values = try_alloc_exact_vec::<f64>(n, res, role)?;
        values.extend_from_slice(&padded_out[forward..forward + n]);
        drop_vec(padded_out, res);
        f64_column_from_vec(values, validity, res, role)
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_general_validity(
    inputs: &[&Column],
    rows: &ObservationPlan,
    output: &mut [f64],
    forward: usize,
    window: usize,
    metric: WindowMetric,
    options: ReductionOptions,
    mathematical: usize,
    res: &mut MemoryReservation,
) -> Result<Validity> {
    let n = inputs[0].len();
    let mut valid = FundedValidityBuilder::new(n, res);
    let mut samples = Samples::default();
    let mut start = 0;
    let mut end = 0;
    for (row, value) in output.iter_mut().skip(forward).enumerate() {
        let right = row + forward + 1;
        let left = right.saturating_sub(window);
        while end < right.min(n) {
            samples.update(inputs, rows.row(end), end, true);
            end += 1;
        }
        while start < left {
            samples.update(inputs, rows.row(start), start, false);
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
    valid.finish()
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
pub(super) fn execute_dense_reduction(
    metric: WindowMetric,
    source: &Column,
    right: &Column,
    window: usize,
    minimum: usize,
    res: &mut MemoryReservation,
    role: &'static str,
    shared_spill: &mut Option<SpillBudget>,
) -> Result<Column> {
    let n = source.len();
    if n == 0 {
        return Ok(Column::f64(Vec::new()));
    }
    let minimum = metric.mathematical_minimum().max(minimum);
    let mut out = try_alloc_exact_vec::<f64>(n, res, role)?;
    out.resize(n, 0.0);
    {
        let x = dense_input_funded(source, res, role)?;
        let y = (!std::ptr::eq(source, right))
            .then(|| dense_input_funded(right, res, role))
            .transpose()?;
        let right_values: &[f64] = y.as_deref().unwrap_or(&x);
        metric.execute_funded(
            &x,
            right_values,
            n,
            window,
            minimum,
            out.as_mut_slice(),
            res,
            shared_spill,
            true,
        )?;
        if let Some(y) = y {
            y.drop_in(res);
        }
        x.drop_in(res);
    }
    let missing = if minimum > window { n } else { minimum.saturating_sub(1) };
    let validity = missing_prefix_validity_inline(n, missing);
    f64_column_from_vec(out, validity, res, role)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_sliding_values(
    source: &Column,
    other: Option<&Column>,
    forward: usize,
    window: usize,
    reduction: Reduction,
    options: ReductionOptions,
    res: &mut MemoryReservation,
    role: &'static str,
    shared_spill: &mut Option<SpillBudget>,
) -> Result<Column> {
    let n = source.len();
    if n == 0 {
        return Ok(Column::f64(Vec::new()));
    }
    let active = window.min(n);
    let mut values = try_alloc_exact_vec::<f64>(n, res, role)?;
    let mut valid = LazyValidity::new(n);
    {
        let spill: &SpillBudget = if reduction_needs_spill(reduction) {
            ensure_spill(res, shared_spill)?
        } else {
            &crate::buf::INLINE_SPILL
        };
        let mut state = SlidingReduction::try_new(
            reduction,
            options,
            source.dtype(),
            other.map(Column::dtype),
            active,
            res,
            spill,
            Some(source),
        )?;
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
                state.remove(start, observation(start)?, res)?;
                start += 1;
            }
            while end < right.min(n) {
                state.insert(end, observation(end)?, res)?;
                end += 1;
            }
            let value = state.current(res)?;
            let is_valid = !matches!(value, Scalar::NA(_));
            values.push(if is_valid { project(value)? } else { 0.0 });
            valid.push(is_valid, res)?;
        }
        state.drop_in(res);
    }
    let validity = valid.finish(res)?;
    f64_column_from_vec(values, validity, res, role)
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

fn dense_input_funded<'a>(
    source: &'a Column,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<ContiguousSlice<'a>> {
    if let Some(data) = source.as_f64() {
        return Ok(ContiguousSlice::Borrowed(data));
    }
    let rows = source.len();
    let mut values = try_alloc_exact_vec::<f64>(rows, res, role)?;
    for row in 0..rows {
        values.push(source.get_f64(row));
    }
    Ok(ContiguousSlice::Owned(values))
}

fn numeric_input_funded<'a>(
    col: &'a Column,
    forward: usize,
    rows: &ObservationPlan,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<ContiguousSlice<'a>> {
    if forward == 0 && col.null_count() == 0 {
        if let Some(data) = col.as_f64() {
            return Ok(ContiguousSlice::Borrowed(data));
        }
    }
    let len = col.len() + forward;
    let mut values = try_alloc_exact_vec::<f64>(len, res, role)?;
    for i in 0..col.len() {
        let value = if rows.row(i) != KernelRow::Gap {
            col.get_f64(i)
        } else {
            f64::NAN
        };
        values.push(value);
    }
    values.resize(len, f64::NAN);
    Ok(ContiguousSlice::Owned(values))
}

impl WindowMetric {
    #[allow(clippy::too_many_arguments)]
    fn execute_funded(
        self,
        x: &[f64],
        y: &[f64],
        labels: usize,
        window: usize,
        minimum: usize,
        out: &mut [f64],
        res: &mut MemoryReservation,
        shared_spill: &mut Option<SpillBudget>,
        finite: bool,
    ) -> Result<()> {
        let rows = x.len();
        let active = window.min(rows);
        match self {
            Self::Var(ddof) | Self::Std(ddof) | Self::Sem(ddof) => {
                if (2..=256).contains(&window)
                    && window <= rows
                    && minimum == window
                    && window > ddof
                    && x.iter().all(|v| v.is_finite())
                {
                    use volas_numeric::moments::{rolling_dispersion_slice, Dispersion};
                    let kind = match self {
                        Self::Var(_) => Dispersion::Variance,
                        Self::Std(_) => Dispersion::StandardDeviation,
                        Self::Sem(_) => Dispersion::StandardError,
                        _ => unreachable!(),
                    };
                    out[..window - 1].fill(f64::NAN);
                    rolling_dispersion_slice(x, window, ddof, kind, out);
                } else {
                    self.variance_values((rows, |row| x[row]), window, minimum, out);
                }
                Ok(())
            }
            Self::Sum => {
                let spill = ensure_spill(res, shared_spill)?;
                super::super::sum_into(x, window, minimum, out, spill)
                    .map_err(|_| res.spill_refusal_error("window expansion scratch"))
            }
            Self::Mean => {
                let spill = ensure_spill(res, shared_spill)?;
                super::super::mean_into(x, window, minimum, out, spill)
                    .map_err(|_| res.spill_refusal_error("window expansion scratch"))
            }
            Self::Median | Self::Quantile { .. } | Self::Rank { .. } | Self::Mode => {
                let is_mode = matches!(self, Self::Mode);
                if order::uses_small_sorted(rows, window, is_mode) {
                    return match self {
                        Self::Median => order::small_sorted_slide_into(
                            x,
                            window,
                            minimum,
                            |sorted, _| order::sorted_median(sorted),
                            out,
                            res,
                        ),
                        Self::Quantile { q, interpolation } => order::small_sorted_slide_into(
                            x,
                            window,
                            minimum,
                            |sorted, _| {
                                interpolation.project_sorted(sorted.len(), q, |rank| sorted[rank])
                            },
                            out,
                            res,
                        ),
                        Self::Rank { method, ascending, pct } => order::small_sorted_slide_into(
                            x,
                            window,
                            1,
                            |sorted, i| {
                                super::super::rank_value_sorted(
                                    sorted,
                                    x[i.min(labels.saturating_sub(1))],
                                    method,
                                    ascending,
                                    pct,
                                )
                            },
                            out,
                            res,
                        ),
                        _ => unreachable!("uses_small_sorted excludes Mode"),
                    };
                }
                let mut storage = order::Order::try_new(
                    rows,
                    window,
                    is_mode,
                    res,
                    &crate::buf::INLINE_SPILL,
                )?;
                match self {
                    Self::Median => order::slide_into(
                        order::OrderMode::Plain,
                        x,
                        window,
                        minimum,
                        |tree, _| tree.median(),
                        out,
                        &mut storage,
                    ),
                    Self::Mode => order::slide_into(
                        order::OrderMode::Mode,
                        x,
                        window,
                        minimum,
                        |tree, _| tree.mode(),
                        out,
                        &mut storage,
                    ),
                    Self::Quantile { q, interpolation } => order::slide_into(
                        order::OrderMode::Plain,
                        x,
                        window,
                        minimum,
                        |tree, _| interpolation.project_sorted(tree.len(), q, |rank| tree.select(rank)),
                        out,
                        &mut storage,
                    ),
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
                        &mut storage,
                    ),
                    _ => unreachable!(),
                }
                storage.drop_in(res);
                Ok(())
            }
            Self::Min | Self::Max => {
                let mut indices =
                    try_alloc_exact_deque::<usize>(active, res, "window extremum deque")?;
                let result = super::super::extremum(
                    x,
                    window,
                    minimum,
                    matches!(self, Self::Min),
                    out,
                    &mut indices,
                    res,
                );
                drop_deque(indices, res);
                result
            }
            Self::Skew | Self::Kurt => {
                let spill = ensure_spill(res, shared_spill)?;
                let mut normalized =
                    try_alloc_exact_vec::<f64>(active, res, "window moment scratch")?;
                normalized.resize(active, 0.0);
                let result = if finite {
                    self.moment_values::<true>(
                        x,
                        window,
                        minimum,
                        out,
                        &mut [],
                        normalized.as_mut_slice(),
                        spill,
                        res,
                    )
                } else {
                    let mut present =
                        try_alloc_exact_vec::<f64>(active, res, "window moment scratch")?;
                    present.resize(active, 0.0);
                    let r = self.moment_values::<false>(
                        x,
                        window,
                        minimum,
                        out,
                        present.as_mut_slice(),
                        normalized.as_mut_slice(),
                        spill,
                        res,
                    );
                    drop_vec(present, res);
                    r
                };
                drop_vec(normalized, res);
                result
            }
            Self::Cov(ddof) if finite => {
                let spill = ensure_spill(res, shared_spill)?;
                pair::slide_into::<true>(
                    x,
                    y,
                    window,
                    minimum,
                    PairStatistic::Covariance(ddof),
                    out,
                    &mut [],
                    spill,
                )
                .map_err(|_| res.spill_refusal_error("window expansion scratch"))
            }
            Self::Corr if finite => {
                let spill = ensure_spill(res, shared_spill)?;
                pair::slide_into::<true>(
                    x,
                    y,
                    window,
                    minimum,
                    PairStatistic::Correlation,
                    out,
                    &mut [],
                    spill,
                )
                .map_err(|_| res.spill_refusal_error("window expansion scratch"))
            }
            Self::Cov(_) | Self::Corr => {
                let spill = ensure_spill(res, shared_spill)?;
                let mut present =
                    try_alloc_exact_vec::<(f64, f64)>(active, res, "window pair scratch")?;
                present.resize(active, (0.0, 0.0));
                let statistic = match self {
                    Self::Cov(ddof) => PairStatistic::Covariance(ddof),
                    _ => PairStatistic::Correlation,
                };
                let result = pair::slide_into::<false>(
                    x,
                    y,
                    window,
                    minimum,
                    statistic,
                    out,
                    present.as_mut_slice(),
                    spill,
                )
                .map_err(|_| res.spill_refusal_error("window expansion scratch"));
                drop_vec(present, res);
                result
            }
            Self::Dev => {
                let spill = ensure_spill(res, shared_spill)?;
                let mut storage = order::DevStorage::try_new(rows, window, res, spill)?;
                let result = order::dev_into(x, window, minimum, out, &mut storage, res);
                storage.drop_in(res);
                result
            }
            Self::Count | Self::Nunique | Self::First | Self::Last => {
                unreachable!("native metric dispatched to numeric executor")
            }
        }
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
        res: &MemoryReservation,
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
        .map_err(|_| res.spill_refusal_error("window expansion scratch"))
    }
}
