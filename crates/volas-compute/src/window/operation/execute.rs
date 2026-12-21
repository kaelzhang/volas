//! Funded execution routines for resolved [`WindowPlan`](super::WindowPlan) routes.

use crate::missing::{classify_row, FundedObservationPlan, KernelRow, ObservationPlan, ObservationPlanTokens};
use crate::{Clock, ObsCount};
use volas_core::materialization::{
    AdmittedVec, AllocPlan, AllocSink, BufferLayout, DequeLayout, FundedPlan, LayoutToken,
    ScratchGuard, ValidityLayout, VecLayout, WideSpillLayout,
};
use volas_core::{
    Column, DType, Reduction, ReductionOptions, Result, Scalar, Validity, VolasError,
};
use volas_numeric::window::PairStatistic;
use volas_numeric::SpillBudget;

use super::super::sliding_reduction::{project, SlidingObservation, SlidingReduction, SlidingTokens};
use super::super::{ewm, moments, order, pair, EwmMetric};
use super::presence::{LazyValidity, Samples};
use super::{span_rows, WindowMetric, WindowRequest};

#[derive(Clone, Copy, Debug)]
pub(super) enum MetricWorkspaceTokens {
    None,
    SpillOnly(LayoutToken<WideSpillLayout>),
    Extremum {
        spill: LayoutToken<WideSpillLayout>,
        deque: LayoutToken<DequeLayout<usize>>,
    },
    Order {
        spill: LayoutToken<WideSpillLayout>,
        order: order::OrderTokens,
    },
    Dev {
        spill: LayoutToken<WideSpillLayout>,
        dev: order::DevTokens,
    },
    Moments {
        spill: LayoutToken<WideSpillLayout>,
        present: Option<LayoutToken<VecLayout<f64>>>,
        normalized: LayoutToken<VecLayout<f64>>,
    },
    Pair {
        spill: LayoutToken<WideSpillLayout>,
        present: LayoutToken<VecLayout<(f64, f64)>>,
    },
}

impl MetricWorkspaceTokens {
    pub(super) fn plan_scratch(
        metric: WindowMetric,
        rows: usize,
        window: usize,
        finite: bool,
        plan: &mut AllocPlan,
    ) -> Result<Self> {
        let active = window.min(rows);
        Ok(match metric {
            WindowMetric::Var(_)
            | WindowMetric::Std(_)
            | WindowMetric::Sem(_)
            | WindowMetric::Count
            | WindowMetric::Nunique
            | WindowMetric::First
            | WindowMetric::Last => Self::None,
            WindowMetric::Min | WindowMetric::Max => Self::Extremum {
                spill: plan.scratch(WideSpillLayout::new())?,
                deque: plan.scratch(DequeLayout::<usize>::new(active))?,
            },
            WindowMetric::Median | WindowMetric::Quantile { .. } | WindowMetric::Rank { .. } => {
                Self::Order {
                    spill: plan.scratch(WideSpillLayout::new())?,
                    order: order::OrderTokens::plan_scratch(rows, window, false, plan)?,
                }
            }
            WindowMetric::Mode => Self::Order {
                spill: plan.scratch(WideSpillLayout::new())?,
                order: order::OrderTokens::plan_scratch(rows, window, true, plan)?,
            },
            WindowMetric::Dev => Self::Dev {
                spill: plan.scratch(WideSpillLayout::new())?,
                dev: order::DevTokens::plan_scratch(rows, window, plan)?,
            },
            WindowMetric::Skew | WindowMetric::Kurt => Self::Moments {
                spill: plan.scratch(WideSpillLayout::new())?,
                present: (!finite)
                    .then(|| plan.scratch(VecLayout::<f64>::new(active)))
                    .transpose()?,
                normalized: plan.scratch(VecLayout::<f64>::new(active))?,
            },
            WindowMetric::Cov(_) | WindowMetric::Corr if !finite => Self::Pair {
                spill: plan.scratch(WideSpillLayout::new())?,
                present: plan.scratch(VecLayout::<(f64, f64)>::new(active))?,
            },
            WindowMetric::Sum | WindowMetric::Mean | WindowMetric::Cov(_) | WindowMetric::Corr => {
                Self::SpillOnly(plan.scratch(WideSpillLayout::new())?)
            }
        })
    }

    pub(super) fn release_buffers(&self, plan: &mut AllocPlan) {
        match self {
            Self::None | Self::SpillOnly(_) => {}
            Self::Extremum { deque, .. } => plan.release_scratch(deque),
            Self::Order { order, .. } => order.release(plan),
            Self::Dev { dev, .. } => dev.release(plan),
            Self::Moments { present, normalized, .. } => {
                if let Some(present) = present {
                    plan.release_scratch(present);
                }
                plan.release_scratch(normalized);
            }
            Self::Pair { present, .. } => plan.release_scratch(present),
        }
    }

    pub(super) fn release_spill(&self, plan: &mut AllocPlan) {
        match self {
            Self::None => {}
            Self::SpillOnly(spill)
            | Self::Extremum { spill, .. }
            | Self::Order { spill, .. }
            | Self::Dev { spill, .. }
            | Self::Moments { spill, .. }
            | Self::Pair { spill, .. } => plan.release_scratch(spill),
        }
    }

    pub(super) fn release(&self, plan: &mut AllocPlan) {
        self.release_buffers(plan);
        self.release_spill(plan);
    }
}

fn ensure_spill<'s, 'f>(
    token: LayoutToken<WideSpillLayout>,
    funded: &'f FundedPlan<'_, '_>,
    shared_spill: &'s mut Option<ScratchGuard<'f, SpillBudget>>,
) -> Result<&'s SpillBudget> {
    if shared_spill.is_none() {
        *shared_spill = Some(funded.alloc_scratch(token)?);
    }
    Ok(shared_spill.as_deref().expect("spill just allocated"))
}

#[inline]
pub(super) fn missing_prefix_validity_inline(len: usize, missing: usize) -> Validity {
    if missing == 0 {
        Validity::dense()
    } else {
        Validity::missing_prefix(len, missing.min(len))
    }
}

enum BorrowedOrScratch<'a, 'f> {
    Borrowed(&'a [f64]),
    Scratch(ScratchGuard<'f, AdmittedVec<f64>>),
}

impl std::ops::Deref for BorrowedOrScratch<'_, '_> {
    type Target = [f64];

    fn deref(&self) -> &[f64] {
        match self {
            Self::Borrowed(slice) => slice,
            Self::Scratch(vec) => vec.as_slice(),
        }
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
    out_token: LayoutToken<BufferLayout<f64>>,
    funded: &FundedPlan<'_, '_>,
) -> Result<Column> {
    let n = x.len();
    let mut values = funded.alloc(out_token)?;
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
    Column::from_f64_buffer(values.finish()?, validity)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_borrowed_statistic(
    metric: WindowMetric,
    data: &[f64],
    window: usize,
    minimum: usize,
    out_token: LayoutToken<BufferLayout<f64>>,
    funded: &FundedPlan<'_, '_>,
    aux_sink: &mut AllocSink<'_, '_>,
) -> Result<Column> {
    let n = data.len();
    let mut out = funded.alloc(out_token)?;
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
            aux_sink,
        ) {
            Ok(()) => {}
            Err(VolasError::Memory(_)) => {
                let owned = aux_sink.admit_wide_spill()?;
                metric.moment_values::<true>(
                    data,
                    window,
                    minimum,
                    out.as_mut_slice(),
                    &mut [],
                    &mut [],
                    &owned,
                    aux_sink,
                )?;
            }
            Err(err) => return Err(err),
        }
    } else {
        metric.variance_values((n, |row| data[row]), window, minimum, out.as_mut_slice());
    }
    let missing = if minimum > window { n } else { minimum.saturating_sub(1) };
    let validity = missing_prefix_validity_inline(n, missing);
    Column::from_f64_buffer(out.finish()?, validity)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_ewm_general(
    request: WindowRequest,
    source: &Column,
    other: Option<&Column>,
    obs_tokens: ObservationPlanTokens,
    x_token: Option<LayoutToken<VecLayout<f64>>>,
    y_token: Option<LayoutToken<VecLayout<f64>>>,
    out_token: LayoutToken<BufferLayout<f64>>,
    funded: &FundedPlan<'_, '_>,
    aux_sink: &mut AllocSink<'_, '_>,
) -> Result<Column> {
    let WindowRequest::Ewm { alpha, adjust, clock, min_periods, metric, nan_policy } = request else {
        unreachable!("EwmGeneral requires Ewm request");
    };
    let n = source.len();
    let right = other.filter(|right| metric.paired() && !std::ptr::eq(source, *right));
    let inputs = [source, right.unwrap_or(source)];
    let inputs = &inputs[..if right.is_some() { 2 } else { 1 }];
    let mut values = funded.alloc(out_token)?;
    values.resize(n, 0.0);
    let mut prefix_missing = 0usize;
    let mut saw_valid = false;
    {
        let rows = ObservationPlan::classify_funded(0..n, obs_tokens, funded, aux_sink, |row| {
            classify_row(inputs, row, nan_policy)
        })?;
        let x = numeric_input_funded(source, 0, &rows, x_token, funded, aux_sink)?;
        let y = right
            .map(|col| numeric_input_funded(col, 0, &rows, y_token, funded, aux_sink))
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
    }
    let validity = missing_prefix_validity_inline(n, prefix_missing);
    Column::from_f64_buffer(values.finish()?, validity)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_general_trailing<'f>(
    request: WindowRequest,
    source: &Column,
    other: Option<&Column>,
    forward: usize,
    obs_tokens: ObservationPlanTokens,
    x_token: Option<LayoutToken<VecLayout<f64>>>,
    y_token: Option<LayoutToken<VecLayout<f64>>>,
    padded_out_token: Option<LayoutToken<VecLayout<f64>>>,
    workspace_tokens: MetricWorkspaceTokens,
    validity_token: Option<LayoutToken<ValidityLayout>>,
    out_token: LayoutToken<BufferLayout<f64>>,
    funded: &'f FundedPlan<'_, '_>,
    aux_sink: &mut AllocSink<'_, '_>,
    shared_spill: &mut Option<ScratchGuard<'f, SpillBudget>>,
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

    let rows = ObservationPlan::classify_funded(0..n, obs_tokens, funded, aux_sink, |row| {
        classify_row(inputs, row, policy)
    })?;

    if forward == 0 {
        let mut output = funded.alloc(out_token)?;
        output.resize(n, 0.0);
        {
            let x = numeric_input_funded(source, 0, &rows, x_token, funded, aux_sink)?;
            let y = right
                .map(|col| numeric_input_funded(col, 0, &rows, y_token, funded, aux_sink))
                .transpose()?;
            let right_values: &[f64] = y.as_deref().unwrap_or(&x);
            metric.execute_funded(
                &x,
                right_values,
                n,
                window,
                minimum,
                output.as_mut_slice(),
                workspace_tokens,
                funded,
                aux_sink,
                shared_spill,
                false,
            )?;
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
            validity_token,
            funded,
        )?;
        drop(rows);
        Column::from_f64_buffer(output.finish()?, validity)
    } else {
        let mut padded_out = funded.alloc_scratch(padded_out_token.expect("padded scratch token"))?;
        let padded = n + forward;
        for _ in 0..padded {
            padded_out.try_push(0.0, aux_sink)?;
        }
        {
            let x = numeric_input_funded(source, forward, &rows, x_token, funded, aux_sink)?;
            let y = right
                .map(|col| numeric_input_funded(col, forward, &rows, y_token, funded, aux_sink))
                .transpose()?;
            let right_values: &[f64] = y.as_deref().unwrap_or(&x);
            metric.execute_funded(
                &x,
                right_values,
                n,
                window,
                minimum,
                padded_out.as_mut_slice(),
                workspace_tokens,
                funded,
                aux_sink,
                shared_spill,
                false,
            )?;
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
            validity_token,
            funded,
        )?;
        drop(rows);
        let mut values = funded.alloc(out_token)?;
        values.extend_from_slice(&padded_out.as_slice()[forward..forward + n]);
        drop(padded_out);
        Column::from_f64_buffer(values.finish()?, validity)
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_general_validity(
    inputs: &[&Column],
    rows: &FundedObservationPlan<'_>,
    output: &mut [f64],
    forward: usize,
    window: usize,
    metric: WindowMetric,
    options: ReductionOptions,
    mathematical: usize,
    validity_token: Option<LayoutToken<ValidityLayout>>,
    funded: &FundedPlan<'_, '_>,
) -> Result<Validity> {
    let n = inputs[0].len();
    let mut valid = LazyValidity::new(n, validity_token);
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
        valid.push(result.is_some(), funded)?;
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
pub(super) fn execute_dense_reduction<'f>(
    metric: WindowMetric,
    source: &Column,
    right: &Column,
    forward: usize,
    window: usize,
    minimum: usize,
    x_token: Option<LayoutToken<VecLayout<f64>>>,
    y_token: Option<LayoutToken<VecLayout<f64>>>,
    padded_out_token: Option<LayoutToken<VecLayout<f64>>>,
    workspace_tokens: MetricWorkspaceTokens,
    validity_token: Option<LayoutToken<ValidityLayout>>,
    out_token: LayoutToken<BufferLayout<f64>>,
    funded: &'f FundedPlan<'_, '_>,
    aux_sink: &mut AllocSink<'_, '_>,
    shared_spill: &mut Option<ScratchGuard<'f, SpillBudget>>,
) -> Result<Column> {
    let n = source.len();
    if n == 0 {
        return Ok(Column::f64(Vec::new()));
    }
    let padded = n + forward;
    let minimum = metric.mathematical_minimum().max(minimum);
    if forward == 0 {
        let mut out = funded.alloc(out_token)?;
        out.resize(n, 0.0);
        {
            let x = dense_input_funded(source, 0, x_token, funded, aux_sink)?;
            let y = (!std::ptr::eq(source, right))
                .then(|| dense_input_funded(right, 0, y_token, funded, aux_sink))
                .transpose()?;
            let right_values: &[f64] = y.as_deref().unwrap_or(&x);
            metric.execute_funded(
                &x,
                right_values,
                n,
                window,
                minimum,
                out.as_mut_slice(),
                workspace_tokens,
                funded,
                aux_sink,
                shared_spill,
                true,
            )?;
        }
        let missing = if minimum > window { n } else { minimum.saturating_sub(1) };
        let validity = missing_prefix_validity_inline(n, missing);
        Column::from_f64_buffer(out.finish()?, validity)
    } else {
        let mut padded_out = funded.alloc_scratch(padded_out_token.expect("padded scratch token"))?;
        for _ in 0..padded {
            padded_out.try_push(0.0, aux_sink)?;
        }
        {
            let x = dense_input_funded(source, forward, x_token, funded, aux_sink)?;
            let y = (!std::ptr::eq(source, right))
                .then(|| dense_input_funded(right, forward, y_token, funded, aux_sink))
                .transpose()?;
            let right_values: &[f64] = y.as_deref().unwrap_or(&x);
            metric.execute_funded(
                &x,
                right_values,
                n,
                window,
                minimum,
                padded_out.as_mut_slice(),
                workspace_tokens,
                funded,
                aux_sink,
                shared_spill,
                false,
            )?;
        }
        let mut valid = LazyValidity::new(n, validity_token);
        for row in 0..n {
            let end = row + forward + 1;
            valid.push(end.min(n) - end.saturating_sub(window) >= minimum, funded)?;
        }
        let validity = valid.finish()?;
        let mut values = funded.alloc(out_token)?;
        values.extend_from_slice(&padded_out.as_slice()[forward..forward + n]);
        drop(padded_out);
        Column::from_f64_buffer(values.finish()?, validity)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_sliding_values<'f>(
    source: &Column,
    other: Option<&Column>,
    forward: usize,
    window: usize,
    reduction: Reduction,
    options: ReductionOptions,
    spill_token: Option<LayoutToken<WideSpillLayout>>,
    sliding_tokens: SlidingTokens,
    out_token: LayoutToken<BufferLayout<f64>>,
    validity_token: Option<LayoutToken<ValidityLayout>>,
    funded: &'f FundedPlan<'_, '_>,
    aux_sink: &mut AllocSink<'_, '_>,
    shared_spill: &mut Option<ScratchGuard<'f, SpillBudget>>,
) -> Result<Column> {
    let n = source.len();
    if n == 0 {
        return Ok(Column::f64(Vec::new()));
    }
    let active = window.min(n);
    let mut values = funded.alloc(out_token)?;
    let mut valid = LazyValidity::new(n, validity_token);
    {
        let spill: &SpillBudget = match spill_token {
            Some(tok) => ensure_spill(tok, funded, shared_spill)?,
            None => &crate::buf::INLINE_SPILL,
        };
        let mut state = SlidingReduction::new_funded(
            reduction,
            options,
            source.dtype(),
            other.map(Column::dtype),
            active,
            sliding_tokens,
            funded,
            aux_sink,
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
                state.remove(start, observation(start)?, aux_sink)?;
                start += 1;
            }
            while end < right.min(n) {
                state.insert(end, observation(end)?, aux_sink)?;
                end += 1;
            }
            let value = state.current(aux_sink)?;
            let is_valid = !matches!(value, Scalar::NA(_));
            values.push(if is_valid { project(value)? } else { 0.0 });
            valid.push(is_valid, funded)?;
        }
    }
    let validity = valid.finish()?;
    Column::from_f64_buffer(values.finish()?, validity)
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

fn dense_input_funded<'a, 'f>(
    source: &'a Column,
    forward: usize,
    token: Option<LayoutToken<VecLayout<f64>>>,
    funded: &'f FundedPlan<'_, '_>,
    aux_sink: &mut AllocSink<'_, '_>,
) -> Result<BorrowedOrScratch<'a, 'f>> {
    let Some(token) = token else {
        return Ok(BorrowedOrScratch::Borrowed(
            source.as_f64().expect("borrowed dense f64 input"),
        ));
    };
    let rows = source.len() + forward;
    let mut values = funded.alloc_scratch(token)?;
    if let Some(data) = source.as_f64() {
        values.try_extend_from_slice(data, aux_sink)?;
    } else {
        for row in 0..source.len() {
            values.try_push(source.get_f64(row), aux_sink)?;
        }
    }
    for _ in source.len()..rows {
        values.try_push(f64::NAN, aux_sink)?;
    }
    Ok(BorrowedOrScratch::Scratch(values))
}

fn numeric_input_funded<'a, 'f>(
    col: &'a Column,
    forward: usize,
    rows: &FundedObservationPlan<'_>,
    token: Option<LayoutToken<VecLayout<f64>>>,
    funded: &'f FundedPlan<'_, '_>,
    aux_sink: &mut AllocSink<'_, '_>,
) -> Result<BorrowedOrScratch<'a, 'f>> {
    let Some(token) = token else {
        return Ok(BorrowedOrScratch::Borrowed(
            col.as_f64().expect("borrowed f64 input"),
        ));
    };
    let len = col.len() + forward;
    let mut values = funded.alloc_scratch(token)?;
    for i in 0..col.len() {
        let value = if rows.row(i) != KernelRow::Gap {
            col.get_f64(i)
        } else {
            f64::NAN
        };
        values.try_push(value, aux_sink)?;
    }
    for _ in col.len()..len {
        values.try_push(f64::NAN, aux_sink)?;
    }
    Ok(BorrowedOrScratch::Scratch(values))
}

impl WindowMetric {
    #[allow(clippy::too_many_arguments)]
    fn execute_funded<'f>(
        self,
        x: &[f64],
        y: &[f64],
        labels: usize,
        window: usize,
        minimum: usize,
        out: &mut [f64],
        tokens: MetricWorkspaceTokens,
        funded: &'f FundedPlan<'_, '_>,
        aux_sink: &mut AllocSink<'_, '_>,
        shared_spill: &mut Option<ScratchGuard<'f, SpillBudget>>,
        finite: bool,
    ) -> Result<()> {
        let rows = x.len();
        match (self, tokens) {
            (Self::Var(_) | Self::Std(_) | Self::Sem(_), MetricWorkspaceTokens::None) => {
                self.variance_values((rows, |row| x[row]), window, minimum, out);
                Ok(())
            }
            (Self::Sum, MetricWorkspaceTokens::SpillOnly(spill_token)) => {
                let spill = ensure_spill(spill_token, funded, shared_spill)?;
                super::super::sum_into(x, window, minimum, out, spill)
                    .map_err(|_| aux_sink.over_budget_for_spill("window expansion scratch"))
            }
            (Self::Mean, MetricWorkspaceTokens::SpillOnly(spill_token)) => {
                let spill = ensure_spill(spill_token, funded, shared_spill)?;
                super::super::mean_into(x, window, minimum, out, spill)
                    .map_err(|_| aux_sink.over_budget_for_spill("window expansion scratch"))
            }
            (
                Self::Median | Self::Quantile { .. } | Self::Rank { .. } | Self::Mode,
                MetricWorkspaceTokens::Order { spill: spill_token, order: order_tokens },
            ) => {
                let spill = ensure_spill(spill_token, funded, shared_spill)?;
                let storage = order::Order::funded(order_tokens, funded, aux_sink, spill)?;
                match self {
                    Self::Median => order::slide_into(
                        order::OrderMode::Plain,
                        x,
                        window,
                        minimum,
                        |tree, _| tree.median(),
                        out,
                        storage,
                    ),
                    Self::Mode => order::slide_into(
                        order::OrderMode::Mode,
                        x,
                        window,
                        minimum,
                        |tree, _| tree.mode(),
                        out,
                        storage,
                    ),
                    Self::Quantile { q, interpolation } => order::slide_into(
                        order::OrderMode::Plain,
                        x,
                        window,
                        minimum,
                        |tree, _| interpolation.project_sorted(tree.len(), q, |rank| tree.select(rank)),
                        out,
                        storage,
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
                        storage,
                    ),
                    _ => unreachable!(),
                }
                Ok(())
            }
            (
                Self::Min | Self::Max,
                MetricWorkspaceTokens::Extremum { spill: spill_token, deque: deque_token },
            ) => {
                let _spill = ensure_spill(spill_token, funded, shared_spill)?;
                let mut indices = funded.alloc_scratch(deque_token)?;
                super::super::extremum(
                    x,
                    window,
                    minimum,
                    matches!(self, Self::Min),
                    out,
                    &mut indices,
                    aux_sink,
                )
            }
            (
                Self::Skew | Self::Kurt,
                MetricWorkspaceTokens::Moments {
                    spill: spill_token,
                    present: present_token,
                    normalized: normalized_token,
                },
            ) => {
                let spill = ensure_spill(spill_token, funded, shared_spill)?;
                let mut normalized = funded.alloc_scratch(normalized_token)?;
                let cap = normalized.capacity();
                for _ in 0..cap {
                    normalized.try_push(0.0, aux_sink)?;
                }
                if finite {
                    self.moment_values::<true>(
                        x,
                        window,
                        minimum,
                        out,
                        &mut [],
                        normalized.as_mut_slice(),
                        spill,
                        aux_sink,
                    )
                } else {
                    let mut present = funded.alloc_scratch(present_token.expect("present scratch"))?;
                    let cap = present.capacity();
                    for _ in 0..cap {
                        present.try_push(0.0, aux_sink)?;
                    }
                    self.moment_values::<false>(
                        x,
                        window,
                        minimum,
                        out,
                        present.as_mut_slice(),
                        normalized.as_mut_slice(),
                        spill,
                        aux_sink,
                    )
                }
            }
            (Self::Cov(ddof), MetricWorkspaceTokens::SpillOnly(spill_token)) => {
                let spill = ensure_spill(spill_token, funded, shared_spill)?;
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
                .map_err(|_| aux_sink.over_budget_for_spill("window expansion scratch"))
            }
            (Self::Corr, MetricWorkspaceTokens::SpillOnly(spill_token)) => {
                let spill = ensure_spill(spill_token, funded, shared_spill)?;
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
                .map_err(|_| aux_sink.over_budget_for_spill("window expansion scratch"))
            }
            (
                Self::Cov(_) | Self::Corr,
                MetricWorkspaceTokens::Pair { spill: spill_token, present: present_token },
            ) => {
                let spill = ensure_spill(spill_token, funded, shared_spill)?;
                let mut present = funded.alloc_scratch(present_token)?;
                let cap = present.capacity();
                for _ in 0..cap {
                    present.try_push((0.0, 0.0), aux_sink)?;
                }
                let statistic = match self {
                    Self::Cov(ddof) => PairStatistic::Covariance(ddof),
                    _ => PairStatistic::Correlation,
                };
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
                .map_err(|_| aux_sink.over_budget_for_spill("window expansion scratch"))
            }
            (Self::Dev, MetricWorkspaceTokens::Dev { spill: spill_token, dev: dev_tokens }) => {
                let spill = ensure_spill(spill_token, funded, shared_spill)?;
                let storage = order::DevStorage::funded(dev_tokens, funded, aux_sink, spill)?;
                order::dev_into(x, window, minimum, out, storage, aux_sink)
            }
            _ => unreachable!("mismatched metric and workspace tokens"),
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
        aux_sink: &AllocSink<'_, '_>,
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
        .map_err(|_| aux_sink.over_budget_for_spill("window expansion scratch"))
    }
}
