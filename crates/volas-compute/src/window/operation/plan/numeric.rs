//! Numeric and scratch-backed window routes (`EwmGeneral`, `DenseReduction`,
//! `SlidingReduction`, `GeneralTrailing`).

use volas_core::materialization::{
    AllocPlan, AllocSink, BufferLayout, FundedPlan, ScratchGuard, VecLayout, WideSpillLayout,
};
use volas_core::{Column, NanPolicy, Reduction, ReductionOptions, Result};
use volas_numeric::SpillBudget;

use crate::missing::{classify_row, ObservationPlan};
use super::super::super::sliding_reduction::SlidingTokens;
use super::super::execute::{
    execute_dense_reduction, execute_ewm_general, execute_general_trailing,
    execute_sliding_values, reduction_needs_spill, MetricWorkspaceTokens,
};
use super::super::presence::plan_possible_validity;
use super::WindowRoute;
use super::super::{WindowMetric, WindowRequest};

pub(super) fn plan_ewm_general<'a>(
    source: &'a Column,
    other: Option<&'a Column>,
    paired: bool,
    nan_policy: NanPolicy,
) -> Result<(WindowRoute<'a>, AllocPlan)> {
    let n = source.len();
    let right = other.filter(|r| paired && !std::ptr::eq(source, *r));
    let inputs = [source, right.unwrap_or(source)];
    let inputs = &inputs[..if right.is_some() { 2 } else { 1 }];
    let mut plan = AllocPlan::empty();
    let out_token = plan.output(BufferLayout::<f64>::new(n))?;
    let obs_tokens = ObservationPlan::plan_scratch(0..n, &mut plan, |row| {
        classify_row(inputs, row, nan_policy)
    })?;
    let x_token = (!(source.null_count() == 0 && source.as_f64().is_some()))
        .then(|| plan.scratch(VecLayout::<f64>::new(n)))
        .transpose()?;
    let y_token = right
        .filter(|col| !(col.null_count() == 0 && col.as_f64().is_some()))
        .map(|_| plan.scratch(VecLayout::<f64>::new(n)))
        .transpose()?;
    obs_tokens.release(&mut plan);
    if let Some(tok) = &x_token {
        plan.release_scratch(tok);
    }
    if let Some(tok) = &y_token {
        plan.release_scratch(tok);
    }
    Ok((
        WindowRoute::EwmGeneral {
            obs_tokens,
            x_token,
            y_token,
            out_token,
        },
        plan,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn plan_dense_reduction<'a>(
    metric: WindowMetric,
    source: &'a Column,
    right: &'a Column,
    window: usize,
    forward: usize,
    minimum: usize,
) -> Result<(WindowRoute<'a>, AllocPlan)> {
    let n = source.len();
    let padded = n + forward;
    let mut plan = AllocPlan::empty();
    let (out_token, padded_out_token, x_token, y_token, workspace_tokens, validity_token) =
        if forward == 0 {
            let out_token = plan.output(BufferLayout::<f64>::new(n))?;
            let x_token = source
                .as_f64()
                .is_none()
                .then(|| plan.scratch(VecLayout::<f64>::new(padded)))
                .transpose()?;
            let y_token = (!std::ptr::eq(source, right) && right.as_f64().is_none())
                .then(|| plan.scratch(VecLayout::<f64>::new(padded)))
                .transpose()?;
            let workspace_tokens =
                MetricWorkspaceTokens::plan_scratch(metric, padded, window, true, &mut plan)?;
            if let Some(tok) = &x_token {
                plan.release_scratch(tok);
            }
            if let Some(tok) = &y_token {
                plan.release_scratch(tok);
            }
            workspace_tokens.release(&mut plan);
            (out_token, None, x_token, y_token, workspace_tokens, None)
        } else {
            let padded_out_token = plan.scratch(VecLayout::<f64>::new(padded))?;
            let x_token = Some(plan.scratch(VecLayout::<f64>::new(padded))?);
            let y_token = (!std::ptr::eq(source, right))
                .then(|| plan.scratch(VecLayout::<f64>::new(padded)))
                .transpose()?;
            let workspace_tokens =
                MetricWorkspaceTokens::plan_scratch(metric, padded, window, false, &mut plan)?;
            if let Some(tok) = &x_token {
                plan.release_scratch(tok);
            }
            if let Some(tok) = &y_token {
                plan.release_scratch(tok);
            }
            workspace_tokens.release_buffers(&mut plan);
            let validity_token = plan_possible_validity(
                &mut plan,
                n,
                window,
                forward,
                minimum,
                source,
                Some(right),
            )?;
            let out_token = plan.output(BufferLayout::<f64>::new(n))?;
            plan.release_scratch(&padded_out_token);
            workspace_tokens.release_spill(&mut plan);
            (
                out_token,
                Some(padded_out_token),
                x_token,
                y_token,
                workspace_tokens,
                validity_token,
            )
        };
    Ok((
        WindowRoute::DenseReduction {
            right,
            window,
            forward,
            minimum,
            x_token,
            y_token,
            padded_out_token,
            workspace_tokens,
            validity_token,
            out_token,
        },
        plan,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn plan_sliding_reduction<'a>(
    reduction: Reduction,
    source: &'a Column,
    other: Option<&'a Column>,
    window: usize,
    forward: usize,
    effective_min: usize,
    _options: ReductionOptions,
) -> Result<(WindowRoute<'a>, AllocPlan)> {
    let n = source.len();
    let active = window.min(n);
    let required_min = reduction.minimum_observations().max(effective_min);
    let mut plan = AllocPlan::empty();
    let out_token = plan.output(BufferLayout::<f64>::new(n))?;
    let validity_token =
        plan_possible_validity(&mut plan, n, window, forward, required_min, source, other)?;
    let spill_token = reduction_needs_spill(reduction)
        .then(|| plan.scratch(WideSpillLayout::new()))
        .transpose()?;
    let sliding_tokens = SlidingTokens::plan_scratch(reduction, Some(source), active, &mut plan)?;
    if let Some(tok) = &spill_token {
        plan.release_scratch(tok);
    }
    sliding_tokens.release(&mut plan);
    Ok((
        WindowRoute::SlidingReduction {
            window,
            forward,
            reduction,
            effective_min,
            spill_token,
            sliding_tokens,
            out_token,
            validity_token,
        },
        plan,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn plan_general_trailing<'a>(
    request: WindowRequest,
    source: &'a Column,
    other: Option<&'a Column>,
    window: usize,
    forward: usize,
    metric: WindowMetric,
) -> Result<(WindowRoute<'a>, AllocPlan)> {
    let WindowRequest::Trailing { min_periods, options, .. } = request else {
        unreachable!("GeneralTrailing requires Trailing request");
    };
    let required_min = metric
        .mathematical_minimum()
        .max(min_periods.0.max(options.min_count));
    let n = source.len();
    let padded = n + forward;
    let policy = request.effective_nan_policy();
    let right = other.filter(|r| metric.paired() && !std::ptr::eq(source, *r));
    let inputs = [source, right.unwrap_or(source)];
    let inputs = &inputs[..if right.is_some() { 2 } else { 1 }];
    let mut plan = AllocPlan::empty();
    let obs_tokens = ObservationPlan::plan_scratch(0..n, &mut plan, |row| {
        classify_row(inputs, row, policy)
    })?;
    let (out_token, padded_out_token, x_token, y_token, workspace_tokens, validity_token) =
        if forward == 0 {
            let out_token = plan.output(BufferLayout::<f64>::new(n))?;
            let x_token = (!(source.null_count() == 0 && source.as_f64().is_some()))
                .then(|| plan.scratch(VecLayout::<f64>::new(padded)))
                .transpose()?;
            let y_token = right
                .filter(|col| !(col.null_count() == 0 && col.as_f64().is_some()))
                .map(|_| plan.scratch(VecLayout::<f64>::new(padded)))
                .transpose()?;
            let workspace_tokens =
                MetricWorkspaceTokens::plan_scratch(metric, padded, window, false, &mut plan)?;
            if let Some(tok) = &x_token {
                plan.release_scratch(tok);
            }
            if let Some(tok) = &y_token {
                plan.release_scratch(tok);
            }
            workspace_tokens.release_buffers(&mut plan);
            let validity_token =
                plan_possible_validity(&mut plan, n, window, forward, required_min, source, right)?;
            obs_tokens.release(&mut plan);
            workspace_tokens.release_spill(&mut plan);
            (out_token, None, x_token, y_token, workspace_tokens, validity_token)
        } else {
            let padded_out_token = plan.scratch(VecLayout::<f64>::new(padded))?;
            let x_token = Some(plan.scratch(VecLayout::<f64>::new(padded))?);
            let y_token = right
                .map(|_| plan.scratch(VecLayout::<f64>::new(padded)))
                .transpose()?;
            let workspace_tokens =
                MetricWorkspaceTokens::plan_scratch(metric, padded, window, false, &mut plan)?;
            if let Some(tok) = &x_token {
                plan.release_scratch(tok);
            }
            if let Some(tok) = &y_token {
                plan.release_scratch(tok);
            }
            workspace_tokens.release_buffers(&mut plan);
            let validity_token =
                plan_possible_validity(&mut plan, n, window, forward, required_min, source, right)?;
            obs_tokens.release(&mut plan);
            let out_token = plan.output(BufferLayout::<f64>::new(n))?;
            plan.release_scratch(&padded_out_token);
            workspace_tokens.release_spill(&mut plan);
            (
                out_token,
                Some(padded_out_token),
                x_token,
                y_token,
                workspace_tokens,
                validity_token,
            )
        };
    Ok((
        WindowRoute::GeneralTrailing {
            forward,
            obs_tokens,
            x_token,
            y_token,
            padded_out_token,
            workspace_tokens,
            validity_token,
            out_token,
        },
        plan,
    ))
}

pub(super) fn execute_numeric<'f>(
    request: WindowRequest,
    source: &Column,
    other: Option<&Column>,
    route: &WindowRoute<'_>,
    funded: &'f FundedPlan<'_, '_>,
    aux_sink: &mut AllocSink<'_, '_>,
    shared_spill: &mut Option<ScratchGuard<'f, SpillBudget>>,
) -> Result<Column> {
    match *route {
        WindowRoute::EwmGeneral {
            obs_tokens,
            x_token,
            y_token,
            out_token,
        } => execute_ewm_general(
            request, source, other, obs_tokens, x_token, y_token, out_token, funded, aux_sink,
        ),
        WindowRoute::DenseReduction {
            right,
            window,
            forward,
            minimum,
            x_token,
            y_token,
            padded_out_token,
            workspace_tokens,
            validity_token,
            out_token,
        } => {
            let WindowRequest::Trailing { metric, .. } = request else {
                unreachable!("DenseReduction route requires Trailing request");
            };
            execute_dense_reduction(
                metric,
                source,
                right,
                forward,
                window,
                minimum,
                x_token,
                y_token,
                padded_out_token,
                workspace_tokens,
                validity_token,
                out_token,
                funded,
                aux_sink,
                shared_spill,
            )
        }
        WindowRoute::SlidingReduction {
            window,
            forward,
            reduction,
            effective_min,
            spill_token,
            sliding_tokens,
            out_token,
            validity_token,
        } => {
            let WindowRequest::Trailing { metric, options, .. } = request else {
                unreachable!("SlidingReduction route requires Trailing request");
            };
            let options = ReductionOptions {
                min_count: effective_min,
                ..options
            };
            execute_sliding_values(
                source,
                other.filter(|_| metric.paired()),
                forward,
                window,
                reduction,
                options,
                spill_token,
                sliding_tokens,
                out_token,
                validity_token,
                funded,
                aux_sink,
                shared_spill,
            )
        }
        WindowRoute::GeneralTrailing {
            forward,
            obs_tokens,
            x_token,
            y_token,
            padded_out_token,
            workspace_tokens,
            validity_token,
            out_token,
        } => execute_general_trailing(
            request,
            source,
            other,
            forward,
            obs_tokens,
            x_token,
            y_token,
            padded_out_token,
            workspace_tokens,
            validity_token,
            out_token,
            funded,
            aux_sink,
            shared_spill,
        ),
        _ => unreachable!("non-numeric route passed to execute_numeric"),
    }
}
