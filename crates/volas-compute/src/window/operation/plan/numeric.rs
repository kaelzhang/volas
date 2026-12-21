//! Numeric and scratch-backed window routes (`EwmGeneral`, `DenseReduction`,
//! `SlidingReduction`, `GeneralTrailing`).

use volas_core::budget::MemoryReservation;
use volas_core::{Column, NanPolicy, Reduction, ReductionOptions, Result};
use volas_numeric::SpillBudget;

use crate::missing::{classify_row, KernelRow};
use super::super::super::sliding_reduction::sliding_workspace_bytes;
use super::super::execute::{
    execute_dense_reduction, execute_ewm_general, execute_general_trailing,
    execute_sliding_values, metric_workspace_bytes,
};
use super::super::presence::possible_validity_bytes;
use super::super::{WindowMetric, WindowRequest};
use super::WindowRoute;

fn obs_plan_bytes(n: usize, classify: impl Fn(usize) -> KernelRow) -> u128 {
    if n == 0 {
        return 0;
    }
    let mut count = 0usize;
    let mut start = n;
    let mut end = n;
    let mut all_values = true;
    for row in 0..n {
        let class = classify(row);
        all_values &= class == KernelRow::Value;
        if class != KernelRow::Gap {
            if count == 0 {
                start = row;
            }
            count += 1;
            end = row + 1;
        }
    }
    let classes = if all_values {
        0u128
    } else {
        (n as u128).saturating_mul(std::mem::size_of::<KernelRow>() as u128)
    };
    let selected = if count == end.saturating_sub(start) {
        0u128
    } else {
        (count as u128).saturating_mul(std::mem::size_of::<usize>() as u128)
    };
    classes.saturating_add(selected)
}

pub(super) fn plan_ewm_general<'a>(
    source: &'a Column,
    other: Option<&'a Column>,
    paired: bool,
    nan_policy: NanPolicy,
) -> (WindowRoute<'a>, u128, u128) {
    let n = source.len();
    let right = other.filter(|r| paired && !std::ptr::eq(source, *r));
    let inputs = [source, right.unwrap_or(source)];
    let inputs = &inputs[..if right.is_some() { 2 } else { 1 }];
    let out = (n as u128).saturating_mul(8);
    let obs = obs_plan_bytes(n, |row| classify_row(inputs, row, nan_policy));
    let x_copy = if source.null_count() == 0 && source.as_f64().is_some() {
        0
    } else {
        out
    };
    let y_copy = right
        .filter(|col| !(col.null_count() == 0 && col.as_f64().is_some()))
        .map_or(0, |_| out);
    let peak = out
        .saturating_add(obs)
        .saturating_add(x_copy)
        .saturating_add(y_copy);
    (WindowRoute::EwmGeneral, peak, out)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn plan_dense_reduction<'a>(
    metric: WindowMetric,
    source: &'a Column,
    right: &'a Column,
    window: usize,
    forward: usize,
    minimum: usize,
) -> Result<(WindowRoute<'a>, u128, u128)> {
    let n = source.len();
    let padded = n + forward;
    let out = (n as u128).saturating_mul(8);
    let padded_bytes = (padded as u128).saturating_mul(8);
    let (peak, retained) = if forward == 0 {
        let x_copy = if source.as_f64().is_some() { 0 } else { padded_bytes };
        let y_copy = if std::ptr::eq(source, right) || right.as_f64().is_some() {
            0
        } else {
            padded_bytes
        };
        let ws = metric_workspace_bytes(metric, padded, window, true)?;
        let peak = out
            .saturating_add(x_copy)
            .saturating_add(y_copy)
            .saturating_add(ws);
        (peak, out)
    } else {
        let x_copy = padded_bytes;
        let y_copy = if std::ptr::eq(source, right) { 0 } else { padded_bytes };
        let ws = metric_workspace_bytes(metric, padded, window, false)?;
        let val = possible_validity_bytes(n, window, forward, minimum, source, Some(right));
        let phase1 = padded_bytes
            .saturating_add(x_copy)
            .saturating_add(y_copy)
            .saturating_add(ws);
        let phase2 = padded_bytes.saturating_add(val).saturating_add(out);
        (phase1.max(phase2), out.saturating_add(val))
    };
    Ok((
        WindowRoute::DenseReduction {
            right,
            window,
            forward,
            minimum,
        },
        peak,
        retained,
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
) -> (WindowRoute<'a>, u128, u128) {
    let n = source.len();
    let active = window.min(n);
    let required_min = reduction.minimum_observations().max(effective_min);
    let out = (n as u128).saturating_mul(8);
    let val = possible_validity_bytes(n, window, forward, required_min, source, other);
    let ws = sliding_workspace_bytes(reduction, Some(source), active);
    let retained = out.saturating_add(val);
    let peak = retained.saturating_add(ws);
    (
        WindowRoute::SlidingReduction {
            window,
            forward,
            reduction,
            effective_min,
        },
        peak,
        retained,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn plan_general_trailing<'a>(
    request: WindowRequest,
    source: &'a Column,
    other: Option<&'a Column>,
    window: usize,
    forward: usize,
    metric: WindowMetric,
) -> Result<(WindowRoute<'a>, u128, u128)> {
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
    let obs = obs_plan_bytes(n, |row| classify_row(inputs, row, policy));
    let out = (n as u128).saturating_mul(8);
    let padded_bytes = (padded as u128).saturating_mul(8);
    let val = possible_validity_bytes(n, window, forward, required_min, source, right);
    let ws = metric_workspace_bytes(metric, padded, window, false)?;
    let retained = out.saturating_add(val);
    let peak = if forward == 0 {
        let x_copy = if source.null_count() == 0 && source.as_f64().is_some() {
            0
        } else {
            padded_bytes
        };
        let y_copy = right
            .filter(|col| !(col.null_count() == 0 && col.as_f64().is_some()))
            .map_or(0, |_| padded_bytes);
        let phase1 = obs
            .saturating_add(out)
            .saturating_add(x_copy)
            .saturating_add(y_copy)
            .saturating_add(ws);
        let phase2 = obs.saturating_add(out).saturating_add(val);
        phase1.max(phase2)
    } else {
        let x_copy = padded_bytes;
        let y_copy = right.map_or(0, |_| padded_bytes);
        let phase1 = obs
            .saturating_add(padded_bytes)
            .saturating_add(x_copy)
            .saturating_add(y_copy)
            .saturating_add(ws);
        let phase2 = obs.saturating_add(padded_bytes).saturating_add(val);
        let phase3 = padded_bytes.saturating_add(val).saturating_add(out);
        phase1.max(phase2).max(phase3)
    };
    Ok((WindowRoute::GeneralTrailing { forward }, peak, retained))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_numeric(
    request: WindowRequest,
    source: &Column,
    other: Option<&Column>,
    route: &WindowRoute<'_>,
    res: &mut MemoryReservation,
    role: &'static str,
    shared_spill: &mut Option<SpillBudget>,
) -> Result<Column> {
    match *route {
        WindowRoute::EwmGeneral => execute_ewm_general(request, source, other, res, role),
        WindowRoute::DenseReduction {
            right,
            window,
            forward,
            minimum,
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
                res,
                role,
                shared_spill,
            )
        }
        WindowRoute::SlidingReduction {
            window,
            forward,
            reduction,
            effective_min,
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
                res,
                role,
                shared_spill,
            )
        }
        WindowRoute::GeneralTrailing { forward } => {
            execute_general_trailing(request, source, other, forward, res, role, shared_spill)
        }
        _ => unreachable!("non-numeric route passed to execute_numeric"),
    }
}
