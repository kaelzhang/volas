//! Prove which outputs can be recomputed from a retained suffix.

use std::borrow::Cow;

use volas_core::{Column, DataFrame, MemoryBudget, Result};
use volas_compute::{Clock, IndicatorOptions};

use crate::exec::{execute_with_resident_in, operand};
use crate::spec::History;
use crate::types::{Ast, Bound, BoundNode, Command, Node};

fn kernel_uses_observations(
    kernel: Option<&volas_compute::resume::IndicatorKernel>,
    cmd: &Command<Bound>,
    options: IndicatorOptions,
) -> bool {
    kernel.map_or_else(
        || options.window_clock == Clock::Observations && !cmd.args.spec.uses_position_clock(),
        |kernel| kernel.uses_observation_clock(options),
    )
}

fn uses_observations(cmd: &Command<Bound>, options: IndicatorOptions) -> bool {
    let kernel = super::recurrence::kernel(&super::bound(cmd)).ok().flatten();
    kernel_uses_observations(kernel.as_ref(), cmd, options)
}

pub(crate) fn needs_observation_prefix(node: &BoundNode, options: IndicatorOptions) -> bool {
    match node {
        Node::Unary { operand, .. } => needs_observation_prefix(operand, options),
        Node::Binary { left, right, .. } => {
            needs_observation_prefix(left, options) || needs_observation_prefix(right, options)
        }
        _ => super::as_command(node).is_some_and(|cmd| {
            (cmd.args.spec.lookback_of(&cmd.args) != 0 && uses_observations(&cmd, options))
                || cmd.args.spec.read_slots_range().any(|slot| {
                    operand(&cmd.series, slot)
                        .is_some_and(|input| needs_observation_prefix(input, options))
                })
        }),
    }
}

/// The first row whose value and validity agree with a full-history evaluation.
/// An operand's synthetic warm-up cannot count toward its consumer's window.
fn exact_from(
    df: &DataFrame,
    node: &BoundNode,
    rows: std::ops::Range<usize>,
    extra: usize,
    options: IndicatorOptions,
    resident: u128,
    budget: &mut MemoryBudget,
) -> Result<usize> {
    Ok(match node {
        Node::Unary { operand, .. } => exact_from(df, operand, rows, extra, options, resident, budget)?,
        Node::Binary { left, op, right } => {
            let left = exact_from(df, left, rows.clone(), extra, options, resident, budget)?;
            let right = exact_from(df, right, rows, extra, options, resident, budget)?;
            left.max(right).saturating_add(op.lookback())
        }
        _ => match super::as_command(node) {
            Some(cmd) => command_exact_from(df, &cmd, rows, extra, options, resident, budget)?,
            None => rows.start,
        },
    })
}

fn command_exact_from(
    df: &DataFrame,
    cmd: &Command<Bound>,
    rows: std::ops::Range<usize>,
    extra: usize,
    options: IndicatorOptions,
    mut resident: u128,
    budget: &mut MemoryBudget,
) -> Result<usize> {
    if cmd.args.spec.history(&cmd.args.values) == History::Recursive {
        return Ok(usize::MAX);
    }
    let slots = cmd.args.spec.read_slots_range();
    let mut first = rows.start;
    let end = rows.end;
    for slot in slots.clone() {
        if let Some(node) = operand(&cmd.series, slot) {
            first = first.max(exact_from(df, node, rows.clone(), 0, options, resident, budget)?);
        }
    }
    let prior = cmd.args.spec.lookback_of(&cmd.args.values);
    let kernel = super::recurrence::kernel(&super::bound(cmd))?;
    let observes = kernel_uses_observations(kernel.as_ref(), cmd, options);
    if prior == 0 || !observes {
        return Ok(first.saturating_add(prior));
    }
    let prior = prior.saturating_add(extra);
    if first > end || end.saturating_sub(first) < prior {
        return Ok(usize::MAX);
    }
    let mut inputs: [Option<Cow<'_, Column>>; crate::operands::SLOTS] =
        std::array::from_fn(|_| None);
    for slot in slots.clone() {
        let column = match operand(&cmd.series, slot) {
            Some(Node::Data(name)) => Cow::Borrowed(crate::operands::input_column(df, name)?),
            Some(node) => {
                let mut ast = crate::bind::seal_bound(node.clone());
                ast.frame_bound = true;
                let column = budget.transient(|scope| {
                    execute_with_resident_in(df, &ast, options, resident, scope)
                })?;
                resident = resident.saturating_add(column.allocated_bytes());
                Cow::Owned(column)
            }
            None => {
                let name = cmd.args.spec.series[slot];
                Cow::Borrowed(crate::operands::input_column(df, name)?)
            }
        };
        inputs[slot] = Some(column);
    }
    let slice = &inputs[slots];
    let first_col = slice[0]
        .as_ref()
        .expect("command reads at least one column")
        .as_ref();
    let mut refs = [first_col; crate::operands::SLOTS];
    for (dst, src) in refs.iter_mut().zip(slice.iter()) {
        *dst = src.as_ref().expect("materialized command operand").as_ref();
    }
    let refs = &refs[..slice.len()];
    if let Some(kernel) = kernel {
        let mut sub = budget
            .workspace("window context")
            .sub_budget(end.saturating_sub(first), resident)?;
        return kernel.earliest_exact_row(refs, first..end, prior, options, &mut sub);
    }
    let nan_policy = crate::exec::special::window_request(&cmd.name, &cmd.args.values, options)
        .map_or(options.nan_policy, volas_compute::window::WindowRequest::effective_nan_policy);
    Ok(first.max(volas_compute::resume::observation_end(
        refs,
        first..end,
        prior,
        nan_policy,
    )))
}

pub(crate) fn window_context_is_exact(
    df: &DataFrame,
    node: &Ast,
    (from, extra): (usize, usize),
    options: IndicatorOptions,
    resident: u128,
    budget: &mut MemoryBudget,
) -> Result<bool> {
    Ok(exact_from(df, node.node(), 0..from, extra, options, resident, budget)? <= from)
}

pub(crate) fn retained_suffix_is_exact(
    frame: crate::operands::Frame<'_>,
    node: &Ast,
    end: usize,
    reach: crate::lookback::Reach,
) -> Result<bool> {
    let extra = reach.lead().saturating_sub(reach.lookback);
    let mut budget = frame.sub_budget(end)?;
    window_context_is_exact(frame.data(), node, (end, extra), frame.options(), 0, &mut budget)
}

/// Find the latest start that supplies the finite window's raw lead, including
/// its observation-clock warm-up. Gaps are evaluated on the same operand slots
/// and NaN policy as the retained-window replay proof.
pub(super) fn retained_suffix_start(
    frame: crate::operands::Frame<'_>,
    node: &Ast,
    end: usize,
    reach: crate::lookback::Reach,
) -> Result<usize> {
    let lead = reach.lead();
    let extra = lead.saturating_sub(reach.lookback);
    let mut budget = frame.sub_budget(end)?;
    let (mut start, mut limit) = (0, end.saturating_sub(lead));
    while start < limit {
        let candidate = start + (limit - start).div_ceil(2);
        if exact_from(frame.data(), node.node(), candidate..end, extra, frame.options(), 0, &mut budget)? <= end {
            start = candidate;
        } else {
            limit = candidate - 1;
        }
    }
    Ok(start)
}
