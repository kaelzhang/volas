//! Prove which outputs can be recomputed from a retained suffix.

use std::borrow::Cow;

use volas_core::{Clock, Column, DataFrame, IndicatorOptions, MemoryBudget, Result};

use crate::exec::{execute_with_resident, operand};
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
    end: usize,
    options: IndicatorOptions,
    resident: u128,
) -> Result<usize> {
    Ok(match node {
        Node::Unary { operand, .. } => exact_from(df, operand, end, options, resident)?,
        Node::Binary { left, op, right } => {
            let left = exact_from(df, left, end, options, resident)?;
            let right = exact_from(df, right, end, options, resident)?;
            left.max(right).saturating_add(op.lookback())
        }
        _ => match super::as_command(node) {
            Some(cmd) => command_exact_from(df, &cmd, end, options, resident)?,
            None => 0,
        },
    })
}

fn command_exact_from(
    df: &DataFrame,
    cmd: &Command<Bound>,
    end: usize,
    options: IndicatorOptions,
    mut resident: u128,
) -> Result<usize> {
    if cmd.args.spec.history(&cmd.args.values) == History::Recursive {
        return Ok(usize::MAX);
    }
    let slots = cmd.args.spec.read_slots_range();
    let mut first = 0;
    for slot in slots.clone() {
        if let Some(node) = operand(&cmd.series, slot) {
            first = first.max(exact_from(df, node, end, options, resident)?);
        }
    }
    let prior = cmd.args.spec.lookback_of(&cmd.args.values);
    let kernel = super::recurrence::kernel(&super::bound(cmd))?;
    let observes = kernel_uses_observations(kernel.as_ref(), cmd, options);
    if prior == 0 || !observes {
        return Ok(first.saturating_add(prior));
    }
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
                let column = execute_with_resident(df, &ast, options, resident)?;
                resident = resident.saturating_add(column.storage_bytes());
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
        let remaining = MemoryBudget::host_default()
            .remaining()
            .saturating_sub(resident);
        let mut budget = MemoryBudget::with_cap(Some(u64::try_from(remaining).unwrap_or(u64::MAX)));
        return kernel.earliest_exact_row(refs, first..end, prior, options, &mut budget);
    }
    Ok(first.max(volas_compute::resume::observation_end(
        refs,
        first..end,
        prior,
        options.nan_policy,
    )))
}

pub(crate) fn window_context_is_exact(
    df: &DataFrame,
    node: &Ast,
    from: usize,
    options: IndicatorOptions,
    resident: u128,
) -> Result<bool> {
    Ok(exact_from(df, node.node(), from, options, resident)? <= from)
}
