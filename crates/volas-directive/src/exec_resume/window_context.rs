//! Prove which outputs can be recomputed from a retained suffix.

use crate::operands::Frame;

use std::borrow::Cow;

use volas_core::{Column, DataFrame, MemoryBudget, Result};
use volas_compute::{Clock, IndicatorOptions};

use crate::exec::operand;
use crate::spec::History;
use crate::types::{Ast, Bound, BoundNode, Command, Node};

pub(super) fn kernel_uses_observations(
    kernel: Option<&volas_compute::resume::IndicatorKernel>,
    cmd: &Command<Bound>,
    options: IndicatorOptions,
) -> bool {
    kernel.map_or_else(
        || options.window_clock == Clock::Observations && !cmd.args.spec.uses_position_clock(),
        |kernel| kernel.uses_observation_clock(options),
    )
}

pub(super) fn uses_observations(cmd: &Command<Bound>, options: IndicatorOptions) -> bool {
    let kernel = super::recurrence::kernel(&super::bound(cmd)).ok().flatten();
    kernel_uses_observations(kernel.as_ref(), cmd, options)
}

pub(super) fn squeeze_observation_period(cmd: &Command<Bound>, options: IndicatorOptions) -> Option<usize> {
    (cmd.name == "ttm_squeeze"
        && cmd.sub.as_deref() == Some("on")
        && options.window_clock == Clock::Observations
        && options.nan_policy == volas_core::NanPolicy::Omit)
        .then(|| cmd.args.values[0].as_usize())
}

pub(super) struct CommandParticipation<'a> {
    kernel: Option<&'a volas_compute::resume::IndicatorKernel>,
    options: IndicatorOptions,
    nan_policy: volas_core::NanPolicy,
    squeeze_period: Option<usize>,
}

impl<'a> CommandParticipation<'a> {
    pub(super) fn new(
        cmd: &Command<Bound>, kernel: Option<&'a volas_compute::resume::IndicatorKernel>, options: IndicatorOptions,
    ) -> Self {
        let nan_policy = crate::exec::special::window_request(&cmd.name, &cmd.args.values, options)
            .map_or(options.nan_policy, volas_compute::window::WindowRequest::effective_nan_policy);
        Self { kernel, options, nan_policy, squeeze_period: squeeze_observation_period(cmd, options) }
    }

    pub(super) fn earliest(
        &self, inputs: &[&Column], rows: std::ops::Range<usize>, count: usize, budget: &mut MemoryBudget,
    ) -> Result<usize> {
        if let (Some(period), &[high, low, close]) = (self.squeeze_period, inputs) {
            return Ok(volas_compute::resume::SqueezeObservations::new([high, low, close], period)
                .earliest(rows, count));
        }
        match self.kernel {
            Some(kernel) => kernel.earliest_exact_row(inputs, rows, count, self.options, budget),
            None => Ok(volas_compute::resume::observation_end(inputs, rows, count, self.nan_policy)),
        }
    }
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

#[derive(Clone, Copy)]
struct ProofInput<'a> {
    df: &'a DataFrame,
    slots: &'a [Column],
    origin: usize,
    options: IndicatorOptions,
    resident: u128,
}

/// The first row whose value and validity agree with a full-history evaluation.
/// An operand's synthetic warm-up cannot count toward its consumer's window.
fn exact_from(
    input: ProofInput<'_>,
    node: &BoundNode,
    rows: std::ops::Range<usize>,
    extra: usize,
    budget: &mut MemoryBudget,
) -> Result<usize> {
    Ok(match node {
        Node::Unary { operand, .. } => exact_from(input, operand, rows, extra, budget)?,
        Node::Binary { left, op, right } => {
            let left = exact_from(input, left, rows.clone(), extra, budget)?;
            let right = exact_from(input, right, rows, extra, budget)?;
            left.max(right).saturating_add(op.lookback())
        }
        _ => match super::as_command(node) {
            Some(cmd) => command_exact_from(input, &cmd, rows, extra, budget)?,
            None => rows.start,
        },
    })
}

fn command_exact_from(
    input: ProofInput<'_>,
    cmd: &Command<Bound>,
    rows: std::ops::Range<usize>,
    extra: usize,
    budget: &mut MemoryBudget,
) -> Result<usize> {
    let ProofInput { df, slots: slot_columns, origin, options, mut resident } = input;
    if cmd.args.spec.history(&cmd.args.values) == History::Recursive {
        return Ok(usize::MAX);
    }
    let slots = cmd.args.spec.read_slots_range();
    let mut first = rows.start;
    let end = rows.end;
    for slot in slots.clone() {
        if let Some(node) = operand(&cmd.series, slot) {
            first = first.max(exact_from(input, node, rows.clone(), 0, budget)?);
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
            Some(Node::Command(cmd)) if cmd.args.slot.is_some() => {
                Cow::Borrowed(&slot_columns[cmd.args.slot.expect("bound continuation slot")])
            }
            Some(node) => {
                let mut ast = crate::bind::seal_bound(node.clone());
                ast.frame_bound = true;
                let column = budget.transient(|scope| {
                    let workspace = scope.workspace("window operand history");
                    let frame = Frame::with_slots(df, slot_columns, &workspace).with_origin(origin).with_options(options);
                    crate::exec::execute_frame_in(frame, &ast, resident, scope)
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
    let mut sub = budget.workspace("window context").sub_budget(end.saturating_sub(first), resident)?;
    CommandParticipation::new(cmd, kernel.as_ref(), options)
        .earliest(refs, first..end, prior, &mut sub).map(|row| first.max(row))
}

pub(crate) fn window_context_is_exact(
    df: &DataFrame,
    node: &Ast,
    (origin, from, extra): (usize, usize, usize),
    options: IndicatorOptions,
    resident: u128,
    budget: &mut MemoryBudget,
) -> Result<bool> {
    let input = ProofInput { df, slots: &[], origin, options, resident };
    Ok(exact_from(input, node.node(), 0..from, extra, budget)? <= from)
}

/// Prove the rows immediately ahead of a retained cut. A direct command can
/// read these input columns in place. Evaluated operands keep their own
/// bounded execution frame so their warm-up starts at the cut's prefix.
pub(crate) fn retained_prefix_is_exact(
    df: &DataFrame,
    node: &Ast,
    origin: usize,
    rows: std::ops::Range<usize>,
    extra: usize,
    options: IndicatorOptions,
    budget: &mut MemoryBudget,
) -> Result<bool> {
    let direct = super::as_command(node.node()).is_some_and(|cmd| {
        cmd.series.iter().all(|input| matches!(input, Node::Data(_)))
    });
    if direct {
        let end = rows.end;
        let input = ProofInput { df, slots: &[], origin, options, resident: 0 };
        return Ok(exact_from(input, node.node(), rows, extra, budget)? <= end);
    }
    let workspace = budget.workspace("retained observation prefix");
    let (prefix, bytes) = df.slice_data_for_execution(rows.start, rows.end, &workspace, 0)?;
    window_context_is_exact(
        &prefix, node, (origin + rows.start, rows.len(), extra), options, bytes, budget,
    )
}

/// Prove the consumer's warm-up from the same slot columns used by typed replay.
pub(super) fn chain_prefix_is_exact(
    frame: Frame<'_>, node: &BoundNode, slots: &[Column], rows: std::ops::Range<usize>,
) -> Result<bool> {
    let end = rows.end;
    let input = ProofInput {
        df: frame.data(), slots, origin: frame.origin(), options: frame.options(), resident: 0,
    };
    let mut budget = frame.sub_budget(end)?;
    Ok(exact_from(input, node, rows, 0, &mut budget)? <= end)
}

pub(crate) fn retained_suffix_is_exact(
    frame: crate::operands::Frame<'_>,
    node: &Ast,
    end: usize,
    reach: crate::lookback::Reach,
) -> Result<bool> {
    let extra = reach.lead().saturating_sub(reach.lookback);
    let mut budget = frame.sub_budget(end)?;
    window_context_is_exact(frame.data(), node, (frame.origin(), end, extra), frame.options(), 0, &mut budget)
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
    let input = ProofInput { df: frame.data(), slots: &[], origin: frame.origin(), options: frame.options(), resident: 0 };
    let (mut start, mut limit) = (0, end.saturating_sub(lead));
    while start < limit {
        let candidate = start + (limit - start).div_ceil(2);
        if exact_from(input, node.node(), candidate..end, extra, &mut budget)? <= end {
            start = candidate;
        } else {
            limit = candidate - 1;
        }
    }
    Ok(start)
}

pub(super) fn copy_input_name(frame: Frame<'_>, name: &str, resident: u128) -> Result<String> {
    let mut bytes = frame.alloc(name.len(), "checkpoint input name", resident)?;
    bytes.extend_from_slice(name.as_bytes());
    Ok(String::from_utf8(bytes).expect("copied UTF-8 column name"))
}

pub(crate) fn missing_observation_history(name: &str) -> volas_core::VolasError {
    volas_core::VolasError::Shape(format!(
        "cannot compute '{name}' exactly: this frame no longer holds enough prior observations to reconstruct its window. Use a frame that still holds the required history.",
    ))
}


pub(super) fn dormant_mavp_history_error(name: &str, detail: &str) -> volas_core::VolasError {
    let volas_core::VolasError::Shape(reason) = missing_observation_history(name) else {
        unreachable!("observation history is a shape error");
    };
    volas_core::VolasError::Shape(format!("{reason} At this history cut, {detail}."))
}
