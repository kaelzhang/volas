//! Incremental directive resume support for cached computed columns.
//!
//! A recursive indicator's whole history compresses into a small fixed-size state (a
//! `Vec<f64>`); a finite-window one carrying a running accumulator keeps its running
//! sums; a formula of its own row keeps nothing. `initial_state` captures that state
//! after a full compute; `execute_resume` continues over the requested new rows.
//! Which of them a command line has is its spec's fact ([`Resume`]); a line without one
//! without a continuation returns `None`, and the caller recomputes.
//!
//! A continuation reads a trailing window of the frame — its lookback twice over, see
//! [`window_start`] — so its cost is the window's, not the frame's height.

use std::borrow::Cow;

use crate::bind::bind_bare;
use crate::complete::BoundCommand;
use crate::spec::Resume;
use crate::types::{Ast, Bound, BoundNode, Command, Node};

// A declined continuation is distinct from a failed allocation.
macro_rules! continued {
    ($value:expr) => {{
        let Some(value) = $value else { return Ok(None); };
        value
    }};
}

pub(crate) mod anchor_plan;
mod chain;
pub(crate) mod plan;
pub(crate) use chain::plan as continuation_for;
pub(crate) mod history;
mod initial_state;
mod mavp;
pub(crate) use mavp::values as mavp_values;
pub(crate) mod prefix;
pub(crate) mod resume;
pub(crate) mod scalar;
pub(crate) mod recurrence;
mod states;
pub(crate) mod state;
mod row;
mod workset;
#[cfg(all(test, debug_assertions))]
mod projection_read_tests;
#[cfg(test)]
mod working_set_tests;
pub use history::{capture, checkpoint, checkpoint_cached, checkpoint_key, checkpoint_raw_columns, checkpoints, validate_checkpoint_record, replay, replay_live, replay_raw};
pub(crate) use history::propagate_memory;
pub use history::inputs_present;
pub use initial_state::initial_state;
pub use state::validate_state_record_by;
pub use resume::execute_resume;
pub use recurrence::{resume_cache, uses_resume_cache, CacheResume};
pub(crate) use recurrence::typed_values;
pub use states::{capture_states, execute_with_states, execute_with_states_and_anchors, execute_with_states_and_anchors_in, execute_for_cache, TerminalStates, WithCheckpoints, WithStates};
pub use states::execute_for_live_cache;

/// The bound command run by a continuation, including a bare command name.
fn as_command(node: &BoundNode) -> Option<Cow<'_, Command<Bound>>> {
    match node {
        Node::Command(cmd) if cmd.args.slot.is_none() => Some(Cow::Borrowed(cmd)),
        Node::Name(name) if !name.is_empty() => Some(Cow::Owned(bind_bare(name).ok()?)),
        _ => None,
    }
}

/// The bound command `cmd` as the missing-row rule and the arms read it.
pub(crate) fn bound(cmd: &Command<Bound>) -> BoundCommand<'_> {
    BoundCommand {
        name: &cmd.name,
        sub: cmd.sub.as_deref(),
        args: &cmd.args.values,
        series: &cmd.series,
        spec: &cmd.args.spec,
    }
}

/// The resume `cmd` has under its arguments.
fn resume_of(cmd: &Command<Bound>) -> Resume {
    cmd.args.spec.resume(&cmd.args)
}

/// The first frame row read by a continuation: a bounded operand window. Binding
/// excludes recursive operands without carried state, so no resume reads from row 0
/// merely because its inputs contain a missing row.
fn window_start(cmd: &Command<Bound>, row: usize) -> usize {
    let lookback = operand_lookback(cmd);
    let warm = if lookback == 0 { 0 } else { crate::lookback::warm_span(lookback) };
    row.saturating_sub(warm)
}

fn operand_lookback(cmd: &Command<Bound>) -> usize {
    cmd.series.iter().map(crate::lookback::lookback_node).max().unwrap_or(0)
}

/// A fixed physical tail cannot reconstruct an arbitrary observation window.
fn can_carry(node: &Ast, options: volas_core::IndicatorOptions) -> bool {
    if options.window_clock == volas_core::Clock::Positions {
        return true;
    }
    match node.continuation() {
        crate::types::Continuation::Own(cmd) => !cmd.series.iter().any(|node| needs_observation_prefix(node, options)),
        crate::types::Continuation::Chain(plan) => {
            !needs_observation_prefix(&plan.top, options) && plan.nodes.iter().all(|child| can_carry(child, options))
        }
        crate::types::Continuation::None => false,
    }
}

pub(crate) fn needs_observation_prefix(node: &BoundNode, options: volas_core::IndicatorOptions) -> bool {
    match node {
        Node::Command(cmd) if cmd.args.slot.is_some() => false,
        Node::Unary { operand, .. } => needs_observation_prefix(operand, options),
        Node::Binary { left, right, .. } => needs_observation_prefix(left, options) || needs_observation_prefix(right, options),
        _ => as_command(node).is_some_and(|cmd| {
            let generic_window = crate::exec::cycle::window_request(&cmd.name, &cmd.args.values, options).is_some();
            (cmd.args.spec.lookback_of(&cmd.args) > 0 && !generic_window)
                || cmd.series.iter().any(|node| needs_observation_prefix(node, options))
        }),
    }
}

fn holds_operands(df: &volas_core::DataFrame, node: &Ast, from: usize, since: usize, options: volas_core::IndicatorOptions) -> bool {
    can_carry(node, options) && from >= crate::lookback::first_real_row(df.origin(), since, || match node.continuation() {
        crate::types::Continuation::Own(cmd) if recurrence::typed_codec(&bound(cmd), options)
            .is_ok_and(|codec| codec.is_some()) => operand_lookback(cmd),
        _ => node.resume_inputs(),
    })
}
