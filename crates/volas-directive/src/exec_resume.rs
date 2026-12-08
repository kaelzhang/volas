//! Incremental directive resume support for cached computed columns.
//!
//! A recursive indicator's whole history compresses into a small fixed-size state (a
//! `Vec<f64>`); a finite-window one carrying a running accumulator keeps its running
//! sums; a formula of its own row keeps nothing. `initial_state` captures that state
//! after a full compute; `execute_resume` continues over only the new tail rows and
//! `execute_resume_step` one row at a time, bit-identical to a fresh full recompute.
//! Which of them a command line has is its spec's fact ([`Resume`]); a line without one
//! without a continuation returns `None`, and the caller recomputes.
//!
//! A continuation reads a trailing window of the frame — its lookback twice over, see
//! [`window_start`] — so its cost is the window's, not the frame's height.

use std::borrow::Cow;

use crate::bind::bind_bare;
use crate::complete::BoundCommand;
use crate::lookback::lookback;
use crate::spec::{command_spec, History, Resume};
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
mod recurrence;
mod states;
mod batch;
pub(crate) mod state;
mod row;
mod window;
mod workset;
#[cfg(test)]
mod sweep_tests;

pub use history::{admits_checkpoint, capture, checkpoint, checkpoint_raw_columns, checkpoints, replay, replay_live, replay_raw};
pub(crate) use history::propagate_memory;
pub use history::inputs_present;
pub use initial_state::initial_state;
pub use resume::{execute_resume, execute_resume_in};
pub use scalar::{execute_resume_step, ResumeScratch};
pub use recurrence::{resume_cache, uses_resume_cache, CacheResume};
pub(crate) use recurrence::{live_row, resumed_endpoints, LiveRow};
pub(crate) use recurrence::volatility_values;
pub use states::{capture as capture_states, execute_with_states, execute_with_states_and_anchors, execute_with_states_and_anchors_in, execute_for_cache, WithStates};
pub use states::execute_for_live_cache;
pub(crate) use window::{composite_causal_pass, has_finite_difference};
#[cfg(debug_assertions)]
pub use window::measure_projection_reads;

/// The command a continuation of `node` runs: a plain `Node::Command` (borrowed), or a
/// bare `Node::Name` no-argument command bound on the fly (a tree not bound against a
/// frame) — under the command it runs as (`ma` at a recursive MA type is that average's
/// own command, see [`crate::spec::CommandSpec::runs_as_command`]). `None` for anything
/// else.
fn as_command(node: &BoundNode) -> Option<Cow<'_, Command<Bound>>> {
    let cmd = match node {
        Node::Command(cmd) if cmd.args.slot.is_none() => Cow::Borrowed(cmd),
        Node::Name(name) if !name.is_empty() => Cow::Owned(bind_bare(name).ok()?),
        _ => return None,
    };
    let Some((name, values)) = cmd.args.spec.runs_as_command(&cmd.args) else {
        return Some(cmd);
    };
    let spec = command_spec(name, None)?;
    Some(Cow::Owned(Command {
        name: name.to_string(),
        sub: None,
        args: Bound { values: values.into_boxed_slice(), spec, bare: None, slot: None },
        series: cmd.series.clone(),
    }))
}

/// The bound command `cmd` as the missing-row rule and the arms read it.
fn bound(cmd: &Command<Bound>) -> BoundCommand<'_> {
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
    let resume = cmd.args.spec.resume(&cmd.args);
    if resume == Resume::Rows && window::has_finite_difference(&cmd.name, cmd.sub.as_deref(), &cmd.args.values) {
        Resume::Step
    } else {
        resume
    }
}

/// Whether `cmd` is a recursion: it runs on the complete rows of its inputs.
fn recursive(cmd: &Command<Bound>) -> bool {
    cmd.args.spec.history(&cmd.args) == History::Recursive
}

/// The words of a carried state as the array a kernel declares for it (`&[f64; N]`), or
/// `None` for words of any other length. A kernel that reads its state by position takes
/// it typed, so the words a caller hands back are checked against that shape here, once,
/// where they enter: a state of another line is declined before a word of it is read.
fn shape<const N: usize>(words: &[f64]) -> Option<&[f64; N]> {
    words.try_into().ok()
}

/// Whether `words` are a carried state (or a checkpoint's) of the bound directive
/// `node`: the one admission of a state that crosses into this process from outside it
/// (a pickle), checked against the directive before any continuation sizes or indexes
/// anything by its words. A state this process formed is always admitted.
pub fn admits_state(node: &Ast, words: &[f64]) -> bool {
    state::admits(node, words)
}

/// [`admits_state`] over indexed words supplied by `word_at`, without requiring a
/// contiguous slice: rejects non-regular arrays with invalid framing, tail or length
/// before any payload buffer is allocated or copied.
pub fn admits_state_by(node: &Ast, len: usize, word_at: impl Fn(usize) -> f64) -> bool {
    state::admits_by(node, len, word_at)
}

/// A continuation needs the raw rows it reads, or the whole history when it has
/// fewer. A standalone finite window can supply its kernel tail from state as
/// long as the frame can still evaluate its new operands.
fn holds_operands(df: &volas_core::DataFrame, node: &Ast, from: usize, since: usize) -> bool {
    from >= crate::lookback::first_real_row(df.origin(), since, || node.resume_inputs())
}

/// The first frame row read by a continuation: a bounded operand window. Binding
/// excludes recursive operands without carried state, so no resume reads from row 0
/// merely because its inputs contain a missing row.
fn window_start(node: &Ast, cmd: &Command<Bound>, row: usize) -> usize {
    let compact = recurrence::has_volatility(cmd.name.as_str(), cmd.sub.as_deref(), &cmd.args.values)
        || matches!(cmd.name.as_str(), "adx" | "apo" | "ppo" | "stoch" | "stochf" | "stoch_momentum")
        || matches!((cmd.name.as_str(), cmd.sub.as_deref()), ("macdext", None) | ("stochrsi", Some("k")));
    let window = if compact && recursive(cmd)
    {
        // These kernels carry their smoothing history. Read only the input
        // reach and the warm-up of any re-evaluated operand.
        let operand = cmd.series.iter().map(crate::lookback::lookback_node).max().unwrap_or(0);
        crate::lookback::warm_span(operand).saturating_add(cmd.args.spec.resume_reach(&cmd.args))
    } else {
        crate::lookback::warm_span(lookback(node))
    };
    row.saturating_sub(window)
}
