//! A full computation together with the states a cached column carries — the state as
//! of the last row and the one before — in one pass over the rows.
//!
//! Sliding accumulators publish both terminal states from their batch kernel's own
//! pass. The continuation owner frames those words and the bounded input tails;
//! it never reconstructs the accumulator by stepping through the history again.
//!
//! Recursive compositions publish their terminal states from their batch kernels too.
//! Recurrences with direct vector resumes run once through
//! the command's own paths: the full computation over a short head (its warm-up and some
//! rows past it), the state as of the head's last row, then the resume from it over the
//! rest — which yields those rows' values and the state before the last row — and the
//! last row's step. Each path is bit-identical to the full computation (the
//! resume-versus-full matrices), so the values are too.

use volas_core::{Column, DataFrame, Result};
use volas_core::dataframe::StateBuffer;

use crate::complete::{BoundCommand, into_f64};
use crate::lookback::lookback;
use crate::operands::{Frame, Operands};
use crate::types::{Ast, Continuation};
use super::anchor_plan::AnchorPlan;
use super::plan::{AdmittedDirective, AnchorSchedule, DirectiveExecPlan, ExecMode};
use volas_core::materialization::MemoryBudget;

/// The terminal and penultimate continuation states, when available.
pub type TerminalStates = (Option<Vec<f64>>, Option<Vec<f64>>);

/// A column's values and its carried states `(state, state_before_last)`.
pub type WithStates = (Column, Option<Vec<f64>>, Option<Vec<f64>>);
/// Values, terminal states, and same-pass framed continuation snapshots.
pub(super) type WithAnchors = (Column, Option<Vec<f64>>, Option<Vec<f64>>, Vec<(usize, volas_core::StateWords)>);
/// Public result with checkpoints owned by the continuation representation.
pub type WithCheckpoints<T = Vec<f64>> = (Column, Option<T>, Option<T>, Vec<volas_core::Checkpoint>);

pub(super) fn scheduled_plan<'a>(
    df: &'a DataFrame, node: &'a Ast, want_anchors: bool,
) -> (DirectiveExecPlan, impl ExactSizeIterator<Item = usize> + 'a) {
    cache_plan(df, node, want_anchors, 0)
}

fn cache_plan<'a>(
    df: &'a DataFrame, node: &'a Ast, want_anchors: bool, extra: u128,
) -> (DirectiveExecPlan, impl ExactSizeIterator<Item = usize> + 'a) {
    let stop = if want_anchors { df.height() } else { 0 };
    let (marks, capture) = AnchorSchedule::new(node).cache_range(
        df.into(), node, stop, super::prefix::requires_prefix_checkpoint(node),
    );
    let plan = DirectiveExecPlan::prepare(
        Some(df.into()), node, df.height(), ExecMode::ForCache { anchors: want_anchors }, capture, extra,
    );
    (plan, marks)
}

fn scheduled_marks(df: &DataFrame, node: &Ast, want_anchors: bool, budget: &mut MemoryBudget) -> Result<AdmittedDirective> {
    let (plan, marks) = scheduled_plan(df, node, want_anchors);
    plan.admit(budget, Some(marks))
}

/// The full computation of `node` over `df` and its carried states: the state as of the
/// last row and the one before (`None` for a directive with no resume).
pub fn execute_with_states(df: &DataFrame, node: &Ast) -> Result<WithStates> {
    let (column, state, before, _) = execute_marked(df.into(), node, &[])?;
    Ok((column, state, before))
}

/// Compute values and capture anchor checkpoints that can replace earlier history.
pub fn execute_with_states_and_anchors(df: &DataFrame, node: &Ast) -> Result<WithCheckpoints> {
    execute_with_states_and_anchors_in(df, node, &mut MemoryBudget::host_default())
}

/// Compute and capture checkpoints within the caller's materialization budget.
pub fn execute_with_states_and_anchors_in(df: &DataFrame, node: &Ast, budget: &mut MemoryBudget) -> Result<WithCheckpoints> {
    let mut scope = budget.scope();
    let requested = scheduled_marks(df, node, true, &mut scope)?;
    let frame = Frame::from(df).with_storage(Some(&requested.storage));
    let result = if super::prefix::requires_prefix_checkpoint(node) {
        let (column, state, before, _) = execute_marked(frame, node, &[])?;
        let anchors = super::prefix::anchors(df.into(), node, &requested)?;
        (column, state, before, anchors)
    } else {
        let (column, state, before, points) = execute_planned(frame, node, &requested.marks, requested.capture, true)?;
        (column, state, before, super::history::publish_checkpoints(frame, node, points)?)
    };
    scope.commit();
    Ok(result)
}

/// Cache execution requests anchors only for carried recursions. Every node in a
/// chain shares that root request and the same continuation encoder.
pub fn execute_for_cache(df: &DataFrame, node: &Ast) -> Result<WithCheckpoints> {
    cache_pass(df, node, 0, 0, |_, after, before| Ok([after, before]))
}

/// Compute a cached column and prepare both endpoints for reuse by scalar refresh.
#[doc(hidden)]
pub fn execute_for_live_cache(df: &DataFrame, node: &Ast, resident: u128) -> Result<WithCheckpoints<StateBuffer>> {
    cache_pass(df, node, resident, super::recurrence::CACHE_ENDPOINT_HEADERS,
        |frame, after, before| super::recurrence::cache_endpoints(frame, node, after, before))
}

fn cache_pass<T>(
    df: &DataFrame, node: &Ast, resident: u128, endpoint_headers: u128,
    endpoints: impl FnOnce(Frame<'_>, Option<Vec<f64>>, Option<Vec<f64>>) -> Result<[Option<T>; 2]>,
) -> Result<WithCheckpoints<T>> {
    df.check_computed_positions()?;
    let want_anchors = crate::lookback::history(node).recursive()
        && !super::prefix::requires_prefix_checkpoint(node);
    let (plan, marks) = cache_plan(df, node, want_anchors, resident.saturating_add(endpoint_headers));
    let requested = plan.admit(&mut MemoryBudget::host_default(), Some(marks))?;
    let frame = Frame::from(df).with_storage(Some(&requested.storage)).with_resident(resident);
    let (column, state, before, points) = execute_planned(frame, node, &requested.marks, requested.capture, true)?;
    let anchors = super::history::publish_checkpoints(frame, node, points)?;
    let publication = column.storage_bytes()
        + requested.marks.capacity() as u128 * size_of::<usize>() as u128
        + anchors.capacity() as u128 * size_of::<volas_core::Checkpoint>() as u128;
    let [state, before] = endpoints(frame.with_resident(publication), state, before)?;
    Ok((column, state, before, anchors))
}

pub(super) fn execute_marked(df: Frame<'_>, node: &Ast, requested: &[usize]) -> Result<WithAnchors> {
    let capture = AnchorPlan::for_marks(node, requested);
    if df.storage().is_some() {
        return execute_planned(df, node, requested, capture, false);
    }
    let plan = DirectiveExecPlan::prepare(Some(df), node, df.height(), ExecMode::WithStates, capture, 0)
        .admit(&mut MemoryBudget::host_default(), None::<std::iter::Empty<usize>>)?;
    execute_planned(df.with_storage(Some(&plan.storage)), node, requested, capture, false)
}

pub(super) fn execute_planned(df: Frame<'_>, node: &Ast, requested: &[usize], capture: AnchorPlan, periodic: bool) -> Result<WithAnchors> {
    if super::chain::chained(node) {
        return super::chain::evaluate(df, node, requested, false, periodic);
    }
    if let Some(done) = one_pass(df, node, requested, capture, periodic)? {
        return Ok(done);
    }
    let col = crate::exec::evaluate_node(df, node.node())?;
    let (state, before) = capture_in(df.with_resident(col.storage_bytes()), node)?;
    Ok((col, state, before, Vec::new()))
}

/// The carried states of `node` over `df`'s rows: the state as of the row before the
/// last (one capture pass, read in place), then the last row's continuation from it.
pub fn capture(df: &DataFrame, node: &Ast) -> Result<TerminalStates> {
    let frame = Frame::from(df);
    let storage = DirectiveExecPlan::execution(frame, node, df.height(), ExecMode::WithStates)?;
    capture_in(frame.with_storage(Some(&storage)), node)
}

fn capture_in(df: Frame<'_>, node: &Ast) -> Result<TerminalStates> {
    let h = df.height();
    if h == 0 {
        return Ok((None, None));
    }
    let before = super::initial_state::initial_state_in(df, node, h - 1)?;
    let resumed = match &before {
        Some(words) => super::resume::resume_carried(df, node, words, h - 1..h, df.origin(), super::prefix::Use::Preserve)?,
        None => None,
    };
    let after = match resumed { Some((_, state)) => Some(state), None => super::initial_state::initial_state_in(df, node, h)? };
    Ok(match after {
        Some(after) => (Some(after), before),
        None => (None, None),
    })
}

/// The one-pass computation of a carried line: `Ok(None)` when it has no batch/resume path,
/// the frame is too short for a head past the warm-up, or a path declines. Operand or
/// allocation errors propagate unchanged.
fn one_pass(df: Frame<'_>, node: &Ast, marks: &[usize], capture: AnchorPlan, periodic: bool) -> Result<Option<WithAnchors>> {
    let Continuation::Own(cmd) = node.continuation() else { return Ok(None); };
    let h = df.height();
    let head = crate::lookback::warm_span(lookback(node));
    let short = h < head.saturating_add(2);
    if short && cmd.name != "stoch_momentum" && !super::prefix::requires_prefix_checkpoint(node) {
        return Ok(None);
    }
    let bc = super::bound(cmd);
    let recursive = bc.spec.history(bc.args) == crate::spec::History::Recursive;
    if recursive {
        if let Some(pass) = super::batch::recursive_pass(df, &bc, marks, capture, periodic)? { return Ok(Some(pass)); }
    } else {
        let ops = crate::operands::Operands::new(df, bc.series);
        if let Some(pass) = super::batch::compute(&ops, &bc, marks, capture.kernel_reserve(&bc))? {
            let encoder = super::state::FrameEncoder::new(&ops, &bc, false, None)?.with_kernel(&pass.after);
            let (Some(after), Some(before)) = (encoder.try_capture(h, &pass.after)?, encoder.try_capture(h - 1, &pass.before)?) else { return Ok(None); };
            let resident = pass.allocated_bytes() + (after.capacity() + before.capacity()) as u128 * 8;
            let mut points = super::state::FramedPoints::try_with_layout(
                marks.len(), capture.framed_reserve(), capture.uniform_width, df.with_resident(resident).storage(),
            )?;
            for (end, kernel) in pass.points.iter() { points.capture(&encoder, end, kernel)?; }
            if marks.contains(&(h - 1)) { points.push(h - 1, &before)?; }
            drop((pass.after, pass.before, pass.points));
            let resident = (pass.values.capacity() + after.capacity() + before.capacity()) as u128 * 8;
            let points = points.finish_in(df.with_resident(resident).storage())?;
            return Ok(Some((Column::f64(pass.values), Some(after), Some(before), points)));
        }
    }
    if short { return Ok(None); }
    let head = prefix_end(head, marks.first().copied());
    let Some(mut state) = super::initial_state::initial_state_in(df, node, head)? else { return Ok(None); };
    use super::prefix::Use::Preserve;
    // the head's values in front of the resumed rows, the last row after them
    let head_values = if let Some(inputs) = borrowed_prefix(df, &bc, head) {
        crate::exec::execute_inputs(&inputs, &bc)?
    } else {
        let (head_frame, bytes) = df.slice_data_for_execution(0, head, df.storage(), 0)?;
        crate::exec::evaluate_node(df.sliced(&head_frame).with_resident(bytes), node.node())?
    };
    let mut values = into_f64(head_values)?;
    df.reserve(&mut values, h - head, "directive output values", size_of_val(marks) as u128)?;
    let mut from = head;
    let mut points = super::state::FramedPoints::try_with_layout(marks.len(), capture.framed_reserve(), capture.uniform_width, df.storage())?;
    if marks.contains(&head) && (!periodic || super::state::seeded(node, &state)) { points.push(head, &state)?; }
    for end in marks.iter().copied().filter(|&end| end > head && end < h - 1) {
        let Some(next) = super::resume::resume_into(df, node, &state, from..end, df.origin(), Preserve, &mut values)? else { return Ok(None); };
        state = next;
        if !periodic || super::state::seeded(node, &state) { points.push(end, &state)?; }
        from = end;
    }
    let Some(before) = super::resume::resume_into(df, node, &state, from..h - 1, df.origin(), Preserve, &mut values)? else { return Ok(None); };
    drop(state);
    if marks.contains(&(h - 1)) && (!periodic || super::state::seeded(node, &before)) { points.push(h - 1, &before)?; }
    let Some(after) = super::resume::resume_into(df, node, &before, h - 1..h, df.origin(), Preserve, &mut values)? else { return Ok(None); };
    let resident = (values.capacity() as u128 + after.capacity() as u128 + before.capacity() as u128) * 8;
    let points = points.finish_in(df.with_resident(resident).storage())?;
    Ok(Some((Column::f64(values), Some(after), Some(before), points)))
}

pub(super) fn prefix_end(warm_span: usize, first_mark: Option<usize>) -> usize {
    first_mark.map_or(warm_span, |mark| mark.min(warm_span))
}

pub(super) fn borrowed_prefix<'a>(df: Frame<'a>, cmd: &BoundCommand<'a>, end: usize) -> Option<Operands<'a>> {
    // Position-producing commands use the sliced frame's dispatch check.
    (!cmd.spec.emits_position() && super::anchor_plan::direct_finite_inputs(df, cmd))
        .then(|| Operands::rows(df, cmd.series, 0, end))
}
