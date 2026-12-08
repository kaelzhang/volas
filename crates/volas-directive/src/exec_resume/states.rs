//! Execute directives and capture typed checkpoints from the same pass.

use volas_core::{Checkpoint, Column, DataFrame, IndicatorOptions, Result, StateWords};
use volas_core::dataframe::StateBuffer;

use crate::operands::{Frame, Operands};
use crate::types::{Ast, Continuation};
use super::anchor_plan::AnchorPlan;
use super::plan::{AdmittedDirective, AnchorSchedule, DirectiveExecPlan, ExecMode};
use volas_core::materialization::MemoryBudget;

/// The terminal and penultimate continuation states, when available.
pub type TerminalStates = (Option<StateWords>, Option<StateWords>);

/// A column's values and its carried states `(state, state_before_last)`.
pub type WithStates = (Column, Option<StateWords>, Option<StateWords>);
/// Values, terminal states, and same-pass framed continuation snapshots.
pub(super) type WithAnchors = (Column, Option<Vec<f64>>, Option<Vec<f64>>, Vec<(usize, volas_core::StateWords)>);
/// Public result with checkpoints owned by the continuation representation.
pub type WithCheckpoints<T = StateWords> = (Column, Option<T>, Option<T>, Vec<Checkpoint>);

pub(super) fn scheduled_plan<'a>(
    df: &'a DataFrame, node: &'a Ast, want_anchors: bool,
) -> (DirectiveExecPlan, impl ExactSizeIterator<Item = usize> + 'a) {
    cache_plan(df.into(), node, want_anchors, 0)
}

fn cache_plan<'a>(
    df: Frame<'a>, node: &'a Ast, want_anchors: bool, extra: u128,
) -> (DirectiveExecPlan, impl ExactSizeIterator<Item = usize> + 'a) {
    let stop = if want_anchors { df.height() } else { 0 };
    let (marks, capture) = AnchorSchedule::new(node).cache_range(
        df, node, stop, false,
    );
    let plan = DirectiveExecPlan::prepare(
        Some(df), node, df.height(), ExecMode::ForCache { anchors: want_anchors }, capture, extra,
    );
    (plan, marks)
}

fn scheduled_marks(df: Frame<'_>, node: &Ast, want_anchors: bool, budget: &mut MemoryBudget) -> Result<AdmittedDirective> {
    let (plan, marks) = cache_plan(df, node, want_anchors, 0);
    plan.admit(budget, Some(marks))
}

/// The full computation of `node` over `df` and its carried states: the state as of the
/// last row and the one before (`None` for a directive with no resume).
pub fn execute_with_states(df: &DataFrame, node: &Ast, options: IndicatorOptions) -> Result<WithStates> {
    let node = crate::bind::bind_for_execution(df, node)?;
    let frame = Frame::from(df).with_options(options);
    crate::exec::validate_clocks(frame, node.node())?;
    let (column, state, before, _) = execute_marked(frame, &node, &[])?;
    let frame = frame.with_resident(column.storage_bytes());
    let (state, before) = freeze_endpoints(frame, state, before)?;
    Ok((column, state, before))
}

/// Compute values and capture anchor checkpoints that can replace earlier history.
pub fn execute_with_states_and_anchors(df: &DataFrame, node: &Ast, options: IndicatorOptions) -> Result<WithCheckpoints> {
    execute_with_states_and_anchors_in(df, node, options, &mut MemoryBudget::host_default())
}

/// Compute and capture checkpoints within the caller's materialization budget.
pub fn execute_with_states_and_anchors_in(df: &DataFrame, node: &Ast, options: IndicatorOptions, budget: &mut MemoryBudget) -> Result<WithCheckpoints> {
    let node = crate::bind::bind_for_execution(df, node)?;
    let mut scope = budget.scope();
    let frame = Frame::from(df).with_options(options);
    crate::exec::validate_clocks(frame, node.node())?;
    let requested = scheduled_marks(frame, &node, true, &mut scope)?;
    let frame = frame.with_storage(Some(&requested.storage));
    let (column, state, before, points) = execute_planned(frame, &node, &requested.marks, true)?;
    let anchors = super::history::publish_checkpoints(frame, &node, points)?;
    let frame = frame.with_resident(column.storage_bytes() + super::history::anchors_bytes(&anchors, anchors.capacity()));
    let (state, before) = freeze_endpoints(frame, state, before)?;
    scope.commit();
    Ok((column, state, before, anchors))
}

/// Cache execution requests anchors only for carried recursions. Every node in a
/// chain shares that root request and the same continuation encoder.
pub fn execute_for_cache(df: &DataFrame, node: &Ast, options: IndicatorOptions) -> Result<WithCheckpoints> {
    let node = crate::bind::bind_for_execution(df, node)?;
    cache_pass(df, &node, options, 0, 0, |frame, after, before| {
        let (after, before) = freeze_endpoints(frame, after, before)?;
        Ok([after, before])
    })
}

/// Compute a cached column and prepare both endpoints for reuse by scalar refresh.
#[doc(hidden)]
pub fn execute_for_live_cache(df: &DataFrame, node: &Ast, options: IndicatorOptions, resident: u128) -> Result<WithCheckpoints<StateBuffer>> {
    let node = crate::bind::bind_for_execution(df, node)?;
    cache_pass(df, &node, options, resident, super::recurrence::CACHE_ENDPOINT_HEADERS,
        |frame, after, before| super::recurrence::cache_endpoints(frame, after, before))
}

pub(super) fn freeze_endpoints(
    frame: Frame<'_>, after: Option<Vec<f64>>, before: Option<Vec<f64>>,
) -> Result<TerminalStates> {
    let before_bytes = before.as_ref().map_or(0, |words| words.capacity() as u128 * 8);
    let after = after.map(|words| super::history::freeze(frame.with_resident(before_bytes), words)).transpose()?;
    let after_bytes = after.as_deref().map_or(0, |words| size_of_val(words) as u128 + StateWords::OWNED_HEADER_BYTES);
    let before = before.map(|words| super::history::freeze(frame.with_resident(after_bytes), words)).transpose()?;
    Ok((after, before))
}

fn cache_pass<T>(
    df: &DataFrame, node: &Ast, options: IndicatorOptions, resident: u128, endpoint_headers: u128,
    endpoints: impl FnOnce(Frame<'_>, Option<Vec<f64>>, Option<Vec<f64>>) -> Result<[Option<T>; 2]>,
) -> Result<WithCheckpoints<T>> {
    df.check_computed_positions()?;
    let want_anchors = crate::lookback::history(node).recursive();
    let frame = Frame::from(df).with_options(options);
    crate::exec::validate_clocks(frame, node.node())?;
    let (plan, marks) = cache_plan(frame, node, want_anchors, resident.saturating_add(endpoint_headers));
    let requested = plan.admit(&mut MemoryBudget::host_default(), Some(marks))?;
    let frame = frame.with_storage(Some(&requested.storage)).with_resident(resident);
    let (column, state, before, points) = execute_planned(frame, node, &requested.marks, true)?;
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
        return execute_planned(df, node, requested, false);
    }
    let plan = DirectiveExecPlan::prepare(Some(df), node, df.height(), ExecMode::WithStates, capture, 0)
        .admit(&mut MemoryBudget::host_default(), None::<std::iter::Empty<usize>>)?;
    execute_planned(df.with_storage(Some(&plan.storage)), node, requested, false)
}

pub(super) fn execute_planned(df: Frame<'_>, node: &Ast, requested: &[usize], periodic: bool) -> Result<WithAnchors> {
    if !super::can_carry(node, df.options()) {
        let column = crate::exec::evaluate_node(df, node.node())?;
        return Ok((column, None, None, Vec::new()));
    }
    if super::chain::chained(node) {
        return super::chain::evaluate(df, node, requested, false, periodic);
    }
    if let Continuation::Own(cmd) = node.continuation() {
        let cmd = super::bound(cmd);
        crate::exec::cycle::validate_clocks(&cmd, df.options())?;
        let ops = Operands::new(df, cmd.series);
        if let Some(pass) = super::recurrence::typed_pass(&ops, &cmd, requested)? {
            return Ok(pass);
        }
    }
    let column = crate::exec::evaluate_node(df, node.node())?;
    Ok((column, None, None, Vec::new()))
}

/// The carried states of `node` over `df`'s rows: the state as of the row before the
/// last (one capture pass, read in place), then the last row's continuation from it.
pub fn capture_states(df: &DataFrame, node: &Ast, options: IndicatorOptions) -> Result<TerminalStates> {
    let node = crate::bind::bind_for_execution(df, node)?;
    let frame = Frame::from(df).with_options(options);
    crate::exec::validate_clocks(frame, node.node())?;
    let storage = DirectiveExecPlan::execution(frame, &node, df.height(), ExecMode::WithStates)?;
    let frame = frame.with_storage(Some(&storage));
    let (state, before) = capture_in(frame, &node)?;
    freeze_endpoints(frame, state, before)
}

fn capture_in(df: Frame<'_>, node: &Ast) -> Result<(Option<Vec<f64>>, Option<Vec<f64>>)> {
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
