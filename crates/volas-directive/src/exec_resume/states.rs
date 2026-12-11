//! Execute directives and capture typed checkpoints from the same pass.

use crate::live::{Checkpoint, StateBuffer};
use volas_compute::ring::RingLayout;
use volas_compute::StateWords;
use volas_core::{Column, DataFrame, IndicatorOptions, Result};

use super::anchor_plan::AnchorPlan;
use super::plan::{AdmittedDirective, AnchorSchedule, DirectiveExecPlan, ExecMode};
use crate::operands::{Frame, Operands};
use crate::types::{Ast, Continuation};
use volas_core::materialization::{MemoryBudget, StateWorkspace};

/// The terminal and penultimate continuation states, when available.
pub type TerminalStates = (Option<StateWords>, Option<StateWords>);

/// A column's values and its carried states `(state, state_before_last)`.
pub type WithStates = (Column, Option<StateWords>, Option<StateWords>);
/// Values, terminal states, and same-pass framed continuation snapshots.
pub(super) type WithAnchors = (
    Column,
    Option<Vec<f64>>,
    Option<Vec<f64>>,
    super::state::FramedBatch,
);
/// Public result with checkpoints owned by the continuation representation.
pub type WithCheckpoints<T = StateWords> = (Column, Option<T>, Option<T>, Vec<Checkpoint>);

/// Terminal states selected for the destination's valid rows. Replay inputs can
/// include hidden lead and raw history, including the penultimate row of a
/// one-row destination.
pub(crate) fn publication_endpoints<T>(
    [after, before]: [Option<T>; 2],
    valid_rows: usize,
) -> [Option<T>; 2] {
    if valid_rows == 0 {
        return [None, None];
    }
    let before = before.filter(|_| valid_rows >= 2 && after.is_some());
    [after, before]
}

pub(super) fn scheduled_plan<'a>(
    df: &'a DataFrame,
    node: &'a Ast,
    want_anchors: bool,
) -> (DirectiveExecPlan, impl ExactSizeIterator<Item = usize> + 'a) {
    cache_plan(df.into(), node, want_anchors, 0)
}

fn cache_plan<'a>(
    df: Frame<'a>,
    node: &'a Ast,
    want_anchors: bool,
    extra: u128,
) -> (DirectiveExecPlan, impl ExactSizeIterator<Item = usize> + 'a) {
    let stop = if want_anchors { df.height() } else { 0 };
    let (marks, capture) = AnchorSchedule::new(node).cache_range(df, node, stop);
    let plan = DirectiveExecPlan::prepare(
        Some(df),
        node,
        df.height(),
        ExecMode::ForCache {
            anchors: want_anchors,
        },
        capture,
        extra,
    );
    (plan, marks)
}

fn scheduled_marks(
    df: Frame<'_>,
    node: &Ast,
    want_anchors: bool,
    budget: &mut MemoryBudget,
) -> Result<AdmittedDirective> {
    let (plan, marks) = cache_plan(df, node, want_anchors, 0);
    plan.admit(budget, Some(marks))
}

/// The full computation of `node` over `df` and its carried states: the state as of the
/// last row and the one before (`None` for a directive with no resume).
#[cfg(test)]
pub fn execute_with_states(
    df: &DataFrame,
    node: &Ast,
    options: IndicatorOptions,
) -> Result<WithStates> {
    let node = crate::bind::bind_for_execution(df, node)?;
    let frame = Frame::from(df).with_options(options);
    crate::exec::validate_clocks(frame, node.node())?;
    let (column, state, before, _) = execute_marked(frame, &node, &[])?;
    let frame = frame.with_resident(column.storage_bytes());
    let (state, before) = super::mavp::seal_endpoints(frame, &node, df.height(), state, before)?;
    let (state, before) = freeze_endpoints(frame, state, before)?;
    Ok((column, state, before))
}

/// Compute values and capture anchor checkpoints that can replace earlier history.
pub fn execute_with_states_and_anchors(
    df: &DataFrame,
    node: &Ast,
    options: IndicatorOptions,
) -> Result<WithCheckpoints> {
    execute_with_states_and_anchors_in(df, node, options, &mut MemoryBudget::host_default())
}

/// Compute and capture checkpoints within the caller's materialization budget.
pub fn execute_with_states_and_anchors_in(
    df: &DataFrame,
    node: &Ast,
    options: IndicatorOptions,
    budget: &mut MemoryBudget,
) -> Result<WithCheckpoints> {
    let node = crate::bind::bind_for_execution(df, node)?;
    let mut scope = budget.scope();
    let frame = Frame::from(df).with_options(options);
    crate::exec::validate_clocks(frame, node.node())?;
    let requested = scheduled_marks(frame, &node, true, &mut scope)?;
    let frame = frame.with_storage(Some(&requested.storage));
    let (column, state, before, points) = execute_planned(frame, &node, &requested.marks, true)?;
    drop(requested.marks);
    let live = publication_inputs(&column, state.as_ref(), before.as_ref());
    let (anchors, anchor_bytes) =
        super::history::publish_checkpoints(frame.with_resident(live), &node, points)?;
    let frame = frame.with_resident(column.allocated_bytes() + anchor_bytes);
    let (state, before) = freeze_endpoints(frame, state, before)?;
    scope.commit();
    Ok((column, state, before, anchors))
}

/// Cache execution requests anchors only for carried recursions. Every node in a
/// chain shares that root request and the same continuation encoder.
pub fn execute_for_cache(
    df: &DataFrame,
    node: &Ast,
    options: IndicatorOptions,
) -> Result<WithCheckpoints> {
    let node = crate::bind::bind_for_execution(df, node)?;
    cache_pass(df, &node, options, 0, 0, |frame, after, before| {
        let (after, before) = freeze_endpoints(frame, after, before)?;
        Ok([after, before])
    })
}

/// Compute a cached column and prepare both endpoints for reuse by scalar refresh.
#[doc(hidden)]
pub fn execute_for_live_cache(
    df: &DataFrame,
    node: &Ast,
    options: IndicatorOptions,
    resident: u128,
) -> Result<WithCheckpoints<StateBuffer>> {
    execute_for_live_cache_in(
        Frame::from(df).with_options(options),
        node,
        resident,
        &mut MemoryBudget::host_default(),
    )
}

pub(crate) fn execute_for_live_cache_in(
    frame: Frame<'_>,
    node: &Ast,
    resident: u128,
    budget: &mut MemoryBudget,
) -> Result<WithCheckpoints<StateBuffer>> {
    let df = frame.data();
    let options = frame.options();
    let node = match frame.proof() {
        Some(live) => crate::bind::bind_for_live(live, node)?,
        None => crate::bind::bind_for_execution(df, node)?,
    };
    crate::exec::validate_clocks(frame, node.node())?;
    use super::state::inline::{self, InlineRecurrence};
    let recurrence = match node.continuation() {
        Continuation::Own(command) => {
            super::recurrence::typed_codec(&super::bound(command), options)?
                .filter(|(codec, _)| codec.retention_policy() == volas_compute::resume::RetentionPolicy::Fixed)
                .map(|(codec, _)| {
                    let ring_nodes = codec.ring_node_count()?;
                    if ring_nodes != 0 {
                        return Ok::<_, volas_core::VolasError>(None);
                    }
                    let width = codec.ring_state_words()?;
                    let base = df.height().saturating_sub(1).max(1);
                    let both_full = codec.state_words_for_prefix(base)? == width;
                    Ok(Some((ring_nodes, width, both_full)))
                })
                .transpose()?
                .flatten()
        }
        _ => None,
    };
    let inline = recurrence.is_some_and(|(ring_nodes, width, _)| {
        InlineRecurrence::supports(ring_nodes, width.saturating_add(1))
    });
    let wide_kernel = recurrence
        .filter(|&(ring_nodes, _, full)| ring_nodes == 0 && !inline && full && df.height() > 0)
        .map(|(_, width, _)| width);
    let headers = if inline {
        inline::HEADER_BYTES
    } else if let Some(kernel_words) = wide_kernel {
        volas_compute::ring::RingBuffer::required_bytes(&[RingLayout {
            reach: 0,
            slots: 0,
            kernel_words,
        }])?
        .saturating_add(StateBuffer::FROZEN_HEADER_BYTES as u128)
    } else {
        super::recurrence::CACHE_ENDPOINT_HEADERS
    };
    cache_pass_in_budget(
        frame,
        &node,
        resident,
        headers,
        budget,
        |frame, after, before| {
            if let (true, Some(after)) = (inline, after.as_ref()) {
                if InlineRecurrence::supports(0, after.len())
                    && before
                        .as_ref()
                        .is_none_or(|b| InlineRecurrence::supports(0, b.len()))
                {
                    return inline::cache_endpoints(frame, after, before.as_ref());
                }
            }
            if let (Some(width), Some(after_words)) = (wide_kernel, after.as_ref()) {
                let kernel =
                    super::state::typed_words(after_words).filter(|words| words.len() == width);
                let previous = before
                    .as_deref()
                    .and_then(super::state::typed_words)
                    .filter(|words| words.len() == width);
                if let Some(kernel) = kernel.filter(|_| before.is_none() || previous.is_some()) {
                    let input = (after_words.capacity() + before.as_ref().map_or(0, Vec::capacity))
                        as u128
                        * 8;
                    let storage = frame.storage().expect("cache execution is admitted");
                    let mut workspace = StateWorkspace::admit_in(&mut storage.state_credit(
                        "cache recurrence endpoints",
                        input,
                        headers,
                    )?)?;
                    return StateBuffer::kernel_ring_in_workspace(
                        kernel,
                        previous,
                        after_words.len(),
                        super::state::ring::encode_recurrence,
                        &mut workspace,
                    );
                }
            }
            super::recurrence::cache_endpoints(frame, after, before)
        },
    )
}

pub(crate) fn freeze_endpoints(
    frame: Frame<'_>,
    after: Option<Vec<f64>>,
    before: Option<Vec<f64>>,
) -> Result<TerminalStates> {
    let before_bytes = before
        .as_ref()
        .map_or(0, |words| words.capacity() as u128 * 8);
    let after = after
        .map(|words| super::history::freeze(frame.with_resident(before_bytes), words))
        .transpose()?;
    let after_bytes = after.as_deref().map_or(0, |words| {
        size_of_val(words) as u128 + StateWords::OWNED_HEADER_BYTES
    });
    let before = before
        .map(|words| super::history::freeze(frame.with_resident(after_bytes), words))
        .transpose()?;
    Ok((after, before))
}

fn cache_pass<T>(
    df: &DataFrame,
    node: &Ast,
    options: IndicatorOptions,
    resident: u128,
    endpoint_headers: u128,
    endpoints: impl FnOnce(Frame<'_>, Option<Vec<f64>>, Option<Vec<f64>>) -> Result<[Option<T>; 2]>,
) -> Result<WithCheckpoints<T>> {
    cache_pass_in(
        Frame::from(df).with_options(options),
        node,
        resident,
        endpoint_headers,
        endpoints,
    )
}

fn cache_pass_in<T>(
    frame: Frame<'_>,
    node: &Ast,
    resident: u128,
    endpoint_headers: u128,
    endpoints: impl FnOnce(Frame<'_>, Option<Vec<f64>>, Option<Vec<f64>>) -> Result<[Option<T>; 2]>,
) -> Result<WithCheckpoints<T>> {
    cache_pass_in_budget(
        frame,
        node,
        resident,
        endpoint_headers,
        &mut MemoryBudget::host_default(),
        endpoints,
    )
}

fn cache_pass_in_budget<T>(
    frame: Frame<'_>,
    node: &Ast,
    resident: u128,
    endpoint_headers: u128,
    budget: &mut MemoryBudget,
    endpoints: impl FnOnce(Frame<'_>, Option<Vec<f64>>, Option<Vec<f64>>) -> Result<[Option<T>; 2]>,
) -> Result<WithCheckpoints<T>> {
    frame.check_computed_positions()?;
    let want_anchors = crate::lookback::history(node).recursive();
    crate::exec::validate_clocks(frame, node.node())?;
    let (plan, marks) = cache_plan(
        frame,
        node,
        want_anchors,
        resident.saturating_add(endpoint_headers),
    );
    let mut scope = budget.scope();
    let requested = plan.admit(&mut scope, Some(marks))?;
    let frame = frame
        .with_storage(Some(&requested.storage))
        .with_resident(resident);
    let (column, state, before, points) = execute_planned(frame, node, &requested.marks, true)?;
    drop(requested.marks);
    let [state, before] = publication_endpoints([state, before], frame.height());
    let live = publication_inputs(&column, state.as_ref(), before.as_ref());
    let (anchors, anchor_bytes) =
        super::history::publish_checkpoints(frame.with_resident(live), node, points)?;
    let publication = column.allocated_bytes() + anchor_bytes;
    let [state, before] = endpoints(frame.with_resident(publication), state, before)?;
    scope.commit();
    Ok((column, state, before, anchors))
}

fn publication_inputs(
    column: &Column,
    after: Option<&Vec<f64>>,
    before: Option<&Vec<f64>>,
) -> u128 {
    column.allocated_bytes()
        + (after.map_or(0, Vec::capacity) as u128 + before.map_or(0, Vec::capacity) as u128) * 8
}

pub(super) fn execute_marked(
    df: Frame<'_>,
    node: &Ast,
    requested: &[usize],
) -> Result<WithAnchors> {
    let capture = AnchorPlan::for_marks(node, requested, df.options());
    if df.storage().is_some() {
        return execute_planned(df, node, requested, false);
    }
    let plan = DirectiveExecPlan::prepare(
        Some(df),
        node,
        df.height(),
        ExecMode::WithStates,
        capture,
        0,
    )
    .admit(
        &mut MemoryBudget::host_default(),
        None::<std::iter::Empty<usize>>,
    )?;
    execute_planned(df.with_storage(Some(&plan.storage)), node, requested, false)
}

/// The kernel carries its own history. Any unevaluated operand must be readable
/// from a bounded physical tail or from an earlier node's output ring.
pub(super) fn can_carry(node: &Ast, options: IndicatorOptions) -> bool {
    can_carry_prefix(node, options, None)
}

pub(super) fn can_carry_prefix(
    node: &Ast,
    options: IndicatorOptions,
    full_prefix: Option<usize>,
) -> bool {
    let needs_prefix =
        |node: &crate::types::BoundNode| super::needs_observation_prefix(node, options);
    match node.continuation() {
        Continuation::Own(cmd) => {
            !cmd.series.iter().any(needs_prefix)
                && super::recurrence::typed_codec(&super::bound(cmd), options)
                    .is_ok_and(|codec| codec.is_some())
        }
        Continuation::Chain(plan) => {
            // An observation window can evaluate from a complete output prefix.
            (!needs_prefix(&plan.top) || full_prefix.is_some_and(|rows| rows <= plan.span))
                && plan.nodes.iter().all(|child| can_carry(child, options))
        }
        Continuation::None => false,
    }
}

pub(super) fn execute_planned(
    df: Frame<'_>,
    node: &Ast,
    requested: &[usize],
    periodic: bool,
) -> Result<WithAnchors> {
    if !can_carry(node, df.options()) {
        let column = crate::exec::evaluate_node(df, node.node())?;
        return Ok((column, None, None, Default::default()));
    }
    if super::chain::chained(node) {
        return super::chain::evaluate(df, node, requested);
    }
    if let Continuation::Own(cmd) = node.continuation() {
        let cmd = super::bound(cmd);
        crate::exec::special::validate_clocks(&cmd, df.options())?;
        let ops = Operands::new(df, cmd.series);
        if let Some(pass) = super::recurrence::typed_pass(&ops, &cmd, requested, periodic)? {
            return Ok(pass);
        }
    }
    let column = crate::exec::evaluate_node(df, node.node())?;
    Ok((column, None, None, Default::default()))
}

pub(super) type EndpointWords = (Option<Vec<f64>>, Option<Vec<f64>>);
