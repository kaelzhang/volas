use volas_core::{Column, MemoryBudget, Result, VolasError};
use volas_core::materialization::MemoryReservation;
use volas_compute::IndicatorOptions;

use crate::exec_resume::history;
use crate::exec_resume::plan::DirectiveExecPlan;
use crate::exec_resume::recurrence::resume_cache_in;
use crate::live::{Checkpoint, CheckpointBinding, CheckpointRef, LiveFrame, StateBuffer};
use crate::operands::Frame;
use crate::types::Ast;

use super::work;

pub(super) fn position_error() -> VolasError {
    VolasError::Value("directive range is out of bounds".into())
}

pub(super) fn window_history_lost(frame: &LiveFrame, name: &str) -> VolasError {
    frame.computed_history_lost(name).cloned().unwrap_or_else(|| {
        crate::exec_resume::window_context::missing_observation_history(name)
    })
}

pub(super) fn publication_binding(
    input: Frame<'_>, node: &Ast, since: usize, end: usize, from: usize,
) -> Result<Option<CheckpointBinding>> {
    if from == end { return Ok(None); }
    history::source_binding(input, node, since, end).map(Some)
}

pub(super) fn recomputed_binding(
    input: Frame<'_>, node: &Ast, since: usize, rows: std::ops::Range<usize>, rebind_window: bool,
) -> Result<Option<CheckpointBinding>> {
    if !rows.is_empty() {
        if let Some(source) = input.proof() {
            if rebind_window || !std::ptr::eq(source.frame(), input.data()) {
                // A materialized lead can use a common dtype for raw rows from both
                // schemas. The binding always describes the destination schema.
                let end = input.origin().checked_add(rows.end).ok_or_else(position_error)?;
                return source.checkpoint_binding(history::key_for(source, node)?, input.options(), since, end).map(Some);
            }
        } else if rebind_window {
            return Err(VolasError::Value("checkpoint range is outside source history".into()));
        }
    }
    publication_binding(input, node, since, rows.end, rows.start)
}

/// Align replay output to the destination, including any already valid rows
/// before a boundary that lies inside the retained margin.
pub(super) fn align_rebound_values(
    target: Frame<'_>, name: &str, next: usize, values: Column,
) -> Result<Column> {
    let origin = target.origin();
    if next < origin {
        return history::slice_column(target.with_resident(values.allocated_bytes()), &values, origin - next, values.len());
    }
    if next == origin {
        return Ok(values);
    }
    let target = target.with_resident(values.allocated_bytes());
    let mut prefix = history::slice_column(target, crate::operands::input_column(&target, name)?, 0, next - origin)?;
    if !values.is_empty() {
        let mut budget = target.sub_budget(target.height())?;
        prefix.append_in_budget(&values, &mut budget)?;
    }
    Ok(prefix)
}

pub(super) struct ResumeSpan {
    pub(super) rows: std::ops::Range<usize>,
    pub(super) since: usize,
    pub(super) mark: Option<usize>,
    pub(super) resident: u128,
    pub(super) replay_only: bool,
}

pub(super) struct PreparedResume {
    pub(super) output: Column,
    pub(super) states: [Option<StateBuffer>; 2],
    pub(super) pending: Option<Option<CheckpointRef>>,
    pub(super) reservation: MemoryReservation,
}

#[cold]
#[inline(never)]
pub(super) fn prepare_resume(
    input: &LiveFrame, node: &Ast, prior: &StateBuffer, span: ResumeSpan, options: IndicatorOptions,
    budget: &mut MemoryBudget,
) -> Result<Option<PreparedResume>> {
    let ResumeSpan { rows, since, mark, resident, replay_only } = span;
    work(rows.len());
    let ws = budget.workspace("cache resume");
    let frame = Frame::live(input, &ws).with_options(options);
    let live = crate::exec::uses_resume_cache(node, options);
    if live && !replay_only {
        let mut temporary = budget.workspace("resume preparation").sub_budget(rows.len(), 0)?;
        let Some(done) = resume_cache_in(input, node, prior, rows, since, mark, options, resident, &mut temporary)? else {
            return Ok(None);
        };
        let pending = mark.map(|end| {
            let credit = |state: &StateBuffer| state.uncredited_bytes(&temporary);
            let endpoint_bytes = if done.final_state.same_allocation(&done.before_last) {
                credit(&done.final_state)
            } else {
                credit(&done.final_state) + credit(&done.before_last)
            };
            let input_bytes = resident + done.output.allocated_bytes() + endpoint_bytes;
            let ws = temporary.workspace("resume checkpoint").with_resident(input_bytes);
            let cp_frame = Frame::live(input, &ws).with_options(options);
            history::checkpoint_since(cp_frame, node, done.marked, end, false, since, Some(
                history::retention_boundary(cp_frame.origin(), end, node),
            ))
            .and_then(|point| point.map(|point| CheckpointRef::admit_owned(point, input_bytes, &mut temporary)).transpose())
        }).transpose()?;
        return prepared_resume(done.output, [Some(done.final_state), Some(done.before_last)], pending, prior, budget).map(Some);
    }

    if !live && !matches!(node.continuation(), crate::types::Continuation::Chain(_)) {
        return Ok(None);
    }
    let mut budget = budget.scope();
    let snapshot = prior.snapshot_for_resume(resident, &mut budget)?;
    // An owned snapshot is already charged to this scope. A borrowed one is
    // included in the uncovered physical endpoint bytes in `resident`.
    if replay_only {
        debug_assert_eq!(rows.len(), 1);
        debug_assert!(mark.is_none());
        let planned = frame.with_resident(resident);
        let storage = match node.continuation() {
            crate::types::Continuation::Own(_) => DirectiveExecPlan::resume_own_in(planned, node, &snapshot, rows.clone(), &mut budget)?,
            crate::types::Continuation::Chain(_) => DirectiveExecPlan::resume_chain_in(planned, node, &snapshot, rows.clone(), &mut budget)?,
            crate::types::Continuation::None => return Ok(None),
        };
        let replay = frame.with_storage(&storage).with_resident(resident);
        let Some((output, after)) = crate::exec_resume::resume::resume_for(
            replay, node, &snapshot, rows, since,
        )? else { return Ok(None); };
        drop(snapshot);
        let mut temporary = budget.workspace("resumed endpoint").sub_budget(output.len(), 0)?;
        let [after, _] = StateBuffer::word_pair_in_budget([Some(after), None], resident + output.allocated_bytes(), &mut temporary)?;
        return prepared_resume(output, [after, Some(prior.clone())], None, prior, &mut budget).map(Some);
    }
    let storage = match node.continuation() {
        crate::types::Continuation::Own(_) => {
            DirectiveExecPlan::resume_own_in(frame.with_resident(resident), node, &snapshot, rows.clone(), &mut budget)?
        }
        crate::types::Continuation::Chain(_) => {
            DirectiveExecPlan::resume_chain_in(frame.with_resident(resident), node, &snapshot, rows.clone(), &mut budget)?
        }
        crate::types::Continuation::None => return Ok(None),
    };
    let frame = frame.with_storage(&storage).with_resident(resident);
    let mut state: Option<Vec<f64>> = None;
    let mut before: Option<Vec<f64>> = None;
    let mut output: Option<Column> = None;
    let mut pending = None;
    let mut pending_bytes = 0;
    let mut from = rows.start;
    for end in [mark.filter(|&end| end < rows.end - 1), Some(rows.end - 1), Some(rows.end)].into_iter().flatten() {
        if end <= from { continue; }
        let live = output.as_ref().map_or(0, Column::allocated_bytes)
            + before.as_ref().map_or(0, |words: &Vec<f64>| words.capacity() as u128 * 8)
            + pending_bytes;
        let state_bytes = state.as_ref().map_or(0, |words: &Vec<f64>| words.capacity() as u128 * 8);
        let active = frame.with_resident(live + state_bytes);
        let current: &[f64] = state.as_deref().unwrap_or(&snapshot);
        let Some((tail, next)) = crate::exec_resume::resume::resume_for(active, node, current, from..end, since)?
        else { return Ok(None); };
        if let Some(output) = &mut output {
            let ws = budget.workspace("resumed rows")
                .with_resident(resident + live + state_bytes + tail.allocated_bytes() + next.capacity() as u128 * 8);
            let mut append = ws.sub_budget(tail.len(), 0)?;
            output.append_in_budget(&tail, &mut append)?;
        } else {
            output = Some(tail);
        }
        before = state.replace(next);
        from = end;
        if mark == Some(end) {
            let current = state.as_ref().expect("state updated after resume step");
            let mut words = active.alloc(current.len(), "checkpoint words", current.capacity() as u128 * 8)?;
            words.extend_from_slice(current);
            let checkpoint = history::checkpoint_since(active, node, Some(words), end, false, since, Some(
                history::retention_boundary(active.origin(), end, node),
            ))?;
            let live = resident
                + output.as_ref().map_or(0, Column::allocated_bytes)
                + before.as_ref().map_or(0, |words| words.capacity() as u128 * 8)
                + current.capacity() as u128 * 8;
            let mut temporary = budget.workspace("pending resume checkpoint").sub_budget(1, live)?;
            pending = Some(checkpoint.map(|point| {
                pending_bytes = history::checkpoint_bytes(&point) + CheckpointRef::HEADER_BYTES as u128;
                CheckpointRef::admit_owned(point, 0, &mut temporary)
            }).transpose()?);
        }
    }
    drop(snapshot);
    let output = output.expect("resume has at least one row");
    let endpoint_resident = resident + output.allocated_bytes() + pending_bytes;
    let mut temporary = budget.workspace("resumed endpoints").sub_budget(output.len(), 0)?;
    let states = if before.is_some() {
        StateBuffer::word_pair_in_budget([state, before], endpoint_resident, &mut temporary)?
    } else {
        let [after, _] = StateBuffer::word_pair_in_budget([state, None], endpoint_resident, &mut temporary)?;
        [after, Some(prior.clone())]
    };
    prepared_resume(output, states, pending, prior, &mut budget).map(Some)
}

fn prepared_resume(
    output: Column,
    states: [Option<StateBuffer>; 2],
    pending: Option<Option<CheckpointRef>>,
    prior: &StateBuffer,
    budget: &mut MemoryBudget,
) -> Result<PreparedResume> {
    let endpoints = StateBuffer::resident_bytes(states.each_ref().map(|state| {
        state.as_ref().filter(|state| !state.same_allocation(prior))
    }));
    let checkpoint = pending.as_ref().and_then(Option::as_ref)
        .map_or(0, |point| history::checkpoint_bytes(point) + CheckpointRef::HEADER_BYTES as u128);
    let bytes = output.allocated_bytes() + endpoints + checkpoint;
    let reservation = MemoryReservation::try_reserve(budget, output.len(), bytes, "prepared cache resume")?;
    Ok(PreparedResume { output, states, pending, reservation })
}

pub(super) struct PreparedRawRebind {
    pub(super) previous_boundary: CheckpointBinding,
    pub(super) boundary: Checkpoint,
    pub(super) source_binding: CheckpointBinding,
    pub(super) values: Column,
    pub(super) after: Option<volas_compute::StateWords>,
    pub(super) before: Option<volas_compute::StateWords>,
    pub(super) kept: Option<Checkpoint>,
    pub(super) anchors: Vec<Checkpoint>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "raw rebind preparation carries replay coordinates and failure closure"
)]
pub(super) fn prepare_raw_rebind(
    target: Frame<'_>,
    input: Frame<'_>,
    name: &str,
    node: &Ast,
    old: &Checkpoint,
    execution_boundary: &Checkpoint,
    boundary_bytes: u128,
    since: usize,
    pending: Option<usize>,
    fail: &impl Fn() -> VolasError,
) -> Result<PreparedRawRebind> {
    use crate::exec_resume::{freeze_endpoints, history::checkpoint_bytes, publication_endpoints};
    use volas_compute::StateWords;

    let end = target.origin().checked_add(target.height()).and_then(|end| end.checked_sub(input.origin()))
        .ok_or_else(position_error)?;
    let live = input.with_resident(boundary_bytes);
    let history::RawReplayPass {
        replay: (values, after, before, kept),
        anchors,
        anchor_bytes,
    } = history::replay_rebound_raw(live, node, execution_boundary, end, pending)?.ok_or_else(fail)?;
    let [after, before] = publication_endpoints([after, before], target.height());
    let replay_resident =
        values.allocated_bytes() + kept.as_ref().map_or(0, checkpoint_bytes) + anchor_bytes;
    let (after, before) = freeze_endpoints(live.with_resident(replay_resident), after, before)?;
    let endpoint_bytes: u128 = [&after, &before]
        .into_iter()
        .flatten()
        .map(StateWords::allocated_bytes)
        .sum();
    let target = target.with_resident(boundary_bytes + replay_resident - values.allocated_bytes() + endpoint_bytes);
    let next = execution_boundary.binding().covered.end;
    let values = align_rebound_values(target, name, next, values)?;
    let target = target.with_resident(values.allocated_bytes());
    let previous_boundary = old.binding().clone();
    let target_boundary = history::rebind_boundary(target, node, since, old)?.ok_or_else(fail)?;
    let boundary = match target_boundary {
        std::borrow::Cow::Borrowed(point) => history::clone_checkpoint_in(target, point)?,
        std::borrow::Cow::Owned(point) => point,
    };
    let target = target.with_resident(boundary.rebound_bytes_in(old, &mut target.sub_budget(1)?)?);
    let kept = kept.map(|point| history::checkpoint_for_target(target, node, since, point)).transpose()?;
    let anchors = history::checkpoints_for_target(target, node, since, anchors)?;
    let source_binding = history::source_binding(target, node, since, target.height())?;
    Ok(PreparedRawRebind {
        previous_boundary,
        boundary,
        source_binding,
        values,
        after,
        before,
        kept,
        anchors,
    })
}

pub(super) type PreparedRawReplay = (
    Column,
    Option<volas_compute::StateWords>,
    Option<volas_compute::StateWords>,
    Option<Checkpoint>,
);

pub(super) fn prepare_raw_replay(
    frame: Frame<'_>,
    node: &Ast,
    checkpoint: &Checkpoint,
    (height, end): (usize, usize),
    pending: Option<usize>,
    fail: &impl Fn() -> VolasError,
) -> Result<PreparedRawReplay> {
    use crate::exec_resume::{freeze_endpoints, history::checkpoint_bytes, publication_endpoints};

    let (tail, after, before, kept) =
        history::replay_raw_in(frame, node, checkpoint, end, pending)?.ok_or_else(fail)?;
    let frame =
        frame.with_resident(tail.allocated_bytes() + kept.as_ref().map_or(0, checkpoint_bytes));
    let [after, before] = publication_endpoints([after, before], height);
    let (after, before) = freeze_endpoints(frame, after, before)?;
    Ok((tail, after, before, kept))
}

pub(super) fn prepare_stateful_replay(
    frame: Frame<'_>,
    node: &Ast,
    checkpoint: &Checkpoint,
    (df_origin, from_off, end, since): (usize, usize, usize, usize),
    pending: Option<usize>,
    fail: &impl Fn() -> VolasError,
) -> Result<(Column, [Option<Checkpoint>; 3], Option<Checkpoint>)> {
    use crate::exec_resume::history::checkpoint_bytes;

    // the replay's stops, in `df`'s rows: the pending row's, the row before the last, the last
    let stop = pending
        .and_then(|p| p.checked_sub(df_origin))
        .filter(|&t| t >= from_off && t + 2 < end);
    let mut tail: Option<volas_core::Column> = None;
    let mut points = [None, None, None];
    let ends = [stop.map(|t| t + 1), Some(end - 1), Some(end)];
    for (slot, end) in ends
        .into_iter()
        .enumerate()
        .filter_map(|(slot, end)| Some((slot, end?)))
    {
        let at = points[..slot]
            .iter()
            .rev()
            .flatten()
            .next()
            .unwrap_or(checkpoint);
        let resident = tail.as_ref().map_or(0, Column::allocated_bytes)
            + points.iter().flatten().map(checkpoint_bytes).sum::<u128>();
        let (part, next) = history::replay_in(frame.with_resident(resident), node, at, end, since)?
            .ok_or_else(fail)?;
        if !part.is_empty() {
            match &mut tail {
                Some(tail) => {
                    let resident = resident - tail.allocated_bytes()
                        + checkpoint_bytes(&next) + part.allocated_bytes();
                    let mut budget = frame.with_resident(resident).sub_budget(end)?;
                    tail.append_in_budget(&part, &mut budget)?;
                }
                None => tail = Some(part),
            }
        }
        points[slot] = Some(next);
    }
    let kept = pending.and_then(|p| points.iter().flatten().find(|cp| cp.at == p));
    let sealed = kept
        .map(|point| {
            let keep = history::retention_boundary(0, point.at.saturating_add(1), node);
            history::seal_retained_checkpoint_in(frame, node, point, keep)
        })
        .transpose()?
        .flatten();
    let tail = tail.expect("a replay advances rows");
    Ok((tail, points, sealed))
}

pub(crate) fn validate_restored_window(
    live: &LiveFrame, node: &Ast, point: &Checkpoint, options: IndicatorOptions,
    budget: &mut MemoryBudget,
) -> Result<()> {
    budget.transient(|scope| {
        let lead = live.origin().saturating_sub(point.binding().covered.end);
        let led = (lead > 0).then(|| live.led_in(live, lead, scope)).transpose()?;
        let source = led.as_ref().unwrap_or(live);
        let workspace = scope.workspace("restored checkpoint replay");
        let resident = led.as_ref().map_or(Ok(0), |lead| lead.materialized_lead_bytes(scope))?;
        let frame = Frame::live(source, &workspace)
            .with_proof(live).with_options(options).with_resident(resident);
        history::replay_raw_in(frame, node, point, source.height(), None)?
            .ok_or_else(|| VolasError::Value("invalid checkpoint window history".into()))?;
        Ok(())
    })
}
