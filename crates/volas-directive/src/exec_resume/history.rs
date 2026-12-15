//! Checkpoints store exactly the continuation state. Replay is ordinary resume.
//! Recursive warm-up uses the same bounded continuation model as seeded history.
//! A raw checkpoint retains typed inputs for lines without a state codec.

use super::anchor_plan::AnchorPlan;
use super::plan::{AdmittedDirective, AnchorSchedule, DirectiveExecPlan, ExecMode};
use super::recurrence::directive_carries_continuation;
use crate::live::{Checkpoint, CheckpointBinding};
use crate::operands::Frame;
use crate::types::Ast;
use volas_compute::StateWords;
use volas_core::{Column, DataFrame, MemoryBudget, Result, VolasError};
use volas_compute::IndicatorOptions;

mod binding;
mod retention;
use retention::{bounded_raw_history, join_raw, RawInputs, RawMarks};
pub use retention::raw_checkpoint_extent_is_valid;
pub(crate) use retention::{
    checkpoint_in, checkpoint_retained_window, checkpoint_since, replay_anchored_prefix,
    replay_raw_anchors, replay_raw_in, replay_raw_states, replay_rebound_raw,
    retain_checkpoint, retention_boundary, seal_retained_checkpoint_in, RawReplayPass,
};
#[cfg(test)]
use retention::replay_raw;

use binding::binding_for_key;
use super::window_context::copy_input_name;
use super::window_history;
pub(crate) use binding::all_columns;
pub(crate) use binding::{applicable, inputs_present, key_for, key_for_data, source_binding};
pub use binding::{
    checkpoint_history_start_is_valid, checkpoint_history_start_matches, checkpoint_key, checkpoint_raw_columns, same_binding_lineage, validate_checkpoint_record,
};

/// Propagate schema, policy and allocation errors through checkpoint replay.
#[inline]
pub(crate) fn propagate_memory<T>(result: Result<T>) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(
            err @ (VolasError::Memory(_)
            | VolasError::Value(_)
            | VolasError::Directive(_)
            | VolasError::DType(_)
            | VolasError::UnsupportedDType(_)
            | VolasError::Shape(_)
            | VolasError::Overflow(_)
            | VolasError::PrecisionLoss(_)
            | VolasError::InvalidCastValue(_)
            | VolasError::ColumnNotFound(_)),
        ) => Err(err),
        Err(_) => Ok(None),
    }
}

/// Single owner: whether a bound directive may carry a raw checkpoint across
/// head-dropping compaction, slicing, or replay. Routes clock inspection through
/// [`super::window_context::needs_observation_prefix`] (`kernel_uses_observations`)
/// with zero direct `window_clock ==` bypasses.
pub(crate) fn raw_checkpoint_supported(node: &Ast, options: IndicatorOptions) -> bool {
    if bounded_raw_history(node) {
        super::window_context::needs_observation_prefix(node.node(), options)
    } else {
        directive_carries_continuation(node)
            || super::window_context::needs_observation_prefix(node.node(), options)
    }
}


/// Validate a checkpoint's original source proof, then adapt its input schema
/// to the columns the caller will actually execute against. A second call on
/// the destination frame produces the record that can be published there.
pub(crate) fn rebind_boundary<'a>(
    frame: Frame<'_>, node: &Ast, since: usize, point: &'a Checkpoint,
) -> Result<Option<std::borrow::Cow<'a, Checkpoint>>> {
    use crate::live::computed::same_indicator_f64_prefix;
    use std::borrow::Cow;
    use volas_core::column::CastTarget;

    let Some(proof) = frame.proof() else { return Ok(None); };
    let prior = point.binding();
    let next = prior.covered.end;
    if !proof.proves_checkpoint_record(point) {
        return Ok(None);
    }
    let key = key_for_data(frame.data(), node)?;
    if !same_binding_lineage(&key, &prior.key) {
        return Ok(None);
    }
    validate_checkpoint_record(node, &prior.key, frame.options(), since, point)?;
    if key == prior.key {
        return Ok(Some(Cow::Borrowed(point)));
    }
    let binding = proof.checkpoint_binding(key, frame.options(), prior.history_start, next)?;
    let boundary = if let Some(words) = point.state.as_ref() {
        let mut budget = frame.sub_budget(1)?;
        Checkpoint::with_state_in(binding, words.clone(), &mut budget)?
    } else {
        let budget = frame.sub_budget(point.raw_rows)?;
        let mut raw = frame.alloc(point.raw.len(), "raw checkpoint rebind", terminal_proof_bytes())?;
        let mut resident = terminal_proof_bytes() + raw.capacity() as u128 * size_of::<(String, Column)>() as u128;
        for (name, source) in &point.raw {
            let target = crate::operands::input_column(&frame, name)?.dtype();
            let column = if target == source.dtype() {
                source.clone()
            } else {
                let mut cast_budget = budget.workspace("raw checkpoint cast").sub_budget(source.len(), resident)?;
                let cast = match source.astype_in_budget(CastTarget::DType(target), &mut cast_budget) {
                    Ok(cast) => cast,
                    Err(error @ VolasError::Memory(_)) => return Err(error),
                    Err(_) => return Ok(None),
                };
                if !same_indicator_f64_prefix(source, &cast, source.len()) {
                    return Ok(None);
                }
                cast
            };
            if target != source.dtype() {
                let mut census = frame.with_resident(resident).sub_budget(column.len())?;
                let bytes = DataFrame::allocated_storage_bytes_in_budget([source, &column], None, &mut census)?;
                resident += bytes - source.allocated_bytes();
            }
            let name = copy_input_name(frame, name, resident)?;
            resident += name.capacity() as u128;
            raw.push((name, column));
        }
        let mut budget = frame.with_resident(resident - terminal_proof_bytes()).sub_budget(1)?;
        point.rebind_raw_in(binding, raw, &mut budget)?
    };
    validate_checkpoint_record(node, &boundary.binding().key, frame.options(), since, &boundary)?;
    Ok(Some(Cow::Owned(boundary)))
}

pub(crate) fn checkpoint_for_target(
    target: Frame<'_>, node: &Ast, since: usize, point: Checkpoint,
) -> Result<Checkpoint> {
    let rebound = rebind_boundary(target.with_resident(checkpoint_bytes(&point)), node, since, &point)?;
    match rebound {
        Some(std::borrow::Cow::Owned(rebound)) => Ok(rebound),
        Some(std::borrow::Cow::Borrowed(_)) => Ok(point),
        None => Err(VolasError::Value("checkpoint cannot be rebound to the target source".into())),
    }
}

pub(crate) fn checkpoints_for_target(
    target: Frame<'_>, node: &Ast, since: usize, mut points: Vec<Checkpoint>,
) -> Result<Vec<Checkpoint>> {
    let mut resident = anchors_bytes(&points, points.capacity());
    for point in &mut points {
        match rebind_boundary(target.with_resident(resident), node, since, point)? {
            Some(std::borrow::Cow::Owned(rebound)) => {
                resident += terminal_proof_bytes();
                *point = rebound;
            }
            Some(std::borrow::Cow::Borrowed(_)) => {}
            None => return Err(VolasError::Value("anchor cannot be rebound to the target source".into())),
        }
    }
    Ok(points)
}

/// Seal the current computed endpoint with the binding admitted at publication.
pub fn checkpoint_cached(
    df: &crate::live::LiveFrame,
    name: &str,
    budget: &mut MemoryBudget,
) -> Result<Option<Checkpoint>> {
    let Some(node) = df.computed_directive(name) else {
        return Ok(None);
    };
    let Some(binding) = df.computed_state_binding(name, false) else { return Ok(None); };
    let Some(words) = df.copy_computed_checkpoint_words_in(name, budget)? else { return Ok(None); };
    super::state::validate_state_record_by(node, &binding.key, binding.options, binding.history_start,
        binding, words.len(), |i| words[i])?;
    let ws = budget.workspace("directive checkpoint");
    let frame = Frame::live(df, &ws).with_resident(Checkpoint::binding_storage_for_batch(1));
    let state = freeze_in(frame, words)?;
    Checkpoint::with_state_in(binding.clone(), state, budget).map(Some)
}

pub(crate) fn freeze_in(frame: Frame<'_>, words: Vec<f64>) -> Result<StateWords> {
    let mut budget = frame.sub_budget(words.len())?;
    StateWords::from_vec_in(words, &mut budget)
}

pub(crate) fn slice_column(frame: Frame<'_>, column: &Column, start: usize, end: usize) -> Result<Column> {
    crate::exec::slice_operand(column, start, end, &frame.storage())
}

pub(crate) fn clone_checkpoint_in(
    frame: Frame<'_>,
    point: &Checkpoint,
) -> Result<Checkpoint> {
    let mut budget = frame.sub_budget(point.raw_rows.max(1))?;
    point.try_clone_in(&mut budget)
}

/// Form checkpoints from states already published by the computing pass.
#[cfg(test)]
pub(crate) fn checkpoints(df: &DataFrame, node: &Ast, states: Vec<(usize, StateWords)>, options: IndicatorOptions) -> Vec<Checkpoint> {
    let Ok(node) = crate::bind::bind_for_execution(df, node) else { return Vec::new(); };
    let mut budget = MemoryBudget::host_default();
    let ws = budget.workspace("directive checkpoints");
    let records: Vec<_> = checkpoint_words(Frame::new(df, &ws).with_options(options), &node, states)
        .filter_map(Result::ok)
        .collect();
    records
        .into_iter()
        .filter_map(|(binding, state)| Checkpoint::with_state_in(binding, state, &mut budget).ok())
        .collect()
}

pub(super) fn publish_checkpoints(df: Frame<'_>, node: &Ast, states: super::state::FramedBatch) -> Result<(Vec<Checkpoint>, u128)> {
    let count = if directive_carries_continuation(node) {
        states.iter().filter(|(end, _)| valid_checkpoint_end(df, *end)).count()
    } else { 0 };
    if count == 0 { return Ok((Vec::new(), 0)); }
    let proof = Checkpoint::binding_storage_for_batch(count);
    let output = df.alloc(count, "checkpoint anchors", states.allocated_bytes() + proof)?;
    let word_bytes = states.word_bytes;
    let mut proof_budget = df.with_resident(states.allocated_bytes()).sub_budget(count)?;
    let points = Checkpoint::with_state_batch_in(
        output,
        count,
        checkpoint_words(df, node, states.into_records()),
        &mut proof_budget,
    )?;
    let retained = word_bytes + Checkpoint::binding_storage_for_points(&points)
        + points.capacity() as u128 * size_of::<Checkpoint>() as u128;
    Ok((points, retained))
}

fn valid_checkpoint_end(df: Frame<'_>, end: usize) -> bool {
    end > 0 && end <= df.height()
}

fn checkpoint_words<'a>(
    df: Frame<'a>, node: &'a Ast,
    states: impl IntoIterator<Item = (usize, StateWords), IntoIter: 'a>,
) -> impl Iterator<Item = Result<(CheckpointBinding, StateWords)>> + 'a {
    let carries = directive_carries_continuation(node);
    let mut key = None;
    states.into_iter().filter(move |(end, _)| carries && valid_checkpoint_end(df, *end)).map(move |(end, state)| {
        let binding = binding_for_key(df, df.origin(), end, || {
            key.get_or_insert_with(|| {
                key_for_data(df.data(), node)
            })
            .clone()
        })?;
        super::state::validate_state_record_by(node, &binding.key, df.options(), df.origin(), &binding,
            state.len(), |i| state[i])?;
        Ok((binding, state))
    })
}

/// Replay through the frame's row `end - 1` and preserve its boundary state.
/// `since` is the absolute first row of the directive's history.
#[doc(hidden)]
pub fn replay_in_budget(
    df: &DataFrame, node: &Ast, cp: &Checkpoint, end: usize, since: usize, budget: &mut MemoryBudget,
) -> Result<Option<(Column, Checkpoint)>> {
    let node = crate::bind::bind_for_execution(df, node)?;
    let ws = budget.workspace("directive replay");
    let frame = Frame::new(df, &ws).with_options(cp.binding().options);
    let frame = if cp.state.is_some() { frame.with_resident(checkpoint_bytes(cp)) } else { frame };
    let (values, point) = continued!(replay_in(frame, &node, cp, end, since)?);
    let raw_bytes = if cp.state.is_none() { checkpoint_bytes(cp) } else { 0 };
    let frame = frame.with_resident(values.allocated_bytes() + raw_bytes);
    let point = retain_checkpoint(frame, &node, point, frame.origin() + end)?;
    Ok(Some((values, point)))
}

pub(crate) fn replay_in(df: Frame<'_>, node: &Ast, cp: &Checkpoint, end: usize, since: usize) -> Result<Option<(Column, Checkpoint)>> {
    Ok(replay_for(df, node, cp, end, since, 0)?
        .map(|replayed| (replayed.values, replayed.point)))
}

/// Recompute the suffix from a retained boundary and return its live terminal
/// states, which may be absent in warm-up. Each run chooses its stages from the
/// rows it reads. `since` is the absolute first row of the directive's history.
#[doc(hidden)]
pub fn replay_live_in_budget(
    df: &DataFrame, node: &Ast, cp: &Checkpoint, end: usize, since: usize, budget: &mut MemoryBudget,
) -> Result<Option<super::WithStates>> {
    let node = crate::bind::bind_for_execution(df, node)?;
    let ws = budget.workspace("directive replay");
    let frame = Frame::new(df, &ws).with_options(cp.binding().options);
    let (values, after, before) = continued!(replay_live_in(frame, &node, cp, end, since)?);
    let frame = frame.with_resident(values.allocated_bytes() + checkpoint_bytes(cp));
    let (after, before) = super::mavp::seal_endpoints(frame, &node, end, after, before)?;
    let (after, before) = super::states::freeze_endpoints(frame, after, before)?;
    Ok(Some((values, after, before)))
}

type LiveReplay = (Column, Option<Vec<f64>>, Option<Vec<f64>>);

fn live_words(df: Frame<'_>, node: &Ast, words: &[f64]) -> Result<Option<Vec<f64>>> {
    if super::chain::chained(node) {
        return super::chain::live(df, node, words);
    }
    let mut live = df.alloc(words.len(), "live continuation words", size_of_val(words) as u128)?;
    live.extend_from_slice(words);
    Ok(Some(live))
}

pub(crate) fn replay_live_in(
    df: Frame<'_>, node: &Ast, cp: &Checkpoint, end: usize, since: usize,
) -> Result<Option<LiveReplay>> {
    let Some(prev) = end.checked_sub(1) else { return Ok(None); };
    let ok = if cp.state.is_none() {
        raw_checkpoint_supported(node, df.options())
    } else {
        directive_carries_continuation(node)
    };
    if !ok || !applicable(df, node, since, cp)? { return Ok(None); }
    let Some(next) = cp.at.checked_add(1) else { return Ok(None); };
    let Some(first) = next.checked_sub(df.origin()) else { return Ok(None); };
    if first > prev || end > df.height() { return Ok(None); }
    if cp.state.is_none() {
        let Some((values, after, before, _)) = replay_raw_in(df, node, cp, end, None)? else {
            return Ok(None);
        };
        let to_live = |words: Option<Vec<f64>>, extra: u128| -> Result<Option<Option<Vec<f64>>>> {
            match words {
                Some(words) if super::chain::chained(node) => {
                    let Some(live) = super::chain::live(df.with_resident(extra), node, &words)? else {
                        return Ok(None);
                    };
                    Ok(Some(Some(live)))
                }
                other => Ok(Some(other)),
            }
        };
        let Some(before) = to_live(before, values.allocated_bytes())? else { return Ok(None); };
        let before_bytes = before.as_ref().map_or(0, Vec::capacity) as u128 * 8;
        let Some(after) = to_live(after, values.allocated_bytes() + before_bytes)? else { return Ok(None); };
        return Ok(Some((values, after, before)));
    }
    let initial = df.with_resident(checkpoint_bytes(cp));
    if first == prev {
        let Some(replayed_prev) = replay_for(initial, node, cp, prev, since, 0)? else {
            return Ok(None);
        };
        let before = match replayed_prev.point.state {
            Some(words) => {
                let frame = df.with_storage(&replayed_prev.copy_workspace);
                Some(continued!(live_words(frame, node, &words)?))
            }
            None => None,
        };
        let live = before.as_ref().map_or(0, Vec::capacity) as u128 * 8;
        let Some(replayed_end) = replay_for(initial, node, cp, end, since, live)? else {
            return Ok(None);
        };
        let after = match replayed_end.point.state {
            Some(words) => {
                let frame = df.with_storage(&replayed_end.copy_workspace);
                Some(continued!(live_words(frame, node, &words)?))
            }
            None => None,
        };
        return Ok(Some((replayed_end.values, after, before)));
    }
    let Some(replayed_prev) = replay_for(initial, node, cp, prev, since, 0)? else {
        return Ok(None);
    };
    let mut values = replayed_prev.values;
    let prev_point = replayed_prev.point;
    let before = match prev_point.state.as_deref() {
        Some(words) => {
            let frame = df.with_storage(&replayed_prev.copy_workspace);
            Some(continued!(live_words(frame, node, words)?))
        }
        None => None,
    };
    let live = values.allocated_bytes()
        + before.as_ref().map_or(0, Vec::capacity) as u128 * 8
        + checkpoint_bytes(&prev_point);
    let Some(replayed_last) = replay_for(initial, node, &prev_point, end, since, live)? else {
        return Ok(None);
    };
    let after = match replayed_last.point.state.as_ref() {
        Some(words) => {
            let frame = df.with_storage(&replayed_last.copy_workspace);
            Some(continued!(live_words(frame, node, words)?))
        }
        None => None,
    };
    let after_bytes = after.as_ref().map_or(0, Vec::capacity) as u128 * 8;
    let resident = live - values.allocated_bytes()
        + after_bytes + replayed_last.values.allocated_bytes() + checkpoint_bytes(&replayed_last.point);
    let mut budget = df.with_resident(resident).sub_budget(end)?;
    values.append_in_budget(&replayed_last.values, &mut budget)?;
    Ok(Some((values, after, before)))
}

pub(crate) fn checkpoint_bytes(point: &Checkpoint) -> u128 {
    point.allocated_bytes()
}

fn checkpoint_payload_bytes(point: &Checkpoint) -> u128 {
    point.allocated_bytes() - Checkpoint::binding_storage_for_points(std::slice::from_ref(point))
}

pub(super) fn terminal_proof_bytes() -> u128 {
    Checkpoint::binding_storage_for_batch(1)
}

pub(crate) fn anchors_bytes(anchors: &[Checkpoint], capacity: usize) -> u128 {
    capacity as u128 * size_of::<Checkpoint>() as u128
        + anchors.iter().map(checkpoint_payload_bytes).sum::<u128>()
        + Checkpoint::binding_storage_for_points(anchors)
}

struct Replayed {
    values: Column,
    point: Checkpoint,
    copy_workspace: volas_core::materialization::AdmittedWorkspace,
}

fn replay_for(
    df: Frame<'_>, node: &Ast, cp: &Checkpoint, end: usize, since: usize,
    live_bytes: u128,
) -> Result<Option<Replayed>> {
    let ok = if cp.state.is_none() {
        raw_checkpoint_supported(node, df.options())
    } else {
        directive_carries_continuation(node)
    };
    if !ok || !applicable(df, node, since, cp)? { return Ok(None); }
    // the checkpoint is a caller's: its row and its rows are checked, never trusted
    let Some(next) = cp.at.checked_add(1) else { return Ok(None); };
    let Some(first) = next.checked_sub(df.origin()) else { return Ok(None); };
    if first > end || end > df.height() { return Ok(None); }
    match cp.state.as_deref() {
        Some(words) if !super::state::configured(node, words, df.options()) => return Ok(None),
        _ => {}
    }
    if first == end {
        // no rows: no values, of the dtype the directive's own rows have
        let ws = df.storage();
        let (empty, bytes) = df.slice_data_for_execution(first, first, &ws, live_bytes)?;
        let frame = df.sliced(&empty, first).with_resident(bytes.saturating_add(live_bytes));
        let values = continued!(propagate_memory(crate::exec::evaluate_node(frame, node.node()))?);
        let copy_workspace = frame.with_resident(values.allocated_bytes()).storage();
        let copy = frame.with_resident(values.allocated_bytes());
        if cp.observation_positions().is_some() {
            let point = clone_checkpoint_in(copy, cp)?;
            return Ok(Some(Replayed { values, point, copy_workspace }));
        }
        let point = clone_checkpoint_in(copy, cp)?;
        let binding = source_binding(df, node, cp.binding().history_start, end)?;
        let mut proof_budget = frame.with_resident(values.allocated_bytes()).sub_budget(1)?;
        let point = match point.state {
            Some(words) => Checkpoint::with_state_in(binding, words, &mut proof_budget)?,
            None => Checkpoint::with_raw_in(binding, point.raw.into_vec(), &mut proof_budget)?,
        };
        return Ok(Some(Replayed { values, point, copy_workspace }));
    }
    if let Some(state) = &cp.state {
        // A lead kept by another directive may predate this history. Those rows
        // cannot warm up the replay's stateless operands.
        let skip = since.saturating_sub(df.origin());
        let Some(start) = first.checked_sub(skip) else { return Ok(None); };
        let rows = start..end - skip;
        let retained = (skip > 0).then(|| {
            let ws = df.storage();
            df.slice_data_for_execution(skip, end, &ws, live_bytes)
        }).transpose()?;
        let input = retained.as_ref().map_or(df, |(retained, bytes)| {
            df.sliced(retained, skip).with_resident(*bytes)
        });
        let input = input.with_resident(live_bytes);
        // Keep room for the result proof throughout this transaction. Numeric
        // recovery draws only on the remaining request allowance.
        let proof = Checkpoint::binding_storage_for_batch(1);
        let Some((values, state)) = super::resume::resume_for(input.with_resident(proof), node, state, rows, since)? else {
            return Ok(None);
        };
        let resident = values.allocated_bytes();
        let frozen = freeze_in(input.with_resident(resident + proof), state)?;
        let mut proof_budget = input.with_resident(resident).sub_budget(1)?;
        let point = Checkpoint::with_state_in(source_binding(df, node, since, end)?, frozen, &mut proof_budget)?;
        let copy_workspace = input.with_resident(resident + checkpoint_bytes(&point)).storage();
        return Ok(Some(Replayed { values, point, copy_workspace }));
    }
    let raw_resident = if df.proof().is_none() { checkpoint_bytes(cp) } else { 0 };
    let mut budget = df.with_resident(raw_resident).sub_budget(end)?;
    let Some(RawInputs { frame: joined, origin, held, admitted, resident, .. }) = join_raw(df, node, cp, end, RawMarks::None, live_bytes, &mut budget)?
    else { return Ok(None); };
    let frame = Frame::new(&joined, &admitted.storage).with_origin(origin).with_proof_opt(df.proof()).with_resident(resident).with_options(df.options());
    if cp.observation_positions().is_some() {
        let (values, point) = window_history::replay(frame, node, cp, Some(joined.height()))?;
        let point = point.expect("requested window checkpoint");
        let copy_workspace = admitted.storage.with_resident(live_bytes + values.allocated_bytes() + checkpoint_bytes(&point));
        return Ok(Some(Replayed { values, point, copy_workspace }));
    }
    let Some((values, state, _, _)) = propagate_memory(super::states::execute_marked(frame, node, &[]))?
    else { return Ok(None); };
    let frame = frame.with_resident(values.allocated_bytes());
    let Some(point) = checkpoint_in(frame, node, state, joined.height(), true)? else { return Ok(None); };
    let tail = slice_column(frame.with_resident(checkpoint_bytes(&point)), &values, held, joined.height())?;
    let copy_workspace = admitted.storage.with_resident(live_bytes + tail.allocated_bytes() + checkpoint_bytes(&point));
    Ok(Some(Replayed { values: tail, point, copy_workspace }))
}

#[cfg(test)]
mod tests;
