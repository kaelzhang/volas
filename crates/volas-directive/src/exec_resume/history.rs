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
use volas_core::{Column, DataFrame, MemoryBudget, Result, SliceMode, VolasError};
use volas_compute::IndicatorOptions;

mod binding;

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
    if !proof.proves_checkpoint(prior) {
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
            resident += column.allocated_bytes();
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

pub(crate) fn checkpoint_in(df: Frame<'_>, node: &Ast, state: Option<Vec<f64>>, end: usize, whole: bool) -> Result<Option<Checkpoint>> {
    checkpoint_since(df, node, state, end, whole, df.origin(), None)
}

pub(crate) fn retention_boundary(origin: usize, end: usize, node: &Ast) -> usize {
    origin.saturating_add(end).saturating_sub(crate::lookback::reach(node).resume)
}

pub(crate) fn checkpoint_since(
    df: Frame<'_>, node: &Ast, state: Option<Vec<f64>>, end: usize, whole: bool, since: usize,
    keep_from: Option<usize>,
) -> Result<Option<Checkpoint>> {
    let frame = df.with_resident(Checkpoint::binding_storage_for_batch(1));
    let state = match (state, keep_from) {
        (Some(words), Some(keep)) if end <= frame.height() => {
            Some(super::mavp::seal_record_in(frame, node, &words, end, keep)?.unwrap_or(words))
        }
        (state, _) => state,
    };
    seal_checkpoint(frame, node, state, end, whole, since)
}

pub(crate) fn retain_checkpoint(
    frame: Frame<'_>, node: &Ast, point: Checkpoint, keep_from: usize,
) -> Result<Checkpoint> {
    if point.observation_positions().is_some() {
        return Ok(point);
    }
    if point.has_raw_rows() && bounded_raw_history(node)
        && point.raw_rows > crate::lookback::reach(node).lead()
    {
        let Some((start, _)) = point.raw_span() else { return Ok(point); };
        let resident = checkpoint_bytes(&point);
        let mut names = frame.alloc(point.raw.len(), "retained inputs", resident)?;
        let names_bytes = names.capacity() as u128 * size_of::<String>() as u128;
        let mut columns = frame.alloc(point.raw.len(), "retained input columns", resident + names_bytes)?;
        let mut resident = resident + names_bytes + columns.capacity() as u128 * size_of::<Column>() as u128;
        for (name, column) in &point.raw {
            let name = copy_input_name(frame, name, resident)?;
            resident += name.capacity() as u128;
            names.push(name);
            columns.push(column.clone());
        }
        let data = DataFrame::from_columns(names, columns, point.raw_rows)?;
        let raw = Frame::new(&data, frame.storage_ref()).inherit_storage(frame).with_origin(start)
            .with_proof_opt(frame.proof()).with_resident(resident);
        return Ok(seal_checkpoint(raw, node, None, point.raw_rows, true, start)?.unwrap_or(point));
    }
    Ok(seal_retained_checkpoint_in(frame, node, &point, keep_from)?.unwrap_or(point))
}

pub(crate) fn seal_retained_checkpoint_in(
    frame: Frame<'_>, node: &Ast, point: &Checkpoint, keep_from: usize,
) -> Result<Option<Checkpoint>> {
    let Some(words) = point.state.as_deref() else { return Ok(None); };
    let Some(end) = point.binding().covered.end.checked_sub(frame.origin()) else { return Ok(None); };
    let Some(sealed) = super::mavp::seal_record_in(frame, node, words, end, keep_from)? else { return Ok(None); };
    let frame = frame.with_resident(checkpoint_bytes(point));
    let state = freeze_in(frame, sealed)?;
    let mut proof_budget = frame.sub_budget(1)?;
    Checkpoint::with_state_in(point.binding().clone(), state, &mut proof_budget).map(Some)
}

fn bounded_raw_history(node: &Ast) -> bool {
    window_history::can_trim(node)
}

pub(crate) fn checkpoint_retained_window(
    frame: Frame<'_>, node: &Ast, at: usize,
) -> Result<Option<Checkpoint>> {
    if !bounded_raw_history(node) || !raw_checkpoint_supported(node, frame.options()) {
        return Ok(None);
    }
    let Some(end) = at.checked_sub(frame.origin()).and_then(|offset| offset.checked_add(1)) else {
        return Ok(None);
    };
    if end > frame.height()
        || !super::window_context::retained_suffix_is_exact(frame, node, end, crate::lookback::reach(node))?
    {
        return Ok(None);
    }
    checkpoint_since(frame, node, None, end, true, frame.origin(), None)
}

fn seal_checkpoint(
    df: Frame<'_>, node: &Ast, state: Option<Vec<f64>>, end: usize, whole: bool, since: usize,
) -> Result<Option<Checkpoint>> {
    if end == 0 || end > df.height() { return Ok(None); }
    if let Some(state) = state {
        if !directive_carries_continuation(node) { return Ok(None); }
        let binding = source_binding(df, node, since, end)?;
        super::state::validate_state_record_by(node, &binding.key, df.options(), since, &binding,
            state.len(), |i| state[i])?;
        let state = freeze_in(df, state)?;
        let mut proof_budget = df.sub_budget(1)?;
        return Checkpoint::with_state_in(binding, state, &mut proof_budget).map(Some);
    }
    if !raw_checkpoint_supported(node, df.options()) || !whole || since != df.origin() { return Ok(None); }
    if window_history::supported(node, df.options()) {
        return window_history::seal(df, node, end).map(Some);
    }
    let reach = crate::lookback::reach(node);
    let start = if bounded_raw_history(node) {
        let start = super::window_context::retained_suffix_start(df, node, end, reach)?;
        if end - start > reach.lead() {
            return Err(super::window_context::bounded_history_error(node));
        }
        start
    } else {
        if end > reach.lead() {
            let carried = match node.continuation() {
                crate::types::Continuation::Chain(plan)
                    if plan.nodes.iter().all(|stage| super::states::can_carry(stage, df.options())) =>
                {
                    super::chain::capture(df, node, end)?
                }
                _ => None,
            };
            let state = carried.ok_or_else(|| super::window_context::bounded_history_error(node))?;
            return seal_checkpoint(df, node, Some(state), end, whole, since);
        }
        0
    };
    let mut raw: Vec<(String, Column)> = Vec::new();
    let mut resident = 0;
    let mut save = |name: &str| -> Result<()> {
        if raw.iter().any(|(saved, _)| saved == name) { return Ok(()); }
        let column = crate::operands::input_column(&df, name)?;
        df.reserve(&mut raw, 1, "checkpoint inputs", resident)?;
        let live = resident + raw.capacity() as u128 * size_of::<(String, Column)>() as u128;
        let name = copy_input_name(df, name, live)?;
        let tail = slice_column(df.with_resident(live + name.capacity() as u128), column, start, end)?;
        resident += name.capacity() as u128 + tail.allocated_bytes();
        raw.push((name, tail));
        Ok(())
    };
    let mut result = Ok(());
    all_columns(node.node(), &mut |name| {
        result = save(name);
        result.is_ok()
    });
    continued!(propagate_memory(result)?);
    let bytes = resident + raw.capacity() as u128 * size_of::<(String, Column)>() as u128;
    df.storage().check(end, bytes)?;
    let binding = source_binding(df, node, since + start, end)?;
    let mut proof_budget = df.with_resident(bytes).sub_budget(1)?;
    Checkpoint::with_raw_in(binding, raw, &mut proof_budget).map(Some)
}

pub(crate) fn freeze_in(frame: Frame<'_>, words: Vec<f64>) -> Result<StateWords> {
    let compact = if words.capacity() > words.len() { words.len() as u128 * 8 } else { 0 };
    let bytes = words.capacity() as u128 * 8 + compact + StateWords::OWNED_HEADER_BYTES;
    frame.storage().check(words.len(), bytes)?;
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

#[derive(Clone, Copy)]
enum RawMarks {
    None,
    Pending(Option<usize>),
    Periodic { at: usize, last_row: usize },
    Rebind(Option<usize>),
}

struct RawInputs {
    frame: DataFrame,
    origin: usize,
    held: usize,
    pending: Option<usize>,
    admitted: AdmittedDirective,
    resident: u128,
}

/// Join the retained prefix and admit the same pass's output and snapshots
/// before materializing either the joined inputs or the requested marks.
fn join_raw(
    df: Frame<'_>,
    node: &Ast,
    cp: &Checkpoint,
    end: usize,
    marks: RawMarks,
    live_bytes: u128,
    budget: &mut MemoryBudget,
) -> Result<Option<RawInputs>> {
    if !applicable(df, node, cp.binding().history_start, cp)? { return Ok(None); }
    let Some((_, next)) = cp.raw_span() else { return Ok(None); };
    let Some(raw_start) = next.checked_sub(cp.raw_rows) else { return Ok(None); };
    let Some(first) = next.checked_sub(df.origin()) else { return Ok(None); };
    if first > end || end > df.height() { return Ok(None); }
    let held = cp.raw_rows;
    if !cp.raw.iter().all(|(_, c)| c.len() == held) { return Ok(None); }
    let Some(total) = held.checked_add(end - first) else { return Ok(None); };
    let live_bytes = live_bytes.saturating_add(cp.observation_allocated_bytes());
    let schema = volas_core::materialization::hashmap_table_bytes::<String, usize>(cp.raw.len())
        + cp.raw.iter().map(|(name, _)| name.len() as u128).sum::<u128>();
    let mut joined_bytes = (cp.raw.len() as u128)
        .saturating_mul((size_of::<String>() + size_of::<Column>()) as u128)
        .saturating_add(live_bytes + schema);
    for (n, c) in &cp.raw {
        let frame_col = crate::operands::input_column(&df, n)?;
        joined_bytes = joined_bytes
            .saturating_add(n.len() as u128)
            .saturating_add(c.allocated_bytes())
            .saturating_add(frame_col.slice_bytes(first, end));
    }
    let indexed = cp.observation_positions().is_some() && top_emits_position(node);
    let position_copy = if indexed { (end - first) as u128 * 8 } else { 0 };
    let mode = ExecMode::RawReplay { raw_rows: held };
    let prepare = |capture| DirectiveExecPlan::prepare(
        Some(df), node, total, mode, capture, joined_bytes.saturating_add(position_copy),
    );
    let pending = match marks {
        RawMarks::Pending(at) | RawMarks::Rebind(at) => at
            .and_then(|at| at.checked_add(1)?.checked_sub(raw_start))
            .filter(|&end| end > held && end <= total),
        _ => None,
    };
    let admitted = match marks {
        RawMarks::Periodic { at, last_row } => {
            let schedule = AnchorSchedule::new(node);
            if schedule.next_end(raw_start, next).is_some() {
                let stop = last_row.min(at).saturating_add(1).saturating_sub(raw_start);
                let (ends, capture) = schedule.range(node, raw_start, raw_start, next, stop);
                prepare(capture).admit(budget, Some(ends))?
            } else if crate::exec_resume::recurrence::directive_carries_continuation(node) {
                return Ok(None);
            } else {
                prepare(AnchorPlan::default()).admit(budget, None::<std::iter::Empty<usize>>)?
            }
        }
        RawMarks::Rebind(_) => {
            let (ends, capture) = AnchorSchedule::new(node).range(node, raw_start, raw_start, next, total);
            prepare(capture).admit(budget, Some(ends))?
        }
        _ => {
            let mark = pending.filter(|&end| end + 1 < total);
            let capture = AnchorPlan::for_marks(node, mark.as_slice(), df.options());
            prepare(capture).admit(budget, Some(mark.into_iter()))?
        }
    };
    let mark_bytes = live_bytes + admitted.marks.capacity() as u128 * size_of::<usize>() as u128;
    let mut names = admitted.storage.alloc_vec(cp.raw.len(), mark_bytes)?;
    let name_bytes = names.capacity() as u128 * size_of::<String>() as u128;
    let mut cols = admitted.storage.alloc_vec(cp.raw.len(), mark_bytes + name_bytes)?;
    let mut resident = mark_bytes + name_bytes + cols.capacity() as u128 * size_of::<Column>() as u128;
    for (n, c) in &cp.raw {
        let frame_col = crate::operands::input_column(&df, n)?;
        let active = df.with_storage(&admitted.storage).with_resident(resident);
        let tail = slice_column(active, frame_col, first, end)?;
        let Some(col) = propagate_memory(c.clone().join_lossless_in(&tail, &admitted.storage, resident + frame_col.slice_bytes(first, end)))?
        else { return Ok(None); };
        drop(tail);
        let name = copy_input_name(active, n, col.allocated_bytes())?;
        resident += col.allocated_bytes() + name.capacity() as u128;
        names.push(name);
        cols.push(col);
    }
    resident += schema;
    admitted.storage.check(total, resident)?;
    let frame = continued!(propagate_memory(DataFrame::from_columns(names, cols, total))?);
    Ok(Some(RawInputs { frame, origin: raw_start, held, pending, admitted, resident }))
}

/// Values, terminal states, and optional pending checkpoint from a raw warm-up replay.
pub type RawReplay = (Column, Option<Vec<f64>>, Option<Vec<f64>>, Option<Checkpoint>);

pub(crate) struct RawReplayPass {
    pub replay: RawReplay,
    pub anchors: Vec<Checkpoint>,
    pub anchor_bytes: u128,
}

/// Replay a raw warm-up checkpoint over `df` through its last row in one pass, returning
/// the rows after the checkpoint, the terminal and penultimate states, and an optional
/// checkpoint at absolute row `pending`.
#[cfg(test)]
pub fn replay_raw(
    df: &DataFrame,
    node: &Ast,
    cp: &Checkpoint,
    pending: Option<usize>,
) -> Result<Option<RawReplay>> {
    let node = crate::bind::bind_for_execution(df, node)?;
    let ws = MemoryBudget::host_default().workspace("raw replay");
    replay_raw_in(Frame::new(df, &ws).with_options(cp.binding().options), &node, cp, df.height(), pending)
}

pub(crate) fn replay_raw_in(
    df: Frame<'_>, node: &Ast, cp: &Checkpoint, end: usize, pending: Option<usize>,
) -> Result<Option<RawReplay>> {
    replay_raw_pass(df, node, cp, end, RawMarks::Pending(pending)).map(|result| result.map(|pass| pass.replay))
}

pub(crate) fn replay_rebound_raw(
    df: Frame<'_>, node: &Ast, cp: &Checkpoint, end: usize, pending: Option<usize>,
) -> Result<Option<RawReplayPass>> {
    replay_raw_pass(df, node, cp, end, RawMarks::Rebind(pending))
}

fn replay_raw_pass(
    df: Frame<'_>, node: &Ast, cp: &Checkpoint, end: usize, marks: RawMarks,
) -> Result<Option<RawReplayPass>> {
    if !raw_checkpoint_supported(node, df.options()) || cp.state.is_some() { return Ok(None); }
    let mut budget = df.sub_budget(end)?;
    let Some(RawInputs { frame: joined, origin, held, pending: pending_end, admitted, resident }) =
        join_raw(df, node, cp, end, marks, 0, &mut budget)?
    else { return Ok(None); };
    let frame = Frame::new(&joined, &admitted.storage).with_origin(origin).with_proof_opt(df.proof()).with_resident(resident).with_options(df.options());
    if cp.observation_positions().is_some() {
        let (tail, kept) = window_history::replay(frame, node, cp, pending_end)?;
        return Ok(Some(RawReplayPass {
            replay: (tail, None, None, kept), anchors: Vec::new(), anchor_bytes: 0,
        }));
    }
    let periodic = matches!(marks, RawMarks::Rebind(_));
    let Some((values, last, before, snapshots)) =
        propagate_memory(super::states::execute_planned(frame, node, &admitted.marks, periodic))?
    else { return Ok(None); };
    let kept = if let Some(end) = pending_end {
        let live = values.allocated_bytes()
            + (last.as_ref().map_or(0, Vec::capacity) as u128 + before.as_ref().map_or(0, Vec::capacity) as u128) * 8
            + snapshots.allocated_bytes();
        let frame = frame.with_resident(live);
        let copy = |words: &[f64]| -> Result<Vec<f64>> {
            let mut state = frame.alloc(words.len(), "checkpoint state copy", 0)?;
            state.extend_from_slice(words);
            Ok(state)
        };
        let state = if end == joined.height() {
            last.as_deref().map(copy).transpose()?
        } else if end + 1 == joined.height() {
            before.as_deref().map(copy).transpose()?
        } else {
            match snapshots.iter().find(|(at, _)| *at == end) {
                Some((_, words)) => Some(copy(words)?),
                None => super::initial_state::capture_prefix(frame, node, end)?,
            }
        };
        let keep = retention_boundary(frame.origin(), end, node);
        checkpoint_since(frame, node, state, end, true, frame.origin(), Some(keep))?
    } else { None };
    let live = replay_values_bytes(&values, last.as_ref(), before.as_ref()) + kept.as_ref().map_or(0, checkpoint_bytes);
    let (anchors, anchor_bytes) = if periodic {
        publish_checkpoints(frame.with_resident(live), node, snapshots)?
    } else {
        drop(snapshots);
        (Vec::new(), 0)
    };
    let tail = slice_column(frame.with_resident(live + anchor_bytes), &values, held, joined.height())?;
    Ok(Some(RawReplayPass { replay: (tail, last, before, kept), anchors, anchor_bytes }))
}

fn top_emits_position(node: &Ast) -> bool {
    super::as_command(node.node()).is_some_and(|cmd| cmd.args.spec.emits_position())
}

fn replay_values_bytes(values: &Column, after: Option<&Vec<f64>>, before: Option<&Vec<f64>>) -> u128 {
    values.allocated_bytes() + (after.map_or(0, Vec::capacity) as u128 + before.map_or(0, Vec::capacity) as u128) * 8
}

pub(crate) fn checkpoint_bytes(point: &Checkpoint) -> u128 {
    point.allocated_bytes()
}

fn checkpoint_payload_bytes(point: &Checkpoint) -> u128 {
    point.allocated_bytes() - Checkpoint::binding_storage_for_points(std::slice::from_ref(point))
}

/// Advance a raw warm-up checkpoint through absolute row `at` in one pass, publishing
/// any periodic anchors strictly before `last_row` along the way.
pub(crate) fn replay_raw_anchors(
    df: Frame<'_>,
    node: &Ast,
    cp: &Checkpoint,
    at: usize,
    last_row: usize,
    budget: &mut MemoryBudget,
) -> Result<Option<(Checkpoint, Vec<Checkpoint>)>> {
    let Some(end) = at.checked_add(1).and_then(|n| n.checked_sub(df.origin())) else { return Ok(None); };
    let keep_raw = bounded_raw_history(node) || cp.observation_positions().is_some();
    let marks = if keep_raw { RawMarks::None } else { RawMarks::Periodic { at, last_row } };
    let Some(RawInputs { frame: joined, origin, admitted, resident, .. }) = join_raw(df, node, cp, end, marks, 0, budget)?
    else { return Ok(None); };
    let frame = Frame::new(&joined, &admitted.storage).with_origin(origin).with_proof_opt(df.proof()).with_resident(resident).with_options(df.options());
    if cp.observation_positions().is_some() {
        let (_, point) = window_history::replay(frame, node, cp, Some(joined.height()))?;
        return Ok(point.map(|point| (point, Vec::new())));
    }
    if keep_raw {
        // A trimmed window proves the retained observations only. A state
        // record would claim that this suffix contains the original prefix.
        return Ok(checkpoint_since(frame, node, None, frame.height(), true, frame.origin(), None)?
            .map(|point| (point, Vec::new())));
    }
    let schedule = AnchorSchedule::new(node);
    let Some((_, after, _, snapshots)) =
        propagate_memory(super::states::execute_planned(frame, node, &admitted.marks, true))?
    else { return Ok(None); };
    let (anchors, retained) = publish_checkpoints(frame.with_resident(after.as_ref().map_or(0, Vec::capacity) as u128 * 8), node, snapshots)?;
    finish_anchor_replay(frame, node, anchors, retained, after, last_row, schedule)
}

/// Recover the terminal and optional penultimate states at absolute row `last` from a
/// raw warm-up checkpoint in one pass.
#[allow(clippy::type_complexity)]
pub(crate) fn replay_raw_states(
    df: Frame<'_>,
    node: &Ast,
    cp: &Checkpoint,
    last: usize,
    keep_before: bool,
) -> Result<Option<(Vec<f64>, Option<Vec<f64>>)>> {
    if cp.observation_positions().is_some() { return Ok(None); }
    let end = last + 1 - df.origin();
    let mut budget = df.sub_budget(end)?;
    let Some(RawInputs { frame: joined, origin, admitted, resident, .. }) =
        join_raw(df, node, cp, end, RawMarks::None, 0, &mut budget)?
    else { return Ok(None); };
    let frame = Frame::new(&joined, &admitted.storage).with_origin(origin).with_proof_opt(df.proof()).with_resident(resident).with_options(df.options());
    let Some((_, after, before, _)) = propagate_memory(super::states::execute_marked(frame, node, &[]))?
    else { return Ok(None); };
    Ok(after.map(|after| (after, before.filter(|_| keep_before))))
}

/// When the entire prefix is still available, wide kernels can publish every
/// periodic point in their batch pass. Stepping a wide kernel at each row would
/// repeatedly copy its carried stage inputs.
pub(crate) fn replay_anchored_prefix(
    df: Frame<'_>, node: &Ast, since: usize, at: usize, last_row: usize, budget: &mut MemoryBudget,
) -> Result<Option<(Checkpoint, Vec<Checkpoint>)>> {
    let Some(start) = since.checked_sub(df.origin()) else { return Ok(None); };
    let Some(end) = at.checked_add(1).and_then(|end| end.checked_sub(df.origin())) else { return Ok(None); };
    budget.transient(|budget| {
        let prefix = df.data().slice_rows_in_budget(start, end, SliceMode::ReadOnly, budget)?;
        let ws = budget.workspace("anchored prefix");
        let input = df.sliced(&prefix, start).with_storage(&ws);
        let schedule = AnchorSchedule::new(node);
        let stop = last_row.min(at).saturating_add(1).saturating_sub(since);
        let (marks, capture) = schedule.range(node, since, since, since, stop);
        let peak_resident = terminal_proof_bytes();
        let admitted = DirectiveExecPlan::prepare(Some(input), node, prefix.height(), ExecMode::WithStates, capture, peak_resident)
            .admit(budget, Some(marks))?;
        let frame = input.with_storage(&admitted.storage)
            .with_resident(admitted.marks.capacity() as u128 * size_of::<usize>() as u128);
        let (_, after, _, states) = super::states::execute_planned(frame, node, &admitted.marks, true)?;
        let (anchors, retained) = publish_checkpoints(frame.with_resident(after.as_ref().map_or(0, Vec::capacity) as u128 * 8), node, states)?;
        finish_anchor_replay(frame, node, anchors, retained, after, last_row, schedule)
    })
}

fn finish_anchor_replay(
    frame: Frame<'_>, node: &Ast, mut anchors: Vec<Checkpoint>, retained: u128, after: Option<Vec<f64>>,
    last_row: usize, schedule: AnchorSchedule,
) -> Result<Option<(Checkpoint, Vec<Checkpoint>)>> {
    let table = anchors.capacity() as u128 * size_of::<Checkpoint>() as u128;
    let Some(point) = seal_checkpoint(frame.with_resident(retained + terminal_proof_bytes()), node, after,
        frame.height(), true, frame.origin())? else { return Ok(None); };
    if point.at < last_row && schedule.contains(frame.origin(), point.at + 1) && point.state.is_some() {
        frame.reserve(&mut anchors, 1, "checkpoint anchors", retained - table + checkpoint_bytes(&point))?;
        anchors.push(point.clone());
    }
    Ok(Some((point, anchors)))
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
        let copy_workspace = input.with_resident(resident).storage();
        let frozen = freeze_in(input.with_resident(resident + proof), state)?;
        let mut proof_budget = input.with_resident(resident).sub_budget(1)?;
        let point = Checkpoint::with_state_in(source_binding(df, node, since, end)?, frozen, &mut proof_budget)?;
        return Ok(Some(Replayed { values, point, copy_workspace }));
    }
    let mut budget = df.sub_budget(end)?;
    let Some(RawInputs { frame: joined, origin, held, admitted, resident, .. }) = join_raw(df, node, cp, end, RawMarks::None, live_bytes, &mut budget)?
    else { return Ok(None); };
    let frame = Frame::new(&joined, &admitted.storage).with_origin(origin).with_proof_opt(df.proof()).with_resident(resident).with_options(df.options());
    if cp.observation_positions().is_some() {
        let (values, point) = window_history::replay(frame, node, cp, Some(joined.height()))?;
        let point = point.expect("requested window checkpoint");
        let copy_workspace = admitted.storage.with_resident(live_bytes + values.allocated_bytes());
        return Ok(Some(Replayed { values, point, copy_workspace }));
    }
    let Some((values, state, _, _)) = propagate_memory(super::states::execute_marked(frame, node, &[]))?
    else { return Ok(None); };
    let frame = frame.with_resident(values.allocated_bytes());
    let Some(point) = checkpoint_in(frame, node, state, joined.height(), true)? else { return Ok(None); };
    let tail = slice_column(frame.with_resident(checkpoint_bytes(&point)), &values, held, joined.height())?;
    let copy_workspace = admitted.storage.with_resident(live_bytes + tail.allocated_bytes());
    Ok(Some(Replayed { values: tail, point, copy_workspace }))
}

#[cfg(test)]
mod tests;
