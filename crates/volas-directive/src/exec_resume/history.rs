//! Checkpoints store exactly the continuation state. Replay is ordinary resume.
//! Recursive warm-up uses the same bounded continuation model as seeded history.
//! A raw checkpoint retains typed inputs for lines without a state codec.

use std::collections::HashSet;
use std::fmt::Write;
use std::sync::Arc;
use volas_core::{Checkpoint, CheckpointBinding, Column, DataFrame, DType, IndicatorOptions, Result, StateWords, VolasError};
use crate::types::{Ast, BoundNode, Node};
use super::anchor_plan::AnchorPlan;
use super::plan::{AdmittedDirective, AnchorSchedule, DirectiveExecPlan, ExecMode};
use crate::operands::Frame;
#[cfg(test)]
use volas_core::MemoryBudget;

/// Propagate schema, policy and allocation errors through checkpoint replay.
#[inline]
pub(crate) fn propagate_memory<T>(result: Result<T>) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(err @ (VolasError::Memory(_) | VolasError::Value(_) | VolasError::DType(_) | VolasError::Shape(_) | VolasError::Overflow(_) | VolasError::ColumnNotFound(_))) => Err(err),
        Err(_) => Ok(None),
    }
}

fn supported(node: &Ast) -> bool {
    !matches!(node.continuation(), crate::types::Continuation::None)
}

fn all_columns(node: &BoundNode, accepts: &mut impl FnMut(&str) -> bool) -> bool {
    match node {
        Node::Data(n) => accepts(n),
        Node::Name(n) if super::as_command(node).is_none() => accepts(n),
        Node::Command(_) | Node::Name(_) => {
            let cmd = super::as_command(node).expect("a bound command or a command name");
            cmd.args.spec.series.iter().enumerate().all(|(i, default)| {
                match crate::exec::operand(&cmd.series, i) {
                    Some(s) => all_columns(s, accepts),
                    None => accepts(default),
                }
            })
        }
        Node::Unary { operand, .. } => all_columns(operand, accepts),
        Node::Binary { left, right, .. } => all_columns(left, accepts) && all_columns(right, accepts),
        Node::Scalar(_) => true,
    }
}

/// Whether the retained schema contains every physical input of the bound directive.
pub fn inputs_present(node: &Ast, frame: &DataFrame) -> bool {
    all_columns(node.node(), &mut |name| frame.has_column(name))
}

/// Identity of a bound directive and its ordered resolved input schema.
pub fn checkpoint_key(node: &Ast, source_dtype: impl Fn(&str) -> Option<DType>) -> Result<Arc<str>> {
    fn field(key: &mut String, value: &str) {
        write!(key, "{}:", value.len()).expect("writing to a String");
        key.push_str(value);
    }

    fn source(key: &mut String, name: &str, dtype: &impl Fn(&str) -> Option<DType>) -> Result<()> {
        let dtype = dtype(name).ok_or_else(|| VolasError::ColumnNotFound(name.to_owned()))?;
        field(key, "data");
        field(key, name);
        field(key, &dtype.to_string());
        Ok(())
    }

    fn inputs(key: &mut String, node: &BoundNode, dtype: &impl Fn(&str) -> Option<DType>) -> Result<()> {
        let command = |key: &mut String, cmd: &crate::types::Command<crate::types::Bound>| {
            field(key, "command");
            field(key, &cmd.name);
            field(key, cmd.sub.as_deref().unwrap_or_default());
            field(key, &cmd.args.values.len().to_string());
            for arg in &cmd.args.values {
                field(key, &arg.to_token());
            }
            field(key, &cmd.args.spec.series.len().to_string());
            for (slot, role) in cmd.args.spec.series.iter().enumerate() {
                field(key, role);
                match crate::exec::operand(&cmd.series, slot) {
                    Some(operand) => inputs(key, operand, dtype)?,
                    None => source(key, role, dtype)?,
                }
            }
            Ok(())
        };
        match node {
            Node::Data(name) => source(key, name, dtype),
            Node::Name(name) => {
                if dtype(name).is_some() {
                    source(key, name, dtype)
                } else if let Ok(cmd) = crate::bind::bind_bare(name) {
                    command(key, &cmd)
                } else {
                    source(key, name, dtype)
                }
            }
            Node::Command(cmd) => command(key, cmd),
            Node::Scalar(number) => {
                field(key, "literal");
                field(key, if matches!(number, crate::types::Number::Int(_)) { "int" } else { "float" });
                field(key, &number.token());
                Ok(())
            }
            Node::Unary { op, operand } => {
                field(key, match op { crate::types::UnaryOp::Not => "not", crate::types::UnaryOp::Neg => "neg" });
                inputs(key, operand, dtype)
            }
            Node::Binary { left, op, right } => {
                field(key, op.token());
                inputs(key, left, dtype)?;
                inputs(key, right, dtype)
            }
        }
    }

    let mut key = String::new();
    field(&mut key, &crate::stringify(node));
    inputs(&mut key, node.node(), &source_dtype)?;
    Ok(key.into())
}

pub(crate) fn key_for(frame: &DataFrame, node: &Ast) -> Result<Arc<str>> {
    checkpoint_key(node, |name| {
        (!frame.is_computed(name)).then(|| frame.column(name).ok().map(Column::dtype)).flatten()
    })
}

pub(crate) fn source_binding(
    frame: Frame<'_>, node: &Ast, since: usize, end: usize,
) -> Result<CheckpointBinding> {
    let end = frame.origin().checked_add(end)
        .ok_or_else(|| VolasError::Value("checkpoint end is out of range".into()))?;
    frame.proof().checkpoint_binding(key_for(frame.data(), node)?, frame.options(), since, end)
}

pub(crate) fn applicable(
    frame: Frame<'_>, node: &Ast, since: usize, point: &Checkpoint,
) -> Result<bool> {
    if !frame.proof().proves_checkpoint(point.binding()) {
        return Ok(false);
    }
    let key = key_for(frame.data(), node)?;
    Ok(validate_checkpoint_record(node, &key, frame.options(), since, point).is_ok())
}

pub fn validate_checkpoint_record(
    node: &Ast, key: &str, options: IndicatorOptions, since: usize, point: &Checkpoint,
) -> Result<()> {
    let binding = point.binding();
    let invalid = || VolasError::Value("invalid directive checkpoint".into());
    if binding.key.as_ref() != key || binding.options != options || binding.history_start != since
        || binding.covered.start != since || binding.covered.is_empty()
        || point.at.checked_add(1) != Some(binding.covered.end)
    {
        return Err(invalid());
    }
    if let Some(words) = point.state.as_deref() {
        if point.raw_rows != 0 || !point.raw.is_empty() {
            return Err(invalid());
        }
        return super::state::validate_state_record_by(node, key, options, since, binding, words.len(), |i| words[i]);
    }
    let mut expected = checkpoint_raw_columns(node).ok_or_else(invalid)?;
    if point.raw_span() != Some((since, binding.covered.end))
        || point.raw.len() != expected.len()
        || !point.raw.iter().all(|(name, col)| col.len() == point.raw_rows && expected.remove(name))
    {
        return Err(invalid());
    }
    let raw_key = checkpoint_key(node, |name| {
        point.raw.iter().find(|(input, _)| input == name).map(|(_, column)| column.dtype())
    }).map_err(|_| invalid())?;
    if raw_key.as_ref() != key {
        return Err(invalid());
    }
    Ok(())
}

/// The data column names a raw (unseeded) checkpoint of `node` carries, or `None`
/// when `node` has no continuation and therefore never carries a checkpoint.
pub fn checkpoint_raw_columns(node: &Ast) -> Option<HashSet<String>> {
    if !supported(node) {
        return None;
    }
    let mut seen = HashSet::new();
    all_columns(node.node(), &mut |name| {
        seen.insert(name.to_owned());
        true
    });
    Some(seen)
}

pub fn capture(df: &DataFrame, node: &Ast, end: usize, options: IndicatorOptions) -> Result<Option<Checkpoint>> {
    let node = crate::bind::bind_for_execution(df, node)?;
    if !supported(&node) || end == 0 || end > df.height() { return Ok(None); }
    let frame = Frame::from(df).with_options(options);
    let state = super::prefix::seal(frame, &node, end)?;
    if state.is_none() {
        let prefix = df.slice_data(0, end)?;
        crate::exec::execute(&prefix, &node, options)?;
    }
    checkpoint_in(frame, &node, state, end, true)
}

pub fn checkpoint(df: &DataFrame, node: &Ast, state: Option<Vec<f64>>, end: usize, whole: bool, options: IndicatorOptions) -> Result<Option<Checkpoint>> {
    let node = crate::bind::bind_for_execution(df, node)?;
    checkpoint_in(Frame::from(df).with_options(options), &node, state, end, whole)
}

/// Seal the current computed endpoint with the binding admitted at publication.
pub fn checkpoint_cached(df: &DataFrame, name: &str) -> Result<Option<Checkpoint>> {
    let Some(node) = df.computed_directive(name).and_then(|directive| directive.downcast_ref::<Ast>()) else {
        return Ok(None);
    };
    let Some(binding) = df.computed_state_binding(name, false) else { return Ok(None); };
    let Some(words) = df.copy_computed_checkpoint_words(name)? else { return Ok(None); };
    super::state::validate_state_record_by(node, &binding.key, binding.options, binding.history_start,
        binding, words.len(), |i| words[i])?;
    Checkpoint::with_state(binding.clone(), freeze(Frame::from(df), words)?).map(Some)
}

pub(crate) fn checkpoint_in(df: Frame<'_>, node: &Ast, state: Option<Vec<f64>>, end: usize, whole: bool) -> Result<Option<Checkpoint>> {
    checkpoint_since(df, node, state, end, whole, df.origin())
}

pub(crate) fn checkpoint_since(
    df: Frame<'_>, node: &Ast, state: Option<Vec<f64>>, end: usize, whole: bool, since: usize,
) -> Result<Option<Checkpoint>> {
    if !supported(node) || end > df.height() { return Ok(None); }
    if let Some(state) = state {
        let binding = source_binding(df, node, since, end)?;
        super::state::validate_state_record_by(node, &binding.key, df.options(), since, &binding,
            state.len(), |i| state[i])?;
        return Checkpoint::with_state(binding, freeze(df, state)?).map(Some);
    }
    if !whole || end == 0 || since != df.origin() { return Ok(None); }
    let mut raw: Vec<(String, Column)> = Vec::new();
    let mut resident = 0;
    let mut save = |name: &str| -> Result<()> {
        if raw.iter().any(|(saved, _)| saved == name) { return Ok(()); }
        let column = df.column(name)?;
        df.reserve(&mut raw, 1, "checkpoint inputs", resident)?;
        let live = resident + raw.capacity() as u128 * size_of::<(String, Column)>() as u128;
        let mut bytes = df.alloc(name.len(), "checkpoint input name", live)?;
        bytes.extend_from_slice(name.as_bytes());
        let tail = slice_column(df.with_resident(live + bytes.capacity() as u128), column, 0, end)?;
        resident += bytes.capacity() as u128 + tail.allocated_bytes();
        raw.push((String::from_utf8(bytes).expect("copied UTF-8 column name"), tail));
        Ok(())
    };
    let mut result = Ok(());
    all_columns(node.node(), &mut |name| {
        result = save(name);
        result.is_ok()
    });
    continued!(propagate_memory(result)?);
    Checkpoint::with_raw(source_binding(df, node, since, end)?, raw).map(Some)
}

pub(crate) fn freeze(frame: Frame<'_>, words: Vec<f64>) -> Result<StateWords> {
    if let Some(workspace) = frame.storage() {
        let compact = if words.capacity() > words.len() { words.len() as u128 * 8 } else { 0 };
        workspace.check(words.len(), words.capacity() as u128 * 8 + compact + StateWords::OWNED_HEADER_BYTES)?;
    }
    words.try_into()
}

fn slice_column(frame: Frame<'_>, column: &Column, start: usize, end: usize) -> Result<Column> {
    if let Some(workspace) = frame.storage() {
        workspace.check(end - start, column.slice_bytes(start, end))?;
    }
    column.slice(start, end)
}

pub(crate) fn clone_checkpoint(frame: Frame<'_>, point: &Checkpoint) -> Result<Checkpoint> {
    let Some(storage) = frame.storage() else { return point.try_clone(); };
    if point.state.is_some() { return point.try_clone(); }
    let mut raw = storage.alloc_vec(point.raw.len(), 0)?;
    let mut live = raw.capacity() as u128 * size_of::<(String, Column)>() as u128;
    for (name, column) in &point.raw {
        let mut bytes = storage.alloc_vec(name.len(), live)?;
        bytes.extend_from_slice(name.as_bytes());
        live += bytes.capacity() as u128;
        raw.push((String::from_utf8(bytes).expect("copied UTF-8 column name"), column.clone()));
    }
    Checkpoint::with_raw(point.binding().clone(), raw)
}

/// Form checkpoints from states already published by the computing pass.
pub fn checkpoints(df: &DataFrame, node: &Ast, states: Vec<(usize, volas_core::StateWords)>, options: IndicatorOptions) -> Vec<Checkpoint> {
    let Ok(node) = crate::bind::bind_for_execution(df, node) else { return Vec::new(); };
    checkpoint_words(Frame::from(df).with_options(options), &node, states)
        .filter_map(Result::ok).collect()
}

pub(super) fn publish_checkpoints(df: Frame<'_>, node: &Ast, states: Vec<(usize, volas_core::StateWords)>) -> Result<Vec<Checkpoint>> {
    let live = states.capacity() as u128 * size_of::<(usize, StateWords)>() as u128
        + states.iter().map(|(_, words)| size_of_val(&**words) as u128).sum::<u128>();
    let mut points = df.alloc(states.len(), "checkpoint anchors", live)?;
    for point in checkpoint_words(df, node, states) {
        points.push(point?);
    }
    Ok(points)
}

fn checkpoint_words<'a>(
    df: Frame<'a>, node: &'a Ast, states: Vec<(usize, volas_core::StateWords)>,
) -> impl Iterator<Item = Result<Checkpoint>> + 'a {
    let (supported, height) = (supported(node), df.height());
    states.into_iter().filter(move |(end, _)| supported && *end > 0 && *end <= height).map(move |(end, state)| {
        let binding = source_binding(df, node, df.origin(), end)?;
        super::state::validate_state_record_by(node, &binding.key, df.options(), df.origin(), &binding,
            state.len(), |i| state[i])?;
        Checkpoint::with_state(binding, state)
    })
}

/// Replay through the frame's row `end - 1` and preserve its boundary state.
/// `since` is the absolute first row of the directive's history.
pub fn replay(df: &DataFrame, node: &Ast, cp: &Checkpoint, end: usize, since: usize) -> Result<Option<(Column, Checkpoint)>> {
    let node = crate::bind::bind_for_execution(df, node)?;
    replay_in(Frame::from(df).with_options(cp.binding().options), &node, cp, end, since)
}

pub(crate) fn replay_in(df: Frame<'_>, node: &Ast, cp: &Checkpoint, end: usize, since: usize) -> Result<Option<(Column, Checkpoint)>> {
    Ok(replay_for(df, node, cp, end, since, super::prefix::Use::Preserve, 0)?
        .map(|replayed| (replayed.values, replayed.point)))
}

/// Recompute the suffix from a retained boundary and return its live terminal
/// states, which may be absent in warm-up. Each run chooses its stages from the
/// rows it reads. `since` is the absolute first row of the directive's history.
pub fn replay_live(df: &DataFrame, node: &Ast, cp: &Checkpoint, end: usize, since: usize) -> Result<Option<super::WithStates>> {
    let node = crate::bind::bind_for_execution(df, node)?;
    let frame = Frame::from(df).with_options(cp.binding().options);
    let (values, after, before) = continued!(replay_live_in(frame, &node, cp, end, since)?);
    let (after, before) = super::states::freeze_endpoints(frame.with_resident(values.storage_bytes()), after, before)?;
    Ok(Some((values, after, before)))
}

pub(crate) fn replay_live_in(
    df: Frame<'_>, node: &Ast, cp: &Checkpoint, end: usize, since: usize,
) -> Result<Option<(Column, Option<Vec<f64>>, Option<Vec<f64>>)>> {
    let run = |end, live| -> Result<Option<(Column, Option<Vec<f64>>)>> {
        let Some(replayed) = replay_for(df, node, cp, end, since, super::prefix::Use::Values, live)? else {
            return Ok(None);
        };
        let state = match replayed.point.state {
            Some(words) => {
                let frame = df.with_storage(replayed.copy_workspace.as_ref());
                Some(continued!(super::prefix::live(frame, node, &words)?))
            }
            None => None,
        };
        Ok(Some((replayed.values, state)))
    };
    let Some(prev) = end.checked_sub(1) else { return Ok(None); };
    let Some((_, before)) = run(prev, 0)? else { return Ok(None); };
    let live = before.as_ref().map_or(0, Vec::capacity) as u128 * 8;
    let Some((values, after)) = run(end, live)? else { return Ok(None); };
    Ok(Some((values, after, before)))
}

#[derive(Clone, Copy)]
enum RawMarks {
    None,
    Pending(Option<usize>),
    Periodic { at: usize, last_row: usize },
}

struct RawInputs {
    frame: DataFrame,
    held: usize,
    pending: Option<usize>,
    admitted: AdmittedDirective,
    resident: u128,
}

/// Join the retained prefix and admit the same pass's output and snapshots
/// before materializing either the joined inputs or the requested marks.
fn join_raw(df: Frame<'_>, node: &Ast, cp: &Checkpoint, end: usize, marks: RawMarks, live_bytes: u128) -> Result<Option<RawInputs>> {
    if !applicable(df, node, cp.binding().history_start, cp)? { return Ok(None); }
    let Some((raw_start, next)) = cp.raw_span() else { return Ok(None); };
    let Some(first) = next.checked_sub(df.origin()) else { return Ok(None); };
    if first > end || end > df.height() { return Ok(None); }
    let held = cp.raw_rows;
    if !cp.raw.iter().all(|(_, c)| c.len() == held) { return Ok(None); }
    let Some(total) = held.checked_add(end - first) else { return Ok(None); };
    let schema = volas_core::materialization::hashmap_table_bytes::<String, usize>(cp.raw.len())
        + cp.raw.iter().map(|(name, _)| name.len() as u128).sum::<u128>();
    let mut joined_bytes = (cp.raw.len() as u128)
        .saturating_mul((size_of::<String>() + size_of::<Column>()) as u128)
        .saturating_add(live_bytes + schema);
    for (n, c) in &cp.raw {
        let frame_col = df.column(n)?;
        joined_bytes = joined_bytes
            .saturating_add(n.len() as u128)
            .saturating_add(c.storage_bytes())
            .saturating_add(frame_col.slice_bytes(first, end));
    }
    let mode = ExecMode::RawReplay { raw_rows: held };
    let prepare = |capture| DirectiveExecPlan::prepare(Some(df), node, total, mode, capture, joined_bytes);
    let pending = match marks {
        RawMarks::Pending(at) => at
            .and_then(|at| at.checked_add(1)?.checked_sub(raw_start))
            .filter(|&end| end > held && end <= total),
        _ => None,
    };
    let admitted = match marks {
        RawMarks::Periodic { at, last_row } => {
            let schedule = AnchorSchedule::new(node);
            if schedule.next_end(raw_start, next).is_none() { return Ok(None); }
            let stop = last_row.min(at).saturating_add(1).saturating_sub(raw_start);
            let (ends, capture) = schedule.range(node, raw_start, raw_start, next, stop, false);
            prepare(capture).admit_replay(df, Some(ends))?
        }
        _ => {
            let mark = pending.filter(|&end| end + 1 < total);
            let capture = AnchorPlan::for_marks(node, mark.as_slice());
            prepare(capture).admit_replay(df, Some(mark.into_iter()))?
        }
    };
    let mark_bytes = live_bytes + admitted.marks.capacity() as u128 * size_of::<usize>() as u128;
    let mut names = admitted.storage.alloc_vec(cp.raw.len(), mark_bytes)?;
    let name_bytes = names.capacity() as u128 * size_of::<String>() as u128;
    let mut cols = admitted.storage.alloc_vec(cp.raw.len(), mark_bytes + name_bytes)?;
    let mut resident = mark_bytes + name_bytes + cols.capacity() as u128 * size_of::<Column>() as u128;
    for (n, c) in &cp.raw {
        let frame_col = df.column(n)?;
        let active = df.with_storage(Some(&admitted.storage)).with_resident(resident);
        let tail = slice_column(active, frame_col, first, end)?;
        let Some(col) = propagate_memory(c.clone().join_lossless_in(&tail, admitted.storage.clone(), resident + frame_col.slice_bytes(first, end)))?
        else { return Ok(None); };
        drop(tail);
        let mut name = admitted.storage.alloc_vec(n.len(), resident + col.allocated_bytes())?;
        name.extend_from_slice(n.as_bytes());
        resident += col.allocated_bytes() + name.capacity() as u128;
        names.push(String::from_utf8(name).expect("copied UTF-8 column name"));
        cols.push(col);
    }
    resident += schema;
    admitted.storage.check(total, resident)?;
    let joined = continued!(propagate_memory(DataFrame::from_columns(names, cols, total))?);
    let frame = continued!(propagate_memory(joined.with_origin(raw_start))?);
    Ok(Some(RawInputs { frame, held, pending, admitted, resident }))
}

/// Values, terminal states, and optional pending checkpoint from a raw warm-up replay.
pub type RawReplay = (Column, Option<Vec<f64>>, Option<Vec<f64>>, Option<Checkpoint>);

/// Replay a raw warm-up checkpoint over `df` through its last row in one pass, returning
/// the rows after the checkpoint, the terminal and penultimate states, and an optional
/// checkpoint at absolute row `pending`.
pub fn replay_raw(
    df: &DataFrame,
    node: &Ast,
    cp: &Checkpoint,
    pending: Option<usize>,
) -> Result<Option<RawReplay>> {
    let node = crate::bind::bind_for_execution(df, node)?;
    replay_raw_in(Frame::from(df).with_options(cp.binding().options), &node, cp, pending)
}

pub(crate) fn replay_raw_in(df: Frame<'_>, node: &Ast, cp: &Checkpoint, pending: Option<usize>) -> Result<Option<RawReplay>> {
    if !supported(node) || cp.state.is_some() { return Ok(None); }
    let Some(RawInputs { frame: joined, held, pending: pending_end, admitted, resident }) =
        join_raw(df, node, cp, df.height(), RawMarks::Pending(pending), 0)?
    else { return Ok(None); };
    let frame = Frame::from(&joined).with_proof(df.proof()).with_storage(Some(&admitted.storage)).with_resident(resident).with_options(df.options());
    let Some((values, last, before, snapshots)) =
        propagate_memory(super::states::execute_planned(frame, node, &admitted.marks, false))?
    else { return Ok(None); };
    let kept = if let Some(end) = pending_end {
        let live = values.storage_bytes()
            + (last.as_ref().map_or(0, Vec::capacity) as u128 + before.as_ref().map_or(0, Vec::capacity) as u128) * 8
            + snapshots.capacity() as u128 * size_of::<(usize, volas_core::StateWords)>() as u128
            + snapshots.iter().map(|(_, words)| size_of_val(&**words) as u128).sum::<u128>();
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
                None => super::initial_state::initial_state_in(frame, node, end)?,
            }
        };
        checkpoint_in(frame, node, state, end, true)?
    } else { None };
    drop(snapshots);
    let live = replay_values_bytes(&values, last.as_ref(), before.as_ref()) + kept.as_ref().map_or(0, checkpoint_bytes);
    let tail = slice_column(frame.with_resident(live), &values, held, joined.height())?;
    Ok(Some((tail, last, before, kept)))
}

fn replay_values_bytes(values: &Column, after: Option<&Vec<f64>>, before: Option<&Vec<f64>>) -> u128 {
    values.storage_bytes() + (after.map_or(0, Vec::capacity) as u128 + before.map_or(0, Vec::capacity) as u128) * 8
}

pub(crate) fn checkpoint_bytes(point: &Checkpoint) -> u128 {
    point.state.as_ref().map_or(0, |words| size_of_val(&**words) as u128 + StateWords::OWNED_HEADER_BYTES)
        + point.raw.capacity() as u128 * size_of::<(String, Column)>() as u128
        + point.raw.iter().map(|(name, col)| name.capacity() as u128 + col.allocated_bytes()).sum::<u128>()
}

/// Advance a raw warm-up checkpoint through absolute row `at` in one pass, publishing
/// any periodic anchors strictly before `last_row` along the way.
pub(crate) fn replay_raw_anchors(
    df: Frame<'_>,
    node: &Ast,
    cp: &Checkpoint,
    at: usize,
    last_row: usize,
    _deferred: bool,
) -> Result<Option<(Checkpoint, Vec<Checkpoint>)>> {
    let Some(end) = at.checked_add(1).and_then(|n| n.checked_sub(df.origin())) else { return Ok(None); };
    let marks = RawMarks::Periodic { at, last_row };
    let Some(RawInputs { frame: joined, admitted, resident, .. }) = join_raw(df, node, cp, end, marks, 0)?
    else { return Ok(None); };
    let frame = Frame::from(&joined).with_proof(df.proof()).with_storage(Some(&admitted.storage)).with_resident(resident).with_options(df.options());
    let schedule = AnchorSchedule::new(node);
    let Some((_, after, _, snapshots)) =
        propagate_memory(super::states::execute_planned(frame, node, &admitted.marks, true))?
    else { return Ok(None); };
    let mut anchors = publish_checkpoints(frame.with_resident(after.as_ref().map_or(0, Vec::capacity) as u128 * 8), node, snapshots)?;
    let live = anchors_bytes(&anchors, anchors.capacity());
    let Some(point) = checkpoint_in(frame.with_resident(live), node, after, joined.height(), true)? else { return Ok(None); };
    if point.at < last_row && schedule.contains(joined.origin(), point.at + 1)
        && point.state.is_some()
    {
        let live = anchors.iter().map(checkpoint_bytes).sum::<u128>() + checkpoint_bytes(&point);
        frame.reserve(&mut anchors, 1, "checkpoint anchors", live)?;
        anchors.push(point.clone());
    }
    Ok(Some((point, anchors)))
}

/// Recover the terminal and optional penultimate states at absolute row `last` from a
/// raw warm-up checkpoint in one pass.
pub(crate) fn replay_raw_states(
    df: Frame<'_>,
    node: &Ast,
    cp: &Checkpoint,
    last: usize,
    keep_before: bool,
) -> Result<Option<volas_core::CarriedStates>> {
    let Some(RawInputs { frame: joined, admitted, resident, .. }) =
        join_raw(df, node, cp, last + 1 - df.origin(), RawMarks::None, 0)?
    else { return Ok(None); };
    let frame = Frame::from(&joined).with_proof(df.proof()).with_storage(Some(&admitted.storage)).with_resident(resident).with_options(df.options());
    let Some((_, after, before, _)) = propagate_memory(super::states::execute_marked(frame, node, &[]))?
    else { return Ok(None); };
    Ok(after.map(|after| (after, before.filter(|_| keep_before))))
}

/// When the entire prefix is still available, wide kernels can publish every
/// periodic point in their batch pass. Stepping a wide kernel at each row would
/// repeatedly copy its carried stage inputs.
pub(crate) fn replay_anchored_prefix(
    df: Frame<'_>, node: &Ast, since: usize, at: usize, last_row: usize,
) -> Result<Option<(Checkpoint, Vec<Checkpoint>)>> {
    let Some(start) = since.checked_sub(df.origin()) else { return Ok(None); };
    let Some(end) = at.checked_add(1).and_then(|end| end.checked_sub(df.origin())) else { return Ok(None); };
    let (prefix, bytes) = df.slice_data_for_execution(start, end, df.storage(), 0)?;
    let input = df.sliced(&prefix).with_resident(bytes);
    let schedule = AnchorSchedule::new(node);
    let stop = last_row.min(at + 1).saturating_sub(since);
    let (marks, capture) = schedule.range(node, since, since, since, stop, false);
    let resident = if input.storage().is_some() { 0 } else { bytes };
    let admitted = DirectiveExecPlan::prepare(Some(input), node, prefix.height(), ExecMode::WithStates, capture, resident)
        .admit_replay(input, Some(marks))?;
    let frame = input.with_storage(Some(&admitted.storage))
        .with_resident(resident + admitted.marks.capacity() as u128 * size_of::<usize>() as u128);
    let (_, after, _, states) = super::states::execute_planned(frame, node, &admitted.marks, true)?;
    let mut anchors = publish_checkpoints(frame.with_resident(after.as_ref().map_or(0, Vec::capacity) as u128 * 8), node, states)?;
    let live = anchors.iter().map(checkpoint_bytes).sum::<u128>();
    let Some(point) = checkpoint_in(frame.with_resident(live + anchors.capacity() as u128 * size_of::<Checkpoint>() as u128),
        node, after, prefix.height(), true)? else { return Ok(None); };
    if point.at < last_row && schedule.contains(since, point.at + 1)
        && point.state.is_some()
    {
        frame.reserve(&mut anchors, 1, "checkpoint anchors", live + checkpoint_bytes(&point))?;
        anchors.push(point.clone());
    }
    Ok(Some((point, anchors)))
}

pub(crate) fn anchors_bytes(anchors: &[Checkpoint], capacity: usize) -> u128 {
    capacity as u128 * size_of::<Checkpoint>() as u128 + anchors.iter().map(checkpoint_bytes).sum::<u128>()
}

struct Replayed {
    values: Column,
    point: Checkpoint,
    copy_workspace: Option<volas_core::materialization::AdmittedWorkspace>,
}

fn replay_for(
    df: Frame<'_>, node: &Ast, cp: &Checkpoint, end: usize, since: usize,
    prefix: super::prefix::Use, live_bytes: u128,
) -> Result<Option<Replayed>> {
    if !supported(node) || !applicable(df, node, since, cp)? { return Ok(None); }
    // the checkpoint is a caller's: its row and its rows are checked, never trusted
    let Some(next) = cp.at.checked_add(1) else { return Ok(None); };
    let Some(first) = next.checked_sub(df.origin()) else { return Ok(None); };
    if first > end || end > df.height() { return Ok(None); }
    match cp.state.as_deref() {
        Some(words) if !super::state::configured(node, words, df.options()) => return Ok(None),
        None if cp.raw_span() != Some((since, next)) => return Ok(None),
        _ => {}
    }
    let for_copy = |input: Frame<'_>, rows, state: &[f64]| {
        if input.storage().is_some() || prefix == super::prefix::Use::Preserve {
            return Ok(input.storage());
        }
        DirectiveExecPlan::resume_storage_for(input, node, rows, state, live_bytes).map(Some)
    };
    if first == end {
        // no rows: no values, of the dtype the directive's own rows have
        let (empty, bytes) = df.slice_data_for_execution(first, first, df.storage(), live_bytes)?;
        let frame = df.sliced(&empty).with_resident(bytes);
        let workspace = for_copy(frame, 0, cp.state.as_deref().unwrap_or_default())?;
        let frame = frame.with_storage(workspace.as_ref()).with_resident(live_bytes);
        let values = continued!(propagate_memory(crate::exec::evaluate_node(frame, node.node()))?);
        let copy_workspace = frame.with_resident(values.storage_bytes()).storage();
        let point = clone_checkpoint(frame.with_resident(values.storage_bytes()), cp)?;
        let binding = source_binding(df, node, since, end)?;
        let point = match point.state {
            Some(words) => Checkpoint::with_state(binding, words)?,
            None => Checkpoint::with_raw(binding, point.raw)?,
        };
        return Ok(Some(Replayed { values, point, copy_workspace }));
    }
    if let Some(state) = &cp.state {
        // A lead kept by another directive may predate this history. Those rows
        // cannot warm up the replay's stateless operands.
        let skip = since.saturating_sub(df.origin());
        let Some(start) = first.checked_sub(skip) else { return Ok(None); };
        let rows = start..end - skip;
        let retained = (skip > 0).then(|| df.slice_data_for_execution(skip, end, df.storage(), live_bytes)).transpose()?;
        let input = retained.as_ref().map_or(df, |(retained, bytes)| df.sliced(retained).with_resident(*bytes));
        let working_rows = if let crate::types::Continuation::Own(cmd) = node.continuation() {
            rows.end - super::window_start(cmd, rows.start)
        } else {
            // The supported check has already rejected directives without a continuation.
            let span = continued!(super::state::chain_span(state));
            rows.len() + rows.start.min(span)
        };
        let workspace = for_copy(input, working_rows, state)?;
        let input = input.with_storage(workspace.as_ref()).with_resident(live_bytes);
        let Some((values, state)) = super::resume::resume_for(input, node, state, rows, since, prefix)? else {
            return Ok(None);
        };
        let copy_workspace = input.with_resident(values.storage_bytes()).storage();
        let point = Checkpoint::with_state(
            source_binding(df, node, since, end)?,
            freeze(input.with_resident(values.storage_bytes()), state)?,
        )?;
        return Ok(Some(Replayed { values, point, copy_workspace }));
    }
    let Some(RawInputs { frame: joined, held, admitted, resident, .. }) = join_raw(df, node, cp, end, RawMarks::None, live_bytes)?
    else { return Ok(None); };
    let frame = Frame::from(&joined).with_proof(df.proof()).with_storage(Some(&admitted.storage)).with_resident(resident).with_options(df.options());
    let Some((values, state, _, _)) = propagate_memory(super::states::execute_marked(frame, node, &[]))?
    else { return Ok(None); };
    let frame = frame.with_resident(values.storage_bytes());
    let Some(point) = checkpoint_in(frame, node, state, joined.height(), true)? else { return Ok(None); };
    let tail = slice_column(frame.with_resident(checkpoint_bytes(&point)), &values, held, joined.height())?;
    let copy_workspace = Some(admitted.storage.with_resident(live_bytes + tail.allocated_bytes()));
    Ok(Some(Replayed { values: tail, point, copy_workspace }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_live_refuses_the_retained_copy_without_consuming_the_checkpoint() {
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64((1..=12).map(f64::from).collect())], None).unwrap();
        let node = crate::parse("ema:3").unwrap();
        let state = super::super::initial_state(&df, &node, 8).unwrap().unwrap();
        let checkpoint = Checkpoint::with_state(7, state.clone().try_into().unwrap());
        let cap = super::super::plan::test_workspace(size_of_val(state.as_slice()) * 2 - 1);
        let frame = Frame::from(&df).with_storage(Some(&cap));
        let replayed = replay_for(frame, &node, &checkpoint, 8, 0, super::super::prefix::Use::Values, 0).unwrap().unwrap();
        assert!(replayed.values.is_empty());
        assert_eq!(replayed.point.state.as_deref(), Some(state.as_slice()));
        assert!(matches!(replay_live_in(frame, &node, &checkpoint, 9, 0), Err(VolasError::Memory(_))));
        assert_eq!(checkpoint.state.as_deref(), Some(state.as_slice()));
        assert_eq!(df.column("close").unwrap().as_f64().unwrap()[8], 9.0);
    }

    #[test]
    fn chain_live_refuses_to_grow_the_copy_beside_retained_words() {
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64((1..=32).map(f64::from).collect())], None).unwrap();
        let node = crate::parse("ema:3@(ma:2)").unwrap();
        let state = super::super::initial_state(&df, &node, df.height()).unwrap().unwrap();
        let checkpoint = Checkpoint::with_state(df.height() - 1, state.clone().try_into().unwrap());
        let words = checkpoint.state.as_deref().unwrap();
        let cap = super::super::plan::test_workspace(size_of_val(words) + size_of::<f64>());
        let frame = Frame::from(&df).with_storage(Some(&cap));
        assert!(matches!(super::super::chain::live(frame, &node, words), Err(VolasError::Memory(_))));
        assert_eq!(words, state.as_slice());
        assert_eq!(df.column("close").unwrap().as_f64().unwrap()[31], 32.0);
    }

    #[test]
    fn a_wide_prefix_replay_publishes_a_checkpoint_on_its_final_grid_row() {
        let node = crate::parse("apo:2,100,8@(1)").unwrap();
        let df = DataFrame::from_columns(Vec::new(), Vec::new(), 627).unwrap();
        let (last, anchors) = replay_anchored_prefix((&df).into(), &node, 0, 624, 626).unwrap().unwrap();
        assert_eq!(last.at, 624);
        assert_eq!(anchors.len(), 1);
        let bits = |checkpoint: &Checkpoint| checkpoint.state.as_deref().unwrap().iter().map(|word| word.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&last), bits(&anchors[0]));
        let published = checkpoints(&df, &node, vec![(625, last.state.clone().unwrap())]);
        assert_eq!(published[0].at, 624);
        assert_eq!(bits(&published[0]), bits(&last));
    }

    #[test]
    fn raw_anchor_replay_declines_when_the_next_grid_point_overflows() {
        let origin = usize::MAX - 2;
        let col = Column::f64(vec![1.0, 2.0]);
        let df = DataFrame::new(vec!["close".into()], vec![col.clone()], None)
            .unwrap().with_origin(origin).unwrap();
        let raw = Checkpoint::with_raw(origin, 1, vec![("close".into(), col.slice(0, 1).unwrap())]);
        let node = crate::parse("ema:2").unwrap();
        assert!(join_raw((&df).into(), &node, &raw, 2, RawMarks::None, 0).unwrap().is_some());
        assert!(replay_raw_anchors((&df).into(), &node, &raw, origin + 1, origin + 1, false).unwrap().is_none());
    }

    #[test]
    fn checkpoint_rejects_an_end_outside_the_frame_before_offsetting_it() {
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0])], None)
            .unwrap().with_origin(1).unwrap();
        let node = crate::parse("ema:5").unwrap();
        assert!(checkpoint(&df, &node, Some(vec![]), usize::MAX, true).unwrap().is_none());
    }

    /// A checkpoint is a caller's: the row it names and the rows it holds are checked
    /// against each other and the frame, never trusted — a row past every `usize`, or more
    /// raw rows than the history has up to its row, is no checkpoint to replay.
    #[test]
    fn a_checkpoint_whose_row_and_rows_disagree_is_not_replayed() {
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64((0..30).map(|i| 100.0 + i as f64).collect())], None).unwrap();
        let node = crate::parse("ema:5").unwrap();
        let raw = |n| vec![("close".to_string(), df.column("close").unwrap().slice(0, n).unwrap())];
        let own = Checkpoint::with_raw(9, 10, raw(10));
        assert!(replay(&df, &node, &own, 20, 0).unwrap().is_some());
        let sealed = capture(&df, &node, 10).unwrap().unwrap();
        assert!(sealed.state.is_some() && replay(&df, &node, &sealed, 20, 0).unwrap().is_some());
        for cp in [Checkpoint::with_raw(usize::MAX, 10, raw(10)),
                   Checkpoint { at: usize::MAX, ..sealed },
                   Checkpoint::with_raw(2, 10, raw(10))] {
            assert!(replay(&df, &node, &cp, 20, 0).unwrap().is_none(), "at {}", cp.at);
            assert!(replay_live(&df, &node, &cp, 20, 0).unwrap().is_none(), "at {}", cp.at);
        }
    }

    #[test]
    fn checkpoint_admission_enforces_state_xor_raw_and_exact_column_set() {
        let df = DataFrame::new(
            vec!["high".into(), "low".into(), "close".into(), "extra".into()],
            vec![
                Column::f64(vec![2., 3., 4., 5., 6., 7.]),
                Column::f64(vec![0., 1., 2., 3., 4., 5.]),
                Column::f64(vec![1., 2., 3., 4., 5., 6.]),
                Column::f64(vec![9., 9., 9., 9., 9., 9.]),
            ],
            None,
        ).unwrap();
        let bind = |expr: &str| {
            let parsed = crate::parse(expr).unwrap();
            crate::bind_frame_resolved(&parsed, &|n| df.has_column(n).then(|| n.to_string()), expr).unwrap()
        };
        let col = || Column::f64(vec![1., 2., 3.]);

        // Single recursive directive (ema:3)
        let ema = bind("ema:3");
        let expected = checkpoint_raw_columns(&ema).unwrap();
        assert_eq!(expected, HashSet::from(["close".to_string()]));
        let sealed = capture(&df, &ema, 4).unwrap().unwrap();
        assert!(admits_checkpoint(&ema, &sealed));
        assert!(!admits_checkpoint(&ema, &Checkpoint {
            raw: vec![("close".into(), col())],
            ..sealed.clone()
        }));
        assert!(!admits_checkpoint(&ema, &Checkpoint::with_state(3, vec![99.0].try_into().unwrap())));
        assert!(admits_checkpoint(&ema, &Checkpoint::with_raw(2, 3, vec![("close".into(), col())])));
        assert!(!admits_checkpoint(&ema, &Checkpoint::with_raw(2, 0, Vec::new())));
        assert!(!admits_checkpoint(&ema, &Checkpoint::with_raw(2, 3, vec![("close".into(), col()), ("extra".into(), col())])));
        assert!(!admits_checkpoint(&ema, &Checkpoint::with_raw(2, 3, vec![("close".into(), col()), ("close".into(), col())])));

        // Multi-column directive (atr:3)
        let atr = bind("atr:3");
        assert!(admits_checkpoint(&atr, &Checkpoint::with_raw(
            2, 3, vec![("high".into(), col()), ("low".into(), col()), ("close".into(), col())],
        )));
        assert!(!admits_checkpoint(&atr, &Checkpoint::with_raw(
            2, 3, vec![("high".into(), col()), ("low".into(), col())],
        )));

        // Stateless directive (close + 1)
        let plain = bind("close + 1");
        assert!(checkpoint_raw_columns(&plain).is_none());
        assert!(!admits_checkpoint(&plain, &Checkpoint::with_raw(2, 3, vec![("close".into(), col())])));
    }

    #[test]
    fn raw_warmup_replay_handles_pending_anchors_and_deferred_prefix() {
        let full_close: Vec<f64> = (1..=1040).map(|i| i as f64).collect();
        let full = DataFrame::new(vec!["close".into()], vec![Column::f64(full_close.clone())], None).unwrap();
        let node = crate::parse("ema:3+wma:600+hhv:100@close").unwrap();
        let raw_cp = Checkpoint::with_raw(549, 550, vec![("close".into(), Column::i64((1..=550).collect()))]);
        let tail_short = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(full_close[550..604].to_vec())],
            None,
        ).unwrap().with_origin(550).unwrap();
        let expected = crate::execute(&full.slice_data(0, 604).unwrap(), &node).unwrap().to_f64_vec().unwrap();

        // Reject unsupported directives and state checkpoints
        assert!(replay_raw(&tail_short, &crate::parse("close + 1").unwrap(), &raw_cp, None).unwrap().is_none());
        let seeded_cp = Checkpoint::with_state(549, vec![1.0].try_into().unwrap());
        assert!(replay_raw(&tail_short, &node, &seeded_cp, None).unwrap().is_none());

        // Pending before height-1 (both fallback and same-pass snapshot), at height-2, and at height-1
        for pending in [None, Some(600), Some(602), Some(603)] {
            let (values, last, before, kept) = replay_raw(&tail_short, &node, &raw_cp, pending).unwrap().unwrap();
            let got = values.to_f64_vec().unwrap();
            assert_eq!(got.len(), 54);
            assert!(got.iter().zip(&expected[550..]).all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())));
            assert!(last.is_some() && before.is_some());
            assert_eq!(kept.as_ref().map(|cp| cp.at), pending);
        }
        let short_node = crate::parse("ema:3+wma:20").unwrap();
        let short_raw = Checkpoint::with_raw(14, 15, vec![("close".into(), Column::i64((1..=15).collect()))]);
        let short_tail = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64((16..=80).map(|i| i as f64).collect())],
            None,
        ).unwrap().with_origin(15).unwrap();
        let (_, _, _, snap_kept) = replay_raw(&short_tail, &short_node, &short_raw, Some(60)).unwrap().unwrap();
        assert_eq!(snap_kept.as_ref().map(|cp| cp.at), Some(60));
        assert!(snap_kept.unwrap().state.is_some());

        // Single-pass state recovery from a raw warm-up checkpoint
        let bits = |v: Option<Vec<f64>>| v.map(|w| w.into_iter().map(f64::to_bits).collect::<Vec<_>>());
        let (after, before) = replay_raw_states((&tail_short).into(), &node, &raw_cp, 603, true).unwrap().unwrap();
        assert_eq!(bits(Some(after)), bits(super::super::initial_state(&full.slice_data(0, 604).unwrap(), &node, 604).unwrap()));
        assert_eq!(bits(before), bits(super::super::initial_state(&full.slice_data(0, 603).unwrap(), &node, 603).unwrap()));

        // Cross the first adaptive boundary and stop both on and after it.
        let anchor = AnchorSchedule::new(&node).spacing - 1;
        assert_eq!(anchor, 3749);
        let last = anchor + 226;
        let tail_long = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64((551..=last + 1).map(|i| i as f64).collect())],
            None,
        ).unwrap().with_origin(550).unwrap();
        let (pt_after, anchors_after) = replay_raw_anchors((&tail_long).into(), &node, &raw_cp, anchor + 7, last, false).unwrap().unwrap();
        assert_eq!(pt_after.at, anchor + 7);
        assert!(pt_after.state.is_some());
        assert_eq!(anchors_after.iter().map(|cp| cp.at).collect::<Vec<_>>(), vec![anchor]);
        let (pt_warm, anchors_warm) = replay_raw_anchors((&tail_long).into(), &node, &raw_cp, anchor + 217, last, false).unwrap().unwrap();
        assert_eq!(pt_warm.at, anchor + 217);
        assert_eq!(anchors_warm.iter().map(|cp| cp.at).collect::<Vec<_>>(), vec![anchor]);
        let (pt_exact, anchors_exact) = replay_raw_anchors((&tail_long).into(), &node, &raw_cp, anchor, last, false).unwrap().unwrap();
        assert_eq!(pt_exact.at, anchor);
        assert_eq!(anchors_exact.iter().map(|cp| cp.at).collect::<Vec<_>>(), vec![anchor]);
        let wide = DataFrame::new(vec!["close".into()],
            vec![Column::f64((1..=last + 1).map(|i| i as f64).collect())], None).unwrap();
        let expected = crate::exec::initial_state(&wide, &node, anchor + 1).unwrap();
        assert_eq!(bits(Some(pt_exact.state.unwrap().to_vec())), bits(expected));

        // Deferred prefix checkpoint (recursive mavp) through replay_raw_anchors
        let mavp = crate::parse("ma:550@(mavp:2,10,1@close,p)").unwrap();
        let mavp_tail = DataFrame::new(
            vec!["close".into(), "p".into()],
            vec![Column::f64(full_close[520..560].to_vec()), Column::f64(vec![3.0; 40])],
            None,
        ).unwrap().with_origin(520).unwrap();
        let mavp_raw = Checkpoint::with_raw(
            519,
            520,
            vec![
                ("close".into(), Column::f64(full_close[..520].to_vec())),
                ("p".into(), Column::f64(vec![3.0; 520])),
            ],
        );
        let (mavp_pt, mavp_anchors) = replay_raw_anchors((&mavp_tail).into(), &mavp, &mavp_raw, 555, 559, true).unwrap().unwrap();
        assert_eq!(mavp_pt.at, 555);
        assert!(mavp_pt.state.is_some() && mavp_anchors.is_empty());
    }

    #[test]
    fn replay_raw_seals_pending_checkpoint_for_deferred_prefix_directives() {
        let close: Vec<f64> = (1..=40).map(|i| 10.0 + (i as f64) * 0.25).collect();
        let periods: Vec<f64> = (0..40).map(|i| if i < 25 { 2.0 } else { 8.0 }).collect();
        let full = DataFrame::new(
            vec!["close".into(), "p".into()],
            vec![Column::f64(close.clone()), Column::f64(periods.clone())],
            None,
        ).unwrap();
        let tail = full.slice_data(10, 40).unwrap();
        let raw_cp = Checkpoint::with_raw(
            9,
            10,
            vec![
                ("close".into(), Column::f64(close[..10].to_vec())),
                ("p".into(), Column::f64(periods[..10].to_vec())),
            ],
        );
        let node = crate::parse("mavp:2,10,1@close,p").unwrap();
        let expected = crate::execute(&full, &node).unwrap().to_f64_vec().unwrap();

        // Pending at row 24 (before period 8 first appears at row 25) must carry dormant seeds.
        for pending in [24, 38, 39] {
            let (values, _, _, kept) = replay_raw(&tail, &node, &raw_cp, Some(pending)).unwrap().unwrap();
            assert_eq!(values.to_f64_vec().unwrap(), expected[10..]);
            let kept = kept.expect("pending checkpoint");
            assert_eq!(kept.at, pending);
            let (after, _) = replay(&tail, &node, &kept, tail.height(), 0)
                .unwrap()
                .expect("sealed pending checkpoint must replay newly selected period 8");
            assert_eq!(after.to_f64_vec().unwrap(), expected[pending + 1..]);
        }
    }

    #[test]
    fn zero_column_raw_checkpoint_admits_and_replays_at_zero_and_nonzero_origin() {
        for origin in [0usize, 100] {
            for expr in ["ma:550@(mavp:2,3,1@(1),(2))", "mavp:2,3,1@(ma:550@(1)),(2)"] {
                let full = DataFrame::new(
                    vec!["unused".into()],
                    vec![Column::f64((0..560).map(|i| i as f64).collect())],
                    None,
                ).unwrap().with_origin(origin).unwrap();
                let node = crate::parse(expr).unwrap();
                let expected = crate::execute(&full, &node).unwrap().to_f64_vec().unwrap();

                let cp = checkpoint(&full, &node, None, 520, true).unwrap().unwrap();
                assert_eq!((cp.at, cp.raw_rows, cp.raw.len()), (origin + 519, 520, 0));
                assert!(admits_checkpoint(&node, &cp));
                assert!(!admits_checkpoint(&node, &Checkpoint::with_raw(origin + 519, 0, vec![])));
                assert!(!admits_checkpoint(&node, &Checkpoint { at: origin + 519, state: Some(vec![1.0].try_into().unwrap()), raw_rows: 1, raw: vec![] }));

                let tail = full.slice_data(520, 560).unwrap();
                let (vals, next) = replay(&tail, &node, &cp, tail.height(), origin).unwrap().unwrap();
                assert_eq!(next.at, origin + 559);
                assert!(next.state.is_some() && next.raw_rows == 0 && next.raw.is_empty());
                assert!(vals.to_f64_vec().unwrap().iter().zip(&expected[520..]).all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())));

                let (live_vals, after, before) = replay_live(&tail, &node, &cp, tail.height(), origin).unwrap().unwrap();
                assert!(after.is_some() && before.is_some());
                assert!(live_vals.to_f64_vec().unwrap().iter().zip(&expected[520..]).all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())));

                let (raw_vals, _, _, kept) = replay_raw(&tail, &node, &cp, Some(origin + 555)).unwrap().unwrap();
                assert!(raw_vals.to_f64_vec().unwrap().iter().zip(&expected[520..]).all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())));
                assert_eq!(kept.as_ref().map(|c| c.at), Some(origin + 555));
                assert!(kept.unwrap().state.is_some());

                let (anchor_pt, _) = replay_raw_anchors((&tail).into(), &node, &cp, origin + 555, origin + 559, true).unwrap().unwrap();
                assert_eq!(anchor_pt.at, origin + 555);
                assert!(anchor_pt.state.is_some());

                let (st_after, st_before) = replay_raw_states((&tail).into(), &node, &cp, origin + 559, true).unwrap().unwrap();
                assert!(!st_after.is_empty() && st_before.is_some());
            }
        }
        // Mismatched column length vs raw_rows declines cleanly in join_raw.
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0; 10])], None).unwrap();
        let ema = crate::parse("ema:3").unwrap();
        let bad_cp = Checkpoint::with_raw(4, 5, vec![("close".into(), Column::f64(vec![1.0; 3]))]);
        assert!(replay_raw(&df, &ema, &bad_cp, None).unwrap().is_none());
        assert!(replay_raw_states((&df).into(), &ema, &bad_cp, 9, true).unwrap().is_none());
        assert!(!admits_checkpoint(&ema, &bad_cp));
    }

    #[test]
    fn raw_replay_plans_the_scalar_operand_and_its_output_together() {
        let node = crate::parse("ema:5@(1)").unwrap();
        let plan = DirectiveExecPlan::raw_replay_working_plan(&node, 10);
        assert!(plan.peak_bytes() >= 240);
        assert!(matches!(
            plan.admit(&mut MemoryBudget::with_cap(Some(239)), None::<std::iter::Empty<usize>>),
            Err(VolasError::Memory(_)),
        ));
    }

    #[test]
    fn oversized_raw_warmup_checkpoint_and_unbacked_frame_propagate_memory_error() {
        let host = volas_core::host_memory() as usize;
        // Fits raw_rows * 8 (< host RAM) while 3 * 8 * (over_work - 1) exceeds host RAM.
        let over_work = host / 24 + 16;
        assert!((over_work as u128) * 8 < host as u128);
        let over_raw = host / 8 + 1;

        let ema = crate::parse("ema:5@(1)").unwrap();
        let tail = DataFrame::from_columns(vec![], vec![], 1).unwrap().with_origin(over_work).unwrap();
        let cp = Checkpoint::with_raw(over_work - 1, over_work, vec![]);

        for res in [
            replay_raw(&tail, &ema, &cp, None).map(|_| ()),
            replay(&tail, &ema, &cp, tail.height(), 0).map(|_| ()),
            replay_live(&tail, &ema, &cp, tail.height(), 0).map(|_| ()),
            replay_raw_anchors((&tail).into(), &ema, &cp, over_work, over_work, false).map(|_| ()),
            replay_raw_states((&tail).into(), &ema, &cp, over_work, true).map(|_| ()),
        ] {
            assert!(matches!(res, Err(VolasError::Memory(_))), "{res:?}");
        }

        // Deferred prefix directive over physical memory propagates MemoryError through replay_live and replay_raw_anchors.
        let mavp = crate::parse("ma:550@(mavp:2,3,1@(1),(2))").unwrap();
        let tail_over = DataFrame::from_columns(vec![], vec![], 1).unwrap().with_origin(over_raw).unwrap();
        let cp_over = Checkpoint::with_raw(over_raw - 1, over_raw, vec![]);
        assert!(matches!(replay_live(&tail_over, &mavp, &cp_over, 1, 0), Err(VolasError::Memory(_))));
        assert!(matches!(replay_raw_anchors((&tail_over).into(), &mavp, &cp_over, over_raw, over_raw, true), Err(VolasError::Memory(_))));

        // Unbacked zero-column frame over working-set budget refuses direct execution and state replay without allocating.
        let huge = DataFrame::from_columns(vec![], vec![], over_work).unwrap();
        assert!(matches!(crate::execute(&huge, &ema), Err(VolasError::Memory(_))));
        assert!(matches!(super::super::execute_for_cache(&huge, &ema), Err(VolasError::Memory(_))));
        let small = DataFrame::from_columns(vec![], vec![], 10).unwrap();
        let state = super::super::initial_state(&small, &ema, 1).unwrap().unwrap();
        assert!(matches!(super::super::execute_resume(&huge, &ema, &state, 1, over_work, 0), Err(VolasError::Memory(_))));
        let state_cp = Checkpoint::with_state(0, state.try_into().unwrap());
        assert!(matches!(replay(&huge, &ema, &state_cp, over_work, 0), Err(VolasError::Memory(_))));

        // Semantic failures in join_raw / replay still decline cleanly as Ok(None).
        let df_f64 = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0; 5])], None)
            .unwrap().with_origin(2).unwrap();
        let ema_close = crate::parse("ema:3").unwrap();
        let missing_col_cp = Checkpoint::with_raw(1, 2, vec![("other".into(), Column::f64(vec![1.0; 2]))]);
        assert!(replay_raw(&df_f64, &ema_close, &missing_col_cp, None).unwrap().is_none());
        let bad_dtype_cp = Checkpoint::with_raw(1, 2, vec![("close".into(), Column::datetime(vec![1, 2]))]);
        assert!(replay_raw(&df_f64, &ema_close, &bad_dtype_cp, None).unwrap().is_none());
        let dup_col_cp = Checkpoint::with_raw(1, 2, vec![
            ("close".into(), Column::f64(vec![1.0; 2])),
            ("close".into(), Column::f64(vec![1.0; 2])),
        ]);
        assert!(replay_raw(&df_f64, &ema_close, &dup_col_cp, None).unwrap().is_none());
        // Missing required input column on an otherwise valid zero-column raw checkpoint declines cleanly.
        let no_col_cp = Checkpoint::with_raw(1, 2, vec![]);
        let empty_df = DataFrame::from_columns(vec![], vec![], 3).unwrap().with_origin(2).unwrap();
        assert!(replay_raw(&empty_df, &ema_close, &no_col_cp, None).unwrap().is_none());
        assert!(replay_raw_anchors((&empty_df).into(), &ema_close, &no_col_cp, 4, 4, false).unwrap().is_none());
        assert!(replay_raw_states((&empty_df).into(), &ema_close, &no_col_cp, 4, true).unwrap().is_none());
        assert!(replay(&empty_df, &ema_close, &no_col_cp, 3, 0).unwrap().is_none());
        assert!(replay(&empty_df, &ema_close, &no_col_cp, 0, 0).unwrap().is_none());
    }

    #[test]
    fn replay_raw_anchors_refuses_huge_zero_column_frames_before_allocating_marks() {
        let huge_rows = (1usize << 53) - 10;
        let tail = DataFrame::from_columns(Vec::new(), Vec::new(), huge_rows - 10)
            .unwrap()
            .with_origin(10)
            .unwrap();
        let raw_cp = Checkpoint::with_raw(9, 10, Vec::new());
        let ema = crate::parse("ema:5@(1)").unwrap();
        assert!(matches!(
            replay_raw_anchors((&tail).into(), &ema, &raw_cp, huge_rows - 2, huge_rows - 1, false),
            Err(VolasError::Memory(_))
        ));
        let mavp = crate::parse("mavp:2,6,1@(1),(2)").unwrap();
        assert!(matches!(
            replay_raw_anchors((&tail).into(), &mavp, &raw_cp, huge_rows - 2, huge_rows - 1, true),
            Err(VolasError::Memory(_))
        ));
    }
}
