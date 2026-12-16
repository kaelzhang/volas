//! Seal checkpoint extents and replay their retained raw inputs.

use super::*;
use volas_core::SliceMode;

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
            Some(super::super::mavp::seal_record_in(frame, node, &words, end, keep)?.unwrap_or(words))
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
    let Some(sealed) = super::super::mavp::seal_record_in(frame, node, words, end, keep_from)? else { return Ok(None); };
    let frame = frame.with_resident(checkpoint_bytes(point));
    let state = freeze_in(frame, sealed)?;
    let mut proof_budget = frame.sub_budget(1)?;
    Checkpoint::with_state_in(point.binding().clone(), state, &mut proof_budget).map(Some)
}

/// Capacity bound for the physical leaf image independently of the stage directory.
#[doc(hidden)]
pub fn checkpoint_raw_row_limit(node: &Ast, options: IndicatorOptions, packed: bool) -> usize {
    if !raw_checkpoint_supported(node, options) {
        return 0;
    }
    if packed {
        if window_history::supported(node, options) { window_history::leaf_row_limit(node, options) } else { 0 }
    } else {
        crate::lookback::reach(node).lead()
    }
}

/// Common extent proof for sealing, preflight, and restore.
#[doc(hidden)]
pub fn raw_checkpoint_extent_is_valid(
    node: &Ast, options: IndicatorOptions, rows: usize, packed: bool,
) -> bool {
    rows != 0 && rows <= checkpoint_raw_row_limit(node, options, packed)
}

pub(super) fn bounded_raw_history(node: &Ast) -> bool {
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
        || !super::super::window_context::retained_suffix_is_exact(frame, node, end, crate::lookback::reach(node))?
    {
        return Ok(None);
    }
    checkpoint_since(frame, node, None, end, true, frame.origin(), None)
}

pub(super) fn seal_checkpoint(
    df: Frame<'_>, node: &Ast, state: Option<Vec<f64>>, end: usize, whole: bool, since: usize,
) -> Result<Option<Checkpoint>> {
    if end == 0 || end > df.height() { return Ok(None); }
    if let Some(state) = state {
        if !directive_carries_continuation(node) { return Ok(None); }
        let binding = source_binding(df, node, since, end)?;
        super::super::state::validate_state_record_by(node, &binding.key, df.options(), since, &binding,
            state.len(), |i| state[i])?;
        let state = freeze_in(df, state)?;
        let mut proof_budget = df.sub_budget(1)?;
        return Checkpoint::with_state_in(binding, state, &mut proof_budget).map(Some);
    }
    if !raw_checkpoint_supported(node, df.options()) || !whole || since != df.origin() { return Ok(None); }
    let reach = crate::lookback::reach(node);
    let dormant_mavp = window_history::has_dormant_recursive_mavp(node, df.options());
    // A short, complete prefix already fits the raw warm-up record. Beyond
    // that extent a covered stage must prove a bounded displaced-price bank.
    if window_history::supported(node, df.options()) && (!dormant_mavp || end > reach.lead()) {
        return window_history::seal(df, node, end).map(Some);
    }
    let start = if bounded_raw_history(node) {
        let start = super::super::window_context::retained_suffix_start(df, node, end, reach)?;
        if !raw_checkpoint_extent_is_valid(node, df.options(), end - start, false) {
            return Err(super::super::window_context::missing_observation_history(&crate::stringify(node)));
        }
        start
    } else {
        if !raw_checkpoint_extent_is_valid(node, df.options(), end, false) {
            if dormant_mavp {
                return Err(super::super::window_context::dormant_mavp_history_error(
                    &crate::stringify(node), "a dormant recursive MAVP period can still require the entire price prefix",
                ));
            }
            let carried = match node.continuation() {
                crate::types::Continuation::Chain(plan)
                    if plan.nodes.iter().all(|stage| super::super::states::can_carry(stage, df.options())) =>
                {
                    super::super::chain::capture(df, node, end)?
                }
                _ => None,
            };
            let state = carried.ok_or_else(|| super::super::window_context::missing_observation_history(&crate::stringify(node)))?;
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
    continued!(replay_or_decline(result)?);
    let bytes = resident + raw.capacity() as u128 * size_of::<(String, Column)>() as u128;
    df.storage().check(end, bytes)?;
    let binding = source_binding(df, node, since + start, end)?;
    let mut proof_budget = df.with_resident(bytes).sub_budget(1)?;
    Checkpoint::with_raw_in(binding, raw, &mut proof_budget).map(Some)
}

#[derive(Clone, Copy)]
pub(super) enum RawMarks {
    None,
    Pending(Option<usize>),
    Periodic { at: usize, last_row: usize },
    Rebind(Option<usize>),
}

pub(super) struct RawInputs {
    pub(super) frame: DataFrame,
    pub(super) origin: usize,
    pub(super) held: usize,
    pub(super) pending: Option<usize>,
    pub(super) admitted: AdmittedDirective,
    pub(super) resident: u128,
}

impl RawInputs {
    pub(super) fn execution_frame<'a>(&'a self, source: Frame<'a>) -> Frame<'a> {
        Frame::new(&self.frame, &self.admitted.storage)
            .with_origin(self.origin)
            .with_proof_opt(source.proof())
            .with_resident(self.resident)
            .with_options(source.options())
    }
}

/// Join the retained prefix and admit the same pass's output and snapshots
/// before materializing either the joined inputs or the requested marks.
pub(super) fn join_raw(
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
    let schema = volas_core::materialization::hashmap_table_bytes::<String, usize>(cp.raw.len());
    let mode = ExecMode::RawReplay { raw_rows: held };
    let pending = match marks {
        RawMarks::Pending(at) | RawMarks::Rebind(at) => at
            .and_then(|at| at.checked_add(1)?.checked_sub(raw_start))
            .filter(|&end| end > held && end <= total),
        _ => None,
    };
    let admitted = if cp.observation_positions().is_some() {
        AdmittedDirective { marks: Vec::new(), storage: budget.workspace("packed checkpoint replay") }
    } else {
        let mut joined_bytes = (cp.raw.len() as u128)
            .saturating_mul((size_of::<String>() + size_of::<Column>()) as u128)
            .saturating_add(live_bytes + schema);
        for (name, column) in &cp.raw {
            let source = crate::operands::input_column(&df, name)?;
            joined_bytes = joined_bytes
                .saturating_add(name.len() as u128)
                .saturating_add(column.slice_bytes(0, column.len()))
                .saturating_add(source.slice_bytes(first, end));
        }
        let prepare = |capture| DirectiveExecPlan::prepare(Some(df), node, total, mode, capture, joined_bytes);
        match marks {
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
        }
    };
    let mark_bytes = live_bytes + admitted.marks.capacity() as u128 * size_of::<usize>() as u128;
    let mut names = admitted.storage.alloc_vec(cp.raw.len(), mark_bytes)?;
    let name_bytes = names.capacity() as u128 * size_of::<String>() as u128;
    let mut cols = admitted.storage.alloc_vec(cp.raw.len(), mark_bytes + name_bytes)?;
    let mut resident = mark_bytes + name_bytes + cols.capacity() as u128 * size_of::<Column>() as u128;
    resident += schema;
    for (n, c) in &cp.raw {
        let frame_col = crate::operands::input_column(&df, n)?;
        let active = df.with_storage(&admitted.storage).with_resident(resident);
        let tail = slice_column(active, frame_col, first, end)?;
        let Some(col) = replay_or_decline(c.clone().join_lossless_in(&tail, &admitted.storage, resident + tail.allocated_bytes()))?
        else { return Ok(None); };
        drop(tail);
        let name = copy_input_name(active, n, col.allocated_bytes())?;
        resident += col.allocated_bytes() + name.capacity() as u128;
        names.push(name);
        cols.push(col);
    }
    admitted.storage.check(total, resident)?;
    let frame = continued!(replay_or_decline(DataFrame::from_columns(names, cols, total))?);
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
    let Some(inputs) =
        join_raw(df, node, cp, end, marks, 0, &mut budget)?
    else { return Ok(None); };
    let frame = inputs.execution_frame(df);
    if cp.observation_positions().is_some() {
        let (tail, kept) = window_history::replay(frame, node, cp, inputs.pending)?;
        return Ok(Some(RawReplayPass {
            replay: (tail, None, None, kept), anchors: Vec::new(), anchor_bytes: 0,
        }));
    }
    let periodic = matches!(marks, RawMarks::Rebind(_));
    let Some((values, last, before, snapshots)) =
        replay_or_decline(super::super::states::execute_planned(frame, node, &inputs.admitted.marks, periodic))?
    else { return Ok(None); };
    let kept = if let Some(end) = inputs.pending {
        let live = values.allocated_bytes()
            + (last.as_ref().map_or(0, Vec::capacity) as u128 + before.as_ref().map_or(0, Vec::capacity) as u128) * size_of::<f64>() as u128
            + snapshots.allocated_bytes();
        let frame = frame.with_resident(live);
        let copy = |words: &[f64]| -> Result<Vec<f64>> {
            let mut state = frame.alloc(words.len(), "checkpoint state copy", 0)?;
            state.extend_from_slice(words);
            Ok(state)
        };
        let state = if end == inputs.frame.height() {
            last.as_deref().map(copy).transpose()?
        } else if end + 1 == inputs.frame.height() {
            before.as_deref().map(copy).transpose()?
        } else {
            match snapshots.iter().find(|(at, _)| *at == end) {
                Some((_, words)) => Some(copy(words)?),
                None => super::super::initial_state::capture_prefix(frame, node, end)?,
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
    let tail = slice_column(frame.with_resident(live + anchor_bytes), &values, inputs.held, inputs.frame.height())?;
    Ok(Some(RawReplayPass { replay: (tail, last, before, kept), anchors, anchor_bytes }))
}

fn replay_values_bytes(values: &Column, after: Option<&Vec<f64>>, before: Option<&Vec<f64>>) -> u128 {
    values.allocated_bytes() + (after.map_or(0, Vec::capacity) as u128 + before.map_or(0, Vec::capacity) as u128) * size_of::<f64>() as u128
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
    let Some(inputs) = join_raw(df, node, cp, end, marks, 0, budget)?
    else { return Ok(None); };
    let frame = inputs.execution_frame(df);
    if cp.observation_positions().is_some() {
        let (_, point) = window_history::replay(frame, node, cp, Some(inputs.frame.height()))?;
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
        replay_or_decline(super::super::states::execute_planned(frame, node, &inputs.admitted.marks, true))?
    else { return Ok(None); };
    let (anchors, retained) = publish_checkpoints(frame.with_resident(after.as_ref().map_or(0, Vec::capacity) as u128 * size_of::<f64>() as u128), node, snapshots)?;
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
    let Some(inputs) =
        join_raw(df, node, cp, end, RawMarks::None, 0, &mut budget)?
    else { return Ok(None); };
    let frame = inputs.execution_frame(df);
    let Some((_, after, before, _)) = replay_or_decline(super::super::states::execute_marked(frame, node, &[]))?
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
        let (_, after, _, states) = super::super::states::execute_planned(frame, node, &admitted.marks, true)?;
        let (anchors, retained) = publish_checkpoints(frame.with_resident(after.as_ref().map_or(0, Vec::capacity) as u128 * size_of::<f64>() as u128), node, states)?;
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
