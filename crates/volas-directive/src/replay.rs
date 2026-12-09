//! The directive layer's half of core row derivation. Replay uses the cached bound
//! directive and the continuation state's single owner, including retained input tails.
//! Anchor snapshots are published by the same pass that computed the cached values.

use std::borrow::Cow;

use volas_core::{Checkpoint, DataFrame, Replay};
use volas_core::dataframe::Directive;

use crate::operands::Frame;
use crate::types::{Ast, Node};
use crate::exec_resume::{history, mavp};
use crate::exec_resume::plan::{AnchorSchedule, DirectiveExecPlan, ExecMode};

/// Whether a bound node reads only its frame's default series.
pub fn uses_default_series(node: &Ast) -> bool {
    match node.node() {
        Node::Name(_) => true,
        Node::Command(cmd) => cmd.series.iter().all(|series| matches!(series, Node::Name(name) if name.is_empty())),
        _ => false,
    }
}

/// A data projection excluding cached columns and names usable as bare commands.
/// Retained for callers that explicitly request such a projection; replay itself reads
/// its stored bound directive over the frame, without re-parsing or re-binding names.
pub fn refresh_frame(df: &DataFrame) -> Cow<'_, DataFrame> {
    let drop = |n: &str| df.is_computed(n) || crate::is_bare_command(n);
    if !df.names().iter().any(|n| drop(n)) {
        return Cow::Borrowed(df);
    }
    let kept: Vec<String> = df.names().iter().filter(|n| !drop(n)).cloned().collect();
    Cow::Owned(df.select(&kept).expect("existing columns"))
}

/// What a cached directive carries after a computation over its whole history
/// ([`resume_states`]).
#[derive(Debug, Default)]
pub struct ResumeStates {
    /// Its resume state as of the last row.
    pub state: Option<Vec<f64>>,
    /// Its resume state as of the row before the last.
    pub before: Option<Vec<f64>>,
    /// The checkpoints of its history at its anchor rows
    /// ([`Anchors`](volas_core::Anchors)) — for a recursion carried by its state.
    pub anchors: Vec<volas_core::Checkpoint>,
}

/// What a cached directive `node` computed over `frame` carries ([`ResumeStates`]): its
/// resume states as of `frame`'s last row and the row before, read in place (none for a
/// directive with no resume kernel) — and, for a recursion carried by its state whose
/// history starts at `frame`'s row 0, the checkpoints of its history at the anchor rows
/// it passes: the state is carried there on the way to the last rows, so a later
/// selection of the frame finds its history's nearest point with no replay.
pub fn resume_states(frame: &DataFrame, node: &Ast, options: volas_core::IndicatorOptions) -> volas_core::Result<ResumeStates> {
    let (_, state, before, anchors) = crate::exec::execute_for_cache(frame, node, options)?;
    let (state, before) = match state.as_ref() {
        Some(state) => {
            let (state, before) = volas_core::StateWords::copy_pair(state, before.as_ref())?;
            (Some(state), before)
        }
        None => (None, None),
    };
    Ok(ResumeStates { state, before, anchors })
}

/// The directive layer's replay of a recursive cached column's history at a contiguous
/// selection's boundary ([`Replay`]). A checkpoint as of a row is replayed from the nearest
/// of the column's [`Anchors`](volas_core::Anchors) before it — or from the history's
/// start the frame holds, or the checkpoint it keeps of a history that started before its
/// row 0 — forming the anchors it passes, so any edge costs at most the anchor spacing
/// once the history has been passed.
pub struct Replayer;

impl Replay for Replayer {
    fn checkpoint_raw_start(&self, directive: &Directive, point: &Checkpoint) -> volas_core::Result<Option<usize>> {
        let (Some(node), Some(words)) = (directive.downcast_ref::<Ast>(), point.state.as_deref()) else {
            return Ok(None);
        };
        let binding = point.binding();
        let start = mavp::required_raw_from(node, binding.options, words)?;
        // A prefix sealed through the cursor borrows no raw rows.
        Ok(start.filter(|&start| start != binding.covered.end))
    }

    fn continuation(&self, frame: &DataFrame, name: &str, end: usize) -> volas_core::Result<Option<volas_core::CarriedStates>> {
        states_at(frame, name, end)
    }

    fn boundary(&self, frame: &DataFrame, name: &str, start: usize) -> volas_core::Result<Option<volas_core::Checkpoint>> {
        if start > frame.height() { return Ok(None); }
        let Some(at) = (frame.origin() + start).checked_sub(1) else { return Ok(None); };
        checkpoint_for_retention(frame, name, at, frame.origin() + start)
    }
}

#[cfg(test)]
#[test]
fn replay_boundary_declines_a_start_past_the_frame() {
    let frame = DataFrame::new(vec!["close".into()], vec![volas_core::Column::f64(vec![1.0])], None)
        .unwrap().with_origin(1).unwrap();
    assert!(Replayer.boundary(&frame, "ema:5", usize::MAX).unwrap().is_none());
}

/// The carried states of recursive cached column `name` as of `frame`'s rows `end - 1` and
/// `end - 2` (the latter when there is one), replayed from the nearest point of its
/// history before them the frame keeps ([`checkpoint_at`]) — what a selection ending
/// before its source's last row continues the column from. `Ok(None)` when they cannot be
/// replayed, or that point is more than `ANCHOR_SPACING` rows before them (the rows a
/// write left without anchors: the column is recomputed in one pass instead).
pub fn states_at(frame: &DataFrame, name: &str, end: usize) -> volas_core::Result<Option<volas_core::CarriedStates>> {
    let Some((words, anchors)) = stage_states_at(frame, name, end)? else { return Ok(None); };
    frame.keep_computed_anchors(name, anchors)?;
    Ok(Some(words))
}

type StagedStates = (volas_core::CarriedStates, Vec<volas_core::Checkpoint>);

/// Recover a slice's continuation and collect its anchors without publishing them.
pub(crate) fn stage_states_at(frame: &DataFrame, name: &str, end: usize) -> volas_core::Result<Option<StagedStates>> {
    if end == 0 || end > frame.height() { return Ok(None); }
    let Some(last) = (frame.origin() + end).checked_sub(1) else { return Ok(None); };
    replayed(frame, name, |history| {
        let node = history.history.node;
        let nearest = history.nearest(last)?;
        let from = nearest.as_ref().map_or(history.history.since, |cp| cp.at + 1);
        let schedule = AnchorSchedule::new(node);
        let mut last_reachable = from.saturating_add(schedule.spacing);
        if nearest.as_ref().is_none_or(|cp| cp.state.is_none()) {
            let since = history.history.since;
            if let Some(first) = schedule.next_end(since, since) {
                last_reachable = last_reachable.max(first - 1);
            }
        }
        if last > last_reachable {
            return Ok(None);
        }
        if let Some(cp) = nearest.as_ref().filter(|cp| cp.state.is_none()) {
            return Ok(crate::exec_resume::history::replay_raw_states(Frame::from(history.rows.as_ref()).with_proof(frame).with_options(history.history.options), node, cp, last, end > 1)?
                .map(|words| (words, Vec::new())));
        }
        let (before, mut anchors) = if end > 1 {
            history.stage_at(last - 1)?.map_or((None, Vec::new()), |(point, anchors)| (Some(point), anchors))
        } else { (None, Vec::new()) };
        let at = match &before {
            Some(b) => match history.step(b, last)? { Some(at) => at, None => return Ok(None) },
            None => match history.stage_at(last)? {
                Some((at, staged)) => { anchors = staged; at }
                None => return Ok(None),
            },
        };
        let Some(state) = at.state.as_ref() else { return Ok(None); };
        let words = volas_core::StateWords::copy_pair(state, before.as_ref().and_then(|point| point.state.as_ref()))?;
        Ok(Some((words, anchors)))
    })
}

/// The checkpoint of recursive cached column `name`'s history as of absolute row `at` of
/// `frame` (a row it holds, or one of its lead's), replayed from the nearest point of it
/// before `at` the frame keeps — an anchor, its checkpoint, or the history's start in its
/// rows or its lead's. `Ok(None)` when `at` is past the frame's last row, the frame keeps none
/// of them before `at`, or the replay cannot run.
pub fn checkpoint_at(frame: &DataFrame, name: &str, at: usize) -> volas_core::Result<Option<volas_core::Checkpoint>> {
    let Some(keep_from) = at.checked_add(1) else { return Ok(None); };
    checkpoint_for_retention(frame, name, at, keep_from)
}

/// Prepare a checkpoint at `at` before dropping raw rows preceding `keep_from`.
#[doc(hidden)]
pub fn checkpoint_for_retention(
    frame: &DataFrame, name: &str, at: usize, keep_from: usize,
) -> volas_core::Result<Option<volas_core::Checkpoint>> {
    let Some(history) = History::for_column(frame, name) else { return Ok(None); };
    let rows = history.rows_with_lead()?;
    if let Some(pending) = frame.computed_pending_checkpoint(name, at) {
        let input = Frame::from(rows.as_ref()).with_proof(frame).with_options(history.options);
        if history::applicable(input, history.node, history.since, pending)? {
            let point = history::clone_checkpoint(input, pending)?;
            return history::retain_checkpoint(input, history.node, point, keep_from).map(Some);
        }
    }
    let Some(ready) = history.over_rows(rows) else { return Ok(None); };
    let Some((point, anchors)) = ready.stage_at(at)? else { return Ok(None); };
    let history = &ready.history;
    let input = Frame::from(ready.rows.as_ref()).with_proof(frame).with_options(history.options);
    let anchor_bytes = anchors.iter().map(history::checkpoint_bytes).sum::<u128>()
        + anchors.capacity() as u128 * size_of::<volas_core::Checkpoint>() as u128;
    let point = history::retain_checkpoint(input.with_resident(anchor_bytes), history.node, point, keep_from)?;
    frame.keep_computed_anchors(name, anchors)?;
    Ok(Some(point))
}

/// Prepare a boundary and its anchors for a caller that will publish them with its own update.
#[doc(hidden)]
pub fn stage_checkpoint_at(frame: &DataFrame, name: &str, at: usize) -> volas_core::Result<Option<(volas_core::Checkpoint, Vec<volas_core::Checkpoint>)>> {
    replayed(frame, name, |history| history.stage_at(at))
}

pub(crate) fn stage_checkpoint_at_in(
    frame: &DataFrame, name: &str, rows: Frame<'_>, at: usize,
) -> volas_core::Result<Option<(volas_core::Checkpoint, Vec<volas_core::Checkpoint>)>> {
    let Some(history) = History::for_column(frame, name) else { return Ok(None); };
    let Some(ready) = history.over_rows(Cow::Borrowed(rows.data())) else { return Ok(None); };
    ready.stage_at_in(rows, at)
}

/// `f` over the history of recursive cached column `name` as `frame` holds it, ready to
/// replay ([`Replayed`]); `Ok(None)` when the frame holds neither its start nor a checkpoint.
fn replayed<R>(frame: &DataFrame, name: &str, f: impl FnOnce(&Replayed<'_>) -> volas_core::Result<Option<R>>) -> volas_core::Result<Option<R>> {
    let Some(history) = History::for_column(frame, name) else { return Ok(None); };
    let Some(ready) = history.over_lead()? else { return Ok(None); };
    f(&ready)
}

/// A recursive cached column's history as a frame holds it, replayed to any row.
struct History<'a> {
    /// The rows it is computed over (the frame's, or its refresh frame's).
    df: &'a DataFrame,
    node: &'a Ast,
    /// The cached column (its canonical directive).
    name: &'a str,
    frame: &'a DataFrame,
    /// The absolute row the history starts at.
    since: usize,
    anchors: &'a volas_core::Anchors,
    options: volas_core::IndicatorOptions,
}

/// The history as [`History::over_lead`] gives it: the rows a replay from a checkpoint
/// runs over — the frame's lead too, when it keeps one (an operand of the recursion reads
/// the rows before row 0).
struct Replayed<'a> {
    history: History<'a>,
    rows: std::borrow::Cow<'a, DataFrame>,
    /// The checkpoint the frame keeps of a history that started before its row 0.
    kept: Option<&'a volas_core::CheckpointRef>,
}

impl<'a> History<'a> {
    fn for_column(frame: &'a DataFrame, name: &'a str) -> Option<Self> {
        let node = frame.computed_directive(name)?.downcast_ref::<Ast>()?;
        let since = frame.computed_since(name)?;
        let anchors = frame.computed_anchors_ref(name)?;
        let options = frame.computed_options(name)?;
        Some(Self { df: frame, node, name, frame, since, anchors, options })
    }

    /// This history ready to replay; `Ok(None)` when the frame holds neither its start (in
    /// its rows or its lead's) nor a checkpoint of it.
    fn over_lead(self) -> volas_core::Result<Option<Replayed<'a>>> {
        let rows = self.rows_with_lead()?;
        Ok(self.over_rows(rows))
    }

    fn rows_with_lead(&self) -> volas_core::Result<Cow<'a, DataFrame>> {
        match self.frame.lead_rows() {
            0 => Ok(Cow::Borrowed(self.df)),
            lead => self.frame.led(self.df, lead).map(Cow::Owned),
        }
    }

    fn over_rows(self, rows: Cow<'a, DataFrame>) -> Option<Replayed<'a>> {
        let kept = self.frame.computed_checkpoint_ref(self.name);
        if kept.is_none() && self.since < rows.origin() {
            return None;
        }
        Some(Replayed { history: self, rows, kept })
    }
}

impl Replayed<'_> {
    #[cfg(test)]
    fn at(&self, at: usize) -> volas_core::Result<Option<volas_core::Checkpoint>> {
        let Some((point, anchors)) = self.stage_at(at)? else { return Ok(None); };
        self.history.frame.keep_computed_anchors(self.history.name, anchors)?;
        Ok(Some(point))
    }

    fn stage_at(&self, at: usize) -> volas_core::Result<Option<(volas_core::Checkpoint, Vec<volas_core::Checkpoint>)>> {
        self.stage_at_in(Frame::from(self.rows.as_ref()), at)
    }

    fn stage_at_in(&self, rows: Frame<'_>, at: usize) -> volas_core::Result<Option<(volas_core::Checkpoint, Vec<volas_core::Checkpoint>)>> {
        let h = &self.history;
        let rows = rows.with_proof(h.frame).with_options(h.options);
        let schedule = AnchorSchedule::new(h.node);
        // a frame without rows keeps no history; a row before the history's start, or
        // past the frame's last row, has none
        let Some(last_row) = (h.frame.origin() + h.frame.height()).checked_sub(1) else { return Ok(None); };
        if at < h.since || at > last_row {
            return Ok(None);
        }
        let mut anchor = self.nearest(at)?;
        let from = anchor.as_deref();
        if let Some(cp) = from.as_ref().filter(|cp| cp.state.is_none()) {
            return history::replay_raw_anchors(
                rows, h.node, cp, at, last_row, false,
            );
        }
        if let Some(point) = from.filter(|point| point.at == at) {
            return history::clone_checkpoint(rows, point).map(|point| Some((point, Vec::new())));
        }
        if from.is_none() && schedule.spacing > volas_core::dataframe::ANCHOR_SPACING {
            return history::replay_anchored_prefix(
                rows, h.node, h.since, at, last_row,
            );
        }
        let done = from.as_ref().map_or(h.since, |cp| cp.at + 1);
        let span_rows = at + 1 - done;
        let first = schedule.next_end(h.since, done).unwrap_or(usize::MAX);
        let stop = (at + 1).min(last_row);
        let count = (first..stop.saturating_add(1)).step_by(schedule.spacing).len();
        let plan = crate::exec_resume::anchor_plan::AnchorPlan::for_periodic(h.node, count);
        let input_rows = span_rows.saturating_add(crate::lookback::warm_span(crate::lookback::lookback(h.node)))
            .min(rows.height());
        let carried_bytes = from.as_ref().and_then(|point| point.state.as_deref())
            .map_or(0, |state| (state.len() as u128).saturating_mul(24));
        let admitted = DirectiveExecPlan::prepare(Some(rows), h.node, input_rows, ExecMode::WithStates, plan, carried_bytes)
            .admit_replay(rows, None::<std::iter::Empty<usize>>)?;
        let frame = rows.with_storage(Some(&admitted.storage));
        let mut anchors = admitted.storage.alloc_vec(plan.mark_count, carried_bytes)?;
        let mut anchor_payload = 0;
        let mut previous_bytes = 0;
        let mut previous = None;
        loop {
            let live = anchor_payload + previous_bytes
                + anchors.capacity() as u128 * size_of::<volas_core::Checkpoint>() as u128;
            let active = frame.with_resident(live);
            let from = previous.as_ref().or(anchor.as_deref());
            let done = from.map_or(h.since, |cp| cp.at + 1); // the next row to replay
            let stop = schedule.next_end(h.since, done).map_or(at, |end| (end - 1).min(at));
            let next = match from {
                // from the history's start, which the frame's rows (or its lead's) hold
                None => {
                    let k = stop + 1 - h.since;
                    let Some(skip) = h.since.checked_sub(self.rows.origin()) else { return Ok(None); };
                    let retained = if h.df.origin() == h.since {
                        None
                    } else {
                        Some(active.slice_data_for_execution(skip, skip + k, active.storage(), 0)?)
                    };
                    let input = retained.as_ref().map_or_else(
                        || Frame::from(h.df).with_proof(h.frame).inherit_storage(active),
                        |(df, bytes)| active.sliced(df).with_resident(*bytes),
                    );
                    let state = crate::exec_resume::prefix::seal(input, h.node, k)?;
                    let Some(cp) = history::checkpoint_in(input, h.node, state, k, true)? else { return Ok(None); };
                    cp
                }
                Some(cp) => {
                    let end = stop + 1 - self.rows.origin();
                    let Some((_, point)) = history::replay_in(active, h.node, cp, end, h.since)? else {
                        return Ok(None);
                    };
                    point
                }
            };
            previous_bytes = history::checkpoint_bytes(&next);
            if next.at < last_row && schedule.contains(h.since, next.at + 1)
                && next.state.is_some()
            {
                frame.reserve(&mut anchors, 1, "checkpoint anchors", anchor_payload + previous_bytes)?;
                anchors.push(next.clone());
                anchor_payload += previous_bytes;
                previous_bytes = 0;
            }
            if next.at == at {
                return Ok(Some((next, anchors)));
            }
            anchor = None;
            previous = Some(next);
        }
    }

    /// The nearest checkpoint at or before absolute row `at` a replay can start from over
    /// the rows it holds — an anchor, or the frame's checkpoint; `None` for the history's
    /// start.
    fn nearest(&self, at: usize) -> volas_core::Result<Option<volas_core::CheckpointRef>> {
        let h = &self.history;
        let frame = Frame::from(self.rows.as_ref()).with_proof(h.frame).with_options(h.options);
        let usable = |cp: &volas_core::Checkpoint| {
            if cp.at > at || cp.binding().covered.end < self.rows.origin() {
                return Ok(false);
            }
            match history::applicable(frame, h.node, h.since, cp) {
                Err(error @ volas_core::VolasError::Memory(_)) => Err(error),
                result => Ok(result.unwrap_or(false)),
            }
        };
        let kept = match self.kept {
            Some(point) if usable(point)? => Some(point.clone()),
            _ => None,
        };
        let mut upper = Some(at);
        while let Some(point) = upper.and_then(|upper| h.anchors.nearest(upper)) {
            if kept.as_ref().is_some_and(|kept| kept.at > point.at) { break; }
            if usable(&point)? { return Ok(Some(point)); }
            upper = point.at.checked_sub(1);
        }
        Ok(kept)
    }

    /// The checkpoint as of absolute row `at`, replayed from `from` (a checkpoint before it).
    fn step(&self, from: &volas_core::Checkpoint, at: usize) -> volas_core::Result<Option<volas_core::Checkpoint>> {
        let frame = Frame::from(self.rows.as_ref()).with_proof(self.history.frame).with_options(self.history.options);
        Ok(history::replay_in(frame, self.history.node, from, at + 1 - self.rows.origin(), self.history.since)?.map(|(_, cp)| cp))
    }
}

#[cfg(test)]
mod cache_policy_tests {
    use super::*;
    use volas_core::Column;

    fn closes(n: usize, origin: usize) -> DataFrame {
        DataFrame::new(vec!["close".into()], vec![Column::f64((0..n).map(|i| 100.0 + (i as f64 * 0.7).sin()).collect::<Vec<_>>())], None).unwrap().with_origin(origin).unwrap()
    }
    fn bits(values: &[f64]) -> Vec<u64> { values.iter().map(|v| v.to_bits()).collect() }

    #[test]
    fn finite_cache_does_not_request_anchors_or_lose_terminal_states() {
        let source = closes(1600, 0);
        for text in ["ma:20", "close>ma:20", "ma:20@(roc:2)"] {
            let node = crate::parse(text).unwrap();
            let cached = resume_states(&source, &node, Default::default()).unwrap();
            assert!(cached.anchors.is_empty(), "finite cache: {text}");
            let (_, state, before, anchors) = crate::exec::execute_with_states_and_anchors(&source, &node, Default::default()).unwrap();
            assert_eq!(anchors.len(), 3, "explicit anchor request: {text}");
            assert_eq!(cached.state.as_deref().map(bits), state.as_deref().map(bits));
            assert_eq!(cached.before.as_deref().map(bits), before.as_deref().map(bits));
        }
    }

    #[test]
    fn finite_cached_tail_resumes_without_periodic_anchors() {
        for origin in [0, 17] {
            let source = closes(1700, origin);
            for text in ["ma:20", "close>ma:20", "ma:20@(roc:2)"] {
                let node = crate::parse(text).unwrap();
                let mut cached = source.slice_data(0, 1600).unwrap();
                let node = std::sync::Arc::new((*node).clone());
                crate::frame_runtime::PreparedCache::prepare(&cached, &node, text, 0, Default::default())
                    .unwrap().publish(&mut cached).unwrap();
                assert!(cached.computed_anchors_ref(text).unwrap().nearest(usize::MAX).is_none());
                let mut part = cached.rows(600, 1600, &Replayer).unwrap();
                let carried = crate::exec::checkpoint_cached(&part, text).unwrap().unwrap();
                let rows = DataFrame::new(vec!["close".into()], vec![source.column("close").unwrap().slice(1600, 1700).unwrap()], None).unwrap();
                part.append(&rows).unwrap();
                let (tail, next) = crate::exec::execute_resume(&part, &node, &carried, 1000..part.height(), origin,
                    Default::default(), &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
                let expected = crate::execute(&source, &node, Default::default()).unwrap().to_f64_vec().unwrap();
                assert_eq!(bits(&tail.to_f64_vec().unwrap()), bits(&expected[1600..]), "{text}, origin{origin}");
                assert_eq!(bits(next.state.as_deref().unwrap()), bits(&crate::exec::initial_state(&source, &node, 1700, Default::default()).unwrap().unwrap()), "state {text}, origin{origin}");
            }
        }
    }

    #[test]
    fn recursive_cache_keeps_finite_child_snapshots_at_every_requested_row() {
        for origin in [0, 17] {
            for gap in [None, Some(19), Some(79)] {
                let valid = |i| !gap.is_some_and(|gap| i % gap == 0 || (490..530).contains(&i));
                let close = (0..1600).map(|i| 100.0 + (i as f64 * 0.7).sin()).collect();
                let mask = volas_core::Validity::from_valid_iter(1600, (0..1600).map(valid)).unwrap();
                let source = DataFrame::new(vec!["close".into()], vec![Column::f64_with(close, mask).unwrap()], None).unwrap().with_origin(origin).unwrap();
                for text in ["ema:5@(ma:20)", "ema:5@(close>ma:20)"] {
                    let node = crate::parse(text).unwrap();
                    let (column, state, before, anchors) = crate::exec::execute_for_cache(&source, &node, Default::default()).unwrap();
                    // The typed pipeline snapshots its cursor even while a stage warms up.
                    let ends: Vec<_> = (512 - origin % 512..1600).step_by(512).collect();
                    assert_eq!(anchors.iter().map(|cp| cp.at + 1 - origin).collect::<Vec<_>>(), ends, "{text}");
                    for cp in &anchors {
                        let prefix = crate::exec::initial_state(&source, &node, cp.at + 1 - origin, Default::default()).unwrap().unwrap();
                        assert_eq!(bits(cp.state.as_ref().unwrap()), bits(&prefix), "{text}, origin{origin}, gap{gap:?}, at{}", cp.at);
                    }
                    let explicit = crate::exec::execute_with_states_and_anchors(&source, &node, Default::default()).unwrap();
                    assert_eq!(bits(&column.to_f64_vec().unwrap()), bits(&explicit.0.to_f64_vec().unwrap()));
                    assert_eq!(state.as_deref().map(bits), explicit.1.as_deref().map(bits));
                    assert_eq!(before.as_deref().map(bits), explicit.2.as_deref().map(bits));
                    assert_eq!(resume_states(&source, &node, Default::default()).unwrap().anchors.len(), ends.len());
                }
            }
        }
    }

    #[test]
    fn cached_mavp_anchors_keep_their_borrowed_input_across_nested_slices() {
        let text = "mavp:2,16,1@close,p";
        let node = crate::parse(text).unwrap();
        let node = std::sync::Arc::new((*node).clone());
        let mut source = closes(1600, 17);
        source.set_column("p", Column::f64(vec![3.0; 1600])).unwrap();
        crate::frame_runtime::PreparedCache::prepare(&source, &node, text, 0, Default::default())
            .unwrap().publish(&mut source).unwrap();

        let anchor = source.computed_anchors_ref(text).unwrap().nearest(1100).unwrap();
        assert_eq!(anchor.at, 1023);
        let directive = source.computed_directive(text).unwrap();
        assert_eq!(Replayer.checkpoint_raw_start(directive, &anchor).unwrap(), Some(17));

        let sliced = source.rows(1083, 1550, &Replayer).unwrap();
        assert_eq!(sliced.computed_checkpoint(text).unwrap().at, 1023);
        assert_eq!(sliced.origin() - sliced.lead_rows(), 17);
        let nested = sliced.rows(40, 420, &Replayer).unwrap();
        assert_eq!(nested.computed_checkpoint(text).unwrap().at, 1023);
        assert_eq!(nested.origin() - nested.lead_rows(), 17);

        let sealed = Replayer.boundary(&nested, text, 0).unwrap().unwrap();
        assert_eq!(sealed.at + 1, nested.origin());
        assert_eq!(Replayer.checkpoint_raw_start(directive, &sealed).unwrap(), None);
    }
}

#[cfg(test)]
mod checkpoint_sharing_tests {
    use super::*;
    use crate::checkpoint_fixtures::{binding, retained};
    use volas_core::{Checkpoint, Column};

    #[test]
    fn a_retained_mavp_point_can_recover_an_endpoint_that_lost_its_raw_prefix() {
        let text = "mavp:2,16,1@,p";
        let node = crate::parse("mavp:2,16,1@close,p").unwrap();
        let node = std::sync::Arc::new((*node).clone());
        let full = DataFrame::new(vec!["close".into(), "p".into()], vec![
            Column::f64((0..241).map(|row| 100.0 + f64::from(row).sin()).collect()),
            Column::f64((0..241).map(|row| if row == 240 { 16.0 } else { 3.0 }).collect()),
        ], None).unwrap();
        let mut bounded = full.slice_data(0, 240).unwrap();
        let options = volas_core::IndicatorOptions::default();
        crate::frame_runtime::PreparedCache::prepare(&bounded, &node, text, 0, options)
            .unwrap().publish(&mut bounded).unwrap();
        let previous = bounded.continuation().unwrap().computed.remove(0).state_before_last.unwrap();
        let point = Checkpoint::with_state(previous.binding, previous.words.try_into().unwrap()).unwrap();
        bounded.set_computed_checkpoint(text, Ok(point)).unwrap();
        let snapshot = bounded.continuation().unwrap();
        let restored = crate::bind_frame(&crate::parse(text).unwrap(),
            &|name| bounded.has_column(name) && !bounded.is_computed(name), text).unwrap();
        let reach = crate::lookback::reach(&restored);
        let restored = std::sync::Arc::new(restored);
        let plain = DataFrame::new(bounded.names().to_vec(), bounded.columns().to_vec(), None).unwrap();
        let mut bounded = plain.with_continuation(snapshot, |_| Ok((restored.clone(), reach)), |_, _| true).unwrap();
        let sealed = checkpoint_for_retention(&bounded, text, 238, 205).unwrap().unwrap();
        bounded.compact_tail_with_checkpoints(35, &Replayer, vec![(
            text.to_owned(), volas_core::CompactionCheckpoint::Set(Ok(sealed)),
        )]).unwrap();
        bounded.append(&full.slice_data(240, 241).unwrap()).unwrap();

        let result = crate::frame_runtime::refresh_cached(&mut bounded, Some(text), Some(
            crate::frame_runtime::CacheWindow { visible_start: 16, retained_start: 1, capacity: 35 },
        ));
        result.1.unwrap();
        assert!(result.0);
        let expected = crate::execute(&full, &node, options).unwrap().slice(205, 241).unwrap();
        assert!(bounded.column(text).unwrap().equals(&expected));
    }

    #[test]
    fn a_pending_mavp_checkpoint_can_seal_without_the_history_start_or_a_kept_point() {
        let text = "mavp:2,16,1@close,p";
        let node = crate::parse(text).unwrap();
        let full = DataFrame::new(vec!["close".into(), "p".into()], vec![
            Column::f64((0..640).map(|row| 100.0 + f64::from(row).sin()).collect()),
            Column::f64(vec![3.0; 640]),
        ], None).unwrap();
        let (values, _, _, mut anchors) = crate::exec::execute_with_states_and_anchors(&full, &node, Default::default()).unwrap();
        let anchor = anchors.pop().unwrap();
        assert_eq!(anchor.at, 511);
        let mut source = full.clone();
        let reach = crate::lookback::reach(&node);
        source.set_computed_column(text, values, std::sync::Arc::new((*node).clone()),
            reach, anchor.binding().key.clone(), Default::default()).unwrap();
        source.set_computed_checkpoint(text, Ok(anchor)).unwrap();
        let pending = checkpoint_for_retention(&source, text, 511, 60).unwrap().unwrap();
        assert_eq!(Replayer.checkpoint_raw_start(source.computed_directive(text).unwrap(), &pending).unwrap(), Some(60));

        let mut snapshot = source.continuation().unwrap();
        snapshot.origin = 60;
        snapshot.computed[0].valid_rows -= 60;
        snapshot.computed[0].checkpoint = None;
        let rows = source.slice_data(60, 640).unwrap();
        let rows = DataFrame::new(rows.names().to_vec(), rows.columns().to_vec(), None).unwrap();
        let mut tail = rows.with_continuation(snapshot, |_| Ok((std::sync::Arc::new((*node).clone()), reach)), |_, _| true).unwrap();
        tail.set_computed_pending(text, Some(pending)).unwrap();
        assert_eq!(tail.computed_since(text), Some(0));
        assert!(tail.computed_checkpoint(text).is_none());
        assert!(tail.computed_pending_checkpoint(text, 511).is_some());

        let sealed = checkpoint_for_retention(&tail, text, 511, 100).unwrap().unwrap();
        assert_eq!(sealed.binding().covered, 0..512);
        assert_eq!(Replayer.checkpoint_raw_start(tail.computed_directive(text).unwrap(), &sealed).unwrap(), Some(100));
        assert!(tail.computed_pending_checkpoint(text, 511).is_some());
    }

    #[test]
    fn a_wide_replay_declines_when_the_only_checkpoint_is_after_the_requested_row() {
        let text = "apo:2,100,8@(1)";
        let node = crate::parse(text).unwrap();
        let reach = crate::lookback::reach(&node);
        let full = DataFrame::from_columns(vec![], vec![], 8).unwrap();
        let mut frame = retained(&full, 2);
        let point_binding = binding(&full, &node, 0, 5);
        frame.set_computed_column(text, Column::f64(vec![f64::NAN; 6]), std::sync::Arc::new((*node).clone()),
            reach, point_binding.key.clone(), Default::default()).unwrap();
        let mut carried = frame.continuation().unwrap();
        carried.computed[0].since = 0;
        carried.source_history = full.continuation().unwrap().source_history;
        carried.computed[0].checkpoint = Some(Checkpoint::with_raw(point_binding, Vec::new()).unwrap());
        let base = DataFrame::new(frame.names().to_vec(), frame.columns().to_vec(), None).unwrap();
        let frame = base.with_continuation(carried, |_| Ok((std::sync::Arc::new((*node).clone()), reach)), |_, _| true).unwrap();
        assert!(checkpoint_at(&frame, text, 3).unwrap().is_none());
    }

    #[test]
    fn nearest_replay_checkpoint_shares_its_existing_owner() {
        let mut frame = DataFrame::new(vec!["close".into()],
            vec![Column::f64(vec![1.0; 1200])], None).unwrap();
        let node = crate::parse("ema:5").unwrap();
        let saved = crate::exec::capture(&frame, &node, 512, Default::default()).unwrap().unwrap();
        let values = Column::f64(vec![1.0; frame.height()]);
        frame.set_computed_column("ema:5", values, std::sync::Arc::new((*node).clone()),
            crate::lookback::reach(&node), saved.binding().key.clone(), Default::default()).unwrap();
        frame.set_computed_checkpoint("ema:5", Ok(saved)).unwrap();
        replayed(&frame, "ema:5", |history| {
            let nearest = history.nearest(600)?.unwrap();
            assert!(std::ptr::eq(&*nearest, frame.computed_checkpoint("ema:5").unwrap()));
            Ok(Some(()))
        }).unwrap().unwrap();
        let at = checkpoint_at(&frame, "ema:5", 511).unwrap().unwrap();
        let saved = frame.computed_checkpoint("ema:5").unwrap();
        assert!(std::ptr::eq(at.state.as_deref().unwrap(), saved.state.as_deref().unwrap()));
    }

    /// A checkpoint is of a row the frame holds, or one of its lead's: one asked for past
    /// its last row (up to the last `usize`) is none, never a row count wrapped past it.
    #[test]
    fn a_checkpoint_past_the_frames_last_row_is_none() {
        let close: Vec<f64> = (0..40).map(|i| 100.0 + (i as f64 * 0.7).sin()).collect();
        for text in ["ema:5", "mavp:2,10,1@close,p"] {
            let source = DataFrame::new(vec!["close".into(), "p".into()],
                vec![volas_core::Column::f64(close.clone()), volas_core::Column::f64(vec![4.0; 40])], None).unwrap();
            let node = crate::parse(text).unwrap();
            let mut frame = source.clone();
            frame.set_column(text, crate::execute(&source, &node, Default::default()).unwrap()).unwrap();
            frame.set_computed(text, std::sync::Arc::new((*node).clone()), crate::lookback::reach(&node)).unwrap();
            assert!(checkpoint_at(&frame, text, 30).unwrap().is_some(), "{text}");
            for at in [40, 41, usize::MAX - 1, usize::MAX] {
                assert!(checkpoint_at(&frame, text, at).unwrap().is_none(), "{text} at {at}");
            }
        }
    }

    #[test]
    fn raw_warmup_checkpoint_replays_states_and_anchors_through_replayer() {
        let text = "ema:3+wma:600+hhv:100@close";
        let node = crate::parse(text).unwrap();
        let full = DataFrame::new(vec!["close".into()],
            vec![Column::f64((1..=1040).map(f64::from).collect())], None).unwrap();
        let mut frame = retained(&full, 550);
        let reach = crate::lookback::reach(&node);
        let point = crate::exec::checkpoint(&full, &node, None, 550, true, Default::default()).unwrap().unwrap();
        frame.set_computed_column(text, Column::f64(vec![f64::NAN; 490]), std::sync::Arc::new((*node).clone()),
            reach, point.binding().key.clone(), Default::default()).unwrap();
        let mut carried = frame.continuation().unwrap();
        carried.computed[0].since = 0;
        carried.source_history = full.continuation().unwrap().source_history;
        carried.computed[0].checkpoint = Some(point);
        let base = DataFrame::new(frame.names().to_vec(), frame.columns().to_vec(), None).unwrap();
        let frame = base.with_continuation(carried, |_| Ok((std::sync::Arc::new((*node).clone()), reach)), |_, _| true).unwrap();

        let (state, before) = states_at(&frame, text, 54).unwrap().unwrap();
        assert!(!state.is_empty() && before.is_some());
        let anchor_pt = checkpoint_at(&frame, text, 1030).unwrap().unwrap();
        assert_eq!(anchor_pt.at, 1030);
        assert!(anchor_pt.state.is_some());

        // An invalid raw checkpoint (empty raw columns) declines cleanly.
        let mut bad = frame.clone();
        let point_binding = bad.computed_checkpoint(text).unwrap().binding().clone();
        bad.set_computed_checkpoint(text, Ok(Checkpoint::with_raw(point_binding, vec![]).unwrap())).unwrap();
        assert!(checkpoint_at(&bad, text, 603).unwrap().is_none());
    }

    #[test]
    fn oversized_raw_checkpoint_and_unbacked_frame_propagate_memory_error_through_replayer() {
        use volas_core::{Replay, VolasError};

        let host = volas_core::host_memory() as usize;
        let over_work = host / 24 + 16;

        let text = "ema:5@(1)";
        let node = crate::parse(text).unwrap();
        let reach = crate::lookback::reach(&node);
        let full = DataFrame::from_columns(vec![], vec![], over_work + 1).unwrap();
        let mut frame = retained(&full, over_work);
        let point_binding = binding(&full, &node, 0, over_work);
        frame.set_computed_column(text, Column::f64(vec![1.0]), std::sync::Arc::new((*node).clone()),
            reach, point_binding.key.clone(), Default::default()).unwrap();
        let mut carried = frame.continuation().unwrap();
        carried.computed[0].since = 0;
        carried.source_history = full.continuation().unwrap().source_history;
        carried.computed[0].checkpoint = Some(Checkpoint::with_raw(point_binding, vec![]).unwrap());
        let plain = DataFrame::new(frame.names().to_vec(), frame.columns().to_vec(), None).unwrap();
        let frame = plain.with_continuation(carried, |_| Ok((std::sync::Arc::new((*node).clone()), reach)), |_, _| true).unwrap();

        assert!(matches!(states_at(&frame, text, 1), Err(VolasError::Memory(_))));
        assert!(matches!(checkpoint_at(&frame, text, over_work), Err(VolasError::Memory(_))));
        assert!(matches!(Replayer.continuation(&frame, text, 1), Err(VolasError::Memory(_))));
        assert!(matches!(Replayer.boundary(&frame, text, 1), Err(VolasError::Memory(_))));

        // Unbacked zero-column frame starting at history row 0 refuses deferred checkpoint
        // sealing and live state recovery before allocating.
        let deferred = "mavp:2,3,1@(1),(2)";
        let dnode = crate::parse(deferred).unwrap();
        let dreach = crate::lookback::reach(&dnode);
        let huge = DataFrame::from_columns(vec![], vec![], over_work).unwrap();
        let mut tiny = DataFrame::new(vec![deferred.into()], vec![volas_core::Column::f64(vec![1.0])], None).unwrap();
        tiny.set_computed(deferred, std::sync::Arc::new((*dnode).clone()), dreach).unwrap();
        let anchors = tiny.computed_anchors_ref(deferred).unwrap();
        let history = History { df: &huge, node: &dnode, name: deferred, frame: &tiny, since: 0, anchors, options: Default::default() };
        let ready = history.over_lead().unwrap().unwrap();
        assert!(matches!(crate::exec_resume::prefix::seal(
            Frame::from(ready.rows.as_ref()).with_options(ready.history.options), &dnode, over_work,
        ), Err(VolasError::Memory(_))));
        let history2 = History { df: &huge, node: &dnode, name: deferred, frame: &huge, since: 0, anchors, options: Default::default() };
        let ready2 = history2.over_lead().unwrap().unwrap();
        assert!(matches!(ready2.at(over_work - 1), Err(VolasError::Memory(_))));

        // Semantic decline paths in over_lead and live_at return Ok(None).
        let mut dropped = DataFrame::new(vec![text.into()], vec![volas_core::Column::f64(vec![1.0])], None)
            .unwrap().with_origin(10).unwrap();
        dropped.set_computed(text, std::sync::Arc::new((*node).clone()), reach).unwrap();
        let mut carried_drop = dropped.continuation().unwrap();
        carried_drop.computed[0].since = 0;
        let dropped = DataFrame::new(dropped.names().to_vec(), dropped.columns().to_vec(), None)
            .unwrap()
            .with_continuation(carried_drop, |_| Ok((std::sync::Arc::new((*node).clone()), reach)), |_, _| true)
            .unwrap();
        assert!(checkpoint_at(&dropped, text, 10).unwrap().is_none());

        let dep_text = "mavp:2,3,1@close,p";
        let dep_node = crate::parse(dep_text).unwrap();
        let dep_reach = crate::lookback::reach(&dep_node);
        let mut missing_col = DataFrame::new(
            vec!["close".into(), dep_text.into()],
            vec![volas_core::Column::f64(vec![1.0, 2.0]), volas_core::Column::f64(vec![f64::NAN; 2])],
            None,
        ).unwrap();
        missing_col.set_computed(dep_text, std::sync::Arc::new((*dep_node).clone()), dep_reach).unwrap();
        assert!(matches!(states_at(&missing_col, dep_text, 2), Err(VolasError::Value(message)) if message.contains(r#""p""#)));
        let point_binding = missing_col.checkpoint_binding(dep_text.into(), Default::default(), 0, 1).unwrap();
        missing_col.set_computed_checkpoint(dep_text, Ok(Checkpoint::with_state(point_binding, vec![1.0].try_into().unwrap()).unwrap())).unwrap();
        assert!(matches!(states_at(&missing_col, dep_text, 2), Err(VolasError::Value(message)) if message.contains(r#""p""#)));
    }
}
