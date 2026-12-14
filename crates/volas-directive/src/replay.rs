//! The directive layer's half of core row derivation. Replay uses the cached bound
//! directive and the continuation state's single owner, including retained input tails.
//! Anchor snapshots are published by the same pass that computed the cached values.

use std::borrow::Cow;

use volas_compute::StateWords;
#[cfg(test)]
use volas_core::DataFrame;

use crate::exec_resume::plan::{AnchorSchedule, DirectiveExecPlan, ExecMode};
use crate::exec_resume::{self, history};
use crate::live::{CarriedStates, Checkpoint, CheckpointRef, LiveFrame};
use crate::operands::Frame;
use crate::types::Ast;

/// Raw prefix start needed by a checkpoint's carried state, if any.
pub(crate) fn checkpoint_raw_start(node: &Ast, point: &Checkpoint) -> volas_core::Result<Option<usize>> {
    let Some(words) = point.state.as_deref() else {
        return Ok(None);
    };
    let binding = point.binding();
    let start = exec_resume::required_raw_from(node, binding.options, words)?;
    Ok(start.filter(|&start| start != binding.covered.end))
}

/// Boundary checkpoint for retaining rows from `start` onward on `frame`.
#[cfg(test)]
pub(crate) fn boundary_checkpoint(frame: &LiveFrame, name: &str, start: usize) -> volas_core::Result<Option<Checkpoint>> {
    if start > frame.frame().height() { return Ok(None); }
    let Some(at) = (frame.origin() + start).checked_sub(1) else { return Ok(None); };
    checkpoint_for_retention_in(frame, name, at, frame.origin() + start, &mut volas_core::MemoryBudget::host_default())
}

#[cfg(test)]
#[test]
fn replay_boundary_declines_a_start_past_the_frame() {
    let base = DataFrame::new(vec!["close".into()], vec![volas_core::Column::f64(vec![1.0])], None).unwrap();
    let frame = LiveFrame::new(base).unwrap();
    assert!(boundary_checkpoint(&frame, "ema:5", usize::MAX).unwrap().is_none());
}

/// The carried states of recursive cached column `name` as of `frame`'s rows `end - 1` and
/// `end - 2` (the latter when there is one), replayed from the nearest point of its
/// history before them the frame keeps ([`checkpoint_at_in`]) — what a selection ending
/// before its source's last row continues the column from. `Ok(None)` when they cannot be
/// replayed, or that point is more than `ANCHOR_SPACING` rows before them (the rows a
/// write left without anchors: the column is recomputed in one pass instead).
#[doc(hidden)]
pub fn states_at_in(
    frame: &LiveFrame,
    name: &str,
    end: usize,
    budget: &mut volas_core::MemoryBudget,
) -> volas_core::Result<Option<CarriedStates>> {
    budget.transient(|scope| {
        Ok(stage_states_at_in(frame, name, end, scope)?.map(|(words, _)| words))
    })
}

type StagedStates = (CarriedStates, Vec<Checkpoint>);

pub(crate) fn stage_states_at_in(
    frame: &LiveFrame,
    name: &str,
    end: usize,
    budget: &mut volas_core::MemoryBudget,
) -> volas_core::Result<Option<StagedStates>> {
    if end == 0 || end > frame.frame().height() { return Ok(None); }
    let Some(last) = (frame.origin() + end).checked_sub(1) else { return Ok(None); };
    replayed_in(frame, name, budget, |history, budget| {
        let node = history.history.node;
        let ws = budget.workspace("state replay");
        let rows_frame = Frame::live(history.rows.as_ref(), &ws)
            .with_proof(frame)
            .with_options(history.history.options);
        let nearest = history.nearest_in(rows_frame, last)?;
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
            return Ok(crate::exec_resume::history::replay_raw_states(rows_frame, node, cp, last, end > 1)?
                .map(|(last, before_last)| {
                (CarriedStates { last: Some(last), before_last }, Vec::new())
            }));
        }
        let (before, mut anchors) = if end > 1 {
            history.stage_at_in_budget(rows_frame, last - 1, budget)?.map_or((None, Vec::new()), |(point, anchors)| {
                    (Some(point), anchors)
                })
        } else { (None, Vec::new()) };
        let at = match &before {
            Some(b) => match history.step_in(rows_frame, b, last)? { Some(at) => at, None => return Ok(None) },
            None => match history.stage_at_in_budget(rows_frame, last, budget)? {
                Some((at, staged)) => { anchors = staged; at }
                None => return Ok(None),
            },
        };
        let Some(state) = at.state.as_ref() else { return Ok(None); };
        let (last_words, before_words) = StateWords::copy_pair(
            state,
            before.as_ref().and_then(|point| point.state.as_ref()),
            budget,
        )?;
        Ok(Some((CarriedStates { last: Some(last_words), before_last: before_words }, anchors)))
    })
}

#[doc(hidden)]
pub fn checkpoint_at_in(
    frame: &LiveFrame,
    name: &str,
    at: usize,
    budget: &mut volas_core::MemoryBudget,
) -> volas_core::Result<Option<Checkpoint>> {
    let Some(keep_from) = at.checked_add(1) else { return Ok(None); };
    checkpoint_for_retention_in(frame, name, at, keep_from, budget)
}

pub(crate) fn stage_checkpoint_for_retention_in(
    frame: &LiveFrame,
    name: &str,
    at: usize,
    keep_from: usize,
    budget: &mut volas_core::MemoryBudget,
) -> volas_core::Result<Option<(Checkpoint, Vec<Checkpoint>)>> {
    let Some(history) = History::for_column(frame, name) else { return Ok(None); };
    budget.transient(|scope| {
        let rows = history.rows_with_lead_in(scope)?;
        let ws = scope.workspace("checkpoint retention");
        let input = Frame::live(rows.as_ref(), &ws).with_proof(frame).with_options(history.options);
        let target = Frame::live(frame, &ws).with_options(history.options);
        let since = history.since;
        if let Some(pending) = frame.computed_pending_checkpoint(name, at) {
            let active = input.with_resident(history::checkpoint_bytes(pending));
            if let Some(point) = usable_boundary(active, history.node, since, pending)? {
                let point = match point {
                    Cow::Borrowed(point) => history::clone_checkpoint_in(active, point)?,
                    Cow::Owned(point) => point,
                };
                let point = history::retain_checkpoint(input, history.node, point, keep_from)?;
                let point = history::checkpoint_for_target(target, history.node, since, point)?;
                return Ok(Some((point, Vec::new())));
            }
        }
        if since < input.origin() {
            // The current retained inputs can supersede an unreachable boundary
            // when they independently prove the window's observations.
            if let Some(point) = history::checkpoint_retained_window(input, history.node, at)? {
                let point = history::checkpoint_for_target(target, history.node, since, point)?;
                return Ok(Some((point, Vec::new())));
            }
        }
        let Some(ready) = history.over_rows(rows) else { return Ok(None); };
        let rows_frame = Frame::live(ready.rows.as_ref(), &ws);
        let Some((point, anchors)) = ready.stage_at_in_budget(rows_frame, at, scope)? else { return Ok(None); };
        let node = ready.history.node;
        let anchor_bytes = history::anchors_bytes(&anchors, anchors.capacity());
        let point = history::retain_checkpoint(
            rows_frame.with_proof(frame).with_options(ready.history.options).with_resident(anchor_bytes),
            node, point, keep_from,
        )?;
        let point = history::checkpoint_for_target(target.with_resident(anchor_bytes), node, since, point)?;
        let anchors = history::checkpoints_for_target(
            target.with_resident(history::checkpoint_bytes(&point)), node, since, anchors,
        )?;
        Ok(Some((point, anchors)))
    })
}

pub(crate) fn checkpoint_for_retention_in(
    frame: &LiveFrame,
    name: &str,
    at: usize,
    keep_from: usize,
    budget: &mut volas_core::MemoryBudget,
) -> volas_core::Result<Option<Checkpoint>> {
    Ok(stage_checkpoint_for_retention_in(frame, name, at, keep_from, budget)?
        .map(|(point, _)| point))
}

#[doc(hidden)]
pub fn stage_checkpoint_at_in_budget(
    frame: &LiveFrame,
    name: &str,
    at: usize,
    budget: &mut volas_core::MemoryBudget,
) -> volas_core::Result<Option<(Checkpoint, Vec<Checkpoint>)>> {
    replayed_in(frame, name, budget, |history, budget| {
        let ws = budget.workspace("checkpoint replay");
        history.stage_at_in_budget(Frame::live(history.rows.as_ref(), &ws), at, budget)
    })
}

pub(crate) fn stage_checkpoint_at_in(
    frame: &LiveFrame, name: &str, rows: Frame<'_>, at: usize, budget: &mut volas_core::MemoryBudget,
) -> volas_core::Result<Option<(Checkpoint, Vec<Checkpoint>)>> {
    let Some(history) = History::for_column(frame, name) else { return Ok(None); };
    let kept = history.frame.computed_checkpoint_ref(history.name);
    if kept.is_none() && history.since < rows.origin() {
        return Ok(None);
    }
    let ready = Replayed { history, rows: FrameRows::Borrowed(frame), kept };
    ready.stage_at_in_budget(rows, at, budget)
}

fn replayed_in<R>(
    frame: &LiveFrame,
    name: &str,
    budget: &mut volas_core::MemoryBudget,
    f: impl FnOnce(&Replayed<'_>, &mut volas_core::MemoryBudget) -> volas_core::Result<Option<R>>,
) -> volas_core::Result<Option<R>> {
    let Some(history) = History::for_column(frame, name) else { return Ok(None); };
    budget.transient(|scope| {
        let rows = history.rows_with_lead_in(scope)?;
        let Some(ready) = history.over_rows(rows) else { return Ok(None); };
        f(&ready, scope)
    })
}

/// A retained point can be shared directly or rebound to the execution schema.
enum ReplayPoint {
    Shared(CheckpointRef),
    Rebound(Checkpoint),
}

impl std::ops::Deref for ReplayPoint {
    type Target = Checkpoint;

    fn deref(&self) -> &Checkpoint {
        match self {
            Self::Shared(point) => point,
            Self::Rebound(point) => point,
        }
    }
}

pub(crate) fn usable_boundary<'a>(
    frame: Frame<'_>, node: &Ast, since: usize, point: &'a Checkpoint,
) -> volas_core::Result<Option<Cow<'a, Checkpoint>>> {
    if point.binding().covered.end < frame.origin() {
        return Ok(None);
    }
    let Some(boundary) = history::rebind_boundary(frame, node, since, point)? else { return Ok(None); };
    Ok(history::applicable(frame, node, since, &boundary)?.then_some(boundary))
}

struct History<'a> {
    node: &'a Ast,
    name: &'a str,
    frame: &'a LiveFrame,
    since: usize,
    anchors: crate::live::AnchorView<'a>,
    options: volas_compute::IndicatorOptions,
}

enum FrameRows<'a> {
    Borrowed(&'a LiveFrame),
    Owned(Box<LiveFrame>),
}

impl FrameRows<'_> {
    fn as_ref(&self) -> &LiveFrame {
        match self {
            Self::Borrowed(frame) => frame,
            Self::Owned(frame) => frame,
        }
    }
}

impl std::ops::Deref for FrameRows<'_> {
    type Target = LiveFrame;

    fn deref(&self) -> &Self::Target {
        self.as_ref()
    }
}

struct Replayed<'a> {
    history: History<'a>,
    rows: FrameRows<'a>,
    kept: Option<&'a CheckpointRef>,
}

impl<'a> History<'a> {
    fn for_column(frame: &'a LiveFrame, name: &'a str) -> Option<Self> {
        let node = frame.computed_directive(name)?;
        let since = frame.computed_since(name)?;
        let anchors = frame.computed_anchors_ref(name)?;
        let options = frame.computed_options(name)?;
        Some(Self { node, name, frame, since, anchors, options })
    }

    fn rows_with_lead_in(&self, budget: &mut volas_core::MemoryBudget) -> volas_core::Result<FrameRows<'a>> {
        match self.frame.lead_rows() {
            0 => Ok(FrameRows::Borrowed(self.frame)),
            lead => {
                let frame = self.frame.led_in(self.frame, lead, budget)?;
                let mut scope = budget.scope();
                scope.charge_persistent(frame.height(), frame.materialized_lead_bytes(), "replay lead")?;
                scope.commit();
                Ok(FrameRows::Owned(Box::new(frame)))
            }
        }
    }

    fn over_rows(self, rows: FrameRows<'a>) -> Option<Replayed<'a>> {
        let kept = self.frame.computed_checkpoint_ref(self.name)
            .filter(|point| point.binding().covered.end >= rows.origin());
        if kept.is_none() && self.since < rows.origin() && self.anchors.nearest(usize::MAX).is_none() {
            return None;
        }
        Some(Replayed { history: self, rows, kept })
    }
}

impl Replayed<'_> {
    #[cfg(test)]
    fn at(&self, at: usize) -> volas_core::Result<Option<Checkpoint>> {
        let mut budget = volas_core::MemoryBudget::host_default();
        let ws = budget.workspace("checkpoint replay");
        Ok(self.stage_at_in_budget(Frame::live(self.rows.as_ref(), &ws), at, &mut budget)?
            .map(|(point, _)| point))
    }

    fn stage_at_in_budget(
        &self,
        rows: Frame<'_>,
        at: usize,
        budget: &mut volas_core::MemoryBudget,
    ) -> volas_core::Result<Option<(Checkpoint, Vec<Checkpoint>)>> {
        let h = &self.history;
        let rows = rows.with_proof(h.frame).with_options(h.options);
        let schedule = AnchorSchedule::new(h.node);
        // a frame without rows keeps no history; a row before the history's start, or
        // past the frame's last row, has none
        let Some(last_row) = (h.frame.origin() + h.frame.height()).checked_sub(1) else { return Ok(None); };
        if at < h.since || at > last_row {
            return Ok(None);
        }
        let mut anchor = self.nearest_in(rows, at)?;
        let from = anchor.as_deref();
        if let Some(point) = from.filter(|point| point.at == at) {
            return history::clone_checkpoint_in(rows, point).map(|point| Some((point, Vec::new())));
        }
        if let Some(cp) = from.filter(|cp| cp.state.is_none()) {
            return history::replay_raw_anchors(rows, h.node, cp, at, last_row, budget);
        }
        let done = from.as_ref().map_or(h.since, |cp| cp.at + 1);
        let span_rows = at + 1 - done;
        let first = schedule.next_end(h.since, done).unwrap_or(usize::MAX);
        let stop = (at + 1).min(last_row);
        let count = (first..stop.saturating_add(1)).step_by(schedule.spacing).len();
        if from.is_none() && count == 0 && matches!(h.node.continuation(), crate::types::Continuation::Chain(_))
            && h.frame.origin() == h.since
        {
            let input = Frame::live(h.frame, rows.storage_ref())
                .with_proof(h.frame)
                .inherit_storage(rows);
            let state = crate::exec_resume::initial_state::capture_prefix(input, h.node, span_rows)?;
            return Ok(history::checkpoint_in(input, h.node, state, span_rows, true)?
                .map(|point| (point, Vec::new())));
        }
        if from.is_none() && schedule.spacing > crate::live::ANCHOR_SPACING {
            return history::replay_anchored_prefix(
                rows, h.node, h.since, at, last_row, budget,
            );
        }
        let plan = crate::exec_resume::anchor_plan::AnchorPlan::for_periodic(h.node, count);
        let input_rows = if from.is_none() && count == 0 {
            // The sole capture starts at the directive's first row and has no
            // earlier window to reconstruct.
            span_rows
        } else {
            span_rows.saturating_add(crate::lookback::warm_span(crate::lookback::lookback(h.node)))
                .min(rows.height())
        };
        let carried_bytes = from.as_ref().map_or(0, |point| history::checkpoint_bytes(point));
        let admitted = DirectiveExecPlan::prepare(Some(rows), h.node, input_rows, ExecMode::WithStates, plan, carried_bytes)
            .admit(budget, None::<std::iter::Empty<usize>>)?;
        let frame = rows.with_storage(&admitted.storage);
        let mut anchors = admitted.storage.alloc_vec(plan.mark_count, carried_bytes)?;
        let mut anchor_payload = 0;
        let mut previous_bytes = carried_bytes;
        let mut previous = None;
        loop {
            let live = anchor_payload + previous_bytes
                + anchors.capacity() as u128 * size_of::<Checkpoint>() as u128;
            let active = frame.with_resident(live);
            let from = previous.as_ref().or(anchor.as_deref());
            let done = from.map_or(h.since, |cp| cp.at + 1); // the next row to replay
            let stop = schedule.next_end(h.since, done).map_or(at, |end| (end - 1).min(at));
            let next = match from {
                // from the history's start, which the frame's rows (or its lead's) hold
                None => {
                    let k = stop + 1 - h.since;
                    let Some(skip) = h.since.checked_sub(rows.origin()) else { return Ok(None); };
                    let retained = if h.frame.origin() == h.since {
                        None
                    } else {
                        let ws = active.storage();
                        Some(active.slice_data_for_execution(skip, skip + k, &ws, 0)?)
                    };
                    let input = retained.as_ref().map_or_else(
                        || {
                            Frame::live(h.frame, active.storage_ref()).with_proof(h.frame).inherit_storage(active)
                        },
                        |(df, bytes)| active.sliced(df, skip).with_resident(*bytes),
                    );
                    let state = crate::exec_resume::initial_state::capture_prefix(input, h.node, k)?;
                    let Some(cp) = history::checkpoint_in(input, h.node, state, k, true)? else { return Ok(None); };
                    cp
                }
                Some(cp) => {
                    let end = stop + 1 - rows.origin();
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
    fn nearest_in(&self, frame: Frame<'_>, at: usize) -> volas_core::Result<Option<ReplayPoint>> {
        let h = &self.history;
        let candidate = |cp: CheckpointRef| {
            if cp.at > at || cp.binding().covered.end < frame.origin() {
                return Ok(None);
            }
            let active = frame.with_resident(history::checkpoint_bytes(&cp));
            match usable_boundary(active, h.node, h.since, &cp) {
                Ok(Some(Cow::Borrowed(_))) => {},
                Ok(Some(Cow::Owned(point))) => return Ok(Some(ReplayPoint::Rebound(point))),
                Ok(None) => return Ok(None),
                Err(error @ volas_core::VolasError::Memory(_)) => return Err(error),
                Err(_) => return Ok(None),
            }
            Ok(Some(ReplayPoint::Shared(cp)))
        };
        let kept = self.kept.cloned().map(candidate).transpose()?.flatten();
        let mut upper = Some(at);
        while let Some(point) = upper.and_then(|upper| h.anchors.nearest(upper)) {
            if kept.as_ref().is_some_and(|kept| kept.at > point.at) { break; }
            upper = point.at.checked_sub(1);
            if let Some(point) = candidate(point)? { return Ok(Some(point)); }
        }
        Ok(kept)
    }

    /// The checkpoint as of absolute row `at`, replayed from `from` (a checkpoint before it).
    fn step_in(&self, frame: Frame<'_>, from: &Checkpoint, at: usize) -> volas_core::Result<Option<Checkpoint>> {
        let input = frame.with_resident(history::checkpoint_bytes(from));
        Ok(history::replay_in(input, self.history.node, from, at + 1 - self.rows.origin(), self.history.since)?.map(|(_, cp)| cp))
    }
}

#[cfg(test)]
mod cache_policy_tests {
    use super::*;
    use crate::checkpoint_fixtures::with_origin;
    use volas_core::Column;

    fn closes(n: usize, origin: usize) -> LiveFrame {
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64((0..n).map(|i| 100.0 + (i as f64 * 0.7).sin()).collect::<Vec<_>>())], None).unwrap();
        with_origin(df, origin)
    }
    fn bits(values: &[f64]) -> Vec<u64> { values.iter().map(|v| v.to_bits()).collect() }

    #[test]
    fn finite_cache_does_not_request_anchors_or_lose_terminal_states() {
        let source = closes(1600, 0);
        for text in ["ma:20", "close>ma:20", "ma:20@(roc:2)"] {
            let node = crate::parse(text).unwrap();
            let (_, cached_state, cached_before, cached_anchors) = crate::session_fixtures::execute_for_cache(source.frame(), &node, Default::default()).unwrap();
            assert!(cached_anchors.is_empty(), "finite cache: {text}");
            let (_, state, before, anchors) = crate::exec::execute_with_states_and_anchors_in(source.frame(), &node, Default::default(), &mut volas_core::MemoryBudget::host_default()).unwrap();
            assert_eq!(anchors.len(), 3, "explicit anchor request: {text}");
            assert_eq!(cached_state.as_deref().map(bits), state.as_deref().map(bits));
            assert_eq!(cached_before.as_deref().map(bits), before.as_deref().map(bits));
        }
    }

    #[test]
    fn finite_cached_tail_resumes_without_periodic_anchors() {
        for origin in [0, 17] {
            let source = closes(1700, origin);
            for text in ["ma:20", "close>ma:20", "ma:20@(roc:2)"] {
                let node = crate::parse(text).unwrap();
                let mut cached = with_origin(source.frame().slice_data(0, 1600).unwrap(), origin);
                crate::frame_runtime::PreparedCache::prepare_in(&cached, &node, text, 0, Default::default(), &mut volas_core::MemoryBudget::host_default())
                    .unwrap().publish_in(&mut cached, &mut volas_core::MemoryBudget::host_default()).unwrap();
                assert!(cached.computed_anchors_ref(text).unwrap().nearest(usize::MAX).is_none());
                let mut part = cached
                    .slice_rows(600, 1600, &mut volas_core::MemoryBudget::host_default())
                    .unwrap();
                let carried = crate::exec::checkpoint_cached(
                    &part,
                    text,
                    &mut volas_core::MemoryBudget::host_default(),
                )
                .unwrap()
                .unwrap();
                let rows = DataFrame::new(vec!["close".into()], vec![source.frame().column("close").unwrap().slice(1600, 1700).unwrap()], None).unwrap();
                part.append_rows(&rows, &mut volas_core::MemoryBudget::host_default())
                    .unwrap();
                let mut budget = volas_core::MemoryBudget::host_default();
                let ws = budget.workspace("test");
                let (tail, next) = crate::exec_resume::resume::execute_resume_in(Frame::live(&part, &ws), &node, &carried, 1000..part.height(), origin,
                    &mut budget).unwrap().unwrap();
                let expected = crate::execute(source.frame(), &node, Default::default()).unwrap().to_f64_vec().unwrap();
                assert_eq!(bits(&tail.to_f64_vec().unwrap()), bits(&expected[1600..]), "{text}, origin{origin}");
                let ws = DirectiveExecPlan::execution(source.frame(), &node, 1700, Default::default(), ExecMode::WithStates).unwrap();
                assert_eq!(bits(next.state.as_deref().unwrap()), bits(&crate::exec_resume::initial_state::initial_state_in(Frame::live(&source, &ws), &node, 1700).unwrap().unwrap()), "state {text}, origin{origin}");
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
                let raw = DataFrame::new(vec!["close".into()], vec![Column::f64_with(close, mask).unwrap()], None).unwrap();
                let source = with_origin(raw, origin);
                for text in ["ema:5@(ma:20)", "ema:5@(close>ma:20)"] {
                    let node = crate::parse(text).unwrap();
                    let mut live = source
                        .try_clone(&mut volas_core::MemoryBudget::host_default())
                        .unwrap();
                    crate::frame_runtime::PreparedCache::prepare_in(&live, &node, text, 0, Default::default(), &mut volas_core::MemoryBudget::host_default())
                        .unwrap().publish_in(&mut live, &mut volas_core::MemoryBudget::host_default()).unwrap();
                    // The typed pipeline snapshots its cursor even while a stage warms up.
                    let ends: Vec<_> = (512 - origin % 512..1600).step_by(512).collect();
                    let anchors = live.computed_anchors_ref(text).unwrap();
                    let mut found = Vec::new();
                    let mut budget = volas_core::MemoryBudget::host_default();
                    let ws = budget.workspace("test");
                    for &end in &ends {
                        let at = origin + end - 1;
                        let cp = anchors.nearest(at).unwrap();
                        assert_eq!(cp.at, at, "{text}");
                        let cp_ws = DirectiveExecPlan::execution(source.frame(), &node, cp.at + 1 - origin, Default::default(), ExecMode::WithStates).unwrap();
                        let prefix = crate::exec_resume::initial_state::initial_state_in(Frame::live(&source, &cp_ws), &node, cp.at + 1 - origin).unwrap().unwrap();
                        assert_eq!(bits(cp.state.as_ref().unwrap()), bits(&prefix), "{text}, origin{origin}, gap{gap:?}, at{}", cp.at);
                        found.push(cp.at + 1 - origin);
                    }
                    assert_eq!(found, ends, "{text}");
                    let explicit = crate::exec_resume::execute_for_live_cache_in(Frame::live(&source, &ws), &node, 0,
                        &mut budget,
                    ).unwrap();
                    assert_eq!(bits(&live.frame().column(text).unwrap().to_f64_vec().unwrap()), bits(&explicit.0.to_f64_vec().unwrap()));
                    let carried = live.continuation().unwrap().computed.remove(0);
                    assert_eq!(carried.state.as_ref().map(|s| bits(&s.words)), explicit.1.as_ref().map(|s| bits(&s.snapshot(0, &mut volas_core::MemoryBudget::host_default()).unwrap())));
                    assert_eq!(carried.state_before_last.as_ref().map(|s| bits(&s.words)), explicit.2.as_ref().map(|s| bits(&s.snapshot(0, &mut volas_core::MemoryBudget::host_default()).unwrap())));
                }
            }
        }
    }

    #[test]
    fn cached_mavp_anchors_keep_their_borrowed_input_across_nested_slices() {
        let text = "mavp:2,16,1@close,p";
        let node = crate::parse(text).unwrap();
        let mut source = closes(1600, 17);
        source.set_data_column_in("p", Column::f64(vec![3.0; 1600]), 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
        crate::frame_runtime::PreparedCache::prepare_in(&source, &node, text, 0, Default::default(), &mut volas_core::MemoryBudget::host_default())
            .unwrap().publish_in(&mut source, &mut volas_core::MemoryBudget::host_default()).unwrap();

        let anchor = source.computed_anchors_ref(text).unwrap().nearest(1100).unwrap();
        assert_eq!(anchor.at, 1023);
        let directive = source.computed_directive(text).unwrap();
        assert_eq!(checkpoint_raw_start(directive, &anchor).unwrap(), Some(17));

        let sliced = source
            .slice_rows(1083, 1550, &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        assert_eq!(sliced.computed_checkpoint(text).unwrap().at, 1023);
        assert_eq!(sliced.origin() - sliced.lead_rows(), 17);
        let nested = sliced
            .slice_rows(40, 420, &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        assert_eq!(nested.computed_checkpoint(text).unwrap().at, 1023);
        assert_eq!(nested.origin() - nested.lead_rows(), 17);

        let sealed = boundary_checkpoint(&nested, text, 0).unwrap().unwrap();
        assert_eq!(sealed.at + 1, nested.origin());
        assert_eq!(checkpoint_raw_start(directive, &sealed).unwrap(), None);
    }
}

#[cfg(test)]
mod checkpoint_sharing_tests {
    use super::*;
    use crate::checkpoint_fixtures::{binding, retained, with_origin};
    use volas_core::{Column, MemoryBudget, VolasError};

    fn checkpoint_at(frame: &LiveFrame, name: &str, at: usize) -> volas_core::Result<Option<Checkpoint>> {
        checkpoint_at_in(frame, name, at, &mut MemoryBudget::host_default())
    }

    fn states_at(frame: &LiveFrame, name: &str, end: usize) -> volas_core::Result<Option<CarriedStates>> {
        states_at_in(frame, name, end, &mut MemoryBudget::host_default())
    }

    fn checkpoint_for_retention(
        frame: &LiveFrame,
        name: &str,
        at: usize,
        keep_from: usize,
    ) -> volas_core::Result<Option<Checkpoint>> {
        checkpoint_for_retention_in(frame, name, at, keep_from, &mut MemoryBudget::host_default())
    }

    #[test]
    fn a_retained_mavp_point_can_recover_an_endpoint_that_lost_its_raw_prefix() {
        let text = "mavp:2,16,1@,p";
        let node = crate::parse("mavp:2,16,1@close,p").unwrap();
        let full = DataFrame::new(vec!["close".into(), "p".into()], vec![
            Column::f64((0..241).map(|row| 100.0 + f64::from(row).sin()).collect()),
            Column::f64((0..241).map(|row| if row == 240 { 16.0 } else { 3.0 }).collect()),
        ], None).unwrap();
        let mut bounded = LiveFrame::new(full.slice_data(0, 240).unwrap()).unwrap();
        let options = volas_compute::IndicatorOptions::default();
        crate::frame_runtime::PreparedCache::prepare_in(&bounded, &node, text, 0, options, &mut volas_core::MemoryBudget::host_default())
            .unwrap().publish_in(&mut bounded, &mut volas_core::MemoryBudget::host_default()).unwrap();
        let previous = bounded.continuation().unwrap().computed.remove(0).state_before_last.unwrap();
        let point = Checkpoint::with_state_in(previous.binding, volas_compute::StateWords::from_vec_in(previous.words, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        bounded.set_computed_checkpoint(text, Ok(point), &mut volas_core::MemoryBudget::host_default()).unwrap();
        let snapshot = bounded.continuation().unwrap();
        let restored = crate::bind_frame(&crate::parse(text).unwrap(),
            &|name| bounded.frame().has_column(name) && !bounded.is_computed(name)).unwrap();
        let reach = crate::lookback::reach(&restored);
        let plain = LiveFrame::new(DataFrame::new(bounded.frame().names().to_vec(), bounded.frame().columns().to_vec(), None).unwrap()).unwrap();
        let mut bounded = plain.with_continuation(snapshot, |_| Ok((restored.clone(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        let sealed = checkpoint_for_retention(&bounded, text, 238, 205).unwrap().unwrap();
        bounded.set_computed_checkpoint(text, Ok(sealed), &mut volas_core::MemoryBudget::host_default()).unwrap();
        bounded.compact_to(35, &mut MemoryBudget::host_default()).unwrap();
        bounded
            .append_rows(&full.slice_data(240, 241).unwrap(), &mut MemoryBudget::host_default())
            .unwrap();

        let result = crate::frame_runtime::refresh_cached(&mut bounded, Some(text), Some(
            crate::frame_runtime::CacheWindow { visible_start: 16, retained_start: 1, capacity: 35,
            }), &mut MemoryBudget::host_default());
        result.1.unwrap();
        assert!(result.0);
        let expected = crate::execute(&full, &node, options).unwrap().slice(205, 241).unwrap();
        assert!(bounded.frame().column(text).unwrap().equals(&expected));
    }

    #[test]
    fn a_pending_mavp_checkpoint_can_seal_without_the_history_start_or_a_kept_point() {
        let text = "mavp:2,16,1@close,p";
        let node = crate::parse(text).unwrap();
        let full = DataFrame::new(vec!["close".into(), "p".into()], vec![
            Column::f64((0..640).map(|row| 100.0 + f64::from(row).sin()).collect()),
            Column::f64(vec![3.0; 640]),
        ], None).unwrap();
        let (values, _, _, mut anchors) = crate::exec::execute_with_states_and_anchors_in(&full, &node, Default::default(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        let anchor = anchors.pop().unwrap();
        assert_eq!(anchor.at, 511);
        let mut source = LiveFrame::new(full.clone()).unwrap();
        let anchor = Checkpoint::with_state_in(binding(&source, &node, 0, anchor.at + 1), anchor.state.unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        let reach = crate::lookback::reach(&node);
        crate::checkpoint_fixtures::install_words(&mut source, text, &node, values, [None, None], Vec::new());
        source.set_computed_checkpoint(text, Ok(anchor), &mut volas_core::MemoryBudget::host_default()).unwrap();
        let pending = checkpoint_for_retention(&source, text, 511, 60).unwrap().unwrap();
        assert_eq!(checkpoint_raw_start(source.computed_directive(text).unwrap(), &pending).unwrap(), Some(60));

        let mut snapshot = source.continuation().unwrap();
        snapshot.origin = 60;
        snapshot.computed[0].valid_rows -= 60;
        snapshot.computed[0].checkpoint = None;
        let rows = source.frame().slice_data(60, 640).unwrap();
        let rows = LiveFrame::new(DataFrame::new(rows.names().to_vec(), rows.columns().to_vec(), None).unwrap()).unwrap();
        let mut tail = rows.with_continuation(snapshot, |_| Ok(((*node).clone(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        tail.set_computed_pending(text, Some(pending), &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert_eq!(tail.computed_since(text), Some(0));
        assert!(tail.computed_checkpoint(text).is_none());
        assert!(tail.computed_pending_checkpoint(text, 511).is_some());

        let sealed = checkpoint_for_retention(&tail, text, 511, 100).unwrap().unwrap();
        assert_eq!(sealed.binding().covered, 0..512);
        assert_eq!(checkpoint_raw_start(tail.computed_directive(text).unwrap(), &sealed).unwrap(), Some(100));
        assert!(tail.computed_pending_checkpoint(text, 511).is_some());
    }

    #[test]
    fn a_wide_replay_declines_when_the_only_checkpoint_is_after_the_requested_row() {
        let text = "apo:2,100,8@(1)";
        let node = crate::parse(text).unwrap();
        let reach = crate::lookback::reach(&node);
        let full = LiveFrame::new(DataFrame::from_columns(vec![], vec![], 8).unwrap()).unwrap();
        let mut frame = retained(&full, 2);
        let point_binding = binding(&full, &node, 0, 5);
        crate::checkpoint_fixtures::install_words(&mut frame, text, &node, Column::f64(vec![f64::NAN; 6]), [None, None], Vec::new());
        let mut carried = frame.continuation().unwrap();
        carried.computed[0].since = 0;
        carried.source_history = full.continuation().unwrap().source_history;
        carried.computed[0].checkpoint = Some(Checkpoint::with_raw_in(point_binding, Vec::new(), &mut volas_core::MemoryBudget::host_default()).unwrap());
        let base = LiveFrame::new(DataFrame::new(frame.frame().names().to_vec(), frame.frame().columns().to_vec(), None).unwrap()).unwrap();
        let frame = base.with_continuation(carried, |_| Ok(((*node).clone(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert!(checkpoint_at(&frame, text, 3).unwrap().is_none());
    }

    #[test]
    fn nearest_replay_checkpoint_shares_its_existing_owner() {
        let mut frame = LiveFrame::new(DataFrame::new(vec!["close".into()],
            vec![Column::f64(vec![1.0; 1200])], None).unwrap()).unwrap();
        let node = crate::parse("ema:5").unwrap();
        let saved = crate::session_fixtures::capture(frame.frame(), &node, 512, Default::default()).unwrap().unwrap();
        let saved = Checkpoint::with_state_in(binding(&frame, &node, 0, 512), saved.state.unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        let values = Column::f64(vec![1.0; frame.height()]);
        crate::checkpoint_fixtures::install_words(&mut frame, "ema:5", &node, values, [None, None], Vec::new());
        frame.set_computed_checkpoint("ema:5", Ok(saved), &mut volas_core::MemoryBudget::host_default()).unwrap();
        replayed_in(&frame, "ema:5", &mut volas_core::MemoryBudget::host_default(), |history, budget| {
            let ws = budget.workspace("test");
            let nearest = history.nearest_in(Frame::live(history.rows.as_ref(), &ws).with_proof(&frame), 600)?.unwrap();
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
            let mut frame = LiveFrame::new(source).unwrap();
            frame.install_computed(text, (*node).clone(), Default::default(), &mut MemoryBudget::host_default()).unwrap();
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
        let full = LiveFrame::new(DataFrame::new(vec!["close".into()],
            vec![Column::f64((1..=1040).map(f64::from).collect())], None).unwrap()).unwrap();
        let mut frame = retained(&full, 550);
        let reach = crate::lookback::reach(&node);
        let point = crate::session_fixtures::raw_prefix(full.frame(), &node, 550, Default::default()).unwrap().unwrap();
        let point = Checkpoint::with_raw_in(binding(&full, &node, 0, 550), point.raw.into_vec(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        crate::checkpoint_fixtures::install_words(&mut frame, text, &node, Column::f64(vec![f64::NAN; 490]), [None, None], Vec::new());
        let mut carried = frame.continuation().unwrap();
        carried.computed[0].since = 0;
        carried.source_history = full.continuation().unwrap().source_history;
        carried.computed[0].checkpoint = Some(point);
        let base = LiveFrame::new(DataFrame::new(frame.frame().names().to_vec(), frame.frame().columns().to_vec(), None).unwrap()).unwrap();
        let frame = base.with_continuation(carried, |_| Ok(((*node).clone(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).unwrap();

        let carried_states = states_at(&frame, text, 54).unwrap().unwrap();
        assert!(carried_states.last.as_ref().is_some_and(|s| !s.is_empty()) && carried_states.before_last.is_some());
        let anchor_pt = checkpoint_at(&frame, text, 1030).unwrap().unwrap();
        assert_eq!(anchor_pt.at, 1030);
        assert!(anchor_pt.state.is_some());

        // An invalid raw checkpoint (empty raw columns) declines cleanly.
        let mut bad = frame
            .try_clone(&mut volas_core::MemoryBudget::host_default())
            .unwrap();
        let point_binding = bad.computed_checkpoint(text).unwrap().binding().clone();
        bad.set_computed_checkpoint(text, Ok(Checkpoint::with_raw_in(point_binding, vec![], &mut volas_core::MemoryBudget::host_default()).unwrap()), &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert!(checkpoint_at(&bad, text, 603).unwrap().is_none());
    }

    #[test]
    fn oversized_raw_checkpoint_and_unbacked_frame_propagate_memory_error_through_replayer() {
        let host = volas_core::host_memory() as usize;
        let over_work = host / 24 + 16;

        let text = "ema:5@(1)";
        let node = crate::parse(text).unwrap();
        let reach = crate::lookback::reach(&node);
        let full = LiveFrame::new(DataFrame::from_columns(vec![], vec![], over_work + 1).unwrap()).unwrap();
        let mut frame = retained(&full, over_work);
        let point_binding = binding(&full, &node, 0, over_work);
        crate::checkpoint_fixtures::install_words(&mut frame, text, &node, Column::f64(vec![1.0]), [None, None], Vec::new());
        let mut carried = frame.continuation().unwrap();
        carried.computed[0].since = 0;
        carried.source_history = full.continuation().unwrap().source_history;
        carried.computed[0].checkpoint = Some(Checkpoint::with_raw_in(point_binding, vec![], &mut volas_core::MemoryBudget::host_default()).unwrap());
        let plain = LiveFrame::new(DataFrame::new(frame.frame().names().to_vec(), frame.frame().columns().to_vec(), None).unwrap()).unwrap();
        let frame = plain.with_continuation(carried, |_| Ok(((*node).clone(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).unwrap();

        assert!(matches!(states_at(&frame, text, 1), Err(VolasError::Memory(_))));
        assert!(matches!(checkpoint_at(&frame, text, over_work), Err(VolasError::Memory(_))));
        assert!(matches!(boundary_checkpoint(&frame, text, 1), Err(VolasError::Memory(_))));

        // Unbacked zero-column frame starting at history row 0 refuses deferred checkpoint
        // sealing and live state recovery before allocating.
        let deferred = "mavp:2,3,1@(1),(2)";
        let dnode = crate::parse(deferred).unwrap();
        let huge = LiveFrame::new(DataFrame::from_columns(vec![], vec![], over_work).unwrap()).unwrap();
        let mut tiny = LiveFrame::new(DataFrame::from_columns(vec![], vec![], 1).unwrap()).unwrap();
        crate::checkpoint_fixtures::install_words(&mut tiny, deferred, &dnode, Column::f64(vec![1.0]), [None, None], Vec::new());
        let anchors = tiny.computed_anchors_ref(deferred).unwrap();
        let history = History { node: &dnode, name: deferred, frame: &huge, since: 0, anchors, options: Default::default() };
        let mut budget = volas_core::MemoryBudget::host_default();
        let rows = history.rows_with_lead_in(&mut budget).unwrap();
        let ready = history.over_rows(rows).unwrap();
        let ws = budget.workspace("test");
        assert!(matches!(crate::exec_resume::initial_state::capture_prefix(
            Frame::live(ready.rows.as_ref(), &ws).with_options(ready.history.options), &dnode, over_work,
        ), Err(VolasError::Memory(_))));
        assert!(matches!(ready.at(over_work - 1), Err(VolasError::Memory(_))));

        // Semantic decline paths in over_lead and live_at return Ok(None).
        let mut dropped = with_origin(
            DataFrame::from_columns(vec![], vec![], 1).unwrap(),
            10,
        );
        crate::checkpoint_fixtures::install_words(&mut dropped, text, &node, Column::f64(vec![1.0]), [None, None], Vec::new());
        let mut carried_drop = dropped.continuation().unwrap();
        carried_drop.computed[0].since = 0;
        let dropped = LiveFrame::new(DataFrame::new(dropped.frame().names().to_vec(), dropped.frame().columns().to_vec(), None)
            .unwrap()).unwrap()
            .with_continuation(carried_drop, |_| Ok(((*node).clone(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        assert!(checkpoint_at(&dropped, text, 10).unwrap().is_none());

        let dep_text = "obv@close,p";
        let dep_node = crate::parse(dep_text).unwrap();
        let mut missing_col = LiveFrame::new(DataFrame::new(
            vec!["close".into(), dep_text.into()],
            vec![volas_core::Column::f64(vec![1.0, 2.0]), volas_core::Column::f64(vec![f64::NAN; 2])],
            None,
        ).unwrap()).unwrap();
        let complete = DataFrame::new(
            vec!["close".into(), "p".into()],
            vec![Column::f64(vec![1.0, 2.0]), Column::f64(vec![2.0, 2.0])],
            None,
        ).unwrap();
        let mut complete = LiveFrame::new(complete).unwrap();
        crate::checkpoint_fixtures::install_words(
            &mut complete, dep_text, &dep_node, Column::f64(vec![f64::NAN; 2]), [None, None], Vec::new(),
        );
        missing_col.computed = complete.computed.iter()
            .map(|(name, meta)| (name.clone(), meta.clone()))
            .collect();
        assert!(matches!(states_at(&missing_col, dep_text, 2), Err(VolasError::Directive(message)) if message.contains(r#""p""#)));
        let point_binding = complete.checkpoint_binding(complete.computed_binding_key(dep_text).unwrap().into(), Default::default(), 0, 1).unwrap();
        complete.set_computed_checkpoint(dep_text, Ok(Checkpoint::with_state_in(point_binding, volas_compute::StateWords::from_vec_in(vec![1.0], &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap()), &mut volas_core::MemoryBudget::host_default()).unwrap();
        missing_col.computed = std::mem::take(&mut complete.computed);
        assert!(matches!(states_at(&missing_col, dep_text, 2), Err(VolasError::Directive(message)) if message.contains(r#""p""#)));
    }
}
