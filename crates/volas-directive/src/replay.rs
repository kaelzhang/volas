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

#[cfg(test)]
#[test]
fn a_slice_start_past_the_frame_carries_no_checkpoint() {
    let base = DataFrame::new(vec!["close".into()], vec![volas_core::Column::f64(vec![1.0])], None).unwrap();
    let mut frame = LiveFrame::new(base).unwrap();
    let mut budget = volas_core::MemoryBudget::host_default();
    let node = crate::bind_live_frame(&frame, &crate::parse("ema:5").unwrap()).unwrap();
    frame.install_computed("ema:5", node, Default::default(), &mut budget).unwrap();
    let empty = frame.slice_rows(usize::MAX, usize::MAX, &mut budget).unwrap();
    assert_eq!(empty.height(), 0);
    assert!(empty.computed_checkpoint("ema:5").is_none());
}

type StagedStates = (CarriedStates, Vec<Checkpoint>);

pub(crate) struct StagedCheckpoint {
    pub(crate) point: Checkpoint,
    pub(crate) anchors: Vec<Checkpoint>,
    /// Additional checkpoint bytes beyond the admitted source and anchors.
    pub(crate) bytes: u128,
}

impl StagedCheckpoint {
    fn captured((point, anchors): (Checkpoint, Vec<Checkpoint>)) -> Self {
        let shared = anchors.last().is_some_and(|anchor| std::ptr::eq(anchor.binding(), point.binding()));
        let bytes = if shared { 0 } else { history::checkpoint_bytes(&point) };
        Self { point, anchors, bytes }
    }
}

pub(crate) fn stage_states_at_in(
    frame: &LiveFrame,
    name: &str,
    end: usize,
    budget: &mut volas_core::MemoryBudget,
) -> volas_core::Result<Option<StagedStates>> {
    if end == 0 || end > frame.frame().height() { return Ok(None); }
    let Some(last) = (frame.origin() + end).checked_sub(1) else { return Ok(None); };
    let Some(history) = History::for_column(frame, name) else { return Ok(None); };
    budget.transient(|budget| {
        frame.admit_current_in(budget)?;
        let rows = history.rows_with_lead_in(budget)?;
        let Some(history) = history.over_rows(rows) else { return Ok(None); };
        let node = history.history.node;
        let ws = budget.workspace("state replay");
        let rows_frame = Frame::live(history.rows.as_ref(), &ws)
            .with_proof(frame)
            .with_options(history.history.options);
        // Terminal chain states carry the same stage inputs as a full capture.
        let rows_frame = if matches!(node.continuation(), crate::types::Continuation::Chain(_)) {
            rows_frame.with_retained_stage_inputs()
        } else {
            rows_frame
        };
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
            let input = rows_frame.with_resident(cp.extra_bytes());
            return Ok(crate::exec_resume::history::replay_raw_states(input, node, cp, last, end > 1)?
                .map(|(last, before_last)| {
                (CarriedStates { last: Some(last), before_last }, Vec::new())
            }));
        }
        drop(nearest);
        let (before, mut anchors) = if end > 1 {
            history.stage_at_in_budget(rows_frame, last - 1, budget)?.map_or((None, Vec::new()), |staged| {
                    (Some((staged.point, staged.bytes)), staged.anchors)
                })
        } else { (None, Vec::new()) };
        let (at, at_bytes) = match &before {
            Some((point, bytes)) => {
                let resident = *bytes + history::anchors_bytes(&anchors, anchors.capacity());
                let input = rows_frame.with_resident(resident);
                let Some((_, at)) = history::replay_in(input, node, point, last + 1 - input.origin(), history.history.since)? else {
                    return Ok(None);
                };
                let bytes = history::checkpoint_bytes(&at);
                (at, bytes)
            }
            None => match history.stage_at_in_budget(rows_frame, last, budget)? {
                Some(staged) => { anchors = staged.anchors; (staged.point, staged.bytes) }
                None => return Ok(None),
            },
        };
        let Some(state) = at.state.as_ref() else { return Ok(None); };
        let resident = at_bytes + before.as_ref().map_or(0, |(_, bytes)| *bytes)
            + history::anchors_bytes(&anchors, anchors.capacity());
        let (last_words, before_words) = StateWords::copy_pair(
            state,
            before.as_ref().and_then(|(point, _)| point.state.as_ref()),
            resident,
            budget,
        )?;
        Ok(Some((CarriedStates { last: Some(last_words), before_last: before_words }, anchors)))
    })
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
            let active = input;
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
        let Some(StagedCheckpoint { point, anchors, .. }) = ready.stage_at_in_budget(rows_frame, at, scope)? else { return Ok(None); };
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

pub(crate) fn stage_checkpoint_at_in(
    frame: &LiveFrame, name: &str, rows: Frame<'_>, at: usize, budget: &mut volas_core::MemoryBudget,
) -> volas_core::Result<Option<StagedCheckpoint>> {
    let Some(history) = History::for_column(frame, name) else { return Ok(None); };
    let kept = history.frame.computed_checkpoint_ref(history.name);
    if kept.is_none() && history.since < rows.origin() && history.anchors.nearest(at).is_none() {
        return Ok(None);
    }
    let ready = Replayed { history, rows: FrameRows::Borrowed(frame), kept };
    ready.stage_at_in_budget(rows, at, budget)
}

/// A retained point can be shared directly or rebound to the execution schema.
enum ReplayPoint {
    Shared(CheckpointRef),
    Rebound(Checkpoint, u128),
}

impl ReplayPoint {
    fn extra_bytes(&self) -> u128 {
        match self {
            Self::Shared(_) => 0,
            Self::Rebound(_, bytes) => *bytes,
        }
    }
}

impl std::ops::Deref for ReplayPoint {
    type Target = Checkpoint;

    fn deref(&self) -> &Checkpoint {
        match self {
            Self::Shared(point) => point,
            Self::Rebound(point, _) => point,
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
                let bytes = frame.materialized_lead_bytes(&mut scope)?;
                scope.charge_persistent(frame.height(), bytes, "replay lead")?;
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
            .map(|staged| staged.point))
    }

    fn stage_at_in_budget(
        &self,
        rows: Frame<'_>,
        at: usize,
        budget: &mut volas_core::MemoryBudget,
    ) -> volas_core::Result<Option<StagedCheckpoint>> {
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
        if anchor.as_ref().is_some_and(|point| point.at == at) {
            let (point, bytes) = match anchor.take().expect("exact checkpoint") {
                ReplayPoint::Shared(point) => (history::clone_checkpoint_in(rows, &point)?, point.raw_copy_bytes()),
                ReplayPoint::Rebound(point, bytes) => (point, bytes),
            };
            return Ok(Some(StagedCheckpoint { point, anchors: Vec::new(), bytes }));
        }
        let from = anchor.as_deref();
        if let Some(cp) = from.filter(|cp| cp.state.is_none()) {
            let rows = rows.with_resident(anchor.as_ref().map_or(0, ReplayPoint::extra_bytes));
            return Ok(history::replay_raw_anchors(rows, h.node, cp, at, last_row, budget)?.map(StagedCheckpoint::captured));
        }
        let done = from.as_ref().map_or(h.since, |cp| cp.at + 1);
        let span_rows = at + 1 - done;
        let first = schedule.next_end(h.since, done).unwrap_or(usize::MAX);
        let stop = (at + 1).min(last_row);
        let count = (first..stop.saturating_add(1)).step_by(schedule.spacing).len();
        if from.is_none() && h.since == rows.origin()
            && crate::exec_resume::window_history::supported(h.node, h.options)
            && history::raw_checkpoint_supported(h.node, h.options)
        {
            return Ok(history::checkpoint_in(rows, h.node, None, span_rows, true)?
                .map(|point| StagedCheckpoint::captured((point, Vec::new()))));
        }
        if from.is_none() && count == 0 && matches!(h.node.continuation(), crate::types::Continuation::Chain(_))
            && h.frame.origin() == h.since
        {
            let input = Frame::live(h.frame, rows.storage_ref())
                .with_proof(h.frame)
                .inherit_storage(rows);
            let state = crate::exec_resume::initial_state::capture_prefix(input, h.node, span_rows)?;
            return Ok(history::checkpoint_in(input, h.node, state, span_rows, true)?
                .map(|point| StagedCheckpoint::captured((point, Vec::new()))));
        }
        if from.is_none() && schedule.spacing > crate::live::ANCHOR_SPACING {
            return Ok(history::replay_anchored_prefix(
                rows, h.node, h.since, at, last_row, budget,
            )?.map(StagedCheckpoint::captured));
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
        let carried_bytes = anchor.as_ref().map_or(0, ReplayPoint::extra_bytes);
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
                return Ok(Some(StagedCheckpoint { point: next, anchors, bytes: previous_bytes }));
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
            match usable_boundary(frame, h.node, h.since, &cp) {
                Ok(Some(Cow::Borrowed(_))) => {},
                Ok(Some(Cow::Owned(point))) => {
                    let bytes = point.rebound_bytes_in(&cp, &mut frame.sub_budget(1)?)?;
                    return Ok(Some(ReplayPoint::Rebound(point, bytes)));
                }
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

}

#[cfg(test)]
mod tests;
