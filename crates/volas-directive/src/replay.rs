//! The directive layer's half of core row derivation. Replay uses the cached bound
//! directive and the continuation state's single owner, including retained input tails.
//! Anchor snapshots are published by the same pass that computed the cached values.

use std::borrow::Cow;

#[cfg(test)]
use volas_core::DataFrame;

use crate::exec_resume::plan::{AnchorSchedule, DirectiveExecPlan, ExecMode};
use crate::exec_resume::history;
use crate::live::{AnchorView, Checkpoint, CheckpointRef};
#[cfg(test)]
use crate::LiveFrame;
use crate::operands::Frame;
use crate::types::Ast;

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

/// A retained point can be shared directly or rebound to the execution schema.
pub(crate) enum ReplayPoint {
    Shared(CheckpointRef),
    Rebound(Checkpoint, u128),
}

impl ReplayPoint {
    pub(crate) fn extra_bytes(&self) -> u128 {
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
    let raw_start = boundary.state.as_deref()
        .map(|words| crate::exec_resume::required_raw_from(node, frame.options(), words))
        .transpose()?.flatten();
    Ok(raw_start.is_none_or(|start| frame.origin() <= start).then_some(boundary))
}

/// The retained inputs and checkpoint view needed for replay.
pub(crate) struct ReplayHistory<'a> {
    pub(crate) node: &'a Ast,
    pub(crate) since: usize,
    pub(crate) anchors: AnchorView<'a>,
    pub(crate) kept: Option<&'a CheckpointRef>,
}

impl ReplayHistory<'_> {
    pub(crate) fn stage_at_in_budget(
        &self,
        rows: Frame<'_>,
        target: Frame<'_>,
        at: usize,
        budget: &mut volas_core::MemoryBudget,
    ) -> volas_core::Result<Option<StagedCheckpoint>> {
        let h = self;
        let options = rows.options();
        let schedule = AnchorSchedule::new(h.node);
        // a frame without rows keeps no history; a row before the history's start, or
        // past the frame's last row, has none
        let Some(last_row) = (target.origin() + target.height()).checked_sub(1) else { return Ok(None); };
        if at < h.since || at > last_row {
            return Ok(None);
        }
        let mut anchor = self.nearest_in(rows, at)?;
        if anchor.is_none() && h.since < rows.origin() {
            return Ok(None);
        }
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
            && crate::exec_resume::window_history::supported(h.node, options)
            && history::raw_checkpoint_supported(h.node, options)
        {
            return Ok(history::checkpoint_in(rows, h.node, None, span_rows, true)?
                .map(|point| StagedCheckpoint::captured((point, Vec::new()))));
        }
        if from.is_none() && count == 0 && matches!(h.node.continuation(), crate::types::Continuation::Chain(_))
            && target.origin() == h.since
        {
            let input = target.inherit_storage(rows);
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
                    let retained = if target.origin() == h.since {
                        None
                    } else {
                        let ws = active.storage();
                        Some(active.slice_data_for_execution(skip, skip + k, &ws, 0)?)
                    };
                    let input = retained.as_ref().map_or_else(
                        || {
                            target.inherit_storage(active)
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
    pub(crate) fn nearest_in(&self, frame: Frame<'_>, at: usize) -> volas_core::Result<Option<ReplayPoint>> {
        let h = self;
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
