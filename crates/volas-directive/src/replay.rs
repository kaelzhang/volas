//! Replay of cached directive checkpoints over retained rows and anchors.

use std::borrow::Cow;

use volas_core::budget::MemoryBudget;
use volas_core::VolasError;

use crate::exec::ExecResult;
use crate::exec_resume::history;
use crate::exec_resume::plan::AnchorSchedule;
use crate::exec_resume::states;
use crate::live::{AnchorView, Checkpoint, CheckpointPhase, CheckpointRef, ServiceError};
use crate::operands::Frame;
use crate::types::Ast;

/// A staged checkpoint and any newly captured periodic anchors.
pub(crate) struct StagedCheckpoint {
    pub(crate) point: Checkpoint,
    pub(crate) anchors: Vec<Checkpoint>,
}

/// A retained point can be shared directly or rebound to the execution schema.
pub(crate) enum ReplayPoint {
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
    frame: Frame<'_>,
    node: &Ast,
    since: usize,
    point: &'a Checkpoint,
    budget: &MemoryBudget,
) -> ExecResult<Option<Cow<'a, Checkpoint>>> {
    if point.binding().covered.end < frame.origin() {
        return Ok(None);
    }
    let Some(boundary) = history::rebind_boundary(frame, node, since, point)? else {
        return Ok(None);
    };
    if let Some(state) = boundary.state.as_deref() {
        if let Some(need) = states::required_history(
            frame,
            node,
            boundary.binding().covered.end,
            Some(state),
            budget,
        )? {
            if frame.origin() > need.retain_from {
                return Ok(None);
            }
        }
    }
    Ok(Some(boundary))
}

/// The retained inputs and checkpoint view needed for replay.
pub(crate) struct ReplayHistory<'a> {
    pub(crate) node: &'a Ast,
    pub(crate) since: usize,
    pub(crate) anchors: AnchorView<'a>,
    pub(crate) kept: Option<&'a CheckpointRef>,
}

impl ReplayHistory<'_> {
    /// Stage a checkpoint at absolute row `at` (inclusive), reusing the nearest
    /// valid anchor or checkpoint when available.
    pub(crate) fn stage_at(
        &self,
        rows: Frame<'_>,
        target: Frame<'_>,
        at: usize,
        budget: &MemoryBudget,
    ) -> ExecResult<Option<StagedCheckpoint>> {
        let Some(last_row) = (target.origin() + target.height()).checked_sub(1) else {
            return Ok(None);
        };
        if at < self.since || at > last_row {
            return Ok(None);
        }
        let end = at + 1;
        let phase = if at < last_row {
            CheckpointPhase::Closed
        } else {
            CheckpointPhase::Forming
        };

        if !states::can_carry(self.node, rows.options()) {
            if crate::lookback::history(self.node).recursive()
                && !history::contains_dormant_recursive_mavp(self.node.node())
            {
                return Ok(None);
            }
            let prior = self
                .kept
                .map(|cp| &**cp)
                .filter(|cp| !cp.raw.is_empty() && cp.binding().covered.end <= end);
            return Ok(history::checkpoint_raw(
                rows,
                self.node,
                self.since,
                end,
                phase,
                prior,
                budget,
            )?
            .map(|point| StagedCheckpoint {
                point,
                anchors: Vec::new(),
            }));
        }

        let anchor = self.nearest_in(rows, at, budget)?;
        if anchor.is_none() && self.since < rows.origin() {
            return Ok(None);
        }
        if let Some(point) = anchor.as_ref().filter(|p| p.at == at) {
            return Ok(Some(StagedCheckpoint {
                point: (**point).clone(),
                anchors: Vec::new(),
            }));
        }

        rows.check_computed_positions()?;
        let schedule = AnchorSchedule::new(self.node);
        let from_cp = anchor.as_deref();
        let start = from_cp.map_or(self.since, |cp| cp.binding().covered.end);
        let stop = end.min(last_row);
        let marks = schedule.marks(self.since, start, stop, budget)?;

        if let Some(cp) = from_cp {
            if let Some((_, point, anchors)) =
                history::replay_state_to(
                    rows,
                    self.node,
                    cp,
                    end,
                    self.since,
                    marks.as_slice(),
                    budget,
                )?
            {
                return Ok(Some(StagedCheckpoint { point, anchors }));
            }
            return Ok(None);
        }

        let captured =
            states::capture_directive(rows, self.node, start..end, marks.as_slice(), None, budget)?;
        let Some(end_state) = captured.state else {
            return Ok(None);
        };
        let point =
            history::checkpoint_for_state(rows, self.node, self.since, end_state, phase, budget)?;
        let mut anchors = Vec::with_capacity(captured.marks.len());
        for (_, mark_state) in captured.marks {
            anchors.push(history::checkpoint_for_state(
                rows,
                self.node,
                self.since,
                mark_state,
                CheckpointPhase::Closed,
                budget,
            )?);
        }
        Ok(Some(StagedCheckpoint { point, anchors }))
    }

    /// The nearest checkpoint at or before absolute row `at` a replay can start from.
    pub(crate) fn nearest_in(
        &self,
        frame: Frame<'_>,
        at: usize,
        budget: &MemoryBudget,
    ) -> ExecResult<Option<ReplayPoint>> {
        let candidate = |cp: CheckpointRef, budget: &MemoryBudget| -> ExecResult<Option<ReplayPoint>> {
            if cp.at > at || cp.binding().covered.end < frame.origin() {
                return Ok(None);
            }
            match usable_boundary(frame, self.node, self.since, &cp, budget) {
                Ok(Some(Cow::Borrowed(_))) => Ok(Some(ReplayPoint::Shared(cp))),
                Ok(Some(Cow::Owned(point))) => Ok(Some(ReplayPoint::Rebound(point))),
                Ok(None) => Ok(None),
                Err(error @ ServiceError::Core(VolasError::Memory(_))) => Err(error),
                Err(_) => Ok(None),
            }
        };
        let kept = self
            .kept
            .cloned()
            .map(|cp| candidate(cp, budget))
            .transpose()?
            .flatten();
        let mut upper = Some(at);
        while let Some(point) = upper.and_then(|u| self.anchors.nearest(u)) {
            if kept.as_ref().is_some_and(|k| k.at > point.at) {
                break;
            }
            upper = point.at.checked_sub(1);
            if let Some(valid) = candidate(point, budget)? {
                return Ok(Some(valid));
            }
        }
        Ok(kept)
    }
}

#[cfg(test)]
mod tests {
    use volas_core::budget::MemoryBudget;
    use volas_core::{Column, DataFrame};

    use crate::LiveFrame;

    #[test]
    fn a_slice_start_past_the_frame_carries_no_checkpoint() {
        let base = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0])], None).unwrap();
        let mut frame = LiveFrame::new(base).unwrap();
        let mut budget = MemoryBudget::tracked();
        let node = crate::bind_live_frame(&frame, &crate::parse("ema:5").unwrap()).unwrap();
        frame
            .install_computed("ema:5", node, Default::default(), &mut budget)
            .unwrap();
        let mut empty = frame.slice_rows(usize::MAX, usize::MAX, &mut budget).unwrap();
        assert_eq!(empty.height(), 0);
        assert!(!empty.computed_warmed_at("ema:5", empty.origin()));

        let row = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0])], None).unwrap();
        empty.append_rows(&row, &mut budget).unwrap();
        empty.refresh_cached(None, &mut budget).unwrap();

        let mut fresh = LiveFrame::new(row).unwrap();
        let fresh_node = crate::bind_live_frame(&fresh, &crate::parse("ema:5").unwrap()).unwrap();
        fresh
            .install_computed("ema:5", fresh_node, Default::default(), &mut budget)
            .unwrap();
        assert!(empty
            .frame()
            .column("ema:5")
            .unwrap()
            .equals(fresh.frame().column("ema:5").unwrap()));
    }
}
