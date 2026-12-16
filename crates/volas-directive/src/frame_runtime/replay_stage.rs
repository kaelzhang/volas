//! Prepare checkpoint replay from a live frame's rows and source history.

use std::borrow::Cow;
use volas_compute::StateWords;
use volas_core::{MemoryBudget, Result};

use crate::exec_resume::{history, plan::AnchorSchedule};
use crate::live::{CarriedStates, Checkpoint, LiveFrame};
use crate::operands::Frame;
use crate::replay::{ReplayHistory, StagedCheckpoint, usable_boundary};

type StagedStates = (CarriedStates, Vec<Checkpoint>);

impl LiveFrame {
    pub(crate) fn stage_states_at_in(
        &self,
        name: &str,
        end: usize,
        budget: &mut MemoryBudget,
    ) -> Result<Option<StagedStates>> {
        if end == 0 || end > self.height() { return Ok(None); }
        let Some(last) = (self.origin() + end).checked_sub(1) else { return Ok(None); };
        let Some(history) = self.replay_history(name) else { return Ok(None); };
        budget.transient(|budget| {
            self.admit_current_in(budget)?;
            let rows = self.replay_rows_in(budget)?;
            let ws = budget.workspace("state replay");
            let options = self.computed_options(name).expect("replay column");
            let target = Frame::live(self, &ws).with_options(options);
            let rows_frame = Frame::live(rows.as_ref().unwrap_or(self), &ws).with_proof(self).with_options(options);
            let node = history.node;
            // Terminal chain states carry the same stage inputs as a full capture.
            let rows_frame = if matches!(node.continuation(), crate::types::Continuation::Chain(_)) {
                rows_frame.with_retained_stage_inputs()
            } else {
                rows_frame
            };
            let nearest = history.nearest_in(rows_frame, last)?;
            if nearest.is_none() && history.since < rows_frame.origin() {
                return Ok(None);
            }
            let from = nearest.as_ref().map_or(history.since, |cp| cp.at + 1);
            let schedule = AnchorSchedule::new(node);
            let mut last_reachable = from.saturating_add(schedule.spacing);
            if nearest.as_ref().is_none_or(|cp| cp.state.is_none()) {
                let since = history.since;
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
                history.stage_at_in_budget(rows_frame, target, last - 1, budget)?.map_or((None, Vec::new()), |staged| {
                        (Some((staged.point, staged.bytes)), staged.anchors)
                    })
            } else { (None, Vec::new()) };
            let (at, at_bytes) = match &before {
                Some((point, bytes)) => {
                    let resident = *bytes + history::anchors_bytes(&anchors, anchors.capacity());
                    let input = rows_frame.with_resident(resident);
                    let Some((_, at)) = history::replay_in(input, node, point, last + 1 - input.origin(), history.since)? else {
                        return Ok(None);
                    };
                    let bytes = history::checkpoint_bytes(&at);
                    (at, bytes)
                }
                None => match history.stage_at_in_budget(rows_frame, target, last, budget)? {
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
        &self,
        name: &str,
        at: usize,
        keep_from: usize,
        budget: &mut MemoryBudget,
    ) -> Result<Option<(Checkpoint, Vec<Checkpoint>)>> {
        let Some(history) = self.replay_history(name) else { return Ok(None); };
        budget.transient(|scope| {
            let rows = self.replay_rows_in(scope)?;
            let ws = scope.workspace("checkpoint retention");
            let options = self.computed_options(name).expect("replay column");
            let input = Frame::live(rows.as_ref().unwrap_or(self), &ws).with_proof(self).with_options(options);
            let target = Frame::live(self, &ws).with_options(options);
            let since = history.since;
            if let Some(pending) = self.computed_pending_checkpoint(name, at) {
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
            let Some(StagedCheckpoint { point, anchors, .. }) =
                history.stage_at_in_budget(input, target, at, scope)? else { return Ok(None); };
            let node = history.node;
            let anchor_bytes = history::anchors_bytes(&anchors, anchors.capacity());
            let point = history::retain_checkpoint(input.with_resident(anchor_bytes), node, point, keep_from)?;
            let point = history::checkpoint_for_target(target.with_resident(anchor_bytes), node, since, point)?;
            let anchors = history::checkpoints_for_target(
                target.with_resident(history::checkpoint_bytes(&point)), node, since, anchors,
            )?;
            Ok(Some((point, anchors)))
        })
    }

    pub(crate) fn stage_checkpoint_at_in(
        &self, name: &str, rows: Frame<'_>, at: usize, budget: &mut MemoryBudget,
    ) -> Result<Option<StagedCheckpoint>> {
        let Some(history) = self.replay_history(name) else { return Ok(None); };
        let options = self.computed_options(name).expect("replay column");
        let target = Frame::live(self, rows.storage_ref()).with_options(options);
        let rows = rows.with_proof(self).with_options(options);
        history.stage_at_in_budget(rows, target, at, budget)
    }

    pub(crate) fn replay_history(&self, name: &str) -> Option<ReplayHistory<'_>> {
        Some(ReplayHistory {
            node: self.computed_directive(name)?,
            since: self.computed_since(name)?,
            anchors: self.computed_anchors_ref(name)?,
            kept: self.computed_checkpoint_ref(name),
        })
    }

    fn replay_rows_in(&self, budget: &mut MemoryBudget) -> Result<Option<LiveFrame>> {
        if self.lead_rows() == 0 {
            return Ok(None);
        }
        self.led_in(self, self.lead_rows(), budget).map(Some)
    }
}
