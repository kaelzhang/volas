//! Transactional cache publication (`FrameTransaction`) and atomic public refresh.

use volas_core::MemoryBudget;

use super::publish::CacheChange;
use super::{LiveFrame, ServiceError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefreshOutcome {
    pub changed: bool,
}

/// Exclusive staging transaction over a [`LiveFrame`]. All mutations and memory
/// charges stage on `candidate`; [`publish`](Self::publish) swaps the completed
/// state in infallibly, and dropping without publishing rolls back every change.
pub(super) struct FrameTransaction<'a> {
    target: &'a mut LiveFrame,
    candidate: LiveFrame,
    changed: bool,
}

impl<'a> FrameTransaction<'a> {
    pub(super) fn begin(
        target: &'a mut LiveFrame,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, ServiceError> {
        let mut scope = budget.scope();
        target.admit_storage_in(&mut scope)?;
        let candidate = target.clone_for_transaction(&mut scope)?;
        scope.commit();
        Ok(Self {
            target,
            candidate,
            changed: false,
        })
    }

    pub(super) fn target(&self) -> &LiveFrame {
        self.target
    }

    pub(super) fn candidate(&self) -> &LiveFrame {
        &self.candidate
    }

    pub(super) fn candidate_mut(&mut self) -> &mut LiveFrame {
        &mut self.candidate
    }

    pub(super) fn stage_cache(
        &mut self,
        name: &str,
        change: CacheChange,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<(), ServiceError> {
        if self.candidate.apply_cache_change(name, change, budget)? {
            self.changed = true;
        }
        Ok(())
    }

    pub(super) fn publish(mut self) -> RefreshOutcome {
        if self.candidate.forming.is_none() {
            self.candidate.forming = self.target.forming.take();
        }
        *self.target = self.candidate;
        RefreshOutcome {
            changed: self.changed,
        }
    }
}

impl LiveFrame {
    pub(super) fn try_step_single_row_in_place(
        &mut self,
        name: &str,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Option<RefreshOutcome>, ServiceError> {
        let height = self.height();
        let Some(pos) = self.frame.column_pos(name) else {
            return Ok(None);
        };
        let Some(meta) = self.computed.get(name) else {
            return Ok(None);
        };
        if meta.valid_rows >= height {
            return Ok(Some(RefreshOutcome { changed: false }));
        }
        if meta.valid_rows + 1 != height
            || meta.valid_rows == 0
            || meta.lost.is_some()
            || self.lead.is_some()
            || budget.remaining() < 65_536
        {
            return Ok(None);
        }
        let resume_abs = self.origin + meta.valid_rows;
        let end = self.origin + height;
        let (Some(ep), Some(ep_b)) = (meta.state.as_ref(), meta.state_binding.as_ref()) else {
            return Ok(None);
        };
        if ep.has_mavp_covered()
            || ep_b.covered.end != resume_abs
            || ep.next_row() != resume_abs
            || !self.source_view().proves_binding(ep_b)
        {
            return Ok(None);
        }
        let schedule = crate::exec_resume::plan::AnchorSchedule::new(&meta.directive);
        let record_anchor = meta.reach.history.recursive() && schedule.contains(meta.since, resume_abs);
        // Reuse `spare_state` in place (zero allocation) when available and unique,
        // otherwise fork `ep` so the column itself still steps in place without copying.
        let mut step_arc = {
            let mut reused = None;
            if let Some(mut spare_arc) = self.computed.get_mut(name).expect("checked").spare_state.take() {
                let ok = std::sync::Arc::strong_count(&spare_arc) == 1
                    && std::sync::Arc::get_mut(&mut spare_arc).is_some_and(|dst| {
                        let ep_ref = self.computed.get(name).expect("checked").state.as_ref().expect("checked");
                        dst.copy_from(ep_ref)
                    });
                if ok {
                    reused = Some(spare_arc);
                } else {
                    self.computed.get_mut(name).expect("checked").spare_state = Some(spare_arc);
                }
            }
            match reused {
                Some(arc) => arc,
                None => {
                    let ws = budget.workspace("step state fork");
                    let ep_ref = self.computed.get(name).expect("checked").state.as_ref().expect("checked");
                    let Ok(forked) = ep_ref.fork(&ws) else {
                        return Ok(None);
                    };
                    std::sync::Arc::new(forked)
                }
            }
        };
        let meta_ref = self.computed.get(name).expect("checked");
        let options = meta_ref.options;
        let directive = std::sync::Arc::clone(&meta_ref.directive);
        let frame = crate::operands::Frame::live(self).with_options(options);
        let stepped = crate::frame_runtime::step_scalar_in_place(
            frame,
            &directive,
            std::sync::Arc::get_mut(&mut step_arc).expect("unique"),
            resume_abs,
            budget,
        )
        .map_err(ServiceError::execution)?;
        let Some(scalar) = stepped else {
            if self.computed.get(name).expect("checked").spare_state.is_none() {
                self.computed.get_mut(name).expect("checked").spare_state = Some(step_arc);
            }
            return Ok(None);
        };
        let written = self
            .frame
            .column_mut(pos)
            .is_some_and(|col| col.try_set_scalar_in_place(height - 1, scalar));
        if !written {
            if self.computed.get(name).expect("checked").spare_state.is_none() {
                self.computed.get_mut(name).expect("checked").spare_state = Some(step_arc);
            }
            return Ok(None);
        }
        let anchor_cp = if record_anchor {
            let meta_ro = self.computed.get(name).expect("checked");
            meta_ro.state.as_ref().zip(meta_ro.state_binding.as_ref()).and_then(|(st, b)| {
                let mut cb = b.clone();
                cb.phase = super::CheckpointPhase::Closed;
                super::Checkpoint::with_state(cb, std::sync::Arc::clone(st)).ok()
            })
        } else {
            None
        };
        let meta_mut = self.computed.get_mut(name).expect("checked");
        let prev_state = meta_mut.state.replace(step_arc);
        let prev_binding = meta_mut.state_binding.take();
        let mut next_binding = meta_mut.spare_binding.take().or_else(|| prev_binding.clone()).expect("checked");
        if let Some(pb) = &prev_binding {
            next_binding.covered = pb.covered.start..end;
            next_binding.phase = super::CheckpointPhase::Forming;
            next_binding.generations.clear();
            if let Some(last) = self.source.spans().last() {
                if next_binding.generations.capacity() >= self.source.spans().len() {
                    next_binding.generations.extend(self.source.spans().iter().cloned());
                } else {
                    next_binding.generations.push(last.clone());
                }
            }
        }
        meta_mut.state_binding = Some(next_binding);
        if !matches!(scalar, volas_core::Scalar::NA(_)) && meta_mut.first_present.is_none() {
            meta_mut.set_first_present(Some(resume_abs));
        }
        if let Some(cp) = anchor_cp {
            let ws = budget.workspace("step anchor");
            let _ = meta_mut.anchors.merge_in(vec![cp], &ws);
        }
        meta_mut.state_before_last = prev_state;
        meta_mut.state_before_last_binding = prev_binding;
        meta_mut.valid_rows = height;
        Ok(Some(RefreshOutcome { changed: true }))
    }

    pub fn refresh_cached(
        &mut self,
        only: Option<&str>,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<RefreshOutcome, ServiceError> {
        if let Some(name) = only {
            if let Some(outcome) = self.try_step_single_row_in_place(name, budget)? {
                return Ok(outcome);
            }
        }
        let stale: Vec<String> = self
            .frame
            .names()
            .iter()
            .filter(|name| only.is_none_or(|target| target == name.as_str()))
            .filter(|name| {
                self.computed
                    .get(name.as_str())
                    .is_some_and(|meta| meta.valid_rows < self.height())
            })
            .cloned()
            .collect();
        if stale.is_empty() {
            return Ok(RefreshOutcome { changed: false });
        }

        let mut scope = budget.scope();
        let mut tx = FrameTransaction::begin(self, &mut scope)?;
        for name in &stale {
            let change = tx.candidate().prepare_refresh_in(name, &mut scope)?;
            if let Some(change) = change {
                tx.stage_cache(name, change, &mut scope)?;
            }
        }
        let outcome = tx.publish();
        scope.commit();
        Ok(outcome)
    }
}
