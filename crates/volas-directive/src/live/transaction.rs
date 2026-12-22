//! Transactional cache publication (`FrameTransaction`) and atomic public refresh.

use volas_core::budget::{LeaseBag, MemoryBudget};
use volas_core::PhysicalRow;

use super::coords::AbsRow;
use super::publish::CacheChange;
use super::{LiveFrame, ServiceError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefreshOutcome {
    pub changed: bool,
}

pub(super) enum InPlaceOutcome {
    Stepped {
        outcome: RefreshOutcome,
        prev_anchors: Option<super::Anchors>,
    },
    FallbackToTransaction,
}

/// Exclusive staging transaction over a [`LiveFrame`]. All mutations and memory
/// charges stage on `candidate`; [`publish_in`](Self::publish_in) reconciles
/// surviving leases and swaps the completed state in atomically, and dropping
/// without publishing rolls back every change.
pub(super) struct FrameTransaction<'a> {
    target: &'a mut LiveFrame,
    candidate: LiveFrame,
    changed: bool,
}

impl<'a> FrameTransaction<'a> {
    pub(super) fn begin(
        target: &'a mut LiveFrame,
        budget: &MemoryBudget,
    ) -> std::result::Result<Self, ServiceError> {
        let ledger_id = budget.ledger_id();
        let staged_leases = target.admit_on(budget, "transaction source")?;
        let mut candidate = target.clone_for_transaction(budget)?;
        candidate
            .serving_leases
            .merge_from(&target.serving_leases, Some(ledger_id))?;
        candidate.serving_leases.set(ledger_id, staged_leases)?;
        candidate.column_leases.merge_from(&target.column_leases);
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
        budget: &MemoryBudget,
    ) -> std::result::Result<(), ServiceError> {
        if self.candidate.apply_cache_change(name, change, budget)? {
            self.changed = true;
        }
        Ok(())
    }

    pub(super) fn publish_in(
        mut self,
        budget: &MemoryBudget,
    ) -> std::result::Result<RefreshOutcome, ServiceError> {
        let ledger_id = budget.ledger_id();
        let mut surviving_owners = Vec::new();
        self.candidate.collect_owners(&mut surviving_owners)?;
        if self.candidate.forming.is_none() {
            if let Some(forming) = &self.target.forming {
                forming.collect_owners(&mut surviving_owners)?;
            }
        }
        let post_leases = LeaseBag::admit_owners(
            surviving_owners.iter().copied(),
            budget,
            "transaction publish",
        )?;
        let next_serving = self.candidate.serving_leases.prepared_replace_surviving(
            ledger_id,
            post_leases,
            &surviving_owners,
        )?;
        let next_col_leases = self
            .candidate
            .column_leases
            .prepared_retain_surviving(Some(ledger_id), &surviving_owners)?;

        if self.candidate.forming.is_none() {
            self.candidate.forming = self.target.forming.take();
        }
        self.candidate.serving_leases = next_serving;
        self.candidate.column_leases = next_col_leases;
        *self.target = self.candidate;
        Ok(RefreshOutcome {
            changed: self.changed,
        })
    }
}

impl LiveFrame {
    pub(super) fn try_step_single_row_in_place(
        &mut self,
        name: &str,
        budget: &MemoryBudget,
    ) -> std::result::Result<InPlaceOutcome, ServiceError> {
        let height = self.height();
        let Some(pos) = self.frame.column_pos(name) else {
            return Ok(InPlaceOutcome::FallbackToTransaction);
        };
        let Some(meta) = self.computed.get(name) else {
            return Ok(InPlaceOutcome::FallbackToTransaction);
        };
        if meta.valid_rows >= height {
            return Ok(InPlaceOutcome::Stepped {
                outcome: RefreshOutcome { changed: false },
                prev_anchors: None,
            });
        }
        if meta.valid_rows + 1 != height
            || meta.valid_rows == 0
            || meta.lost.is_some()
            || self.lead.is_some()
        {
            return Ok(InPlaceOutcome::FallbackToTransaction);
        }
        let origin = AbsRow(self.origin);
        let resume_abs = AbsRow(origin.as_usize() + meta.valid_rows);
        let end = AbsRow(origin.as_usize() + height);
        let (Some(ep), Some(ep_b)) = (meta.state.as_ref(), meta.state_binding.as_ref()) else {
            return Ok(InPlaceOutcome::FallbackToTransaction);
        };
        if ep.has_mavp_covered()
            || ep_b.covered.end != resume_abs.as_usize()
            || ep.next_row() != resume_abs.as_usize()
            || !self.source_view().proves_binding(ep_b)
        {
            return Ok(InPlaceOutcome::FallbackToTransaction);
        }
        let schedule = crate::exec_resume::plan::AnchorSchedule::new(&meta.directive);
        let record_anchor =
            meta.reach.history.recursive() && schedule.contains(meta.since, resume_abs.as_usize());
        let next_anchors = if record_anchor {
            let mut cb = ep_b.clone();
            cb.phase = super::CheckpointPhase::Closed;
            let Ok(cp) = super::Checkpoint::with_state(cb, std::sync::Arc::clone(ep)) else {
                return Ok(InPlaceOutcome::FallbackToTransaction);
            };
            let Ok(mut anchor_res) = budget.try_reserve(0, "step anchor") else {
                return Ok(InPlaceOutcome::FallbackToTransaction);
            };
            let Ok(mut staged) = meta.anchors.fork_in(&mut anchor_res) else {
                return Ok(InPlaceOutcome::FallbackToTransaction);
            };
            if staged.merge_in(vec![cp], &mut anchor_res).is_err() {
                return Ok(InPlaceOutcome::FallbackToTransaction);
            }
            drop(anchor_res);
            Some(staged)
        } else {
            None
        };
        // Prepare the next endpoint binding with full generation-span proof before mutating
        // any column storage; reuse `spare_binding`'s unique `GenerationList` in place when
        // capacity suffices so steady-state 1-row steps allocate 0 heap bytes.
        let covered_start = ep_b.covered.start;
        let mut next_binding = {
            let meta_mut = self.computed.get_mut(name).expect("checked");
            meta_mut
                .spare_binding
                .take()
                .unwrap_or_else(|| meta_mut.state_binding.as_ref().expect("checked").clone())
        };
        let reused_gens = next_binding.generations.try_copy_from_in_place(self.source.spans());
        if !reused_gens {
            let next_gens = if self.computed.get(name).expect("checked")
                .state_binding.as_ref().expect("checked").generations.as_slice() == self.source.spans()
            {
                self.computed.get(name).expect("checked")
                    .state_binding.as_ref().expect("checked").generations.clone()
            } else {
                let Ok(mut gen_res) = budget.try_reserve(0, "step binding generations") else {
                    self.computed.get_mut(name).expect("checked").spare_binding = Some(next_binding);
                    return Ok(InPlaceOutcome::FallbackToTransaction);
                };
                let Ok(gens) = super::GenerationList::try_from_slice_in(
                    self.source.spans(),
                    &mut gen_res,
                    "step binding generations",
                ) else {
                    self.computed.get_mut(name).expect("checked").spare_binding = Some(next_binding);
                    return Ok(InPlaceOutcome::FallbackToTransaction);
                };
                drop(gen_res);
                gens
            };
            next_binding.generations = next_gens;
        }
        next_binding.covered = covered_start..end.as_usize();
        next_binding.phase = super::CheckpointPhase::Forming;
        // Reuse `spare_state` in place (zero allocation) when available and unique,
        // otherwise fork `ep` so the column itself still steps in place without copying.
        let mut step_arc = {
            let mut reused = None;
            if let Some(mut spare_arc) = self
                .computed
                .get_mut(name)
                .expect("checked")
                .spare_state
                .take()
            {
                let ok = std::sync::Arc::strong_count(&spare_arc) == 1
                    && std::sync::Arc::get_mut(&mut spare_arc).is_some_and(|dst| {
                        let ep_ref = self
                            .computed
                            .get(name)
                            .expect("checked")
                            .state
                            .as_ref()
                            .expect("checked");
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
                    let Ok(mut fork_res) = budget.try_reserve(0, "step state fork") else {
                        return Ok(InPlaceOutcome::FallbackToTransaction);
                    };
                    let ep_ref = self
                        .computed
                        .get(name)
                        .expect("checked")
                        .state
                        .as_ref()
                        .expect("checked");
                    let Ok(forked) = ep_ref.fork(&mut fork_res) else {
                        return Ok(InPlaceOutcome::FallbackToTransaction);
                    };
                    drop(fork_res);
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
        .map_err(ServiceError::map_missing_input)?;
        let Some(scalar) = stepped else {
            let meta_mut = self.computed.get_mut(name).expect("checked");
            if meta_mut.spare_state.is_none() {
                meta_mut.spare_state = Some(step_arc);
            }
            if meta_mut.spare_binding.is_none() {
                meta_mut.spare_binding = Some(next_binding);
            }
            return Ok(InPlaceOutcome::FallbackToTransaction);
        };
        let last_phys = PhysicalRow(height - 1);
        let written = self
            .frame
            .try_set_scalar_in_place(pos, last_phys.as_usize(), scalar);
        if !written {
            let meta_mut = self.computed.get_mut(name).expect("checked");
            if meta_mut.spare_state.is_none() {
                meta_mut.spare_state = Some(step_arc);
            }
            if meta_mut.spare_binding.is_none() {
                meta_mut.spare_binding = Some(next_binding);
            }
            return Ok(InPlaceOutcome::FallbackToTransaction);
        }
        let meta_mut = self.computed.get_mut(name).expect("checked");
        let prev_state = meta_mut.state.replace(step_arc);
        let prev_binding = meta_mut.state_binding.replace(next_binding);
        let prev_anchors =
            next_anchors.map(|staged| std::mem::replace(&mut meta_mut.anchors, staged));
        if !matches!(scalar, volas_core::Scalar::NA(_)) && meta_mut.first_present.is_none() {
            meta_mut.set_first_present(Some(resume_abs.as_usize()));
        }
        let evicted_state = meta_mut.state_before_last.take();
        let evicted_binding = meta_mut.state_before_last_binding.take();
        if meta_mut.spare_state.is_none() {
            meta_mut.spare_state = evicted_state;
        }
        if meta_mut.spare_binding.is_none() {
            meta_mut.spare_binding = evicted_binding;
        }
        meta_mut.state_before_last = prev_state;
        meta_mut.state_before_last_binding = prev_binding;
        meta_mut.valid_rows = height;
        Ok(InPlaceOutcome::Stepped {
            outcome: RefreshOutcome { changed: true },
            prev_anchors,
        })
    }

    pub fn refresh_cached(
        &mut self,
        only: Option<&str>,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<RefreshOutcome, ServiceError> {
        self.refresh_cached_funded(only, budget)
    }

    pub(super) fn refresh_cached_funded(
        &mut self,
        only: Option<&str>,
        budget: &MemoryBudget,
    ) -> std::result::Result<RefreshOutcome, ServiceError> {
        if let Some(name) = only {
            if let InPlaceOutcome::Stepped { outcome, .. } =
                self.try_step_single_row_in_place(name, budget)?
            {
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

        let mut tx = FrameTransaction::begin(self, budget)?;
        for name in &stale {
            let change = tx.candidate().prepare_refresh(name, budget)?;
            if let Some(change) = change {
                tx.stage_cache(name, change, budget)?;
            }
        }
        let outcome = tx.publish_in(budget)?;
        Ok(outcome)
    }
}
