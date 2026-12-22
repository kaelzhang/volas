//! Transactional cache publication (`FrameTransaction`) and atomic public refresh.

use std::sync::Arc;

use volas_core::budget::{LeaseBag, MemoryBudget};
use volas_core::{PhysicalRow, Result};

use super::coords::AbsRow;
use super::publish::CacheChange;
use super::state_buffer::CarriedState;
use super::{
    Anchors, CheckpointBinding, ColumnLeases, LedgerLeases, LiveFrame, ServiceError,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefreshOutcome {
    pub changed: bool,
}

pub(super) enum InPlaceOutcome {
    Stepped {
        outcome: RefreshOutcome,
        prev_anchors: Option<Anchors>,
        reused_state: bool,
        reused_binding: bool,
        owner_changed: bool,
        collapsed_validity: Option<volas_core::Validity>,
    },
    FallbackToTransaction,
}

/// Pre-step rollback snapshot for a single cached computed column.
///
/// Crucially does NOT clone `spare_state` or `spare_binding`, keeping
/// `Arc::strong_count(&spare_state) == 1` so in-place stepping reuses the
/// spare buffer with zero allocation (`AR-10`).
struct ColumnStepBackup {
    pos: usize,
    row: PhysicalRow,
    prev_cell: Option<volas_core::Scalar>,
    valid_rows: usize,
    first_present: Option<std::num::NonZeroUsize>,
    state: Option<Arc<CarriedState>>,
    state_binding: Option<CheckpointBinding>,
    state_before_last: Option<Arc<CarriedState>>,
    state_before_last_binding: Option<CheckpointBinding>,
    had_spare_state: bool,
    had_spare_binding: bool,
    stepped: bool,
    reused_state: bool,
    reused_binding: bool,
    prev_anchors: Option<Anchors>,
    collapsed_validity: Option<volas_core::Validity>,
}

impl ColumnStepBackup {
    fn capture(live: &LiveFrame, pos: usize) -> Option<Self> {
        let name = live.frame.names().get(pos)?;
        let m = live.computed.get(name.as_str())?;
        let height = live.height();
        let row = PhysicalRow(height.saturating_sub(1));
        let prev_cell = (height > 0).then(|| {
            let col = &live.frame.columns()[pos];
            if col.is_valid(row.as_usize()) {
                col.numeric_scalar_at(row.as_usize())
                    .unwrap_or_else(|_| volas_core::Scalar::NA(col.dtype()))
            } else {
                volas_core::Scalar::NA(col.dtype())
            }
        });
        Some(Self {
            pos,
            row,
            prev_cell,
            valid_rows: m.valid_rows,
            first_present: m.first_present,
            state: m.state.clone(),
            state_binding: m.state_binding.clone(),
            state_before_last: m.state_before_last.clone(),
            state_before_last_binding: m.state_before_last_binding.clone(),
            had_spare_state: m.spare_state.is_some(),
            had_spare_binding: m.spare_binding.is_some(),
            stepped: false,
            reused_state: false,
            reused_binding: false,
            prev_anchors: None,
            collapsed_validity: None,
        })
    }

    fn restore(&mut self, live: &mut LiveFrame) {
        if !self.stepped {
            return;
        }
        if let Some(prev_valid) = self.collapsed_validity.take() {
            live.frame
                .restore_column_validity_as_na(self.pos, self.row.as_usize(), prev_valid);
        }
        if let Some(cell) = self.prev_cell {
            // May legitimately return `false` if a failing `with_series` callback
            // retained a clone of the presented `Series` (`strong_count > 1`); in
            // that case we must not mutate the shared buffer, and `valid_rows` plus
            // the restored validity already roll back `live.frame`.
            let _ = live
                .frame
                .try_set_scalar_in_place(self.pos, self.row.as_usize(), cell);
        }
        let Some(name) = live.frame.names().get(self.pos) else {
            return;
        };
        let Some(m) = live.computed.get_mut(name.as_str()) else {
            return;
        };
        m.valid_rows = self.valid_rows;
        m.first_present = self.first_present;
        let replaced_state = std::mem::replace(&mut m.state, self.state.take());
        let replaced_binding = std::mem::replace(&mut m.state_binding, self.state_binding.take());
        m.state_before_last = self.state_before_last.take();
        m.state_before_last_binding = self.state_before_last_binding.take();
        if self.reused_state {
            if let Some(old_step) = replaced_state {
                let same = m
                    .state
                    .as_ref()
                    .is_some_and(|restored| Arc::ptr_eq(restored, &old_step));
                if !same {
                    m.spare_state = Some(old_step);
                }
            }
        } else if !self.had_spare_state {
            m.spare_state = None;
        }
        if self.reused_binding {
            if let Some(old_binding) = replaced_binding {
                let same = m
                    .state_binding
                    .as_ref()
                    .is_some_and(|restored| restored == &old_binding);
                if !same {
                    m.spare_binding = Some(old_binding);
                }
            }
        } else if !self.had_spare_binding {
            m.spare_binding = None;
        }
        if let Some(anchors) = self.prev_anchors.take() {
            m.anchors = anchors;
        }
    }
}

#[allow(clippy::large_enum_variant)]
enum StepBackups {
    Empty,
    One(ColumnStepBackup),
    Many(Vec<ColumnStepBackup>),
}

/// RAII rollback guard for single-row in-place stepping (supporting 1 column
/// with zero heap allocation or N columns atomically).
pub(super) struct InPlaceStepGuard<'a> {
    pub(super) live: &'a mut LiveFrame,
    backups: StepBackups,
    armed: bool,
}

impl<'a> InPlaceStepGuard<'a> {
    pub(super) fn new(live: &'a mut LiveFrame) -> Self {
        Self {
            live,
            backups: StepBackups::Empty,
            armed: true,
        }
    }

    pub(super) fn capture_column(&mut self, pos: usize) -> Option<usize> {
        let backup = ColumnStepBackup::capture(self.live, pos)?;
        let idx = match &mut self.backups {
            StepBackups::Empty => {
                self.backups = StepBackups::One(backup);
                0
            }
            StepBackups::One(_) => {
                let StepBackups::One(first) =
                    std::mem::replace(&mut self.backups, StepBackups::Empty)
                else {
                    unreachable!();
                };
                self.backups = StepBackups::Many(vec![first, backup]);
                1
            }
            StepBackups::Many(list) => {
                let idx = list.len();
                list.push(backup);
                idx
            }
        };
        Some(idx)
    }

    pub(super) fn record_stepped(
        &mut self,
        idx: usize,
        prev_anchors: Option<Anchors>,
        reused_state: bool,
        reused_binding: bool,
        collapsed_validity: Option<volas_core::Validity>,
    ) {
        let entry = match &mut self.backups {
            StepBackups::One(b) if idx == 0 => Some(b),
            StepBackups::Many(list) => list.get_mut(idx),
            _ => None,
        };
        if let Some(b) = entry {
            b.stepped = true;
            b.prev_anchors = prev_anchors;
            b.reused_state = reused_state;
            b.reused_binding = reused_binding;
            b.collapsed_validity = collapsed_validity;
        }
    }

    pub(super) fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for InPlaceStepGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        match &mut self.backups {
            StepBackups::Empty => {}
            StepBackups::One(b) => b.restore(self.live),
            StepBackups::Many(list) => {
                for b in list.iter_mut().rev() {
                    b.restore(self.live);
                }
            }
        }
    }
}

/// Staged lease update for infallible commit at the end of an in-place step.
pub(super) struct StagedStepLeases {
    next_serving: Option<LedgerLeases>,
    next_columns: Option<ColumnLeases>,
    _pre_leases: Option<LeaseBag>,
}

enum StaleTargets {
    None,
    One(usize),
    Many(Vec<usize>),
}

impl StaleTargets {
    fn is_empty(&self) -> bool {
        matches!(self, Self::None)
    }

    fn as_slice(&self) -> &[usize] {
        match self {
            Self::None => &[],
            Self::One(pos) => std::slice::from_ref(pos),
            Self::Many(list) => list.as_slice(),
        }
    }

    fn push(&mut self, pos: usize) {
        match self {
            Self::None => *self = Self::One(pos),
            Self::One(first) => {
                let first = *first;
                *self = Self::Many(vec![first, pos]);
            }
            Self::Many(list) => list.push(pos),
        }
    }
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
        let (next_serving, next_col_leases) = super::with_owner_scratch(|surviving_owners| {
            self.candidate.collect_owners(surviving_owners)?;
            if self.candidate.forming.is_none() {
                if let Some(forming) = &self.target.forming {
                    forming.collect_owners(surviving_owners)?;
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
                surviving_owners,
            )?;
            let next_col_leases = self
                .candidate
                .column_leases
                .retain_surviving(Some(ledger_id), surviving_owners)?;
            Ok::<_, volas_core::VolasError>((next_serving, next_col_leases))
        })?;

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
    #[inline]
    pub(super) fn needs_step_admission(&self, budget: &MemoryBudget) -> bool {
        budget.report().explicit_cap
    }

    pub(super) fn stage_in_place_step_leases(
        &self,
        budget: &MemoryBudget,
        pre_leases: Option<LeaseBag>,
        owner_changed: bool,
    ) -> Result<StagedStepLeases> {
        let ledger_id = budget.ledger_id();
        if !owner_changed {
            let next_serving = match pre_leases {
                Some(leases) if !self.serving_leases.is_empty() || !leases.is_empty() => {
                    Some(self.serving_leases.prepared_set(ledger_id, leases)?)
                }
                _ => None,
            };
            return Ok(StagedStepLeases {
                next_serving,
                next_columns: None,
                _pre_leases: None,
            });
        }
        super::with_owner_scratch(|surviving_owners| {
            self.collect_owners(surviving_owners)?;
            let post_leases = LeaseBag::admit_owners(
                surviving_owners.iter().copied(),
                budget,
                "live frame step result",
            )?;
            if post_leases.is_empty()
                && self.serving_leases.is_empty()
                && self.column_leases.is_empty()
            {
                return Ok(StagedStepLeases {
                    next_serving: None,
                    next_columns: None,
                    _pre_leases: pre_leases,
                });
            }
            let next_serving = self.serving_leases.prepared_replace_surviving(
                ledger_id,
                post_leases,
                surviving_owners,
            )?;
            let next_columns = self
                .column_leases
                .retain_surviving(Some(ledger_id), surviving_owners)?;
            Ok(StagedStepLeases {
                next_serving: Some(next_serving),
                next_columns: Some(next_columns),
                _pre_leases: pre_leases,
            })
        })
    }

    pub(super) fn commit_staged_step_leases(&mut self, staged: StagedStepLeases) {
        let StagedStepLeases {
            next_serving,
            next_columns,
            _pre_leases,
        } = staged;
        if let Some(next_serving) = next_serving {
            self.serving_leases = next_serving;
        }
        if let Some(next_columns) = next_columns {
            self.column_leases = next_columns;
        }
        drop(_pre_leases);
    }

    pub(super) fn try_step_single_row_in_place_at(
        &mut self,
        pos: usize,
        budget: &MemoryBudget,
    ) -> std::result::Result<InPlaceOutcome, ServiceError> {
        let height = self.height();
        let Some(name_str) = self.frame.names().get(pos).map(String::as_str) else {
            return Ok(InPlaceOutcome::FallbackToTransaction);
        };
        let Some(meta) = self.computed.get(name_str) else {
            return Ok(InPlaceOutcome::FallbackToTransaction);
        };
        if meta.valid_rows >= height {
            return Ok(InPlaceOutcome::Stepped {
                outcome: RefreshOutcome { changed: false },
                prev_anchors: None,
                reused_state: false,
                reused_binding: false,
                owner_changed: false,
                collapsed_validity: None,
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

        // Stateless finite-window single-row in-place fast path (e.g. `median:20`, `rank:20`,
        // `quantile`, `midpoint`, `close + 1`). Never touches recursive or position-emitting ASTs.
        if meta.state.is_none() {
            if crate::exec_resume::states::can_carry(&meta.directive, meta.options)
                || !crate::lookback::evaluates_on_a_window(&meta.directive)
            {
                return Ok(InPlaceOutcome::FallbackToTransaction);
            }
            let current_key = self
                .source_view()
                .key_for(&meta.directive)
                .map_err(ServiceError::execution)?;
            if current_key != meta.binding_key {
                return Ok(InPlaceOutcome::FallbackToTransaction);
            }
            let Some(rel_win_start) = crate::frame_runtime::window_start_for_lookback(
                &self.frame,
                self.origin,
                meta.since,
                &meta.directive,
                meta.reach.lookback,
                meta.options,
                meta.valid_rows,
            ) else {
                return Ok(InPlaceOutcome::FallbackToTransaction);
            };
            let scalar = {
                let sliced = self.frame.slice_rows_funded(
                    rel_win_start,
                    height,
                    volas_core::SliceMode::ReadOnly,
                    budget,
                )?;
                let win_frame = crate::operands::Frame::new(&sliced)
                    .with_origin(self.origin + rel_win_start)
                    .with_source(Some(self.source_view()))
                    .with_options(meta.options);
                win_frame
                    .check_computed_positions()
                    .map_err(ServiceError::execution)?;
                let evaluated =
                    match crate::exec::execute_frame_in(win_frame, &meta.directive, budget) {
                        Ok(col) => col,
                        Err(ServiceError::Core(err))
                            if self.window.is_some()
                                && crate::frame_runtime::error_allows_retained_restart(&err) =>
                        {
                            return Ok(InPlaceOutcome::FallbackToTransaction);
                        }
                        Err(err) => return Err(err.map_missing_input()),
                    };
                let Some(last_idx) = evaluated.len().checked_sub(1) else {
                    return Ok(InPlaceOutcome::FallbackToTransaction);
                };
                if evaluated.is_valid(last_idx) {
                    match evaluated.numeric_scalar_at(last_idx) {
                        Ok(s) => s,
                        Err(_) => return Ok(InPlaceOutcome::FallbackToTransaction),
                    }
                } else {
                    volas_core::Scalar::NA(evaluated.dtype())
                }
            };
            let last_phys = PhysicalRow(height - 1);
            let had_missing_before = self.frame.columns()[pos].has_missing();
            let Some(collapsed_validity) = self
                .frame
                .try_set_scalar_in_place_reversible(pos, last_phys.as_usize(), scalar)
            else {
                return Ok(InPlaceOutcome::FallbackToTransaction);
            };
            let validity_changed = had_missing_before != self.frame.columns()[pos].has_missing();
            let name = self.frame.names()[pos].as_str();
            let meta_mut = self.computed.get_mut(name).expect("checked");
            if !matches!(scalar, volas_core::Scalar::NA(_)) && meta_mut.first_present.is_none() {
                meta_mut.set_first_present(Some(resume_abs.as_usize()));
            }
            meta_mut.valid_rows = height;
            return Ok(InPlaceOutcome::Stepped {
                outcome: RefreshOutcome { changed: true },
                prev_anchors: None,
                reused_state: false,
                reused_binding: false,
                owner_changed: validity_changed,
                collapsed_validity,
            });
        }

        let (Some(ep), Some(ep_b)) = (meta.state.as_ref(), meta.state_binding.as_ref()) else {
            return Ok(InPlaceOutcome::FallbackToTransaction);
        };
        if ep.has_mavp_covered()
            || ep_b.covered.end != resume_abs.as_usize()
            || ep.next_row() != resume_abs.as_usize()
            || !self.source.proves_binding(ep_b)
        {
            return Ok(InPlaceOutcome::FallbackToTransaction);
        }
        let schedule = meta.anchor_schedule;
        let record_anchor =
            meta.reach.history.recursive() && schedule.contains(meta.since, resume_abs.as_usize());
        let next_anchors = if record_anchor {
            let mut cb = ep_b.clone();
            cb.phase = super::CheckpointPhase::Closed;
            let Ok(cp) = super::Checkpoint::with_state(cb, Arc::clone(ep)) else {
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
        let (mut next_binding, reused_binding, binding_owner_changed) = {
            let name = self.frame.names()[pos].as_str();
            let spans = self.source.spans();
            let meta_mut = self.computed.get_mut(name).expect("checked");
            if let Some(mut spare_b) = meta_mut.spare_binding.take() {
                if spare_b.generations.try_copy_from_in_place(spans) {
                    (spare_b, true, false)
                } else {
                    meta_mut.spare_binding = Some(spare_b);
                    let state_b = meta_mut.state_binding.as_ref().expect("checked");
                    let (next_gens, alloc_new) = if state_b.generations.as_slice() == spans {
                        (state_b.generations.clone(), false)
                    } else {
                        let Ok(mut gen_res) = budget.try_reserve(0, "step binding generations")
                        else {
                            return Ok(InPlaceOutcome::FallbackToTransaction);
                        };
                        let Ok(gens) = super::GenerationList::try_from_slice_in(
                            spans,
                            &mut gen_res,
                            "step binding generations",
                        ) else {
                            return Ok(InPlaceOutcome::FallbackToTransaction);
                        };
                        drop(gen_res);
                        let is_heap = matches!(gens, super::GenerationList::Heap(_));
                        (gens, is_heap)
                    };
                    let mut b = state_b.clone();
                    b.generations = next_gens;
                    (b, false, alloc_new)
                }
            } else {
                let state_b = meta_mut.state_binding.as_ref().expect("checked");
                if state_b.generations.as_slice() == spans {
                    (state_b.clone(), false, false)
                } else {
                    let mut b = state_b.clone();
                    if matches!(spans, [] | [_]) {
                        let ok = b.generations.try_copy_from_in_place(spans);
                        debug_assert!(ok);
                        (b, false, false)
                    } else {
                        let Ok(mut gen_res) = budget.try_reserve(0, "step binding generations")
                        else {
                            return Ok(InPlaceOutcome::FallbackToTransaction);
                        };
                        let Ok(gens) = super::GenerationList::try_from_slice_in(
                            spans,
                            &mut gen_res,
                            "step binding generations",
                        ) else {
                            return Ok(InPlaceOutcome::FallbackToTransaction);
                        };
                        drop(gen_res);
                        let is_heap = matches!(gens, super::GenerationList::Heap(_));
                        b.generations = gens;
                        (b, false, is_heap)
                    }
                }
            }
        };
        next_binding.covered = covered_start..end.as_usize();
        next_binding.phase = super::CheckpointPhase::Forming;

        // Reuse `spare_state` in place (zero allocation) when available and unique,
        // otherwise fork `ep` so the column itself still steps in place without copying.
        let (mut step_arc, reused_state) = {
            let name = self.frame.names()[pos].as_str();
            let meta_mut = self.computed.get_mut(name).expect("checked");
            let mut reused = None;
            if let Some(mut spare_arc) = meta_mut.spare_state.take() {
                let ok = Arc::strong_count(&spare_arc) == 1
                    && Arc::get_mut(&mut spare_arc).is_some_and(|dst| {
                        let ep_ref = meta_mut.state.as_ref().expect("checked");
                        dst.copy_from(ep_ref)
                    });
                if ok {
                    reused = Some(spare_arc);
                } else {
                    meta_mut.spare_state = Some(spare_arc);
                }
            }
            match reused {
                Some(arc) => (arc, true),
                None => {
                    let Ok(mut fork_res) = budget.try_reserve(0, "step state fork") else {
                        if reused_binding && meta_mut.spare_binding.is_none() {
                            meta_mut.spare_binding = Some(next_binding);
                        }
                        return Ok(InPlaceOutcome::FallbackToTransaction);
                    };
                    let ep_ref = meta_mut.state.as_ref().expect("checked");
                    let Ok(forked) = ep_ref.fork(&mut fork_res) else {
                        if reused_binding && meta_mut.spare_binding.is_none() {
                            meta_mut.spare_binding = Some(next_binding);
                        }
                        return Ok(InPlaceOutcome::FallbackToTransaction);
                    };
                    drop(fork_res);
                    (Arc::new(forked), false)
                }
            }
        };

        let stepped_res = {
            let name = self.frame.names()[pos].as_str();
            let meta_ref = self.computed.get(name).expect("checked");
            let frame = crate::operands::Frame::live(self).with_options(meta_ref.options);
            crate::frame_runtime::step_scalar_in_place(
                frame,
                &meta_ref.directive,
                meta_ref.cached_codec.as_ref(),
                Arc::get_mut(&mut step_arc).expect("unique"),
                resume_abs,
                budget,
            )
            .map_err(ServiceError::map_missing_input)
        };
        let scalar = match stepped_res {
            Ok(Some(scalar)) => scalar,
            Ok(None) => {
                let name = self.frame.names()[pos].as_str();
                let meta_mut = self.computed.get_mut(name).expect("checked");
                if reused_state && meta_mut.spare_state.is_none() {
                    meta_mut.spare_state = Some(step_arc);
                }
                if reused_binding && meta_mut.spare_binding.is_none() {
                    meta_mut.spare_binding = Some(next_binding);
                }
                return Ok(InPlaceOutcome::FallbackToTransaction);
            }
            Err(err) => {
                let name = self.frame.names()[pos].as_str();
                let meta_mut = self.computed.get_mut(name).expect("checked");
                if reused_state && meta_mut.spare_state.is_none() {
                    meta_mut.spare_state = Some(step_arc);
                }
                if reused_binding && meta_mut.spare_binding.is_none() {
                    meta_mut.spare_binding = Some(next_binding);
                }
                return Err(err);
            }
        };

        let last_phys = PhysicalRow(height - 1);
        let had_missing_before = self.frame.columns()[pos].has_missing();
        let Some(collapsed_validity) = self
            .frame
            .try_set_scalar_in_place_reversible(pos, last_phys.as_usize(), scalar)
        else {
            let name = self.frame.names()[pos].as_str();
            let meta_mut = self.computed.get_mut(name).expect("checked");
            if reused_state && meta_mut.spare_state.is_none() {
                meta_mut.spare_state = Some(step_arc);
            }
            if reused_binding && meta_mut.spare_binding.is_none() {
                meta_mut.spare_binding = Some(next_binding);
            }
            return Ok(InPlaceOutcome::FallbackToTransaction);
        };
        let validity_changed = had_missing_before != self.frame.columns()[pos].has_missing();

        let name = self.frame.names()[pos].as_str();
        let meta_mut = self.computed.get_mut(name).expect("checked");
        let prev_state = meta_mut.state.replace(step_arc);
        let prev_binding = meta_mut.state_binding.replace(next_binding);
        let has_next_anchors = next_anchors.is_some();
        let prev_anchors =
            next_anchors.map(|staged| std::mem::replace(&mut meta_mut.anchors, staged));
        if !matches!(scalar, volas_core::Scalar::NA(_)) && meta_mut.first_present.is_none() {
            meta_mut.set_first_present(Some(resume_abs.as_usize()));
        }
        let evicted_state = meta_mut.state_before_last.take();
        let evicted_binding = meta_mut.state_before_last_binding.take();
        let mut dropped_owner = false;
        if meta_mut.spare_state.is_none() {
            meta_mut.spare_state = evicted_state;
        } else if evicted_state.is_some() {
            dropped_owner = true;
        }
        if meta_mut.spare_binding.is_none() {
            meta_mut.spare_binding = evicted_binding;
        } else if evicted_binding
            .as_ref()
            .is_some_and(|b| matches!(b.generations, super::GenerationList::Heap(_)))
        {
            dropped_owner = true;
        }
        meta_mut.state_before_last = prev_state;
        meta_mut.state_before_last_binding = prev_binding;
        meta_mut.valid_rows = height;
        let owner_changed = !reused_state
            || binding_owner_changed
            || has_next_anchors
            || dropped_owner
            || validity_changed;
        Ok(InPlaceOutcome::Stepped {
            outcome: RefreshOutcome { changed: true },
            prev_anchors,
            reused_state,
            reused_binding,
            owner_changed,
            collapsed_validity,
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
        let height = self.height();
        let mut stale = StaleTargets::None;
        if let Some(target) = only {
            if let Some(pos) = self.frame.column_pos(target) {
                if self
                    .computed
                    .get(target)
                    .is_some_and(|meta| meta.valid_rows < height)
                {
                    stale.push(pos);
                }
            }
        } else {
            for (pos, name) in self.frame.names().iter().enumerate() {
                if self
                    .computed
                    .get(name.as_str())
                    .is_some_and(|meta| meta.valid_rows < height)
                {
                    stale.push(pos);
                }
            }
        }
        if stale.is_empty() {
            return Ok(RefreshOutcome { changed: false });
        }

        // Try atomic single-row in-place stepping for all stale columns (both `Some` and `None`).
        {
            let pre_leases = if self.needs_step_admission(budget) {
                Some(self.admit_on(budget, "live frame step")?)
            } else {
                None
            };
            let mut guard = InPlaceStepGuard::new(self);
            let mut all_stepped = true;
            let mut any_changed = false;
            let mut any_owner_changed = false;
            for &pos in stale.as_slice() {
                let Some(backup_idx) = guard.capture_column(pos) else {
                    all_stepped = false;
                    break;
                };
                match guard.live.try_step_single_row_in_place_at(pos, budget)? {
                    InPlaceOutcome::Stepped {
                        outcome,
                        prev_anchors,
                        reused_state,
                        reused_binding,
                        owner_changed,
                        collapsed_validity,
                    } => {
                        guard.record_stepped(
                            backup_idx,
                            prev_anchors,
                            reused_state,
                            reused_binding,
                            collapsed_validity,
                        );
                        any_changed |= outcome.changed;
                        any_owner_changed |= owner_changed;
                    }
                    InPlaceOutcome::FallbackToTransaction => {
                        all_stepped = false;
                        break;
                    }
                }
            }
            if all_stepped {
                let staged = guard.live.stage_in_place_step_leases(
                    budget,
                    pre_leases,
                    any_owner_changed,
                )?;
                guard.live.commit_staged_step_leases(staged);
                guard.disarm();
                return Ok(RefreshOutcome {
                    changed: any_changed,
                });
            }
            // Drop armed guard and `pre_leases` before falling back to a full transaction.
            drop(guard);
            drop(pre_leases);
        }

        let mut tx = FrameTransaction::begin(self, budget)?;
        for &pos in stale.as_slice() {
            let name = tx.candidate().frame.names()[pos].clone();
            let change = tx.candidate().prepare_refresh(&name, budget)?;
            if let Some(change) = change {
                tx.stage_cache(&name, change, budget)?;
            }
        }
        let outcome = tx.publish_in(budget)?;
        Ok(outcome)
    }
}
