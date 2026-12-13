//! Bounded-window compaction, warm-up observation, and carried-state checkpointing
//! on [`LiveFrame`].

use volas_core::{MemoryBudget, Result, VolasError};

use super::{CheckpointRef, CompactionCheckpoint, ComputedMeta, LiveFrame};

impl LiveFrame {
    #[allow(clippy::type_complexity)]
    pub(super) fn stage_carried_checkpoints(
        &self,
        budget: &mut MemoryBudget,
    ) -> Result<Vec<(String, std::result::Result<CheckpointRef, Option<VolasError>>, bool)>> {
        let origin = self.origin;
        let held = origin.saturating_sub(self.lead_rows());
        let mut staged = Vec::new();
        for (name, meta) in &self.computed {
            let carries = meta.reach.history.recursive()
                || crate::exec_resume::uses_obs_window_cache(&meta.directive);
            if !(carries
                && meta.since < held
                && self.computed_checkpoint(name.as_ref()).is_none())
            {
                continue;
            }
            let cp = crate::exec_resume::history::checkpoint_cached(self, name.as_ref(), budget)?;
            let is_raw = cp.as_ref().is_some_and(super::Checkpoint::has_raw_rows);
            let record = match cp {
                Some(point) => {
                    self.validate_checkpoint(meta, &point)?;
                    let _ = point.lead_rows_required(&meta.directive)?;
                    Ok(CheckpointRef::admit_owned(point, 0, budget)?)
                }
                None => Err(None),
            };
            staged.push((name.as_ref().to_owned(), record, is_raw));
        }
        Ok(staged)
    }

    #[allow(clippy::type_complexity)]
    pub(super) fn commit_carried_checkpoints(
        &mut self,
        staged: Vec<(String, std::result::Result<CheckpointRef, Option<VolasError>>, bool)>,
    ) -> Result<()> {
        for (name, checkpoint, is_raw) in staged {
            if let Some(meta) = self.computed.get_mut(name.as_str()) {
                let was_raw = meta.record_checkpoint(checkpoint)?;
                self.adjust_raw_checkpoints(was_raw, is_raw);
            }
        }
        Ok(())
    }

    /// Compact the head of this frame down to the last `keep` rows, moving every
    /// recursive column's checkpoint to the new head atomically before dropping rows.
    ///
    /// On any error (including memory admission failure), `self` is completely unchanged.
    #[doc(hidden)]
    pub fn compact_to(&mut self, keep: usize, budget: &mut MemoryBudget) -> Result<()> {
        let height = self.frame.height();
        if keep >= height {
            return Ok(());
        }
        let start = height - keep;
        let kept = keep;
        let origin = self.origin;
        let head = origin + start;
        let col_index_bytes = self.frame.slice_footprint(start, height, kept, true);
        budget.check_transient(kept, col_index_bytes, "frame slice bytes")?;

        // Fast zero-allocation path when every column compacts in place, the index
        // needs no buffer copy, and no computed/checkpoint metadata exists.
        if col_index_bytes == 0
            && self.computed.is_empty()
            && self.lead.is_none()
            && self.frame.can_compact_in_place(start, height, kept)
        {
            let before = self.retained_bytes();
            let mut scope = budget.scope();
            let source = self.source_for_selection(&self.computed, head, kept, 0, &mut scope)?;
            self.frame.compact_in_place_fast(start, height)?;
            self.origin = head;
            self.source = source.with_live_tail();
            scope.commit_resident_change(self.height(), before, self.retained_bytes(), "live frame")?;
            return Ok(());
        }

        let last_row = origin + height - 1;
        let held = origin.saturating_sub(self.lead_rows());
        let earliest = held.max(head.saturating_sub(super::ANCHOR_SPACING));
        let before = self.retained_bytes();
        let mut scope = budget.scope();
        let mut updates: Vec<(String, CompactionCheckpoint)> = Vec::new();
        let mut staged_anchors: Vec<(String, Vec<super::Checkpoint>)> = Vec::new();
        for (name_arc, meta) in &self.computed {
                let carries = meta.reach.history.recursive()
                    || crate::exec_resume::uses_obs_window_cache(&meta.directive);
                if !carries || meta.since >= head {
                    continue;
                }
                let name = name_arc.as_ref();
                // Compaction invariant: never choose a checkpoint target past `last_row`.
                // When `keep < meta.reach.resume`, seal at `head - 1` (consistent with
                // `slice_rows`) so writes at row 0 of the new tail still replay cleanly.
                let at = compaction_checkpoint_target(head, last_row, meta.reach.resume);
                if let Some(point) = self.computed_pending_checkpoint(name, at) {
                    let raw_start = crate::replay::checkpoint_raw_start(&meta.directive, point)?;
                    if raw_start.is_none_or(|s| s >= head) {
                        volas_core::reserve_row_storage(1, "compaction checkpoints", |n| {
                            updates.try_reserve(n)
                        })?;
                        updates.push((name.to_owned(), CompactionCheckpoint::PromotePending { at }));
                        continue;
                    }
                }
                if let Some(why) = self.computed_history_lost(name) {
                    volas_core::reserve_row_storage(1, "compaction checkpoints", |n| {
                        updates.try_reserve(n)
                    })?;
                    updates.push((
                        name.to_owned(),
                        CompactionCheckpoint::Set(Err(Some(why.clone()))),
                    ));
                    continue;
                }
                if let Some(cp) = self.computed_checkpoint(name) {
                    if cp.at >= at {
                        let raw_start = crate::replay::checkpoint_raw_start(&meta.directive, cp)?;
                        if raw_start.is_none_or(|s| s >= head) {
                            continue;
                        }
                    }
                }
                if meta.reach.history.recursive()
                    && self
                        .reusable_retention_checkpoint(
                            meta,
                            None,
                            head.checked_sub(1).and_then(|pos| meta.anchors.nearest(pos)),
                            held,
                            earliest,
                        )
                        .is_some()
                {
                    continue;
                }
                let covered = crate::exec_resume::uses_covered_prefix(&meta.directive);
                let checkpoint_at = if at < head && !covered {
                    at
                } else {
                    self.computed_checkpoint(name)
                        .map_or(at, |cp| cp.at.max(at))
                };
                let staged = match crate::replay::stage_checkpoint_for_retention_in(
                    self,
                    name,
                    checkpoint_at,
                    head,
                    &mut scope,
                ) {
                    Ok(None) if checkpoint_at != at => {
                        crate::replay::stage_checkpoint_for_retention_in(self, name, at, head, &mut scope)
                    }
                    result => result,
                };
                let (checkpoint, anchors) = match staged {
                    Err(error @ (VolasError::Overflow(_) | VolasError::PrecisionLoss(_))) => {
                        (Err(Some(error)), Vec::new())
                    }
                    Err(error) => return Err(error),
                    Ok(Some((cp, anchors))) => (Ok(cp), anchors),
                    Ok(None) => match self.computed_history_lost(name) {
                        Some(why) => (Err(Some(why.clone())), Vec::new()),
                        None => {
                            let probe = scope.transient(|probe_scope| {
                                crate::exec::execute_in(
                                    &self.frame,
                                    &meta.directive,
                                    meta.options,
                                    probe_scope,
                                )
                            });
                            match probe {
                                Ok(_) => (Err(None), Vec::new()),
                                Err(
                                    error @ (VolasError::Overflow(_) | VolasError::PrecisionLoss(_)),
                                ) => (Err(Some(error)), Vec::new()),
                                Err(error) => return Err(error),
                            }
                        }
                    },
                };
                let kept_anchors: Vec<super::Checkpoint> = anchors
                    .into_iter()
                    .filter(|point| point.at >= head && point.at < head + kept)
                    .collect();
                let mut staged_bytes = checkpoint
                    .as_ref()
                    .ok()
                    .map_or(0, crate::exec_resume::history::checkpoint_bytes);
                if !kept_anchors.is_empty() {
                    staged_bytes = staged_bytes.saturating_add(
                        kept_anchors
                            .iter()
                            .map(crate::exec_resume::history::checkpoint_bytes)
                            .sum::<u128>(),
                    );
                    volas_core::reserve_row_storage(1, "compaction anchors", |n| {
                        staged_anchors.try_reserve(n)
                    })?;
                    staged_anchors.push((name.to_owned(), kept_anchors));
                }
                if staged_bytes > 0 {
                    scope.charge_persistent(1, staged_bytes, "compaction staged checkpoints")?;
                }
                volas_core::reserve_row_storage(1, "compaction checkpoints", |n| {
                    updates.try_reserve(n)
                })?;
                updates.push((name.to_owned(), CompactionCheckpoint::Set(checkpoint)));
            }

        let (mut next_computed, _) =
            self.prepare_continued_columns(start, height, updates, &mut scope)?;
        for (name, anchors) in staged_anchors {
            if let (Some(meta), Some(record)) =
                (self.computed.get(name.as_str()), next_computed.get_mut(name.as_str()))
            {
                for point in &anchors {
                    self.validate_checkpoint(meta, point)?;
                    self.check_anchor_endpoint(point)?;
                }
                record.anchors.keep_staged_in(anchors, &mut scope)?;
            }
        }
        let mut mat = volas_core::MaterializationPlan::new("frame slice bytes", kept);
        let lead_plan = self.plan_lead_before(start, &next_computed, &mut mat)?;
        let can_reuse = |pos: usize| !lead_plan.shares_column(pos, self, &next_computed);
        let is_cached_float = |pos: usize| {
            next_computed.contains_key(self.frame.names()[pos].as_str())
                && matches!(
                    self.frame.columns()[pos].dtype(),
                    volas_core::DType::F32 | volas_core::DType::F64
                )
        };
        let (index_slot, first_col_slot) =
            self.frame
                .plan_compact_tail(start, height, kept, can_reuse, is_cached_float, &mut mat);

        let source = self
            .source_for_selection(&next_computed, head, kept, lead_plan.rows(), &mut scope)?
            .with_live_tail();
        let mut admitted = mat.admit(&mut scope)?;
        let (index, replacements) = self.frame.prepare_compact_tail(
            start,
            height,
            kept,
            can_reuse,
            is_cached_float,
            &mut admitted,
            index_slot,
            first_col_slot,
        )?;
        let lead = self.execute_lead_before(lead_plan, &next_computed, &mut admitted)?;
        admitted.finish();

        // Commit phase: every fallible allocation has succeeded; nothing below can fail.
        self.frame
            .commit_compact_tail(start, height, index, replacements);
        self.replace_computed(next_computed);
        self.lead = lead;
        self.origin = head;
        self.source = source;
        scope.commit_resident_change(self.height(), before, self.retained_bytes(), "live frame")?;
        Ok(())
    }

    pub(super) fn reusable_retention_checkpoint(
        &self,
        meta: &ComputedMeta,
        mut own: Option<CheckpointRef>,
        mut anchor: Option<CheckpointRef>,
        held: usize,
        earliest: usize,
    ) -> Option<(CheckpointRef, usize)> {
        loop {
            let take_own = own.as_ref().is_some_and(|cp| {
                anchor
                    .as_ref()
                    .is_none_or(|p| p.position() <= cp.position())
            });
            let candidate = if take_own { own.take() } else { anchor.take() };
            let point = candidate.filter(|cp| cp.position() + 1 >= earliest)?;
            let at = point.position();
            if take_own || self.validate_checkpoint(meta, &point).is_ok() {
                if let Ok(raw_start) =
                    crate::replay::checkpoint_raw_start(&meta.directive, &point)
                {
                    let end = at + 1;
                    if raw_start.is_none_or(|s| (held.max(meta.since)..=end).contains(&s)) {
                        let lead_rows = point.lead_rows_required(&meta.directive).ok()?;
                        return Some((point, lead_rows));
                    }
                }
            }
            if !take_own {
                anchor = at.checked_sub(1).and_then(|at| meta.anchors.nearest(at));
            }
        }
    }

    /// Refresh each cold stale computed column on a windowed frame so its warm-up
    /// position is recorded before compaction can drop the rows it reads.
    /// Returns `true` if any column was published.
    #[doc(hidden)]
    pub fn observe_warmup(&mut self, budget: &mut MemoryBudget) -> bool {
        let Some(window) = self.cache_window() else {
            return false;
        };
        crate::frame_runtime::observe_cold(self, Some(window), budget)
    }
}

/// Choose a valid retention checkpoint row within `..=last_row`:
/// `head + resume_reach - 1` when it fits inside the retained tail, or `head - 1`
/// when `keep < resume_reach` so the checkpoint precedes the new origin and survives
/// writes at row 0 of the compacted frame.
#[inline]
fn compaction_checkpoint_target(head: usize, last_row: usize, resume_reach: usize) -> usize {
    let desired = head.saturating_add(resume_reach).saturating_sub(1);
    if desired <= last_row {
        desired
    } else {
        head.saturating_sub(1)
    }
}
