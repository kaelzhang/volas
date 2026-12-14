//! Bounded-window compaction, warm-up observation, and carried-state checkpointing
//! on [`LiveFrame`].

use volas_core::{Column, CompactReplacements, MemoryBudget, Result, VolasError};

use super::{CheckpointRef, CompactionCheckpoint, ComputedMeta, History, LiveFrame};

fn has_non_data_operand(node: &crate::types::BoundNode) -> bool {
    match node {
        crate::types::Node::Command(cmd) => cmd
            .series
            .iter()
            .any(|s| !matches!(s, crate::types::Node::Data(_) | crate::types::Node::Name(_))),
        crate::types::Node::Unary { operand, .. } => has_non_data_operand(operand),
        crate::types::Node::Binary { left, right, .. } => {
            has_non_data_operand(left) || has_non_data_operand(right)
        }
        crate::types::Node::Data(_)
        | crate::types::Node::Name(_)
        | crate::types::Node::Scalar(_) => false,
    }
}

impl LiveFrame {
    /// Whether `meta` needs a carried continuation checkpoint across head-dropping
    /// compaction or slicing. Recursive columns always carry a checkpoint; finite-window
    /// and accumulating columns defer their clock/observation requirement to
    /// [`crate::frame_runtime::retention_observations_needed`].
    pub(super) fn needs_retention_checkpoint(&self, meta: &ComputedMeta) -> bool {
        if meta.reach.history.recursive() {
            return true;
        }
        let Some(needed) = crate::frame_runtime::retention_observations_needed(meta, &self.frame)
        else {
            return false;
        };
        if needed == 0 {
            return false;
        }
        if !matches!(meta.reach.history, History::Window)
            || matches!(meta.directive.continuation(), crate::types::Continuation::Chain(_))
            || has_non_data_operand(meta.directive.node())
        {
            return true;
        }
        let omit_nan = meta.options.nan_policy == volas_core::NanPolicy::Omit;
        let col_has_gap = |c: &Column| c.validity().has_nulls() || (omit_nan && c.has_nan());
        let has_data_gap = self
            .frame
            .names()
            .iter()
            .zip(self.frame.columns())
            .any(|(name, c)| !self.computed.contains_key(name.as_str()) && col_has_gap(c));
        has_data_gap
            || self
                .lead
                .as_ref()
                .is_some_and(|lead| lead.columns().any(col_has_gap))
    }
    #[allow(clippy::type_complexity)]
    pub(super) fn stage_carried_checkpoints(
        &self,
        budget: &mut MemoryBudget,
    ) -> Result<Vec<(String, std::result::Result<CheckpointRef, Option<VolasError>>, bool)>> {
        let origin = self.origin;
        let held = origin.saturating_sub(self.lead_rows());
        let mut staged = Vec::new();
        for (name, meta) in &self.computed {
            if !(self.needs_retention_checkpoint(meta)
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
    /// carried-state column's checkpoint to the new head atomically before dropping rows.
    ///
    /// On any error (including memory admission failure), `self` and `budget` are unchanged.
    #[doc(hidden)]
    pub fn compact_to(&mut self, keep: usize, budget: &mut MemoryBudget) -> Result<()> {
        self.compact_to_inner(keep, true, budget)
    }

    pub(super) fn compact_to_untracked(
        &mut self,
        keep: usize,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        self.compact_to_inner(keep, false, budget)
    }

    fn compact_to_inner(
        &mut self,
        keep: usize,
        settle: bool,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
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
            let source = budget
                .transient(|scope| {
                    self.source_for_selection(&self.computed, head, kept, 0, scope)
                })?
                .with_live_tail();
            if settle {
                let exact_after = self
                    .frame
                    .allocated_bytes()
                    .saturating_add(source.allocated_bytes());
                return self.with_atomic_reservation(budget, exact_after, "live frame", |frame, _| {
                    frame.frame.compact_in_place_fast(start, height)?;
                    frame.origin = head;
                    frame.source = source;
                    Ok(())
                });
            }
            self.frame.compact_in_place_fast(start, height)?;
            self.origin = head;
            self.source = source;
            return Ok(());
        }

        let last_row = origin + height - 1;
        let held = origin.saturating_sub(self.lead_rows());
        let earliest = super::retention_earliest(held, head);
        let (next_computed, index, replacements, lead, source) =
            budget.transient(|scope| -> Result<_> {
                let mut updates: Vec<(String, CompactionCheckpoint)> = Vec::new();
                let mut staged_anchors: Vec<(String, Vec<super::Checkpoint>)> = Vec::new();
                for (name_arc, meta) in &self.computed {
                    if !self.needs_retention_checkpoint(meta)
                        || meta.since >= head
                    {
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
                        scope,
                    ) {
                        Ok(None) if checkpoint_at != at => {
                            crate::replay::stage_checkpoint_for_retention_in(self, name, at, head, scope)
                        }
                        result => result,
                    };
                    let (checkpoint, anchors) = match staged {
                        Err(error) if crate::frame_runtime::error_allows_retained_restart(&error) => {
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
                                    Err(error)
                                        if crate::frame_runtime::error_allows_retained_restart(&error) =>
                                    {
                                        (Err(Some(error)), Vec::new())
                                    }
                                    Err(error) => return Err(error),
                                }
                            }
                        },
                    };
                    let kept_anchors: Vec<super::Checkpoint> = anchors
                        .into_iter()
                        .filter(|point| point.at >= head && point.at < head + kept)
                        .collect();
                    super::charge_staged_checkpoint_bytes(
                        checkpoint.as_ref().ok(),
                        &kept_anchors,
                        scope,
                        "compaction staged checkpoints",
                    )?;
                    if !kept_anchors.is_empty() {
                        volas_core::reserve_row_storage(1, "compaction anchors", |n| {
                            staged_anchors.try_reserve(n)
                        })?;
                        staged_anchors.push((name.to_owned(), kept_anchors));
                    }
                    volas_core::reserve_row_storage(1, "compaction checkpoints", |n| {
                        updates.try_reserve(n)
                    })?;
                    updates.push((name.to_owned(), CompactionCheckpoint::Set(checkpoint)));
                }

                let (mut next_computed, _) =
                    self.prepare_continued_columns(start, height, updates, scope)?;
                for (name, anchors) in staged_anchors {
                    if let (Some(meta), Some(record)) =
                        (self.computed.get(name.as_str()), next_computed.get_mut(name.as_str()))
                    {
                        for point in &anchors {
                            self.validate_checkpoint(meta, point)?;
                            self.check_anchor_endpoint(point)?;
                        }
                        record.anchors.keep_staged_in(anchors, scope)?;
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
                let (index_slot, first_col_slot) = self.frame.plan_compact_tail(
                    start,
                    height,
                    kept,
                    can_reuse,
                    is_cached_float,
                    &mut mat,
                );

                let source = self
                    .source_for_selection(&next_computed, head, kept, lead_plan.rows(), scope)?
                    .with_live_tail();
                let mut admitted = mat.admit(scope)?;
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
                Ok((next_computed, index, replacements, lead, source))
            })?;

        if settle {
            let replacement_for = |pos: usize| -> Option<&Column> {
                match &replacements {
                    CompactReplacements::Inline { len, items } => items[..*len]
                        .iter()
                        .flatten()
                        .find(|(idx, _)| *idx == pos)
                        .map(|(_, col)| col),
                    CompactReplacements::Heap(items) => items
                        .iter()
                        .find(|(idx, _)| *idx == pos)
                        .map(|(_, col)| col),
                }
            };
            let next_cols = self
                .frame
                .columns()
                .iter()
                .enumerate()
                .map(|(pos, col)| replacement_for(pos).unwrap_or(col));
            let lead_cols = lead.iter().flat_map(super::lead::Lead::columns);
            let col_bytes = volas_core::distinct_column_bytes(
                next_cols.chain(lead_cols),
                Column::allocated_bytes,
            );
            let computed_bytes: u128 = next_computed
                .values()
                .map(ComputedMeta::retained_bytes)
                .sum();
            let exact_after = col_bytes
                .saturating_add(index.allocated_bytes())
                .saturating_add(source.allocated_bytes())
                .saturating_add(lead.as_ref().map_or(0, super::lead::Lead::metadata_bytes))
                .saturating_add(computed_bytes);
            let old_owned = self.budget_owned_state_bytes(budget);
            let next_owned = next_computed
                .values()
                .map(|m| m.charged_state_bytes(budget))
                .fold(0u128, u128::saturating_add);
            let upper = exact_after.saturating_add(old_owned.saturating_sub(next_owned));
            self.try_resize_reservation(budget, upper, "live frame")?;
        }

        // Commit phase: every fallible allocation and reservation has succeeded; nothing below can fail.
        self.frame
            .commit_compact_tail(start, height, index, replacements);
        self.replace_computed(next_computed);
        self.lead = lead;
        self.origin = head;
        self.source = source;
        if settle {
            let retained = self.retained_bytes();
            self.commit_reservation(budget, retained);
        }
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
