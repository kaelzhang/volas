//! Bounded-window compaction, warm-up observation, and carried-state checkpointing
//! on [`LiveFrame`].

use volas_core::{Column, CompactReplacements, MemoryBudget, Result, VolasError};

use super::{CheckpointRef, CompactionCheckpoint, ComputedMeta, History, LiveFrame};

impl LiveFrame {
    pub(crate) fn covered_compaction_capture_end(
        &self, origin: usize, rows: usize, node: &crate::types::Ast,
    ) -> Option<usize> {
        let window = self.window()?;
        if origin != self.origin || rows != self.height()
            || !crate::exec_resume::uses_covered_prefix(node)
        {
            return None;
        }
        let cut = rows - window.compaction_keep(rows)?;
        let mark = compaction_checkpoint_target(cut, rows - 1, crate::lookback::reach(node).resume) + 1;
        (mark < rows).then_some(mark)
    }

    /// Decide whether the cut needs a checkpoint or its normal lead is sufficient.
    pub(super) fn needs_retention_checkpoint(
        &self,
        meta: &ComputedMeta,
        head: usize,
        budget: &mut MemoryBudget,
    ) -> Result<bool> {
        if head <= meta.since {
            return Ok(false);
        }
        if meta.reach.history.recursive() {
            return Ok(true);
        }
        let need = meta.reach.lead();
        if need == 0 {
            return Ok(false);
        }
        if meta.reach.history != History::Window {
            return Ok(crate::exec_resume::history::raw_checkpoint_supported(&meta.directive, meta.options));
        }
        let from = head.saturating_sub(need).max(meta.since);
        if from == meta.since && from >= self.origin.saturating_sub(self.lead_rows()) {
            return Ok(false);
        }
        let start = from.saturating_sub(self.origin);
        let end = head.saturating_sub(self.origin);
        if !crate::exec_resume::history::raw_checkpoint_supported(&meta.directive, meta.options) {
            return Ok(false);
        }
        if from < self.origin {
            return Ok(true);
        }
        let extra = need.saturating_sub(meta.reach.lookback);
        Ok(!crate::exec_resume::window_context::retained_prefix_is_exact(
            &self.frame, &meta.directive, self.origin, start..end, extra, meta.options, budget,
        )?)
    }
    #[allow(clippy::type_complexity)]
    pub(super) fn stage_carried_checkpoints(
        &self,
        budget: &mut MemoryBudget,
    ) -> Result<Vec<(String, std::result::Result<CheckpointRef, Option<VolasError>>, usize)>> {
        let origin = self.origin;
        let held = origin.saturating_sub(self.lead_rows());
        let mut staged = Vec::new();
        for (name, meta) in &self.computed {
            if self.computed_checkpoint(name.as_ref()).is_some()
                || !self.needs_retention_checkpoint(meta, held, budget)?
            {
                continue;
            }
            let cp = crate::exec_resume::history::checkpoint_cached(self, name.as_ref(), budget)?;
            let mut lead_rows = 0;
            let record = match cp {
                Some(point) => {
                    self.validate_checkpoint(meta, &point)?;
                    lead_rows = point.lead_rows_required(&meta.directive)?;
                    Ok(CheckpointRef::admit_owned(point, 0, budget)?)
                }
                None => Err(None),
            };
            staged.push((name.as_ref().to_owned(), record, lead_rows));
        }
        Ok(staged)
    }

    #[allow(clippy::type_complexity)]
    pub(super) fn commit_carried_checkpoints(
        &mut self,
        staged: Vec<(String, std::result::Result<CheckpointRef, Option<VolasError>>, usize)>,
    ) -> Result<()> {
        for (name, checkpoint, lead_rows) in staged {
            if let Some(meta) = self.computed.get_mut(name.as_str()) {
                Self::publish_active_checkpoint(&mut self.raw_checkpoints, meta, |meta| {
                    meta.land_active_checkpoint(checkpoint, lead_rows);
                });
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
        let carried = if settle && !self.reservation.is_tracked_by(budget) {
            self.retained_bytes_in(budget)?.saturating_sub(self.budget_owned_state_bytes(budget))
        } else {
            0
        };
        budget.check_transient(kept, carried.saturating_add(col_index_bytes), "frame slice bytes")?;

        // Fast zero-allocation path when every column compacts in place, the index
        // needs no buffer copy, and no computed/checkpoint metadata exists.
        if col_index_bytes == 0
            && self.computed.is_empty()
            && self.lead.is_none()
            && self.frame.can_compact_in_place(start, height, kept)
        {
            let source = budget
                .transient(|scope| {
                    scope.charge_persistent(height, carried, "live compaction source")?;
                    self.source_for_selection(&self.computed, head, kept, 0, scope)
                })?
                .with_live_tail();
            let index = self.frame.index().try_slice_in_budget(start, height, budget)?;
            let resident = if carried != 0 { carried } else { self.retained_bytes_in(budget)? };
            let peak = resident.saturating_add(source.allocated_bytes());
            let final_bytes = Self::retained_components(
                self.frame.columns(), &index, None, &source, &self.computed, budget,
            )?;
            let publish = |frame: &mut Self| {
                frame.frame.commit_compact_tail(
                    start, height, index, CompactReplacements::Inline { len: 0, items: [None, None, None, None] },
                );
                frame.origin = head;
                frame.source = source;
            };
            if settle {
                return self.with_staged_reservation(
                    budget, (kept, peak, final_bytes), "live compaction",
                    |_, _| Ok(()), |frame, ()| publish(frame),
                );
            }
            publish(self);
            return Ok(());
        }

        let last_row = origin + height - 1;
        let held = origin.saturating_sub(self.lead_rows());
        let earliest = super::retention_earliest(held, head);
        let mut workspace = budget.workspace("live compaction").sub_budget(kept, 0)?;
        let (next_computed, index, replacements, lead, source) =
            workspace.transient(|scope| -> Result<_> {
                scope.charge_persistent(height, carried, "live compaction source")?;
                let mut updates: Vec<(String, CompactionCheckpoint)> = Vec::new();
                let mut staged_anchors: Vec<(String, Vec<super::Checkpoint>)> = Vec::new();
                for (name_arc, meta) in &self.computed {
                    if !self.needs_retention_checkpoint(meta, head, scope)? {
                        continue;
                    }
                    let name = name_arc.as_ref();
                    // Compaction invariant: never choose a checkpoint target past `last_row`.
                    // When `keep < meta.reach.resume`, seal at `head - 1` (consistent with
                    // `slice_rows`) so writes at row 0 of the new tail still replay cleanly.
                    let at = if meta.reach.history == History::Window {
                        head - 1
                    } else {
                        compaction_checkpoint_target(head, last_row, meta.reach.resume)
                    };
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
                    if let Some(why) = self.computed_history_lost(name).filter(|_| meta.reach.history.recursive()) {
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
                        if cp.at == at && self.retention_checkpoint_reaches(meta, cp, head)? {
                            continue;
                        }
                    }
                    let covered = crate::exec_resume::uses_covered_prefix(&meta.directive);
                    let captured_cut = covered && meta.anchors.nearest(at).is_some_and(|point| point.position() == at);
                    if meta.reach.history.recursive()
                        && !captured_cut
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
                    super::history::charge_staged_checkpoint_bytes(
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

                let mut next_computed =
                    self.prepare_continued_columns(start, height, false, updates, 0, scope)?;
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

        let settlement = if settle {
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
            let exact_after = Self::retained_components(next_cols, &index, lead.as_ref(), &source, &next_computed, budget)?;
            let old_owned = self.budget_owned_state_bytes(budget);
            let next_owned = next_computed
                .values()
                .map(|m| m.charged_state_bytes(budget))
                .fold(0u128, u128::saturating_add);
            let final_bytes = exact_after.saturating_sub(next_owned);
            let peak = self.retained_bytes_in(budget)?.max(final_bytes.saturating_add(old_owned));
            Some((peak, final_bytes))
        } else {
            None
        };

        let publish = |frame: &mut Self, ()| {
            frame.frame.commit_compact_tail(start, height, index, replacements);
            frame.replace_computed(next_computed);
            frame.lead = lead;
            frame.origin = head;
            frame.source = source;
            frame.note_append();
        };
        if let Some((peak, final_bytes)) = settlement {
            self.with_staged_reservation(
                budget, (kept, peak, final_bytes), "live compaction", |_, _| Ok(()), publish,
            )
        } else {
            publish(self, ());
            Ok(())
        }
    }

    fn retention_checkpoint_reaches(
        &self,
        meta: &ComputedMeta,
        point: &super::Checkpoint,
        start: usize,
    ) -> Result<bool> {
        let execution_start = start.saturating_sub(meta.reach.lead());
        let raw_start = crate::replay::checkpoint_raw_start(&meta.directive, point)?;
        Ok(point.binding().covered.end >= execution_start
            && raw_start.is_none_or(|s| s >= execution_start))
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
        let published = crate::frame_runtime::observe_cold(self, Some(window), budget);
        self.note_append();
        published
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

#[cfg(test)]
mod tests {
    use super::*;
    use volas_core::DataFrame;
    use volas_compute::IndicatorOptions;
    use volas_core::{NanPolicy, Validity};

    #[test]
    fn retention_reads_the_last_joint_observation_across_column_gaps() {
        for nan_policy in [NanPolicy::Propagate, NanPolicy::Omit] {
            let options = IndicatorOptions { nan_policy, ..IndicatorOptions::default() };
            let data = |start: usize, end: usize| {
                let mut columns = Vec::new();
                for (name, offset, unavailable) in [
                    ("high", 2.0, usize::MAX), ("low", -2.0, 11), ("close", 0.0, 10),
                ] {
                    let skip = |row| row == unavailable || (name == "low" && row == 13);
                    let nan_gap = |row| skip(row) && nan_policy == NanPolicy::Omit && name == "close";
                    let values = (start..end).map(|row| {
                        if nan_gap(row) { f64::NAN } else { 100.0 + row as f64 + offset }
                    }).collect();
                    let valid = Validity::from_valid_iter(
                        end - start, (start..end).map(|row| !skip(row) || nan_gap(row)),
                    ).unwrap();
                    columns.push(Column::f64_with(values, valid).unwrap());
                }
                DataFrame::new(vec!["high".into(), "low".into(), "close".into()], columns, None).unwrap()
            };
            for cuts in [&[12, 15][..], &[8, 11, 13, 15][..]] {
                for (expr, expected) in [("tr", 4.0_f64), ("cdp", 112.0), ("pivot_points", 112.0)] {
                    let mut budget = MemoryBudget::host_default();
                    let mut live = LiveFrame::bounded(data(0, 6), 1, &[expr], options, &mut budget).unwrap();
                    let mut from = 6;
                    for &end in cuts {
                        live.append_rows(&data(from, end), &mut budget).unwrap();
                        live.refresh_cached(None, &mut budget).unwrap();
                        from = end;
                    }
                    // Row 12 is the last jointly present bar before row 14.
                    // Its close is 112 and its range is [110, 114].
                    let column = live.frame().column(expr).unwrap();
                    let row = live.height() - 1;
                    assert!(column.is_valid(row), "{expr}, {nan_policy:?}, {cuts:?}");
                    assert_eq!(column.get_f64(row).to_bits(), expected.to_bits(), "{expr}, {cuts:?}");
                }
            }
        }
    }
}
