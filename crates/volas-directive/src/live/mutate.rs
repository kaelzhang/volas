//! Live mutations on [`LiveFrame`]: row appends, folded time-frame appends,
//! data-column writes, cell writes, projections, and column drops.

use std::borrow::Cow;
use std::sync::Arc;

use volas_core::index::{RowPlan, RowStride};
use volas_core::materialization::{MemoryReservation, capacity_overflow};
use volas_core::{
    CellWrite, Column, CombineOp, DataFrame, MaterializationPlan, MemoryBudget, Result,
    SliceMode, ValueConflict, VolasError,
};

use super::{LiveFrame, StaleCause};

impl LiveFrame {
    /// Return a pure tabular view of this frame's data columns only (borrowed when
    /// no computed columns are cached).
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Memory`] if projecting the non-computed columns fails to allocate.
    pub fn data_frame_in(&self, budget: &mut MemoryBudget) -> Result<Cow<'_, DataFrame>> {
        if !self.has_computed() {
            return Ok(Cow::Borrowed(&self.frame));
        }
        self.project_data_in(0, self.height(), budget).map(Cow::Owned)
    }

    fn project_data_in(&self, start: usize, end: usize, budget: &mut MemoryBudget) -> Result<DataFrame> {
        let names = self.frame.names().iter().filter(|name| !self.is_computed(name));
        self.project_names_in(names, start, end, budget)
    }

    fn project_names_in<'a>(
        &self, names: impl Iterator<Item = &'a String> + Clone, start: usize, end: usize,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        let count = names.clone().count();
        let mut scope = budget.scope();
        let bytes = names.clone().map(|name| name.len() as u128 + size_of::<String>() as u128).sum();
        scope.charge_persistent(count, bytes, "data column selection names")?;
        let mut kept = volas_core::reserve_rows(count, "data column selection names")?;
        for name in names {
            let mut copy = String::new();
            volas_core::reserve_row_storage(name.len(), "data column selection name", |len| {
                copy.try_reserve_exact(len)
            })?;
            copy.push_str(name);
            kept.push(copy);
        }
        scope.mark_transient();
        let projected = self.frame.project_in_budget(&kept, start, end, &mut scope)?;
        drop(kept);
        scope.commit();
        Ok(projected)
    }

    /// Slice `[start, end)` of this frame's data columns only as a fresh tabular
    /// [`DataFrame`] (no cached directive columns, no continuation).
    #[doc(hidden)]
    pub fn data_slice_in_budget(
        &self, start: usize, end: usize, budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        if self.has_computed() {
            self.project_data_in(start, end, budget)
        } else {
            self.frame.slice_rows_in_budget(start, end, SliceMode::ReadOnly, budget)
        }
    }

    /// Gather non-computed columns at arbitrary row `positions`.
    #[doc(hidden)]
    pub fn take_data_in_budget(
        &self,
        positions: &[usize],
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        let mut scope = budget.scope();
        let input = self.data_frame_in(&mut scope)?;
        scope.mark_transient();
        let result = input.take_in_budget(positions, &mut scope)?;
        drop(input);
        scope.commit();
        Ok(result)
    }

    #[doc(hidden)]
    pub fn take_data_stride_in_budget(
        &self,
        stride: RowStride,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        let mut scope = budget.scope();
        let input = self.data_frame_in(&mut scope)?;
        scope.mark_transient();
        let result = input.take_data_stride_in_budget(stride, &mut scope)?;
        drop(input);
        scope.commit();
        Ok(result)
    }

    /// Project `names` over rows `[start, end)` as a fresh tabular [`DataFrame`].
    #[doc(hidden)]
    pub fn project(
        &self,
        names: &[String],
        start: usize,
        end: usize,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        budget.transient(|scope| self.frame.project_in_budget(names, start, end, scope))
    }

    /// Drop `names` from this live frame, demoting any cached column whose
    /// directive inputs are no longer present in the remaining schema to plain data.
    #[doc(hidden)]
    pub fn drop_columns(&self, names: &[&str], budget: &mut MemoryBudget) -> Result<Self> {
        budget.transient(|scope| {
            let width = self.width();
            let mut selection = scope.scope();
            selection.charge_persistent(width, width as u128, "dropped column mask")?;
            let mut dropped = volas_core::reserve_rows(width, "dropped column mask")?;
            dropped.resize(width, false);
            for name in names {
                if let Some(position) = self.frame.column_pos(name) {
                    dropped[position] = true;
                }
            }
            let keep = self.frame.names().iter().zip(&dropped).filter_map(|(name, &drop)| (!drop).then_some(name));
            selection.mark_transient();
            let next_frame = self.project_names_in(keep, 0, self.height(), &mut selection)?;
            drop(dropped);
            selection.commit();
            let surviving_computed: volas_core::SeededHashMap<Arc<str>, super::ComputedMeta> = next_frame.names().iter()
                .filter_map(|n| {
                    self.computed.get_key_value(n.as_str()).filter(|(_, meta)| {
                        crate::exec_resume::history::inputs_present(&meta.directive, &next_frame)
                    })
                })
                .map(|(key, meta)| Ok((Arc::clone(key), meta.forked_in(self.origin, true, scope)?)))
                .collect::<Result<_>>()?;
            let mut next = Self {
                frame: next_frame,
                computed: volas_core::SeededHashMap::default(),
                first_computed: None,
                origin: self.origin,
                stale_by: self.stale_by,
                lead: None,
                raw_checkpoints: 0,
                source: self.source.fork(),
                window: self.window.clone(),
                reservation: volas_core::materialization::MemoryReservation::untracked(),
            };
            next.replace_computed(surviving_computed);
            next.refresh_first_computed();
            if !next.computed.is_empty() {
                next.lead = self.lead.as_ref().map(|l| l.over(&next));
                next.retrim_lead(scope)?;
            }
            next.source = self.source_for_selection(
                &next.computed,
                next.origin,
                next.frame.height(),
                next.lead_rows(),
                scope,
            )?;
            next.prune_window_declarations();
            next.finalize_derived(scope)?;
            Ok(next)
        })
    }

    /// Check that `rows` contains no cached directive column names.
    #[doc(hidden)]
    pub fn check_data_rows(&self, rows: &DataFrame) -> Result<()> {
        let cached: Vec<String> = rows.names().iter().filter(|n| self.is_computed(n)).cloned().collect();
        if cached.is_empty() { return Ok(()); }
        let data: Vec<String> = self.frame.names().iter().filter(|n| !self.is_computed(n)).cloned().collect();
        Err(VolasError::value_conflict(ValueConflict::AppendIncludesCachedDirectiveColumns { cached, data }))
    }

    fn validate_append_rows(&self, rows: &DataFrame) -> Result<()> {
        self.check_data_rows(rows)?;
        if self.has_retained_inputs() {
            for (name, col) in rows.names().iter().zip(rows.columns()) {
                self.check_lead_values(name, col, 0, col.len())?;
            }
        }
        Ok(())
    }

    pub(crate) fn commit_staged_candidate(
        &mut self,
        mut candidate: Self,
        stage: Option<(volas_core::materialization::ReservationStage, &mut MemoryBudget)>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let role = "live frame";
        let (retained, credit) = if let Some((_, workspace)) = stage.as_ref() {
            let mut census = workspace.workspace(role).sub_budget(candidate.height(), 0)?;
            let retained = candidate.retained_bytes_in(&mut census)?;
            let credit = Self::computed_credit(&candidate.computed, budget, &census)?;
            (retained, credit)
        } else {
            (candidate.retained_bytes_in(budget)?, candidate.budget_owned_state_bytes(budget)?)
        };
        let target = retained.saturating_sub(credit);
        let count = candidate.height();
        candidate.reservation.release();
        let stage = match stage {
            Some((stage, _)) => stage,
            None => self.reservation.stage_growth(budget, count, target, role)?,
        };
        self.reservation.commit_stage(stage, target, count, role)?;
        candidate.reservation = std::mem::take(&mut self.reservation);
        *self = candidate;
        Ok(())
    }

    pub(crate) fn uncovered_resident_in(&self, budget: &mut MemoryBudget) -> Result<u128> {
        if self.reservation.is_tracked_by(budget) {
            Ok(0)
        } else {
            Ok(self.retained_bytes_in(budget)?.saturating_sub(self.budget_owned_state_bytes(budget)?))
        }
    }

    pub(crate) fn admit_current_in(&self, budget: &mut MemoryBudget) -> Result<()> {
        let bytes = self.uncovered_resident_in(budget)?;
        let mut scope = budget.scope();
        scope.charge_persistent(self.height(), bytes, "live frame")?;
        scope.commit();
        Ok(())
    }

    /// Prepare an unpublished replacement for this holder. The budget already
    /// covers shared buffers when this holder is tracked by it.
    pub(crate) fn stage_mutation_in<T>(
        &self,
        budget: &mut MemoryBudget,
        op: impl FnOnce(&mut Self, &mut MemoryBudget) -> Result<T>,
    ) -> Result<(Self, T)> {
        budget.transient(|scope| {
            self.admit_current_in(scope)?;
            let computed = self.fork_computed_in(false, scope)?;
            let mut candidate = Self {
                frame: self.frame.try_clone()?,
                computed,
                first_computed: self.first_computed,
                origin: self.origin,
                stale_by: self.stale_by,
                lead: self.lead.clone(),
                raw_checkpoints: self.raw_checkpoints,
                source: self.source.clone(),
                window: self.window.clone(),
                reservation: MemoryReservation::untracked(),
            };
            let out = op(&mut candidate, scope)?;
            Ok((candidate, out))
        })
    }

    /// Charge only input allocations that this holder does not already retain.
    pub(super) fn admit_column_input(&self, col: &Column, budget: &mut volas_core::BudgetScope<'_>) -> Result<()> {
        let inputs = || self.frame.columns().iter().chain(self.lead.iter().flat_map(super::lead::Lead::columns));
        let index = Some(self.frame.index().as_ref());
        let held = DataFrame::allocated_storage_bytes_in_budget(inputs(), index, budget)?;
        let peak = DataFrame::allocated_storage_bytes_in_budget(inputs().chain(std::iter::once(col)), index, budget)?;
        budget.charge_persistent(col.len(), peak - held, "live column input")
    }

    fn publish_row_metadata(
        &mut self,
        previous_height: usize,
        reobserve_last: bool,
        prepared_source: super::generation::PreparedSourceAppend,
        last_changed: bool,
    ) {
        if self.stale_by != StaleCause::Write
            || self.computed.values().all(|meta| meta.valid_rows >= previous_height)
        {
            self.stale_by = StaleCause::Append;
        }
        self.commit_source_append(prepared_source);
        if last_changed {
            self.invalidate_computed_forming_row(previous_height - 1);
        } else if reobserve_last {
            self.revisit_computed_forming_row();
        }
    }

    /// Append `rows` to this live frame within `budget`, respecting bounded-window label
    /// retention, advancing source generations, and marking cached directive columns stale.
    /// Resizes this frame's RAII reservation on `budget` atomically (including any drop-bound
    /// compaction).
    ///
    /// # Errors
    ///
    /// Returns an error if `rows` includes cached computed columns or violates the frame's schema,
    /// index ordering/uniqueness, or precision rules, if the resulting exclusive end overflows
    /// `usize` (or `2^53` with cached directives) ([`VolasError::Overflow`]), or if `budget`
    /// refuses an allocation ([`VolasError::Memory`]).
    pub fn append_rows(
        &mut self,
        rows: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        self.validate_append_rows(rows)?;
        self.append_validated_rows(rows, budget)
    }

    fn append_validated_rows(&mut self, rows: &DataFrame, budget: &mut MemoryBudget) -> Result<()> {
        let (from, shown) = (self.retained_start(), self.logical_range().0);
        let (admitted_rows, leads, plan, converted_bytes) = budget.transient(|scope| {
            self.admit_current_in(scope)?;
            let baseline = scope.added_bytes();
            let (admitted, leads, plan) = self.frame.plan_append_in_window(rows, from, shown, scope)?;
            Ok::<_, VolasError>((admitted, leads, plan, scope.added_bytes() - baseline))
        })?;
        let prev_height = self.frame.height();
        let compact = plan.compact_from();
        let added = plan.appended();
        let last_changed = plan.replaces()
            && prev_height > 0
            && self.incoming_last_row_changes(&admitted_rows, leads);
        let kept_height = prev_height - compact;
        let new_height = kept_height.checked_add(added).ok_or_else(|| capacity_overflow("column growth"))?;
        super::WindowState::admit_origin(self.origin + compact, new_height, self.has_computed())?;
        let drop_bound_keep = self
            .window()
            .filter(|_| rows.height() != 0)
            .and_then(|w| w.compaction_keep(new_height));

        if compact > 0 || drop_bound_keep.is_some() || self.lead.is_some() {
            let (candidate, ()) = self.stage_mutation_in(budget, |candidate, budget| {
                let mut scope = budget.scope();
                scope.charge_persistent(rows.height(), converted_bytes, "lossless append conversion")?;
                if compact > 0 {
                    candidate.compact_to_untracked(kept_height, &mut scope)?;
                }
                let mut source = candidate.prepare_source_append(added, last_changed)?;
                candidate.source.reserve_append(&mut source, &mut scope)?;
                let reobserve_last = plan.replaces() && kept_height > 0 && added == 0;
                let mut prepared = candidate.frame.prepare_row_append(&admitted_rows, leads, plan, &mut scope)?;
                prepared.retain_prepared_charge();
                prepared.land();
                candidate.publish_row_metadata(kept_height, reobserve_last, source, last_changed);
                candidate.observe_warmup(&mut scope);
                if let Some(keep) = drop_bound_keep {
                    candidate.compact_to_untracked(keep, &mut scope)?;
                }
                candidate.observe_warmup(&mut scope);
                Ok(())
            })?;
            drop(admitted_rows);
            return self.commit_staged_candidate(candidate, None, budget);
        }

        // An empty plan can still materialize explicit labels on an empty target.
        let mut prepared_source = self.prepare_source_append(added, last_changed)?;
        let role = "column growth";
        let unchanged_replacement =
            matches!(&plan, RowPlan::Replacement(_)) && !last_changed && !self.has_computed();
        let (layout_peak, layout_final) = if unchanged_replacement {
            let held = DataFrame::allocated_storage_bytes_in_budget(
                self.frame.columns(), Some(self.frame.index()), budget,
            )?;
            (held, held)
        } else {
            let layout = self.frame.row_growth_layout_in_budget(&admitted_rows, plan.replaces(), budget)?;
            (layout.peak_bytes, layout.retained_bytes)
        };
        let source_bytes = self.source.append_allocation_bytes(&prepared_source)?;
        let resident = self.retained_bytes_in(budget)?;
        let frame_bytes = DataFrame::allocated_storage_bytes_in_budget(
            self.frame.columns(), Some(self.frame.index()), budget,
        )?;
        let other = resident.saturating_sub(frame_bytes);
        let peak = other.checked_add(layout_peak.max(layout_final))
            .and_then(|bytes| bytes.checked_add(converted_bytes))
            .and_then(|bytes| bytes.checked_add(source_bytes))
            .ok_or_else(|| capacity_overflow(role))?;
        let final_source = if source_bytes == 0 { self.source.allocated_bytes() } else { source_bytes };
        let reobserve_last = plan.replaces() && prev_height > 0 && added == 0;
        let released = if rows.height() != 0 && (last_changed || reobserve_last) {
            let row = prev_height - 1;
            let at = self.origin + row;
            let endpoints = self.computed.values().map(|meta| meta.released_by_forming_row(at, row, budget))
                .fold(0, u128::saturating_add);
            let checkpoints = if last_changed && self.computed.values().any(|meta| {
                meta.checkpoint.iter().chain(&meta.pending).any(|point| point.position() >= at)
            }) {
                let uncovered = |keep: fn(&super::CheckpointRef, usize) -> bool| -> Result<u128> {
                    let all = super::ComputedMeta::checkpoints_bytes(self.computed.values(), budget, None, |p| keep(p, at))?;
                    let credit = super::ComputedMeta::checkpoints_bytes(self.computed.values(), budget, Some(budget), |p| keep(p, at))?;
                    Ok(all.saturating_sub(credit))
                };
                uncovered(|_, _| true)?.saturating_sub(uncovered(|point, at| point.position() < at)?)
            } else {
                0
            };
            endpoints.saturating_add(checkpoints)
        } else {
            0
        };
        let owned = self.budget_owned_state_bytes(budget)?;
        let final_bytes = other.saturating_sub(self.source.allocated_bytes())
            .saturating_add(final_source)
            .saturating_add(layout_final)
            .saturating_sub(owned);
        let stage = self.reservation.stage_growth(budget, new_height, peak.saturating_sub(owned), role)?;
        let mut workspace = stage.mutation_budget(budget, resident.saturating_sub(owned));
        let mut scope = workspace.scope();
        scope.charge_persistent(rows.height(), converted_bytes, "lossless append conversion")?;
        self.source.reserve_append(&mut prepared_source, &mut scope)?;
        let prepared = if unchanged_replacement {
            None
        } else {
            Some(self.frame.prepare_row_append(&admitted_rows, leads, plan, &mut scope)?)
        };
        self.reservation.commit_stage(stage, final_bytes, new_height, role)?;
        if let Some(prepared) = prepared {
            prepared.land();
        }
        if rows.height() != 0 {
            self.publish_row_metadata(prev_height, reobserve_last, prepared_source, last_changed);
            if released != 0 {
                self.reservation.shrink_to(final_bytes.saturating_sub(released));
            }
        }
        drop(admitted_rows);
        if rows.height() != 0 {
            self.observe_warmup(budget);
        }
        Ok(())
    }

    fn incoming_last_row_changes(&self, src: &DataFrame, leads: bool) -> bool {
        let last = self.frame.height() - 1;
        self.frame
            .names()
            .iter()
            .zip(self.frame.columns())
            .enumerate()
            .any(|(pos, (name, dst))| {
                if self.is_computed(name) {
                    return false;
                }
                let src_idx = if leads && pos < src.width() {
                    Some(pos)
                } else {
                    src.column_pos(name)
                };
                match src_idx {
                    Some(j) => !super::computed::same_cell(dst, last, &src.columns()[j], 0),
                    None => dst.is_valid(last),
                }
            })
    }

    /// Publish folded coarse rows from a forming bar onto this live frame within `budget`:
    /// when `replaces_forming` is true, `rows[0]` replaces this frame's last row (data
    /// columns only) and `rows[1..]` are appended; otherwise all `rows` are appended.
    /// An unlabelled first row replaces by position on a Range index. A supplied
    /// label must match the last label. Omitted data columns become missing.
    /// Resizes this frame's RAII reservation on `budget` atomically (including any drop-bound
    /// compaction).
    ///
    /// # Errors
    ///
    /// Returns an error if `rows` includes cached computed columns or violates schema, dtype
    /// conversion, index, or precision rules, if the resulting exclusive end overflows `usize`
    /// (or `2^53` with cached directives) ([`VolasError::Overflow`]), or if `budget` refuses an
    /// allocation ([`VolasError::Memory`]).
    pub fn append_folded(
        &mut self,
        rows: &DataFrame,
        replaces_forming: bool,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let prev_height = self.frame.height();
        if rows.height() == 0 || !replaces_forming || prev_height == 0 {
            return self.append_rows(rows, budget);
        }
        self.validate_append_rows(rows)?;
        let last = prev_height - 1;
        let unlabelled = rows.index().is_unlabelled();
        let positional = unlabelled
            && matches!(self.frame.index().kind(), volas_core::IndexKind::Range { .. });
        let check_forming_label = || {
            if !positional && self.frame.index().label_at(last) != rows.index().label_at(0)
            {
                return Err(VolasError::Index(
                    "append_folded with replaces_forming=true requires the first incoming row's label to match the frame's last label"
                        .into(),
                ));
            }
            Ok(())
        };
        // A complete labelled batch can use the ordinary replacement plan
        // without materializing a separate first row or tail.
        if !unlabelled && !self.has_computed()
            && rows.width() == self.frame.width()
            && rows.names().iter().all(|name| self.frame.has_column(name))
        {
            check_forming_label()?;
            return self.append_validated_rows(rows, budget);
        }

        let (ops, first_converted, last_changed, tail_slice, folded_bytes) =
            budget.transient(|scope| -> Result<_> {
                self.admit_current_in(scope)?;
                let baseline = scope.added_bytes();
                let first_row = if rows.height() == 1 {
                    Cow::Borrowed(rows)
                } else {
                    Cow::Owned(rows.slice_rows_in_budget(0, 1, SliceMode::ReadOnly, scope)?)
                };
                let data = self.data_frame_in(scope)?;
                let first_converted = match data.admit_data_rows_in_budget(&first_row, scope)? {
                    Cow::Borrowed(_) => first_row,
                    Cow::Owned(converted) => Cow::Owned(converted),
                };
                check_forming_label()?;
                let ops = first_converted.names().iter().enumerate()
                    .map(|(src, name)| Ok((self.frame.require_column_pos(name)?, src, CombineOp::Replace)))
                    .collect::<Result<Vec<_>>>()?;
                let last_changed = self.incoming_last_row_changes(&first_converted, false);
                let tail_slice = if rows.height() > 1 {
                    let tail = rows.slice_rows_in_budget(1, rows.height(), SliceMode::ReadOnly, scope)?;
                    Some(if unlabelled {
                        DataFrame::new(tail.names().to_vec(), tail.columns().to_vec(), None)?
                    } else {
                        tail
                    })
                } else {
                    None
                };
                Ok((ops, first_converted, last_changed, tail_slice, scope.added_bytes() - baseline))
            })?;
        let (tail_plan, converted_bytes) = if let Some(ref tail) = tail_slice {
            let (from, shown) = (self.retained_start(), self.logical_range().0);
            budget.transient(|scope| {
                self.admit_current_in(scope)?;
                scope.charge_persistent(rows.height(), folded_bytes, "folded rows")?;
                let mut conversion = scope.scope();
                let plan = self.frame.plan_append_in_window(tail, from, shown, &mut conversion)?;
                Ok::<_, VolasError>((Some(plan), conversion.added_bytes()))
            })?
        } else {
            (None, 0)
        };
        let compact = tail_plan.as_ref().map_or(0, |(_, _, p)| p.compact_from());
        let added = tail_plan.as_ref().map_or(0, |(_, _, p)| p.appended());
        let kept_height = prev_height - compact;
        let new_height = kept_height.checked_add(added).ok_or_else(|| capacity_overflow("folded append"))?;
        super::WindowState::admit_origin(self.origin + compact, new_height, self.has_computed())?;
        let drop_bound_keep = self
            .window()
            .and_then(|w| w.compaction_keep(new_height));

        let fold_values = || {
            ops.iter().map(|&(_, from, _)| first_converted.columns()[from].fold_value_at(0))
        };
        let plan_fold = |frame: &DataFrame| -> Result<_> {
            let mut mat = MaterializationPlan::new("column write bytes", frame.height());
            let writes = volas_core::dataframe::FoldTargetPlan::new(
                frame, &ops, fold_values(), &mut mat,
            )?;
            Ok((writes, mat))
        };
        let land_fold = |frame: &mut DataFrame, (writes, mat): (volas_core::dataframe::FoldTargetPlan, MaterializationPlan), budget: &mut MemoryBudget| -> Result<()> {
            let mut scope = budget.scope();
            let mut admitted = mat.admit(&mut scope)?;
            writes.reserve(frame, &ops, &mut admitted)?.land(fold_values());
            admitted.finish();
            scope.commit();
            Ok(())
        };

        if tail_plan.is_none() && drop_bound_keep.is_none() && !last_changed {
            let retained = self.retained_bytes_in(budget)?;
            let final_bytes = retained.saturating_sub(self.budget_owned_state_bytes(budget)?);
            let peak = retained.checked_add(folded_bytes)
                .ok_or_else(|| capacity_overflow("folded append"))?;
            return self.with_staged_reservation(
                budget, (new_height, peak, final_bytes), "folded append",
                |_, _| Ok(()), |_, ()| (),
            );
        }

        let (candidate, ()) = self.stage_mutation_in(budget, |target, budget| {
            let mut scope = budget.scope();
            scope.charge_persistent(rows.height(), folded_bytes + converted_bytes, "folded rows")?;
            if compact > 0 {
                target.compact_to_untracked(kept_height, &mut scope)?;
            }
            let mut prepared_source = target.prepare_source_append(added, last_changed)?;
            target.source.reserve_append(&mut prepared_source, &mut scope)?;
            if last_changed {
                let fold = plan_fold(&target.frame)?;
                land_fold(&mut target.frame, fold, &mut scope)?;
            }
            if let Some((tail, leads, plan)) = tail_plan {
                let reobserve_last = plan.replaces() && kept_height > 0 && added == 0;
                let mut prepared = target.frame.prepare_row_append(&tail, leads, plan, &mut scope)?;
                prepared.retain_prepared_charge();
                prepared.land();
                target.publish_row_metadata(kept_height, reobserve_last, prepared_source, last_changed);
            } else {
                target.commit_source_append(prepared_source);
                if last_changed {
                    target.invalidate_computed_forming_row(kept_height - 1);
                }
            }
            target.observe_warmup(&mut scope);
            if let Some(keep) = drop_bound_keep {
                target.compact_to_untracked(keep, &mut scope)?;
                target.observe_warmup(&mut scope);
            }
            Ok(())
        })?;
        self.commit_staged_candidate(candidate, None, budget)
    }

    /// Apply an assignment to a candidate whose existing allocations have
    /// already been admitted by the enclosing mutation.
    pub(crate) fn stage_data_column_in(
        &mut self,
        name: &str,
        col: Column,
        preserved_prefix: usize,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let prev_height = self.frame.height();
        let preserved_pos = if preserved_prefix > 0 {
            let pos = self
                .frame
                .column_pos(name)
                .filter(|_| !self.is_computed(name))
                .ok_or_else(|| {
                    VolasError::Value(format!("cannot preserve a raw prefix of column \"{name}\""))
                })?;
            col.check_layout()?;
            if col.len() != prev_height || preserved_prefix >= prev_height {
                return Err(VolasError::Shape(
                    "column replacement and its written suffix must fit the frame".into(),
                ));
            }
            let old = &self.frame.columns()[pos];
            let same_prefix = if old.dtype().is_numeric() && col.dtype().is_numeric() {
                super::computed::same_indicator_f64_prefix(old, &col, preserved_prefix)
            } else {
                old.dtype() == col.dtype()
                    && (0..preserved_prefix).all(|row| super::computed::same_cell(old, row, &col, row))
            };
            if !same_prefix {
                return Err(VolasError::Value(format!(
                    "column replacement changes the protected prefix of \"{name}\""
                )));
            }
            Some(pos)
        } else {
            None
        };
        let mut scope = budget.scope();
        self.admit_column_input(&col, &mut scope)?;
        if let Some(pos) = preserved_pos.or_else(|| self.frame.column_pos(name)) {
            self.replace_column_role(pos, name, Some(col), None, preserved_prefix, &mut scope)?;
            self.prune_window_declarations();
        } else {
            let mut prepared = if self.height() == 0 && !col.is_empty() {
                let mut prepared = self.prepare_source_append(col.len(), false)?;
                self.source.reserve_append(&mut prepared, &mut scope)?;
                Some(prepared)
            } else {
                None
            };
            self.frame.set_column_in_budget(name, col, &mut scope)?;
            if let Some(prepared) = prepared.take() {
                self.commit_source_append(prepared);
            }
            self.refresh_first_computed();
        }
        scope.commit();
        Ok(())
    }

    /// Whether `writes` may change row `row` of this frame's data columns (writing
    /// any cell of `row`, or writing a cached directive column which turns it into data).
    #[doc(hidden)]
    pub fn may_change_data_row(&self, writes: &[CellWrite], row: usize) -> bool {
        writes.iter().any(|w| {
            self.frame
                .names()
                .get(w.col)
                .is_some_and(|n| self.is_computed(n))
                || w.rows.contains(&row)
        })
    }

    /// Preview row `row` of this frame's data columns as `writes` would leave it,
    /// without mutating `self`.
    #[doc(hidden)]
    pub fn preview_data_row_after_in(
        &self,
        writes: Vec<CellWrite>,
        row: usize,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        volas_core::bounds::check_pos(row, self.height(), "row")?;
        let writes = self.frame.prepare_cell_writes(writes, budget)?;
        self.preview_prepared_row(writes.writes(), row, budget)
    }

    pub(super) fn preview_prepared_row(
        &self,
        writes: &[CellWrite],
        row: usize,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        let mut scope = budget.scope();
        let width = self.frame.width();
        let directory = (width as u128).saturating_mul(
            (size_of::<bool>() + size_of::<Option<Column>>() + size_of::<Column>() + size_of::<String>()) as u128,
        );
        let name_bytes = self.frame.names().iter().map(|name| name.len() as u128).sum::<u128>();
        scope.charge_persistent(width, directory.saturating_add(name_bytes), "forming row preview directory")?;
        let mut written_col = volas_core::reserve_rows(width, "forming row preview columns")?;
        written_col.resize(width, false);
        let mut overrides = volas_core::reserve_rows(width, "forming row preview overrides")?;
        overrides.resize_with(width, || None);
        let mut kept_names = volas_core::reserve_rows(width, "forming row preview names")?;
        let mut kept_cols = volas_core::reserve_rows(width, "forming row preview columns")?;

        for w in writes {
            let converted = &w.values;
            written_col[w.col] = true;
            if let Some(pos) = w.rows.iter().rposition(|&r| r == row) {
                let src_idx = if converted.len() == 1 { 0 } else { pos };
                let workspace = scope.workspace("forming row preview");
                let value = crate::exec::slice_operand(converted, src_idx, src_idx + 1, &workspace)?;
                scope.charge_persistent(1, value.allocated_bytes(), "forming row preview")?;
                overrides[w.col] = Some(value);
            }
        }

        let base = self.frame.slice_rows_in_budget(row, row + 1, SliceMode::ReadOnly, &mut scope)?;
        for (j, name) in self.frame.names().iter().enumerate() {
            if !self.is_computed(name) || written_col[j] {
                let mut owned_name = String::new();
                volas_core::reserve_row_storage(name.len(), "forming row preview name", |bytes| {
                    owned_name.try_reserve_exact(bytes)
                })?;
                owned_name.push_str(name);
                kept_names.push(owned_name);
                let col = overrides[j]
                    .take()
                    .unwrap_or_else(|| base.columns()[j].clone());
                kept_cols.push(col);
            }
        }
        let schema_bytes = DataFrame::quote_schema_storage(&kept_names)?;
        scope.charge_persistent(kept_names.len(), schema_bytes, "forming row preview schema")?;
        let out = DataFrame::new(kept_names, kept_cols, Some((**base.index()).clone()))?;
        scope.commit();
        Ok(out)
    }

    /// Apply a batch of cell writes atomically to this live frame: any written
    /// computed column becomes plain data, and all surviving computed columns are
    /// invalidated from the earliest written row.
    #[doc(hidden)]
    pub fn apply_cell_writes(
        &mut self,
        writes: Vec<CellWrite>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        self.apply_prepared_cell_writes(writes, budget, |_, _, _| Ok(()))
    }

    pub(super) fn apply_prepared_cell_writes<T>(
        &mut self,
        writes: Vec<CellWrite>,
        budget: &mut MemoryBudget,
        before_land: impl FnOnce(&Self, &[CellWrite], &mut MemoryBudget) -> Result<T>,
    ) -> Result<T> {
        let (prepared, staged) = budget.transient(|scope| {
            self.admit_current_in(scope)?;
            let prepared = self.frame.prepare_cell_writes(writes, scope)?;
            let staged = before_land(self, prepared.writes(), scope)?;
            Ok::<_, VolasError>((prepared, staged))
        })?;
        if prepared.writes().is_empty() {
            return Ok(staged);
        }
        // A prepared fixed-width write can land beyond existing views on the
        // original buffer. Cloning the whole frame first creates a new view
        // across those rows and would force a copy.
        let in_place = !self.has_computed() && self.lead.is_none()
            && prepared.writes().iter().all(|write| self.frame.columns().get(write.col).is_some_and(|column| {
                column.dtype() == write.values.dtype() && column.dtype() != volas_core::DType::Utf8
                    && column.scatter_growth_bytes(
                        write.rows.iter().copied().min().expect("nonempty write"),
                        write.values.has_missing(),
                    ).is_ok_and(|bytes| bytes == 0)
            }));
        let apply = |this: &mut Self, budget: &mut MemoryBudget| {
            let mut scope = budget.scope();
            if in_place && !this.reservation.is_tracked_by(&scope) {
                let resident = this.retained_bytes_in(&mut scope)?;
                scope.charge_persistent(this.height(), resident, "live frame")?;
            }
            let earliest_changed: Option<usize> = scope.transient(|conv_scope| -> Result<_> {
                let mut touches_computed = false;
                for w in prepared.writes() {
                    let name = &this.frame.names()[w.col];
                    if this.is_computed(name) {
                        touches_computed = true;
                    } else if this.has_retained_inputs() {
                        this.check_lead_values(name, &w.values, 0, w.values.len())?;
                    }
                }
                if touches_computed {
                    Ok(Some(this.origin))
                } else {
                    let total_cells = prepared.writes().iter().try_fold(0usize, |count, write| {
                        count.checked_add(write.rows.len()).ok_or_else(|| capacity_overflow("cell write map"))
                    })?;
                    let mut last_write: volas_core::SeededHashMap<
                        (usize, usize),
                        (usize, usize),
                    > = volas_core::SeededHashMap::default();
                    for (wi, w) in prepared.writes().iter().enumerate() {
                        let single = w.values.len() == 1;
                        for (pos, &row) in w.rows.iter().enumerate() {
                            if last_write.len() == last_write.capacity() {
                                let cap = last_write.capacity();
                                let target = if cap == 0 {
                                    total_cells.clamp(1, 1024)
                                } else {
                                    cap.saturating_mul(2)
                                        .max(last_write.len() + 1)
                                        .min(total_cells)
                                };
                                let mut peak = volas_core::hashmap_table_bytes::<
                                    (usize, usize),
                                    (usize, usize),
                                >(cap);
                                if target > cap {
                                    peak = peak.saturating_add(
                                        volas_core::hashmap_table_bytes::<
                                            (usize, usize),
                                            (usize, usize),
                                        >(target),
                                    );
                                }
                                conv_scope.check_transient(target, peak, "cell write map")?;
                                let additional = target.saturating_sub(last_write.len());
                                volas_core::reserve_row_storage(target, "cell write map", |_| {
                                    last_write.try_reserve(additional)
                                })?;
                            }
                            let src_idx = if single { 0 } else { pos };
                            last_write.insert((w.col, row), (wi, src_idx));
                        }
                    }
                    Ok(last_write
                        .into_iter()
                        .filter_map(|((col_idx, row), (wi, src_idx))| {
                            let old_col = &this.frame.columns()[col_idx];
                            let new_col = &prepared.writes()[wi].values;
                            (!super::computed::same_cell(old_col, row, new_col, src_idx))
                                .then_some(this.origin + row)
                        })
                        .min())
                }
            })?;

            let changed = earliest_changed
                .map(|at| {
                    Ok::<_, VolasError>((
                        at,
                        this.source
                            .rewrite(at, this.origin + this.frame.height(), &mut scope)?,
                        this.prepare_cached_suffix_in(at, &mut scope)?,
                    ))
                })
                .transpose()?;
            let next_lead = this.prepared_trimmed_lead(
                |k| {
                    prepared.writes().iter().any(|write| this.frame.names()[write.col] == k)
                },
                &mut scope,
            )?;

            if in_place {
                let role = "live cell write";
                let resident = this.retained_bytes_in(&mut scope)?;
                let next_source = changed.as_ref().map_or(
                    this.source.allocated_bytes(), |(_, source, _)| source.allocated_bytes(),
                );
                let final_bytes = resident - this.source.allocated_bytes() + next_source;
                let peak = resident.saturating_add(
                    changed.as_ref().map_or(0, |(_, source, _)| source.allocated_bytes()),
                );
                let height = this.height();
                let checked = this.frame.stage_prepared_writes(prepared, &mut scope)?;
                drop(scope);
                let stage = this.reservation.stage_growth(budget, height, peak, role)?;
                this.reservation.commit_stage(stage, final_bytes, height, role)?;
                checked.land();
                if let Some((_, source, _)) = changed {
                    this.source = source;
                    this.note_write();
                }
                return Ok(());
            }
            let count = prepared.writes().len();
            scope.charge_persistent(count, count as u128 * size_of::<usize>() as u128, "written columns")?;
            let mut written_cols = volas_core::reserve_rows(count, "written columns")?;
            written_cols.extend(prepared.writes().iter().map(|write| write.col));
            this.frame.stage_prepared_writes(prepared, &mut scope)?.land();
            for col in written_cols {
                this.remove_computed_role(col)?;
            }
            if let Some(lead) = next_lead {
                this.lead = lead;
            }
            if let Some((at, source, anchors)) = changed {
                this.source = source;
                this.install_kept_anchors(anchors);
                this.invalidate_cached_suffix(at, StaleCause::Write);
            }
            this.prune_window_declarations();
            Ok(())
        };
        if in_place {
            apply(self, budget)?;
        } else {
            let (candidate, ()) = self.stage_mutation_in(budget, apply)?;
            self.commit_staged_candidate(candidate, None, budget)?;
        }
        Ok(staged)
    }
}
