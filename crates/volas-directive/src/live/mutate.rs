//! Live mutations on [`LiveFrame`]: row appends, folded time-frame appends,
//! data-column writes, cell writes, projections, and column drops.

use std::borrow::Cow;
use std::sync::Arc;

use volas_core::index::{RowPlan, RowStride};
use volas_core::materialization::{MemoryReservation, capacity_overflow};
use volas_core::{
    CellWrite, Column, CombineOp, DataFrame, Lifetime, MaterializationPlan, MemoryBudget, Result,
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
    pub fn data_frame(&self) -> Result<Cow<'_, DataFrame>> {
        if !self.has_computed() {
            return Ok(Cow::Borrowed(&self.frame));
        }
        let kept: Vec<String> = self
            .frame
            .names()
            .iter()
            .filter(|n| !self.is_computed(n))
            .cloned()
            .collect();
        Ok(Cow::Owned(self.frame.select(&kept)?))
    }

    /// Slice `[start, end)` of this frame's data columns only as a fresh tabular
    /// [`DataFrame`] (no cached directive columns, no continuation).
    #[doc(hidden)]
    pub fn data_slice(&self, start: usize, end: usize) -> Result<DataFrame> {
        let data = self.data_frame()?;
        data.slice_rows(start, end, SliceMode::ReadOnly)
    }

    /// Gather non-computed columns at arbitrary row `positions` as a fresh tabular
    /// [`DataFrame`].
    #[doc(hidden)]
    pub fn take_data(&self, positions: &[usize]) -> Result<DataFrame> {
        let data = self.data_frame()?;
        data.take(positions)
    }

    /// Gather non-computed columns at `stride` positions as a fresh tabular
    /// [`DataFrame`].
    #[doc(hidden)]
    pub fn take_data_stride(&self, stride: RowStride) -> Result<DataFrame> {
        let data = self.data_frame()?;
        data.take_data_stride(stride)
    }

    /// Project `names` over rows `[start, end)` as a fresh tabular [`DataFrame`].
    #[doc(hidden)]
    pub fn project(&self, names: &[String], start: usize, end: usize) -> Result<DataFrame> {
        let selected = self.frame.select(names)?;
        if start == 0 && end == selected.height() {
            Ok(selected)
        } else {
            selected.slice_rows(start, end, SliceMode::ReadOnly)
        }
    }

    /// Drop `names` from this live frame, demoting any cached column whose
    /// directive inputs are no longer present in the remaining schema to plain data.
    #[doc(hidden)]
    pub fn drop_columns(&self, names: &[&str], budget: &mut MemoryBudget) -> Result<Self> {
        let mut dropped = vec![false; self.frame.width()];
        for &name in names {
            if let Some(pos) = self.frame.column_pos(name) {
                dropped[pos] = true;
            }
        }
        let keep: Vec<String> = self
            .frame
            .names()
            .iter()
            .enumerate()
            .filter(|&(i, _)| !dropped[i])
            .map(|(_, n)| n.clone())
            .collect();
        let mut next = budget.transient(|scope| -> Result<Self> {
            let next_frame = self.frame.select(&keep)?;
            let surviving_computed: volas_core::SeededHashMap<Arc<str>, super::ComputedMeta> = keep
                .iter()
                .filter_map(|n| {
                    self.computed.get_key_value(n.as_str()).filter(|(_, meta)| {
                        crate::exec_resume::history::inputs_present(&meta.directive, &next_frame)
                    })
                })
                .map(|(key, meta)| Ok((Arc::clone(key), meta.forked_in(self.origin, scope)?)))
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
            Ok(next)
        })?;
        next.finalize_derived(budget)?;
        Ok(next)
    }

    /// Check that `rows` contains no cached directive column names.
    #[doc(hidden)]
    pub fn check_data_rows(&self, rows: &DataFrame) -> Result<()> {
        let cached: Vec<String> = rows.names().iter().filter(|n| self.is_computed(n)).cloned().collect();
        if cached.is_empty() { return Ok(()); }
        let data: Vec<String> = self.frame.names().iter().filter(|n| !self.is_computed(n)).cloned().collect();
        Err(VolasError::value_conflict(ValueConflict::AppendIncludesCachedDirectiveColumns { cached, data }))
    }

    pub(crate) fn commit_staged_candidate(
        &mut self,
        mut candidate: Self,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        candidate.reservation.release();
        let target = candidate.retained_bytes()
            .saturating_sub(candidate.budget_owned_state_bytes(budget));
        // The transaction owner deducts the current holder's credits. Express
        // the candidate's exact uncredited capacity in those same terms.
        let role = "live frame";
        let peak = target.checked_add(self.budget_owned_state_bytes(budget))
            .ok_or_else(|| capacity_overflow(role))?;
        self.with_staged_reservation(budget, candidate.height(), peak, role, |frame, _| {
            candidate.reservation = std::mem::take(&mut frame.reservation);
            *frame = candidate;
            Ok(())
        })
    }

    /// Prepare an unpublished replacement for this holder. The budget already
    /// covers shared buffers when this holder is tracked by it.
    pub(crate) fn stage_mutation_in<T>(
        &self,
        budget: &mut MemoryBudget,
        op: impl FnOnce(&mut Self, &mut MemoryBudget) -> Result<T>,
    ) -> Result<(Self, T)> {
        budget.transient(|scope| {
            if !self.reservation.is_tracked_by(scope) {
                let bytes = self.retained_bytes().saturating_sub(self.budget_owned_state_bytes(scope));
                scope.charge_persistent(self.height(), bytes, "live frame")?;
            }
            let computed = self.computed.iter().map(|(name, meta)| {
                Ok((Arc::clone(name), meta.forked_in(self.origin, scope)?))
            }).collect::<Result<_>>()?;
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
        let held = DataFrame::allocated_storage_bytes(inputs(), index);
        let peak = DataFrame::allocated_storage_bytes(inputs().chain(std::iter::once(col)), index);
        budget.charge_persistent(col.len(), peak - held, "live column input")
    }

    fn land_row_append(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        plan: RowPlan<'_>,
        prepared_frame: volas_core::dataframe::PreparedRowAppend,
        prepared_source: super::generation::PreparedSourceAppend,
        last_changed: bool,
    ) {
        self.note_append();
        self.commit_source_append(prepared_source);
        let height = self.height();
        if last_changed {
            self.invalidate_computed_forming_row(height - 1);
        } else if plan.replaces() && height > 0 && plan.appended() == 0 {
            self.revisit_computed_forming_row();
        }
        self.frame.commit_prepared_rows(rows, leads, plan, prepared_frame);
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
        self.check_data_rows(rows)?;
        if self.has_retained_inputs() {
            for (name, col) in rows.names().iter().zip(rows.columns()) {
                self.check_lead_values(name, col, 0, col.len())?;
            }
        }
        let (from, shown) = (self.retained_start(), self.logical_range().0);
        let (admitted_rows, leads, plan, converted_bytes) = budget.transient(|scope| {
            let (admitted, leads, plan) = self.frame.plan_append_in_window(rows, from, shown, scope)?;
            Ok::<_, VolasError>((admitted, leads, plan, scope.added_bytes()))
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
            .filter(|w| rows.height() != 0 && new_height >= w.drop_bound())
            .map(|w| w.capacity());

        if compact > 0 || drop_bound_keep.is_some() {
            let (candidate, ()) = self.stage_mutation_in(budget, |candidate, budget| {
                let mut scope = budget.scope();
                scope.charge_persistent(rows.height(), converted_bytes, "lossless append conversion")?;
                if compact > 0 {
                    candidate.compact_to_untracked(kept_height, &mut scope)?;
                }
                let mut source = candidate.prepare_source_append(added, last_changed)?;
                candidate.source.reserve_append(&mut source, &mut scope)?;
                let prepared = candidate.frame.prepare_row_append(&admitted_rows, leads, &plan, &mut scope)?;
                candidate.land_row_append(&admitted_rows, leads, plan, prepared, source, last_changed);
                candidate.observe_warmup(&mut scope);
                if let Some(keep) = drop_bound_keep {
                    candidate.compact_to_untracked(keep, &mut scope)?;
                }
                candidate.observe_warmup(&mut scope);
                Ok(())
            })?;
            drop(admitted_rows);
            return self.commit_staged_candidate(candidate, budget);
        }

        // An empty plan can still materialize explicit labels on an empty target.
        let mut prepared_source = self.prepare_source_append(added, last_changed)?;
        let role = "column growth";
        let unchanged_replacement =
            matches!(&plan, RowPlan::Replacement(_)) && !last_changed && !self.has_computed();
        let additional = if unchanged_replacement {
            0
        } else {
            self.frame.growth_peak_bytes(&admitted_rows, plan.replaces())?
                .max(self.frame.allocated_bytes_after_growth(&admitted_rows, plan.replaces())?)
                .saturating_sub(self.frame.allocated_bytes())
        };
        let source_bytes = self.source.append_allocation_bytes(&prepared_source)?;
        let peak = self.retained_bytes()
            .checked_add(additional)
            .and_then(|bytes| bytes.checked_add(converted_bytes))
            .and_then(|bytes| bytes.checked_add(source_bytes))
            .ok_or_else(|| capacity_overflow(role))?;
        self.with_staged_reservation(budget, new_height, peak, role, |this, workspace| {
            let mut scope = workspace.scope();
            scope.charge_persistent(rows.height(), converted_bytes, "lossless append conversion")?;
            this.source.reserve_append(&mut prepared_source, &mut scope)?;
            if unchanged_replacement {
                // The admitted row already has the same values and validity.
                // A physical write could detach an otherwise shareable column.
                this.note_append();
                this.commit_source_append(prepared_source);
                return Ok(());
            }
            let prepared = this.frame.prepare_row_append(&admitted_rows, leads, &plan, &mut scope)?;
            if rows.height() == 0 {
                this.frame.commit_prepared_rows(&admitted_rows, leads, plan, prepared);
            } else {
                this.land_row_append(&admitted_rows, leads, plan, prepared, prepared_source, last_changed);
            }
            Ok(())
        })?;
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
        self.check_data_rows(rows)?;
        if self.has_retained_inputs() {
            for (name, col) in rows.names().iter().zip(rows.columns()) {
                self.check_lead_values(name, col, 0, col.len())?;
            }
        }
        let last = prev_height - 1;
        if (!self.frame.index().is_unlabelled() || !rows.index().is_unlabelled())
            && self.frame.index().label_at(last) != rows.index().label_at(0)
        {
            return Err(VolasError::Index(
                "append_folded with replaces_forming=true requires the first incoming row's label to match the frame's last label"
                    .into(),
            ));
        }
        // A complete labelled batch already has the replacement semantics of the
        // ordinary row plan. That plan can consume the incoming tail without a copy.
        if !rows.index().is_unlabelled() && !self.has_computed()
            && rows.width() == self.frame.width()
        {
            return self.append_rows(rows, budget);
        }

        let unlabelled = rows.index().is_unlabelled();
        let (ops, first_converted, last_changed, tail_slice, folded_bytes) =
            budget.transient(|scope| -> Result<_> {
                let first_row = if rows.height() == 1 {
                    Cow::Borrowed(rows)
                } else {
                    Cow::Owned(rows.slice_rows_in_budget(0, 1, SliceMode::ReadOnly, scope)?)
                };
                let mut ops = Vec::with_capacity(first_row.width());
                let mut needs_convert = false;
                for (src_idx, (name, src_col)) in first_row
                    .names()
                    .iter()
                    .zip(first_row.columns())
                    .enumerate()
                {
                    let dst_idx = self.frame.require_column_pos(name)?;
                    if self.frame.columns()[dst_idx].dtype() != src_col.dtype() {
                        needs_convert = true;
                    }
                    ops.push((dst_idx, src_idx, CombineOp::Replace));
                }
                let first_converted = if needs_convert {
                    let mut names = Vec::with_capacity(first_row.width());
                    let mut cols = Vec::with_capacity(first_row.width());
                    for (&(dst_idx, src_idx, _), name) in ops.iter().zip(first_row.names()) {
                        let target_dtype = self.frame.columns()[dst_idx].dtype();
                        let src_col = &first_row.columns()[src_idx];
                        let col = if src_col.dtype() == target_dtype {
                            src_col.clone()
                        } else {
                            let mut mat = MaterializationPlan::new("lossless cast bytes", src_col.len());
                            let cast = src_col.plan_lossless_cast(target_dtype, &mut mat, Lifetime::Persistent, 0)?;
                            let mut admitted = mat.admit(scope)?;
                            let out = cast.execute(&mut admitted)?;
                            admitted.finish();
                            out
                        };
                        names.push(name.clone());
                        cols.push(col);
                    }
                    Cow::Owned(DataFrame::new(names, cols, None)?)
                } else {
                    first_row
                };
                let last_changed = ops.iter().any(|&(dst_idx, src_idx, _)| {
                    !super::computed::same_cell(
                        &self.frame.columns()[dst_idx],
                        last,
                        &first_converted.columns()[src_idx],
                        0,
                    )
                });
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
                Ok((ops, first_converted, last_changed, tail_slice, scope.added_bytes()))
            })?;
        let (tail_plan, converted_bytes) = if let Some(ref tail) = tail_slice {
            let (from, shown) = (self.retained_start(), self.logical_range().0);
            budget.transient(|scope| {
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
            .filter(|w| new_height >= w.drop_bound())
            .map(|w| w.capacity());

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

        if tail_plan.is_none() && drop_bound_keep.is_none() {
            let fold = last_changed.then(|| plan_fold(&self.frame)).transpose()?;
            let mut source = self.prepare_source_append(0, last_changed)?;
            let role = "folded append";
            let peak = self.retained_bytes()
                .checked_add(fold.as_ref().map_or(0, |(_, mat)| mat.peak_bytes()))
                .and_then(|bytes| bytes.checked_add(folded_bytes))
                .ok_or_else(|| capacity_overflow(role))?;
            self.with_staged_reservation(budget, new_height, peak, role, |target, workspace| {
                let mut scope = workspace.scope();
                scope.charge_persistent(rows.height(), folded_bytes, "folded rows")?;
                target.source.reserve_append(&mut source, &mut scope)?;
                if let Some(fold) = fold {
                    land_fold(&mut target.frame, fold, &mut scope)?;
                    target.commit_source_append(source);
                    target.invalidate_computed_forming_row(last);
                }
                Ok(())
            })?;
            if last_changed {
                self.observe_warmup(budget);
            }
            return Ok(());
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
                let prepared = target.frame.prepare_row_append(&tail, leads, &plan, &mut scope)?;
                target.land_row_append(&tail, leads, plan, prepared, prepared_source, last_changed);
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
        self.commit_staged_candidate(candidate, budget)
    }

    /// Add or replace a data column on this live frame, preserving any valid prefix
    /// up to `preserved_prefix` rows, removing computed status if `name` was cached,
    /// and marking surviving computed columns stale from the first changed row.
    #[doc(hidden)]
    pub fn set_data_column_in(
        &mut self,
        name: &str,
        col: Column,
        preserved_prefix: usize,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let (candidate, ()) = self.stage_mutation_in(budget, |this, budget| {
            this.stage_data_column_in(name, col, preserved_prefix, budget)
        })?;
        self.commit_staged_candidate(candidate, budget)
    }

    /// Apply an assignment to a candidate whose existing allocations have
    /// already been admitted by the enclosing mutation.
    pub(super) fn stage_data_column_in(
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
            self.frame.set_column(name, col)?;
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

    fn validate_cell_write(&self, w: &CellWrite, budget: &mut MemoryBudget) -> Result<Column> {
        let width = self.frame.width();
        let height = self.frame.height();
        let Some(column) = self.frame.columns().get(w.col) else {
            return Err(VolasError::Shape(format!(
                "column position {} is out of range (width {width})",
                w.col
            )));
        };
        let n = w.rows.len();
        if w.values.len() != 1 && w.values.len() != n {
            return Err(VolasError::Shape(format!(
                "cannot assign {} values to {n} selected rows",
                w.values.len()
            )));
        }
        if let Some(&p) = w.rows.iter().find(|&&p| p >= height) {
            return Err(VolasError::Shape(format!(
                "row position {p} is out of range (height {height})"
            )));
        }
        column.assignable(&w.values, budget)
    }

    /// Preview row `row` of this frame's data columns as `writes` would leave it,
    /// without mutating `self`.
    #[doc(hidden)]
    pub fn preview_data_row_after_in(
        &self,
        writes: &[CellWrite],
        row: usize,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        let width = self.frame.width();
        let mut written_col = vec![false; width];
        let mut overrides: Vec<Option<Column>> = vec![None; width];

        for w in writes {
            if w.rows.is_empty() {
                continue;
            }
            let converted = self.validate_cell_write(w, budget)?;
            written_col[w.col] = true;
            if let Some(pos) = w.rows.iter().rposition(|&r| r == row) {
                let src_idx = if converted.len() == 1 { 0 } else { pos };
                overrides[w.col] = Some(converted.slice(src_idx, src_idx + 1)?);
            }
        }

        let base = self.frame.slice_rows_in_budget(row, row + 1, SliceMode::ReadOnly, budget)?;
        let mut kept_names = Vec::with_capacity(width);
        let mut kept_cols = Vec::with_capacity(width);
        for (j, name) in self.frame.names().iter().enumerate() {
            if !self.is_computed(name) || written_col[j] {
                kept_names.push(name.clone());
                let col = overrides[j]
                    .take()
                    .unwrap_or_else(|| base.columns()[j].clone());
                kept_cols.push(col);
            }
        }
        DataFrame::new(kept_names, kept_cols, Some((**base.index()).clone()))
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
        let non_empty: Vec<CellWrite> = writes.into_iter().filter(|w| !w.rows.is_empty()).collect();
        if non_empty.is_empty() {
            return Ok(());
        }
        // A prepared fixed-width write can land beyond existing views on the
        // original buffer. Cloning the whole frame first creates a new view
        // across those rows and would force a copy.
        let in_place = !self.has_computed() && self.lead.is_none()
            && non_empty.iter().all(|write| self.frame.columns().get(write.col).is_some_and(|column| {
                column.dtype() == write.values.dtype() && column.dtype() != volas_core::DType::Utf8
                    && column.scatter_growth_bytes(
                        write.rows.iter().copied().min().expect("nonempty write"),
                        write.values.has_missing(),
                    ).is_ok_and(|bytes| bytes == 0)
            }));
        let apply = |this: &mut Self, budget: &mut MemoryBudget| {
            let mut scope = budget.scope();
            if in_place && !this.reservation.is_tracked_by(&scope) {
                scope.charge_persistent(this.height(), this.retained_bytes(), "live frame")?;
            }
            let earliest_changed: Option<usize> = scope.transient(|conv_scope| -> Result<_> {
                let mut touches_computed = false;
                let mut converted_writes: Vec<(usize, Column)> =
                    Vec::with_capacity(non_empty.len());
                for w in &non_empty {
                    let converted = this.validate_cell_write(w, conv_scope)?;
                    if let Some(name) = this.frame.names().get(w.col) {
                        if this.is_computed(name) {
                            touches_computed = true;
                        } else if this.has_retained_inputs() {
                            this.check_lead_values(name, &converted, 0, converted.len())?;
                        }
                    }
                    converted_writes.push((w.col, converted));
                }
                if touches_computed {
                    Ok(Some(this.origin))
                } else {
                    let total_cells = non_empty.iter().try_fold(0usize, |count, write| {
                        count.checked_add(write.rows.len()).ok_or_else(|| capacity_overflow("cell write map"))
                    })?;
                    let mut last_write: volas_core::SeededHashMap<
                        (usize, usize),
                        (usize, usize),
                    > = volas_core::SeededHashMap::default();
                    for (wi, w) in non_empty.iter().enumerate() {
                        let single = converted_writes[wi].1.len() == 1;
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
                            let new_col = &converted_writes[wi].1;
                            (!super::computed::same_cell(old_col, row, new_col, src_idx))
                                .then_some(this.origin + row)
                        })
                        .min())
                }
            })?;

            let written_cols: Vec<usize> = non_empty.iter().map(|w| w.col).collect();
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
                    written_cols
                        .iter()
                        .any(|&c| this.frame.names().get(c).is_some_and(|n| n == k))
                },
                &mut scope,
            )?;

            let role = "live cell write";
            let mut local;
            let (write_budget, settlement) = if in_place {
                let resident = this.retained_bytes();
                let peak = resident.saturating_add(changed.as_ref().map_or(0, |(_, source, _)| source.allocated_bytes()));
                drop(scope);
                let stage = this.reservation.stage_growth(budget, this.height(), peak, role)?;
                local = stage.mutation_budget(budget, resident);
                (&mut local, Some(stage))
            } else {
                (&mut *scope, None)
            };
            this.frame.check_writes(non_empty, write_budget)?.land();
            for col in written_cols {
                this.remove_computed_role(col);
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
            if let Some(stage) = settlement {
                this.reservation.commit_stage(stage, this.retained_bytes(), this.height(), role)?;
            }
            Ok(())
        };
        if in_place {
            return apply(self, budget);
        }
        let (candidate, ()) = self.stage_mutation_in(budget, apply)?;
        self.commit_staged_candidate(candidate, budget)
    }
}
