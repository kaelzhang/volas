//! Live mutations on [`LiveFrame`]: row appends, folded time-frame appends,
//! data-column writes, cell writes, projections, and column drops.

use std::borrow::Cow;
use std::sync::Arc;

use volas_core::index::RowStride;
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
        next.sync_reservation(budget)?;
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

    pub(super) fn commit_staged_candidate(
        &mut self,
        mut candidate: Self,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        candidate.reservation.release();
        let new_retained = candidate.retained_bytes();
        let new_owned = candidate.budget_owned_state_bytes(budget);
        let target = new_retained.saturating_sub(new_owned);
        self.reservation
            .try_resize(budget, candidate.height(), target, "live frame")?;
        candidate.reservation = std::mem::replace(
            &mut self.reservation,
            volas_core::materialization::MemoryReservation::untracked(),
        );
        *self = candidate;
        Ok(())
    }

    /// Single owner for estimating the persistent retained-byte upper bound of
    /// this live frame after an in-place append or last-row fold.
    pub(super) fn estimate_append_retained_upper(
        &self,
        added: usize,
        replaced_last: bool,
        incoming: Option<(&DataFrame, bool)>,
        touched_only: Option<&[(usize, usize, CombineOp)]>,
        first_row: Option<&DataFrame>,
    ) -> Result<u128> {
        let old_len = self.frame.height();
        let idx_upper = index_after_upper(
            self.frame.index(),
            incoming.map(|(rows, _)| rows.index().as_ref()),
            old_len,
            added,
        )?;
        let src_added = if !self.computed.is_empty() || self.source.allocated_bytes() > 0 {
            added.max(usize::from(first_row.is_some() || replaced_last))
        } else {
            added
        };
        let src_upper = source_growth_upper(self.source.allocated_bytes(), src_added)?;
        self.estimate_retained_with(idx_upper, src_upper, |pos, name, col| {
            let fold_src = touched_only
                .and_then(|ops| ops.iter().find(|&&(dst, _, _)| dst == pos))
                .and_then(|&(_, src_idx, _)| first_row.map(|df| &df.columns()[src_idx]));
            let tail_src = incoming.and_then(|(rows, leads)| {
                if leads && pos < rows.width() {
                    Some(&rows.columns()[pos])
                } else {
                    rows.column_pos(name).map(|j| &rows.columns()[j])
                }
            });
            let is_touched =
                added > 0 || fold_src.is_some() || (touched_only.is_none() && incoming.is_some());
            if !is_touched {
                return Ok(None);
            }
            let has_missing = (added > 0 && tail_src.is_none())
                || fold_src.is_some_and(Column::has_missing)
                || tail_src.is_some_and(Column::has_missing);
            let str_bytes = if col.dtype() == volas_core::DType::Utf8 {
                let total = fold_src
                    .map_or(0, Column::allocated_bytes)
                    .checked_add(tail_src.map_or(0, Column::allocated_bytes))
                    .ok_or_else(growth_overflow)?;
                usize::try_from(total).map_err(|_| growth_overflow())?
            } else {
                0
            };
            Ok(Some(col.allocated_bytes_after_growth(
                added,
                str_bytes,
                has_missing,
                first_row.is_some() || replaced_last || added == 0,
            )?))
        })
    }

    fn estimate_cell_writes_retained_upper(&self, writes: &[CellWrite]) -> Result<u128> {
        self.estimate_retained_with(
            self.frame.index().allocated_bytes(),
            source_growth_upper(self.source.allocated_bytes(), 1)?,
            |pos, _, col| {
                let (mut touched, mut has_missing, mut str_bytes) = (false, false, 0u128);
                for w in writes.iter().filter(|w| w.col == pos) {
                    touched = true;
                    has_missing |= w.values.has_missing();
                    if col.dtype() == volas_core::DType::Utf8 {
                        let base = w.values.allocated_bytes();
                        let add = if w.values.len() == 1 {
                            base.checked_mul(w.rows.len() as u128).ok_or_else(growth_overflow)?
                        } else {
                            base
                        };
                        str_bytes = str_bytes.checked_add(add).ok_or_else(growth_overflow)?;
                    }
                }
                if !touched {
                    return Ok(None);
                }
                let str_bytes = usize::try_from(str_bytes).map_err(|_| growth_overflow())?;
                Ok(Some(col.allocated_bytes_after_growth(0, str_bytes, has_missing, true)?))
            },
        )
    }

    fn estimate_retained_with(
        &self,
        idx_upper: u128,
        src_upper: u128,
        mut touched_upper: impl FnMut(usize, &str, &Column) -> Result<Option<u128>>,
    ) -> Result<u128> {
        let mut untouched: Vec<&Column> = Vec::new();
        let mut touched_bytes = 0u128;
        for (pos, (name, col)) in self.frame.names().iter().zip(self.frame.columns()).enumerate() {
            match touched_upper(pos, name, col)? {
                Some(bytes) => touched_bytes = touched_bytes.checked_add(bytes).ok_or_else(growth_overflow)?,
                None => untouched.push(col),
            }
        }
        let lead_cols = self.lead.iter().flat_map(super::lead::Lead::columns);
        let mut total = volas_core::distinct_column_bytes(
            untouched.into_iter().chain(lead_cols),
            Column::allocated_bytes,
        )
        .checked_add(touched_bytes)
        .and_then(|v| v.checked_add(idx_upper))
        .and_then(|v| v.checked_add(src_upper))
        .ok_or_else(growth_overflow)?;
        if let Some(lead) = &self.lead {
            total = total.checked_add(lead.metadata_bytes()).ok_or_else(growth_overflow)?;
        }
        for meta in self.computed.values() {
            total = total.checked_add(meta.retained_bytes()).ok_or_else(growth_overflow)?;
        }
        Ok(total)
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
        if rows.height() == 0 {
            // Still validate schema/index compatibility on empty appends.
            budget.transient(|scope| self.frame.append_in_window(rows, from, shown, scope))?;
            self.sync_reservation(budget)?;
            return Ok(());
        }
        let prev_height = self.frame.height();
        let (admitted_rows, leads, plan) = budget.transient(|scope| {
            self.frame.plan_append_in_window(rows, from, shown, scope)
        })?;
        let compact = plan.compact_from();
        let added = plan.appended();
        let replaced_last = plan.replaces();
        let last_changed = replaced_last
            && prev_height > 0
            && self.incoming_last_row_changes(&admitted_rows, leads);
        let kept_height = prev_height - compact;
        let new_height = kept_height
            .checked_add(added)
            .ok_or_else(|| VolasError::Overflow("frame height overflow on append".into()))?;
        super::WindowState::admit_origin(self.origin + compact, new_height, self.has_computed())?;
        let drop_bound_keep = self
            .window()
            .filter(|w| new_height >= w.drop_bound())
            .map(|w| w.capacity());

        if compact > 0 || drop_bound_keep.is_some() {
            let candidate = budget.transient(|scope| -> Result<Self> {
                if let std::borrow::Cow::Owned(ref owned) = admitted_rows {
                    scope.charge_persistent(owned.height(), owned.allocated_bytes(), "lossless append conversion")?;
                }
                let mut candidate = self.clone_untracked_in(scope)?;
                if compact > 0 {
                    candidate.compact_to_untracked(kept_height, scope)?;
                }
                let mut prepared_source = candidate.prepare_source_append(added, last_changed)?;
                candidate.source.reserve_append(&mut prepared_source, scope)?;
                let prepared_frame =
                    candidate.frame.prepare_row_append(&admitted_rows, leads, &plan, scope)?;
                candidate
                    .frame
                    .commit_prepared_rows(&admitted_rows, leads, plan, prepared_frame);
                candidate.commit_source_append(prepared_source);
                if last_changed {
                    candidate
                        .invalidate_cached_suffix(candidate.origin + kept_height - 1, StaleCause::Append);
                } else if replaced_last && kept_height > 0 && added == 0 {
                    candidate.revisit_computed_forming_row();
                } else {
                    candidate.note_append();
                }
                candidate.observe_warmup(scope);
                if let Some(keep) = drop_bound_keep {
                    candidate.compact_to_untracked(keep, scope)?;
                }
                candidate.observe_warmup(scope);
                Ok(candidate)
            })?;
            drop(admitted_rows);
            return self.commit_staged_candidate(candidate, budget);
        }

        let upper_after = self.estimate_append_retained_upper(
            added,
            replaced_last,
            Some((&admitted_rows, leads)),
            None,
            None,
        )?;
        self.with_atomic_reservation_for(budget, new_height, upper_after, "column growth", |this, budget| {
            let (prepared_source, prepared_frame) = budget.transient(|scope| -> Result<_> {
                if let std::borrow::Cow::Owned(ref owned) = admitted_rows {
                    scope.charge_persistent(owned.height(), owned.allocated_bytes(), "lossless append conversion")?;
                }
                let mut prepared_source = this.prepare_source_append(added, last_changed)?;
                this.source.reserve_append(&mut prepared_source, scope)?;
                let prepared_frame =
                    this.frame.prepare_row_append(&admitted_rows, leads, &plan, scope)?;
                Ok((prepared_source, prepared_frame))
            })?;
            this.frame
                .commit_prepared_rows(&admitted_rows, leads, plan, prepared_frame);
            this.commit_source_append(prepared_source);
            if last_changed {
                this.invalidate_cached_suffix(this.origin + prev_height - 1, StaleCause::Append);
            } else if replaced_last && prev_height > 0 && added == 0 {
                this.revisit_computed_forming_row();
            } else {
                this.note_append();
            }
            Ok(())
        })?;
        drop(admitted_rows);
        self.observe_warmup(budget);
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
        self.check_data_rows(rows)?;
        if self.has_retained_inputs() {
            for (name, col) in rows.names().iter().zip(rows.columns()) {
                self.check_lead_values(name, col, 0, col.len())?;
            }
        }
        if rows.height() == 0 {
            return self.append_rows(rows, budget);
        }
        let prev_height = self.frame.height();
        if !replaces_forming || prev_height == 0 {
            return self.append_rows(rows, budget);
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

        let (ops, first_converted, last_changed, tail_slice) =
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
                    Some(rows.slice_rows_in_budget(1, rows.height(), SliceMode::ReadOnly, scope)?)
                } else {
                    None
                };
                Ok((ops, first_converted, last_changed, tail_slice))
            })?;
        let tail_plan = if let Some(ref tail) = tail_slice {
            let (from, shown) = (self.retained_start(), self.logical_range().0);
            Some(budget.transient(|scope| {
                self.frame.plan_append_in_window(tail, from, shown, scope)
            })?)
        } else {
            None
        };
        let compact = tail_plan.as_ref().map_or(0, |(_, _, p)| p.compact_from());
        let actual_added = tail_plan.as_ref().map_or(0, |(_, _, p)| p.appended());
        if compact == 0 && !last_changed && actual_added == 0 {
            self.sync_reservation(budget)?;
            return Ok(());
        }
        let kept_height = prev_height - compact;
        let new_height = kept_height
            .checked_add(actual_added)
            .ok_or_else(|| VolasError::Overflow("frame height overflow on folded append".into()))?;
        super::WindowState::admit_origin(self.origin + compact, new_height, self.has_computed())?;
        let drop_bound_keep = self
            .window()
            .filter(|w| new_height >= w.drop_bound())
            .map(|w| w.capacity());
        let upper_after = if compact == 0 && drop_bound_keep.is_none() {
            let incoming_tail = tail_plan
                .as_ref()
                .map(|(admitted_tail, leads, _)| (admitted_tail.as_ref(), *leads));
            self.estimate_append_retained_upper(
                actual_added,
                last_changed,
                incoming_tail,
                last_changed.then_some(ops.as_slice()),
                last_changed.then_some(first_converted.as_ref()),
            )?
        } else {
            0
        };

        struct GrowthGuard<'a>(&'a mut DataFrame, bool);
        impl Drop for GrowthGuard<'_> {
            fn drop(&mut self) {
                if self.1 {
                    self.0.finish_growth();
                }
            }
        }

        let commit_folded = |target: &mut LiveFrame,
                             scope: &mut volas_core::BudgetScope<'_>,
                             target_last: usize|
         -> Result<()> {
            let mut prepared_source = target.prepare_source_append(actual_added, last_changed)?;
            target
                .source
                .reserve_append(&mut prepared_source, scope)?;

            let prepared_tail = if let Some((admitted_tail, leads, plan)) = tail_plan {
                let prepared_frame =
                    target
                        .frame
                        .prepare_row_append(&admitted_tail, leads, &plan, scope)?;
                Some((admitted_tail, leads, plan, prepared_frame))
            } else {
                None
            };

            let mut guard = GrowthGuard(&mut target.frame, prepared_tail.is_some());
            if last_changed {
                let fold_values = || {
                    ops.iter()
                        .map(|&(_, from, _)| first_converted.columns()[from].fold_value_at(0))
                };
                let mut mat =
                    volas_core::MaterializationPlan::new("column write bytes", guard.0.height());
                let writes = volas_core::dataframe::FoldTargetPlan::new(
                    guard.0,
                    &ops,
                    fold_values(),
                    &mut mat,
                )?;
                let mut admitted = mat.admit(scope)?;
                let target_fold = writes.reserve(guard.0, &ops, &mut admitted)?;
                // Infallible commit phase: every fallible check and reservation has succeeded.
                target_fold.land(fold_values());
                admitted.finish();
            }
            guard.1 = false;
            if let Some((admitted_tail, leads, plan, prepared_frame)) = prepared_tail {
                guard
                    .0
                    .commit_prepared_rows(&admitted_tail, leads, plan, prepared_frame);
            }
            drop(guard);

            target.commit_source_append(prepared_source);
            if last_changed {
                target.invalidate_cached_suffix(target.origin + target_last, StaleCause::Append);
            } else {
                target.note_append();
            }
            Ok(())
        };

        if compact > 0 || drop_bound_keep.is_some() {
            let candidate = budget.transient(|scope| -> Result<Self> {
                let mut candidate = self.clone_untracked_in(scope)?;
                if compact > 0 {
                    candidate.compact_to_untracked(kept_height, scope)?;
                }
                commit_folded(&mut candidate, scope, kept_height - 1)?;
                candidate.observe_warmup(scope);
                if let Some(keep) = drop_bound_keep {
                    candidate.compact_to_untracked(keep, scope)?;
                }
                candidate.observe_warmup(scope);
                Ok(candidate)
            })?;
            drop((tail_slice, first_converted));
            return self.commit_staged_candidate(candidate, budget);
        }

        self.with_atomic_reservation_for(budget, new_height, upper_after, "column growth", |this, budget| {
            budget.transient(|scope| commit_folded(this, scope, last))
        })?;
        drop((tail_slice, first_converted));
        self.observe_warmup(budget);
        Ok(())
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
            if !super::computed::same_protected_prefix(
                &self.frame.columns()[pos],
                &col,
                preserved_prefix,
            ) {
                return Err(VolasError::Value(format!(
                    "column replacement changes the protected prefix of \"{name}\""
                )));
            }
            Some(pos)
        } else {
            None
        };
        let src_growth = source_growth_upper(self.source.allocated_bytes(), 1)?
            .saturating_sub(self.source.allocated_bytes());
        let upper_after = self
            .retained_bytes()
            .saturating_add(col.allocated_bytes())
            .saturating_add(src_growth)
            .saturating_add(256);
        self.with_atomic_reservation(budget, upper_after, "live frame", |this, budget| {
            if let Some(pos) = preserved_pos.or_else(|| this.frame.column_pos(name)) {
                budget.transient(|scope| {
                    this.replace_column_role(pos, name, Some(col), None, preserved_prefix, scope)
                })?;
                this.prune_window_declarations();
            } else {
                let new_height = col.len();
                let mut prepared = budget.transient(|scope| -> Result<_> {
                    if prev_height == 0 && new_height > 0 {
                        let mut p = this.prepare_source_append(new_height, false)?;
                        this.source.reserve_append(&mut p, scope)?;
                        Ok(Some(p))
                    } else {
                        Ok(None)
                    }
                })?;
                this.frame.set_column(name, col)?;
                if let Some(p) = prepared.take() {
                    this.commit_source_append(p);
                }
                this.refresh_first_computed();
            }
            Ok(())
        })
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
        let upper_after = self.estimate_cell_writes_retained_upper(&non_empty)?;
        self.with_atomic_reservation(budget, upper_after, "live frame", |this, budget| {
            budget.transient(|scope| -> Result<()> {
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
                        let total_cells: usize = non_empty.iter().map(|w| w.rows.len()).sum();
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
                                .rewrite(at, this.origin + this.frame.height(), scope)?,
                            this.prepare_cached_suffix_in(at, scope)?,
                        ))
                    })
                    .transpose()?;
                let next_lead = this.prepared_trimmed_lead(
                    |k| {
                        written_cols
                            .iter()
                            .any(|&c| this.frame.names().get(c).is_some_and(|n| n == k))
                    },
                    scope,
                )?;

                let batch = this.frame.check_writes(non_empty, scope)?;
                batch.land();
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
                Ok(())
            })?;
            this.prune_window_declarations();
            Ok(())
        })
    }
}

fn growth_overflow() -> VolasError {
    VolasError::Overflow("cannot reserve column growth: capacity overflow".into())
}

fn index_after_upper(index: &volas_core::Index, incoming: Option<&volas_core::Index>, old_len: usize, added: usize) -> Result<u128> {
    let cur = index.allocated_bytes();
    if added == 0 {
        return Ok(match index.kind() {
            volas_core::IndexKind::Int64(_) | volas_core::IndexKind::Datetime(_, _) => {
                cur.max(4 * std::mem::size_of::<i64>() as u128)
            }
            _ => cur,
        });
    }
    let new_len = old_len.checked_add(added).ok_or_else(growth_overflow)?;
    match index.kind() {
        volas_core::IndexKind::Range { .. }
            if index.is_unlabelled() && incoming.is_none_or(volas_core::Index::is_unlabelled) =>
        {
            Ok(0)
        }
        volas_core::IndexKind::Range { .. } | volas_core::IndexKind::IntRange(_) => {
            (volas_core::materialization::growth_capacity(old_len, new_len).max(4) as u128)
                .checked_mul(std::mem::size_of::<i64>() as u128)
                .and_then(|v| v.checked_add(volas_core::BUFFER_OWNER_BYTES))
                .ok_or_else(growth_overflow)
        }
        volas_core::IndexKind::Int64(_) | volas_core::IndexKind::Datetime(_, _) => {
            let elem = std::mem::size_of::<i64>() as u128;
            let cur_cap = usize::try_from(cur / elem).unwrap_or(usize::MAX);
            let grow_cap = volas_core::materialization::growth_capacity(cur_cap.min(new_len.saturating_sub(1)), new_len).max(4);
            let grown = (grow_cap as u128)
                .checked_mul(elem)
                .and_then(|v| v.checked_add(volas_core::BUFFER_OWNER_BYTES))
                .ok_or_else(growth_overflow)?;
            Ok(cur.max(grown))
        }
        volas_core::IndexKind::Str(_) => {
            let off_old = old_len.checked_add(1).ok_or_else(growth_overflow)?;
            let off_new = new_len.checked_add(1).ok_or_else(growth_overflow)?;
            let off_cap = volas_core::materialization::growth_capacity(off_old, off_new).max(4);
            let offsets = (off_cap as u128)
                .checked_mul(std::mem::size_of::<i64>() as u128)
                .ok_or_else(growth_overflow)?;
            cur.checked_mul(2)
                .and_then(|v| v.checked_add(incoming.map_or(0, volas_core::Index::allocated_bytes)))
                .and_then(|v| v.checked_add(offsets))
                .and_then(|v| v.checked_add(8))
                .ok_or_else(growth_overflow)
        }
    }
}

fn source_growth_upper(cur_src: u128, added: usize) -> Result<u128> {
    if added == 0 {
        return Ok(cur_src);
    }
    let span_bytes = (std::mem::size_of::<std::ops::Range<usize>>() + std::mem::size_of::<u64>()) as u128;
    let header = (std::mem::size_of::<Vec<u8>>() + 2 * std::mem::size_of::<usize>()) as u128;
    cur_src
        .checked_mul(2)
        .and_then(|v| v.checked_add(4 * span_bytes))
        .and_then(|v| v.checked_add(header))
        .ok_or_else(growth_overflow)
}
