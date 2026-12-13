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
    pub fn drop_columns(&self, names: &[String]) -> Result<Self> {
        let mut dropped = vec![false; self.frame.width()];
        for name in names {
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
        let next_frame = self.frame.select(&keep)?;
        let mut budget = MemoryBudget::host_default();
        let surviving_computed: volas_core::SeededHashMap<Arc<str>, super::ComputedMeta> = keep
            .iter()
            .filter_map(|n| {
                self.computed.get_key_value(n.as_str()).filter(|(_, meta)| {
                    crate::exec_resume::history::inputs_present(&meta.directive, &next_frame)
                })
            })
            .map(|(key, meta)| Ok((Arc::clone(key), meta.forked_in(self.origin, &mut budget)?)))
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
            last_owned_state_bytes: 0,
        };
        next.replace_computed(surviving_computed);
        next.refresh_first_computed();
        if !next.computed.is_empty() {
            next.lead = self.lead.as_ref().map(|l| l.over(&next));
            next.retrim_lead(&mut budget)?;
        }
        next.source = self.source_for_selection(
            &next.computed,
            next.origin,
            next.frame.height(),
            next.lead_rows(),
            &mut budget,
        )?;
        next.prune_window_declarations();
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
        candidate.last_owned_state_bytes = new_owned;
        *self = candidate;
        Ok(())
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
                    scope.charge_persistent(owned.height(), owned.storage_bytes(), "lossless append conversion")?;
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

        let (prepared_source, prepared_frame) = budget.transient(|scope| -> Result<_> {
            if let std::borrow::Cow::Owned(ref owned) = admitted_rows {
                scope.charge_persistent(owned.height(), owned.storage_bytes(), "lossless append conversion")?;
            }
            let mut prepared_source = self.prepare_source_append(added, last_changed)?;
            self.source.reserve_append(&mut prepared_source, scope)?;
            let prepared_frame =
                self.frame.prepare_row_append(&admitted_rows, leads, &plan, scope)?;
            Ok((prepared_source, prepared_frame))
        })?;
        let upper_after = self
            .retained_bytes()
            .saturating_add(admitted_rows.storage_bytes())
            .saturating_add(volas_core::index_storage_bytes(admitted_rows.index()))
            .saturating_add(128);
        self.try_resize_reservation(
            budget,
            usize::try_from(upper_after).unwrap_or(usize::MAX),
            "live frame",
        )?;
        self.frame
            .commit_prepared_rows(&admitted_rows, leads, plan, prepared_frame);
        self.commit_source_append(prepared_source);
        if last_changed {
            self.invalidate_cached_suffix(self.origin + prev_height - 1, StaleCause::Append);
        } else if replaced_last && prev_height > 0 && added == 0 {
            self.revisit_computed_forming_row();
        } else {
            self.note_append();
        }
        drop(admitted_rows);
        self.commit_reservation(budget, usize::try_from(self.retained_bytes()).unwrap_or(usize::MAX));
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
    /// Commits the signed net change in resident bytes to `budget`.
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

        let prev_tracked = self.reservation.is_tracked_by(budget);
        let prev_bytes = self.reservation.bytes();
        let upper_after = self
            .retained_bytes()
            .saturating_add(self.frame.storage_bytes())
            .saturating_add(volas_core::index_storage_bytes(self.frame.index()))
            .saturating_add(first_converted.storage_bytes())
            .saturating_add(tail_slice.as_ref().map_or(0, DataFrame::storage_bytes))
            .saturating_add(
                tail_slice
                    .as_ref()
                    .map_or(0, |t| volas_core::index_storage_bytes(t.index())),
            )
            .saturating_add(128);
        self.try_resize_reservation(
            budget,
            usize::try_from(upper_after).unwrap_or(usize::MAX),
            "live frame",
        )?;
        if let Err(err) = budget.transient(|scope| commit_folded(self, scope, last)) {
            if !prev_tracked {
                self.reservation.release();
            } else {
                self.reservation.shrink_to(prev_bytes);
            }
            return Err(err);
        }
        drop((tail_slice, first_converted));
        self.commit_reservation(budget, usize::try_from(self.retained_bytes()).unwrap_or(usize::MAX));
        self.observe_warmup(budget);
        Ok(())
    }

    /// Add or replace a data column on this live frame, preserving any valid prefix
    /// up to `preserved_prefix` rows, removing computed status if `name` was cached,
    /// and marking surviving computed columns stale from the first changed row.
    #[doc(hidden)]
    pub fn set_data_column(
        &mut self,
        name: &str,
        col: Column,
        preserved_prefix: usize,
    ) -> Result<()> {
        self.set_data_column_in(name, col, preserved_prefix, &mut MemoryBudget::host_default())
    }

    pub(super) fn set_data_column_in(
        &mut self,
        name: &str,
        col: Column,
        preserved_prefix: usize,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let prev_height = self.frame.height();
        if preserved_prefix > 0 {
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
            budget.transient(|scope| {
                self.replace_column_role(pos, name, Some(col), None, preserved_prefix, scope)
            })?;
            self.prune_window_declarations();
            self.sync_reservation(budget)?;
            return Ok(());
        }
        if let Some(pos) = self.frame.column_pos(name) {
            budget.transient(|scope| {
                self.replace_column_role(pos, name, Some(col), None, preserved_prefix, scope)
            })?;
            self.prune_window_declarations();
            self.sync_reservation(budget)?;
            Ok(())
        } else {
            let new_height = col.len();
            let mut prepared = budget.transient(|scope| -> Result<_> {
                if prev_height == 0 && new_height > 0 {
                    let mut p = self.prepare_source_append(new_height, false)?;
                    self.source.reserve_append(&mut p, scope)?;
                    Ok(Some(p))
                } else {
                    Ok(None)
                }
            })?;
            self.frame.set_column(name, col)?;
            if let Some(p) = prepared.take() {
                self.commit_source_append(p);
            }
            self.refresh_first_computed();
            self.sync_reservation(budget)?;
            Ok(())
        }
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
    pub fn preview_data_row_after(&self, writes: &[CellWrite], row: usize) -> Result<DataFrame> {
        self.preview_data_row_after_in(writes, row, &mut MemoryBudget::host_default())
    }

    pub(super) fn preview_data_row_after_in(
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
        budget.transient(|scope| -> Result<()> {
            let earliest_changed: Option<usize> = scope.transient(|conv_scope| -> Result<_> {
                let mut touches_computed = false;
                let mut converted_writes: Vec<(usize, Column)> = Vec::with_capacity(non_empty.len());
                for w in &non_empty {
                    let converted = self.validate_cell_write(w, conv_scope)?;
                    if let Some(name) = self.frame.names().get(w.col) {
                        if self.is_computed(name) {
                            touches_computed = true;
                        } else if self.has_retained_inputs() {
                            self.check_lead_values(name, &converted, 0, converted.len())?;
                        }
                    }
                    converted_writes.push((w.col, converted));
                }

                if touches_computed {
                    Ok(Some(self.origin))
                } else {
                    let total_cells: usize = non_empty.iter().map(|w| w.rows.len()).sum();
                    let mut last_write: volas_core::SeededHashMap<(usize, usize), (usize, usize)> =
                        volas_core::SeededHashMap::default();
                    for (wi, w) in non_empty.iter().enumerate() {
                        let single = converted_writes[wi].1.len() == 1;
                        for (pos, &row) in w.rows.iter().enumerate() {
                            if last_write.len() == last_write.capacity() {
                                let cap = last_write.capacity();
                                let target = if cap == 0 {
                                    total_cells.clamp(1, 1024)
                                } else {
                                    cap.saturating_mul(2).max(last_write.len() + 1).min(total_cells)
                                };
                                let mut peak =
                                    volas_core::hashmap_table_bytes::<(usize, usize), (usize, usize)>(cap);
                                if target > cap {
                                    peak = peak.saturating_add(
                                        volas_core::hashmap_table_bytes::<(usize, usize), (usize, usize)>(target),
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
                            let old_col = &self.frame.columns()[col_idx];
                            let new_col = &converted_writes[wi].1;
                            (!super::computed::same_cell(old_col, row, new_col, src_idx))
                                .then_some(self.origin + row)
                        })
                        .min())
                }
            })?;

            let written_cols: Vec<usize> = non_empty.iter().map(|w| w.col).collect();
            let changed = earliest_changed
                .map(|at| {
                    Ok::<_, VolasError>((
                        at,
                        self.source
                            .rewrite(at, self.origin + self.frame.height(), scope)?,
                        self.prepare_cached_suffix_in(at, scope)?,
                    ))
                })
                .transpose()?;
            let next_lead = self.prepared_trimmed_lead(
                |k| {
                    written_cols
                        .iter()
                        .any(|&c| self.frame.names().get(c).is_some_and(|n| n == k))
                },
                scope,
            )?;

            let batch = self.frame.check_writes(non_empty, scope)?;
            batch.land();
            for col in written_cols {
                self.remove_computed_role(col);
            }
            if let Some(lead) = next_lead {
                self.lead = lead;
            }
            if let Some((at, source, anchors)) = changed {
                self.source = source;
                self.install_kept_anchors(anchors);
                self.invalidate_cached_suffix(at, StaleCause::Write);
            }
            Ok(())
        })?;
        self.prune_window_declarations();
        self.sync_reservation(budget)?;
        Ok(())
    }
}

#[cfg(test)]
mod mutate_tests {
    use super::*;
    use volas_core::MemoryBudget;
    use volas_compute::IndicatorOptions;

    #[test]
    fn append_folded_tail_failure_leaves_last_row_unchanged() {
        let base_idx =
            volas_core::Index::new(None, volas_core::IndexKind::Int64(vec![0, 1, 2, 3].into()))
                .unwrap();
        let base = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(vec![2.0, 4.0, 6.0, 8.0])],
            Some(base_idx),
        )
        .unwrap();
        let mut live = LiveFrame::new(base.clone()).unwrap();
        // Keep a shared reference to the underlying column so tail append must allocate.
        let _shared = base;
        let incoming_idx = volas_core::Index::new(
            None,
            volas_core::IndexKind::Int64((3..104).collect::<Vec<i64>>().into()),
        )
        .unwrap();
        let mut incoming_vals = vec![99.0];
        incoming_vals.extend((0..100).map(|i| 100.0 + i as f64));
        let incoming = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(incoming_vals)],
            Some(incoming_idx),
        )
        .unwrap();
        // Enough budget for source history metadata, but not enough for the 100-row tail append.
        let mut tight = MemoryBudget::with_cap(Some(256));
        let err = live.append_folded(&incoming, true, &mut tight).expect_err("tight budget must refuse tail append");
        assert!(matches!(err, VolasError::Memory(_)), "unexpected error: {err:?}");
        assert_eq!(live.frame().height(), 4);
        assert_eq!(live.frame().column("close").unwrap().get_f64(3), 8.0);
    }

    #[test]
    fn set_data_column_rejects_mismatched_length_without_panic_or_mutation() {
        let base = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0, 4.0, 6.0, 8.0])], None).unwrap();
        let mut live = LiveFrame::new(base).unwrap();
        let err = live.set_data_column("close", Column::f64(vec![2.0, 4.0]), 0).expect_err("short data column must be rejected");
        assert!(matches!(err, VolasError::Shape(_)), "expected Shape, got {err:?}");
        assert_eq!(live.frame().column("close").unwrap().get_f64(3), 8.0);

        let ast = (*crate::parse("ema:3").unwrap()).clone();
        live.install_computed("ema:3", ast, IndicatorOptions::default(), &mut MemoryBudget::host_default()).unwrap();
        assert!(live.is_computed("ema:3"));
        let err = live.set_data_column("ema:3", Column::f64(vec![1.0, 2.0]), 0).expect_err("short replacement of computed column must be rejected");
        assert!(matches!(err, VolasError::Shape(_)), "expected Shape, got {err:?}");
        assert!(live.is_computed("ema:3"));
    }

    #[test]
    fn append_folded_in_without_replace_respects_caller_budget() {
        let base_idx = volas_core::Index::new(None, volas_core::IndexKind::Int64(vec![0, 1, 2, 3].into())).unwrap();
        let base = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0, 4.0, 6.0, 8.0])], Some(base_idx)).unwrap();
        let mut live = LiveFrame::new(base).unwrap();
        let incoming_idx = volas_core::Index::new(None, volas_core::IndexKind::Int64(vec![4, 5].into())).unwrap();
        let incoming = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![10.0, 12.0])], Some(incoming_idx)).unwrap();
        let mut tight = MemoryBudget::with_cap(Some(1));
        let err = live.append_folded(&incoming, false, &mut tight).expect_err("tight budget must refuse non-replacing folded append");
        assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
        assert_eq!(live.frame().height(), 4);
    }

    #[test]
    fn apply_cell_writes_respects_caller_budget() {
        let base = DataFrame::new(vec!["tag".into()], vec![Column::str(vec!["alpha".to_string(); 512])], None).unwrap();
        let mut live = LiveFrame::new(base).unwrap();
        let mut tight = MemoryBudget::with_cap(Some(512));
        let err = live
            .apply_cell_writes(vec![CellWrite { col: 0, rows: vec![0], values: Column::str(vec!["beta".to_string()]) }], &mut tight)
            .expect_err("tight budget must refuse cell write allocation");
        assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
        assert_eq!(tight.committed(), 0);
        match live.frame().column("tag").unwrap().view() {
            volas_core::ColumnView::Str(s, _) => assert_eq!(s.get(0), "alpha"),
            other => panic!("expected Utf8 column, got {other:?}"),
        }
    }

    #[test]
    fn append_rows_in_enforces_budget_on_lossless_conversion() {
        let base = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0])],
            None,
        )
        .unwrap();
        let mut live = LiveFrame::new(base).unwrap();
        // 1024 i64 rows need 8192B for lossless i64->f64 conversion plus >=8224B to grow `close`.
        // A 10 KiB cap fits the column growth alone, so only charging conversion to `tight` refuses it.
        let incoming = DataFrame::new(
            vec!["close".into()],
            vec![Column::i64((10..1034).collect())],
            None,
        )
        .unwrap();
        let mut tight = MemoryBudget::with_cap(Some(10_240));
        let err = live
            .append_rows(&incoming, &mut tight)
            .expect_err("lossless conversion in append_rows_in must obey caller budget");
        assert!(
            matches!(err, VolasError::Memory(_)),
            "expected Memory error, got {err:?}"
        );
        assert_eq!(tight.committed(), 0, "refused append_rows_in must not leak budget");
        assert_eq!(live.frame().height(), 4, "frame height must stay unchanged");
        assert_eq!(live.frame().column("close").unwrap().get_f64(3), 4.0);
    }

    #[test]
    fn append_folded_in_enforces_budget_on_tail_lossless_conversion() {
        let base_idx =
            volas_core::Index::new(None, volas_core::IndexKind::Int64(vec![0, 1, 2, 3].into()))
                .unwrap();
        let base = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(vec![2.0, 4.0, 6.0, 8.0])],
            Some(base_idx),
        )
        .unwrap();
        let mut live = LiveFrame::new(base).unwrap();
        let incoming_idx = volas_core::Index::new(
            None,
            volas_core::IndexKind::Int64((3..1028).collect::<Vec<i64>>().into()),
        )
        .unwrap();
        let incoming = DataFrame::new(
            vec!["close".into()],
            vec![Column::i64((10..1035).collect())],
            Some(incoming_idx),
        )
        .unwrap();
        // Measure without conversion (same-dtype tail) to pick a cap that covers slicing + growth
        // but cannot cover an extra 8192B lossless i64->f64 conversion in plan_append_in_window.
        let same_dtype = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64((10..1035).map(|v| v as f64).collect())],
            Some(incoming.index().as_ref().clone()),
        )
        .unwrap();
        let mut measure = MemoryBudget::host_default();
        let mut probe = live.try_clone(&mut MemoryBudget::host_default()).unwrap();
        probe.append_folded(&same_dtype, true, &mut measure).unwrap();
        let cap = (measure.committed() as u64).saturating_add(4096);
        let mut tight = MemoryBudget::with_cap(Some(cap));
        let err = live
            .append_folded(&incoming, true, &mut tight)
            .expect_err("tail lossless conversion in append_folded_in must obey caller budget");
        assert!(
            matches!(err, VolasError::Memory(_)),
            "expected Memory error, got {err:?}"
        );
        assert_eq!(tight.committed(), 0, "refused append_folded_in must not leak budget");
        assert_eq!(live.frame().height(), 4, "frame height must stay unchanged");
        assert_eq!(live.frame().column("close").unwrap().get_f64(3), 8.0);
    }
}
