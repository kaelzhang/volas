//! Live mutations on [`LiveFrame`]: row appends, folded time-frame appends,
//! data-column writes, cell writes, projections, and column drops.

use std::borrow::Cow;
use std::sync::Arc;

use volas_core::index::RowStride;
use volas_core::{
    CellWrite, Column, CombineOp, DataFrame, Lifetime, MaterializationPlan, MemoryBudget, Result,
    SliceMode, ValueConflict, VolasError,
};

use super::{LiveFrame, STALE_BY_APPEND, STALE_BY_WRITE};

impl LiveFrame {
    /// Return a pure tabular view of this frame's data columns only (borrowed when
    /// no computed columns are cached).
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
    pub fn data_slice(&self, start: usize, end: usize) -> Result<DataFrame> {
        let data = self.data_frame()?;
        data.slice_rows(start, end, SliceMode::ReadOnly)
    }

    /// Gather non-computed columns at arbitrary row `positions` as a fresh tabular
    /// [`DataFrame`].
    pub fn take_data(&self, positions: &[usize]) -> Result<DataFrame> {
        let data = self.data_frame()?;
        data.take(positions)
    }

    /// Gather non-computed columns at `stride` positions as a fresh tabular
    /// [`DataFrame`].
    pub fn take_data_stride(&self, stride: RowStride) -> Result<DataFrame> {
        let data = self.data_frame()?;
        data.take_data_stride(stride)
    }

    /// Project `names` over rows `[start, end)` as a fresh tabular [`DataFrame`].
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
        let surviving_computed: volas_core::SeededHashMap<Arc<str>, super::ComputedMeta> = keep
            .iter()
            .filter_map(|n| {
                self.computed.get_key_value(n.as_str()).filter(|(_, meta)| {
                    crate::exec_resume::history::inputs_present(&meta.directive, &next_frame)
                })
            })
            .map(|(key, meta)| Ok((Arc::clone(key), meta.forked(self.origin)?)))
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
        };
        next.replace_computed(surviving_computed);
        next.refresh_first_computed();
        let mut budget = MemoryBudget::host_default();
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
    pub fn check_data_rows(&self, rows: &DataFrame) -> Result<()> {
        let cached: Vec<String> = rows.names().iter().filter(|n| self.is_computed(n)).cloned().collect();
        if cached.is_empty() { return Ok(()); }
        let data: Vec<String> = self.frame.names().iter().filter(|n| !self.is_computed(n)).cloned().collect();
        Err(VolasError::value_conflict(ValueConflict::AppendIncludesCachedDirectiveColumns { cached, data }))
    }

    /// Append `rows` to this live frame, respecting bounded-window label retention,
    /// advancing source generations, and marking cached directive columns stale.
    pub fn append_rows(&mut self, rows: &DataFrame) -> Result<()> {
        self.append_rows_in(rows, &mut MemoryBudget::host_default())
    }

    pub(crate) fn append_rows_in(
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
            self.frame.append_in_window(rows, from, shown, budget)?;
            return Ok(());
        }
        let (prep_bytes, before_drop) = {
            let mut scope = budget.scope();
            let before_prep = scope.committed();
            let prev_height = self.frame.height();
            let (admitted_rows, leads, plan) =
                self.frame.plan_append_in_window(rows, from, shown, &mut scope)?;
            let prep_bytes = scope.committed().saturating_sub(before_prep);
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

            let commit_into = |target: &mut LiveFrame,
                               budget: &mut MemoryBudget,
                               base_height: usize|
             -> Result<()> {
                let mut prepared_source = target.prepare_source_append(added, last_changed)?;
                target
                    .source
                    .reserve_append(&mut prepared_source, budget)?;
                let prepared_frame =
                    target
                        .frame
                        .prepare_row_append(&admitted_rows, leads, &plan, budget)?;
                target
                    .frame
                    .commit_prepared_rows(&admitted_rows, leads, plan, prepared_frame);
                target.commit_source_append(prepared_source);
                if last_changed {
                    target.invalidate_cached_suffix(target.origin + base_height - 1, STALE_BY_APPEND);
                } else if replaced_last && base_height > 0 && added == 0 {
                    target.revisit_computed_forming_row();
                } else if !target.is_stale_by_write() || !target.has_stale_computed() {
                    target.stale_by = STALE_BY_APPEND;
                }
                Ok(())
            };

            if compact > 0 {
                let mut candidate = self.try_clone_in(&mut scope)?;
                candidate.compact_to(kept_height, &mut scope)?;
                commit_into(&mut candidate, &mut scope, kept_height)?;
                *self = candidate;
            } else {
                commit_into(self, &mut scope, prev_height)?;
            }
            (prep_bytes, scope.committed())
        };
        let growth = before_drop
            .saturating_sub(budget.committed())
            .saturating_sub(prep_bytes);
        if growth > 0 {
            budget.charge_persistent(self.frame.height(), growth, "live append")?;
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

    /// Publish folded coarse rows from a [`volas_time::FormingBar`] onto this live
    /// frame: when `replaces_forming` is true, `rows[0]` replaces this frame's last
    /// row (data columns only) and `rows[1..]` are appended; otherwise all `rows`
    /// are appended.
    pub fn append_folded(&mut self, rows: &DataFrame, replaces_forming: bool) -> Result<()> {
        let mut budget = MemoryBudget::host_default();
        self.append_folded_in(rows, replaces_forming, &mut budget)
    }

    pub fn append_folded_in(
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
            return Ok(());
        }
        let prev_height = self.frame.height();
        if !replaces_forming || prev_height == 0 {
            return self.append_rows_in(rows, budget);
        }

        let last = prev_height - 1;
        let Some((prep_bytes, before_drop)) = ({
            let mut scope = budget.scope();
            let before_prep = scope.committed();
            let first_row = if rows.height() == 1 {
                Cow::Borrowed(rows)
            } else {
                Cow::Owned(rows.slice_rows_in_budget(0, 1, SliceMode::ReadOnly, &mut scope)?)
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
                        let mut admitted = mat.admit(&mut scope)?;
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
                Some(rows.slice_rows_in_budget(1, rows.height(), SliceMode::ReadOnly, &mut scope)?)
            } else {
                None
            };
            let tail_plan = if let Some(ref tail) = tail_slice {
                let (from, shown) = (self.retained_start(), self.logical_range().0);
                Some(self.frame.plan_append_in_window(tail, from, shown, &mut scope)?)
            } else {
                None
            };
            let prep_bytes = scope.committed().saturating_sub(before_prep);
            let compact = tail_plan.as_ref().map_or(0, |(_, _, p)| p.compact_from());
            let actual_added = tail_plan.as_ref().map_or(0, |(_, _, p)| p.appended());
            if compact == 0 && !last_changed && actual_added == 0 {
                None
            } else {
                let kept_height = prev_height - compact;
                let new_height = kept_height
                    .checked_add(actual_added)
                    .ok_or_else(|| VolasError::Overflow("frame height overflow on folded append".into()))?;
                super::WindowState::admit_origin(self.origin + compact, new_height, self.has_computed())?;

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
                        target.invalidate_cached_suffix(target.origin + target_last, STALE_BY_APPEND);
                    } else if !target.is_stale_by_write() || !target.has_stale_computed() {
                        target.stale_by = STALE_BY_APPEND;
                    }
                    Ok(())
                };

                if compact > 0 {
                    let mut candidate = self.try_clone_in(&mut scope)?;
                    candidate.compact_to(kept_height, &mut scope)?;
                    commit_folded(&mut candidate, &mut scope, kept_height - 1)?;
                    *self = candidate;
                } else {
                    commit_folded(self, &mut scope, last)?;
                }
                Some((prep_bytes, scope.committed()))
            }
        }) else {
            return Ok(());
        };
        let growth = before_drop
            .saturating_sub(budget.committed())
            .saturating_sub(prep_bytes);
        if growth > 0 {
            budget.charge_persistent(self.frame.height(), growth, "live folded append")?;
        }
        Ok(())
    }

    /// Add or replace a data column on this live frame, preserving any valid prefix
    /// up to `preserved_prefix` rows, removing computed status if `name` was cached,
    /// and marking surviving computed columns stale from the first changed row.
    pub fn set_data_column(
        &mut self,
        name: &str,
        col: Column,
        preserved_prefix: usize,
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
            self.replace_column_role(pos, name, Some(col), None, preserved_prefix, &mut MemoryBudget::host_default())?;
            self.prune_window_declarations();
            return Ok(());
        }
        if let Some(pos) = self.frame.column_pos(name) {
            self.replace_column_role(pos, name, Some(col), None, preserved_prefix, &mut MemoryBudget::host_default())?;
            self.prune_window_declarations();
            Ok(())
        } else {
            let new_height = col.len();
            let mut prepared = if prev_height == 0 && new_height > 0 {
                let mut p = self.prepare_source_append(new_height, false)?;
                self.source
                    .reserve_append(&mut p, &mut MemoryBudget::host_default())?;
                Some(p)
            } else {
                None
            };
            self.frame.set_column(name, col)?;
            if let Some(p) = prepared.take() {
                self.commit_source_append(p);
            }
            self.refresh_first_computed();
            Ok(())
        }
    }

    /// Whether `writes` may change row `row` of this frame's data columns (writing
    /// any cell of `row`, or writing a cached directive column which turns it into data).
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
    pub fn preview_data_row_after(&self, writes: &[CellWrite], row: usize) -> Result<DataFrame> {
        let width = self.frame.width();
        let mut written_col = vec![false; width];
        let mut overrides: Vec<Option<Column>> = vec![None; width];
        let mut budget = MemoryBudget::host_default();

        for w in writes {
            if w.rows.is_empty() {
                continue;
            }
            let converted = self.validate_cell_write(w, &mut budget)?;
            written_col[w.col] = true;
            if let Some(pos) = w.rows.iter().rposition(|&r| r == row) {
                let src_idx = if converted.len() == 1 { 0 } else { pos };
                overrides[w.col] = Some(converted.slice(src_idx, src_idx + 1)?);
            }
        }

        let base = self.frame.slice_rows(row, row + 1, SliceMode::ReadOnly)?;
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
    pub fn apply_cell_writes(
        &mut self,
        writes: Vec<CellWrite>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let non_empty: Vec<CellWrite> = writes.into_iter().filter(|w| !w.rows.is_empty()).collect();
        if non_empty.is_empty() {
            return Ok(());
        }
        let mut scope = budget.scope();
        let earliest_changed: Option<usize> = {
            let mut conv_scope = scope.scope();
            let mut touches_computed = false;
            let mut converted_writes: Vec<(usize, Column)> = Vec::with_capacity(non_empty.len());
            for w in &non_empty {
                let converted = self.validate_cell_write(w, &mut conv_scope)?;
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
                Some(self.origin)
            } else {
                // Find the net last write per (col, row) and take the earliest row that actually changed.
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
                last_write
                    .into_iter()
                    .filter_map(|((col_idx, row), (wi, src_idx))| {
                        let old_col = &self.frame.columns()[col_idx];
                        let new_col = &converted_writes[wi].1;
                        (!super::computed::same_cell(old_col, row, new_col, src_idx))
                            .then_some(self.origin + row)
                    })
                    .min()
            }
        };

        let written_cols: Vec<usize> = non_empty.iter().map(|w| w.col).collect();
        let changed = earliest_changed
            .map(|at| {
                Ok::<_, VolasError>((
                    at,
                    self.source
                        .rewrite(at, self.origin + self.frame.height(), &mut scope)?,
                    self.prepare_cached_suffix_in(at, &mut scope)?,
                ))
            })
            .transpose()?;
        let next_lead = self.prepared_trimmed_lead(
            |k| {
                written_cols
                    .iter()
                    .any(|&c| self.frame.names().get(c).is_some_and(|n| n == k))
            },
            &mut scope,
        )?;

        let batch = self.frame.check_writes(non_empty, &mut scope)?;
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
            self.invalidate_cached_suffix(at, STALE_BY_WRITE);
        }
        scope.commit();
        self.prune_window_declarations();
        Ok(())
    }
}

#[cfg(test)]
mod mutate_tests {
    use super::*;
    use volas_core::{IndicatorOptions, MemoryBudget};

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
        let err = live
            .append_folded_in(&incoming, true, &mut tight)
            .expect_err("tight budget must refuse tail append");
        assert!(
            matches!(err, VolasError::Memory(_)),
            "unexpected error: {err:?}"
        );
        assert_eq!(live.frame().height(), 4);
        assert_eq!(live.frame().column("close").unwrap().get_f64(3), 8.0);
    }

    #[test]
    fn set_data_column_rejects_mismatched_length_without_panic_or_mutation() {
        let base = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(vec![2.0, 4.0, 6.0, 8.0])],
            None,
        )
        .unwrap();
        let mut live = LiveFrame::new(base).unwrap();
        // Matching prefix forces cell comparison past the short column's length if unchecked.
        let err = live
            .set_data_column("close", Column::f64(vec![2.0, 4.0]), 0)
            .expect_err("short data column must be rejected");
        assert!(
            matches!(err, VolasError::Shape(_)),
            "expected Shape, got {err:?}"
        );
        assert_eq!(live.frame().column("close").unwrap().get_f64(3), 8.0);

        let ast = (*crate::parse("ema:3").unwrap()).clone();
        live.install_computed(
            "ema:3",
            ast,
            IndicatorOptions::default(),
            &mut MemoryBudget::host_default(),
        )
        .unwrap();
        assert!(live.is_computed("ema:3"));
        let err = live
            .set_data_column("ema:3", Column::f64(vec![1.0, 2.0]), 0)
            .expect_err("short replacement of computed column must be rejected");
        assert!(
            matches!(err, VolasError::Shape(_)),
            "expected Shape, got {err:?}"
        );
        assert!(live.is_computed("ema:3"));
    }

    #[test]
    fn append_folded_in_without_replace_respects_caller_budget() {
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
        let incoming_idx =
            volas_core::Index::new(None, volas_core::IndexKind::Int64(vec![4, 5].into())).unwrap();
        let incoming = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(vec![10.0, 12.0])],
            Some(incoming_idx),
        )
        .unwrap();
        let mut tight = MemoryBudget::with_cap(Some(1));
        let err = live
            .append_folded_in(&incoming, false, &mut tight)
            .expect_err("tight budget must refuse non-replacing folded append");
        assert!(
            matches!(err, VolasError::Memory(_)),
            "expected Memory error, got {err:?}"
        );
        assert_eq!(live.frame().height(), 4);
    }

    #[test]
    fn apply_cell_writes_respects_caller_budget() {
        let base = DataFrame::new(
            vec!["tag".into()],
            vec![Column::str(vec!["alpha".to_string(); 512])],
            None,
        )
        .unwrap();
        let mut live = LiveFrame::new(base).unwrap();
        // Large enough for source-generation metadata, far smaller than the rebuilt string column.
        let mut tight = MemoryBudget::with_cap(Some(512));
        let err = live
            .apply_cell_writes(
                vec![CellWrite {
                    col: 0,
                    rows: vec![0],
                    values: Column::str(vec!["beta".to_string()]),
                }],
                &mut tight,
            )
            .expect_err("tight budget must refuse cell write allocation");
        assert!(
            matches!(err, VolasError::Memory(_)),
            "expected Memory error, got {err:?}"
        );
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
            .append_rows_in(&incoming, &mut tight)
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
        let mut probe = live.try_clone().unwrap();
        probe.append_folded_in(&same_dtype, true, &mut measure).unwrap();
        let cap = (measure.committed() as u64).saturating_add(4096);
        let mut tight = MemoryBudget::with_cap(Some(cap));
        let err = live
            .append_folded_in(&incoming, true, &mut tight)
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
