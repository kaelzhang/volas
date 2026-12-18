//! Rows entering a [`DataFrame`]: the one owner of "validate an incoming row set
//! against this frame", and the mutations that take admitted rows — appending them,
//! replacing the last row with one, and folding one into a time-frame forming row.
//!
//! Every such mutation runs in two phases. `admit_rows` checks the whole row
//! set first — no unknown column, an index the frame's index can take
//! ([`crate::Index::check_append`]), every value converted losslessly to the
//! frame's dtype ([`Column::convert_lossless`]) — and [`DataFrame::append`] then
//! decides every row's label before the first write. Only then is the frame written,
//! by steps that cannot fail on admitted rows. So a rejected row set leaves the frame
//! exactly as it was: columns, index, and validity.

use std::borrow::{Borrow, Cow};

use crate::column::fold::FoldValue;
use crate::column::Column;
use crate::error::{Result, VolasError};
use crate::index::{AppendMode, AppendPlan, IndexInput, RowPlan};
use crate::MemoryBudget;

use super::admit_prepare::{PreparedFrameIndex};
use super::DataFrame;

/// Rows admitted for a frame (`DataFrame::admit_rows`), with whether they carry its
/// leading columns in order — decided once, so the commit maps their columns
/// positionally without comparing the names again.
struct Admitted<'a, 'target> {
    rows: Cow<'a, DataFrame>,
    leads: bool,
    index: IndexInput<'target, 'a>,
}

impl DataFrame {
    /// Exact bytes charged when admitting this frame's storage to a fresh budget
    /// via [`DataFrame::admit_storage_in`].
    pub fn admit_storage_bytes(&self) -> u128 {
        use crate::column::ColumnView;
        use crate::materialization::vec_bytes;
        use crate::{Buffer, IndexKind, Validity};

        let mut total = vec_bytes::<Column>(self.columns.capacity())
            .saturating_add(self.schema_admit_bytes())
            .saturating_add(crate::index::SharedIndex::BYTES)
            .saturating_add(self.index.name_capacity());

        let index_bytes = match self.index.kind() {
            IndexKind::Range { .. } | IndexKind::IntRange(_) => 0,
            IndexKind::Int64(v) | IndexKind::Datetime(v, _) => {
                let b = v.allocated_bytes();
                if b > 0 { b.saturating_add(Buffer::<i64>::VEC_OWNER_BYTES as u128) } else { 0 }
            }
            IndexKind::Str(v) => {
                let b = v.allocated_bytes();
                let off_owner = if v.buffers().0.allocated_bytes() > 0 {
                    Buffer::<i64>::VEC_OWNER_BYTES as u128
                } else {
                    0
                };
                let data_owner = if v.buffers().1.allocated_bytes() > 0 {
                    Buffer::<u8>::VEC_OWNER_BYTES as u128
                } else {
                    0
                };
                b.saturating_add(off_owner).saturating_add(data_owner)
            }
        };
        total = total.saturating_add(index_bytes);

        let mut seen_data = crate::SeededHashSet::default();
        let mut seen_masks = crate::SeededHashSet::default();
        for col in &self.columns {
            let id = col.storage_identity();
            if seen_data.insert(id.data_key()) {
                let data_bytes = match col.view() {
                    ColumnView::F64(b, _) => {
                        let a = b.allocated_bytes();
                        if a > 0 { a.saturating_add(Buffer::<f64>::VEC_OWNER_BYTES as u128) } else { 0 }
                    }
                    ColumnView::F32(b, _) => {
                        let a = b.allocated_bytes();
                        if a > 0 { a.saturating_add(Buffer::<f32>::VEC_OWNER_BYTES as u128) } else { 0 }
                    }
                    ColumnView::I64(b, _) | ColumnView::Datetime(b, _) => {
                        let a = b.allocated_bytes();
                        if a > 0 { a.saturating_add(Buffer::<i64>::VEC_OWNER_BYTES as u128) } else { 0 }
                    }
                    ColumnView::I32(b, _) => {
                        let a = b.allocated_bytes();
                        if a > 0 { a.saturating_add(Buffer::<i32>::VEC_OWNER_BYTES as u128) } else { 0 }
                    }
                    ColumnView::Bool(b, _) => {
                        let a = b.allocated_bytes();
                        if a > 0 { a.saturating_add(Buffer::<bool>::VEC_OWNER_BYTES as u128) } else { 0 }
                    }
                    ColumnView::Str(b, _) => {
                        let a = b.allocated_bytes();
                        let off_owner = if b.buffers().0.allocated_bytes() > 0 {
                            Buffer::<i64>::VEC_OWNER_BYTES as u128
                        } else {
                            0
                        };
                        let data_owner = if b.buffers().1.allocated_bytes() > 0 {
                            Buffer::<u8>::VEC_OWNER_BYTES as u128
                        } else {
                            0
                        };
                        a.saturating_add(off_owner).saturating_add(data_owner)
                    }
                };
                total = total.saturating_add(data_bytes);
            }
            if let Some(mask_id) = id.validity_key() {
                if seen_masks.insert(mask_id) {
                    let mask_bytes = col.validity().allocated_bytes();
                    if mask_bytes > 0 {
                        total = total
                            .saturating_add(mask_bytes)
                            .saturating_add(Validity::OWNER_BYTES as u128);
                    }
                }
            }
        }
        total
    }

    /// Admit `rows` (`admit_rows`) and give them exactly this frame's columns,
    /// in this frame's order and dtypes: a column the rows lack becomes a missing
    /// cell of its dtype, the value an append pads it with. Borrowed when the rows
    /// already are exactly this frame's columns in order (the live bar), so the
    /// per-bar path allocates nothing.
    #[doc(hidden)]
    pub fn admit_data_rows_in_budget<'a>(
        &self,
        rows: &'a DataFrame,
        budget: &mut MemoryBudget,
    ) -> Result<Cow<'a, DataFrame>> {
        let mut scope = budget.scope();
        let admitted = self.admit_rows(rows, &mut scope)?;
        if admitted.leads && admitted.rows.width() == self.width() {
            scope.commit();
            return Ok(admitted.rows);
        }
        let rows = admitted.rows.as_ref();
        use crate::materialization::{utf8_buffer_bytes, vec_bytes};
        let pad_bytes = self
            .names
            .iter()
            .zip(&self.columns)
            .filter(|(name, _)| rows.column_pos(name).is_none())
            .fold(vec_bytes::<Column>(self.width()), |acc, (_, target)| {
                let col_bytes = match target.dtype() {
                    crate::DType::Utf8 => utf8_buffer_bytes(rows.height, 0),
                    dtype => crate::column::capacity::fixed_buffer_bytes(dtype, rows.height),
                };
                acc.saturating_add(col_bytes)
            });
        let mut batch = scope
            .workspace("padded frame bytes")
            .admit_batch(rows.height, pad_bytes)?;
        let mut columns = batch.take_vec(self.width(), "padded frame columns")?;
        for (name, target) in self.names.iter().zip(&self.columns) {
            let column = match rows.column_pos(name) {
                Some(pos) => rows.columns[pos].clone(),
                None => Column::na_of_in_batch(target.dtype(), rows.height, &mut batch)?,
            };
            columns.push_reserved(column);
        }
        drop(batch);
        let (columns, owner) = columns.into_parts();
        let mut out = self.same_schema(columns, rows.index.clone())?;
        out.columns_charge = crate::buffer::StorageCharge::owned(owner);
        out.admit_storage_in(&mut scope)?;
        scope.commit();
        Ok(Cow::Owned(out))
    }

    /// Admit `rows` for appending to (or replacing the last row of) this frame — the
    /// one validation of an incoming row set. `rows` must carry no column this frame
    /// lacks (a column it lacks is padded on append); its index must be one this
    /// frame's index can take ([`crate::Index::check_append`]); and each column is
    /// converted to this frame's dtype without changing a value ([`Column::convert_lossless`],
    /// lossless conversion rule — a lossy value raises). Returns the rows with this frame's dtypes,
    /// borrowed when nothing needed converting (the live single-bar path), and whether
    /// they lead with this frame's columns.
    fn admit_rows<'a, 't>(
        &'t self,
        rows: &'a DataFrame,
        budget: &mut MemoryBudget,
    ) -> Result<Admitted<'a, 't>> {
        let prefix = self.leads_with(rows);
        let (mut extra, mut convert) = (None, false);
        for (k, (name, col)) in rows.names.iter().zip(&rows.columns).enumerate() {
            let target = if prefix {
                Some(k)
            } else {
                self.name_to_idx.get().get(name).copied()
            };
            let Some(target) = target else {
                extra.get_or_insert(name);
                continue;
            };
            convert |= col.dtype() != self.columns[target].dtype();
        }
        if let Some(name) = extra {
            return Err(VolasError::Value(format!(
                "append: column {name:?} is not in the target frame — appended rows must \
                 not introduce a new column (a missing column is NA-padded; an extra one \
                 is rejected so data is never silently dropped)"
            )));
        }
        let index = self.index.admit_input(&rows.index)?;
        if !convert {
            return Ok(Admitted { rows: Cow::Borrowed(rows), leads: prefix, index });
        }
        let scope = budget.scope();
        use crate::materialization::{utf8_buffer_bytes, validity_bytes, vec_bytes};
        let convert_bytes = rows.names.iter().zip(&rows.columns).fold(
            vec_bytes::<Column>(rows.width()),
            |acc, (name, col)| {
                let target_dtype = self.columns[self.name_to_idx[name]].dtype();
                if col.dtype() == target_dtype {
                    return acc;
                }
                let val_bytes = match target_dtype {
                    crate::DType::Utf8 => utf8_buffer_bytes(rows.height, 0),
                    dtype => crate::column::capacity::fixed_buffer_bytes(dtype, rows.height),
                };
                let mask_bytes = if col.has_missing() && !col.validity().has_inline_missing_prefix() {
                    validity_bytes(rows.height)
                } else {
                    0
                };
                acc.saturating_add(val_bytes).saturating_add(mask_bytes)
            },
        );
        let mut batch = scope
            .workspace("converted row columns")
            .admit_batch(rows.height, convert_bytes)?;
        let mut columns = batch.take_vec(rows.width(), "converted row columns")?;
        for (name, col) in rows.names.iter().zip(&rows.columns) {
            let dtype = self.columns[self.name_to_idx[name]].dtype();
            let out = col
                .convert_for_write_in_batch(dtype, &mut batch)
                .map_err(|e| e.with_column(name))?;
            columns.push_reserved(out);
        }
        drop(batch);
        let (columns, owner) = columns.into_parts();
        let mut converted = rows.same_schema(columns, rows.index.clone())?;
        converted.columns_charge = crate::buffer::StorageCharge::owned(owner);
        scope.commit();
        Ok(Admitted { rows: Cow::Owned(converted), leads: prefix, index })
    }

    /// Append `other`'s rows in place, keyed by their labels: a row labelled like the
    /// current last row replaces it whole; any other row is appended, except that a
    /// datetime index only ever increases (a row labelled before the last is an error)
    /// and an integer / string index stays unique (a row labelled like an earlier row
    /// is an error). Rows without explicit labels (a `RangeIndex`) take the next labels.
    /// Columns `other` lacks are padded with missing values. All rows and labels are
    /// validated before the first write, so on an error the frame is unchanged.
    ///
    /// # Errors
    ///
    /// Returns an error if schemas, dtypes, or index ordering/uniqueness are incompatible,
    /// or if growing the frame exceeds host physical memory.
    pub fn append(&mut self, other: &DataFrame) -> Result<()> {
        self.append_in_window(other, 0, 0, &mut MemoryBudget::ephemeral_host())
    }

    /// Admit `other` for an in-place append with bounded-window retention bounds
    /// `(from, shown)` without mutating `self`, returning the admitted rows, whether
    /// they lead with this frame's columns, and the resolved [`RowPlan`].
    #[doc(hidden)]
    pub fn plan_append_in_window<'a>(
        &self,
        other: &'a DataFrame,
        from: usize,
        shown: usize,
        budget: &mut MemoryBudget,
    ) -> Result<(Cow<'a, DataFrame>, bool, RowPlan<'a>)> {
        self.index.check_append_window(from, shown)?;
        let mut scope = budget.scope();
        let Admitted { rows, leads, index } = self.admit_rows(other, &mut scope)?;
        let plan = index.row_plan(from, shown)?;
        scope.commit();
        Ok((rows, leads, plan))
    }

    /// Append `other`'s rows in place with bounded-window retention bounds `(from, shown)`,
    /// so label overlap diagnostics distinguish the hidden margin (`from..shown`) from
    /// visible rows (`shown..`).
    #[doc(hidden)]
    pub fn append_in_window(
        &mut self,
        other: &DataFrame,
        from: usize,
        shown: usize,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let mut scope = budget.scope();
        let (rows, leads, plan) = self.plan_append_in_window(other, from, shown, &mut scope)?;
        scope.mark_transient();
        let compact = plan.compact_from();
        if compact == 0 {
            self.commit_rows(&rows, leads, plan, &mut scope)?;
        } else {
            let mut candidate = self.slice_rows_in_budget(
                compact,
                self.height,
                super::SliceMode::LiveAppend,
                &mut scope,
            )?;
            candidate.commit_rows(&rows, leads, plan, &mut scope)?;
            *self = candidate;
        }
        drop(rows);
        scope.commit();
        Ok(())
    }

    pub(super) fn commit_rows(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        plan: RowPlan<'_>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        self.prepare_row_append(rows, leads, plan, budget)?.land();
        Ok(())
    }

    /// Consume the Column and Index owners' capacity preparation without allocating.
    pub(super) fn land_rows(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        plan: RowPlan<'_>,
        index: PreparedFrameIndex,
    ) {
        let added = plan.appended();
        match plan {
            RowPlan::Range(step) => {
                if let PreparedFrameIndex::Range(staged) = index {
                    if let Some(staged) = staged {
                        self.index = staged;
                    }
                    self.index.get_mut()
                        .expect("prepared index is unique")
                        .apply_range_step(step);
                }
                self.push_columns::<0>(rows, leads, added);
            }
            RowPlan::Replacement(_) => {
                self.write_last_row(rows, 0, leads);
                for col in &mut self.columns {
                    col.finish_growth();
                }
                #[cfg(debug_assertions)]
                self.debug_check();
            }
            RowPlan::Append(tail) => {
                let plan = tail.into_plan();
                if plan.replaces() {
                    self.write_last_row(rows, 0, leads);
                    self.commit_prepared_plan::<1>(rows, leads, plan, index);
                } else {
                    self.commit_prepared_plan::<0>(rows, leads, plan, index);
                }
            }
        }
    }

    /// Append strictly later rows and charge allocation to the enclosing operation.
    #[doc(hidden)]
    pub fn append_new_with_budget(
        &mut self,
        other: &DataFrame,
        budget: &mut crate::MemoryBudget,
    ) -> Result<()> {
        let mut scope = budget.scope();
        let Admitted { rows, leads, index } = self.admit_rows(other, &mut scope)?;
        scope.mark_transient();
        let plan = index.plan(AppendMode::NewRows)?;
        self.push_rows_with_budget(&rows, leads, plan, &mut scope)?;
        drop(rows);
        scope.commit();
        Ok(())
    }

    /// Append admitted rows (see `admit_rows`) at the end — prepare columns and
    /// index labels together, then commit without allocating.
    fn push_rows_with_budget(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        plan: AppendPlan<'_>,
        budget: &mut crate::MemoryBudget,
    ) -> Result<()> {
        self.commit_rows(rows, leads, crate::index::AppendTail::new_rows(plan), budget)
    }

    fn commit_prepared_plan<const START: usize>(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        plan: AppendPlan<'_>,
        index: PreparedFrameIndex,
    ) {
        let added = plan.appended();
        match index {
            PreparedFrameIndex::Unchanged => {}
            PreparedFrameIndex::InPlace(prepared) => {
                self.index.get_mut()
                    .expect("prepared index is unique")
                    .commit_append(plan, prepared);
            }
            PreparedFrameIndex::Staged(staged, prepared) => {
                self.index = staged;
                self.index.get_mut()
                    .expect("staged index is unique")
                    .commit_append(plan, prepared);
            }
            PreparedFrameIndex::Range(_) => unreachable!("range step commits through RowPlan::Range"), // LCOV_EXCL_LINE
        }
        self.push_columns::<START>(rows, leads, added);
    }

    fn push_columns<const START: usize>(&mut self, rows: &DataFrame, leads: bool, oh: usize) {
        if leads {
            // The rows carry the leading columns in order (the live-streaming case):
            // append them positionally and pad the rest.
            let w = rows.width();
            for (dst, src) in self.columns.iter_mut().zip(&rows.columns) {
                if START == 0 {
                    dst.append_whole(src.whole());
                } else {
                    dst.append_from::<START>(src);
                }
            }
            for pos in w..self.names.len() {
                self.pad_rows(pos, oh);
            }
        } else {
            for pos in 0..self.names.len() {
                let n = &self.names[pos];
                match rows.column_pos(n) {
                    Some(j) => {
                        if START == 0 {
                            self.columns[pos].append_whole(rows.columns[j].whole());
                        } else {
                            self.columns[pos].append_from::<START>(&rows.columns[j]);
                        }
                    }
                    None => self.pad_rows(pos, oh),
                }
            }
        }
        self.height += oh;
        #[cfg(debug_assertions)]
        self.debug_check();
    }

    /// Whether `rows` carries this frame's leading columns, in order.
    pub(super) fn leads_with(&self, rows: &DataFrame) -> bool {
        rows.width() <= self.width() && self.names[..rows.width()] == rows.names[..]
    }

    /// Grow the column at `pos` by `n` missing rows.
    fn pad_rows(&mut self, pos: usize, n: usize) {
        self.columns[pos].append_na(n);
    }

    /// `src`'s column for this frame's column `pos` (named `name`): positional when
    /// `src` carries this frame's leading columns (`leads`), else looked up by name.
    pub(super) fn source_of(name: &str, pos: usize, src: &DataFrame, leads: bool) -> Option<usize> {
        match leads {
            true => (pos < src.width()).then_some(pos),
            false => src.column_pos(name),
        }
    }

    fn write_last_row(&mut self, src: &DataFrame, src_row: usize, leads: bool) {
        self.write_last_row_with(|pos, name| {
            Self::source_of(name, pos, src, leads).map(|j| (&src.columns[j], src_row))
        });
    }

    fn write_last_row_with<'a>(&mut self, source: impl Fn(usize, &str) -> Option<(&'a Column, usize)>) {
        let last = self.height - 1;
        for pos in 0..self.columns.len() {
            let dst = &mut self.columns[pos];
            match source(pos, &self.names[pos]) {
                Some((column, row)) => dst.set_last_from_admitted(last, column, row),
                None => dst.set_last_na_admitted(last),
            }
        }
    }

    pub(super) fn fold_value_changed(&self, dst: usize, value: FoldValue<'_>) -> bool {
        let Some(last) = self.height.checked_sub(1) else {
            return false;
        };
        let current = self.columns[dst].fold_value_at(last);
        !crate::column::fold::same_fold_value(current, value)
    }

    pub(super) fn commit_fold_values<'a, O>(
        &mut self,
        ops: O,
        values: impl IntoIterator<Item = FoldValue<'a>>,
    )
    where
        O: IntoIterator,
        O::Item: Borrow<(usize, usize, crate::column::CombineOp)>,
    {
        let Some(row) = self.height.checked_sub(1) else {
            return;
        };
        for (op, value) in ops.into_iter().zip(values) {
            let &(dst, _, _) = op.borrow();
            if self.fold_value_changed(dst, value) {
                self.columns[dst]
                    .write_fold_value(row, value)
                    .expect("fold cell storage was reserved");
            }
        }
    }
}

#[cfg(test)]
#[path = "tests_admit.rs"]
mod tests;
