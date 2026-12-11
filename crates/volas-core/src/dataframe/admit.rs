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

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use crate::column::fold::FoldValue;
use crate::column::Column;
use crate::error::{Result, VolasError};
use crate::index::{AppendMode, AppendPlan, IndexInput, RowPlan};
use crate::MemoryBudget;

use super::admit_prepare::{PreparedFrameIndex, PreparedRowAppend};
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
    /// Admit `rows` (`admit_rows`) and give them exactly this frame's columns,
    /// in this frame's order and dtypes: a column the rows lack becomes a missing
    /// cell of its dtype, the value an append pads it with. Borrowed when the rows
    /// already are exactly this frame's columns in order (the live bar), so the
    /// per-bar path allocates nothing.
    pub fn admit_data_rows<'a>(&self, rows: &'a DataFrame) -> Result<Cow<'a, DataFrame>> {
        self.admit_data_rows_in_budget(rows, &mut crate::MemoryBudget::host_default())
    }

    /// [`admit_data_rows`](Self::admit_data_rows) admitted against `budget`.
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
        let mut plan = crate::MaterializationPlan::new("padded frame bytes", rows.height);
        let mut pad_slots = Vec::new();
        for (name, col) in self.names.iter().zip(&self.columns) {
            if rows.column_pos(name).is_none() {
                let slot = plan.push(
                    Column::na_buffer_kind(col.dtype(), rows.height),
                    crate::SharingMode::Owned,
                    crate::Lifetime::Persistent,
                );
                pad_slots.push((name.as_str(), col.dtype(), slot));
            }
        }
        let mut admitted_plan = plan.admit(&mut scope)?;
        let (mut names, mut columns) = (Vec::new(), Vec::new());
        let mut next_pad = pad_slots.into_iter();
        for (name, _col) in self.names.iter().zip(&self.columns) {
            columns.push(match rows.column_pos(name) {
                Some(j) => rows.columns[j].clone(),
                None => {
                    let (_, dtype, slot) = next_pad.next().expect("planned pad slot");
                    Column::na_of_admitted(dtype, rows.height, &mut admitted_plan, slot)?
                }
            });
            names.push(name.clone());
        }
        admitted_plan.finish();
        let out = DataFrame::new(names, columns, Some((*rows.index).clone())).map(Cow::Owned)?;
        scope.commit();
        Ok(out)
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
                self.name_to_idx.get(name).copied()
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
                 not introduce a new column (a missing column is NaN-padded; an extra one \
                 is rejected so data is never silently dropped)"
            )));
        }
        let index = self.index.admit_input(&rows.index)?;
        if !convert {
            return Ok(Admitted { rows: Cow::Borrowed(rows), leads: prefix, index });
        }
        let mut plan = crate::MaterializationPlan::new("converted frame bytes", rows.height);
        let mut casts = Vec::new();
        for (k, (name, col)) in rows.names.iter().zip(&rows.columns).enumerate() {
            let dtype = self.columns[self.name_to_idx[name]].dtype();
            if col.dtype() != dtype {
                let cast = col
                    .plan_lossless_cast(dtype, &mut plan, crate::Lifetime::Persistent, 0)
                    .map_err(|e| e.with_column(name))?;
                casts.push((k, name.as_str(), cast));
            }
        }
        let mut scope = budget.scope();
        let mut admitted_plan = plan.admit(&mut scope)?;
        let mut columns = rows.columns.clone();
        for (k, name, cast) in casts {
            columns[k] = cast
                .execute(&mut admitted_plan)
                .map_err(|e| e.with_column(name))?;
        }
        admitted_plan.finish();
        let mut converted = rows.same_schema(columns, rows.index.clone())?;
        // `convert` already proves a dtype changed. Retire the schema here,
        // rather than re-reading every dtype on all schema-preserving derivations.
        converted.names = Arc::new((*rows.names).clone());
        scope.commit();
        Ok(Admitted { rows: Cow::Owned(converted), leads: prefix, index })
    }

    /// Append `other`'s rows in place, keyed by their labels: a row labelled like the
    /// current last row replaces it whole ([`replace_last_row`](Self::replace_last_row));
    /// any other row is appended, except that a datetime index only ever increases (a
    /// row labelled before the last is an error) and an integer / string index stays
    /// unique (a row labelled like an earlier row is an error). Rows without explicit
    /// labels (a `RangeIndex`) take the next labels. Columns `other` lacks are padded
    /// with missing values. The rows are admitted (`admit_rows`) and every label
    /// decided before the first write, so on an error the frame is unchanged.
    pub fn append(&mut self, other: &DataFrame) -> Result<()> {
        self.append_in_window(other, 0, 0, &mut MemoryBudget::host_default())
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
        if from > shown || shown > self.height {
            return Err(VolasError::Shape(
                "retained rows must satisfy from <= shown <= frame height".into(),
            ));
        }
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
        if from > shown || shown > self.height {
            return Err(VolasError::Shape(
                "retained rows must satisfy from <= shown <= frame height".into(),
            ));
        }
        let growth = {
            let mut scope = budget.scope();
            let Admitted { rows, leads, index } = self.admit_rows(other, &mut scope)?;
            let after_admit = scope.committed();
            let plan = index.row_plan(from, shown)?;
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
            scope.committed().saturating_sub(after_admit)
        };
        if growth > 0 {
            budget.charge_persistent(self.height, growth, "frame append")?;
        }
        Ok(())
    }

    pub(super) fn commit_rows(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        plan: RowPlan<'_>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let prepared = self.prepare_row_append(rows, leads, &plan, budget)?;
        self.commit_prepared_rows(rows, leads, plan, prepared);
        Ok(())
    }

    /// Consume the Column and Index owners' capacity preparation without allocating.
    #[doc(hidden)]
    pub fn commit_prepared_rows(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        plan: RowPlan<'_>,
        prepared: PreparedRowAppend,
    ) {
        let added = plan.appended();
        match plan {
            RowPlan::Range(step) => {
                if let PreparedFrameIndex::Range(staged) = prepared.index {
                    if let Some(staged) = staged {
                        self.index = staged;
                    }
                    Arc::get_mut(&mut self.index)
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
                    self.commit_prepared_plan::<1>(rows, leads, plan, prepared);
                } else {
                    self.commit_prepared_plan::<0>(rows, leads, plan, prepared);
                }
            }
        }
    }

    /// Append rows that each start a new row — a time-frame rollover's period row: every
    /// label must follow the one before it (the last row's first), so it can never fall
    /// into a same-label replacement and merge into a closed row. Admitted like any row
    /// set; on an error the frame is unchanged.
    pub fn append_new(&mut self, other: &DataFrame) -> Result<()> {
        self.append_new_with_budget(other, None)
    }

    /// Append strictly later rows and charge allocation to the enclosing operation.
    pub fn append_new_with_budget(
        &mut self,
        other: &DataFrame,
        budget: Option<&mut crate::MemoryBudget>,
    ) -> Result<()> {
        let mut default_budget;
        let budget = match budget {
            Some(b) => b,
            None => {
                default_budget = MemoryBudget::host_default();
                &mut default_budget
            }
        };
        let growth = {
            let mut scope = budget.scope();
            let admitted = self.admit_rows(other, &mut scope)?;
            let after_admit = scope.committed();
            let rows = admitted.rows.as_ref();
            let plan = admitted.index.plan(AppendMode::NewRows)?;
            self.push_rows_with_budget(rows, admitted.leads, plan, Some(&mut scope))?;
            scope.committed().saturating_sub(after_admit)
        };
        if growth > 0 {
            budget.charge_persistent(self.height, growth, "frame append")?;
        }
        Ok(())
    }

    /// Append admitted rows (see `admit_rows`) at the end — prepare columns and
    /// index labels together, then commit without allocating.
    fn push_rows_with_budget(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        plan: AppendPlan<'_>,
        budget: Option<&mut crate::MemoryBudget>,
    ) -> Result<()> {
        let prepared = self.prepare_plan_append_with_budget(rows, leads, &plan, budget)?;
        self.commit_prepared_plan::<0>(rows, leads, plan, prepared);
        Ok(())
    }

    fn commit_prepared_plan<const START: usize>(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        plan: AppendPlan<'_>,
        prepared: PreparedRowAppend,
    ) {
        let added = plan.appended();
        match prepared.index {
            PreparedFrameIndex::Unchanged => {}
            PreparedFrameIndex::InPlace(prepared) => {
                Arc::get_mut(&mut self.index)
                    .expect("prepared index is unique")
                    .commit_append(plan, prepared);
            }
            PreparedFrameIndex::Staged(staged, prepared) => {
                self.index = staged;
                Arc::get_mut(&mut self.index)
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
    fn leads_with(&self, rows: &DataFrame) -> bool {
        rows.width() <= self.width() && self.names[..rows.width()] == rows.names[..]
    }

    /// Grow the column at `pos` by `n` missing rows.
    fn pad_rows(&mut self, pos: usize, n: usize) {
        self.columns[pos].append_na(n);
    }

    /// Replace the last row whole with `src`'s row `src_row`, in place: each column
    /// takes `src`'s value of the same name, or a missing value when `src` lacks it.
    /// The label is unchanged. `src`'s values are admitted once, including lossless
    /// dtype conversion; every column is checked before the first write, so on an
    /// error nothing changes.
    pub fn replace_last_row(&mut self, src: &DataFrame, src_row: usize) -> Result<()> {
        if self.height == 0 {
            return Err(VolasError::Shape("no last row to replace".into()));
        }
        if src_row >= src.height {
            return Err(VolasError::Shape(format!(
                "row position {src_row} is out of range (height {})",
                src.height
            )));
        }
        let leads = self.leads_with(src);
        let mut budget = MemoryBudget::host_default();
        let mut converted: Option<HashMap<usize, Column>> = None;
        for pos in 0..self.columns.len() {
            if let Some(j) = Self::source_of(&self.names[pos], pos, src, leads) {
                let to = self.columns[pos].dtype();
                if src.columns[j].dtype() != to {
                    let cell = src.columns[j].slice(src_row, src_row + 1)?.convert_lossless(to, &mut budget)?;
                    converted.get_or_insert_with(HashMap::new).insert(j, cell);
                }
            }
        }
        let source = |pos, name: &str| {
            Self::source_of(name, pos, src, leads).map(|j| {
                match converted.as_ref().and_then(|cells| cells.get(&j)) {
                    Some(cell) => (cell, 0),
                    None => (&src.columns[j], src_row),
                }
            })
        };
        self.prepare_columns(src, leads, 0, true, Some(src_row), &mut budget)?;
        self.write_last_row_with(source);
        for col in &mut self.columns {
            col.finish_growth();
        }
        #[cfg(debug_assertions)]
        self.debug_check();
        Ok(())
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

    pub(super) fn commit_fold_values<'a>(
        &mut self,
        ops: &[(usize, usize, crate::column::CombineOp)],
        values: impl IntoIterator<Item = FoldValue<'a>>,
    ) {
        let Some(row) = self.height.checked_sub(1) else {
            return;
        };
        for (&(dst, _, _), value) in ops.iter().zip(values) {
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
