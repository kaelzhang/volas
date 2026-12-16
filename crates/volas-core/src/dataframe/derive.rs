//! Table derivations for [`DataFrame`]: row slices, gathers, column projections,
//! renames, casts, index changes, and timezone conversions.

use std::collections::HashMap;
use crate::index::SharedIndex;

use crate::column::Column;
use crate::error::{Result, VolasError};
use crate::index::{Index, IndexKind};
use crate::materialization::MemoryBudget;

use super::{admit_layout, DataFrame};

fn gather_columns_lower_bytes(columns: &[Column], rows: usize) -> u128 {
    columns.iter().fold(0u128, |bytes, col| {
        let layout = crate::column::selection::storage(col.dtype(), rows, col.has_missing(), 0);
        bytes.saturating_add(layout.bytes())
    })
}

/// An owned frame slice bound to the input and the planned allocations.
pub struct FrameSlicePlan<'a> {
    source: &'a DataFrame,
    storage: SliceStorage<'a>,
}

impl FrameSlicePlan<'_> {
    /// Copy the admitted slice as a new table with the given index metadata.
    pub fn execute(
        self,
        admitted: &mut crate::AdmittedPlan,
        name: Option<String>,
        tz: crate::Tz,
    ) -> Result<DataFrame> {
        let (columns, index) = self.storage.execute(admitted)?;
        self.source
            .same_schema(columns, SharedIndex::try_new(index.with_name(name).with_tz(tz))?)
    }
}

pub(super) fn slice_columns_kind(width: usize) -> crate::BufferKind {
    crate::BufferKind::RawWords { count: width, elem_bytes: size_of::<Column>() }
}

struct SliceStorage<'a> {
    columns: &'a [Column],
    index: &'a Index,
    start: usize,
    end: usize,
    column_slots: crate::PlanSlot,
    index_slot: crate::PlanSlot,
    vector_slot: crate::PlanSlot,
}

impl<'a> SliceStorage<'a> {
    fn new(
        columns: &'a [Column],
        index: &'a Index,
        start: usize,
        end: usize,
        mat: &mut crate::MaterializationPlan,
    ) -> Self {
        use crate::{Lifetime::Persistent, SharingMode::Owned};
        let index_slot = mat.push(index.slice_buffer_kind(start, end), Owned, Persistent);
        let vector_slot = mat.push(slice_columns_kind(columns.len()), Owned, Persistent);
        let column_slots = mat.next_slot();
        for col in columns {
            mat.push(col.slice_buffer_kind(start, end, 0), Owned, Persistent);
        }
        Self {
            columns,
            index,
            start,
            end,
            column_slots,
            index_slot,
            vector_slot,
        }
    }

    fn execute(self, admitted: &mut crate::AdmittedPlan) -> Result<(Vec<Column>, Index)> {
        let mut columns = admitted.alloc_vec(self.vector_slot, self.columns.len())?;
        for (i, col) in self.columns.iter().enumerate() {
            columns.push(col.slice_admitted(
                self.start,
                self.end,
                admitted,
                self.column_slots.offset(i),
            )?);
        }
        let index =
            self.index
                .try_slice_admitted(self.start, self.end, admitted, self.index_slot)?;
        Ok((columns, index))
    }
}

impl DataFrame {
    /// Build a frame that shares this frame's names and lookup over derived
    /// `columns` and `index`.
    #[doc(hidden)]
    pub fn same_schema(
        &self,
        columns: Vec<Column>,
        index: SharedIndex,
    ) -> Result<DataFrame> {
        let height = columns.first().map_or(index.len(), Column::len);
        Ok(DataFrame {
            names: self.names.clone(),
            name_to_idx: self.name_to_idx.clone(),
            columns,
            index,
            height,
        })
    }

    fn new_series(names: Vec<String>, columns: Vec<Column>, index: Index) -> Result<DataFrame> {
        DataFrame::new(names, columns, Some(index))
    }

    fn data_parts(&self) -> (Vec<String>, Vec<Column>) {
        ((*self.names).clone(), self.columns.clone())
    }

    /// Cumulative byte footprint of materializing `[start, end)` across all columns
    /// and the index, accounting for live float `spare` capacity and in-place reuse.
    #[doc(hidden)]
    pub fn slice_footprint(&self, start: usize, end: usize, spare: usize, in_place: bool) -> u128 {
        let col_bytes = if in_place {
            crate::sum_column_bytes(&self.columns, |c| c.compact_range_bytes(start, end, spare))
        } else if spare > 0 {
            crate::sum_column_bytes(&self.columns, |c| {
                c.slice_with_spare_bytes(start, end, spare)
            })
        } else {
            crate::sum_column_bytes(&self.columns, |c| c.slice_bytes(start, end))
        };
        col_bytes.saturating_add(self.index.slice_bytes(start, end))
    }

    /// Contiguous row slice `[start, end)` sharing column and index storage when
    /// covering the full height.
    #[doc(hidden)]
    pub fn slice_data(&self, start: usize, end: usize) -> Result<DataFrame> {
        let start = start.min(self.height);
        let end = end.max(start).min(self.height);
        let (columns, index) = if start == 0 && end == self.height {
            return self.try_clone();
        } else {
            let (columns, index) = self.slice_columns_and_index(&self.columns, start, end)?;
            (columns, SharedIndex::try_new(index)?)
        };
        let df = self.same_schema(columns, index)?;
        #[cfg(debug_assertions)]
        df.debug_check();
        Ok(df)
    }

    /// Materialize scratch rows and report the retained column and index buffer
    /// bytes while they are live.
    #[doc(hidden)]
    pub fn slice_data_for_execution(
        &self,
        start: usize,
        end: usize,
        workspace: &crate::materialization::AdmittedWorkspace,
        resident: u128,
    ) -> Result<(DataFrame, u128)> {
        let start = start.min(self.height);
        let end = end.max(start).min(self.height);
        let mut budget = workspace.sub_budget(end - start, resident)?;
        let ((columns, index), bytes) = budget
            .measure_committed(|b| self.slice_columns_in_budget(&self.columns, start, end, b))?;
        let frame = self.same_schema(columns, SharedIndex::try_new(index)?)?;
        Ok((frame, bytes))
    }

    fn slice_columns_and_index(
        &self,
        columns: &[Column],
        start: usize,
        end: usize,
    ) -> Result<(Vec<Column>, Index)> {
        self.slice_columns_in_budget(columns, start, end, &mut MemoryBudget::host_default())
    }

    fn slice_columns_in_budget(
        &self,
        columns: &[Column],
        start: usize,
        end: usize,
        budget: &mut MemoryBudget,
    ) -> Result<(Vec<Column>, Index)> {
        let mut mat = crate::MaterializationPlan::new("frame slice bytes", end - start);
        let plan = SliceStorage::new(columns, &self.index, start, end, &mut mat);
        let mut scope = budget.scope();
        let mut admitted = mat.admit(&mut scope)?;
        let (columns, index) = plan.execute(&mut admitted)?;
        admitted.finish();
        scope.commit();
        Ok((columns, index))
    }

    /// Plan an owned slice inside a larger materialization.
    #[doc(hidden)]
    pub fn plan_owned_slice<'a>(
        &'a self,
        start: usize,
        end: usize,
        mat: &mut crate::MaterializationPlan,
    ) -> FrameSlicePlan<'a> {
        let start = start.min(self.height);
        let end = end.max(start).min(self.height);
        FrameSlicePlan {
            source: self,
            storage: SliceStorage::new(&self.columns, &self.index, start, end, mat),
        }
    }

    // --- selections of rows by position --------------------------------------------------

    /// Gather a positional stride. A range index carries its labels without a
    /// gather buffer, even when there are no columns or rows.
    #[doc(hidden)]
    pub fn take_data_stride_in_budget(
        &self,
        stride: crate::index::RowStride,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        stride.check(self.height)?;
        let count = stride.iter().len();
        let role = "gathered frame bytes";
        if let Some(index) = self.strided_index_without_label_storage(stride)? {
            let columns = self.columns();
            budget.check_transient(count, gather_columns_lower_bytes(columns, count), role)?;
            let mut mat = crate::MaterializationPlan::new(role, count);
            let first_slot = plan_gather_columns(columns, stride.iter(), &mut mat)?;
            let mut scope = budget.scope();
            let vector_slot = mat.push(slice_columns_kind(columns.len()), crate::SharingMode::Owned, crate::Lifetime::Persistent);
            let mut admitted = mat.admit(&mut scope)?;
            let out = gather_columns_admitted(columns, stride.iter(), &mut admitted, first_slot, vector_slot)?;
            admitted.finish();
            let frame = self.settle_gather(out, index, scope)?;
            Ok(frame)
        } else {
            let mut scope = budget.scope();
            scope.charge_persistent(count, count as u128 * size_of::<usize>() as u128, "gather positions")?;
            let mut positions = Vec::new();
            crate::materialization::reserve_row_storage(count, "gather positions", |count| {
                positions.try_reserve_exact(count)
            })?;
            positions.extend(stride.iter());
            scope.mark_transient();
            let frame = self.take_in_budget(&positions, &mut scope)?;
            drop(positions);
            scope.commit();
            Ok(frame)
        }
    }

    // If the selected step does not fit i64, the label buffer must be
    // materialized inside the same budgeted gather as the columns.
    fn strided_index_without_label_storage(&self, stride: crate::index::RowStride) -> Result<Option<Index>> {
        let Some((_, step, _)) = self.index.range_parameters() else {
            return Ok(None);
        };
        let mut positions = stride.iter();
        if let (Some(first), Some(second)) = (positions.next(), positions.next()) {
            let step = (second as i128 - first as i128) * i128::from(step);
            if i64::try_from(step).is_err() {
                return Ok(None);
            }
        }
        self.index.strided_range(stride)
    }

    #[doc(hidden)]
    pub fn take_in_budget(&self, positions: &[usize], budget: &mut MemoryBudget) -> Result<DataFrame> {
        self.index.validate_take(positions, budget)?;
        let columns = self.columns();
        let role = "gathered frame bytes";
        let count = positions.len();
        let labels = self
            .index
            .take_layout_for_count(count)
            .buffer_kind()
            .bytes();
        budget.check_transient(
            count,
            labels.saturating_add(gather_columns_lower_bytes(columns, count)),
            role,
        )?;
        let labels = self.index.take_layout(positions.iter().copied());
        let index_kind = labels.buffer_kind();
        let mut mat = crate::MaterializationPlan::new(role, count);
        let index_slot = mat.push(
            index_kind,
            crate::SharingMode::Owned,
            crate::Lifetime::Persistent,
        );
        let first_slot = plan_gather_columns(columns, positions.iter().copied(), &mut mat)?;
        let vector_slot = mat.push(slice_columns_kind(columns.len()), crate::SharingMode::Owned, crate::Lifetime::Persistent);
        let mut scope = budget.scope();
        let mut admitted = mat.admit(&mut scope)?;
        let index = Index::take_prepriced_admitted(positions, labels, &mut admitted, index_slot)?;
        let out = gather_columns_admitted(columns, positions.iter().copied(), &mut admitted, first_slot, vector_slot)?;
        admitted.finish();
        self.settle_gather(out, index, scope)
    }

    fn settle_gather(
        &self, columns: Vec<Column>, index: Index, mut scope: crate::BudgetScope<'_>,
    ) -> Result<DataFrame> {
        let bytes = Self::allocated_storage_bytes_in_budget(&columns, Some(&index), &mut scope)?;
        let frame = self.same_schema(columns, SharedIndex::try_new(index)?)?;
        scope.commit_net(frame.height(), bytes, "gathered frame bytes")?;
        Ok(frame)
    }

    // --- column projections ----------------------------------------------------------------

    /// Build a new frame over this frame's column names and index holding freshly
    /// transformed or cast `columns`. Retires the shared `names` schema identity
    /// because column dtypes may differ from `self`.
    #[doc(hidden)]
    pub fn derive_new_series_columns(&self, columns: Vec<Column>) -> Result<DataFrame> {
        if columns.len() != self.names.len() {
            return Err(VolasError::Shape(format!(
                "{} names but {} columns",
                self.names.len(),
                columns.len()
            )));
        }
        for (n, c) in self.names.iter().zip(&columns) {
            if c.len() != self.height {
                return Err(VolasError::Shape(format!(
                    "column \"{n}\" has length {} but frame height is {}",
                    c.len(),
                    self.height
                )));
            }
            admit_layout(n, c)?;
        }
        let mut budget = MemoryBudget::host_default();
        let mut scope = budget.scope();
        self.derive_cast_schema(columns, &mut scope)
    }

    fn derive_cast_schema(&self, columns: Vec<Column>, scope: &mut crate::BudgetScope<'_>) -> Result<DataFrame> {
        let df = DataFrame {
            names: self.copy_names_owner(scope)?,
            name_to_idx: self.name_to_idx.clone(),
            columns,
            index: self.index.clone(),
            height: self.height,
        };
        #[cfg(debug_assertions)]
        df.debug_check();
        Ok(df)
    }

    /// Select columns `names`, in that order, over all rows.
    #[doc(hidden)]
    pub fn select(&self, names: &[String]) -> Result<DataFrame> {
        self.project_in_budget(names, 0, self.height, &mut MemoryBudget::host_default())
    }

    /// Project columns `names` over the bounded row range `[start, end)`.
    #[doc(hidden)]
    pub fn project_in_budget(
        &self, names: &[String], start: usize, end: usize, budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        let start = start.min(self.height);
        let end = end.max(start).min(self.height);
        if names == self.names() {
            return self.slice_rows_in_budget(start, end, crate::SliceMode::ReadOnly, budget);
        }
        Self::validate_schema_names(names.iter().map(String::as_str), |name| {
            self.require_column_pos(name).map(drop)
        }, budget)?;
        let mut scope = budget.scope();
        let mut descriptors = scope.scope();
        descriptors.charge_persistent(names.len(), slice_columns_kind(names.len()).bytes(), "projected frame columns")?;
        let mut selected = crate::reserve_rows(names.len(), "projected frame columns")?;
        selected.extend(names.iter().map(|name| self.columns[self.name_to_idx[name]].clone()));
        let (columns, index) = if start == 0 && end == self.height {
            descriptors.commit();
            (selected, self.index.clone())
        } else {
            descriptors.mark_transient();
            let (columns, index) = self.slice_columns_in_budget(&selected, start, end, &mut descriptors)?;
            descriptors.charge_persistent(end - start, Self::index_holder_bytes(), "frame shared index")?;
            drop(selected);
            descriptors.commit();
            (columns, SharedIndex::try_new(index)?)
        };
        let copied = Self::fund_names(names.len(), names.iter().map(String::as_str), &mut scope)?;
        let result = Self::assemble_schema(copied, columns, index, end - start, &mut scope)?;
        scope.commit();
        Ok(result)
    }

    /// Remove the named columns, ignoring absent names.
    #[doc(hidden)]
    pub fn drop_columns(&self, names: &[String]) -> Result<DataFrame> {
        let mut dropped = vec![false; self.names.len()];
        for name in names {
            if let Some(pos) = self.column_pos(name) {
                dropped[pos] = true;
            }
        }
        let keep: Vec<String> = self
            .names
            .iter()
            .enumerate()
            .filter(|&(i, _)| !dropped[i])
            .map(|(_, n)| n.clone())
            .collect();
        self.select(&keep)
    }

    // --- renames, casts, index changes -----------------------------------------------------

    /// Rename columns (pandas `rename(columns=...)`).
    #[doc(hidden)]
    pub fn rename_in_budget(
        &self, mapping: &HashMap<String, String>, budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        let renamed = self.names.iter().map(|name| mapping.get(name).unwrap_or(name).as_str());
        Self::validate_schema_names(renamed.clone(), |_| Ok(()), budget)?;
        let mut scope = budget.scope();
        let names = Self::fund_names(self.width(), renamed, &mut scope)?;
        scope.charge_persistent(self.width(), slice_columns_kind(self.width()).bytes(), "renamed frame columns")?;
        let mut columns = crate::reserve_rows(self.width(), "renamed frame columns")?;
        columns.extend(self.columns.iter().cloned());
        let frame = Self::assemble_schema(names, columns, self.index.clone(), self.height(), &mut scope)?;
        scope.commit();
        Ok(frame)
    }

    fn validate_cast_positions(
        &self,
        targets: &[(usize, crate::CastTarget<'_>)],
        budget: &MemoryBudget,
    ) -> Result<()> {
        // Narrow casts validate without a heap directory.
        let mut inline = [0; 8];
        let mut seen = crate::SeededHashSet::default();
        for (i, &(pos, _)) in targets.iter().enumerate() {
            crate::bounds::check_pos(pos, self.width(), "column position")?;
            let new = if i < inline.len() {
                let new = !inline[..i].contains(&pos);
                inline[i] = pos;
                new
            } else {
                if seen.is_empty() {
                    crate::materialization::grow_hashset_with_base(budget, 0, &mut seen, targets.len(), "cast positions")?;
                    seen.extend(inline);
                }
                if !seen.contains(&pos) && seen.len() == seen.capacity() {
                    crate::materialization::grow_hashset_with_base(budget, 0, &mut seen, targets.len(), "cast positions")?;
                }
                seen.insert(pos)
            };
            if !new {
                return Err(VolasError::Value(format!("duplicate column position {pos}")));
            }
        }
        Ok(())
    }

    /// Cast the columns at `targets`' positions, admitting every cast column at
    /// once against `budget`.
    #[doc(hidden)]
    pub fn cast_columns(
        &self,
        targets: &[(usize, crate::CastTarget<'_>)],
        budget: &mut crate::MemoryBudget,
    ) -> Result<DataFrame> {
        self.validate_cast_positions(targets, budget)?;
        let mut retained = 0u128;
        let mut scratch = 0;
        for &(pos, target) in targets {
            let col = &self.columns()[pos];
            let layout = crate::column::plan::cast_lower_bound(col, target)?;
            retained = retained.saturating_add(layout.persistent_bytes());
            scratch = scratch.max(layout.transient_bytes());
        }
        let role = "cast frame bytes";
        budget.check_transient(self.height(), retained.saturating_add(scratch), role)?;
        let plan = crate::ColumnOpPlan::for_astype(self.columns(), targets, 0, role);
        let mut scope = budget.scope();
        scope.charge_persistent(self.width(), slice_columns_kind(self.width()).bytes(), role)?;
        let mut columns = crate::reserve_rows(self.width(), "cast frame columns")?;
        if targets.is_empty() {
            let frame = self.clone_into_vec(columns);
            scope.commit();
            return Ok(frame);
        }
        columns.extend(self.columns().iter().cloned());
        let mut admitted = plan.admit(&mut scope)?;
        for (idx, &(pos, target)) in targets.iter().enumerate() {
            let out = columns[pos].cast_to(target, &scope)?;
            admitted.record_output(idx, &columns[pos], &out);
            columns[pos] = out;
        }
        admitted.finish();
        let frame = self.derive_cast_schema(columns, &mut scope)?;
        scope.commit();
        Ok(frame)
    }

    /// Apply one column operation to every column after admitting `op`'s planned
    /// output for the whole frame at once against `budget`.
    #[doc(hidden)]
    pub fn map_columns<E>(
        &self,
        op: crate::ColumnOp,
        role: &'static str,
        budget: &mut crate::MemoryBudget,
        mut apply: impl FnMut(usize, &Column) -> std::result::Result<Column, E>,
    ) -> Result<std::result::Result<Vec<Column>, E>> {
        let mut retained = 0u128;
        let mut scratch = 0u128;
        for col in self.columns() {
            let lower = crate::column::plan::scan_lower_bound(col, op)
                .unwrap_or_else(|| crate::column::plan_column_op(col, op));
            retained = retained.saturating_add(lower.persistent_bytes());
            scratch = scratch.max(lower.transient_bytes());
        }
        budget.check_transient(self.height(), retained.saturating_add(scratch), role)?;
        let plan = crate::ColumnOpPlan::for_columns(self.columns(), op, role);
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        let mut columns = Vec::with_capacity(self.width());
        for (pos, col) in self.columns().iter().enumerate() {
            match apply(pos, col) {
                Ok(out) => {
                    admitted.record_output(pos, col, &out);
                    columns.push(out);
                }
                Err(error) => return Ok(Err(error)),
            }
        }
        admitted.finish();
        scope.commit();
        Ok(Ok(columns))
    }

    /// Linearly interpolate every numeric column under one `budget`.
    #[doc(hidden)]
    pub fn interpolate_in_budget(&self, budget: &mut crate::MemoryBudget) -> Result<DataFrame> {
        let plan = crate::ColumnOpPlan::for_columns(
            self.columns(),
            crate::ColumnOp::Interpolate,
            "interpolated frame bytes",
        );
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        let mut cols = Vec::with_capacity(self.width());
        for (pos, col) in self.columns().iter().enumerate() {
            let slot = admitted.slot(pos);
            cols.push(col.interpolate_admitted(admitted.plan_mut(), slot, &scope)?);
        }
        admitted.finish();
        scope.commit();
        self.same_schema(cols, self.index.clone())
    }

    /// Move column `name` into the row index on the caller's budget.
    #[doc(hidden)]
    pub fn set_index_in_budget(&self, name: &str, budget: &mut MemoryBudget) -> Result<DataFrame> {
        let pos = self.require_column_pos(name)?;
        let labels = &self.columns[pos];
        // The index constructor checks labels while the widened buffer is live.
        // Retain that buffer's debit through the rest of this derivation.
        let mut scope = budget.scope();
        let index = Index::from_column_tz_in_budget(labels, crate::tz::Tz::Naive, &scope)?;
        if labels.dtype() == crate::DType::I32 {
            scope.charge_persistent(self.height, index.allocated_bytes(), "integer index labels")?;
        }
        scope.charge_persistent(self.height, Self::index_holder_bytes() + name.len() as u128, "frame index storage")?;
        let index = SharedIndex::try_new(index.with_name(Some(Self::copy_name(name)?)))?;
        let width = self.width() - 1;
        let names = Self::fund_names(width, self.names.iter().enumerate()
            .filter(|&(i, _)| i != pos).map(|(_, name)| name.as_str()), &mut scope)?;
        scope.charge_persistent(width, slice_columns_kind(width).bytes(), "set_index frame columns")?;
        let mut columns = crate::reserve_rows(width, "set_index frame columns")?;
        columns.extend(self.columns.iter().enumerate().filter(|&(i, _)| i != pos).map(|(_, col)| col.clone()));
        let frame = Self::assemble_schema(names, columns, index, self.height, &mut scope)?;
        scope.commit();
        Ok(frame)
    }

    /// Re-label the frame by `labels` (one per row; a datetime column's labels in
    /// zone `tz`, the index named `name`).
    #[doc(hidden)]
    pub fn with_labels(
        &self,
        labels: &Column,
        tz: crate::tz::Tz,
        name: Option<String>,
    ) -> Result<DataFrame> {
        if labels.len() != self.height {
            return Err(VolasError::Shape(format!(
                "index length {} != frame height {}",
                labels.len(),
                self.height
            )));
        }
        let index = Index::from_column_tz(labels, tz)?.with_name(name);
        self.reindexed(index)
    }

    #[doc(hidden)]
    pub fn reset_index_in_budget(
        &self, label: Option<&str>, budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        let mut scope = budget.scope();
        let (mut names, mut columns) = self.data_parts();
        if let Some(label) = label {
            if self.has_column(label) {
                return Err(VolasError::Value(format!(
                    "reset_index: column name {label:?} already exists (would duplicate)"
                )));
            }
            names.insert(0, label.to_string());
            columns.insert(0, self.index.to_column_in_budget(&mut scope)?);
        }
        let result = DataFrame::new_series(
            names,
            columns,
            Index::new(
                None,
                crate::IndexKind::Range {
                    start: 0,
                    len: self.height,
                },
            )?,
        )?;
        scope.commit();
        Ok(result)
    }

    /// Change the DatetimeIndex's **display / matching** timezone without moving any
    /// instant (pandas `tz_convert`).
    #[doc(hidden)]
    pub fn tz_convert(&self, tz: crate::tz::Tz) -> Result<DataFrame> {
        self.reindexed(self.index.tz_convert(tz)?)
    }

    /// Tag the DatetimeIndex's zone directly, without the naive-axis guard of
    /// [`Self::tz_convert`] — for importers (`from_pandas`).
    #[doc(hidden)]
    pub fn set_index_tz(&self, tz: crate::tz::Tz) -> Result<DataFrame> {
        match self.index.kind() {
            IndexKind::Datetime(..) => self.reindexed((*self.index).clone().with_tz(tz)),
            _ => Err(VolasError::DType(
                "set_index_tz requires a DatetimeIndex".into(),
            )),
        }
    }

    /// Reinterpret a naive `DatetimeIndex`'s **wall clock** as `tz` (or strip
    /// the timezone when `tz` is `None`), admitted against `budget`.
    #[doc(hidden)]
    pub fn tz_localize(
        &self,
        tz: Option<crate::tz::Tz>,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        self.reindexed(self.index.tz_localize(tz, budget)?)
    }

    fn reindexed(&self, index: Index) -> Result<DataFrame> {
        let (names, columns) = self.data_parts();
        DataFrame::new_series(names, columns, index)
    }
}

fn plan_gather_columns(
    columns: &[Column],
    positions: impl ExactSizeIterator<Item = usize> + Clone,
    mat: &mut crate::MaterializationPlan,
) -> Result<crate::PlanSlot> {
    let mut cache: [Option<(crate::ColumnIdentity, crate::BufferKind)>; 4] = [None; 4];
    let mut next_cache = 0usize;
    let first_slot = mat.next_slot();
    for col in columns {
        let id = col.storage_identity();
        let kind = if let Some((_, cached)) = cache.iter().flatten().find(|&&(k, _)| k == id) {
            *cached
        } else {
            let computed = col.gather_buffer_kind(positions.clone(), 0, 0)?;
            cache[next_cache] = Some((id, computed));
            next_cache = (next_cache + 1) & 3;
            computed
        };
        mat.push(kind, crate::SharingMode::Owned, crate::Lifetime::Persistent);
    }
    Ok(first_slot)
}

fn gather_columns_admitted(
    columns: &[Column],
    positions: impl ExactSizeIterator<Item = usize> + Clone,
    admitted: &mut crate::AdmittedPlan,
    first_slot: crate::PlanSlot,
    vector_slot: crate::PlanSlot,
) -> Result<Vec<Column>> {
    let mut output = admitted.alloc_vec(vector_slot, columns.len())?;
    for (i, column) in columns.iter().enumerate() {
        output.push(column.gather_admitted(positions.clone(), 0, 0, admitted, first_slot.offset(i))?);
    }
    Ok(output)
}
