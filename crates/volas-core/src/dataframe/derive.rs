//! Table derivations for [`DataFrame`]: row slices, gathers, column projections,
//! renames, casts, index changes, and timezone conversions.

use std::collections::HashMap;
use crate::index::SharedIndex;

use crate::buffer::StorageCharge;
use crate::column::{Column, MembershipInput};
use crate::error::{Result, VolasError};
use crate::index::{Index, IndexKind, RowStride};
use crate::materialization::MemoryBudget;

use super::{admit_layout, DataFrame};

/// An owned frame slice bound to the input range.
pub struct FrameSlicePlan<'a> {
    source: &'a DataFrame,
    start: usize,
    end: usize,
}

impl FrameSlicePlan<'_> {
    /// Copy the slice as a new table with the given index metadata on `budget`.
    pub fn execute(
        self,
        name: Option<String>,
        tz: crate::Tz,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        let mut scope = budget.scope();
        let (columns, columns_owner, index) = self
            .source
            .slice_columns_and_index_in(&self.source.columns, self.start, self.end, &mut scope)?;
        let index = SharedIndex::try_new_in(index.with_name(name).with_tz(tz), &mut scope)?;
        let mut frame = self.source.same_schema(columns, index)?;
        frame.columns_charge = StorageCharge::owned(columns_owner);
        frame.admit_schema_in(&mut scope)?;
        scope.commit();
        Ok(frame)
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
            schema_charge: self.schema_charge.clone(),
            columns_charge: crate::buffer::StorageCharge::default(),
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
        _resident: u128,
    ) -> Result<(DataFrame, u128)> {
        let start = start.min(self.height);
        let end = end.max(start).min(self.height);
        let total_bytes = self
            .columns
            .iter()
            .fold(0u128, |acc, col| acc.saturating_add(col.slice_bytes(start, end)))
            .saturating_add(self.index.slice_bytes(start, end));
        if total_bytes > 0 {
            drop(workspace.with_role("frame slice bytes").reserve(end - start, total_bytes)?);
        }
        let mut columns = workspace.with_role("frame columns").vec(self.columns.len())?;
        let mut bytes = 0u128;
        for col in &self.columns {
            let sliced = col.slice_workspace(start, end, workspace)?;
            bytes = bytes.saturating_add(sliced.allocated_bytes());
            columns.try_push(sliced, workspace)?;
        }
        let index = self.index.try_slice_workspace(start, end, workspace)?;
        bytes = bytes.saturating_add(index.allocated_bytes());
        let (columns, owner) = columns.into_parts();
        let mut frame = self.same_schema(columns, SharedIndex::try_new(index)?)?;
        frame.columns_charge = StorageCharge::owned(owner);
        Ok((frame, bytes))
    }

    fn slice_columns_and_index(
        &self,
        columns: &[Column],
        start: usize,
        end: usize,
    ) -> Result<(Vec<Column>, Index)> {
        let mut budget = MemoryBudget::host_default();
        let mut scope = budget.scope();
        let (columns, _owner, index) = self.slice_columns_and_index_in(columns, start, end, &mut scope)?;
        scope.commit();
        Ok((columns, index))
    }

    pub(super) fn slice_columns_and_index_in(
        &self,
        columns: &[Column],
        start: usize,
        end: usize,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<(Vec<Column>, crate::materialization::AllocationOwner, Index)> {
        let total_bytes = columns
            .iter()
            .fold(0u128, |acc, col| acc.saturating_add(col.slice_bytes(start, end)))
            .saturating_add(self.index.slice_bytes(start, end));
        if total_bytes > 0 {
            scope.admit_peak_and_commit(end - start, total_bytes, 0, "frame slice bytes")?;
        }
        let workspace = scope.workspace("frame slice bytes");
        let mut out = workspace.with_role("frame columns").vec(columns.len())?;
        for col in columns {
            out.try_push(col.slice_in(start, end, scope)?, &workspace)?;
        }
        let index = self.index.try_slice_in(start, end, scope)?;
        let (columns, owner) = out.into_parts();
        Ok((columns, owner, index))
    }

    /// Plan an owned slice for budgeted execution.
    #[doc(hidden)]
    pub fn plan_owned_slice<'a>(
        &'a self,
        start: usize,
        end: usize,
    ) -> FrameSlicePlan<'a> {
        let start = start.min(self.height);
        let end = end.max(start).min(self.height);
        FrameSlicePlan { source: self, start, end }
    }

    // --- selections of rows by position --------------------------------------------------

    /// Gather a positional stride. A range index carries its labels without a
    /// gather buffer, even when there are no columns or rows.
    #[doc(hidden)]
    pub fn take_data_stride_in_budget(
        &self,
        rows: RowStride, budget: &mut MemoryBudget,
    ) -> Result<Self> {
        rows.check(self.height)?;
        let mut scope = budget.scope();
        let frame = if let Some(index) = self.strided_index_without_label_storage(rows)? {
            self.gather_funded(rows.iter(), index, &mut scope)?
        } else {
            let workspace = scope.workspace("gather positions");
            let mut positions = workspace.vec(rows.iter().len())?;
            for row in rows.iter() {
                positions.try_push(row, &workspace)?;
            }
            self.take_in_budget(positions.as_slice(), &mut scope)?
        };
        scope.commit();
        Ok(frame)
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
    pub fn take_in_budget(&self, rows: &[usize], budget: &mut MemoryBudget) -> Result<Self> {
        self.index.validate_take(rows, budget)?;
        let mut scope = budget.scope();
        let index = self.index.gather_funded(rows.iter().copied(), &mut scope)?;
        let frame = self.gather_funded(rows.iter().copied(), index, &mut scope)?;
        scope.commit();
        Ok(frame)
    }

    fn gather_funded(
        &self, rows: impl ExactSizeIterator<Item = usize> + Clone, index: Index,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<Self> {
        let count = rows.len();
        let mut last_id: Option<(crate::column::ColumnIdentity, u128)> = None;
        let mut gather_bytes = 0u128;
        for col in &self.columns {
            let id = col.storage_identity();
            let bytes = match last_id {
                Some((prev, cached)) if prev == id => cached,
                _ => {
                    let computed = match col.dtype() {
                        crate::DType::Utf8 => {
                            let payload = rows.clone().fold(0u128, |acc, r| {
                                acc.saturating_add(col.str_at(r).map_or(0, str::len) as u128)
                            });
                            payload.saturating_add((count as u128).saturating_add(1).saturating_mul(8))
                        }
                        dtype => (count as u128)
                            .saturating_mul(crate::column::capacity::fixed_elem_bytes(dtype) as u128),
                    };
                    last_id = Some((id, computed));
                    computed
                }
            };
            gather_bytes = gather_bytes.saturating_add(bytes);
        }
        if gather_bytes > 0 {
            scope.admit_peak_and_commit(count, gather_bytes, 0, "selected frame columns")?;
        }
        let workspace = scope.workspace("selected frame columns");
        let mut columns = workspace.vec(self.width())?;
        for column in &self.columns {
            columns.try_push(column.gather_funded(rows.clone(), scope)?, &workspace)?;
        }
        let index = SharedIndex::try_new_in(index, scope)?;
        let (columns, owner) = columns.into_parts();
        let mut frame = self.same_schema(columns, index)?;
        frame.columns_charge = crate::buffer::StorageCharge::owned(owner);
        frame.admit_storage_in(scope)?;
        Ok(frame)
    }

    // --- column projections ----------------------------------------------------------------

    /// Build a new frame over this frame's column names and index holding freshly
    /// transformed or cast `columns`.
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
        self.same_schema(columns, self.index.clone())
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
    ) -> Result<Self> {
        let start = start.min(self.height);
        let end = end.max(start).min(self.height);
        let mut scope = budget.scope();
        if names == self.names() {
            if start == 0 && end == self.height {
                let frame = self.try_clone_in_budget(&mut scope)?;
                scope.commit();
                return Ok(frame);
            }
            let index = self.index.slice_funded(start, end, &mut scope)?;
            let frame = self.gather_funded(start..end, index, &mut scope)?;
            scope.commit();
            return Ok(frame);
        }
        Self::validate_schema_names(names.iter().map(String::as_str), |name| {
            self.require_column_pos(name).map(drop)
        }, &scope)?;
        let whole = start == 0 && end == self.height;
        if !whole {
            let total_bytes = names
                .iter()
                .fold(0u128, |acc, name| {
                    acc.saturating_add(self.columns[self.name_to_idx[name]].slice_bytes(start, end))
                })
                .saturating_add(self.index.slice_bytes(start, end));
            if total_bytes > 0 {
                scope.admit_peak_and_commit(end - start, total_bytes, 0, "projected frame columns")?;
            }
        }
        let workspace = scope.workspace("projected frame columns");
        let mut columns = workspace.vec(names.len())?;
        for name in names {
            let column = &self.columns[self.name_to_idx[name]];
            let selected = if whole { column.clone() } else { column.gather_funded(start..end, &mut scope)? };
            columns.try_push(selected, &workspace)?;
        }
        let index = if whole {
            self.index.clone()
        } else {
            let index = self.index.slice_funded(start, end, &mut scope)?;
            SharedIndex::try_new_in(index, &mut scope)?
        };
        let (columns, owner) = columns.into_parts();
        let copied = Self::fund_names(names.len(), names.iter().map(String::as_str), &mut scope)?;
        let mut frame = Self::assemble_schema(copied, columns, index, end - start, &mut scope)?;
        frame.columns_charge = crate::buffer::StorageCharge::owned(owner);
        frame.admit_storage_in(&mut scope)?;
        scope.commit();
        Ok(frame)
    }

    pub fn isin_many(
        &self, candidates: &[MembershipInput<'_>], budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let mut scope = budget.scope();
        let output_bytes = (self.width() as u128).saturating_mul(self.height as u128);
        if output_bytes > 0 {
            scope.admit_peak_and_commit(self.height, output_bytes, 0, "membership result columns")?;
        }
        let mut lookups: [_; crate::DType::ALL.len()] = std::array::from_fn(|_| None);
        let workspace = scope.workspace("membership result columns");
        let mut columns = workspace.vec(self.width())?;
        for column in &self.columns {
            let dtype = column.dtype();
            let index = crate::DType::ALL.iter().position(|&value| value == dtype).expect("canonical dtype");
            let probes = &mut lookups[index];
            if probes.is_none() {
                *probes = Some(crate::column::Membership::new(dtype, candidates, &mut scope)?);
            }
            let output = probes.as_ref().expect("dtype probes").apply(column, &mut scope)?;
            columns.try_push(output, &workspace)?;
        }
        let (columns, owner) = columns.into_parts();
        let mut frame = self.same_schema(columns, self.index.clone())?;
        frame.columns_charge = StorageCharge::owned(owner);
        frame.admit_storage_in(&mut scope)?;
        scope.commit();
        Ok(frame)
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
        let workspace = scope.workspace("renamed frame columns");
        let mut columns = workspace.vec(self.width())?;
        for column in &self.columns {
            columns.try_push(column.clone(), &workspace)?;
        }
        let (columns, owner) = columns.into_parts();
        let mut frame = Self::assemble_schema(names, columns, self.index.clone(), self.height(), &mut scope)?;
        frame.columns_charge = StorageCharge::owned(owner);
        frame.admit_storage_in(&mut scope)?;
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
        let ws = budget.workspace("cast positions");
        let mut seen = None;
        for (i, &(pos, _)) in targets.iter().enumerate() {
            crate::bounds::check_pos(pos, self.width(), "column position")?;
            let new = if i < inline.len() {
                let new = !inline[..i].contains(&pos);
                inline[i] = pos;
                new
            } else {
                if seen.is_none() {
                    let mut set = ws.hash_set::<usize>(targets.len())?;
                    for &prev in &inline {
                        set.try_insert(prev, &ws)?;
                    }
                    seen = Some(set);
                }
                seen.as_mut().unwrap().try_insert(pos, &ws)?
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
        for &(pos, target) in targets {
            target.check(self.columns[pos].dtype())?;
        }
        let mut scope = budget.scope();
        let mut last: Option<(crate::column::ColumnIdentity, crate::DType, u128)> = None;
        let mut cast_bytes = 0u128;
        for &(pos, target) in targets {
            let col = &self.columns[pos];
            let id = col.storage_identity();
            let bytes = match last {
                Some((prev_id, prev_dtype, cached))
                    if prev_id == id && prev_dtype == target.dtype() =>
                {
                    cached
                }
                _ => {
                    let computed = target.preflight_bytes(col);
                    last = Some((id, target.dtype(), computed));
                    computed
                }
            };
            cast_bytes = cast_bytes.saturating_add(bytes);
        }
        if cast_bytes > 0 {
            scope.admit_peak_and_commit(self.height(), cast_bytes, 0, "cast columns")?;
        }
        let mut result = self.try_clone_in_budget(&mut scope)?;
        for &(pos, target) in targets {
            result.columns[pos] = self.columns[pos].astype_in_budget(target, &mut scope)?;
        }
        scope.commit();
        Ok(result)
    }

    /// Apply one column operation to every column under `budget`, projecting
    /// remaining shared-identity columns before allocating them.
    #[doc(hidden)]
    pub fn map_columns<E>(
        &self,
        role: &'static str,
        budget: &mut crate::MemoryBudget,
        apply: impl FnMut(usize, &Column, &mut crate::MemoryBudget) -> std::result::Result<Column, E>,
    ) -> Result<std::result::Result<Vec<Column>, E>> {
        self.map_columns_with_preflight(role, budget, |_, _| 0, apply)
    }

    /// Apply one column operation to every column under `budget` after admitting
    /// the summed `preflight` lower bound across all columns up front.
    #[doc(hidden)]
    pub fn map_columns_with_preflight<E>(
        &self,
        role: &'static str,
        budget: &mut crate::MemoryBudget,
        mut preflight: impl FnMut(usize, &Column) -> u128,
        mut apply: impl FnMut(usize, &Column, &mut crate::MemoryBudget) -> std::result::Result<Column, E>,
    ) -> Result<std::result::Result<Vec<Column>, E>> {
        let mut scope = budget.scope();
        let lower_bytes = self
            .columns()
            .iter()
            .enumerate()
            .fold(0u128, |acc, (pos, col)| acc.saturating_add(preflight(pos, col)));
        if lower_bytes > 0 {
            scope.admit_peak_and_commit(self.height(), lower_bytes, 0, role)?;
        }
        let ws = scope.workspace(role);
        let mut columns = ws.vec::<Column>(self.width())?;
        let mut group_bytes: Option<crate::materialization::AdmittedHashMap<crate::column::ColumnIdentity, u128>> = None;
        let mut remaining_projected = 0u128;
        for (pos, col) in self.columns().iter().enumerate() {
            match apply(pos, col, &mut scope) {
                Ok(out) => {
                    out.admit_storage_in(&mut scope)?;
                    let id = col.storage_identity();
                    if let Some(&per_col) = group_bytes.as_ref().and_then(|map| map.get(&id)) {
                        remaining_projected = remaining_projected.saturating_sub(per_col);
                    } else {
                        let new_bytes = out.new_storage_bytes(col);
                        if new_bytes > 0 {
                            let remaining = self.columns()[pos + 1..]
                                .iter()
                                .filter(|other| other.storage_identity() == id)
                                .count();
                            if remaining > 0 {
                                remaining_projected = remaining_projected
                                    .saturating_add((remaining as u128).saturating_mul(new_bytes));
                                scope.admit_peak_and_commit(
                                    self.height(),
                                    remaining_projected,
                                    0,
                                    role,
                                )?;
                                let map = match &mut group_bytes {
                                    Some(map) => map,
                                    None => group_bytes.insert(ws.hash_map(1)?),
                                };
                                map.try_insert(id, new_bytes, &ws)?;
                            }
                        }
                    }
                    columns.try_push(out, &ws)?;
                }
                Err(error) => return Ok(Err(error)),
            }
        }
        drop(group_bytes);
        scope.commit();
        Ok(Ok(columns.into_parts().0))
    }

    /// Linearly interpolate every numeric column under one `budget`.
    #[doc(hidden)]
    pub fn interpolate_in_budget(&self, budget: &mut crate::MemoryBudget) -> Result<DataFrame> {
        for col in self.columns() {
            col.require_numeric()?;
        }
        let mut scope = budget.scope();
        let output_bytes = (self.width() as u128)
            .saturating_mul(self.height as u128)
            .saturating_mul(std::mem::size_of::<f64>() as u128);
        if output_bytes > 0 {
            scope.admit_peak_and_commit(self.height, output_bytes, 0, "interpolated frame bytes")?;
        }
        let workspace = scope.workspace("interpolated frame bytes");
        let mut cols = workspace.vec(self.width())?;
        for col in self.columns() {
            cols.try_push(col.interpolate(&mut scope)?, &workspace)?;
        }
        let (cols, owner) = cols.into_parts();
        let mut frame = self.same_schema(cols, self.index.clone())?;
        frame.columns_charge = StorageCharge::owned(owner);
        frame.admit_schema_in(&mut scope)?;
        self.index.admit_storage_in(&mut scope)?;
        scope.commit();
        Ok(frame)
    }

    /// Move column `name` into the row index on the caller's budget.
    #[doc(hidden)]
    pub fn set_index_in_budget(&self, name: &str, budget: &mut MemoryBudget) -> Result<Self> {
        let pos = self.require_column_pos(name)?;
        let labels = &self.columns[pos];
        labels.dtype().check_label()?;
        let mut scope = budget.scope();
        let width = self.width() - 1;
        let names = Self::fund_names(width, self.names.iter().enumerate()
            .filter(|&(i, _)| i != pos).map(|(_, name)| name.as_str()), &mut scope)?;
        let index_name_workspace = scope.workspace("index name");
        let index_name_storage = index_name_workspace.reserve(1, name.len() as u128)?;
        let index_name = Self::copy_name(name)?;
        let labels = if labels.dtype() == crate::DType::I32 {
            let widened = labels.convert_lossless(crate::DType::I64, &mut scope)?;
            Index::from_column_tz_in_budget(&widened, crate::Tz::Naive, &scope)?
        } else {
            Index::from_column_tz_in_budget(labels, crate::Tz::Naive, &scope)?
        };
        let index = SharedIndex::try_new_in(labels.with_name(Some(index_name)), &mut scope)?;
        drop(index_name_storage);
        let workspace = scope.workspace("set_index frame columns");
        let mut columns = workspace.vec(width)?;
        for (i, column) in self.columns.iter().enumerate() {
            if i != pos { columns.try_push(column.clone(), &workspace)?; }
        }
        let (columns, owner) = columns.into_parts();
        let mut frame = Self::assemble_schema(names, columns, index, self.height, &mut scope)?;
        frame.columns_charge = crate::buffer::StorageCharge::owned(owner);
        frame.admit_storage_in(&mut scope)?;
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
    ) -> Result<Self> {
        if let Some(label) = label {
            if self.has_column(label) {
                return Err(VolasError::Value(format!(
                    "reset_index: column name {label:?} already exists (would duplicate)"
                )));
            }
        }
        let mut scope = budget.scope();
        let width = self.width() + usize::from(label.is_some());
        let names = Self::fund_names(width, label.into_iter().chain(self.names.iter().map(String::as_str)), &mut scope)?;
        let workspace = scope.workspace("reset_index frame columns");
        let mut columns = workspace.vec(width)?;
        if label.is_some() {
            columns.try_push(self.index.to_column_in_budget(&mut scope)?, &workspace)?;
        }
        for column in &self.columns {
            columns.try_push(column.clone(), &workspace)?;
        }
        let index = SharedIndex::try_new_in(Index::positional(self.height)?, &mut scope)?;
        let (columns, owner) = columns.into_parts();
        let mut frame = Self::assemble_schema(names, columns, index, self.height, &mut scope)?;
        frame.columns_charge = crate::buffer::StorageCharge::owned(owner);
        frame.admit_storage_in(&mut scope)?;
        scope.commit();
        Ok(frame)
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
