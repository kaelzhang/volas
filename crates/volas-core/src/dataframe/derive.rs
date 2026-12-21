//! Table derivations for [`DataFrame`]: row slices, gathers, column projections,
//! renames, casts, index changes, and timezone conversions.

use std::collections::HashMap;
use crate::index::SharedIndex;

use crate::buffer::StorageCharge;
use crate::column::{Column, MembershipInput};
use crate::error::{Result, VolasError};
use crate::index::{Index, IndexKind, RowStride};
use crate::materialization::{AdmittedVec, AllocSink, MemoryBudget};

use super::{admit_layout, DataFrame};

/// Pure per-column byte planner for [`DataFrame::map_columns_planned`].
#[doc(hidden)]
pub trait ColumnMapPlan {
    /// Expected output bytes for column `col` at position `pos`.
    fn column_bytes(&self, pos: usize, col: &Column) -> u128;
}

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
        let (columns, index) = self
            .source
            .slice_columns_and_index_in(&self.source.columns, self.start, self.end, &mut scope)?;
        let index =
            SharedIndex::try_new_in_budget(index.with_name(name).with_tz(tz), scope.budget_mut())?;
        let mut frame = self.source.same_schema_admitted(columns, index, &mut scope)?;
        frame.serving_leases.merge(scope.commit_leased()?)?;
        Ok(frame)
    }
}

impl DataFrame {
    /// Build a frame that shares this frame's names and lookup over already-funded
    /// `columns` and `index`, admitting shared schema/index/columns onto `scope`
    /// and attaching their [`crate::ServingLeases`] (`V-02`).
    #[doc(hidden)]
    pub fn same_schema_admitted(
        &self,
        columns: AdmittedVec<Column>,
        index: SharedIndex,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<DataFrame> {
        let (columns, owner) = columns.into_parts();
        let mut frame = self.same_schema_with_charge(columns, StorageCharge::owned(owner), index)?;
        let mut inner = scope.nested_scope();
        frame.admit_schema_in(&mut inner)?;
        frame.index.admit_storage_in(&mut inner)?;
        for col in &frame.columns {
            col.admit_storage_in(&mut inner)?;
        }
        frame.serving_leases = inner.commit_leased()?;
        Ok(frame)
    }

    pub(super) fn same_schema_with_charge(
        &self,
        columns: Vec<Column>,
        columns_charge: StorageCharge,
        index: SharedIndex,
    ) -> Result<DataFrame> {
        if columns.len() != self.names.len() {
            return Err(VolasError::Shape(format!(
                "{} names but {} columns",
                self.names.len(),
                columns.len()
            )));
        }
        let height = index.len();
        for (name, col) in self.names.iter().zip(&columns) {
            if col.len() != height {
                return Err(VolasError::Shape(format!(
                    "column \"{name}\" has length {} but index length is {height}",
                    col.len()
                )));
            }
            admit_layout(name, col)?;
        }
        Ok(DataFrame {
            names: self.names.clone(),
            name_to_idx: self.name_to_idx.clone(),
            schema_charge: self.schema_charge.clone(),
            columns_charge,
            columns,
            index,
            height,
            serving_leases: crate::ServingLeases::default(),
            ar7_columns_hold: crate::budget::MemoryHold::empty(),
            ar7_schema_hold: self.ar7_schema_hold.clone(),
            ar7_leases: crate::budget::LeaseBag::empty(),
        })
    }

    fn new_series(names: Vec<String>, columns: Vec<Column>, index: Index) -> Result<DataFrame> {
        DataFrame::new(names, columns, Some(index))
    }

    fn data_parts(&self) -> (Vec<String>, Vec<Column>) {
        ((*self.names).clone(), self.columns.clone())
    }

    /// Materialize scratch rows and report the retained column and index buffer
    /// bytes while they are live.
    #[doc(hidden)]
    pub fn slice_data_for_execution(
        &self,
        start: usize,
        end: usize,
        sink: &mut AllocSink<'_, '_>,
        _resident: u128,
    ) -> Result<(DataFrame, u128)> {
        use crate::materialization::{AllocLayout, AllocPlan, VecLayout};
        let start = start.min(self.height);
        let end = end.max(start).min(self.height);
        let mut total_bytes = VecLayout::<Column>::new(self.columns.len())
            .exact_bytes()?
            .saturating_add(self.index.slice_batch_bytes(start, end))
            .saturating_add(SharedIndex::BYTES)
            .saturating_add(self.index.name_capacity());
        for col in &self.columns {
            total_bytes = total_bytes.saturating_add(col.slice_with_spare_batch_bytes(start, end, 0)?);
        }
        struct SliceExecLayout<'a> {
            frame: &'a DataFrame,
            start: usize,
            end: usize,
            total_bytes: u128,
        }
        impl AllocLayout for SliceExecLayout<'_> {
            type Output = (AdmittedVec<Column>, SharedIndex, u128);
            fn exact_bytes(&self) -> Result<u128> {
                Ok(self.total_bytes)
            }
            fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
                let mut columns = sink.vec::<Column>(self.frame.columns.len())?;
                let mut bytes = 0u128;
                for col in &self.frame.columns {
                    let sliced = col.slice_in(self.start, self.end, sink)?;
                    bytes = bytes.saturating_add(sliced.allocated_bytes());
                    columns.push_reserved(sliced);
                }
                let index = self.frame.index.try_slice_in(self.start, self.end, sink)?;
                bytes = bytes.saturating_add(index.allocated_bytes());
                let index = SharedIndex::try_new_in(index, sink)?;
                Ok((columns, index, bytes))
            }
        }
        let mut plan = AllocPlan::empty();
        let tok = plan.output(SliceExecLayout { frame: self, start, end, total_bytes })?;
        let funded = plan.fund(sink.scope_mut(), "frame slice bytes", end - start)?;
        let (columns, index, bytes) = funded.alloc(tok)?;
        drop(funded);
        let frame = self.same_schema_admitted(columns, index, sink.scope_mut())?;
        Ok((frame, bytes))
    }

    pub(super) fn slice_columns_and_index_in(
        &self,
        columns: &[Column],
        start: usize,
        end: usize,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<(AdmittedVec<Column>, Index)> {
        use crate::materialization::{AllocLayout, AllocPlan, VecLayout};
        let mut total_bytes = VecLayout::<Column>::new(columns.len())
            .exact_bytes()?
            .saturating_add(self.index.slice_batch_bytes(start, end));
        for col in columns {
            total_bytes = total_bytes.saturating_add(col.slice_with_spare_batch_bytes(start, end, 0)?);
        }
        struct SliceColsLayout<'a> {
            frame: &'a DataFrame,
            columns: &'a [Column],
            start: usize,
            end: usize,
            total_bytes: u128,
        }
        impl AllocLayout for SliceColsLayout<'_> {
            type Output = (AdmittedVec<Column>, Index);
            fn exact_bytes(&self) -> Result<u128> {
                Ok(self.total_bytes)
            }
            fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
                let mut out = sink.vec::<Column>(self.columns.len())?;
                for col in self.columns {
                    out.push_reserved(col.slice_with_spare_in(self.start, self.end, 0, sink)?);
                }
                let index = self.frame.index.try_slice_in(self.start, self.end, sink)?;
                Ok((out, index))
            }
        }
        let mut plan = AllocPlan::empty();
        let tok = plan.output(SliceColsLayout { frame: self, columns, start, end, total_bytes })?;
        let funded = plan.fund(scope, "frame slice bytes", end - start)?;
        funded.alloc(tok)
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
            let positions = {
                let mut sink = scope.sink("gather positions");
                let mut positions = sink.vec(rows.iter().len())?;
                for row in rows.iter() {
                    positions.push_reserved(row);
                }
                positions
            };
            self.take_in_budget(positions.as_slice(), scope.budget_mut())?
        };
        scope.commit();
        Ok(frame)
    }

    // If the selected step does not fit i64, the label buffer must be
    // materialized inside the same budgeted gather as the columns.
    pub(super) fn strided_index_without_label_storage(&self, stride: crate::index::RowStride) -> Result<Option<Index>> {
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
        let index = {
            let mut sink = scope.sink("index gather");
            self.index.gather_in(rows.iter().copied(), &mut sink)?
        };
        let frame = self.gather_funded(rows.iter().copied(), index, &mut scope)?;
        scope.commit();
        Ok(frame)
    }

    fn gather_funded(
        &self, rows: impl ExactSizeIterator<Item = usize> + Clone, index: Index,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<Self> {
        use crate::materialization::{AllocLayout, AllocPlan, Utf8BufferLayout, ValidityLayout, VecLayout};
        let count = rows.len();
        let mut last_id: Option<(crate::column::ColumnIdentity, bool, u128)> = None;
        let mut gather_bytes = VecLayout::<Column>::new(self.width())
            .exact_bytes()?
            .saturating_add(SharedIndex::BYTES)
            .saturating_add(index.name_capacity());
        for col in &self.columns {
            let id = col.storage_identity();
            let missing = col.has_missing();
            let bytes = match last_id {
                Some((prev, prev_missing, cached)) if prev == id && prev_missing == missing => cached,
                _ => {
                    let payload = match col.dtype() {
                        crate::DType::Utf8 => {
                            let data_len = rows
                                .clone()
                                .try_fold(0usize, |acc, r| {
                                    acc.checked_add(col.str_at(r).map_or(0, str::len))
                                })
                                .ok_or_else(|| crate::materialization::capacity_overflow("string bytes"))?;
                            Utf8BufferLayout::new(count, data_len).exact_bytes()?
                        }
                        dtype => crate::column::capacity::fixed_buffer_bytes(dtype, count),
                    };
                    let val = if missing && count > 0 {
                        ValidityLayout::new(count).exact_bytes()?
                    } else {
                        0
                    };
                    let computed = payload.saturating_add(val);
                    last_id = Some((id, missing, computed));
                    computed
                }
            };
            gather_bytes = gather_bytes.saturating_add(bytes);
        }
        struct GatherLayout<'a, I> {
            frame: &'a DataFrame,
            rows: I,
            index: Index,
            gather_bytes: u128,
        }
        impl<I: ExactSizeIterator<Item = usize> + Clone> AllocLayout for GatherLayout<'_, I> {
            type Output = (AdmittedVec<Column>, SharedIndex);
            fn exact_bytes(&self) -> Result<u128> {
                Ok(self.gather_bytes)
            }
            fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
                let mut columns = sink.vec::<Column>(self.frame.width())?;
                for column in &self.frame.columns {
                    columns.push_reserved(column.gather_in(self.rows.clone(), sink)?);
                }
                let index = SharedIndex::try_new_in(self.index, sink)?;
                Ok((columns, index))
            }
        }
        let mut inner = scope.nested_scope();
        let mut plan = AllocPlan::empty();
        let tok = plan.output(GatherLayout { frame: self, rows, index, gather_bytes })?;
        let funded = plan.fund(&mut inner, "selected frame columns", count)?;
        let (columns, index) = funded.alloc(tok)?;
        drop(funded);
        let mut frame = self.same_schema_admitted(columns, index, &mut inner)?;
        frame.serving_leases.merge(inner.commit_leased()?)?;
        Ok(frame)
    }

    // --- column projections ----------------------------------------------------------------

    /// Build a new frame over this frame's column names and index holding freshly
    /// transformed or cast `columns`.
    #[doc(hidden)]
    pub fn derive_new_series_columns(&self, columns: Vec<Column>) -> Result<DataFrame> {
        self.same_schema_with_charge(columns, StorageCharge::default(), self.index.clone())
    }

    /// Project columns `names` over the bounded row range `[start, end)`.
    #[doc(hidden)]
    pub fn project_in_budget(
        &self, names: &[String], start: usize, end: usize, budget: &mut MemoryBudget,
    ) -> Result<Self> {
        use crate::materialization::{AllocLayout, AllocPlan, VecLayout};
        let start = start.min(self.height);
        let end = end.max(start).min(self.height);
        let mut scope = budget.scope();
        if names == self.names() {
            if start == 0 && end == self.height {
                let frame = self.try_clone_in_budget(scope.budget_mut())?;
                scope.commit();
                return Ok(frame);
            }
            let index = self.index.try_slice_in_budget(start, end, scope.budget_mut())?;
            let frame = self.gather_funded(start..end, index, &mut scope)?;
            scope.commit();
            return Ok(frame);
        }
        Self::validate_schema_names(names.iter().map(String::as_str), |name| {
            self.require_column_pos(name).map(drop)
        }, scope.budget_mut())?;
        let whole = start == 0 && end == self.height;
        let (columns, index) = if whole {
            let mut sink = scope.sink("projected frame columns");
            let mut columns = sink.vec(names.len())?;
            for name in names {
                columns.push_reserved(self.columns[self.name_to_idx[name]].clone());
            }
            (columns, self.index.clone())
        } else {
            let mut total_bytes = VecLayout::<Column>::new(names.len())
                .exact_bytes()?
                .saturating_add(self.index.slice_batch_bytes(start, end))
                .saturating_add(SharedIndex::BYTES)
                .saturating_add(self.index.name_capacity());
            for name in names {
                let column = &self.columns[self.name_to_idx[name]];
                total_bytes = total_bytes
                    .saturating_add(column.gather_slice_with_spare_batch_bytes(start, end, 0)?);
            }
            struct ProjectLayout<'a> {
                frame: &'a DataFrame,
                names: &'a [String],
                start: usize,
                end: usize,
                total_bytes: u128,
            }
            impl AllocLayout for ProjectLayout<'_> {
                type Output = (AdmittedVec<Column>, SharedIndex);
                fn exact_bytes(&self) -> Result<u128> {
                    Ok(self.total_bytes)
                }
                fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
                    let mut columns = sink.vec::<Column>(self.names.len())?;
                    for name in self.names {
                        let column = &self.frame.columns[self.frame.name_to_idx[name]];
                        columns.push_reserved(column.gather_in(self.start..self.end, sink)?);
                    }
                    let index = self.frame.index.try_slice_in(self.start, self.end, sink)?;
                    let index = SharedIndex::try_new_in(index, sink)?;
                    Ok((columns, index))
                }
            }
            let mut plan = AllocPlan::empty();
            let tok = plan.output(ProjectLayout { frame: self, names, start, end, total_bytes })?;
            let funded = plan.fund(&mut scope, "projected frame columns", end - start)?;
            funded.alloc(tok)?
        };
        let (columns, owner) = columns.into_parts();
        let copied = Self::fund_names(names.len(), names.iter().map(String::as_str), &mut scope)?;
        let mut frame = Self::assemble_schema(copied, columns, index, end - start, &mut scope)?;
        frame.columns_charge = crate::buffer::StorageCharge::owned(owner);
        frame.admit_storage_in(&mut scope)?;
        frame.serving_leases = scope.commit_leased()?;
        Ok(frame)
    }

    pub fn isin_many(
        &self, candidates: &[MembershipInput<'_>], budget: &mut MemoryBudget,
    ) -> Result<Self> {
        use crate::materialization::{AllocLayout, AllocPlan, BufferLayout, VecLayout};
        let mut scope = budget.scope();
        let output_bytes = (self.width() as u128)
            .saturating_mul(BufferLayout::<bool>::new(self.height).exact_bytes()?)
            .saturating_add(VecLayout::<Column>::new(self.width()).exact_bytes()?);
        let output_hold = scope
            .sink("membership result columns")
            .reserve(self.height, output_bytes)?;
        let mut lookups: [_; crate::DType::ALL.len()] = std::array::from_fn(|_| None);
        for column in &self.columns {
            let dtype = column.dtype();
            let index = crate::DType::ALL.iter().position(|&value| value == dtype).expect("canonical dtype");
            if lookups[index].is_none() {
                lookups[index] = Some(crate::column::Membership::new(dtype, candidates, &mut scope)?);
            }
        }
        struct IsinLayout<'a> {
            frame: &'a DataFrame,
            lookups: [Option<crate::column::Membership<'a>>; crate::DType::ALL.len()],
            output_bytes: u128,
        }
        impl AllocLayout for IsinLayout<'_> {
            type Output = AdmittedVec<Column>;
            fn exact_bytes(&self) -> Result<u128> {
                Ok(self.output_bytes)
            }
            fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<AdmittedVec<Column>> {
                let mut columns = sink.vec::<Column>(self.frame.width())?;
                for column in &self.frame.columns {
                    let dtype = column.dtype();
                    let index = crate::DType::ALL.iter().position(|&value| value == dtype).expect("canonical dtype");
                    let output = self.lookups[index]
                        .as_ref()
                        .expect("dtype probes")
                        .apply_in(column, sink)?;
                    columns.push_reserved(output);
                }
                Ok(columns)
            }
        }
        let mut plan = AllocPlan::empty();
        let tok = plan.output(IsinLayout { frame: self, lookups, output_bytes })?;
        let funded = plan.fund_with_holds(&mut scope, "membership result columns", self.height, [output_hold])?;
        let columns = funded.alloc(tok)?;
        drop(funded);
        let mut frame = self.same_schema_admitted(columns, self.index.clone(), &mut scope)?;
        frame.serving_leases.merge(scope.commit_leased()?)?;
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
        self.project_in_budget(&keep, 0, self.height, &mut MemoryBudget::tracked())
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
        let columns = {
            let mut sink = scope.sink("renamed frame columns");
            let mut columns = sink.vec(self.width())?;
            for column in &self.columns {
                columns.push_reserved(column.clone());
            }
            columns
        };
        let (columns, owner) = columns.into_parts();
        let mut frame = Self::assemble_schema(names, columns, self.index.clone(), self.height(), &mut scope)?;
        frame.columns_charge = StorageCharge::owned(owner);
        frame.admit_storage_in(&mut scope)?;
        frame.serving_leases = scope.commit_leased()?;
        Ok(frame)
    }

    fn validate_cast_positions(
        &self,
        targets: &[(usize, crate::CastTarget<'_>)],
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        // Narrow casts validate without a heap directory.
        let mut inline = [0; 8];
        let mut scope = budget.scope();
        {
            let mut sink = scope.sink("cast positions");
            let mut seen = None;
            for (i, &(pos, _)) in targets.iter().enumerate() {
                crate::bounds::check_pos(pos, self.width(), "column position")?;
                let new = if i < inline.len() {
                    let new = !inline[..i].contains(&pos);
                    inline[i] = pos;
                    new
                } else {
                    if seen.is_none() {
                        let mut set = sink.hash_set::<usize, crate::SeededHashBuilder>(targets.len())?;
                        for &prev in &inline {
                            set.try_insert(prev, &mut sink)?;
                        }
                        seen = Some(set);
                    }
                    seen.as_mut().unwrap().try_insert(pos, &mut sink)?
                };
                if !new {
                    return Err(VolasError::Value(format!("duplicate column position {pos}")));
                }
            }
        }
        scope.commit();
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
        self.cast_columns_with_role(targets, "cast columns", budget)
    }

    #[doc(hidden)]
    pub fn cast_columns_with_role(
        &self,
        targets: &[(usize, crate::CastTarget<'_>)],
        role: &'static str,
        budget: &mut crate::MemoryBudget,
    ) -> Result<DataFrame> {
        use crate::materialization::{AllocLayout, AllocPlan, VecLayout};
        self.validate_cast_positions(targets, budget)?;
        for &(pos, target) in targets {
            target.check(self.columns[pos].dtype())?;
        }
        let mut scope = budget.scope();
        let mut last: Option<(crate::column::ColumnIdentity, crate::CastTarget<'_>, u128, u128, bool)> = None;
        let dir_bytes = VecLayout::<Column>::new(self.width()).exact_bytes()?;
        let mut cast_bytes = dir_bytes;
        let mut output_only_bytes = dir_bytes;
        let mut has_strptime = false;
        for &(pos, target) in targets {
            let col = &self.columns[pos];
            let id = col.storage_identity();
            let (bytes, out_bytes, strptime) = match last {
                Some((prev_id, prev_target, cached, cached_out, cached_sp))
                    if prev_id == id && prev_target == target =>
                {
                    (cached, cached_out, cached_sp)
                }
                _ => {
                    let cast_plan = crate::column::CastPlan::for_column_target(col, target)?;
                    let computed = cast_plan.peak_bytes();
                    let out = cast_plan.output_only_bytes();
                    let sp = cast_plan.has_strptime();
                    last = Some((id, target, computed, out, sp));
                    (computed, out, sp)
                }
            };
            cast_bytes = cast_bytes.saturating_add(bytes);
            output_only_bytes = output_only_bytes.saturating_add(out_bytes);
            has_strptime |= strptime;
        }
        struct CastColsLayout<'a> {
            frame: &'a DataFrame,
            targets: &'a [(usize, crate::CastTarget<'a>)],
            cast_bytes: u128,
        }
        impl AllocLayout for CastColsLayout<'_> {
            type Output = AdmittedVec<Column>;
            fn exact_bytes(&self) -> Result<u128> {
                Ok(self.cast_bytes)
            }
            fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<AdmittedVec<Column>> {
                let mut columns = sink.vec::<Column>(self.frame.width())?;
                for column in &self.frame.columns {
                    columns.push_reserved(column.clone());
                }
                for &(pos, target) in self.targets {
                    columns.as_mut_slice()[pos] = self.frame.columns[pos].astype_in(target, sink)?;
                }
                Ok(columns)
            }
        }
        let mut plan = AllocPlan::empty();
        let tok = plan.output(CastColsLayout { frame: self, targets, cast_bytes })?;
        let fund_role = if has_strptime && scope.ledger().limit() >= output_only_bytes {
            "strptime format tokens"
        } else {
            role
        };
        let funded = plan.fund(&mut scope, fund_role, self.height)?;
        let columns = funded.alloc(tok)?;
        drop(funded);
        let mut result = self.same_schema_admitted(columns, self.index.clone(), &mut scope)?;
        result.serving_leases.merge(scope.commit_leased()?)?;
        Ok(result)
    }

    /// Apply one column operation to every column in streaming order under
    /// `sink`, invoking `apply` once per column with no cross-column
    /// extrapolation.
    #[doc(hidden)]
    pub fn map_columns_in<E>(
        &self,
        sink: &mut AllocSink<'_, '_>,
        mut apply: impl FnMut(usize, &Column, &mut AllocSink<'_, '_>) -> std::result::Result<Column, E>,
    ) -> Result<std::result::Result<AdmittedVec<Column>, E>> {
        let mut columns = sink.vec::<Column>(self.width())?;
        for (pos, col) in self.columns().iter().enumerate() {
            match apply(pos, col, sink) {
                Ok(out) => {
                    out.admit_storage_in(sink.scope_mut())?;
                    columns.push_reserved(out);
                }
                Err(error) => return Ok(Err(error)),
            }
        }
        Ok(Ok(columns))
    }

    /// Apply one column operation to every column under `budget` after
    /// pre-reserving the exact planned bytes across all columns up front
    /// (invoking `plan.column_bytes` once per column).
    #[doc(hidden)]
    pub fn map_columns_planned<E>(
        &self,
        role: &'static str,
        plan: &dyn ColumnMapPlan,
        budget: &mut MemoryBudget,
        apply: impl FnMut(usize, &Column, &mut AllocSink<'_, '_>) -> std::result::Result<Column, E>,
    ) -> Result<std::result::Result<AdmittedVec<Column>, E>> {
        use crate::materialization::{AllocLayout, AllocPlan, VecLayout};
        let mut planned = VecLayout::<Column>::new(self.width()).exact_bytes()?;
        for (pos, col) in self.columns().iter().enumerate() {
            planned = planned.saturating_add(plan.column_bytes(pos, col));
        }
        struct MapLayout<'a, F> {
            frame: &'a DataFrame,
            planned: u128,
            apply: F,
        }
        impl<E, F: FnMut(usize, &Column, &mut AllocSink<'_, '_>) -> std::result::Result<Column, E>> AllocLayout
            for MapLayout<'_, F>
        {
            type Output = std::result::Result<AdmittedVec<Column>, E>;
            fn exact_bytes(&self) -> Result<u128> {
                Ok(self.planned)
            }
            fn allocate(mut self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
                let mut columns = sink.vec::<Column>(self.frame.width())?;
                for (pos, col) in self.frame.columns().iter().enumerate() {
                    match (self.apply)(pos, col, sink) {
                        Ok(out) => columns.push_reserved(out),
                        Err(error) => return Ok(Err(error)),
                    }
                }
                Ok(Ok(columns))
            }
        }
        let mut alloc_plan = AllocPlan::empty();
        let tok = alloc_plan.output(MapLayout { frame: self, planned, apply })?;
        let mut scope = budget.scope();
        let funded = alloc_plan.fund(&mut scope, role, self.height)?;
        let res = funded.alloc(tok)?;
        drop(funded);
        match res {
            Ok(columns) => {
                for col in columns.as_slice() {
                    col.admit_storage_in(&mut scope)?;
                }
                scope.commit();
                Ok(Ok(columns))
            }
            Err(error) => Ok(Err(error)),
        }
    }

    /// Linearly interpolate every numeric column under one `budget`.
    #[doc(hidden)]
    pub fn interpolate_in_budget(&self, budget: &mut crate::MemoryBudget) -> Result<DataFrame> {
        use crate::materialization::{AllocPlan, BufferLayout, ValidityLayout, VecLayout};
        for col in self.columns() {
            col.require_numeric()?;
        }
        let mut scope = budget.scope();
        let mut plan = AllocPlan::empty();
        let cols_tok = plan.output(VecLayout::<Column>::new(self.width()))?;
        let mut buf_tok = None;
        let mut val_tok = None;
        for col in self.columns() {
            buf_tok = Some(plan.output(BufferLayout::<f64>::new(self.height))?);
            if col.has_missing() {
                val_tok = Some(plan.output(ValidityLayout::new(self.height))?);
            }
        }
        let funded = plan.fund(&mut scope, "interpolated frame bytes", self.height)?;
        let mut cols = funded.alloc(cols_tok)?;
        if !self.columns().is_empty() {
            let mut spill = None;
            let col_buf = buf_tok.expect("non-empty frame has buffer token");
            for col in self.columns() {
                let col_val = if col.has_missing() { val_tok } else { None };
                cols.push_reserved(col.interpolate_funded(&funded, col_buf, col_val, &mut spill)?);
            }
            drop(spill);
        }
        drop(funded);
        let mut frame = self.same_schema_admitted(cols, self.index.clone(), &mut scope)?;
        frame.serving_leases.merge(scope.commit_leased()?)?;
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
        let index_name = {
            let mut sink = scope.sink("index name");
            let mut s = sink.string(name.len())?;
            s.try_push_str(name, &mut sink)?;
            s
        };
        let labels = if labels.dtype() == crate::DType::I32 {
            let widened = labels.convert_lossless(crate::DType::I64, scope.budget_mut())?;
            Index::from_column_tz_in_budget(&widened, crate::Tz::Naive, scope.budget_mut())?
        } else {
            Index::from_column_tz_in_budget(labels, crate::Tz::Naive, scope.budget_mut())?
        };
        let (index_name_str, _name_owner) = index_name.into_parts();
        let index = SharedIndex::try_new_in_budget(labels.with_name(Some(index_name_str)), scope.budget_mut())?;
        drop(_name_owner);
        let columns = {
            let mut sink = scope.sink("set_index frame columns");
            let mut columns = sink.vec(width)?;
            for (i, column) in self.columns.iter().enumerate() {
                if i != pos { columns.push_reserved(column.clone()); }
            }
            columns
        };
        let (columns, owner) = columns.into_parts();
        let mut frame = Self::assemble_schema(names, columns, index, self.height, &mut scope)?;
        frame.columns_charge = crate::buffer::StorageCharge::owned(owner);
        frame.admit_storage_in(&mut scope)?;
        frame.serving_leases = scope.commit_leased()?;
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
        let index = Index::from_column_tz_in_budget(labels, tz, &mut MemoryBudget::tracked())?
            .with_name(name);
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
        let label_col = if label.is_some() {
            Some(self.index.to_column_in_budget(scope.budget_mut())?)
        } else {
            None
        };
        let columns = {
            let mut sink = scope.sink("reset_index frame columns");
            let mut columns = sink.vec(width)?;
            if let Some(col) = label_col {
                columns.push_reserved(col);
            }
            for column in &self.columns {
                columns.push_reserved(column.clone());
            }
            columns
        };
        let index = SharedIndex::try_new_in_budget(Index::positional(self.height)?, scope.budget_mut())?;
        let (columns, owner) = columns.into_parts();
        let mut frame = Self::assemble_schema(names, columns, index, self.height, &mut scope)?;
        frame.columns_charge = crate::buffer::StorageCharge::owned(owner);
        frame.admit_storage_in(&mut scope)?;
        frame.serving_leases = scope.commit_leased()?;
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
    /// the timezone when `tz` is `None`), admitted against `budget` (`V-07`).
    #[doc(hidden)]
    pub fn tz_localize(
        &self,
        tz: Option<crate::tz::Tz>,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        let mut scope = budget.scope();
        let index = {
            let mut sink = scope.sink("tz_localize index");
            let localized = self.index.tz_localize_in(tz, &mut sink)?;
            SharedIndex::try_new_in(localized, &mut sink)?
        };
        let columns = {
            let mut col_sink = scope.sink("frame columns");
            let mut cols = col_sink.vec::<Column>(self.columns.len())?;
            for col in &self.columns {
                cols.push_reserved(col.clone());
            }
            cols
        };
        let mut frame = self.same_schema_admitted(columns, index, &mut scope)?;
        frame.serving_leases.merge(scope.commit_leased()?)?;
        Ok(frame)
    }

    fn reindexed(&self, index: Index) -> Result<DataFrame> {
        let (names, columns) = self.data_parts();
        DataFrame::new_series(names, columns, index)
    }
}
