//! `Column` slice, compaction-preparation, and gather operations funded on a budget.

use super::*;

impl Column {
    pub(crate) fn gather_funded(
        &self, rows: impl ExactSizeIterator<Item = usize> + Clone, scope: &mut crate::BudgetScope<'_>,
    ) -> Result<Column> {
        self.gather_with_spare_funded(rows, 0, "selected column values", scope)
    }

    pub(crate) fn gather_output_bytes(&self, rows: impl ExactSizeIterator<Item = usize>) -> u128 {
        let count = rows.len() as u128;
        match &self.data {
            ColumnValues::F64(v) => if v.is_borrowed() { 0 } else { count.saturating_mul(size_of::<f64>() as u128) },
            ColumnValues::F32(v) => if v.is_borrowed() { 0 } else { count.saturating_mul(size_of::<f32>() as u128) },
            ColumnValues::I64(v) => if v.is_borrowed() { 0 } else { count.saturating_mul(size_of::<i64>() as u128) },
            ColumnValues::I32(v) => if v.is_borrowed() { 0 } else { count.saturating_mul(size_of::<i32>() as u128) },
            ColumnValues::Bool(v) => if v.is_borrowed() { 0 } else { count },
            ColumnValues::Datetime(v) => if v.is_borrowed() { 0 } else { count.saturating_mul(size_of::<i64>() as u128) },
            ColumnValues::Str(v) => {
                let offsets = count.saturating_add(1).saturating_mul(size_of::<i64>() as u128);
                let payload = rows.fold(0u128, |sum, row| {
                    let bytes = if self.is_valid_in_bounds(row) { v.get(row).len() as u128 } else { 0 };
                    sum.saturating_add(bytes)
                });
                offsets.saturating_add(payload)
            }
        }
    }

    pub(crate) fn gather_with_spare_funded(
        &self, rows: impl ExactSizeIterator<Item = usize> + Clone, spare: usize,
        role: &'static str,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<Column> {
        fn contiguous_range(mut rows: impl ExactSizeIterator<Item = usize>) -> Option<(usize, usize)> {
            let len = rows.len();
            let Some(first) = rows.next() else {
                return Some((0, 0));
            };
            let mut expected = first.checked_add(1)?;
            for row in rows {
                if row != expected {
                    return None;
                }
                expected = expected.checked_add(1)?;
            }
            Some((first, first + len))
        }
        fn select<T: crate::Element>(
            rows: impl ExactSizeIterator<Item = usize> + Clone,
            values: &Buffer<T>,
            spare: usize,
            role: &'static str,
            scope: &mut crate::BudgetScope<'_>,
        ) -> Result<Buffer<T>> {
            if spare == 0 && values.is_borrowed() {
                if let Some((start, end)) = contiguous_range(rows.clone()) {
                    if let Some(view) = values.slice_borrowed_in(start, end, scope)? {
                        return Ok(view);
                    }
                }
            }
            let workspace = scope.workspace(role);
            let capacity = rows.len().checked_add(spare)
                .ok_or_else(|| crate::materialization::capacity_overflow(role))?;
            let mut out = workspace.vec(capacity)?;
            for row in rows {
                out.try_push(values[row], &workspace)?;
            }
            Buffer::from_admitted(out, &workspace)
        }
        let data = match &self.data {
            ColumnValues::F64(v) => ColumnValues::F64(select(rows.clone(), v, spare, role, scope)?),
            ColumnValues::F32(v) => ColumnValues::F32(select(rows.clone(), v, spare, role, scope)?),
            ColumnValues::I64(v) => ColumnValues::I64(select(rows.clone(), v, 0, role, scope)?),
            ColumnValues::I32(v) => ColumnValues::I32(select(rows.clone(), v, 0, role, scope)?),
            ColumnValues::Bool(v) => ColumnValues::Bool(select(rows.clone(), v, 0, role, scope)?),
            ColumnValues::Datetime(v) => ColumnValues::Datetime(select(rows.clone(), v, 0, role, scope)?),
            ColumnValues::Str(v) => {
                let cells = rows.clone().map(|row| if self.is_valid_in_bounds(row) { v.get(row) } else { "" });
                let bytes = cells.clone().try_fold(0usize, |total, cell| total.checked_add(cell.len()))
                    .ok_or_else(|| crate::materialization::capacity_overflow("string bytes"))?;
                ColumnValues::Str(StrBuffer::build_in_budget(rows.len(), bytes, cells.map(Ok), scope)?)
            }
        };
        let validity = if self.has_missing() {
            Validity::from_flags_in(rows.map(|row| self.is_valid_in_bounds(row)), false, scope)?
        } else {
            Validity::dense()
        };
        Ok(Column { data, validity })
    }

    /// A contiguous `[start, end)` slice (a fresh buffer, admitting and reserving fallibly).
    #[doc(hidden)]
    pub fn slice(&self, start: usize, end: usize) -> Result<Column> {
        let mut budget = crate::MemoryBudget::host_default();
        let mut scope = budget.scope();
        let out = self.slice_in(start, end, &mut scope)?;
        scope.commit();
        Ok(out)
    }

    pub(crate) fn slice_workspace(
        &self,
        start: usize,
        end: usize,
        workspace: &crate::materialization::AdmittedWorkspace,
    ) -> Result<Column> {
        crate::bounds::check_range(start, end, self.len(), "column slice")?;
        fn copy_slice<T: crate::Element>(
            source: &[T],
            workspace: &crate::materialization::AdmittedWorkspace,
        ) -> Result<Buffer<T>> {
            let ws = workspace.with_role("column slice bytes");
            let mut out = ws.vec(source.len())?;
            out.try_extend_from_slice(source, &ws)?;
            Buffer::from_admitted(out, &ws)
        }
        let data = match &self.data {
            ColumnValues::F64(v) => ColumnValues::F64(copy_slice(&v[start..end], workspace)?),
            ColumnValues::F32(v) => ColumnValues::F32(copy_slice(&v[start..end], workspace)?),
            ColumnValues::Bool(v) => ColumnValues::Bool(copy_slice(&v[start..end], workspace)?),
            ColumnValues::I64(v) => ColumnValues::I64(copy_slice(&v[start..end], workspace)?),
            ColumnValues::I32(v) => ColumnValues::I32(copy_slice(&v[start..end], workspace)?),
            ColumnValues::Datetime(v) => ColumnValues::Datetime(copy_slice(&v[start..end], workspace)?),
            ColumnValues::Str(v) => {
                let off_ws = workspace.with_role("string offsets");
                let data_ws = workspace.with_role("string bytes");
                let count = end - start;
                let mut offsets = off_ws.vec::<i64>(count + 1)?;
                offsets.try_push(0, &off_ws)?;
                let mut data = data_ws.vec::<u8>(v.slice_payload_bytes(start, end) as usize)?;
                for row in start..end {
                    data.try_extend_from_slice(v.get(row).as_bytes(), &data_ws)?;
                    let offset = i64::try_from(data.len())
                        .map_err(|_| crate::materialization::capacity_overflow("string offsets"))?;
                    offsets.try_push(offset, &off_ws)?;
                }
                ColumnValues::Str(StrBuffer::from_admitted_parts(offsets, data, workspace)?)
            }
        };
        let validity = if self.has_missing() {
            Validity::from_flags_workspace((start..end).map(|row| self.is_valid_in_bounds(row)), workspace)?
        } else {
            Validity::dense()
        };
        Ok(Column { data, validity })
    }

    pub(crate) fn slice_in(
        &self,
        start: usize,
        end: usize,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<Column> {
        crate::bounds::check_range(start, end, self.len(), "column slice")?;
        self.slice_with_spare_in(start, end, 0, scope)
    }

    /// Live retention keeps float columns independently writable, with room for
    /// the next append cycle. Other dtypes already have ordinary owned slices.
    pub(crate) fn slice_with_spare_in(
        &self,
        start: usize,
        end: usize,
        spare: usize,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<Column> {
        let data = match &self.data {
            ColumnValues::F64(v) => ColumnValues::F64(v.try_slice_with_spare_in(start, end, spare, scope)?),
            ColumnValues::F32(v) => ColumnValues::F32(v.try_slice_with_spare_in(start, end, spare, scope)?),
            ColumnValues::Bool(v) => ColumnValues::Bool(v.try_slice_with_spare_in(start, end, 0, scope)?),
            ColumnValues::I64(v) => ColumnValues::I64(v.try_slice_with_spare_in(start, end, 0, scope)?),
            ColumnValues::I32(v) => ColumnValues::I32(v.try_slice_with_spare_in(start, end, 0, scope)?),
            ColumnValues::Str(v) => ColumnValues::Str(v.slice_in(start, end, scope)?),
            ColumnValues::Datetime(v) => ColumnValues::Datetime(v.try_slice_with_spare_in(start, end, 0, scope)?),
        };
        let validity = self.validity.slice_in(start, end, scope)?;
        Ok(Column { data, validity })
    }

    /// Gather the given positions into a new column (fancy indexing).
    #[doc(hidden)]
    pub fn take(&self, idx: &[usize]) -> Result<Column> {
        crate::bounds::check_positions(idx.iter().copied(), self.len(), "column gather position")?;
        if matches!(&self.data, ColumnValues::Str(_)) && !idx.is_empty() {
            return self.take_with_spare(idx, 1, 8);
        }
        self.take_with_spare(idx, 0, 0)
    }

    /// A live float column may acquire missing rows when inputs are appended.
    /// Reserve its bitmap together with the writable value slice.
    pub(crate) fn slice_live_float_in(
        &self,
        start: usize,
        end: usize,
        spare: usize,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<Column> {
        let data = match &self.data {
            ColumnValues::F64(values) => {
                ColumnValues::F64(values.try_slice_with_spare_in(start, end, spare, scope)?)
            }
            ColumnValues::F32(values) => {
                ColumnValues::F32(values.try_slice_with_spare_in(start, end, spare, scope)?)
            }
            _ => return self.slice_with_spare_in(start, end, spare, scope),
        };
        let validity = self.validity.live_slice_in(start, end, spare, scope)?;
        Ok(Column { data, validity })
    }

    /// Commit the allocation-free in-place half of compaction for a column where
    /// `can_compact_in_place` returned `true`.
    pub(crate) fn compact_in_place(&mut self, start: usize, end: usize) {
        match &mut self.data {
            ColumnValues::F64(v) => v.compact_in_place(start, end),
            ColumnValues::F32(v) => v.compact_in_place(start, end),
            _ => unreachable!("only float columns compact in place"), // LCOV_EXCL_LINE
        }
    }

    /// Gather into the final buffers with room for rows the builder will append.
    pub(super) fn take_with_spare(&self, idx: &[usize], spare: usize, bytes: usize) -> Result<Column> {
        self.gather(idx.iter().copied(), spare, bytes)
    }

    pub(crate) fn gather(
        &self,
        rows: impl ExactSizeIterator<Item = usize> + Clone,
        spare: usize,
        bytes: usize,
    ) -> Result<Column> {
        let mut budget = crate::MemoryBudget::host_default();
        let mut scope = budget.scope();
        let out = self.gather_in(rows, spare, bytes, &mut scope)?;
        scope.commit();
        Ok(out)
    }

    pub(crate) fn gather_in(
        &self,
        rows: impl ExactSizeIterator<Item = usize> + Clone,
        spare: usize,
        bytes: usize,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<Column> {
        crate::bounds::check_positions(rows.clone(), self.len(), "column gather position")?;
        let count = rows.len();
        let val = &self.validity;
        let workspace = scope.workspace("column values");
        macro_rules! gather_fixed {
            ($v:expr, $ty:ty, $variant:ident) => {{
                let cap = super::fold::reserved_capacity::<$ty>(count, spare);
                let mut out = workspace.vec::<$ty>(cap)?;
                for i in rows.clone() {
                    let cell = if val.is_valid_in_bounds(i) { $v[i] } else { Default::default() };
                    out.try_push(cell, &workspace)?;
                }
                let valid = val.take_indices_in(rows, scope)?;
                Column { data: ColumnValues::$variant(Buffer::from_admitted(out, &workspace)?), validity: valid }
            }};
        }
        Ok(match &self.data {
            ColumnValues::F64(v) => gather_fixed!(v, f64, F64),
            ColumnValues::F32(v) => gather_fixed!(v, f32, F32),
            ColumnValues::Bool(v) => gather_fixed!(v, bool, Bool),
            ColumnValues::I64(v) => gather_fixed!(v, i64, I64),
            ColumnValues::I32(v) => gather_fixed!(v, i32, I32),
            ColumnValues::Datetime(v) => gather_fixed!(v, i64, Datetime),
            ColumnValues::Str(v) => {
                let size: u128 = rows.clone().map(|i| if val.is_valid_in_bounds(i) { v.get(i).len() as u128 } else { 0 }).sum();
                let (row_cap, data_cap) = str_gather_capacities(count, size, spare, bytes)?;
                let off_cap = row_cap.checked_add(1)
                    .ok_or_else(|| crate::materialization::capacity_overflow("string offsets"))?;
                let data_cap = usize::try_from(data_cap)
                    .map_err(|_| crate::materialization::capacity_overflow("string bytes"))?;
                let off_ws = workspace.with_role("string offsets");
                let data_ws = workspace.with_role("string bytes");
                let mut offsets = off_ws.vec::<i64>(off_cap)?;
                offsets.try_push(0, &off_ws)?;
                let mut data = data_ws.vec::<u8>(data_cap)?;
                for i in rows.clone() {
                    if val.is_valid_in_bounds(i) {
                        data.try_extend_from_slice(v.get(i).as_bytes(), &data_ws)?;
                    }
                    let offset = i64::try_from(data.len())
                        .map_err(|_| crate::materialization::capacity_overflow("string offsets"))?;
                    offsets.try_push(offset, &off_ws)?;
                }
                let valid = val.take_indices_in(rows, scope)?;
                Column { data: ColumnValues::Str(StrBuffer::from_admitted_parts(offsets, data, &workspace)?), validity: valid }
            }
        })
    }
}

pub(crate) fn str_gather_capacities(
    rows_len: usize,
    size: u128,
    spare: usize,
    bytes: usize,
) -> Result<(usize, u128)> {
    if spare == 0 && bytes == 0 {
        return Ok((rows_len, size));
    }
    let extra = bytes as u128;
    let capacity = if spare == 0 {
        size.saturating_add(extra)
    } else {
        size.saturating_mul(2).max(size.saturating_add(extra))
    };
    let capacity = if capacity == 0 || spare == 0 { capacity } else { capacity.max(8) };
    let row_capacity = rows_len
        .checked_add(spare)
        .and_then(|n| n.checked_add(usize::from(spare != 0)))
        .ok_or_else(|| crate::materialization::capacity_overflow("string offsets"))?;
    Ok((row_capacity, capacity))
}
