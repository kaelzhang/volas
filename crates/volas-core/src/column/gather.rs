//! `Column` slice, compaction-preparation, and gather operations redeemed from
//! [`crate::AdmittedPlan`] slots.

use super::*;

impl Column {
    /// A contiguous `[start, end)` slice (a fresh buffer, admitting and reserving fallibly).
    #[doc(hidden)]
    pub fn slice(&self, start: usize, end: usize) -> Result<Column> {
        let count = crate::bounds::check_range(start, end, self.len(), "column slice")?;
        crate::materialization::with_single_admitted(
            "column slice bytes",
            count,
            self.slice_buffer_kind(start, end, 0),
            |admitted, slot| self.slice_admitted(start, end, admitted, slot),
        )
    }

    #[doc(hidden)]
    pub fn slice_admitted(
        &self,
        start: usize,
        end: usize,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Column> {
        crate::bounds::check_range(start, end, self.len(), "column slice")?;
        self.slice_with_spare_admitted(start, end, 0, admitted, slot)
    }

    /// Live retention keeps float columns independently writable, with room for
    /// the next append cycle. Other dtypes already have ordinary owned slices.
    pub(crate) fn slice_with_spare_admitted(
        &self,
        start: usize,
        end: usize,
        spare: usize,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Column> {
        let data = match &self.data {
            ColumnValues::F64(v) => ColumnValues::F64(v.try_slice_with_spare(start, end, spare, admitted, slot)?),
            ColumnValues::F32(v) => ColumnValues::F32(v.try_slice_with_spare(start, end, spare, admitted, slot)?),
            ColumnValues::Bool(v) => ColumnValues::Bool(v.try_slice_with_spare(start, end, 0, admitted, slot)?),
            ColumnValues::I64(v) => ColumnValues::I64(v.try_slice_with_spare(start, end, 0, admitted, slot)?),
            ColumnValues::I32(v) => ColumnValues::I32(v.try_slice_with_spare(start, end, 0, admitted, slot)?),
            ColumnValues::Str(v) => ColumnValues::Str(v.slice_admitted(start, end, admitted, slot)?),
            ColumnValues::Datetime(v) => ColumnValues::Datetime(v.try_slice_with_spare(start, end, 0, admitted, slot)?),
        };
        let validity = self.validity.slice_admitted(start, end, admitted, slot)?;
        Ok(Column { data, validity })
    }

    /// Gather the given positions into a new column (fancy indexing).
    #[doc(hidden)]
    pub fn take(&self, idx: &[usize]) -> Result<Column> {
        crate::bounds::check_positions(idx.iter().copied(), self.len(), "column gather position")?;
        if let ColumnValues::Str(v) = &self.data {
            let val = &self.validity;
            if !idx.is_empty() {
                let count = idx.len();
                let validity = if val.has_nulls() {
                    crate::ValiditySpec::Bitmap { rows: count }
                } else {
                    crate::ValiditySpec::None
                };
                let layout = |payload_bytes| crate::BufferKind::StrColumn {
                    rows: count,
                    spare_rows: 1,
                    payload_bytes,
                    spare_bytes: 8,
                    validity,
                };
                let mut budget = crate::MemoryBudget::host_default();
                budget.check_transient(count, layout(0).bytes(), "column values")?;
                let size: u128 = idx.iter().map(|&i| if val.is_valid_in_bounds(i) { v.get(i).len() as u128 } else { 0 }).sum();
                let data_len = usize::try_from(size)
                    .map_err(|_| crate::materialization::reservation_error(count, "string bytes"))?;
                let (plan, slot) = crate::MaterializationPlan::single("column values", count, layout(size));
                let mut scope = budget.scope();
                let mut admitted = plan.admit(&mut scope)?;
                let mut builder = admitted.alloc_str_builder(slot, count, 1, data_len, 8)?;
                for &i in idx {
                    builder.push(if val.is_valid_in_bounds(i) { v.get(i) } else { "" });
                }
                let valid = val.take_indices_admitted(idx.iter().copied(), &mut admitted, slot)?;
                admitted.finish();
                scope.commit();
                return Ok(Column { data: ColumnValues::Str(builder.finish()), validity: valid });
            }
        }
        self.take_with_spare(idx, 0, 0)
    }

    /// A live float column may acquire missing rows when inputs are appended.
    /// Reserve its bitmap together with the writable value slice.
    pub(crate) fn slice_live_float_admitted(
        &self,
        start: usize,
        end: usize,
        spare: usize,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Column> {
        let data = match &self.data {
            ColumnValues::F64(values) => {
                ColumnValues::F64(values.try_slice_with_spare(start, end, spare, admitted, slot)?)
            }
            ColumnValues::F32(values) => {
                ColumnValues::F32(values.try_slice_with_spare(start, end, spare, admitted, slot)?)
            }
            _ => return self.slice_with_spare_admitted(start, end, spare, admitted, slot),
        };
        let validity = self
            .validity
            .live_slice_admitted(start, end, spare, admitted, slot)?;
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
        if self.dtype() == DType::Utf8 {
            let count = rows.len();
            let lower = str_gather_buffer_kind(count, 0, spare, bytes, self.has_missing())?;
            budget.check_transient(count, lower.bytes(), "column values")?;
        }
        let kind = self.gather_buffer_kind(rows.clone(), spare, bytes)?;
        let (plan, slot) = crate::MaterializationPlan::single("column values", rows.len(), kind);
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        let out = self.gather_admitted(rows, spare, bytes, &mut admitted, slot)?;
        admitted.finish();
        scope.commit();
        Ok(out)
    }

    #[doc(hidden)]
    pub fn gather_admitted(
        &self,
        rows: impl ExactSizeIterator<Item = usize> + Clone,
        spare: usize,
        bytes: usize,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Column> {
        crate::bounds::check_positions(rows.clone(), self.len(), "column gather position")?;
        let count = rows.len();
        let val = &self.validity;
        macro_rules! gather_fixed {
            ($v:expr, $ty:ty, $variant:ident) => {{
                let cap = super::fold::reserved_capacity::<$ty>(count, spare);
                let mut out = admitted.alloc_vec::<$ty>(slot, cap)?;
                out.extend(rows.clone().map(|i| if val.is_valid_in_bounds(i) { $v[i] } else { Default::default() }));
                let valid = val.take_indices_admitted(rows, admitted, slot)?;
                Column { data: ColumnValues::$variant(Buffer::from_vec(out)), validity: valid }
            }};
        }
        Ok(match &self.data {
            ColumnValues::F64(v) => gather_fixed!(v, f64, F64),
            ColumnValues::F32(v) => gather_fixed!(v, f32, F32),
            ColumnValues::Bool(v) => gather_fixed!(v, bool, Bool),
            ColumnValues::I64(v) => gather_fixed!(v, i64, I64),
            ColumnValues::I32(v) => gather_fixed!(v, i32, I32),
            ColumnValues::Datetime(v) => gather_fixed!(v, i64, Datetime),
            // Gather straight into one contiguous `StrBuffer` (no intermediate
            // `Vec<String>`, so no per-cell allocation), redeemed from `admitted`.
            ColumnValues::Str(v) => {
                let size: u128 = rows.clone().map(|i| if val.is_valid_in_bounds(i) { v.get(i).len() as u128 } else { 0 }).sum();
                let (row_cap, data_cap) = str_gather_capacities(count, size, spare, bytes)?;
                let data_len = usize::try_from(size)
                    .map_err(|_| crate::materialization::reservation_error(count, "string bytes"))?;
                let spare_bytes = usize::try_from(data_cap.saturating_sub(size))
                    .map_err(|_| crate::materialization::reservation_error(count, "string bytes"))?;
                let mut builder = admitted.alloc_str_builder(
                    slot,
                    count,
                    row_cap.saturating_sub(count),
                    data_len,
                    spare_bytes,
                )?;
                for i in rows.clone() {
                    builder.push(if val.is_valid_in_bounds(i) { v.get(i) } else { "" });
                }
                let valid = val.take_indices_admitted(rows, admitted, slot)?;
                Column { data: ColumnValues::Str(builder.finish()), validity: valid }
            }
        })
    }

    /// Gather optional positions into a new column of the SAME dtype: `Some(i)`
    /// reads row `i`, `None` is a dtype-preserving missing cell. Backs the window
    /// `first` / `last` aggregations.
    #[doc(hidden)]
    pub fn take_optional(&self, idx: &[Option<usize>]) -> Result<Column> {
        crate::bounds::check_optional_positions(idx.iter().copied(), self.len(), "column gather position")?;
        let len = idx.len();
        let has_missing_pos = idx.iter().any(Option::is_none);
        let has_validity = len > 0 && (has_missing_pos || self.has_missing());
        let layout = |payload| super::selection::storage(self.dtype(), len, has_validity, payload);
        let mut budget = crate::MemoryBudget::host_default();
        budget.check_transient(len, layout(0).bytes(), "column values")?;
        let str_payload = match &self.data {
            ColumnValues::Str(v) => idx
                .iter()
                .map(|p| p.filter(|&i| self.is_valid_in_bounds(i)).map_or(0, |i| v.get(i).len() as u128))
                .sum(),
            _ => 0,
        };
        let (plan, slot) = crate::MaterializationPlan::single("column values", len, layout(str_payload));
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        let valid = if has_validity {
            admitted.alloc_validity_from_iter(
                slot, len, idx.iter().map(|p| p.is_some_and(|i| self.is_valid(i))),
            )?
        } else {
            Validity::dense()
        };
        macro_rules! take_opt_fixed {
            ($v:expr, $ty:ty, $variant:ident) => {{
                let mut out = admitted.alloc_vec::<$ty>(slot, len)?;
                out.extend(idx.iter().map(|p| p.filter(|&i| self.is_valid_in_bounds(i)).map_or(Default::default(), |i| $v[i])));
                Column { data: ColumnValues::$variant(Buffer::from_vec(out)), validity: valid }
            }};
        }
        let out = match &self.data {
            ColumnValues::F64(v) => take_opt_fixed!(v, f64, F64),
            ColumnValues::F32(v) => take_opt_fixed!(v, f32, F32),
            ColumnValues::Bool(v) => take_opt_fixed!(v, bool, Bool),
            ColumnValues::I64(v) => take_opt_fixed!(v, i64, I64),
            ColumnValues::I32(v) => take_opt_fixed!(v, i32, I32),
            ColumnValues::Datetime(v) => take_opt_fixed!(v, i64, Datetime),
            ColumnValues::Str(v) => {
                let payload = usize::try_from(str_payload)
                    .map_err(|_| crate::materialization::reservation_error(len, "string bytes"))?;
                let mut builder = admitted.alloc_str_builder(slot, len, 0, payload, 0)?;
                for p in idx {
                    builder.push(p.filter(|&i| self.is_valid_in_bounds(i)).map_or("", |i| v.get(i)));
                }
                Column { data: ColumnValues::Str(builder.finish()), validity: valid }
            }
        };
        admitted.finish();
        scope.commit();
        Ok(out)
    }
}

/// Single owner of the `(row_cap, data_cap)` reservation plan shared by string
/// gather, endpoint reduction, and pre-allocation byte admission.
pub(super) fn str_gather_buffer_kind(
    rows: usize, payload_bytes: u128, spare: usize, bytes: usize, masked: bool,
) -> Result<crate::BufferKind> {
    let (row_cap, data_cap) = str_gather_capacities(rows, payload_bytes, spare, bytes)?;
    Ok(crate::BufferKind::StrColumn {
        rows,
        spare_rows: row_cap - rows,
        payload_bytes,
        spare_bytes: data_cap - payload_bytes,
        validity: if masked { crate::ValiditySpec::Bitmap { rows } } else { crate::ValiditySpec::None },
    })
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
        .ok_or_else(|| crate::materialization::reservation_error(rows_len, "string offsets"))?;
    Ok((row_capacity, capacity))
}
