//! `Column` slice, compaction-preparation, and gather operations funded on a budget.

use super::*;

impl Column {
    pub(crate) fn gather_in(
        &self,
        rows: impl ExactSizeIterator<Item = usize> + Clone,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Column> {
        self.gather_rows_with_spare_in(rows, 0, "selected column values", sink)
    }

    pub(crate) fn gather_rows_with_spare_in(
        &self,
        rows: impl ExactSizeIterator<Item = usize> + Clone,
        spare: usize,
        role: &'static str,
        sink: &mut crate::AllocSink<'_, '_>,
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
            sink: &mut crate::AllocSink<'_, '_>,
        ) -> Result<Buffer<T>> {
            if spare == 0 && values.is_borrowed() && sink.remaining_credit().is_none() {
                if let Some((start, end)) = contiguous_range(rows.clone()) {
                    if let Some(view) = values.slice_borrowed_in(start, end, sink.scope_mut())? {
                        return Ok(view);
                    }
                }
            }
            let capacity = rows
                .len()
                .checked_add(spare)
                .ok_or_else(|| crate::materialization::capacity_overflow(role))?;
            let mut val_sink = sink.with_role(role);
            let mut out = val_sink.vec::<T>(capacity)?;
            for row in rows {
                out.try_push(values[row], &mut val_sink)?;
            }
            let buf = val_sink.buffer(out)?;
            drop(val_sink);
            Ok(buf)
        }
        let data = match &self.data {
            ColumnValues::F64(v) => ColumnValues::F64(select(rows.clone(), v, spare, role, sink)?),
            ColumnValues::F32(v) => ColumnValues::F32(select(rows.clone(), v, spare, role, sink)?),
            ColumnValues::I64(v) => ColumnValues::I64(select(rows.clone(), v, 0, role, sink)?),
            ColumnValues::I32(v) => ColumnValues::I32(select(rows.clone(), v, 0, role, sink)?),
            ColumnValues::Bool(v) => ColumnValues::Bool(select(rows.clone(), v, 0, role, sink)?),
            ColumnValues::Datetime(v) => ColumnValues::Datetime(select(rows.clone(), v, 0, role, sink)?),
            ColumnValues::Str(v) => {
                let cells = rows.clone().map(|row| if self.is_valid_in_bounds(row) { v.get(row) } else { "" });
                let bytes = cells
                    .clone()
                    .try_fold(0usize, |total, cell| total.checked_add(cell.len()))
                    .ok_or_else(|| crate::materialization::capacity_overflow("string bytes"))?;
                ColumnValues::Str(StrBuffer::build_in(rows.len(), bytes, cells.map(Ok), sink)?)
            }
        };
        let validity = if self.has_missing() {
            let count = rows.len();
            if count == 0 {
                Validity::dense()
            } else {
                let nulls = rows.clone().filter(|&row| !self.is_valid_in_bounds(row)).count();
                if nulls == 0 {
                    Validity::dense()
                } else if nulls == count {
                    Validity::missing_prefix(count, nulls)
                } else {
                    Validity::from_packed_flags_in(
                        rows.map(|row| self.is_valid_in_bounds(row)),
                        sink,
                    )?
                }
            }
        } else {
            Validity::dense()
        };
        Ok(Column { data, validity })
    }

    pub(crate) fn slice_with_spare_batch_bytes(
        &self,
        start: usize,
        end: usize,
        spare: usize,
    ) -> Result<u128> {
        let count = end - start;
        let payload = self.slice_payload_batch_bytes(start, end, spare)?;
        let validity = if self.has_missing() && !self.validity.has_inline_missing_prefix() {
            crate::materialization::validity_bytes(count)
        } else {
            0
        };
        Ok(payload.saturating_add(validity))
    }

    pub(crate) fn gather_slice_with_spare_batch_bytes(
        &self,
        start: usize,
        end: usize,
        spare: usize,
    ) -> Result<u128> {
        use crate::materialization::{buffer_bytes, utf8_buffer_bytes};
        let count = end - start;
        let payload = match &self.data {
            ColumnValues::F64(_) => buffer_bytes::<f64>(super::fold::reserved_capacity::<f64>(count, spare)),
            ColumnValues::F32(_) => buffer_bytes::<f32>(super::fold::reserved_capacity::<f32>(count, spare)),
            ColumnValues::Bool(_) => buffer_bytes::<bool>(super::fold::reserved_capacity::<bool>(count, spare)),
            ColumnValues::I64(_) | ColumnValues::Datetime(_) => {
                buffer_bytes::<i64>(super::fold::reserved_capacity::<i64>(count, spare))
            }
            ColumnValues::I32(_) => buffer_bytes::<i32>(super::fold::reserved_capacity::<i32>(count, spare)),
            ColumnValues::Str(v) => {
                let val = &self.validity;
                let size: u128 = (start..end)
                    .map(|i| if val.is_valid_in_bounds(i) { v.get(i).len() as u128 } else { 0 })
                    .sum();
                let (row_cap, data_cap) = str_gather_capacities(count, size, spare, 0)?;
                let data_cap = usize::try_from(data_cap)
                    .map_err(|_| crate::materialization::capacity_overflow("string bytes"))?;
                utf8_buffer_bytes(row_cap, data_cap)
            }
        };
        let validity = if self.has_missing() {
            crate::materialization::validity_bytes(count)
        } else {
            0
        };
        Ok(payload.saturating_add(validity))
    }

    pub(crate) fn slice_live_float_batch_bytes(
        &self,
        start: usize,
        end: usize,
        spare: usize,
    ) -> Result<u128> {
        if !matches!(&self.data, ColumnValues::F64(_) | ColumnValues::F32(_)) {
            return self.slice_with_spare_batch_bytes(start, end, spare);
        }
        let payload = self.slice_payload_batch_bytes(start, end, spare)?;
        let validity = live_validity_batch_bytes(end - start, spare)?;
        Ok(payload.saturating_add(validity))
    }

    fn slice_payload_batch_bytes(&self, start: usize, end: usize, spare: usize) -> Result<u128> {
        use crate::materialization::{buffer_bytes, utf8_buffer_bytes};
        let count = end - start;
        let float_cap = || {
            count
                .checked_add(spare)
                .ok_or_else(|| crate::materialization::capacity_overflow("buffer slice values"))
        };
        Ok(match &self.data {
            ColumnValues::F64(_) => buffer_bytes::<f64>(float_cap()?),
            ColumnValues::F32(_) => buffer_bytes::<f32>(float_cap()?),
            ColumnValues::Bool(_) => buffer_bytes::<bool>(count),
            ColumnValues::I64(_) | ColumnValues::Datetime(_) => buffer_bytes::<i64>(count),
            ColumnValues::I32(_) => buffer_bytes::<i32>(count),
            ColumnValues::Str(v) => {
                let bytes = usize::try_from(v.slice_payload_bytes(start, end))
                    .map_err(|_| crate::materialization::capacity_overflow("string bytes"))?;
                utf8_buffer_bytes(count, bytes)
            }
        })
    }

    /// A contiguous `[start, end)` slice (a fresh buffer, admitting and reserving fallibly).
    #[doc(hidden)]
    pub fn slice(&self, start: usize, end: usize) -> Result<Column> {
        self.slice_in_budget(start, end, &mut crate::MemoryBudget::unbounded())
    }

    #[doc(hidden)]
    pub fn slice_in_budget(
        &self,
        start: usize,
        end: usize,
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        let mut scope = budget.scope();
        let mut sink = scope.sink("column slice");
        let out = self.slice_in(start, end, &mut sink)?;
        drop(sink);
        scope.commit();
        Ok(out)
    }

    #[doc(hidden)]
    pub fn slice_in(
        &self,
        start: usize,
        end: usize,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Column> {
        crate::bounds::check_range(start, end, self.len(), "column slice")?;
        self.slice_with_spare_in(start, end, 0, sink)
    }

    /// Live retention keeps float columns independently writable, with room for
    /// the next append cycle. Other dtypes already have ordinary owned slices.
    pub(crate) fn slice_with_spare_in(
        &self,
        start: usize,
        end: usize,
        spare: usize,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Column> {
        let data = match &self.data {
            ColumnValues::F64(v) => ColumnValues::F64(v.try_slice_with_spare_in(start, end, spare, sink)?),
            ColumnValues::F32(v) => ColumnValues::F32(v.try_slice_with_spare_in(start, end, spare, sink)?),
            ColumnValues::Bool(v) => ColumnValues::Bool(v.try_slice_with_spare_in(start, end, 0, sink)?),
            ColumnValues::I64(v) => ColumnValues::I64(v.try_slice_with_spare_in(start, end, 0, sink)?),
            ColumnValues::I32(v) => ColumnValues::I32(v.try_slice_with_spare_in(start, end, 0, sink)?),
            ColumnValues::Str(v) => ColumnValues::Str(v.slice_in(start, end, sink)?),
            ColumnValues::Datetime(v) => ColumnValues::Datetime(v.try_slice_with_spare_in(start, end, 0, sink)?),
        };
        let validity = self.validity.slice_in(start, end, sink)?;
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
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Column> {
        let data = match &self.data {
            ColumnValues::F64(values) => {
                ColumnValues::F64(values.try_slice_with_spare_in(start, end, spare, sink)?)
            }
            ColumnValues::F32(values) => {
                ColumnValues::F32(values.try_slice_with_spare_in(start, end, spare, sink)?)
            }
            _ => return self.slice_with_spare_in(start, end, spare, sink),
        };
        let validity = self.validity.live_slice_in(start, end, spare, sink)?;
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
        let mut budget = crate::MemoryBudget::unbounded();
        let mut scope = budget.scope();
        let mut sink = scope.sink("column values");
        let out = self.gather_with_spare_in(rows, spare, bytes, &mut sink)?;
        drop(sink);
        scope.commit();
        Ok(out)
    }

    pub(crate) fn gather_with_spare_in(
        &self,
        rows: impl ExactSizeIterator<Item = usize> + Clone,
        spare: usize,
        bytes: usize,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Column> {
        crate::bounds::check_positions(rows.clone(), self.len(), "column gather position")?;
        let count = rows.len();
        let val = &self.validity;
        macro_rules! gather_fixed {
            ($v:expr, $ty:ty, $variant:ident) => {{
                let cap = super::fold::reserved_capacity::<$ty>(count, spare);
                let mut out = sink.vec::<$ty>(cap)?;
                for i in rows.clone() {
                    let cell = if val.is_valid_in_bounds(i) { $v[i] } else { Default::default() };
                    out.try_push(cell, sink)?;
                }
                let valid = val.take_indices_in(rows, sink)?;
                let buf = sink.buffer(out)?;
                Column { data: ColumnValues::$variant(buf), validity: valid }
            }};
        }
        let out = match &self.data {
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
                let mut offsets = {
                    let mut off_sink = sink.with_role("string offsets");
                    let mut v = off_sink.vec::<i64>(off_cap)?;
                    v.try_push(0, &mut off_sink)?;
                    drop(off_sink);
                    v
                };
                let mut data = {
                    let mut data_sink = sink.with_role("string bytes");
                    let v = data_sink.vec::<u8>(data_cap)?;
                    drop(data_sink);
                    v
                };
                for i in rows.clone() {
                    if val.is_valid_in_bounds(i) {
                        let mut data_sink = sink.with_role("string bytes");
                        data.try_extend_from_slice(v.get(i).as_bytes(), &mut data_sink)?;
                        drop(data_sink);
                    }
                    let offset = i64::try_from(data.len())
                        .map_err(|_| crate::materialization::capacity_overflow("string offsets"))?;
                    let mut off_sink = sink.with_role("string offsets");
                    offsets.try_push(offset, &mut off_sink)?;
                    drop(off_sink);
                }
                let valid = val.take_indices_in(rows, sink)?;
                Column { data: ColumnValues::Str(StrBuffer::from_admitted_parts_in(offsets, data, sink)?), validity: valid }
            }
        };
        Ok(out)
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

fn live_validity_batch_bytes(len: usize, spare: usize) -> Result<u128> {
    let total = len
        .checked_add(spare)
        .ok_or_else(|| crate::materialization::capacity_overflow("validity words"))?;
    if crate::validity::words_for(total) <= 1 {
        Ok(crate::Bitmap::SHARED_BYTES as u128)
    } else {
        Ok(crate::materialization::validity_bytes(total))
    }
}
