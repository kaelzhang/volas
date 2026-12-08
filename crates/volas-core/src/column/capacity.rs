//! Storage growth belongs to Column. Frame commits only after every column has
//! admitted value, offset, payload and validity capacity, including missing pads.
use std::sync::Arc;
use super::*;

#[cold]
pub(crate) fn buffer_allocated_bytes<T: crate::Element + Send + Sync + 'static>(buffer: &crate::Buffer<T>) -> u128 {
    let capacity = if buffer.is_borrowed() {
        buffer.keepalive().downcast_ref::<Vec<T>>().map_or(buffer.len(), Vec::capacity)
    } else {
        buffer.capacity()
    };
    capacity as u128 * size_of::<T>() as u128
}

pub(crate) fn capacity_error() -> VolasError { VolasError::Overflow("cannot reserve column growth: capacity overflow".into()) }
#[cold]
pub(crate) fn allocation_error(error: std::collections::TryReserveError) -> VolasError {
    VolasError::Overflow(format!("cannot reserve column growth: {error}"))
}
#[inline]
fn missing(source: Option<&Column>, cell: Option<usize>) -> bool {
    source.is_none_or(|s| cell.map_or_else(|| s.has_missing(), |row| !s.is_valid(row)))
}

#[inline]
fn str_net_growth(dst: &StrBuffer, bytes: usize, replaces: bool) -> usize {
    let removed = if replaces && !dst.is_empty() { dst.get(dst.len() - 1).len() } else { 0 };
    bytes.saturating_sub(removed)
}

#[inline]
fn source_str_bytes(source: Option<&Column>, cell: Option<usize>) -> usize {
    match source {
        Some(Column { data: ColumnData::Str(s, _) }) => {
            cell.map_or_else(|| s.buffers().1.len(), |row| s.get(row).len())
        }
        _ => 0,
    }
}

/// The first row an admitted commit writes: the last row when it is replaced,
/// else only the rows it appends.
#[inline]
fn written_from(len: usize, replaces: bool) -> usize {
    len - usize::from(replaces && len > 0)
}

/// Pointer-level storage identity of a [`Column`]: two columns with equal
/// identities share the same backing buffers and validity bitmap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColumnIdentity(u8, usize, usize, Option<(usize, u64)>, usize);

#[inline]
fn validity_id(v: &Validity) -> Option<(usize, u64)> {
    v.bitmap().map(crate::Bitmap::identity)
}

/// Exact byte footprint of an all-missing column of `dtype` with `len` rows
/// (values or string offsets plus validity words for nullable dtypes).
#[inline]
pub fn na_storage_bytes(dtype: DType, len: usize) -> u128 {
    Column::na_buffer_kind(dtype, len).bytes()
}

/// Sum materialized bytes across `cols`, deduplicating repeated `Arc`-shared
/// columns with a tiny stack cache so wide shared frames run in O(unique columns).
pub fn sum_column_bytes<'a>(
    cols: impl IntoIterator<Item = &'a Column>,
    mut bytes_of: impl FnMut(&Column) -> u128,
) -> u128 {
    let mut cache: [Option<(ColumnIdentity, u128)>; 4] = [None; 4];
    let mut next_slot = 0usize;
    let mut total = 0u128;
    for col in cols {
        let id = col.storage_identity();
        let bytes = if let Some((_, cached)) = cache.iter().flatten().find(|&&(k, _)| k == id) {
            *cached
        } else {
            let computed = bytes_of(col);
            cache[next_slot] = Some((id, computed));
            next_slot = (next_slot + 1) & 3;
            computed
        };
        total = total.saturating_add(bytes);
    }
    total
}

/// Admit cumulative materialized bytes across a multi-column frame operation
/// before any column allocates, deduplicating repeated `Arc`-shared columns
/// with a tiny stack cache.
pub fn admit_column_bytes<'a>(
    rows: usize,
    cols: impl IntoIterator<Item = &'a Column>,
    role: &str,
    bytes_of: impl FnMut(&Column) -> u128,
) -> Result<()> {
    crate::admit_bytes(rows, sum_column_bytes(cols, bytes_of), role)
}

impl Column {
    /// Storage identity for deduplicating `Arc`-shared columns across a frame.
    #[inline]
    pub fn storage_identity(&self) -> ColumnIdentity {
        match &self.data {
            ColumnData::F64(b, v) => ColumnIdentity(0, b.as_ptr() as usize, 0, validity_id(v), b.len()),
            ColumnData::F32(b, v) => ColumnIdentity(1, b.as_ptr() as usize, 0, validity_id(v), b.len()),
            ColumnData::Bool(b, v) => ColumnIdentity(2, b.as_ptr() as usize, 0, validity_id(v), b.len()),
            ColumnData::I64(b, v) => ColumnIdentity(3, b.as_ptr() as usize, 0, validity_id(v), b.len()),
            ColumnData::I32(b, v) => ColumnIdentity(4, b.as_ptr() as usize, 0, validity_id(v), b.len()),
            ColumnData::Str(b, v) => {
                let (off, data, len) = b.identity();
                ColumnIdentity(5, off, data, validity_id(v), len)
            }
            ColumnData::Datetime(b, v) => ColumnIdentity(6, b.as_ptr() as usize, 0, validity_id(v), b.len()),
        }
    }

    /// Exact newly allocated bytes of `output` relative to `self`: `0` when
    /// `output` shares `self`'s full storage identity, and excludes shared
    /// `Arc`-cloned validity words when `output` reuses the validity mask of
    /// `self` or of `operand` (a binary operation's right column, whose mask a
    /// dense left side passes through).
    pub(crate) fn newly_allocated_bytes(&self, operand: Option<&Column>, output: &Column) -> u128 {
        let in_id = self.storage_identity();
        let out_id = output.storage_identity();
        if in_id == out_id {
            return 0;
        }
        let total = output.storage_bytes();
        let shares_mask = |id: ColumnIdentity| id.3.is_some() && id.3 == out_id.3;
        if shares_mask(in_id) || operand.is_some_and(|o| shares_mask(o.storage_identity())) {
            total.saturating_sub(crate::ValiditySpec::Bitmap { rows: output.len() }.bytes())
        } else {
            total
        }
    }

    /// Capacity of the owned or shared backing allocations held by this column.
    pub fn allocated_bytes(&self) -> u128 {
        let payload = match &self.data {
            ColumnData::F64(b, _) => buffer_allocated_bytes(b),
            ColumnData::F32(b, _) => buffer_allocated_bytes(b),
            ColumnData::I64(b, _) | ColumnData::Datetime(b, _) => buffer_allocated_bytes(b),
            ColumnData::I32(b, _) => buffer_allocated_bytes(b),
            ColumnData::Bool(b, _) => buffer_allocated_bytes(b),
            ColumnData::Str(b, _) => b.allocated_bytes(),
        };
        payload + self.validity().allocated_bytes()
    }

    /// Exact byte footprint of materializing this whole column.
    #[inline]
    pub fn storage_bytes(&self) -> u128 {
        self.slice_bytes(0, self.len())
    }

    /// Exact [`crate::BufferKind`] for materializing `[start, end)` with optional live
    /// float `spare` capacity.
    #[inline]
    pub(crate) fn slice_buffer_kind(&self, start: usize, end: usize, spare: usize) -> crate::BufferKind {
        let count = end - start;
        match &self.data {
            ColumnData::F64(_, v) => crate::BufferKind::FixedColumn {
                dtype: DType::F64,
                rows: count,
                spare,
                validity: if v.has_nulls() { crate::ValiditySpec::Bitmap { rows: count } } else { crate::ValiditySpec::None },
            },
            ColumnData::F32(_, v) => crate::BufferKind::FixedColumn {
                dtype: DType::F32,
                rows: count,
                spare,
                validity: if v.has_nulls() { crate::ValiditySpec::Bitmap { rows: count } } else { crate::ValiditySpec::None },
            },
            ColumnData::Datetime(_, v) => crate::BufferKind::FixedColumn {
                dtype: DType::Datetime,
                rows: count,
                spare: 0,
                validity: if v.has_nulls() { crate::ValiditySpec::Bitmap { rows: count } } else { crate::ValiditySpec::None },
            },
            ColumnData::Bool(_, v) => crate::BufferKind::FixedColumn {
                dtype: DType::Bool,
                rows: count,
                spare: 0,
                validity: if v.has_nulls() {
                    crate::ValiditySpec::Bitmap { rows: count }
                } else {
                    crate::ValiditySpec::None
                },
            },
            ColumnData::I64(_, v) => crate::BufferKind::FixedColumn {
                dtype: DType::I64,
                rows: count,
                spare: 0,
                validity: if v.has_nulls() {
                    crate::ValiditySpec::Bitmap { rows: count }
                } else {
                    crate::ValiditySpec::None
                },
            },
            ColumnData::I32(_, v) => crate::BufferKind::FixedColumn {
                dtype: DType::I32,
                rows: count,
                spare: 0,
                validity: if v.has_nulls() {
                    crate::ValiditySpec::Bitmap { rows: count }
                } else {
                    crate::ValiditySpec::None
                },
            },
            ColumnData::Str(b, v) => crate::BufferKind::StrColumn {
                rows: count,
                spare_rows: 0,
                payload_bytes: b.slice_payload_bytes(start, end),
                spare_bytes: 0,
                validity: if v.has_nulls() {
                    crate::ValiditySpec::Bitmap { rows: count }
                } else {
                    crate::ValiditySpec::None
                },
            },
        }
    }

    /// Exact byte footprint of materializing `[start, end)`.
    #[inline]
    pub fn slice_bytes(&self, start: usize, end: usize) -> u128 {
        self.slice_buffer_kind(start, end, 0).bytes()
    }

    /// Exact byte footprint of materializing `[start, end)` with `spare` live float capacity.
    #[inline]
    pub fn slice_with_spare_bytes(&self, start: usize, end: usize, spare: usize) -> u128 {
        self.slice_buffer_kind(start, end, spare).bytes()
    }

    /// Whether live compaction can shift `[start, end)` in place without allocating.
    #[inline]
    pub(crate) fn can_compact_in_place(&self, start: usize, end: usize, spare: usize) -> bool {
        match &self.data {
            ColumnData::F64(v, valid) => !valid.has_nulls() && v.can_compact_in_place(start, end, spare),
            ColumnData::F32(v, valid) => !valid.has_nulls() && v.can_compact_in_place(start, end, spare),
            _ => false,
        }
    }

    /// Exact new bytes allocated by compacting `[start, end)` with `spare` live float capacity.
    #[inline]
    pub(crate) fn compact_range_bytes(&self, start: usize, end: usize, spare: usize) -> u128 {
        if self.can_compact_in_place(start, end, spare) {
            0
        } else {
            self.slice_with_spare_bytes(start, end, spare)
        }
    }

    /// Exact [`crate::BufferKind`] for materializing [`Column::shift`].
    #[inline]
    pub(crate) fn shift_buffer_kind(&self, n: isize) -> crate::BufferKind {
        let len = self.len();
        match &self.data {
            ColumnData::Str(b, v) => {
                let (off, _) = b.buffers();
                let off = off.as_slice();
                let data = if n >= 0 {
                    let k = (n as usize).min(len);
                    (off[len - k] - off[0]) as u128
                } else {
                    let k = n.unsigned_abs().min(len);
                    (off[len] - off[k]) as u128
                };
                crate::BufferKind::StrColumn {
                    rows: len,
                    spare_rows: 0,
                    payload_bytes: data,
                    spare_bytes: 0,
                    validity: if n != 0 || v.has_nulls() {
                        crate::ValiditySpec::Bitmap { rows: len }
                    } else {
                        crate::ValiditySpec::None
                    },
                }
            }
            _ => crate::BufferKind::FixedColumn {
                dtype: self.dtype(),
                rows: len,
                spare: 0,
                validity: if n != 0 || self.has_missing() {
                    crate::ValiditySpec::Bitmap { rows: len }
                } else {
                    crate::ValiditySpec::None
                },
            },
        }
    }

    /// Exact byte footprint of materializing [`Column::shift`].
    #[inline]
    pub fn shift_bytes(&self, n: isize) -> u128 {
        self.shift_buffer_kind(n).bytes()
    }

    /// Exact [`crate::BufferKind`] for materializing a gather over `rows`.
    #[doc(hidden)]
    pub fn gather_buffer_kind(
        &self,
        rows: impl ExactSizeIterator<Item = usize>,
        spare: usize,
        bytes: usize,
    ) -> Result<crate::BufferKind> {
        let count = rows.len();
        Ok(match &self.data {
            ColumnData::Str(b, v) => {
                let data: u128 = rows.filter(|&i| v.is_valid_in_bounds(i)).map(|i| b.get(i).len() as u128).sum();
                let (row_cap, data_cap) = super::gather::str_gather_capacities(count, data, spare, bytes)?;
                crate::BufferKind::StrColumn {
                    rows: count,
                    spare_rows: row_cap.saturating_sub(count),
                    payload_bytes: data,
                    spare_bytes: data_cap.saturating_sub(data),
                    validity: if v.has_nulls() {
                        crate::ValiditySpec::Bitmap { rows: count }
                    } else {
                        crate::ValiditySpec::None
                    },
                }
            }
            _ => {
                let total = count
                    .checked_add(spare)
                    .ok_or_else(|| crate::materialization::reservation_error(count, "column values"))?;
                let elem = crate::materialization::fixed_elem_bytes(self.dtype());
                let cap = if spare == 0 {
                    total
                } else {
                    total.max(if elem == 1 { 8 } else { 4 })
                };
                crate::BufferKind::FixedColumn {
                    dtype: self.dtype(),
                    rows: count,
                    spare: cap.saturating_sub(count),
                    validity: if self.has_missing() {
                        crate::ValiditySpec::Bitmap { rows: count }
                    } else {
                        crate::ValiditySpec::None
                    },
                }
            }
        })
    }

    /// Exact byte footprint of materializing a gather over `rows`.
    pub fn gather_bytes(&self, rows: impl ExactSizeIterator<Item = usize>) -> u128 {
        self.gather_buffer_kind(rows, 0, 0).map_or(u128::MAX, crate::BufferKind::bytes)
    }

    /// Exact [`crate::BufferKind`] for materializing [`Column::fill_dir`].
    pub(crate) fn fill_dir_buffer_kind(&self, forward: bool) -> crate::BufferKind {
        if !self.has_missing() {
            return crate::BufferKind::Overhead { bytes: 0 };
        }
        let len = self.len();
        match &self.data {
            ColumnData::Str(b, v) => {
                let mut last_len = 0u128;
                let mut data = 0u128;
                for k in 0..len {
                    let i = if forward { k } else { len - 1 - k };
                    if v.is_valid(i) {
                        last_len = b.get(i).len() as u128;
                    }
                    data = data.saturating_add(last_len);
                }
                let has_out_nulls = len > 0 && !v.is_valid(if forward { 0 } else { len - 1 });
                crate::BufferKind::StrColumn {
                    rows: len,
                    spare_rows: 0,
                    payload_bytes: data,
                    spare_bytes: 0,
                    validity: if has_out_nulls {
                        crate::ValiditySpec::Bitmap { rows: len }
                    } else {
                        crate::ValiditySpec::None
                    },
                }
            }
            _ => self.slice_buffer_kind(0, len, 0),
        }
    }

    /// Exact byte footprint of materializing [`Column::fill_dir`] (`0` when no
    /// cell is missing and the column is cloned zero-copy).
    pub fn fill_dir_bytes(&self, forward: bool) -> u128 {
        self.fill_dir_buffer_kind(forward).bytes()
    }

    /// Exact [`crate::BufferKind`] for materializing [`Column::cum_extreme`].
    pub(crate) fn cum_extreme_buffer_kind(&self, want_max: bool) -> crate::BufferKind {
        self.optional_gather_kind(self.cumulative_extreme_positions(want_max, crate::ReductionOptions::default()))
    }

    /// Exact byte footprint of materializing [`Column::cum_extreme`].
    pub fn cum_extreme_bytes(&self, want_max: bool) -> u128 {
        self.cum_extreme_buffer_kind(want_max).bytes()
    }

    /// Whether growing by `added` rows (rewriting the last one when `replaces`) needs
    /// no preparation: value-only storage that already holds its spare rows and the
    /// rows it rewrites, the state every appended bar after the
    /// first leaves behind. Masked and text storage always prepare, because their
    /// masks and payloads depend on the incoming cells.
    #[inline]
    pub(crate) fn growth_is_prepared(&self, added: usize, replaces: bool) -> bool {
        match &self.data {
            ColumnData::F64(b, v) => !v.has_nulls() && b.is_reserved_from(written_from(b.len(), replaces), added),
            ColumnData::F32(b, v) => !v.has_nulls() && b.is_reserved_from(written_from(b.len(), replaces), added),
            ColumnData::Datetime(b, v) => !v.has_nulls() && b.is_reserved_from(written_from(b.len(), replaces), added),
            _ => false,
        }
    }

    /// Bytes [`prepare_growth`](Self::prepare_growth) will require across value,
    /// offset, payload and validity storage (`0` when already prepared).
    pub(crate) fn growth_bytes(
        &self,
        added: usize,
        source: Option<&Column>,
        cell: Option<usize>,
        replaces: bool,
    ) -> Result<u128> {
        self.growth_bytes_with(added, source_str_bytes(source, cell), missing(source, cell), replaces)
    }

    pub(crate) fn growth_bytes_with(
        &self,
        added: usize,
        str_bytes: usize,
        has_missing: bool,
        replaces: bool,
    ) -> Result<u128> {
        match &self.data {
            ColumnData::F64(b, v) => Ok(b
                .growth_bytes(written_from(b.len(), replaces), added)?
                .saturating_add(v.growth_bytes(b.len(), added, has_missing)?)),
            ColumnData::F32(b, v) => Ok(b
                .growth_bytes(written_from(b.len(), replaces), added)?
                .saturating_add(v.growth_bytes(b.len(), added, has_missing)?)),
            ColumnData::Datetime(b, v) => Ok(b
                .growth_bytes(written_from(b.len(), replaces), added)?
                .saturating_add(v.growth_bytes(b.len(), added, has_missing)?)),
            ColumnData::Bool(b, v) => Ok(b
                .growth_bytes(written_from(b.len(), replaces), added)?
                .saturating_add(v.growth_bytes(b.len(), added, has_missing)?)),
            ColumnData::I64(b, v) => Ok(b
                .growth_bytes(written_from(b.len(), replaces), added)?
                .saturating_add(v.growth_bytes(b.len(), added, has_missing)?)),
            ColumnData::I32(b, v) => Ok(b
                .growth_bytes(written_from(b.len(), replaces), added)?
                .saturating_add(v.growth_bytes(b.len(), added, has_missing)?)),
            ColumnData::Str(b, v) => Ok(b
                .growth_bytes(added, str_net_growth(b, str_bytes, replaces), replaces)?
                .saturating_add(v.growth_bytes(b.len(), added, has_missing)?)),
        }
    }

    /// Prepare COW and allocation before index/replacement/cache publication.
    /// Values and input facts stay unchanged, including on a reservation error.
    pub(crate) fn prepare_growth(&mut self, added: usize, source: Option<&Column>, cell: Option<usize>, replaces: bool) -> Result<()> {
        self.prepare_growth_with(added, source_str_bytes(source, cell), missing(source, cell), replaces)
    }

    pub(crate) fn prepare_growth_admitted(
        &mut self,
        added: usize,
        source: Option<&Column>,
        cell: Option<usize>,
        replaces: bool,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<()> {
        self.prepare_growth_with_admitted(
            added,
            source_str_bytes(source, cell),
            missing(source, cell),
            replaces,
            admitted,
            slot,
        )
    }

    pub(crate) fn prepare_growth_with(&mut self, added: usize, str_bytes: usize, has_missing: bool, replaces: bool) -> Result<()> {
        let bytes = self.growth_bytes_with(added, str_bytes, has_missing, replaces)?;
        let mut budget = crate::MemoryBudget::host_default();
        let (plan, slot) = crate::MaterializationPlan::single(
            "column growth",
            self.len().saturating_add(added),
            crate::BufferKind::Overhead { bytes },
        );
        let mut admitted = plan.admit(&mut budget)?;
        self.prepare_growth_with_admitted(added, str_bytes, has_missing, replaces, &mut admitted, slot)?;
        admitted.finish();
        Ok(())
    }

    pub(crate) fn prepare_growth_with_admitted(
        &mut self,
        added: usize,
        str_bytes: usize,
        has_missing: bool,
        replaces: bool,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<()> {
        match &mut self.data {
            ColumnData::F64(b, v) => {
                b.try_reserve_from_admitted(written_from(b.len(), replaces), added, admitted, slot)?;
                v.prepare_growth_admitted(b.len(), added, has_missing, admitted, slot)?;
            }
            ColumnData::F32(b, v) => {
                b.try_reserve_from_admitted(written_from(b.len(), replaces), added, admitted, slot)?;
                v.prepare_growth_admitted(b.len(), added, has_missing, admitted, slot)?;
            }
            ColumnData::Datetime(b, v) => {
                b.try_reserve_from_admitted(written_from(b.len(), replaces), added, admitted, slot)?;
                v.prepare_growth_admitted(b.len(), added, has_missing, admitted, slot)?;
            }
            ColumnData::Bool(b, v) => {
                b.try_reserve_from_admitted(written_from(b.len(), replaces), added, admitted, slot)?;
                v.prepare_growth_admitted(b.len(), added, has_missing, admitted, slot)?;
            }
            ColumnData::I64(b, v) => {
                b.try_reserve_from_admitted(written_from(b.len(), replaces), added, admitted, slot)?;
                v.prepare_growth_admitted(b.len(), added, has_missing, admitted, slot)?;
            }
            ColumnData::I32(b, v) => {
                b.try_reserve_from_admitted(written_from(b.len(), replaces), added, admitted, slot)?;
                v.prepare_growth_admitted(b.len(), added, has_missing, admitted, slot)?;
            }
            ColumnData::Str(b, v) => {
                let net = str_net_growth(b, str_bytes, replaces);
                b.prepare_growth_admitted(added, net, replaces, admitted, slot)?;
                v.prepare_growth_admitted(b.len(), added, has_missing, admitted, slot)?;
            }
        }
        Ok(())
    }

    /// Bytes [`prepare_scatter`](Self::prepare_scatter) will require to make rows
    /// from `from` on (and their validity mask) exclusively writable.
    pub(crate) fn scatter_growth_bytes(&self, from: usize, has_missing: bool) -> Result<u128> {
        match &self.data {
            ColumnData::F64(b, v) => {
                Ok(b.growth_bytes(from, 0)?.saturating_add(v.scatter_growth_bytes(b.len(), from, has_missing)?))
            }
            ColumnData::F32(b, v) => {
                Ok(b.growth_bytes(from, 0)?.saturating_add(v.scatter_growth_bytes(b.len(), from, has_missing)?))
            }
            ColumnData::Datetime(b, v) => {
                Ok(b.growth_bytes(from, 0)?.saturating_add(v.scatter_growth_bytes(b.len(), from, has_missing)?))
            }
            ColumnData::Bool(b, v) => {
                Ok(b.growth_bytes(from, 0)?.saturating_add(v.scatter_growth_bytes(b.len(), from, has_missing)?))
            }
            ColumnData::I64(b, v) => {
                Ok(b.growth_bytes(from, 0)?.saturating_add(v.scatter_growth_bytes(b.len(), from, has_missing)?))
            }
            ColumnData::I32(b, v) => {
                Ok(b.growth_bytes(from, 0)?.saturating_add(v.scatter_growth_bytes(b.len(), from, has_missing)?))
            }
            ColumnData::Str(_, _) => unreachable!("strings rebuild rather than scatter in place"), // LCOV_EXCL_LINE
        }
    }

    /// Fallibly make rows `[from, len)` exclusively writable without publishing
    /// an all-valid bitmap on `self`, returning any staged bitmap for commit.
    pub(crate) fn stage_scatter(&mut self, from: usize, has_missing: bool) -> Result<Option<Arc<crate::Bitmap>>> {
        let bytes = self.scatter_growth_bytes(from, has_missing)?;
        let mut budget = crate::MemoryBudget::host_default();
        let (plan, slot) = crate::MaterializationPlan::single(
            "column write bytes",
            self.len(),
            crate::BufferKind::Overhead { bytes },
        );
        let mut admitted = plan.admit(&mut budget)?;
        let out = self.stage_scatter_admitted(from, has_missing, &mut admitted, slot)?;
        admitted.finish();
        Ok(out)
    }

    pub(crate) fn stage_scatter_admitted(
        &mut self,
        from: usize,
        has_missing: bool,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Option<Arc<crate::Bitmap>>> {
        match &mut self.data {
            ColumnData::F64(b, v) => {
                b.try_reserve_from_admitted(from, 0, admitted, slot)?;
                v.stage_scatter_admitted(b.len(), from, has_missing, admitted, slot)
            }
            ColumnData::F32(b, v) => {
                b.try_reserve_from_admitted(from, 0, admitted, slot)?;
                v.stage_scatter_admitted(b.len(), from, has_missing, admitted, slot)
            }
            ColumnData::Datetime(b, v) => {
                b.try_reserve_from_admitted(from, 0, admitted, slot)?;
                v.stage_scatter_admitted(b.len(), from, has_missing, admitted, slot)
            }
            ColumnData::Bool(b, v) => {
                b.try_reserve_from_admitted(from, 0, admitted, slot)?;
                v.stage_scatter_admitted(b.len(), from, has_missing, admitted, slot)
            }
            ColumnData::I64(b, v) => {
                b.try_reserve_from_admitted(from, 0, admitted, slot)?;
                v.stage_scatter_admitted(b.len(), from, has_missing, admitted, slot)
            }
            ColumnData::I32(b, v) => {
                b.try_reserve_from_admitted(from, 0, admitted, slot)?;
                v.stage_scatter_admitted(b.len(), from, has_missing, admitted, slot)
            }
            ColumnData::Str(_, _) => unreachable!("strings rebuild rather than scatter in place"), // LCOV_EXCL_LINE
        }
    }

    pub(crate) fn install_staged_validity(&mut self, staged: Option<Arc<crate::Bitmap>>) {
        match &mut self.data {
            ColumnData::F64(_, v) | ColumnData::F32(_, v) | ColumnData::Datetime(_, v)
            | ColumnData::Bool(_, v) | ColumnData::I64(_, v) | ColumnData::I32(_, v) => {
                v.install_staged(staged);
            }
            _ => {}
        }
    }

    /// Fallibly make rows `[from, len)` and their validity writable before an
    /// immediate in-place scatter or tail write.
    pub(crate) fn prepare_scatter(&mut self, from: usize, has_missing: bool) -> Result<()> {
        let staged = self.stage_scatter(from, has_missing)?;
        self.install_staged_validity(staged);
        Ok(())
    }

    pub(crate) fn finish_growth(&mut self) {
        match &mut self.data {
            ColumnData::F64(_, v) | ColumnData::F32(_, v) | ColumnData::Datetime(_, v)
            | ColumnData::Bool(_, v) | ColumnData::I64(_, v) | ColumnData::I32(_, v) | ColumnData::Str(_, v) => v.finish_growth(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn impossible_shared_buffer_and_bitmap_growth_return_errors_without_writes() {
        let mut buffer = Buffer::from_vec(vec![1i64]);
        let before = buffer.clone();
        assert!(matches!(buffer.try_reserve(usize::MAX), Err(VolasError::Overflow(_))));
        assert_eq!(buffer, before);
        let mut validity = Validity::dense();
        let mut budget = crate::MemoryBudget::host_default();
        let (plan, slot) = crate::MaterializationPlan::single(
            "validity words",
            1,
            crate::BufferKind::Overhead { bytes: 0 },
        );
        let mut admitted = plan.admit(&mut budget).unwrap();
        assert!(matches!(
            validity.prepare_growth_admitted(usize::MAX, 1, true, &mut admitted, slot),
            Err(VolasError::Overflow(_))
        ));
        assert_eq!(validity, Validity::dense());
    }
}
