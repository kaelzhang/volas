//! Storage growth belongs to Column. Frame commits only after every column has
//! admitted value, offset, payload and validity capacity, including missing pads.
use std::sync::Arc;
use super::*;

#[cold]
pub(crate) fn capacity_error() -> VolasError { VolasError::Overflow("cannot reserve column growth: capacity overflow".into()) }
#[cold]
pub(crate) fn allocation_error(error: std::collections::TryReserveError) -> VolasError {
    VolasError::Overflow(format!("cannot reserve column growth: {error}"))
}
// Mask work belongs only to nullable storage; float/datetime growth never
// dispatches the source's validity or reads its cell presence.
#[inline]
fn missing(source: Option<&Column>, cell: Option<usize>) -> bool {
    source.is_none_or(|s| cell.map_or_else(|| s.validity().is_some_and(Validity::has_nulls), |row| !s.is_valid(row)))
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

#[inline]
fn validity_bytes(len: usize, has_nulls: bool) -> u128 {
    if has_nulls { len.div_ceil(8) as u128 } else { 0 }
}

/// Exact value-storage bytes for a fixed-width dtype of `len` rows (lower bound
/// for `DType::Utf8`: offset array plus 1 byte per cell).
#[inline]
pub fn dtype_storage_bytes(dtype: DType, len: usize) -> u128 {
    let n = len as u128;
    match dtype {
        DType::F64 | DType::I64 | DType::Datetime => n.saturating_mul(8),
        DType::F32 | DType::I32 => n.saturating_mul(4),
        DType::Bool => n,
        DType::Utf8 => (n.saturating_add(1)).saturating_mul(8).saturating_add(n),
    }
}

/// Exact byte footprint of an all-missing column of `dtype` with `len` rows
/// (values or string offsets plus validity words for nullable dtypes).
#[inline]
pub fn na_storage_bytes(dtype: DType, len: usize) -> u128 {
    let n = len as u128;
    let mask = if len > 0 { n.div_ceil(64).saturating_mul(8) } else { 0 };
    match dtype {
        DType::F64 | DType::Datetime => n.saturating_mul(8),
        DType::F32 => n.saturating_mul(4),
        DType::I64 => n.saturating_mul(8).saturating_add(mask),
        DType::I32 => n.saturating_mul(4).saturating_add(mask),
        DType::Bool => n.saturating_add(mask),
        DType::Utf8 => n.saturating_add(1).saturating_mul(8).saturating_add(mask),
    }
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
            ColumnData::F64(b) => ColumnIdentity(0, b.as_ptr() as usize, 0, None, b.len()),
            ColumnData::F32(b) => ColumnIdentity(1, b.as_ptr() as usize, 0, None, b.len()),
            ColumnData::Bool(b, v) => ColumnIdentity(2, b.as_ptr() as usize, 0, validity_id(v), b.len()),
            ColumnData::I64(b, v) => ColumnIdentity(3, b.as_ptr() as usize, 0, validity_id(v), b.len()),
            ColumnData::I32(b, v) => ColumnIdentity(4, b.as_ptr() as usize, 0, validity_id(v), b.len()),
            ColumnData::Str(b, v) => {
                let (off, data, len) = b.identity();
                ColumnIdentity(5, off, data, validity_id(v), len)
            }
            ColumnData::Datetime(b) => ColumnIdentity(6, b.as_ptr() as usize, 0, None, b.len()),
        }
    }

    /// Exact byte footprint of materializing this whole column.
    #[inline]
    pub fn storage_bytes(&self) -> u128 {
        match &self.data {
            ColumnData::Str(b, v) => b.storage_bytes().saturating_add(validity_bytes(b.len(), v.has_nulls())),
            _ => dtype_storage_bytes(self.dtype(), self.len())
                .saturating_add(validity_bytes(self.len(), self.validity().is_some_and(Validity::has_nulls))),
        }
    }

    /// Exact byte footprint of materializing `[start, end)`.
    #[inline]
    pub fn slice_bytes(&self, start: usize, end: usize) -> u128 {
        let count = end - start;
        match &self.data {
            ColumnData::Str(b, v) => b.slice_bytes(start, end).saturating_add(validity_bytes(count, v.has_nulls())),
            _ => dtype_storage_bytes(self.dtype(), count)
                .saturating_add(validity_bytes(count, self.validity().is_some_and(Validity::has_nulls))),
        }
    }

    /// Exact byte footprint of materializing `[start, end)` with `spare` live float capacity.
    #[inline]
    pub fn slice_with_spare_bytes(&self, start: usize, end: usize, spare: usize) -> u128 {
        let count = end - start;
        match &self.data {
            ColumnData::F64(_) => ((count as u128).saturating_add(spare as u128)).saturating_mul(8),
            ColumnData::F32(_) => ((count as u128).saturating_add(spare as u128)).saturating_mul(4),
            _ => self.slice_bytes(start, end),
        }
    }

    /// Whether live compaction can shift `[start, end)` in place without allocating.
    #[inline]
    pub(crate) fn can_compact_in_place(&self, start: usize, end: usize, spare: usize) -> bool {
        match &self.data {
            ColumnData::F64(v) => v.can_compact_in_place(start, end, spare),
            ColumnData::F32(v) => v.can_compact_in_place(start, end, spare),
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

    /// Exact byte footprint of materializing [`Column::shift`].
    #[inline]
    pub fn shift_bytes(&self, n: isize) -> u128 {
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
                ((len as u128).saturating_add(1))
                    .saturating_mul(std::mem::size_of::<i64>() as u128)
                    .saturating_add(data)
                    .saturating_add(validity_bytes(len, n != 0 || v.has_nulls()))
            }
            _ => dtype_storage_bytes(self.dtype(), len)
                .saturating_add(validity_bytes(len, self.validity().is_some() && (n != 0 || self.has_missing()))),
        }
    }

    /// Exact byte footprint of materializing a gather over `rows`.
    pub fn gather_bytes(&self, rows: impl ExactSizeIterator<Item = usize>) -> u128 {
        let count = rows.len();
        match &self.data {
            ColumnData::Str(b, v) => {
                let data: u128 = rows.map(|i| b.get(i).len() as u128).sum();
                ((count as u128).saturating_add(1))
                    .saturating_mul(std::mem::size_of::<i64>() as u128)
                    .saturating_add(data)
                    .saturating_add(validity_bytes(count, v.has_nulls()))
            }
            _ => dtype_storage_bytes(self.dtype(), count)
                .saturating_add(validity_bytes(count, self.validity().is_some_and(Validity::has_nulls))),
        }
    }

    /// Exact byte footprint of materializing [`Column::fill_dir`] (`0` when no
    /// cell is missing and the column is cloned zero-copy).
    pub fn fill_dir_bytes(&self, forward: bool) -> u128 {
        if !self.has_missing() {
            return 0;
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
                ((len as u128).saturating_add(1))
                    .saturating_mul(std::mem::size_of::<i64>() as u128)
                    .saturating_add(data)
                    .saturating_add(validity_bytes(len, has_out_nulls))
            }
            _ => self.storage_bytes(),
        }
    }

    /// Exact byte footprint of materializing [`Column::cum_extreme`].
    pub fn cum_extreme_bytes(&self, want_max: bool) -> u128 {
        let len = self.len();
        match &self.data {
            ColumnData::Str(b, v) => {
                let mut best: Option<usize> = None;
                let mut data = 0u128;
                for i in 0..len {
                    if v.is_valid(i) {
                        best = Some(match best {
                            None => i,
                            Some(prev) => {
                                let o = b.get(i).cmp(b.get(prev));
                                if (want_max && o == Ordering::Greater)
                                    || (!want_max && o == Ordering::Less)
                                {
                                    i
                                } else {
                                    prev
                                }
                            }
                        });
                        data = data.saturating_add(b.get(best.unwrap()).len() as u128);
                    } else {
                        data = data.saturating_add(b.get(i).len() as u128);
                    }
                }
                ((len as u128).saturating_add(1))
                    .saturating_mul(std::mem::size_of::<i64>() as u128)
                    .saturating_add(data)
                    .saturating_add(validity_bytes(len, v.has_nulls()))
            }
            _ => self.storage_bytes(),
        }
    }

    /// Whether growing by `added` rows (rewriting the last one when `replaces`) needs
    /// no preparation: value-only storage that already holds its spare rows and the
    /// rows it rewrites, the state every appended bar after the
    /// first leaves behind. Masked and text storage always prepare, because their
    /// masks and payloads depend on the incoming cells.
    #[inline]
    pub(crate) fn growth_is_prepared(&self, added: usize, replaces: bool) -> bool {
        match &self.data {
            ColumnData::F64(b) => b.is_reserved_from(written_from(b.len(), replaces), added),
            ColumnData::F32(b) => b.is_reserved_from(written_from(b.len(), replaces), added),
            ColumnData::Datetime(b) => b.is_reserved_from(written_from(b.len(), replaces), added),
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
            ColumnData::F64(b) => b.growth_bytes(written_from(b.len(), replaces), added),
            ColumnData::F32(b) => b.growth_bytes(written_from(b.len(), replaces), added),
            ColumnData::Datetime(b) => b.growth_bytes(written_from(b.len(), replaces), added),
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

    pub(crate) fn prepare_growth_with(&mut self, added: usize, str_bytes: usize, has_missing: bool, replaces: bool) -> Result<()> {
        let bytes = self.growth_bytes_with(added, str_bytes, has_missing, replaces)?;
        if bytes > 0 {
            crate::admit_bytes(self.len().saturating_add(added), bytes, "column growth")?;
        }
        match &mut self.data {
            ColumnData::F64(b) => b.try_reserve_from(written_from(b.len(), replaces), added)?,
            ColumnData::F32(b) => b.try_reserve_from(written_from(b.len(), replaces), added)?,
            ColumnData::Datetime(b) => b.try_reserve_from(written_from(b.len(), replaces), added)?,
            ColumnData::Bool(b, v) => {
                b.try_reserve_from(written_from(b.len(), replaces), added)?;
                v.prepare_growth(b.len(), added, has_missing)?;
            }
            ColumnData::I64(b, v) => {
                b.try_reserve_from(written_from(b.len(), replaces), added)?;
                v.prepare_growth(b.len(), added, has_missing)?;
            }
            ColumnData::I32(b, v) => {
                b.try_reserve_from(written_from(b.len(), replaces), added)?;
                v.prepare_growth(b.len(), added, has_missing)?;
            }
            ColumnData::Str(b, v) => {
                b.prepare_growth(added, str_net_growth(b, str_bytes, replaces), replaces)?;
                v.prepare_growth(b.len(), added, has_missing)?;
            }
        }
        Ok(())
    }

    /// Bytes [`prepare_scatter`](Self::prepare_scatter) will require to make rows
    /// from `from` on (and their validity mask) exclusively writable.
    pub(crate) fn scatter_growth_bytes(&self, from: usize, has_missing: bool) -> Result<u128> {
        match &self.data {
            ColumnData::F64(b) => b.growth_bytes(from, 0),
            ColumnData::F32(b) => b.growth_bytes(from, 0),
            ColumnData::Datetime(b) => b.growth_bytes(from, 0),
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
        if bytes > 0 {
            crate::admit_bytes(self.len(), bytes, "column write bytes")?;
        }
        match &mut self.data {
            ColumnData::F64(b) => { b.try_reserve_from(from, 0)?; Ok(None) }
            ColumnData::F32(b) => { b.try_reserve_from(from, 0)?; Ok(None) }
            ColumnData::Datetime(b) => { b.try_reserve_from(from, 0)?; Ok(None) }
            ColumnData::Bool(b, v) => {
                b.try_reserve_from(from, 0)?;
                v.stage_scatter(b.len(), from, has_missing)
            }
            ColumnData::I64(b, v) => {
                b.try_reserve_from(from, 0)?;
                v.stage_scatter(b.len(), from, has_missing)
            }
            ColumnData::I32(b, v) => {
                b.try_reserve_from(from, 0)?;
                v.stage_scatter(b.len(), from, has_missing)
            }
            ColumnData::Str(_, _) => unreachable!("strings rebuild rather than scatter in place"), // LCOV_EXCL_LINE
        }
    }

    pub(crate) fn install_staged_validity(&mut self, staged: Option<Arc<crate::Bitmap>>) {
        match &mut self.data {
            ColumnData::Bool(_, v) | ColumnData::I64(_, v) | ColumnData::I32(_, v) => {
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
            ColumnData::Bool(_, v) | ColumnData::I64(_, v) | ColumnData::I32(_, v) | ColumnData::Str(_, v) => v.finish_growth(),
            _ => {}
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
        assert!(matches!(validity.prepare_growth(usize::MAX, 1, true), Err(VolasError::Overflow(_))));
        assert_eq!(validity, Validity::dense());
    }
}
