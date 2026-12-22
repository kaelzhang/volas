//! Storage growth belongs to Column. Frame commits only after every column has
//! admitted value, offset, payload and validity capacity, including missing pads.
use super::*;

#[inline]
fn missing(source: Option<&Column>, cell: Option<usize>) -> bool {
    source.is_none_or(|s| cell.map_or_else(|| s.has_missing(), |row| !s.is_valid(row)))
}

fn replacement_valid(source: Option<&Column>, cell: Option<usize>, replaces: bool) -> Option<bool> {
    replaces.then(|| source.is_some_and(|s| s.is_valid(cell.unwrap_or(0))))
}

#[inline]
fn str_net_growth(dst: &StrBuffer, bytes: usize, replaces: bool) -> usize {
    let removed = if replaces && !dst.is_empty() { dst.get(dst.len() - 1).len() } else { 0 };
    bytes.saturating_sub(removed)
}

#[inline]
fn source_str_bytes(source: Option<&Column>, cell: Option<usize>) -> usize {
    match source {
        Some(Column { data: ColumnValues::Str(s), .. }) => {
            cell.map_or_else(|| s.buffers().1.len(), |row| s.get(row).len())
        }
        _ => 0,
    }
}

/// The first row an admitted commit writes: the last row when it is replaced,
/// else only the rows it appends.
#[inline]
pub(super) fn written_from(len: usize, replaces: bool) -> usize {
    len - usize::from(replaces && len > 0)
}

/// Pointer-level storage identity of a [`Column`]: two columns with equal
/// identities share the same backing buffers and validity bitmap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ColumnIdentity(u8, usize, usize, Option<(usize, u64)>, usize);

/// Tiny 8-slot FIFO stack cache keyed by `K` so repeated `Arc`-shared columns
/// are priced/scanned once in O(unique columns).
pub(crate) struct IdentityCache<K: Copy + PartialEq, V: Copy> {
    slots: [Option<(K, V)>; 8],
    next: usize,
}

impl<K: Copy + PartialEq, V: Copy> IdentityCache<K, V> {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self { slots: [None; 8], next: 0 }
    }

    #[inline]
    pub(crate) fn get(&self, key: K) -> Option<V> {
        self.slots
            .iter()
            .flatten()
            .find(|&&(k, _)| k == key)
            .map(|&(_, v)| v)
    }

    #[inline]
    pub(crate) fn get_or_insert(&mut self, key: K, compute: impl FnOnce() -> V) -> V {
        if let Some(cached) = self.get(key) {
            return cached;
        }
        let value = compute();
        self.slots[self.next] = Some((key, value));
        self.next = (self.next + 1) & 7;
        value
    }

    #[inline]
    pub(crate) fn get_or_try_insert(
        &mut self,
        key: K,
        compute: impl FnOnce() -> Result<V>,
    ) -> Result<V> {
        if let Some(cached) = self.get(key) {
            return Ok(cached);
        }
        let value = compute()?;
        self.slots[self.next] = Some((key, value));
        self.next = (self.next + 1) & 7;
        Ok(value)
    }
}

#[inline]
fn validity_id(v: &Validity) -> Option<(usize, u64)> {
    v.identity()
}

/// Exact byte footprint of an all-missing column of `dtype` with `len` rows
/// (values or string offsets plus validity words for nullable dtypes).
#[inline]
pub fn na_storage_bytes(dtype: DType, len: usize) -> u128 {
    super::selection::storage_bytes(dtype, len, false, 0)
}

/// Sum materialized bytes across `cols`, deduplicating repeated `Arc`-shared
/// columns with a tiny stack cache so wide shared frames run in O(unique columns).
pub fn sum_column_bytes<'a>(
    cols: impl IntoIterator<Item = &'a Column>,
    mut bytes_of: impl FnMut(&Column) -> u128,
) -> u128 {
    let mut cache = IdentityCache::new();
    let mut total = 0u128;
    for col in cols {
        let bytes = cache.get_or_insert(col.storage_identity(), || bytes_of(col));
        total = total.saturating_add(bytes);
    }
    total
}

impl Column {
    /// Storage identity for deduplicating `Arc`-shared columns across a frame.
    #[doc(hidden)]
    #[inline]
    pub fn storage_identity(&self) -> ColumnIdentity {
        let vid = validity_id(&self.validity);
        match &self.data {
            ColumnValues::F64(b) => ColumnIdentity(0, b.as_ptr() as usize, 0, vid, b.len()),
            ColumnValues::F32(b) => ColumnIdentity(1, b.as_ptr() as usize, 0, vid, b.len()),
            ColumnValues::Bool(b) => ColumnIdentity(2, b.as_ptr() as usize, 0, vid, b.len()),
            ColumnValues::I64(b) => ColumnIdentity(3, b.as_ptr() as usize, 0, vid, b.len()),
            ColumnValues::I32(b) => ColumnIdentity(4, b.as_ptr() as usize, 0, vid, b.len()),
            ColumnValues::Str(b) => {
                let (off, data, len) = b.identity();
                ColumnIdentity(5, off, data, vid, len)
            }
            ColumnValues::Datetime(b) => ColumnIdentity(6, b.as_ptr() as usize, 0, vid, b.len()),
        }
    }

    /// Capacity of the owned or shared backing allocations held by this column.
    #[doc(hidden)]
    pub fn allocated_bytes(&self) -> u128 {
        let payload = dispatch_fixed_buffer!(&self.data, b => b.allocated_bytes(), Str(b) => b.allocated_bytes());
        payload + self.validity.allocated_bytes()
    }

    /// Exact byte footprint of materializing this whole column.
    #[doc(hidden)]
    #[inline]
    pub fn storage_bytes(&self) -> u128 {
        self.slice_bytes(0, self.len())
    }

    /// Exact byte footprint of materializing `[start, end)`.
    #[doc(hidden)]
    #[inline]
    pub fn slice_bytes(&self, start: usize, end: usize) -> u128 {
        self.slice_with_spare_bytes(start, end, 0)
    }

    /// Exact byte footprint of materializing `[start, end)` with `spare` live float capacity.
    #[doc(hidden)]
    #[inline]
    pub fn slice_with_spare_bytes(&self, start: usize, end: usize, spare: usize) -> u128 {
        let count = end - start;
        let validity = if self.validity.has_nulls() && !self.validity.has_inline_missing_prefix() {
            crate::validity::words_for(count) as u128 * 8
        } else {
            0
        };
        let payload = match &self.data {
            ColumnValues::Str(b) => {
                (count as u128 + 1) * 8 + b.slice_payload_bytes(start, end)
            }
            _ => {
                let dtype = self.dtype();
                let rows = count as u128 + if dtype.is_float() { spare as u128 } else { 0 };
                rows.saturating_mul(fixed_elem_bytes(dtype) as u128)
            }
        };
        payload.saturating_add(validity)
    }

    /// Exact O(1) data-buffer payload bytes for slicing `[start, end)` with `spare`
    /// float capacity (excludes optional packed validity words).
    #[doc(hidden)]
    #[inline]
    pub fn slice_payload_bytes(&self, start: usize, end: usize, spare: usize) -> Result<u128> {
        let count = crate::bounds::check_range(start, end, self.len(), "column slice")?;
        match &self.data {
            ColumnValues::F64(_) | ColumnValues::F32(_) => {
                let cap = count
                    .checked_add(spare)
                    .ok_or_else(|| crate::budget::capacity_overflow("column slice"))?;
                Ok((cap as u128).saturating_mul(fixed_elem_bytes(self.dtype()) as u128))
            }
            ColumnValues::Str(sb) => Ok(sb.slice_bytes(start, end)),
            _ => Ok((count as u128).saturating_mul(fixed_elem_bytes(self.dtype()) as u128)),
        }
    }

    /// Exact O(1) output data-buffer byte floor for `Column::shift_funded(n, ..)`.
    #[doc(hidden)]
    pub fn shift_output_floor_bytes(&self, n: isize) -> u128 {
        let len = self.len();
        match &self.data {
            ColumnValues::Str(sb) => {
                let (src_start, src_end) = if n >= 0 {
                    (0, len.saturating_sub(n as usize))
                } else {
                    (n.unsigned_abs().min(len), len)
                };
                let kept_off = ((src_end - src_start) as u128)
                    .saturating_add(1)
                    .saturating_mul(8);
                let payload = sb
                    .slice_bytes(src_start, src_end)
                    .saturating_sub(kept_off);
                ((len as u128).saturating_add(1))
                    .saturating_mul(8)
                    .saturating_add(payload)
            }
            _ => (len as u128).saturating_mul(fixed_elem_bytes(self.dtype()) as u128),
        }
    }

    /// Exact output data-buffer byte floor for directional fill (`ffill` / `bfill`).
    #[doc(hidden)]
    pub fn fill_dir_output_bytes(&self, forward: bool) -> u128 {
        if !self.has_missing() {
            return 0;
        }
        let len = self.len();
        match &self.data {
            ColumnValues::Str(sb) => {
                let valid = &self.validity;
                let mut last_len = 0u128;
                let mut payload = 0u128;
                for k in 0..len {
                    let i = if forward { k } else { len - 1 - k };
                    if valid.is_valid_in_bounds(i) {
                        last_len = sb.get(i).len() as u128;
                    }
                    payload = payload.saturating_add(last_len);
                }
                ((len as u128).saturating_add(1))
                    .saturating_mul(8)
                    .saturating_add(payload)
            }
            _ => (len as u128).saturating_mul(fixed_elem_bytes(self.dtype()) as u128),
        }
    }

    /// Exact output data-buffer byte floor for applying `values` at `phys_start + vis_rows`.
    #[doc(hidden)]
    pub fn cell_writes_output_bytes(
        &self,
        phys_start: usize,
        vis_rows: &[usize],
        values: &Column,
    ) -> u128 {
        let n = self.len();
        match &self.data {
            ColumnValues::Str(sb) => {
                let valid = &self.validity;
                let offsets = (n as u128).saturating_add(1).saturating_mul(8);
                let existing_payload = sb.slice_payload_bytes(0, n);
                let monotonic = vis_rows.windows(2).all(|w| w[0] < w[1]);
                let new_payload = if monotonic {
                    let removed = if vis_rows.len() == n {
                        existing_payload
                    } else {
                        vis_rows.iter().fold(0u128, |acc, &vis| {
                            let p = phys_start + vis;
                            let cell = if valid.is_valid(p) {
                                sb.get(p).len() as u128
                            } else {
                                0
                            };
                            acc.saturating_add(cell)
                        })
                    };
                    let added = match &values.data {
                        ColumnValues::Str(vs) if values.len() == 1 => {
                            let cell = if values.validity.is_valid(0) {
                                vs.get(0).len() as u128
                            } else {
                                0
                            };
                            (vis_rows.len() as u128).saturating_mul(cell)
                        }
                        ColumnValues::Str(vs) => vs.slice_payload_bytes(0, values.len()),
                        _ => 0,
                    };
                    existing_payload
                        .saturating_sub(removed)
                        .saturating_add(added)
                } else {
                    match &values.data {
                        ColumnValues::Str(vs)
                            if values.len() == 1 && values.validity.is_valid(0) =>
                        {
                            vs.get(0).len() as u128
                        }
                        _ => 0,
                    }
                };
                offsets.saturating_add(new_payload)
            }
            _ => (n as u128).saturating_mul(fixed_elem_bytes(self.dtype()) as u128),
        }
    }

    /// Exact output data-buffer byte floor for a cumulative reduction (`cumsum`/`cumprod`/`cummin`/`cummax`).
    #[doc(hidden)]
    pub fn cumulative_reduce_output_bytes(
        &self,
        op: crate::Reduction,
        options: crate::ReductionOptions,
    ) -> u128 {
        use crate::Reduction;
        let rows = self.len();
        if let ColumnValues::Str(values) = &self.data {
            let offsets = (rows as u128).saturating_add(1).saturating_mul(8);
            if !matches!(op, Reduction::Min | Reduction::Max) {
                return offsets;
            }
            let want_max = op == Reduction::Max;
            let valid = &self.validity;
            let mut valid_count = 0usize;
            let mut seen_missing = false;
            let mut best: Option<&str> = None;
            let mut payload = 0u128;
            for row in 0..rows {
                if valid.is_valid_in_bounds(row) {
                    valid_count += 1;
                    let cur = values.get(row);
                    let chosen = match best {
                        None => cur,
                        Some(prev) if (want_max && cur > prev) || (!want_max && cur < prev) => cur,
                        Some(prev) => prev,
                    };
                    best = Some(chosen);
                    if valid_count >= options.min_count && (options.skipna || !seen_missing) {
                        payload = payload.saturating_add(chosen.len() as u128);
                    }
                } else {
                    seen_missing = true;
                }
            }
            return offsets.saturating_add(payload);
        }
        let out_dtype = match (self.dtype(), op) {
            (DType::Bool, Reduction::Sum | Reduction::Prod) => DType::I64,
            (dtype, _) => dtype,
        };
        (rows as u128).saturating_mul(fixed_elem_bytes(out_dtype) as u128)
    }

    /// Whether live compaction can shift `[start, end)` in place without allocating.
    #[inline]
    pub(crate) fn can_compact_in_place(&self, start: usize, end: usize, spare: usize) -> bool {
        if !self.validity.is_unmasked_storage() {
            return false;
        }
        match &self.data {
            ColumnValues::F64(v) => v.can_compact_in_place(start, end, spare),
            ColumnValues::F32(v) => v.can_compact_in_place(start, end, spare),
            _ => false,
        }
    }

    /// Whether growing by `added` rows (rewriting the last one when `replaces`) needs
    /// no preparation: value-only storage that already holds its spare rows and the
    /// rows it rewrites, the state every appended bar after the
    /// first leaves behind. Masked and text storage always prepare, because their
    /// masks and payloads depend on the incoming cells.
    #[inline]
    pub(crate) fn growth_is_prepared(&self, added: usize, replaces: bool) -> bool {
        if !self.validity.is_unmasked_storage() {
            return false;
        }
        match &self.data {
            ColumnValues::F64(b) => b.is_reserved_from(written_from(b.len(), replaces), added),
            ColumnValues::F32(b) => b.is_reserved_from(written_from(b.len(), replaces), added),
            ColumnValues::Datetime(b) => b.is_reserved_from(written_from(b.len(), replaces), added),
            _ => false,
        }
    }

    fn frame_growth_needs_staging(
        &self, added: usize, str_bytes: usize, has_missing: bool, replacement: Option<bool>,
    ) -> Result<bool> {
        let replaces = replacement.is_some();
        let ready = dispatch_fixed_buffer!(
            &self.data,
            buffer => buffer.is_reserved_from(written_from(buffer.len(), replaces), added),
            Str(buffer) => buffer.is_growth_prepared(
                added, str_net_growth(buffer, str_bytes, replaces), replaces,
            )
        );
        Ok(!ready || self.validity.growth_needs_staging(self.len(), added, has_missing, replacement)?)
    }

    /// Payload-only row growth bytes (omits AR6 header bookkeeping under M20).
    pub(crate) fn row_growth_payload_bytes(
        &self,
        added: usize,
        source: Option<&Self>,
        replaces: bool,
    ) -> Result<(bool, u128)> {
        let bytes = source_str_bytes(source, None);
        let missing = missing(source, None);
        let replacement = replacement_valid(source, None, replaces);
        if !self.frame_growth_needs_staging(added, bytes, missing, replacement)? {
            return Ok((false, 0));
        }
        let len = self.len();
        let data_bytes = dispatch_fixed_buffer!(
            &self.data,
            buffer => buffer.growth_payload_bytes_after_clone(written_from(len, replaces), added)?,
            Str(buffer) => {
                let net = str_net_growth(buffer, bytes, replaces);
                let (offsets, data) = buffer.buffers();
                let last = written_from(len, replaces);
                let off_bytes =
                    offsets.growth_payload_bytes_after_clone(last.saturating_add(1), added)?;
                let data_start = offsets.get(last).map_or(data.len(), |&offset| offset as usize);
                let data_bytes = if buffer.releases_empty_payload(added, net, replaces) {
                    0
                } else {
                    data.growth_payload_bytes_after_clone(data_start, net)?
                };
                off_bytes.saturating_add(data_bytes)
            }
        );
        let validity_bytes = if self.validity.is_unmasked_storage() && !missing {
            0
        } else {
            let total = len
                .checked_add(added)
                .ok_or_else(|| crate::budget::capacity_overflow("validity words"))?;
            let target = crate::budget::growth_capacity(
                crate::validity::words_for(len),
                crate::validity::words_for(total),
            );
            (target as u128).saturating_mul(8)
        };
        Ok((true, data_bytes.saturating_add(validity_bytes)))
    }

    pub(crate) fn prepare_growth_funded(
        &mut self,
        added: usize,
        source: Option<&Column>,
        cell: Option<usize>,
        replaces: bool,
        budget: &crate::budget::MemoryBudget,
    ) -> Result<()> {
        let str_bytes = source_str_bytes(source, cell);
        let has_missing = missing(source, cell);
        let replacement = replacement_valid(source, cell, replaces);
        if !self.frame_growth_needs_staging(added, str_bytes, has_missing, replacement)? {
            self.validity.mark_growth_prepared();
            return Ok(());
        }
        let mut res = budget.try_reserve(0, "column growth")?;
        let mut staged = self.clone();
        staged.prepare_growth_on_res(added, str_bytes, has_missing, replacement, &mut res)?;
        *self = staged;
        Ok(())
    }

    pub(crate) fn stage_row_growth_funded(
        &self,
        added: usize,
        source: Option<&Self>,
        replaces: bool,
        res: &mut crate::budget::MemoryReservation,
    ) -> Result<Option<Self>> {
        let bytes = source_str_bytes(source, None);
        let has_missing = missing(source, None);
        let replacement = replacement_valid(source, None, replaces);
        if !self.frame_growth_needs_staging(added, bytes, has_missing, replacement)? {
            return Ok(None);
        }
        let mut column = self.clone();
        column.prepare_growth_on_res(added, bytes, has_missing, replacement, res)?;
        Ok(Some(column))
    }

    fn prepare_growth_on_res(
        &mut self,
        added: usize,
        bytes: usize,
        has_missing: bool,
        replacement: Option<bool>,
        res: &mut crate::budget::MemoryReservation,
    ) -> Result<()> {
        let replaces = replacement.is_some();
        let len = self.len();
        dispatch_fixed_buffer!(
            &mut self.data,
            buffer => buffer.try_reserve_from_funded(written_from(len, replaces), added, res)?,
            Str(buffer) => {
                let net = str_net_growth(buffer, bytes, replaces);
                buffer.prepare_growth(added, net, replaces, res)?;
            }
        );
        self.validity
            .prepare_growth(len, added, has_missing, replacement, res)
    }

    pub(crate) fn mark_growth_prepared(&mut self) {
        self.validity.mark_growth_prepared();
    }

    pub(crate) fn finish_growth(&mut self) {
        self.validity.finish_growth();
    }
}

pub(crate) const fn fixed_elem_bytes(dtype: DType) -> usize {
    dtype.fixed_byte_width()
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
        let budget = crate::MemoryBudget::tracked();
        let mut res = budget.try_reserve(0, "validity growth").unwrap();
        assert!(matches!(
            validity.prepare_growth(usize::MAX, 1, true, None, &mut res),
            Err(VolasError::Overflow(_))
        ));
        drop(res);
        assert_eq!(validity, Validity::dense());
    }
}
