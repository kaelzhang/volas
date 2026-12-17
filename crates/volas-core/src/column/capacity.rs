//! Storage growth belongs to Column. Frame commits only after every column has
//! admitted value, offset, payload and validity capacity, including missing pads.
use super::*;
pub(crate) use super::storage::{buffer_growth_layout, resident_buffer, string_growth_layout, visit_string_allocations, AllocationGrowth, ResidentAllocation};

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

/// Tiny 4-slot FIFO stack cache keyed by `K` so repeated `Arc`-shared columns
/// are priced once in O(unique columns).
pub(super) struct IdentityCache<K: Copy + PartialEq, V: Copy> {
    slots: [Option<(K, V)>; 4],
    next: usize,
}

impl<K: Copy + PartialEq, V: Copy> IdentityCache<K, V> {
    #[inline]
    pub(super) const fn new() -> Self {
        Self { slots: [None; 4], next: 0 }
    }

    #[inline]
    pub(super) fn get_or_insert(&mut self, key: K, compute: impl FnOnce() -> V) -> V {
        if let Some((_, cached)) = self.slots.iter().flatten().find(|&&(k, _)| k == key) {
            return *cached;
        }
        let value = compute();
        self.slots[self.next] = Some((key, value));
        self.next = (self.next + 1) & 3;
        value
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

    /// Admit only the newly allocated backing buffers of `self` that are not
    /// shared with `input` or `operand`.
    pub(crate) fn admit_new_storage_in(
        &self,
        input: &Column,
        operand: Option<&Column>,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<()> {
        let out_id = self.storage_identity();
        let in_id = input.storage_identity();
        let op_id = operand.map(Column::storage_identity);
        let shares_data = |id: ColumnIdentity| {
            id.1 == out_id.1 && id.2 == out_id.2 && id.4 == out_id.4
        };
        if !shares_data(in_id) && !op_id.is_some_and(shares_data) {
            dispatch_fixed_buffer!(&self.data, values => values.admit_storage_in(scope), Str(values) => values.admit_storage_in(scope))?;
        }
        let shares_mask = |id: ColumnIdentity| id.3.is_some() && id.3 == out_id.3;
        if !shares_mask(in_id) && !op_id.is_some_and(shares_mask) {
            self.validity.admit_storage_in(scope)?;
        }
        Ok(())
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

    /// Exact new bytes allocated by compacting `[start, end)` with `spare` live float capacity.
    #[inline]
    pub(crate) fn compact_range_bytes(&self, start: usize, end: usize, spare: usize) -> u128 {
        if self.can_compact_in_place(start, end, spare) {
            0
        } else {
            self.slice_with_spare_bytes(start, end, spare)
        }
    }

    /// Whether growing by `added` rows (rewriting the last one when `replaces`) needs
    /// no preparation: value-only storage that already holds its spare rows and the
    /// rows it rewrites, the state every appended bar after the
    /// first leaves behind. Masked and text storage always prepare, because their
    /// masks and payloads depend on the incoming cells.
    #[inline]
    #[doc(hidden)]
    pub fn growth_is_prepared(&self, added: usize, replaces: bool) -> bool {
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

    fn planned_growth_bytes(
        &self,
        added: usize,
        str_bytes: usize,
        has_missing: bool,
        replacement: Option<bool>,
        cloned: bool,
    ) -> Result<u128> {
        let replaces = replacement.is_some();
        let len = self.len();
        let data_bytes = dispatch_fixed_buffer!(
            &self.data,
            b => buffer_growth_layout(b, written_from(len, replaces), added, cloned)?.replacement.unwrap_or(0),
            Str(b) => string_growth_layout(b, added, str_net_growth(b, str_bytes, replaces), replaces, cloned)?
                .into_iter().map(|part| part.replacement.unwrap_or(0)).sum()
        );
        let validity = cloned.then(|| self.validity.clone());
        let validity = validity.as_ref().unwrap_or(&self.validity);
        Ok(data_bytes + validity.growth_bytes_for_edit(len, added, has_missing, replacement)?)
    }

    pub(crate) fn staged_growth_bytes(
        &self,
        added: usize,
        source: Option<&Self>,
        cell: Option<usize>,
        replaces: bool,
    ) -> Result<u128> {
        self.staged_growth_bytes_with(
            added, source_str_bytes(source, cell), missing(source, cell), replacement_valid(source, cell, replaces),
        )
    }

    pub(crate) fn staged_growth_bytes_with(
        &self,
        added: usize,
        str_bytes: usize,
        has_missing: bool,
        replacement: Option<bool>,
    ) -> Result<u128> {
        if !self.frame_growth_needs_staging(added, str_bytes, has_missing, replacement)? {
            return Ok(0);
        }
        self.planned_growth_bytes(added, str_bytes, has_missing, replacement, true)
    }

    pub(crate) fn visit_resident_allocations(&self, visit: impl FnMut(ResidentAllocation, u128)) {
        self.visit_allocations_with_validity(&self.validity, visit);
    }

    pub(crate) fn visit_allocations_with_validity(
        &self, validity: &Validity, mut visit: impl FnMut(ResidentAllocation, u128),
    ) {
        dispatch_fixed_buffer!(
            &self.data,
            buffer => {
                let (id, bytes) = resident_buffer(buffer);
                visit(id, bytes);
            },
            Str(buffer) => visit_string_allocations(buffer, &mut visit)
        );
        if let Some((tail, words, tail_bytes, _)) = validity.resident_words() {
            let (id, bytes) = resident_buffer(words);
            visit(id, bytes);
            visit(ResidentAllocation::ValidityTail(tail), tail_bytes);
        }
    }

    pub(crate) fn visit_frame_growth(
        &self,
        added: usize,
        source: Option<&Self>,
        replaces: bool,
        mut visit: impl FnMut(AllocationGrowth),
    ) -> Result<()> {
        let str_bytes = source_str_bytes(source, None);
        let has_missing = missing(source, None);
        let replacement = replacement_valid(source, None, replaces);
        let cloned = self.frame_growth_needs_staging(added, str_bytes, has_missing, replacement)?;
        let releases_validity = replaces && !has_missing && self.null_count() == 1
            && !self.is_valid_in_bounds(self.len() - 1) && !self.validity.keeps_capacity();
        let len = self.len();
        dispatch_fixed_buffer!(
            &self.data,
            buffer => visit(buffer_growth_layout(buffer, written_from(len, replaces), added, cloned)?),
            Str(buffer) => {
                for part in string_growth_layout(
                    buffer, added, str_net_growth(buffer, str_bytes, replaces), replaces, cloned,
                )? {
                    visit(part);
                }
            }
        );
        let validity = cloned.then(|| self.validity.clone());
        let validity = validity.as_ref().unwrap_or(&self.validity);
        let grown = validity.growth_bytes_for_edit(len, added, has_missing, replacement)?;
        let word_bytes = size_of::<u64>() as u128;
        if let Some((tail, words, tail_bytes, shared)) = validity.resident_words() {
            let (id, bytes) = resident_buffer(words);
            let mut words = AllocationGrowth::new(id, bytes, (grown != 0).then_some(grown));
            let next_tail = if added > 0 { word_bytes } else { tail_bytes };
            let mut tail = AllocationGrowth::new(
                ResidentAllocation::ValidityTail(tail), tail_bytes,
                (shared || next_tail != tail_bytes).then_some(next_tail),
            );
            if releases_validity {
                words.replacement = Some(0);
                tail.replacement = Some(0);
            }
            visit(words);
            visit(tail);
        } else {
            // A clone may discard a reserved all-valid mask.
            if let Some((tail, words, tail_bytes, _)) = self.validity.resident_words() {
                let (id, bytes) = resident_buffer(words);
                visit(AllocationGrowth::new(id, bytes, Some(0)));
                visit(AllocationGrowth::new(ResidentAllocation::ValidityTail(tail), tail_bytes, Some(0)));
            }
            if grown != 0 {
                let shells = if validity.has_inline_missing_prefix() {
                    crate::BUFFER_OWNER_BYTES + crate::VALIDITY_OWNER_BYTES
                } else {
                    0
                };
                let tail = if len != 0 || added != 0 { word_bytes } else { 0 };
                let id = ResidentAllocation::ValidityTail(std::ptr::from_ref(self) as usize);
                let mut part = AllocationGrowth::new(id, 0, Some(grown - shells + tail));
                part.publication_bytes += shells;
                if releases_validity {
                    part.replacement = Some(0);
                }
                visit(part);
            }
        }
        Ok(())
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

    /// Prepare COW and allocation before index/replacement/cache publication.
    /// Values and input facts stay unchanged, including on a reservation error.
    pub(crate) fn prepare_growth(&mut self, added: usize, source: Option<&Column>, cell: Option<usize>, replaces: bool) -> Result<()> {
        self.prepare_growth_in_budget(added, source, cell, replaces, &mut crate::MemoryBudget::host_default())
    }

    pub(crate) fn prepare_growth_in_budget(
        &mut self,
        added: usize,
        source: Option<&Column>,
        cell: Option<usize>,
        replaces: bool,
        budget: &mut crate::MemoryBudget,
    ) -> Result<()> {
        let str_bytes = source_str_bytes(source, cell);
        let missing = missing(source, cell);
        let replacement = replacement_valid(source, cell, replaces);
        if !self.frame_growth_needs_staging(added, str_bytes, missing, replacement)? {
            self.validity.mark_growth_prepared();
            return Ok(());
        }
        let mut scope = budget.scope();
        let mut staged = self.clone();
        staged.prepare_growth_funded(added, str_bytes, missing, replacement, &mut scope)?;
        *self = staged;
        scope.commit();
        Ok(())
    }

    pub(crate) fn stage_row_growth(
        &self, added: usize, source: Option<&Self>, replaces: bool, scope: &mut crate::BudgetScope<'_>,
    ) -> Result<Option<Self>> {
        let bytes = source_str_bytes(source, None);
        let missing = missing(source, None);
        let replacement = replacement_valid(source, None, replaces);
        if !self.frame_growth_needs_staging(added, bytes, missing, replacement)? {
            return Ok(None);
        }
        let mut column = self.clone();
        column.prepare_growth_funded(added, bytes, missing, replacement, scope)?;
        Ok(Some(column))
    }

    pub(crate) fn stage_fold_growth(
        &mut self,
        added: usize,
        str_bytes: usize,
        has_missing: bool,
        replacement: Option<bool>,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<Option<Self>> {
        if !self.frame_growth_needs_staging(added, str_bytes, has_missing, replacement)? {
            self.prepare_growth_funded(added, str_bytes, has_missing, replacement, scope)?;
            Ok(None)
        } else {
            let mut staged = self.clone();
            staged.prepare_growth_funded(added, str_bytes, has_missing, replacement, scope)?;
            Ok(Some(staged))
        }
    }

    fn prepare_growth_funded(
        &mut self, added: usize, bytes: usize, missing: bool, replacement: Option<bool>,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<()> {
        let replaces = replacement.is_some();
        let len = self.len();
        dispatch_fixed_buffer!(
            &mut self.data,
            buffer => buffer.try_reserve_from_funded(written_from(len, replaces), added, scope)?,
            Str(buffer) => {
                let net = str_net_growth(buffer, bytes, replaces);
                buffer.prepare_growth_funded(added, net, replaces, scope)?;
            }
        );
        self.validity.prepare_growth_funded(len, added, missing, replacement, scope)
    }

    pub(crate) fn mark_growth_prepared(&mut self) {
        self.validity.mark_growth_prepared();
    }

    /// Bytes required to make rows
    /// from `from` on (and their validity mask) exclusively writable.
    #[doc(hidden)]
    pub fn scatter_growth_bytes(&self, from: usize, has_missing: bool) -> Result<u128> {
        let len = self.len();
        crate::bounds::check_start(from, len, "scatter start")?;
        let data_bytes = self.scatter_value_growth_bytes(from)?;
        Ok(data_bytes.saturating_add(self.validity.scatter_growth_bytes(len, from, has_missing)?))
    }

    pub(crate) fn scatter_value_growth_bytes(&self, from: usize) -> Result<u128> {
        dispatch_fixed_buffer!(
            &self.data,
            b => b.growth_bytes(from, 0),
            Str(_s) => Err(VolasError::DType("cannot scatter in place into a string column".into()))
        )
    }

    pub(crate) fn install_scalar_validity(&mut self, validity: crate::Validity) {
        self.validity = validity;
    }

    pub(crate) fn finish_growth(&mut self) {
        self.validity.finish_growth();
    }
}

pub(crate) const fn fixed_elem_bytes(dtype: DType) -> usize {
    match dtype {
        DType::F64 | DType::I64 | DType::Datetime => 8,
        DType::F32 | DType::I32 => 4,
        DType::Bool => 1,
        DType::Utf8 => 0,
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
        let mut scope = budget.scope();
        assert!(matches!(
            validity.prepare_growth_funded(usize::MAX, 1, true, None, &mut scope),
            Err(VolasError::Overflow(_))
        ));
        drop(scope);
        assert_eq!(validity, Validity::dense());
    }
}
