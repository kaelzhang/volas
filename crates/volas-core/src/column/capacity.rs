//! Storage growth belongs to Column. Frame commits only after every column has
//! admitted value, offset, payload and validity capacity, including missing pads.
use std::sync::Arc;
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
    Column::na_buffer_kind(dtype, len).bytes()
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

/// Sum distinct resident bytes across columns, counting each shared backing
/// [`ColumnIdentity`] at most once (zero heap allocation for ≤ 32 distinct columns).
#[doc(hidden)]
pub fn distinct_column_bytes<'a>(
    cols: impl IntoIterator<Item = &'a Column>,
    mut bytes_of: impl FnMut(&Column) -> u128,
) -> u128 {
    crate::dataframe::metrics::distinct_bytes(
        cols.into_iter().map(|col| (col.storage_identity(), bytes_of(col))),
        &crate::MemoryBudget::host_default(),
    ).expect("column storage census")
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
        // Reinterpreting datetime ticks as integers retains both buffers.
        if matches!((self.dtype(), output.dtype()), (DType::Datetime, DType::I64))
            && in_id.1 == out_id.1 && in_id.3 == out_id.3 && in_id.4 == out_id.4
        {
            return 0;
        }
        let total = output.storage_bytes();
        if output.validity().has_inline_missing_prefix() {
            return total;
        }
        let shares_mask = |id: ColumnIdentity| id.3.is_some() && id.3 == out_id.3;
        if shares_mask(in_id) || operand.is_some_and(|o| shares_mask(o.storage_identity())) {
            total.saturating_sub(crate::ValiditySpec::Bitmap { rows: output.len() }.bytes())
        } else {
            total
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

    /// Exact [`crate::BufferKind`] for materializing `[start, end)` with optional live
    /// float `spare` capacity.
    #[inline]
    #[doc(hidden)]
    pub fn slice_buffer_kind(&self, start: usize, end: usize, spare: usize) -> crate::BufferKind {
        let count = end - start;
        let validity = if self.validity.has_nulls() && !self.validity.has_inline_missing_prefix() {
            crate::ValiditySpec::Bitmap { rows: count }
        } else {
            crate::ValiditySpec::None
        };
        match &self.data {
            ColumnValues::Str(b) => crate::BufferKind::StrColumn {
                rows: count,
                spare_rows: 0,
                payload_bytes: b.slice_payload_bytes(start, end),
                spare_bytes: 0,
                validity,
            },
            _ => {
                let dtype = self.dtype();
                crate::BufferKind::FixedColumn {
                    dtype,
                    rows: count,
                    spare: if dtype.is_float() { spare } else { 0 },
                    validity,
                }
            }
        }
    }

    /// Exact byte footprint of materializing `[start, end)`.
    #[doc(hidden)]
    #[inline]
    pub fn slice_bytes(&self, start: usize, end: usize) -> u128 {
        self.slice_buffer_kind(start, end, 0).bytes()
    }

    /// Exact byte footprint of materializing `[start, end)` with `spare` live float capacity.
    #[doc(hidden)]
    #[inline]
    pub fn slice_with_spare_bytes(&self, start: usize, end: usize, spare: usize) -> u128 {
        self.slice_buffer_kind(start, end, spare).bytes()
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

    /// Exact [`crate::BufferKind`] for materializing [`Column::shift`].
    #[inline]
    pub(crate) fn shift_buffer_kind(&self, n: isize) -> crate::BufferKind {
        let len = self.len();
        let validity = if n != 0 || self.validity.has_nulls() {
            crate::ValiditySpec::Bitmap { rows: len }
        } else {
            crate::ValiditySpec::None
        };
        match &self.data {
            ColumnValues::Str(b) => {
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
                    validity,
                }
            }
            _ => crate::BufferKind::FixedColumn {
                dtype: self.dtype(),
                rows: len,
                spare: 0,
                validity,
            },
        }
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
        let len = self.len();
        Ok(match &self.data {
            ColumnValues::Str(b) => {
                let v = &self.validity;
                let mut data = 0u128;
                for i in rows {
                    crate::bounds::check_pos(i, len, "column gather position")?;
                    if v.is_valid_in_bounds(i) {
                        data += b.get(i).len() as u128;
                    }
                }
                super::gather::str_gather_buffer_kind(count, data, spare, bytes, v.has_nulls())?
            }
            _ => {
                crate::bounds::check_positions(rows, len, "column gather position")?;
                let total = count
                    .checked_add(spare)
                    .ok_or_else(|| crate::materialization::capacity_overflow("column values"))?;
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

    /// Exact [`crate::BufferKind`] for materializing [`Column::fill_dir`].
    pub(crate) fn fill_dir_buffer_kind(&self, forward: bool) -> crate::BufferKind {
        if !self.has_missing() {
            return crate::BufferKind::Overhead { bytes: 0 };
        }
        let len = self.len();
        match &self.data {
            ColumnValues::Str(b) => {
                let v = &self.validity;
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
            _ => crate::BufferKind::FixedColumn {
                dtype: self.dtype(),
                rows: len,
                spare: 0,
                validity: crate::ValiditySpec::Bitmap { rows: len },
            },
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

    pub(crate) fn visit_resident_allocations(&self, mut visit: impl FnMut(ResidentAllocation, u128)) {
        dispatch_fixed_buffer!(
            &self.data,
            buffer => {
                let (id, bytes) = resident_buffer(buffer);
                visit(id, bytes);
            },
            Str(buffer) => visit_string_allocations(buffer, &mut visit)
        );
        if let Some((tail, words, tail_bytes, _)) = self.validity.resident_words() {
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
        let has_missing = missing(source, cell);
        let replacement = replacement_valid(source, cell, replaces);
        let bytes = self.planned_growth_bytes(added, str_bytes, has_missing, replacement, false)?;
        let (plan, slot) = crate::MaterializationPlan::single(
            "column growth",
            self.len().saturating_add(added),
            crate::BufferKind::Overhead { bytes },
        );
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        self.prepare_growth_with_admitted(added, str_bytes, has_missing, replacement, &mut admitted, slot)?;
        admitted.finish();
        scope.commit();
        Ok(())
    }

    pub(crate) fn stage_row_growth(
        &self,
        added: usize,
        source: Option<&Self>,
        replaces: bool,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Option<Self>> {
        let bytes = source_str_bytes(source, None);
        let missing = missing(source, None);
        let replacement = replacement_valid(source, None, replaces);
        if !self.frame_growth_needs_staging(added, bytes, missing, replacement)? {
            return Ok(None);
        }
        let mut column = self.clone();
        column.prepare_growth_with_admitted(added, bytes, missing, replacement, admitted, slot)?;
        Ok(Some(column))
    }

    pub(crate) fn mark_growth_prepared(&mut self) {
        self.validity.mark_growth_prepared();
    }

    pub(crate) fn stage_frame_growth_with(
        &mut self,
        added: usize,
        str_bytes: usize,
        has_missing: bool,
        replacement: Option<bool>,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Option<Self>> {
        if !self.frame_growth_needs_staging(added, str_bytes, has_missing, replacement)? {
            self.prepare_growth_with_admitted(added, str_bytes, has_missing, replacement, admitted, slot)?;
            Ok(None)
        } else {
            let mut staged = self.clone();
            staged.prepare_growth_with_admitted(added, str_bytes, has_missing, replacement, admitted, slot)?;
            Ok(Some(staged))
        }
    }

    pub(crate) fn prepare_growth_with_admitted(
        &mut self,
        added: usize,
        str_bytes: usize,
        has_missing: bool,
        replacement: Option<bool>,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<()> {
        let replaces = replacement.is_some();
        let len = self.len();
        dispatch_fixed_buffer!(
            &mut self.data,
            b => b.try_reserve_from_admitted(written_from(len, replaces), added, admitted, slot)?,
            Str(b) => {
                let net = str_net_growth(b, str_bytes, replaces);
                b.prepare_growth_admitted(added, net, replaces, admitted, slot)?;
            }
        );
        self.validity.prepare_growth_admitted(len, added, has_missing, replacement, admitted, slot)
    }

    /// Bytes [`prepare_scatter`](Self::prepare_scatter) will require to make rows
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

    /// Fallibly make rows `[from, len)` exclusively writable without publishing
    /// an all-valid bitmap on `self`, returning any staged bitmap for commit.
    pub(crate) fn stage_scatter(&mut self, from: usize, has_missing: bool) -> Result<Option<Arc<crate::Bitmap>>> {
        let bytes = self.scatter_growth_bytes(from, has_missing)?;
        crate::materialization::with_single_admitted(
            "column write bytes",
            self.len(),
            crate::BufferKind::Overhead { bytes },
            |admitted, slot| self.stage_scatter_admitted(from, has_missing, admitted, slot),
        )
    }

    pub(crate) fn stage_scatter_admitted(
        &mut self,
        from: usize,
        has_missing: bool,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Option<Arc<crate::Bitmap>>> {
        let len = self.len();
        dispatch_fixed_buffer!(
            &mut self.data,
            b => b.try_reserve_from_admitted(from, 0, admitted, slot)?,
            Str(_s) => return Err(VolasError::DType("cannot scatter in place into a string column".into()))
        );
        self.validity.stage_scatter_admitted(len, from, has_missing, admitted, slot)
    }

    pub(crate) fn install_scalar_validity(&mut self, validity: crate::Validity) {
        self.validity = validity;
    }

    pub(crate) fn install_staged_validity(&mut self, staged: Option<Arc<crate::Bitmap>>) {
        if !matches!(self.data, ColumnValues::Str(_)) {
            debug_assert!(staged.as_ref().is_none_or(|b| b.len() >= self.len()));
            self.validity.install_staged(staged);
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
        self.validity.finish_growth();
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
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope).unwrap();
        assert!(matches!(
            validity.prepare_growth_admitted(usize::MAX, 1, true, None, &mut admitted, slot),
            Err(VolasError::Overflow(_))
        ));
        drop(admitted);
        drop(scope);
        assert_eq!(validity, Validity::dense());
    }
}
