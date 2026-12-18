//! [`StrBuffer`]: the Arrow-native columnar string layout — one contiguous UTF-8
//! [`Buffer<u8>`] plus an `n+1` [`Buffer<i64>`] of offsets (Arrow `LargeUtf8`).
//!
//! This replaces an `Arc<Vec<String>>` (one heap allocation per cell, pointer-
//! chasing scans): a `StrBuffer` is a single allocation, cache-friendly to build
//! and scan, and byte-compatible with Arrow for zero-copy interop. Cell access is
//! a slice of the data buffer (`get` / `iter`). Missing cells are tracked by the
//! column's separate `Validity`; an NA cell carries an empty (or placeholder) span
//! here, exactly like the old `String::new()` placeholder.

use std::fmt;

use crate::buffer::{try_alloc_host_vec, Appender, Buffer};
use crate::error::{Result, VolasError};
use crate::validity::Validity;

/// A contiguous UTF-8 string column buffer (Arrow `LargeUtf8`: i64 offsets).
#[derive(Clone)]
pub struct StrBuffer {
    /// `len + 1` monotonic byte offsets into `data`, always **zero-based**:
    /// `offsets[0] == 0` and `offsets[len] == data.len()`, and every span
    /// `offsets[i]..offsets[i + 1]` is valid UTF-8. A volas-built buffer holds this
    /// by construction; foreign buffers enter only through
    /// [`try_from_buffers`](StrBuffer::try_from_buffers), which checks it (an Arrow
    /// import of a *sliced* array is re-based to 0 by the caller first). The
    /// unchecked accessors (`get` / `get_unchecked` / `iter`) and `extend` rely on it.
    offsets: Buffer<i64>,
    /// Concatenated UTF-8 bytes of every cell.
    data: Buffer<u8>,
}

impl StrBuffer {
    pub(crate) fn admit_storage_in(&self, scope: &mut crate::BudgetScope<'_>) -> Result<()> {
        let (offsets, data) = self.buffers();
        offsets.admit_storage_in(scope)?;
        data.admit_storage_in(scope)
    }

    pub(crate) fn build_in_budget<'a>(
        rows: usize, bytes: usize, cells: impl Iterator<Item = Result<&'a str>>,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<Self> {
        let workspace = scope.workspace("string record offsets");
        let count = rows.checked_add(1)
            .ok_or_else(|| crate::materialization::capacity_overflow("string offsets"))?;
        let mut offsets = workspace.vec(count)?;
        offsets.try_push(0, &workspace)?;
        let data_workspace = workspace.with_role("string bytes");
        let mut data = data_workspace.vec(bytes)?;
        for cell in cells {
            data.try_extend_from_slice(cell?.as_bytes(), &data_workspace)?;
            let offset = i64::try_from(data.len())
                .map_err(|_| crate::materialization::capacity_overflow("string offsets"))?;
            offsets.try_push(offset, &workspace)?;
        }
        Ok(Self {
            offsets: Buffer::from_admitted(offsets, &workspace)?,
            data: Buffer::from_admitted(data, &data_workspace)?,
        })
    }

    pub(crate) fn from_admitted_parts(
        offsets: crate::materialization::AdmittedVec<i64>,
        data: crate::materialization::AdmittedVec<u8>,
        workspace: &crate::materialization::AdmittedWorkspace,
    ) -> Result<Self> {
        let header_bytes = (if offsets.capacity() > 0 { Buffer::<i64>::VEC_OWNER_BYTES as u128 } else { 0 })
            + (if data.capacity() > 0 { Buffer::<u8>::VEC_OWNER_BYTES as u128 } else { 0 });
        let mut batch = workspace.with_role("buffer owner").admit_batch(1, header_bytes)?;
        Self::from_admitted_parts_in_batch(offsets, data, &mut batch)
    }

    pub(crate) fn from_admitted_parts_in_batch(
        offsets: crate::materialization::AdmittedVec<i64>,
        data: crate::materialization::AdmittedVec<u8>,
        batch: &mut crate::materialization::AdmittedBatch,
    ) -> Result<Self> {
        Ok(Self {
            offsets: batch.take_buffer(offsets)?,
            data: batch.take_buffer(data)?,
        })
    }

    pub(crate) fn repeat(cell: &str, count: usize) -> Result<Self> {
        let data_bytes = (cell.len() as u128).saturating_mul(count as u128);
        let mut builder = StrBufferBuilder::try_with_total(count, data_bytes)?;
        for _ in 0..count {
            builder.push(cell);
        }
        Ok(builder.finish())
    }

    /// Build from borrowed slices after admitting total offset + UTF-8 bytes
    /// against the host's physical memory and reserving storage fallibly.
    #[doc(hidden)]
    pub fn try_from_slices<'a>(iter: impl ExactSizeIterator<Item = &'a str> + Clone) -> Result<Self> {
        let count = iter.len();
        let data_bytes: u128 = iter.clone().map(|s| s.len() as u128).sum();
        let mut builder = StrBufferBuilder::try_with_total(count, data_bytes)?;
        for s in iter {
            builder.push(s);
        }
        Ok(builder.finish())
    }

    /// `count` empty string cells with zero payload bytes (used for all-NA columns),
    /// funded on `scope`.
    #[cfg(test)]
    pub(crate) fn empty_cells_in(
        count: usize,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<Self> {
        let offsets_len = count
            .checked_add(1)
            .ok_or_else(|| crate::materialization::capacity_overflow("string offsets"))?;
        let workspace = scope.workspace("string offsets");
        let mut offsets = workspace.vec(offsets_len)?;
        for _ in 0..offsets_len {
            offsets.try_push(0i64, &workspace)?;
        }
        Ok(StrBuffer {
            offsets: Buffer::from_admitted(offsets, &workspace)?,
            data: Buffer::empty(),
        })
    }

    /// Build from owned `String`s.
    #[inline]
    pub fn from_vec(v: Vec<String>) -> Self {
        v.into_iter().collect()
    }

    /// Zero-copy from foreign Arrow `LargeUtf8`-layout buffers, **validated**: the
    /// offsets must be zero-based, monotonic and end at `data.len()`, and every
    /// **present** cell (per `validity`, which must cover the same length) must be
    /// valid UTF-8 on its own span — otherwise a `Value` error, never a buffer the
    /// unchecked accessors would misread. A **missing** cell's bytes are unspecified
    /// (the Arrow format allows anything there), so when one is not valid UTF-8 the
    /// buffer is repacked with every missing cell as an empty span; a buffer that is
    /// already sound stays a zero-copy borrow.
    #[doc(hidden)]
    pub fn try_from_buffers(
        offsets: Buffer<i64>,
        data: Buffer<u8>,
        validity: &Validity,
    ) -> Result<Self> {
        let invalid = |what: String| VolasError::Value(format!("invalid string buffer: {what}"));
        let off = offsets.as_slice();
        let bytes = data.as_slice();
        let Some(&first) = off.first() else {
            return Err(invalid("offsets must hold len + 1 entries (got none)".into()));
        };
        let len = off.len() - 1;
        if let Some(bm) = validity.bitmap() {
            if bm.len() != len {
                return Err(invalid(format!(
                    "validity covers {} cells but the offsets describe {len}",
                    bm.len()
                )));
            }
        }
        if first != 0 {
            return Err(invalid(format!("offsets must start at 0 (got {first})")));
        }
        if let Some(i) = off.windows(2).position(|w| w[0] > w[1]) {
            return Err(invalid(format!(
                "offsets must be monotonic (offset {i} = {} > offset {} = {})",
                off[i],
                i + 1,
                off[i + 1]
            )));
        }
        if off[len] as u64 != bytes.len() as u64 {
            return Err(invalid(format!(
                "offsets must end at the data length {} (got {})",
                bytes.len(),
                off[len]
            )));
        }
        // Fast path: the whole buffer is UTF-8 and every offset sits on a char
        // boundary, so every span is UTF-8 (the arrow-rs check).
        if let Ok(text) = std::str::from_utf8(bytes) {
            if off.iter().all(|&o| text.is_char_boundary(o as usize)) {
                return Ok(StrBuffer { offsets, data });
            }
        }
        // Slow path — some span is not UTF-8 (were all of them, their concatenation
        // would have passed above). A present cell's must be; a missing cell's bytes
        // are dropped: repack with every missing cell as an empty span.
        let present_bytes: u128 = (0..len)
            .filter(|&i| validity.is_valid(i))
            .map(|i| (off[i + 1] - off[i]) as u128)
            .sum();
        let mut b = StrBufferBuilder::try_with_total(len, present_bytes)?;
        for i in 0..len {
            if validity.is_valid(i) {
                let cell = std::str::from_utf8(&bytes[off[i] as usize..off[i + 1] as usize])
                    .map_err(|_| invalid(format!("cell {i} is not valid UTF-8")))?;
                b.push(cell);
            } else {
                b.push("");
            }
        }
        Ok(b.finish())
    }

    /// The raw offset / data buffers (for a zero-copy Arrow export).
    #[doc(hidden)]
    #[inline]
    pub fn buffers(&self) -> (&Buffer<i64>, &Buffer<u8>) {
        (&self.offsets, &self.data)
    }

    /// Number of strings stored in this buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Whether this buffer contains zero strings.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Cell `i` as `&str` (a borrow into the data buffer). Bounds-checked.
    #[inline]
    pub fn get(&self, i: usize) -> &str {
        let off = self.offsets.as_slice();
        let (s, e) = (off[i] as usize, off[i + 1] as usize);
        // SAFETY: every span is valid UTF-8 — the structural invariant every
        // constructor establishes (`try_from_buffers` checks foreign buffers).
        unsafe { std::str::from_utf8_unchecked(&self.data.as_slice()[s..e]) }
    }

    /// Cell `i` as `&str`, **without** bounds checks — the zero-overhead accessor for
    /// the internal hot kernels (compare / sort / scan), mirroring arrow-rs
    /// `GenericStringArray::value_unchecked`.
    ///
    /// # Safety
    /// `i < self.len()`. The offsets are a structural invariant — monotonic with
    /// `offsets[len] == data.len()` — so `i < len` makes both offset reads and the
    /// `[s..e]` data span in bounds; only the redundant checks are elided.
    #[doc(hidden)]
    #[inline]
    pub unsafe fn get_unchecked(&self, i: usize) -> &str {
        let off = self.offsets.as_slice();
        let (s, e) = (*off.get_unchecked(i) as usize, *off.get_unchecked(i + 1) as usize);
        std::str::from_utf8_unchecked(self.data.as_slice().get_unchecked(s..e))
    }

    /// Iterate the cells as `&str`. The two backing slices are resolved **once** (a
    /// single `Buffer` match each, hoisted out of the walk), then indexed without
    /// bounds checks — so a sequential scan is one tight loop, matching a `&[String]`
    /// walk with no per-element overhead.
    #[inline]
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &str> + '_ {
        let off = self.offsets.as_slice();
        let data = self.data.as_slice();
        // The resolved offsets already carry the admitted cell count.
        (0..off.len() - 1).map(move |i| {
            // SAFETY: `i < len` ⟹ `i + 1 <= len < off.len()`, and offsets are monotonic
            // with `off[len] == data.len()`, so `off[i]..off[i + 1]` is in bounds of `data`
            // and valid UTF-8 (the invariant every constructor establishes).
            unsafe {
                let s = *off.get_unchecked(i) as usize;
                let e = *off.get_unchecked(i + 1) as usize;
                std::str::from_utf8_unchecked(data.get_unchecked(s..e))
            }
        })
    }

    /// The cells as a borrowed run that reads by position and narrows to a sub-range
    /// without copying (the string labels of an index are searched through it).
    #[inline]
    pub(crate) fn cells(&self) -> StrCells<'_> {
        StrCells { offsets: self.offsets.as_slice(), data: self.data.as_slice() }
    }

    /// Materialize owned `String`s (only where a `Vec<String>` is genuinely needed).
    #[doc(hidden)]
    pub fn to_vec(&self) -> Vec<String> {
        self.iter().map(String::from).collect()
    }

    pub(crate) fn allocated_bytes(&self) -> u128 {
        self.offsets.allocated_bytes() + self.data.allocated_bytes()
    }

    /// Exact offset + UTF-8 byte footprint of this buffer.
    #[doc(hidden)]
    #[inline]
    pub fn storage_bytes(&self) -> u128 {
        (self.offsets.len() as u128)
            .saturating_mul(std::mem::size_of::<i64>() as u128)
            .saturating_add(self.data.len() as u128)
    }

    /// Exact offset + UTF-8 byte footprint of materializing `[start, end)`.
    #[doc(hidden)]
    #[inline]
    pub fn slice_bytes(&self, start: usize, end: usize) -> u128 {
        let off = self.offsets.as_slice();
        let count = end - start;
        ((count as u128).saturating_add(1))
            .saturating_mul(std::mem::size_of::<i64>() as u128)
            .saturating_add((off[end] - off[start]) as u128)
    }

    /// Pointer identity of the backing offset/data buffers for deduplicating
    /// shared columns during frame-wide admission checks.
    #[inline]
    pub(crate) fn identity(&self) -> (usize, usize, usize) {
        (self.offsets.as_ptr() as usize, self.data.as_ptr() as usize, self.len())
    }

    /// Exact UTF-8 payload byte count across `[start, end)`.
    #[inline]
    pub(crate) fn slice_payload_bytes(&self, start: usize, end: usize) -> u128 {
        let off = self.offsets.as_slice();
        (off[end] - off[start]) as u128
    }

    /// A contiguous sub-range `[start, end)` as a fresh `StrBuffer`, admitting
    /// total offset + UTF-8 bytes against host memory before reserving.
    #[doc(hidden)]
    pub fn slice(&self, start: usize, end: usize) -> Result<StrBuffer> {
        let _ = crate::bounds::check_range(start, end, self.len(), "string buffer slice")?;
        let off = self.offsets.as_slice();
        let count = end - start;
        let base = off[start];
        let byte_start = base as usize;
        let byte_end = off[end] as usize;
        let mut offsets = try_alloc_host_vec::<i64>(count + 1, "string offsets")?;
        offsets.push(0);
        for &o in &off[start + 1..=end] {
            offsets.push(o - base);
        }
        let mut data = try_alloc_host_vec::<u8>(byte_end - byte_start, "string bytes")?;
        data.extend_from_slice(&self.data.as_slice()[byte_start..byte_end]);
        Ok(StrBuffer {
            offsets: Buffer::from_vec(offsets),
            data: Buffer::from_vec(data),
        })
    }

    /// A contiguous sub-range `[start, end)` funded on `scope`.
    pub(crate) fn slice_in(
        &self,
        start: usize,
        end: usize,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<StrBuffer> {
        let off = self.offsets.as_slice();
        let count = end - start;
        let base = off[start];
        let byte_start = base as usize;
        let byte_end = off[end] as usize;
        let byte_len = byte_end - byte_start;
        let workspace = scope.workspace("string bytes");
        let peak = ((count + 1) as u128)
            .saturating_mul(8)
            .saturating_add(Buffer::<i64>::VEC_OWNER_BYTES as u128)
            .saturating_add(byte_len as u128)
            .saturating_add(if byte_len > 0 { Buffer::<u8>::VEC_OWNER_BYTES as u128 } else { 0 });
        drop(workspace.reserve(count + 1, peak)?);
        let mut offsets = workspace.with_role("string offsets").vec(count + 1)?;
        offsets.try_push(0, &workspace)?;
        for &o in &off[start + 1..=end] {
            offsets.try_push(o - base, &workspace)?;
        }
        let mut data = workspace.vec(byte_len)?;
        data.try_extend_from_slice(&self.data.as_slice()[byte_start..byte_end], &workspace)?;
        Self::from_admitted_parts(offsets, data, &workspace)
    }

    /// Whether [`prepare_growth`](Self::prepare_growth) has nothing to reserve.
    #[inline]
    pub(crate) fn is_growth_prepared(&self, rows: usize, bytes: usize, replaces: bool) -> bool {
        let cells = self.len();
        let last = if replaces && cells > 0 { cells - 1 } else { cells };
        let start = self.offsets.get(last).map_or(self.data.len(), |&offset| offset as usize);
        !self.releases_empty_payload(rows, bytes, replaces)
            && self.offsets.is_reserved_from(last + 1, rows)
            && self.data.is_reserved_from(start, bytes)
    }

    pub(crate) fn releases_empty_payload(&self, rows: usize, bytes: usize, replaces: bool) -> bool {
        rows != 0 && bytes == 0 && !replaces && self.data.is_empty() && self.data.allocated_bytes() != 0
    }

    #[cfg(test)]
    pub(crate) fn prepare_growth(&mut self, rows: usize, bytes: usize, replaces: bool) -> Result<()> {
        let mut budget = crate::MemoryBudget::host_default();
        let mut scope = budget.scope();
        self.prepare_growth_funded(rows, bytes, replaces, &mut scope)?;
        scope.commit();
        Ok(())
    }

    pub(crate) fn prepare_growth_funded(
        &mut self, rows: usize, bytes: usize, replaces: bool, scope: &mut crate::BudgetScope<'_>,
    ) -> Result<()> {
        let cells = self.len();
        let last = if replaces && cells > 0 { cells - 1 } else { cells };
        self.offsets.try_reserve_from_funded(last + 1, rows, scope)?;
        if self.releases_empty_payload(rows, bytes, replaces) {
            self.data = Buffer::empty();
            return Ok(());
        }
        let start = self.offsets.get(last).map_or(self.data.len(), |&offset| offset as usize);
        self.data.try_reserve_from_funded(start, bytes, scope)
    }

    /// Append the cells of `items` **in place** — the offset and data buffers grow past
    /// every other view rather than being rebuilt, so a live row-by-row append stays
    /// amortised `O(1)` per cell instead of `O(n)` (which made repeated append `O(n²)`).
    /// A borrowed buffer materialises once on the first append.
    ///
    /// # Panics
    ///
    /// When a buffer cannot grow. The cells appended before then stay whole, and the
    /// offsets still end at the data's length (see [`Appending`]).
    #[doc(hidden)]
    pub fn extend<S: AsRef<str>>(&mut self, items: impl IntoIterator<Item = S>) {
        let mut run = Appending { data: self.data.appender(), offsets: self.offsets.appender() };
        for s in items {
            run.data.extend_from_slice(s.as_ref().as_bytes());
            run.offsets.extend_from_slice(&[run.data.len() as i64]);
        }
    }
}

/// A run of [`StrBuffer::extend`]. A cell's bytes are written before its end offset,
/// so an unwind between the two (the offsets could not grow) leaves bytes past the
/// last offset: ending the run drops them, keeping `offsets[len] == data.len()` — the
/// bound the unchecked readers rely on — at no cost per cell.
struct Appending<'a> {
    data: Appender<'a, u8>,
    offsets: Appender<'a, i64>,
}

impl Drop for Appending<'_> {
    fn drop(&mut self) {
        let end = self.offsets.last() as usize;
        if self.data.len() != end {
            self.data.truncate(end);
        }
    }
}

impl StrBuffer {
    /// Overwrite the last cell with `s` in place (its bytes are the tail of the data
    /// buffer, so only they are rewritten; the offsets stay zero-based and end at the
    /// data's length). No-op on an empty buffer.
    ///
    /// # Panics
    ///
    /// When a buffer cannot grow or be copied; the cells are then unchanged. Both
    /// buffers are made writable at the rewritten cell before any byte changes, and the
    /// only write that can still grow — the bytes past the old cell — comes first and
    /// leaves the old cell in place; the rest are writes no view but this one can see.
    /// The data is shortened last, so the end it gives back to other views is never
    /// one this rewrite still has to win.
    #[doc(hidden)]
    pub fn set_last(&mut self, s: &str) {
        if let Err(error) = self.try_set_last(s) {
            panic!("{error}");
        }
    }

    /// Fallible form of [`Self::set_last`]: returns an error instead of panicking if
    /// reserving copy-on-write or payload growth fails.
    #[doc(hidden)]
    pub fn try_set_last(&mut self, s: &str) -> Result<()> {
        let n = self.len();
        if n == 0 {
            return Ok(());
        }
        let start = self.offsets.as_slice()[n - 1] as usize;
        let (kept, grown) = s.as_bytes().split_at(s.len().min(self.data.len() - start));
        self.offsets.try_reserve_from(n, 0)?;
        self.data.try_reserve_from(start, grown.len())?;
        if !grown.is_empty() {
            self.data.extend_from_slice(grown);
        }
        self.data.tail_mut(start)[..kept.len()].copy_from_slice(kept);
        self.data.truncate(start + s.len());
        self.offsets.put(n, (start + s.len()) as i64);
        Ok(())
    }
}

/// A borrowed run of `len` cells of a [`StrBuffer`]: `len + 1` monotonic offsets
/// into the buffer's whole data bytes (a sub-range keeps the absolute offsets, so
/// narrowing never copies), every span valid UTF-8.
#[derive(Clone, Copy)]
pub(crate) struct StrCells<'a> {
    offsets: &'a [i64],
    data: &'a [u8],
}

impl<'a> StrCells<'a> {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Total UTF-8 payload byte length across all cells in this run (O(1)).
    #[inline]
    pub(crate) fn byte_len(&self) -> usize {
        (self.offsets[self.len()] - self.offsets[0]) as usize
    }

    /// Cell `i`. Bounds-checked.
    #[inline]
    pub(crate) fn get(&self, i: usize) -> &'a str {
        let (s, e) = (self.offsets[i] as usize, self.offsets[i + 1] as usize);
        // SAFETY: every span of a `StrBuffer` is valid UTF-8 (its structural
        // invariant), and these are spans of one.
        unsafe { std::str::from_utf8_unchecked(&self.data[s..e]) }
    }

    /// The cells `range`, or `None` when it is not inside this run.
    #[inline]
    pub(crate) fn range(&self, range: std::ops::Range<usize>) -> Option<StrCells<'a>> {
        if range.start > range.end { return None; }
        Some(StrCells { offsets: self.offsets.get(range.start..range.end.checked_add(1)?)?, data: self.data })
    }

    #[inline]
    pub(crate) fn first(&self) -> Option<&'a str> {
        (!self.is_empty()).then(|| self.get(0))
    }

    #[inline]
    pub(crate) fn last(&self) -> Option<&'a str> {
        self.len().checked_sub(1).map(|i| self.get(i))
    }

    pub(crate) fn iter(self) -> impl ExactSizeIterator<Item = &'a str> + Clone {
        (0..self.len()).map(move |i| self.get(i))
    }
}

/// Incremental builder (append / scatter paths). Every constructor seeds the
/// leading `0` offset, so each `push` records exactly one cell.
pub struct StrBufferBuilder {
    offsets: Vec<i64>,
    data: Vec<u8>,
}

impl Default for StrBufferBuilder {
    fn default() -> Self {
        StrBufferBuilder::with_capacity(0)
    }
}

impl StrBufferBuilder {
    pub fn with_capacity(n: usize) -> Self {
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        StrBufferBuilder { offsets, data: Vec::new() }
    }
    /// Admit `n` strings of `data_bytes` total UTF-8 bytes against the host's
    /// physical memory and reserve both backing buffers fallibly.
    pub fn try_with_total(n: usize, data_bytes: u128) -> Result<Self> {
        let offsets_len = n
            .checked_add(1)
            .ok_or_else(|| crate::materialization::capacity_overflow("string offsets"))?;
        let data_len = usize::try_from(data_bytes)
            .map_err(|_| crate::materialization::capacity_overflow("string bytes"))?;
        let offsets_bytes = std::alloc::Layout::array::<i64>(offsets_len)
            .map_err(|_| crate::materialization::capacity_overflow("string offsets"))?
            .size() as u128;
        let total = offsets_bytes
            .checked_add(data_bytes)
            .ok_or_else(|| crate::materialization::capacity_overflow("string bytes"))?;
        let host = crate::host_memory();
        if total > u128::from(host) {
            return Err(VolasError::memory_failure(
                format!(
                    "cannot reserve {n} string bytes: {total} bytes exceed the host's physical memory of {host} bytes"
                ),
                false,
                u128::from(host),
                total,
            ));
        }
        Self::try_with_capacities_admitted(n, data_len)
    }

    pub(crate) fn try_with_capacities_admitted(n: usize, data_len: usize) -> Result<Self> {
        let offsets_len = n
            .checked_add(1)
            .ok_or_else(|| crate::materialization::capacity_overflow("string offsets"))?;
        let mut offsets = Vec::new();
        offsets
            .try_reserve_exact(offsets_len)
            .map_err(|_| crate::materialization::reservation_error(offsets_len, "string offsets"))?;
        offsets.push(0);
        let mut data = Vec::new();
        data.try_reserve_exact(data_len)
            .map_err(|_| crate::materialization::reservation_error(data_len, "string bytes"))?;
        Ok(StrBufferBuilder { offsets, data })
    }
    /// Reserve exactly `n` cells of `bytes` UTF-8 bytes, or fail — never abort — when
    /// the host memory budget or allocator cannot provide them: for sizes no input in
    /// memory bounds, such as dictionary-encoded strings expanded cell by cell.
    pub fn try_with_capacities(n: usize, bytes: usize) -> Result<Self> {
        Self::try_with_total(n, bytes as u128)
    }
    #[inline]
    pub fn push(&mut self, s: &str) {
        self.data.extend_from_slice(s.as_bytes());
        self.offsets.push(self.data.len() as i64);
    }
    /// Append one cell after admitting the doubling reallocation peak for both
    /// offsets and UTF-8 bytes against the host's physical memory.
    #[inline]
    pub fn try_push(&mut self, s: &str) -> Result<()> {
        let live_bytes = self.capacity_bytes();
        let before = live_bytes;
        reserve_streaming_host(&mut self.offsets, 1, live_bytes, "string offsets")?;
        let live_bytes = live_bytes + (self.capacity_bytes() - before);
        reserve_streaming_host(&mut self.data, s.len(), live_bytes, "string bytes")?;
        self.push(s);
        Ok(())
    }

    /// Bytes reserved for the offsets and UTF-8 data, including spare capacity.
    pub fn capacity_bytes(&self) -> u128 {
        self.offsets.capacity() as u128 * std::mem::size_of::<i64>() as u128
            + self.data.capacity() as u128
    }

    /// Grow into a caller's streaming budget. `live_bytes` includes the
    /// builder's current capacities and all other live working buffers.
    pub fn try_push_in_budget(
        &mut self,
        s: &str,
        budget: &crate::MemoryBudget,
        live_bytes: u128,
    ) -> Result<()> {
        let before = self.capacity_bytes();
        reserve_streaming(&mut self.offsets, 1, budget, live_bytes, "string offsets")?;
        let live_bytes = live_bytes + (self.capacity_bytes() - before);
        reserve_streaming(&mut self.data, s.len(), budget, live_bytes, "string bytes")?;
        self.push(s);
        Ok(())
    }

    pub fn finish(self) -> StrBuffer {
        StrBuffer {
            offsets: Buffer::from_vec(self.offsets),
            data: Buffer::from_vec(self.data),
        }
    }
}

fn reserve_streaming_host<T>(
    values: &mut Vec<T>,
    additional: usize,
    live_bytes: u128,
    role: &'static str,
) -> Result<()> {
    let len = values.len();
    let required = len
        .checked_add(additional)
        .ok_or_else(|| crate::materialization::capacity_overflow(role))?;
    if required > values.capacity() {
        let target = crate::materialization::growth_capacity(values.capacity(), required);
        let total = live_bytes
            .saturating_add((target as u128).saturating_mul(std::mem::size_of::<T>() as u128));
        let host = crate::host_memory();
        if total > u128::from(host) {
            return Err(VolasError::memory_failure(
                format!(
                    "cannot reserve {target} {role}: {total} bytes exceed the host's physical memory of {host} bytes"
                ),
                false,
                u128::from(host),
                total,
            ));
        }
        values
            .try_reserve_exact(target - len)
            .map_err(|_| crate::materialization::reservation_error(target - len, role))?;
    }
    Ok(())
}

fn reserve_streaming<T>(
    values: &mut Vec<T>,
    additional: usize,
    budget: &crate::MemoryBudget,
    live_bytes: u128,
    role: &'static str,
) -> Result<()> {
    let len = values.len();
    let required = len
        .checked_add(additional)
        .ok_or_else(|| crate::materialization::capacity_overflow(role))?;
    if required > values.capacity() {
        let target = crate::materialization::growth_capacity(values.capacity(), required);
        let peak = live_bytes
            .saturating_add((target as u128).saturating_mul(std::mem::size_of::<T>() as u128));
        let _guard = budget.workspace(role).reserve(target, peak)?;
        values
            .try_reserve_exact(target - len)
            .map_err(|_| crate::materialization::reservation_error(target - len, role))?;
    }
    Ok(())
}

impl PartialEq for StrBuffer {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().zip(other.iter()).all(|(a, b)| a == b)
    }
}

impl fmt::Debug for StrBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl From<Vec<String>> for StrBuffer {
    #[inline]
    fn from(v: Vec<String>) -> Self {
        StrBuffer::from_vec(v)
    }
}

impl<S: AsRef<str>> FromIterator<S> for StrBuffer {
    /// The single construction path: concatenate the cells' UTF-8 into one `data`
    /// buffer, recording the running byte boundary in `offsets` (`n + 1` entries).
    fn from_iter<I: IntoIterator<Item = S>>(it: I) -> Self {
        let mut offsets = vec![0i64];
        let mut data = Vec::new();
        for s in it {
            data.extend_from_slice(s.as_ref().as_bytes());
            offsets.push(data.len() as i64);
        }
        StrBuffer {
            offsets: Buffer::from_vec(offsets),
            data: Buffer::from_vec(data),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_access_and_emptiness() {
        let sb = StrBuffer::from_vec(vec!["a".into(), "".into(), "cd".into()]);
        assert_eq!(sb.len(), 3);
        assert!(!sb.is_empty());
        assert_eq!(sb.get(2), "cd");
        // SAFETY: 0 < len.
        assert_eq!(unsafe { sb.get_unchecked(1) }, "");
        assert_eq!(sb.iter().collect::<Vec<_>>(), ["a", "", "cd"]);
        assert_eq!(sb.to_vec(), vec!["a".to_string(), "".into(), "cd".into()]);
        assert!(StrBuffer::from_vec(vec![]).is_empty());
    }

    #[test]
    fn buffers_round_trip_zero_copy() {
        // The Arrow bridge path: take the raw offset/data buffers out and rebuild.
        let sb = StrBuffer::from_vec(vec!["xy".into(), "z".into()]);
        let (offsets, data) = sb.buffers();
        let rebuilt =
            StrBuffer::try_from_buffers(offsets.clone(), data.clone(), &Validity::dense()).unwrap();
        assert_eq!(rebuilt, sb);
        assert_eq!(rebuilt.slice(1, 2).unwrap(), StrBuffer::from_vec(vec!["z".into()]));
    }

    #[test]
    fn builder_default_finishes_empty() {
        // A `Default` builder that never pushes must still yield valid `[0]` offsets.
        let empty = StrBufferBuilder::default().finish();
        assert!(empty.is_empty());
        let mut b = StrBufferBuilder::with_capacity(2);
        b.push("p");
        b.push("qr");
        assert_eq!(b.finish(), StrBuffer::from_vec(vec!["p".into(), "qr".into()]));
    }

    fn parts(offsets: Vec<i64>, data: &[u8]) -> (Buffer<i64>, Buffer<u8>) {
        (Buffer::from_vec(offsets), Buffer::from_vec(data.to_vec()))
    }

    #[test]
    fn try_from_buffers_rejects_every_broken_invariant() {
        let dense = Validity::dense();
        let cases: [(Vec<i64>, &[u8], &str); 6] = [
            (vec![], b"", "len + 1"),
            (vec![1, 2], b"ab", "start at 0"),
            (vec![0, 3, 1, 3], b"abc", "monotonic"),
            (vec![0, 2], b"abc", "end at the data length"),
            (vec![0, 2], b"\xff\xfe", "cell 0 is not valid UTF-8"),
            (vec![0, 1, 2], "é".as_bytes(), "cell 0 is not valid UTF-8"), // split char
        ];
        for (off, data, msg) in cases {
            let (o, d) = parts(off, data);
            let err = StrBuffer::try_from_buffers(o, d, &dense).unwrap_err();
            assert!(err.to_string().contains(msg), "{err}");
        }
        // a validity mask of the wrong length is rejected too
        let (o, d) = parts(vec![0, 1], b"a");
        let short = Validity::from_valid_iter(2, [true, false]).unwrap();
        let err = StrBuffer::try_from_buffers(o, d, &short).unwrap_err();
        assert!(err.to_string().contains("validity covers 2 cells"), "{err}");
    }

    #[test]
    fn try_from_buffers_normalizes_non_utf8_missing_cells() {
        // a missing cell's bytes are unspecified: repacked as an empty span
        let validity = Validity::from_valid_iter(3, [false, true, false]).unwrap();
        let (o, d) = parts(vec![0, 2, 3, 3], b"\xff\xfea");
        let sb = StrBuffer::try_from_buffers(o, d, &validity).unwrap();
        assert_eq!(sb.to_vec(), vec![String::new(), "a".into(), String::new()]);
        // a sound buffer with a (UTF-8) missing payload keeps its bytes zero-copy
        let validity = Validity::from_valid_iter(2, [false, true]).unwrap();
        let (o, d) = parts(vec![0, 1, 3], "xé".as_bytes());
        let ptr = d.as_ptr();
        let sb = StrBuffer::try_from_buffers(o, d, &validity).unwrap();
        assert_eq!(sb.buffers().1.as_ptr(), ptr);
        assert_eq!(sb.get(1), "é");
        // a missing-cell span that splits a char is not UTF-8 alone: normalized
        let validity = Validity::from_valid_iter(2, [false, true]).unwrap();
        let (o, d) = parts(vec![0, 1, 2], "é".as_bytes());
        let sb = StrBuffer::try_from_buffers(o, d, &validity);
        assert!(sb.is_err(), "the present cell 1 holds half a char");
    }

    #[test]
    fn empty_cells_past_host_memory_and_usize_max_are_refused() {
        let empty_cells = |count: usize| -> Result<StrBuffer> {
            let mut budget = crate::MemoryBudget::host_default();
            let mut scope = budget.scope();
            let out = StrBuffer::empty_cells_in(count, &mut scope)?;
            scope.commit();
            Ok(out)
        };
        let host = crate::host_memory();
        let host_bytes = u128::from(host);
        let over = usize::try_from(host / 8).unwrap();
        assert!(matches!(
            empty_cells(over),
            Err(VolasError::Memory(failure))
                if !failure.explicit_cap
                    && failure.limit_bytes == host_bytes
                    && failure.requested_bytes > host_bytes
        ));
        assert!(matches!(empty_cells(usize::MAX), Err(VolasError::Overflow(message)) if message.contains("capacity overflow")));
        assert!(empty_cells(0).unwrap().is_empty());
        assert_eq!(empty_cells(2).unwrap().to_vec(), vec![String::new(), String::new()]);
    }

    #[test]
    fn default_builder_keeps_every_pushed_value() {
        let mut b = StrBufferBuilder::default();
        b.push("p");
        b.push("qr");
        assert_eq!(b.finish().to_vec(), vec!["p".to_string(), "qr".into()]);
    }

    #[test]
    fn debug_lists_cells() {
        let sb = StrBuffer::from_vec(vec!["a".into(), "b".into()]);
        assert_eq!(format!("{sb:?}"), r#"["a", "b"]"#);
    }
}
