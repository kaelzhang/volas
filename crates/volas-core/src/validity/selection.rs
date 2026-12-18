//! Row selection for validity masks.

use crate::buffer::Buffer;
use crate::error::{Result, VolasError};
use crate::materialization::AdmittedArc;

use super::{present_bits, words_for, Bitmap, MissingPrefix, Validity, ValidityStorage};

impl MissingPrefix {
    fn slice(self, start: usize, end: usize) -> Validity {
        assert!(start <= end && end <= self.len, "validity slice out of bounds");
        Validity::missing_prefix(end - start, self.missing.saturating_sub(start))
    }
}

impl Validity {
    /// Build a packed validity bitmap from `flags` carved out of `batch`
    /// (returns `Dense` when all flags are true, otherwise always `Packed`).
    pub(crate) fn from_packed_flags_in_batch(
        mut flags: impl ExactSizeIterator<Item = bool>,
        batch: &mut crate::materialization::AdmittedBatch,
    ) -> Result<Self> {
        let len = flags.len();
        if len == 0 {
            return Ok(Self::dense());
        }
        let nwords = words_for(len);
        let mut words = batch.take_vec::<u64>(nwords, "validity words")?;
        let mut present = 0usize;
        for _ in 0..nwords {
            let word = flags.by_ref().take(64).enumerate().fold(0u64, |w, (b, v)| w | (u64::from(v) << b));
            present += word.count_ones() as usize;
            words.push_reserved(word);
        }
        let nulls = len - present;
        if nulls == 0 {
            return Ok(Self::dense());
        }
        let full = batch.take_buffer(words)?;
        let bitmap = batch.take_arc(
            Bitmap { full, last: 0, len, nulls, fact_version: std::sync::OnceLock::new(), prepared: false, keep_capacity: false },
            "validity owner",
        )?;
        Ok(Self(ValidityStorage::Packed(bitmap)))
    }

    /// Publish a newly allocated validity word vector as a funded `Validity`,
    /// reserving the bitmap header from `workspace` via `into_owner`.
    pub fn from_admitted_words(
        mut words: crate::materialization::AdmittedVec<u64>,
        len: usize,
        workspace: &crate::materialization::AdmittedWorkspace,
    ) -> Result<Self> {
        let expected = words_for(len);
        if words.len() != expected {
            return Err(VolasError::Shape(format!(
                "validity word count {} does not cover {len} rows (expected {expected})",
                words.len(),
            )));
        }
        if !len.is_multiple_of(64) {
            if let Some(last) = words.as_mut_slice().last_mut() {
                *last &= (1u64 << (len % 64)) - 1;
            }
        }
        let nulls = len - present_bits(words.as_slice());
        if nulls == 0 {
            return Ok(Self::dense());
        }
        if nulls == len {
            return Ok(Self::missing_prefix(len, nulls));
        }
        let full = Buffer::from_admitted(words, workspace)?;
        let bitmap = Bitmap::into_admitted_arc(full, 0, len, nulls, false, false, workspace)?;
        Ok(Self(ValidityStorage::Packed(bitmap)))
    }

    pub(crate) fn from_flags_workspace(
        flags: impl ExactSizeIterator<Item = bool> + Clone,
        workspace: &crate::materialization::AdmittedWorkspace,
    ) -> Result<Self> {
        Self::from_flags_workspace_with(flags, false, workspace)
    }

    pub(crate) fn from_flags_workspace_with(
        flags: impl ExactSizeIterator<Item = bool> + Clone,
        prepared: bool,
        workspace: &crate::materialization::AdmittedWorkspace,
    ) -> Result<Self> {
        let len = flags.len();
        let nulls = flags.clone().filter(|valid| !valid).count();
        if !prepared {
            if nulls == 0 {
                return Ok(Self::dense());
            }
            if nulls == len {
                return Ok(Self::missing_prefix(len, nulls));
            }
        }
        let bitmap = Bitmap::build_funded_arc(flags, nulls, words_for(len), prepared, workspace)?;
        Ok(Self(ValidityStorage::Packed(bitmap)))
    }
    /// Encode missing cells in an owned export buffer, preserving all valid values.
    ///
    /// Panics if a nullable mask and the output have different lengths.
    #[doc(hidden)]
    pub fn fill_missing<T: Copy>(&self, values: &mut [T], fill: T) {
        match &self.0 {
            ValidityStorage::Dense => {}
            ValidityStorage::Prefix(prefix) => {
                assert_eq!(values.len(), prefix.len);
                values[..prefix.missing].fill(fill);
            }
            ValidityStorage::Packed(bitmap) => {
                assert_eq!(values.len(), bitmap.len());
                let mut remaining = bitmap.null_count();
                for (word, chunk) in values.chunks_mut(64).enumerate() {
                    if remaining == 0 { break; }
                    let mut missing = !bitmap.word(word) & (u64::MAX >> (64 - chunk.len()));
                    if missing == u64::MAX {
                        chunk.fill(fill);
                        remaining -= 64;
                    } else {
                        remaining -= missing.count_ones() as usize;
                        while missing != 0 {
                            chunk[missing.trailing_zeros() as usize] = fill;
                            missing &= missing - 1;
                        }
                    }
                }
            }
        }
    }

    pub(super) fn covered_len(&self) -> Option<usize> {
        match &self.0 {
            ValidityStorage::Dense => None,
            ValidityStorage::Packed(bitmap) => Some(bitmap.len()),
            ValidityStorage::Prefix(prefix) => Some(prefix.len),
        }
    }

    pub(crate) fn allocated_bytes(&self) -> u128 {
        self.packed().map_or(0, |bitmap| {
            bitmap.full.allocated_bytes() + bitmap.tail_bytes()
        })
    }

    /// Gather present-flags at `idx` (fancy indexing / dropna). Dense stays dense.
    #[doc(hidden)]
    pub fn take(&self, idx: &[usize]) -> Result<Validity> {
        if let Some(len) = self.covered_len() {
            crate::bounds::check_positions(idx.iter().copied(), len, "validity take index")?;
        }
        self.take_indices(idx.iter().copied())
    }

    pub(crate) fn take_indices(&self, rows: impl ExactSizeIterator<Item = usize>) -> Result<Validity> {
        match self.bitmap() {
            None => Ok(Validity::dense()),
            Some(bm) => Validity::from_valid_iter(rows.len(), rows.map(|i| bm.get(i))),
        }
    }

    pub(crate) fn take_indices_in(
        &self,
        rows: impl ExactSizeIterator<Item = usize> + Clone,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<Validity> {
        match self.bitmap() {
            None => Ok(Validity::dense()),
            Some(bm) => Validity::from_flags_in(rows.map(|i| bm.get(i)), false, scope),
        }
    }

    /// Present-flags over `[start, end)` (slicing). Dense stays dense.
    #[doc(hidden)]
    pub fn slice(&self, start: usize, end: usize) -> Result<Validity> {
        let len = self.covered_len().unwrap_or(usize::MAX);
        let count = crate::bounds::check_range(start, end, len, "validity slice")?;
        if let ValidityStorage::Prefix(prefix) = self.0 {
            return Ok(prefix.slice(start, end));
        }
        match self.bitmap() {
            None => Ok(Validity::dense()),
            Some(bm) => Validity::from_valid_iter(count, (start..end).map(|i| bm.get(i))),
        }
    }

    pub(crate) fn slice_in(
        &self,
        start: usize,
        end: usize,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<Validity> {
        if let ValidityStorage::Prefix(prefix) = self.0 {
            return Ok(prefix.slice(start, end));
        }
        match self.bitmap() {
            None => Ok(Validity::dense()),
            Some(bm) => Validity::from_flags_in((start..end).map(|i| bm.get(i)), false, scope),
        }
    }

    pub(crate) fn slice_in_batch(
        &self,
        start: usize,
        end: usize,
        batch: &mut crate::materialization::AdmittedBatch,
    ) -> Result<Self> {
        if let ValidityStorage::Prefix(prefix) = self.0 {
            return Ok(prefix.slice(start, end));
        }
        let Some(bm) = self.bitmap() else {
            return Ok(Self::dense());
        };
        let len = end - start;
        if len == 0 {
            return Ok(Self::dense());
        }
        let nulls = (start..end).filter(|&i| !bm.get(i)).count();
        if nulls == 0 {
            return Ok(Self::dense());
        }
        if nulls == len {
            return Ok(Self::missing_prefix(len, nulls));
        }
        Self::from_packed_flags_in_batch((start..end).map(|i| bm.get(i)), batch)
    }

    #[cfg(test)]
    pub(crate) fn live_slice_in(
        &self,
        start: usize,
        end: usize,
        spare: usize,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<Self> {
        let len = end - start;
        let total = len
            .checked_add(spare)
            .ok_or_else(|| crate::materialization::capacity_overflow("validity words"))?;
        let peak = if words_for(total) <= 1 {
            Bitmap::SHARED_BYTES as u128
        } else {
            crate::materialization::validity_bytes(total)
        };
        let mut batch = scope.workspace("validity words").admit_batch(total, peak)?;
        self.live_slice_in_batch(start, end, spare, &mut batch)
    }

    pub(crate) fn live_slice_in_batch(
        &self,
        start: usize,
        end: usize,
        spare: usize,
        batch: &mut crate::materialization::AdmittedBatch,
    ) -> Result<Self> {
        let len = end - start;
        let total = len
            .checked_add(spare)
            .ok_or_else(|| crate::materialization::capacity_overflow("validity words"))?;
        let full_capacity = words_for(total).saturating_sub(1);
        let (full, last, nulls) = if full_capacity == 0 {
            let last = match self.bitmap() {
                None => u64::MAX.checked_shr((64 - len) as u32).unwrap_or(0),
                Some(bm) => (start..end)
                    .enumerate()
                    .fold(0, |word, (bit, row)| word | (u64::from(bm.get(row)) << bit)),
            };
            (Buffer::empty(), last, len - last.count_ones() as usize)
        } else {
            let mut words = batch.take_vec::<u64>(full_capacity + 1, "validity words")?;
            let word_count = words_for(len);
            let mut nulls = 0usize;
            if let Some(bm) = self.bitmap() {
                for w in 0..word_count {
                    let base = start + w * 64;
                    let bits = (end - base).min(64);
                    let mut word = 0u64;
                    for bit in 0..bits {
                        if bm.get(base + bit) {
                            word |= 1u64 << bit;
                        } else {
                            nulls += 1;
                        }
                    }
                    words.push_reserved(word);
                }
            } else {
                for w in 0..word_count {
                    let remaining = len - w * 64;
                    let word = if remaining >= 64 { u64::MAX } else { (1u64 << remaining) - 1 };
                    words.push_reserved(word);
                }
            }
            (batch.take_buffer(words)?, 0, nulls)
        };
        let mut bitmap = batch.take_arc(
            Bitmap {
                full,
                last,
                len,
                nulls,
                fact_version: std::sync::OnceLock::new(),
                prepared: false,
                keep_capacity: true,
            },
            "validity owner",
        )?;
        AdmittedArc::get_mut(&mut bitmap).expect("new bitmap").split_tail();
        Ok(Self(ValidityStorage::Packed(bitmap)))
    }
}

/// Read-only view of a nullable mask, whether packed or stored as a prefix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BitmapView<'a>(pub(super) &'a Validity);

impl BitmapView<'_> {
    /// Number of cells covered by the mask.
    pub fn len(self) -> usize {
        self.0.covered_len().expect("bitmap view has an extent")
    }

    /// Whether the mask covers no cells.
    pub fn is_empty(self) -> bool { self.len() == 0 }

    /// Whether the specified cell is present. Panics outside the mask's extent.
    pub fn get(self, i: usize) -> bool { self.0.is_valid(i) }

    /// Number of missing cells covered by the mask.
    pub fn null_count(self) -> usize { self.0.null_count() }
}

impl Bitmap {
    /// Number of elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the mask covers no elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Word `w` of the mask: a shared buffer word, or this view's
    /// last word — one compare and select on the per-cell read.
    #[inline]
    pub(super) fn word(&self, w: usize) -> u64 {
        debug_assert!(w <= self.full.len(), "validity word {w} is out of bounds for a mask of {} bits", self.len);
        self.full.get(w).copied().unwrap_or(self.last)
    }

    /// Whether element `i` is present (valid).
    ///
    /// # Panics
    ///
    /// Panics if `i >= self.len()`.
    pub fn get(&self, i: usize) -> bool {
        assert!(i < self.len, "validity index {i} out of bounds for length {}", self.len);
        self.get_in_bounds(i)
    }

    #[inline]
    pub(super) fn get_in_bounds(&self, i: usize) -> bool {
        debug_assert!(i < self.len);
        (self.word(i / 64) >> (i % 64)) & 1 == 1
    }

    /// Mark element `i` present (`valid = true`) or missing, keeping the missing
    /// count. `i` in bounds. An inline word is this view's own; a buffer word is
    /// written in place unless a snapshot can read it, which copies first.
    pub(crate) fn set(&mut self, i: usize, valid: bool) {
        if self.get_in_bounds(i) == valid {
            return;
        }
        self.fact_version.take();
        let (w, bit) = (i / 64, 1u64 << (i % 64));
        if w == self.full.len() {
            self.last ^= bit;
        } else {
            self.full.put(w, self.full[w] ^ bit);
        }
        if valid {
            self.nulls -= 1;
        } else {
            self.nulls += 1;
        }
    }

    /// Storage identity of the bitmap (full-word pointer + inline trailing word).
    #[inline]
    pub(crate) fn identity(&self) -> (usize, u64) {
        (self.full.as_ptr() as usize, self.last)
    }

    /// Where the full words live (storage identity in tests).
    #[cfg(test)]
    pub(crate) fn words_ptr(&self) -> *const u64 {
        self.full.as_ptr()
    }

    /// Count of missing values (clear bits among the first `len`) — O(1).
    pub fn null_count(&self) -> usize {
        self.nulls
    }
}
