//! Row selection for validity masks.

use crate::error::Result;

use super::{Bitmap, Validity, ValidityStorage};

impl Validity {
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
                    if remaining == 0 {
                        break;
                    }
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

    pub(crate) fn take_indices(
        &self,
        rows: impl ExactSizeIterator<Item = usize>,
    ) -> Result<Validity> {
        match self.bitmap() {
            None => Ok(Validity::dense()),
            Some(bm) => Validity::from_valid_iter(rows.len(), rows.map(|i| bm.get(i))),
        }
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
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Whether the specified cell is present. Panics outside the mask's extent.
    pub fn get(self, i: usize) -> bool {
        self.0.is_valid(i)
    }

    /// Number of missing cells covered by the mask.
    pub fn null_count(self) -> usize {
        self.0.null_count()
    }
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
        debug_assert!(
            w <= self.full.len(),
            "validity word {w} is out of bounds for a mask of {} bits",
            self.len
        );
        self.full.get(w).copied().unwrap_or(self.last)
    }

    /// Whether element `i` is present (valid).
    ///
    /// # Panics
    ///
    /// Panics if `i >= self.len()`.
    pub fn get(&self, i: usize) -> bool {
        assert!(
            i < self.len,
            "validity index {i} out of bounds for length {}",
            self.len
        );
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
