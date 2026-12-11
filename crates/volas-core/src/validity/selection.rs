//! Row selection for validity masks.

use std::sync::{Arc, OnceLock};

use crate::buffer::Buffer;
use crate::error::Result;

use super::{fill_present, words_for, Bitmap, MissingPrefix, Validity, ValidityStorage};

impl MissingPrefix {
    fn slice(self, start: usize, end: usize) -> Validity {
        assert!(start <= end && end <= self.len, "validity slice out of bounds");
        Validity::missing_prefix(end - start, self.missing.saturating_sub(start))
    }
}

impl Validity {
    /// Gather present-flags at `idx` (fancy indexing / dropna). Dense stays dense.
    pub fn take(&self, idx: &[usize]) -> Result<Validity> {
        if let Some(len) = self.covered_len() {
            if let Some(&bad) = idx.iter().find(|&&i| i >= len) {
                return Err(crate::VolasError::Index(format!(
                    "validity take index {bad} out of bounds for length {len}"
                )));
            }
        }
        self.take_indices(idx.iter().copied())
    }

    pub(crate) fn take_indices(&self, rows: impl ExactSizeIterator<Item = usize>) -> Result<Validity> {
        match self.bitmap() {
            None => Ok(Validity::dense()),
            Some(bm) => Validity::from_valid_iter(rows.len(), rows.map(|i| bm.get(i))),
        }
    }

    pub(crate) fn take_indices_admitted(
        &self,
        rows: impl ExactSizeIterator<Item = usize>,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Validity> {
        match self.bitmap() {
            None => Ok(Validity::dense()),
            Some(bm) => admitted.alloc_validity_from_iter(slot, rows.len(), rows.map(|i| bm.get(i))),
        }
    }

    /// Present-flags over `[start, end)` (slicing). Dense stays dense.
    pub fn slice(&self, start: usize, end: usize) -> Result<Validity> {
        if start > end {
            return Err(crate::VolasError::Index(format!(
                "validity slice start {start} exceeds end {end}"
            )));
        }
        if let Some(len) = self.covered_len() {
            if end > len {
                return Err(crate::VolasError::Index(format!(
                    "validity slice end {end} exceeds length {len}"
                )));
            }
        }
        if let ValidityStorage::Prefix(prefix) = self.0 {
            return Ok(prefix.slice(start, end));
        }
        match self.bitmap() {
            None => Ok(Validity::dense()),
            Some(bm) => Validity::from_valid_iter(end - start, (start..end).map(|i| bm.get(i))),
        }
    }

    pub(crate) fn slice_admitted(
        &self,
        start: usize,
        end: usize,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Validity> {
        if let ValidityStorage::Prefix(prefix) = self.0 {
            admitted.claim_external(slot, 0);
            return Ok(prefix.slice(start, end));
        }
        match self.bitmap() {
            None => Ok(Validity::dense()),
            Some(bm) => admitted.alloc_validity_from_iter(slot, end - start, (start..end).map(|i| bm.get(i))),
        }
    }

    pub(crate) fn live_slice_bytes(len: usize, spare: usize) -> u128 {
        let full = words_for(len.saturating_add(spare)).saturating_sub(1) as u128;
        (full + u128::from(full != 0)) * size_of::<u64>() as u128 + Bitmap::SHARED_BYTES as u128
    }

    pub(crate) fn live_slice_admitted(
        &self,
        start: usize,
        end: usize,
        spare: usize,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Self> {
        let len = end - start;
        let full_capacity = words_for(len + spare).saturating_sub(1);
        let bytes = Self::live_slice_bytes(len, spare);
        let words_bytes = if full_capacity == 0 {
            0
        } else {
            (full_capacity + 1) as u128 * size_of::<u64>() as u128
        };
        admitted.claim_external(slot, bytes - words_bytes);
        let mut bm = if full_capacity == 0 {
            let last = match self.bitmap() {
                None => u64::MAX.checked_shr((64 - len) as u32).unwrap_or(0),
                Some(bm) => (start..end)
                    .enumerate()
                    .fold(0, |word, (bit, row)| word | (u64::from(bm.get(row)) << bit)),
            };
            Bitmap {
                full: Buffer::empty(),
                last,
                len,
                nulls: len - last.count_ones() as usize,
                fact_version: OnceLock::new(),
                prepared: false,
                keep_capacity: true,
            }
        } else {
            let mut words = admitted.alloc_vec::<u64>(slot, full_capacity + 1)?;
            words.resize(words_for(len), 0);
            if let Some(bm) = self.bitmap() {
                Bitmap::filled(words, len, (start..end).map(|row| bm.get(row)))
            } else {
                fill_present(&mut words, len);
                Bitmap::from_words(words, len, 0)
            }
        };
        bm.split_tail();
        bm.keep_capacity = true;
        Ok(Self(ValidityStorage::Packed(Arc::new(bm))))
    }
}
