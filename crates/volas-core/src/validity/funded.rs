//! AR7 quantized-reservation validity builders, slicers, and serving lease hooks.

use std::sync::OnceLock;

use crate::budget::{
    capacity_overflow, growth_capacity, try_alloc_exact_vec, KeepAlive, LeaseBag, MemoryBudget,
    MemoryReservation, OwnerDescriptor, RefSlot, StateShare,
};
use crate::buffer::Buffer;
use crate::{Result, VolasError};

use super::{present_bits, words_for, Bitmap, Validity, ValidityStorage};

enum FundedValidityState {
    Dense,
    Prefix { missing: usize, seen_valid: bool },
    Packed(Vec<u64>),
}

/// Lazy validity mask builder (`Dense` / `Prefix` / `Packed`) funded on a
/// [`MemoryReservation`], allocating zero bytes for all-valid or prefix-missing masks.
#[doc(hidden)]
pub struct FundedValidityBuilder<'r> {
    len: usize,
    written: usize,
    state: FundedValidityState,
    res: &'r mut MemoryReservation,
}

impl<'r> FundedValidityBuilder<'r> {
    #[inline]
    pub fn new(len: usize, res: &'r mut MemoryReservation) -> Self {
        Self {
            len,
            written: 0,
            state: FundedValidityState::Dense,
            res,
        }
    }

    fn alloc_packed(&mut self, valid_start: usize, valid_end: usize) -> Result<()> {
        let count = words_for(self.len);
        let mut words = try_alloc_exact_vec::<u64>(count, self.res, "validity words")?;
        words.resize(count, 0);
        set_bit_range(words.as_mut_slice(), valid_start, valid_end);
        self.state = FundedValidityState::Packed(words);
        Ok(())
    }

    #[inline]
    pub fn push(&mut self, valid: bool) -> Result<()> {
        if self.written >= self.len {
            return Ok(());
        }
        let i = self.written;
        match &mut self.state {
            FundedValidityState::Dense if !valid => {
                if i == 0 {
                    self.state = FundedValidityState::Prefix {
                        missing: 1,
                        seen_valid: false,
                    };
                } else {
                    self.alloc_packed(0, i)?;
                }
            }
            FundedValidityState::Dense => {}
            FundedValidityState::Prefix {
                missing,
                seen_valid,
            } => {
                if valid {
                    *seen_valid = true;
                } else if !*seen_valid {
                    *missing += 1;
                } else {
                    let start = *missing;
                    self.alloc_packed(start, i)?;
                }
            }
            FundedValidityState::Packed(words) => {
                if valid {
                    words[i / 64] |= 1u64 << (i % 64);
                }
            }
        }
        self.written = i + 1;
        Ok(())
    }

    pub fn extend(&mut self, iter: impl IntoIterator<Item = bool>) -> Result<()> {
        for valid in iter {
            if self.written >= self.len {
                break;
            }
            self.push(valid)?;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<Validity> {
        if self.written < self.len {
            match self.state {
                FundedValidityState::Dense if self.written == 0 => {
                    return Ok(Validity::missing_prefix(self.len, self.len));
                }
                FundedValidityState::Dense => {
                    let end = self.written;
                    self.alloc_packed(0, end)?;
                }
                FundedValidityState::Prefix {
                    seen_valid: false, ..
                } => return Ok(Validity::missing_prefix(self.len, self.len)),
                FundedValidityState::Prefix {
                    missing,
                    seen_valid: true,
                } => {
                    let end = self.written;
                    self.alloc_packed(missing, end)?;
                }
                FundedValidityState::Packed(_) => {}
            }
        }
        match std::mem::replace(&mut self.state, FundedValidityState::Dense) {
            FundedValidityState::Dense => Ok(Validity::dense()),
            FundedValidityState::Prefix { missing, .. } => {
                Ok(Validity::missing_prefix(self.len, missing))
            }
            FundedValidityState::Packed(words) => {
                let bytes = (words.capacity() as u128)
                    .saturating_mul(std::mem::size_of::<u64>() as u128)
                    .min(u64::MAX as u128) as u64;
                let carved = match self.res.carve_retained(bytes, "validity words") {
                    Ok(carved) => carved,
                    Err(err) => {
                        drop(words);
                        self.res.shrink(bytes);
                        return Err(err);
                    }
                };
                Validity::from_words_funded(words, self.len, carved)
            }
        }
    }
}

impl Drop for FundedValidityBuilder<'_> {
    fn drop(&mut self) {
        if let FundedValidityState::Packed(words) =
            std::mem::replace(&mut self.state, FundedValidityState::Dense)
        {
            let bytes = (words.capacity() as u128)
                .saturating_mul(std::mem::size_of::<u64>() as u128)
                .min(u64::MAX as u128) as u64;
            drop(words);
            if bytes > 0 {
                self.res.shrink(bytes);
            }
        }
    }
}

#[doc(hidden)]
pub fn set_bit_range(words: &mut [u64], start: usize, end: usize) {
    if start >= end {
        return;
    }
    let (first, last) = (start / 64, (end - 1) / 64);
    let start_mask = u64::MAX << (start % 64);
    let end_mask = if end.is_multiple_of(64) {
        u64::MAX
    } else {
        (1u64 << (end % 64)) - 1
    };
    if first == last {
        words[first] |= start_mask & end_mask;
    } else {
        words[first] |= start_mask;
        words[first + 1..last].fill(u64::MAX);
        words[last] |= end_mask;
    }
}

impl Validity {
    /// Atomically publish a `Vec<u64>` of validity words and its backing
    /// [`MemoryReservation`] into a [`Validity`] (AR7 §5.1).
    ///
    /// Collapses all-valid masks to `Dense` (dropping `words` before refunding
    /// `res`) and all-missing masks to `Prefix`. On allocator OOM while
    /// allocating the `Bitmap` control block, drops `words` strictly before
    /// refunding `res`.
    #[doc(hidden)]
    pub fn from_words_funded(
        mut words: Vec<u64>,
        len: usize,
        res: MemoryReservation,
    ) -> Result<Self> {
        let needed = words_for(len);
        if words.len() > needed {
            words.truncate(needed);
        }
        if let Some(last) = words.last_mut() {
            let rem = len % 64;
            if rem != 0 {
                *last &= (1u64 << rem) - 1;
            }
        }
        let present = present_bits(&words);
        let nulls = len - present;
        if nulls == 0 {
            drop(words);
            drop(res);
            return Ok(Self::dense());
        }
        if nulls == len {
            drop(words);
            drop(res);
            return Ok(Self::missing_prefix(len, nulls));
        }
        let full = Buffer::try_from_vec_with_reservation(words, res)?;
        Self::from_funded_buffer(full, len, nulls, false)
    }

    pub(crate) fn from_funded_buffer(
        full: Buffer<u64>,
        len: usize,
        nulls: usize,
        prepared: bool,
    ) -> Result<Self> {
        let slot = match RefSlot::try_alloc((), "validity owner") {
            Ok(slot) => slot,
            Err(_) => {
                drop(full);
                return Err(VolasError::allocator_failure(1, "validity owner"));
            }
        };
        let bitmap = StateShare::from_ref_handle(slot.init(Bitmap {
            full,
            last: 0,
            len,
            nulls,
            fact_version: OnceLock::new(),
            prepared,
            keep_capacity: false,
        }));
        Ok(Self(ValidityStorage::Packed(bitmap)))
    }

    /// Build a [`Validity`] from `flags` on `res`.
    #[doc(hidden)]
    pub fn try_from_flags_funded(
        flags: impl ExactSizeIterator<Item = bool>,
        res: &mut MemoryReservation,
    ) -> Result<Self> {
        let mut builder = FundedValidityBuilder::new(flags.len(), res);
        for v in flags {
            builder.push(v)?;
        }
        builder.finish()
    }

    /// Slice `[start, end)` of `self`, allocating packed words on `res` only
    /// when the sliced range contains mixed valid/missing cells.
    pub(crate) fn try_slice_funded(
        &self,
        start: usize,
        end: usize,
        res: &mut MemoryReservation,
    ) -> Result<Self> {
        let len = end.saturating_sub(start);
        match &self.0 {
            ValidityStorage::Dense => Ok(Self::dense()),
            ValidityStorage::Prefix(prefix) => {
                assert!(start <= end && end <= prefix.len, "validity slice out of bounds");
                Ok(Self::missing_prefix(len, prefix.missing.saturating_sub(start)))
            }
            ValidityStorage::Packed(bitmap) => {
                assert!(start <= end && end <= bitmap.len, "validity slice out of bounds");
                if len == 0 {
                    return Ok(Self::dense());
                }
                let mut builder = FundedValidityBuilder::new(len, res);
                for row in start..end {
                    builder.push((**bitmap).get(row))?;
                }
                builder.finish()
            }
        }
    }

    /// Gather `positions` from `self` on `res`.
    pub(crate) fn try_gather_funded(
        &self,
        positions: &[usize],
        res: &mut MemoryReservation,
    ) -> Result<Self> {
        match &self.0 {
            ValidityStorage::Dense => Ok(Self::dense()),
            _ => {
                let mut builder = FundedValidityBuilder::new(positions.len(), res);
                for &pos in positions {
                    builder.push(self.is_valid(pos))?;
                }
                builder.finish()
            }
        }
    }

    /// Collect AR7 owner descriptors for packed validity storage.
    #[doc(hidden)]
    pub fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        if let ValidityStorage::Packed(bitmap) = &self.0 {
            if let Some(desc) = bitmap.full.owner_descriptor() {
                out.try_reserve(1)
                    .map_err(|_| VolasError::allocator_failure(1, "validity owner descriptors"))?;
                out.push(desc);
            }
        }
        Ok(())
    }

    /// Attach serving leases belonging to packed validity storage's backing owner.
    pub(crate) fn attach_leases(&mut self, leases: &LeaseBag) -> Result<()> {
        if leases.is_empty() {
            return Ok(());
        }
        if let ValidityStorage::Packed(bitmap) = &mut self.0 {
            let Some(desc) = bitmap.full.owner_descriptor() else {
                return Ok(());
            };
            if desc.excluded
                || desc.chargeable_bytes == 0
                || !leases.has_live_owner(desc.owner_id)
            {
                return Ok(());
            }
            if let Some(bm) = bitmap.get_mut() {
                bm.full.attach_leases(leases)?;
            } else {
                let mut cloned = (**bitmap).clone();
                cloned.full.attach_leases(leases)?;
                let slot = RefSlot::try_alloc((), "validity owner")
                    .map_err(|_| VolasError::allocator_failure(1, "validity owner"))?;
                *bitmap = StateShare::from_ref_handle(slot.init(cloned));
            }
        }
        Ok(())
    }

    /// Replace serving leases on `ledger_id` for packed validity storage's backing owner.
    pub(crate) fn replace_leases_for_ledger(
        &mut self,
        ledger_id: usize,
        replacement: LeaseBag,
    ) -> Result<()> {
        if let ValidityStorage::Packed(bitmap) = &mut self.0 {
            let has_old = bitmap
                .full
                .leases()
                .as_slice()
                .iter()
                .any(|h| h.ledger_id() == ledger_id || !h.is_ledger_live());
            let has_new = bitmap
                .full
                .owner_descriptor()
                .is_some_and(|d| {
                    !d.excluded && d.chargeable_bytes > 0 && replacement.has_live_owner(d.owner_id)
                });
            if !has_old && !has_new {
                return Ok(());
            }
            if let Some(bm) = bitmap.get_mut() {
                bm.full.replace_leases_for_ledger(ledger_id, replacement)?;
            } else {
                let mut cloned = (**bitmap).clone();
                cloned
                    .full
                    .replace_leases_for_ledger(ledger_id, replacement)?;
                let slot = RefSlot::try_alloc((), "validity owner")
                    .map_err(|_| VolasError::allocator_failure(1, "validity owner"))?;
                *bitmap = StateShare::from_ref_handle(slot.init(cloned));
            }
        }
        Ok(())
    }

    /// Returns `true` if packed validity storage is already admitted onto `serving`
    /// without performing any heap allocations.
    #[inline]
    pub(crate) fn is_admitted_on(&self, serving: &MemoryBudget) -> bool {
        match &self.0 {
            ValidityStorage::Packed(bitmap) => bitmap.full.is_admitted_on(serving),
            ValidityStorage::Dense | ValidityStorage::Prefix(_) => true,
        }
    }

    /// Admit packed validity storage onto `serving`.
    #[doc(hidden)]
    pub fn admit_on(&mut self, serving: &MemoryBudget, role: &'static str) -> Result<()> {
        if self.is_admitted_on(serving) {
            return Ok(());
        }
        let mut owners = Vec::new();
        self.collect_owners(&mut owners)?;
        let bag = LeaseBag::admit_owners(owners, serving, role)?;
        self.attach_leases(&bag)
    }

    /// Whether this validity is a uniquely owned packed bitmap whose full-word
    /// buffer is also uniquely owned (so bits can be updated in place with 0 allocations).
    #[inline]
    pub(crate) fn is_sole_packed(&self) -> bool {
        matches!(
            &self.0,
            ValidityStorage::Packed(arc)
                if arc.strong_count() == 1 && (arc.full.is_empty() || arc.full.is_sole_owner())
        )
    }

    /// Update validity bits at `positions` in place on a uniquely owned packed bitmap.
    pub(crate) fn scatter_in_place_packed(
        &mut self,
        positions: &[usize],
        valid: impl Fn(usize) -> bool,
    ) {
        if let ValidityStorage::Packed(arc) = &mut self.0 {
            let bm = arc.get_mut().expect("sole packed validity owner");
            for (k, &p) in positions.iter().enumerate() {
                bm.set(p, valid(k));
            }
            if bm.null_count() == 0 && !bm.prepared && !bm.keep_capacity {
                self.0 = ValidityStorage::Dense;
            }
        }
    }

    /// Fallibly create a [`KeepAlive`] for packed validity storage.
    #[doc(hidden)]
    pub fn try_keepalive(&self) -> Result<KeepAlive> {
        match &self.0 {
            ValidityStorage::Packed(bitmap) => bitmap.full.try_keepalive(),
            ValidityStorage::Dense | ValidityStorage::Prefix(_) => Ok(KeepAlive::empty()),
        }
    }

    /// Prepare in-place geometric validity capacity for row appends/replacements
    /// funded on `res`.
    pub(crate) fn prepare_growth(
        &mut self,
        len: usize,
        added: usize,
        missing: bool,
        replacement: Option<bool>,
        res: &mut MemoryReservation,
    ) -> Result<()> {
        if self.is_unmasked_storage() && !missing {
            return Ok(());
        }
        let total = len
            .checked_add(added)
            .ok_or_else(|| capacity_overflow("validity words"))?;
        if let Some(arc) = self.packed_mut() {
            let bitmap = if arc.strong_count() == 1 {
                arc.get_mut().expect("sole validity owner")
            } else {
                let cloned = (**arc).clone();
                let slot = RefSlot::try_alloc((), "validity owner")
                    .map_err(|_| VolasError::allocator_failure(1, "validity owner"))?;
                *arc = StateShare::from_ref_handle(slot.init(cloned));
                arc.get_mut().expect("fresh validity owner")
            };
            if let Some((from, add)) = bitmap.growth_range(total, replacement) {
                bitmap.full.try_reserve_from_funded(from, add, res)?;
            }
            bitmap.prepared = true;
        } else {
            let target = growth_capacity(words_for(len), words_for(total));
            let nulls = self.null_count();
            let mut words = try_alloc_exact_vec::<u64>(target, res, "validity words")?;
            let mut flags = (0..len).map(|row| self.is_valid_in_bounds(row));
            for _ in 0..words_for(len) {
                let word = flags
                    .by_ref()
                    .take(64)
                    .enumerate()
                    .fold(0u64, |w, (b, v)| w | (u64::from(v) << b));
                words.push(word);
            }
            let word_bytes = (words.capacity() as u128)
                .saturating_mul(std::mem::size_of::<u64>() as u128)
                .min(u64::MAX as u128) as u64;
            let carved = res.carve_retained(word_bytes, "validity words")?;
            let full = Buffer::try_from_vec_with_reservation(words, carved)?;
            let slot = match RefSlot::try_alloc((), "validity owner") {
                Ok(slot) => slot,
                Err(_) => {
                    drop(full);
                    return Err(VolasError::allocator_failure(1, "validity owner"));
                }
            };
            let mut bitmap = StateShare::from_ref_handle(slot.init(Bitmap {
                full,
                last: 0,
                len,
                nulls,
                fact_version: OnceLock::new(),
                prepared: true,
                keep_capacity: false,
            }));
            bitmap
                .get_mut()
                .expect("new bitmap")
                .split_tail();
            self.0 = ValidityStorage::Packed(bitmap);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn live_slice_funded(
        &self,
        start: usize,
        end: usize,
        spare: usize,
        res: &mut MemoryReservation,
    ) -> Result<Self> {
        let len = end - start;
        let total = len
            .checked_add(spare)
            .ok_or_else(|| capacity_overflow("validity words"))?;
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
            let mut words = try_alloc_exact_vec::<u64>(full_capacity + 1, res, "validity words")?;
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
                    words.push(word);
                }
            } else {
                for w in 0..word_count {
                    let remaining = len - w * 64;
                    let word = if remaining >= 64 {
                        u64::MAX
                    } else {
                        (1u64 << remaining) - 1
                    };
                    words.push(word);
                }
            }
            let word_bytes = (words.capacity() as u128)
                .saturating_mul(std::mem::size_of::<u64>() as u128)
                .min(u64::MAX as u128) as u64;
            let carved = res.carve_retained(word_bytes, "validity words")?;
            (Buffer::try_from_vec_with_reservation(words, carved)?, 0, nulls)
        };
        let slot = match RefSlot::try_alloc((), "validity owner") {
            Ok(slot) => slot,
            Err(_) => {
                drop(full);
                return Err(VolasError::allocator_failure(1, "validity owner"));
            }
        };
        let mut bitmap = StateShare::from_ref_handle(slot.init(Bitmap {
            full,
            last,
            len,
            nulls,
            fact_version: OnceLock::new(),
            prepared: false,
            keep_capacity: true,
        }));
        bitmap.get_mut().expect("new bitmap").split_tail();
        Ok(Self(ValidityStorage::Packed(bitmap)))
    }
}
