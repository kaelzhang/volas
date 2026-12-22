//! Exact-capacity `Vec<T>` paired with its AR7 [`MemoryHold`] and [`OwnerId`].
//!
//! Shared across `volas-core`, `volas-compute`, `volas-io`, and `volas-python`
//! so every crate observes the exact AR7 §5.2 drop-before-refund invariant and
//! AR-01 atomic growth semantics.

use std::ops::{Deref, DerefMut};

use super::capacity_overflow;
use super::containers::{carve_vec_hold, exact_array_bytes, try_alloc_exact_vec};
use super::lease::{OwnerDescriptor, OwnerId};
use super::ledger::{MemoryBudget, MemoryHold, MemoryReservation};
use crate::{Result, VolasError};

/// Exact-capacity `Vec<T>` paired with its AR7 [`MemoryHold`].
///
/// Field order is load-bearing (AR7 §5.2): `data` drops strictly BEFORE `_hold` refunds.
#[derive(Debug)]
pub struct HeldVec<T> {
    data: Vec<T>,
    _hold: MemoryHold,
    owner_id: Option<OwnerId>,
}

impl<T> Default for HeldVec<T> {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl<T> HeldVec<T> {
    /// Empty zero-capacity vector with no hold and no owner ID.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            data: Vec::new(),
            _hold: MemoryHold::empty(),
            owner_id: None,
        }
    }

    /// Pair an already-allocated `Vec<T>` with an existing [`MemoryHold`].
    #[inline]
    pub fn from_parts(data: Vec<T>, hold: MemoryHold) -> Self {
        let bytes = exact_array_bytes::<T>(data.capacity());
        let owner_id = (bytes > 0).then(OwnerId::next);
        Self {
            data,
            _hold: hold,
            owner_id,
        }
    }

    /// Admit `cap * size_of::<T>()` bytes on `res`, allocate an exact-capacity
    /// `Vec<T>`, and carve its [`MemoryHold`] from `res`.
    pub fn try_alloc(
        cap: usize,
        res: &mut MemoryReservation,
        role: &'static str,
    ) -> Result<Self> {
        let data = try_alloc_exact_vec::<T>(cap, res, role)?;
        Self::try_from_vec_carved(data, res, role)
    }

    /// Reserve on `budget`, allocate an exact-capacity `Vec<T>` of `cap`, and
    /// bind its [`MemoryHold`] directly to the returned `HeldVec<T>`.
    pub fn try_with_budget(
        cap: usize,
        budget: &MemoryBudget,
        role: &'static str,
    ) -> Result<Self> {
        let mut res = budget.try_reserve(0, role)?;
        let data = try_alloc_exact_vec::<T>(cap, &mut res, role)?;
        Self::try_from_reservation(data, res)
    }

    /// Carve a [`MemoryHold`] matching `data.capacity() * size_of::<T>()` from `res`.
    ///
    /// On failure, `data` is dropped strictly BEFORE `res.shrink(bytes)` (AR7 §5.2).
    pub fn try_from_vec_carved(
        data: Vec<T>,
        res: &mut MemoryReservation,
        role: &'static str,
    ) -> Result<Self> {
        let bytes = exact_array_bytes::<T>(data.capacity());
        let hold = match carve_vec_hold(&data, res, role) {
            Ok(h) => h,
            Err(err) => {
                drop(data);
                res.shrink(bytes);
                return Err(err);
            }
        };
        let owner_id = (bytes > 0).then(OwnerId::next);
        Ok(Self {
            data,
            _hold: hold,
            owner_id,
        })
    }

    /// Atomically bind `data` to an owned [`MemoryReservation`], converting `res`
    /// into an immutable [`MemoryHold`].
    ///
    /// On failure, `data` is dropped strictly BEFORE returning the error (AR7 §5.2).
    #[inline]
    pub fn try_from_reservation(data: Vec<T>, res: MemoryReservation) -> Result<Self> {
        let hold = match res.into_hold() {
            Ok(hold) => hold,
            Err(err) => {
                drop(data);
                return Err(err);
            }
        };
        let bytes = exact_array_bytes::<T>(data.capacity());
        let owner_id = (bytes > 0).then(OwnerId::next);
        Ok(Self {
            data,
            _hold: hold,
            owner_id,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.data.capacity()
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        self.data.as_slice()
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.data.as_mut_slice()
    }

    /// Borrow the underlying `Vec<T>` mutably.
    ///
    /// Callers MUST NOT cause `data` to reallocate beyond its funded `capacity()`;
    /// use [`Self::try_grow`], [`Self::try_push`], or [`Self::try_extend_from_slice`]
    /// whenever capacity may increase.
    #[inline]
    pub fn data_mut(&mut self) -> &mut Vec<T> {
        &mut self.data
    }

    #[inline]
    pub fn hold(&self) -> &MemoryHold {
        &self._hold
    }

    #[inline]
    pub fn chargeable_bytes(&self) -> u64 {
        exact_array_bytes::<T>(self.data.capacity())
    }

    #[inline]
    pub fn owner_id(&self) -> Option<OwnerId> {
        self.owner_id
    }

    /// Build an AR7 [`OwnerDescriptor`] for this buffer when `chargeable_bytes() > 0`.
    #[inline]
    pub fn owner_descriptor(&self) -> Option<OwnerDescriptor> {
        let bytes = self.chargeable_bytes();
        if bytes == 0 {
            return None;
        }
        debug_assert!(
            self.owner_id.is_some(),
            "non-empty HeldVec must carry an OwnerId"
        );
        self.owner_id
            .map(|owner_id| OwnerDescriptor::from_hold(owner_id, &self._hold, bytes))
    }

    /// Append this buffer's [`OwnerDescriptor`] to `out` when non-empty.
    pub fn collect_owner(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        if let Some(desc) = self.owner_descriptor() {
            out.try_reserve(1)
                .map_err(|_| VolasError::allocator_failure(1, "held vec owner descriptors"))?;
            out.push(desc);
        }
        Ok(())
    }

    /// Decompose into `(Vec<T>, MemoryHold)`.
    ///
    /// Callers MUST ensure the returned `Vec<T>` drops strictly before the returned
    /// [`MemoryHold`] (AR7 §5.2).
    #[inline]
    pub fn into_parts(self) -> (Vec<T>, MemoryHold) {
        (self.data, self._hold)
    }

    /// Clear all elements without changing allocated capacity or its hold.
    #[inline]
    pub fn clear(&mut self) {
        self.data.clear();
    }

    /// Shorten to `len` elements without changing allocated capacity or its hold.
    #[inline]
    pub fn truncate(&mut self, len: usize) {
        self.data.truncate(len);
    }

    /// Retain only elements satisfying `f`, keeping allocated capacity unchanged.
    #[inline]
    pub fn retain<F: FnMut(&T) -> bool>(&mut self, f: F) {
        self.data.retain(f);
    }

    /// Pop the last element without changing allocated capacity or its hold.
    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        self.data.pop()
    }

    /// Push `value` if spare funded capacity exists; otherwise returns `Err(value)`.
    #[inline]
    pub fn push_within_capacity(&mut self, value: T) -> std::result::Result<(), T> {
        if self.data.len() == self.data.capacity() {
            return Err(value);
        }
        self.data.push(value);
        Ok(())
    }

    /// Atomically grow capacity to exact `new_cap`, covering both old and new
    /// storage simultaneously on `res` until the old buffer drops and refunds
    /// (AR-01, AR7 §2.1, §5.2).
    ///
    /// On any allocation, budget, or carve failure, `self` is left completely intact.
    pub fn try_grow(
        &mut self,
        new_cap: usize,
        res: &mut MemoryReservation,
        role: &'static str,
    ) -> Result<()> {
        if new_cap <= self.data.capacity() || std::mem::size_of::<T>() == 0 {
            return Ok(());
        }
        // Complete allocation + MemoryHold carve BEFORE moving elements out of `self.data`,
        // so any failure leaves `self` completely intact (AR-01).
        let mut next = Self::try_alloc(new_cap, res, role)?;
        next.data.append(&mut self.data);
        let old = std::mem::replace(self, next);
        drop(old);
        Ok(())
    }

    /// Push `value`, growing geometrically on `res` with atomic exact-capacity accounting.
    pub fn try_push(
        &mut self,
        value: T,
        res: &mut MemoryReservation,
        role: &'static str,
    ) -> Result<()> {
        if self.data.len() == self.data.capacity() && std::mem::size_of::<T>() > 0 {
            let needed = self
                .data
                .len()
                .checked_add(1)
                .ok_or_else(|| capacity_overflow(role))?;
            let next_cap = needed.max(self.data.capacity().saturating_mul(2));
            self.try_grow(next_cap, res, role)?;
        }
        self.data.push(value);
        Ok(())
    }

    /// Extend from `slice`, growing once on `res` with atomic exact-capacity accounting.
    pub fn try_extend_from_slice(
        &mut self,
        slice: &[T],
        res: &mut MemoryReservation,
        role: &'static str,
    ) -> Result<()>
    where
        T: Copy,
    {
        let needed = self
            .data
            .len()
            .checked_add(slice.len())
            .ok_or_else(|| capacity_overflow(role))?;
        if needed > self.data.capacity() && std::mem::size_of::<T>() > 0 {
            let next_cap = needed.max(self.data.capacity().saturating_mul(2));
            self.try_grow(next_cap, res, role)?;
        }
        self.data.extend_from_slice(slice);
        Ok(())
    }
}

impl<T> Deref for HeldVec<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.data.as_slice()
    }
}

impl<T> DerefMut for HeldVec<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.data.as_mut_slice()
    }
}

impl<T> AsRef<[T]> for HeldVec<T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.data.as_slice()
    }
}

impl<T> AsMut<[T]> for HeldVec<T> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        self.data.as_mut_slice()
    }
}

impl<T: PartialEq> PartialEq for HeldVec<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.data == other.data
    }
}

impl<T: Eq> Eq for HeldVec<T> {}

/// Owning iterator over [`HeldVec<T>`] keeping its [`MemoryHold`] live until
/// the backing buffer drops strictly before the hold (AR7 §5.2).
#[derive(Debug)]
pub struct HeldVecIntoIter<T> {
    iter: std::vec::IntoIter<T>,
    _hold: MemoryHold,
}

impl<T> Iterator for HeldVecIntoIter<T> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.iter.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

impl<T> DoubleEndedIterator for HeldVecIntoIter<T> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.iter.next_back()
    }
}

impl<T> ExactSizeIterator for HeldVecIntoIter<T> {}
impl<T> std::iter::FusedIterator for HeldVecIntoIter<T> {}

impl<T> IntoIterator for HeldVec<T> {
    type Item = T;
    type IntoIter = HeldVecIntoIter<T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        HeldVecIntoIter {
            iter: self.data.into_iter(),
            _hold: self._hold,
        }
    }
}

impl<'a, T> IntoIterator for &'a HeldVec<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.data.iter()
    }
}

impl<'a, T> IntoIterator for &'a mut HeldVec<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.data.iter_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn try_grow_failure_preserves_existing_elements_and_hold() {
        let budget = MemoryBudget::with_cap_and_quantum(32, 1);
        let mut res = budget.try_reserve(0, "held_vec test").unwrap();
        let mut vec = HeldVec::<u64>::try_alloc(2, &mut res, "held_vec test").unwrap();
        vec.push_within_capacity(11).unwrap();
        vec.push_within_capacity(22).unwrap();
        assert_eq!(budget.report().reserved_bytes, 16);

        // Growing to 4 elements requires 32 additional bytes while 16 are still held (total 48 > 32).
        let err = vec.try_grow(4, &mut res, "held_vec test").unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)));
        assert_eq!(vec.as_slice(), &[11, 22]);
        assert_eq!(vec.capacity(), 2);
        assert_eq!(vec.chargeable_bytes(), 16);
        assert_eq!(budget.report().reserved_bytes, 16);

        drop(res);
        drop(vec);
        assert_eq!(budget.report().reserved_bytes, 0);
    }

    #[test]
    fn into_iter_holds_memory_until_dropped() {
        let budget = MemoryBudget::with_cap_and_quantum(128, 1);
        let mut vec = HeldVec::<u64>::try_with_budget(3, &budget, "held_vec iter").unwrap();
        vec.push_within_capacity(1).unwrap();
        vec.push_within_capacity(2).unwrap();
        vec.push_within_capacity(3).unwrap();
        assert_eq!(budget.report().reserved_bytes, 24);

        let mut iter = vec.into_iter();
        assert_eq!(iter.next(), Some(1));
        assert_eq!(iter.next_back(), Some(3));
        assert_eq!(budget.report().reserved_bytes, 24);
        drop(iter);
        assert_eq!(budget.report().reserved_bytes, 0);
    }

    #[test]
    fn try_push_and_collect_owner_track_capacity_exact() {
        let budget = MemoryBudget::with_cap_and_quantum(1024, 1);
        let mut res = budget.try_reserve(0, "held_vec push").unwrap();
        let mut vec = HeldVec::<u64>::empty();
        assert!(vec.owner_id().is_none());
        assert_eq!(vec.chargeable_bytes(), 0);

        vec.try_push(7, &mut res, "held_vec push").unwrap();
        vec.try_extend_from_slice(&[8, 9], &mut res, "held_vec push")
            .unwrap();
        assert_eq!(&*vec, &[7, 8, 9]);
        assert!(vec.owner_id().is_some());
        let mut owners = Vec::new();
        vec.collect_owner(&mut owners).unwrap();
        assert_eq!(owners.len(), 1);
        assert_eq!(owners[0].chargeable_bytes, vec.chargeable_bytes());

        vec.retain(|&x| x != 8);
        assert_eq!(vec.as_slice(), &[7, 9]);
        vec.truncate(1);
        assert_eq!(vec.pop(), Some(7));
        vec.clear();
        assert!(vec.is_empty());

        drop(res);
        drop(vec);
        assert_eq!(budget.report().reserved_bytes, 0);
    }
}
