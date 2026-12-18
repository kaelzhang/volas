//! Budget-consuming heap containers backed by [`SpillBudget`].

use std::collections::VecDeque;
use std::mem::size_of;
use std::ops::{Deref, DerefMut};

use super::budget::{SpillBudget, SpillExhausted};

#[inline]
pub(crate) fn storage_bytes<T>(capacity: usize) -> u128 {
    capacity as u128 * size_of::<T>() as u128
}

#[inline]
const fn deque_min_capacity<T>() -> usize {
    if size_of::<T>() == 1 {
        8
    } else if size_of::<T>() <= 1024 {
        4
    } else {
        1
    }
}

#[inline]
fn deque_upper_capacity<T>(capacity: usize) -> Result<usize, SpillExhausted> {
    if capacity == 0 || size_of::<T>() == 0 {
        return Ok(0);
    }
    capacity
        .max(deque_min_capacity::<T>())
        .checked_next_power_of_two()
        .ok_or(SpillExhausted)
}

/// Heap-backed vector whose live capacity is charged to a [`SpillBudget`] until drop.
#[derive(Debug)]
pub struct SpillVec<'a, T> {
    values: Vec<T>,
    budget: &'a SpillBudget,
    charged: u128,
}

impl<'a, T> SpillVec<'a, T> {
    pub fn try_with_capacity(capacity: usize, budget: &'a SpillBudget) -> Result<Self, SpillExhausted> {
        if capacity == 0 {
            return Ok(Self { values: Vec::new(), budget, charged: 0 });
        }
        let bytes = storage_bytes::<T>(capacity);
        let grant = budget.hold(bytes)?;
        let mut values = Vec::new();
        values.try_reserve_exact(capacity).map_err(|_| SpillExhausted)?;
        let actual = storage_bytes::<T>(values.capacity());
        let extra = actual.saturating_sub(bytes);
        let extra_grant = budget.hold(extra)?;
        std::mem::forget(grant);
        std::mem::forget(extra_grant);
        Ok(Self { values, budget, charged: actual })
    }

    pub fn try_push(&mut self, value: T) -> Result<(), SpillExhausted> {
        if self.values.len() == self.values.capacity() {
            let next_cap = self.values.capacity().checked_mul(2).ok_or(SpillExhausted)?.max(4);
            let mut grown = Self::try_with_capacity(next_cap, self.budget)?;
            grown.values.append(&mut self.values);
            *self = grown;
        }
        self.values.push(value);
        Ok(())
    }

    pub fn try_reserve_exact(&mut self, additional: usize) -> Result<(), SpillExhausted> {
        let target = self.values.len().checked_add(additional).ok_or(SpillExhausted)?;
        if target <= self.values.capacity() {
            return Ok(());
        }
        let mut grown = Self::try_with_capacity(target, self.budget)?;
        grown.values.append(&mut self.values);
        *self = grown;
        Ok(())
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        self.values.as_slice()
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.values.as_mut_slice()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.values.capacity()
    }

    #[inline]
    pub(crate) fn belongs_to(&self, budget: &SpillBudget) -> bool {
        std::ptr::eq(self.budget, budget)
    }

    #[inline]
    pub(crate) fn push_reserved(&mut self, value: T) {
        assert!(self.values.len() < self.values.capacity(), "reserved SpillVec capacity");
        self.values.push(value);
    }

    #[inline]
    pub(crate) fn pop(&mut self) -> Option<T> {
        self.values.pop()
    }

    #[inline]
    pub(crate) fn truncate(&mut self, len: usize) {
        self.values.truncate(len);
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.values.clear();
    }

    pub(crate) fn resize_reserved(&mut self, new_len: usize, value: T)
    where
        T: Clone,
    {
        assert!(new_len <= self.values.capacity(), "reserved SpillVec capacity");
        self.values.resize(new_len, value);
    }

    pub(crate) fn extend_from_slice_reserved(&mut self, slice: &[T])
    where
        T: Copy,
    {
        assert!(
            slice.len() <= self.values.capacity() - self.values.len(),
            "reserved SpillVec capacity"
        );
        self.values.extend_from_slice(slice);
    }

    pub(crate) fn append_reserved(&mut self, other: &mut Self) {
        assert!(
            other.len() <= self.values.capacity() - self.values.len(),
            "reserved SpillVec capacity"
        );
        self.values.append(&mut other.values);
    }

    pub(crate) fn drain_all(&mut self) -> std::vec::Drain<'_, T> {
        self.values.drain(..)
    }

    pub(crate) fn into_vec(mut self) -> Vec<T> {
        let values = std::mem::take(&mut self.values);
        let charged = std::mem::replace(&mut self.charged, 0);
        self.budget.release(charged);
        values
    }

    /// Move out the backing vector while keeping its bytes charged in `budget`.
    /// The caller becomes responsible for releasing the returned byte count.
    pub(crate) fn into_vec_charged(mut self) -> (Vec<T>, u128) {
        let values = std::mem::take(&mut self.values);
        let charged = std::mem::replace(&mut self.charged, 0);
        (values, charged)
    }
}

impl<T> Deref for SpillVec<'_, T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        &self.values
    }
}

impl<T> DerefMut for SpillVec<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.values
    }
}

impl<T> Drop for SpillVec<'_, T> {
    fn drop(&mut self) {
        let values = std::mem::take(&mut self.values);
        drop(values);
        self.budget.release(self.charged);
    }
}

/// Heap-backed double-ended queue whose live capacity is charged to a [`SpillBudget`] until drop.
#[derive(Debug)]
pub struct SpillDeque<'a, T> {
    values: VecDeque<T>,
    budget: &'a SpillBudget,
    charged: u128,
}

impl<'a, T> SpillDeque<'a, T> {
    /// Exact heap byte budget required to reserve a deque of `cap` elements,
    /// accounting for `VecDeque`'s power-of-two ring capacity.
    pub const fn capacity_bytes(cap: usize) -> usize {
        if cap == 0 || size_of::<T>() == 0 {
            return 0;
        }
        let min_cap = deque_min_capacity::<T>();
        let base = if cap > min_cap { cap } else { min_cap };
        match base.checked_next_power_of_two() {
            Some(upper) => upper.saturating_mul(size_of::<T>()),
            None => usize::MAX,
        }
    }

    pub fn try_with_capacity(capacity: usize, budget: &'a SpillBudget) -> Result<Self, SpillExhausted> {
        if capacity == 0 {
            return Ok(Self { values: VecDeque::new(), budget, charged: 0 });
        }
        let upper_cap = deque_upper_capacity::<T>(capacity)?;
        let upper_bytes = storage_bytes::<T>(upper_cap);
        let grant = budget.hold(upper_bytes)?;
        let mut values = VecDeque::new();
        values.try_reserve_exact(capacity).map_err(|_| SpillExhausted)?;
        let actual = storage_bytes::<T>(values.capacity());
        debug_assert!(actual <= upper_bytes);
        std::mem::forget(grant);
        if actual < upper_bytes {
            budget.release(upper_bytes - actual);
        }
        Ok(Self { values, budget, charged: actual })
    }

    #[inline]
    pub fn try_push_back(&mut self, value: T) -> Result<(), SpillExhausted> {
        if self.values.len() == self.values.capacity() {
            self.grow()?;
        }
        self.values.push_back(value);
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self) -> Result<(), SpillExhausted> {
        let next_cap = self.values.capacity().checked_mul(2).ok_or(SpillExhausted)?.max(4);
        let mut grown = Self::try_with_capacity(next_cap, self.budget)?;
        grown.values.extend(self.values.drain(..));
        *self = grown;
        Ok(())
    }

    #[inline]
    pub fn pop_front(&mut self) -> Option<T> {
        self.values.pop_front()
    }

    #[inline]
    pub fn front(&self) -> Option<&T> {
        self.values.front()
    }

    #[inline]
    pub fn back(&self) -> Option<&T> {
        self.values.back()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    #[inline]
    pub(crate) fn new(budget: &'a SpillBudget) -> Self {
        Self { values: VecDeque::new(), budget, charged: 0 }
    }

    #[inline]
    pub(crate) fn budget(&self) -> &'a SpillBudget {
        self.budget
    }

    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.values.capacity()
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.values.clear();
    }

    #[inline]
    pub(crate) fn pop_back(&mut self) -> Option<T> {
        self.values.pop_back()
    }
}

impl<T> Drop for SpillDeque<'_, T> {
    fn drop(&mut self) {
        let values = std::mem::take(&mut self.values);
        drop(values);
        self.budget.release(self.charged);
    }
}
