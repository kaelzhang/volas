//! Expansion storage: common sums stay inline; precision is never capacity-bound.
use std::cell::Cell;
use std::collections::TryReserveError;
use std::num::NonZeroU64;
use std::ops::{Deref, DerefMut};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

use crate::wide::WideSum;

pub(crate) const INLINE: usize = 16;

#[derive(Debug)]
pub(crate) struct Partials<T = f64> {
    inline: [T; INLINE],
    len: usize,
    spill: Option<Vec<T>>,
    spill_scope: Option<NonZeroU64>,
}

impl<T: Copy + Default> Default for Partials<T> {
    fn default() -> Self {
        Self {
            inline: [T::default(); INLINE],
            len: 0,
            spill: None,
            spill_scope: None,
        }
    }
}

impl<T> Deref for Partials<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        match &self.spill {
            Some(v) => v,
            None => &self.inline[..self.len],
        }
    }
}

impl<T> DerefMut for Partials<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        match &mut self.spill {
            Some(v) => v,
            None => &mut self.inline[..self.len],
        }
    }
}

impl<T: Copy> Clone for Partials<T> {
    fn clone(&self) -> Self {
        let mut copy = Self {
            inline: self.inline,
            len: self.len,
            spill: None,
            spill_scope: None,
        };
        if let Some(words) = &self.spill {
            if ACTIVE.with(Cell::get).is_none() {
                copy.spill = Some(words.clone());
            } else {
                let (mut spill, owner) = allocate_spill(words.len()).unwrap_or_else(spill_refused);
                spill.extend_from_slice(words);
                copy.spill = Some(spill);
                copy.spill_scope = owner;
            }
        }
        copy
    }
}

impl<T> Drop for Partials<T> {
    fn drop(&mut self) {
        if let Some(words) = &self.spill {
            release(self.spill_scope, words.capacity() as u128 * size_of::<T>() as u128);
        }
    }
}

impl<T: Copy> Partials<T> {
    pub(crate) fn try_reserve(&mut self, capacity: usize) -> Result<(), TryReserveError> {
        let current = self.spill.as_ref().map_or(INLINE, Vec::capacity);
        if capacity > current {
            self.reserve_spill(capacity)?;
        }
        Ok(())
    }

    #[cold]
    fn reserve_spill(&mut self, capacity: usize) -> Result<(), TryReserveError> {
        let scope = ACTIVE.with(Cell::get);
        if scope.is_none() && self.spill_scope.is_none() {
            if let Some(words) = &mut self.spill {
                return words.try_reserve_exact(capacity - words.len());
            }
            let mut words = Vec::new();
            words.try_reserve_exact(capacity)?;
            words.extend_from_slice(&self.inline[..self.len]);
            self.spill = Some(words);
            return Ok(());
        }

        let (mut words, owner) = allocate_spill(capacity)?;
        words.extend_from_slice(self);
        if let Some(old) = self.spill.replace(words) {
            release(self.spill_scope, old.capacity() as u128 * size_of::<T>() as u128);
        }
        self.spill_scope = owner;
        Ok(())
    }

    #[inline]
    pub(crate) fn push(&mut self, x: T) {
        if let Some(words) = &mut self.spill {
            if words.len() == words.capacity() && ACTIVE.with(Cell::get).is_some() {
                let capacity = (words.len() + 1).next_power_of_two().max(INLINE * 2);
                self.reserve_spill(capacity).unwrap_or_else(spill_refused);
            }
            self.spill.as_mut().unwrap().push(x);
        } else if self.len < INLINE {
            self.inline[self.len] = x;
        } else {
            if ACTIVE.with(Cell::get).is_some() {
                self.reserve_spill(INLINE * 2).unwrap_or_else(spill_refused);
            } else {
                let mut words = Vec::with_capacity(INLINE * 2);
                words.extend_from_slice(&self.inline);
                self.spill = Some(words);
            }
            self.spill.as_mut().unwrap().push(x);
        }
        self.len += 1;
    }

    #[inline]
    pub(crate) fn truncate(&mut self, len: usize) {
        if let Some(v) = &mut self.spill {
            v.truncate(len);
        }
        self.len = self.len.min(len);
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.truncate(0);
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }
}

#[derive(Clone, Copy)]
struct SpillBudget {
    id: NonZeroU64,
    remaining: u128,
}

thread_local! {
    static ACTIVE: Cell<Option<SpillBudget>> = const { Cell::new(None) };
    static NEXT_SCOPE: Cell<u64> = const { Cell::new(1) };
}

// The numeric update APIs are infallible. Only allocation refusal leaves their
// stack early, and the admitted caller receives an error without partial output.
struct SpillExhausted;

struct RestoreScope(Option<SpillBudget>);

impl Drop for RestoreScope {
    fn drop(&mut self) {
        ACTIVE.with(|active| active.set(self.0));
    }
}

fn allocate_spill<T>(capacity: usize) -> Result<(Vec<T>, Option<NonZeroU64>), TryReserveError> {
    let bytes = capacity as u128 * size_of::<T>() as u128;
    let owner = charge(bytes);
    let mut words = Vec::new();
    if let Err(error) = words.try_reserve_exact(capacity) {
        release(owner, bytes);
        return Err(error);
    }
    Ok((words, owner))
}

fn spill_refused<T>(_: TryReserveError) -> T {
    resume_unwind(Box::new(SpillExhausted))
}

fn charge(bytes: u128) -> Option<NonZeroU64> {
    ACTIVE.with(|active| {
        let mut scope = active.get()?;
        let Some(remaining) = scope.remaining.checked_sub(bytes) else {
            resume_unwind(Box::new(SpillExhausted));
        };
        scope.remaining = remaining;
        active.set(Some(scope));
        Some(scope.id)
    })
}

fn release(owner: Option<NonZeroU64>, bytes: u128) {
    if let Some(owner) = owner {
        let _ = ACTIVE.try_with(|active| {
            if let Some(mut scope) = active.get().filter(|scope| scope.id == owner) {
                scope.remaining += bytes;
                active.set(Some(scope));
            }
        });
    }
}

impl WideSum {
    /// Run a window kernel with an already admitted byte allowance for its
    /// temporary expansion spills. Allocations and clones share the allowance,
    /// and moving a spill charges both buffers until the copy finishes. The
    /// kernel owns all expansions it uses and drops them before returning.
    #[doc(hidden)]
    pub fn with_spill_workspace<T>(bytes: u128, kernel: impl FnOnce() -> T) -> Option<T> {
        let id = NEXT_SCOPE.with(|next| {
            let id = next.get();
            next.set(id.wrapping_add(1).max(1));
            NonZeroU64::new(id).unwrap()
        });
        let _restore = RestoreScope(ACTIVE.with(|active| {
            active.replace(Some(SpillBudget { id, remaining: bytes }))
        }));
        match catch_unwind(AssertUnwindSafe(kernel)) {
            Ok(value) => Some(value),
            Err(error) if error.is::<SpillExhausted>() => None,
            Err(error) => resume_unwind(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spill_preserves_every_word_and_reuses_its_capacity() {
        let mut p = Partials::<f64>::default();
        p.truncate(2);
        for i in 0..INLINE {
            p.push(i as f64);
        }
        assert!(p.spill.is_none());
        p.push(-0.0);
        assert!(p.spill.is_some());
        assert_eq!(p[INLINE].to_bits(), (-0.0f64).to_bits());
        assert_eq!(
            p.clone()[..INLINE],
            (0..INLINE).map(|i| i as f64).collect::<Vec<_>>()
        );
        p[0] = -1.0;
        assert_eq!(p[0], -1.0);
        p.truncate(INLINE);
        p.clear();
        p.push(9.0);
        p.push(10.0);
        assert_eq!(&*p, &[9.0, 10.0]);
        assert_eq!(p.len(), 2);
        assert!(p.spill.is_some());
    }

    #[test]
    fn exact_expansions_can_exceed_the_inline_capacity() {
        let words: Vec<_> = (0..2 * INLINE)
            .map(|i| 2.0_f64.powi(-1000 + 60 * i as i32))
            .collect();
        let mut exact = crate::exact::Exact::default();
        for &w in &words {
            exact.add(w);
        }
        assert!(exact.partials_spilled());
        assert_eq!(exact.partials_len(), words.len());
        let a = exact.csum_words();
        let mut reverse = crate::exact::Exact::default();
        for &w in words.iter().rev() {
            reverse.add(w);
        }
        assert_eq!(a, reverse.csum_words());
        for &w in &words {
            exact.add(-w);
        }
        assert_eq!(exact.csum_words().0.to_bits(), 0.0f64.to_bits());
    }

    #[test]
    fn reserving_partials_preserves_inline_and_spilled_terms() {
        let mut words = Partials::default();
        words.push(-0.0_f64);
        words.try_reserve(INLINE).unwrap();
        assert!(words.spill.is_none());
        words.try_reserve(INLINE + 1).unwrap();
        words.try_reserve(INLINE * 3).unwrap();
        assert!(words.spill.as_ref().unwrap().capacity() >= INLINE * 3);
        assert_eq!(words[0].to_bits(), (-0.0_f64).to_bits());
    }
}
