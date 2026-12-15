//! Inline and heap storage shared by exact floating-point expansions.
mod budget;

use std::ops::{Deref, DerefMut};

pub use budget::{SpillBudget, SpillExhausted};
pub(crate) use budget::{BudgetRef, Charge, ordinary, try_box};

pub(crate) const INLINE: usize = 16;

#[derive(Debug)]
pub(crate) struct Partials<'a, T = f64> {
    inline: [T; INLINE],
    len: usize,
    spill: Option<Vec<T>>,
    budget: Option<BudgetRef<'a>>,
}

impl<T: Copy + Default> Default for Partials<'_, T> {
    fn default() -> Self {
        Self::new(None)
    }
}

impl<T> Deref for Partials<'_, T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        match &self.spill {
            Some(words) => words,
            None => &self.inline[..self.len],
        }
    }
}

impl<T> DerefMut for Partials<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        match &mut self.spill {
            Some(words) => words,
            None => &mut self.inline[..self.len],
        }
    }
}

impl<T: Copy> Clone for Partials<'static, T> {
    fn clone(&self) -> Self {
        ordinary(self.try_clone())
    }
}

impl<T> Drop for Partials<'_, T> {
    fn drop(&mut self) {
        if let (Some(budget), Some(words)) = (self.budget.as_deref(), self.spill.take()) {
            let bytes = spill_bytes::<T>(words.capacity());
            drop(words);
            budget.release(bytes);
        }
    }
}

fn spill_bytes<T>(capacity: usize) -> u128 {
    capacity as u128 * size_of::<T>() as u128
}

impl<'a, T: Copy + Default> Partials<'a, T> {
    pub(crate) fn new(budget: Option<&'a SpillBudget>) -> Self {
        Self::with_budget_ref(budget.map(BudgetRef::Borrowed))
    }

    pub(crate) fn with_budget_ref(budget: Option<BudgetRef<'a>>) -> Self {
        Self { inline: [T::default(); INLINE], len: 0, spill: None, budget }
    }

    pub(crate) fn spill_bytes(&self) -> u128 {
        self.spill.as_ref().map_or(0, |words| spill_bytes::<T>(words.capacity()))
    }
}

impl<'a, T: Copy> Partials<'a, T> {
    pub(crate) fn try_clone(&self) -> Result<Self, SpillExhausted> {
        self.try_clone_with_ref(self.budget.clone())
    }

    pub(crate) fn try_clone_in<'b>(&self, budget: Option<&'b SpillBudget>) -> Result<Partials<'b, T>, SpillExhausted> {
        self.try_clone_with_ref(budget.map(BudgetRef::Borrowed))
    }

    fn try_clone_with_ref<'b>(&self, budget: Option<BudgetRef<'b>>) -> Result<Partials<'b, T>, SpillExhausted> {
        let mut copy = Partials { inline: self.inline, len: self.len, spill: None, budget };
        if let Some(words) = &self.spill {
            let mut spill = copy.allocate(words.len())?;
            spill.extend_from_slice(words);
            copy.spill = Some(spill);
        }
        Ok(copy)
    }

    pub(crate) fn budget(&self) -> Option<&SpillBudget> {
        self.budget.as_deref()
    }

    pub(crate) fn budget_ref(&self) -> Option<BudgetRef<'a>> {
        self.budget.clone()
    }

    fn allocate(&self, capacity: usize) -> Result<Vec<T>, SpillExhausted> {
        let mut words = Vec::new();
        let bytes = spill_bytes::<T>(capacity);
        if let Some(budget) = self.budget.as_deref() {
            budget.charge(bytes)?;
        }
        if words.try_reserve_exact(capacity).is_err() {
            if let Some(budget) = self.budget.as_deref() {
                budget.release(bytes);
            }
            return Err(SpillExhausted);
        }
        // The standard Vec allocator reports the requested capacity for
        // try_reserve_exact. Also handle any excess before publishing the buffer.
        if let Some(budget) = self.budget.as_deref() {
            let extra = spill_bytes::<T>(words.capacity()).saturating_sub(bytes);
            if let Err(error) = budget.charge(extra) {
                drop(words);
                budget.release(bytes);
                return Err(error);
            }
        }
        Ok(words)
    }

    pub(crate) fn capacity(&self) -> usize {
        self.spill.as_ref().map_or(INLINE, Vec::capacity)
    }

    /// Stage only an allocation this update actually needs, keeping the
    /// current words and their capacity charged until the caller commits.
    pub(crate) fn stage_growth(&self, len: usize) -> Result<Option<Self>, SpillExhausted> {
        if len <= self.capacity() { return Ok(None); }
        let capacity = Self::growth_capacity(len)?;
        let mut words = self.allocate(capacity)?;
        words.extend_from_slice(self);
        Ok(Some(Self { inline: self.inline, len: self.len, spill: Some(words), budget: self.budget.clone() }))
    }

    fn growth_capacity(len: usize) -> Result<usize, SpillExhausted> {
        Ok(len.checked_next_power_of_two().ok_or(SpillExhausted)?.max(INLINE * 2))
    }

    pub(crate) fn try_grow_to(&mut self, len: usize) -> Result<(), SpillExhausted> {
        if len <= self.capacity() {
            return Ok(());
        }
        self.try_reserve(Self::growth_capacity(len)?)
    }

    pub(crate) fn try_reserve(&mut self, capacity: usize) -> Result<(), SpillExhausted> {
        if capacity <= self.capacity() {
            return Ok(());
        }
        if self.budget.is_none() {
            if let Some(words) = &mut self.spill {
                return words.try_reserve_exact(capacity - words.len()).map_err(|_| SpillExhausted);
            }
        }
        let mut words = self.allocate(capacity)?;
        words.extend_from_slice(self);
        if let Some(old) = self.spill.replace(words) {
            let bytes = spill_bytes::<T>(old.capacity());
            drop(old);
            if let Some(budget) = self.budget.as_deref() {
                budget.release(bytes);
            }
        }
        Ok(())
    }

    pub(crate) fn try_replace(&mut self, values: &[T]) -> Result<(), SpillExhausted> {
        self.try_grow_to(values.len())?;
        self.clear();
        if let Some(words) = &mut self.spill {
            words.extend_from_slice(values);
        } else {
            self.inline[..values.len()].copy_from_slice(values);
        }
        self.len = values.len();
        Ok(())
    }

    #[inline]
    pub(crate) fn push_reserved(&mut self, x: T) {
        if let Some(words) = &mut self.spill {
            words.push(x);
        } else {
            self.inline[self.len] = x;
        }
        self.len += 1;
    }

    #[inline]
    pub(crate) fn truncate(&mut self, len: usize) {
        if let Some(words) = &mut self.spill {
            words.truncate(len);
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

impl<T: Copy> Partials<'static, T> {
    #[inline]
    pub(crate) fn push(&mut self, x: T) {
        ordinary(self.try_grow_to(self.len + 1));
        self.push_reserved(x);
    }
}

pub(crate) enum NativeGrowth {
    Finite { retained: usize, tail: f64 },
    Overflow { current: usize, x: f64, y: f64 },
}

#[inline]
pub(crate) fn grow_native(
    partials: &mut [f64],
    mut x: f64,
    mut retain: impl FnMut(&mut [f64], usize, f64) -> Result<(), SpillExhausted>,
) -> Result<NativeGrowth, SpillExhausted> {
    let mut i = 0;
    for j in 0..partials.len() {
        let mut y = partials[j];
        if x.abs() < y.abs() {
            std::mem::swap(&mut x, &mut y);
        }
        let hi = x + y;
        if !hi.is_finite() {
            return Ok(NativeGrowth::Overflow { current: j, x, y });
        }
        let lo = y - (hi - x);
        if lo != 0.0 {
            retain(partials, i, lo)?;
            i += 1;
        }
        x = hi;
    }
    Ok(NativeGrowth::Finite { retained: i, tail: x })
}

/// Add a finite `f64` to a native expansion. Returns `Ok(false)` without modifying
/// `partials` if the sum would overflow `f64`.
pub(crate) fn try_add_native(
    partials: &mut Partials<'_, f64>,
    x: f64,
) -> Result<bool, SpillExhausted> {
    // An expansion is nonoverlapping, so twice the largest magnitude
    // bounds all its words. Preview where a sum or storage may overflow.
    let needs_preview = partials.len() == partials.capacity()
        || x.abs() > f64::MAX / 4.0
        || partials
            .last()
            .is_some_and(|word| word.abs() > f64::MAX / 4.0);
    if needs_preview {
        match grow_native(partials, x, |_, _, _| Ok(()))? {
            NativeGrowth::Finite { retained, .. } => partials.try_grow_to(retained + 1)?,
            NativeGrowth::Overflow { .. } => return Ok(false),
        }
    }
    let NativeGrowth::Finite { retained, tail } =
        grow_native(partials, x, |words, index, term| {
            words[index] = term;
            Ok(())
        })?
    else {
        unreachable!("native sum fits before updating the expansion");
    };
    partials.truncate(retained);
    partials.push_reserved(tail);
    Ok(true)
}

/// `fsum`'s final rounding of the expansion `p` (round-half-even included):
/// `(hi, n, lo)` with `sum(p) = hi + lo + sum(p[..n])` exactly and `hi` the
/// correctly rounded sum.
pub(crate) fn round_native(p: &[f64]) -> (f64, usize, f64) {
    let Some((&top, below)) = p.split_last() else {
        return (0.0, 0, 0.0);
    };
    let mut n = below.len();
    let mut hi = top;
    let mut lo = 0.0;
    while n > 0 {
        let x = hi;
        n -= 1;
        let y = p[n];
        hi = x + y;
        lo = y - (hi - x);
        if lo != 0.0 {
            break;
        }
    }
    // Half-even fix-up: a tie in the last add that the lower words break.
    if n > 0 && ((lo < 0.0 && p[n - 1] < 0.0) || (lo > 0.0 && p[n - 1] > 0.0)) {
        let y = lo * 2.0;
        let x = hi + y;
        if y == x - hi {
            hi = x;
            lo -= y;
        }
    }
    (hi, n, lo)
}

/// Canonical `(hi, lo, exact)` words of a finite native expansion.
pub(crate) fn try_narrow_words(
    partials: &[f64],
    budget: Option<&SpillBudget>,
) -> Result<(f64, f64, bool), SpillExhausted> {
    let (hi, n, rest) = round_native(partials);
    let mut r = Partials::new(budget);
    for &w in partials[..n].iter().chain([&rest]) {
        let grown = try_add_native(&mut r, w)?;
        debug_assert!(grown, "residual of a finite native expansion fits in f64");
    }
    let (mut lo, ..) = round_native(&r);
    let grown = try_add_native(&mut r, -lo)?;
    debug_assert!(grown, "subtracting rounded residual fits in f64");
    let exact = r.iter().all(|&w| w == 0.0);
    if hi + lo != hi {
        lo = f64::from_bits(lo.to_bits() - 1); // one ulp toward zero
    }
    Ok((hi, lo, exact))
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

    #[test]
    fn try_reserve_with_shared_budget_charges_and_releases_on_drop() {
        let tight = std::sync::Arc::new(SpillBudget::new((INLINE * size_of::<f64>()) as u128));
        let mut refused: Partials<'static, f64> =
            Partials::with_budget_ref(Some(BudgetRef::Shared(std::sync::Arc::clone(&tight))));
        refused.push(1.0);
        assert_eq!(refused.try_reserve(INLINE + 1), Err(SpillExhausted));
        assert_eq!(tight.live_bytes(), 0);
        drop(refused);
        assert_eq!(tight.live_bytes(), 0);

        let budget = std::sync::Arc::new(SpillBudget::new(1024 * 1024));
        {
            let mut words: Partials<'static, f64> =
                Partials::with_budget_ref(Some(BudgetRef::Shared(std::sync::Arc::clone(&budget))));
            words.push(-0.0_f64);
            words.try_reserve(INLINE + 1).unwrap();
            let first_live = budget.live_bytes();
            assert!(first_live >= ((INLINE + 1) * size_of::<f64>()) as u128);
            words.try_reserve(INLINE * 3).unwrap();
            let second_live = budget.live_bytes();
            assert!(second_live >= (INLINE * 3 * size_of::<f64>()) as u128);
            assert_eq!(words[0].to_bits(), (-0.0_f64).to_bits());
        }
        assert_eq!(budget.live_bytes(), 0);
    }
}
