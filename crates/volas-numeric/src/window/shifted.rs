//! Amortized O(n) exact sliding sums for anchor-shifted kernels
//! for centred statistical moments.
//!
//! While all `K` running sums stay 2-word exact, updates stay in `[Csum; K]`.
//! When a sum loses 2-word exactness (overflow or >106-bit span across rows),
//! upgrades to compressed sliding `[WideSum; K]` (rebuilt at most once per
//! anchor segment) whose `csum_words` read matches `Csum::try_of_rows` bit-for-bit
//! in O(1), or reports `None` when any valid row's shifted term is non-finite.

use std::ops::RangeInclusive;

use crate::exact::Csum;
use crate::wide::{Wide, WideExpansion};
use crate::{SpillBudget, SpillExhausted};

use super::charge;

#[derive(Clone, Copy, Default)]
pub(super) struct Infinities {
    positive: usize,
    negative: usize,
}

impl Infinities {
    #[inline(always)]
    pub(super) fn account(&mut self, value: f64, entering: bool) {
        if value.is_infinite() {
            let count = if value.is_sign_positive() { &mut self.positive } else { &mut self.negative };
            if entering { *count += 1; } else { *count -= 1; }
        }
    }

    #[inline(always)]
    pub(super) fn value(self) -> Option<f64> {
        match (self.positive != 0, self.negative != 0) {
            (true, true) => Some(f64::NAN),
            (true, false) => Some(f64::INFINITY),
            (false, true) => Some(f64::NEG_INFINITY),
            (false, false) => None,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct NonFinite {
    nan: usize,
    infinities: Infinities,
}

impl NonFinite {
    #[inline(always)]
    pub(super) fn add(&mut self, value: f64) {
        if value.is_nan() { self.nan += 1; } else { self.infinities.account(value, true); }
    }

    #[inline(always)]
    pub(super) fn sub(&mut self, value: f64) {
        if value.is_nan() { self.nan -= 1; } else { self.infinities.account(value, false); }
    }

    #[cfg(test)]
    pub(super) fn counts(self) -> [usize; 3] {
        [self.nan, self.infinities.positive, self.infinities.negative]
    }

    #[inline(always)]
    pub(super) fn any(self) -> bool {
        self.nan != 0 || self.infinities.value().is_some()
    }

    #[inline(always)]
    pub(super) fn special(self) -> f64 {
        if self.nan != 0 { f64::NAN } else { self.infinities.value().unwrap_or(f64::NEG_INFINITY) }
    }
}

pub struct SlidingShiftedSums<'a, const K: usize> {
    budget: &'a SpillBudget,
    active: bool,
    sums: [Csum; K],
    wide: [WideExpansion<'a>; K],
    nonfinite: [NonFinite; K],
}

impl<'a, const K: usize> SlidingShiftedSums<'a, K> {
    pub fn with_budget(budget: &'a SpillBudget) -> Self {
        Self {
            budget,
            active: false,
            sums: [Csum::default(); K],
            wide: std::array::from_fn(|_| WideExpansion::with_budget(budget)),
            nonfinite: [NonFinite::default(); K],
        }
    }

    /// Update for row `i` covering window `range`.
    ///
    /// Returns `Ok(Some(sums))` bit-identical to `Csum::try_of_rows` over the window's
    /// valid rows when every shifted term is finite, or `Ok(None)` when at least one
    /// valid row's shifted term is non-finite (e.g. `(x - k)²` overflowed).
    pub fn try_step(
        &mut self,
        anchor: bool,
        full: bool,
        range: RangeInclusive<usize>,
        leaving: Option<[f64; K]>,
        entering: Option<[f64; K]>,
        row_terms: impl Fn(usize) -> Option<[f64; K]>,
    ) -> Result<Option<[Csum; K]>, SpillExhausted> {
        self.step_ordered::<false>(anchor, full, range, leaving, entering, row_terms)
    }

    /// Like [`Self::try_step`], adding `entering` before subtracting `leaving` (`Order::AddDrop`).
    pub fn try_step_add_drop(
        &mut self,
        anchor: bool,
        full: bool,
        range: RangeInclusive<usize>,
        leaving: Option<[f64; K]>,
        entering: Option<[f64; K]>,
        row_terms: impl Fn(usize) -> Option<[f64; K]>,
    ) -> Result<Option<[Csum; K]>, SpillExhausted> {
        self.step_ordered::<true>(anchor, full, range, leaving, entering, row_terms)
    }

    fn step_ordered<const ADD_FIRST: bool>(
        &mut self,
        anchor: bool,
        full: bool,
        range: RangeInclusive<usize>,
        leaving: Option<[f64; K]>,
        entering: Option<[f64; K]>,
        row_terms: impl Fn(usize) -> Option<[f64; K]>,
    ) -> Result<Option<[Csum; K]>, SpillExhausted> {
        if anchor {
            return self.reanchor(range, row_terms);
        }
        let mut sums = self.sums;
        let update = |sums: &mut [Csum; K], terms: Option<[f64; K]>, entering| {
            if let Some(terms) = terms {
                for (sum, value) in sums.iter_mut().zip(terms) {
                    if entering { sum.add(value); } else { sum.sub(value); }
                }
            }
        };
        if ADD_FIRST {
            update(&mut sums, entering, true);
            update(&mut sums, leaving, false);
        } else {
            update(&mut sums, leaving, false);
            update(&mut sums, entering, true);
        }
        if self.active {
            charge(1);
            self.update_wide(sums, leaving, entering)?;
            return Ok(self.read_wide());
        }
        if full && !sums.iter().all(Csum::is_exact) {
            return self.rebuild_wide(range, row_terms);
        }
        self.sums = sums;
        Ok(Some(sums))
    }

    /// Retire a valid outgoing row after reading an AddReadDrop window.
    pub fn try_retire(&mut self, leaving: [f64; K]) -> Result<(), SpillExhausted> {
        let mut sums = self.sums;
        for (sum, value) in sums.iter_mut().zip(leaving) {
            sum.sub(value);
        }
        if self.active {
            return self.update_wide(sums, Some(leaving), None);
        }
        self.sums = sums;
        Ok(())
    }

    /// Current per-component sums for O(1) checkpoint and terminal state publication.
    #[inline]
    pub fn state_sums(&self) -> [Csum; K] {
        self.sums
    }

    fn reanchor(
        &mut self,
        range: RangeInclusive<usize>,
        row_terms: impl Fn(usize) -> Option<[f64; K]>,
    ) -> Result<Option<[Csum; K]>, SpillExhausted> {
        let mut sums = [Csum::default(); K];
        let mut visited = 0usize;
        for j in range.clone() {
            visited += 1;
            if let Some(t) = row_terms(j) {
                for (s, x) in sums.iter_mut().zip(t) {
                    s.add(x);
                }
            }
        }
        charge(visited);
        let sums = sums.map(Csum::canonical);
        if sums.iter().all(Csum::is_exact) {
            self.active = false;
            self.wide = std::array::from_fn(|_| WideExpansion::with_budget(self.budget));
            self.nonfinite = [NonFinite::default(); K];
            self.sums = sums;
            return Ok(Some(sums));
        }
        self.rebuild_wide(range, row_terms)
    }

    #[cold]
    #[inline(never)]
    fn rebuild_wide(
        &mut self,
        range: RangeInclusive<usize>,
        row_terms: impl Fn(usize) -> Option<[f64; K]>,
    ) -> Result<Option<[Csum; K]>, SpillExhausted> {
        let mut wide: [WideExpansion<'a>; K] =
            std::array::from_fn(|_| WideExpansion::with_budget(self.budget));
        let mut nonfinite = [NonFinite::default(); K];
        let mut visited = 0usize;
        for j in range {
            visited += 1;
            if let Some(t) = row_terms(j) {
                for (k, &v) in t.iter().enumerate() {
                    if v.is_finite() {
                        wide[k].try_add_bounded(Wide::of(v))?;
                    } else {
                        nonfinite[k].add(v);
                    }
                }
            }
        }
        charge(visited);
        for w in &mut wide {
            w.compress();
        }
        let mut sums = [Csum::default(); K];
        for k in 0..K {
            sums[k] = if nonfinite[k].any() {
                Csum::from_parts(nonfinite[k].special(), 0.0, false)
            } else {
                let (hi, lo, exact) = wide[k].try_csum_words()?;
                Csum::from_parts(hi, lo, exact)
            };
        }
        self.wide = wide;
        self.nonfinite = nonfinite;
        self.active = true;
        self.sums = sums;
        Ok(self.read_wide())
    }

    fn update_wide(
        &mut self, mut sums: [Csum; K], leaving: Option<[f64; K]>, entering: Option<[f64; K]>,
    ) -> Result<(), SpillExhausted> {
        let mut wide = std::array::from_fn(|_| WideExpansion::with_budget(self.budget));
        let mut nonfinite = self.nonfinite;
        for (k, slot) in wide.iter_mut().enumerate() {
            *slot = self.wide[k].try_clone()?;
            for (terms, adding) in [(leaving, false), (entering, true)] {
                if let Some(terms) = terms {
                    let value = terms[k];
                    if value.is_finite() {
                        slot.try_add_bounded(Wide::of(if adding { value } else { -value }))?;
                    } else if adding {
                        nonfinite[k].add(value);
                    } else {
                        nonfinite[k].sub(value);
                    }
                }
            }
        }
        if !sums.iter().all(Csum::is_exact) {
            for k in 0..K {
                sums[k] = if nonfinite[k].any() {
                    Csum::from_parts(nonfinite[k].special(), 0.0, false)
                } else {
                    let (hi, lo, exact) = wide[k].try_csum_words()?;
                    Csum::from_parts(hi, lo, exact)
                };
            }
        }
        self.wide = wide;
        self.nonfinite = nonfinite;
        self.sums = sums;
        Ok(())
    }

    #[inline]
    fn read_wide(&self) -> Option<[Csum; K]> {
        if self.nonfinite.iter().any(|nf| nf.any()) {
            return None;
        }
        Some(self.sums)
    }
}
