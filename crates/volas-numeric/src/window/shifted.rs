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
pub(super) struct NonFinite {
    nan: usize,
    pos_inf: usize,
    neg_inf: usize,
}

impl NonFinite {
    #[inline(always)]
    pub(super) fn add(&mut self, v: f64) {
        if v.is_nan() {
            self.nan += 1;
        } else if v.is_sign_positive() {
            self.pos_inf += 1;
        } else {
            self.neg_inf += 1;
        }
    }

    #[inline(always)]
    pub(super) fn sub(&mut self, v: f64) {
        if v.is_nan() {
            self.nan -= 1;
        } else if v.is_sign_positive() {
            self.pos_inf -= 1;
        } else {
            self.neg_inf -= 1;
        }
    }

    #[cfg(test)]
    pub(super) fn counts(self) -> [usize; 3] {
        [self.nan, self.pos_inf, self.neg_inf]
    }

    #[inline(always)]
    pub(super) fn any(self) -> bool {
        (self.nan | self.pos_inf | self.neg_inf) != 0
    }

    #[inline(always)]
    pub(super) fn special(self) -> f64 {
        if self.nan > 0 || (self.pos_inf > 0 && self.neg_inf > 0) {
            f64::NAN
        } else if self.pos_inf > 0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        }
    }
}

pub struct SlidingShiftedSums<'a, const K: usize> {
    budget: Option<&'a SpillBudget>,
    active: bool,
    sums: [Csum; K],
    wide: [WideExpansion<'a>; K],
    nonfinite: [NonFinite; K],
}

impl<const K: usize> Default for SlidingShiftedSums<'_, K> {
    fn default() -> Self {
        Self::with_budget(None)
    }
}

impl<'a, const K: usize> SlidingShiftedSums<'a, K> {
    pub fn with_budget(budget: Option<&'a SpillBudget>) -> Self {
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
        if ADD_FIRST {
            if let Some(new_t) = entering {
                for (s, t) in self.sums.iter_mut().zip(new_t) {
                    s.add(t);
                }
            }
            if let Some(old_t) = leaving {
                for (s, t) in self.sums.iter_mut().zip(old_t) {
                    s.sub(t);
                }
            }
        } else {
            if let Some(old_t) = leaving {
                for (s, t) in self.sums.iter_mut().zip(old_t) {
                    s.sub(t);
                }
            }
            if let Some(new_t) = entering {
                for (s, t) in self.sums.iter_mut().zip(new_t) {
                    s.add(t);
                }
            }
        }
        if self.active {
            charge(1);
            if let Some(old_t) = leaving {
                self.remove_wide(old_t)?;
            }
            if let Some(new_t) = entering {
                self.add_wide(new_t)?;
            }
            if !self.sums.iter().all(Csum::is_exact) {
                for k in 0..K {
                    self.sums[k] = self.try_wide_csum(k)?;
                }
            }
            return Ok(self.read_wide());
        }
        if full && !self.sums.iter().all(Csum::is_exact) {
            return self.rebuild_wide(range, row_terms);
        }
        Ok(Some(self.sums))
    }

    /// Retire a valid outgoing row after reading (for `Order::AddReadDrop` kernels
    /// when the carried state stores the post-drop rows).
    pub fn try_retire(&mut self, leaving: [f64; K]) -> Result<(), SpillExhausted> {
        for (s, t) in self.sums.iter_mut().zip(leaving) {
            s.sub(t);
        }
        if self.active {
            self.remove_wide(leaving)?;
            if !self.sums.iter().all(Csum::is_exact) {
                for k in 0..K {
                    self.sums[k] = self.try_wide_csum(k)?;
                }
            }
        }
        Ok(())
    }

    /// Current per-component sums for O(1) checkpoint and terminal state publication.
    #[inline]
    pub fn state_sums(&self) -> [Csum; K] {
        self.sums
    }

    #[inline]
    fn try_wide_csum(&self, k: usize) -> Result<Csum, SpillExhausted> {
        if self.nonfinite[k].any() {
            Ok(Csum::from_parts(self.nonfinite[k].special(), 0.0, false))
        } else {
            let (hi, lo, exact) = self.wide[k].try_csum_words()?;
            Ok(Csum::from_parts(hi, lo, exact))
        }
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

    #[inline(always)]
    fn add_wide(&mut self, t: [f64; K]) -> Result<(), SpillExhausted> {
        for (k, &v) in t.iter().enumerate() {
            if v.is_finite() {
                self.wide[k].try_add_bounded(Wide::of(v))?;
            } else {
                self.nonfinite[k].add(v);
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn remove_wide(&mut self, t: [f64; K]) -> Result<(), SpillExhausted> {
        for (k, &v) in t.iter().enumerate() {
            if v.is_finite() {
                self.wide[k].try_add_bounded(Wide::of(-v))?;
            } else {
                self.nonfinite[k].sub(v);
            }
        }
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
