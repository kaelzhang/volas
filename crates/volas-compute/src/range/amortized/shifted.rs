//! Amortized O(n) exact sliding sums for anchor-shifted kernels
//! (`dispersion`, `var`/`stddev`, `correl`, `beta`).
//!
//! While all `K` running sums stay 2-word exact, updates stay in `[Csum; K]`.
//! When a sum loses 2-word exactness (overflow or >106-bit span across rows),
//! upgrades to compressed sliding `[WideSum; K]` (rebuilt at most once per
//! anchor segment) whose `csum_words` read matches `Csum::of_rows` bit-for-bit
//! in O(1), or reports `None` when any valid row's shifted term is non-finite.

use std::ops::RangeInclusive;

use crate::accum::Csum;
use volas_core::float::{Wide, WideSum};

use super::charge;

#[derive(Clone, Copy, Default)]
struct NonFinite {
    nan: usize,
    pos_inf: usize,
    neg_inf: usize,
}

impl NonFinite {
    #[inline(always)]
    fn add(&mut self, v: f64) {
        if v.is_nan() {
            self.nan += 1;
        } else if v.is_sign_positive() {
            self.pos_inf += 1;
        } else {
            self.neg_inf += 1;
        }
    }

    #[inline(always)]
    fn sub(&mut self, v: f64) {
        if v.is_nan() {
            self.nan -= 1;
        } else if v.is_sign_positive() {
            self.pos_inf -= 1;
        } else {
            self.neg_inf -= 1;
        }
    }

    #[inline(always)]
    fn any(self) -> bool {
        (self.nan | self.pos_inf | self.neg_inf) != 0
    }

    #[inline(always)]
    fn special(self) -> f64 {
        if self.nan > 0 || (self.pos_inf > 0 && self.neg_inf > 0) {
            f64::NAN
        } else if self.pos_inf > 0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        }
    }
}

pub(crate) struct AmortizedShiftedSums<const K: usize> {
    active: bool,
    reanchored: bool,
    sums: [Csum; K],
    wide: [WideSum; K],
    nonfinite: [NonFinite; K],
}

impl<const K: usize> Default for AmortizedShiftedSums<K> {
    fn default() -> Self {
        Self {
            active: false,
            reanchored: false,
            sums: [Csum::default(); K],
            wide: std::array::from_fn(|_| WideSum::default()),
            nonfinite: [NonFinite::default(); K],
        }
    }
}

impl<const K: usize> AmortizedShiftedSums<K> {
    /// Update for row `i` covering window `range`.
    ///
    /// Returns `Some(sums)` bit-identical to `Csum::of_rows` over the window's
    /// valid rows when every shifted term is finite, or `None` when at least one
    /// valid row's shifted term is non-finite (e.g. `(x - k)²` overflowed).
    pub(crate) fn step(
        &mut self,
        anchor: bool,
        full: bool,
        range: RangeInclusive<usize>,
        leaving: Option<[f64; K]>,
        entering: Option<[f64; K]>,
        row_terms: impl Fn(usize) -> Option<[f64; K]>,
    ) -> Option<[Csum; K]> {
        self.step_ordered::<false>(anchor, full, range, leaving, entering, row_terms)
    }

    /// Like [`Self::step`], adding `entering` before subtracting `leaving` (`Order::AddDrop`).
    pub(crate) fn step_add_drop(
        &mut self,
        anchor: bool,
        full: bool,
        range: RangeInclusive<usize>,
        leaving: Option<[f64; K]>,
        entering: Option<[f64; K]>,
        row_terms: impl Fn(usize) -> Option<[f64; K]>,
    ) -> Option<[Csum; K]> {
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
    ) -> Option<[Csum; K]> {
        self.reanchored = false;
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
                self.remove_wide(old_t);
            }
            if let Some(new_t) = entering {
                self.add_wide(new_t);
            }
            if full && !self.sums.iter().all(Csum::is_exact) {
                self.reanchored = true;
                for k in 0..K {
                    if !self.sums[k].is_exact()
                        || (!self.nonfinite[k].any() && self.wide[k].word_count() == 0)
                    {
                        self.sums[k] = self.wide_csum(k);
                    }
                }
            }
            return self.read_wide();
        }
        if full && !self.sums.iter().all(Csum::is_exact) {
            return self.rebuild_wide(range, row_terms, None);
        }
        Some(self.sums)
    }

    /// Retire a valid outgoing row after reading (for `Order::AddReadDrop` kernels
    /// like `var`/`stddev` and `beta`, whose state stores the post-drop rows).
    pub(crate) fn retire(&mut self, leaving: [f64; K]) {
        for (s, t) in self.sums.iter_mut().zip(leaving) {
            s.sub(t);
        }
        if self.active {
            self.remove_wide(leaving);
        }
    }

    /// Current per-component sums (used for warmup / initial states where no
    /// non-anchor re-summation occurred).
    #[inline]
    pub(crate) fn state_sums(&self) -> [Csum; K] {
        self.sums
    }

    /// Publication sums matching `Slide::write_state` bit-for-bit at terminal
    /// and checkpoint rows (invoked only inside `states.record`, never on bulk rows).
    #[inline]
    pub(crate) fn publish_sums(
        &self,
        range: RangeInclusive<usize>,
        retired: Option<[f64; K]>,
        row_terms: impl Fn(usize) -> Option<[f64; K]>,
    ) -> [Csum; K] {
        if !self.reanchored {
            return self.sums;
        }
        self.publish_reanchored(range, retired, row_terms)
    }

    #[cold]
    #[inline(never)]
    fn publish_reanchored(
        &self,
        range: RangeInclusive<usize>,
        retired: Option<[f64; K]>,
        row_terms: impl Fn(usize) -> Option<[f64; K]>,
    ) -> [Csum; K] {
        let mut sums = Csum::of_rows(range.filter_map(&row_terms));
        if let Some(old_t) = retired {
            for (s, t) in sums.iter_mut().zip(old_t) {
                s.sub(t);
            }
        }
        sums
    }

    #[inline]
    fn wide_csum(&self, k: usize) -> Csum {
        if self.nonfinite[k].any() {
            Csum::from_parts(self.nonfinite[k].special(), 0.0, false)
        } else {
            let (hi, lo, exact) = self.wide[k].csum_words();
            Csum::from_parts(hi, lo, exact)
        }
    }

    fn reanchor(
        &mut self,
        range: RangeInclusive<usize>,
        row_terms: impl Fn(usize) -> Option<[f64; K]>,
    ) -> Option<[Csum; K]> {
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
        if sums.iter().all(Csum::is_exact) {
            self.active = false;
            self.sums = sums;
            return Some(sums);
        }
        self.rebuild_wide(range, row_terms, Some(sums))
    }

    #[cold]
    #[inline(never)]
    fn rebuild_wide(
        &mut self,
        range: RangeInclusive<usize>,
        row_terms: impl Fn(usize) -> Option<[f64; K]>,
        fast_sums: Option<[Csum; K]>,
    ) -> Option<[Csum; K]> {
        for w in &mut self.wide {
            *w = WideSum::default();
        }
        self.nonfinite = [NonFinite::default(); K];
        let mut fast = fast_sums.unwrap_or([Csum::default(); K]);
        let need_fast = fast_sums.is_none();
        let mut visited = 0usize;
        for j in range {
            visited += 1;
            if let Some(t) = row_terms(j) {
                if need_fast {
                    for (s, x) in fast.iter_mut().zip(t) {
                        s.add(x);
                    }
                }
                self.add_wide(t);
            }
        }
        charge(visited);
        for w in &mut self.wide {
            w.compress();
        }
        self.active = true;
        self.sums = std::array::from_fn(|k| {
            if fast[k].is_exact() { fast[k] } else { self.wide_csum(k) }
        });
        self.read_wide()
    }

    #[inline(always)]
    fn add_wide(&mut self, t: [f64; K]) {
        for (k, &v) in t.iter().enumerate() {
            if v.is_finite() {
                self.wide[k].add_bounded(Wide::of(v));
            } else {
                self.nonfinite[k].add(v);
            }
        }
    }

    #[inline(always)]
    fn remove_wide(&mut self, t: [f64; K]) {
        for (k, &v) in t.iter().enumerate() {
            if v.is_finite() {
                self.wide[k].add_bounded(Wide::of(-v));
            } else {
                self.nonfinite[k].sub(v);
            }
        }
    }

    #[inline]
    fn read_wide(&self) -> Option<[Csum; K]> {
        if self.nonfinite.iter().any(|nf| nf.any()) {
            return None;
        }
        Some(self.sums)
    }
}
