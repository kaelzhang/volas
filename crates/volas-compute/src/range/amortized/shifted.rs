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

pub(crate) struct AmortizedShiftedSums<const K: usize> {
    active: bool,
    sums: [Csum; K],
    wide: [WideSum; K],
    nonfinite: [usize; K],
}

impl<const K: usize> Default for AmortizedShiftedSums<K> {
    fn default() -> Self {
        Self {
            active: false,
            sums: [Csum::default(); K],
            wide: std::array::from_fn(|_| WideSum::default()),
            nonfinite: [0; K],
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
        if anchor {
            return self.reanchor(range, row_terms);
        }
        if self.active {
            charge(1);
            if let Some(old_t) = leaving {
                self.remove_wide(old_t);
            }
            if let Some(new_t) = entering {
                self.add_wide(new_t);
            }
            return self.read_wide();
        }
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
        if full && !self.sums.iter().all(Csum::is_exact) {
            return self.rebuild_wide(range, row_terms);
        }
        Some(self.sums)
    }

    /// Retire a valid outgoing row after reading (for `Order::AddReadDrop` kernels
    /// like `var`/`stddev` and `beta`, whose state stores the post-drop rows).
    pub(crate) fn retire(&mut self, leaving: [f64; K]) {
        if self.active {
            self.remove_wide(leaving);
            return;
        }
        for (s, t) in self.sums.iter_mut().zip(leaving) {
            s.sub(t);
        }
    }

    /// Current per-component sums to publish into continuation state (matches
    /// `Slide::write_state` component-wise, including partially-NaN anchors).
    #[inline]
    pub(crate) fn state_sums(&self) -> [Csum; K] {
        if !self.active {
            return self.sums;
        }
        std::array::from_fn(|k| {
            if self.nonfinite[k] > 0 {
                Csum::from_parts(f64::NAN, 0.0, false)
            } else {
                let (hi, lo, exact) = self.wide[k].csum_words();
                Csum::from_parts(hi, lo, exact)
            }
        })
    }

    fn reanchor(
        &mut self,
        range: RangeInclusive<usize>,
        row_terms: impl Fn(usize) -> Option<[f64; K]>,
    ) -> Option<[Csum; K]> {
        if !self.active {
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
                self.sums = sums;
                return Some(sums);
            }
        }
        let res = self.rebuild_wide(range, row_terms);
        if let Some(sums) = res {
            if sums.iter().all(Csum::is_exact) {
                self.active = false;
                self.sums = sums;
            }
        }
        res
    }

    #[cold]
    #[inline(never)]
    fn rebuild_wide(
        &mut self,
        range: RangeInclusive<usize>,
        row_terms: impl Fn(usize) -> Option<[f64; K]>,
    ) -> Option<[Csum; K]> {
        for w in &mut self.wide {
            *w = WideSum::default();
        }
        self.nonfinite = [0; K];
        let mut visited = 0usize;
        for j in range {
            visited += 1;
            if let Some(t) = row_terms(j) {
                self.add_wide(t);
            }
        }
        charge(visited);
        for w in &mut self.wide {
            w.compress();
        }
        self.active = true;
        self.read_wide()
    }

    #[inline(always)]
    fn add_wide(&mut self, t: [f64; K]) {
        for (k, &v) in t.iter().enumerate() {
            if v.is_finite() {
                self.wide[k].add_bounded(Wide::of(v));
            } else {
                self.nonfinite[k] += 1;
            }
        }
    }

    #[inline(always)]
    fn remove_wide(&mut self, t: [f64; K]) {
        for (k, &v) in t.iter().enumerate() {
            if v.is_finite() {
                self.wide[k].add_bounded(Wide::of(-v));
            } else {
                self.nonfinite[k] -= 1;
            }
        }
    }

    #[inline]
    fn read_wide(&self) -> Option<[Csum; K]> {
        if self.nonfinite.iter().any(|&c| c > 0) {
            return None;
        }
        Some(std::array::from_fn(|k| {
            let (hi, lo, exact) = self.wide[k].csum_words();
            Csum::from_parts(hi, lo, exact)
        }))
    }
}
