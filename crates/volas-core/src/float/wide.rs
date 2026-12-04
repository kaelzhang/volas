//! Compression and bounded-word reads for sliding [`WideSum`] expansions.

use super::{
    Partials, Wide, WideSum, expansion_power, grow_product, grow_wide, normalized_wide_words,
    quotient_at_midpoint, quotient_estimate, shift_i64, two_sum,
};

/// Compress whenever a sliding `WideSum` accumulates more than this many words.
/// A non-overlapping expansion of f64 products spans at most ~82 words across
/// `[-2148, 2046]`, so compressing at 96 keeps every operation O(1) amortized.
const COMPRESS_THRESHOLD: usize = 96;

/// Number of top non-overlapping words combined by bounded O(1) reads.
const TOP_WORDS: usize = 4;

impl WideSum {
    /// Compress overlapping words into strictly increasing, non-overlapping
    /// order without changing the exact sum.
    pub fn compress(&mut self) {
        if self.0.len() <= 1 {
            return;
        }
        let mut sorted: Vec<Wide> = self.0.iter().copied().collect();
        sorted.sort_unstable_by(|a, b| {
            a.power
                .cmp(&b.power)
                .then_with(|| a.significand.abs().total_cmp(&b.significand.abs()))
        });
        // Top-down pass: merge overlapping neighbours from largest to smallest.
        let mut down: Vec<Wide> = Vec::with_capacity(sorted.len());
        let mut q = sorted[sorted.len() - 1];
        for &w in sorted[..sorted.len() - 1].iter().rev() {
            if q.is_zero() {
                q = w;
                continue;
            }
            if q.power.saturating_sub(w.power) > 54 {
                down.push(q);
                q = w;
            } else {
                let (hi, lo) = two_sum(q.significand, w.at(q.power));
                if lo != 0.0 {
                    down.push(Wide::with_power(hi, q.power));
                    q = Wide::with_power(lo, q.power);
                } else {
                    q = Wide::with_power(hi, q.power);
                }
            }
        }
        if !q.is_zero() {
            down.push(q);
        }
        // Bottom-up pass: rebuild ascending non-overlapping words.
        self.0.clear();
        if down.is_empty() {
            return;
        }
        let mut q = down[down.len() - 1];
        for &w in down[..down.len() - 1].iter().rev() {
            if w.power.saturating_sub(q.power) > 54 {
                self.0.push(q);
                q = w;
            } else {
                let (hi, lo) = two_sum(w.significand, q.at(w.power));
                if lo != 0.0 {
                    self.0.push(Wide::with_power(lo, w.power));
                }
                q = Wide::with_power(hi, w.power);
            }
        }
        if !q.is_zero() {
            self.0.push(q);
        }
    }

    #[inline(always)]
    fn maybe_compress(&mut self) {
        if self.0.len() > COMPRESS_THRESHOLD {
            self.compress();
        }
    }

    /// Add `value` and compress if the expansion grew past the bounded threshold.
    #[inline]
    pub fn add_bounded(&mut self, value: Wide) {
        grow_wide(&mut self.0, value);
        self.maybe_compress();
    }

    /// Add exact product `a * b` and compress if needed.
    #[inline]
    pub fn add_float_product_bounded(&mut self, a: Wide, b: Wide) {
        grow_product(&mut self.0, a, b);
        self.maybe_compress();
    }

    /// Add `sign * other` (`sign` is `+1.0` or `-1.0`) without `mul_add` overhead,
    /// compressing if needed.
    pub fn add_signed_sum(&mut self, other: &Self, sign: f64) {
        for &word in &*other.0 {
            grow_wide(&mut self.0, Wide::with_power(word.significand * sign, word.power));
        }
        self.maybe_compress();
    }

    /// Add `factor * other` and compress if needed.
    pub fn add_scaled_bounded(&mut self, other: &Self, factor: f64) {
        self.add_scaled(other, factor);
        self.maybe_compress();
    }

    /// Correctly rounded top `Wide` value of the expansion (normalized significand + power).
    pub fn rounded_wide(&self) -> Wide {
        if self.0.is_empty() {
            return Wide::of(0.0);
        }
        let power = expansion_power(&self.0);
        let (hi, _) = normalized_wide_words(&self.0, power);
        Wide::with_power(hi, power)
    }

    /// Correctly rounded `f64` sum of the expansion without cloning.
    pub fn rounded_value(&self) -> f64 {
        self.csum_words().0
    }

    /// Canonical `(hi, lo, exact)` words matching [`super::Exact::words`] without cloning.
    pub fn csum_words(&self) -> (f64, f64, bool) {
        super::wide_csum_words(&self.0)
    }

    /// Canonical `(hi, lo)` words expressed in binary units `2^shift_exp`,
    /// preserving both words even when the unscaled sum exceeds `f64::MAX` or
    /// when a residual sits more than 1022 bits below the top word yet fits as a
    /// subnormal at `shift_exp`.
    pub fn shifted_csum_words(&self, shift_exp: i32) -> (f64, f64) {
        if self.0.is_empty() {
            return (0.0, 0.0);
        }
        let power = expansion_power(&self.0);
        let (hi, lo) = normalized_wide_words(&self.0, power);
        let delta = power.saturating_sub(i64::from(shift_exp));
        let hi_val = shift_i64(hi, delta);
        if !hi_val.is_finite() {
            return (hi_val, 0.0);
        }
        if self.0.first().is_some_and(|w| power.saturating_sub(w.power) > 1022) {
            return self.shifted_residual_words(hi_val, shift_exp);
        }
        (hi_val, shift_i64(lo, delta))
    }

    #[cold]
    #[inline(never)]
    fn shifted_residual_words(&self, hi_val: f64, shift_exp: i32) -> (f64, f64) {
        let mut rem = self.clone();
        rem.add_bounded(Wide::new(-hi_val, shift_exp));
        let (rem_hi, rem_power) = rem.rounded_wide().parts();
        let mut lo_val = shift_i64(rem_hi, rem_power.saturating_sub(i64::from(shift_exp)));
        if hi_val + lo_val != hi_val {
            lo_val = f64::from_bits(lo_val.to_bits() - 1);
        }
        (hi_val, lo_val)
    }

    /// Exact correctly-rounded quotient `self / divisor` without cloning `self`.
    /// When the expansion has more than 4 non-overlapping words, combines at most
    /// 4 words (top 3 plus a tail sticky bit) — mathematically identical to dividing
    /// the full expansion because `q_mid * divisor` spans at most 107 bits.
    #[cold]
    #[inline(never)]
    pub fn divided_by_wide(&self, divisor: Wide) -> f64 {
        if !divisor.significand.is_finite() || divisor.significand <= 0.0 {
            return f64::NAN;
        }
        let terms: &[Wide] = &self.0;
        let Some(top) = terms.last() else {
            return 0.0;
        };
        if terms.len() > TOP_WORDS && is_strictly_nonoverlapping(terms) {
            let n = terms.len();
            let tail = terms[n - TOP_WORDS];
            let anchor = terms[n - 3].power.min(top.power - 120) - 60;
            let sticky = Wide::with_power(1.0_f64.copysign(tail.significand), anchor);
            let compact = [sticky, terms[n - 3], terms[n - 2], terms[n - 1]];
            return divide_slices(&compact, &[divisor]);
        }
        divide_slices(terms, &[divisor])
    }

    /// Exact correctly-rounded quotient `self / divisor` for a positive `WideSum`
    /// divisor, returning `None` when `divisor <= 0`. Does not clone either expansion.
    #[cold]
    #[inline(never)]
    pub fn divided_by_exact_ref(&self, divisor: &Self) -> Option<f64> {
        let div_buf;
        let div_terms: &[Wide] = if divisor.0.len() > 1 && !is_strictly_nonoverlapping(&divisor.0) {
            div_buf = compressed_copy(divisor);
            &div_buf.0
        } else {
            &divisor.0
        };
        if div_terms.last()?.significand <= 0.0 {
            return None;
        }
        let num_buf;
        let num_terms: &[Wide] = if self.0.len() > 1 && !is_strictly_nonoverlapping(&self.0) {
            num_buf = compressed_copy(self);
            &num_buf.0
        } else {
            &self.0
        };
        if num_terms.is_empty() {
            return Some(0.0);
        }
        Some(divide_slices(num_terms, div_terms))
    }

    /// Compute the exact comoment numerator `count * self - a * b`.
    /// When all inputs have at most 4 words (the common spike / multi-scale case),
    /// computes directly in O(1) (at most 16 products). When an input has more than
    /// 4 non-overlapping words, combines only the top 4 words first and falls back
    /// to the full compressed expansion only when cancellation exceeds the tail margin.
    pub fn comoment_numerator_bounded(&self, a: &Self, b: &Self, count: f64) -> Self {
        let len_max = self.0.len().max(a.0.len()).max(b.0.len());
        if len_max <= TOP_WORDS {
            return self.comoment_numerator(a, b, count);
        }
        if is_strictly_nonoverlapping(&self.0)
            && is_strictly_nonoverlapping(&a.0)
            && is_strictly_nonoverlapping(&b.0)
        {
            if let Some(fast) = try_bounded_comoment(&self.0, &a.0, &b.0, count) {
                return fast;
            }
        }
        self.comoment_numerator(a, b, count)
    }

    /// Compute `self.comoment_numerator_bounded` and return its rounded top `Wide`,
    /// or `Wide::of(0.0)` when the exact numerator is zero.
    pub fn comoment_wide_bounded(&self, a: &Self, b: &Self, count: f64) -> Wide {
        let mut num = self.comoment_numerator_bounded(a, b, count);
        num.ensure_nonoverlapping();
        num.rounded_wide()
    }

    /// Compress into strictly non-overlapping ascending order when needed.
    pub(super) fn ensure_nonoverlapping(&mut self) {
        if self.0.len() > 1 && !is_strictly_nonoverlapping(&self.0) {
            self.compress();
        }
    }

    /// Rigorous upper bound `w >= exact_sum(self)` for a non-negative `WideSum`,
    /// returning exact `Wide::of(0.0)` iff the exact sum is zero.
    pub(super) fn upper_bound_wide(&mut self) -> Wide {
        self.ensure_nonoverlapping();
        let Some(&top) = self.0.last() else {
            return Wide::of(0.0);
        };
        if self.0.len() == 1 {
            top
        } else {
            // Strictly non-overlapping lower words satisfy `|sum(lower)| < 2^-52 · 2^top.power
            // = ulp(top.significand) · 2^top.power`, so `top.significand.next_up()` bounds
            // the exact sum from above (and normalizes cleanly when `top.significand` carries).
            Wide::with_power(top.significand.next_up(), top.power)
        }
    }
}

fn compressed_copy(src: &WideSum) -> WideSum {
    let mut copy = src.clone();
    copy.compress();
    copy
}

/// Check whether `terms` is in strictly increasing non-overlapping order
/// (`terms[k].power - terms[k-1].power >= 53`).
fn is_strictly_nonoverlapping(terms: &[Wide]) -> bool {
    terms.windows(2).all(|w| w[1].power.saturating_sub(w[0].power) >= 53)
}

fn divide_slices(terms: &[Wide], divisor: &[Wide]) -> f64 {
    let top = terms[terms.len() - 1];
    let estimate = quotient_estimate(terms, top.power, divisor);
    let mut residual = Vec::with_capacity(terms.len() + 4);
    quotient_at_midpoint(terms, divisor, estimate, &mut residual)
}

fn top_slice(terms: &[Wide]) -> (&[Wide], Option<i64>) {
    if terms.len() <= TOP_WORDS {
        (terms, None)
    } else {
        let split = terms.len() - TOP_WORDS;
        (&terms[split..], Some(terms[split - 1].power))
    }
}

fn try_bounded_comoment(s: &[Wide], a: &[Wide], b: &[Wide], count: f64) -> Option<WideSum> {
    let (st, s_tail) = top_slice(s);
    let (at, a_tail) = top_slice(a);
    let (bt, b_tail) = top_slice(b);
    let c = Wide::of(count);
    let mut partials = Partials::<Wide>::default();
    for &w in st {
        grow_product(&mut partials, w, c);
    }
    for &lw in at {
        let neg = Wide::with_power(-lw.significand, lw.power);
        for &rw in bt {
            grow_product(&mut partials, neg, rw);
        }
    }
    let mut est = WideSum(partials);
    est.compress();
    let top_power = est.0.last()?.power;
    // Upper bound on the magnitude of every omitted tail contribution.
    let mut err_power = i64::MIN;
    if let Some(p) = s_tail {
        err_power = err_power.max(p.saturating_add(c.power).saturating_add(2));
    }
    if let (Some(ap), Some(b_top)) = (a_tail, bt.last()) {
        err_power = err_power.max(ap.saturating_add(b_top.power).saturating_add(2));
    }
    if let (Some(bp), Some(a_top)) = (b_tail, at.last()) {
        err_power = err_power.max(bp.saturating_add(a_top.power).saturating_add(2));
    }
    if let (Some(ap), Some(bp)) = (a_tail, b_tail) {
        err_power = err_power.max(ap.saturating_add(bp).saturating_add(2));
    }
    // Require > 120 bits of margin between top_power and any omitted tail term so
    // the top two words (106 bits) are unaffected; if a tie could still sit in the
    // lower bits, fall back to the exact full compressed expansion.
    if top_power.saturating_sub(err_power) >= 120
        && est.0.len() >= 2
        && est.0[est.0.len() - 2].power.saturating_sub(err_power) >= 8
    {
        return Some(est);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compress_preserves_exact_value_and_bounds_word_count() {
        let mut s = WideSum::default();
        // Repeatedly add/subtract overlapping terms across scales to force growth.
        for i in 0..200 {
            let big = Wide::new(1.0 + (i % 7) as f64 * f64::EPSILON, 100);
            let small = Wide::new(1.0 + (i % 5) as f64 * 0.125, i % 40);
            s.add_bounded(big);
            s.add_bounded(small);
            if i >= 10 {
                let old_big = Wide::new(1.0 + ((i - 10) % 7) as f64 * f64::EPSILON, 100);
                s.add_bounded(Wide::with_power(-old_big.significand, old_big.power));
            }
        }
        let before = s.clone().divided_by(Wide::of(1.0));
        s.compress();
        assert!(s.word_count() <= 16, "compressed to {}", s.word_count());
        assert_eq!(s.divided_by_wide(Wide::of(1.0)).to_bits(), before.to_bits());
        assert_eq!(s.rounded_value().to_bits(), before.to_bits());
    }

    #[test]
    fn divided_by_wide_matches_full_exact_division_at_ties() {
        let mut s = WideSum::default();
        for exp in [-500, -300, -120, -53, 0] {
            s.add(Wide::new(1.0, exp));
        }
        s.compress();
        assert_eq!(s.word_count(), 5);
        assert_eq!(
            s.divided_by_wide(Wide::of(1.0)).to_bits(),
            s.clone().divided_by(Wide::of(1.0)).to_bits()
        );
        // Flip the lowest word's sign to verify the 4th-word tie-breaker.
        let mut neg_tail = WideSum::default();
        neg_tail.add(Wide::new(1.0, 0));
        neg_tail.add(Wide::new(1.0, -53));
        neg_tail.add(Wide::new(1.0, -200));
        neg_tail.add(Wide::new(1.0, -400));
        neg_tail.add(Wide::new(-1.0, -600));
        neg_tail.compress();
        assert_eq!(
            neg_tail.divided_by_wide(Wide::of(1.0)).to_bits(),
            neg_tail.clone().divided_by(Wide::of(1.0)).to_bits()
        );
        // Invalid divisor yields NaN; zero sum yields 0.0.
        assert!(s.divided_by_wide(Wide::of(0.0)).is_nan());
        assert_eq!(WideSum::default().divided_by_wide(Wide::of(3.0)), 0.0);
        assert_eq!(WideSum::default().divided_by_exact_ref(&s), Some(0.0));
        assert_eq!(s.divided_by_exact_ref(&WideSum::default()), None);
    }

    #[test]
    fn bounded_comoment_matches_full_comoment_for_multi_band_expansions() {
        let mut a = WideSum::default();
        let mut s = WideSum::default();
        let xs = [
            2.0_f64.powi(600),
            2.0_f64.powi(400),
            2.0_f64.powi(200),
            2.0_f64.powi(0),
            2.0_f64.powi(-200),
            2.0_f64.powi(-400),
        ];
        for &x in &xs {
            let w = Wide::of(x);
            a.add_bounded(w);
            s.add_float_product_bounded(w, w);
        }
        a.compress();
        s.compress();
        assert!(a.word_count() > TOP_WORDS);
        let bounded = s.comoment_wide_bounded(&a, &a, xs.len() as f64);
        let exact = s.comoment_numerator(&a, &a, xs.len() as f64).rounded_wide();
        assert_eq!(bounded.parts(), exact.parts());
    }

    #[test]
    fn csum_words_matches_exact_words_across_scales_and_ties() {
        use super::super::Exact;
        let cases: &[&[f64]] = &[
            &[],
            &[1.0, 2.0, 3.0],
            &[1e34, 1e-12, 1e34, 2e-12],
            &[1.0, f64::EPSILON * 0.5, f64::EPSILON * 0.25],
            &[f64::MIN_POSITIVE * 0.25, f64::MIN_POSITIVE * 0.5],
            &[f64::MAX, f64::MAX],
            &[1e308, 1e308, -1e308],
        ];
        for rows in cases {
            let mut ex = Exact::default();
            let mut ws = WideSum::default();
            for &x in *rows {
                ex.add(x);
                ws.add_bounded(Wide::of(x));
            }
            ws.compress();
            let (eh, el, e_exact) = ex.words();
            let (wh, wl, w_exact) = ws.csum_words();
            assert_eq!(wh.to_bits(), eh.to_bits(), "hi mismatch for {rows:?}");
            assert_eq!(wl.to_bits(), el.to_bits(), "lo mismatch for {rows:?}");
            assert_eq!(w_exact, e_exact, "exact mismatch for {rows:?}");
        }
        // Underflowing wide word rounds to zero and reports exact=false.
        let mut tiny = WideSum::default();
        tiny.add(Wide::new(1.0, -2000));
        assert_eq!(tiny.csum_words(), (0.0, 0.0, false));
        // Residual more than 1022 bits below top word is preserved in shifted_csum_words,
        // and a high+low tie nudges one ulp toward zero.
        let mut wide_res = WideSum::default();
        wide_res.add(Wide::new(1.5, 1023));
        wide_res.add(Wide::of(1.0));
        assert_eq!(wide_res.shifted_csum_words(1022), (3.0, f64::MIN_POSITIVE));
        assert_eq!(wide_res.shifted_csum_words(-1022), (f64::INFINITY, 0.0));
        // Odd hi with remainder between midpoint and half-ulp plus a deep tail triggers the 1-ulp nudge.
        let mut nudge = WideSum::default();
        nudge.add(Wide::new(1.0_f64.next_up(), 1023));
        nudge.add(Wide::new(1.0, 970));
        nudge.add(Wide::new(-1.0, 915));
        nudge.add(Wide::new(-1.0, 0));
        let (nh, nl) = nudge.shifted_csum_words(1023);
        assert_eq!(nh, 1.0_f64.next_up());
        assert_eq!(nh + nl, nh);
        assert_eq!(nl, (0.5 * f64::EPSILON).next_down());
    }

    #[test]
    fn compress_cancellation_threshold_and_fallback_edges() {
        // Empty WideSum helpers return exact zero.
        let empty = WideSum::default();
        assert_eq!(empty.rounded_wide().parts(), Wide::of(0.0).parts());
        assert_eq!(empty.shifted_csum_words(0), (0.0, 0.0));
        // Negative divisor rejected by divided_by_exact_ref.
        let mut neg = WideSum::default();
        neg.add(Wide::of(-1.0));
        assert_eq!(WideSum::of(1.0).divided_by_exact_ref(&neg), None);
        // Full cancellation inside compress() leaves empty expansion; partial cancellation skips zero q.
        let mut cancel = WideSum::default();
        cancel.0.push(Wide::of(1.0));
        cancel.0.push(Wide::of(-1.0));
        cancel.compress();
        assert_eq!(cancel.word_count(), 0);
        let mut partial = WideSum::default();
        partial.0.push(Wide::new(1.0, -200));
        partial.0.push(Wide::of(1.0));
        partial.0.push(Wide::of(-1.0));
        partial.compress();
        assert_eq!(partial.rounded_value(), 2.0_f64.powi(-200));
        // Exceed COMPRESS_THRESHOLD (>96 words) so maybe_compress triggers automatically.
        let mut wide = WideSum::default();
        for k in 0..100 {
            wide.add_bounded(Wide::new(1.0 + (k as f64) * 1e-6, -2000 + k * 40));
        }
        assert!(wide.word_count() <= COMPRESS_THRESHOLD);
        // Cancelling multi-band comoment falls back cleanly when top words cancel to zero.
        let mut a = WideSum::default();
        let mut s = WideSum::default();
        for k in 0..6 {
            let w = Wide::new(1.0, 600 - k * 200);
            a.add_bounded(w);
        }
        // Make s == a * a / 1 so count=1 gives exact 0 comoment (forces try_bounded_comoment -> None).
        s.add_product(&a, &a, 1.0);
        a.compress();
        s.compress();
        assert_eq!(s.comoment_wide_bounded(&a, &a, 1.0).parts(), Wide::of(0.0).parts());
        // Mixed word counts (one operand <= TOP_WORDS, another > TOP_WORDS) in comoment.
        let one = WideSum::of(1.0);
        let mixed_m = s.comoment_wide_bounded(&a, &one, 2.0);
        assert!(mixed_m.parts().0 != 0.0);

        // upper_bound_wide: empty, single-word exact, and multi-word strict upper bound.
        let mut ub = WideSum::default();
        assert!(ub.upper_bound_wide().is_zero());
        ub.add(Wide::new(1.5, 400));
        assert_eq!(ub.upper_bound_wide().parts(), (1.5, 400));
        ub.add(Wide::new(1.0, 200));
        assert_eq!(ub.upper_bound_wide().parts(), (1.5_f64.next_up(), 400));
    }
}
