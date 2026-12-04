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
        while !is_strictly_nonoverlapping(&self.0) {
            compress_pass(&mut self.0);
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

    /// Compute `count * self - a * b` and return its exact rounded top `Wide`,
    /// or `Wide::of(0.0)` when the exact numerator is zero.
    pub fn comoment_wide_bounded(&self, a: &Self, b: &Self, count: f64) -> Wide {
        self.certify_bounded_comoment(
            a,
            b,
            count,
            Self::rounded_wide,
            |x, y| x.parts().0.to_bits() == y.parts().0.to_bits() && x.parts().1 == y.parts().1,
        )
    }

    /// Compute the exact correctly-rounded `f64` quotient `(count * self - a * b) / divisor`.
    /// When inputs exceed 4 non-overlapping words, certifies the rounding from the top 4 words
    /// via monotone error-interval endpoints and falls back to the full exact comoment on any
    /// tie or cancellation.
    pub fn comoment_divided_by_wide(&self, a: &Self, b: &Self, count: f64, divisor: Wide) -> f64 {
        if !divisor.significand.is_finite() || divisor.significand <= 0.0 {
            return f64::NAN;
        }
        self.certify_bounded_comoment(
            a,
            b,
            count,
            |sum| sum.divided_by_wide(divisor),
            |x, y| x.to_bits() == y.to_bits(),
        )
    }

    fn certify_bounded_comoment<T: Copy>(
        &self,
        a: &Self,
        b: &Self,
        count: f64,
        read: impl Fn(&Self) -> T,
        same: impl Fn(T, T) -> bool,
    ) -> T {
        let len_max = self.0.len().max(a.0.len()).max(b.0.len());
        if len_max > TOP_WORDS
            && is_strictly_nonoverlapping(&self.0)
            && is_strictly_nonoverlapping(&a.0)
            && is_strictly_nonoverlapping(&b.0)
        {
            if let Some((est, err_power)) = bounded_comoment_interval(&self.0, &a.0, &b.0, count) {
                let Some(ep) = err_power else {
                    return read(&est);
                };
                let top_power = est.0[est.0.len() - 1].power;
                if top_power.saturating_sub(ep) >= 56 {
                    let err = Wide::with_power(1.0, ep);
                    let mut lo = est.clone();
                    lo.add(err.negated());
                    lo.compress();
                    let mut hi = est;
                    hi.add(err);
                    hi.compress();
                    let r_lo = read(&lo);
                    let r_hi = read(&hi);
                    if same(r_lo, r_hi) {
                        return r_lo;
                    }
                }
            }
        }
        let mut exact = self.comoment_numerator(a, b, count);
        exact.compress();
        read(&exact)
    }

    /// Compress into strictly non-overlapping ascending order when needed.
    pub(super) fn ensure_nonoverlapping(&mut self) {
        self.compress();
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

fn compress_pass(words: &mut Partials<Wide>) {
    let mut sorted: Vec<Wide> = words.iter().copied().filter(|w| !w.is_zero()).collect();
    if sorted.len() <= 1 {
        words.clear();
        for w in sorted {
            words.push(w);
        }
        return;
    }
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
        let (big, small) = if q.power >= w.power { (q, w) } else { (w, q) };
        if big.power.saturating_sub(small.power) > 54 {
            down.push(big);
            q = small;
        } else {
            let (hi, lo) = two_sum(big.significand, small.at(big.power));
            if lo != 0.0 {
                down.push(Wide::with_power(hi, big.power));
                q = Wide::with_power(lo, big.power);
            } else {
                q = Wide::with_power(hi, big.power);
            }
        }
    }
    if !q.is_zero() {
        down.push(q);
    }
    // Bottom-up pass: rebuild ascending non-overlapping words.
    words.clear();
    if down.is_empty() {
        return;
    }
    let mut q = down[down.len() - 1];
    for &w in down[..down.len() - 1].iter().rev() {
        if q.is_zero() {
            q = w;
            continue;
        }
        let (big, small) = if w.power >= q.power { (w, q) } else { (q, w) };
        if big.power.saturating_sub(small.power) > 54 {
            words.push(small);
            q = big;
        } else {
            let (hi, lo) = two_sum(big.significand, small.at(big.power));
            if lo != 0.0 {
                words.push(Wide::with_power(lo, big.power));
            }
            q = Wide::with_power(hi, big.power);
        }
    }
    if !q.is_zero() {
        words.push(q);
    }
}

fn compressed_copy(src: &WideSum) -> WideSum {
    let mut copy = src.clone();
    copy.compress();
    copy
}

/// Check whether every word is nonzero and `terms` is in strictly increasing
/// non-overlapping order (`terms[k].power - terms[k-1].power >= 53`).
fn is_strictly_nonoverlapping(terms: &[Wide]) -> bool {
    terms.iter().all(|w| !w.is_zero())
        && terms.windows(2).all(|w| w[1].power.saturating_sub(w[0].power) >= 53)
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

/// Compute the top-`TOP_WORDS` comoment estimate and a strict power-of-two upper
/// bound `2^ep > |exact - est|` on all omitted tail terms (`None` when all omitted
/// contributions are identically zero). Returns `None` if `est` cancels to zero.
fn bounded_comoment_interval(
    s: &[Wide],
    a: &[Wide],
    b: &[Wide],
    count: f64,
) -> Option<(WideSum, Option<i64>)> {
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
    est.0.last()?;
    // Each strictly non-overlapping omitted tail satisfies |rem| < 2^(tail_power + 1),
    // each top sum satisfies |top| < 2^(top_power + 1), and |c| < 2^(c.power + 1).
    // Each of the at most 4 omitted products is therefore < 2^(p1 + p2 + 2), so their
    // sum is strictly < 4 * 2^(max_term + 2) = 2^(max_term + 4).
    let mut max_term: Option<i64> = None;
    let mut include = |p: i64| {
        max_term = Some(max_term.map_or(p, |cur| cur.max(p)));
    };
    if let Some(p) = s_tail {
        include(p.saturating_add(c.power));
    }
    if let (Some(ap), Some(b_top)) = (a_tail, bt.last()) {
        include(ap.saturating_add(b_top.power));
    }
    if let (Some(bp), Some(a_top)) = (b_tail, at.last()) {
        include(bp.saturating_add(a_top.power));
    }
    if let (Some(ap), Some(bp)) = (a_tail, b_tail) {
        include(ap.saturating_add(bp));
    }
    Some((est, max_term.map(|m| m.saturating_add(4))))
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

    #[test]
    fn compress_skips_zero_accumulator_in_bottom_up_pass_preserving_ascending_order() {
        // Bottom-up pass cancels to zero before a higher word: without skipping a zero
        // accumulator, Wide(0.0, 0) is pushed after (1.0, 20), breaking ascending order.
        let mut asc_case = WideSum::default();
        for (sig, pow) in [
            (1.0, 20),
            (-1.0, 47),
            (-1.5, 98),
            (-1.5, 98),
            (-1.5, 98),
            (-1.5, 98),
            (1.0 + f64::EPSILON, 99),
            (1.0, 100),
            (1.0, 1023),
        ] {
            asc_case.0.push(Wide::new(sig, pow));
        }
        asc_case.compress();
        assert!(is_strictly_nonoverlapping(&asc_case.0), "bottom-up zero cancel broke postcondition: {:?}", &*asc_case.0);
        assert_eq!(asc_case.word_count(), 2);
        assert_eq!(asc_case.0[0].parts(), (1.0, 20));
        assert_eq!(asc_case.0[1].parts(), (1.0, 1023));
    }

    #[test]
    fn compress_does_not_inject_zero_word_that_flips_divided_by_wide_sticky_sign() {
        // Bottom-up zero between a negative lower word (-60) and 3 upper words equal to
        // q_mid * divisor where q_mid = 2 - 2^-53 and divisor = (2 - 2^-52) * 2^300:
        // a stray Wide(0.0, 0) fools a power-only non-overlap check and flips
        // divided_by_wide's sticky sign from -1 to +1, flipping the rounded quotient.
        let mut sticky_case = WideSum::default();
        for (sig, pow) in [
            (-1.0, -60),
            (-1.0, 47),
            (-1.5, 98),
            (-1.5, 98),
            (-1.5, 98),
            (-1.5, 98),
            (1.0 + f64::EPSILON, 99),
            (1.0, 100),
            (1.0, 195),
            (-1.5, 249),
            (1.0, 302),
        ] {
            sticky_case.0.push(Wide::new(sig, pow));
        }
        let divisor = Wide::new(2.0 - f64::EPSILON, 300);
        let mut exact_sticky = WideSum::default();
        for (sig, pow) in [(-1.0, -60), (1.0, 195), (-1.5, 249), (1.0, 302)] {
            exact_sticky.add(Wide::new(sig, pow));
        }
        sticky_case.compress();
        assert!(is_strictly_nonoverlapping(&sticky_case.0), "bottom-up zero slipped into non-overlap check: {:?}", &*sticky_case.0);
        assert_eq!(sticky_case.divided_by_wide(divisor).to_bits(), exact_sticky.divided_by(divisor).to_bits());
        assert_eq!(
            sticky_case.divided_by_wide(divisor).to_bits(),
            (2.0 - f64::EPSILON).to_bits()
        );
    }

    #[test]
    fn compress_eliminates_residual_overlap_after_first_pass() {
        // Single-pass compression leaves a 52-bit overlap (53 - 1 = 52 < 53).
        let overlap_words = [
            (1.0, 1),
            (-1.0000000000000036, 51),
            (-1.0, 54),
            (1.1249999999999996, 107),
            (-1.6249999999999998, 161),
            (1.5, 1199),
        ];
        let mut overlap = WideSum::default();
        for (sig, pow) in overlap_words {
            overlap.0.push(Wide::new(sig, pow));
        }
        let expected_before = overlap.clone().divided_by(Wide::new(1.0, 1199));
        overlap.compress();
        assert!(is_strictly_nonoverlapping(&overlap.0), "single-pass overlap remained after compress: {:?}", &*overlap.0);
        assert_eq!(overlap.divided_by_wide(Wide::new(1.0, 1199)).to_bits(), expected_before.to_bits());
    }

    #[test]
    fn bounded_comoment_resolves_exact_half_ulp_tie_from_omitted_tail() {
        // 5-word sxy whose top-4 comoment lands on an exact half-ULP tie (2^605 + 2^552)
        // for divisor 2^606, with the 5th word (+2^104 or -2^104) breaking the tie.
        let big_a = 2.0_f64.powi(600);
        let big_b = 2.0_f64.powi(548);
        let band_hi = 2.0_f64.powi(400);
        let band_mid = 2.0_f64.powi(300);
        let band_lo = 2.0_f64.powi(100);
        let xs = [1.0; 8].into_iter().chain([0.0; 8]).collect::<Vec<_>>();
        let ys_pos = [
            big_a, big_a, big_b, band_hi, band_mid, band_lo, 0.0, 0.0,
            -big_a, -big_a, -big_b, band_hi, band_mid, -band_lo, 0.0, 0.0,
        ];
        let ys_neg = [
            big_a, big_a, big_b, band_hi, band_mid, -band_lo, 0.0, 0.0,
            -big_a, -big_a, -big_b, band_hi, band_mid, band_lo, 0.0, 0.0,
        ];

        for (ys, expected_hex_bits) in [
            (&ys_pos, (0.5_f64.next_up()).to_bits()),
            (&ys_neg, 0.5_f64.to_bits()),
        ] {
            let (mut sx, mut sy, mut sxy) = (WideSum::default(), WideSum::default(), WideSum::default());
            for (&x, &y) in xs.iter().zip(ys.iter()) {
                let (wx, wy) = (Wide::of(x), Wide::of(y));
                sx.add_bounded(wx);
                sy.add_bounded(wy);
                sxy.add_float_product_bounded(wx, wy);
            }
            sx.compress();
            sy.compress();
            sxy.compress();
            assert_eq!(sxy.word_count(), 5);
            let divisor = Wide::new(1.0, 606);
            let exact = sxy.comoment_numerator(&sx, &sy, 16.0).divided_by_wide(divisor);
            let bounded = sxy.comoment_divided_by_wide(&sx, &sy, 16.0, divisor);
            assert_eq!(exact.to_bits(), expected_hex_bits);
            assert_eq!(bounded.to_bits(), exact.to_bits(), "bounded comoment dropped tie-breaker");

            // Same exact half-ULP tie for comoment_wide_bounded (53-bit rounding of 2^605 + 2^552 ± 2^104).
            let exact_wide = sxy.comoment_numerator(&sx, &sy, 16.0).rounded_wide();
            let bounded_wide = sxy.comoment_wide_bounded(&sx, &sy, 16.0);
            assert_eq!(bounded_wide.parts(), exact_wide.parts());
        }

        // Cover zero-error bounded path (empty operand), invalid divisor, bottom-up carry
        // swap, and zero-word filtering in compress.
        let mut five = WideSum::default();
        for exp in [-400, -300, -200, -100, 0] {
            five.add(Wide::new(1.0, exp));
        }
        five.compress();
        let single = WideSum::of(3.0);
        let empty = WideSum::default();
        assert_eq!(
            single.comoment_divided_by_wide(&empty, &five, 2.0, Wide::of(3.0)),
            2.0
        );
        assert!(single.comoment_divided_by_wide(&empty, &five, 2.0, Wide::of(0.0)).is_nan());
        assert_eq!(single.comoment_wide_bounded(&empty, &five, 2.0).parts(), (1.5, 2));
        // Non-tie 5-word division certifies directly on the fast path.
        assert_eq!(
            five.comoment_divided_by_wide(&empty, &empty, 2.0, Wide::of(2.0)).to_bits(),
            five.clone().divided_by(Wide::of(1.0)).to_bits()
        );
        // Zero-word filtering (all zeros and single nonzero alongside zero).
        let mut only_zero = WideSum::default();
        only_zero.0.push(Wide::of(0.0));
        only_zero.compress();
        assert!(only_zero.is_empty());
        let mut zero_and_one = WideSum::default();
        zero_and_one.0.push(Wide::of(0.0));
        zero_and_one.0.push(Wide::of(1.0));
        zero_and_one.compress();
        assert!(is_strictly_nonoverlapping(&zero_and_one.0));
        assert_eq!(zero_and_one.word_count(), 1);
        // Exact top-4 cancellation (s_top == a_top * b_top) returns None from
        // bounded_comoment_interval and falls back to expose the 5th word (2^-100).
        let (mut zero_a, mut zero_b, mut zero_s) = (WideSum::default(), WideSum::default(), WideSum::default());
        zero_a.add(Wide::new(1.0, 200));
        zero_a.add(Wide::new(1.0, 0));
        zero_b.add(Wide::new(1.0, 200));
        zero_b.add(Wide::new(1.0, 100));
        zero_s.add_product(&zero_a, &zero_b, 1.0);
        zero_s.add(Wide::new(1.0, -100));
        zero_s.compress();
        assert_eq!(zero_s.word_count(), 5);
        assert_eq!(zero_s.comoment_wide_bounded(&zero_a, &zero_b, 1.0).parts(), (1.0, -100));
        assert_eq!(
            zero_s.comoment_divided_by_wide(&zero_a, &zero_b, 1.0, Wide::new(1.0, -100)).to_bits(),
            1.0_f64.to_bits()
        );
        // Partial top-word cancellation leaving top_power - err_power < 56 falls back to exact.
        let mut cancel_a = WideSum::default();
        for exp in [-200, -100, 0, 100, 200] {
            cancel_a.add(Wide::new(1.0, exp));
        }
        cancel_a.compress();
        // s = a^2 with a small perturbation at 2^30 (within 56 bits of err_power ~= 2^4)
        // so top 4 words cancel down to 2^30 while err_power is ~2^4 -> falls back cleanly.
        let mut cancel_s = WideSum::default();
        cancel_s.add_product(&cancel_a, &cancel_a, 1.0);
        cancel_s.add(Wide::new(1.0, 30));
        cancel_s.compress();
        let exact_cancel = cancel_s.comoment_numerator(&cancel_a, &cancel_a, 1.0);
        assert_eq!(
            cancel_s.comoment_wide_bounded(&cancel_a, &cancel_a, 1.0).parts(),
            exact_cancel.rounded_wide().parts()
        );
        assert_eq!(
            cancel_s.comoment_divided_by_wide(&cancel_a, &cancel_a, 1.0, Wide::new(1.0, 30)).to_bits(),
            exact_cancel.divided_by_wide(Wide::new(1.0, 30)).to_bits()
        );
        // Bottom-up carry where q grows past the next w.power in `down`.
        let mut carry_swap = WideSum::default();
        for (sig, pow) in [
            (1.5, 98),
            (1.5, 98),
            (1.5, 98),
            (1.5, 98),
            (1.5, 98),
            (1.0 + f64::EPSILON, 99),
            (1.0, 100),
        ] {
            carry_swap.0.push(Wide::new(sig, pow));
        }
        let carry_exact = carry_swap.clone().divided_by(Wide::new(1.0, 100));
        carry_swap.compress();
        assert!(is_strictly_nonoverlapping(&carry_swap.0));
        assert_eq!(carry_swap.divided_by_wide(Wide::new(1.0, 100)).to_bits(), carry_exact.to_bits());
    }
}
