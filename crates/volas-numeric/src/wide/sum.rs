//! Compression and bounded-word reads for sliding [`WideSum`] expansions.

use super::{
    Wide, WideSum, expansion_power, grow_product, grow_wide, grow_wide_prefix, normalized_wide_words,
    product_words, quotient_at_midpoint, quotient_estimate,
};
use crate::ieee::{shift_wide_exp, two_sum};
use crate::partials::Partials;

/// Compress whenever a sliding `WideSum` accumulates more than this many words.
/// A non-overlapping expansion of f64 products spans at most ~82 words across
/// `[-2148, 2046]`, so compressing at 96 keeps every operation O(1) amortized.
pub(super) const COMPRESS_THRESHOLD: usize = 96;

/// Number of top non-overlapping words combined by bounded O(1) reads.
pub(super) const TOP_WORDS: usize = 4;

impl WideSum {
    /// Pre-reserve the expansion used by a bounded weighted window update.
    pub fn try_weighted_window_sum() -> Result<Self, std::collections::TryReserveError> {
        let mut sum = Self::default();
        sum.try_reserve(Self::WEIGHTED_WINDOW_TERMS)?;
        Ok(sum)
    }

    /// Include one full compact input expansion before compression runs.
    pub const WEIGHTED_WINDOW_TERMS: usize = COMPRESS_THRESHOLD + 64 + 2;

    /// Round a bounded finite expansion divided by an exact positive count.
    #[cold]
    pub(crate) fn compact_mean<const TERMS: usize>(&self, count: usize) -> Wide {
        let terms = self.words_slice();
        let divisor = count as f64;
        let Some(top) = terms.last() else { return Wide::of(0.0); };
        if terms.len() == 1 {
            return Wide::new(top.significand / divisor, top.power);
        }
        let prefix = &terms[terms.len().saturating_sub(TOP_WORDS)..];
        let words = normalized_wide_words(prefix, top.power);
        let estimate = Wide::new(crate::ieee::mean_of_words(words, divisor), top.power);
        let mut residual = [Wide::default(); TERMS];
        residual[..terms.len()].copy_from_slice(terms);
        let divisor = Wide::of(divisor);
        let len = grow_compact_product(&mut residual, terms.len(), -estimate, divisor);
        let Some(&error) = residual[..len].last() else { return estimate; };
        let up = !error.is_negative();
        let (significand, power) = estimate.parts();
        let next = if up { significand.next_up() } else { significand.next_down() };
        let gap = Wide::new((significand - next) * 0.5, power);
        let len = grow_compact_product(&mut residual, len, gap, divisor);
        let past_midpoint = residual[..len].last()
            .map_or(significand.to_bits() & 1 != 0, |term| term.is_negative() != up);
        if past_midpoint { Wide::new(next, power) } else { estimate }
    }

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
    #[cold]
    #[inline]
    pub fn add_float_product_bounded(&mut self, a: Wide, b: Wide) {
        grow_product(&mut self.0, a, b);
        self.maybe_compress();
    }

    /// Add `sign * other` (`sign` is `+1.0` or `-1.0`) without `mul_add` overhead,
    /// compressing if needed.
    pub fn add_signed_sum(&mut self, other: &Self, sign: f64) {
        for &word in &*other.0 {
            grow_wide(&mut self.0, Wide::new(word.significand * sign, word.power));
        }
        self.maybe_compress();
    }

    /// Add `factor * other` and compress if needed.
    #[cold]
    pub fn add_scaled_bounded(&mut self, other: &Self, factor: f64) {
        self.add_scaled(other, factor);
        self.maybe_compress();
    }

    /// Add an exact product of two expansions, then bound retained words.
    pub(crate) fn add_product_bounded(&mut self, a: &Self, b: &Self, sign: f64) {
        self.add_product(a, b, sign);
        self.maybe_compress();
    }

    /// Correctly rounded top `Wide` value of the expansion (normalized significand + power).
    pub fn rounded_wide(&self) -> Wide {
        super::rounded_wide_words(&self.0)
    }

    /// Correctly rounded `f64` sum of the expansion without cloning.
    pub fn rounded_value(&self) -> f64 {
        self.csum_words().0
    }

    /// Canonical `(hi, lo, exact)` words matching [`crate::exact::Exact::csum_words`] without cloning.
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
        let hi_val = shift_wide_exp(hi, delta);
        if !hi_val.is_finite() {
            return (hi_val, 0.0);
        }
        if self.0.first().is_some_and(|w| power.saturating_sub(w.power) > 1022) {
            return self.shifted_residual_words(hi_val, shift_exp);
        }
        (hi_val, shift_wide_exp(lo, delta))
    }

    #[cold]
    #[inline(never)]
    fn shifted_residual_words(&self, hi_val: f64, shift_exp: i32) -> (f64, f64) {
        let mut rem = self.clone();
        rem.add_bounded(Wide::new(-hi_val, i64::from(shift_exp)));
        let (rem_hi, rem_power) = rem.rounded_wide().parts();
        let mut lo_val = shift_wide_exp(rem_hi, rem_power.saturating_sub(i64::from(shift_exp)));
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
            let sticky = Wide::new(1.0_f64.copysign(tail.significand), anchor);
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
    #[cold]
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
    #[cold]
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

    #[cold]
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
                    let err = Wide::new(1.0, ep);
                    let mut lo = est.clone();
                    lo.add(-err);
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
    pub(crate) fn ensure_nonoverlapping(&mut self) {
        self.compress();
    }

    /// Rigorous upper bound `w >= exact_sum(self)` for a non-negative `WideSum`,
    /// returning exact `Wide::of(0.0)` iff the exact sum is zero.
    pub(crate) fn upper_bound_wide(&mut self) -> Wide {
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
            Wide::new(top.significand.next_up(), top.power)
        }
    }
}

fn grow_compact_product(buffer: &mut [Wide], mut len: usize, a: Wide, b: Wide) -> usize {
    for term in product_words(a, b) {
        if !term.is_zero() {
            let (prefix, tail) = grow_wide_prefix(&mut buffer[..len], term);
            len = prefix;
            if !tail.is_zero() {
                buffer[len] = tail;
                len += 1;
            }
        }
    }
    len
}

fn compress_pass(words: &mut Partials<Wide>) {
    words.sort_unstable_by(|a, b| {
        a.power.cmp(&b.power)
            .then_with(|| a.significand.abs().total_cmp(&b.significand.abs()))
    });
    let Some(&last) = words.last() else { return; };
    // The descending pass emits at most one word per input. Its output fits
    // in the consumed suffix, so neither pass needs a second expansion.
    let mut q = last;
    let mut down = words.len();
    for i in (0..words.len() - 1).rev() {
        let w = words[i];
        if w.is_zero() { continue; }
        if q.is_zero() {
            q = w;
            continue;
        }
        let (big, small) = if q.power >= w.power { (q, w) } else { (w, q) };
        if big.power.saturating_sub(small.power) > 54 {
            down -= 1;
            words[down] = big;
            q = small;
        } else {
            let (hi, lo) = two_sum(big.significand, small.at(big.power));
            if lo != 0.0 {
                down -= 1;
                words[down] = Wide::new(hi, big.power);
                q = Wide::new(lo, big.power);
            } else {
                q = Wide::new(hi, big.power);
            }
        }
    }
    if !q.is_zero() {
        down -= 1;
        words[down] = q;
    }
    if down == words.len() {
        words.clear();
        return;
    }
    let mut q = words[down];
    let mut up = 0;
    for i in down + 1..words.len() {
        let w = words[i];
        if q.is_zero() {
            q = w;
            continue;
        }
        let (big, small) = if w.power >= q.power { (w, q) } else { (q, w) };
        if big.power.saturating_sub(small.power) > 54 {
            words[up] = small;
            up += 1;
            q = big;
        } else {
            let (hi, lo) = two_sum(big.significand, small.at(big.power));
            if lo != 0.0 {
                words[up] = Wide::new(lo, big.power);
                up += 1;
            }
            q = Wide::new(hi, big.power);
        }
    }
    if !q.is_zero() {
        words[up] = q;
        up += 1;
    }
    words.truncate(up);
}

fn compressed_copy(src: &WideSum) -> WideSum {
    let mut copy = src.clone();
    copy.compress();
    copy
}

/// Check whether every word is nonzero and `terms` is in strictly increasing
/// non-overlapping order (`terms[k].power - terms[k-1].power >= 53`).
pub(super) fn is_strictly_nonoverlapping(terms: &[Wide]) -> bool {
    terms.iter().all(|w| !w.is_zero())
        && terms.windows(2).all(|w| w[1].power.saturating_sub(w[0].power) >= 53)
}

#[cold]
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
#[cold]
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
        let neg = -lw;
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
