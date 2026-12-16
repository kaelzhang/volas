//! Compression and bounded-word reads for sliding [`WideSum`] expansions.

use super::{
    Wide, WideExpansion, WideSum, divide_partials, expansion_power, grow_product, grow_wide, grow_wide_prefix,
    normalized_wide_words, product_words, try_normalized_wide_words,
};
use crate::ieee::{shift_wide_exp, two_sum};
use crate::partials::{INLINE_ONLY, ordinary};
use crate::{SpillBudget, SpillExhausted};

/// Compress whenever a sliding `WideSum` accumulates more than this many words.
/// A non-overlapping expansion of f64 products spans at most ~82 words across
/// `[-2148, 2046]`, so compressing at 96 keeps every operation O(1) amortized.
pub(super) const COMPRESS_THRESHOLD: usize = 96;

/// Number of top non-overlapping words combined by bounded O(1) reads.
pub(super) const TOP_WORDS: usize = 4;

/// Round a bounded finite expansion divided by an exact positive count.
#[cold]
pub(crate) fn compact_mean<const TERMS: usize>(terms: &[Wide], count: usize) -> Wide {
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


impl WideSum {
    #[inline]
    pub fn add_bounded(&mut self, value: Wide) {
        ordinary(self.try_add_bounded(value))
    }

    pub fn rounded_wide(&self) -> Wide {
        ordinary(self.try_rounded_wide())
    }

    pub fn rounded_value(&self) -> f64 {
        self.csum_words().0
    }

    pub fn csum_words(&self) -> (f64, f64, bool) {
        ordinary(self.try_csum_words())
    }

    #[cold]
    pub fn divided_by_wide(&self, divisor: Wide) -> f64 {
        ordinary(self.try_divided_by_wide(divisor))
    }
}

impl WideExpansion<'_> {
    /// Compress overlapping words into strictly increasing, non-overlapping
    /// order without changing the exact sum.
    pub fn compress(&mut self) {
        let len = compress_words(&mut self.0);
        self.0.truncate(len);
    }

    #[inline(always)]
    fn maybe_compress(&mut self) {
        if self.0.len() > COMPRESS_THRESHOLD {
            self.compress();
        }
    }

    /// Add `value` and compress if the expansion grew past the bounded threshold.
    #[inline]
    pub fn try_add_bounded(&mut self, value: Wide) -> Result<(), SpillExhausted> {
        grow_wide(&mut self.0, value)?;
        self.maybe_compress();
        Ok(())
    }

    /// Add the exact product and compress if needed.
    #[cold]
    pub fn try_add_float_product_bounded(&mut self, a: Wide, b: Wide) -> Result<(), SpillExhausted> {
        grow_product(&mut self.0, a, b)?;
        self.maybe_compress();
        Ok(())
    }

    pub(crate) fn prepare_accumulation(
        &mut self, value: Wide, factor: Option<Wide>,
    ) -> Result<Option<Self>, SpillExhausted> {
        let capacity = match factor {
            Some(factor) => super::expansion::product_capacity(&mut self.0, value, factor),
            None => super::expansion::single_capacity(&mut self.0, value),
        };
        Ok(self.0.stage_growth(capacity)?.map(Self))
    }

    pub(crate) fn commit_accumulation(
        &mut self, growth: Option<Self>, value: Wide, factor: Option<Wide>,
    ) {
        if let Some(growth) = growth {
            *self = growth;
        }
        match factor {
            Some(factor) => self.try_add_float_product_bounded(value, factor),
            None => self.try_add_bounded(value),
        }.expect("prepared expansion capacity");
    }

    pub fn try_add_signed_sum(&mut self, other: &WideExpansion<'_>, sign: f64) -> Result<(), SpillExhausted> {
        for &word in &*other.0 {
            grow_wide(&mut self.0, Wide::new(word.significand * sign, word.power))?;
        }
        self.maybe_compress();
        Ok(())
    }

    pub(crate) fn try_add_product_bounded(&mut self, a: &Self, b: &Self, sign: f64) -> Result<(), SpillExhausted> {
        self.try_add_product(a, b, sign)?;
        self.maybe_compress();
        Ok(())
    }

    /// Correctly rounded top value with its extended exponent.
    pub fn try_rounded_wide(&self) -> Result<Wide, SpillExhausted> {
        super::try_rounded_wide_words(&self.0, self.budget())
    }

    /// Correctly rounded float64 value.
    pub fn try_rounded_value(&self) -> Result<f64, SpillExhausted> {
        Ok(self.try_csum_words()?.0)
    }

    pub fn try_csum_words(&self) -> Result<(f64, f64, bool), SpillExhausted> {
        super::try_wide_csum_words(&self.0, self.budget())
    }

    /// Canonical `(hi, lo)` words expressed in binary units `2^shift_exp`,
    /// preserving both words even when the unscaled sum exceeds `f64::MAX` or
    /// when a residual sits more than 1022 bits below the top word yet fits as a
    /// subnormal at `shift_exp`.
    pub(crate) fn try_shifted_csum_words(&self, shift_exp: i32) -> Result<(f64, f64), SpillExhausted> {
        if self.0.is_empty() {
            return Ok((0.0, 0.0));
        }
        let power = expansion_power(&self.0);
        let (hi, lo, _) = try_normalized_wide_words(&self.0, power, self.budget())?;
        let delta = power.saturating_sub(i64::from(shift_exp));
        let hi_val = shift_rounded(hi, lo, delta);
        if !hi_val.is_finite() {
            return Ok((hi_val, 0.0));
        }
        if self.0.first().is_some_and(|w| power.saturating_sub(w.power) > 1022) {
            return self.try_shifted_residual_words(hi_val, shift_exp);
        }
        Ok((hi_val, shift_wide_exp(lo, delta)))
    }

    #[cold]
    #[inline(never)]
    fn try_shifted_residual_words(&self, hi_val: f64, shift_exp: i32) -> Result<(f64, f64), SpillExhausted> {
        let mut rem = self.try_clone()?;
        rem.try_add_bounded(Wide::new(-hi_val, i64::from(shift_exp)))?;
        if rem.0.is_empty() {
            return Ok((hi_val, 0.0));
        }
        let rem_power = expansion_power(&rem.0);
        let (rem_hi, rem_lo, _) = try_normalized_wide_words(&rem.0, rem_power, rem.budget())?;
        let mut lo_val = shift_rounded(rem_hi, rem_lo, rem_power.saturating_sub(i64::from(shift_exp)));
        if hi_val + lo_val != hi_val {
            lo_val = f64::from_bits(lo_val.to_bits() - 1);
        }
        Ok((hi_val, lo_val))
    }

    /// Exact correctly-rounded quotient `self / divisor` without cloning `self`.
    /// When the expansion has more than 4 non-overlapping words, combines at most
    /// 4 words (top 3 plus a tail sticky bit) — mathematically identical to dividing
    /// the full expansion because `q_mid * divisor` spans at most 107 bits.
    #[cold]
    #[inline(never)]
    pub fn try_divided_by_wide(&self, divisor: Wide) -> Result<f64, SpillExhausted> {
        if !divisor.significand.is_finite() || divisor.significand <= 0.0 {
            return Ok(f64::NAN);
        }
        let terms: &[Wide] = &self.0;
        let Some(top) = terms.last() else {
            return Ok(0.0);
        };
        if terms.len() > TOP_WORDS && is_strictly_nonoverlapping(terms) {
            let n = terms.len();
            let tail = terms[n - TOP_WORDS];
            let anchor = terms[n - 3].power.min(top.power - 120) - 60;
            let sticky = Wide::new(1.0_f64.copysign(tail.significand), anchor);
            let compact = [sticky, terms[n - 3], terms[n - 2], terms[n - 1]];
            return divide_partials(&compact, &[divisor], self.budget());
        }
        divide_partials(terms, &[divisor], self.budget())
    }

    /// Divide by a positive exact expansion, compressing copies only if needed.
    #[cold]
    #[inline(never)]
    pub fn try_divided_by_exact_ref(&self, divisor: &Self) -> Result<Option<f64>, SpillExhausted> {
        let div_buf;
        let div_terms: &[Wide] = if divisor.0.len() > 1 && !is_strictly_nonoverlapping(&divisor.0) {
            div_buf = compressed_copy(divisor, self.budget())?;
            &div_buf.0
        } else {
            &divisor.0
        };
        if div_terms.last().is_none_or(|word| !word.is_finite() || word.significand <= 0.0) {
            return Ok(None);
        }
        let num_buf;
        let num_terms: &[Wide] = if self.0.len() > 1 && !is_strictly_nonoverlapping(&self.0) {
            num_buf = compressed_copy(self, self.budget())?;
            &num_buf.0
        } else {
            &self.0
        };
        if num_terms.is_empty() {
            return Ok(Some(0.0));
        }
        Ok(Some(divide_partials(num_terms, div_terms, self.budget())?))
    }

    #[cold]
    pub(crate) fn try_comoment_wide_bounded(&self, a: &Self, b: &Self, count: f64) -> Result<Wide, SpillExhausted> {
        self.certify_bounded_comoment(
            a,
            b,
            count,
            |x| x.try_rounded_wide(),
            |x, y| x.parts().0.to_bits() == y.parts().0.to_bits() && x.parts().1 == y.parts().1,
        )
    }

    #[cold]
    fn certify_bounded_comoment<T: Copy>(
        &self,
        a: &Self,
        b: &Self,
        count: f64,
        read: impl Fn(&WideExpansion<'_>) -> Result<T, SpillExhausted>,
        same: impl Fn(T, T) -> bool,
    ) -> Result<T, SpillExhausted> {
        let len_max = self.0.len().max(a.0.len()).max(b.0.len());
        if len_max > TOP_WORDS
            && is_strictly_nonoverlapping(&self.0)
            && is_strictly_nonoverlapping(&a.0)
            && is_strictly_nonoverlapping(&b.0)
        {
            if let Some((est, err_power)) = bounded_comoment_interval(&self.0, &a.0, &b.0, count, self.budget())? {
                let Some(ep) = err_power else {
                    return read(&est);
                };
                let top_power = est.0[est.0.len() - 1].power;
                if top_power.saturating_sub(ep) >= 56 {
                    let err = Wide::new(1.0, ep);
                    let mut lo = est.try_clone()?;
                    lo.try_add(-err)?;
                    lo.compress();
                    let mut hi = est;
                    hi.try_add(err)?;
                    hi.compress();
                    let r_lo = read(&lo)?;
                    let r_hi = read(&hi)?;
                    if same(r_lo, r_hi) {
                        return Ok(r_lo);
                    }
                }
            }
        }
        let mut exact = self.try_comoment_numerator(a, b, count)?;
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

/// Single-round `(hi + lo) * 2^power` through `try_wide_csum_words` (which owns
/// subnormal single-rounding via `shift_wide_exp_rounded`), using only 2 inline words.
#[inline]
fn shift_rounded(hi: f64, lo: f64, power: i64) -> f64 {
    if hi == 0.0 || !hi.is_finite() || lo == 0.0 {
        return shift_wide_exp(hi, power);
    }
    ordinary(super::try_wide_csum_words(
        &[Wide::new(lo, power), Wide::new(hi, power)],
        &INLINE_ONLY,
    ))
    .0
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

pub(crate) fn compress_words(mut words: &mut [Wide]) -> usize {
    while !is_strictly_nonoverlapping(words) {
        let len = compress_pass(words);
        words = &mut words[..len];
    }
    words.len()
}

fn compress_pass(words: &mut [Wide]) -> usize {
    words.sort_unstable_by(|a, b| {
        a.power.cmp(&b.power)
            .then_with(|| a.significand.abs().total_cmp(&b.significand.abs()))
    });
    let Some(&last) = words.last() else { return 0; };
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
        return 0;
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
    up
}

fn compressed_copy<'a>(
    src: &WideExpansion<'_>, budget: &'a SpillBudget,
) -> Result<WideExpansion<'a>, SpillExhausted> {
    let mut copy = WideExpansion(src.0.try_clone_in(budget)?);
    copy.compress();
    Ok(copy)
}

/// Check whether every word is nonzero and `terms` is in strictly increasing
/// non-overlapping order (`terms[k].power - terms[k-1].power >= 53`).
pub(super) fn is_strictly_nonoverlapping(terms: &[Wide]) -> bool {
    terms.iter().all(|w| !w.is_zero())
        && terms.windows(2).all(|w| w[1].power.saturating_sub(w[0].power) >= 53)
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
fn bounded_comoment_interval<'a>(
    s: &[Wide],
    a: &[Wide],
    b: &[Wide],
    count: f64,
    budget: &'a SpillBudget,
) -> Result<Option<(WideExpansion<'a>, Option<i64>)>, SpillExhausted> {
    let (st, s_tail) = top_slice(s);
    let (at, a_tail) = top_slice(a);
    let (bt, b_tail) = top_slice(b);
    let c = Wide::of(count);
    let mut partials = crate::partials::Partials::new(budget);
    for &w in st {
        grow_product(&mut partials, w, c)?;
    }
    for &lw in at {
        let neg = -lw;
        for &rw in bt {
            grow_product(&mut partials, neg, rw)?;
        }
    }
    let mut est = WideExpansion(partials);
    est.compress();
    if est.is_empty() {
        return Ok(None);
    }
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
    Ok(Some((est, max_term.map(|m| m.saturating_add(4)))))
}
