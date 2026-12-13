//! Centered differences, relative changes, and products of ratios.

use std::cmp::Ordering;

use crate::exact::{Center, Csum};
use crate::ieee::{BAND_LIMIT, binade, shift, two_sum};
use crate::scale::widened;
use crate::wide::{Wide, WideExpansion, WideSum};
use crate::SpillExhausted;

const INFINITE: u64 = f64::INFINITY.to_bits();

/// Exact `2 * value - (a + b)` without early halving, so a subnormal midpoint
/// residual (`ulp(0)`) never underflows to zero before scaling or ratio
/// division. Falls back to a wide expansion when intermediate arithmetic
/// leaves `f64`.
#[inline(always)]
pub fn doubled_minus_midpoint(value: f64, a: f64, b: f64) -> f64 {
    doubled_minus_midpoint_with::<false>(value, a, b)
}

/// [`doubled_minus_midpoint`] with an optional proof of finite, bounded inputs.
#[inline(always)]
pub fn doubled_minus_midpoint_with<const BOUNDED: bool>(value: f64, a: f64, b: f64) -> f64 {
    let (sum, err) = two_sum(a, b);
    let doubled = (2.0 * value - sum) - err;
    if !BOUNDED && !doubled.is_finite() {
        return doubled_minus_midpoint_wide(value, a, b);
    }
    doubled
}

#[cold]
#[inline(never)]
fn doubled_minus_midpoint_wide(value: f64, a: f64, b: f64) -> f64 {
    let mut sum = WideSum::default();
    sum.add(Wide::new(value, 1));
    sum.add(Wide::of(-a));
    sum.add(Wide::of(-b));
    sum.divided_by(Wide::of(1.0))
}

/// A midpoint difference and whether its scalar rounding preserves the usable
/// numerator for a later ratio. The flag is true for a proven zero or a
/// normal difference whose halving did not cross the subnormal boundary.
#[inline(always)]
pub fn midpoint_diff_for_ratio(
    high: f64,
    low: f64,
    prior_high: f64,
    prior_low: f64,
) -> (f64, bool) {
    midpoint_diff_parts::<false>(
        two_sum(high, low),
        two_sum(prior_high, prior_low),
        high,
        low,
        prior_high,
        prior_low,
    )
}

/// Midpoint difference reusing the two sums and their residuals. `WITHIN_BAND`
/// requires all four operands to be in the finite input band.
#[inline(always)]
pub fn midpoint_diff_from_pairs<const WITHIN_BAND: bool>(
    current: (f64, f64),
    prior: (f64, f64),
    high: f64,
    low: f64,
    prior_high: f64,
    prior_low: f64,
) -> f64 {
    midpoint_diff_parts::<WITHIN_BAND>(current, prior, high, low, prior_high, prior_low).0
}

#[inline(always)]
fn midpoint_diff_parts<const WITHIN_BAND: bool>(
    (s1, e1): (f64, f64),
    (s0, e0): (f64, f64),
    high: f64,
    low: f64,
    prior_high: f64,
    prior_low: f64,
) -> (f64, bool) {
    let total = (s1 - s0) + (e1 - e0);
    if total.abs() < e1.abs() + e0.abs() || (!WITHIN_BAND && !total.is_finite()) {
        return midpoint_diff_exact(high, low, prior_high, prior_low);
    }
    (
        total * 0.5,
        total == 0.0 || total.abs() >= 2.0 * f64::MIN_POSITIVE,
    )
}

/// Exact `(high + low - prior_high - prior_low) / 2` as an unrounded `WideSum`
/// for finite operands.
#[cold]
#[inline(never)]
pub fn midpoint_diff_wide(high: f64, low: f64, prior_high: f64, prior_low: f64) -> WideSum {
    let mut sum = WideSum::default();
    sum.add_f64(high);
    sum.add_f64(low);
    sum.add_f64(-prior_high);
    sum.add_f64(-prior_low);
    sum.scaled(0.5)
}

#[cold]
#[inline(never)]
fn midpoint_diff_exact(high: f64, low: f64, prior_high: f64, prior_low: f64) -> (f64, bool) {
    if !high.is_finite() || !low.is_finite() || !prior_high.is_finite() || !prior_low.is_finite() {
        return (high.midpoint(low) - prior_high.midpoint(prior_low), false);
    }
    let sum = midpoint_diff_wide(high, low, prior_high, prior_low);
    let zero = sum.is_empty();
    let distance = sum.divided_by(Wide::of(1.0));
    // The smallest normal can be a midpoint rounded up from half a subnormal ULP below it.
    (
        distance,
        zero || (distance.abs() > f64::MIN_POSITIVE && distance.is_finite()),
    )
}

/// `(current - prior) / prior`, retaining IEEE zero and non-finite semantics.
/// Finite operands whose difference overflows are halved before subtraction.
#[inline(always)]
pub fn relative_change(current: f64, prior: f64) -> f64 {
    relative_change_with::<true>(current, prior)
}

/// Relative change for an in-range difference, or the first pass of a caller
/// that revisits non-finite results with [`relative_change`].
#[inline(always)]
pub fn relative_change_rounded(current: f64, prior: f64) -> f64 {
    relative_change_with::<false>(current, prior)
}

#[inline(always)]
fn relative_change_with<const RECOVER: bool>(current: f64, prior: f64) -> f64 {
    let difference = current - prior;
    if RECOVER && difference.is_infinite() {
        return relative_change_overflow(current, prior, difference);
    }
    difference / prior
}

#[cold]
#[inline(never)]
fn relative_change_overflow(current: f64, prior: f64, difference: f64) -> f64 {
    if current.is_finite() && prior.is_finite() {
        relative_change_rounded(current * 0.5, prior * 0.5)
    } else {
        difference / prior
    }
}

/// Difference from a mean given the exact sum of `count` finite values,
/// forwarding `sum.budget()` so expansion spills stay within the caller's allowance.
#[cold]
pub fn try_value_minus_mean(
    value: f64,
    sum: &WideExpansion<'_>,
    count: usize,
) -> Result<f64, SpillExhausted> {
    let divisor = Wide::of(count as f64);
    let mut num = WideExpansion::with_budget(sum.budget());
    num.try_add_float_product(divisor, Wide::of(value))?;
    num.try_add_signed_sum(sum, -1.0)?;
    num.try_divided_by(divisor)
}

/// Exact `value - mean(window)` using the window sum's two-word center, falling
/// back to a wide expansion when the sum is not exact/finite or cancellation
/// exposes the mean's residual.
#[inline(always)]
pub fn value_minus_window_mean(value: f64, sum: &Csum, period: usize, recover: impl FnOnce() -> f64) -> f64 {
    let center = Center::from_sum(sum.words(), period as f64);
    let delta = center.deviation(value);
    let low = center.low();
    if !delta.is_finite() || !sum.is_exact() || (low != 0.0 && delta.abs() <= 16.0 * low.abs()) {
        return recover();
    }
    delta
}

/// Exact comparison of `cur[0] + cur[1] + cur[2]` against `prev[0] + prev[1] + prev[2]`.
/// Signed infinities participate per IEEE 754; returns `None` only when either sum is `NaN`.
#[cold]
#[inline(never)]
pub fn compare_sum3(cur: [f64; 3], prev: [f64; 3]) -> Option<Ordering> {
    let special = |xs: [f64; 3]| -> Option<f64> {
        let (mut pos, mut neg) = (false, false);
        for x in xs {
            if x.is_nan() {
                return Some(f64::NAN);
            }
            if x.is_infinite() {
                if x.is_sign_positive() { pos = true; } else { neg = true; }
            }
        }
        match (pos, neg) {
            (true, true) => Some(f64::NAN),
            (true, false) => Some(f64::INFINITY),
            (false, true) => Some(f64::NEG_INFINITY),
            (false, false) => None,
        }
    };
    let (cs, ps) = (special(cur), special(prev));
    if cs.is_some() || ps.is_some() {
        let cv = cs.unwrap_or(0.0);
        let pv = ps.unwrap_or(0.0);
        return cv.partial_cmp(&pv);
    }
    let mut sum = WideSum::default();
    for x in cur {
        sum.add(Wide::of(x));
    }
    for x in prev {
        sum.add(Wide::of(-x));
    }
    Some(sum.cmp_zero())
}

/// `factor · value / divisor`, keeping that order unless the product overflows.
#[inline(always)]
pub fn product_ratio(value: f64, factor: f64, divisor: f64) -> f64 {
    let product = factor * value;
    if product_needs_recovery(product, value, factor) {
        ratio_product_wide(value, divisor, factor, product / divisor)
    } else {
        product / divisor
    }
}

/// The product `(a / b) * c`, retaining the ordinary order while the
/// quotient and product stay in range. A genuine zero divisor or a non-finite
/// input keeps its IEEE value.
#[inline(always)]
pub fn ratio_product(a: f64, b: f64, c: f64) -> f64 {
    let ratio = a / b;
    let product = ratio * c;
    if ratio_needs_recovery(ratio, a, b) || product_needs_recovery(product, ratio, c) {
        ratio_product_wide(a, b, c, product)
    } else {
        product
    }
}

/// Mark a quotient that may have lost precision before multiplication. The
/// batch caller repairs marked and nonfinite products from the original row.
#[inline(always)]
pub fn checked_ratio_product(a: f64, b: f64, c: f64) -> f64 {
    let ratio = a / b;
    let product = ratio * c;
    let lost_precision = ratio_needs_recovery(ratio, a, b) || product_needs_recovery(product, ratio, c);
    std::hint::select_unpredictable(lost_precision, f64::NAN, product)
}

/// A product strictly larger in magnitude than MIN_POSITIVE times the
/// factor bound cannot have come from a subnormal quotient. Round the bound
/// in the same arithmetic as the product, keeping ties eligible for recovery.
/// Also revisit nonfinite products and zeros that could hide a nonfinite input
/// or an overflowed divisor. Inspect the original operands only in flagged blocks.
/// When requested, prove the repaired outputs satisfy the standard input bound
/// in this same scan.
pub fn repair_ratio_products<const TRACK_BOUND: bool>(
    out: &mut [f64],
    start: usize,
    factor_bound: f64,
    recover: impl Fn(usize, f64) -> f64,
) -> bool {
    const BLOCK: usize = 32;
    let lower = ratio_product_bound(factor_bound);
    let upper = if TRACK_BOUND {
        BAND_LIMIT.to_bits() + 1
    } else {
        INFINITE
    };
    let (blocks, tail) = out[start..].as_chunks_mut::<BLOCK>();
    let mut bounded = TRACK_BOUND;
    for (block, rows) in blocks.iter_mut().enumerate() {
        if ratio_product_block_needs_repair(rows, lower, upper) {
            bounded &= repair_ratio_product_block::<TRACK_BOUND>(
                rows,
                start + block * BLOCK,
                lower,
                upper,
                &recover,
            );
        }
    }
    if ratio_product_block_needs_repair(tail, lower, upper) {
        bounded &= repair_ratio_product_block::<TRACK_BOUND>(
            tail,
            start + blocks.len() * BLOCK,
            lower,
            upper,
            &recover,
        );
    }
    bounded
}

#[inline(always)]
fn ratio_product_bound(factor_bound: f64) -> u64 {
    (f64::MIN_POSITIVE * factor_bound.abs()).min(4.0).to_bits() + 1
}

#[inline(always)]
fn ratio_product_outside(value: f64, lower: u64, upper: u64) -> bool {
    value.abs().to_bits().wrapping_sub(lower) >= upper - lower
}

/// Refine a conservative batch verdict with the row's own factor.
#[inline(always)]
pub fn ratio_product_needs_repair(value: f64, factor: f64) -> bool {
    ratio_product_outside(value, ratio_product_bound(factor), INFINITE)
}

#[inline(always)]
fn ratio_product_block_needs_repair(rows: &[f64], lower: u64, upper: u64) -> bool {
    rows.iter().fold(false, |found, &value| {
        found | ratio_product_outside(value, lower, upper)
    })
}

#[cold]
#[inline(never)]
fn repair_ratio_product_block<const TRACK_BOUND: bool>(
    out: &mut [f64],
    start: usize,
    lower: u64,
    upper: u64,
    recover: &impl Fn(usize, f64) -> f64,
) -> bool {
    let mut bounded = TRACK_BOUND;
    for (i, value) in out.iter_mut().enumerate() {
        if ratio_product_outside(*value, lower, INFINITE) {
            *value = recover(start + i, *value);
        }
        if TRACK_BOUND {
            bounded &= value.abs().to_bits() < upper;
        }
    }
    bounded
}

/// Divide the exact numerator in extended units and round only the final result.
#[cold]
#[inline(never)]
fn ratio_product_wide(a: f64, b: f64, c: f64, ieee: f64) -> f64 {
    if a == 0.0 || b == 0.0 || !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return ieee;
    }
    if c == 0.0 {
        return if a.is_sign_negative() ^ b.is_sign_negative() { -c } else { c };
    }
    let mut numerator = crate::exact::Exact::default();
    numerator.add_product(a, if b.is_sign_negative() { -c } else { c });
    numerator.divided_by(Wide::of(b.abs()))
}

/// A finite nonzero quotient can lose bits even when it rounds up to MIN_POSITIVE.
#[inline(always)]
pub fn ratio_needs_recovery(ratio: f64, num: f64, den: f64) -> bool {
    loses_normal_range(ratio, num, den)
}

#[inline(always)]
fn loses_normal_range(result: f64, a: f64, b: f64) -> bool {
    (result.abs() <= f64::MIN_POSITIVE || result.is_infinite())
        && a != 0.0 && b != 0.0 && a.is_finite() && b.is_finite()
}

/// Recover `factor · (a / b) · (c / d)` when quotient arithmetic left the
/// range. All operands are finite, the divisors are nonzero, and the factor
/// is ordinary. Each nonzero scaled operand is at least 2⁻⁵² and below 2.
/// The new quotients and their product are normal before restoring the scale.
pub fn scaled_ratio_product(a: f64, b: f64, c: f64, d: f64, factor: f64) -> f64 {
    let parts = |x: f64| {
        let scale = if x == 0.0 { 1.0 } else { binade(x.abs()) };
        (x / scale, (scale.to_bits() >> 52) as i32 - 1023)
    };
    let (a, ae) = parts(a);
    let (b, be) = parts(b);
    let (c, ce) = parts(c);
    let (d, de) = parts(d);
    shift(factor * (a / b) * (c / d), ae - be + ce - de)
}

/// The mean `Σ weight·value / n` of a window from its exact sum, or — where finite rows
/// carried that sum past the range — from the window's own `rows` (`(weight, value)`)
/// under `budget`.
#[inline(always)]
pub fn try_mean_in<R: Iterator<Item = (f64, f64)>>(
    sum: &crate::exact::Csum, n: f64, rows: impl FnOnce() -> R, budget: &crate::SpillBudget,
) -> Result<f64, crate::SpillExhausted> {
    let mean = sum.mean(n);
    // Self-subtraction is zero exactly for a finite mean.
    #[allow(clippy::eq_op)]
    if mean - mean == 0.0 { Ok(mean) } else { try_mean_of_in(rows(), n, budget) }
}

/// Read a weighted sum from its original factors and divide before rounding under `budget`.
#[cold]
#[inline(never)]
pub fn try_mean_of_in(
    rows: impl Iterator<Item = (f64, f64)>, n: f64, budget: &crate::SpillBudget,
) -> Result<f64, crate::SpillExhausted> {
    let mut sum = crate::exact::ExactExpansion::with_budget(Some(budget));
    #[cfg(any(test, volas_test_work))]
    let mut visited = 0usize;
    for (w, v) in rows {
        #[cfg(any(test, volas_test_work))]
        {
            visited += 1;
        }
        sum.try_add_product(w, v)?;
    }
    #[cfg(any(test, volas_test_work))]
    crate::exact::work::count_work(visited);
    sum.try_divided_by(Wide::of(n))
}

/// The values from `start` of a pass that wrote one that is not finite, formed again
/// where they are not: `wide(i)` (a composition of the row's finite operands scaled into
/// range, or its IEEE value where an operand is not finite — [`widened`] — which a pass
/// over original inputs reads as missing, a missing-value guard). Out of line: a pass
/// calls it only where it saw such a value.
#[cold]
#[inline(never)]
pub fn settle(out: &mut [f64], start: usize, wide: impl Fn(usize) -> f64) {
    for (i, v) in out.iter_mut().enumerate().skip(start) {
        if !v.is_finite() {
            *v = wide(i);
        }
    }
}

/// The arithmetic midpoint of two values. Preserve the plain expression and its
/// rounding unless a same-sign sum overflows. With an infinite operand the half-sum
/// keeps its IEEE infinity; NaN sums keep their existing value.
#[inline]
pub fn midpoint(a: f64, b: f64) -> f64 {
    midpoint_with::<false>(a, b)
}

/// The same midpoint with the sum already proven in range when `BOUNDED` is true.
#[inline(always)]
pub fn midpoint_with<const BOUNDED: bool>(a: f64, b: f64) -> f64 {
    let sum = a + b;
    if !BOUNDED && sum.is_infinite() { midpoint_halves(a, b) } else { sum * 0.5 }
}

#[cold]
#[inline(never)]
fn midpoint_halves(a: f64, b: f64) -> f64 {
    a * 0.5 + b * 0.5
}

/// Mean of an ordered sum that exceeded float64. Carry the exponent of
/// each subtotal so a cancellation can expose a small subsequent input.
#[cold]
#[inline(never)]
pub fn wide_ordered_mean(rows: impl Iterator<Item = f64>, n: f64) -> f64 {
    (rows.map(Wide::of).fold(Wide::of(0.0), |a, b| a + b) / Wide::of(n)).value()
}

/// The exact scale `2⁻ᵏ` (`2ᵏ >= terms`) that fits a sum of `terms` finite values into
/// the range: scaled by it, no such sum overflows. The scaling is exact wherever a
/// scaled value is a normal number — every value of magnitude at least `2^(k−1022)`
/// (`2⁻¹⁰¹⁸` for 16 terms) or zero — so a composition of degree 0 in its operands (a
/// ratio of differences or of window sums, a range-normalised flow), formed from them
/// [`fitted`], is its plain arithmetic's value bit for bit and needs no check.
#[inline(always)]
pub const fn fit(terms: usize) -> f64 {
    let k = (usize::BITS - terms.saturating_sub(1).leading_zeros()) as u64;
    f64::from_bits((1023 - k) << 52)
}

/// `reads` scaled by [`fit`]`(TERMS)`.
#[inline(always)]
pub fn fitted<const TERMS: usize, const K: usize>(reads: [f64; K]) -> [f64; K] {
    let scale = const { fit(TERMS) };
    reads.map(|x| x * scale)
}

/// A product admitted to a plain running sum. A subnormal product of two
/// nonzero operands may have lost precision or rounded to zero. Mark it for
/// recovery from the original operands, just as an overflowing product is.
#[inline(always)]
pub fn checked_product(a: f64, b: f64) -> f64 {
    let product = a * b;
    if product_needs_recovery(product, a, b) {
        f64::NAN
    } else {
        product
    }
}

/// Whether finite nonzero factors need recovery at either exponent boundary.
#[inline(always)]
pub fn product_needs_recovery(product: f64, a: f64, b: f64) -> bool {
    loses_normal_range(product, a, b)
}

/// Above this binade, even the largest subnormal term is less than half an ulp.
pub const WEIGHTED_FLOOR: f64 = f64::from_bits((1023 - 968) << 52);

/// Evaluate a short dot product in its original order, rounding to float64
/// only after the terms have been added at their own binary scales.
#[cold]
#[inline(never)]
pub fn wide_dot(terms: impl IntoIterator<Item = (f64, f64)>) -> f64 {
    terms.into_iter()
        .fold(Wide::of(0.0), |sum, (weight, value)| sum + Wide::of(weight) * Wide::of(value))
        .value()
}

/// Read a scale-free statistic of two differences, preserving each formula's
/// operation order. A finite quotient does not prove the differences fit.
#[inline(always)]
pub fn read_span(reads: [f64; 3], delta: f64, width: f64, read: impl Fn(f64, f64) -> f64) -> f64 {
    if (width.abs() == f64::INFINITY) | (delta.abs() == f64::INFINITY) {
        widened(reads, 0, |[value, hi, lo]| read(value - lo, hi - lo))
    } else {
        read(delta, width)
    }
}

/// A composition `f` linear in its `reads` whose intermediates' coefficients sum to at
/// most `TERMS` (a weighted mean, a band level): formed from the reads [`fitted`] and
/// scaled back, so no intermediate of finite reads overflows and only a value that
/// itself exceeds the range is infinite — with no check. Bit for bit the plain
/// arithmetic's value wherever the fitted reads, intermediates and value are normal
/// numbers or zero (magnitudes of at least `2^(k−1022)`, [`fit`]).
#[inline(always)]
pub fn fitted_value<const TERMS: usize, const K: usize>(reads: [f64; K], f: impl Fn([f64; K]) -> f64) -> f64 {
    f(fitted::<TERMS, K>(reads)) * const { 1.0 / fit(TERMS) }
}

#[cfg(test)]
mod tests;
