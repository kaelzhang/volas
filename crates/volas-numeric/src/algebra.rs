//! Centered differences, relative changes, and products of ratios.

use std::cmp::Ordering;

use crate::exact::{Center, Csum};
use crate::ieee::{shift, two_sum, BAND_LIMIT};
use crate::wide::{wide_mean, Wide, WideSum};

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
    if !value.is_finite() || !a.is_finite() || !b.is_finite() {
        return f64::NAN;
    }
    let mut sum = WideSum::default();
    sum.add(Wide::new(value, 1));
    sum.add(Wide::of(-a));
    sum.add(Wide::of(-b));
    sum.divided_by(Wide::of(1.0))
}

/// Difference of arithmetic midpoints, rounded as a scalar only after subtraction.
/// Use [`midpoint_diff_wide`] if a later operation needs a subnormal residual.
#[inline(always)]
pub fn midpoint_diff(high: f64, low: f64, prior_high: f64, prior_low: f64) -> f64 {
    midpoint_diff_for_ratio(high, low, prior_high, prior_low).0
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

/// [`midpoint_diff`] reusing the two sums and their residuals. `WITHIN_BAND`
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

/// Difference from a mean given the exact sum of `count` finite values.
#[cold]
pub fn value_minus_mean(value: f64, sum: &WideSum, count: usize) -> f64 {
    mean_difference(value, Wide::of(count as f64), 0, |num| {
        num.add_signed_sum(sum, -1.0)
    })
}

/// Difference from the midpoint of two means given their exact sums and a
/// common sample count.
#[cold]
pub fn value_minus_midpoint_mean(
    value: f64,
    sum_hi: &WideSum,
    sum_lo: &WideSum,
    count: usize,
) -> f64 {
    mean_difference(value, Wide::new(count as f64, 1), 0, |num| {
        num.add_signed_sum(sum_hi, -1.0);
        num.add_signed_sum(sum_lo, -1.0);
    })
}

#[cold]
fn mean_difference(
    value: f64,
    divisor: Wide,
    shift_pow2: i32,
    subtract: impl FnOnce(&mut WideSum),
) -> f64 {
    let mut num = WideSum::default();
    num.add_float_product(divisor, Wide::of(value));
    subtract(&mut num);
    num.divided_by(divisor.scale_pow2(-i64::from(shift_pow2)))
}

/// Exact `value - mean(window)` using the window sum's two-word center, falling
/// back to a wide expansion when the sum is not exact/finite or cancellation
/// exposes the mean's residual.
#[inline(always)]
pub fn value_minus_window_mean(value: f64, sum: &Csum, period: usize, window: &[f64]) -> f64 {
    let center = Center::from_sum(sum.words(), period as f64);
    let delta = center.deviation(value);
    let low = center.low();
    if !delta.is_finite() || !sum.is_exact() || (low != 0.0 && delta.abs() <= 16.0 * low.abs()) {
        return value_minus_window_mean_wide(value, period, window);
    }
    delta
}

#[cold]
#[inline(never)]
fn value_minus_window_mean_wide(value: f64, period: usize, window: &[f64]) -> f64 {
    if !value.is_finite() || window.iter().any(|x| !x.is_finite()) {
        return f64::NAN;
    }
    mean_difference(value, Wide::of(period as f64), 0, |num| {
        for &x in window {
            num.add_f64(-x);
        }
    })
}

/// Exact `value - ((high + low) / 2 + mean(window)) / 2` without rounding the
/// midpoint, the window mean, or their outer average before subtracting.
#[inline(always)]
pub fn value_minus_window_midpoint_mean(
    value: f64,
    high: f64,
    low: f64,
    sum: &Csum,
    period: usize,
    window: &[f64],
) -> f64 {
    let (m_sum, m_err) = two_sum(high, low);
    let (mid_hi, mid_lo) = (m_sum * 0.5, m_err * 0.5);
    let sma = Center::from_sum(sum.words(), period as f64);
    let (c_sum, c_err) = two_sum(mid_hi, sma.high());
    let center_hi = c_sum * 0.5;
    let center_lo = (c_err + (mid_lo + sma.low())) * 0.5;
    let delta = (value - center_hi) - center_lo;
    let residual = c_err.abs() + mid_lo.abs() + sma.low().abs();
    if !delta.is_finite() || !sum.is_exact() || (residual != 0.0 && delta.abs() <= 16.0 * residual)
    {
        return value_minus_window_midpoint_mean_wide(value, high, low, period, window, 0);
    }
    delta
}

/// Exact `(value - ((high + low) / 2 + mean(window)) / 2) * 2^shift_pow2`
/// computed in one unrounded expansion: `(4n·value - n·high - n·low - 2·Σwindow) / (4n)`.
#[cold]
#[inline(never)]
pub fn value_minus_window_midpoint_mean_wide(
    value: f64,
    high: f64,
    low: f64,
    period: usize,
    window: &[f64],
    shift_pow2: i32,
) -> f64 {
    if !value.is_finite()
        || !high.is_finite()
        || !low.is_finite()
        || window.iter().any(|x| !x.is_finite())
    {
        return f64::NAN;
    }
    let nf = period as f64;
    mean_difference(value, Wide::new(nf, 2), shift_pow2, |num| {
        num.add_float_product(Wide::of(-nf), Wide::of(high));
        num.add_float_product(Wide::of(-nf), Wide::of(low));
        for &x in window {
            num.add(Wide::new(-x, 1));
        }
    })
}

/// Exact comparison of `cur[0] + cur[1] + cur[2]` against `prev[0] + prev[1] + prev[2]`
/// for finite operands. A non-finite operand makes the comparison indeterminate.
#[cold]
#[inline(never)]
pub fn compare_sum3(cur: [f64; 3], prev: [f64; 3]) -> Option<Ordering> {
    if cur.iter().chain(&prev).any(|x| !x.is_finite()) {
        return None;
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
    if product.is_infinite() && value.is_finite() && factor.is_finite() {
        ratio_product(value, divisor, factor)
    } else {
        product / divisor
    }
}

/// The product `(a / b) * c`, retaining the ordinary rounding unless the
/// quotient is outside the normal range. A zero divisor or a non-finite input
/// keeps its IEEE value.
#[inline(always)]
pub fn ratio_product(a: f64, b: f64, c: f64) -> f64 {
    let ratio = a / b;
    if ratio.abs() < f64::MIN_POSITIVE || (ratio.is_infinite() && c.abs() < 1.0) {
        ratio_product_wide(a, b, c, ratio)
    } else {
        ratio * c
    }
}

/// Apply a weight and a factor to a ratio in that order. Keep the exponent
/// through both multiplications if the quotient or weighted term leaves the
/// normal range.
#[inline]
pub fn weighted_ratio_product(num: f64, den: f64, weight: f64, factor: f64) -> f64 {
    let ratio = num / den;
    let term = ratio * weight;
    if ratio.is_normal() && term.is_normal() {
        term * factor
    } else {
        (wide_weighted_ratio(num, den, weight) * Wide::of(factor)).value()
    }
}

#[inline]
fn wide_weighted_ratio(num: f64, den: f64, weight: f64) -> Wide {
    (Wide::of(num) / Wide::of(den)) * Wide::of(weight)
}

/// Apply a factor to a weighted average of ratios, omitting zero divisors.
/// Keep the ordinary weighting order until a nonzero quotient loses precision.
#[inline]
pub fn weighted_average_ratio_product(
    terms: [(f64, f64, f64); 3],
    divisor: f64,
    factor: f64,
) -> f64 {
    let mut sum = 0.0;
    let mut tiny = false;
    for (a, b, weight) in terms {
        if b != 0.0 {
            let ratio = a / b;
            tiny |= (ratio.abs() < f64::MIN_POSITIVE) & (a != 0.0);
            sum += weight * ratio;
        }
    }
    if tiny {
        wide_weighted_average_ratio_product(terms, divisor, factor)
    } else {
        ratio_product(sum, divisor, factor)
    }
}

#[cold]
#[inline(never)]
fn wide_weighted_average_ratio_product(
    terms: [(f64, f64, f64); 3],
    divisor: f64,
    factor: f64,
) -> f64 {
    let weighted = terms
        .into_iter()
        .filter(|&(_, b, _)| b != 0.0)
        .map(|(a, b, weight)| wide_weighted_ratio(a, b, weight));
    ((wide_mean(weighted, 1) / Wide::of(divisor)) * Wide::of(factor)).value()
}

/// Mark a quotient that may have lost precision before multiplication. The
/// batch caller repairs marked and nonfinite products from the original row.
#[inline(always)]
pub fn checked_ratio_product(a: f64, b: f64, c: f64) -> f64 {
    let ratio = a / b;
    let lost_precision = (ratio.abs() < f64::MIN_POSITIVE) & (a != 0.0);
    std::hint::select_unpredictable(lost_precision, f64::NAN, ratio * c)
}

/// A percentage with the zero-denominator convention used by RSV and ROCR100.
#[inline(always)]
fn plain_percentage(a: f64, b: f64) -> f64 {
    std::hint::select_unpredictable(b != 0.0, a / b * 100.0, 0.0)
}

/// Write percentages in IEEE order and recover the exceptional rows.
pub fn percentages(
    start: usize,
    pairs: impl ExactSizeIterator<Item = (f64, f64)>,
    recover: impl Fn(usize) -> f64,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(start + pairs.len());
    out.resize(start, f64::NAN);
    out.extend(pairs.map(|(a, b)| plain_percentage(a, b)));
    repair_ratio_products::<false>(&mut out, start, 100.0, |i, _| recover(i));
    out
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

/// Carry a tiny quotient's exponent until after multiplication. For an
/// overflowing quotient |b| < 1, so dividing c first cannot underflow. If
/// both quotients overflow, multiplying first cannot underflow either.
#[cold]
#[inline(never)]
fn ratio_product_wide(a: f64, b: f64, c: f64, ratio: f64) -> f64 {
    if a == 0.0 || b == 0.0 || !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return ratio * c;
    }
    if !ratio.is_infinite() {
        return ((Wide::of(a) / Wide::of(b)) * Wide::of(c)).value();
    }
    let scaled = c / b;
    if scaled.is_finite() {
        a * scaled
    } else {
        (a * c) / b
    }
}

/// Recover `factor · (a / b) · (c / d)` when quotient arithmetic left the
/// range. All operands are finite, the divisors are nonzero, and the factor
/// is ordinary. Each nonzero scaled operand is at least 2⁻⁵² and below 2.
/// The new quotients and their product are normal before restoring the scale.
pub fn scaled_ratio_product(a: f64, b: f64, c: f64, d: f64, factor: f64) -> f64 {
    let parts = |x: f64| {
        let scale = crate::moments::sample_scale(std::iter::once(x));
        (x / scale, (scale.to_bits() >> 52) as i32 - 1023)
    };
    let (a, ae) = parts(a);
    let (b, be) = parts(b);
    let (c, ce) = parts(c);
    let (d, de) = parts(d);
    shift(factor * (a / b) * (c / d), ae - be + ce - de)
}

#[cfg(test)]
mod tests;
