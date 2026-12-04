//! Ratio-product and percentage arithmetic whose intermediate quotient or product
//! leaves the normal `f64` range.

use volas_numeric::ieee::shift;
use volas_numeric::wide::{wide_mean, Wide};

use super::INFINITE;

/// `factor · value / divisor`, keeping that order unless the product overflows.
#[inline(always)]
pub(crate) fn product_ratio(value: f64, factor: f64, divisor: f64) -> f64 {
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
pub(crate) fn ratio_product(a: f64, b: f64, c: f64) -> f64 {
    let ratio = a / b;
    if ratio.abs() < f64::MIN_POSITIVE || (ratio.is_infinite() && c.abs() < 1.0) {
        ratio_product_wide(a, b, c, ratio)
    } else {
        ratio * c
    }
}

/// Apply a factor to a weighted average of ratios, omitting zero divisors.
/// Keep the ordinary weighting order until a nonzero quotient loses precision.
#[inline]
pub(crate) fn weighted_ratio_product(terms: [(f64, f64, f64); 3], divisor: f64, factor: f64) -> f64 {
    let mut sum = 0.0;
    let mut tiny = false;
    for (a, b, weight) in terms {
        if b != 0.0 {
            let ratio = a / b;
            tiny |= (ratio.abs() < f64::MIN_POSITIVE) & (a != 0.0);
            sum += weight * ratio;
        }
    }
    if tiny { wide_weighted_ratio_product(terms, divisor, factor) }
    else { ratio_product(sum, divisor, factor) }
}

#[cold]
#[inline(never)]
fn wide_weighted_ratio_product(terms: [(f64, f64, f64); 3], divisor: f64, factor: f64) -> f64 {
    let weighted = terms.into_iter().filter(|&(_, b, _)| b != 0.0)
        .map(|(a, b, weight)| (Wide::of(a) / Wide::of(b)) * Wide::of(weight));
    ((wide_mean(weighted, 1) / Wide::of(divisor)) * Wide::of(factor)).value()
}

/// Mark a quotient that may have lost precision before multiplication. The
/// batch caller repairs marked and nonfinite products from the original row.
#[inline(always)]
pub(crate) fn checked_ratio_product(a: f64, b: f64, c: f64) -> f64 {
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
pub(crate) fn percentages(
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
pub(crate) fn repair_ratio_products<const TRACK_BOUND: bool>(
    out: &mut [f64], start: usize, factor_bound: f64, recover: impl Fn(usize, f64) -> f64,
) -> bool {
    const BLOCK: usize = 32;
    let lower = ratio_product_bound(factor_bound);
    let upper = if TRACK_BOUND { volas_core::missing::INPUT_MAGNITUDE_LIMIT.to_bits() + 1 } else { INFINITE };
    let (blocks, tail) = out[start..].as_chunks_mut::<BLOCK>();
    let mut bounded = TRACK_BOUND;
    for (block, rows) in blocks.iter_mut().enumerate() {
        if ratio_product_block_needs_repair(rows, lower, upper) {
            bounded &= repair_ratio_product_block::<TRACK_BOUND>(rows, start + block * BLOCK, lower, upper, &recover);
        }
    }
    if ratio_product_block_needs_repair(tail, lower, upper) {
        bounded &= repair_ratio_product_block::<TRACK_BOUND>(tail, start + blocks.len() * BLOCK, lower, upper, &recover);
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
pub(crate) fn ratio_product_needs_repair(value: f64, factor: f64) -> bool {
    ratio_product_outside(value, ratio_product_bound(factor), INFINITE)
}

#[inline(always)]
fn ratio_product_block_needs_repair(rows: &[f64], lower: u64, upper: u64) -> bool {
    rows.iter().fold(false, |found, &value| found | ratio_product_outside(value, lower, upper))
}

#[cold]
#[inline(never)]
fn repair_ratio_product_block<const TRACK_BOUND: bool>(
    out: &mut [f64], start: usize, lower: u64, upper: u64, recover: &impl Fn(usize, f64) -> f64,
) -> bool {
    let mut bounded = TRACK_BOUND;
    for (i, value) in out.iter_mut().enumerate() {
        if ratio_product_outside(*value, lower, INFINITE) {
            *value = recover(start + i, *value);
        }
        if TRACK_BOUND { bounded &= value.abs().to_bits() < upper; }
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
    if scaled.is_finite() { a * scaled } else { (a * c) / b }
}

/// Recover `factor · (a / b) · (c / d)` when quotient arithmetic left the
/// range. All operands are finite, the divisors are nonzero, and the factor
/// is ordinary. Each nonzero scaled operand is at least 2⁻⁵² and below 2.
/// The new quotients and their product are normal before restoring the scale.
pub(crate) fn scaled_ratio_product(a: f64, b: f64, c: f64, d: f64, factor: f64) -> f64 {
    let parts = |x: f64| {
        let scale = volas_numeric::moments::sample_scale(std::iter::once(x));
        (x / scale, (scale.to_bits() >> 52) as i32 - 1023)
    };
    let (a, ae) = parts(a);
    let (b, be) = parts(b);
    let (c, ce) = parts(c);
    let (d, de) = parts(d);
    shift(factor * (a / b) * (c / d), ae - be + ce - de)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overflowing_ratio_products_keep_ieee_zero_divisors_and_nonfinite_inputs() {
        assert_eq!(ratio_product(1.0, 0.0, 1.0), f64::INFINITY);
        assert!(ratio_product(1.0, -0.0, 0.0).is_nan());
        assert!(ratio_product(f64::INFINITY, 1.0, 0.0).is_nan());
        assert!(ratio_product(1.0, f64::from_bits(1), f64::NAN).is_nan());
        assert_eq!(ratio_product(4.0, -f64::MIN_POSITIVE, 0.25), -2f64.powi(1022));
    }

    #[test]
    fn ratio_products_restore_precision_after_quotient_underflow() {
        let large = 2f64.powi(700);
        for a in [2f64.powi(-700), -2f64.powi(-376), f64::from_bits(1)] {
            assert_eq!(ratio_product(a, large, large), a);
        }
        let a = 3.0 * 2f64.powi(-375);
        assert_eq!(ratio_product(a, large, large), a);
        assert_eq!(ratio_product(0.0, -large, large).to_bits(), (-0.0f64).to_bits());
        assert_eq!(ratio_product(-2f64.powi(-700), large, 0.0).to_bits(), (-0.0f64).to_bits());
        assert!(ratio_product(1.0, f64::INFINITY, f64::INFINITY).is_nan());
        assert_eq!(ratio_product(1.0, f64::INFINITY, large), 0.0);
        assert!(ratio_product(2f64.powi(-700), large, f64::INFINITY).is_nan());
    }

    #[test]
    fn scaled_ratio_product_cancels_opposite_quotient_exponents() {
        let low = 2f64.powi(-700);
        let high = 2f64.powi(700);
        // The two quotients would round to zero and infinity separately.
        assert_eq!(scaled_ratio_product(low, high, high, low, 1.0), 1.0);
    }
}
