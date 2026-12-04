//! Exact differences and comparisons against local price aggregates.
//!
//! Rounding a midpoint `(a + b) / 2`, typical price `(h + l + c) / 3`, or window
//! mean `SMA(x)` to one `f64` discards up to half an ULP of the price level. When
//! a subsequent subtraction or comparison cancels the leading bits on ordinary
//! prices, that discarded residual becomes a 50%–300% (or unbounded) error. This
//! module owns the single shared set of two-word and exact-expansion primitives
//! that keep the aggregate's residual through the difference before rounding once.

use std::cmp::Ordering;
use volas_numeric::exact::Center;
use volas_numeric::ieee::two_sum;
use volas_numeric::quotient::QuotientSum;
use volas_numeric::wide::{Wide, WideSum};

use volas_numeric::exact::Csum;

/// Exact `2 * value - (a + b)` without early halving, so a subnormal midpoint
/// residual (`ulp(0)`) never underflows to zero before scaling or ratio
/// division. Falls back to a wide expansion when intermediate arithmetic
/// leaves `f64`.
#[inline(always)]
pub(crate) fn doubled_value_minus_midpoint<const BOUNDED: bool>(value: f64, a: f64, b: f64) -> f64 {
    let (sum, err) = two_sum(a, b);
    let doubled = (2.0 * value - sum) - err;
    if !BOUNDED && !doubled.is_finite() {
        return doubled_value_minus_midpoint_wide(value, a, b);
    }
    doubled
}

#[cold]
#[inline(never)]
fn doubled_value_minus_midpoint_wide(value: f64, a: f64, b: f64) -> f64 {
    if !value.is_finite() || !a.is_finite() || !b.is_finite() {
        return f64::NAN;
    }
    let mut sum = WideSum::default();
    sum.add(Wide::new(value, 1));
    sum.add(Wide::of(-a));
    sum.add(Wide::of(-b));
    sum.divided_by(Wide::of(1.0))
}

/// Exact `(high + low) / 2 - (prior_high + prior_low) / 2` without rounding
/// either midpoint first.
#[inline(always)]
pub(crate) fn midpoint_difference<const WITHIN_BAND: bool>(
    high: f64,
    low: f64,
    prior_high: f64,
    prior_low: f64,
) -> f64 {
    midpoint_pair_difference::<WITHIN_BAND>(
        two_sum(high, low),
        two_sum(prior_high, prior_low),
        high,
        low,
        prior_high,
        prior_low,
    )
}

/// [`midpoint_difference`] reusing precomputed `two_sum` pairs across consecutive bars.
#[inline(always)]
pub(crate) fn midpoint_pair_difference<const WITHIN_BAND: bool>(
    (s1, e1): (f64, f64),
    (s0, e0): (f64, f64),
    high: f64,
    low: f64,
    prior_high: f64,
    prior_low: f64,
) -> f64 {
    let total = (s1 - s0) + (e1 - e0);
    if total.abs() < e1.abs() + e0.abs() || (!WITHIN_BAND && !total.is_finite()) {
        return midpoint_difference_exact(high, low, prior_high, prior_low);
    }
    total * 0.5
}

/// Exact `(high + low - prior_high - prior_low) / 2` as an unrounded `WideSum`
/// for finite operands.
#[cold]
#[inline(never)]
pub(crate) fn midpoint_difference_sum(high: f64, low: f64, prior_high: f64, prior_low: f64) -> WideSum {
    let mut sum = WideSum::default();
    sum.add(Wide::new(high, -1));
    sum.add(Wide::new(low, -1));
    sum.add(Wide::new(-prior_high, -1));
    sum.add(Wide::new(-prior_low, -1));
    sum
}

#[cold]
#[inline(never)]
fn midpoint_difference_exact(high: f64, low: f64, prior_high: f64, prior_low: f64) -> f64 {
    if !high.is_finite() || !low.is_finite() || !prior_high.is_finite() || !prior_low.is_finite() {
        return super::midpoint(high, low) - super::midpoint(prior_high, prior_low);
    }
    midpoint_difference_sum(high, low, prior_high, prior_low).divided_by(Wide::of(1.0))
}

/// Exact `value - mean(window)` using the window sum's two-word center, falling
/// back to a wide expansion when the sum is not exact/finite or cancellation
/// exposes the mean's residual.
#[inline(always)]
pub(crate) fn value_minus_mean(value: f64, sum: &Csum, period: usize, window: &[f64]) -> f64 {
    let center = Center::from_sum(sum.words(), period as f64);
    let delta = center.deviation(value);
    let low = center.low();
    if !delta.is_finite() || !sum.is_exact() || (low != 0.0 && delta.abs() <= 16.0 * low.abs()) {
        return value_minus_mean_wide(value, period, window);
    }
    delta
}

#[cold]
#[inline(never)]
fn value_minus_mean_wide(value: f64, period: usize, window: &[f64]) -> f64 {
    if !value.is_finite() || window.iter().any(|x| !x.is_finite()) {
        return f64::NAN;
    }
    let pf = period as f64;
    let mut num = WideSum::default();
    num.add_float_product(Wide::of(pf), Wide::of(value));
    for &x in window {
        num.add(Wide::of(-x));
    }
    num.divided_by(Wide::of(pf))
}

/// Exact `value - ((high + low) / 2 + mean(window)) / 2` without rounding the
/// midpoint, the window mean, or their outer average before subtracting.
#[inline(always)]
pub(crate) fn value_minus_midpoint_mean(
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
    if !delta.is_finite() || !sum.is_exact() || (residual != 0.0 && delta.abs() <= 16.0 * residual) {
        return value_minus_midpoint_mean_wide(value, high, low, period, window, 0);
    }
    delta
}

/// Exact `(value - ((high + low) / 2 + mean(window)) / 2) * 2^shift_pow2`
/// computed in one unrounded expansion: `(4n·value - n·high - n·low - 2·Σwindow) / (4n)`.
#[cold]
#[inline(never)]
pub(crate) fn value_minus_midpoint_mean_wide(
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
    let mut num = WideSum::default();
    num.add_float_product(Wide::new(nf, 2), Wide::of(value));
    num.add_float_product(Wide::of(-nf), Wide::of(high));
    num.add_float_product(Wide::of(-nf), Wide::of(low));
    for &x in window {
        num.add(Wide::new(-x, 1));
    }
    num.divided_by(Wide::new(nf, i64::from(2 - shift_pow2)))
}

/// Exact comparison of `cur[0] + cur[1] + cur[2]` against `prev[0] + prev[1] + prev[2]`
/// for finite operands, avoiding both division by three and triple-sum rounding.
#[cold]
#[inline(never)]
pub(crate) fn compare_sum3(cur: [f64; 3], prev: [f64; 3]) -> Ordering {
    if cur.iter().chain(&prev).any(|x| !x.is_finite()) {
        return Ordering::Equal;
    }
    let mut sum = WideSum::default();
    for x in cur {
        sum.add(Wide::of(x));
    }
    for x in prev {
        sum.add(Wide::of(-x));
    }
    sum.cmp_zero()
}

/// Exact `(h + l + c) / 3` when plain summation overflows or mixed-sign terms cancel.
#[cold]
#[inline(never)]
pub(crate) fn typical_price_exact(prices: [f64; 3]) -> f64 {
    if prices.iter().any(|x| !x.is_finite()) {
        return (prices[0] + prices[1] + prices[2]) / 3.0;
    }
    let mut sum = WideSum::default();
    for x in prices {
        sum.add(Wide::of(x));
    }
    sum.divided_by(Wide::of(3.0))
}

/// Whether CCI's rounded numerator and summed deviation both clear the
/// `(H + L + C) / 3` rounding-error margin of the window's price level.
#[inline(always)]
pub(crate) fn cci_parts_trusted(num: f64, sum_dev: f64, center: Center, period: usize) -> bool {
    // Each typical price `(H + L + C) / 3` rounds by at most `3u·|tp|`, and
    // `Σ|tp| ≤ n·|mean| + Σ|tp - mean|`. Requiring both `sum_dev` and `n·|num|`
    // to exceed `2^-20` of that bound keeps the relative error of both parts
    // below `~1e-9` and prevents sign flips or false zeros on wide windows
    // whose last bar lies near the mean.
    const TRUST_RATIO: f64 = f64::from_bits((1023 - 20) << 52);
    let n = period as f64;
    let bound = TRUST_RATIO * (n * center.high().abs() + sum_dev);
    sum_dev > bound && n * num.abs() > bound
}

/// Exact CCI over one finite window without rounding `(h + l + c) / 3` or its window mean.
/// Uses `Δ_j = n·(H_j + L_j + C_j) - Σ_k (H_k + L_k + C_k)` and evaluates
/// `(n · Δ_last) / (0.015 · Σ_j |Δ_j|)` in exact expansions.
#[cold]
#[inline(never)]
pub(crate) fn cci_exact_window(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    rows: std::ops::RangeInclusive<usize>,
) -> f64 {
    if rows.clone().any(|j| crate::missing::any_of(&[high[j], low[j], close[j]])) {
        return f64::NAN;
    }
    let last = *rows.end();
    let (lh, ll, lc) = (high[last], low[last], close[last]);
    if rows.clone().all(|j| high[j] == lh && low[j] == ll && close[j] == lc) {
        return 0.0;
    }
    let period = rows.clone().count();
    let pf = period as f64;
    let mut total = WideSum::default();
    for j in rows.clone() {
        total.add(Wide::of(high[j]));
        total.add(Wide::of(low[j]));
        total.add(Wide::of(close[j]));
    }
    let neg_total = total.negated();
    let mut sum_dev = WideSum::default();
    let mut num = WideSum::default();
    let p_wide = Wide::of(pf);
    for j in rows {
        let mut dev = neg_total.clone();
        dev.add_float_product(p_wide, Wide::of(high[j]));
        dev.add_float_product(p_wide, Wide::of(low[j]));
        dev.add_float_product(p_wide, Wide::of(close[j]));
        sum_dev.add_abs(&dev);
        if j == last {
            num = dev;
        }
    }
    if num.is_empty() || sum_dev.is_empty() {
        0.0
    } else {
        QuotientSum::ratio_of_sums(num.scaled(pf), sum_dev.scaled(0.015))
    }
}
