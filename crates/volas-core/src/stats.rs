//! Pure NaN-skipping numeric algorithms over `f64` slices, shared by the Series
//! / DataFrame numeric methods in the binding layer. They live here (not in the
//! pyo3 binding) so they stay unit-tested and coverage-measured.
//!
//! NaN handling mirrors pandas's `skipna=True`: a NaN does not contribute to a
//! running accumulator / reduction, and in the cumulative forms it is kept as
//! NaN in place.
//!
//! The cumulative kernels are generic over [`Numeric`] so they preserve the
//! input dtype (int stays int) and compute natively (no f64 round-trip); the
//! reductions / moment kernels stay f64. A missing element (`NaN`, f64 only —
//! `i64::is_missing` is always false) passes through unchanged.

use std::cmp::Ordering;

use crate::error::Result;
use crate::numeric::{overflow, Numeric};
use volas_numeric::exact::Center;
use volas_numeric::ieee::BinaryScale;
use volas_numeric::wide::{Wide, WideSum};

/// Cumulative sum (pandas `cumsum`, skipna=True), dtype-preserving; an integer
/// overflow is an error.
pub fn cumsum<T: Numeric>(v: &[T]) -> Result<Vec<T>> {
    running(v, T::ZERO, T::checked_add, "cumsum")
}

/// The running fold behind `cumsum` / `cumprod`: a missing element passes through,
/// a present one advances the checked accumulator.
fn running<T: Numeric>(
    v: &[T],
    seed: T,
    op: fn(T, T) -> Option<T>,
    name: &str,
) -> Result<Vec<T>> {
    let mut acc = seed;
    v.iter()
        .map(|&x| {
            if x.is_missing() {
                Ok(x)
            } else {
                acc = op(acc, x).ok_or_else(|| overflow(T::DTYPE, name))?;
                Ok(acc)
            }
        })
        .collect()
}

/// Cumulative maximum (pandas `cummax`, skipna=True), dtype-preserving.
pub fn cummax<T: Numeric>(v: &[T]) -> Vec<T> {
    cum_extreme(v, true)
}

/// Cumulative minimum (pandas `cummin`, skipna=True), dtype-preserving.
pub fn cummin<T: Numeric>(v: &[T]) -> Vec<T> {
    cum_extreme(v, false)
}

/// Shared running-extreme for `cummax` (`want_max`) / `cummin`. NaN is excluded
/// before any comparison, so the partial order is total over what we compare.
fn cum_extreme<T: Numeric>(v: &[T], want_max: bool) -> Vec<T> {
    let mut acc: Option<T> = None;
    v.iter()
        .map(|&x| {
            if x.is_missing() {
                return x;
            }
            let next = match acc {
                Some(a) if (x > a) != want_max => a,
                _ => x,
            };
            acc = Some(next);
            next
        })
        .collect()
}

/// Element-wise absolute value (pandas `abs`), dtype-preserving; a missing value
/// passes through. `abs(i64::MIN)` has no `i64` result, so it is an overflow error
/// (pandas / NumPy return `i64::MIN` itself).
pub fn abs<T: Numeric>(v: &[T]) -> Result<Vec<T>> {
    v.iter()
        .map(|&x| {
            if x.is_missing() {
                Ok(x)
            } else {
                x.checked_abs().ok_or_else(|| overflow(T::DTYPE, "abs"))
            }
        })
        .collect()
}

/// Cumulative product (pandas `cumprod`, skipna=True), dtype-preserving; an
/// integer overflow is an error.
pub fn cumprod<T: Numeric>(v: &[T]) -> Result<Vec<T>> {
    running(v, T::ONE, T::checked_mul, "cumprod")
}

/// Missing-skipping sum (`0` when empty / all-missing, matching pandas),
/// dtype-preserving (i64 sums in i64); an integer overflow is an error.
pub fn sum<T: Numeric>(v: &[T]) -> Result<T> {
    fold(v.iter().copied().filter(|x| !x.is_missing()), T::ZERO, T::checked_add, "sum")
}

/// Missing-skipping product (`1` when empty / all-missing, matching pandas),
/// dtype-preserving; an integer overflow is an error.
pub fn prod<T: Numeric>(v: &[T]) -> Result<T> {
    fold(v.iter().copied().filter(|x| !x.is_missing()), T::ONE, T::checked_mul, "prod")
}

/// The checked reduction behind `sum` / `prod`, over already-present values (the
/// caller filters missing ones, by `NaN` or by validity).
pub fn fold<T: Numeric>(
    xs: impl Iterator<Item = T>,
    seed: T,
    op: fn(T, T) -> Option<T>,
    name: &str,
) -> Result<T> {
    let mut acc = seed;
    for x in xs {
        acc = op(acc, x).ok_or_else(|| overflow(T::DTYPE, name))?;
    }
    Ok(acc)
}

/// Missing-skipping minimum (`want_max = false`) / maximum, dtype-preserving;
/// `None` when empty / all-missing. The `want_max` branch is hoisted out of the
/// loop so each fold is a single tight comparison (as fast as a specialized
/// min/max, and no intermediate allocation).
pub fn extreme<T: Numeric>(v: &[T], want_max: bool) -> Option<T> {
    let mut it = v.iter().copied().filter(|x| !x.is_missing());
    let first = it.next()?;
    Some(if want_max {
        it.fold(first, |a, x| if x > a { x } else { a })
    } else {
        it.fold(first, |a, x| if x < a { x } else { a })
    })
}

/// The present (non-NaN) values, in order.
fn non_nan(v: &[f64]) -> Vec<f64> {
    v.iter().copied().filter(|x| !x.is_nan()).collect()
}

/// The linear-interpolated `q`-quantile of an ascending, NaN-free, non-empty
/// `sorted` sample. Use the weighted endpoints when the span overflows or is
/// infinite. An exact rank at infinity, or interpolation between equal infinities,
/// returns that infinity. Interpolating between opposite infinities yields NaN.
pub fn sorted_quantile(sorted: &[f64], q: f64) -> f64 {
    let pos = q * (sorted.len() - 1) as f64;
    let (lo, hi) = (sorted[pos.floor() as usize], sorted[pos.ceil() as usize]);
    let frac = pos - pos.floor();
    let span = hi - lo;
    if span.is_finite() {
        lo + span * frac
    } else if lo == hi {
        lo
    } else {
        (1.0 - frac) * lo + frac * hi
    }
}

/// The median of an ascending, NaN-free `sorted` sample (NaN when empty): the
/// middle value, or the mean of the two middle values as `(a + b) / 2` (NumPy's
/// arithmetic) — `a/2 + b/2` only when that sum of two finite values overflows
/// (`[1e308, 1e308]` has median `1e308`).
pub fn sorted_median(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 {
        return sorted[n / 2];
    }
    let (a, b) = (sorted[n / 2 - 1], sorted[n / 2]);
    let sum = a + b;
    if sum.is_finite() || !(a.is_finite() && b.is_finite()) {
        sum / 2.0
    } else {
        a / 2.0 + b / 2.0
    }
}

/// Sample variance (pandas `var`, ddof=1) of the present values; NaN with fewer
/// than two or with an infinite value. A finite constant sample is exactly `0`.
pub fn var(v: &[f64]) -> f64 {
    var_ddof(v, 1)
}

/// Variance of the present values with `ddof` delta degrees of freedom: the
/// squared deviations over `n - ddof`. Read out of range moments at their
/// sample's binary scale and restore that scale after the division.
pub fn var_ddof(v: &[f64], ddof: usize) -> f64 {
    let (value, scale) = variance_at_scale(v, ddof);
    if scale == 1.0 { value } else { restore_product_scale(value, scale, scale) }
}

fn squared_deviations(xs: impl Iterator<Item = f64> + Clone) -> f64 {
    let center = Center::of(xs.clone());
    xs.map(|x| {
        let delta = center.deviation(x);
        delta * delta
    }).sum()
}

/// The variance of the sample divided by a power of two, and that power.
/// The ordinary sum is read at scale 1. Otherwise normalize the same sample
/// before computing its center or squaring any deviations.
fn variance_at_scale(v: &[f64], ddof: usize) -> (f64, f64) {
    let xs = non_nan(v);
    let n = xs.len();
    if n <= ddof {
        return (f64::NAN, 1.0);
    }
    let dof = (n - ddof) as f64;
    let sum = squared_deviations(xs.iter().copied());
    if (LOWEST_MOMENT..=f64::MAX).contains(&sum) {
        (sum / dof, 1.0)
    } else {
        scaled_variance(&xs, dof)
    }
}

#[cold]
#[inline(never)]
fn scaled_variance(xs: &[f64], dof: f64) -> (f64, f64) {
    let scale = sample_scale(xs.iter().copied());
    (squared_deviations(xs.iter().map(|x| x / scale)) / dof, scale)
}

/// The mean of the present values `v` in their order (pandas `mean`; NaN when there are
/// none): `Σv / n`, and — where finite values carry the sum past the `f64` range
/// although their mean is a number — the values scaled by `2⁻⁶⁴` (exact) summed in the
/// same order and the mean scaled back: the plain sum's own roundings, in a range that
/// holds it. An infinite value keeps the IEEE mean.
pub fn mean(v: &[f64]) -> f64 {
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    if mean.is_finite() || v.is_empty() { mean } else { mean_wide(v, mean) }
}

/// [`mean`] whose plain sum is not finite.
#[cold]
#[inline(never)]
fn mean_wide(v: &[f64], mean: f64) -> f64 {
    if v.iter().any(|x| !x.is_finite()) {
        return mean;
    }
    let (down, up) = (f64::from_bits((1023 - 64) << 52), f64::from_bits((1023 + 64) << 52));
    v.iter().map(|x| x * down).sum::<f64>() / v.len() as f64 * up
}

/// Standard deviation with `ddof` delta degrees of freedom: the root of [`var_ddof`],
/// a number wherever that variance leaves the `f64` range ([`root_of_var`]).
pub fn std_ddof(v: &[f64], ddof: usize) -> f64 {
    root_of_var(v, ddof, 1.0)
}

/// Standard error of the mean (pandas `sem`, ddof=1): `sample_std / sqrt(n)`.
/// NaN with fewer than two finite values.
pub fn sem(v: &[f64]) -> f64 {
    root_of_var(v, 1, v.iter().filter(|x| !x.is_nan()).count() as f64)
}

/// `2⁻⁹⁶⁰`: a sum of squared deviations from there up to the largest `f64` was formed
/// from squares that kept their precision; one below it (a zero included) or past the
/// range came from squares that underflowed or overflowed — or is a constant sample's.
const LOWEST_MOMENT: f64 = f64::from_bits((1023 - 960) << 52);

/// Take the root before restoring the sample's scale. The root can fit even
/// when the variance itself overflows or underflows.
fn root_of_var(v: &[f64], ddof: usize, over: f64) -> f64 {
    let (value, scale) = variance_at_scale(v, ddof);
    (value / over).sqrt() * scale
}

/// The power of two used to normalize a sample before taking its moments.
/// An infinite input yields an infinite scale, so its normalized value is NaN.
fn sample_scale(xs: impl Iterator<Item = f64>) -> f64 {
    binade(xs.fold(0.0f64, |m, x| m.max(x.abs())))
}

/// Restore the two binary scales of a product moment after division.
fn restore_product_scale(value: f64, x: f64, y: f64) -> f64 {
    let scale = x * y;
    if scale.is_finite() && scale != 0.0 {
        value * scale
    } else {
        // The exponents have the same sign here. Apply them without forming
        // an out of range factor (which could turn a finite result into inf or 0).
        value * x * y
    }
}

/// One bit-check for `2⁻²⁴⁰ <= m2 <= 2²⁴⁰` (false for zero, negative, infinite, or NaN).
#[inline(always)]
fn moment_in_range(m2: f64) -> bool {
    const LOW: u64 = (1023 - 240) << 52;
    m2.to_bits().wrapping_sub(LOW) <= (480 << 52)
}

/// A statistic that does not depend on its sample's scale: `moments(xs)` gives the sum
/// of squared deviations and the higher central sum it reads, `read(m2, mk)` the
/// statistic. Where `m2` lies in `[2⁻²⁴⁰, 2²⁴⁰]` every power up to the fourth was formed
/// in range and the statistic is read from it — the one branch, in place of the test
/// for a zero variance; else it is read from the normalized sample, and a
/// sample with no variance there is `flat`.
#[inline(always)]
fn scale_free(xs: &[f64], flat: f64, moments: impl Fn(&[f64]) -> (f64, f64), read: impl Fn(f64, f64) -> f64) -> f64 {
    let (m2, mk) = moments(xs);
    if moment_in_range(m2) {
        return read(m2, mk);
    }
    let scale = sample_scale(xs.iter().copied());
    let normalized: Vec<_> = xs.iter().map(|x| x / scale).collect();
    let (m2, mk) = moments(&normalized);
    if m2 == 0.0 { flat } else { read(m2, mk) }
}

#[inline(always)]
fn skew_correction(n: f64) -> f64 {
    (n * (n - 1.0)).sqrt() / (n - 2.0)
}

#[inline(always)]
fn read_skew_moments(n: f64, m2: f64, m3: f64) -> f64 {
    skew_correction(n) * m3 / m2.powf(1.5)
}

/// Whether `third = Σδ³` retained enough of `magnitude = Σ|δ³|` to trust the
/// rounded float64 deviations rather than centering exact cubes.
#[inline(always)]
fn trusted_third_moment(third: f64, magnitude: f64) -> bool {
    const MIN_FRACTION: f64 = 1.0 / (1 << 16) as f64;
    third.abs() >= magnitude * MIN_FRACTION
}

/// Adjusted Fisher-Pearson sample skewness (pandas `skew`). NaN with fewer than
/// three finite values; 0.0 for a zero-variance sample.
pub fn skew(v: &[f64]) -> f64 {
    let xs = non_nan(v);
    skew_present(&xs)
}

/// Sample skewness of a NaN-free slice (`len >= 3`), shared by whole-column
/// [`skew`] and direct windows. Finite constants return `0.0`; infinities return `NaN`.
#[doc(hidden)]
pub fn skew_present(xs: &[f64]) -> f64 {
    let n = xs.len();
    if n < 3 {
        return f64::NAN;
    }
    let nf = n as f64;
    let (sum2, sum3, magnitude) = Center::of(xs.iter().copied()).third_powers(xs);
    let m2 = sum2 / nf;
    if moment_in_range(m2) && trusted_third_moment(sum3, magnitude) {
        return read_skew_moments(nf, m2, sum3 / nf);
    }
    recover_skew(xs, m2)
}

#[cold]
#[inline(never)]
fn recover_skew(xs: &[f64], m2: f64) -> f64 {
    if xs.iter().any(|x| !x.is_finite()) {
        return f64::NAN;
    }
    if xs.iter().all(|&x| x == xs[0]) {
        return 0.0;
    }
    if !moment_in_range(m2) {
        let scale = BinaryScale::of(xs.iter().copied());
        let scaled: Vec<_> = xs.iter().map(|&x| scale.down(x)).collect();
        let nf = scaled.len() as f64;
        let (sum2, sum3, magnitude) = Center::of(scaled.iter().copied()).third_powers(&scaled);
        if trusted_third_moment(sum3, magnitude) {
            return read_skew_moments(nf, sum2 / nf, sum3 / nf);
        }
    }
    wide_skew(xs)
}

#[cold]
#[inline(never)]
fn wide_skew(xs: &[f64]) -> f64 {
    let (mut p1, mut p2, mut p3) = (WideSum::default(), WideSum::default(), WideSum::default());
    for &x in xs {
        let input = WideSum::of(x);
        let mut square = WideSum::default();
        square.add_product(&input, &input, 1.0);
        p1.add_scaled(&input, 1.0);
        p2.add_scaled(&square, 1.0);
        p3.add_product(&square, &input, 1.0);
    }
    let n = xs.len();
    let nf = n as f64;
    let mut sum_squared = WideSum::default();
    sum_squared.add_product(&p1, &p1, 1.0);
    let second = p2.scaled(nf);
    let mut centered = second.clone();
    centered.add_scaled(&sum_squared, -1.0);
    let variance = centered.mean(n) / Wide::of(nf);
    let cube = p3.centered_cube(&p1, &second, &sum_squared, nf);
    read_wide_skew(variance, cube, n)
}

/// Read skewness from a nonzero exact wide variance `m2 = Σδ²/n` and exact
/// unrounded centered cube `n²·Σx³ − 3n·Σx·Σx² + 2·(Σx)³`.
#[doc(hidden)]
pub fn read_wide_skew(variance: Wide, cube: WideSum, n: usize) -> f64 {
    let nf = n as f64;
    let count = Wide::of(nf);
    let higher = cube.mean(n) / count / count;
    let (v, exponent) = variance.parts();
    let scale = exponent.div_euclid(2);
    let m2 = if exponent & 1 == 0 { v } else { v * 2.0 };
    let scaled_higher = higher.at(scale * 3);
    let value = read_skew_moments(nf, m2, scaled_higher);
    if (!scaled_higher.is_normal() || !value.is_normal()) && !higher.is_zero() {
        return read_exact_skew(cube, nf, m2, Wide::new(1.0, scale));
    }
    value
}

/// Round a subnormal or near-subnormal asymmetry only after the variance and bias correction.
#[cold]
#[inline(never)]
fn read_exact_skew(cube: WideSum, n: f64, m2: f64, scale: Wide) -> f64 {
    let divisor = Wide::of(m2.powf(1.5) * n * n * n / skew_correction(n))
        * scale
        * scale
        * scale;
    cube.divided_by(divisor)
}

/// Bias-corrected excess kurtosis (pandas `kurt`, Fisher's definition). NaN with
/// fewer than four finite values; 0.0 for a zero-variance sample.
pub fn kurt(v: &[f64]) -> f64 {
    let xs = non_nan(v);
    let n = xs.len();
    if n < 4 {
        return f64::NAN;
    }
    let nf = n as f64;
    scale_free(&xs, 0.0, |xs| Center::of(xs.iter().copied()).fourth_powers(xs), |m2, m4| {
        let num = nf * (nf + 1.0) * (nf - 1.0) * m4;
        let den = (nf - 2.0) * (nf - 3.0) * m2 * m2;
        let adj = 3.0 * (nf - 1.0).powi(2) / ((nf - 2.0) * (nf - 3.0));
        num / den - adj
    })
}

/// Element-wise choose: `cond[i] ? a[i] : b[i]`. Backs `where` / `mask`. Generic
/// so it preserves dtype (picks i64 natively). `cond` / `a` / `b` are equal length.
pub fn select<T: Numeric>(cond: &[bool], a: &[T], b: &[T]) -> Vec<T> {
    cond.iter()
        .enumerate()
        .map(|(i, &c)| if c { a[i] } else { b[i] })
        .collect()
}

/// The aligned `(x, y)` pairs with neither value NaN (pandas pairwise NaN drop).
fn pairs(x: &[f64], y: &[f64]) -> Vec<(f64, f64)> {
    x.iter()
        .zip(y)
        .filter(|(a, b)| !a.is_nan() && !b.is_nan())
        .map(|(&a, &b)| (a, b))
        .collect()
}

/// Pairwise sample covariance, ddof=1 (pandas `cov`); NaN with fewer than two
/// present pairs or when a retained pair contains infinity. If the product
/// sum leaves its useful range, retain a separate exponent for each product.
pub fn cov(x: &[f64], y: &[f64]) -> f64 {
    let p = pairs(x, y);
    let n = p.len();
    if n < 2 {
        return f64::NAN;
    }
    let rows = p.iter().copied();
    covariance_from(deviation_products(rows.clone()), n - 1, false, || recover_covariance(rows, n, n - 1))
}

/// The ordinary cross sum in source order, or NaN when cancellation needs recovery.
#[doc(hidden)]
pub fn deviation_products(pairs: impl Iterator<Item = (f64, f64)> + Clone) -> f64 {
    let [mx, my] = Center::of_rows(pairs.clone().map(|(a, b)| [a, b]));
    let (mut cross, mut magnitude) = (0.0, 0.0);
    for (a, b) in pairs {
        let product = mx.deviation(a) * my.deviation(b);
        cross += product;
        magnitude += product.abs();
    }
    cross_or_recover(cross, magnitude)
}

/// A residual from cancellation may still be a normal number, even though
/// rounding the individual deviations erased contributions of its own size.
#[inline(always)]
fn cross_or_recover(cross: f64, magnitude: f64) -> f64 {
    const MIN_FRACTION: f64 = 1.0 / (1 << 24) as f64;
    if cross.abs() >= magnitude * MIN_FRACTION { cross } else { f64::NAN }
}

#[inline(always)]
fn trusted_cross(sum: f64) -> bool {
    (LOWEST_MOMENT..=f64::MAX).contains(&sum.abs())
}

/// Read a cross sum, whether reduced in row order or maintained by a slide.
/// A certified zero from exact, in-range products needs no recovery.
#[doc(hidden)]
#[inline]
pub fn covariance_from(sum: f64, dof: usize, exact_zero: bool, recover: impl FnOnce() -> f64) -> f64 {
    if exact_zero || trusted_cross(sum) { sum / dof as f64 } else { recover() }
}

#[cold]
#[inline(never)]
#[doc(hidden)]
pub fn recover_covariance(pairs: impl Iterator<Item = (f64, f64)> + Clone, n: usize, dof: usize) -> f64 {
    let x = BinaryScale::of(pairs.clone().map(|(x, _)| x));
    let y = BinaryScale::of(pairs.clone().map(|(_, y)| y));
    let rows: Vec<_> = pairs.clone().map(|(a, b)| (x.down(a), y.down(b))).collect();
    let sum = deviation_products(rows.iter().copied());
    if trusted_cross(sum) {
        return x.product(y).restore(sum / dof as f64, 1);
    }
    (wide_comoments::<false>(pairs, n)[2] / Wide::of(dof as f64)).value()
}

/// Center exact product sums before rounding any moment. Independent exponents
/// preserve small cross terms even when no common scaling holds all rows.
#[cold]
#[inline(never)]
fn wide_comoments<const CORRELATION: bool>(pairs: impl Iterator<Item = (f64, f64)>, n: usize) -> [Wide; 3] {
    let [mut x, mut y, mut xy, mut xx, mut yy]: [WideSum; 5] = Default::default();
    for (a, b) in pairs {
        if !(a.is_finite() && b.is_finite()) {
            return [Wide::of(f64::NAN); 3];
        }
        let (a, b) = (Wide::of(a), Wide::of(b));
        x.add(a);
        y.add(b);
        xy.add_float_product(a, b);
        if CORRELATION {
            xx.add_float_product(a, a);
            yy.add_float_product(b, b);
        }
    }
    let cross = xy.comoment(&x, &y, n);
    if CORRELATION {
        [xx.comoment(&x, &x, n), yy.comoment(&y, &y, n), cross]
    } else {
        [Wide::of(0.0), Wide::of(0.0), cross]
    }
}

/// Pairwise Pearson correlation (pandas `corr`); NaN with fewer than two finite
/// pairs or a zero-variance input. `x` / `y` are aligned positionally. The result is
/// a ratio of second moments, so it does not depend on either side's scale: where a
/// moment leaves the normal `f64` range (squared deviations beyond `1e±154`, or their
/// product) it is read from deviations with separate binary exponents.
pub fn corr(x: &[f64], y: &[f64]) -> f64 {
    let p = pairs(x, y);
    let n = p.len();
    if n < 2 {
        return f64::NAN;
    }
    let rows = p.iter().copied();
    correlation_from(deviation_sums(rows.clone()), false, || recover_correlation(rows, n))
}

/// The two squared sums and the cross sum, all formed around the same centers.
#[doc(hidden)]
pub fn deviation_sums(pairs: impl Iterator<Item = (f64, f64)> + Clone) -> [f64; 3] {
    let [mx, my] = Center::of_rows(pairs.clone().map(|(a, b)| [a, b]));
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for (a, b) in pairs {
        let (dx, dy) = (mx.deviation(a), my.deviation(b));
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }
    // Cauchy–Schwarz bounds the sum of the absolute cross products.
    [sxx, syy, cross_or_recover(sxy, (sxx * syy).sqrt())]
}

#[inline(always)]
fn read_correlation([sxx, syy, sxy]: [f64; 3], exact_zero: bool) -> Option<f64> {
    let product = sxx * syy;
    if product.is_normal() && sxx.min(syy) >= LOWEST_MOMENT && (exact_zero || trusted_cross(sxy)) {
        // The product under one root also preserves exact self-correlation.
        Some((sxy / product.sqrt()).clamp(-1.0, 1.0))
    } else {
        None
    }
}

/// Read a correlation from ordinary or sliding sums with the same cross-sum
/// reliability check as covariance.
#[doc(hidden)]
#[inline]
pub fn correlation_from(sums: [f64; 3], exact_zero: bool, recover: impl FnOnce() -> f64) -> f64 {
    read_correlation(sums, exact_zero).unwrap_or_else(recover)
}

#[cold]
#[inline(never)]
#[doc(hidden)]
pub fn recover_correlation(pairs: impl Iterator<Item = (f64, f64)> + Clone, n: usize) -> f64 {
    let x = BinaryScale::of(pairs.clone().map(|(x, _)| x));
    let y = BinaryScale::of(pairs.clone().map(|(_, y)| y));
    let rows: Vec<_> = pairs.clone().map(|(a, b)| (x.down(a), y.down(b))).collect();
    if let Some(result) = read_correlation(deviation_sums(rows.iter().copied()), false) {
        return result;
    }
    correlation_wide(wide_comoments::<true>(pairs, n))
}

/// The power of two a magnitude is scaled by to land in `[1, 2)` — dividing by it is
/// exact. A subnormal magnitude takes the smallest normal power; zero has none (1).
pub fn binade(magnitude: f64) -> f64 {
    let power = f64::from_bits(magnitude.to_bits() & 0x7ff0_0000_0000_0000);
    if power > 0.0 {
        power
    } else if magnitude > 0.0 {
        f64::MIN_POSITIVE
    } else {
        1.0
    }
}

/// Read an already recovered set of centered moments.
#[doc(hidden)]
pub fn correlation_wide([sxx, syy, sxy]: [Wide; 3]) -> f64 {
    (sxy / (sxx * syy).sqrt()).value().clamp(-1.0, 1.0)
}

/// How tied values share ranks (pandas `rank(method=)`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RankMethod {
    /// Mean of the tied positions (pandas default).
    Average,
    /// Lowest tied position.
    Min,
    /// Highest tied position.
    Max,
    /// Distinct, in order of appearance.
    First,
    /// Ties share one rank; the next group is +1 (no gaps).
    Dense,
}

/// Rank the finite values (pandas `rank`, 1-based, `na_option='keep'` so NaN
/// stays NaN). `pct` divides by the count of finite values (max dense rank for
/// `Dense`).
pub fn rank(v: &[f64], method: RankMethod, ascending: bool, pct: bool) -> Vec<f64> {
    rank_by(
        v.len(),
        |i| !v[i].is_nan(),
        |a, b| v[a].partial_cmp(&v[b]).unwrap(),
        method,
        ascending,
        pct,
    )
}

/// Order-based rank over `n` positions, driven by an `is_valid` predicate and a
/// total `cmp` over present positions — so the one rank algorithm (tie handling,
/// `pct`) serves every ordered dtype (numeric by value, `str` lexically,
/// `datetime` by raw `i64`), not just `f64`. Invalid positions rank `NaN`; `cmp`
/// is only ever called on positions that pass `is_valid`.
pub fn rank_by(
    n: usize,
    is_valid: impl Fn(usize) -> bool,
    cmp: impl Fn(usize, usize) -> Ordering,
    method: RankMethod,
    ascending: bool,
    pct: bool,
) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..n).filter(|&i| is_valid(i)).collect();
    let cnt = idx.len();
    // Sort surviving positions by value (stable, so `First` keeps input order).
    idx.sort_by(|&a, &b| {
        let o = cmp(a, b);
        if ascending {
            o
        } else {
            o.reverse()
        }
    });

    let mut out = vec![f64::NAN; n];
    let mut dense_rank = 0.0;
    let mut i = 0;
    while i < idx.len() {
        // [i, j) is a run of tied values (equal regardless of sort direction).
        let mut j = i + 1;
        while j < idx.len() && cmp(idx[j], idx[i]) == Ordering::Equal {
            j += 1;
        }
        dense_rank += 1.0;
        for (k, &pos) in idx[i..j].iter().enumerate() {
            out[pos] = match method {
                RankMethod::Average => (i + j + 1) as f64 / 2.0, // mean of 1-based [i+1, j]
                RankMethod::Min => (i + 1) as f64,
                RankMethod::Max => j as f64,
                RankMethod::First => (i + k + 1) as f64,
                RankMethod::Dense => dense_rank,
            };
        }
        i = j;
    }

    if pct && cnt > 0 {
        let denom = if method == RankMethod::Dense {
            dense_rank
        } else {
            cnt as f64
        };
        for x in out.iter_mut() {
            if !x.is_nan() {
                *x /= denom;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mean_past_the_range_on_the_way_is_its_own_and_a_missing_value_stays() {
        assert_eq!(mean(&[f64::MAX, f64::MAX, f64::MAX]), f64::MAX);
        assert_eq!(mean(&[1.0, 2.0]), 1.5);
        assert!(mean(&[]).is_nan());
        assert_eq!(mean(&[f64::INFINITY, f64::MAX]), f64::INFINITY);
        assert!(mean(&[f64::INFINITY, f64::NEG_INFINITY]).is_nan());
    }

    fn nan() -> f64 {
        f64::NAN
    }

    #[test]
    fn correlation_does_not_depend_on_either_scale() {
        let (x, y) = ([1.0, 2.0, 3.0, 5.0], [1.0, 3.0, 2.0, 5.0]);
        let want = corr(&x, &y);
        assert!(want > 0.5 && want < 1.0);
        let scaled = |v: &[f64], k: f64| v.iter().map(|a| a * k).collect::<Vec<_>>();
        for (kx, ky) in [(1e100, 1e100), (1e-100, 1e-100), (1e160, 1e160), (1e-170, 1e-170), (1e100, 1e160),
            (1e160, 1e-160), (1e300, 1.0), (5e-324, 1.0), (1e307, 1e307), (3e307, 3e307)] {
            let (sx, sy) = (scaled(&x, kx), scaled(&y, ky));
            let got = corr(&sx, &sy);
            assert!((got - want).abs() <= 1e-14, "{kx} {ky}: {got}");
            assert_eq!(corr(&sx, &sx), 1.0, "{kx}");
            assert_eq!(corr(&sx, &scaled(&sx, -1.0)), -1.0, "{kx}");
        }
        // the review's cases: an overflowed product was 0.0, an underflowed one ±1.0
        assert_eq!(corr(&[1e100, 2e100, 3e100], &[1e100, 2e100, 3e100]), 1.0);
        assert_eq!(corr(&[1e-100, 2e-100, 3e-100], &[1e-100, 3e-100, 2e-100]), 0.5);
        // a constant side has no correlation at any magnitude; an ordinary one keeps its bits
        for flat in [1e-200, 0.0, 1e200, 5e-324] {
            assert!(corr(&[flat; 4], &y).is_nan() && corr(&y, &[flat; 4]).is_nan(), "{flat}");
        }
        let (sxy, sxx, syy) = (7.75f64, 8.75f64, 8.75f64);
        assert_eq!(want.to_bits(), (sxy / (sxx * syy).sqrt()).to_bits());
    }

    #[test]
    fn a_binade_is_the_power_of_two_under_a_magnitude() {
        for (magnitude, power) in [(1.0, 1.0), (1.999, 1.0), (2.0, 2.0), (1e154, 2f64.powi(511)), (0.75, 0.5),
            (f64::MAX, 2f64.powi(1023)), (f64::MIN_POSITIVE, f64::MIN_POSITIVE), (5e-324, f64::MIN_POSITIVE), (0.0, 1.0)] {
            assert_eq!(binade(magnitude), power, "{magnitude}");
        }
    }

    #[test]
    fn order_statistics_of_extreme_finite_values_stay_finite() {
        assert!(sorted_median(&[]).is_nan());
        assert_eq!(sorted_median(&[1.0, 2.0, 3.0]), 2.0);
        assert_eq!(sorted_median(&[-1e308, 1e308]), 0.0);
        assert_eq!(sorted_median(&[1e308, 1e308]), 1e308);
        assert_eq!(sorted_quantile(&[-1e308, 1e308], 0.25), -5e307);
        assert_eq!(sorted_quantile(&[1.0, 3.0], 0.25), 1.5);
        assert!(sorted_quantile(&[1.0, f64::INFINITY], 0.5).is_infinite());
    }

    #[test]
    fn constant_samples_are_centered_exactly() {
        assert!(Center::of(std::iter::empty()).deviation(0.0).is_nan());
        assert_eq!(Center::of([101.37; 20].into_iter()).deviation(101.37), 0.0);
        assert_eq!(Center::of([1.0, 2.0].into_iter()).deviation(1.5), 0.0);
        let flat = [101.37; 20];
        assert_eq!((var(&flat), sem(&flat), skew(&flat), kurt(&flat)), (0.0, 0.0, 0.0, 0.0));
        assert_eq!(cov(&flat, &flat), 0.0);
        assert!(corr(&flat, &flat).is_nan());
        assert!(var(&[1.0]).is_nan());
    }

    fn eq(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(&x, &y)| (x == y) || (x.is_nan() && y.is_nan()))
    }

    #[test]
    fn cumulatives_skip_nan() {
        assert!(eq(&cumsum(&[1.0, nan(), 2.0, 3.0]).unwrap(), &[1.0, nan(), 3.0, 6.0]));
        assert!(eq(&cummax(&[1.0, nan(), 2.0, 4.0]), &[1.0, nan(), 2.0, 4.0]));
        assert!(eq(&cummin(&[3.0, nan(), 1.0, 2.0]), &[3.0, nan(), 1.0, 1.0]));
        assert!(eq(&cumprod(&[1.0, nan(), 2.0, 4.0]).unwrap(), &[1.0, nan(), 2.0, 8.0]));
        // leading NaN: accumulator stays unset until the first finite value
        assert!(eq(&cummax(&[nan(), 5.0, 3.0]), &[nan(), 5.0, 5.0]));
        assert!(eq(&cumsum(&[]).unwrap(), &[]));
        // integer overflow is an error, never a wrap
        assert!(cumsum(&[i64::MAX, 1]).is_err());
        assert!(cumprod(&[i64::MAX, 2]).is_err());
        assert!(abs(&[i64::MIN]).is_err());
        assert_eq!(abs(&[-2_i64, 3]).unwrap(), vec![2, 3]);
        assert!(eq(&abs(&[-2.0, nan()]).unwrap(), &[2.0, nan()]));
    }

    #[test]
    fn reductions_skip_missing_and_preserve_dtype() {
        // float: skip NaN; empty/all-NaN -> identity
        assert_eq!(prod(&[1.0, nan(), 2.0, 3.0]), Ok(6.0));
        assert_eq!(prod(&[nan(), nan()]), Ok(1.0));
        assert_eq!(prod::<f64>(&[]), Ok(1.0));
        assert_eq!(sum(&[1.0, nan(), 2.0, 3.0]), Ok(6.0));
        assert_eq!(sum::<f64>(&[]), Ok(0.0));
        // int: native i64, checked (an overflow is an error, never a wrap)
        assert_eq!(sum(&[1_i64, 2, 3]), Ok(6));
        assert_eq!(prod(&[2_i64, 3, 4]), Ok(24));
        assert!(sum(&[i64::MAX, 1]).is_err());
        assert!(prod(&[i64::MAX, 2]).is_err());
        // extreme: skip NaN, None when empty/all-missing
        assert_eq!(extreme(&[3.0, nan(), 1.0, 2.0], false), Some(1.0));
        assert_eq!(extreme(&[3.0, nan(), 1.0, 2.0], true), Some(3.0));
        assert_eq!(extreme(&[1_i64, 5, 2], true), Some(5));
        assert_eq!(extreme::<f64>(&[], false), None);
        assert_eq!(extreme(&[nan(), nan()], true), None);
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * a.abs().max(1.0)
    }

    #[test]
    fn moments_match_pandas() {
        // values cross-checked against pandas 3.0
        let v = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        assert!(close(sem(&v), 0.755_928_946_018));
        assert!(close(skew(&v), 0.818_487_553_4));
        assert!(close(kurt(&v), 0.940_625));
        // NaN is skipped before counting
        assert!(close(sem(&[2.0, nan(), 4.0]), sem(&[2.0, 4.0])));
        // too-few-values guards
        assert!(sem(&[5.0]).is_nan());
        assert!(skew(&[1.0, 2.0]).is_nan());
        assert!(kurt(&[1.0, 2.0, 3.0]).is_nan());
        // zero-variance samples -> 0.0
        assert_eq!(skew(&[3.0, 3.0, 3.0]), 0.0);
        assert_eq!(kurt(&[3.0, 3.0, 3.0, 3.0]), 0.0);
    }

    #[test]
    fn rank_methods_and_pct() {
        use RankMethod::*;
        let v = [3.0, 1.0, 1.0, 2.0, nan()];
        let r = |m, asc, pct| rank(&v, m, asc, pct);
        assert!(eq(&r(Average, true, false), &[4.0, 1.5, 1.5, 3.0, nan()]));
        assert!(eq(&r(Min, true, false), &[4.0, 1.0, 1.0, 3.0, nan()]));
        assert!(eq(&r(Max, true, false), &[4.0, 2.0, 2.0, 3.0, nan()]));
        assert!(eq(&r(First, true, false), &[4.0, 1.0, 2.0, 3.0, nan()]));
        assert!(eq(&r(Dense, true, false), &[3.0, 1.0, 1.0, 2.0, nan()]));
        // descending
        assert!(eq(&r(Min, false, false), &[1.0, 3.0, 3.0, 2.0, nan()]));
        // pct: average / count(=4); dense / max-dense(=3)
        assert!(eq(&r(Average, true, true), &[1.0, 0.375, 0.375, 0.75, nan()]));
        assert!(eq(&r(Dense, true, true), &[1.0, 1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0, nan()]));
        // all-NaN: every rank is NaN, pct is a no-op
        assert!(eq(&rank(&[nan(), nan()], Average, true, true), &[nan(), nan()]));
    }

    #[test]
    fn corr_cov_pairwise() {
        assert!(close(corr(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]), 1.0));
        assert!(close(corr(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0]), -1.0));
        assert!(close(cov(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]), 1.0)); // == sample var
        // NaN pairs are dropped (drops index 1 -> corr([1,3],[1,3]) == 1)
        assert!(close(corr(&[1.0, nan(), 3.0], &[1.0, 5.0, 3.0]), 1.0));
        // guards: fewer than two pairs / zero variance -> NaN
        assert!(corr(&[1.0], &[2.0]).is_nan());
        assert!(cov(&[1.0], &[2.0]).is_nan());
        assert!(corr(&[1.0, 1.0, 1.0], &[1.0, 2.0, 3.0]).is_nan());
    }

    #[test]
    fn select_picks_per_condition() {
        let cond = [true, false, true];
        let a = [1.0, 2.0, 3.0];
        let b = [10.0, 20.0, 30.0];
        assert_eq!(select(&cond, &a, &b), vec![1.0, 20.0, 3.0]);
        // backs `mask` by swapping the branches
        assert_eq!(select(&cond, &b, &a), vec![10.0, 2.0, 30.0]);
    }

    #[test]
    fn skew_recovers_third_moment_cancellation_and_extreme_scales() {
        // [1.0, -1.0, eps] has exact skew = -3*eps + O(eps^3); rounded deviations
        // erase the mean shift for small eps and flip the sign by 30+ orders.
        for eps in [1e-15, 1e-16, 1e-20, 1e-100] {
            let expected = -3.0 * eps;
            let got = skew(&[1.0, -1.0, eps]);
            assert!((got - expected).abs() <= 1e-14 * expected.abs(), "eps={eps}: {got:e} vs {expected:e}");
        }
        // Extreme magnitudes where binary scaling either preserves rows ([-1e308, 1e308, 1e200])
        // or underflows the small term ([-1e308, 1e308, 1e-10]).
        let got_200 = skew(&[-1e308, 1e308, 1e200]);
        assert!((got_200 - (-3e-108)).abs() <= 1e-14 * 3e-108, "{got_200:e}");
        let got_sub = skew(&[-1e308, 1e308, 1e-10]);
        assert!((got_sub - (-3.000_001e-318)).abs() <= 1e-6 * 3e-318, "{got_sub:e}");
        let got_100 = skew(&[1e100, -1e100, 1e-10]);
        assert!((got_100 - (-3e-110)).abs() <= 1e-14 * 3e-110, "{got_100:e}");
        // Exact symmetric sample -> 0.0; infinite element -> NaN; non-cancelled extreme -> exact scale invariance.
        assert_eq!(skew(&[1.0, -1.0, 0.0]), 0.0);
        assert!(skew(&[1.0, 2.0, f64::INFINITY]).is_nan());
        let base = [2.0, 4.0, 5.0];
        let scaled = base.map(|x| volas_numeric::ieee::shift(x, 600));
        assert_eq!(skew(&scaled).to_bits(), skew(&base).to_bits());
        let cancelled = [1.0, -1.0, 1e-16];
        let cancelled_scaled = cancelled.map(|x| volas_numeric::ieee::shift(x, 600));
        assert_eq!(skew(&cancelled_scaled).to_bits(), skew(&cancelled).to_bits());
    }
}
