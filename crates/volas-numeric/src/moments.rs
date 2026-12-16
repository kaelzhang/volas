//! Whole-sample floating-point moments and sorted order statistics.

use crate::exact::Center;
use crate::ieee::{binade, is_moment_safe, BinaryScale, MOMENT_LOWEST};
#[cfg(test)]
use crate::ieee::shift;
use crate::wide::{Wide, WideExpansion};
use crate::partials::ordinary;
use crate::{SpillBudget, SpillExhausted};

/// Interpolation between adjacent ranks in a sorted sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantileMethod {
    Linear,
    Lower,
    Higher,
    Midpoint,
    Nearest,
}

impl QuantileMethod {
    /// Project a quantile from a nonempty, NaN-free sample ordered by
    /// [`f64::total_cmp`]. Exact ranks preserve the sample's original bits.
    pub fn project_sorted(self, len: usize, q: f64, select: impl Fn(usize) -> f64) -> f64 {
        let position = q * (len - 1) as f64;
        let low = position.floor() as usize;
        let high = position.ceil() as usize;
        if low == high {
            return select(low);
        }
        match self {
            Self::Lower => select(low),
            Self::Higher => select(high),
            Self::Nearest => select(position.round_ties_even() as usize),
            Self::Midpoint => crate::algebra::midpoint(select(low), select(high)),
            Self::Linear => {
                let left = select(low);
                let right = select(high);
                if left == right {
                    return left;
                }
                let fraction = position - low as f64;
                let span = right - left;
                if span.is_finite() {
                    left + fraction * span
                } else {
                    (1.0 - fraction) * left + fraction * right
                }
            }
        }
    }
}

/// The linear-interpolated quantile of a nonempty, NaN-free sample ordered by
/// [`f64::total_cmp`]. Interpolation between opposite infinities yields NaN.
pub fn sorted_quantile(sorted: &[f64], q: f64) -> f64 {
    QuantileMethod::Linear.project_sorted(sorted.len(), q, |rank| sorted[rank])
}

/// The median of an ascending, NaN-free `sorted` sample (NaN when empty): the
/// middle value, or the mean of the two middle values as `(a + b) / 2` (NumPy's
/// arithmetic) — `a/2 + b/2` only when that sum of two finite values overflows
/// (`[1e308, 1e308]` has median `1e308`).
pub fn sorted_median(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    match n {
        0 => f64::NAN,
        n if n % 2 == 1 => sorted[n / 2],
        n => crate::algebra::midpoint(sorted[n / 2 - 1], sorted[n / 2]),
    }
}

/// Variance of the present values with `ddof` delta degrees of freedom: the
/// squared deviations over `n - ddof`. Read out of range moments at their
/// sample's binary scale and restore that scale after the division. Exact-sum
/// recovery is bounded by `budget`.
pub fn try_var_ddof(v: &[f64], ddof: usize, budget: &SpillBudget) -> Result<f64, SpillExhausted> {
    let (value, scale) = try_variance_at_scale(v, ddof, budget)?;
    Ok(if scale == 1.0 { value } else { restore_product_scale(value, scale, scale) })
}

#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
fn try_squared_deviations(
    xs: impl Iterator<Item = f64> + Clone, budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    let center = Center::try_of(xs.clone(), budget)?;
    Ok(xs.map(|x| {
        let delta = center.deviation(x);
        delta * delta
    }).sum())
}

crate::fma_dispatch! {
fn try_variance_iter(
    xs: impl Iterator<Item = f64> + Clone, n: usize, ddof: usize, budget: &SpillBudget,
) -> Result<(f64, f64), SpillExhausted> {
    if n <= ddof {
        return Ok((f64::NAN, 1.0));
    }
    let dof = (n - ddof) as f64;
    let sum = try_squared_deviations(xs.clone(), budget)?;
    if (MOMENT_LOWEST..=f64::MAX).contains(&sum) {
        Ok((sum / dof, 1.0))
    } else {
        try_scaled_variance(xs, dof, budget)
    }
}
}

/// The variance of the sample divided by a power of two, and that power.
/// The ordinary sum is read at scale 1. Otherwise normalize the same sample
/// before computing its center or squaring any deviations.
fn try_variance_at_scale(
    v: &[f64], ddof: usize, budget: &SpillBudget,
) -> Result<(f64, f64), SpillExhausted> {
    if !v.iter().any(|x| x.is_nan()) {
        return try_variance_iter(v.iter().copied(), v.len(), ddof, budget);
    }
    let xs = v.iter().copied().filter(|x| !x.is_nan());
    let n = xs.clone().count();
    try_variance_iter(xs, n, ddof, budget)
}

#[cold]
#[inline(never)]
fn try_scaled_variance(
    xs: impl Iterator<Item = f64> + Clone, dof: f64, budget: &SpillBudget,
) -> Result<(f64, f64), SpillExhausted> {
    let scale = sample_scale(xs.clone());
    Ok((try_squared_deviations(xs.map(|x| x / scale), budget)? / dof, scale))
}

/// The mean of the present values `v` in their order (pandas `mean`; NaN when there are
/// none): `Σv / n`, and — where finite values carry the sum past the `f64` range
/// although their mean is a number — a separate exponent carries each subtotal
/// in the same order. An infinite value keeps the IEEE mean.
pub fn mean(v: &[f64]) -> f64 {
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    if mean.is_finite() || v.is_empty() { mean } else { mean_wide(v) }
}

/// [`mean`] whose plain sum is not finite.
#[cold]
#[inline(never)]
fn mean_wide(v: &[f64]) -> f64 {
    let mut special = 0.0;
    let mut has_nonfinite = false;
    for &x in v {
        if !x.is_finite() {
            has_nonfinite = true;
            special += x;
        }
    }
    if has_nonfinite {
        return special / v.len() as f64;
    }
    crate::algebra::wide_ordered_mean(v.iter().copied(), v.len() as f64)
}

/// Standard deviation with `ddof` delta degrees of freedom: the root of [`try_var_ddof`],
/// a number wherever the root fits `f64`, even if the variance does not.
/// Exact-sum recovery is bounded by `budget`.
pub fn try_std_ddof(v: &[f64], ddof: usize, budget: &SpillBudget) -> Result<f64, SpillExhausted> {
    let (root, scale) = try_std_at_scale(v, ddof, budget)?;
    Ok(root * scale)
}

/// Standard error of the mean with the standard deviation's ordinary rounding.
/// At the float range boundaries, apply the sample-size divisor before restoring scale.
pub fn try_sem_ddof(v: &[f64], ddof: usize, budget: &SpillBudget) -> Result<f64, SpillExhausted> {
    let count = v.iter().filter(|x| !x.is_nan()).count();
    let (root, scale) = try_std_at_scale(v, ddof, budget)?;
    let divisor = (count as f64).sqrt();
    let std = root * scale;
    Ok(if std.is_normal() { std / divisor } else { (root / divisor) * scale })
}

fn try_std_at_scale(v: &[f64], ddof: usize, budget: &SpillBudget) -> Result<(f64, f64), SpillExhausted> {
    let (value, scale) = try_variance_at_scale(v, ddof, budget)?;
    Ok((value.sqrt(), scale))
}

/// The power of two used to normalize a sample before taking its moments.
/// An all-zero sample has unit scale. An infinite input yields an infinite scale,
/// so its normalized value is NaN.
pub fn sample_scale(xs: impl Iterator<Item = f64>) -> f64 {
    let peak = xs.fold(0.0f64, |m, x| m.max(x.abs()));
    if peak == 0.0 { 1.0 } else { binade(peak) }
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

/// Read a higher moment once its second moment is in the range that keeps
/// powers up to the fourth representable. Otherwise the caller supplies recovery
/// in the same statistic's units and with its own empty or constant semantics.
#[inline(always)]
pub fn try_scale_free(
    xs: &[f64], moments: impl Fn(&[f64]) -> Result<(f64, f64), SpillExhausted>,
    read: impl Fn(f64, f64) -> f64, recover: impl FnOnce() -> Result<f64, SpillExhausted>,
) -> Result<f64, SpillExhausted> {
    let (m2, mk) = moments(xs)?;
    if is_moment_safe(m2) { Ok(read(m2, mk)) } else { recover() }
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

/// Adjusted Fisher-Pearson sample skewness (pandas `skew`) without O(rows) copies.
/// NaN with fewer than three finite values; 0.0 for a zero-variance sample.
/// Exact/wide recovery is bounded by `budget`.
pub fn try_skew(v: &[f64], budget: &SpillBudget) -> Result<f64, SpillExhausted> {
    if !v.iter().any(|x| x.is_nan()) {
        return try_skew_present(v, budget);
    }
    let xs = v.iter().copied().filter(|x| !x.is_nan());
    let n = xs.clone().count();
    try_skew_iter(xs, n, budget)
}

/// Sample skewness of a NaN-free slice (`len >= 3`), shared by whole-column
/// [`try_skew`] and direct windows. Finite constants return `0.0`; infinities return `NaN`.
pub fn try_skew_present(xs: &[f64], budget: &SpillBudget) -> Result<f64, SpillExhausted> {
    try_skew_iter(xs.iter().copied(), xs.len(), budget)
}

crate::fma_dispatch! {
fn try_skew_iter(
    xs: impl Iterator<Item = f64> + Clone, n: usize, budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    if n < 3 {
        return Ok(f64::NAN);
    }
    let nf = n as f64;
    let (sum2, sum3, magnitude) = Center::try_of(xs.clone(), budget)?.third_powers(xs.clone());
    let m2 = sum2 / nf;
    if is_moment_safe(m2) && trusted_third_moment(sum3, magnitude) {
        return Ok(read_skew_moments(nf, m2, sum3 / nf));
    }
    recover_skew(xs, n, m2, budget)
}
}

#[cold]
#[inline(never)]
fn recover_skew(
    xs: impl Iterator<Item = f64> + Clone, n: usize, m2: f64, budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    if xs.clone().any(|x| !x.is_finite()) {
        return Ok(f64::NAN);
    }
    let first = xs.clone().next().unwrap();
    if xs.clone().all(|x| x == first) {
        return Ok(0.0);
    }
    if !is_moment_safe(m2) {
        let scale = BinaryScale::of(xs.clone());
        let scaled = xs.clone().map(|x| scale.down(x));
        let nf = n as f64;
        let (sum2, sum3, magnitude) = Center::try_of(scaled.clone(), budget)?.third_powers(scaled);
        if trusted_third_moment(sum3, magnitude) {
            return Ok(read_skew_moments(nf, sum2 / nf, sum3 / nf));
        }
    }
    wide_skew(xs, n, budget)
}

#[cold]
#[inline(never)]
fn wide_skew(xs: impl Iterator<Item = f64>, n: usize, budget: &SpillBudget) -> Result<f64, SpillExhausted> {
    let empty = || WideExpansion::with_budget(budget);
    let (mut p1, mut p2, mut p3) = (empty(), empty(), empty());
    for x in xs {
        let mut input = empty();
        input.try_add_f64(x)?;
        let mut square = empty();
        square.try_add_product(&input, &input, 1.0)?;
        p1.try_add_scaled(&input, 1.0)?;
        p2.try_add_scaled(&square, 1.0)?;
        p3.try_add_product(&square, &input, 1.0)?;
    }
    let nf = n as f64;
    let mut sum_squared = empty();
    sum_squared.try_add_product(&p1, &p1, 1.0)?;
    let second = p2.try_scaled(nf)?;
    let mut centered = second.try_clone()?;
    centered.try_add_scaled(&sum_squared, -1.0)?;
    let variance = centered.try_mean(n)? / Wide::of(nf);
    let cube = p3.try_centered_cube(&p1, &second, &sum_squared, nf)?;
    try_read_wide_skew(variance, cube, n)
}

/// Read skewness from a nonzero exact wide variance `m2 = Σδ²/n` and exact
/// unrounded centered cube `n²·Σx³ − 3n·Σx·Σx² + 2·(Σx)³`.
#[doc(hidden)]
pub fn try_read_wide_skew(
    variance: Wide, cube: WideExpansion<'_>, n: usize,
) -> Result<f64, SpillExhausted> {
    let nf = n as f64;
    let count = Wide::of(nf);
    let higher = cube.try_mean(n)? / count / count;
    let (v, exponent) = variance.parts();
    let scale = exponent.div_euclid(2);
    let m2 = if exponent & 1 == 0 { v } else { v * 2.0 };
    let scaled_higher = higher.at(scale * 3);
    let value = read_skew_moments(nf, m2, scaled_higher);
    if (!scaled_higher.is_normal() || !value.is_normal()) && !higher.is_zero() {
        return read_exact_skew(cube, nf, m2, Wide::new(1.0, scale));
    }
    Ok(value)
}

/// Bias-corrected excess kurtosis from a wide variance and fourth centered moment.
#[doc(hidden)]
pub fn read_wide_kurt(variance: Wide, higher: Wide, count: usize) -> f64 {
    let (v, exponent) = variance.parts();
    let m2 = if exponent & 1 == 0 { v } else { v * 2.0 };
    crate::window::read_kurt(count as f64, m2, higher.at(exponent.div_euclid(2) * 4))
}

/// Round a subnormal or near-subnormal asymmetry only after the variance and bias correction.
#[cold]
#[inline(never)]
fn read_exact_skew(cube: WideExpansion<'_>, n: f64, m2: f64, scale: Wide) -> Result<f64, SpillExhausted> {
    let divisor = Wide::of(m2.powf(1.5) * n * n * n / skew_correction(n))
        * scale
        * scale
        * scale;
    cube.try_divided_by(divisor)
}

/// Bias-corrected excess kurtosis (pandas `kurt`, Fisher's definition) without O(rows) copies.
/// NaN with fewer than four finite values; 0.0 for a zero-variance sample.
/// Exact-sum recovery is bounded by `budget`.
pub fn try_kurt(v: &[f64], budget: &SpillBudget) -> Result<f64, SpillExhausted> {
    if !v.iter().any(|x| x.is_nan()) {
        return try_kurt_iter(v.iter().copied(), v.len(), budget);
    }
    let xs = v.iter().copied().filter(|x| !x.is_nan());
    let n = xs.clone().count();
    try_kurt_iter(xs, n, budget)
}

crate::fma_dispatch! {
fn try_kurt_iter(
    xs: impl Iterator<Item = f64> + Clone, n: usize, budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    if n < 4 {
        return Ok(f64::NAN);
    }
    let nf = n as f64;
    let read = |m2: f64, m4: f64| {
        let num = nf * (nf + 1.0) * (nf - 1.0) * m4;
        let den = (nf - 2.0) * (nf - 3.0) * m2 * m2;
        let adj = 3.0 * (nf - 1.0).powi(2) / ((nf - 2.0) * (nf - 3.0));
        num / den - adj
    };
    let (m2, m4) = Center::try_of(xs.clone(), budget)?.fourth_powers(xs.clone());
    if is_moment_safe(m2) {
        return Ok(read(m2, m4));
    }
    recover_kurt(xs, budget, read)
}
}

#[cold]
#[inline(never)]
fn recover_kurt(
    xs: impl Iterator<Item = f64> + Clone, budget: &SpillBudget,
    read: impl Fn(f64, f64) -> f64,
) -> Result<f64, SpillExhausted> {
    let scale = sample_scale(xs.clone());
    let scaled = xs.map(|x| x / scale);
    let (m2, m4) = Center::try_of(scaled.clone(), budget)?.fourth_powers(scaled);
    Ok(if m2 == 0.0 { 0.0 } else { read(m2, m4) })
}

/// Pairwise covariance with `ddof` delta degrees of freedom without O(rows) copies;
/// NaN with at most `ddof` present pairs or when a retained pair contains infinity.
/// If the product sum leaves its useful range, retain a separate exponent for each product,
/// bounding exact/wide recovery by `budget`.
pub fn try_cov(
    x: &[f64], y: &[f64], ddof: usize, budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    let len = x.len().min(y.len());
    let (x, y) = (&x[..len], &y[..len]);
    if !x.iter().any(|a| a.is_nan()) && !y.iter().any(|b| b.is_nan()) {
        return try_cov_iter(x.iter().copied().zip(y.iter().copied()), len, ddof, budget);
    }
    let rows = x.iter().copied().zip(y.iter().copied()).filter(|(a, b)| !a.is_nan() && !b.is_nan());
    let n = rows.clone().count();
    try_cov_iter(rows, n, ddof, budget)
}

fn try_cov_iter(
    rows: impl Iterator<Item = (f64, f64)> + Clone, n: usize, ddof: usize,
    budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    if n <= ddof {
        return Ok(f64::NAN);
    }
    let sum = try_deviation_products(rows.clone(), budget)?;
    try_covariance_from(sum, n - ddof, false, || {
        try_recover_covariance(rows, n, n - ddof, budget)
    })
}

crate::fma_dispatch! {
pub fn try_deviation_products(
    pairs: impl Iterator<Item = (f64, f64)> + Clone, budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    let [mx, my] = Center::try_of_rows(pairs.clone().map(|(a, b)| [a, b]), budget)?;
    let (mut cross, mut magnitude) = (0.0, 0.0);
    for (a, b) in pairs {
        let product = mx.deviation(a) * my.deviation(b);
        cross += product;
        magnitude += product.abs();
    }
    Ok(cross_or_recover(cross, magnitude))
}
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
    (MOMENT_LOWEST..=f64::MAX).contains(&sum.abs())
}

/// Read a cross sum, whether reduced in row order or maintained by a slide.
/// A certified zero from exact, in-range products needs no recovery.
#[inline]
pub(crate) fn covariance_from(sum: f64, dof: usize, exact_zero: bool, recover: impl FnOnce() -> f64) -> f64 {
    ordinary(try_covariance_from(sum, dof, exact_zero, || Ok(recover())))
}

pub fn try_covariance_from(
    sum: f64, dof: usize, exact_zero: bool, recover: impl FnOnce() -> Result<f64, SpillExhausted>,
) -> Result<f64, SpillExhausted> {
    if exact_zero || trusted_cross(sum) { Ok(sum / dof as f64) } else { recover() }
}

pub fn try_recover_covariance(
    pairs: impl Iterator<Item = (f64, f64)> + Clone, n: usize, dof: usize,
    budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    let x = BinaryScale::of(pairs.clone().map(|(x, _)| x));
    let y = BinaryScale::of(pairs.clone().map(|(_, y)| y));
    let scaled = pairs.clone().map(|(a, b)| (x.down(a), y.down(b)));
    let sum = try_deviation_products(scaled, budget)?;
    if trusted_cross(sum) {
        return Ok(x.product(y).restore(sum / dof as f64, 1));
    }
    Ok((wide_comoments::<false>(pairs, n, budget)?[2] / Wide::of(dof as f64)).value())
}

/// Center exact product sums before rounding any moment. Independent exponents
/// preserve small cross terms even when no common scaling holds all rows.
#[cold]
#[inline(never)]
fn wide_comoments<const CORRELATION: bool>(
    pairs: impl Iterator<Item = (f64, f64)>, n: usize, budget: &SpillBudget,
) -> Result<[Wide; 3], SpillExhausted> {
    let [mut x, mut y, mut xy, mut xx, mut yy] = std::array::from_fn(|_| WideExpansion::with_budget(budget));
    for (a, b) in pairs {
        if !(a.is_finite() && b.is_finite()) {
            return Ok([Wide::of(f64::NAN); 3]);
        }
        let (a, b) = (Wide::of(a), Wide::of(b));
        x.try_add(a)?;
        y.try_add(b)?;
        xy.try_add_float_product(a, b)?;
        if CORRELATION {
            xx.try_add_float_product(a, a)?;
            yy.try_add_float_product(b, b)?;
        }
    }
    let cross = xy.try_comoment(&x, &y, n)?;
    Ok(if CORRELATION {
        [xx.try_comoment(&x, &x, n)?, yy.try_comoment(&y, &y, n)?, cross]
    } else {
        [Wide::of(0.0), Wide::of(0.0), cross]
    })
}

/// Pairwise Pearson correlation (pandas `corr`) without O(rows) copies; NaN with fewer than
/// two finite pairs or a zero-variance input. `x` / `y` are aligned positionally. Exact/wide
/// recovery is bounded by `budget`.
pub fn try_corr(x: &[f64], y: &[f64], budget: &SpillBudget) -> Result<f64, SpillExhausted> {
    let len = x.len().min(y.len());
    let (x, y) = (&x[..len], &y[..len]);
    if !x.iter().any(|a| a.is_nan()) && !y.iter().any(|b| b.is_nan()) {
        return try_corr_iter(x.iter().copied().zip(y.iter().copied()), len, budget);
    }
    let rows = x.iter().copied().zip(y.iter().copied()).filter(|(a, b)| !a.is_nan() && !b.is_nan());
    let n = rows.clone().count();
    try_corr_iter(rows, n, budget)
}

fn try_corr_iter(
    rows: impl Iterator<Item = (f64, f64)> + Clone, n: usize, budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    if n < 2 {
        return Ok(f64::NAN);
    }
    let sums = try_deviation_sums(rows.clone(), budget)?;
    try_correlation_from(sums, false, || {
        try_recover_correlation(rows, n, budget)
    })
}

crate::fma_dispatch! {
pub fn try_deviation_sums(
    pairs: impl Iterator<Item = (f64, f64)> + Clone, budget: &SpillBudget,
) -> Result<[f64; 3], SpillExhausted> {
    let [mx, my] = Center::try_of_rows(pairs.clone().map(|(a, b)| [a, b]), budget)?;
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for (a, b) in pairs {
        let (dx, dy) = (mx.deviation(a), my.deviation(b));
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }
    // Cauchy–Schwarz bounds the sum of the absolute cross products.
    Ok([sxx, syy, cross_or_recover(sxy, (sxx * syy).sqrt())])
}
}

#[inline(always)]
pub(crate) fn read_correlation([sxx, syy, sxy]: [f64; 3], exact_zero: bool) -> Option<f64> {
    let product = sxx * syy;
    if product.is_normal() && sxx.min(syy) >= MOMENT_LOWEST && (exact_zero || trusted_cross(sxy)) {
        // The product under one root also preserves exact self-correlation.
        Some((sxy / product.sqrt()).clamp(-1.0, 1.0))
    } else {
        None
    }
}

/// Read a correlation from ordinary or sliding sums with the same cross-sum
/// reliability check as covariance.
#[inline]
pub(crate) fn correlation_from(sums: [f64; 3], exact_zero: bool, recover: impl FnOnce() -> f64) -> f64 {
    ordinary(try_correlation_from(sums, exact_zero, || Ok(recover())))
}

pub fn try_correlation_from(
    sums: [f64; 3], exact_zero: bool, recover: impl FnOnce() -> Result<f64, SpillExhausted>,
) -> Result<f64, SpillExhausted> {
    match read_correlation(sums, exact_zero) {
        Some(value) => Ok(value),
        None => recover(),
    }
}

pub fn try_recover_correlation(
    pairs: impl Iterator<Item = (f64, f64)> + Clone, n: usize,
    budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    let x = BinaryScale::of(pairs.clone().map(|(x, _)| x));
    let y = BinaryScale::of(pairs.clone().map(|(_, y)| y));
    let scaled = pairs.clone().map(|(a, b)| (x.down(a), y.down(b)));
    if let Some(result) = read_correlation(try_deviation_sums(scaled, budget)?, false) {
        return Ok(result);
    }
    Ok(correlation_wide(wide_comoments::<true>(pairs, n, budget)?))
}

/// Read an already recovered set of centered moments.
#[doc(hidden)]
pub fn correlation_wide([sxx, syy, sxy]: [Wide; 3]) -> f64 {
    (sxy / (sxx * syy).sqrt()).value().clamp(-1.0, 1.0)
}

/// Normalize an already staged sample by its largest binade.
#[doc(hidden)]
pub fn scale_in_place(rows: &mut [f64]) -> f64 {
    #[cfg(any(test, volas_test_work))]
    crate::exact::work::count_work(rows.len());
    let scale = sample_scale(rows.iter().copied());
    for row in rows {
        *row /= scale;
    }
    scale
}

#[cfg(test)]
mod tests {
    use super::*;

    fn var_ddof(v: &[f64], ddof: usize) -> f64 {
        try_var_ddof(v, ddof, &SpillBudget::new(1 << 20)).unwrap()
    }
    fn std_ddof(v: &[f64], ddof: usize) -> f64 {
        try_std_ddof(v, ddof, &SpillBudget::new(1 << 20)).unwrap()
    }
    fn skew(v: &[f64]) -> f64 {
        try_skew(v, &SpillBudget::new(1 << 20)).unwrap()
    }
    fn kurt(v: &[f64]) -> f64 {
        try_kurt(v, &SpillBudget::new(1 << 20)).unwrap()
    }
    fn cov(x: &[f64], y: &[f64], ddof: usize) -> f64 {
        try_cov(x, y, ddof, &SpillBudget::new(1 << 20)).unwrap()
    }
    fn corr(x: &[f64], y: &[f64]) -> f64 {
        try_corr(x, y, &SpillBudget::new(1 << 20)).unwrap()
    }

    #[test]
    fn standard_deviation_stays_finite_when_the_variance_overflows() {
        let value = 2_f64.powi(600);
        assert_eq!(var_ddof(&[-value, value], 0), f64::INFINITY);
        assert_eq!(std_ddof(&[-value, value], 0), value);
    }

    #[test]
    fn wide_covariance_rejects_an_infinite_pair() {
        assert!(cov(&[1.0, f64::INFINITY], &[2.0, 3.0], 0).is_nan());
    }

    #[test]
    fn a_mean_past_the_range_on_the_way_is_its_own_and_a_missing_value_stays() {
        assert_eq!(mean(&[f64::MAX, f64::MAX, f64::MAX]), f64::MAX);
        assert_eq!(mean(&[1.0, 2.0]), 1.5);
        assert!(mean(&[]).is_nan());
        assert_eq!(mean(&[f64::INFINITY, f64::MAX]), f64::INFINITY);
        assert!(mean(&[f64::INFINITY, f64::NEG_INFINITY]).is_nan());
    }

    #[test]
    fn quantile_between_equal_infinities_is_infinite() {
        assert_eq!(sorted_quantile(&[f64::INFINITY, f64::INFINITY], 0.5), f64::INFINITY);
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
        // the extreme-magnitude cases: an overflowed product was 0.0, an underflowed one ±1.0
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
            assert_eq!(sample_scale(std::iter::once(magnitude)), power, "{magnitude}");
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
        assert!(Center::try_of(std::iter::empty(), &SpillBudget::new(1 << 20)).unwrap().deviation(0.0).is_nan());
        assert_eq!(Center::try_of([101.37; 20].into_iter(), &SpillBudget::new(1 << 20)).unwrap().deviation(101.37), 0.0);
        assert_eq!(Center::try_of([1.0, 2.0].into_iter(), &SpillBudget::new(1 << 20)).unwrap().deviation(1.5), 0.0);
        let flat = [101.37; 20];
        let sem_of = |xs: &[f64]| std_ddof(xs, 1) / (xs.iter().filter(|x| !x.is_nan()).count() as f64).sqrt();
        assert_eq!((var_ddof(&flat, 1), sem_of(&flat), skew(&flat), kurt(&flat)), (0.0, 0.0, 0.0, 0.0));
        assert_eq!(cov(&flat, &flat, 1), 0.0);
        assert!(corr(&flat, &flat).is_nan());
        assert!(var_ddof(&[1.0], 1).is_nan());
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * a.abs().max(1.0)
    }

    #[test]
    fn moments_match_pandas() {
        // values cross-checked against pandas 3.0
        let v = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        let sem_of = |xs: &[f64]| std_ddof(xs, 1) / (xs.iter().filter(|x| !x.is_nan()).count() as f64).sqrt();
        assert!(close(sem_of(&v), 0.755_928_946_018));
        assert!(close(skew(&v), 0.818_487_553_4));
        assert!(close(kurt(&v), 0.940_625));
        // NaN is skipped before counting
        assert!(close(sem_of(&[2.0, nan(), 4.0]), sem_of(&[2.0, 4.0])));
        // too-few-values guards
        assert!(sem_of(&[5.0]).is_nan());
        assert!(skew(&[1.0, 2.0]).is_nan());
        assert!(kurt(&[1.0, 2.0, 3.0]).is_nan());
        // zero-variance samples -> 0.0
        assert_eq!(skew(&[3.0, 3.0, 3.0]), 0.0);
        assert_eq!(kurt(&[3.0, 3.0, 3.0, 3.0]), 0.0);
    }

    #[test]
    fn corr_cov_pairwise() {
        assert!(close(corr(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]), 1.0));
        assert!(close(corr(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0]), -1.0));
        assert!(close(cov(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0], 1), 1.0)); // == sample var
        // NaN pairs are dropped (drops index 1 -> corr([1,3],[1,3]) == 1)
        assert!(close(corr(&[1.0, nan(), 3.0], &[1.0, 5.0, 3.0]), 1.0));
        // guards: fewer than two pairs / zero variance -> NaN
        assert!(corr(&[1.0], &[2.0]).is_nan());
        assert!(cov(&[1.0], &[2.0], 1).is_nan());
        assert!(corr(&[1.0, 1.0, 1.0], &[1.0, 2.0, 3.0]).is_nan());
    }

    #[test]
    fn covariance_degrees_of_freedom_count_present_pairs() {
        let x = [1.0, f64::NAN, 3.0];
        let y = [1.0, 5.0, 3.0];
        assert_eq!(cov(&x, &y, 0), 1.0);
        assert_eq!(cov(&x, &y, 1), 2.0);
        assert!(cov(&x, &y, 2).is_nan());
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
        let scaled = base.map(|x| crate::ieee::shift(x, 600));
        assert_eq!(skew(&scaled).to_bits(), skew(&base).to_bits());
        let cancelled = [1.0, -1.0, 1e-16];
        let cancelled_scaled = cancelled.map(|x| crate::ieee::shift(x, 600));
        assert_eq!(skew(&cancelled_scaled).to_bits(), skew(&cancelled).to_bits());
    }

    #[test]
    fn whole_sample_moments_at_extreme_binary_scales() {
        // A single outlier in four observations gives variance 4, skew 2 and excess kurtosis 4.
        let sample = [0.0, 0.0, 0.0, 4.0];
        for exp in [-960, 300] {
            let x = sample.map(|value| shift(value, exp));
            // Opposite powers cancel in the cross product, despite either side leaving
            // the ordinary moment range. The negative sign gives perfect anticorrelation.
            let y = sample.map(|value| -shift(value, -exp));
            assert_eq!(var_ddof(&x, 1).to_bits(), shift(4.0, 2 * exp).to_bits());
            assert_eq!(skew(&x).to_bits(), 2.0f64.to_bits());
            assert_eq!(kurt(&x).to_bits(), 4.0f64.to_bits());
            assert_eq!(cov(&x, &y, 1).to_bits(), (-4.0f64).to_bits());
            assert_eq!(corr(&x, &y).to_bits(), (-1.0f64).to_bits());
        }
    }

    #[test]
    fn moment_recovery_respects_spill_budget_without_row_copies() {
        // 36 disjoint binades exceed the inline Partials capacity and force heap spill
        // in ExactExpansion / WideExpansion so SpillBudget::new(0) must reject them.
        let wide_gap: Vec<f64> = (-18..18).map(|k| shift(1.0, k * 54)).collect();
        let zero = SpillBudget::new(0);
        let ample = SpillBudget::new(1 << 20);
        assert!(matches!(try_var_ddof(&wide_gap, 1, &zero), Err(SpillExhausted)));
        assert!(matches!(try_std_ddof(&wide_gap, 1, &zero), Err(SpillExhausted)));
        assert!(matches!(try_kurt(&wide_gap, &zero), Err(SpillExhausted)));
        assert!(matches!(try_skew(&wide_gap, &zero), Err(SpillExhausted)));
        assert!(matches!(try_skew_present(&wide_gap, &zero), Err(SpillExhausted)));
        assert_eq!(try_var_ddof(&wide_gap, 1, &ample).unwrap().to_bits(), var_ddof(&wide_gap, 1).to_bits());
        assert_eq!(try_std_ddof(&wide_gap, 1, &ample).unwrap().to_bits(), std_ddof(&wide_gap, 1).to_bits());
        assert_eq!(try_kurt(&wide_gap, &ample).unwrap().to_bits(), kurt(&wide_gap).to_bits());
        assert_eq!(try_skew(&wide_gap, &ample).unwrap().to_bits(), skew(&wide_gap).to_bits());
        assert_eq!(try_skew_present(&wide_gap, &ample).unwrap().to_bits(), skew(&wide_gap).to_bits());

        let wide_rev: Vec<f64> = wide_gap.iter().rev().copied().collect();
        assert!(matches!(try_cov(&wide_gap, &wide_rev, 1, &zero), Err(SpillExhausted)));
        assert!(matches!(try_corr(&wide_gap, &wide_rev, &zero), Err(SpillExhausted)));
        assert_eq!(try_cov(&wide_gap, &wide_rev, 1, &ample).unwrap().to_bits(), cov(&wide_gap, &wide_rev, 1).to_bits());
        assert_eq!(try_corr(&wide_gap, &wide_rev, &ample).unwrap().to_bits(), corr(&wide_gap, &wide_rev).to_bits());

        // Cancellation also triggers wide_skew / wide_comoments under SpillBudget.
        let cancelled = [1.0, -1.0, 1e-16];
        assert_eq!(try_skew(&cancelled, &ample).unwrap().to_bits(), skew(&cancelled).to_bits());
        assert_eq!(try_skew_present(&cancelled, &ample).unwrap().to_bits(), skew(&cancelled).to_bits());

        // NaN-filtered and extreme-scale paths match present-only slices bit-for-bit.
        let with_nan_x = [shift(1.0, 600), f64::NAN, shift(2.0, 600), shift(5.0, 600), shift(9.0, 600)];
        let clean_x = [shift(1.0, 600), shift(2.0, 600), shift(5.0, 600), shift(9.0, 600)];
        let with_nan_y = [shift(9.0, 600), 1.0, shift(5.0, 600), shift(2.0, 600), shift(1.0, 600)];
        let clean_y = [shift(9.0, 600), shift(5.0, 600), shift(2.0, 600), shift(1.0, 600)];
        assert_eq!(try_var_ddof(&with_nan_x, 1, &ample).unwrap().to_bits(), var_ddof(&clean_x, 1).to_bits());
        assert_eq!(try_std_ddof(&with_nan_x, 1, &ample).unwrap().to_bits(), std_ddof(&clean_x, 1).to_bits());
        assert_eq!(try_skew(&with_nan_x, &ample).unwrap().to_bits(), skew(&clean_x).to_bits());
        assert_eq!(try_kurt(&with_nan_x, &ample).unwrap().to_bits(), kurt(&clean_x).to_bits());
        assert_eq!(try_cov(&with_nan_x, &with_nan_y, 1, &ample).unwrap().to_bits(), cov(&clean_x, &clean_y, 1).to_bits());
        assert_eq!(try_corr(&with_nan_x, &with_nan_y, &ample).unwrap().to_bits(), corr(&clean_x, &clean_y).to_bits());
    }
}
