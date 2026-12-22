//! Exact dispersion readout, shared by whole samples and rolling state.

use crate::exact::{Center, Csum};
use crate::ieee::{
    finite_parts, shift, two_diff, two_prod, two_sum, unbiased_exponent, BAND_FLOOR, BAND_LIMIT,
};
use crate::quotient::fixed::{round_ratio_f64, round_ratio_wide, round_sqrt_ratio_f64, FixedUint};
use crate::wide::{Wide, WideExpansion};
use crate::{SpillBudget, SpillExhausted};

use super::fast::{centered_m2_with_bound, certify_dispersion_from_m2, dispersion_denom};
use super::fixed::{center_product, Moment, MOMENT_WORDS};

const QUAD_SPAN: i32 = 400;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dispersion {
    Variance,
    StandardDeviation,
    StandardError,
}

/// The mean and exact centered numerator `n·Σx² − (Σx)²` of one sample.
#[derive(Debug)]
pub struct CertifiedMoments {
    count: usize,
    mean: Wide,
    centered: Option<Moment>,
}

impl CertifiedMoments {
    pub fn mean_wide(&self) -> Wide {
        self.mean
    }

    pub fn variance_wide(&self, ddof: usize) -> Option<Wide> {
        let divisor = self.variance_divisor(ddof)?;
        Some(match &self.centered {
            Some(centered) => round_ratio_wide(centered, &divisor, -2148),
            None => Wide::NAN,
        })
    }

    pub fn project(&self, ddof: usize, kind: Dispersion) -> Option<f64> {
        let mut divisor = self.variance_divisor(ddof)?;
        let Some(centered) = &self.centered else { return Some(f64::NAN); };
        Some(match kind {
            Dispersion::Variance => round_ratio_f64(centered, &divisor, -2148),
            Dispersion::StandardDeviation => round_sqrt_ratio_f64(centered, &divisor, -2148),
            Dispersion::StandardError => {
                divisor.mul_word(self.count as u64);
                round_sqrt_ratio_f64(centered, &divisor, -2148)
            }
        })
    }

    fn variance_divisor(&self, ddof: usize) -> Option<FixedUint<MOMENT_WORDS>> {
        let dof = self.count.checked_sub(ddof)?;
        (dof != 0).then(|| FixedUint::from_double_word(self.count as u128 * dof as u128))
    }

    pub(super) fn from_sums(sum: Moment, square: Moment, count: usize) -> Self {
        Self::from_centered(sum, center_product(square, sum, sum, count), count)
    }

    fn from_centered(sum: Moment, centered: Moment, count: usize) -> Self {
        let mean = round_ratio_wide(&sum, &FixedUint::from_word(count as u64), -1074);
        Self { mean, count, centered: Some(centered) }
    }

    pub(crate) fn from_terms(
        sum: impl IntoIterator<Item = Wide>, square: impl IntoIterator<Item = Wide>, count: usize,
    ) -> Self {
        Self::from_sums(exact_words(sum, -1074), exact_words(square, -2148), count)
    }

    pub(crate) fn from_centered_terms(sum: &[Wide], centered: &[Wide], count: usize) -> Self {
        Self::from_centered(
            exact_words(sum.iter().copied(), -1074),
            exact_words(centered.iter().copied(), -2148),
            count,
        )
    }

    pub(crate) fn undefined(mean: Wide, count: usize) -> Self {
        Self { count, mean, centered: None }
    }
}

/// Expand a dyadic sum on the integer lattice shared by the fixed and
/// rolling states. Normalized Wide significands can contain zero low bits
/// beneath the lattice unit, which are removed before the shift.
fn exact_words(terms: impl IntoIterator<Item = Wide>, units: i64) -> Moment {
    let mut total = Moment::ZERO;
    for term in terms {
        let (sig, scale) = term.parts();
        let (mut mantissa, exponent) = finite_parts(sig);
        if mantissa == 0 { continue; }
        let shift = i64::from(exponent) + scale - units;
        if shift < 0 {
            let trailing = shift.unsigned_abs();
            debug_assert!(trailing <= u64::from(mantissa.trailing_zeros()));
            mantissa >>= trailing;
        }
        let magnitude = FixedUint::<1>::from_word(mantissa).shifted(shift.max(0) as usize);
        total.add(&Moment::new(magnitude, sig.is_sign_negative()));
    }
    total
}

/// Lift exact compensated first and second sums at a common binary scale.
pub(crate) fn certify_scaled_variance(count: usize, exp: i32, sums: &[Csum; 3]) -> CertifiedMoments {
    debug_assert!(sums.iter().all(Csum::is_exact));
    let words = |sum: Csum, power| {
        let (high, low) = sum.words();
        [Wide::new(high, power), Wide::new(low, power)]
    };
    let scale = i64::from(exp);
    let squares = sums[1..].iter().copied().flat_map(|sum| words(sum, 2 * scale));
    CertifiedMoments::from_terms(words(sums[0], scale), squares, count)
}

pub(crate) fn scaled_sums(values: impl Iterator<Item = f64>, exp: i32) -> Option<[Csum; 3]> {
    let mut sums = [Csum::default(); 3];
    for x in values {
        for (sum, term) in sums.iter_mut().zip(crate::exact::square_terms(shift(x, -exp))) {
            sum.add(term);
            if !sum.is_exact() {
                return None;
            }
        }
    }
    Some(sums)
}

pub(crate) fn try_wide_sums(
    values: impl Iterator<Item = f64>,
    budget: &SpillBudget,
) -> Result<(WideExpansion<'_>, WideExpansion<'_>), SpillExhausted> {
    let mut sum = WideExpansion::with_budget(budget);
    let mut square = WideExpansion::with_budget(budget);
    for value in values {
        let value = Wide::of(value);
        sum.try_add_bounded(value)?;
        square.try_add_float_product_bounded(value, value)?;
    }
    sum.compress();
    square.compress();
    Ok((sum, square))
}

pub(crate) fn try_certify_wide(
    sum: &WideExpansion<'_>,
    square: &WideExpansion<'_>,
    count: usize,
) -> Result<CertifiedMoments, SpillExhausted> {
    if count as u128 <= (1 << f64::MANTISSA_DIGITS) {
        let centered = square.try_comoment_numerator(sum, sum, count as f64)?;
        Ok(CertifiedMoments::from_centered_terms(sum.as_ref(), centered.as_ref(), count))
    } else {
        Ok(CertifiedMoments::from_terms(
            sum.as_ref().iter().copied(),
            square.as_ref().iter().copied(),
            count,
        ))
    }
}

fn try_sample_moments(values: &[f64], budget: &SpillBudget) -> Result<CertifiedMoments, SpillExhausted> {
    let count = values.len();
    let mut lo = i32::MAX;
    let mut hi = i32::MIN;
    for &x in values {
        if let Some(e) = unbiased_exponent(x) {
            lo = lo.min(e);
            hi = hi.max(e);
        }
    }
    if lo > hi || hi - lo <= QUAD_SPAN {
        let exp = if lo <= hi { hi } else { 0 };
        if let Some(sums) = scaled_sums(values.iter().copied(), exp) {
            return Ok(certify_scaled_variance(count, exp, &sums));
        }
    }
    let (sum, square) = try_wide_sums(values.iter().copied(), budget)?;
    try_certify_wide(&sum, &square, count)
}

/// Single-pass SIMD-friendly scan returning `(all_finite, all_equal, sum, max_abs, min_nonzero_abs)`.
#[inline]
fn scan_dispersion_pass1(values: &[f64]) -> (bool, bool, f64, f64, f64) {
    let first = values[0];
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut max0, mut max1, mut max2, mut max3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut min0, mut min1, mut min2, mut min3) =
        (f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut all_finite = true;
    let mut all_equal = true;

    let chunks = values.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        let (x0, x1, x2, x3) = (c[0], c[1], c[2], c[3]);
        let (a0, a1, a2, a3) = (x0.abs(), x1.abs(), x2.abs(), x3.abs());
        all_finite &= (a0 < f64::INFINITY)
            & (a1 < f64::INFINITY)
            & (a2 < f64::INFINITY)
            & (a3 < f64::INFINITY);
        all_equal &= (x0 == first) & (x1 == first) & (x2 == first) & (x3 == first);
        s0 += x0;
        s1 += x1;
        s2 += x2;
        s3 += x3;
        if a0 > max0 { max0 = a0; }
        if a1 > max1 { max1 = a1; }
        if a2 > max2 { max2 = a2; }
        if a3 > max3 { max3 = a3; }
        let nz0 = if a0 == 0.0 { f64::INFINITY } else { a0 };
        let nz1 = if a1 == 0.0 { f64::INFINITY } else { a1 };
        let nz2 = if a2 == 0.0 { f64::INFINITY } else { a2 };
        let nz3 = if a3 == 0.0 { f64::INFINITY } else { a3 };
        if nz0 < min0 { min0 = nz0; }
        if nz1 < min1 { min1 = nz1; }
        if nz2 < min2 { min2 = nz2; }
        if nz3 < min3 { min3 = nz3; }
    }
    for &x in rem {
        let a = x.abs();
        all_finite &= a < f64::INFINITY;
        all_equal &= x == first;
        s0 += x;
        if a > max0 { max0 = a; }
        let nz = if a == 0.0 { f64::INFINITY } else { a };
        if nz < min0 { min0 = nz; }
    }

    let sum = (s0 + s1) + (s2 + s3);
    let max_abs = max0.max(max1).max(max2.max(max3));
    let min_nz_abs = min0.min(min1).min(min2.min(min3));
    (all_finite, all_equal, sum, max_abs, min_nz_abs)
}

#[inline(always)]
fn dd_add((ah, al): (f64, f64), (bh, bl): (f64, f64)) -> (f64, f64) {
    let (sh, sl) = two_sum(ah, bh);
    let (th, tl) = two_sum(al, bl);
    let (sh, e) = two_sum(sh, sl + th);
    two_sum(sh, e + tl)
}

crate::fma_dispatch! {
/// 4-way unrolled FMA double-double centered dispersion fast path with strict
/// 0.5-ULP certification. Caller must guarantee `values.len() >= 16`, all finite,
/// `max_abs <= BAND_LIMIT`, `min_nonzero_abs >= BAND_FLOOR`, and `sum.is_finite()`.
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
fn try_dispersion_centered_fast(
    values: &[f64],
    ddof: usize,
    kind: Dispersion,
    sum: f64,
) -> Option<f64> {
    const MAX_FAST_LEN: usize = 1usize << 40;
    const U: f64 = f64::from_bits((1023 - 53) << 52);
    const MIN_SUB: f64 = f64::from_bits(1);
    const MIN_S2: f64 = f64::from_bits((1023 - 900) << 52);
    const BOUND_FUDGE: f64 = 1.0625;

    let count = values.len();
    if count > MAX_FAST_LEN {
        return None;
    }
    let denom_u64 = dispersion_denom(count, ddof, kind)?;
    let n = count as f64;
    let mu_hat = sum / n;
    if !mu_hat.is_finite() {
        return None;
    }

    let (mut s1_h0, mut s1_l0) = (0.0_f64, 0.0_f64);
    let (mut s1_h1, mut s1_l1) = (0.0_f64, 0.0_f64);
    let (mut s1_h2, mut s1_l2) = (0.0_f64, 0.0_f64);
    let (mut s1_h3, mut s1_l3) = (0.0_f64, 0.0_f64);

    let (mut s2_h0, mut s2_l0) = (0.0_f64, 0.0_f64);
    let (mut s2_h1, mut s2_l1) = (0.0_f64, 0.0_f64);
    let (mut s2_h2, mut s2_l2) = (0.0_f64, 0.0_f64);
    let (mut s2_h3, mut s2_l3) = (0.0_f64, 0.0_f64);

    #[inline(always)]
    fn step(
        x: f64,
        mu: f64,
        s1_h: &mut f64,
        s1_l: &mut f64,
        s2_h: &mut f64,
        s2_l: &mut f64,
    ) {
        let (dh, dl) = two_diff(x, mu);
        let (t1, e1) = two_sum(*s1_h, dh);
        *s1_h = t1;
        *s1_l += e1 + dl;

        let (p, e) = two_prod(dh, dh);
        let (t2, e2) = two_sum(*s2_h, p);
        *s2_h = t2;
        *s2_l += e2 + (2.0 * dh).mul_add(dl, e);
    }

    let chunks = values.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        step(c[0], mu_hat, &mut s1_h0, &mut s1_l0, &mut s2_h0, &mut s2_l0);
        step(c[1], mu_hat, &mut s1_h1, &mut s1_l1, &mut s2_h1, &mut s2_l1);
        step(c[2], mu_hat, &mut s1_h2, &mut s1_l2, &mut s2_h2, &mut s2_l2);
        step(c[3], mu_hat, &mut s1_h3, &mut s1_l3, &mut s2_h3, &mut s2_l3);
    }
    for &x in rem {
        step(x, mu_hat, &mut s1_h0, &mut s1_l0, &mut s2_h0, &mut s2_l0);
    }

    let s2_hi_raw = (s2_h0 + s2_h1) + (s2_h2 + s2_h3);

    let s1_01 = dd_add(two_sum(s1_h0, s1_l0), two_sum(s1_h1, s1_l1));
    let s1_23 = dd_add(two_sum(s1_h2, s1_l2), two_sum(s1_h3, s1_l3));
    let (s1_h, s1_l) = dd_add(s1_01, s1_23);

    let s2_01 = dd_add(two_sum(s2_h0, s2_l0), two_sum(s2_h1, s2_l1));
    let s2_23 = dd_add(two_sum(s2_h2, s2_l2), two_sum(s2_h3, s2_l3));
    let (s2_h, s2_l) = dd_add(s2_01, s2_23);

    if !s1_h.is_finite() || !s1_l.is_finite() || !s2_h.is_finite() || !s2_l.is_finite() {
        return None;
    }
    if s2_h < MIN_S2 {
        return None;
    }

    let m_bound = (count / 4 + 7) as f64;
    let quad_err_coeff = (4.0 * m_bound * m_bound) * (U * U);
    let s2_scale = s2_h.max(s2_hi_raw);
    let eps2 = (quad_err_coeff * s2_scale + (16.0 * n) * MIN_SUB) * BOUND_FUDGE;
    if !eps2.is_finite() {
        return None;
    }

    let s2_upper = (s2_h + s2_l.abs() + eps2) * BOUND_FUDGE;
    let prod_upper = n * s2_upper;
    if !prod_upper.is_finite() {
        return None;
    }
    let d1_upper = prod_upper.sqrt().next_up();
    let eps1 = (quad_err_coeff * d1_upper + (16.0 * n) * MIN_SUB) * BOUND_FUDGE;
    if !eps1.is_finite() {
        return None;
    }

    let (m2_h, m2_l, eps_m2) = centered_m2_with_bound(n, s1_h, s1_l, eps1, s2_h, s2_l, eps2)?;
    let d = denom_u64 as f64;
    certify_dispersion_from_m2(m2_h, m2_l, eps_m2, d, 1.0 / d, kind)
}
}

/// Project the dispersion of a selected finite sample under its spill allowance.
pub fn try_dispersion(
    values: &[f64],
    ddof: usize,
    kind: Dispersion,
    budget: &SpillBudget,
) -> std::result::Result<f64, SpillExhausted> {
    let count = values.len();
    if count <= ddof {
        return Ok(f64::NAN);
    }
    if count >= 16 {
        let (all_finite, all_equal, sum, max_abs, min_nz_abs) = scan_dispersion_pass1(values);
        if !all_finite {
            return Ok(f64::NAN);
        }
        if all_equal {
            return Ok(0.0);
        }
        if max_abs <= BAND_LIMIT && min_nz_abs >= BAND_FLOOR && sum.is_finite() {
            if let Some(value) = try_dispersion_centered_fast(values, ddof, kind, sum) {
                return Ok(value);
            }
        }
        return Ok(try_sample_moments(values, budget)?.project(ddof, kind).unwrap_or(f64::NAN));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Ok(f64::NAN);
    }
    Ok(try_sample_moments(values, budget)?.project(ddof, kind).unwrap_or(f64::NAN))
}

crate::fma_dispatch! {
/// Sum exact absolute deviations `Σ|x - center|` when certified to round identically to the true mean.
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
pub fn certified_absolute_deviations(
    values: impl Iterator<Item = f64>,
    center: Center,
    total: Option<Csum>,
    budget: &SpillBudget,
) -> Result<Option<Csum>, SpillExhausted> {
    let mut sum = Csum::default();
    let mut input = total.unwrap_or_default();
    let mut count = 0usize;
    for value in values {
        if total.is_none() {
            input.add(value);
        }
        let (diff, err) = two_diff(value, center.high());
        let (deviation, tail) = two_diff(diff, center.low());
        let (deviation, residual) = two_diff(deviation, -err);
        let mut delta = Csum::from_parts(deviation, residual, true);
        delta.add(tail);
        if !delta.is_exact() || !delta.is_finite() {
            return Ok(None);
        }
        let sign = 1.0_f64.copysign(delta.value());
        let (high, low) = delta.words();
        sum.add(sign * high);
        sum.add(sign * low);
        count += 1;
    }
    if count == 0 || !sum.is_exact() || !sum.is_finite() || !input.is_exact() || !input.is_finite() {
        return Ok(None);
    }
    // An exact sum of nonnegative terms is zero only when every row equals
    // the supplied center, which is then also the exact mean.
    if sum.value() == 0.0 {
        return Ok(Some(sum));
    }

    // Each |x - center| changes by at most the center error. Multiplying
    // that error by the count gives the residual of the exact input sum.
    let count = count as f64;
    let (high, low) = input.words();
    let mut error = WideExpansion::with_budget(budget);
    error.try_add_f64(high)?;
    error.try_add_f64(low)?;
    for word in [center.high(), center.low()] {
        error.try_add_float_product(Wide::of(word), Wide::of(-count))?;
    }
    // Form the endpoints exactly and round each quotient once. The true MAD
    // is nonnegative, so a negative lower endpoint can be clipped to zero.
    let (high, low) = sum.words();
    let mut upper = WideExpansion::with_budget(budget);
    upper.try_add_f64(high)?;
    upper.try_add_f64(low)?;
    let mut lower = upper.try_clone()?;
    let sign = if error.is_negative() { -1.0 } else { 1.0 };
    lower.try_add_signed_sum(&error, -sign)?;
    upper.try_add_signed_sum(&error, sign)?;
    let divisor = Wide::of(count);
    let lo = lower.try_divided_by_wide(divisor)?.max(0.0);
    let hi = upper.try_divided_by_wide(divisor)?;
    let rounded = sum.mean(count);
    Ok((lo.to_bits() == hi.to_bits() && lo.to_bits() == rounded.to_bits()).then_some(sum))
}
}
