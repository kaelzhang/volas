//! Exact dispersion readout, shared by whole samples and rolling state.

use crate::exact::{Center, Csum};
use crate::ieee::{finite_parts, shift, two_diff, unbiased_exponent};
use crate::quotient::fixed::{round_ratio_f64, round_ratio_wide, round_sqrt_ratio_f64, FixedUint};
use crate::wide::{Wide, WideExpansion};
use crate::{SpillBudget, SpillExhausted};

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
        }
    }
    sums.iter().all(Csum::is_exact).then_some(sums)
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

/// Project the dispersion of a selected finite sample under its spill allowance.
pub fn try_dispersion(
    values: &[f64],
    ddof: usize,
    kind: Dispersion,
    budget: &SpillBudget,
) -> std::result::Result<f64, SpillExhausted> {
    let count = values.len();
    if count <= ddof || values.iter().any(|value| !value.is_finite()) {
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
