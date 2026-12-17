//! Exact dispersion readout, shared by whole samples and rolling state.

use crate::ieee::finite_parts;
use crate::quotient::fixed::{round_ratio_f64, round_ratio_wide, round_sqrt_ratio_f64, FixedUint};
use crate::wide::Wide;
use crate::window::try_sample_moments;
use crate::{SpillBudget, SpillExhausted};

use super::fixed::{center_product, Moment, MOMENT_WORDS};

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
