//! Scaled products of IEEE floats with an enclosure for range decisions.

use crate::ieee::{finite_parts, shift_wide_exp};

/// Product of a sequence of IEEE values. Magnitude bounds have 64-bit
/// significands and independent exponents. Zero, infinity, and NaN in the
/// input follow IEEE multiplication, independent of the finite product's scale.
#[derive(Clone)]
pub struct ScaledProduct {
    lower: Magnitude,
    upper: Magnitude,
    sign: f64,
}

impl Default for ScaledProduct {
    fn default() -> Self {
        Self {
            lower: Magnitude::ONE,
            upper: Magnitude::ONE,
            sign: 1.0,
        }
    }
}

impl ScaledProduct {
    /// Multiply by one input, leaving range reduction until a result is read.
    pub fn multiply(&mut self, factor: f64) {
        if factor.is_finite() && factor != 0.0 {
            self.sign *= 1.0f64.copysign(factor);
            if self.sign.abs() == 1.0 {
                let (significand, exponent) = finite_parts(factor);
                self.lower.multiply::<false>(significand, exponent);
                self.upper.multiply::<true>(significand, exponent);
            }
        } else {
            self.sign *= factor;
        }
    }

    /// Read the product as float64. Each of the `n` finite nonzero factors
    /// widens the magnitude enclosure by at most one part in 2^63 per bound.
    pub fn total(&self) -> f64 {
        self.rounded(f64::MANTISSA_DIGITS, f64::MIN_EXP - 1, f64::MAX_EXP - 1)
    }

    /// Read directly onto the float32 grid, including subnormals.
    pub fn total_f32(&self) -> f32 {
        self.rounded(f32::MANTISSA_DIGITS, f32::MIN_EXP - 1, f32::MAX_EXP - 1) as f32
    }

    fn rounded(&self, precision: u32, min_exp: i32, max_exp: i32) -> f64 {
        if self.sign.abs() != 1.0 {
            return self.sign;
        }
        let lower = self.lower.rounded(precision, min_exp, max_exp);
        // A lower bound can certify overflow. An upper bound can certify
        // rounding to zero.
        let value = if lower == 0.0 {
            self.upper.rounded(precision, min_exp, max_exp)
        } else {
            lower
        };
        value.copysign(self.sign)
    }
}

#[derive(Clone, Copy)]
struct Magnitude {
    significand: u64,
    // Summing exponents of magnitude up to 1074 for a whole slice can exceed
    // i64, even though each individual input is in the IEEE range.
    exponent: i128,
}

impl Magnitude {
    const ONE: Self = Self {
        significand: 1 << 63,
        exponent: -63,
    };

    fn multiply<const ROUND_UP: bool>(&mut self, significand: u64, exponent: i32) {
        // The exact integer multiply fits in 117 bits. Normalize to 64 bits
        // and round the two bounds away from the enclosed product.
        let product = u128::from(self.significand) * u128::from(significand);
        let discarded = u64::BITS - product.leading_zeros();
        self.significand = (product >> discarded) as u64;
        self.exponent += i128::from(exponent) + i128::from(discarded);
        if ROUND_UP && (product as u64) & ((1 << discarded) - 1) != 0 {
            let (rounded, carry) = self.significand.overflowing_add(1);
            self.significand = rounded | (u64::from(carry) << 63);
            self.exponent += i128::from(carry);
        }
    }

    fn rounded(self, precision: u32, min_exp: i32, max_exp: i32) -> f64 {
        let top_bit = self.exponent + 63;
        if top_bit > i128::from(max_exp) {
            return f64::INFINITY;
        }
        let discarded = i128::from(64 - precision) + (i128::from(min_exp) - top_bit).max(0);
        if discarded > 64 {
            return 0.0;
        }
        // Round the significand once, at the destination's spacing. The u128
        // shift also covers a subnormal tie with all 64 bits discarded.
        let bits = u128::from(self.significand);
        let truncated = bits >> discarded;
        let halfway = 1 << (discarded - 1);
        let remainder = bits & ((halfway << 1) - 1);
        let round_up = remainder > halfway || (remainder == halfway && truncated & 1 == 1);
        let rounded = truncated + u128::from(round_up);
        if top_bit == i128::from(max_exp) && rounded == 1 << precision {
            return f64::INFINITY;
        }
        shift_wide_exp(rounded as f64, (self.exponent + discarded) as i64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exactly_at_the_float64_overflow_midpoint_rounds_to_infinity() {
        let mut product = ScaledProduct::default();
        // (2^27 - 1)(2^27 + 1) * 2^970 is the overflow midpoint.
        product.multiply(((1u64 << 27) - 1) as f64 * shift_wide_exp(1.0, 485));
        product.multiply(((1u64 << 27) + 1) as f64 * shift_wide_exp(1.0, 485));
        assert_eq!(product.total(), f64::INFINITY);
    }
}
