//! Reversible weighted sums for finite binary64 terms.

use std::cmp::Ordering;

use crate::exact::Csum;
use crate::ieee::finite_parts;
use crate::quotient::fixed::{round_ratio_wide, FixedInt, FixedUint};
use crate::quotient::{pack_binary64, round_significand};
use crate::wide::{Wide, WideExpansion};
use crate::{SpillBudget, SpillExhausted};

use super::{accumulate, decode_limbs, encode_limbs, signed_words};

// A window has at most usize::MAX terms of weight at most usize::MAX.
// Below the subnormal unit, leave room for the significand and the
// denominators of a difference of two exact weighted averages.
const REMAINDER_BITS: usize = (4 * usize::BITS as usize + 53).next_multiple_of(64);
pub const FIXED_NUMERATOR_LIMBS: usize =
    (2120 + 2 * usize::BITS as usize).div_ceil(64) + REMAINDER_BITS / 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixedNumerator([u64; FIXED_NUMERATOR_LIMBS]);

impl Default for FixedNumerator {
    fn default() -> Self { Self::new() }
}

impl FixedNumerator {
    pub const ENCODED_LEN: usize = 8 * FIXED_NUMERATOR_LIMBS;
    /// Binary exponent (`2^BINARY_UNITS`) of the least-significant bit of `signed_int()`.
    pub const BINARY_UNITS: i64 = -1074 - REMAINDER_BITS as i64;

    pub fn new() -> Self {
        Self([0; FIXED_NUMERATOR_LIMBS])
    }

    pub fn add_product(&mut self, value: f64, weight: usize) {
        self.add_scaled_product(value, 0, weight);
    }

    pub fn add_wide_product(&mut self, value: Wide, weight: usize) {
        let (significand, power) = value.parts();
        self.add_scaled_product(significand, power, weight);
    }

    fn add_scaled_product(&mut self, value: f64, power: i64, weight: usize) {
        debug_assert!(value.is_finite());
        let (mantissa, exponent) = finite_parts(value);
        let mut product = u128::from(mantissa) * weight as u128;
        if product == 0 { return; }
        let shift = power.saturating_add(i64::from(exponent) - Self::BINARY_UNITS);
        if shift < 0 {
            let low_bits = shift.unsigned_abs();
            assert!(low_bits <= u64::from(product.trailing_zeros()), "fixed numerator precision");
            product >>= low_bits;
        } else {
            let product_bits = u128::BITS - product.leading_zeros();
            assert!(
                shift < (64 * FIXED_NUMERATOR_LIMBS) as i64 - i64::from(product_bits),
                "fixed numerator capacity"
            );
        }
        accumulate(&mut self.0, product, shift.max(0) as usize, value.is_sign_negative());
    }

    pub fn add(&mut self, other: Self) {
        self.combine(other, false);
    }

    pub fn sub(&mut self, other: Self) {
        self.combine(other, true);
    }

    fn combine(&mut self, other: Self, subtract: bool) {
        let mut carry = 0;
        for (word, term) in self.0.iter_mut().zip(other.0) {
            let term = i128::from(term);
            let next = i128::from(*word) + carry + if subtract { -term } else { term };
            *word = next as u64;
            carry = next >> 64;
        }
    }

    /// Allocation-free exact signed integer scaled by `2^BINARY_UNITS`.
    pub fn signed_int(&self) -> FixedInt<FIXED_NUMERATOR_LIMBS> {
        signed_words::<FIXED_NUMERATOR_LIMBS, FIXED_NUMERATOR_LIMBS>(&self.0)
    }

    /// Exact single-rounded conversion to `Wide` (divisor = 1).
    pub fn wide(self) -> Wide {
        round_ratio_wide(&self.signed_int(), &FixedUint::ONE, Self::BINARY_UNITS)
    }

    /// Divide by a positive integer and round once, including subnormal ties.
    pub fn divide(self, divisor: u128) -> f64 {
        assert!(divisor != 0, "zero fixed divisor");
        let value = self.signed_int();
        let mut quotient = value.magnitude;
        let mut remainder = 0;
        if divisor != 1 {
            for word in quotient.0.iter_mut().rev().skip_while(|word| **word == 0) {
                if divisor <= u128::from(u64::MAX) {
                    let dividend = (remainder << 64) | u128::from(*word);
                    *word = (dividend / divisor) as u64;
                    remainder = dividend % divisor;
                } else {
                    let mut quotient_word = 0;
                    for bit in (0..64).rev() {
                        let carry = remainder >> 127 != 0;
                        remainder = (remainder << 1) | u128::from((*word >> bit) & 1);
                        if carry || remainder >= divisor {
                            quotient_word |= 1 << bit;
                            remainder = remainder.wrapping_sub(divisor);
                        }
                    }
                    *word = quotient_word;
                }
            }
        }

        let shift = quotient.bits().saturating_sub(53).max(REMAINDER_BITS);
        let sign = u64::from(value.negative) << 63;
        let exponent = (shift - REMAINDER_BITS) as i64 - 1022;
        if exponent > 1023 {
            return f64::from_bits(sign | f64::INFINITY.to_bits());
        }
        let (word, offset) = (shift / 64, shift % 64);
        let mut retained = quotient.0[word] >> offset;
        if offset != 0 && word + 1 < FIXED_NUMERATOR_LIMBS {
            retained |= quotient.0[word + 1] << (64 - offset);
        }
        let (word, bit) = ((shift - 1) / 64, (shift - 1) % 64);
        let mask = 1_u64 << bit;
        let side = if quotient.0[word] & mask == 0 {
            Ordering::Less
        } else if remainder != 0 || quotient.0[word] & (mask - 1) != 0
            || quotient.0[..word].iter().any(|&limb| limb != 0)
        {
            Ordering::Greater
        } else {
            Ordering::Equal
        };
        pack_binary64(sign, exponent, round_significand(retained, side))
    }

    pub fn csum(self) -> Csum {
        let high = self.divide(1);
        if !high.is_finite() {
            return Csum::from_parts(high, 0.0, false);
        }
        let mut residual = self;
        residual.add_product(-high, 1);
        let low = residual.divide(1);
        let mut claimed = Self::new();
        claimed.add_product(low, 1);
        Csum::from_parts(high, low, residual == claimed)
    }

    pub fn matches_sum(&self, sum: Csum) -> bool {
        if !sum.is_exact() { return true; }
        let (high, low) = sum.words();
        if !high.is_finite() || !low.is_finite() { return false; }
        let mut claimed = Self::new();
        claimed.add_product(high, 1);
        claimed.add_product(low, 1);
        *self == claimed
    }

    pub fn try_expansion<'a>(
        &self, budget: &'a SpillBudget,
    ) -> std::result::Result<WideExpansion<'a>, SpillExhausted> {
        let value = self.signed_int();
        let sign = if value.negative { -1.0 } else { 1.0 };
        let mut sum = WideExpansion::with_budget(budget);
        for (i, &word) in value.magnitude.0.iter().enumerate().filter(|&(_, &word)| word != 0) {
            let exponent = Self::BINARY_UNITS + 64 * i as i64;
            sum.try_add_bounded(Wide::new(sign * f64::from(word as u32), exponent))?;
            sum.try_add_bounded(Wide::new(sign * f64::from((word >> 32) as u32), exponent + 32))?;
        }
        Ok(sum)
    }

    pub fn encode(&self, out: &mut [u8]) -> bool {
        encode_limbs(self.0.iter(), out, Self::ENCODED_LEN)
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut value = Self::new();
        decode_limbs(value.0.iter_mut(), bytes, Self::ENCODED_LEN)?;
        Some(value)
    }
}
