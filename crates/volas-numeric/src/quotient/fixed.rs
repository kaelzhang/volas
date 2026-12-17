//! Stack-based exact arithmetic for callers that establish limb widths.

use std::cmp::Ordering;

use crate::{ieee::finite_parts, wide::Wide};

use super::{binary_exponent, pack_binary64, round_significand};
use super::limbs::{bits, cmp_shifted, sub_shifted};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixedUint<const N: usize>(pub [u64; N]);

impl<const N: usize> FixedUint<N> {
    pub const ZERO: Self = Self([0; N]);
    pub const ONE: Self = Self::from_word(1);

    pub const fn from_word(word: u64) -> Self {
        let mut n = Self::ZERO;
        n.0[0] = word;
        n
    }

    pub fn from_double_word(word: u128) -> Self {
        let mut n = Self::from_word(word as u64);
        if word > u128::from(u64::MAX) {
            n.0[1] = (word >> 64) as u64;
        }
        n
    }

    pub fn double_word(&self) -> Option<u128> {
        (self.bits() <= 128)
            .then(|| (u128::from(self.0.get(1).copied().unwrap_or(0)) << 64) | u128::from(self.0[0]))
    }

    pub fn bits(&self) -> usize {
        bits(&self.0)
    }

    #[allow(clippy::should_implement_trait)]
    pub fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.iter().rev().cmp(other.0.iter().rev())
    }

    pub fn add(&mut self, other: &Self) {
        let mut carry = false;
        for (word, &rhs) in self.0.iter_mut().zip(&other.0) {
            let sum = u128::from(*word) + u128::from(rhs) + u128::from(carry);
            *word = sum as u64;
            carry = sum >> 64 != 0;
        }
        assert!(!carry, "finite numerator capacity");
    }

    pub fn sub(&mut self, other: &Self) {
        let mut borrow = false;
        for (word, &rhs) in self.0.iter_mut().zip(&other.0) {
            let (difference, first) = word.overflowing_sub(rhs);
            let (difference, second) = difference.overflowing_sub(u64::from(borrow));
            *word = difference;
            borrow = first || second;
        }
        debug_assert!(!borrow);
    }

    pub fn mul_word(&mut self, factor: u64) {
        let mut carry = 0;
        for word in &mut self.0 {
            let product = u128::from(*word) * u128::from(factor) + carry;
            *word = product as u64;
            carry = product >> 64;
        }
        assert_eq!(carry, 0, "finite product capacity");
    }

    pub fn div_word(&mut self, divisor: u64) {
        let mut remainder = 0;
        for word in self.0.iter_mut().rev() {
            let value = (remainder << 64) | u128::from(*word);
            *word = (value / u128::from(divisor)) as u64;
            remainder = value % u128::from(divisor);
        }
        debug_assert_eq!(remainder, 0);
    }

    pub fn shifted<const M: usize>(&self, shift: usize) -> FixedUint<M> {
        let mut value = FixedUint::ZERO;
        let (offset, bits) = (shift / 64, shift % 64);
        for (i, &word) in self.0.iter().enumerate().filter(|&(_, &word)| word != 0) {
            value.0[offset + i] |= word << bits;
            if bits != 0 && word >> (64 - bits) != 0 {
                value.0[offset + i + 1] |= word >> (64 - bits);
            }
        }
        value
    }

    pub fn mul(&self, other: &Self) -> Self {
        if let Some(product) = self.double_word().zip(other.double_word()).and_then(|(a, b)| a.checked_mul(b)) {
            return Self::from_double_word(product);
        }
        let mut result = Self::ZERO;
        let start = other.0.iter().position(|&word| word != 0).unwrap_or(N);
        let end = other.bits().div_ceil(64);
        for (i, &left) in self.0.iter().enumerate().filter(|&(_, &word)| word != 0) {
            let mut carry = 0;
            for j in start..end {
                let word = &mut result.0[i + j];
                let product = u128::from(left) * u128::from(other.0[j]) + u128::from(*word) + carry;
                *word = product as u64;
                carry = product >> 64;
            }
            if carry != 0 {
                result.0[i + end] = carry as u64;
            }
        }
        result
    }

    pub fn div_rem(self, divisor: Self) -> (Self, Self) {
        let mut quotient = Self::ZERO;
        let mut remainder = self;
        let divisor_bits = divisor.bits();
        assert!(divisor_bits > 0, "zero fixed divisor");
        let Some(max_shift) = remainder.bits().checked_sub(divisor_bits) else {
            return (quotient, remainder);
        };
        let divisor_words = &divisor.0[..divisor_bits.div_ceil(64)];
        for shift in (0..=max_shift).rev() {
            if cmp_shifted(&remainder.0, divisor_words, shift).is_ge() {
                let end = remainder.bits().div_ceil(64);
                sub_shifted(&mut remainder.0[..end], divisor_words, shift);
                quotient.0[shift / 64] |= 1 << (shift % 64);
            }
        }
        (quotient, remainder)
    }

    pub fn gcd(self, other: Self) -> Self {
        if let Some((mut a, mut b)) = self.double_word().zip(other.double_word()) {
            while b != 0 {
                (a, b) = (b, a % b);
            }
            return Self::from_double_word(a);
        }
        let mut left = self;
        let mut right = other;
        while right != Self::ZERO && right != Self::ONE {
            let remainder = left.div_rem(right).1;
            left = right;
            right = remainder;
        }
        if right == Self::ONE { right } else { left }
    }

    pub fn divided(self, divisor: Self) -> Self {
        if divisor == Self::ONE { return self; }
        if let Some((a, b)) = self.double_word().zip(divisor.double_word()) {
            debug_assert_eq!(a % b, 0);
            return Self::from_double_word(a / b);
        }
        let (quotient, remainder) = self.div_rem(divisor);
        debug_assert_eq!(remainder, Self::ZERO);
        quotient
    }

    pub fn narrow(&self) -> Option<f64> {
        (self.0[0] <= (1 << f64::MANTISSA_DIGITS) && self.0[1..].iter().all(|&word| word == 0)).then_some(self.0[0] as f64)
    }
}

fn divided_significand<const N: usize>(
    numerator: &FixedUint<N>, denominator: &FixedUint<N>, shift: i64,
) -> u64 {
    let numerator = numerator.shifted::<N>(shift.max(0) as usize);
    let denominator = denominator.shifted::<N>((-shift).max(0) as usize);
    let (quotient, remainder) = numerator.div_rem(denominator);
    debug_assert!(quotient.bits() <= 53);
    round_significand(quotient.0[0], cmp_shifted(&denominator.0, &remainder.0, 1).reverse())
}

/// Round a signed binary-scaled quotient once to binary64.
pub fn round_ratio_f64<const N: usize>(
    numerator: &FixedInt<N>, denominator: &FixedUint<N>, binary_units: i64,
) -> f64 {
    let sign = u64::from(numerator.negative) << 63;
    if numerator.magnitude == FixedUint::ZERO {
        return f64::from_bits(sign);
    }
    let exponent = binary_exponent(&numerator.magnitude.0, &denominator.0, binary_units);
    if exponent > 1023 {
        return f64::from_bits(sign | f64::INFINITY.to_bits());
    }
    if exponent < -1075 {
        return f64::from_bits(sign);
    }
    let shift = binary_units - (exponent - 52).max(-1074);
    let significand = divided_significand(&numerator.magnitude, denominator, shift);
    pack_binary64(sign, exponent, significand)
}

/// Round a signed binary-scaled quotient to a significand with an extended exponent.
pub fn round_ratio_wide<const N: usize>(
    numerator: &FixedInt<N>, denominator: &FixedUint<N>, binary_units: i64,
) -> Wide {
    if numerator.magnitude == FixedUint::ZERO {
        return Wide::of(f64::from_bits(u64::from(numerator.negative) << 63));
    }
    let exponent = binary_exponent(&numerator.magnitude.0, &denominator.0, 0);
    let shift = 52 - exponent;
    let significand = divided_significand(&numerator.magnitude, denominator, shift) as f64;
    let signed = if numerator.negative { -significand } else { significand };
    Wide::new(signed, binary_units.saturating_sub(shift))
}

/// Compare the exact squared result with the squared midpoint of two
/// adjacent nonnegative floats. At overflow the virtual successor of
/// f64::MAX is 2^1024, and its even significand rounds to infinity.
fn root_midpoint<const N: usize>(
    lower: f64, numerator: &FixedUint<N>, denominator: &FixedUint<N>, binary_units: i64,
) -> Ordering {
    let (lo, low_exp) = finite_parts(lower);
    let upper = lower.next_up();
    let (hi, high_exp) = if upper.is_finite() { finite_parts(upper) } else { (1 << 52, 972) };
    let midpoint = u128::from(lo + (hi << (high_exp - low_exp)));
    let square = denominator.mul(&FixedUint::from_double_word(midpoint * midpoint));
    let shift = 2 * (i64::from(low_exp) - 1) - binary_units;
    if shift >= 0 {
        cmp_shifted(&numerator.0, &square.0, shift as usize)
    } else {
        cmp_shifted(&square.0, &numerator.0, (-shift) as usize).reverse()
    }
}

pub(crate) fn round_sqrt_ratio_f64<const N: usize>(
    numerator: &FixedInt<N>, denominator: &FixedUint<N>, binary_units: i64,
) -> f64 {
    if numerator.magnitude == FixedUint::ZERO {
        return 0.0;
    }
    debug_assert!(!numerator.negative);
    // The neighboring extended quotients enclose the exact squared result.
    // For normal roots the endpoint square roots round directly to binary64.
    // A boundary within the interval needs an exact midpoint-square comparison.
    let squared = round_ratio_wide(numerator, denominator, binary_units);
    let mut value = squared.sqrt().value();
    if value.is_normal() && value > f64::MIN_POSITIVE {
        let (sig, power) = squared.parts();
        let lower = Wide::new(sig.next_down(), power).sqrt().value();
        let upper = Wide::new(sig.next_up(), power).sqrt().value();
        if lower.to_bits() == value.to_bits() && upper.to_bits() == value.to_bits() {
            return value;
        }
    }
    loop {
        if value > 0.0 {
            let lower = value.next_down();
            let side = root_midpoint(lower, &numerator.magnitude, denominator, binary_units);
            if round_significand(lower.to_bits(), side) == lower.to_bits() {
                value = lower;
                continue;
            }
        }
        if value.is_finite() {
            let side = root_midpoint(value, &numerator.magnitude, denominator, binary_units);
            if round_significand(value.to_bits(), side) != value.to_bits() {
                value = value.next_up();
                continue;
            }
        }
        return value;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixedInt<const N: usize> {
    pub magnitude: FixedUint<N>,
    pub negative: bool,
}

impl<const N: usize> FixedInt<N> {
    pub const ZERO: Self = Self { magnitude: FixedUint::ZERO, negative: false };
    pub const ONE: Self = Self { magnitude: FixedUint::ONE, negative: false };

    pub fn new(magnitude: FixedUint<N>, negative: bool) -> Self {
        Self { magnitude, negative: negative && magnitude != FixedUint::ZERO }
    }

    pub fn add(&mut self, other: &Self) {
        if self.negative == other.negative {
            self.magnitude.add(&other.magnitude);
        } else if self.magnitude.cmp(&other.magnitude).is_ge() {
            self.magnitude.sub(&other.magnitude);
            self.negative &= self.magnitude != FixedUint::ZERO;
        } else {
            let mut magnitude = other.magnitude;
            magnitude.sub(&self.magnitude);
            *self = Self { magnitude, negative: other.negative };
        }
    }

    pub fn scaled(&self, magnitude: &FixedUint<N>, negative: bool) -> Self {
        Self::new(self.magnitude.mul(magnitude), self.negative ^ negative)
    }

    pub fn narrow(&self) -> Option<f64> {
        self.magnitude.narrow().map(|value| if self.negative { -value } else { value })
    }
}
