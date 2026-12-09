//! Fixed-width integer arithmetic and rounding of dyadic sums.

use std::cmp::Ordering;
use volas_numeric::{exact::Csum, wide::Wide};

// At most three WMA denominators (degree six), 2^4 from differencing,
// and at most three additional powers of a lag during cold initialization.
const COEFFICIENT_BITS: usize = 9 * usize::BITS as usize + 16;
const COEFFICIENT_WORDS: usize = COEFFICIENT_BITS.div_ceil(64);
// Binary64 spans 2098 bits in units of the smallest subnormal. Allow a
// usize-sized source window, all four price terms, and temporary carries.
pub(super) const SUM_BITS: usize = 2098 + COEFFICIENT_BITS + usize::BITS as usize + 8;
pub(super) const SUM_WORDS: usize = (SUM_BITS + 64).div_ceil(64);
const PRODUCT_WORDS: usize = (COEFFICIENT_BITS + f64::MANTISSA_DIGITS as usize).div_ceil(64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Uint<const N: usize>(pub(super) [u64; N]);

impl<const N: usize> Uint<N> {
    pub(super) const ZERO: Self = Self([0; N]);
    pub(super) const ONE: Self = Self::from_word(1);

    pub(super) const fn from_word(word: u64) -> Self {
        let mut n = Self::ZERO;
        n.0[0] = word;
        n
    }

    pub(super) fn from_double_word(word: u128) -> Self {
        let mut n = Self::from_word(word as u64);
        n.0[1] = (word >> 64) as u64;
        n
    }

    pub(super) fn double_word(&self) -> Option<u128> {
        self.0[2..].iter().all(|&word| word == 0)
            .then(|| (u128::from(self.0[1]) << 64) | u128::from(self.0[0]))
    }

    pub(super) fn bits(&self) -> usize {
        self.0.iter().rposition(|&w| w != 0)
            .map_or(0, |i| 64 * (i + 1) - self.0[i].leading_zeros() as usize)
    }

    pub(super) fn cmp(&self, other: &Self) -> Ordering {
        self.0.iter().rev().cmp(other.0.iter().rev())
    }

    pub(super) fn add(&mut self, other: &Self) {
        let mut carry = false;
        for (word, &rhs) in self.0.iter_mut().zip(&other.0) {
            let sum = u128::from(*word) + u128::from(rhs) + u128::from(carry);
            *word = sum as u64;
            carry = sum >> 64 != 0;
        }
        assert!(!carry, "finite numerator capacity");
    }

    pub(super) fn sub(&mut self, other: &Self) {
        let mut borrow = false;
        for (word, &rhs) in self.0.iter_mut().zip(&other.0) {
            let (difference, first) = word.overflowing_sub(rhs);
            let (difference, second) = difference.overflowing_sub(u64::from(borrow));
            *word = difference;
            borrow = first || second;
        }
        debug_assert!(!borrow);
    }

    pub(super) fn mul_word(&mut self, factor: u64) {
        let mut carry = 0;
        for word in &mut self.0 {
            let product = u128::from(*word) * u128::from(factor) + carry;
            *word = product as u64;
            carry = product >> 64;
        }
        assert_eq!(carry, 0, "finite product capacity");
    }

    pub(super) fn div_word(&mut self, divisor: u64) {
        let mut remainder = 0;
        for word in self.0.iter_mut().rev() {
            let value = (remainder << 64) | u128::from(*word);
            *word = (value / u128::from(divisor)) as u64;
            remainder = value % u128::from(divisor);
        }
        debug_assert_eq!(remainder, 0);
    }

    pub(super) fn shifted<const M: usize>(&self, shift: usize) -> Uint<M> {
        let mut value = Uint::ZERO;
        let (offset, bits) = (shift / 64, shift % 64);
        for (i, &word) in self.0.iter().enumerate().filter(|&(_, &word)| word != 0) {
            value.0[offset + i] |= word << bits;
            if bits != 0 && word >> (64 - bits) != 0 {
                value.0[offset + i + 1] |= word >> (64 - bits);
            }
        }
        value
    }

    pub(super) fn mul(&self, other: &Self) -> Self {
        if let Some(product) = self.double_word().zip(other.double_word()).and_then(|(a, b)| a.checked_mul(b)) {
            return Self::from_double_word(product);
        }
        let mut result = Self::ZERO;
        for (i, &word) in other.0.iter().enumerate().filter(|&(_, &word)| word != 0) {
            let mut term = *self;
            term.mul_word(word);
            result.add(&term.shifted(64 * i));
        }
        result
    }

    pub(super) fn div_rem(mut self, divisor: Self) -> (Self, Self) {
        let mut quotient = Self::ZERO;
        for shift in (0..=self.bits().saturating_sub(divisor.bits())).rev() {
            let term = divisor.shifted(shift);
            if self.cmp(&term).is_ge() {
                self.sub(&term);
                quotient.0[shift / 64] |= 1 << (shift % 64);
            }
        }
        (quotient, self)
    }

    pub(super) fn gcd(mut self, mut other: Self) -> Self {
        if let Some((mut a, mut b)) = self.double_word().zip(other.double_word()) {
            while b != 0 {
                (a, b) = (b, a % b);
            }
            return Self::from_double_word(a);
        }
        while other != Self::ZERO && other != Self::ONE {
            let rem = self.div_rem(other).1;
            self = other;
            other = rem;
        }
        if other == Self::ONE { other } else { self }
    }

    pub(super) fn divided(self, divisor: Self) -> Self {
        if divisor == Self::ONE { return self; }
        if let Some((a, b)) = self.double_word().zip(divisor.double_word()) {
            debug_assert_eq!(a % b, 0);
            return Self::from_double_word(a / b);
        }
        let (quotient, remainder) = self.div_rem(divisor);
        debug_assert_eq!(remainder, Self::ZERO);
        quotient
    }

    pub(super) fn narrow(&self) -> Option<f64> {
        const EXACT: u64 = 1 << f64::MANTISSA_DIGITS;
        (self.0[0] <= EXACT && self.0[1..].iter().all(|&word| word == 0)).then_some(self.0[0] as f64)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Int<const N: usize> {
    pub(super) magnitude: Uint<N>,
    pub(super) negative: bool,
}

impl<const N: usize> Int<N> {
    pub(super) const ZERO: Self = Self { magnitude: Uint::ZERO, negative: false };
    pub(super) const ONE: Self = Self { magnitude: Uint::ONE, negative: false };

    pub(super) fn new(magnitude: Uint<N>, negative: bool) -> Self {
        Self { magnitude, negative: negative && magnitude != Uint::ZERO }
    }

    pub(super) fn add(&mut self, other: &Self) {
        if self.negative == other.negative {
            self.magnitude.add(&other.magnitude);
        } else if self.magnitude.cmp(&other.magnitude).is_ge() {
            self.magnitude.sub(&other.magnitude);
            self.negative &= self.magnitude != Uint::ZERO;
        } else {
            let mut magnitude = other.magnitude;
            magnitude.sub(&self.magnitude);
            *self = Self { magnitude, negative: other.negative };
        }
    }

    pub(super) fn scaled(&self, magnitude: &Uint<N>, negative: bool) -> Self {
        Self::new(self.magnitude.mul(magnitude), self.negative ^ negative)
    }

    pub(super) fn narrow(&self) -> Option<f64> {
        self.magnitude.narrow().map(|value| if self.negative { -value } else { value })
    }
}

pub(super) type Coeff = Int<COEFFICIENT_WORDS>;
pub(super) type Divisor = Uint<COEFFICIENT_WORDS>;
pub(super) type Dyadic = Int<SUM_WORDS>;

impl Dyadic {
    pub(super) fn add_product(&mut self, x: f64, coefficient: &Coeff) {
        self.add_product_shifted(x, coefficient, 0);
    }

    pub(super) fn add_product_shifted(&mut self, x: f64, coefficient: &Coeff, shift: usize) {
        if x == 0.0 || *coefficient == Coeff::ZERO { return; }
        let bits = x.to_bits();
        let exponent = (bits >> 52) as usize & 0x7ff;
        let mantissa = (bits & ((1 << 52) - 1)) | (u64::from(exponent != 0) << 52);
        let mut integer: Uint<PRODUCT_WORDS> = coefficient.magnitude.shifted(0);
        integer.mul_word(mantissa);
        let term = Self::new(integer.shifted(exponent.saturating_sub(1) + shift), x.is_sign_negative() ^ coefficient.negative);
        self.add(&term);
    }

    pub(super) fn from_sum(sum: Csum) -> Self {
        let (hi, lo) = sum.words();
        let mut wide = Self::ZERO;
        wide.add_product(hi, &Coeff::ONE);
        wide.add_product(lo, &Coeff::ONE);
        wide
    }

    pub(super) fn try_csum(&self) -> Option<Csum> {
        // Split into the leading 53 bits and an exact remainder. Each
        // fragment must fit the binary64 exponent and significand lattice.
        fn leading(magnitude: &mut Uint<SUM_WORDS>) -> Option<(f64, usize)> {
            let shift = magnitude.bits().saturating_sub(53);
            if shift > 2045 { return None; }
            let (word, offset) = (shift / 64, shift % 64);
            let high = (magnitude.0[word] >> offset)
                | if offset == 0 { 0 } else { magnitude.0[word + 1] << (64 - offset) };
            magnitude.0[word] &= (1_u64 << offset) - 1;
            magnitude.0[word + 1..].fill(0);
            Some((f64::from_bits(((shift as u64) << 52) + high), shift))
        }
        let mut remaining = self.magnitude;
        let (mut high, shift) = leading(&mut remaining)?;
        let mut remainder = remaining;
        let (mut low, _) = leading(&mut remainder)?;
        if remainder != Uint::ZERO {
            // A value just below an exact power of two may need a negative
            // low word even though its positive remainder does not fit.
            high = high.next_up();
            if !high.is_finite() { return None; }
            let mut complement: Uint<SUM_WORDS> = Uint::<SUM_WORDS>::ONE.shifted(shift);
            complement.sub(&remaining);
            low = -leading(&mut complement)?.0;
            if complement != Uint::ZERO { return None; }
        }
        let sign = if self.negative { -1.0 } else { 1.0 };
        let sum = Csum::from_parts(sign * high, sign * low, true).canonical();
        sum.is_exact().then_some(sum)
    }

    #[cold]
    pub(super) fn round(&self, divisor: &Divisor) -> f64 {
        self.round_with_remainder_bits(divisor, 0)
    }

    pub(super) fn round_with_remainder_bits(&self, divisor: &Divisor, remainder_bits: usize) -> f64 {
        if self.magnitude == Uint::ZERO { return 0.0; }
        let numerator = self.magnitude;
        let sign = u64::from(self.negative) << 63;
        let mut exponent = numerator.bits().saturating_sub(divisor.bits());
        let threshold: Uint<SUM_WORDS> = divisor.shifted(exponent);
        if numerator.cmp(&threshold).is_lt() { exponent = exponent.saturating_sub(1); }
        // The quotient is in subnormal units. For normal results retain 53
        // bits, and compare the exact remainder with half the last unit.
        let shift = exponent.saturating_sub(52).max(remainder_bits);
        if shift - remainder_bits > 2045 { return f64::from_bits(sign | f64::INFINITY.to_bits()); }
        let unit = divisor.shifted(shift);
        let (quotient, mut remainder) = numerator.div_rem(unit);
        remainder.mul_word(2);
        let q = quotient.0[0];
        let rounded = q + u64::from(remainder.cmp(&unit).is_gt() || (remainder == unit && q & 1 != 0));
        f64::from_bits(sign | ((((shift - remainder_bits) as u64) << 52) + rounded))
    }

    pub(super) fn round_wide(&self, divisor: &Divisor) -> Wide {
        let magnitude = wide_integer_ratio(self.magnitude, divisor.shifted(0), -1074);
        if self.negative { -magnitude } else { magnitude }
    }
}

impl<const N: usize> Default for Int<N> {
    fn default() -> Self { Self::ZERO }
}

/// Round an integer quotient to one normalized significand before applying
/// its binary exponent, even when its projected float is out of range.
pub(super) fn wide_ratio<const N: usize>(numerator: Uint<N>, divisor: u64, units: i64) -> Wide {
    wide_integer_ratio(numerator, Uint::from_word(divisor), units)
}

pub(super) fn wide_integer_ratio<const N: usize>(numerator: Uint<N>, denominator: Uint<N>, units: i64) -> Wide {
    if numerator == Uint::ZERO { return Wide::of(0.0); }
    let mut power = numerator.bits() as i64 - denominator.bits() as i64;
    let above = if power >= 0 {
        numerator.cmp(&denominator.shifted(power as usize)).is_ge()
    } else {
        numerator.shifted::<N>((-power) as usize).cmp(&denominator).is_ge()
    };
    if !above { power -= 1; }
    let shift = 52 - power;
    let (scaled, unit) = if shift >= 0 {
        (numerator.shifted(shift as usize), denominator)
    } else {
        (numerator, denominator.shifted((-shift) as usize))
    };
    let (quotient, mut remainder) = scaled.div_rem(unit);
    remainder.mul_word(2);
    let value = quotient.0[0];
    let rounded = value + u64::from(remainder.cmp(&unit).is_gt() || (remainder == unit && value & 1 != 0));
    Wide::new(rounded as f64, units - shift)
}
