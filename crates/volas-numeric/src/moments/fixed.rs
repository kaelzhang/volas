//! Reversible, stack-based moments of finite binary64 samples.

mod numerator;
mod powers;

pub use numerator::{FixedNumerator, FIXED_NUMERATOR_LIMBS};
pub use powers::FixedPowerSums;

use crate::ieee::finite_parts;
use crate::quotient::fixed::{round_ratio_wide, FixedInt, FixedUint};
use crate::wide::{Wide, WideExpansion};
use crate::{SpillBudget, SpillExhausted};

use super::CertifiedMoments;

// Binary64 values span 2098 bits in units of the smallest subnormal.
// Squares double that width. Each sum needs an additional count and sign bit.
const FIRST_BITS: usize = 2098 + usize::BITS as usize;
const SECOND_BITS: usize = 4196 + usize::BITS as usize;
const FIRST_LIMBS: usize = (FIRST_BITS + 1).div_ceil(64);
const SECOND_LIMBS: usize = (SECOND_BITS + 1).div_ceil(64);

/// Exact removable sum and sum of squares of a finite sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixedVariance {
    sum: [u64; FIRST_LIMBS],
    square: [u64; SECOND_LIMBS],
}

impl Default for FixedVariance {
    fn default() -> Self { Self::new() }
}

impl FixedVariance {
    pub const ENCODED_LEN: usize = 8 * (FIRST_LIMBS + SECOND_LIMBS);

    pub fn new() -> Self {
        Self { sum: [0; FIRST_LIMBS], square: [0; SECOND_LIMBS] }
    }

    pub fn update(&mut self, value: f64, entering: bool) {
        debug_assert!(value.is_finite());
        let (mantissa, exponent) = finite_parts(value);
        let shift = (exponent + 1074) as usize;
        let mantissa = u128::from(mantissa);
        accumulate(&mut self.sum, mantissa, shift, value.is_sign_negative() == entering);
        accumulate(&mut self.square, mantissa * mantissa, 2 * shift, !entering);
    }

    pub fn readout(&self, count: usize) -> Option<CertifiedMoments> {
        if count == 0 { return None; }
        Some(CertifiedMoments::from_sums(signed_words(&self.sum), signed_words(&self.square), count))
    }

    pub fn encode(&self, out: &mut [u8]) -> bool {
        encode_limbs(self.sum.iter().chain(&self.square), out, Self::ENCODED_LEN)
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut sums = Self::new();
        decode_limbs(sums.sum.iter_mut().chain(&mut sums.square), bytes, Self::ENCODED_LEN)?;
        (fits_signed(&sums.sum, FIRST_BITS) && fits_unsigned(&sums.square, SECOND_BITS))
            .then_some(sums)
    }
}

/// Exact removable first moments, squares, and cross-products of finite pairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixedPairMoments {
    first: [[u64; FIRST_LIMBS]; 2],
    products: [[u64; SECOND_LIMBS]; 3],
}

impl Default for FixedPairMoments {
    fn default() -> Self { Self::new() }
}

impl FixedPairMoments {
    pub const ENCODED_LEN: usize = 8 * (2 * FIRST_LIMBS + 3 * SECOND_LIMBS);

    pub fn new() -> Self {
        Self { first: [[0; FIRST_LIMBS]; 2], products: [[0; SECOND_LIMBS]; 3] }
    }

    pub fn update(&mut self, values: [f64; 2], entering: bool) {
        debug_assert!(values.iter().all(|value| value.is_finite()));
        let parts = values.map(finite_parts);
        for (slot, (word, exponent)) in parts.into_iter().enumerate() {
            accumulate(&mut self.first[slot], u128::from(word), (exponent + 1074) as usize,
                values[slot].is_sign_negative() == entering);
        }
        for (sum, [x, y]) in self.products.iter_mut().zip([[0, 0], [1, 1], [0, 1]]) {
            let [(a, ae), (b, be)] = [parts[x], parts[y]];
            accumulate(sum, u128::from(a) * u128::from(b), (ae + be + 2148) as usize,
                (values[x].is_sign_negative() == values[y].is_sign_negative()) != entering);
        }
    }

    /// Centered products multiplied by the sample size, in extended binary units.
    /// Entries are x squared, y squared, and the cross-product, in that order.
    pub fn comoments(&self, count: usize, correlation: bool) -> [Wide; 3] {
        let [x, y] = self.first.each_ref().map(signed_words::<FIRST_LIMBS, MOMENT_WORDS>);
        let centered = |product: &[u64; SECOND_LIMBS], a, b| {
            let moment = center_product(signed_words(product), a, b, count);
            round_ratio_wide(&moment, &FixedUint::ONE, -2148)
        };
        let cross = centered(&self.products[2], x, y);
        if correlation {
            [centered(&self.products[0], x, x), centered(&self.products[1], y, y), cross]
        } else {
            [Wide::of(0.0), Wide::of(0.0), cross]
        }
    }

    pub fn encode(&self, out: &mut [u8]) -> bool {
        let limbs = self.first.iter().flatten().chain(self.products.iter().flatten());
        encode_limbs(limbs, out, Self::ENCODED_LEN)
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut sums = Self::new();
        let limbs = sums.first.iter_mut().flatten().chain(sums.products.iter_mut().flatten());
        decode_limbs(limbs, bytes, Self::ENCODED_LEN)?;
        (sums.first.iter().all(|sum| fits_signed(sum, FIRST_BITS))
            && fits_unsigned(&sums.products[0], SECOND_BITS)
            && fits_unsigned(&sums.products[1], SECOND_BITS)
            && fits_signed(&sums.products[2], SECOND_BITS)).then_some(sums)
    }
}

// The centered numerator adds another factor of the count. Leave headroom
// for the normalized significand and for scale restoration in quotient reads.
pub(super) const MOMENT_WORDS: usize = (4196 + 2 * usize::BITS as usize + 64).div_ceil(64);
pub(super) type Moment = FixedInt<MOMENT_WORDS>;

pub(super) fn center_product(mut total: Moment, x: Moment, y: Moment, count: usize) -> Moment {
    total.magnitude.mul_word(count as u64);
    total.add(&Moment::new(x.magnitude.mul(&y.magnitude), x.negative == y.negative));
    total
}

pub(super) fn try_fixed_int_expansion<'a, const N: usize>(
    value: &FixedInt<N>,
    binary_units: i64,
    budget: &'a SpillBudget,
) -> std::result::Result<WideExpansion<'a>, SpillExhausted> {
    let sign = if value.negative { -1.0 } else { 1.0 };
    let mut sum = WideExpansion::with_budget(budget);
    for (i, &word) in value.magnitude.0.iter().enumerate().filter(|&(_, &word)| word != 0) {
        let exponent = binary_units + 64 * i as i64;
        sum.try_add_bounded(Wide::new(sign * f64::from(word as u32), exponent))?;
        sum.try_add_bounded(Wide::new(sign * f64::from((word >> 32) as u32), exponent + 32))?;
    }
    Ok(sum)
}

fn signed_words<const N: usize, const M: usize>(words: &[u64; N]) -> FixedInt<M> {
    let negative = words[N - 1] >> 63 != 0;
    let mut carry = negative;
    let mut magnitude = FixedUint::ZERO;
    for (word, &source) in magnitude.0.iter_mut().zip(words) {
        if negative {
            (*word, carry) = (!source).overflowing_add(u64::from(carry));
        } else {
            *word = source;
        }
    }
    FixedInt::new(magnitude, negative)
}

fn fits_signed(words: &[u64], magnitude_bits: usize) -> bool {
    let offset = magnitude_bits % 64;
    let sign = words[words.len() - 1] >> 63;
    let top = words[magnitude_bits / 64] >> offset;
    top == if sign == 0 { 0 } else { u64::MAX >> offset }
}

fn fits_unsigned(words: &[u64], magnitude_bits: usize) -> bool {
    words[magnitude_bits / 64] >> (magnitude_bits % 64) == 0
}

fn encode_limbs<'a>(limbs: impl Iterator<Item = &'a u64>, out: &mut [u8], len: usize) -> bool {
    if out.len() != len { return false; }
    for (word, bytes) in limbs.zip(out.chunks_exact_mut(8)) {
        bytes.copy_from_slice(&word.to_le_bytes());
    }
    true
}

fn decode_limbs<'a>(
    limbs: impl Iterator<Item = &'a mut u64>, bytes: &[u8], len: usize,
) -> Option<()> {
    if bytes.len() != len { return None; }
    for (word, bytes) in limbs.zip(bytes.chunks_exact(8)) {
        *word = u64::from_le_bytes(bytes.try_into().ok()?);
    }
    Some(())
}

fn accumulate(words: &mut [u64], product: u128, shift: usize, negative: bool) {
    if product == 0 { return; }
    let offset = shift % 64;
    let lo = product as u64;
    let hi = (product >> 64) as u64;
    let (mid, top) = if offset == 0 {
        (hi, 0)
    } else {
        ((hi << offset) | (lo >> (64 - offset)), hi >> (64 - offset))
    };
    let terms = [lo << offset, mid, top];
    let mut carry = 0;
    for (i, word) in words[shift / 64..].iter_mut().enumerate() {
        let term = i128::from(terms.get(i).copied().unwrap_or(0));
        let next = i128::from(*word) + carry + if negative { -term } else { term };
        *word = next as u64;
        carry = next >> 64;
        if i >= terms.len() - 1 && carry == 0 {
            break;
        }
    }
}
