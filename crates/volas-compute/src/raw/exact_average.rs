//! Reversible integer numerators for sliding averages of finite binary64 values.

use crate::state_words::{read_u32, Words};
use volas_numeric::wide::Wide;

// Binary64 values use at most 2098 bits in units of the smallest subnormal.
// A weighted window has at most usize::MAX terms of weight at most usize::MAX.
// Leave room below the subnormal unit for a difference of two finite means,
// each normalized by up to two machine words, and its wide significand.
pub(crate) const REMAINDER_BITS: usize = (4 * usize::BITS as usize + 53).next_multiple_of(64);
const LIMBS: usize = (2120 + 2 * usize::BITS as usize).div_ceil(64) + REMAINDER_BITS / 64;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Numerator([u64; LIMBS]);

impl Default for Numerator {
    fn default() -> Self {
        Self([0; LIMBS])
    }
}

impl Numerator {
    pub(crate) const WORDS: usize = 2 * LIMBS;

    pub(crate) fn add_product(&mut self, value: f64, weight: usize) {
        self.add_scaled_product(value, 0, weight);
    }

    pub(crate) fn add_wide_product(&mut self, value: Wide, weight: usize) {
        let (significand, power) = value.parts();
        self.add_scaled_product(significand, power, weight);
    }

    fn add_scaled_product(&mut self, value: f64, power: i64, weight: usize) {
        debug_assert!(value.is_finite());
        let (mantissa, exponent) = volas_numeric::ieee::finite_parts(value);
        let shift = i64::from(exponent) + 1074 + REMAINDER_BITS as i64 + power;
        let mantissa = mantissa
            .checked_shr((-shift.min(0)).min(64) as u32)
            .unwrap_or(0);
        let product = u128::from(mantissa) * weight as u128;
        if product == 0 {
            return;
        }

        let shift = shift.max(0) as usize;
        let offset = shift % 64;
        let lo = product as u64;
        let hi = (product >> 64) as u64;
        let (mid, top) = if offset == 0 {
            (hi, 0)
        } else {
            ((hi << offset) | (lo >> (64 - offset)), hi >> (64 - offset))
        };
        let terms = [lo << offset, mid, top];
        let negative = value.is_sign_negative();
        let mut carry = 0;
        for (i, word) in self.0[shift / 64..].iter_mut().enumerate() {
            let term = i128::from(terms.get(i).copied().unwrap_or(0));
            let next = i128::from(*word) + carry + if negative { -term } else { term };
            *word = next as u64;
            carry = next >> 64;
            if i >= terms.len() - 1 && carry == 0 {
                break;
            }
        }
    }

    pub(crate) fn add(&mut self, other: Self) {
        self.combine(other, false);
    }
    pub(crate) fn sub(&mut self, other: Self) {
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

    pub(crate) fn write(self, words: &mut [f64]) {
        for (word, pair) in self.0.into_iter().zip(words.chunks_exact_mut(2)) {
            pair.copy_from_slice(&[f64::from(word as u32), f64::from((word >> 32) as u32)]);
        }
    }

    pub(crate) fn read(words: Words<'_>) -> Option<Self> {
        let mut out = Self::default();
        for (i, limb) in out.0.iter_mut().enumerate() {
            let low = u64::from(read_u32(words.get(2 * i))?);
            let high = u64::from(read_u32(words.get(2 * i + 1))?);
            *limb = low | high << 32;
        }
        Some(out)
    }

    pub(crate) fn magnitude(mut self) -> (bool, [u64; LIMBS]) {
        let negative = self.0[LIMBS - 1] >> 63 != 0;
        if negative {
            let mut magnitude = Self::default();
            magnitude.sub(self);
            self = magnitude;
        }
        (negative, self.0)
    }

    /// Divide in subnormal units and round once, including halfway cases.
    pub(crate) fn mean(self, factors: [usize; 2]) -> f64 {
        self.divide(factors[0] as u128 * factors[1] as u128)
    }

    pub(crate) fn divide(mut self, divisor: u128) -> f64 {
        let negative = self.0[LIMBS - 1] >> 63 != 0;
        if negative {
            let mut magnitude = Self::default();
            magnitude.sub(self);
            self = magnitude;
        }
        let mut remainder = 0_u128;
        for word in self.0.iter_mut().rev().skip_while(|word| **word == 0) {
            if divisor == 1 {
                break;
            }
            if divisor <= u128::from(u64::MAX) {
                let dividend = (remainder << 64) | u128::from(*word);
                *word = (dividend / divisor) as u64;
                remainder = dividend % divisor;
            } else {
                // The divisor is bounded by the triangular number of a usize period.
                // Doubling its remainder therefore still fits u128.
                let mut quotient = 0;
                for bit in (0..64).rev() {
                    remainder = (remainder << 1) | u128::from((*word >> bit) & 1);
                    if remainder >= divisor {
                        quotient |= 1 << bit;
                        remainder -= divisor;
                    }
                }
                *word = quotient;
            }
        }
        let bits = self
            .0
            .iter()
            .rposition(|&word| word != 0)
            .map_or(0, |i| 64 * (i + 1) - self.0[i].leading_zeros() as usize);
        let shift = bits.saturating_sub(53).max(REMAINDER_BITS);
        let sign = u64::from(negative) << 63;
        if shift - REMAINDER_BITS > 2045 {
            return f64::from_bits(sign | f64::INFINITY.to_bits());
        }

        let (word, offset) = (shift / 64, shift % 64);
        let mut retained = self.0[word] >> offset;
        if offset != 0 && word + 1 < LIMBS {
            retained |= self.0[word + 1] << (64 - offset);
        }
        let (word, bit) = ((shift - 1) / 64, (shift - 1) % 64);
        let mask = 1_u64 << bit;
        let half = self.0[word] & mask != 0;
        let sticky = remainder != 0
            || self.0[word] & (mask - 1) != 0
            || self.0[..word].iter().any(|&limb| limb != 0);
        let rounded = retained + u64::from(half && (sticky || retained & 1 != 0));
        f64::from_bits(sign | ((((shift - REMAINDER_BITS) as u64) << 52) + rounded))
    }
}

/// The exact finite leg of a contiguous oscillator. It advances directly
/// over the borrowed input alongside the original rounded batch values.
use crate::raw::indicators::FiniteKind;

pub(crate) struct RollingNumerator<'a> {
    source: &'a [f64],
    period: usize,
    kind: FiniteKind,
    total: Numerator,
    weighted: Numerator,
    left: Numerator,
    right: Numerator,
}

impl<'a> RollingNumerator<'a> {
    pub(crate) fn new(source: &'a [f64], period: usize, kind: Option<FiniteKind>) -> Option<Self> {
        kind.map(|kind| Self {
            source,
            period,
            kind,
            total: Numerator::default(),
            weighted: Numerator::default(),
            left: Numerator::default(),
            right: Numerator::default(),
        })
    }

    pub(crate) fn advance(&mut self, row: usize) -> Option<(Numerator, [usize; 2])> {
        let period = self.period;
        let half = period.div_ceil(2);
        let suffix = period - (half - 1);
        let incoming = self.source[row];
        if row >= period {
            let start = row - period;
            let outgoing = self.source[start];
            match self.kind {
                FiniteKind::Sma => {}
                FiniteKind::Wma => {
                    self.weighted.sub(self.total);
                    self.weighted.add_product(incoming, period);
                }
                FiniteKind::Trima => {
                    self.weighted.sub(self.left);
                    self.weighted.add(self.right);
                    self.weighted.add_product(incoming, 1);
                    self.left.add_product(-outgoing, 1);
                    self.left.add_product(self.source[start + half], 1);
                    if half > 1 {
                        self.right.add_product(-self.source[start + suffix], 1);
                        self.right.add_product(incoming, 1);
                    }
                }
            }
            self.total.add_product(-outgoing, 1);
        } else if self.kind == FiniteKind::Wma {
            self.weighted.add_product(incoming, row + 1);
        } else if self.kind == FiniteKind::Trima {
            self.weighted
                .add_product(incoming, (row + 1).min(period - row).min(half));
            if row < half {
                self.left.add_product(incoming, 1);
            }
            if row >= suffix {
                self.right.add_product(incoming, 1);
            }
        }
        self.total.add_product(incoming, 1);
        if row + 1 < period {
            return None;
        }
        Some(match self.kind {
            FiniteKind::Sma => (self.total, [period, 1]),
            FiniteKind::Wma => (
                self.weighted,
                [half, period + usize::from(period.is_multiple_of(2))],
            ),
            FiniteKind::Trima => (self.weighted, [half, period / 2 + 1]),
        })
    }
}
