//! Reversible integer numerators for sliding averages of finite binary64 values.

use crate::state_words::Words;
use volas_numeric::wide::Wide;

// Binary64 values use at most 2098 bits in units of the smallest subnormal.
// A weighted window has at most usize::MAX terms of weight at most usize::MAX.
// Leave room below the subnormal unit for a difference of two finite means,
// each normalized by up to two machine words, and its wide significand.
pub(crate) const REMAINDER_BITS: usize = (4 * usize::BITS as usize + 53).next_multiple_of(64);
const LIMBS: usize = (2120 + 2 * usize::BITS as usize).div_ceil(64) + REMAINDER_BITS / 64;

fn accumulate(words: &mut [u64], product: u128, shift: usize, negative: bool) {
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

// Binary64 values span 2098 bits in subnormal units. Squares double that
// width. Each accumulator needs an additional count and sign bit.
const FIRST_LIMBS: usize = (2098 + usize::BITS as usize + 1).div_ceil(64);
const SECOND_LIMBS: usize = (4196 + usize::BITS as usize + 1).div_ceil(64);

/// Reversible sums of finite prices and their exact squares.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct DispersionMoments {
    sum: [u64; FIRST_LIMBS],
    square: [u64; SECOND_LIMBS],
}

impl Default for DispersionMoments {
    fn default() -> Self {
        Self { sum: [0; FIRST_LIMBS], square: [0; SECOND_LIMBS] }
    }
}

impl DispersionMoments {
    pub(crate) fn limbs(&self) -> (&[u64; FIRST_LIMBS], &[u64; SECOND_LIMBS]) {
        (&self.sum, &self.square)
    }

    pub(crate) const WORDS: usize = 2 * (FIRST_LIMBS + SECOND_LIMBS);

    pub(crate) fn update(&mut self, value: f64, enter: bool) {
        let (mantissa, exponent) = volas_numeric::ieee::finite_parts(value);
        if mantissa == 0 { return; }
        debug_assert!(value.is_finite());
        let shift = (exponent + 1074) as usize;
        let mantissa = u128::from(mantissa);
        accumulate(&mut self.sum, mantissa, shift, value.is_sign_negative() == enter);
        accumulate(&mut self.square, mantissa * mantissa, 2 * shift, !enter);
        #[cfg(volas_test_work)]
        volas_numeric::exact::work::count_work(1);
    }

    pub(crate) fn read(words: Words<'_>) -> Option<Self> {
        let mut sums = Self::default();
        for (i, limb) in sums.sum.iter_mut().chain(&mut sums.square).enumerate() {
            *limb = volas_numeric::state_words::decode_u64(words.array(2 * i))?;
        }
        Some(sums)
    }

    pub(crate) fn write(&self, words: &mut [f64]) {
        for (&limb, pair) in self.sum.iter().chain(&self.square).zip(words.chunks_exact_mut(2)) {
            pair.copy_from_slice(&volas_numeric::state_words::encode_u64(limb));
        }
    }


}

/// Exact removable first moments, squares, and cross-products of finite pairs.
#[derive(Clone, Copy)]
pub(crate) struct PairMoments {
    first: [[u64; FIRST_LIMBS]; 2],
    products: [[u64; SECOND_LIMBS]; 3],
}

impl Default for PairMoments {
    fn default() -> Self {
        Self { first: [[0; FIRST_LIMBS]; 2], products: [[0; SECOND_LIMBS]; 3] }
    }
}

impl PairMoments {
    pub(crate) const WORDS: usize = 2 * (2 * FIRST_LIMBS + 3 * SECOND_LIMBS);

    pub(crate) fn read(words: Words<'_>) -> Option<Self> {
        let mut state = Self::default();
        let limbs = state.first.iter_mut().flatten().chain(state.products.iter_mut().flatten());
        for (i, limb) in limbs.enumerate() {
            *limb = volas_numeric::state_words::decode_u64(words.array(2 * i))?;
        }
        Some(state)
    }

    pub(crate) fn write(&self, words: &mut [f64]) {
        let limbs = self.first.iter().flatten().chain(self.products.iter().flatten());
        for (&limb, pair) in limbs.zip(words.chunks_exact_mut(2)) {
            pair.copy_from_slice(&volas_numeric::state_words::encode_u64(limb));
        }
    }

    pub(crate) fn limbs(&self) -> (&[[u64; FIRST_LIMBS]; 2], &[[u64; SECOND_LIMBS]; 3]) {
        (&self.first, &self.products)
    }

    pub(crate) fn update(&mut self, values: [f64; 2], enter: bool) {
        let parts = values.map(volas_numeric::ieee::finite_parts);
        for (slot, (word, exponent)) in parts.into_iter().enumerate() {
            accumulate(&mut self.first[slot], u128::from(word), (exponent + 1074) as usize,
                values[slot].is_sign_negative() == enter);
        }
        for (sum, [x, y]) in self.products.iter_mut().zip([[0, 0], [1, 1], [0, 1]]) {
            let [(a, ae), (b, be)] = [parts[x], parts[y]];
            accumulate(sum, u128::from(a) * u128::from(b), (ae + be + 2148) as usize,
                (values[x].is_sign_negative() == values[y].is_sign_negative()) != enter);
        }
        #[cfg(volas_test_work)]
        volas_numeric::exact::work::count_work(1);
    }
}

fn expand_signed_words<'a>(
    words: &[u64], units: i64, budget: &'a volas_numeric::SpillBudget,
) -> Result<volas_numeric::wide::WideExpansion<'a>, volas_numeric::SpillExhausted> {
    let negative = words.last().is_some_and(|word| word >> 63 != 0);
    let sign = if negative { -1.0 } else { 1.0 };
    let mut carry = negative;
    let mut sum = volas_numeric::wide::WideExpansion::with_budget(budget);
    for (i, &limb) in words.iter().enumerate() {
        let limb = if negative {
            let (value, overflow) = (!limb).overflowing_add(u64::from(carry));
            carry = overflow;
            value
        } else {
            limb
        };
        if limb != 0 {
            let exponent = units + 64 * i as i64;
            sum.try_add_bounded(Wide::new(sign * f64::from(limb as u32), exponent))?;
            sum.try_add_bounded(Wide::new(sign * f64::from((limb >> 32) as u32), exponent + 32))?;
        }
    }
    Ok(sum)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Numerator([u64; LIMBS]);

impl Default for Numerator {
    fn default() -> Self {
        Self([0; LIMBS])
    }
}

impl Numerator {
    pub(crate) const WORDS: usize = 2 * LIMBS;

    pub(crate) fn try_expansion<'a>(
        &self, budget: &'a volas_numeric::SpillBudget,
    ) -> Result<volas_numeric::wide::WideExpansion<'a>, volas_numeric::SpillExhausted> {
        expand_signed_words(&self.0, -1074 - REMAINDER_BITS as i64, budget)
    }

    pub(crate) fn csum(self) -> volas_numeric::exact::Csum {
        let high = self.mean([1, 1]);
        if !high.is_finite() {
            return volas_numeric::exact::Csum::from_parts(high, 0.0, false);
        }
        let mut residual = self;
        residual.add_product(-high, 1);
        let low = residual.mean([1, 1]);
        let mut claimed = Self::default();
        claimed.add_product(low, 1);
        volas_numeric::exact::Csum::from_parts(high, low, residual == claimed)
    }

    pub(crate) fn matches_sum(&self, sum: volas_numeric::exact::Csum) -> bool {
        if !sum.is_exact() { return true; }
        let (high, low) = sum.words();
        if !high.is_finite() || !low.is_finite() { return false; }
        let mut claimed = Self::default();
        claimed.add_product(high, 1);
        claimed.add_product(low, 1);
        *self == claimed
    }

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

        accumulate(&mut self.0, product, shift.max(0) as usize, value.is_sign_negative());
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
            pair.copy_from_slice(&volas_numeric::state_words::encode_u64(word));
        }
    }

    pub(crate) fn read(words: Words<'_>) -> Option<Self> {
        let mut out = Self::default();
        for (i, limb) in out.0.iter_mut().enumerate() {
            *limb = volas_numeric::state_words::decode_u64(words.array(2 * i))?;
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

/// Exact divisor factors for a complete finite moving-average window.
pub(crate) fn average_factors(kind: FiniteKind, period: usize) -> [usize; 2] {
    let half = period.div_ceil(2);
    match kind {
        FiniteKind::Sma => [period, 1],
        FiniteKind::Wma => [half, period + usize::from(period.is_multiple_of(2))],
        FiniteKind::Trima => [half, period / 2 + 1],
    }
}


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
        let numerator = match self.kind {
            FiniteKind::Sma => self.total,
            FiniteKind::Wma | FiniteKind::Trima => self.weighted,
        };
        Some((numerator, average_factors(self.kind, period)))
    }
}
