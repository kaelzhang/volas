//! Fallible unsigned limb operations for exact quotient recovery.

use std::cmp::Ordering;
use std::ops::{Deref, DerefMut};

use crate::wide::{Wide, WideSum};
use crate::{SpillBudget, SpillExhausted};

/// Allocation and its charge travel together until ownership moves to the
/// window. A transition charges the existing window before staging any work.
#[derive(Debug)]
pub(crate) struct Buffer<'a, T> {
    values: Vec<T>,
    budget: &'a SpillBudget,
}

impl<'a, T> Buffer<'a, T> {
    pub(crate) fn new(budget: &'a SpillBudget, capacity: usize) -> Result<Self, SpillExhausted> {
        let bytes = storage::<T>(capacity);
        let grant = budget.hold(bytes)?;
        let mut values = Vec::new();
        values.try_reserve_exact(capacity).map_err(|_| SpillExhausted)?;
        let extra = storage::<T>(values.capacity()) - bytes;
        budget.charge(extra)?;
        std::mem::forget(grant);
        Ok(Self { values, budget })
    }

    pub(crate) fn into_vec(mut self) -> Vec<T> {
        self.budget.release(storage::<T>(self.values.capacity()));
        std::mem::take(&mut self.values)
    }

    pub(crate) fn push(&mut self, value: T) {
        assert!(self.values.len() < self.values.capacity());
        self.values.push(value);
    }

    pub(crate) fn pop(&mut self) -> Option<T> {
        self.values.pop()
    }

    pub(crate) fn truncate(&mut self, len: usize) {
        self.values.truncate(len);
    }
}

impl<T> Deref for Buffer<'_, T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.values
    }
}

impl<T> DerefMut for Buffer<'_, T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.values
    }
}

impl<T> Drop for Buffer<'_, T> {
    fn drop(&mut self) {
        let values = std::mem::take(&mut self.values);
        let bytes = storage::<T>(values.capacity());
        drop(values);
        self.budget.release(bytes);
    }
}

pub(crate) fn storage<T>(capacity: usize) -> u128 {
    capacity as u128 * size_of::<T>() as u128
}

pub(crate) type Limbs<'a> = Buffer<'a, u64>;

fn zeros(budget: &SpillBudget, len: usize) -> Result<Limbs<'_>, SpillExhausted> {
    let mut words = Buffer::new(budget, len)?;
    words.values.resize(len, 0);
    Ok(words)
}

pub(crate) fn copy<'a>(budget: &'a SpillBudget, words: &[u64]) -> Result<Limbs<'a>, SpillExhausted> {
    let mut result = Buffer::new(budget, words.len())?;
    result.values.extend_from_slice(words);
    Ok(result)
}

fn trim(words: &mut Limbs<'_>) {
    while words.last() == Some(&0) {
        words.pop();
    }
}

pub(crate) fn bits(words: &[u64]) -> usize {
    words.last().map_or(0, |&top| 64 * (words.len() - 1) + (64 - top.leading_zeros() as usize))
}

pub(crate) fn cmp(left: &[u64], right: &[u64]) -> Ordering {
    left.len().cmp(&right.len()).then_with(|| left.iter().rev().cmp(right.iter().rev()))
}

pub(crate) fn shl<'a>(
    budget: &'a SpillBudget, words: &[u64], shift: usize,
) -> Result<Limbs<'a>, SpillExhausted> {
    if words.is_empty() {
        return Buffer::new(budget, 0);
    }
    let whole = shift / 64;
    let partial = shift % 64;
    let out_bits = bits(words).checked_add(shift).ok_or(SpillExhausted)?;
    let mut out = zeros(budget, out_bits.div_ceil(64))?;
    for (i, &word) in words.iter().enumerate() {
        out[whole + i] |= word << partial;
        if partial != 0 && whole + i + 1 < out.len() {
            out[whole + i + 1] = word >> (64 - partial);
        }
    }
    Ok(out)
}

pub(crate) fn strip_twos(words: &mut Limbs<'_>) -> usize {
    let Some(whole) = words.iter().position(|&word| word != 0) else { return 0; };
    let partial = words[whole].trailing_zeros() as usize;
    let len = words.len() - whole;
    for i in 0..len {
        let low = words[whole + i] >> partial;
        let high = if partial == 0 { 0 } else {
            words.get(whole + i + 1).copied().unwrap_or(0) << (64 - partial)
        };
        words[i] = low | high;
    }
    words.truncate(len);
    trim(words);
    whole * 64 + partial
}

pub(crate) fn add<'a>(budget: &'a SpillBudget, left: &[u64], right: &[u64]) -> Result<Limbs<'a>, SpillExhausted> {
    let len = left.len().max(right.len());
    let mut result = Buffer::new(budget, len.checked_add(1).ok_or(SpillExhausted)?)?;
    let mut carry = 0u128;
    for i in 0..len {
        let sum = u128::from(left.get(i).copied().unwrap_or(0)) + u128::from(right.get(i).copied().unwrap_or(0)) + carry;
        result.push(sum as u64);
        carry = sum >> 64;
    }
    if carry != 0 {
        result.push(carry as u64);
    }
    Ok(result)
}

pub(crate) fn sub<'a>(budget: &'a SpillBudget, left: &[u64], right: &[u64]) -> Result<Limbs<'a>, SpillExhausted> {
    let mut result = copy(budget, left)?;
    sub_shifted(&mut result, right, 0);
    trim(&mut result);
    Ok(result)
}

pub(crate) fn mul<'a>(budget: &'a SpillBudget, left: &[u64], right: &[u64]) -> Result<Limbs<'a>, SpillExhausted> {
    if left.is_empty() || right.is_empty() {
        return Buffer::new(budget, 0);
    }
    if matches!(left, [1]) {
        return copy(budget, right);
    }
    if matches!(right, [1]) {
        return copy(budget, left);
    }
    let mut result = zeros(budget, left.len().checked_add(right.len()).ok_or(SpillExhausted)?)?;
    for (i, &a) in left.iter().enumerate() {
        let mut carry = 0;
        for (j, &b) in right.iter().enumerate() {
            let total = u128::from(a) * u128::from(b) + u128::from(result[i + j]) + carry;
            result[i + j] = total as u64;
            carry = total >> 64;
        }
        result[i + right.len()] = carry as u64;
    }
    trim(&mut result);
    Ok(result)
}

fn shifted_word(words: &[u64], shift: usize, index: usize) -> u64 {
    let Some(index) = index.checked_sub(shift / 64) else { return 0; };
    let partial = shift % 64;
    let low = words.get(index).copied().unwrap_or(0) << partial;
    if partial == 0 || index == 0 {
        low
    } else {
        low | (words.get(index - 1).copied().unwrap_or(0) >> (64 - partial))
    }
}

pub(crate) fn cmp_shifted(left: &[u64], right: &[u64], shift: usize) -> Ordering {
    let right_bits = if right.is_empty() { 0 } else { bits(right) + shift };
    bits(left).cmp(&right_bits).then_with(|| {
        (0..left.len()).rev().map(|index| left[index].cmp(&shifted_word(right, shift, index)))
            .find(|order| *order != Ordering::Equal).unwrap_or(Ordering::Equal)
    })
}

fn sub_shifted(left: &mut [u64], right: &[u64], shift: usize) {
    let mut borrow = false;
    for (i, word) in left.iter_mut().enumerate().skip(shift / 64) {
        let (difference, first) = word.overflowing_sub(shifted_word(right, shift, i));
        let (difference, second) = difference.overflowing_sub(u64::from(borrow));
        *word = difference;
        borrow = first || second;
    }
    debug_assert!(!borrow);
}

pub(crate) fn div_rem<'a>(
    budget: &'a SpillBudget, numerator: &[u64], denominator: &[u64],
) -> Result<(Limbs<'a>, Limbs<'a>), SpillExhausted> {
    debug_assert!(!denominator.is_empty());
    if cmp(numerator, denominator) == Ordering::Less {
        return Ok((Buffer::new(budget, 0)?, copy(budget, numerator)?));
    }
    if let [divisor] = denominator {
        let mut quotient = zeros(budget, numerator.len())?;
        let mut remainder = 0;
        for (word, &input) in quotient.iter_mut().zip(numerator).rev() {
            let value = (u128::from(remainder) << 64) | u128::from(input);
            *word = (value / u128::from(*divisor)) as u64;
            remainder = (value % u128::from(*divisor)) as u64;
        }
        trim(&mut quotient);
        let remainder = if remainder == 0 { copy(budget, &[])? } else { copy(budget, &[remainder])? };
        return Ok((quotient, remainder));
    }
    let last = bits(numerator) - bits(denominator);
    let mut quotient = zeros(budget, last / 64 + 1)?;
    let mut remainder = copy(budget, numerator)?;
    for shift in (0..=last).rev() {
        if cmp_shifted(&remainder, denominator, shift) != Ordering::Less {
            sub_shifted(&mut remainder, denominator, shift);
            trim(&mut remainder);
            quotient[shift / 64] |= 1u64 << (shift % 64);
        }
    }
    trim(&mut quotient);
    Ok((quotient, remainder))
}



/// Owned binary-scaled rational retained by a quotient window.
#[derive(Debug)]
pub(crate) struct LimbRational {
    numerator: Vec<u64>,
    denominator: Vec<u64>,
    negative: bool,
    exponent: i64,
}

impl LimbRational {
    pub(crate) fn bytes(&self) -> u128 {
        storage::<u64>(self.numerator.capacity() + self.denominator.capacity())
    }

    pub(crate) fn factor(&self) -> Option<&[u64]> {
        (!self.numerator.is_empty()).then_some(&self.denominator)
    }

    pub(crate) fn try_clone_in(&self, budget: &SpillBudget) -> Result<Self, SpillExhausted> {
        let numerator = copy(budget, &self.numerator)?;
        let denominator = copy(budget, &self.denominator)?;
        Ok(Self { numerator: numerator.into_vec(), denominator: denominator.into_vec(), ..*self })
    }
}

/// Signed odd integer times a power of two. Zero always has an empty magnitude.
pub(super) struct Dyadic<'a> {
    magnitude: Limbs<'a>,
    negative: bool,
    exponent: i64,
}

impl<'a> Dyadic<'a> {
    fn zero(budget: &'a SpillBudget) -> Result<Self, SpillExhausted> {
        Ok(Self { magnitude: copy(budget, &[])?, negative: false, exponent: 0 })
    }

    pub(super) fn wide(budget: &'a SpillBudget, value: Wide) -> Result<Self, SpillExhausted> {
        let (significand, power) = value.parts();
        if significand == 0.0 {
            return Self::zero(budget);
        }
        let bits = significand.to_bits();
        let word = (1u64 << 52) | (bits & ((1u64 << 52) - 1));
        let trailing = word.trailing_zeros();
        Ok(Self {
            magnitude: copy(budget, &[word >> trailing])?,
            negative: significand.is_sign_negative(),
            exponent: power - 52 + i64::from(trailing),
        })
    }

    pub(super) fn sum(budget: &'a SpillBudget, value: &WideSum) -> Result<Self, SpillExhausted> {
        let mut sum = Self::zero(budget)?;
        for &word in value.words_slice() {
            sum = sum.add(&Self::wide(budget, word)?, budget)?;
        }
        Ok(sum)
    }

    fn copy(&self, budget: &'a SpillBudget) -> Result<Self, SpillExhausted> {
        Ok(Self { magnitude: copy(budget, &self.magnitude)?, ..*self })
    }

    pub(super) fn mul(&self, rhs: &Self, budget: &'a SpillBudget) -> Result<Self, SpillExhausted> {
        Ok(Self {
            magnitude: mul(budget, &self.magnitude, &rhs.magnitude)?,
            negative: self.negative ^ rhs.negative,
            exponent: self.exponent + rhs.exponent,
        })
    }

    fn mul_mag(&self, rhs: &[u64], budget: &'a SpillBudget) -> Result<Self, SpillExhausted> {
        Ok(Self { magnitude: mul(budget, &self.magnitude, rhs)?, ..*self })
    }

    fn div_mag(&self, rhs: &[u64], budget: &'a SpillBudget) -> Result<Self, SpillExhausted> {
        Ok(Self { magnitude: exact_div(budget, &self.magnitude, rhs)?, ..*self })
    }

    fn add(&self, rhs: &Self, budget: &'a SpillBudget) -> Result<Self, SpillExhausted> {
        if self.magnitude.is_empty() {
            return rhs.copy(budget);
        }
        if rhs.magnitude.is_empty() {
            return self.copy(budget);
        }
        let power = self.exponent.min(rhs.exponent);
        let left = shl(budget, &self.magnitude, usize::try_from(self.exponent - power).map_err(|_| SpillExhausted)?)?;
        let right = shl(budget, &rhs.magnitude, usize::try_from(rhs.exponent - power).map_err(|_| SpillExhausted)?)?;
        let (mut magnitude, negative) = if self.negative == rhs.negative {
            (add(budget, &left, &right)?, self.negative)
        } else {
            match cmp(&left, &right) {
                Ordering::Less => (sub(budget, &right, &left)?, rhs.negative),
                Ordering::Equal => return Self::zero(budget),
                Ordering::Greater => (sub(budget, &left, &right)?, self.negative),
            }
        };
        let exponent = power + strip_twos(&mut magnitude) as i64;
        Ok(Self { magnitude, negative, exponent })
    }
}

fn exact_div<'a>(budget: &'a SpillBudget, num: &[u64], den: &[u64]) -> Result<Limbs<'a>, SpillExhausted> {
    if matches!(den, [1]) {
        return copy(budget, num);
    }
    let (quotient, remainder) = div_rem(budget, num, den)?;
    debug_assert!(remainder.is_empty());
    Ok(quotient)
}

pub(super) struct LimbRatio<'a> {
    numerator: Dyadic<'a>,
    denominator: Limbs<'a>,
}

impl<'a> LimbRatio<'a> {
    pub(super) fn ratio(
        mut numerator: Dyadic<'a>, den: Dyadic<'a>,
    ) -> Self {
        numerator.negative ^= den.negative;
        numerator.exponent -= den.exponent;
        Self { numerator, denominator: den.magnitude }
    }

    pub(super) fn integer(numerator: Dyadic<'a>, budget: &'a SpillBudget) -> Result<Self, SpillExhausted> {
        Ok(Self { numerator, denominator: copy(budget, &[1])? })
    }

    pub(super) fn add(self, rhs: Self, budget: &'a SpillBudget) -> Result<Self, SpillExhausted> {
        if self.denominator[..] == rhs.denominator[..] {
            return Ok(Self { numerator: self.numerator.add(&rhs.numerator, budget)?, denominator: self.denominator });
        }
        let left = self.numerator.mul_mag(&rhs.denominator, budget)?;
        let right = rhs.numerator.mul_mag(&self.denominator, budget)?;
        Ok(Self {
            numerator: left.add(&right, budget)?,
            denominator: mul(budget, &self.denominator, &rhs.denominator)?,
        })
    }

    pub(super) fn into_owned(self) -> LimbRational {
        LimbRational {
            numerator: self.numerator.magnitude.into_vec(),
            denominator: self.denominator.into_vec(),
            negative: self.numerator.negative,
            exponent: self.numerator.exponent,
        }
    }
}

#[derive(Default)]
pub(crate) struct LimbTotals {
    numerator: [(Vec<u64>, bool, i64); 2],
    denominator: Vec<u64>,
}

impl LimbTotals {
    pub(crate) fn bytes(&self) -> u128 {
        storage::<u64>(self.denominator.capacity()
            + self.numerator.iter().map(|(words, _, _)| words.capacity()).sum::<usize>())
    }

    fn denominator(&self) -> &[u64] {
        if self.denominator.is_empty() { &[1] } else { &self.denominator }
    }

    pub(crate) fn updated(
        &self, budget: &SpillBudget, leaving: (Option<&LimbRational>, bool),
        entering: (Option<&LimbRational>, bool), weight: usize, move_weights: bool,
    ) -> Result<Self, SpillExhausted> {
        let mut den = copy(budget, self.denominator())?;
        let (a, an, ae) = &self.numerator[0];
        let (b, bn, be) = &self.numerator[1];
        let mut sum = Dyadic { magnitude: copy(budget, a)?, negative: *an, exponent: *ae };
        let mut weighted = Dyadic { magnitude: copy(budget, b)?, negative: *bn, exponent: *be };
        if move_weights {
            sum.negative = !sum.negative;
            weighted = weighted.add(&sum, budget)?;
            sum.negative = !sum.negative;
        }
        if let (Some(row), remove_factor) = leaving {
            let scaled = row.scaled_to(&den, budget)?;
            let scaled = Dyadic { negative: !scaled.negative, ..scaled };
            sum = sum.add(&scaled, budget)?;
            if remove_factor {
                let factor = row.denominator.as_slice();
                den = exact_div(budget, &den, factor)?;
                sum = sum.div_mag(factor, budget)?;
                weighted = weighted.div_mag(factor, budget)?;
            }
        }
        if let (Some(row), add_factor) = entering {
            if add_factor {
                den = mul(budget, &den, &row.denominator)?;
                sum = sum.mul_mag(&row.denominator, budget)?;
                weighted = weighted.mul_mag(&row.denominator, budget)?;
            }
            let scaled = row.scaled_to(&den, budget)?;
            sum = sum.add(&scaled, budget)?;
            if weight != 0 {
                let term = scaled.mul_mag(&[weight as u64], budget)?;
                weighted = weighted.add(&term, budget)?;
            }
        }
        Ok(Self {
            numerator: [sum, weighted].map(|value| (value.magnitude.into_vec(), value.negative, value.exponent)),
            denominator: den.into_vec(),
        })
    }

    pub(crate) fn divided_by(&self, weighted: bool, divisor: &WideSum, budget: &SpillBudget) -> Result<f64, SpillExhausted> {
        let (num, negative, exp) = &self.numerator[usize::from(weighted)];
        let div = Dyadic::sum(budget, divisor)?;
        if div.magnitude.is_empty() {
            return Ok(if num.is_empty() { f64::NAN } else if *negative { f64::NEG_INFINITY } else { f64::INFINITY });
        }
        let den = mul(budget, self.denominator(), &div.magnitude)?;
        round_limbs(num, &den, *exp - div.exponent, *negative ^ div.negative, budget)
    }
}

impl LimbRational {
    pub(super) fn try_round(&self, budget: &SpillBudget) -> Result<f64, SpillExhausted> {
        let _limbs = budget.hold(self.bytes())?;
        round_limbs(&self.numerator, &self.denominator, self.exponent, self.negative, budget)
    }

    fn scaled_to<'a>(&self, common: &[u64], budget: &'a SpillBudget) -> Result<Dyadic<'a>, SpillExhausted> {
        let factor = exact_div(budget, common, &self.denominator)?;
        Ok(Dyadic {
            magnitude: mul(budget, &self.numerator, &factor)?,
            negative: self.negative,
            exponent: self.exponent,
        })
    }
}

fn round_limbs(
    num: &[u64], den: &[u64], exp: i64, negative: bool, budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    let sign = u64::from(negative) << 63;
    if num.is_empty() {
        return Ok(f64::from_bits(sign));
    }
    let diff = bits(num) as i64 - bits(den) as i64;
    let lower = if diff >= 0 {
        cmp_shifted(num, den, diff as usize) == Ordering::Less
    } else {
        cmp_shifted(den, num, (-diff) as usize) == Ordering::Greater
    };
    let mut exponent = exp + diff - i64::from(lower);
    if exponent > 1023 {
        return Ok(f64::from_bits(sign | f64::INFINITY.to_bits()));
    }
    if exponent < -1075 {
        return Ok(f64::from_bits(sign));
    }
    let shift = exp - (exponent - 52).max(-1074);
    let scaled_num = shl(budget, num, shift.max(0) as usize)?;
    let scaled_den = shl(budget, den, (-shift).max(0) as usize)?;
    let (quotient, remainder) = div_rem(budget, &scaled_num, &scaled_den)?;
    let mut q = quotient.first().copied().unwrap_or(0);
    debug_assert!(quotient.len() <= 1);
    match cmp_shifted(&scaled_den, &remainder, 1) {
        Ordering::Less => q += 1,
        Ordering::Equal => q += q & 1,
        Ordering::Greater => {}
    }
    if exponent < -1022 {
        return Ok(f64::from_bits(sign | q));
    }
    if q == (1u64 << 53) {
        q >>= 1;
        exponent += 1;
    }
    if exponent > 1023 {
        return Ok(f64::from_bits(sign | f64::INFINITY.to_bits()));
    }
    Ok(f64::from_bits(sign | ((exponent + 1023) as u64) << 52 | (q & ((1u64 << 52) - 1))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_bigint::BigUint;

    fn integer(words: &[u64]) -> BigUint {
        words.iter().rev().fold(BigUint::from(0u8), |mut value, word| {
            value <<= 64;
            value += *word;
            value
        })
    }

    #[test]
    fn limb_operations_agree_with_independent_integers() {
        let budget = SpillBudget::new(4096);
        for (a, b) in [
            (&[u64::MAX, u64::MAX, 1][..], &[u64::MAX - 2, 5][..]),
            (&[0, 0, 1], &[u64::MAX]),
            (&[42], &[3]),
        ] {
            let left = integer(a);
            let right = integer(b);
            assert_eq!(integer(&add(&budget, a, b).unwrap()), &left + &right);
            assert_eq!(integer(&sub(&budget, a, b).unwrap()), &left - &right);
            assert_eq!(integer(&mul(&budget, a, b).unwrap()), &left * &right);
            let (quotient, remainder) = div_rem(&budget, a, b).unwrap();
            assert_eq!(integer(&quotient), &left / &right);
            assert_eq!(integer(&remainder), &left % &right);
            for shift in [0, 1, 63, 64, 65, 137] {
                let mut scaled = shl(&budget, a, shift).unwrap();
                assert_eq!(integer(&scaled), &left << shift);
                let removed = strip_twos(&mut scaled);
                assert_eq!(removed as u64, left.trailing_zeros().unwrap() + shift as u64);
                assert_eq!(integer(&scaled), &left >> (removed - shift));
            }
        }
    }

    #[test]
    fn quotient_projection_handles_halfway_subnormal_and_overflow() {
        let budget = SpillBudget::new(4096);
        for (num, den, exponent, negative, expected) in [
            (1, 1, -1075, false, 0.0),
            (1, 1, -1075, true, -0.0),
            (3, 1, -1075, false, f64::from_bits(2)),
            ((1u64 << 53) + 1, 1, -53, false, 1.0),
            ((1u64 << 53) + 3, 1, -53, false, f64::from_bits(1.0_f64.to_bits() + 2)),
            ((1u64 << 54) - 1, 1, 970, false, f64::INFINITY),
        ] {
            let actual = round_limbs(&[num], &[den], exponent, negative, &budget).unwrap();
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
}
