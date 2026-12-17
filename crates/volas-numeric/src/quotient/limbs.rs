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

    /// Move out the backing vector while keeping its bytes charged in `budget`.
    /// The caller becomes responsible for releasing the returned byte count.
    pub(crate) fn into_vec_charged(mut self) -> (Vec<T>, u128) {
        let bytes = storage::<T>(self.values.capacity());
        (std::mem::take(&mut self.values), bytes)
    }

    pub(super) fn belongs_to(&self, budget: &SpillBudget) -> bool {
        std::ptr::eq(self.budget, budget)
    }

    pub(super) fn capacity(&self) -> usize {
        self.values.capacity()
    }

    pub(super) fn append(&mut self, old: &mut Self) {
        assert!(old.len() <= self.values.capacity() - self.values.len());
        self.values.append(&mut old.values);
    }

    pub(crate) fn push(&mut self, value: T) {
        assert!(self.values.len() < self.values.capacity());
        self.values.push(value);
    }

    pub(crate) fn try_push(&mut self, value: T) -> Result<(), SpillExhausted> {
        if self.values.len() == self.values.capacity() {
            let next_cap = self.values.capacity().saturating_mul(2).max(4);
            let mut replacement = Self::new(self.budget, next_cap)?;
            for old in self.values.drain(..) {
                replacement.push(old);
            }
            *self = replacement;
        }
        self.values.push(value);
        Ok(())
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
    words.iter().rposition(|&word| word != 0)
        .map_or(0, |i| 64 * (i + 1) - words[i].leading_zeros() as usize)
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
    let left_bits = bits(left);
    let right_bits = bits(right);
    let right_bits = if right_bits == 0 { 0 } else { right_bits + shift };
    left_bits.cmp(&right_bits).then_with(|| {
        (0..left_bits.div_ceil(64)).rev().map(|index| left[index].cmp(&shifted_word(right, shift, index)))
            .find(|order| *order != Ordering::Equal).unwrap_or(Ordering::Equal)
    })
}

pub(super) fn sub_shifted(left: &mut [u64], right: &[u64], shift: usize) {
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

    pub(crate) fn is_zero(&self) -> bool {
        self.numerator.is_empty()
    }

    pub(crate) fn denominator(&self) -> &[u64] {
        if self.denominator.is_empty() { &[1] } else { &self.denominator }
    }

    pub(crate) fn factor(&self) -> Option<&[u64]> {
        (!self.numerator.is_empty()).then_some(self.denominator())
    }

    pub(crate) fn try_clone_in(&self, budget: &SpillBudget) -> Result<Self, SpillExhausted> {
        let numerator = copy(budget, &self.numerator)?;
        let denominator = copy(budget, self.denominator())?;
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
    pub(super) fn zero(budget: &'a SpillBudget) -> Result<Self, SpillExhausted> {
        Ok(Self { magnitude: copy(budget, &[])?, negative: false, exponent: 0 })
    }

    pub(super) fn from_u64(budget: &'a SpillBudget, value: u64) -> Result<Self, SpillExhausted> {
        if value == 0 {
            return Self::zero(budget);
        }
        let tz = value.trailing_zeros();
        Ok(Self {
            magnitude: copy(budget, &[value >> tz])?,
            negative: false,
            exponent: i64::from(tz),
        })
    }

    pub(super) fn from_i64(budget: &'a SpillBudget, value: i64) -> Result<Self, SpillExhausted> {
        if value == 0 {
            return Self::zero(budget);
        }
        let mag = value.unsigned_abs();
        let tz = mag.trailing_zeros();
        Ok(Self {
            magnitude: copy(budget, &[mag >> tz])?,
            negative: value < 0,
            exponent: i64::from(tz),
        })
    }

    pub(super) fn from_parts(
        budget: &'a SpillBudget, words: &[u64], negative: bool, exponent: i64,
    ) -> Result<Self, SpillExhausted> {
        if words.is_empty() {
            return Self::zero(budget);
        }
        Ok(Self { magnitude: copy(budget, words)?, negative, exponent })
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

    pub(super) fn sum(budget: &'a SpillBudget, value: impl AsRef<[Wide]>) -> Result<Self, SpillExhausted> {
        let mut sum = Self::zero(budget)?;
        for &word in value.as_ref() {
            sum = sum.add(&Self::wide(budget, word)?, budget)?;
        }
        Ok(sum)
    }

    pub(super) fn copy(&self, budget: &'a SpillBudget) -> Result<Self, SpillExhausted> {
        if self.magnitude.is_empty() {
            return Self::zero(budget);
        }
        Ok(Self { magnitude: copy(budget, &self.magnitude)?, ..*self })
    }

    pub(super) fn negate(mut self) -> Self {
        if !self.magnitude.is_empty() {
            self.negative = !self.negative;
        }
        self
    }

    pub(super) fn mul(&self, rhs: &Self, budget: &'a SpillBudget) -> Result<Self, SpillExhausted> {
        if self.magnitude.is_empty() || rhs.magnitude.is_empty() {
            return Self::zero(budget);
        }
        Ok(Self {
            magnitude: mul(budget, &self.magnitude, &rhs.magnitude)?,
            negative: self.negative ^ rhs.negative,
            exponent: self.exponent + rhs.exponent,
        })
    }

    pub(super) fn mul_mag(&self, rhs: &[u64], budget: &'a SpillBudget,
    ) -> Result<Self, SpillExhausted> {
        if self.magnitude.is_empty() || rhs.is_empty() {
            return Self::zero(budget);
        }
        Ok(Self { magnitude: mul(budget, &self.magnitude, rhs)?, ..*self })
    }

    pub(super) fn div_mag(&self, rhs: &[u64], budget: &'a SpillBudget,
    ) -> Result<Self, SpillExhausted> {
        if self.magnitude.is_empty() {
            return Self::zero(budget);
        }
        Ok(Self { magnitude: exact_div(budget, &self.magnitude, rhs)?, ..*self })
    }

    pub(super) fn add(&self, rhs: &Self, budget: &'a SpillBudget) -> Result<Self, SpillExhausted> {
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

pub(crate) struct LimbRatio<'a> {
    pub(super) numerator: Dyadic<'a>,
    pub(super) denominator: Limbs<'a>,
}

impl<'a> LimbRatio<'a> {
    pub(crate) fn is_zero(&self) -> bool {
        self.numerator.magnitude.is_empty()
    }

    pub(crate) fn denominator(&self) -> &[u64] {
        if self.denominator.is_empty() {
            &[1]
        } else {
            &self.denominator
        }
    }

    pub(crate) fn sign_f64(&self) -> f64 {
        if self.is_zero() {
            0.0
        } else if self.numerator.negative {
            -1.0
        } else {
            1.0
        }
    }

    pub(super) fn scaled_to<'b>(
        &self,
        common: &[u64],
        budget: &'b SpillBudget,
    ) -> Result<Dyadic<'b>, SpillExhausted> {
        if self.is_zero() {
            return Dyadic::zero(budget);
        }
        let factor = exact_div(budget, common, self.denominator())?;
        Ok(Dyadic {
            magnitude: mul(budget, &self.numerator.magnitude, &factor)?,
            negative: self.numerator.negative,
            exponent: self.numerator.exponent,
        })
    }

    #[cfg(test)]
    pub(super) fn try_round(&self, budget: &SpillBudget) -> Result<f64, SpillExhausted> {
        round_limbs(
            &self.numerator.magnitude,
            self.denominator(),
            self.numerator.exponent,
            self.numerator.negative,
            budget,
        )
    }

    pub(crate) fn try_divided_by_sum(
        &self,
        divisor: &WideSum,
        budget: &SpillBudget,
    ) -> Result<f64, SpillExhausted> {
        if !divisor.is_finite() {
            return Ok(self.sign_f64() / divisor.sign_f64());
        }
        let div = Dyadic::sum(budget, divisor)?;
        if div.magnitude.is_empty() {
            return Ok(if self.is_zero() {
                f64::NAN
            } else if self.numerator.negative {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            });
        }
        let den = mul(budget, self.denominator(), &div.magnitude)?;
        round_limbs(
            &self.numerator.magnitude,
            &den,
            self.numerator.exponent - div.exponent,
            self.numerator.negative ^ div.negative,
            budget,
        )
    }

    pub(super) fn ratio(
        mut numerator: Dyadic<'a>, den: Dyadic<'a>,
    ) -> Self {
        if numerator.magnitude.is_empty() {
            numerator.negative = false;
            numerator.exponent = 0;
        } else {
            numerator.negative ^= den.negative;
            numerator.exponent -= den.exponent;
        }
        Self { numerator, denominator: den.magnitude }
    }

    pub(super) fn integer(numerator: Dyadic<'a>, budget: &'a SpillBudget) -> Result<Self, SpillExhausted> {
        Ok(Self { numerator, denominator: copy(budget, &[1])? })
    }

    pub(super) fn add(self, rhs: Self, budget: &'a SpillBudget) -> Result<Self, SpillExhausted> {
        if self.numerator.magnitude.is_empty() {
            return Ok(rhs);
        }
        if rhs.numerator.magnitude.is_empty() {
            return Ok(self);
        }
        if self.denominator[..] == rhs.denominator[..] {
            return Ok(Self { numerator: self.numerator.add(&rhs.numerator, budget)?, denominator: self.denominator });
        }
        let left = self.numerator.mul_mag(&rhs.denominator, budget)?;
        let right = rhs.numerator.mul_mag(&self.denominator, budget)?;
        let numerator = left.add(&right, budget)?;
        if numerator.magnitude.is_empty() {
            return Self::integer(numerator, budget);
        }
        Ok(Self {
            numerator,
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
        let mut sum = Dyadic::from_parts(budget, a, *an, *ae)?;
        let mut weighted = Dyadic::from_parts(budget, b, *bn, *be)?;
        if move_weights {
            sum = sum.negate();
            weighted = weighted.add(&sum, budget)?;
            sum = sum.negate();
        }
        if let (Some(row), remove_factor) = leaving {
            let scaled = row.scaled_to(&den, budget)?.negate();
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

    pub(crate) fn divided_by(&self, weighted: bool, divisor: &[Wide], budget: &SpillBudget) -> Result<f64, SpillExhausted> {
        let (num, negative, exp) = &self.numerator[usize::from(weighted)];
        if divisor.last().is_some_and(|term| !term.is_finite()) {
            let sign = if num.is_empty() { 0.0 } else if *negative { -1.0 } else { 1.0 };
            return Ok(sign / crate::wide::expansion_sign(divisor));
        }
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
        round_limbs(&self.numerator, self.denominator(), self.exponent, self.negative, budget)
    }

    fn scaled_to<'a>(&self, common: &[u64], budget: &'a SpillBudget) -> Result<Dyadic<'a>, SpillExhausted> {
        if self.is_zero() {
            return Dyadic::zero(budget);
        }
        let factor = exact_div(budget, common, self.denominator())?;
        Ok(Dyadic {
            magnitude: mul(budget, &self.numerator, &factor)?,
            negative: self.negative,
            exponent: self.exponent,
        })
    }
}

fn reduce_tree<'a, T>(
    mut items: Buffer<'a, T>,
    budget: &'a SpillBudget,
    mut merge: impl FnMut(T, T) -> Result<T, SpillExhausted>,
) -> Result<T, SpillExhausted> {
    while items.len() > 1 {
        let mut next = Buffer::new(budget, items.len().div_ceil(2))?;
        {
            let mut iter = items.values.drain(..);
        while let Some(left) = iter.next() {
            next.push(match iter.next() {
                Some(right) => merge(left, right)?,
                None => left,
            });
        }
        }
        items = next;
    }
    Ok(items.pop().unwrap())
}

fn collect_sorted_nonzero<'a, 'b>(
    terms: &'b [LimbRatio<'a>], budget: &'a SpillBudget,
) -> Result<Buffer<'a, &'b LimbRatio<'a>>, SpillExhausted> {
    let mut active = Buffer::new(budget, terms.len())?;
    for term in terms {
        if !term.is_zero() {
            active.push(term);
        }
    }
    active.sort_unstable_by(|a, b| a.denominator().cmp(b.denominator()));
    Ok(active)
}

/// Sum live `LimbRatio` terms via denominator grouping + balanced tree merge.
pub(crate) fn sum_limb_ratios<'a>(
    terms: &[LimbRatio<'a>],
    budget: &'a SpillBudget,
) -> Result<LimbRatio<'a>, SpillExhausted> {
    let active = collect_sorted_nonzero(terms, budget)?;
    if active.is_empty() {
        return LimbRatio::integer(Dyadic::zero(budget)?, budget);
    }
    let mut distinct = 1usize;
    for pair in active.windows(2) {
        if pair[0].denominator() != pair[1].denominator() {
            distinct += 1;
        }
    }
    let mut groups: Buffer<'a, LimbRatio<'a>> = Buffer::new(budget, distinct)?;
    let mut i = 0;
    while i < active.len() {
        let den = active[i].denominator();
        let mut sum = Dyadic::zero(budget)?;
        while i < active.len() && active[i].denominator() == den {
            sum = sum.add(&active[i].numerator, budget)?;
            i += 1;
        }
        if !sum.magnitude.is_empty() {
            groups.push(LimbRatio { numerator: sum, denominator: copy(budget, den)? });
        }
    }
    drop(active);
    if groups.is_empty() {
        return LimbRatio::integer(Dyadic::zero(budget)?, budget);
    }
    groups.sort_unstable_by_key(|g| g.numerator.exponent);
    reduce_tree(groups, budget, |a, b| a.add(b, budget))
}

struct MomentNode<'a> {
    sum: Dyadic<'a>,
    sum_sq: Dyadic<'a>,
    den: Limbs<'a>,
    den_sq: Limbs<'a>,
}

fn merge_moments<'a>(
    a: MomentNode<'a>, b: MomentNode<'a>, budget: &'a SpillBudget,
) -> Result<MomentNode<'a>, SpillExhausted> {
    let sum = a.sum.mul_mag(&b.den, budget)?.add(&b.sum.mul_mag(&a.den, budget)?, budget)?;
    let sum_sq = a.sum_sq.mul_mag(&b.den_sq, budget)?.add(&b.sum_sq.mul_mag(&a.den_sq, budget)?, budget)?;
    let den = mul(budget, &a.den, &b.den)?;
    let den_sq = mul(budget, &a.den_sq, &b.den_sq)?;
    Ok(MomentNode { sum, sum_sq, den, den_sq })
}

fn sum_first_and_second_moments<'a>(
    xs: &[LimbRatio<'a>], budget: &'a SpillBudget,
) -> Result<Option<MomentNode<'a>>, SpillExhausted> {
    let active = collect_sorted_nonzero(xs, budget)?;
    if active.is_empty() {
        return Ok(None);
    }
    let mut distinct = 1usize;
    for pair in active.windows(2) {
        if pair[0].denominator() != pair[1].denominator() {
            distinct += 1;
        }
    }
    let mut groups: Buffer<'a, MomentNode<'a>> = Buffer::new(budget, distinct)?;
    let mut i = 0;
    while i < active.len() {
        let den = active[i].denominator();
        let mut sum = Dyadic::zero(budget)?;
        let mut sum_sq = Dyadic::zero(budget)?;
        while i < active.len() && active[i].denominator() == den {
            let term = &active[i].numerator;
            let sq = term.mul(term, budget)?;
            sum = sum.add(term, budget)?;
            sum_sq = sum_sq.add(&sq, budget)?;
            i += 1;
        }
        let den_limbs = copy(budget, den)?;
        let den_sq = mul(budget, &den_limbs, &den_limbs)?;
        groups.push(MomentNode { sum, sum_sq, den: den_limbs, den_sq });
    }
    drop(active);
    groups.sort_unstable_by_key(|g| g.sum_sq.exponent);
    Ok(Some(reduce_tree(groups, budget, |a, b| {
        merge_moments(a, b, budget)
    })?))
}

/// Exact rational `(p·Σ(x_i·y_i) − Σx_i·Σy_i) / (p·Σ(x_i²) − (Σx_i)²)` rounded once to `f64`,
/// or `0.0` when the exact variance is zero.
pub(crate) fn centered_ratio_limbs<'a>(
    xs: &[LimbRatio<'a>], ys: &[LimbRatio<'a>], budget: &'a SpillBudget,
) -> Result<f64, SpillExhausted> {
    let p = xs.len() as u64;
    let Some(mx) = sum_first_and_second_moments(xs, budget)? else {
        return Ok(0.0);
    };
    let p_dyadic = Dyadic::from_u64(budget, p)?;
    let p_sum_xx = mx.sum_sq.mul(&p_dyadic, budget)?;
    let neg_sum_x_sq = mx.sum.mul(&mx.sum, budget)?.negate();
    let var_num = p_sum_xx.add(&neg_sum_x_sq, budget)?;
    if var_num.magnitude.is_empty() {
        return Ok(0.0);
    }
    let sum_y = sum_limb_ratios(ys, budget)?;
    let mut xys: Buffer<'a, LimbRatio<'a>> = Buffer::new(budget, xs.len().min(ys.len()))?;
    for (x, y) in xs.iter().zip(ys) {
        if !x.is_zero() && !y.is_zero() {
            xys.push(limb_product(x, y, budget)?);
        }
    }
    let sum_xy = sum_limb_ratios(&xys, budget)?;
    drop(xys);
    let dx_dy = mul(budget, &mx.den, sum_y.denominator())?;
    let left = sum_xy
        .numerator
        .mul(&p_dyadic, budget)?.mul_mag(&dx_dy, budget)?;
    let right = mx.sum.mul(&sum_y.numerator, budget)?.mul_mag(sum_xy.denominator(), budget)?
        .negate();
    let cross_num = left.add(&right, budget)?;
    let num = cross_num.mul_mag(&mx.den, budget)?;
    if num.magnitude.is_empty() {
        return Ok(0.0);
    }
    let den_factor = mul(budget, sum_xy.denominator(), sum_y.denominator())?;
    let den = mul(budget, &var_num.magnitude, &den_factor)?;
    round_limbs(&num.magnitude, &den, num.exponent - var_num.exponent, num.negative ^ var_num.negative, budget)
}

pub(crate) fn limb_product<'a>(
    a: &LimbRatio<'a>, b: &LimbRatio<'a>, budget: &'a SpillBudget,
) -> Result<LimbRatio<'a>, SpillExhausted> {
    if a.is_zero() || b.is_zero() {
        return LimbRatio::integer(Dyadic::zero(budget)?, budget);
    }
    let numerator = a.numerator.mul(&b.numerator, budget)?;
    let denominator = mul(budget, a.denominator(), b.denominator())?;
    Ok(LimbRatio { numerator, denominator })
}

pub(crate) fn limb_comoment<'a>(
    product_sum: &LimbRatio<'a>, left: &LimbRatio<'a>, right: &LimbRatio<'a>, count: usize,
    budget: &'a SpillBudget,
) -> Result<LimbRatio<'a>, SpillExhausted> {
    let count_dyadic = Dyadic::from_u64(budget, count as u64)?;
    let ps = LimbRatio {
        numerator: product_sum.numerator.mul(&count_dyadic, budget)?,
        denominator: copy(budget, product_sum.denominator())?,
    };
    let mut cross = limb_product(left, right, budget)?;
    cross.numerator = cross.numerator.negate();
    ps.add(cross, budget)
}

pub(crate) fn limb_ratio(
    num: &LimbRatio<'_>, den: &LimbRatio<'_>, budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    if den.is_zero() {
        return Ok(if num.is_zero() {
            f64::NAN
        } else if num.numerator.negative {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        });
    }
    let n = mul(budget, &num.numerator.magnitude, den.denominator())?;
    let d = mul(budget, num.denominator(), &den.numerator.magnitude)?;
    round_limbs(&n, &d, num.numerator.exponent - den.numerator.exponent, num.numerator.negative ^ den.numerator.negative, budget)
}

mod rolling;
pub use rolling::interpolate_linear_gap;
use rolling::round_limbs;
pub(crate) use rolling::{FactorTable, RollingLimbRationals};

#[cfg(test)]
mod tests;
