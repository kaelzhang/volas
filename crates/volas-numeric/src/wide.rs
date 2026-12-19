//! Extended-exponent floating point (`Wide`) and exact wide expansions (`WideSum`).

mod expansion;
mod sum;
pub(crate) use expansion::{
    divide_partials, expansion_power, grow_product, grow_wide, normalized_wide_words,
    try_normalized_wide_words, try_rounded_wide_words, try_wide_csum_words,
};
pub(crate) use expansion::grow_wide_prefix;
use expansion::{product_words, try_normalized_words_exact};
pub(crate) use sum::{compact_mean, compress_words};
#[cfg(test)]
pub(crate) use expansion::{try_quotient_at_midpoint, try_quotient_estimate};
#[cfg(test)]
mod tests;

use std::cmp::Ordering;
use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::ieee::{mean_of_words, shift, shift_wide_exp, two_sum, unbiased_exponent};
use crate::partials::{self, ordinary, Partials, INLINE_ONLY};
use crate::{SpillBudget, SpillExhausted};

/// Maximum absolute binary exponent encoded in a two-word `[significand, power]`
/// state (`2^40`), exact in `f64` with headroom for caller direction offsets.
pub const MAX_WORD_POWER: i64 = 1i64 << 40;

/// A significand and a separate `i64` binary exponent. Finite nonzero
/// significands are normalized to magnitude `[1, 2)`; zero and non-finite values
/// carry `power == 0`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Wide {
    significand: f64,
    power: i64,
}

impl Wide {
    /// Canonical extended-exponent `NaN`.
    pub const NAN: Self = Self {
        significand: f64::NAN,
        power: 0,
    };

    /// Construct `value * 2^power` without intermediate overflow or underflow.
    pub fn new(value: f64, power: i64) -> Self {
        let Some(e) = unbiased_exponent(value) else {
            return Self {
                significand: value,
                power: 0,
            };
        };
        Self {
            significand: shift(value, -e),
            power: power.saturating_add(i64::from(e)),
        }
    }

    /// Lift a plain `f64` into extended-exponent form.
    pub fn of(value: f64) -> Self {
        Self::new(value, 0)
    }

    /// Exact-scale difference `a - b` without overflowing opposite extremes.
    pub fn difference(a: f64, b: f64) -> Self {
        let delta = a - b;
        if delta.is_infinite() && a.is_finite() && b.is_finite() {
            Self::new(a * 0.5 - b * 0.5, 1)
        } else {
            Self::of(delta)
        }
    }

    /// Product `a * b` without intermediate overflow or underflow.
    pub fn product(a: f64, b: f64) -> Self {
        Self::of(a) * Self::of(b)
    }

    /// Project the exact product of two significands directly into binary64.
    pub fn product_value(self, other: Self) -> f64 {
        let power = self.power.saturating_add(other.power);
        if !(self.is_finite() && other.is_finite()) || self.is_zero() || other.is_zero()
            || power >= -1022
        {
            return (self * other).value();
        }

        // The product is an integer of up to 106 bits. In units of the
        // least positive subnormal its exponent is power + 1074 - 104.
        let sign = (self.significand.to_bits() ^ other.significand.to_bits()) & (1 << 63);
        let shift = power.saturating_add(970).saturating_neg();
        if shift > 106 {
            return f64::from_bits(sign);
        }
        let significand = |value: f64| u128::from((value.to_bits() & ((1 << 52) - 1)) | (1 << 52));
        let product = significand(self.significand) * significand(other.significand);
        let units = product >> shift;
        let remainder = product - (units << shift);
        let half = 1_u128 << (shift - 1);
        let up = remainder > half || (remainder == half && units & 1 != 0);
        f64::from_bits(sign | (units as u64 + u64::from(up)))
    }

    /// Base-10 logarithm with the exponent retained when conversion would
    /// overflow or round into the subnormal range.
    pub fn log10(self) -> f64 {
        if (-1022..=1023).contains(&self.power) {
            self.value().log10()
        } else {
            self.significand.log10() + self.power as f64 * std::f64::consts::LOG10_2
        }
    }

    /// Absolute value, preserving `NaN`.
    #[inline(always)]
    pub fn abs(self) -> Self {
        Self {
            significand: self.significand.abs(),
            power: self.power,
        }
    }

    /// IEEE minimum (returns the non-`NaN` operand when one is `NaN`).
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        if self <= other || other.is_nan() {
            self
        } else {
            other
        }
    }

    /// IEEE maximum (returns the non-`NaN` operand when one is `NaN`).
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        if self >= other || other.is_nan() {
            self
        } else {
            other
        }
    }

    /// Square root in extended-exponent arithmetic (`NaN` for negative finite values).
    pub fn sqrt(self) -> Self {
        let significand = if self.power & 1 == 0 {
            self.significand
        } else {
            self.significand * 2.0
        };
        Self::new(significand.sqrt(), self.power.div_euclid(2))
    }

    /// Extended-exponent fused multiply-add `self * b + c`.
    #[cold]
    pub fn mul_add(self, b: Self, c: Self) -> Self {
        if !self.is_finite() || !b.is_finite() || !c.is_finite() {
            return Self::of(self.significand.mul_add(b.significand, c.significand));
        }
        if self.is_zero() || b.is_zero() {
            return Self {
                significand: self.significand * b.significand,
                power: 0,
            } + c;
        }
        if c.is_zero() {
            return self * b;
        }
        let exp = self.power.saturating_add(b.power);
        let diff = c.power.saturating_sub(exp);
        if diff > 108 {
            return c;
        }
        let aligned = shift_wide_exp(c.significand, diff.max(-900));
        Self::new(self.significand.mul_add(b.significand, aligned), exp)
    }

    /// Multiply by `2^k` exactly, preserving zero and non-finite values.
    #[inline(always)]
    pub fn scale_pow2(self, k: i64) -> Self {
        if self.is_zero() || !self.is_finite() {
            self
        } else {
            Self {
                significand: self.significand,
                power: self.power.saturating_add(k),
            }
        }
    }

    /// Apply a homogeneous operation at a common scale. A non-finite
    /// significand already represents an IEEE special value.
    pub fn combine(self, other: Self, read: impl FnOnce(f64, f64) -> f64) -> Self {
        let power = self.common_power(other);
        Self::new(read(self.at(power), other.at(power)), power)
    }

    /// Value expressed in binary units `2^power`.
    #[inline(always)]
    pub fn at(self, power: i64) -> f64 {
        shift_wide_exp(self.significand, self.power.saturating_sub(power))
    }

    /// Normalized significand (magnitude in `[1, 2)` for finite nonzero values;
    /// zero or non-finite values keep exponent `0`) and its binary exponent.
    #[inline(always)]
    pub fn parts(self) -> (f64, i64) {
        (self.significand, self.power)
    }

    /// True binary exponent of a finite nonzero value, or `None` for zero / non-finite.
    #[inline(always)]
    pub fn exponent(self) -> Option<i64> {
        (!self.is_zero() && self.is_finite()).then_some(self.power)
    }

    /// Round back to `f64`, preserving signed zero and overflowing/underflowing per IEEE 754.
    pub fn value(self) -> f64 {
        self.at(0)
    }

    #[inline(always)]
    pub fn is_zero(self) -> bool {
        self.significand == 0.0
    }

    #[inline(always)]
    pub fn is_finite(self) -> bool {
        self.significand.is_finite()
    }

    #[inline(always)]
    pub fn is_nan(self) -> bool {
        self.significand.is_nan()
    }

    #[inline(always)]
    pub fn is_negative(self) -> bool {
        self.significand < 0.0
    }

    fn common_power(self, other: Self) -> i64 {
        if self.is_zero() {
            other.power
        } else if other.is_zero() {
            self.power
        } else {
            self.power.max(other.power)
        }
    }

    /// Encode all bits of the normalized significand and the signed exponent.
    pub fn state_words(self) -> [f64; 3] {
        let [lo, hi] = crate::state_words::encode_u64(self.power as u64);
        [self.significand, lo, hi]
    }

    /// Decode a normalized significand and a signed exponent from two limbs.
    pub fn from_state_words([significand, lo, hi]: [f64; 3]) -> Option<Self> {
        let power = crate::state_words::decode_u64([lo, hi])? as i64;
        let canonical = if significand == 0.0 || !significand.is_finite() {
            power == 0
        } else {
            (1.0..2.0).contains(&significand.abs())
        };
        canonical.then_some(Self { significand, power })
    }

    /// Whether `[value, power]` is a canonical word pair [`Wide::try_words`] can produce
    /// for a finite value (`power == 0` plain finite, or `|power| ∈ [1024..=2^40]` /
    /// `[-2^40..=-1075]` integer with `|value| ∈ [1, 2)`).
    pub fn admits_words([value, power]: [f64; 2]) -> bool {
        const MAX: f64 = MAX_WORD_POWER as f64;
        (power.to_bits() == 0 && value.is_finite())
            || (((1024.0..=MAX).contains(&power) || (-MAX..=-1075.0).contains(&power))
                && power.fract() == 0.0
                && (1.0..2.0).contains(&value.abs()))
    }

    /// Decode a continuation word pair, returning `None` if its exponent or
    /// significand lies outside the admitted wire representation.
    pub fn from_words([value, power]: [f64; 2]) -> Option<Self> {
        if power.to_bits() == 0 {
            Some(Self::of(value))
        } else if Self::admits_words([value, power]) {
            Some(Self {
                significand: value,
                power: power as i64,
            })
        } else {
            None
        }
    }

    /// Encode a representable value plainly as `[value, 0.0]`, or retain a
    /// normalized significand and integer exponent `|power| <= MAX_WORD_POWER`.
    /// Returns `None` if `|power| > MAX_WORD_POWER` instead of panicking.
    pub fn try_words(self) -> Option<[f64; 2]> {
        if self.is_zero() || !self.is_finite() || (-1074..=1023).contains(&self.power) {
            Some([self.value(), 0.0])
        } else if self.power.unsigned_abs() <= MAX_WORD_POWER as u64 {
            Some([self.significand, self.power as f64])
        } else {
            None
        }
    }
}

impl From<f64> for Wide {
    #[inline(always)]
    fn from(value: f64) -> Self {
        Self::of(value)
    }
}

impl PartialEq for Wide {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.power == other.power && self.significand == other.significand
    }
}

impl PartialOrd for Wide {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        let same_sign = self.significand * other.significand > 0.0;
        if same_sign && self.is_finite() && other.is_finite() && self.power != other.power {
            Some(if self.significand > 0.0 {
                self.power.cmp(&other.power)
            } else {
                other.power.cmp(&self.power)
            })
        } else {
            self.significand.partial_cmp(&other.significand)
        }
    }
}

impl Neg for Wide {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            significand: -self.significand,
            power: self.power,
        }
    }
}

impl Add for Wide {
    type Output = Self;
    #[inline]
    fn add(self, other: Self) -> Self {
        self.combine(other, |a, b| a + b)
    }
}

impl Sub for Wide {
    type Output = Self;
    #[inline]
    fn sub(self, other: Self) -> Self {
        self.combine(other, |a, b| a - b)
    }
}

impl Mul for Wide {
    type Output = Self;
    #[inline]
    fn mul(self, other: Self) -> Self {
        Self::new(
            self.significand * other.significand,
            self.power.saturating_add(other.power),
        )
    }
}

impl Div for Wide {
    type Output = Self;
    #[inline]
    fn div(self, other: Self) -> Self {
        Self::new(
            self.significand / other.significand,
            self.power.saturating_sub(other.power),
        )
    }
}

impl Mul<f64> for Wide {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        self * Self::of(rhs)
    }
}

impl Div<f64> for Wide {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f64) -> Self {
        self / Self::of(rhs)
    }
}

/// Exact wide expansion whose heap storage is charged to the caller’s allowance.
#[derive(Debug)]
pub struct WideExpansion<'a>(Partials<'a, Wide>);

/// Proof-bounded inline wide expansion holding at most `N` non-overlapping words
/// (`N <= WideExpansion::INLINE_WORDS`).
///
/// Every infallible constructor and combinator enforces the worst-case word bound
/// at compile time so `FixedWide` can never spill to the heap or panic on OOM.
/// For unbounded or runtime-length accumulations, use [`WideExpansion::with_budget`]
/// and its fallible `try_*` methods.
#[derive(Debug)]
pub struct FixedWide<const N: usize>(WideExpansion<'static>);

pub(crate) fn expansion_sign(words: &[Wide]) -> f64 {
    words.last().map_or(0.0, |word| {
        if word.is_finite() {
            1.0_f64.copysign(word.significand)
        } else {
            word.significand
        }
    })
}

impl AsRef<[Wide]> for WideExpansion<'_> {
    fn as_ref(&self) -> &[Wide] {
        self.words_slice()
    }
}

impl<const N: usize> AsRef<[Wide]> for FixedWide<N> {
    #[inline]
    fn as_ref(&self) -> &[Wide] {
        self.0.words_slice()
    }
}

impl<const N: usize> Default for FixedWide<N> {
    #[inline]
    fn default() -> Self {
        const { assert!(N <= WideExpansion::INLINE_WORDS, "FixedWide bound exceeds INLINE_WORDS"); }
        Self(WideExpansion::with_budget(&INLINE_ONLY))
    }
}

impl<const N: usize> Clone for FixedWide<N> {
    #[inline]
    fn clone(&self) -> Self {
        const { assert!(N <= WideExpansion::INLINE_WORDS, "FixedWide bound exceeds INLINE_WORDS"); }
        Self(ordinary(self.0.try_clone()))
    }
}

impl<'a> WideExpansion<'a> {
    pub fn with_budget(budget: &'a SpillBudget) -> Self {
        Self(Partials::new(budget))
    }

    /// Construct a one-word expansion under `budget` (infallible: one word always fits inline).
    pub fn from_wide_in(value: Wide, budget: &'a SpillBudget) -> Self {
        let mut sum = Self::with_budget(budget);
        ordinary(sum.try_add(value));
        sum
    }

    /// Construct a one-word expansion from `f64` under `budget` (infallible: one word always fits inline).
    pub fn of_in(value: f64, budget: &'a SpillBudget) -> Self {
        Self::from_wide_in(Wide::of(value), budget)
    }

    pub(crate) fn budget(&self) -> &'a SpillBudget {
        self.0.budget()
    }

    pub fn try_clone(&self) -> Result<Self, SpillExhausted> {
        Ok(Self(self.0.try_clone()?))
    }

    /// Inline word capacity of an expansion; sliding polynomial reads stay on
    /// the O(1) path while every sum stays at or below this bound.
    pub const INLINE_WORDS: usize = partials::INLINE;

    /// Exact heap spill bytes allocated when an expansion stores `words`
    /// nonoverlapping words.
    pub const fn spill_bytes(words: usize) -> usize {
        if words <= Self::INLINE_WORDS {
            return 0;
        }
        let min_spill = Self::INLINE_WORDS * 2;
        let cap = match words.checked_next_power_of_two() {
            Some(power) if power > min_spill => power,
            Some(_) => min_spill,
            None => return usize::MAX,
        };
        cap.saturating_mul(std::mem::size_of::<Wide>())
    }

    /// Number of nonoverlapping words currently stored in this expansion.
    #[inline(always)]
    pub fn word_count(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn words_slice(&self) -> &[Wide] {
        &self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn is_negative(&self) -> bool {
        self.0.last().is_some_and(|word| word.is_negative())
    }

    pub fn cmp_zero(&self) -> Ordering {
        match self.0.last() {
            None => Ordering::Equal,
            Some(word) if word.is_negative() => Ordering::Less,
            Some(_) => Ordering::Greater,
        }
    }

    pub(crate) fn is_positive(&self) -> bool {
        self.0.last().is_some_and(|word| !word.is_negative())
    }

    pub(crate) fn is_finite(&self) -> bool {
        self.0.last().is_none_or(|word| word.is_finite())
    }

    pub(crate) fn sign_f64(&self) -> f64 {
        expansion_sign(&self.0)
    }

    #[inline]
    pub fn try_add(&mut self, value: Wide) -> Result<(), SpillExhausted> {
        grow_wide(&mut self.0, value)
    }

    #[inline]
    pub fn try_add_f64(&mut self, value: f64) -> Result<(), SpillExhausted> {
        self.try_add(Wide::of(value))
    }

    #[cold]
    pub fn try_add_float_product(&mut self, a: Wide, b: Wide) -> Result<(), SpillExhausted> {
        grow_product(&mut self.0, a, b)
    }

    /// Accumulate `factor * other` without rounding the other sum.
    #[cold]
    pub fn try_add_scaled(
        &mut self,
        other: impl AsRef<[Wide]>,
        factor: f64,
    ) -> Result<(), SpillExhausted> {
        let factor = Wide::of(factor);
        for &word in other.as_ref() {
            self.try_add_float_product(word, factor)?;
        }
        Ok(())
    }

    #[cold]
    pub(crate) fn try_scaled(&self, factor: f64) -> Result<Self, SpillExhausted> {
        let mut result = Self::with_budget(self.budget());
        result.try_add_scaled(self, factor)?;
        Ok(result)
    }

    #[cold]
    pub(crate) fn try_add_product(
        &mut self,
        a: &WideExpansion<'_>,
        b: &WideExpansion<'_>,
        sign: f64,
    ) -> Result<(), SpillExhausted> {
        for &left in &*a.0 {
            let left = Wide::new(left.significand * sign, left.power);
            for &right in &*b.0 {
                self.try_add_float_product(left, right)?;
            }
        }
        Ok(())
    }

    #[cold]
    pub fn try_mean(&self, count: usize) -> Result<Wide, SpillExhausted> {
        self.try_mean_by(count as f64)
    }

    #[cold]
    pub(crate) fn try_mean_by(&self, denom: f64) -> Result<Wide, SpillExhausted> {
        if self.0.is_empty() {
            return Ok(Wide::of(0.0));
        }
        let power = expansion_power(&self.0);
        let (hi, lo, _) = try_normalized_wide_words(&self.0, power, self.budget())?;
        let Some(e) = unbiased_exponent(hi) else {
            return Ok(Wide::of(hi / denom));
        };
        let m = mean_of_words((shift(hi, -e), shift(lo, -e)), denom);
        Ok(Wide::new(m, power.saturating_add(i64::from(e))))
    }

    /// The unnormalized central cross moment, `Σab − Σa·Σb/count`.
    #[cold]
    pub(crate) fn try_comoment(
        &self,
        a: &Self,
        b: &Self,
        count: usize,
    ) -> Result<Wide, SpillExhausted> {
        self.certify_bounded_comoment(
            a, b, count as f64,
            |moment| moment.try_mean(count),
        )
    }

    #[cold]
    pub(crate) fn try_comoment_numerator(
        &self,
        a: &Self,
        b: &Self,
        count: f64,
    ) -> Result<Self, SpillExhausted> {
        let mut numerator = self.try_scaled(count)?;
        numerator.try_add_product(a, b, -1.0)?;
        Ok(numerator)
    }

    /// Exact centered cube `n²·Σx³ − 3n·Σx·Σx² + 2·(Σx)³`.
    #[cold]
    pub(crate) fn try_centered_cube(
        &self,
        p1: &Self,
        second: &Self,
        sum_squared: &Self,
        n: f64,
    ) -> Result<Self, SpillExhausted> {
        let mut inner = second.try_scaled(3.0)?;
        inner.try_add_scaled(sum_squared, -2.0)?;
        let mut third = self.try_scaled(n)?.try_scaled(n)?;
        third.try_add_product(p1, &inner, -1.0)?;
        Ok(third)
    }

    #[cold]
    pub fn try_divided_by(self, divisor: Wide) -> Result<f64, SpillExhausted> {
        if !divisor.significand.is_finite() || divisor.significand <= 0.0 {
            return Ok(f64::NAN);
        }
        divide_partials(&self.0, &[divisor], self.budget())
    }

    /// Greatest input value that can be included in the prefix at or below the exact mean.
    #[cold]
    pub fn try_mean_floor(&self, count: usize) -> Result<f64, SpillExhausted> {
        let pivot = self.try_divided_by_wide(Wide::of(count as f64))?;
        let mut residual = self.try_clone()?;
        residual.try_add_float_product(Wide::of(pivot), Wide::of(-(count as f64)))?;
        Ok(if residual.is_negative() {
            pivot.next_down()
        } else {
            pivot
        })
    }

    /// Mean absolute deviation from a prefix at or below the exact mean.
    /// Its numerator is `2·(prefix_count·Σx − count·Σprefix) / count`.
    #[cold]
    pub fn try_mean_abs_deviation(
        &self,
        count: usize,
        prefix: &Self,
        prefix_count: usize,
    ) -> Result<f64, SpillExhausted> {
        let mut numerator = self.try_scaled(2.0 * prefix_count as f64)?;
        numerator.try_add_scaled(prefix, -2.0 * count as f64)?;
        let count = Wide::of(count as f64);
        let mut square = Self::with_budget(self.budget());
        square.try_add_float_product(count, count)?;
        Ok(numerator
            .try_divided_by_exact_ref(&square)?
            .unwrap_or(f64::NAN))
    }

    pub fn negate_in_place(&mut self) {
        for word in &mut *self.0 {
            *word = -*word;
        }
    }

    pub(crate) fn try_copy_in<'b>(&self, budget: &'b SpillBudget) -> Result<WideExpansion<'b>, SpillExhausted> {
        Ok(WideExpansion(self.0.try_clone_in(budget)?))
    }

    pub(crate) fn charged_bytes(&self) -> u128 {
        self.0.spill_bytes()
    }
}

impl<const N: usize> FixedWide<N> {
    pub const MAX_WORDS: usize = N;

    #[inline]
    pub fn from_wide(value: Wide) -> Self {
        const { assert!(1 <= N && N <= WideExpansion::INLINE_WORDS, "FixedWide<N> requires 1 <= N <= INLINE_WORDS"); }
        let mut sum = WideExpansion::with_budget(&INLINE_ONLY);
        ordinary(sum.try_add(value));
        Self(sum)
    }

    #[inline]
    pub fn of(value: f64) -> Self {
        Self::from_wide(Wide::of(value))
    }

    #[inline]
    pub fn from_terms<const K: usize>(terms: [Wide; K]) -> Self {
        const { assert!(K <= N && N <= WideExpansion::INLINE_WORDS, "FixedWide term count exceeds bound"); }
        let mut sum = WideExpansion::with_budget(&INLINE_ONLY);
        for term in terms {
            ordinary(sum.try_add(term));
        }
        Self(sum)
    }

    #[inline]
    pub fn from_f64_terms<const K: usize>(terms: [f64; K]) -> Self {
        const { assert!(K <= N && N <= WideExpansion::INLINE_WORDS, "FixedWide term count exceeds bound"); }
        let mut sum = WideExpansion::with_budget(&INLINE_ONLY);
        for term in terms {
            ordinary(sum.try_add_f64(term));
        }
        Self(sum)
    }

    #[cold]
    pub fn from_products<const K: usize>(products: [(Wide, Wide); K]) -> Self {
        const { assert!(2 * K <= N && N <= WideExpansion::INLINE_WORDS, "FixedWide product words exceed bound"); }
        let mut sum = WideExpansion::with_budget(&INLINE_ONLY);
        for (a, b) in products {
            ordinary(sum.try_add_float_product(a, b));
        }
        Self(sum)
    }

    #[cold]
    pub fn from_f64_products<const K: usize>(products: [(f64, f64); K]) -> Self {
        const { assert!(2 * K <= N && N <= WideExpansion::INLINE_WORDS, "FixedWide product words exceed bound"); }
        let mut sum = WideExpansion::with_budget(&INLINE_ONLY);
        for (a, b) in products {
            ordinary(sum.try_add_float_product(Wide::of(a), Wide::of(b)));
        }
        Self(sum)
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn add<const K: usize, const M: usize>(mut self, terms: [Wide; K]) -> FixedWide<M> {
        const { assert!(N + K <= M && M <= WideExpansion::INLINE_WORDS, "FixedWide::add exceeds bound"); }
        for term in terms {
            ordinary(self.0.try_add(term));
        }
        FixedWide(self.0)
    }

    #[inline]
    pub fn add_f64<const K: usize, const M: usize>(mut self, terms: [f64; K]) -> FixedWide<M> {
        const { assert!(N + K <= M && M <= WideExpansion::INLINE_WORDS, "FixedWide::add_f64 exceeds bound"); }
        for term in terms {
            ordinary(self.0.try_add_f64(term));
        }
        FixedWide(self.0)
    }

    #[cold]
    pub fn add_product<const K: usize, const M: usize>(mut self, products: [(Wide, Wide); K]) -> FixedWide<M> {
        const { assert!(N + 2 * K <= M && M <= WideExpansion::INLINE_WORDS, "FixedWide::add_product exceeds bound"); }
        for (a, b) in products {
            ordinary(self.0.try_add_float_product(a, b));
        }
        FixedWide(self.0)
    }

    #[cold]
    pub fn add_f64_product<const K: usize, const M: usize>(mut self, products: [(f64, f64); K]) -> FixedWide<M> {
        const { assert!(N + 2 * K <= M && M <= WideExpansion::INLINE_WORDS, "FixedWide::add_f64_product exceeds bound"); }
        for (a, b) in products {
            ordinary(self.0.try_add_float_product(Wide::of(a), Wide::of(b)));
        }
        FixedWide(self.0)
    }

    #[cold]
    pub fn scaled<const M: usize>(&self, factor: f64) -> FixedWide<M> {
        const { assert!(2 * N <= M && M <= WideExpansion::INLINE_WORDS, "FixedWide::scaled exceeds bound"); }
        FixedWide(ordinary(self.0.try_scaled(factor)))
    }

    #[inline]
    pub fn as_expansion(&self) -> &WideExpansion<'static> {
        &self.0
    }

    #[inline]
    pub fn into_expansion(self) -> WideExpansion<'static> {
        self.0
    }

    #[inline(always)]
    pub fn word_count(&self) -> usize {
        self.0.word_count()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[inline]
    pub fn is_negative(&self) -> bool {
        self.0.is_negative()
    }

    #[inline]
    pub fn cmp_zero(&self) -> Ordering {
        self.0.cmp_zero()
    }

    #[inline]
    pub fn negate_in_place(&mut self) {
        self.0.negate_in_place();
    }

    pub fn rounded_wide(&self) -> Wide {
        const { assert!(N < WideExpansion::INLINE_WORDS, "FixedWide::rounded_wide exceeds bound"); }
        ordinary(self.0.try_rounded_wide())
    }

    pub fn rounded_value(&self) -> f64 {
        self.csum_words().0
    }

    pub fn csum_words(&self) -> (f64, f64, bool) {
        const { assert!(N < WideExpansion::INLINE_WORDS, "FixedWide::csum_words exceeds bound"); }
        ordinary(self.0.try_csum_words())
    }

    #[cold]
    pub fn mean(&self, count: usize) -> Wide {
        const { assert!(N < WideExpansion::INLINE_WORDS, "FixedWide::mean exceeds bound"); }
        ordinary(self.0.try_mean(count))
    }

    /// Round the quotient after all signed terms have cancelled.
    #[cold]
    pub fn divided_by(self, divisor: Wide) -> f64 {
        const { assert!(N + 4 <= WideExpansion::INLINE_WORDS, "FixedWide::divided_by exceeds bound"); }
        ordinary(self.0.try_divided_by(divisor))
    }

    #[cold]
    pub fn divided_by_wide(&self, divisor: Wide) -> f64 {
        const { assert!(N <= WideExpansion::INLINE_WORDS, "FixedWide::divided_by_wide exceeds bound"); }
        ordinary(self.0.try_divided_by_wide(divisor))
    }
}

impl WideExpansion<'_> {
    /// Read a mean with the rounding order used by a fresh wide expansion.
    #[cold]
    #[inline(never)]
    pub(crate) fn ordered_mean(
        &self,
        count: usize,
        budget: &SpillBudget,
    ) -> Result<Wide, SpillExhausted> {
        let power = expansion_power(&self.0);
        let (hi, lo, _) = try_normalized_words_exact(
            self.0.iter().map(|word| word.at(power)),
            budget,
        )?;
        Ok(Wide::new(mean_of_words(two_sum(hi, lo), count as f64), power))
    }
}

/// Exact extended-exponent mean of `terms` divided by `count`, retaining the
/// full expansion under `budget` so opposite overflowing terms cancel without
/// truncating small terms.
#[cold]
#[inline(never)]
pub fn try_wide_mean_in(
    terms: impl IntoIterator<Item = Wide>, count: usize, budget: &SpillBudget,
) -> Result<Wide, SpillExhausted> {
    let mut partials = Partials::<Wide>::new(budget);
    let mut special = 0.0;
    for term in terms {
        if !term.significand.is_finite() {
            special += term.significand;
        } else {
            grow_wide(&mut partials, term)?;
        }
    }
    if !special.is_finite() {
        return Ok(Wide::of(special));
    }
    WideExpansion(partials).ordered_mean(count, budget)
}

impl crate::ieee::BinaryScale {
    /// Restore a degree-`degree` statistic computed in these units (`value * 2^(exp * degree)`).
    pub fn restore(self, value: f64, degree: i32) -> f64 {
        Wide::new(value, i64::from(self.exp()) * i64::from(degree)).value()
    }
}
