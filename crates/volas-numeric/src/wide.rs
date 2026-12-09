//! Extended-exponent floating point (`Wide`) and exact wide expansions (`WideSum`).

mod sum;
#[cfg(test)]
mod tests;

use std::cmp::Ordering;
use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::exact::{Compensated, Exact, ExactExpansion};
use crate::ieee::{mean_of_words, shift, shift_wide_exp, two_sum, unbiased_exponent};
use crate::partials::{self, Partials, ordinary};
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
    pub const NAN: Self = Self { significand: f64::NAN, power: 0 };

    /// Construct `value * 2^power` without intermediate overflow or underflow.
    pub fn new(value: f64, power: i64) -> Self {
        let Some(e) = unbiased_exponent(value) else {
            return Self { significand: value, power: 0 };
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
        Self { significand: self.significand.abs(), power: self.power }
    }

    /// IEEE minimum (returns the non-`NaN` operand when one is `NaN`).
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        if self <= other || other.is_nan() { self } else { other }
    }

    /// IEEE maximum (returns the non-`NaN` operand when one is `NaN`).
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        if self >= other || other.is_nan() { self } else { other }
    }

    /// Square root in extended-exponent arithmetic (`NaN` for negative finite values).
    pub fn sqrt(self) -> Self {
        let significand = if self.power & 1 == 0 { self.significand } else { self.significand * 2.0 };
        Self::new(significand.sqrt(), self.power.div_euclid(2))
    }

    /// Extended-exponent fused multiply-add `self * b + c`.
    #[cold]
    pub fn mul_add(self, b: Self, c: Self) -> Self {
        if !self.is_finite() || !b.is_finite() || !c.is_finite() {
            return Self::of(self.significand.mul_add(b.significand, c.significand));
        }
        if self.is_zero() || b.is_zero() {
            return Self { significand: self.significand * b.significand, power: 0 } + c;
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
            Self { significand: self.significand, power: self.power.saturating_add(k) }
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
        (power == 0.0 && value.is_finite())
            || (((1024.0..=MAX).contains(&power) || (-MAX..=-1075.0).contains(&power))
                && power.fract() == 0.0
                && (1.0..2.0).contains(&value.abs()))
    }

    /// Decode a continuation word pair, returning `None` if its exponent or
    /// significand lies outside the admitted wire representation.
    pub fn from_words([value, power]: [f64; 2]) -> Option<Self> {
        if power == 0.0 {
            Some(Self::of(value))
        } else if Self::admits_words([value, power]) {
            Some(Self { significand: value, power: power as i64 })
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
        Self { significand: -self.significand, power: self.power }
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
        Self::new(self.significand * other.significand, self.power.saturating_add(other.power))
    }
}

impl Div for Wide {
    type Output = Self;
    #[inline]
    fn div(self, other: Self) -> Self {
        Self::new(self.significand / other.significand, self.power.saturating_sub(other.power))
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

impl Compensated for Wide {
    fn two_sum(a: Self, b: Self) -> (Self, Self) {
        if a.is_zero() {
            return (Self { significand: a.significand + b.significand, power: b.power }, Self::default());
        }
        if b.is_zero() {
            return (a, Self::default());
        }
        let (big, small) = if a.power >= b.power { (a, b) } else { (b, a) };
        let diff = big.power.saturating_sub(small.power);
        if diff > 54 {
            return (big, small);
        }
        let aligned = shift(small.significand, -(diff as i32));
        let (sum, error) = two_sum(big.significand, aligned);
        (Self::new(sum, big.power), Self::new(error, big.power))
    }

    fn two_diff(a: Self, b: Self) -> (Self, Self) {
        Self::two_sum(a, -b)
    }

    #[cold]
    fn two_prod(a: Self, b: Self) -> (Self, Self) {
        let p = a.significand * b.significand;
        let e = a.significand.mul_add(b.significand, -p);
        let exp = a.power.saturating_add(b.power);
        (Self::new(p, exp), Self::new(e, exp))
    }

    #[cold]
    fn mul_add(a: Self, b: Self, c: Self) -> Self {
        a.mul_add(b, c)
    }
}

/// Exact sum of signed products with separate binary exponents. Adding the
/// negative of an observation removes its terms even after a larger term has
/// passed through the sum. Common expansions stay in inline storage.
pub type WideSum = WideExpansion<'static>;

/// Exact wide expansion whose heap storage can borrow a request allowance.
#[derive(Debug, Default)]
pub struct WideExpansion<'a>(Partials<'a, Wide>);

impl Clone for WideSum {
    fn clone(&self) -> Self {
        ordinary(self.try_clone())
    }
}

impl<'a> WideExpansion<'a> {
    pub fn with_budget(budget: Option<&'a SpillBudget>) -> Self {
        Self(Partials::new(budget))
    }

    pub(crate) fn budget(&self) -> Option<&'a SpillBudget> {
        self.0.budget()
    }

    pub fn try_clone(&self) -> Result<Self, SpillExhausted> {
        Ok(Self(self.0.try_clone()?))
    }

    /// Inline word capacity of an expansion; sliding polynomial reads stay on
    /// the O(1) path while every sum stays at or below this bound.
    pub const INLINE_WORDS: usize = partials::INLINE;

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

    pub(crate) fn sign_f64(&self) -> f64 {
        self.0.last().map_or(0.0, |word| 1.0_f64.copysign(word.significand))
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
    pub fn try_add_scaled(&mut self, other: &WideExpansion<'_>, factor: f64) -> Result<(), SpillExhausted> {
        let factor = Wide::of(factor);
        for &word in &*other.0 {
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
        &mut self, a: &WideExpansion<'_>, b: &WideExpansion<'_>, sign: f64,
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
    pub(crate) fn try_mean(&self, count: usize) -> Result<Wide, SpillExhausted> {
        self.try_mean_by(count as f64)
    }

    #[cold]
    pub(crate) fn try_mean_by(&self, denom: f64) -> Result<Wide, SpillExhausted> {
        if self.0.is_empty() {
            return Ok(Wide::of(0.0));
        }
        let power = expansion_power(&self.0);
        let (hi, lo, _) = try_normalized_wide_words(&self.0, power, self.budget())?;
        let Some(e) = unbiased_exponent(hi) else { return Ok(Wide::of(hi / denom)); };
        let m = mean_of_words((shift(hi, -e), shift(lo, -e)), denom);
        Ok(Wide::new(m, power.saturating_add(i64::from(e))))
    }

    /// The unnormalized central cross moment, `Σab − Σa·Σb/count`.
    #[cold]
    pub(crate) fn try_comoment(&self, a: &Self, b: &Self, count: usize) -> Result<Wide, SpillExhausted> {
        self.try_comoment_numerator(a, b, count as f64)?.try_mean(count)
    }

    #[cold]
    pub(crate) fn try_comoment_numerator(&self, a: &Self, b: &Self, count: f64) -> Result<Self, SpillExhausted> {
        let mut numerator = self.try_scaled(count)?;
        numerator.try_add_product(a, b, -1.0)?;
        Ok(numerator)
    }

    /// Exact centered cube `n²·Σx³ − 3n·Σx·Σx² + 2·(Σx)³`.
    #[cold]
    pub(crate) fn try_centered_cube(
        &self, p1: &Self, second: &Self, sum_squared: &Self, n: f64,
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
        Ok(if residual.is_negative() { pivot.next_down() } else { pivot })
    }

    /// Mean absolute deviation from a prefix at or below the exact mean.
    /// Its numerator is `2·(prefix_count·Σx − count·Σprefix) / count`.
    #[cold]
    pub fn try_mean_abs_deviation(
        &self, count: usize, prefix: &Self, prefix_count: usize,
    ) -> Result<f64, SpillExhausted> {
        let mut numerator = self.try_scaled(2.0 * prefix_count as f64)?;
        numerator.try_add_scaled(prefix, -2.0 * count as f64)?;
        let count = Wide::of(count as f64);
        let mut square = Self::with_budget(self.budget());
        square.try_add_float_product(count, count)?;
        Ok(numerator.try_divided_by_exact_ref(&square)?.unwrap_or(f64::NAN))
    }
}

impl WideSum {
    pub(crate) fn try_reserve(&mut self, terms: usize) -> Result<(), std::collections::TryReserveError> {
        self.0.try_reserve(terms)
    }

    pub(crate) fn restore_words(&mut self, words: &[Wide]) {
        self.0.clear();
        for &word in words {
            self.0.push(word);
        }
    }

    pub fn from_wide(value: Wide) -> Self {
        let mut sum = Self::default();
        sum.add(value);
        sum
    }

    pub fn of(value: f64) -> Self {
        Self::from_wide(Wide::of(value))
    }

    pub fn negated(&self) -> Self {
        let mut out = Self::default();
        for &word in &*self.0 {
            out.0.push(-word);
        }
        out
    }

    /// Accumulate `|other|` without rounding its expansion.
    pub fn add_abs(&mut self, other: &Self) {
        let neg = other.is_negative();
        for &word in &*other.0 {
            self.add(if neg { -word } else { word });
        }
    }

    #[inline]
    pub fn add(&mut self, value: Wide) {
        ordinary(self.try_add(value))
    }

    #[inline]
    pub fn add_f64(&mut self, value: f64) {
        ordinary(self.try_add_f64(value))
    }

    #[cold]
    pub fn add_float_product(&mut self, a: Wide, b: Wide) {
        ordinary(self.try_add_float_product(a, b))
    }

    #[cold]
    pub fn add_scaled(&mut self, other: &Self, factor: f64) {
        ordinary(self.try_add_scaled(other, factor))
    }

    #[cold]
    pub fn scaled(&self, factor: f64) -> Self {
        ordinary(self.try_scaled(factor))
    }

    #[cold]
    pub fn add_product(&mut self, a: &Self, b: &Self, sign: f64) {
        ordinary(self.try_add_product(a, b, sign))
    }

    #[cold]
    pub fn mean(&self, count: usize) -> Wide {
        ordinary(self.try_mean(count))
    }

    /// Exact 53-bit mean with an extended exponent.
    #[cold]
    pub fn mean_by(&self, denom: f64) -> Wide {
        ordinary(self.try_mean_by(denom))
    }

    #[cold]
    pub fn comoment(&self, a: &Self, b: &Self, count: usize) -> Wide {
        ordinary(self.try_comoment(a, b, count))
    }

    #[cold]
    pub fn comoment_numerator(&self, a: &Self, b: &Self, count: f64) -> Self {
        ordinary(self.try_comoment_numerator(a, b, count))
    }

    #[cold]
    pub fn centered_cube(&self, p1: &Self, second: &Self, sum_squared: &Self, n: f64) -> Self {
        ordinary(self.try_centered_cube(p1, second, sum_squared, n))
    }

    /// Round the quotient after all signed terms have cancelled.
    #[cold]
    pub fn divided_by(self, divisor: Wide) -> f64 {
        ordinary(self.try_divided_by(divisor))
    }

    pub(crate) fn into_exact(self) -> Exact {
        ordinary(ExactExpansion::try_from_wide_partials(self.0))
    }

    #[cold]
    pub fn mean_floor(&self, count: usize) -> f64 {
        ordinary(self.try_mean_floor(count))
    }

    #[cold]
    pub fn mean_abs_deviation(&self, count: usize, prefix: &Self, prefix_count: usize) -> f64 {
        ordinary(self.try_mean_abs_deviation(count, prefix, prefix_count))
    }

    /// Read a mean with the rounding order used by a fresh wide expansion.
    #[cold]
    #[inline(never)]
    pub(crate) fn ordered_mean(&self, count: usize) -> Wide {
        let power = expansion_power(&self.0);
        let (hi, lo) = normalized_words(self.0.iter().map(|word| word.at(power)));
        Wide::new(mean_of_words(two_sum(hi, lo), count as f64), power)
    }
}

/// Exact extended-exponent mean of `terms` divided by `count`, retaining the
/// full expansion so opposite overflowing terms cancel without truncating small terms.
#[cold]
#[inline(never)]
pub fn wide_mean(terms: impl IntoIterator<Item = Wide>, count: usize) -> Wide {
    let mut partials = Partials::<Wide>::default();
    let mut special = 0.0;
    for term in terms {
        if !term.significand.is_finite() {
            special += term.significand;
        } else {
            ordinary(grow_wide(&mut partials, term));
        }
    }
    if !special.is_finite() {
        return Wide::of(special);
    }
    WideExpansion(partials).ordered_mean(count)
}

#[cold]
fn product_words(a: Wide, b: Wide) -> [Wide; 2] {
    let power = a.power.saturating_add(b.power);
    let hi = a.significand * b.significand;
    if !hi.is_finite() {
        return [Wide::of(hi), Wide::default()];
    }
    let lo = a.significand.mul_add(b.significand, -hi);
    [Wide::new(hi, power), Wide::new(lo, power)]
}

#[cold]
pub(crate) fn grow_product(
    terms: &mut Partials<'_, Wide>, a: Wide, b: Wide,
) -> Result<(), SpillExhausted> {
    let [hi, lo] = product_words(a, b);
    if terms.last().is_some_and(|word| !word.is_finite()) {
        return grow_wide(terms, hi);
    }
    if hi.is_zero() || lo.is_zero() {
        return grow_wide(terms, if hi.is_zero() { lo } else { hi });
    }
    let len = terms.len();
    if len + 2 > terms.capacity() {
        if len <= partials::INLINE {
            let mut staged = [Wide::default(); partials::INLINE + 2];
            staged[..len].copy_from_slice(terms);
            let (len, tail) = grow_wide_prefix(&mut staged[..len], hi);
            staged[len] = tail;
            let len = len + usize::from(!tail.is_zero());
            let (len, tail) = grow_wide_prefix(&mut staged[..len], lo);
            staged[len] = tail;
            return terms.try_replace(&staged[..len + usize::from(!tail.is_zero())]);
        }
        terms.try_grow_to(len + 2)?;
    }
    grow_wide(terms, hi)?;
    grow_wide(terms, lo)
}

pub(crate) fn grow_wide(partials: &mut Partials<'_, Wide>, term: Wide) -> Result<(), SpillExhausted> {
    if term.is_zero() {
        return Ok(());
    }
    // Error-free sums only apply to finite words. A special value absorbs the
    // finite expansion and combines with any prior special by IEEE addition.
    if let Some(&special) = partials.last().filter(|word| !word.is_finite()) {
        partials[0] = Wide::of(special.significand + term.significand);
        partials.truncate(1);
        return Ok(());
    }
    if !term.is_finite() {
        return partials.try_replace(&[term]);
    }
    if partials.len() == partials.capacity() {
        let (len, tail) = update_wide_prefix(partials, term, false);
        partials.try_grow_to(len + usize::from(!tail.is_zero()))?;
    }
    let (len, tail) = grow_wide_prefix(partials, term);
    partials.truncate(len);
    if !tail.is_zero() {
        partials.push_reserved(tail);
    }
    Ok(())
}

#[inline(always)]
fn grow_wide_prefix(partials: &mut [Wide], term: Wide) -> (usize, Wide) {
    update_wide_prefix(partials, term, true)
}

/// Return the retained prefix and tail. A full buffer previews the update
/// before reserving, so cancellation can stay inline and refusal leaves the sum intact.
#[inline(always)]
fn update_wide_prefix(partials: &mut [Wide], mut term: Wide, write: bool) -> (usize, Wide) {
    let mut len = 0;
    for i in 0..partials.len() {
        let mut below = partials[i];
        if (term.power, term.significand.abs()) < (below.power, below.significand.abs()) {
            std::mem::swap(&mut term, &mut below);
        }
        if term.power.saturating_sub(below.power) > 54 {
            if write { partials[len] = below; }
            len += 1;
            continue;
        }
        let (hi, lo) = two_sum(term.significand, below.at(term.power));
        if lo != 0.0 {
            if write { partials[len] = Wide::new(lo, term.power); }
            len += 1;
        }
        term = Wide::new(hi, term.power);
        if hi == 0.0 {
            // Leave the higher words in their order after exact cancellation.
            if write { partials.copy_within(i + 1.., len); }
            len += partials.len() - (i + 1);
            break;
        }
    }
    (len, term)
}

pub(crate) fn expansion_power(partials: &[Wide]) -> i64 {
    partials.last().map_or(0, |word| word.power)
}

pub(crate) fn try_rounded_wide_words(
    partials: &[Wide], budget: Option<&SpillBudget>,
) -> Result<Wide, SpillExhausted> {
    if partials.is_empty() {
        return Ok(Wide::of(0.0));
    }
    let power = expansion_power(partials);
    let (hi, _, _) = try_normalized_wide_words(partials, power, budget)?;
    Ok(Wide::new(hi, power))
}

pub(crate) fn try_wide_csum_words(
    partials: &[Wide], budget: Option<&SpillBudget>,
) -> Result<(f64, f64, bool), SpillExhausted> {
    if partials.is_empty() {
        return Ok((0.0, 0.0, true));
    }
    let power = expansion_power(partials);
    let (hi, lo, narrow_exact) = try_normalized_wide_words(partials, power, budget)?;
    let hi_val = shift_wide_exp(hi, power);
    if !hi_val.is_finite() {
        return Ok((hi_val, 0.0, false));
    }
    let lo_val = shift_wide_exp(lo, power);
    let exact = narrow_exact
        && (hi == 0.0 || shift_wide_exp(hi_val, -power) == hi)
        && (lo == 0.0 || shift_wide_exp(lo_val, -power) == lo)
        && hi_val + lo_val == hi_val;
    Ok((hi_val, lo_val, exact))
}

pub(crate) fn normalized_wide_words(partials: &[Wide], power: i64) -> (f64, f64) {
    let (hi, lo, _) = ordinary(try_normalized_wide_words(partials, power, None));
    (hi, lo)
}

pub(crate) fn try_normalized_wide_words(
    partials: &[Wide], power: i64, budget: Option<&SpillBudget>,
) -> Result<(f64, f64, bool), SpillExhausted> {
    let split = partials.partition_point(|word| power.saturating_sub(word.power) > 1022);
    let (below, normal) = partials.split_at(split);
    // A tail below the normalized range can still break a tie. Its largest
    // word gives its sign.
    let tie = below.last().map(|word| f64::from_bits(1).copysign(word.significand));
    let terms = tie.into_iter().chain(normal.iter().map(|word| word.at(power)));
    let (hi, lo, exact) = try_normalized_words_exact(terms, budget)?;
    Ok((hi, lo, exact && below.is_empty()))
}

fn normalized_words(terms: impl Iterator<Item = f64>) -> (f64, f64) {
    let (hi, lo, _) = ordinary(try_normalized_words_exact(terms, None));
    (hi, lo)
}

fn try_normalized_words_exact(
    terms: impl Iterator<Item = f64>, budget: Option<&SpillBudget>,
) -> Result<(f64, f64, bool), SpillExhausted> {
    let mut sum = ExactExpansion::with_budget(budget);
    for term in terms {
        sum.try_add(term)?;
    }
    sum.try_narrow_words()
}

pub(crate) fn divide_partials(
    terms: &[Wide], divisor: &[Wide], budget: Option<&SpillBudget>,
) -> Result<f64, SpillExhausted> {
    let Some(top) = terms.last() else { return Ok(0.0) };
    let estimate = try_quotient_estimate(terms, top.parts().1, divisor, budget)?;
    if !estimate.is_finite() {
        return Ok(estimate);
    }
    let mut residual = Partials::new(budget);
    let rounded = try_quotient_at_midpoint(terms, divisor, estimate, &mut residual)?;
    #[cfg(debug_assertions)]
    if rounded.is_finite() && rounded != estimate {
        debug_assert_eq!(try_quotient_at_midpoint(terms, divisor, rounded, &mut residual)?, rounded);
    }
    Ok(rounded)
}

#[cfg(test)]
pub(crate) fn quotient_estimate(terms: &[Wide], power: i64, divisor: &[Wide]) -> f64 {
    ordinary(try_quotient_estimate(terms, power, divisor, None))
}

#[cold]
pub(crate) fn try_quotient_estimate(
    terms: &[Wide], power: i64, divisor: &[Wide], budget: Option<&SpillBudget>,
) -> Result<f64, SpillExhausted> {
    let (hi, lo, _) = try_normalized_wide_words(terms, power, budget)?;
    let divisor_power = expansion_power(divisor);
    let (d, tail) = if let [word] = divisor {
        (word.significand, 0.0)
    } else {
        let (hi, lo, _) = try_normalized_wide_words(divisor, divisor_power, budget)?;
        (hi, lo)
    };
    let q = hi / d;
    if !hi.is_finite() || !d.is_finite() {
        return Ok(q);
    }
    // Correct the division before restoring the exponent. The compensated
    // quotient is within one neighboring float even after subnormal rounding.
    let remainder = (-q).mul_add(d, hi) + (-q).mul_add(tail, lo);
    Ok(shift_wide_exp(q + remainder / d, power.saturating_sub(divisor_power))
        .clamp(-f64::MAX, f64::MAX))
}

#[cfg(test)]
pub(crate) fn quotient_at_midpoint(
    terms: &[Wide], divisor: &[Wide], quotient: f64, residual: &mut impl QuotientResidual,
) -> f64 {
    ordinary(try_quotient_at_midpoint(terms, divisor, quotient, residual))
}

#[cold]
pub(crate) fn try_quotient_at_midpoint(
    terms: &[Wide],
    divisor: &[Wide],
    quotient: f64,
    residual: &mut impl QuotientResidual,
) -> Result<f64, SpillExhausted> {
    residual.reset(terms)?;
    grow_residual_product(residual, Wide::of(-quotient), divisor)?;
    let Some(&error) = residual.last() else { return Ok(quotient) };
    let up = !error.is_negative();
    let next = if up { quotient.next_up() } else { quotient.next_down() };

    // The sign of the exact remainder relative to the midpoint resolves
    // near-ties in the estimate, including the midpoint beyond MAX.
    let gap = if next.is_infinite() {
        Wide::new(1.0, 970)
    } else {
        Wide::new((next - quotient).abs(), -1)
    };
    let signed_gap = if up { -gap } else { gap };
    grow_residual_product(residual, signed_gap, divisor)?;
    let past_midpoint =
        residual.last().map_or(quotient.to_bits() & 1 != 0, |word| word.is_negative() != up);
    Ok(if past_midpoint { next } else { quotient })
}

#[cold]
fn grow_residual_product(
    residual: &mut impl QuotientResidual, a: Wide, divisor: &[Wide],
) -> Result<(), SpillExhausted> {
    for &b in divisor {
        for word in product_words(a, b) {
            residual.add_word(word)?;
        }
    }
    Ok(())
}

pub(crate) trait QuotientResidual: std::ops::DerefMut<Target = [Wide]> {
    fn reset(&mut self, terms: &[Wide]) -> Result<(), SpillExhausted>;
    fn add_word(&mut self, word: Wide) -> Result<(), SpillExhausted>;
}

impl QuotientResidual for Partials<'_, Wide> {
    fn reset(&mut self, terms: &[Wide]) -> Result<(), SpillExhausted> {
        self.try_replace(terms)
    }

    fn add_word(&mut self, word: Wide) -> Result<(), SpillExhausted> {
        grow_wide(self, word)
    }
}

#[cfg(test)]
impl QuotientResidual for Vec<Wide> {
    fn reset(&mut self, terms: &[Wide]) -> Result<(), SpillExhausted> {
        self.clear();
        self.extend_from_slice(terms);
        Ok(())
    }

    fn add_word(&mut self, word: Wide) -> Result<(), SpillExhausted> {
        if !word.is_zero() {
            let (len, tail) = grow_wide_prefix(self, word);
            self.truncate(len);
            if !tail.is_zero() {
                self.push(tail);
            }
        }
        Ok(())
    }
}
