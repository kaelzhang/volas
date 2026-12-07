//! Extended-exponent floating point (`Wide`) and exact wide expansions (`WideSum`).

mod sum;
#[cfg(test)]
mod tests;

use std::cmp::Ordering;
use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::exact::{Compensated, Exact};
use crate::ieee::{mean_of_words, shift, shift_wide_exp, two_sum, unbiased_exponent};
use crate::partials::{self, Partials};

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
#[derive(Clone, Debug, Default)]
pub struct WideSum(Partials<Wide>);

impl WideSum {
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
        grow_wide(&mut self.0, value);
    }

    #[inline]
    pub fn add_f64(&mut self, value: f64) {
        self.add(Wide::of(value));
    }

    #[cold]
    pub fn add_float_product(&mut self, a: Wide, b: Wide) {
        grow_product(&mut self.0, a, b);
    }

    /// Accumulate `factor * other` without rounding the other sum.
    #[cold]
    pub fn add_scaled(&mut self, other: &Self, factor: f64) {
        let factor = Wide::of(factor);
        for &word in &*other.0 {
            self.add_float_product(word, factor);
        }
    }

    #[cold]
    pub fn scaled(&self, factor: f64) -> Self {
        let mut result = Self::default();
        result.add_scaled(self, factor);
        result
    }

    #[cold]
    pub fn add_product(&mut self, a: &Self, b: &Self, sign: f64) {
        for &left in &*a.0 {
            let left = Wide::new(left.significand * sign, left.power);
            for &right in &*b.0 {
                self.add_float_product(left, right);
            }
        }
    }

    #[cold]
    pub fn mean(&self, count: usize) -> Wide {
        self.mean_by(count as f64)
    }

    /// Exact 53-bit `Wide` mean of this expansion divided by `denom`,
    /// keeping `mean_of_words` inside the normal range regardless of scale.
    #[cold]
    pub fn mean_by(&self, denom: f64) -> Wide {
        if self.0.is_empty() {
            return Wide::of(0.0);
        }
        let power = expansion_power(&self.0);
        let (hi, lo) = normalized_wide_words(&self.0, power);
        let e = unbiased_exponent(hi).unwrap();
        let m = mean_of_words((shift(hi, -e), shift(lo, -e)), denom);
        Wide::new(m, power.saturating_add(i64::from(e)))
    }

    /// The unnormalized central cross moment, `Σab − Σa·Σb/count`.
    #[cold]
    pub fn comoment(&self, a: &Self, b: &Self, count: usize) -> Wide {
        self.comoment_numerator(a, b, count as f64).mean(count)
    }

    #[cold]
    pub fn comoment_numerator(&self, a: &Self, b: &Self, count: f64) -> Self {
        let mut numerator = self.scaled(count);
        numerator.add_product(a, b, -1.0);
        numerator
    }

    /// Exact centered cube `n²·Σx³ − 3n·Σx·Σx² + 2·(Σx)³`, where `self` is `Σx³`,
    /// `second` is `n·Σx²`, and `sum_squared` is `(Σx)²`.
    #[cold]
    pub fn centered_cube(&self, p1: &Self, second: &Self, sum_squared: &Self, n: f64) -> Self {
        let mut inner = second.scaled(3.0);
        inner.add_scaled(sum_squared, -2.0);
        let mut third = self.scaled(n).scaled(n);
        third.add_product(p1, &inner, -1.0);
        third
    }

    /// Round the quotient after all signed terms have cancelled.
    #[cold]
    pub fn divided_by(self, divisor: Wide) -> f64 {
        self.into_exact().divided_by(divisor)
    }

    pub(crate) fn into_exact(self) -> Exact {
        Exact::from_wide_partials(self.0)
    }

    /// Greatest input value that can be included in the prefix at or below the
    /// exact mean. Only equality at the rounded candidate needs a residual check.
    #[cold]
    pub fn mean_floor(&self, count: usize) -> f64 {
        let pivot = self.mean(count).value();
        let mut residual = self.clone();
        residual.add_float_product(Wide::of(pivot), Wide::of(-(count as f64)));
        if residual.0.last().is_some_and(|word| word.is_negative()) {
            pivot.next_down()
        } else {
            pivot
        }
    }

    /// Mean absolute deviation from a prefix at or below the exact mean.
    /// Its numerator is `2·(prefix_count·Σx − count·Σprefix) / count`.
    #[cold]
    pub fn mean_abs_deviation(&self, count: usize, prefix: &Self, prefix_count: usize) -> f64 {
        let mut numerator = self.scaled(2.0 * prefix_count as f64);
        numerator.add_scaled(prefix, -2.0 * count as f64);
        (numerator.mean(count) / Wide::of(count as f64)).value()
    }
}

impl WideSum {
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
            grow_wide(&mut partials, term);
        }
    }
    if !special.is_finite() {
        return Wide::of(special);
    }
    WideSum(partials).ordered_mean(count)
}

#[cold]
fn product_words(a: Wide, b: Wide) -> [Wide; 2] {
    let power = a.power.saturating_add(b.power);
    let hi = a.significand * b.significand;
    let lo = a.significand.mul_add(b.significand, -hi);
    [Wide::new(hi, power), Wide::new(lo, power)]
}

#[cold]
pub(crate) fn grow_product(terms: &mut Partials<Wide>, a: Wide, b: Wide) {
    for word in product_words(a, b) {
        grow_wide(terms, word);
    }
}

pub(crate) fn grow_wide(partials: &mut Partials<Wide>, term: Wide) {
    if term.is_zero() {
        return;
    }
    let (len, tail) = grow_wide_prefix(partials, term);
    partials.truncate(len);
    if !tail.is_zero() {
        partials.push(tail);
    }
}

/// Update the existing words and return the retained prefix and any new tail.
#[inline(always)]
fn grow_wide_prefix(partials: &mut [Wide], mut term: Wide) -> (usize, Wide) {
    let mut len = 0;
    for i in 0..partials.len() {
        let mut below = partials[i];
        if (term.power, term.significand.abs()) < (below.power, below.significand.abs()) {
            std::mem::swap(&mut term, &mut below);
        }
        if term.power.saturating_sub(below.power) > 54 {
            partials[len] = below;
            len += 1;
            continue;
        }
        let (hi, lo) = two_sum(term.significand, below.at(term.power));
        if lo != 0.0 {
            partials[len] = Wide::new(lo, term.power);
            len += 1;
        }
        term = Wide::new(hi, term.power);
        if hi == 0.0 {
            // Leave the higher words in their order after exact cancellation.
            partials.copy_within(i + 1.., len);
            len += partials.len() - (i + 1);
            break;
        }
    }
    (len, term)
}

pub(crate) fn expansion_power(partials: &[Wide]) -> i64 {
    partials.last().map_or(0, |word| word.power)
}

pub(crate) fn rounded_wide_words(partials: &[Wide]) -> Wide {
    if partials.is_empty() {
        return Wide::of(0.0);
    }
    let power = expansion_power(partials);
    let (hi, _) = normalized_wide_words(partials, power);
    Wide::new(hi, power)
}

pub(crate) fn wide_csum_words(partials: &[Wide]) -> (f64, f64, bool) {
    if partials.is_empty() {
        return (0.0, 0.0, true);
    }
    let power = expansion_power(partials);
    let (hi, lo, narrow_exact) = normalized_wide_words_exact(partials, power);
    let hi_val = shift_wide_exp(hi, power);
    if !hi_val.is_finite() {
        return (hi_val, 0.0, false);
    }
    let lo_val = shift_wide_exp(lo, power);
    let exact = narrow_exact
        && (hi == 0.0 || shift_wide_exp(hi_val, -power) == hi)
        && (lo == 0.0 || shift_wide_exp(lo_val, -power) == lo)
        && hi_val + lo_val == hi_val;
    (hi_val, lo_val, exact)
}

pub(crate) fn normalized_wide_words(partials: &[Wide], power: i64) -> (f64, f64) {
    let (hi, lo, _) = normalized_wide_words_exact(partials, power);
    (hi, lo)
}

fn normalized_wide_words_exact(partials: &[Wide], power: i64) -> (f64, f64, bool) {
    let split = partials.partition_point(|word| power.saturating_sub(word.power) > 1022);
    let (below, normal) = partials.split_at(split);
    // A tail below the normalized range can still break a tie. Its largest
    // word gives its sign.
    let tie = below.last().map(|word| f64::from_bits(1).copysign(word.significand));
    let (hi, lo, exact) =
        normalized_words_exact(tie.into_iter().chain(normal.iter().map(|word| word.at(power))));
    (hi, lo, exact && below.is_empty())
}

fn normalized_words(terms: impl Iterator<Item = f64>) -> (f64, f64) {
    let (hi, lo, _) = normalized_words_exact(terms);
    (hi, lo)
}

fn normalized_words_exact(terms: impl Iterator<Item = f64>) -> (f64, f64, bool) {
    let mut sum = Exact::default();
    for term in terms {
        sum.add(term);
    }
    sum.narrow_words()
}

#[cold]
pub(crate) fn quotient_estimate(terms: &[Wide], power: i64, divisor: &[Wide]) -> f64 {
    let (hi, lo) = normalized_wide_words(terms, power);
    let divisor_power = expansion_power(divisor);
    let (d, tail) = if let [word] = divisor {
        (word.significand, 0.0)
    } else {
        normalized_wide_words(divisor, divisor_power)
    };
    let q = hi / d;
    // Correct the division before restoring the exponent. The compensated
    // quotient is within one neighboring float even after subnormal rounding.
    let remainder = (-q).mul_add(d, hi) + (-q).mul_add(tail, lo);
    shift_wide_exp(q + remainder / d, power.saturating_sub(divisor_power))
        .clamp(-f64::MAX, f64::MAX)
}

#[cold]
pub(crate) fn quotient_at_midpoint(
    terms: &[Wide],
    divisor: &[Wide],
    quotient: f64,
    residual: &mut Vec<Wide>,
) -> f64 {
    residual.clear();
    residual.extend_from_slice(terms);
    grow_residual_product(residual, Wide::of(-quotient), divisor);
    let Some(&error) = residual.last() else { return quotient };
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
    grow_residual_product(residual, signed_gap, divisor);
    let past_midpoint =
        residual.last().map_or(quotient.to_bits() & 1 != 0, |word| word.is_negative() != up);
    if past_midpoint { next } else { quotient }
}

#[cold]
fn grow_residual_product(residual: &mut Vec<Wide>, a: Wide, divisor: &[Wide]) {
    for &b in divisor {
        for word in product_words(a, b) {
            if word.is_zero() {
                continue;
            }
            let (len, tail) = grow_wide_prefix(residual, word);
            residual.truncate(len);
            if !tail.is_zero() {
                residual.push(tail);
            }
        }
    }
}
