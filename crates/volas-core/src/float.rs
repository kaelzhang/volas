//! Internal summation and binary scaling shared by core statistics and compute kernels.

/// `a + b` as its rounded value and its exact rounding error (Knuth's TwoSum).
#[inline(always)]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bv = s - a;
    (s, (a - (s - bv)) + (b - bv))
}

/// Add a term to two sum words and report whether they still hold the exact sum.
#[doc(hidden)]
#[inline(always)]
pub fn compensated_add(high: f64, low: f64, term: f64) -> (f64, f64, bool) {
    let (sum, error) = two_sum(high, term);
    let correction = low + error;
    (sum, correction, (correction - low == error) & (correction - error == low))
}

mod center;
pub use center::{Center, Compensated, ExactDeviation, StepWeights};
mod quotient;
mod rational;
pub use quotient::{CenteredQuotientSums, Quotient, QuotientSum, centered_quotient_ratio};
pub use rational::interpolate_linear_gap;

/// The quotient of a sum's canonical words `(hi, lo)` by `n`: the
/// quotient of `hi`, corrected by the exact remainder (FMA) and the low word.
#[inline(always)]
pub fn mean_of_words((hi, lo): (f64, f64), n: f64) -> f64 {
    // The reciprocal is loop-invariant where `n` is (it hoists out of a kernel's loop):
    // `q` is within an ulp or two of the quotient, the remainder `r` is exact to the
    // last bits (FMA), and `q + r·(1/n)` lands on the correctly rounded quotient but in
    // the rare near-tie — a flat window's `n` equal values give exactly their value.
    let inv = 1.0 / n;
    let q = hi * inv;
    let r = (-q).mul_add(n, hi) + lo;
    q + r * inv
}

/// `x·2^e`, exact for every IEEE-754 `f64` and `e` in O(1) work (including
/// subnormal rounding and saturation to signed zero / signed infinity).
#[inline]
pub fn shift(x: f64, e: i32) -> f64 {
    if (-1022..=1023).contains(&e) {
        x * pow2(e)
    } else {
        shift_wide(x, e)
    }
}

#[cold]
#[inline(never)]
fn shift_wide(x: f64, e: i32) -> f64 {
    // Beyond [-2099, 2098], every finite nonzero f64 already rounds to
    // signed zero (f64::MAX * 2^-2099 < 2^-1075) or signed infinity
    // (2^-1074 * 2^2098 = 2^1024), while ±0, ±inf and NaN are unchanged.
    // Three steps of ~e/3 keep the first two products normal whenever the
    // result can be nonzero, avoiding double rounding in the subnormal range.
    let e = e.clamp(-2099, 2098);
    let third = e / 3;
    let step = pow2(third);
    ((x * step) * step) * pow2(e - 2 * third)
}

#[inline(always)]
fn pow2(e: i32) -> f64 {
    #[cfg(test)]
    tests::count_step();
    f64::from_bits(((1023 + e) as u64) << 52)
}

#[inline(always)]
fn shift_i64(x: f64, e: i64) -> f64 {
    if (-1022..=1023).contains(&e) {
        x * pow2(e as i32)
    } else {
        shift_wide(x, e.clamp(-2099, 2098) as i32)
    }
}

/// The binary exponent `e` of a finite nonzero `x`, `2^e <= |x| < 2^(e+1)` (`-1023` for a
/// subnormal).
pub fn exponent(x: f64) -> i32 {
    ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023
}

/// A statistic's binary units, chosen from the largest finite observation.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct BinaryScale(i32);

impl BinaryScale {
    pub fn of(values: impl Iterator<Item = f64>) -> Self {
        let max = values.filter(|x| x.is_finite()).fold(0.0_f64, |max, x| max.max(x.abs()));
        Self(if max == 0.0 { 0 } else { exponent(max).max(-1022) })
    }

    /// Express `value` in this binary unit (`value * 2^-scale`). Terms more
    /// than 1074 bits below the largest observation round to subnormal or zero.
    #[inline(always)]
    pub fn scale(self, value: f64) -> f64 {
        shift(value, -self.0)
    }

    /// Scale a row only when the conversion keeps every bit. Missing rows
    /// pass through for consumers that apply their own pairwise mask.
    pub fn normalize(self, value: f64) -> Option<f64> {
        if !value.is_finite() {
            return Some(value);
        }
        let scaled = self.scale(value);
        (shift(scaled, self.0) == value).then_some(scaled)
    }

    pub fn restore(self, value: f64, degree: i32) -> f64 {
        Wide::new(value, self.0 * degree).value()
    }

    pub fn product(self, other: Self) -> Self {
        Self(self.0 + other.0)
    }
}

/// Paired rows in independent binary units.
#[doc(hidden)]
pub struct NormalizedPairs {
    pub rows: Vec<(f64, f64)>,
    pub scales: [BinaryScale; 2],
}

impl NormalizedPairs {
    pub fn new(rows: impl Iterator<Item = (f64, f64)> + Clone) -> Option<Self> {
        let x = BinaryScale::of(rows.clone().map(|(x, _)| x));
        let y = BinaryScale::of(rows.clone().map(|(_, y)| y));
        let rows = rows.map(|(a, b)| Some((x.normalize(a)?, y.normalize(b)?)))
            .collect::<Option<_>>()?;
        Some(Self { rows, scales: [x, y] })
    }
}

mod partials;
mod wide;
use partials::Partials;

/// An exact sum of any number of `f64` terms: a nonoverlapping expansion (Shewchuk's
/// partials, the algorithm of Python's `math.fsum`), grown by error-free additions so
/// it never rounds. Non-finite terms are summed apart, IEEE-style (`fsum`'s rule:
/// NaN, or ±inf, or NaN for both infinities). Where an add overflows (where `fsum`
/// raises) each word retains a separate exponent. The
/// slow path behind compensated sums, and the running sum of an expanding window,
/// which never drops a term.
#[derive(Clone, Debug, Default)]
pub struct Exact {
    /// Nonoverlapping words, increasing in magnitude.
    partials: Partials,
    /// The sum of the non-finite terms (`0` when there are none).
    special: f64,
    /// Present after a product or an overflowing addition, even if it sums to zero.
    wide: Option<Box<Partials<Wide>>>,
}

impl Exact {
    /// Add `x` exactly.
    pub fn add(&mut self, x: f64) {
        if !x.is_finite() {
            self.special += x;
            return;
        }
        if let Some(partials) = &mut self.wide {
            grow_wide(partials, Wide::of(x));
        } else if let Err(words) = self.grow(x) {
            let mut partials = Box::<Partials<Wide>>::default();
            for w in words {
                grow_wide(&mut partials, Wide::of(w));
            }
            self.wide = Some(partials);
        }
    }

    /// Add a product of finite floats without rounding its significand or
    /// restricting its exponent to the float64 range.
    pub fn add_product(&mut self, a: f64, b: f64) {
        self.add_wide_product(Wide::of(a), Wide::of(b));
    }

    /// Add a product of significands with separate binary exponents.
    pub fn add_wide_product(&mut self, a: Wide, b: Wide) {
        if a.is_finite() && b.is_finite() {
            grow_product(self.wide_terms(), a, b);
        } else {
            self.add(a.significand * b.significand);
        }
    }

    fn wide_terms(&mut self) -> &mut Partials<Wide> {
        self.wide.get_or_insert_with(|| {
            let mut terms = Box::<Partials<Wide>>::default();
            for &word in self.partials.iter().filter(|&&word| word != 0.0) {
                terms.push(Wide::of(word));
            }
            terms
        })
    }

    /// Divide by a positive finite wide value and round the exact quotient to
    /// float64, including at the subnormal and overflow boundaries. An
    /// invalid divisor yields NaN.
    #[cold]
    #[inline(never)]
    pub fn divided_by(mut self, divisor: Wide) -> f64 {
        if !divisor.significand.is_finite() || divisor.significand <= 0.0 {
            return f64::NAN;
        }
        self.divide_expansions(&[divisor])
    }

    /// Divide by an exact, positive expansion, or return None when the
    /// divisor is zero, negative or non-finite.
    #[cold]
    #[inline(never)]
    pub fn divided_by_exact(mut self, mut divisor: Self) -> Option<f64> {
        if divisor.special != 0.0 {
            return None;
        }
        let divisor = divisor.wide_terms();
        (divisor.last()?.significand > 0.0).then(|| self.divide_expansions(divisor))
    }

    fn divide_expansions(&mut self, divisor: &[Wide]) -> f64 {
        if self.special != 0.0 {
            return self.special;
        }
        let terms = self.wide_terms();
        let Some(top) = terms.last() else { return 0.0 };
        let estimate = quotient_estimate(terms, top.power, divisor);
        let mut residual = Vec::new();
        let rounded = quotient_at_midpoint(terms, divisor, estimate, &mut residual);
        debug_assert!(
            rounded.is_infinite() || rounded == estimate
                || quotient_at_midpoint(terms, divisor, rounded, &mut residual) == rounded
        );
        rounded
    }

    /// Grow the expansion by `x` (Shewchuk's `GROW-EXPANSION`, as `fsum`). If an add
    /// overflows, the expansion is left empty and `Err` holds finite words whose exact
    /// sum is the old total plus `x`.
    fn grow(&mut self, mut x: f64) -> Result<(), Vec<f64>> {
        let mut i = 0;
        let partials: &mut [f64] = &mut self.partials;
        for j in 0..partials.len() {
            let mut y = partials[j];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            if !hi.is_finite() {
                return Err(self.take_overflowing_words(i, j, x, y));
            }
            let lo = y - (hi - x);
            if lo != 0.0 {
                partials[i] = lo;
                i += 1;
            }
            x = hi;
        }
        self.partials.truncate(i);
        self.partials.push(x);
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn take_overflowing_words(&mut self, written: usize, current: usize, x: f64, y: f64) -> Vec<f64> {
        let mut words = self.partials[..written].to_vec();
        words.extend([x, y]);
        words.extend_from_slice(&self.partials[current + 1..]);
        self.partials.clear();
        words
    }

    /// `fsum`'s final rounding of the expansion `p` (round-half-even included):
    /// `(hi, n, lo)` with `sum(p) = hi + lo + sum(p[..n])` exactly and `hi` the
    /// correctly rounded sum.
    fn round(p: &[f64]) -> (f64, usize, f64) {
        let Some((&top, below)) = p.split_last() else { return (0.0, 0, 0.0) };
        let mut n = below.len();
        let mut hi = top;
        let mut lo = 0.0;
        while n > 0 {
            let x = hi;
            n -= 1;
            let y = p[n];
            hi = x + y;
            lo = y - (hi - x);
            if lo != 0.0 {
                break;
            }
        }
        // Half-even fix-up: a tie in the last add that the lower words break.
        if n > 0 && ((lo < 0.0 && p[n - 1] < 0.0) || (lo > 0.0 && p[n - 1] > 0.0)) {
            let y = lo * 2.0;
            let x = hi + y;
            if y == x - hi {
                hi = x;
                lo -= y;
            }
        }
        (hi, n, lo)
    }

    /// The canonical words of the sum: `hi` the correctly rounded sum, `lo` the
    /// remainder rounded to nearest (nudged one ulp toward zero when that rounding
    /// would make `hi + lo` round away from `hi`), exact when `hi + lo` is the sum. A
    /// function of the exact sum alone, so every path that reaches the same window
    /// reads the same bits.
    pub fn words(&self) -> (f64, f64, bool) {
        if self.special != 0.0 {
            return (self.special, 0.0, false);
        }
        if let Some(partials) = &self.wide {
            return wide_csum_words(partials);
        }
        self.narrow_words()
    }

    fn narrow_words(&self) -> (f64, f64, bool) {
        let (hi, n, rest) = Exact::round(&self.partials);
        let mut r = Exact::default();
        for &w in self.partials[..n].iter().chain([&rest]) {
            r.add(w);
        }
        let (mut lo, ..) = Exact::round(&r.partials);
        r.add(-lo);
        let exact = r.partials.iter().all(|&w| w == 0.0);
        if hi + lo != hi {
            lo = f64::from_bits(lo.to_bits() - 1); // one ulp toward zero
        }
        (hi, lo, exact)
    }
}

/// A significand and a separate binary exponent. Finite nonzero
/// significands are normalized to magnitude [1, 2).
#[derive(Clone, Copy, Debug, Default)]
pub struct Wide {
    significand: f64,
    power: i64,
}

#[allow(clippy::should_implement_trait)]
impl Wide {
    pub fn new(value: f64, power: i32) -> Self {
        Self::with_power(value, i64::from(power))
    }

    fn with_power(value: f64, power: i64) -> Self {
        if value == 0.0 || !value.is_finite() {
            return Self { significand: value, power: 0 };
        }
        let (value, power) = if value.is_subnormal() { (shift(value, 54), power.saturating_sub(54)) } else { (value, power) };
        let e = exponent(value);
        Self { significand: shift(value, -e), power: power.saturating_add(i64::from(e)) }
    }

    pub fn of(value: f64) -> Self {
        Self::new(value, 0)
    }

    pub fn difference(a: f64, b: f64) -> Self {
        let delta = a - b;
        if delta.is_infinite() && a.is_finite() && b.is_finite() {
            Self::new(a * 0.5 - b * 0.5, 1)
        } else {
            Self::of(delta)
        }
    }

    pub fn mul(self, other: Self) -> Self {
        Self::with_power(self.significand * other.significand, self.power.saturating_add(other.power))
    }

    pub fn div(self, other: Self) -> Self {
        Self::with_power(self.significand / other.significand, self.power.saturating_sub(other.power))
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

    pub(super) fn abs(self) -> Self {
        Self { significand: self.significand.abs(), power: self.power }
    }

    pub fn negated(self) -> Self {
        Self { significand: -self.significand, power: self.power }
    }

    pub(crate) fn sqrt(self) -> Self {
        let significand = if self.power & 1 == 0 { self.significand } else { self.significand * 2.0 };
        Self::with_power(significand.sqrt(), self.power.div_euclid(2))
    }

    pub(crate) fn is_negative(self) -> bool {
        self.significand < 0.0
    }

    pub fn add(self, other: Self) -> Self {
        self.combine(other, |a, b| a + b)
    }

    /// Apply a homogeneous operation at a common scale. A non-finite
    /// significand already represents an IEEE special value.
    pub fn combine(self, other: Self, read: impl FnOnce(f64, f64) -> f64) -> Self {
        let power = self.common_power(other);
        Self::with_power(read(self.at(power), other.at(power)), power)
    }

    /// Value expressed in binary units `2^power`.
    #[inline(always)]
    pub fn at(self, power: i64) -> f64 {
        shift_i64(self.significand, self.power.saturating_sub(power))
    }

    /// Normalized significand (magnitude in `[1, 2)` for finite nonzero values;
    /// zero or non-finite values keep exponent `0`) and its binary exponent.
    #[inline(always)]
    pub fn parts(self) -> (f64, i64) {
        (self.significand, self.power)
    }

    pub fn value(self) -> f64 {
        self.at(0)
    }

    pub fn is_zero(self) -> bool {
        self.significand == 0.0
    }

    pub fn is_finite(self) -> bool {
        self.significand.is_finite()
    }

    pub fn is_nan(self) -> bool {
        self.significand.is_nan()
    }

    pub fn less_than(self, other: Self) -> bool {
        let power = self.common_power(other);
        self.at(power) < other.at(power)
    }

    fn common_power(self, other: Self) -> i64 {
        if self.is_zero() { other.power }
        else if other.is_zero() { self.power }
        else { self.power.max(other.power) }
    }

    /// Whether `[value, power]` is a word pair [`Wide::words`] can write.
    pub fn admits_words([value, power]: [f64; 2]) -> bool {
        (power == 0.0 && value.is_finite())
            || ((1024.0..=8192.0).contains(&power) && power.fract() == 0.0 && (1.0..2.0).contains(&value.abs()))
    }

    /// Decode a continuation word pair, returning `None` if its exponent or
    /// significand lies outside the admitted wire representation.
    /// Products, quotients and usize-sized totals of float64 terms fit this bound.
    pub fn from_words([value, power]: [f64; 2]) -> Option<Self> {
        if power == 0.0 {
            Some(Self::of(value))
        } else if Self::admits_words([value, power]) {
            Some(Self { significand: value, power: power as i64 })
        } else {
            None
        }
    }

    /// Store a representable state plainly, or retain a finite significand and
    /// its exponent until a later update can bring it back into range.
    pub fn words(self) -> [f64; 2] {
        let value = self.value();
        if value.is_infinite() && self.significand.is_finite() {
            [self.significand, self.power as f64]
        } else {
            [value, 0.0]
        }
    }
}

/// A mean of already-rounded terms, some of which exceeded float64. Grow
/// an expansion at each pair's scale so a large cancellation can still
/// expose an arbitrarily smaller term. Each addition reuses Knuth's TwoSum.
#[cold]
#[inline(never)]
pub fn wide_mean(terms: impl Iterator<Item = Wide>, n: usize) -> f64 {
    wide_average(terms, n).value()
}

/// Exact sum of signed products with separate binary exponents. Adding the
/// negative of an observation removes its terms even after a larger term has
/// passed through the sum. Common expansions stay in inline storage.
#[doc(hidden)]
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

    pub(super) fn words_slice(&self) -> &[Wide] {
        &self.0
    }

    pub(super) fn from_wide(value: Wide) -> Self {
        let mut sum = Self::default();
        sum.add(value);
        sum
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn is_negative(&self) -> bool {
        self.0.last().is_some_and(|word| word.is_negative())
    }

    pub fn cmp_zero(&self) -> std::cmp::Ordering {
        match self.0.last() {
            None => std::cmp::Ordering::Equal,
            Some(word) if word.is_negative() => std::cmp::Ordering::Less,
            Some(_) => std::cmp::Ordering::Greater,
        }
    }

    pub(super) fn is_positive(&self) -> bool {
        self.0.last().is_some_and(|word| !word.is_negative())
    }

    pub(super) fn sign_f64(&self) -> f64 {
        self.0.last().map_or(0.0, |word| 1.0_f64.copysign(word.significand))
    }

    pub fn negated(&self) -> Self {
        let mut out = Self::default();
        for &word in &*self.0 {
            out.0.push(word.negated());
        }
        out
    }

    /// Accumulate `|other|` without rounding its expansion.
    pub fn add_abs(&mut self, other: &Self) {
        let neg = other.is_negative();
        for &word in &*other.0 {
            self.add(if neg { word.negated() } else { word });
        }
    }

    pub fn of(value: f64) -> Self {
        let mut sum = Self::default();
        sum.add(Wide::of(value));
        sum
    }

    #[inline]
    pub fn add(&mut self, value: Wide) {
        grow_wide(&mut self.0, value);
    }

    pub fn add_float_product(&mut self, a: Wide, b: Wide) {
        grow_product(&mut self.0, a, b);
    }

    /// Accumulate `factor * other` without rounding the other sum.
    pub fn add_scaled(&mut self, other: &Self, factor: f64) {
        let factor = Wide::of(factor);
        for &word in &*other.0 {
            self.add_float_product(word, factor);
        }
    }

    pub fn scaled(&self, factor: f64) -> Self {
        let mut result = Self::default();
        result.add_scaled(self, factor);
        result
    }

    pub fn add_product(&mut self, a: &Self, b: &Self, sign: f64) {
        for &left in &*a.0 {
            let left = Wide::with_power(left.significand * sign, left.power);
            for &right in &*b.0 {
                self.add_float_product(left, right);
            }
        }
    }

    pub fn mean(&self, count: usize) -> Wide {
        self.mean_by(count as f64)
    }

    /// Exact 53-bit `Wide` mean of this expansion divided by `denom`,
    /// keeping `mean_of_words` inside the normal range regardless of scale.
    pub fn mean_by(&self, denom: f64) -> Wide {
        if self.0.is_empty() {
            return Wide::of(0.0);
        }
        let power = expansion_power(&self.0);
        let (hi, lo) = normalized_wide_words(&self.0, power);
        let e = exponent(hi);
        let m = mean_of_words((shift(hi, -e), shift(lo, -e)), denom);
        Wide::with_power(m, power.saturating_add(i64::from(e)))
    }

    /// The unnormalized central cross moment, Σab − Σa·Σb/count.
    pub fn comoment(&self, a: &Self, b: &Self, count: usize) -> Wide {
        self.comoment_numerator(a, b, count as f64).mean(count)
    }

    pub fn comoment_numerator(&self, a: &Self, b: &Self, count: f64) -> Self {
        let mut numerator = self.scaled(count);
        numerator.add_product(a, b, -1.0);
        numerator
    }

    /// Exact centered cube `n²·Σx³ − 3n·Σx·Σx² + 2·(Σx)³`, where `self` is `Σx³`,
    /// `second` is `n·Σx²`, and `sum_squared` is `(Σx)²`.
    pub fn centered_cube(&self, p1: &Self, second: &Self, sum_squared: &Self, n: f64) -> Self {
        let mut inner = second.scaled(3.0);
        inner.add_scaled(sum_squared, -2.0);
        let mut third = self.scaled(n).scaled(n);
        third.add_product(p1, &inner, -1.0);
        third
    }

    /// Round the quotient after all signed terms have cancelled.
    pub fn divided_by(self, divisor: Wide) -> f64 {
        self.into_exact().divided_by(divisor)
    }

    pub(super) fn into_exact(self) -> Exact {
        Exact { wide: Some(Box::new(self.0)), ..Exact::default() }
    }

    /// Greatest input value that can be included in the prefix at or below the
    /// exact mean. Only equality at the rounded candidate needs a residual check.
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
    /// Its numerator is 2·(prefix_count·Σx − count·Σprefix) / count.
    pub fn mean_abs_deviation(&self, count: usize, prefix: &Self, prefix_count: usize) -> f64 {
        let mut numerator = self.scaled(2.0 * prefix_count as f64);
        numerator.add_scaled(prefix, -2.0 * count as f64);
        numerator.mean(count).div(Wide::of(count as f64)).value()
    }
}

/// Keep the exponent of the expansion's result for a later product or quotient.
#[cold]
#[inline(never)]
pub fn wide_average(terms: impl Iterator<Item = Wide>, n: usize) -> Wide {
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
    let power = expansion_power(&partials);
    let (hi, lo) = normalized_words(partials.iter().map(|word| word.at(power)));
    Wide::with_power(mean_of_words(two_sum(hi, lo), n as f64), power)
}

/// n·Σ(x·y) − Σx·Σy for finite pairs. Keep both expansions until the
/// cross products and the centering correction have cancelled.
#[cold]
pub fn exact_centered_cross(pairs: impl Iterator<Item = (f64, f64)>, n: f64) -> Exact {
    let (mut xs, mut ys, mut products) = (WideSum::default(), WideSum::default(), WideSum::default());
    for (x, y) in pairs {
        let (x, y) = (Wide::of(x), Wide::of(y));
        xs.add(x);
        ys.add(y);
        products.add_float_product(x, y);
    }
    products.comoment_numerator(&xs, &ys, n).into_exact()
}

fn product_words(a: Wide, b: Wide) -> [Wide; 2] {
    let power = a.power.saturating_add(b.power);
    let hi = a.significand * b.significand;
    let lo = a.significand.mul_add(b.significand, -hi);
    [Wide::with_power(hi, power), Wide::with_power(lo, power)]
}

fn grow_product(terms: &mut Partials<Wide>, a: Wide, b: Wide) {
    for word in product_words(a, b) {
        grow_wide(terms, word);
    }
}

fn grow_wide(partials: &mut Partials<Wide>, term: Wide) {
    if term.is_zero() { return; }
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
            partials[len] = Wide::with_power(lo, term.power);
            len += 1;
        }
        term = Wide::with_power(hi, term.power);
        if hi == 0.0 {
            // Leave the higher words in their order after exact cancellation.
            partials.copy_within(i + 1.., len);
            len += partials.len() - (i + 1);
            break;
        }
    }
    (len, term)
}

fn expansion_power(partials: &[Wide]) -> i64 {
    partials.last().map_or(0, |word| word.power)
}

fn wide_csum_words(partials: &[Wide]) -> (f64, f64, bool) {
    if partials.is_empty() {
        return (0.0, 0.0, true);
    }
    let power = expansion_power(partials);
    let (hi, lo, narrow_exact) = normalized_wide_words_exact(partials, power);
    let hi_val = shift_i64(hi, power);
    if !hi_val.is_finite() {
        return (hi_val, 0.0, false);
    }
    let lo_val = shift_i64(lo, power);
    let exact = narrow_exact
        && (hi == 0.0 || shift_i64(hi_val, -power) == hi)
        && (lo == 0.0 || shift_i64(lo_val, -power) == lo)
        && hi_val + lo_val == hi_val;
    (hi_val, lo_val, exact)
}

fn normalized_wide_words(partials: &[Wide], power: i64) -> (f64, f64) {
    let (hi, lo, _) = normalized_wide_words_exact(partials, power);
    (hi, lo)
}

fn normalized_wide_words_exact(partials: &[Wide], power: i64) -> (f64, f64, bool) {
    let split = partials.partition_point(|word| power.saturating_sub(word.power) > 1022);
    let (below, normal) = partials.split_at(split);
    // A tail below the normalized range can still break a tie. Its largest
    // word gives its sign.
    let tie = below.last().map(|word| f64::from_bits(1).copysign(word.significand));
    let (hi, lo, exact) = normalized_words_exact(tie.into_iter().chain(normal.iter().map(|word| word.at(power))));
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

fn quotient_estimate(terms: &[Wide], power: i64, divisor: &[Wide]) -> f64 {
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
    shift_i64(q + remainder / d, power.saturating_sub(divisor_power)).clamp(-f64::MAX, f64::MAX)
}

fn quotient_at_midpoint(terms: &[Wide], divisor: &[Wide], quotient: f64, residual: &mut Vec<Wide>) -> f64 {
    residual.clear();
    residual.extend_from_slice(terms);
    grow_residual_product(residual, Wide::of(-quotient), divisor);
    let Some(&error) = residual.last() else { return quotient };
    let up = !error.is_negative();
    let next = if up { quotient.next_up() } else { quotient.next_down() };

    // The sign of the exact remainder relative to the midpoint resolves
    // near-ties in the estimate, including the midpoint beyond MAX.
    let gap = if next.is_infinite() { Wide::new(1.0, 970) } else { Wide::new((next - quotient).abs(), -1) };
    let signed_gap = if up { Wide { significand: -gap.significand, ..gap } } else { gap };
    grow_residual_product(residual, signed_gap, divisor);
    let past_midpoint = residual.last().map_or(quotient.to_bits() & 1 != 0, |word| word.is_negative() != up);
    if past_midpoint { next } else { quotient }
}

fn grow_residual_product(residual: &mut Vec<Wide>, a: Wide, divisor: &[Wide]) {
    for &b in divisor {
        for word in product_words(a, b) {
            if word.is_zero() { continue; }
            let (len, tail) = grow_wide_prefix(residual, word);
            residual.truncate(len);
            if !tail.is_zero() {
                residual.push(tail);
            }
        }
    }
}

#[cfg(test)]
mod tests;

