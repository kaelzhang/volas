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
    shift_tests::count_step();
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
            let power = expansion_power(partials);
            let (hi, lo) = normalized_wide_words(partials, power);
            let hi = shift_i64(hi, power);
            return (hi, if hi.is_finite() { shift_i64(lo, power) } else { 0.0 }, false);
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

    /// Keep two quotient corrections for arithmetic that can cancel the high word.
    #[cold]
    pub fn div_words(self, other: Self) -> [Self; 3] {
        let power = self.power.saturating_sub(other.power);
        let head = self.significand / other.significand;
        let high = Self::with_power(head, power);
        let zero = Self::of(0.0);
        if !head.is_finite() || !other.is_finite() {
            return [high, zero, zero];
        }
        let rest = (-head).mul_add(other.significand, self.significand);
        let mid = rest / other.significand;
        let low = (-mid).mul_add(other.significand, rest) / other.significand;
        [high, Self::with_power(mid, power), Self::with_power(low, power)]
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
        power == 0.0
            || ((1024.0..=8192.0).contains(&power) && power.fract() == 0.0 && (1.0..2.0).contains(&value.abs()))
    }

    /// Decode a continuation word pair. Public resume entry points can receive
    /// unrelated or malformed words, so bound the scale before doing arithmetic.
    /// Products, quotients and usize-sized totals of float64 terms fit this bound.
    pub fn from_words([value, power]: [f64; 2]) -> Self {
        if power == 0.0 {
            Self::of(value)
        } else if Self::admits_words([value, power]) {
            Self { significand: value, power: power as i64 }
        } else {
            Self::of(f64::NAN)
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
#[derive(Clone, Default)]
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
        let power = expansion_power(&self.0);
        let (hi, lo) = normalized_words(self.0.iter().map(|word| word.at(power)));
        Wide::with_power(mean_of_words(two_sum(hi, lo), count as f64), power)
    }

    /// The unnormalized central cross moment, Σab − Σa·Σb/count.
    pub fn comoment(&self, a: &Self, b: &Self, count: usize) -> Wide {
        self.comoment_numerator(a, b, count as f64).mean(count)
    }

    fn comoment_numerator(&self, a: &Self, b: &Self, count: f64) -> Self {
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

    fn into_exact(self) -> Exact {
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
    exact_centered_cross_words(pairs.map(|(x, y)| ([Wide::of(x)], [Wide::of(y)])), n)
}

/// Centred cross moment of finite pairs whose values are sums of wide words.
#[cold]
pub fn exact_centered_cross_words<const N: usize>(
    pairs: impl Iterator<Item = ([Wide; N], [Wide; N])>, n: f64,
) -> Exact {
    let (mut xs, mut ys, mut products) = (WideSum::default(), WideSum::default(), WideSum::default());
    for (x, y) in pairs {
        for word in x {
            xs.add(word);
        }
        for word in y {
            ys.add(word);
        }
        for left in x {
            for right in y {
                products.add_float_product(left, right);
            }
        }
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

fn normalized_wide_words(partials: &[Wide], power: i64) -> (f64, f64) {
    let split = partials.partition_point(|word| power.saturating_sub(word.power) > 1022);
    let (below, normal) = partials.split_at(split);
    // A tail below the normalized range can still break a tie. Its largest
    // word gives its sign.
    let tie = below.last().map(|word| f64::from_bits(1).copysign(word.significand));
    normalized_words(tie.into_iter().chain(normal.iter().map(|word| word.at(power))))
}

fn normalized_words(terms: impl Iterator<Item = f64>) -> (f64, f64) {
    let mut sum = Exact::default();
    for term in terms {
        sum.add(term);
    }
    let (hi, lo, _) = sum.narrow_words();
    (hi, lo)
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
mod quotient_tests {
    use super::{Exact, Wide, quotient_at_midpoint, quotient_estimate};

    #[test]
    fn divides_an_exact_expansion_at_float64_rounding_boundaries() {
        let unit = f64::from_bits(1);
        let quotient = |rows: &[f64], divisor| {
            let mut sum = Exact::default();
            for &row in rows {
                sum.add(row);
            }
            sum.divided_by(Wide::of(divisor)).to_bits()
        };
        assert_eq!(quotient(&[1.0, 2.0f64.powi(-53)], 1.0), 1.0f64.to_bits());
        assert_eq!(quotient(&[1.0, 2.0f64.powi(-53), unit], 1.0), 1.0f64.next_up().to_bits());
        assert_eq!(quotient(&[-unit], 2.0), (-0.0f64).to_bits());
        assert_eq!(quotient(&[3.0 * unit], 2.0), (2.0 * unit).to_bits());
        assert_eq!(quotient(&[f64::MAX, 2.0f64.powi(969)], 1.0), f64::MAX.to_bits());
        assert_eq!(quotient(&[f64::MAX, 2.0f64.powi(970)], 1.0), f64::INFINITY.to_bits());
        assert_eq!(quotient(&[1.0, -1.0], 1.0), 0.0f64.to_bits());

        // Restoring the exponent rounds the estimate up at 1.5 subnormal
        // units. The exact negative tail puts the quotient below that midpoint.
        let mut sum = Exact::default();
        sum.add_product(3.0 * unit, 0.5);
        sum.add_product(-2.0f64.powi(-600), 2.0f64.powi(-600));
        assert_eq!(sum.divided_by(Wide::of(1.0)).to_bits(), unit.to_bits());
    }

    #[test]
    fn weighted_quotient_preserves_nonfinite_arithmetic() {
        let mut sum = Exact::default();
        sum.add_product(f64::INFINITY, -2.0);
        assert_eq!(sum.clone().divided_by(Wide::of(1.0)), f64::NEG_INFINITY);
        assert!(sum.divided_by(Wide::of(0.0)).is_nan());
    }

    #[test]
    fn exact_divisors_preserve_their_low_word_and_reject_invalid_values() {
        let make = |rows: &[f64]| {
            let mut sum = Exact::default();
            for &row in rows {
                sum.add(row);
            }
            sum
        };
        let n = make(&[1.0]);
        let u = f64::EPSILON * 0.5;
        assert_eq!(n.clone().divided_by_exact(make(&[1.0, u])), Some(1.0_f64.next_down()));
        for rows in [&[0.0][..], &[-1.0], &[f64::INFINITY]] {
            assert_eq!(n.clone().divided_by_exact(make(rows)), None);
        }
    }

    #[test]
    fn divides_overlapping_words_left_by_opposite_product_overflows() {
        for sign in [1.0, -1.0] {
            let big = sign * 2.0f64.powi(1023);
            let small = sign * 2.0f64.powi(969);
            let mut sum = Exact::default();
            sum.add_product(1.0, small);
            sum.add_product(2.0, -1.5 * big);
            sum.add_product(3.0, big + 8.0 * small);
            let terms = sum.wide_terms();
            let divisor = &[Wide::of(6.0)];
            let estimate = quotient_estimate(terms, super::expansion_power(terms), divisor);
            let mut residual = Vec::new();
            let rounded = quotient_at_midpoint(terms, divisor, estimate, &mut residual);
            assert_eq!(quotient_at_midpoint(terms, divisor, rounded, &mut residual), rounded);
            assert_eq!(sum.divided_by(Wide::of(6.0)), (25.0 * small) / 6.0);
        }
    }
}

#[cfg(test)]
mod shift_tests {
    use super::{shift, Wide};

    thread_local! {
        static SHIFT_STEPS: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
    }

    pub(super) fn count_step() {
        SHIFT_STEPS.with(|steps| {
            if let Some((used, limit)) = steps.get() {
                let used = used + 1;
                assert!(used <= limit, "{used} shift steps exceed limit {limit}");
                steps.set(Some((used, limit)));
            }
        });
    }

    #[test]
    fn shift_work_is_constant_for_every_exponent() {
        for (e, expected_steps) in [
            (0, 1),
            (-1022, 1),
            (1023, 1),
            (-1023, 2),
            (1024, 2),
            (-2099, 2),
            (2098, 2),
            (-2_147_483_136, 2),
            (2_147_483_136, 2),
            (i32::MIN, 2),
            (i32::MAX, 2),
        ] {
            SHIFT_STEPS.set(Some((0, expected_steps)));
            let _ = shift(1.5, e);
            let (used, _) = SHIFT_STEPS.replace(None).unwrap();
            assert_eq!(used, expected_steps, "e={e}");
        }
    }

    #[test]
    fn shift_matches_extremes_and_saturates_bit_identically() {
        let min_sub = f64::from_bits(1);
        let max_sub = f64::from_bits((1u64 << 52) - 1);
        let values = [
            min_sub, -min_sub, max_sub, -max_sub,
            f64::MIN_POSITIVE, -f64::MIN_POSITIVE,
            1.0, -1.0, 1.5, -1.5,
            f64::MAX, -f64::MAX,
            0.0, -0.0,
            f64::INFINITY, f64::NEG_INFINITY,
            f64::NAN,
        ];
        for x in values {
            let id = shift(x, 0);
            if x.is_nan() {
                assert!(id.is_nan());
            } else {
                assert_eq!(id.to_bits(), x.to_bits());
            }
        }

        // Exact saturation boundaries for finite nonzero f64:
        // -2098 still leaves f64::MAX nonzero (2^-1074); -2099 underflows every finite f64 to ±0.0.
        assert_eq!(shift(f64::MAX, -2098).to_bits(), min_sub.to_bits());
        assert_eq!(shift(-f64::MAX, -2098).to_bits(), (-min_sub).to_bits());
        assert_eq!(shift(f64::MAX, -2099).to_bits(), 0.0_f64.to_bits());
        assert_eq!(shift(-f64::MAX, -2099).to_bits(), (-0.0_f64).to_bits());
        // +2097 still leaves 2^-1074 finite (2^1023); +2098 overflows every finite nonzero f64 to ±inf.
        assert_eq!(shift(min_sub, 2097).to_bits(), 2.0_f64.powi(1023).to_bits());
        assert_eq!(shift(-min_sub, 2097).to_bits(), (-2.0_f64.powi(1023)).to_bits());
        assert_eq!(shift(min_sub, 2098).to_bits(), f64::INFINITY.to_bits());
        assert_eq!(shift(-min_sub, 2098).to_bits(), f64::NEG_INFINITY.to_bits());

        for x in values {
            let neg_ref = shift(x, -2099);
            for e in [-2101, -2100, -2099, -10_000, i32::MIN + 1, i32::MIN] {
                let got = shift(x, e);
                if x.is_nan() {
                    assert!(got.is_nan());
                } else {
                    assert_eq!(got.to_bits(), neg_ref.to_bits(), "x={x:?} e={e}");
                }
            }
            let pos_ref = shift(x, 2098);
            for e in [2098, 2099, 2100, 10_000, i32::MAX - 1, i32::MAX] {
                let got = shift(x, e);
                if x.is_nan() {
                    assert!(got.is_nan());
                } else {
                    assert_eq!(got.to_bits(), pos_ref.to_bits(), "x={x:?} e={e}");
                }
            }
        }

        // Single-rounding exactness at the subnormal boundary (no double rounding across -1000 / -1022).
        // 2^-1025 + 2^-1074 has bit pattern (1 << 49) + 1 (562949953421313);
        // double-rounding at -1000 then -1 rounds up to (1 << 49) + 2 (562949953421314).
        let expected_sub = (1u64 << 49) + 1;
        let x = (1.0 + 11.0 * 2.0_f64.powi(-52)) * 2.0_f64.powi(-24);
        assert_eq!(shift(x, -1001).to_bits(), expected_sub);
        let y = (1.0 + 11.0 * 2.0_f64.powi(-52)) * 2.0_f64.powi(999);
        assert_eq!(shift(y, -2024).to_bits(), expected_sub);
    }

    #[test]
    fn wide_preserves_ratio_at_max_decay_scale() {
        let max_scale = 2_147_483_136;
        let ratio = Wide::new(2.0_f64.powi(-800), -max_scale)
            .div(Wide::new(2.0_f64.powi(-600), -max_scale))
            .value();
        assert_eq!(ratio, 2.0_f64.powi(-200));
        assert_eq!(Wide::new(1.0, -max_scale).value().to_bits(), 0.0_f64.to_bits());
        assert_eq!(Wide::new(-1.0, -max_scale).value().to_bits(), (-0.0_f64).to_bits());
        let words = Wide::new(1.5, 2048).words();
        assert_eq!(words, [1.5, 2048.0]);
        assert_eq!(Wide::from_words(words).div(Wide::new(1.0, 2048)).value(), 1.5);
    }

    #[test]
    fn wide_parts_always_returns_normalized_significand_and_exponent() {
        // Representable normal values keep their true exponent in parts(),
        // whereas words() stays the state encoding with power 0.
        let normal = Wide::of(1.5 * 2.0_f64.powi(600));
        assert_eq!(normal.parts(), (1.5, 600));
        assert_eq!(normal.words(), [1.5 * 2.0_f64.powi(600), 0.0]);
        assert_eq!(normal.at(600), 1.5);

        let neg_sub = Wide::of(-f64::from_bits(1));
        assert_eq!(neg_sub.parts(), (-1.0, -1074));
        assert_eq!(neg_sub.at(-1074), -1.0);

        let zero = Wide::of(0.0);
        assert_eq!(zero.parts(), (0.0, 0));
        assert_eq!(Wide::of(f64::INFINITY).parts(), (f64::INFINITY, 0));
        assert!(Wide::of(f64::NAN).parts().0.is_nan());

        let max_scale = 2_147_483_136;
        let deep = Wide::new(2.0_f64.powi(-800), -max_scale);
        assert_eq!(deep.parts(), (1.0, -i64::from(max_scale) - 800));
        assert_eq!(deep.at(-i64::from(max_scale) - 800), 1.0);
    }
}

