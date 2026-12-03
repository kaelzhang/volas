//! Internal summation and binary scaling shared by core statistics and compute kernels.

/// `a + b` as its rounded value and its exact rounding error (Knuth's TwoSum).
#[inline(always)]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bv = s - a;
    (s, (a - (s - bv)) + (b - bv))
}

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

/// `x·2^e` — exact wherever the result is a normal number (in steps of at most `2^1000`,
/// so any `e` the range spans is reached).
pub fn shift(x: f64, e: i32) -> f64 {
    let (mut x, mut e) = (x, e);
    while e > 1000 {
        x *= f64::from_bits((1023 + 1000) << 52);
        e -= 1000;
    }
    while e < -1000 {
        x *= f64::from_bits((1023 - 1000) << 52);
        e += 1000;
    }
    x * f64::from_bits(((1023 + e) as u64) << 52)
}

/// The binary exponent `e` of a finite nonzero `x`, `2^e <= |x| < 2^(e+1)` (`-1023` for a
/// subnormal).
pub fn exponent(x: f64) -> i32 {
    ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023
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
    /// Present after the first overflowing addition, even if it sums to zero.
    wide: Option<Vec<Wide>>,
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
            let mut partials = Vec::new();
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

    fn wide_terms(&mut self) -> &mut Vec<Wide> {
        self.wide.get_or_insert_with(|| self.partials.iter().copied().filter(|&x| x != 0.0).map(Wide::of).collect())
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
            let hi = shift(hi, power);
            return (hi, if hi.is_finite() { shift(lo, power) } else { 0.0 }, false);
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
#[derive(Clone, Copy, Debug)]
pub struct Wide {
    significand: f64,
    power: i32,
}

#[allow(clippy::should_implement_trait)]
impl Wide {
    pub fn new(value: f64, power: i32) -> Self {
        if value == 0.0 || !value.is_finite() {
            return Self { significand: value, power: 0 };
        }
        let (value, power) = if value.is_subnormal() { (shift(value, 54), power.saturating_sub(54)) } else { (value, power) };
        let e = exponent(value);
        Self { significand: shift(value, -e), power: power.saturating_add(e) }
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
        Self::new(self.significand * other.significand, self.power.saturating_add(other.power))
    }

    pub fn div(self, other: Self) -> Self {
        Self::new(self.significand / other.significand, self.power.saturating_sub(other.power))
    }

    /// Keep two quotient corrections for arithmetic that can cancel the high word.
    #[cold]
    pub fn div_words(self, other: Self) -> [Self; 3] {
        let power = self.power.saturating_sub(other.power);
        let head = self.significand / other.significand;
        let high = Self::new(head, power);
        let zero = Self::of(0.0);
        if !head.is_finite() || !other.is_finite() {
            return [high, zero, zero];
        }
        let rest = (-head).mul_add(other.significand, self.significand);
        let mid = rest / other.significand;
        let low = (-mid).mul_add(other.significand, rest) / other.significand;
        [high, Self::new(mid, power), Self::new(low, power)]
    }

    pub(crate) fn sqrt(self) -> Self {
        let significand = if self.power & 1 == 0 { self.significand } else { self.significand * 2.0 };
        Self::new(significand.sqrt(), self.power.div_euclid(2))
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
        Self::new(read(self.at(power), other.at(power)), power)
    }

    fn at(self, power: i32) -> f64 {
        shift(self.significand, self.power.saturating_sub(power))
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

    fn common_power(self, other: Self) -> i32 {
        if self.is_zero() { other.power }
        else if other.is_zero() { self.power }
        else { self.power.max(other.power) }
    }

    /// Decode a continuation word pair. Public resume entry points can receive
    /// unrelated or malformed words, so bound the scale before doing arithmetic.
    /// Products, quotients and usize-sized totals of float64 terms fit this bound.
    pub fn from_words([value, power]: [f64; 2]) -> Self {
        if power == 0.0 {
            Self::of(value)
        } else if (1024.0..=8192.0).contains(&power) && power.fract() == 0.0 && (1.0..2.0).contains(&value.abs()) {
            Self { significand: value, power: power as i32 }
        } else {
            Self::of(f64::NAN)
        }
    }

    /// Store a representable state plainly, or retain a finite significand and
    /// its exponent until a later update can bring it back into range.
    pub fn words(self) -> [f64; 2] {
        let value = self.value();
        if value.is_infinite() && self.significand.is_finite() {
            [self.significand, f64::from(self.power)]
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

/// Keep the exponent of the expansion's result for a later product or quotient.
#[cold]
#[inline(never)]
pub fn wide_average(terms: impl Iterator<Item = Wide>, n: usize) -> Wide {
    let mut partials: Vec<Wide> = Vec::new();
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
    Wide::new(mean_of_words(two_sum(hi, lo), n as f64), power)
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
    let (mut xs, mut ys, mut products) = (Vec::new(), Vec::new(), Vec::new());
    for (x, y) in pairs {
        for word in x {
            grow_wide(&mut xs, word);
        }
        for word in y {
            grow_wide(&mut ys, Wide { significand: -word.significand, ..word });
        }
        grow_products(&mut products, &x, &y);
    }
    let mut sum = Exact::default();
    let terms = sum.wide_terms();
    grow_products(terms, &products, &[Wide::of(n)]);
    grow_products(terms, &xs, &ys);
    sum
}

/// n²·Σ(x³) − 3n·Σx·Σ(x²) + 2·(Σx)³, the centered cube sum
/// multiplied by n². The raw moments cancel in the expansion.
#[cold]
pub fn exact_centered_cube(rows: impl Iterator<Item = f64>, n: f64) -> Exact {
    let (mut linear, mut square, mut cube) = (Vec::new(), Vec::new(), Vec::new());
    for x in rows.map(Wide::of) {
        grow_wide(&mut linear, x);
        let terms = product_words(x, x);
        for term in terms {
            grow_wide(&mut square, term);
            grow_product(&mut cube, term, x);
        }
    }
    let mut sum = Exact::default();
    let output = sum.wide_terms();
    grow_products(output, &cube, &product_words(Wide::of(n), Wide::of(n)));
    let mut correction = Vec::new();
    grow_products(&mut correction, &square, &product_words(Wide::of(-3.0), Wide::of(n)));
    for &term in &linear {
        grow_products(&mut correction, &linear, &[term.mul(Wide::of(2.0))]);
    }
    grow_products(output, &linear, &correction);
    sum
}

fn product_words(a: Wide, b: Wide) -> [Wide; 2] {
    let power = a.power.saturating_add(b.power);
    let hi = a.significand * b.significand;
    let lo = a.significand.mul_add(b.significand, -hi);
    [Wide::new(hi, power), Wide::new(lo, power)]
}

fn grow_product(terms: &mut Vec<Wide>, a: Wide, b: Wide) {
    for word in product_words(a, b) {
        grow_wide(terms, word);
    }
}

fn grow_products(terms: &mut Vec<Wide>, a: &[Wide], b: &[Wide]) {
    for &x in a {
        for &y in b {
            grow_product(terms, x, y);
        }
    }
}

fn grow_wide(partials: &mut Vec<Wide>, mut term: Wide) {
    if term.is_zero() { return; }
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
    partials.truncate(len);
    if !term.is_zero() {
        partials.push(term);
    }
}

fn expansion_power(partials: &[Wide]) -> i32 {
    partials.last().map_or(0, |word| word.power)
}

fn normalized_wide_words(partials: &[Wide], power: i32) -> (f64, f64) {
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

fn quotient_estimate(terms: &[Wide], power: i32, divisor: &[Wide]) -> f64 {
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
    shift(q + remainder / d, power.saturating_sub(divisor_power)).clamp(-f64::MAX, f64::MAX)
}

fn quotient_at_midpoint(terms: &[Wide], divisor: &[Wide], quotient: f64, residual: &mut Vec<Wide>) -> f64 {
    residual.clear();
    residual.extend_from_slice(terms);
    grow_products(residual, &[Wide::of(-quotient)], divisor);
    let Some(&error) = residual.last() else { return quotient };
    let up = !error.is_negative();
    let next = if up { quotient.next_up() } else { quotient.next_down() };

    // The sign of the exact remainder relative to the midpoint resolves
    // near-ties in the estimate, including the midpoint beyond MAX.
    let gap = if next.is_infinite() { Wide::new(1.0, 970) } else { Wide::new((next - quotient).abs(), -1) };
    let signed_gap = if up { Wide { significand: -gap.significand, ..gap } } else { gap };
    grow_products(residual, &[signed_gap], divisor);
    let past_midpoint = residual.last().map_or(quotient.to_bits() & 1 != 0, |word| word.is_negative() != up);
    if past_midpoint { next } else { quotient }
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

