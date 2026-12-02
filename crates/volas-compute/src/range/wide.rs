//! Binary scaling for terms that must stay recoverable after leaving float64.
//! A finite nonzero significand is normalized to [1, 2) in magnitude.
use super::{exponent, shift};
use crate::accum::Csum;

#[derive(Clone, Copy)]
pub(crate) struct Wide {
    significand: f64,
    power: i32,
}

impl Wide {
    pub(crate) fn new(value: f64, power: i32) -> Self {
        if value == 0.0 || !value.is_finite() {
            return Self { significand: value, power: 0 };
        }
        let (value, power) = if value.is_subnormal() { (shift(value, 54), power - 54) } else { (value, power) };
        let e = exponent(value);
        Self { significand: shift(value, -e), power: power + e }
    }

    pub(crate) fn of(value: f64) -> Self {
        Self::new(value, 0)
    }

    pub(crate) fn difference(a: f64, b: f64) -> Self {
        let delta = a - b;
        if delta.is_infinite() && a.is_finite() && b.is_finite() {
            Self::new(a * 0.5 - b * 0.5, 1)
        } else {
            Self::of(delta)
        }
    }

    pub(crate) fn mul(self, other: Self) -> Self {
        Self::new(self.significand * other.significand, self.power + other.power)
    }

    pub(crate) fn div(self, other: Self) -> Self {
        Self::new(self.significand / other.significand, self.power - other.power)
    }

    pub(crate) fn add(self, other: Self) -> Self {
        self.combine(other, |a, b| a + b)
    }

    /// Apply a homogeneous operation at a common scale. A non-finite
    /// significand already represents an IEEE special value.
    pub(crate) fn combine(self, other: Self, read: impl FnOnce(f64, f64) -> f64) -> Self {
        let power = self.common_power(other);
        Self::new(read(self.at(power), other.at(power)), power)
    }

    fn at(self, power: i32) -> f64 {
        shift(self.significand, self.power - power)
    }

    pub(crate) fn value(self) -> f64 {
        self.at(0)
    }

    pub(crate) fn is_zero(self) -> bool {
        self.significand == 0.0
    }

    pub(crate) fn is_nan(self) -> bool {
        self.significand.is_nan()
    }

    pub(crate) fn less_than(self, other: Self) -> bool {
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
    pub(crate) fn from_words([value, power]: [f64; 2]) -> Self {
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
    pub(crate) fn words(self) -> [f64; 2] {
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
pub(crate) fn wide_mean(terms: impl Iterator<Item = Wide>, n: usize) -> f64 {
    wide_average(terms, n).value()
}

/// Keep the exponent of the expansion's result for a later product or quotient.
#[cold]
#[inline(never)]
pub(crate) fn wide_average(terms: impl Iterator<Item = Wide>, n: usize) -> Wide {
    let mut partials: Vec<Wide> = Vec::new();
    let mut special = 0.0;
    for mut term in terms {
        if !term.significand.is_finite() {
            special += term.significand;
            continue;
        }
        if term.significand == 0.0 {
            continue;
        }
        let mut len = 0;
        for i in 0..partials.len() {
            let mut below = partials[i];
            if (term.power, term.significand.abs()) < (below.power, below.significand.abs()) {
                std::mem::swap(&mut term, &mut below);
            }
            if term.power - below.power > 54 {
                partials[len] = below;
                len += 1;
                continue;
            }
            let (hi, lo) = crate::accum::two_sum(term.significand, below.at(term.power));
            if lo != 0.0 {
                partials[len] = Wide::new(lo, term.power);
                len += 1;
            }
            term = Wide::new(hi, term.power);
            if hi == 0.0 {
                // The untouched expansion above this exact cancellation
                // retains its order and needs no further arithmetic.
                partials.copy_within(i + 1.., len);
                len += partials.len() - (i + 1);
                break;
            }
        }
        partials.truncate(len);
        if term.significand != 0.0 {
            partials.push(term);
        }
    }
    if !special.is_finite() {
        return Wide::of(special);
    }
    let Some(top) = partials.last() else { return Wide::of(0.0) };
    let sum = Csum::of(partials.iter().map(|value| value.at(top.power)));
    Wide::new(sum.mean(n as f64), top.power)
}

/// Repair only windows that could not be read by the ordinary internal SMA.
#[cold]
#[inline(never)]
pub(crate) fn repair_wide_means(out: &mut [f64], period: usize, term: impl Fn(usize) -> Wide) {
    if period == 0 {
        return;
    }
    for (i, value) in out.iter_mut().enumerate().skip(period - 1) {
        if !value.is_finite() {
            *value = wide_mean((i + 1 - period..=i).map(&term), period);
        }
    }
}
