//! Extended-exponent candle geometry. An overflowing body or range must still be
//! available to a later comparison, average, or penetration calculation.
use super::*;
use volas_core::float::{exponent, shift};
use crate::range::fit;
use std::cmp::Ordering;
use std::ops::{Add, Div, Mul, Sub};

pub(super) trait Price:
    Copy + PartialOrd + Add<Output = Self> + Sub<Output = Self>
    + Mul<f64, Output = Self> + Div<f64, Output = Self>
{
    const NAN: Self;

    fn abs(self) -> Self;
    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
    fn range_mean(range: RangeType, p: usize, o: &[Self], h: &[Self], l: &[Self], c: &[Self], origin: usize) -> Vec<Self>;
    fn candle_mean(setting: Setting, bars: [&[Self]; 4], i: usize) -> Self;
}

volas_core::fma_dispatch! {
fn plain_candle_mean(s: Setting, bars: [&[f64]; 4], i: usize) -> f64 {
    let [o, h, l, c] = bars;
    let terms = (i - s.avg_period..i).map(|row| range_at(s.range, o, h, l, c, row));
    let count = s.avg_period as f64;
    if terms.clone().all(f64::is_finite) {
        let sum = Csum::of(terms.clone());
        crate::range::mean(&sum, count, || terms.map(|x| (1.0, x)))
    } else {
        terms.sum::<f64>() / count
    }
}
}

impl Price for f64 {
    const NAN: Self = f64::NAN;

    #[inline(always)]
    fn abs(self) -> Self { self.abs() }

    #[inline(always)]
    fn min(self, other: Self) -> Self { self.min(other) }

    #[inline(always)]
    fn max(self, other: Self) -> Self { self.max(other) }

    #[inline(always)]
    fn range_mean(range: RangeType, p: usize, o: &[Self], h: &[Self], l: &[Self], c: &[Self], origin: usize) -> Vec<Self> {
        super::range_mean(range, p, o, h, l, c, origin)
    }

    #[inline(always)]
    fn candle_mean(setting: Setting, bars: [&[Self]; 4], i: usize) -> Self {
        plain_candle_mean(setting, bars, i)
    }
}

/// A float64 significand and a separate binary exponent. Price ordering stays
/// exact even when the same lookback contains both an overflowing span and
/// distinct subnormal prices.
#[derive(Clone, Copy)]
pub(super) struct WidePrice {
    significand: f64,
    power: i32,
}

impl WidePrice {
    pub(super) fn from_price(x: f64) -> Self {
        Self::normalized(x, 0)
    }

    fn normalized(x: f64, power: i32) -> Self {
        if x == 0.0 || !x.is_finite() {
            return Self { significand: x, power: 0 };
        }
        // Lift a subnormal into the normal range before determining its binade.
        let extra = if x.abs() < f64::MIN_POSITIVE { 54 } else { 0 };
        let e = exponent(shift(x, extra)) - extra;
        Self { significand: shift(x, -e), power: power + e }
    }

    fn sum(self, other: Self, sign: f64) -> Self {
        if self.significand == 0.0 {
            return Self { significand: sign * other.significand, power: other.power };
        }
        if other.significand == 0.0 {
            return self;
        }
        let power = self.power.max(other.power);
        Self::normalized(
            shift(self.significand, self.power - power) + sign * shift(other.significand, other.power - power),
            power,
        )
    }

    // Keep compensated division's software FMA inside range recovery.
    #[cold]
    #[inline(never)]
    fn mean(terms: impl Iterator<Item = Self> + Clone, count: usize) -> Self {
        if let Some(power) = terms.clone().filter(|x| x.significand != 0.0).map(|x| x.power).max() {
            // Fit the sum near the top of float64 to retain as many low bits
            // as possible, including when the mean itself is above float64.
            let upper = 1022 + exponent(fit(count));
            let power = power - upper;
            let sum = Csum::of(terms.map(|x| shift(x.significand, x.power - power)));
            Self::normalized(sum.mean(count as f64), power)
        } else {
            Self::from_price(0.0)
        }
    }
}

impl PartialEq for WidePrice {
    fn eq(&self, other: &Self) -> bool {
        self.power == other.power && self.significand == other.significand
    }
}

impl PartialOrd for WidePrice {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        let same_sign = self.significand * other.significand > 0.0;
        if same_sign && self.significand.is_finite() && other.significand.is_finite() && self.power != other.power {
            Some(if self.significand > 0.0 { self.power.cmp(&other.power) } else { other.power.cmp(&self.power) })
        } else {
            self.significand.partial_cmp(&other.significand)
        }
    }
}

impl Add for WidePrice {
    type Output = Self;
    fn add(self, other: Self) -> Self { self.sum(other, 1.0) }
}

impl Sub for WidePrice {
    type Output = Self;
    fn sub(self, other: Self) -> Self { self.sum(other, -1.0) }
}

impl Mul<f64> for WidePrice {
    type Output = Self;
    fn mul(self, factor: f64) -> Self {
        let factor = Self::from_price(factor);
        Self::normalized(self.significand * factor.significand, self.power + factor.power)
    }
}

impl Div<f64> for WidePrice {
    type Output = Self;
    fn div(self, divisor: f64) -> Self {
        let divisor = Self::from_price(divisor);
        Self::normalized(self.significand / divisor.significand, self.power - divisor.power)
    }
}

impl Price for WidePrice {
    const NAN: Self = Self { significand: f64::NAN, power: 0 };

    fn abs(self) -> Self { Self { significand: self.significand.abs(), ..self } }

    fn min(self, other: Self) -> Self {
        if self <= other || other.significand.is_nan() { self } else { other }
    }

    fn max(self, other: Self) -> Self {
        if self >= other || other.significand.is_nan() { self } else { other }
    }

    fn range_mean(range: RangeType, p: usize, o: &[Self], h: &[Self], l: &[Self], c: &[Self], _: usize) -> Vec<Self> {
        let r = |i| range_at(range, o, h, l, c, i);
        if p == 0 {
            return (0..c.len()).map(r).collect();
        }
        let warm = (p - 1).min(c.len());
        let mut mean = Vec::with_capacity(c.len());
        mean.resize(warm, Self::NAN);
        mean.extend((warm..c.len()).map(|i| Self::mean((i + 1 - p..=i).map(r), p)));
        mean
    }

    fn candle_mean(s: Setting, [o, h, l, c]: [&[Self]; 4], i: usize) -> Self {
        Self::mean((i - s.avg_period..i).map(|j| range_at(s.range, o, h, l, c, j)), s.avg_period)
    }
}
