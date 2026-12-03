use std::ops::{Add, Mul, Neg, Sub};

use super::{compensated_add, mean_of_words, two_sum, Exact};

/// A sample or weighted mean with its rounding residual. Use it in the same
/// binary units as the sample. The caller can retry in normalized units if the
/// sum or deviation powers leave their usable range.
#[doc(hidden)]
#[derive(Clone, Copy, Default)]
pub struct Center<T = f64> {
    high: T,
    low: T,
}

impl<T> Center<T> {
    /// A single exact observation with no rounding residual.
    #[inline(always)]
    pub fn exact(value: T) -> Self
    where
        T: Default,
    {
        Self { high: value, low: T::default() }
    }

    /// Convert both words into a wider representation without rounding.
    #[inline(always)]
    pub fn map<U>(self, mut f: impl FnMut(T) -> U) -> Center<U> {
        Center { high: f(self.high), low: f(self.low) }
    }
}

impl<T: Copy + Sub<Output = T>> Center<T> {
    #[inline(always)]
    pub fn deviation(self, value: T) -> T {
        (value - self.high) - self.low
    }
}

impl<T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Neg<Output = T>> Center<T> {
    /// Advance a weighted centre toward `value` (at deviation `delta`),
    /// anchoring at whichever side carries the larger weight so rounding errors
    /// stay bounded by the spread rather than the level.
    #[inline(always)]
    pub fn weighted_step(
        self,
        value: T,
        delta: T,
        old_ratio: T,
        new_ratio: T,
        anchor_value: bool,
        two_sum: impl Fn(T, T) -> (T, T),
    ) -> Self {
        if anchor_value {
            let (high, low) = two_sum(value, -(old_ratio * delta));
            Self { high, low }
        } else {
            let (sum, error) = two_sum(self.high, new_ratio * delta);
            let (high, low) = two_sum(sum, self.low + error);
            Self { high, low }
        }
    }
}

impl Center {
    /// Preserve both words of the quotient of a sum by its sample count.
    #[inline(always)]
    pub fn from_sum((high, low): (f64, f64), count: f64) -> Self {
        let rounded = mean_of_words((high, low), count);
        let residual = (-rounded).mul_add(count, high) + low;
        Self { high: rounded, low: residual * (1.0 / count) }
    }

    /// Build the center from a sample in source order. Use the complete
    /// expansion if the ordinary accumulator cannot hold the sum in two words.
    pub fn of(values: impl Iterator<Item = f64> + Clone) -> Self {
        Self::of_rows(values.map(|value| [value]))[0]
    }

    /// Compute centers over the same rows in one pass, as in pairwise moments.
    pub fn of_rows<const N: usize>(rows: impl Iterator<Item = [f64; N]> + Clone) -> [Self; N] {
        let mut count = 0;
        let mut sums = [(0.0, 0.0, true); N];
        for row in rows.clone() {
            for ((high, low, exact), value) in sums.iter_mut().zip(row) {
                let (sum, correction, retained) = compensated_add(*high, *low, value);
                (*high, *low) = (sum, correction);
                *exact &= retained;
            }
            count += 1;
        }
        std::array::from_fn(|column| {
            let (high, low, exact) = sums[column];
            let words = if exact {
                two_sum(high, low)
            } else {
                sum_words(rows.clone().map(|row| row[column]))
            };
            Self::from_sum(words, count as f64)
        })
    }

    /// Sum the second and third deviation powers and the absolute cube sum
    /// used to detect third-moment cancellation.
    #[inline(always)]
    pub fn third_powers(self, values: &[f64]) -> (f64, f64, f64) {
        let (mut second, mut third, mut magnitude) = (0.0, 0.0, 0.0);
        for &value in values {
            let delta = self.deviation(value);
            let square = delta * delta;
            let cube = square * delta;
            second += square;
            third += cube;
            magnitude += cube.abs();
        }
        (second, third, magnitude)
    }

    /// Sum the second and fourth deviation powers in the same pass.
    #[inline(always)]
    pub fn fourth_powers(self, values: &[f64]) -> (f64, f64) {
        let (mut second, mut fourth) = (0.0, 0.0);
        for &value in values {
            let delta = self.deviation(value);
            let square = delta * delta;
            second += square;
            fourth += square * square;
        }
        (second, fourth)
    }
}

#[cold]
#[inline(never)]
fn sum_words(values: impl Iterator<Item = f64>) -> (f64, f64) {
    let mut sum = Exact::default();
    for value in values {
        sum.add(value);
    }
    let (high, low, _) = sum.words();
    (high, low)
}
