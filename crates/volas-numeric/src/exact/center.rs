//! Error-free two-word primitives (`Compensated`) and compensated sample centers.

use std::ops::{Add, Mul, Neg, Sub};

use super::ExactExpansion;
use crate::ieee::{compensated_add, mean_of_words, shift, two_diff, two_prod, two_sum};
use crate::partials::ordinary;
use crate::wide::Wide;
use crate::{SpillBudget, SpillExhausted};

/// Error-free two-word primitives shared by native `f64` and wide-exponent numbers.
pub trait Compensated:
    Copy + Default + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Neg<Output = Self>
{
    fn two_sum(a: Self, b: Self) -> (Self, Self);
    fn two_diff(a: Self, b: Self) -> (Self, Self);
    fn two_prod(a: Self, b: Self) -> (Self, Self);
    fn mul_add(a: Self, b: Self, c: Self) -> Self;
}

impl Compensated for f64 {
    #[inline(always)]
    fn two_sum(a: Self, b: Self) -> (Self, Self) {
        two_sum(a, b)
    }

    #[inline(always)]
    fn two_diff(a: Self, b: Self) -> (Self, Self) {
        two_diff(a, b)
    }

    #[inline(always)]
    fn two_prod(a: Self, b: Self) -> (Self, Self) {
        two_prod(a, b)
    }

    #[inline(always)]
    fn mul_add(a: Self, b: Self, c: Self) -> Self {
        a.mul_add(b, c)
    }
}

impl Compensated for Wide {
    fn two_sum(a: Self, b: Self) -> (Self, Self) {
        if a.is_zero() {
            let (asig, _) = a.parts();
            let (bsig, bpow) = b.parts();
            return (Self::new(asig + bsig, bpow), Self::default());
        }
        if b.is_zero() {
            return (a, Self::default());
        }
        let (big, small) = if a.parts().1 >= b.parts().1 {
            (a, b)
        } else {
            (b, a)
        };
        let (big_sig, big_pow) = big.parts();
        let (small_sig, small_pow) = small.parts();
        let diff = big_pow.saturating_sub(small_pow);
        if diff > 54 {
            return (big, small);
        }
        let aligned = shift(small_sig, -(diff as i32));
        let (sum, error) = two_sum(big_sig, aligned);
        (Self::new(sum, big_pow), Self::new(error, big_pow))
    }

    fn two_diff(a: Self, b: Self) -> (Self, Self) {
        Self::two_sum(a, -b)
    }

    #[cold]
    fn two_prod(a: Self, b: Self) -> (Self, Self) {
        let (asig, apow) = a.parts();
        let (bsig, bpow) = b.parts();
        let p = asig * bsig;
        let e = asig.mul_add(bsig, -p);
        let exp = apow.saturating_add(bpow);
        (Self::new(p, exp), Self::new(e, exp))
    }

    #[cold]
    fn mul_add(a: Self, b: Self, c: Self) -> Self {
        a.mul_add(b, c)
    }
}

/// Error-free sum when `|a| >= |b|`.
#[inline(always)]
fn fast_two_sum<T: Compensated>(a: T, b: T) -> (T, T) {
    let s = a + b;
    (s, b - (s - a))
}

/// Unrounded difference `value - center.high == diff + err` alongside the
/// rounded deviation `value - (center.high + center.low)` for moment updates.
#[derive(Clone, Copy)]
pub struct ExactDeviation<T> {
    diff: T,
    err: T,
    rounded: T,
}

impl<T: Copy> ExactDeviation<T> {
    #[inline(always)]
    pub fn value(self) -> T {
        self.rounded
    }
}

/// Two-word normalized step ratio computed once per observation and shared
/// across paired columns in [`Center::weighted_step`].
#[derive(Clone, Copy)]
pub struct StepWeights<T> {
    anchor_value: bool,
    old_ratio: T,
    step_high: T,
    step_low: T,
}

impl<T: Compensated> StepWeights<T> {
    /// Multiply two canonical pairs (`|high| >> |low|`).
    #[inline(always)]
    pub fn mul_pair((ah, al): (T, T), (bh, bl): (T, T)) -> (T, T) {
        let (ph, pl) = T::two_prod(ah, bh);
        let err = T::mul_add(ah, bl, T::mul_add(al, bh, pl));
        fast_two_sum(ph, err)
    }

    /// Add a positive single word to a non-negative canonical pair.
    #[inline(always)]
    pub fn add_nonneg((ah, al): (T, T), b: T) -> (T, T) {
        let (s, e) = T::two_sum(ah, b);
        fast_two_sum(s, al + e)
    }

    /// Form the two-word step ratio anchored at whichever side carries the
    /// larger weight so rounding errors stay bounded by the spread and never
    /// lose the normalisation remainder.
    #[inline(always)]
    pub fn new(
        (old_high, old_low): (T, T),
        new: T,
        (total_high, total_low): (T, T),
        inv_total: T,
        old_ratio: T,
        new_ratio: T,
        anchor_value: bool,
    ) -> Self {
        let (w_hi, w_lo, r) = if anchor_value {
            (old_high, old_low, old_ratio)
        } else {
            (new, T::default(), new_ratio)
        };
        let rem = T::mul_add(-r, total_low, T::mul_add(-r, total_high, w_hi) + w_lo);
        let r_lo = rem * inv_total;
        let (step_high, step_low) = if anchor_value { (-r, -r_lo) } else { (r, r_lo) };
        Self {
            anchor_value,
            old_ratio,
            step_high,
            step_low,
        }
    }
}

/// A sample or weighted mean with its rounding residual. Use it in the same
/// binary units as the sample. The caller can retry in normalized units if the
/// sum or deviation powers leave their usable range.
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
        Self {
            high: value,
            low: T::default(),
        }
    }

    /// Convert both words into a wider representation without rounding.
    #[inline(always)]
    pub fn map<U>(self, mut f: impl FnMut(T) -> U) -> Center<U> {
        Center {
            high: f(self.high),
            low: f(self.low),
        }
    }
}

impl<T: Copy> Center<T> {
    /// Rounded mean word.
    #[inline(always)]
    pub fn high(self) -> T {
        self.high
    }

    /// Rounding residual word of the mean.
    #[inline(always)]
    pub fn low(self) -> T {
        self.low
    }
}

impl<T: Copy + Sub<Output = T>> Center<T> {
    #[inline(always)]
    pub fn deviation(self, value: T) -> T {
        (value - self.high) - self.low
    }
}

impl<T: Compensated> Center<T> {
    /// Keep the exact difference `value - self.high == diff + err` alongside
    /// the rounded deviation `value - (self.high + self.low)`.
    #[inline(always)]
    pub fn exact_deviation(self, value: T) -> ExactDeviation<T> {
        let (diff, err) = T::two_diff(value, self.high);
        ExactDeviation {
            diff,
            err,
            rounded: diff + (err - self.low),
        }
    }

    /// Advance a two-word weighted centre toward `value` from its unrounded
    /// deviation and two-word step ratio, preserving subtraction, product and
    /// normalisation remainders until the final two-word reduction.
    #[inline(always)]
    pub fn weighted_step(self, value: T, delta: ExactDeviation<T>, step: StepWeights<T>) -> Self {
        let anchor = if step.anchor_value { value } else { self.high };
        let (prod_high, prod_low) = T::two_prod(step.step_high, delta.diff);
        let (sum_high, sum_err) = T::two_sum(anchor, prod_high);
        let prod_tail = T::mul_add(step.step_low, delta.diff, prod_low);
        let rem_tail = T::mul_add(step.step_high, delta.err, step.old_ratio * self.low);
        let (high, low) = T::two_sum(sum_high, (sum_err + prod_tail) + rem_tail);
        Self { high, low }
    }
}

impl Center {
    /// Preserve both words of the quotient of a sum by its sample count.
    #[inline(always)]
    pub fn from_sum((high, low): (f64, f64), count: f64) -> Self {
        let rounded = mean_of_words((high, low), count);
        let residual = (-rounded).mul_add(count, high) + low;
        Self {
            high: rounded,
            low: residual * (1.0 / count),
        }
    }

    /// Build the center from a sample in source order. Use the complete
    /// expansion if the ordinary accumulator cannot hold the sum in two words.
    #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
    pub fn of(values: impl Iterator<Item = f64> + Clone) -> Self {
        ordinary(Self::try_of(values, None))
    }

    #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
    pub(crate) fn try_of(
        values: impl Iterator<Item = f64> + Clone,
        budget: Option<&SpillBudget>,
    ) -> Result<Self, SpillExhausted> {
        let [center] = Self::try_of_rows(values.map(|value| [value]), budget)?;
        Ok(center)
    }

    /// Compute centers over the same rows in one pass, as in pairwise moments.
    #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
    pub(crate) fn try_of_rows<const N: usize>(
        rows: impl Iterator<Item = [f64; N]> + Clone,
        budget: Option<&SpillBudget>,
    ) -> Result<[Self; N], SpillExhausted> {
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
        let mut centers = [Self::default(); N];
        for (column, center) in centers.iter_mut().enumerate() {
            let (high, low, exact) = sums[column];
            let words = if exact {
                two_sum(high, low)
            } else {
                sum_words(rows.clone().map(|row| row[column]), budget)?
            };
            *center = Self::from_sum(words, count as f64);
        }
        Ok(centers)
    }

    /// Sum the second and third deviation powers and the absolute cube sum
    /// used to detect third-moment cancellation.
    #[inline(always)]
    pub fn third_powers(self, values: impl Iterator<Item = f64>) -> (f64, f64, f64) {
        let (mut second, mut third, mut magnitude) = (0.0, 0.0, 0.0);
        for value in values {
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
    pub fn fourth_powers(self, values: impl Iterator<Item = f64>) -> (f64, f64) {
        let (mut second, mut fourth) = (0.0, 0.0);
        for value in values {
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
fn sum_words(
    values: impl Iterator<Item = f64>,
    budget: Option<&SpillBudget>,
) -> Result<(f64, f64), SpillExhausted> {
    let mut sum = ExactExpansion::with_budget(budget);
    for value in values {
        sum.try_add(value)?;
    }
    let (high, low, _) = sum.try_csum_words()?;
    Ok((high, low))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_step_keeps_small_term_across_both_anchor_branches() {
        let jump = 2.0_f64.powi(54);
        for (alpha, expected_dx2) in [(0.5_f64, -0.5_f64), (0.25_f64, -0.75_f64)] {
            let decay = two_sum(1.0, -alpha);
            let old = StepWeights::mul_pair((1.0, 0.0), decay);
            let total = StepWeights::add_nonneg(old, alpha);
            let inv = 1.0 / total.0;
            let step = StepWeights::new(
                old,
                alpha,
                total,
                inv,
                old.0 * inv,
                alpha * inv,
                old.0 <= alpha,
            );
            let c0 = Center::exact(1.0);
            let d1 = c0.exact_deviation(jump);
            let c1 = c0.weighted_step(jump, d1, step);
            let d2 = c1.exact_deviation(alpha * jump);
            assert_eq!(d2.value(), expected_dx2);
        }
    }

    #[test]
    fn center_of_rows_powers_and_map_preserve_exact_residuals() {
        let [cx, cy] = Center::try_of_rows([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]].into_iter(), None).unwrap();
        assert_eq!((cx.high(), cx.low()), (2.0, 0.0));
        assert_eq!(cy.deviation(30.0), 10.0);
        let mapped = cx.map(|v| v * 2.0);
        assert_eq!((mapped.high(), mapped.low()), (4.0, 0.0));

        // Force exact expansion fallback (`sum_words`) when compensated_add loses exactness.
        let wide_gap = [1e40, 1e20, 1.0, -1e40, -1e20, 0.0, 0.0, 0.0];
        let c = Center::of(wide_gap.iter().copied());
        assert_eq!(c.high(), 0.125);
        assert_eq!(c.low(), 0.0);
        let (s2, s3, m3) = Center::of([1.0, 2.0, 6.0].into_iter()).third_powers([1.0, 2.0, 6.0].into_iter());
        assert!((s2 - 14.0).abs() < 1e-12 && (s3 - 18.0).abs() < 1e-12 && m3 >= s3.abs());
        let (f2, f4) = Center::of([1.0, 2.0, 3.0].into_iter()).fourth_powers([1.0, 2.0, 3.0].into_iter());
        assert!((f2 - 2.0).abs() < 1e-12 && (f4 - 2.0).abs() < 1e-12);
    }
}
