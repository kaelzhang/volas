//! Exact removable power sums for central moments.

use crate::wide::{Wide, WideExpansion, WideSum};
use crate::partials::ordinary;
use crate::{SpillBudget, SpillExhausted};
use super::charge_statistic;

/// Removable, compressed first through fourth power sums of finite samples.
pub type SlidingPowerSums = SlidingPowerState<'static>;

/// Power sums with optional request-owned spill storage.
#[derive(Default)]
pub struct SlidingPowerState<'a> {
    n: usize,
    p1: WideExpansion<'a>,
    p2: WideExpansion<'a>,
    p3: WideExpansion<'a>,
    p4: WideExpansion<'a>,
}

impl SlidingPowerSums {
    pub fn update<const KURTOSIS: bool>(&mut self, x: f64, enter: bool) {
        ordinary(self.try_update::<KURTOSIS>(x, enter))
    }

    pub fn read<const KURTOSIS: bool>(&self) -> f64 {
        ordinary(self.try_read::<KURTOSIS>())
    }
}

impl<'a> SlidingPowerState<'a> {
    pub fn with_budget(budget: Option<&'a SpillBudget>) -> Self {
        let empty = || WideExpansion::with_budget(budget);
        Self { n: 0, p1: empty(), p2: empty(), p3: empty(), p4: empty() }
    }

    pub fn try_update<const KURTOSIS: bool>(&mut self, x: f64, enter: bool) -> Result<(), SpillExhausted> {
        charge_statistic(1);
        if !x.is_finite() {
            return Ok(());
        }
        self.n = if enter { self.n + 1 } else { self.n - 1 };
        let sign = if enter { 1.0 } else { -1.0 };
        let mut input = WideExpansion::with_budget(self.p1.budget());
        input.try_add_f64(x)?;
        let mut square = WideExpansion::with_budget(self.p1.budget());
        square.try_add_product(&input, &input, 1.0)?;
        self.p1.try_add_bounded(Wide::of(sign * x))?;
        self.p2.try_add_signed_sum(&square, sign)?;
        self.p3.try_add_product_bounded(&square, &input, sign)?;
        if KURTOSIS {
            self.p4.try_add_product_bounded(&square, &square, sign)?;
        }
        Ok(())
    }

    pub fn try_read<const KURTOSIS: bool>(&self) -> Result<f64, SpillExhausted> {
        let n = self.n as f64;
        let mean_squared = self.sum_squared()?;
        charge_statistic(
            self.p1.word_count() * self.p1.word_count() * mean_squared.word_count().max(1),
        );
        let second = self.p2.try_scaled(n)?;
        let mut centered = second.try_clone()?;
        centered.try_add_scaled(&mean_squared, -1.0)?;
        let variance = centered.try_mean(self.n)? / Wide::of(n);
        if variance.is_zero() {
            return Ok(if KURTOSIS { -3.0 } else { 0.0 });
        }

        // Form the polynomial in n and the raw sums. No rounded mean appears
        // in the differences, including at adjacent floating-point levels.
        if !KURTOSIS {
            let cube = self.p3.try_centered_cube(&self.p1, &second, &mean_squared, n)?;
            charge_statistic(
                self.p1.word_count()
                    * second.word_count().max(mean_squared.word_count()).max(1)
                    * cube.word_count().max(1),
            );
            return crate::moments::try_read_wide_skew(variance, cube, self.n);
        }

        let mut inner = second.try_scaled(6.0)?;
        inner.try_add_scaled(&mean_squared, -3.0)?;
        let mut middle = self.p3.try_scaled(n)?.try_scaled(n)?.try_scaled(4.0)?;
        middle.try_add_product(&self.p1, &inner, -1.0)?;
        charge_statistic(
            self.p1.word_count() * inner.word_count() * middle.word_count().max(1),
        );
        let mut fourth = self.p4.try_scaled(n)?.try_scaled(n)?.try_scaled(n)?;
        fourth.try_add_product(&self.p1, &middle, -1.0)?;
        charge_statistic(
            self.p1.word_count() * middle.word_count() * fourth.word_count().max(1),
        );
        let count = Wide::of(n);
        let higher = fourth.try_mean(self.n)? / count / count / count;

        // Evaluate the usual statistic in units chosen by the variance.
        // Every window uses its own scale, independent of outside rows.
        let (v, exponent) = variance.parts();
        let scale = exponent.div_euclid(2);
        let m2 = if exponent & 1 == 0 { v } else { v * 2.0 };
        Ok(read_kurt(n, m2, higher.at(scale * 4)))
    }

    #[inline(always)]
    pub fn can_slide<const KURTOSIS: bool>(&self) -> bool {
        // Degree-4 centering forms p1^4: with |p1| <= 3, every intermediate
        // product has at most C(3 + 3, 4) = 15 <= INLINE_WORDS terms.
        const FIRST_WORD_LIMIT: usize = 3;
        let mut max = self.p2.word_count().max(self.p3.word_count());
        if KURTOSIS {
            max = max.max(self.p4.word_count());
        }
        self.p1.word_count() <= FIRST_WORD_LIMIT && max <= WideSum::INLINE_WORDS
    }

    /// Number of finite rows in the current window.
    pub fn count(&self) -> usize { self.n }

    fn sum_squared(&self) -> Result<WideExpansion<'a>, SpillExhausted> {
        let mut square = WideExpansion::with_budget(self.p1.budget());
        square.try_add_product(&self.p1, &self.p1, 1.0)?;
        Ok(square)
    }
}

pub fn read_kurt(n: f64, m2: f64, higher: f64) -> f64 {
    ((n + 1.0) * higher / (m2 * m2) - 3.0 * (n - 1.0)) * (n - 1.0) / ((n - 2.0) * (n - 3.0))
}

