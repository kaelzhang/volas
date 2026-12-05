//! Exact removable power sums for central moments.

use crate::wide::{Wide, WideSum};
use super::charge_statistic;

/// Removable, compressed first through fourth power sums of finite samples.
#[derive(Default)]
pub struct SlidingPowerSums {
    n: usize,
    p1: WideSum,
    p2: WideSum,
    p3: WideSum,
    p4: WideSum,
}

impl SlidingPowerSums {
    pub fn update<const KURTOSIS: bool>(&mut self, x: f64, enter: bool) {
        charge_statistic(1);
        if !x.is_finite() {
            return;
        }
        self.n = if enter { self.n + 1 } else { self.n - 1 };
        let sign = if enter { 1.0 } else { -1.0 };
        let input = WideSum::of(x);
        let mut square = WideSum::default();
        square.add_product(&input, &input, 1.0);
        self.p1.add_bounded(Wide::of(sign * x));
        self.p2.add_signed_sum(&square, sign);
        self.p3.add_product_bounded(&square, &input, sign);
        if KURTOSIS {
            self.p4.add_product_bounded(&square, &square, sign);
        }
    }

    pub fn read<const KURTOSIS: bool>(&self) -> f64 {
        let n = self.n as f64;
        let mean_squared = self.sum_squared();
        charge_statistic(
            self.p1.word_count() * self.p1.word_count() * mean_squared.word_count().max(1),
        );
        let second = self.p2.scaled(n);
        let mut centered = second.clone();
        centered.add_scaled(&mean_squared, -1.0);
        let variance = centered.mean(self.n) / Wide::of(n);
        if variance.is_zero() {
            return if KURTOSIS { -3.0 } else { 0.0 };
        }

        // Form the polynomial in n and the raw sums. No rounded mean appears
        // in the differences, including at adjacent floating-point levels.
        if !KURTOSIS {
            let cube = self.p3.centered_cube(&self.p1, &second, &mean_squared, n);
                charge_statistic(
                self.p1.word_count()
                    * second.word_count().max(mean_squared.word_count()).max(1)
                    * cube.word_count().max(1),
            );
            return crate::moments::read_wide_skew(variance, cube, self.n);
        }

        let mut inner = second.scaled(6.0);
        inner.add_scaled(&mean_squared, -3.0);
        let mut middle = self.p3.scaled(n).scaled(n).scaled(4.0);
        middle.add_product(&self.p1, &inner, -1.0);
        charge_statistic(
            self.p1.word_count() * inner.word_count() * middle.word_count().max(1),
        );
        let mut fourth = self.p4.scaled(n).scaled(n).scaled(n);
        fourth.add_product(&self.p1, &middle, -1.0);
        charge_statistic(
            self.p1.word_count() * middle.word_count() * fourth.word_count().max(1),
        );
        let count = Wide::of(n);
        let higher = fourth.mean(self.n) / count / count / count;

        // Evaluate the usual statistic in units chosen by the variance.
        // Every window uses its own scale, independent of outside rows.
        let (v, exponent) = variance.parts();
        let scale = exponent.div_euclid(2);
        let m2 = if exponent & 1 == 0 { v } else { v * 2.0 };
        read_kurt(n, m2, higher.at(scale * 4))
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

    fn sum_squared(&self) -> WideSum {
        let mut square = WideSum::default();
        square.add_product(&self.p1, &self.p1, 1.0);
        square
    }
}

pub fn read_kurt(n: f64, m2: f64, higher: f64) -> f64 {
    ((n + 1.0) * higher / (m2 * m2) - 3.0 * (n - 1.0)) * (n - 1.0) / ((n - 2.0) * (n - 3.0))
}

