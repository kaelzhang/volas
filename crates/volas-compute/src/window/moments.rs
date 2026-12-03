//! Exact removable power sums for third and fourth central moments. Reading
//! the centered polynomial is an exact rebase around the present sample's
//! own mean. An expired outlier cannot affect the summary of later windows.

use super::{is_constant, range, win_start, window_center};
use crate::missing::is_missing;
use volas_core::float::{Wide, WideSum};

/// Two passes over a bounded sample keep the reference rounding and avoid
/// building expansions for small windows. This also bounds warm-up work.
pub(super) const DIRECT_ROWS: usize = 256;

#[derive(Default)]
struct PowerSums {
    n: usize,
    p1: WideSum,
    p2: WideSum,
    p3: WideSum,
    p4: WideSum,
}

impl PowerSums {
    fn update<const KURTOSIS: bool>(&mut self, x: f64, enter: bool) {
        #[cfg(test)]
        super::tests::count_work(1);
        if is_missing(x) {
            return;
        }
        self.n = if enter { self.n + 1 } else { self.n - 1 };
        let sign = if enter { 1.0 } else { -1.0 };
        let input = WideSum::of(x);
        let mut square = WideSum::default();
        square.add_product(&input, &input, 1.0);
        self.p1.add_scaled(&input, sign);
        self.p2.add_scaled(&square, sign);
        self.p3.add_product(&square, &input, sign);
        if KURTOSIS {
            self.p4.add_product(&square, &square, sign);
        }
    }

    fn read<const KURTOSIS: bool>(&self) -> f64 {
        let n = self.n as f64;
        let mean_squared = self.sum_squared();
        #[cfg(test)]
        super::tests::count_work(
            self.p1.word_count() * self.p1.word_count() * mean_squared.word_count().max(1),
        );
        let second = self.p2.scaled(n);
        let mut centered = second.clone();
        centered.add_scaled(&mean_squared, -1.0);
        let variance = centered.mean(self.n).div(Wide::of(n));
        if variance.is_zero() {
            return if KURTOSIS { -3.0 } else { 0.0 };
        }

        // Form the polynomial in n and the raw sums. No rounded mean appears
        // in the differences, including at adjacent floating-point levels.
        let (centered_higher, degree) = if KURTOSIS {
            let mut inner = second.scaled(6.0);
            inner.add_scaled(&mean_squared, -3.0);
            let mut middle = self.p3.scaled(n).scaled(n).scaled(4.0);
            middle.add_product(&self.p1, &inner, -1.0);
            #[cfg(test)]
            super::tests::count_work(
                self.p1.word_count() * inner.word_count() * middle.word_count().max(1),
            );
            let mut fourth = self.p4.scaled(n).scaled(n).scaled(n);
            fourth.add_product(&self.p1, &middle, -1.0);
            #[cfg(test)]
            super::tests::count_work(
                self.p1.word_count() * middle.word_count() * fourth.word_count().max(1),
            );
            (fourth, 4)
        } else {
            (self.centered_cube(&second, &mean_squared), 3)
        };
        let count = Wide::of(n);
        let higher = centered_higher.mean(self.n).div(count).div(count);
        let higher = if KURTOSIS { higher.div(count) } else { higher };

        // Evaluate the usual statistic in units chosen by the variance.
        // Every window uses its own scale, independent of outside rows.
        let (v, exponent) = variance.parts();
        let scale = exponent.div_euclid(2);
        let m2 = if exponent & 1 == 0 { v } else { v * 2.0 };
        let scaled_higher = higher.at(scale * i64::from(degree));
        let value = read::<KURTOSIS>(n, m2, scaled_higher);
        if !KURTOSIS && !value.is_normal() && !higher.is_zero() {
            return read_exact_skew(centered_higher, n, m2, Wide::new(1.0, scale as i32));
        }
        value
    }

    #[inline(always)]
    fn can_slide<const KURTOSIS: bool>(&self) -> bool {
        // Degree-4 centering forms p1^4: with |p1| <= 3, every intermediate
        // product has at most C(3 + 3, 4) = 15 <= INLINE_WORDS terms.
        const FIRST_WORD_LIMIT: usize = 3;
        let mut max = self.p2.word_count().max(self.p3.word_count());
        if KURTOSIS {
            max = max.max(self.p4.word_count());
        }
        self.p1.word_count() <= FIRST_WORD_LIMIT && max <= WideSum::INLINE_WORDS
    }

    fn sum_squared(&self) -> WideSum {
        let mut square = WideSum::default();
        square.add_product(&self.p1, &self.p1, 1.0);
        square
    }

    /// n²·Σ(x³) − 3n·Σx·Σ(x²) + 2·(Σx)³, before any rounding.
    fn centered_cube(&self, second: &WideSum, sum_squared: &WideSum) -> WideSum {
        let n = self.n as f64;
        let mut inner = second.scaled(3.0);
        inner.add_scaled(sum_squared, -2.0);
        let mut third = self.p3.scaled(n).scaled(n);
        third.add_product(&self.p1, &inner, -1.0);
        #[cfg(test)]
        super::tests::count_work(
            self.p1.word_count() * inner.word_count() * third.word_count().max(1),
        );
        third
    }
}

fn read<const KURTOSIS: bool>(n: f64, m2: f64, higher: f64) -> f64 {
    if KURTOSIS {
        ((n + 1.0) * higher / (m2 * m2) - 3.0 * (n - 1.0)) * (n - 1.0) / ((n - 2.0) * (n - 3.0))
    } else {
        skew_correction(n) * higher / m2.powf(1.5)
    }
}

fn skew_correction(n: f64) -> f64 {
    (n * (n - 1.0)).sqrt() / (n - 2.0)
}

/// Round a subnormal asymmetry only after the variance and bias correction.
#[cold]
#[inline(never)]
fn read_exact_skew(cube: WideSum, n: f64, m2: f64, scale: Wide) -> f64 {
    let divisor = Wide::of(m2.powf(1.5) * n * n * n / skew_correction(n))
        .mul(scale).mul(scale).mul(scale);
    cube.divided_by(divisor)
}

fn direct<const KURTOSIS: bool>(rows: &[f64], present: &mut Vec<f64>, minimum: usize) -> f64 {
    #[cfg(test)]
    super::tests::count_work(rows.len());
    if crate::missing::any_missing(rows) {
        present.clear();
        present.extend(rows.iter().copied().filter(|&x| !is_missing(x)));
        return direct_present::<KURTOSIS>(present, minimum);
    }
    direct_present::<KURTOSIS>(rows, minimum)
}

fn direct_present<const KURTOSIS: bool>(rows: &[f64], minimum: usize) -> f64 {
    if rows.len() < minimum {
        return f64::NAN;
    }
    if is_constant(rows) {
        return if KURTOSIS { -3.0 } else { 0.0 };
    }
    let n = rows.len() as f64;
    let moments = |b: &[f64]| {
        let (m2, higher) = window_center(b).powers::<KURTOSIS>(b);
        (m2 / n, higher / n)
    };
    let read = |m2, higher| read::<KURTOSIS>(n, m2, higher);
    range::scale_free(rows, moments, read, || {
        recover_direct::<KURTOSIS>(rows, moments, read)
    })
}

#[cold]
#[inline(never)]
fn recover_direct<const KURTOSIS: bool>(
    rows: &[f64], moments: impl Fn(&[f64]) -> (f64, f64), read: impl Fn(f64, f64) -> f64,
) -> f64 {
    let (scaled, scale) = crate::range::scaled(rows.iter().copied());
    let (m2, higher) = moments(&scaled);
    if m2 <= 0.0 {
        return f64::NAN;
    }
    if KURTOSIS || higher.is_normal() || crate::range::scaling_preserves_rows(rows, &scaled, scale) {
        return read(m2, higher);
    }

    // Lossy scaling can erase the terms left after the large cubes cancel.
    let n = rows.len() as f64;
    let mut sums = PowerSums::default();
    for &row in rows {
        sums.update::<false>(row, true);
    }
    let cube = sums.centered_cube(&sums.p2.scaled(n), &sums.sum_squared());
    read_exact_skew(cube, n, m2, Wide::of(scale))
}

pub(super) fn slide<const KURTOSIS: bool>(data: &[f64], window: usize, minimum: usize) -> Vec<f64> {
    let minimum = minimum.max(if KURTOSIS { 4 } else { 3 });
    let mut present = Vec::new();
    if window.min(data.len()) <= DIRECT_ROWS {
        return (0..data.len())
            .map(|i| direct::<KURTOSIS>(&data[win_start(i, window)..=i], &mut present, minimum))
            .collect();
    }

    let mut sums = PowerSums::default();
    (0..data.len())
        .map(|i| {
            if i >= window {
                sums.update::<KURTOSIS>(data[i - window], false);
            }
            sums.update::<KURTOSIS>(data[i], true);
            if sums.n < minimum {
                return f64::NAN;
            }
            let start = win_start(i, window);
            if i - start < DIRECT_ROWS || !sums.can_slide::<KURTOSIS>() {
                return direct::<KURTOSIS>(&data[start..=i], &mut present, minimum);
            }
            sums.read::<KURTOSIS>()
        })
        .collect()
}
