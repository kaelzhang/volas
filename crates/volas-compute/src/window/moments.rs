//! Exact removable power sums for third and fourth central moments. Reading
//! the centered polynomial is an exact rebase around the present sample's
//! own mean. An expired outlier cannot affect the summary of later windows.

use super::{is_constant, range, win_start, window_mean};
use crate::missing::is_missing;
use volas_core::float::{shift, Wide, WideSum};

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
        let mut mean_squared = WideSum::default();
        mean_squared.add_product(&self.p1, &self.p1, 1.0);
        let second = self.p2.scaled(n);
        let mut centered = second.clone();
        centered.add_scaled(&mean_squared, -1.0);
        let variance = centered.mean(self.n).div(Wide::of(n));
        if variance.is_zero() {
            return if KURTOSIS { -3.0 } else { 0.0 };
        }

        // Form the polynomial in n and the raw sums. No rounded mean appears
        // in the differences, including at adjacent floating-point levels.
        let third = self.p3.scaled(n).scaled(n);
        let (higher, degree) = if KURTOSIS {
            let mut inner = second.scaled(6.0);
            inner.add_scaled(&mean_squared, -3.0);
            let mut middle = third.scaled(4.0);
            middle.add_product(&self.p1, &inner, -1.0);
            let mut fourth = self.p4.scaled(n).scaled(n).scaled(n);
            fourth.add_product(&self.p1, &middle, -1.0);
            (
                fourth
                    .mean(self.n)
                    .div(Wide::of(n))
                    .div(Wide::of(n))
                    .div(Wide::of(n)),
                4,
            )
        } else {
            let mut inner = second.scaled(3.0);
            inner.add_scaled(&mean_squared, -2.0);
            let mut third = third;
            third.add_product(&self.p1, &inner, -1.0);
            (third.mean(self.n).div(Wide::of(n)).div(Wide::of(n)), 3)
        };

        // Evaluate the usual statistic in units chosen by the variance.
        // Every window uses its own scale, independent of outside rows.
        let [v, exponent] = variance.words();
        let exponent = exponent as i32;
        let scale = exponent.div_euclid(2);
        let [h, h_power] = higher.words();
        let m2 = shift(v, exponent.rem_euclid(2));
        let higher = shift(h, h_power as i32 - scale * degree);
        read::<KURTOSIS>(n, m2, higher)
    }
}

fn read<const KURTOSIS: bool>(n: f64, m2: f64, higher: f64) -> f64 {
    if KURTOSIS {
        ((n + 1.0) * higher / (m2 * m2) - 3.0 * (n - 1.0)) * (n - 1.0) / ((n - 2.0) * (n - 3.0))
    } else {
        (n * (n - 1.0)).sqrt() / (n - 2.0) * higher / m2.powf(1.5)
    }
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
    range::scale_free(
        rows,
        window_mean(rows),
        |b, m| {
            let m2 = b.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n;
            let higher = b
                .iter()
                .map(|x| (x - m).powi(if KURTOSIS { 4 } else { 3 }))
                .sum::<f64>()
                / n;
            (m2, higher)
        },
        |m2, higher| read::<KURTOSIS>(n, m2, higher),
    )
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
            if i - start < DIRECT_ROWS {
                return direct::<KURTOSIS>(&data[start..=i], &mut present, minimum);
            }
            sums.read::<KURTOSIS>()
        })
        .collect()
}
