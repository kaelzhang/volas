//! Exact removable power sums for third and fourth central moments. Reading
//! the centered polynomial is an exact rebase around the present sample's
//! own mean. An expired outlier cannot affect the summary of later windows.

use super::{is_constant, win_start, window_center};
use crate::missing::is_missing;
use volas_numeric::window::{read_kurt, SlidingPowerSums};

/// Two passes over a bounded sample keep the reference rounding and avoid
/// building expansions for small windows. This also bounds warm-up work.
pub(super) const DIRECT_ROWS: usize = 256;

fn direct<const KURTOSIS: bool>(rows: &[f64], present: &mut Vec<f64>, minimum: usize) -> f64 {
    #[cfg(test)]
    super::tests::count_statistic_work(rows.len());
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
    if !KURTOSIS {
        return volas_numeric::moments::skew_present(rows);
    }
    if is_constant(rows) {
        return -3.0;
    }
    let n = rows.len() as f64;
    let moments = |b: &[f64]| {
        let (m2, higher) = window_center(b).fourth_powers(b);
        (m2 / n, higher / n)
    };
    let read = |m2, higher| read_kurt(n, m2, higher);
    volas_numeric::moments::scale_free(rows, moments, read, || {
        recover_kurt_direct(rows, moments, read)
    })
}

#[cold]
#[inline(never)]
fn recover_kurt_direct(
    rows: &[f64], moments: impl Fn(&[f64]) -> (f64, f64), read: impl Fn(f64, f64) -> f64,
) -> f64 {
    let (scaled, _) = volas_numeric::moments::scaled(rows.iter().copied());
    let (m2, higher) = moments(&scaled);
    read(m2, higher)
}

pub(super) fn slide<const KURTOSIS: bool>(data: &[f64], window: usize, minimum: usize) -> Vec<f64> {
    let minimum = minimum.max(if KURTOSIS { 4 } else { 3 });
    let mut present = Vec::new();
    if window.min(data.len()) <= DIRECT_ROWS {
        return (0..data.len())
            .map(|i| direct::<KURTOSIS>(&data[win_start(i, window)..=i], &mut present, minimum))
            .collect();
    }

    let mut sums = SlidingPowerSums::default();
    (0..data.len())
        .map(|i| {
            if i >= window {
                sums.update::<KURTOSIS>(data[i - window], false);
            }
            sums.update::<KURTOSIS>(data[i], true);
            if sums.count() < minimum {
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
