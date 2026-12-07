//! Exact removable power sums for third and fourth central moments. Reading
//! the centered polynomial is an exact rebase around the present sample's
//! own mean. An expired outlier cannot affect the summary of later windows.

use super::{is_constant, win_start, window_center};
use crate::missing::is_missing;
use volas_numeric::moments;
use volas_numeric::window::{read_kurt, SlidingPowerSums};

/// Two passes over a bounded sample keep the reference rounding and avoid
/// building expansions for small windows. This also bounds warm-up work.
pub(super) const DIRECT_ROWS: usize = 256;

fn direct<const KURTOSIS: bool>(
    rows: &[f64], present: &mut Vec<f64>, normalized: &mut Vec<f64>, minimum: usize,
) -> f64 {
    #[cfg(test)]
    super::tests::count_statistic_work(rows.len());
    if crate::missing::any_missing(rows) {
        present.clear();
        present.extend(rows.iter().copied().filter(|&x| !is_missing(x)));
        return direct_present::<KURTOSIS>(present, normalized, minimum);
    }
    direct_present::<KURTOSIS>(rows, normalized, minimum)
}

fn direct_present<const KURTOSIS: bool>(
    rows: &[f64], normalized: &mut Vec<f64>, minimum: usize,
) -> f64 {
    if rows.len() < minimum {
        return f64::NAN;
    }
    if !KURTOSIS {
        return moments::skew_present_with_scratch(rows, normalized);
    }
    if is_constant(rows) {
        return -3.0;
    }
    let n = rows.len() as f64;
    let powers = |b: &[f64]| {
        let (m2, higher) = window_center(b).fourth_powers(b);
        (m2 / n, higher / n)
    };
    let read = |m2, higher| read_kurt(n, m2, higher);
    moments::scale_free(rows, powers, read, || recover_kurt_direct(rows, normalized, powers, read))
}

/// Read the fourth moments again from the rows scaled into the reusable buffer.
#[cold]
#[inline(never)]
fn recover_kurt_direct(
    rows: &[f64], normalized: &mut Vec<f64>,
    powers: impl Fn(&[f64]) -> (f64, f64), read: impl Fn(f64, f64) -> f64,
) -> f64 {
    normalized.clear();
    normalized.extend_from_slice(rows);
    moments::scale_in_place(normalized);
    let (m2, higher) = powers(normalized);
    read(m2, higher)
}

pub(super) fn slide<const KURTOSIS: bool>(data: &[f64], window: usize, minimum: usize) -> Vec<f64> {
    slide_into::<KURTOSIS>(
        data, window, minimum, Vec::with_capacity(data.len()), Vec::new(), Vec::new(),
    )
}

pub(super) fn slide_into<const KURTOSIS: bool>(
    data: &[f64],
    window: usize,
    minimum: usize,
    mut out: Vec<f64>,
    mut present: Vec<f64>,
    mut normalized: Vec<f64>,
) -> Vec<f64> {
    let minimum = minimum.max(if KURTOSIS { 4 } else { 3 });
    if window.min(data.len()) <= DIRECT_ROWS {
        out.extend((0..data.len()).map(|i| {
            direct::<KURTOSIS>(&data[win_start(i, window)..=i], &mut present, &mut normalized, minimum)
        }));
        return out;
    }

    let mut sums = SlidingPowerSums::default();
    out.extend((0..data.len()).map(|i| {
        if i >= window {
            sums.update::<KURTOSIS>(data[i - window], false);
        }
        sums.update::<KURTOSIS>(data[i], true);
        if sums.count() < minimum {
            return f64::NAN;
        }
        let start = win_start(i, window);
        if i - start < DIRECT_ROWS || !sums.can_slide::<KURTOSIS>() {
            return direct::<KURTOSIS>(&data[start..=i], &mut present, &mut normalized, minimum);
        }
        sums.read::<KURTOSIS>()
    }));
    out
}
