//! Paired windows carry removable first and product sums, including the
//! product rounding errors and their exponents. Whole columns and windows
//! use the same covariance and correlation trust checks.

use super::{moments::DIRECT_ROWS, win_start};
use crate::missing::is_missing;
use volas_numeric::moments;
use volas_numeric::window::{PairStatistic, SlidingPairSums};

#[inline(always)]
fn present((x, y): (f64, f64)) -> bool {
    !is_missing(x) && !is_missing(y)
}

volas_numeric::fma_dispatch! {
#[allow(clippy::too_many_arguments)]
fn direct_at(
    x: &[f64],
    y: &[f64],
    start: usize,
    i: usize,
    minimum: usize,
    statistic: PairStatistic,
    present_rows: &mut Vec<(f64, f64)>,
    normalized: &mut Vec<(f64, f64)>,
) -> f64 {
    #[cfg(test)]
    super::tests::count_statistic_work(i + 1 - start);
    present_rows.clear();
    present_rows.extend(
        x[start..=i].iter().copied().zip(y[start..=i].iter().copied()).filter(|&row| present(row)),
    );
    let n = present_rows.len();
    let rows = present_rows.iter().copied();
    if n < minimum {
        return f64::NAN;
    }
    match statistic {
        PairStatistic::Covariance(ddof) => {
            let sum = moments::deviation_products(rows.clone());
            moments::covariance_from(sum, n - ddof, false, || {
                moments::recover_covariance_with_scratch(rows, n, n - ddof, normalized)
            })
        }
        PairStatistic::Correlation => {
            let sums = moments::deviation_sums(rows.clone());
            moments::correlation_from(sums, false, || {
                moments::recover_correlation_with_scratch(rows, n, normalized)
            })
        }
    }
}
}

pub(super) fn slide(
    x: &[f64],
    y: &[f64],
    window: usize,
    minimum: usize,
    statistic: PairStatistic,
) -> Vec<f64> {
    slide_into(
        x, y, window, minimum, statistic, Vec::with_capacity(x.len()), Vec::new(), Vec::new(),
    )
}

pub(super) fn recovery_bytes(rows: usize, window: usize) -> u128 {
    // The present pairs and the normalized recovery pairs may both be live.
    2 * rows.min(window) as u128 * size_of::<(f64, f64)>() as u128
}

#[allow(clippy::too_many_arguments)]
pub(super) fn slide_into(
    x: &[f64],
    y: &[f64],
    window: usize,
    minimum: usize,
    statistic: PairStatistic,
    mut out: Vec<f64>,
    mut present_rows: Vec<(f64, f64)>,
    mut normalized: Vec<(f64, f64)>,
) -> Vec<f64> {
    let minimum = statistic.minimum(minimum);
    if window.min(x.len()) <= DIRECT_ROWS {
        out.extend((0..x.len()).map(|i| {
            direct_at(x, y, win_start(i, window), i, minimum, statistic, &mut present_rows, &mut normalized)
        }));
        return out;
    }
    let correlation = matches!(statistic, PairStatistic::Correlation);
    let mut state = SlidingPairSums::default();
    out.extend((0..x.len()).map(|i| {
        if i >= window {
            state.update((x[i - window], y[i - window]), false, correlation);
        }
        state.update((x[i], y[i]), true, correlation);
        if state.count() < minimum {
            return f64::NAN;
        }
        let start = win_start(i, window);
        if i - start < DIRECT_ROWS || !state.can_slide() {
            return direct_at(x, y, start, i, minimum, statistic, &mut present_rows, &mut normalized);
        }
        state.read(statistic)
    }));
    out
}
