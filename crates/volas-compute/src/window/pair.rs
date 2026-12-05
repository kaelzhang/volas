//! Paired windows carry removable first and product sums, including the
//! product rounding errors and their exponents. Whole columns and windows
//! use the same covariance and correlation trust checks.

use super::{moments::DIRECT_ROWS, win_start};
use crate::missing::is_missing;
use volas_numeric::window::{PairStatistic, SlidingPairSums};
use volas_numeric::moments;

#[inline(always)]
fn present((x, y): (f64, f64)) -> bool {
    !is_missing(x) && !is_missing(y)
}

volas_numeric::fma_dispatch! {
fn direct_at(
    x: &[f64],
    y: &[f64],
    start: usize,
    i: usize,
    minimum: usize,
    statistic: PairStatistic,
    present_rows: &mut Vec<(f64, f64)>,
) -> f64 {
    #[cfg(test)]
    super::tests::count_statistic_work(i + 1 - start);
    present_rows.clear();
    present_rows.extend(
        x[start..=i]
            .iter()
            .copied()
            .zip(y[start..=i].iter().copied())
            .filter(|&row| present(row)),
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
                moments::recover_covariance(rows, n, n - ddof)
            })
        }
        PairStatistic::Correlation => {
            let sums = moments::deviation_sums(rows.clone());
            moments::correlation_from(sums, false, || moments::recover_correlation(rows, n))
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
    let minimum = statistic.minimum(minimum);
    let mut present_rows = Vec::new();
    if window.min(x.len()) <= DIRECT_ROWS {
        return (0..x.len())
            .map(|i| {
                direct_at(
                    x,
                    y,
                    win_start(i, window),
                    i,
                    minimum,
                    statistic,
                    &mut present_rows,
                )
            })
            .collect();
    }
    let correlation = matches!(statistic, PairStatistic::Correlation);
    let mut state = SlidingPairSums::default();
    (0..x.len())
        .map(|i| {
            if i >= window {
                state.update((x[i - window], y[i - window]), false, correlation);
            }
            state.update((x[i], y[i]), true, correlation);
            if state.count() < minimum {
                return f64::NAN;
            }
            let start = win_start(i, window);
            if i - start < DIRECT_ROWS || !state.can_slide() {
                return direct_at(
                    x,
                    y,
                    start,
                    i,
                    minimum,
                    statistic,
                    &mut present_rows,
                );
            }
            state.read(statistic)
        })
        .collect()
}
