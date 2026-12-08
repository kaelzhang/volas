//! Paired windows carry removable first and product sums, including the
//! product rounding errors and their exponents. Whole columns and windows
//! use the same covariance and correlation trust checks.

use super::{moments::DIRECT_ROWS, win_start};
use crate::missing::is_nan;
use volas_numeric::moments;
use volas_numeric::{SpillBudget, SpillExhausted};
use volas_numeric::window::{PairStatistic, SlidingPairState};

#[inline(always)]
fn present((x, y): (f64, f64)) -> bool {
    !is_nan(x) && !is_nan(y)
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
    budget: Option<&SpillBudget>,
) -> Result<f64, SpillExhausted> {
    #[cfg(test)]
    super::tests::count_statistic_work(i + 1 - start);
    present_rows.clear();
    present_rows.extend(
        x[start..=i].iter().copied().zip(y[start..=i].iter().copied()).filter(|&row| present(row)),
    );
    direct_present(present_rows, minimum, statistic, normalized, budget)
}
}

volas_numeric::fma_dispatch! {
pub(super) fn direct_present(
    present_rows: &[(f64, f64)], minimum: usize, statistic: PairStatistic,
    normalized: &mut Vec<(f64, f64)>, budget: Option<&SpillBudget>,
) -> Result<f64, SpillExhausted> {
    let n = present_rows.len();
    let rows = present_rows.iter().copied();
    if n < minimum || rows.clone().any(|(x, y)| x.is_infinite() || y.is_infinite()) {
        return Ok(f64::NAN);
    }
    match statistic {
        PairStatistic::Covariance(ddof) => {
            let sum = moments::try_deviation_products(rows.clone(), budget)?;
            moments::try_covariance_from(sum, n - ddof, false, || {
                moments::try_recover_covariance_with_scratch(rows, n, n - ddof, normalized, budget)
            })
        }
        PairStatistic::Correlation => {
            let sums = moments::try_deviation_sums(rows.clone(), budget)?;
            moments::try_correlation_from(sums, false, || {
                moments::try_recover_correlation_with_scratch(rows, n, normalized, budget)
            })
        }
    }
}
}

#[cfg(test)]
pub(super) fn slide(
    x: &[f64],
    y: &[f64],
    window: usize,
    minimum: usize,
    statistic: PairStatistic,
) -> Vec<f64> {
    slide_into(
        x, y, window, minimum, statistic, Vec::with_capacity(x.len()), Vec::new(), Vec::new(), None,
    ).expect("ordinary window expansion can grow")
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
    budget: Option<&SpillBudget>,
) -> Result<Vec<f64>, SpillExhausted> {
    let minimum = statistic.minimum(minimum);
    let mut read_direct = |start, i| {
        direct_at(x, y, start, i, minimum, statistic, &mut present_rows, &mut normalized, budget)
    };
    if window.min(x.len()) <= DIRECT_ROWS {
        for i in 0..x.len() {
            out.push(read_direct(win_start(i, window), i)?);
        }
        return Ok(out);
    }
    let correlation = matches!(statistic, PairStatistic::Correlation);
    let mut state = SlidingPairState::with_budget(budget);
    for (i, &value) in x.iter().enumerate() {
        if i >= window {
            state.try_update((x[i - window], y[i - window]), false, correlation)?;
        }
        state.try_update((value, y[i]), true, correlation)?;
        let start = win_start(i, window);
        let value = if state.count() < minimum {
            f64::NAN
        } else if i - start < DIRECT_ROWS || !state.can_slide() {
            read_direct(start, i)?
        } else {
            state.try_read(statistic)?
        };
        out.push(value);
    }
    Ok(out)
}
