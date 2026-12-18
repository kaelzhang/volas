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
fn direct_at[const FINITE: bool]::[FINITE](
    x: &[f64],
    y: &[f64],
    start: usize,
    i: usize,
    minimum: usize,
    statistic: PairStatistic,
    present_rows: &mut [(f64, f64)],
    budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    let rows = x[start..=i].iter().copied().zip(y[start..=i].iter().copied());
    if FINITE {
        let n = rows.len();
        if n < minimum {
            return Ok(f64::NAN);
        }
        return direct_rows(rows, n, statistic, budget);
    }
    let mut count = 0;
    for row in rows {
        if present(row) {
            present_rows[count] = row;
            count += 1;
        }
    }
    direct_present(&present_rows[..count], minimum, statistic, budget)
}
}

volas_numeric::fma_dispatch! {
pub(super) fn direct_present(
    present_rows: &[(f64, f64)], minimum: usize, statistic: PairStatistic,
    budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    let n = present_rows.len();
    let rows = present_rows.iter().copied();
    if n < minimum || rows.clone().any(|(x, y)| x.is_infinite() || y.is_infinite()) {
        return Ok(f64::NAN);
    }
    direct_rows(rows, n, statistic, budget)
}
}

#[inline(always)]
fn direct_rows(
    rows: impl Iterator<Item = (f64, f64)> + Clone,
    n: usize, statistic: PairStatistic,
    budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    match statistic {
        PairStatistic::Covariance(ddof) => {
            let sum = moments::try_deviation_products(rows.clone(), budget)?;
            moments::try_covariance_from(sum, n - ddof, false, || {
                moments::try_recover_covariance(rows, n, n - ddof, budget)
            })
        }
        PairStatistic::Correlation => {
            let sums = moments::try_deviation_sums(rows.clone(), budget)?;
            moments::try_correlation_from(sums, false, || {
                moments::try_recover_correlation(rows, n, budget)
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn slide_into<const FINITE: bool>(
    x: &[f64],
    y: &[f64],
    window: usize,
    minimum: usize,
    statistic: PairStatistic,
    out: &mut [f64],
    present_rows: &mut [(f64, f64)],
    budget: &SpillBudget,
) -> Result<(), SpillExhausted> {
    let mut read_direct = |start, i| {
        direct_at::<FINITE>(x, y, start, i, minimum, statistic, present_rows, budget)
    };
    if window.min(x.len()) <= DIRECT_ROWS {
        for (i, slot) in out.iter_mut().take(x.len()).enumerate() {
            *slot = read_direct(win_start(i, window), i)?;
        }
        return Ok(());
    }
    let correlation = matches!(statistic, PairStatistic::Correlation);
    let mut state = SlidingPairState::with_budget(budget);
    for (i, &value) in x.iter().enumerate() {
        if i >= window {
            state.try_update((x[i - window], y[i - window]), false, correlation)?;
        }
        state.try_update((value, y[i]), true, correlation)?;
        let start = win_start(i, window);
        out[i] = if state.count() < minimum {
            f64::NAN
        } else if i - start < DIRECT_ROWS || !state.can_slide() {
            read_direct(start, i)?
        } else {
            state.try_read(statistic)?
        };
    }
    Ok(())
}
