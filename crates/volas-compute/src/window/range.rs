//! Window statistics whose exact sums leave the `f64` range.
//!
//! Delegates segment-amortized sliding recovery to [`volas_numeric::window`]
//! so both rolling and expanding windows stay `O(n)` under extreme magnitudes
//! and spikes without per-window rescans.

use volas_numeric::window::SlidingSumState;
use volas_numeric::wide::{Wide, WideExpansion};
use volas_numeric::{SpillBudget, SpillExhausted};

/// Finish a rolling / expanding `sum` pass from `start_i` in amortized `O(n)`.
#[cold]
#[inline(never)]
pub(super) fn finish_sum(
    data: &[f64],
    window: usize,
    min_periods: usize,
    start_i: usize,
    out: &mut [f64],
    budget: &SpillBudget,
) -> Result<(), SpillExhausted> {
    let n = data.len();
    let row = |j: usize| data[j];
    let mut amort = SlidingSumState::with_budget(budget);
    for (i, slot) in out.iter_mut().enumerate().take(n).skip(start_i) {
        amort.try_step(i, window, n, &row)?;
        *slot = if amort.count() >= min_periods { amort.try_sum_value()? } else { f64::NAN };
    }
    Ok(())
}

/// Finish a rolling / expanding `mean` pass from `start_i` in amortized `O(n)`.
#[cold]
#[inline(never)]
pub(super) fn finish_mean(
    data: &[f64],
    window: usize,
    min_periods: usize,
    start_i: usize,
    out: &mut [f64],
    budget: &SpillBudget,
) -> Result<(), SpillExhausted> {
    let n = data.len();
    let row = |j: usize| data[j];
    let mut amort = SlidingSumState::with_budget(budget);
    for (i, slot) in out.iter_mut().enumerate().take(n).skip(start_i) {
        amort.try_step(i, window, n, &row)?;
        let count = amort.count();
        *slot = if count >= min_periods {
            let c = amort.try_csum_state()?;
            let m = c.mean(count as f64);
            if m.is_finite() { m } else { amort.try_mean_value(count as f64)? }
        } else {
            f64::NAN
        };
    }
    Ok(())
}

/// Recover the exact center and its deviations from the original values.
#[cold]
#[inline(never)]
pub(super) fn abs_dev_of(rows: &[f64], budget: &SpillBudget) -> Result<f64, SpillExhausted> {
    if super::is_constant(rows) {
        return Ok(0.0);
    }
    let mut total = WideExpansion::with_budget(budget);
    for &value in rows {
        total.try_add(Wide::of(value))?;
    }
    let floor = total.try_mean_floor(rows.len())?;
    let mut prefix = WideExpansion::with_budget(budget);
    let mut below = 0;
    for &value in rows {
        if value <= floor {
            prefix.try_add(Wide::of(value))?;
            below += 1;
        }
    }
    total.try_mean_abs_deviation(rows.len(), &prefix, below)
}
