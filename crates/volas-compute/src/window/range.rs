//! Window statistics whose exact sums leave the `f64` range.
//!
//! Delegates segment-amortized sliding recovery to [`volas_numeric::window`]
//! so both rolling and expanding windows stay `O(n)` under extreme magnitudes
//! and spikes without per-window rescans.

use super::win_start;
use volas_numeric::window::{SlidingSumState, UnanchoredVariance};
use volas_numeric::wide::{Wide, WideExpansion};
use volas_numeric::{SpillBudget, SpillExhausted};

/// The present rows of the window ending at `i`.
fn present(at: &impl Fn(usize) -> f64, window: usize, i: usize) -> impl DoubleEndedIterator<Item = f64> + Clone + '_ {
    (win_start(i, window)..=i).map(at).filter(|&x| !crate::missing::is_nan(x))
}

/// Whether the present values of the window ending at `i` are constant.
#[cold]
#[inline(never)]
pub(super) fn is_constant_window(
    at: &impl Fn(usize) -> f64,
    window: usize,
    i: usize,
    run: &mut volas_numeric::window::FlatRun,
) -> bool {
    let start = win_start(i, window);
    let newest = present(at, window, i).next_back().unwrap_or(f64::NAN);
    let same = |j: usize| {
        let value = at(j);
        crate::missing::is_nan(value) || value == newest
    };
    run.window(i, start, newest, same)
}

/// Finish a rolling / expanding `sum` pass from `start_i` in amortized `O(n)`.
#[cold]
#[inline(never)]
pub(super) fn finish_sum(
    data: &[f64],
    window: usize,
    min_periods: usize,
    start_i: usize,
    out: &mut Vec<f64>,
    budget: Option<&SpillBudget>,
) -> Result<(), SpillExhausted> {
    let n = data.len();
    let row = |j: usize| data[j];
    let mut amort = SlidingSumState::with_budget(budget);
    for i in start_i..n {
        amort.try_step(i, window, n, &row)?;
        out.push(if amort.count() >= min_periods { amort.try_sum_value()? } else { f64::NAN });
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
    out: &mut Vec<f64>,
    budget: Option<&SpillBudget>,
) -> Result<(), SpillExhausted> {
    let n = data.len();
    let row = |j: usize| data[j];
    let mut amort = SlidingSumState::with_budget(budget);
    for i in start_i..n {
        amort.try_step(i, window, n, &row)?;
        let count = amort.count();
        out.push(if count >= min_periods {
            let c = amort.try_csum_state()?;
            let m = c.mean(count as f64);
            if m.is_finite() { m } else { amort.try_mean_value(count as f64)? }
        } else {
            f64::NAN
        });
    }
    Ok(())
}

/// Finish a rolling / expanding `var` / `std` / `sem` pass from `start_i` in
/// amortized `O(n)` using [`UnanchoredVariance`].
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_var(
    (n, at): (usize, &impl Fn(usize) -> f64),
    window: usize,
    min_periods: usize,
    (ddof, degree): (usize, u8),
    start_i: usize,
    read: &impl Fn(f64, usize) -> f64,
    out: &mut Vec<f64>,
    budget: Option<&SpillBudget>,
) -> Result<(), SpillExhausted> {
    let mut run = volas_numeric::window::FlatRun::default();
    let mut amort = UnanchoredVariance::with_budget(budget);
    let mut last_present = f64::NAN;
    for i in start_i..n {
        let value = at(i);
        if !crate::missing::is_nan(value) {
            last_present = value;
        } else if last_present.is_nan() {
            last_present = present(at, window, i).next_back().unwrap_or(f64::NAN);
        }
        amort.try_advance(i, window, n, at)?;
        let count = amort.count();
        if count < min_periods || count <= ddof {
            out.push(f64::NAN);
            continue;
        }
        let start = win_start(i, window);
        let newest = last_present;
        let same = |j: usize| {
            let value = at(j);
            crate::missing::is_nan(value) || value == newest
        };
        if run.window(i, start, newest, same) {
            out.push(read(0.0, count));
            continue;
        }
        out.push(crate::raw::kernels::read_variance_statistic(
            &[volas_numeric::exact::Csum::from_parts(0.0, 0.0, false); 3], count, ddof, degree, read,
            || amort.try_moment(),
        )?);
    }
    Ok(())
}

/// Recover the exact center and its deviations from the original values.
#[cold]
#[inline(never)]
pub(super) fn abs_dev_of(rows: &[f64], budget: Option<&SpillBudget>) -> Result<f64, SpillExhausted> {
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
