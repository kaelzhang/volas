//! Window statistics whose exact sums leave the `f64` range.
//!
//! Delegates segment-amortized sliding recovery to [`volas_numeric::window`]
//! so both rolling and expanding windows stay `O(n)` under extreme magnitudes
//! and spikes without per-window rescans.

use super::win_start;
use volas_numeric::window::{SlidingSum, SlidingVariance, variance_from_moment};
use volas_numeric::wide::{Wide, WideSum};

/// The present rows of the window ending at `i`.
fn present(data: &[f64], window: usize, i: usize) -> impl DoubleEndedIterator<Item = f64> + Clone + '_ {
    data[win_start(i, window)..=i].iter().copied().filter(|&x| !crate::missing::is_missing(x))
}

/// Whether the window ending at `i` is constant (told by its mean's level, else
/// tracked row by row by `run`).
#[cold]
#[inline(never)]
pub(super) fn is_constant_window(
    data: &[f64],
    window: usize,
    i: usize,
    mean: f64,
    run: &mut volas_numeric::window::FlatRun,
) -> bool {
    let start = win_start(i, window);
    let newest = present(data, window, i).next_back().unwrap_or(f64::NAN);
    let same = |j: usize| crate::missing::is_missing(data[j]) || data[j] == newest;
    volas_numeric::window::constant(mean, || run.window(i, start, newest, same))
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
) {
    let n = data.len();
    let row = |j: usize| data[j];
    let mut amort = SlidingSum::default();
    for i in start_i..n {
        amort.step(i, window, n, &row);
        out.push(if amort.count() >= min_periods { amort.sum_value() } else { f64::NAN });
    }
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
) {
    let n = data.len();
    let row = |j: usize| data[j];
    let mut amort = SlidingSum::default();
    for i in start_i..n {
        amort.step(i, window, n, &row);
        let count = amort.count();
        out.push(if count >= min_periods {
            let c = amort.csum_state();
            let m = c.mean(count as f64);
            if m.is_finite() { m } else { amort.mean_value(count as f64) }
        } else {
            f64::NAN
        });
    }
}

/// Finish a rolling / expanding `var` / `std` / `sem` pass from `start_i` in
/// amortized `O(n)` using [`SlidingVariance`].
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_var(
    data: &[f64],
    window: usize,
    min_periods: usize,
    (ddof, degree): (usize, u8),
    start_i: usize,
    read: &impl Fn(f64, usize) -> f64,
    out: &mut Vec<f64>,
) {
    let n = data.len();
    let row = |j: usize| data[j];
    let mut run = volas_numeric::window::FlatRun::default();
    let mut amort = SlidingVariance::new(n);
    let mut last_present = f64::NAN;
    for i in start_i..n {
        if !crate::missing::is_missing(data[i]) {
            last_present = data[i];
        } else if last_present.is_nan() {
            last_present = present(data, window, i).next_back().unwrap_or(f64::NAN);
        }
        amort.step(i, window, &row);
        let count = amort.count();
        if count < min_periods || count <= ddof {
            out.push(f64::NAN);
            continue;
        }
        let start = win_start(i, window);
        let newest = last_present;
        let same = |j: usize| crate::missing::is_missing(data[j]) || data[j] == newest;
        if run.window(i, start, newest, same) {
            out.push(read(0.0, count));
            continue;
        }
        out.push(variance_from_moment(amort.moment(), count, ddof, degree, read));
    }
}

/// Recover the exact center and its deviations from the original values.
#[cold]
#[inline(never)]
pub(super) fn abs_dev_of(rows: &[f64]) -> f64 {
    if super::is_constant(rows) {
        return 0.0;
    }
    let mut total = WideSum::default();
    for &value in rows {
        total.add(Wide::of(value));
    }
    let floor = total.mean_floor(rows.len());
    let mut prefix = WideSum::default();
    let mut below = 0;
    for &value in rows {
        if value <= floor {
            prefix.add(Wide::of(value));
            below += 1;
        }
    }
    total.mean_abs_deviation(rows.len(), &prefix, below)
}
