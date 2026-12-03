//! Window statistics whose exact sums leave the `f64` range.
//!
//! Delegates segment-amortized sliding recovery to [`crate::range::amortized`]
//! so both rolling and expanding windows stay `O(n)` under extreme magnitudes
//! and spikes without per-window rescans.

use super::win_start;
use crate::range::amortized::{AmortizedSum, AmortizedVariance, variance_from_moment};
use crate::range::scaled;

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
    run: &mut crate::range::Flat,
) -> bool {
    let start = win_start(i, window);
    let newest = present(data, window, i).next_back().unwrap_or(f64::NAN);
    let same = |j: usize| crate::missing::is_missing(data[j]) || data[j] == newest;
    crate::range::constant(mean, || run.window(i, start, newest, same))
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
    let mut amort = AmortizedSum::default();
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
    let mut amort = AmortizedSum::default();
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
/// amortized `O(n)` using [`AmortizedVariance`].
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
    let mut run = crate::range::Flat::default();
    let mut amort = AmortizedVariance::default();
    let mut last_present = f64::NAN;
    for i in start_i..n {
        if !crate::missing::is_missing(data[i]) {
            last_present = data[i];
        } else if last_present.is_nan() {
            last_present = present(data, window, i).next_back().unwrap_or(f64::NAN);
        }
        amort.step(i, window, n, &row);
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

/// An absolute deviation can overflow before the mean of the deviations is read.
#[cold]
#[inline(never)]
pub(super) fn abs_dev_of(rows: &[f64]) -> f64 {
    if super::is_constant(rows) {
        return 0.0;
    }
    let (rows, scale) = scaled(rows.iter().copied());
    super::abs_dev(&rows) * scale
}

/// A statistic of a non-constant window `b` that does not depend on the
/// window's scale: `moments(rows)` gives its mean square deviation and the higher
/// central moment it reads, `read(m2, mk)` the statistic. Where `m2` lies in `[2⁻²⁴⁰,
/// 2²⁴⁰]` every power up to the fourth was formed in range and the statistic is read
/// from it — the one branch per window, in place of the test for a variance of zero;
/// else the window is read from its rows scaled into range (no variance there: NaN).
#[inline(always)]
pub(super) fn scale_free(
    b: &[f64], moments: impl Fn(&[f64]) -> (f64, f64), read: impl Fn(f64, f64) -> f64,
    recover: impl FnOnce() -> f64,
) -> f64 {
    let (m2, mk) = moments(b);
    // one comparison of the bits: `2⁻²⁴⁰ <= m2 <= 2²⁴⁰` (false for a negative or NaN one)
    const LOW: u64 = (1023 - 240) << 52;
    if m2.to_bits().wrapping_sub(LOW) <= (480 << 52) {
        return read(m2, mk);
    }
    recover()
}
