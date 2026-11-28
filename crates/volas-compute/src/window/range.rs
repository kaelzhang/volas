//! Window statistics whose exact sums leave the `f64` range.
//!
//! A window's mean and spread are read from the exact sums of its rows and of their
//! squares. Finite rows can carry those sums past the largest `f64` — the squares of
//! values beyond `1.3e154`, or a sum of values near `1.8e308` — although the statistic
//! itself is an ordinary number: `[1e154, 2e154]` has the variance `5e307`. A sum that
//! overflowed reads as a non-finite statistic, never as a number; the statistic is then
//! computed from the window's own rows scaled into range by a power of two (an exact
//! scaling) and scaled back. Only a statistic that itself exceeds the range is infinite.

use super::{buf_var, win_start, window_mean};

/// `rows` divided by the binade of their largest magnitude (which lands in `[1, 2)`),
/// and that power of two.
fn scaled(rows: impl Iterator<Item = f64>) -> (Vec<f64>, f64) {
    let rows: Vec<f64> = rows.collect();
    let scale = volas_core::stats::binade(rows.iter().fold(0.0f64, |m, x| m.max(x.abs())));
    (rows.iter().map(|x| x / scale).collect(), scale)
}

/// The present rows of the window ending at `i`.
fn present(data: &[f64], window: usize, i: usize) -> impl Iterator<Item = f64> + '_ {
    data[win_start(i, window)..=i].iter().copied().filter(|&x| !crate::missing::is_missing(x))
}

/// The mean of non-empty finite `rows` whose sum overflowed: a mean never exceeds its
/// largest row, so it is always a number.
#[cold]
#[inline(never)]
pub(super) fn mean_of(rows: &[f64]) -> f64 {
    let (rows, scale) = scaled(rows.iter().copied());
    window_mean(&rows) * scale
}

/// [`mean_of`] the present rows of the window ending at `i`.
#[cold]
#[inline(never)]
pub(super) fn mean_at(data: &[f64], window: usize, i: usize) -> f64 {
    mean_of(&present(data, window, i).collect::<Vec<_>>())
}

/// The variance statistic `read(variance, count)` of the present rows of the window
/// ending at `i` whose sums overflowed. `read` is homogeneous of degree `degree` in the
/// data (2 for a variance, 1 for a standard deviation or error), so it is read on the
/// scaled rows and scaled back — a standard deviation is a number wherever the
/// variance it is the root of would overflow.
#[cold]
#[inline(never)]
pub(super) fn var_at(data: &[f64], window: usize, i: usize, ddof: usize, degree: u8, read: impl Fn(f64, usize) -> f64) -> f64 {
    let (rows, scale) = scaled(present(data, window, i));
    (0..degree).fold(read(buf_var(&rows, ddof), rows.len()), |v, _| v * scale)
}

/// A series divided by the binade of its largest present magnitude — for a statistic
/// that does not depend on its input's scale. Missing rows stay missing.
#[cold]
#[inline(never)]
pub(super) fn scaled_present(data: &[f64]) -> Vec<f64> {
    let largest = data.iter().filter(|&&x| !crate::missing::is_missing(x)).fold(0.0f64, |m, x| m.max(x.abs()));
    let scale = volas_core::stats::binade(largest);
    data.iter().map(|x| x / scale).collect()
}
