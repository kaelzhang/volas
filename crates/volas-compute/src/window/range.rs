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
use crate::range::scaled;
use volas_core::float::{Wide, exact_centered_cube};

/// The present rows of the window ending at `i`.
fn present(data: &[f64], window: usize, i: usize) -> impl Iterator<Item = f64> + '_ {
    data[win_start(i, window)..=i].iter().copied().filter(|&x| !crate::missing::is_missing(x))
}

/// The mean of non-empty finite `rows` whose sum overflowed: a mean never exceeds its
/// largest row, so it is always a number.
#[cold]
#[inline(never)]
pub(super) fn mean_of(rows: &[f64]) -> f64 {
    crate::range::mean_of(rows.iter().map(|&x| (1.0, x)), rows.len() as f64)
}

/// An absolute deviation can overflow before the mean of the deviations is read.
#[cold]
#[inline(never)]
pub(super) fn abs_dev_of(rows: &[f64]) -> f64 {
    let (rows, scale) = scaled(rows.iter().copied());
    super::abs_dev(&rows) * scale
}

/// [`mean_of`] the present rows of the window ending at `i`.
#[cold]
#[inline(never)]
pub(super) fn mean_at(data: &[f64], window: usize, i: usize, count: usize) -> f64 {
    crate::range::mean_of(present(data, window, i).map(|x| (1.0, x)), count as f64)
}

/// The variance statistic `read(variance, count)` of the `n` present rows of the window
/// ending at `i` whose centred `moment` (`n²` times the variance, around the mean
/// `mean`) read outside the trusted range ([`crate::range`]). A constant window — told
/// by its level, else by its rows (`run`) — has no variance. Any other one carried its
/// squares out of the range: `read` is homogeneous of degree `degree` in the data (2
/// for a variance, 1 for a standard deviation or error), so it is read on the scaled
/// rows and scaled back — a standard deviation is a number wherever the variance it is
/// the root of would overflow or underflow.
#[cold]
#[inline(never)]
pub(super) fn var_at(
    data: &[f64], window: usize, i: usize, (ddof, degree): (usize, u8), (moment, mean, n): (f64, f64, usize),
    run: &mut crate::range::Flat, read: impl Fn(f64, usize) -> f64,
) -> f64 {
    let start = win_start(i, window);
    let newest = present(data, window, i).last().unwrap_or(f64::NAN);
    let same = |j: usize| crate::missing::is_missing(data[j]) || data[j] == newest;
    if moment.is_finite() && crate::range::constant(mean, || run.window(i, start, newest, same)) {
        return read(0.0, n);
    }
    let (rows, scale) = scaled(present(data, window, i));
    (0..degree).fold(read(buf_var(&rows, ddof), rows.len()), |v, _| v * scale)
}

/// A statistic of a non-constant window `b` (mean `m`) that does not depend on the
/// window's scale: `moments(rows, mean)` gives its mean square deviation and the higher
/// central moment it reads, `read(m2, mk)` the statistic. Where `m2` lies in `[2⁻²⁴⁰,
/// 2²⁴⁰]` every power up to the fourth was formed in range and the statistic is read
/// from it — the one branch per window, in place of the test for a variance of zero;
/// else the window is read from its rows scaled into range (no variance there: NaN).
#[inline(always)]
pub(super) fn scale_free(b: &[f64], m: f64, moments: impl Fn(&[f64], f64) -> (f64, f64), read: impl Fn(f64, f64) -> f64, recover: impl FnOnce() -> f64) -> f64 {
    let (m2, mk) = moments(b, m);
    // one comparison of the bits: `2⁻²⁴⁰ <= m2 <= 2²⁴⁰` (false for a negative or NaN one)
    const LOW: u64 = (1023 - 240) << 52;
    if m2.to_bits().wrapping_sub(LOW) <= (480 << 52) {
        return read(m2, mk);
    }
    recover()
}

#[cold]
#[inline(never)]
pub(super) fn scale_free_scaled(b: &[f64], moments: impl Fn(&[f64], f64) -> (f64, f64), read: impl Fn(f64, f64) -> f64) -> f64 {
    let (rows, _) = scaled(b.iter().copied());
    let (m2, mk) = moments(&rows, window_mean(&rows));
    if m2 <= 0.0 { f64::NAN } else { read(m2, mk) }
}

#[cold]
#[inline(never)]
pub(super) fn skew_of(
    b: &[f64], correction: f64, moments: impl Fn(&[f64], f64) -> (f64, f64),
    read: impl Fn(f64, f64) -> f64,
) -> f64 {
    let n = b.len() as f64;
    let (rows, scale) = scaled(b.iter().copied());
    let (m2, m3) = moments(&rows, window_mean(&rows));
    // Keep source-order rounding when scaling retained the input bits or
    // the scaled third moment is normal. A rounded-away row can affect a
    // third moment whose only remaining terms are at the subnormal scale.
    if m3.is_normal() || b.iter().zip(&rows).all(|(&raw, &fitted)| raw == fitted * scale) {
        return read(m2, m3);
    }
    let scale = Wide::of(scale);
    let divisor = Wide::of(m2.powf(1.5) * n * n * n / correction).mul(scale).mul(scale).mul(scale);
    exact_centered_cube(b.iter().copied(), n).divided_by(divisor)
}
