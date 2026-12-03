//! Window statistics whose exact sums leave the `f64` range.
//!
//! A window's mean and spread are read from the exact sums of its rows and of their
//! squares. Finite rows can carry those sums past the largest `f64` — the squares of
//! values beyond `1.3e154`, or a sum of values near `1.8e308` — although the statistic
//! itself is an ordinary number: `[1e154, 2e154]` has the variance `5e307`. A sum that
//! overflowed reads as a non-finite statistic, never as a number; the statistic is then
//! computed from the window's own rows scaled into range by a power of two (an exact
//! scaling) and scaled back. Only a statistic that itself exceeds the range is infinite.

use super::{variance_moment, win_start, window_mean};
use crate::accum::{square_terms, Csum};
use volas_core::float::{BinaryScale, Wide, shift, wide_average};
use crate::range::scaled;

/// The present rows of the window ending at `i`.
fn present(data: &[f64], window: usize, i: usize) -> impl DoubleEndedIterator<Item = f64> + Clone + '_ {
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
pub(super) fn mean_at(data: &[f64], window: usize, i: usize) -> f64 {
    mean_of(&present(data, window, i).collect::<Vec<_>>())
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
    let newest = present(data, window, i).next_back().unwrap_or(f64::NAN);
    let same = |j: usize| crate::missing::is_missing(data[j]) || data[j] == newest;
    if moment.is_finite() && crate::range::constant(mean, || run.window(i, start, newest, same)) {
        return read(0.0, n);
    }
    let rows = present(data, window, i);
    let scale = BinaryScale::of(rows.clone());
    let nf = n as f64;
    let dof = n - ddof;
    if let Some(rows) = rows.clone().map(|x| scale.normalize(x)).collect::<Option<Vec<_>>>() {
        let sums = Csum::of_rows(rows.into_iter().map(square_terms));
        let variance = variance_moment(&sums, n) / (nf * dof as f64);
        return scale.restore(read(variance, n), degree.into());
    }

    // A sample may span more binades than an exact common scaling can hold.
    // Shift by a row before centering so the center does not round at the
    // scale of a common offset.
    let anchor = newest;
    let deviations = rows.map(|x| Wide::difference(x, anchor));
    let center = wide_average(deviations.clone(), n);
    let squares = deviations.map(|x| {
        let d = x.combine(center, |a, b| a - b);
        d.mul(d)
    });
    let [variance, exponent] = wide_average(squares, dof).words();
    let exponent = exponent as i32;
    let normalized = shift(variance, exponent.rem_euclid(2));
    Wide::new(read(normalized, n), exponent.div_euclid(2) * i32::from(degree)).value()
}

/// A statistic of a non-constant window `b` (mean `m`) that does not depend on the
/// window's scale: `moments(rows, mean)` gives its mean square deviation and the higher
/// central moment it reads, `read(m2, mk)` the statistic. Where `m2` lies in `[2⁻²⁴⁰,
/// 2²⁴⁰]` every power up to the fourth was formed in range and the statistic is read
/// from it — the one branch per window, in place of the test for a variance of zero;
/// else the window is read from its rows scaled into range (no variance there: NaN).
#[inline(always)]
pub(super) fn scale_free(b: &[f64], m: f64, moments: impl Fn(&[f64], f64) -> (f64, f64), read: impl Fn(f64, f64) -> f64) -> f64 {
    let (m2, mk) = moments(b, m);
    // one comparison of the bits: `2⁻²⁴⁰ <= m2 <= 2²⁴⁰` (false for a negative or NaN one)
    const LOW: u64 = (1023 - 240) << 52;
    if m2.to_bits().wrapping_sub(LOW) <= (480 << 52) {
        return read(m2, mk);
    }
    scale_free_scaled(b, moments, read)
}

#[cold]
#[inline(never)]
fn scale_free_scaled(b: &[f64], moments: impl Fn(&[f64], f64) -> (f64, f64), read: impl Fn(f64, f64) -> f64) -> f64 {
    let (rows, _) = scaled(b.iter().copied());
    let (m2, mk) = moments(&rows, window_mean(&rows));
    if m2 <= 0.0 { f64::NAN } else { read(m2, mk) }
}
