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

/// A series divided by the binade of its largest present magnitude, and that power of
/// two — for a statistic that does not depend on its input's scale, or is scaled back.
/// Missing rows stay missing.
#[cold]
#[inline(never)]
pub(super) fn scaled_present(data: &[f64]) -> (Vec<f64>, f64) {
    let largest = data.iter().filter(|&&x| !crate::missing::is_missing(x)).fold(0.0f64, |m, x| m.max(x.abs()));
    let scale = volas_core::stats::binade(largest);
    (data.iter().map(|x| x / scale).collect(), scale)
}

/// Whether some moment `moment[i]` is below `floor` (for a variance the trusted range
/// of [`crate::range`], for a deviation its root) although the present rows up to `i`
/// are not all one value — squares that underflowed, not a constant series.
#[cold]
#[inline(never)]
pub(super) fn underflowed(data: &[f64], moment: &[f64], floor: f64) -> bool {
    let mut first = f64::NAN;
    let mut varies = false;
    for (&x, &v) in data.iter().zip(moment) {
        if !crate::missing::is_missing(x) {
            first = if first.is_nan() { x } else { first };
            varies |= x != first;
        }
        if varies && v < floor {
            return true;
        }
    }
    false
}

/// pandas `ewm(...).std(bias)`: the root of [`super::ewm_var`]. Present rows are
/// finite, so a variance that is infinite overflowed, and one below the trusted range
/// ([`crate::range`]) although the rows so far are not constant underflowed: the series
/// is then read scaled into range and its deviations scaled back — a standard deviation
/// is a number wherever the variance it is the root of leaves the range.
pub fn ewm_std(data: &[f64], alpha: f64, adjust: bool, ignore_na: bool, bias: bool, min_periods: usize) -> Result<Vec<f64>, super::WindowError> {
    let mut out = super::ewm_var(data, alpha, adjust, ignore_na, bias, min_periods)?;
    // per row only the largest variance and the last row whose variance is below the
    // trusted range (a constant prefix's zero, or an underflow), judged afterwards on the
    // deviations: `σ < 2⁻⁴⁸⁰` exactly where `σ² < 2⁻⁹⁶⁰`
    let (mut hi, mut low) = (0.0f64, usize::MAX);
    for (i, v) in out.iter_mut().enumerate() {
        hi = hi.max(*v);
        low = if *v < f64::from_bits((1023 - 960) << 52) { i } else { low };
        *v = v.sqrt();
    }
    let floor = f64::from_bits((1023 - 480) << 52);
    if hi.is_finite() && (low == usize::MAX || !underflowed(&data[..=low], &out[..=low], floor)) {
        return Ok(out);
    }
    let (rows, scale) = scaled_present(data);
    Ok(super::ewm_var(&rows, alpha, adjust, ignore_na, bias, min_periods)?.into_iter().map(|v| v.sqrt() * scale).collect())
}
