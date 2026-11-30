//! Window statistics whose running sums leave the `f64` range.
//!
//! A sliding kernel reads a window's mean and spread from running sums of its rows and
//! of their squares and products. Finite rows can carry those sums out of the range a
//! `f64` holds although the statistic itself is an ordinary number: the sum of two
//! values near `1.8e308` overflows while their mean does not; the squares of values
//! beyond `1.3e154` overflow, and those of deviations below `1.5e-162` underflow to
//! zero, while the standard deviation or the correlation they stand for is exact
//! arithmetic away. This module owns the one rule for all of them:
//!
//! - a reading is **trusted** while the centred second moment it comes from lies in
//!   `[2⁻⁹⁶⁰, +inf)` ([`trusted`]) — there every square and product of the window was
//!   formed with its full precision, or is too small beside the moment to matter;
//! - a moment below that is a **constant window** — whose reading stands — or a window
//!   whose deviations are too small to square: told apart by the window's level (a
//!   constant window at an ordinary level cannot hold a smaller deviation, [`level`])
//!   and else by its own rows ([`Flat`], amortized `O(1)` per row);
//! - every other window is read from **its own rows scaled by a power of two**
//!   ([`scaled`], an exact scaling), and the result scaled back by the statistic's
//!   degree. Only a statistic that itself exceeds the range is infinite.
//!
//! The clean-data loops keep their arithmetic and settle nothing. A window is shifted by
//! one of its own rows — its anchor row — so a window whose shift is at an ordinary
//! [`level`] is read right as it is (an overflow shows in the sums, which the loops
//! check already). The loops only note, where they re-anchor, a shift below that level;
//! a pass that met one checks its inputs once ([`ordinary`]) and, unless they all are,
//! is run again by the careful pass, where everything above is out of line.

use crate::accum::{Accumulator, Exact};

/// `rows` divided by the binade of their largest magnitude (which lands in `[1, 2)`),
/// and that power of two.
pub(crate) fn scaled(rows: impl Iterator<Item = f64>) -> (Vec<f64>, f64) {
    let rows: Vec<f64> = rows.collect();
    let scale = volas_core::stats::binade(rows.iter().fold(0.0f64, |m, x| m.max(x.abs())));
    (rows.iter().map(|x| x / scale).collect(), scale)
}

/// The bits of `2⁻⁹⁶⁰`, the lowest trusted moment, and of `+inf`.
const LOWEST: u64 = (1023 - 960) << 52;
const INFINITE: u64 = 0x7ff << 52;

/// Whether every value of `data` is zero or of a magnitude in `[2^low, 2^high]`. Within
/// `[2⁻³⁸⁰, 2⁴⁸⁰]` ([`ordinary`]) no square, product or sum of a window leaves the range
/// its precision holds in, and a moment below the trusted range is a constant window's:
/// the clean-data pass's readings are the careful pass's, bit for bit. A missing value
/// is not ordinary. Asked once per pass, and only by a pass one of whose windows was
/// shifted by a value below [`level`].
#[cold]
#[inline(never)]
pub(crate) fn within(data: &[f64], low: i32, high: i32) -> bool {
    let bound = |e: i32| f64::from_bits(((1023 + e) as u64) << 52);
    let (low, high) = (bound(low), bound(high));
    data.chunks(64).all(|rows| rows.iter().fold(true, |all, &x| all & ((x == 0.0) | (low..=high).contains(&x.abs()))))
}

/// [`within`] `[2⁻³⁸⁰, 2⁴⁸⁰]`.
pub(crate) fn ordinary(data: &[f64]) -> bool {
    within(data, -380, 480)
}

/// Whether a centred second moment read from running sums is in the trusted range
/// `[2⁻⁹⁶⁰, +inf)` (see the module docs): one comparison; false for a zero, a
/// negative, an infinite and a NaN moment alike.
#[inline(always)]
pub(crate) fn trusted(moment: f64) -> bool {
    moment.to_bits().wrapping_sub(LOWEST) < INFINITE - LOWEST
}

/// Whether a window anchored at `k` is at an ordinary level, `|k| >= 2⁻³⁸⁰`: two
/// distinct values there differ by at least `2⁻⁴³³`, whose square is far inside the
/// trusted range — so a moment below it is the moment of a constant window.
#[inline]
pub(crate) fn level(k: f64) -> bool {
    k.abs() >= f64::from_bits((1023 - 380) << 52)
}

/// Whether the rows of a window, down to its first row `start`, all pass `same` — a
/// constant window — followed row by row: asked at consecutive rows for the same `key`
/// it tests the entering row only, else it scans the window once.
#[derive(Default)]
pub(crate) struct Flat {
    key: u64,
    next: usize,
    from: usize,
}

impl Flat {
    /// Whether rows `start..=i` all pass `same`; `key` names what they are compared with.
    pub(crate) fn window(&mut self, i: usize, start: usize, key: f64, same: impl Fn(usize) -> bool) -> bool {
        if self.key != key.to_bits() || self.next != i {
            self.from = i + 1;
            while self.from > start && same(self.from - 1) {
                self.from -= 1;
            }
        } else if !same(i) {
            self.from = i + 1;
        }
        self.key = key.to_bits();
        self.next = i + 1;
        self.from <= start
    }

    /// Whether the `period` rows ending at `i` all equal `k`.
    pub(crate) fn equal(&mut self, i: usize, period: usize, k: f64, row: impl Fn(usize) -> f64) -> bool {
        self.window(i, (i + 1).saturating_sub(period), k, |j| row(j) == k)
    }
}

/// Whether a window whose finite moment about `k` read below the trusted range is a
/// constant one: by its level, else by its rows (`rows`, see [`Flat`]).
#[inline]
pub(crate) fn constant(k: f64, rows: impl FnOnce() -> bool) -> bool {
    level(k) || rows()
}

/// The mean `Σ weight·value / n` of a window from its exact sum, or — where finite rows
/// carried that sum past the range — from the window's own `rows` (`(weight, value)`)
/// scaled into it: a mean never exceeds its largest row, so it is always a number.
#[inline(always)]
pub(crate) fn mean<R: Iterator<Item = (f64, f64)>>(sum: &crate::accum::Csum, n: f64, rows: impl FnOnce() -> R) -> f64 {
    let mean = sum.mean(n);
    // Self-subtraction is zero exactly for a finite mean.
    #[allow(clippy::eq_op)]
    if mean - mean == 0.0 { mean } else { mean_of(rows(), n) }
}

/// [`mean`] from the rows.
#[cold]
#[inline(never)]
fn mean_of(rows: impl Iterator<Item = (f64, f64)>, n: f64) -> f64 {
    let (weights, values): (Vec<f64>, Vec<f64>) = rows.unzip();
    let (values, scale) = scaled(values.into_iter());
    let mut sum = Exact::default();
    for (w, v) in weights.into_iter().zip(values) {
        sum.add_prod(w, v);
    }
    sum.to_csum().mean(n) * scale
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_moment_is_trusted_from_the_lowest_up_to_infinity() {
        let lowest = 2f64.powi(-960);
        for (moment, want) in [(lowest, true), (1.0, true), (f64::MAX, true), (lowest / 2.0, false), (0.0, false), (-0.0, false),
            (-1.0, false), (f64::INFINITY, false), (f64::NEG_INFINITY, false), (f64::NAN, false), (-f64::NAN, false), (5e-324, false)] {
            assert_eq!(trusted(moment), want, "{moment}");
        }
        assert!(level(2f64.powi(-380)) && level(-1.0) && !level(2f64.powi(-381)) && !level(0.0));
    }

    #[test]
    fn ordinary_values_are_zero_or_within_the_magnitudes() {
        assert!(ordinary(&[0.0, -0.0, 1.0, -3e100, 2f64.powi(-380), 2f64.powi(480)]) && ordinary(&[]));
        for odd in [1e-200, -1e200, f64::NAN, f64::INFINITY, 5e-324] {
            let mut rows = vec![1.0; 200];
            rows[130] = odd;
            assert!(!ordinary(&rows), "{odd}");
        }
        assert!(within(&[1e-50, 0.0], -200, 200) && !within(&[1e-70], -200, 200));
    }

    #[test]
    fn a_flat_run_is_followed_row_by_row() {
        let rows = [0.0, 0.0, 0.0, 1e-200, 0.0, 0.0, 0.0, 0.0];
        let mut run = Flat::default();
        let got: Vec<bool> = (0..rows.len()).map(|i| run.equal(i, 3, 0.0, |j| rows[j])).collect();
        assert_eq!(got, [true, true, true, false, false, false, true, true]);
        // asked out of order, or for another value, it scans the window again
        assert!(Flat::default().equal(7, 3, 0.0, |j| rows[j]) && !Flat::default().equal(5, 3, 0.0, |j| rows[j]));
        assert!(run.equal(3, 1, 1e-200, |j| rows[j]) && !run.equal(4, 2, 1e-200, |j| rows[j]));
        assert!(constant(1.0, || false) && constant(0.0, || true) && !constant(0.0, || false));
    }

    #[test]
    fn a_mean_past_the_range_is_read_from_scaled_rows() {
        let sum = crate::accum::Csum::of([1e308, 1e308, 1.5e308]);
        assert!(!sum.mean(3.0).is_finite());
        let got = mean(&sum, 3.0, || [1e308, 1e308, 1.5e308].into_iter().map(|x| (1.0, x)));
        assert!((got / 1e308 - 3.5 / 3.0).abs() < 1e-15, "{got}");
        let small = crate::accum::Csum::of([1.0, 2.0]);
        assert_eq!(mean(&small, 2.0, std::iter::empty::<(f64, f64)>), 1.5);
        // weighted: (1·a + 2·b) / 3
        assert_eq!(mean_of([(1.0, 1e308), (2.0, 1e308)].into_iter(), 3.0), 1e308);
        assert_eq!(scaled([3.0, -8.0].into_iter()), (vec![0.375, -1.0], 8.0));
    }
}
