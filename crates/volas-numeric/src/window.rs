//! Amortized segment recovery for sliding window sums, means, variances,
//! weighted averages, linear regression, correlation and beta.
//!
//! When a window first leaves the trusted `f64` range (squares/sums overflow
//! or centred moments underflow), this module chooses a common binary scale
//! for the next segment of `W` rows (or doubling segments `max(i, 64)` for
//! expanding windows), rebuilds the sliding sums once in `O(W)`, and slides
//! `O(1)` per row for the segment. Where no common scale holds the segment
//! (e.g. extreme spikes mixed with ordinary values), it slides compressed
//! `WideSum` expansions whose reads combine a bounded number of top words.
//! At most `O(1)` rebuilds occur per `W` rows, so total work is `O(n)`.

use std::ops::Range;

use crate::exact::Csum;
use crate::ieee::{level, lsb_msb_exponent, mean_of_words, shift, unbiased_exponent};
use crate::partials::ordinary;
use crate::wide::{Wide, WideExpansion, WideSum};
use crate::SpillBudget;

mod exp;
mod pair;
mod power;
mod quotient;
mod shifted;
mod sum;
mod variance;
mod weighted;
mod wide_ring;
use exp::ExpWindow;
pub use exp::PeakWindow;
pub use pair::{
    correl_read_shifted, correl_window_recover, PairStatistic, SlidingBetaState, SlidingCorrel,
    SlidingPairState, SlidingPairSums,
};
pub use power::{read_kurt, SlidingPowerState, SlidingPowerSums};
pub use quotient::SlidingQuotientSum;
pub use shifted::SlidingShiftedSums;
pub use sum::{try_repair_wide_means, SlidingSum, SlidingSumState};
pub use variance::{
    window_shifted_mean_std, window_shifted_var_stat, SlidingVariance, UnanchoredVariance,
};
pub use weighted::{SlidingLinearState, SlidingWmaState};
pub use wide_ring::{SlidingWideSum, SlidingWideSums, WideWindowError};

/// Max binary exponent span for linear sums (`x * 2^-e` in `[2^-900, 2)`).
const LINEAR_SPAN: i32 = 900;
/// Max binary exponent span for quadratic sums (`(x * 2^-e)^2 >= 2^-800`).
const QUAD_SPAN: i32 = 400;

/// Largest binary exponent among finite nonzero values in `rows`, or `0` if none.
#[inline]
pub fn window_max_exp(rows: impl Iterator<Item = f64>) -> i32 {
    let mut hi = i32::MIN;
    for x in rows {
        if let Some(e) = unbiased_exponent(x) {
            hi = hi.max(e);
        }
    }
    if hi == i32::MIN {
        0
    } else {
        hi
    }
}

/// Binary scale exponent `s = max_exp.max(-1022)` when dividing every nonzero
/// window row by `2^s` preserves every input bit (including exact subnormals),
/// or `None` when scaling would drop low-order bits or all rows are zero.
#[inline]
pub fn lossless_scale_exp(bounds: Option<(i32, i32)>) -> Option<i32> {
    bounds.and_then(|(min_lsb, max_exp)| {
        let s = max_exp.max(-1022);
        (s - min_lsb <= 1074).then_some(s)
    })
}

/// Scan `(min_lsb, max_exp)` across finite nonzero rows of a single window.
pub fn window_lsb_exp_bounds(rows: &[f64]) -> Option<(i32, i32)> {
    charge(rows.len());
    let mut min_lsb = i32::MAX;
    let mut max_exp = i32::MIN;
    for &x in rows {
        if let Some((lsb, msb)) = lsb_msb_exponent(x) {
            min_lsb = min_lsb.min(lsb);
            max_exp = max_exp.max(msb);
        }
    }
    (min_lsb <= max_exp).then_some((min_lsb, max_exp))
}

/// Exclusive end of the amortized segment starting at row `i`.
/// Rolling windows use `W` rows; expanding windows double (`max(i, 64)`),
/// keeping total rebuild work `O(n)` via a geometric series.
#[inline]
fn segment_end(i: usize, window: usize, n: usize) -> usize {
    let span = if window == usize::MAX {
        i.max(64)
    } else {
        window
    };
    i.saturating_add(span).min(n)
}

#[inline(always)]
fn win_start(i: usize, window: usize) -> usize {
    (i + 1).saturating_sub(window)
}

#[inline(always)]
fn charge(visits: usize) {
    #[cfg(any(test, volas_test_work))]
    crate::exact::work::count_work(visits);
    #[cfg(not(any(test, volas_test_work)))]
    let _ = visits;
}

#[inline(always)]
fn charge_statistic(visits: usize) {
    #[cfg(any(test, volas_test_work))]
    crate::exact::work::count_statistic_work(visits);
    #[cfg(not(any(test, volas_test_work)))]
    let _ = visits;
}

/// Binary scale decision for a segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScaleChoice {
    Common(i32),
    Wide,
}

/// Scan finite nonzero exponents in `range` and return `(min_exp, max_exp)`,
/// or `None` when every row in `range` is zero or missing.
fn scan_exponents(range: Range<usize>, row: &impl Fn(usize) -> f64) -> Option<(i32, i32)> {
    charge(range.len());
    let mut lo = i32::MAX;
    let mut hi = i32::MIN;
    for j in range {
        if let Some(e) = unbiased_exponent(row(j)) {
            lo = lo.min(e);
            hi = hi.max(e);
        }
    }
    (lo <= hi).then_some((lo, hi))
}

/// Pick a common binary scale `2^e` for `range` if its exponent span fits `max_span`.
fn pick_scale(range: Range<usize>, max_span: i32, row: &impl Fn(usize) -> f64) -> ScaleChoice {
    scan_exponents(range, row).map_or(ScaleChoice::Common(0), |(lo, hi)| {
        if hi - lo <= max_span {
            ScaleChoice::Common(hi)
        } else {
            ScaleChoice::Wide
        }
    })
}

/// Whether every finite nonzero value in `range` fits inside `[exp - max_span, exp]`.
fn fits_scale(exp: i32, max_span: i32, range: Range<usize>, row: &impl Fn(usize) -> f64) -> bool {
    charge(range.len());
    for j in range {
        if let Some(e) = unbiased_exponent(row(j)) {
            if e > exp || exp - e > max_span {
                return false;
            }
        }
    }
    true
}

/// Shared segment-boundary decision for `Scaled` / `Wide` sliding accumulators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SegmentAction {
    Slide,
    Rebuild,
}

#[inline]
fn decide_segment(
    next_row: usize,
    seg_end: &mut usize,
    i: usize,
    period: usize,
    n: usize,
    is_wide: bool,
    fits_next: impl FnOnce(Range<usize>) -> bool,
) -> SegmentAction {
    if next_row == i && i < *seg_end {
        return SegmentAction::Slide;
    }
    if next_row == i && i >= *seg_end {
        if is_wide {
            *seg_end = if period == usize::MAX {
                n
            } else {
                segment_end(i, period, n)
            };
            return SegmentAction::Slide;
        }
        let next_end = segment_end(i, period, n);
        if fits_next(i..next_end) {
            *seg_end = next_end;
            return SegmentAction::Slide;
        }
    }
    SegmentAction::Rebuild
}

/// Bound rounding from the shifted row terms and the centering subtraction.
#[inline(always)]
fn cross_moment_is_doubtful(
    cross: f64,
    product_sum: f64,
    correction: f64,
    xx: f64,
    yy: f64,
    count: f64,
) -> bool {
    let row_bound = xx.sqrt() * yy.sqrt();
    let scale = product_sum.abs().max(correction.abs()).max(row_bound);
    let error = scale * ((12.0 * count + 16.0) * f64::EPSILON);
    !cross.is_finite() || cross.abs() <= error
}

/// Convert a scaled `Csum` at `2^exp` into an exact `WideExpansion` (always fits inline).
#[inline]
fn csum_to_wide<'a>(sum: Csum, exp: i32, budget: Option<&'a SpillBudget>) -> WideExpansion<'a> {
    let mut wide = WideExpansion::with_budget(budget);
    let (hi, lo) = sum.words();
    if hi != 0.0 {
        ordinary(wide.try_add_bounded(Wide::new(hi, i64::from(exp))));
    }
    if lo != 0.0 {
        ordinary(wide.try_add_bounded(Wide::new(lo, i64::from(exp))));
    }
    wide
}

/// Convert a scaled `Csum` at `2^exp` into an exact `WideSum`.
#[inline]
fn csum_to_wide_sum(sum: Csum, exp: i32) -> WideSum {
    csum_to_wide(sum, exp, None)
}

/// Exact correctly-rounded quotient `(sum * 2^exp) / denom` from an exact scaled `Csum`.
#[inline]
fn exact_mean_from_csum(sum: Csum, exp: i32, denom: f64) -> f64 {
    csum_to_wide_sum(sum, exp).divided_by_wide(Wide::of(denom))
}

/// Exact 53-bit `Wide` mean `(sum * 2^exp) / denom` from an exact scaled `Csum`,
/// normalized to `[1, 2)` before `mean_of_words` so subnormal remainders never round early.
#[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline)]
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
fn wide_mean_from_csum(sum: Csum, exp: i32, denom: f64) -> Wide {
    let (hi, lo) = sum.words();
    if hi == 0.0 {
        return Wide::of(0.0);
    }
    let e = unbiased_exponent(hi).unwrap_or(0);
    let m = mean_of_words((shift(hi, -e), shift(lo, -e)), denom);
    Wide::new(m, i64::from(exp) + i64::from(e))
}

/// Convert a scaled exact `Csum` at `2^exp` into an unscaled `Csum` (for sum output
/// and continuation state publication).
fn csum_from_scaled(sum: Csum, exp: i32) -> Csum {
    let (hi, lo) = sum.words();
    if hi == 0.0 {
        return Csum::default();
    }
    let hi_val = shift(hi, exp);
    if !hi_val.is_finite() {
        return Csum::from_parts(hi_val, 0.0, false);
    }
    let lo_val = shift(lo, exp);
    let exact =
        sum.is_exact() && (lo == 0.0 || (shift(lo_val, -exp) == lo && hi_val + lo_val == hi_val));
    Csum::from_parts(hi_val, lo_val, exact)
}

/// Convert a `WideSum` into an unscaled `Csum` matching `Csum::from_exact`.
#[inline]
fn csum_from_wide(sum: &WideSum) -> Csum {
    let (h, l, exact) = sum.csum_words();
    Csum::from_parts(h, l, exact)
}

/// Evaluate a homogeneous variance statistic (`degree = 2` for variance, `1` for std/sem)
/// from the exact rounded comoment `n·Σx² − (Σx)²`. Shared by scaled `Csum`, sliding
/// `WideSum`, and single-window recovery so every path produces identical bits.
#[inline]
pub fn variance_from_moment(
    moment: Wide,
    n: usize,
    ddof: usize,
    degree: u8,
    read: &impl Fn(f64, usize) -> f64,
) -> f64 {
    let (sig, exp) = moment.parts();
    if sig <= 0.0 {
        return read(0.0, n);
    }
    let norm = if exp & 1 == 0 { sig } else { sig * 2.0 };
    let variance = norm / (n as f64 * (n - ddof) as f64);
    Wide::new(read(variance, n), exp.div_euclid(2) * i64::from(degree)).value()
}

// --- Monotonic exponent tracker (O(1) amortized exact window min/max exp) -------

/// Whether the rows of a window, down to its first row `start`, all pass `same` — a
/// constant window — followed row by row: asked at consecutive rows for the same `key`
/// it tests the entering row only, else it scans the window once.
#[derive(Default)]
pub struct FlatRun {
    key: u64,
    next: usize,
    from: usize,
}

impl FlatRun {
    /// Whether rows `start..=i` all pass `same`; `key` names what they are compared with.
    pub fn window(
        &mut self,
        i: usize,
        start: usize,
        key: f64,
        same: impl Fn(usize) -> bool,
    ) -> bool {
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
    pub fn equal(&mut self, i: usize, period: usize, k: f64, row: impl Fn(usize) -> f64) -> bool {
        self.window(i, (i + 1).saturating_sub(period), k, |j| row(j) == k)
    }
}

/// Whether a window whose finite moment about `k` read below the trusted range is a
/// constant one: by its level, else by its rows (`rows`, see [`FlatRun`]).
#[inline]
pub fn constant(k: f64, rows: impl FnOnce() -> bool) -> bool {
    level(k) || rows()
}

#[cfg(test)]
mod acceptance;
#[cfg(test)]
mod tests;
