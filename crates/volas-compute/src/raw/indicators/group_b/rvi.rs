//! Relative Vigor Index and its signal, with batch continuation states.

use super::resume;
use crate::{guard::Slide, missing};
use volas_numeric::algebra::{ratio_needs_recovery, WEIGHTED_FLOOR};
use volas_numeric::quotient::QuotientSum;
use volas_numeric::wide::{Wide, WideSum};
use crate::raw::kernels::SMA_STATE;

/// Relative Vigor Index = `SMAₙ(swma4(C − O)) / SMAₙ(swma4(H − L))`.
/// Source: Fidelity / MetaTrader — Relative Vigor Index.
pub fn relative_vigor(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    origin: usize,
) -> Vec<f64> {
    relative_vigor_pass(open, high, low, close, n, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn relative_vigor_pass<S: crate::pass::StateSink>(open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    origin: usize, states: &mut S) -> Vec<f64> {
    relative_vigor_pass_with(open, high, low, close, n, origin, false, states)
}

/// Batch pass whose original prices are inside the magnitude band when `bounded` is true.
#[allow(clippy::too_many_arguments)]
pub fn relative_vigor_pass_with<S: crate::pass::StateSink>(open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    origin: usize, bounded: bool, states: &mut S) -> Vec<f64> {
    relative_vigor_batch([open, high, low, close], n, origin, Some(bounded), false, states)
}

/// Materialize an RVI line and its continuation states with the caller's range proof.
#[doc(hidden)]
pub fn relative_vigor_batch<S: crate::pass::StateSink>(
    prices @ [open, high, low, close]: [&[f64]; 4], n: usize, origin: usize, band: Option<bool>,
    signal: bool, states: &mut S,
) -> Vec<f64> {
    if !crate::missing::same_len(&prices) { return Vec::new(); }
    let rows = close.len();
    let Some(slide) = Slide::<1>::for_unshifted::<S>(origin, rows).filter(|_| n > 0) else {
        return states.output(rows, f64::NAN).unwrap_or_default();
    };
    let mut previous = [0.0; 2 * SMA_STATE + 3];
    let mut next = [0.0; 2 * SMA_STATE + 3];
    for leg in previous[..2 * SMA_STATE].chunks_exact_mut(SMA_STATE) { slide.write_state(leg); }
    let words = resume::rvi_state_len(signal);
    crate::raw::working_set::row_pass(rows, states, &mut previous[..words], &mut next[..words], 0, |row, prev, next| {
        if band == Some(true) {
            resume::relative_vigor_row::<true>(open, high, low, close, n, signal, row, prev, next)
        } else {
            resume::relative_vigor_row::<false>(open, high, low, close, n, signal, row, prev, next)
        }
    })
}

#[inline]
pub(super) fn rvi_ratio([num, den]: [f64; 2], prices: [&[f64]; 4], n: usize, row: usize) -> f64 {
    let has_window = n > 0 && row >= n.saturating_add(2);
    if num.is_finite() && den.is_finite() {
        return rvi_finite_ratio([num, den], has_window, || rvi_wide(prices, n, row));
    }
    if has_window { rvi_wide(prices, n, row) } else { f64::NAN }
}

#[inline(always)]
fn rvi_finite_ratio([num, den]: [f64; 2], has_window: bool, recover: impl FnOnce() -> f64) -> f64 {
    let ratio = num / den;
    if has_window && (num.abs() <= WEIGHTED_FLOOR || den.abs() <= WEIGHTED_FLOOR
        || ratio_needs_recovery(ratio, num, den))
    {
        recover()
    } else {
        ratio
    }
}

#[cold]
#[inline(never)]
fn rvi_wide(prices: [&[f64]; 4], n: usize, row: usize) -> f64 {
    let Some((num, den)) = rvi_wide_parts(prices, n, row) else {
        return f64::NAN;
    };
    QuotientSum::ratio_of_sums(num, den)
}

#[cold]
#[inline(never)]
fn rvi_wide_parts([open, high, low, close]: [&[f64]; 4], n: usize, row: usize) -> Option<(WideSum, WideSum)> {
    if (row - (n + 2)..=row).any(|i| missing::any_of(&[open[i], high[i], low[i], close[i]])) {
        return None;
    }
    let sum = |left: &[f64], right: &[f64]| {
        let weights = [1.0, 2.0, 2.0, 1.0];
        let mut total = WideSum::default();
        for i in row + 1 - n..=row {
            for (lag, weight) in weights.into_iter().enumerate() {
                total.add(Wide::difference(left[i - lag], right[i - lag]) * Wide::of(weight));
            }
        }
        total
    };
    Some((sum(close, open), sum(high, low)))
}

#[cold]
#[inline(never)]
pub(super) fn rvi_signal_wide(rows: [f64; 4], prices: [&[f64]; 4], n: usize, row: usize) -> f64 {
    if rows.iter().all(|v| v.is_finite()) {
        return resume::swma4_wide(rows);
    }
    let mut sum = QuotientSum::default();
    for (lag, (value, weight)) in rows.into_iter().zip([1.0, 2.0, 2.0, 1.0]).enumerate() {
        let weight = Wide::of(weight);
        if value.is_finite() {
            sum.add_product(Wide::of(value), weight);
        } else if let Some((num, den)) = rvi_wide_parts(prices, n, row - lag) {
            sum.add_weighted_sum_ratio(num, den, weight);
        } else {
            return f64::NAN;
        }
    }
    sum.divided_by(Wide::of(6.0))
}

/// RVI signal line = `swma4(RVI)`. Source: Fidelity / MetaTrader — Relative Vigor Index.
pub fn relative_vigor_signal(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    origin: usize,
) -> Vec<f64> {
    relative_vigor_signal_pass(open, high, low, close, n, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn relative_vigor_signal_pass<S: crate::pass::StateSink>(open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    origin: usize, states: &mut S) -> Vec<f64> {
    relative_vigor_signal_pass_with(open, high, low, close, n, origin, false, states)
}

/// Batch pass with its original prices known bounded when `bounded` is true.
#[allow(clippy::too_many_arguments)]
pub fn relative_vigor_signal_pass_with<S: crate::pass::StateSink>(open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    origin: usize, bounded: bool, states: &mut S) -> Vec<f64> {
    relative_vigor_batch([open, high, low, close], n, origin, Some(bounded), true, states)
}
