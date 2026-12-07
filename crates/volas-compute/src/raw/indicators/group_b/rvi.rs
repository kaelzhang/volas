//! Relative Vigor Index and its signal, with batch continuation states.

use super::resume;
use volas_numeric::algebra::{ratio_needs_recovery, WEIGHTED_FLOOR};
use crate::missing;
use volas_numeric::quotient::QuotientSum;
use volas_numeric::wide::{Wide, WideSum};
use crate::raw::kernels;

/// 4-bar symmetric weighted MA, weights `[1, 2, 2, 1] / 6` (newest first); NaN until 3 prior
/// bars exist. The RVI numerator / denominator / signal smoother.
#[inline(never)]
fn swma4_signal(
    mut line: Vec<f64>, bounded: bool, first_ready: usize,
    recover: impl Fn([f64; 4], usize) -> f64,
) -> Vec<f64> {
    if !bounded {
        let rows = |i: usize| resume::swma4_rows(|j| line[j], i);
        let mut out = volas_numeric::algebra::compose_rows(line.len(), 3, |i| resume::swma4_mean(rows(i), f64::is_finite));
        let first = first_ready.min(out.len());
        if volas_core::missing::any_missing(&out[first..]) {
            volas_numeric::algebra::settle(&mut out, first, |i| recover(rows(i), i));
        }
        return out;
    }

    // Opposite non-finite operands make the sum NaN. Finite inputs cannot
    // overflow in this path, so a symmetric result only needs the NaN test.
    let mean = |rows| resume::swma4_mean(rows, |value| !value.is_nan());
    // Read the history before overwriting the rightmost four outputs.
    let mut end = line.len();
    while end >= 7 {
        let start = end - 4;
        let rows = &line[start - 3..end];
        let out = std::array::from_fn::<_, 4, _>(|i| {
            mean([rows[i + 3], rows[i + 2], rows[i + 1], rows[i]])
        });
        line[start..end].copy_from_slice(&out);
        end = start;
    }
    for i in (3..end).rev() {
        line[i] = mean(resume::swma4_rows(|j| line[j], i));
    }
    line[..3.min(end)].fill(f64::NAN);
    line
}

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

/// Materialize an RVI line and its continuation states. A decided band keeps
/// the caller's guarantee or general arithmetic. An undecided frame band
/// is checked while forming the two series of price differences.
#[doc(hidden)]
pub fn relative_vigor_batch(prices: [&[f64]; 4], n: usize, origin: usize, band: Option<bool>,
    signal: bool, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&prices) { return Vec::new(); }
    if !signal {
        return rvi_line(prices, n, origin, band, states).0;
    }
    let mut stage = states.child();
    let (rvi, bounded) = rvi_line(prices, n, origin, band, &mut stage);
    let len = rvi.len();
    states.compose(len, &[&stage], 3, |end, out| crate::guard::append_ring(out, &rvi, end, 3));
    // In-band prices are multiples of 2^-452. A four-bar mean lies
    // on a grid of 2^-507 and the SMA divides by at most 2^64.
    // A finite quotient fits below 2^980 even with six units of
    // signal weight. In this band, infinity comes from a zero denominator.
    swma4_signal(rvi, bounded, n.saturating_add(5), |rows, row| rvi_signal_wide(rows, prices, n, row))
}

fn rvi_line(prices: [&[f64]; 4], n: usize,
    origin: usize, band: Option<bool>, states: &mut impl crate::pass::StateSink) -> (Vec<f64>, bool) {
    let (mut terms, bounded) = rvi_differences(prices, band);
    if bounded {
        smooth_differences::<true>(&mut terms);
    } else {
        smooth_differences::<false>(&mut terms);
    }
    let line = if bounded {
        // The means stay finite after warm-up. Mark windows that need the
        // same tiny-operand recovery as the generic batch and row paths.
        let mut line = kernels::sma_internal_pair(&terms, n, origin, 3, states, |pair| {
            rvi_finite_ratio(pair, true, || f64::NAN)
        });
        rvi_recover_cancellation(&mut line, prices, n);
        line
    } else {
        let means = kernels::sma_internal_pair(&terms, n, origin, 3, states, |pair| pair);
        rvi_settle(means, prices, n)
    };
    (line, bounded)
}

#[cold]
#[inline(never)]
fn rvi_recover_cancellation(line: &mut [f64], prices: [&[f64]; 4], n: usize) {
    let first = if n == 0 { line.len() } else { n.saturating_add(2).min(line.len()) };
    let line = &mut line[first..];
    if !volas_core::missing::any_missing(line) { return; }
    let [open, high, low, close] = prices;
    let mut flat_through = 0;
    for (offset, ratio) in line.iter_mut().enumerate() {
        if ratio.is_nan() {
            let row = first + offset;
            let start = row - (n + 2);
            // A run of genuinely flat windows only needs to inspect each bar once.
            if (start.max(flat_through)..=row).all(|i| close[i] == open[i] && high[i] == low[i]) {
                flat_through = row + 1;
            } else {
                *ratio = rvi_wide(prices, n, row);
            }
        }
    }
}

fn smooth_differences<const FINITE: bool>(terms: &mut [[f64; 2]]) {
    for i in (3..terms.len()).rev() {
        terms[i] = std::array::from_fn(|part| {
            let rows = resume::swma4_rows(|j| terms[j][part], i);
            let mean = resume::swma4_mean(rows, |value| FINITE || value.is_finite());
            if FINITE || mean.is_finite() { mean } else { resume::swma4_wide(rows) }
        });
    }
    let first = terms.len().min(3);
    terms[..first].fill([f64::NAN; 2]);
}

/// The difference pass already reads every price. Learn the range proof there
/// and only revisit an IEEE difference that might read a non-finite price.
fn rvi_differences([open, high, low, close]: [&[f64]; 4], band: Option<bool>) -> (Vec<[f64; 2]>, bool) {
    let len = close.len();
    let rows = close.iter().zip(&open[..len]).zip(&high[..len]).zip(&low[..len]);
    if let Some(bounded) = band {
        let diffs = rows.map(|(((&c, &o), &h), &l)| {
            let [co, hl] = [c - o, h - l];
            if bounded {
                [co, hl]
            } else {
                [missing::term(&[c, o], co), missing::term(&[h, l], hl)]
            }
        }).collect();
        return (diffs, bounded);
    }

    use volas_core::missing::{INPUT_MAGNITUDE_FLOOR as FLOOR, INPUT_MAGNITUDE_LIMIT as LIMIT};
    let outside = |x: f64| {
        let mag = x.to_bits() & i64::MAX as u64;
        if mag.wrapping_sub(FLOOR.to_bits()) > LIMIT.to_bits() - FLOOR.to_bits() { mag } else { 0 }
    };
    let mut outside_band = 0;
    let mut diffs = Vec::with_capacity(len);
    diffs.extend(rows.map(|(((&c, &o), &h), &l)| {
        outside_band |= outside(c) | outside(o) | outside(h) | outside(l);
        [c - o, h - l]
    }));
    if outside_band != 0 && volas_core::missing::any_missing(diffs.as_flattened()) {
        settle_differences(&mut diffs, [open, high, low, close]);
    }
    (diffs, outside_band == 0)
}

#[cold]
#[inline(never)]
fn settle_differences(diffs: &mut [[f64; 2]], [open, high, low, close]: [&[f64]; 4]) {
    for (i, [co, hl]) in diffs.iter_mut().enumerate() {
        *co = missing::term(&[close[i], open[i]], *co);
        *hl = missing::term(&[high[i], low[i]], *hl);
    }
}

#[cold]
#[inline(never)]
fn rvi_settle(means: Vec<[f64; 2]>, prices: [&[f64]; 4], n: usize) -> Vec<f64> {
    means.into_iter().enumerate().map(|(i, pair)| rvi_ratio(pair, prices, n, i)).collect()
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
