//! Hull Moving Average (TradingView `ta.hma`): `WMA(2·WMA(close, n/2) − WMA(close, n), round(√n))`.

use super::{read_wma_state, wma_initial, wma_pass, wma_row, WMA_STATE};
use crate::guard::{ring_push, state_after};
use crate::missing;

/// HMA's blend `2·WMA(n/2) − WMA(n)`, the one owner of it for the full computation and
/// the step; finite averages whose blend overflows although it is a number are blended
/// scaled into range ([`volas_numeric::scale::widened`]).
#[inline(always)]
fn hma_blend(half: f64, full: f64) -> f64 {
    let value = hma_blend_of(half, full);
    if value.is_finite() { value } else { hma_blend_wide(half, full) }
}

/// [`hma_blend`] in plain arithmetic.
#[inline(always)]
fn hma_blend_of(half: f64, full: f64) -> f64 {
    2.0 * half - full
}

#[cold]
#[inline(never)]
fn hma_blend_wide(half: f64, full: f64) -> f64 {
    volas_numeric::scale::widened([half, full], 1, |[half, full]| hma_blend_of(half, full))
}

/// [`hma`]'s state parts: `(period / 2, round(√period))`.
fn hma_parts(period: usize) -> (usize, usize) {
    (period / 2, (period as f64).sqrt().round() as usize)
}

/// The length of [`hma`]'s state.
#[doc(hidden)]
pub fn hma_state_len(period: usize) -> usize {
    if period == 1 { 0 } else { 3 * WMA_STATE + hma_parts(period).1 }
}

/// Recover a single HMA row whose intermediate `2·WMA(n/2) − WMA(n)` blend exceeded
/// `f64::MAX`: scale its `period + sq − 1` input window by `2^-4` so every blend stays
/// finite, then restore the final weighted average by `2^4`.
#[cold]
#[inline(never)]
fn hma_recover_row(close: &[f64], period: usize, i: usize) -> f64 {
    let (half, sq) = hma_parts(period);
    let span = period + sq - 1;
    let slice = &close[i + 1 - span..=i];
    if slice.iter().any(|x| !x.is_finite()) {
        return f64::NAN;
    }
    let scaled: Vec<f64> = slice.iter().map(|&x| x * 0.0625).collect();
    let wh = wma_pass(&scaled, half, 0, &mut ());
    let wf = wma_pass(&scaled, period, 0, &mut ());
    let raw: Vec<f64> = (0..span)
        .map(|k| if k + 1 < period { f64::NAN } else { hma_blend_of(wh[k], wf[k]) })
        .collect();
    wma_pass(&raw, sq, 0, &mut ())[span - 1] * 16.0
}

#[cold]
#[inline(never)]
fn hma_repair(close: &[f64], period: usize, sq: usize, raw: &[f64], values: &mut [f64]) {
    let start = period + sq - 2;
    for i in start..close.len() {
        if values[i].is_nan() && raw[i + 1 - sq..=i].iter().any(|x| x.is_infinite()) {
            values[i] = hma_recover_row(close, period, i);
        }
    }
}

/// Hull Moving Average (TradingView `ta.hma`): `WMA(2·WMA(close, n/2) −
/// WMA(close, n), round(√n))`, with `n/2` floored. Lower lag than a plain WMA.
/// Row 0 is at absolute position `origin`. Lookback `n + round(√n) − 2`.
pub fn hma(close: &[f64], period: usize, origin: usize) -> Vec<f64> {
    hma_pass(close, period, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn hma_pass<S: crate::pass::StateSink>(
    close: &[f64],
    period: usize,
    origin: usize,
    states: &mut S,
) -> Vec<f64> {
    let n = close.len();
    if period == 0 || period > n {
        return vec![f64::NAN; n];
    }
    // period 1 is degenerate (half = 0 → `wma(close, 0)` is all-NaN); like the rest of
    // the MA family at period 1, keep finite inputs and publish missing otherwise.
    if period == 1 {
        if S::CAPTURE {
            let mut end = 0;
            while end < n {
                end = states.next_end(end + 1, n);
                states.record_sized(end - 1, n, 0, |_| {});
            }
        }
        return close.iter().map(|&v| missing::term(&[v], v)).collect();
    }
    let (half, sq) = hma_parts(period);
    let (mut a, mut b, mut c) = (states.child(), states.child(), states.child());
    let wma_half = wma_pass(close, half, origin, &mut a);
    let wma_full = wma_pass(close, period, origin, &mut b);
    let raw = volas_numeric::algebra::compose(
        n,
        period - 1,
        false,
        |i| hma_blend_of(wma_half[i], wma_full[i]),
        |i| hma_blend(wma_half[i], wma_full[i]),
    );
    let mut values = wma_pass(&raw, sq, origin, &mut c);
    if raw[period - 1..].iter().any(|x| x.is_infinite()) {
        hma_repair(close, period, sq, &raw, &mut values);
    }
    states.compose(n, &[&a, &b, &c], sq, |end, out| crate::guard::append_ring(out, &raw, end, sq));
    values
}

/// [`hma`]'s state after the rows of `close` (row 0 at absolute position `origin`).
pub fn hma_state(close: &[f64], period: usize, _origin: usize) -> Option<Vec<f64>> {
    if period == 1 { return (!close.is_empty()).then(Vec::new); }
    if period == 0 || hma_parts(period).1 > close.len() {
        return None;
    }
    let mut init = [wma_initial(), wma_initial(), wma_initial()].concat();
    init.resize(hma_state_len(period), 0.0);
    state_after(init, close.len(), |row, prev, next| hma_step(close, period, row, prev, next))
}

/// One row of [`hma`] at `row`, from `state` into `next`.
pub fn hma_step(
    close: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if period == 0 || row >= close.len() || state.len() != hma_state_len(period) || next.len() != state.len() {
        return None;
    }
    if period == 1 { return Some(missing::term(&close[row..row + 1], close[row])); }
    let (half, sq) = hma_parts(period);
    let c = |j: usize| close[j];
    let (s_half, rest) = state.split_at(WMA_STATE);
    let (s_full, rest) = rest.split_at(WMA_STATE);
    let (s_out, ring) = rest.split_at(WMA_STATE);
    let mut staged = [0.0; 3 * WMA_STATE];
    let (n_half, nrest) = staged.split_at_mut(WMA_STATE);
    let (n_full, nrest) = nrest.split_at_mut(WMA_STATE);
    let n_out = nrest;
    let wh = wma_row(half, row, &c, s_half, n_half)?;
    let wf = wma_row(period, row, &c, s_full, n_full)?;
    let raw = hma_blend(wh, wf);
    // the blend at row j: `ring` holds rows `row-sq .. row-1`, oldest first
    let blend = |j: usize| if j == row { raw } else { ring[sq - (row - j)] };
    let mut value = wma_row(sq, row, &blend, s_out, n_out)?;
    if value.is_nan() && row + 1 >= period + sq - 1 && (row + 1 - sq..=row).any(|j| blend(j).is_infinite()) {
        value = hma_recover_row(close, period, row);
    }
    next[..3 * WMA_STATE].copy_from_slice(&staged);
    ring_push(ring, raw, &mut next[3 * WMA_STATE..]);
    Some(value)
}

#[doc(hidden)]
pub fn hma_state_admits(period: usize, state: &[f64]) -> bool {
    if period == 1 { return state.is_empty(); }
    if period == 0 || state.len() != hma_state_len(period) {
        return false;
    }
    let (half, sq) = hma_parts(period);
    read_wma_state(half, &state[..WMA_STATE]).is_some()
        && read_wma_state(period, &state[WMA_STATE..2 * WMA_STATE]).is_some()
        && read_wma_state(sq, &state[2 * WMA_STATE..3 * WMA_STATE]).is_some()
}
