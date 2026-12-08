//! Hull Moving Average (TradingView `ta.hma`): `WMA(2·WMA(close, n/2) − WMA(close, n), round(√n))`.

use super::{read_wma_state, wma_initial, wma_row, WMA_STATE};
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

fn hma_value(close: &[f64], period: usize, row: usize) -> f64 {
    let (half, outer) = hma_parts(period);
    let Some(start) = (row + 2).checked_sub(period + outer) else { return f64::NAN; };
    let hull = super::wma_weight_sum(period);
    let half_weight = super::wma_weight_sum(half);
    let weights = |index: usize, inner: usize| {
        let low = index.saturating_sub(inner - 1);
        let high = index.min(outer - 1);
        if low > high { return 0.0; }
        // Expand (j + 1) * (index - j + 1) and sum the consecutive weights.
        let first = (low + 1) as f64;
        let last = (high + 1) as f64;
        let count = (high - low + 1) as f64;
        let sum = count * (first + last) * 0.5;
        let squares = count * (first * first + first * last + last * last + (last - first) * 0.5) / 3.0;
        (index as f64 + 2.0) * sum - squares
    };
    let padding = period - half;
    super::super::finite_linear::project(
        close[start..=row].iter().enumerate().map(|(k, &value)| {
            let h = k.checked_sub(padding).map_or(0.0, |j| weights(j, half));
            let w = 2.0 * hull * h - half_weight * weights(k, period);
            (value, w)
        }),
        half_weight * hull * super::wma_weight_sum(outer),
    )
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
    _origin: usize,
    states: &mut S,
) -> Vec<f64> {
    let n = close.len();
    if period == 0 || period > n {
        return states.output(n, f64::NAN).unwrap_or_default();
    }
    if S::CAPTURE && period > 1 {
        return crate::raw::working_set::state_pass(n, hma_state_len(period), states, |_| {}, |row, prev, next| {
            hma_step(close, period, row, prev, next)
        });
    }
    let Some(mut values) = states.output(n, f64::NAN) else { return Vec::new(); };
    for (row, value) in values.iter_mut().enumerate() {
        *value = if period == 1 { missing::term(&[close[row]], close[row]) } else { hma_value(close, period, row) };
        if S::CAPTURE { states.record_sized(row, n, 0, |_| {}); }
    }
    values
}

/// The row output and, only when capturing, two carried state buffers.
#[doc(hidden)]
pub fn hma_workset(rows: usize, period: usize, capture: bool) -> crate::raw::KernelWorkset {
    let words = if capture && (2..=rows).contains(&period) { hma_state_len(period) } else { 0 };
    crate::raw::KernelWorkset::state_buffers(rows, words)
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
    wma_row(sq, row, &blend, s_out, n_out)?;
    let value = hma_value(close, period, row);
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
