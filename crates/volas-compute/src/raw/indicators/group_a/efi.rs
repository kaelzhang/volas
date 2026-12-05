//! EFI (Elder Force Index): the EMA of each bar's force, with continuation state.
use crate::raw::smoothing::{SmoothingCodec, SmoothingState};
use volas_numeric::wide::Wide;

const STATE: usize = SmoothingCodec::WORDS + 1;

/// EFI Elder Force Index: `EMA_n((C - prev C) * volume)`.
/// Source: StockCharts / Investopedia — Force Index.
pub fn efi(close: &[f64], volume: &[f64], n: usize) -> Vec<f64> {
    if close.len() != volume.len() { return Vec::new(); }
    let mut out = vec![f64::NAN; close.len()];
    efi_run(close, volume, n, |i, value| out[i] = value);
    out
}

/// Seed and advance with the same state carried by resumed rows. Only the
/// current force can select extended arithmetic after the seed.
fn efi_run(close: &[f64], volume: &[f64], n: usize, mut each: impl FnMut(usize, f64)) -> Option<SmoothingState> {
    let codec = SmoothingCodec::ema(n);
    let forces = volas_numeric::algebra::compose(close.len(), 1, false,
        |i| (close[i] - close[i - 1]) * volume[i],
        |i| efi_force(close[i], close[i - 1], volume[i]));
    let (seed, mut ema) = codec.start(&forces)?;
    if !ema.value().is_finite() {
        ema = efi_wide_seed(close, volume, &forces[..=seed], n);
    }
    each(seed, ema.value());
    for i in seed + 1..close.len() {
        each(i, efi_step(codec, &mut ema, close[i], close[i - 1], volume[i], forces[i]));
    }
    Some(ema)
}

#[cold]
#[inline(never)]
fn efi_wide_seed(close: &[f64], volume: &[f64], forces: &[f64], n: usize) -> SmoothingState {
    let mut sum = Wide::of(0.0);
    for (i, &force) in forces.iter().enumerate().skip(1) {
        if !force.is_nan() {
            sum = sum + efi_wide_force(close[i], close[i - 1], volume[i], force);
        }
    }
    SmoothingState::from_wide(sum / n as f64)
}

#[inline(always)]
fn efi_force(close: f64, prev: f64, volume: f64) -> f64 {
    let force = (close - prev) * volume;
    if force.is_nan() && volume == 0.0 && close.is_finite() && prev.is_finite() {
        // Only a finite difference that overflowed can reach this branch.
        1.0f64.copysign(close - prev) * volume
    } else {
        force
    }
}

fn efi_wide_force(close: f64, prev: f64, volume: f64, force: f64) -> Wide {
    if force.is_finite() || ![close, prev, volume].iter().all(|x| x.is_finite()) {
        Wide::of(force)
    } else {
        Wide::difference(close, prev) * Wide::of(volume)
    }
}

#[inline]
fn efi_step(codec: SmoothingCodec, ema: &mut SmoothingState, close: f64, prev: f64, volume: f64, force: f64) -> f64 {
    if force.is_infinite() {
        efi_step_wide(codec, ema, close, prev, volume, force)
    } else {
        codec.advance(ema, force)
    }
}

#[cold]
#[inline(never)]
fn efi_step_wide(codec: SmoothingCodec, ema: &mut SmoothingState, close: f64, prev: f64, volume: f64, force: f64) -> f64 {
    codec.advance_extended(ema, efi_wide_force(close, prev, volume, force))
}

/// Continuation state after a full [`efi`], or `None` before the EMA seeds.
pub fn efi_final_state(close: &[f64], volume: &[f64], n: usize) -> Option<Vec<f64>> {
    if close.len() != volume.len() { return None; }
    let ema = efi_run(close, volume, n, |_, _| {})?;
    Some(efi_state(ema, *close.last()?))
}

fn efi_state(ema: SmoothingState, prev: f64) -> Vec<f64> {
    let mut state = Vec::with_capacity(STATE);
    ema.snapshot_into(&mut state);
    state.push(prev);
    state
}

fn efi_decode<const COMPLETE: bool>(state: &[f64]) -> Option<(SmoothingState, f64)> {
    let (&prev, ema) = state.split_last()?;
    if COMPLETE && !prev.is_finite() { return None; }
    Some((SmoothingState::decode_in::<COMPLETE, true>(ema)?, prev))
}

/// Resume [`efi`] over `[from, close.len())` from its carried state.
/// Returns `None` without changing `out` if the input extents or periods are invalid.
pub fn efi_resume(
    close: &[f64],
    volume: &[f64],
    n: usize,
    from: usize,
    state: &[f64; STATE],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if n == 0 || from == 0 || from > close.len() || close.len() != volume.len() { return None; }
    let (mut ema, mut prev) = efi_decode::<false>(state)?;
    let codec = SmoothingCodec::ema(n);
    out.reserve(close.len() - from);
    for (&current, &v) in close[from..].iter().zip(&volume[from..]) {
        out.push(efi_step(codec, &mut ema, current, prev, v, efi_force(current, prev, v)));
        prev = current;
    }
    Some(efi_state(ema, prev))
}

/// Continue EFI for one row, updating the scaled EMA and the previous close.
pub fn efi_resume_one(
    close: &[f64],
    volume: &[f64],
    n: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if n == 0 || close.len() != volume.len() || row == 0 || next.len() != STATE || row >= close.len() {
        return None;
    }
    let (mut ema, prev) = efi_decode::<false>(state)?;
    let current = close[row];
    let v = volume[row];
    let value = efi_step(SmoothingCodec::ema(n), &mut ema, current, prev, v, efi_force(current, prev, v));
    let (words, last) = next.split_at_mut(SmoothingCodec::WORDS);
    ema.write_snapshot(words);
    last[0] = current;
    Some(value)
}

#[doc(hidden)]
pub fn efi_state_admits(state: &[f64]) -> bool {
    efi_decode::<true>(state).is_some()
}
