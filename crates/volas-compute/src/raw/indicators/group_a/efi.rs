//! EFI (Elder Force Index): the EMA of each bar's force, with continuation state.
use crate::pass::StateSink;
use volas_core::{Result, materialization::AdmittedWorkspace};
use crate::raw::smoothing::{SmoothingCodec, SmoothingState};
use volas_numeric::wide::Wide;

const STATE: usize = SmoothingCodec::WORDS + 1;

/// EFI Elder Force Index: `EMA_n((C - prev C) * volume)`.
/// Source: StockCharts / Investopedia — Force Index.
pub fn efi(close: &[f64], volume: &[f64], n: usize) -> Vec<f64> {
    efi_pass(close, volume, n, &mut ())
}

#[doc(hidden)]
pub fn efi_pass(close: &[f64], volume: &[f64], n: usize, sink: &mut impl StateSink) -> Vec<f64> {
    if close.len() != volume.len() { return Vec::new(); }
    let Some(mut out) = sink.output(close.len(), f64::NAN) else { return Vec::new(); };
    let live = sink.resident_bytes().max(out.capacity() as u128 * 8);
    let Some(mut forces) = crate::pass::scratch(sink, close.len(), live) else { return Vec::new(); };
    efi_run(close, volume, n, &mut forces, |i, value| out[i] = value);
    out
}

/// Seed and advance with the same state carried by resumed rows. Only the
/// current force can select extended arithmetic after the seed.
fn efi_run(close: &[f64], volume: &[f64], n: usize, forces: &mut Vec<f64>, mut each: impl FnMut(usize, f64)) -> Option<SmoothingState> {
    let codec = SmoothingCodec::ema(n);
    let mut maximum = 0;
    forces.resize(1.min(close.len()), f64::NAN);
    forces.extend((1..close.len()).map(|i| {
        let force = (close[i] - close[i - 1]) * volume[i];
        maximum = maximum.max(force.abs().to_bits());
        force
    }));
    if maximum >= f64::INFINITY.to_bits() {
        volas_numeric::algebra::settle(forces, 1, |i| efi_force(close[i], close[i - 1], volume[i]));
    }
    let (seed, mut ema) = codec.start(forces)?;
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
    try_efi_final_state(close, volume, n, None).ok().flatten()
}

#[doc(hidden)]
pub fn try_efi_final_state(close: &[f64], volume: &[f64], n: usize, workspace: Option<AdmittedWorkspace>) -> Result<Option<Vec<f64>>> {
    if close.len() != volume.len() || close.len() <= n || n == 0 { return Ok(None); }
    let mut forces = reserve(close.len(), workspace.as_ref(), 0)?;
    let Some(ema) = efi_run(close, volume, n, &mut forces, |_, _| {}) else { return Ok(None); };
    drop(forces);
    let mut state = reserve(STATE, workspace.as_ref(), 0)?;
    efi_state(ema, close[close.len() - 1], &mut state);
    Ok(Some(state))
}

fn reserve(count: usize, workspace: Option<&AdmittedWorkspace>, live: u128) -> Result<Vec<f64>> {
    match workspace {
        Some(workspace) => workspace.alloc_vec(count, live),
        None => volas_core::reserve_rows(count, "EFI buffer"),
    }
}

fn efi_state(ema: SmoothingState, prev: f64, state: &mut Vec<f64>) {
    ema.snapshot_into(state);
    state.push(prev);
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
    try_efi_resume(close, volume, n, from, state, out, None).ok().flatten()
}

#[doc(hidden)]
pub fn try_efi_resume(
    close: &[f64], volume: &[f64], n: usize, from: usize, state: &[f64; STATE], out: &mut Vec<f64>,
    workspace: Option<AdmittedWorkspace>,
) -> Result<Option<Vec<f64>>> {
    if n == 0 || from == 0 || from > close.len() || close.len() != volume.len() { return Ok(None); }
    let Some((mut ema, mut prev)) = efi_decode::<false>(state) else { return Ok(None); };
    let codec = SmoothingCodec::ema(n);
    let live = size_of_val(state) as u128;
    let mut next = reserve(STATE, workspace.as_ref(), live + out.capacity() as u128 * 8)?;
    let additional = close.len() - from;
    if let Some(workspace) = workspace {
        workspace.reserve(out, additional, live + next.capacity() as u128 * 8)?;
    } else {
        volas_core::reserve_row_storage(additional, "EFI values", |n| out.try_reserve_exact(n))?;
    }
    for (&current, &v) in close[from..].iter().zip(&volume[from..]) {
        out.push(efi_step(codec, &mut ema, current, prev, v, efi_force(current, prev, v)));
        prev = current;
    }
    efi_state(ema, prev, &mut next);
    Ok(Some(next))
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
