//! EFI (Elder Force Index): the EMA of each bar's force, with continuation state.
#[cfg(test)]
use crate::pass::StateSink;
#[cfg(test)]
use crate::raw::smoothing::{SmoothingCodec, Smoothed};
use volas_numeric::wide::Wide;

/// EFI Elder Force Index: `EMA_n((C - prev C) * volume)`.
/// Source: StockCharts / Investopedia — Force Index.
#[cfg(test)]
pub fn efi(close: &[f64], volume: &[f64], n: usize) -> Vec<f64> {
    efi_pass(close, volume, n, &mut ())
}

#[cfg(test)]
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
#[cfg(test)]
fn efi_run(close: &[f64], volume: &[f64], n: usize, forces: &mut Vec<f64>, mut each: impl FnMut(usize, f64)) -> Option<Smoothed> {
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
    let (seed, mut ema) = codec.start(forces.get(1..)?)?;
    let seed = seed + 1;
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
#[cfg(test)]
fn efi_wide_seed(close: &[f64], volume: &[f64], forces: &[f64], n: usize) -> Smoothed {
    let mut sum = Wide::of(0.0);
    for (i, &force) in forces.iter().enumerate().skip(1) {
        sum = sum + efi_wide_force(close[i], close[i - 1], volume[i], force);
    }
    Smoothed::from_wide(sum / n as f64)
}

#[inline(always)]
pub(crate) fn efi_force(close: f64, prev: f64, volume: f64) -> f64 {
    let force = (close - prev) * volume;
    if force.is_nan() && volume == 0.0 && close.is_finite() && prev.is_finite() {
        // Only a finite difference that overflowed can reach this branch.
        1.0f64.copysign(close - prev) * volume
    } else {
        force
    }
}

pub(crate) fn efi_wide_force(close: f64, prev: f64, volume: f64, force: f64) -> Wide {
    if force.is_finite() || ![close, prev, volume].iter().all(|x| x.is_finite()) {
        Wide::of(force)
    } else {
        Wide::difference(close, prev) * Wide::of(volume)
    }
}

#[inline]
#[cfg(test)]
fn efi_step(codec: SmoothingCodec, ema: &mut Smoothed, close: f64, prev: f64, volume: f64, force: f64) -> f64 {
    if force.is_infinite() {
        efi_step_wide(codec, ema, close, prev, volume, force)
    } else {
        codec.step(ema, force)
    }
}

#[cold]
#[inline(never)]
#[cfg(test)]
fn efi_step_wide(codec: SmoothingCodec, ema: &mut Smoothed, close: f64, prev: f64, volume: f64, force: f64) -> f64 {
    codec.advance_extended(ema, efi_wide_force(close, prev, volume, force), 1)
}
