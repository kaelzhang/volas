//! EFI (Elder Force Index): the EMA of each bar's force, with continuation state.
use crate::raw::{kernels, smoothing};
use volas_numeric::ieee::shift_wide_exp;
use volas_numeric::wide::Wide;

/// EFI Elder Force Index: `EMA_n((C - prev C) * volume)`.
/// Source: StockCharts / Investopedia — Force Index.
pub fn efi(close: &[f64], volume: &[f64], n: usize) -> Vec<f64> {
    if close.len() != volume.len() { return Vec::new(); }
    let forces = efi_forces(close, volume);
    let out = super::super::ema(&forces, n);
    // At unit weight an overflowing force does not poison later values.
    if out.last().is_none_or(|v| v.is_finite()) && (n != 1 || !forces.iter().any(|f| f.is_infinite())) {
        out
    } else { efi_scaled(close, volume, &forces, n) }
}

#[cold]
#[inline(never)]
fn efi_scaled(close: &[f64], volume: &[f64], forces: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; close.len()];
    efi_run(close, volume, forces, n, |i, value| out[i] = value);
    out
}

/// The first EMA is the mean of the first n forces in their original order.
/// The later EMA steps share the same arithmetic with both continuation paths.
fn efi_run(close: &[f64], volume: &[f64], forces: &[f64], n: usize, mut each: impl FnMut(usize, f64)) -> Option<[f64; 2]> {
    let (si, mean) = kernels::sma_seed(forces, n)?;
    let mut state = if mean.is_finite() { [mean, 0.0] } else { efi_wide_seed(close, volume, forces, si, n) };
    each(si, shift_wide_exp(state[0], state[1] as i64));
    let k = smoothing::ema_k(n);
    for i in si + 1..close.len() {
        each(i, efi_step(&mut state, close[i], close[i - 1], volume[i], k));
    }
    Some(state)
}

#[cold]
#[inline(never)]
fn efi_wide_seed(close: &[f64], volume: &[f64], forces: &[f64], last: usize, n: usize) -> [f64; 2] {
    let mut sum = Wide::of(0.0);
    for i in 1..=last {
        if !forces[i].is_nan() {
            let term = efi_wide_force(close[i], close[i - 1], volume[i], forces[i]);
            sum = sum + term;
        }
    }
    let avg = sum / Wide::of(n as f64);
    avg.try_words().unwrap_or([avg.value(), 0.0])
}

fn efi_forces(close: &[f64], volume: &[f64]) -> Vec<f64> {
    volas_numeric::algebra::compose(close.len(), 1, false,
        |i| (close[i] - close[i - 1]) * volume[i],
        |i| efi_force(close[i], close[i - 1], volume[i]))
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

#[inline(always)]
fn efi_step(state: &mut [f64; 2], close: f64, prev: f64, volume: f64, k: f64) -> f64 {
    let force = efi_force(close, prev, volume);
    let value = smoothing::ema_plain(state[0], force, k);
    if state[1] == 0.0 && value.is_finite() {
        state[0] = value;
        value
    } else {
        efi_step_wide(state, close, prev, volume, k, force)
    }
}

#[cold]
#[inline(never)]
fn efi_step_wide(state: &mut [f64; 2], close: f64, prev: f64, volume: f64, k: f64, force: f64) -> f64 {
    let force = efi_wide_force(close, prev, volume, force);
    if k == 1.0 {
        let [value, power] = force.try_words().unwrap_or([force.value(), 0.0]);
        let value = smoothing::ema_identity(value);
        *state = [value, power];
        return shift_wide_exp(value, power as i64);
    }
    let value = Wide::from_words(*state)
        .unwrap_or(Wide::NAN)
        .combine(force, |previous, current| smoothing::ema_blend_plain(previous, current, k));
    *state = value.try_words().unwrap_or([value.value(), 0.0]);
    value.value()
}

/// `[efi_ema, exponent, prev_close]` after a full [`efi`], or `None` before the EMA seeds.
pub fn efi_final_state(close: &[f64], volume: &[f64], n: usize) -> Option<Vec<f64>> {
    if close.len() != volume.len() { return None; }
    let [ema, exponent] = efi_run(close, volume, &efi_forces(close, volume), n, |_, _| {})?;
    Some(vec![ema, exponent, close[close.len() - 1]])
}

fn efi_decode<const COMPLETE: bool>(state: &[f64]) -> Option<[f64; 3]> {
    let &[value, power, prev] = state else { return None };
    let ok = if COMPLETE {
        Wide::admits_words([value, power]) && prev.is_finite()
    } else {
        Wide::from_words([value, power]).is_some()
    };
    ok.then_some([value, power, prev])
}

/// Resume [`efi`] from `[efi_ema_{from-1}, exponent, close_{from-1}]` over `[from, n)`.
/// Returns `None` without changing `out` if the input extents or periods are invalid.
pub fn efi_resume(
    close: &[f64],
    volume: &[f64],
    n: usize,
    from: usize,
    state: &[f64; 3],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if n == 0 || from == 0 || from > close.len() || close.len() != volume.len() { return None; }
    let [previous, exponent, prior] = efi_decode::<false>(state)?;
    let k = smoothing::ema_k(n);
    let tail = &close[from..];
    if tail.is_empty() {
        return Some(state.to_vec());
    }
    if exponent == 0.0 && n > 1 {
        let first = out.len();
        let mut ema = previous;
        let mut prev = prior;
        out.extend(tail.iter().zip(&volume[from..close.len()]).map(|(&current, &volume)| {
            ema = smoothing::ema_blend_plain(ema, (current - prev) * volume, k);
            prev = current;
            ema
        }));
        // A non-finite intermediate poisons a non-unit EMA. Replay only then.
        if ema.is_finite() {
            return Some(vec![ema, 0.0, prev]);
        }
        out.truncate(first);
    }
    Some(efi_resume_checked(close, volume, from, state, out, k))
}

#[cold]
#[inline(never)]
fn efi_resume_checked(
    close: &[f64], volume: &[f64], from: usize, state: &[f64; 3], out: &mut Vec<f64>, k: f64,
) -> Vec<f64> {
    let mut ema = [state[0], state[1]];
    let mut prev = state[2];
    out.reserve(close.len() - from);
    for i in from..close.len() {
        out.push(efi_step(&mut ema, close[i], prev, volume[i], k));
        prev = close[i];
    }
    vec![ema[0], ema[1], prev]
}

/// Continue EFI for one row, updating both EMA words and the previous close.
pub fn efi_resume_one(
    close: &[f64],
    volume: &[f64],
    n: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if n == 0 || close.len() != volume.len() || row == 0 || next.len() != 3 || row >= close.len() {
        return None;
    }
    let [value, power, prev] = efi_decode::<false>(state)?;
    let mut ema = [value, power];
    let value = efi_step(&mut ema, close[row], prev, volume[row], smoothing::ema_k(n));
    next.copy_from_slice(&[ema[0], ema[1], close[row]]);
    Some(value)
}

#[doc(hidden)]
pub fn efi_state_admits(state: &[f64]) -> bool {
    efi_decode::<true>(state).is_some()
}
