//! EFI (Elder Force Index): the EMA of each bar's force, carried at its scale
//! ([`Scaled`]) — its full computation, state and resumes.
use crate::range::Scaled;
use crate::raw::{kernels, smoothing};

/// EFI Elder Force Index: `EMA_n((C - prev C) * volume)`.
/// Source: StockCharts / Investopedia — Force Index.
pub fn efi(close: &[f64], volume: &[f64], n: usize) -> Vec<f64> {
    // the plain forces; a force past the range stays in the EMA for good, so only
    // where the last value is not a number does the pass run at the EMA's scale
    let out = super::super::ema(&efi_forces(close, volume, 1.0), n);
    if out.last().is_none_or(|v| v.is_finite()) { out } else { efi_scaled(close, volume, n) }
}

/// [`efi`] with its EMA carried at its scale ([`Scaled`]): the same values wherever the
/// plain EMA held.
#[cold]
#[inline(never)]
fn efi_scaled(close: &[f64], volume: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; close.len()];
    efi_run(close, volume, n, |i, e| out[i] = e.value());
    out
}

/// EFI's EMA from its seed on, each row's [`Scaled`] EMA handed to `each`; the EMA as
/// of the last row, or `None` before it seeds. The seed is the plain mean of the first
/// `n` forces ([`kernels::sma_seed`]) — or, where finite prices and volumes carry a
/// force past the range, the mean of the lowered forces, carried lowered.
fn efi_run(close: &[f64], volume: &[f64], n: usize, mut each: impl FnMut(usize, &Scaled<1>)) -> Option<Scaled<1>> {
    let (si, mean) = kernels::sma_seed(&efi_forces(close, volume, 1.0), n)?;
    let mut e = if mean.is_finite() { Scaled::plain([mean]) } else { efi_lowered_seed(close, volume, n, mean) };
    each(si, &e);
    let k = smoothing::ema_k(n);
    for i in si + 1..close.len() {
        efi_step(&mut e, close[i], close[i - 1], volume[i], k);
        each(i, &e);
    }
    Some(e)
}

/// The seed of [`efi_run`] whose plain mean `mean` is not a number: lowered, from the
/// forces lowered by `2⁶⁴` — their missing rows the same, so they seed at the same row.
#[cold]
#[inline(never)]
fn efi_lowered_seed(close: &[f64], volume: &[f64], n: usize, mean: f64) -> Scaled<1> {
    let (_, lowered) = kernels::sma_seed(&efi_forces(close, volume, crate::range::lower(1.0)), n).unwrap_or((0, mean));
    Scaled::lowered([lowered])
}

/// EFI's force series `(C − prev C)·volume` (`NaN` at the first bar), its prices taken
/// at `scale`.
fn efi_forces(close: &[f64], volume: &[f64], scale: f64) -> Vec<f64> {
    (0..close.len()).map(|i| if i > 0 { (close[i] * scale - close[i - 1] * scale) * volume[i] } else { f64::NAN }).collect()
}

/// One EFI step: the EMA of the bar's force `(close − prev)·volume`, the force formed at
/// the EMA's scale. The one owner of the step for the full computation, its state and
/// every resume.
#[inline(always)]
fn efi_step(e: &mut Scaled<1>, close: f64, prev: f64, volume: f64, k: f64) {
    e.advance(|[e], scale| [smoothing::ema_plain(e, (close * scale - prev * scale) * volume, k)]);
}

/// `[efi_ema, scale, prev_close]` after a full [`efi`] (the EMA's [`Scaled`] words), or
/// `None` before the EMA seeds.
pub fn efi_final_state(close: &[f64], volume: &[f64], n: usize) -> Option<Vec<f64>> {
    Some(efi_run(close, volume, n, |_, _| {})?.state_with(&[close[close.len() - 1]]))
}

/// Resume [`efi`] from `[efi_ema_{from-1}, scale, close_{from-1}]` over `[from, n)`. Rebuilds the
/// raw force term from the carried prev close, then advances the EMA with the same
/// step ([`efi_step`]) as the kernel.
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn efi_resume(
    close: &[f64],
    volume: &[f64],
    n: usize,
    from: usize,
    state: &[f64; 3],
    out: &mut Vec<f64>,
) -> Vec<f64> {
    let k = smoothing::ema_k(n);
    let mut e = Scaled::<1>::from_state(state);
    let mut prev = state[2];
    out.reserve(close.len().saturating_sub(from));
    for i in from..close.len() {
        efi_step(&mut e, close[i], prev, volume[i], k);
        out.push(e.value());
        prev = close[i];
    }
    e.state_with(&[prev])
}

/// Scalar single-row twin of [`efi_resume`]: rebuild the raw force term from the carried
/// prev close, then one EMA step; the state as of `row` is written into `next`
/// (same length). Bit-identical to one loop iteration.
pub fn efi_resume_one(
    close: &[f64],
    volume: &[f64],
    n: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if row == 0 || state.len() != Scaled::<1>::WORDS + 1 || next.len() != state.len() || row >= close.len() {
        return None;
    }
    let mut e = Scaled::<1>::from_state(state);
    efi_step(&mut e, close[row], state[2], volume[row], smoothing::ema_k(n));
    e.write_state(&[close[row]], next);
    Some(e.value())
}
