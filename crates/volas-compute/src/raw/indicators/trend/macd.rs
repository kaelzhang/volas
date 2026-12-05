//! MACD line / signal / histogram and their state-carry resume.


use volas_numeric::scale::ScaledState;
use crate::raw::kernels;
use crate::raw::smoothing::{self, ema_k};

/// TA-Lib's price-oscillator rule (`APO`, `PPO`, `MACD`, `MACDEXT`): the slow average is
/// the one with the longer period — when `slow < fast` the two averages, each with what
/// it carries (`T`: its MA type, or nothing), are swapped, so the line is always the
/// shorter average minus the longer one. The one owner of that rule for the MACD kernels
/// here and the directive's generic-MA oscillators.
pub fn oscillator_order<T>(fast: (usize, T), slow: (usize, T)) -> ((usize, T), (usize, T)) {
    if slow.0 < fast.0 { (slow, fast) } else { (fast, slow) }
}

/// [`oscillator_order`] of two bare periods.
fn oscillator_periods(fast: usize, slow: usize) -> (usize, usize) {
    let ((fast, ()), (slow, ())) = oscillator_order((fast, ()), (slow, ()));
    (fast, slow)
}

fn macd_line(close: &[f64], fast: usize, slow: usize) -> Vec<f64> {
    // TA-Lib MACD line = fast EMA - slow EMA (SMA-seeded EMAs). Best practice: the
    // line is emitted from its natural start (the slow EMA's first valid row), not
    // delayed to the signal line's start as TA-Lib's aligned 3-output form does.
    // `ema_diff_seeded` fuses both EMAs into one interleaved pass (ILP over the two
    // independent recurrences) and emits the difference directly.
    kernels::ema_diff_seeded(close, fast, slow)
}

/// MACD line (DIF).
pub fn macd(close: &[f64], fast: usize, slow: usize) -> Vec<f64> {
    let (fast, slow) = oscillator_periods(fast, slow);
    macd_line(close, fast, slow)
}

/// MACD signal line (DEA) — SMA-seeded EMA of the MACD line.
pub fn macd_signal(close: &[f64], fast: usize, slow: usize, signal: usize) -> Vec<f64> {
    let (fast, slow) = oscillator_periods(fast, slow);
    let line = macd_line(close, fast, slow);
    if line.iter().any(|x| x.is_infinite()) {
        return macd_signal_scaled(close, &line, fast, slow, signal, false).0;
    }
    macd_signal_line(line, signal)
}

/// MACD histogram — TA-Lib convention `MACD - signal` (not the stock-pandas `2x`).
pub fn macd_histogram(close: &[f64], fast: usize, slow: usize, signal: usize) -> Vec<f64> {
    let (fast, slow) = oscillator_periods(fast, slow);
    let mut line = macd_line(close, fast, slow);
    if line.iter().any(|x| x.is_infinite()) {
        return macd_signal_scaled(close, &line, fast, slow, signal, true).0;
    }
    let sig = kernels::ema_seeded(&line, signal);
    for (x, s) in line.iter_mut().zip(sig) { *x -= s; }
    line
}

/// Consume the owned line into its selected signal output. The seed and each EMA
/// step have the same source order as `ema_seeded`; the original line value is
/// read before overwriting it, so the signal needs no second column.
fn macd_signal_line(mut line: Vec<f64>, period: usize) -> Vec<f64> {
    let seed = kernels::sma_seed(&line, period);
    let start = seed.map_or(line.len(), |(i, _)| i);
    line[..start].fill(f64::NAN);
    if let Some((i, mut prev)) = seed {
        let k = ema_k(period);
        line[i] = prev;
        for value in &mut line[i + 1..] {
            let x = *value;
            prev = smoothing::ema(prev, x, k);
            *value = prev;
        }
    }
    line
}

/// The fast/slow EMA pair `(pf, ps)` as of the last row after a full MACD-line compute,
/// or `None` if the slow EMA never seeds (the line is all-NaN → keep the fallback).
/// Mirrors `kernels::ema_diff_seeded`: each EMA SMA-seeds at its own period-th finite
/// value, then advances with the EMA step ([`smoothing::ema`]). Callers pass `fast <= slow`.
fn macd_emas_final(close: &[f64], fast: usize, slow: usize) -> Option<(f64, f64)> {
    let pf = kernels::sma_seeded_last(close, fast, kernels::ema_step(fast))?;
    let ps = kernels::sma_seeded_last(close, slow, kernels::ema_step(slow))?;
    Some((pf, ps))
}

/// Final MACD-line state `[pf, ps]`, or `None` if unseeded. Pairs with [`macd_resume`].
pub fn macd_final_state(close: &[f64], fast: usize, slow: usize) -> Option<Vec<f64>> {
    let (fast, slow) = oscillator_periods(fast, slow);
    let (pf, ps) = macd_emas_final(close, fast, slow)?;
    Some(vec![pf, ps])
}

/// Resume the MACD line from `state = [pf, ps]` over rows `[from, n)`, bit-identical to a
/// full recompute (`fast EMA − slow EMA`, same step). Reads only `close[from..]`.
/// Appends rows `[from, n)` to `out` and returns the carried state.
/// Returns `None` without changing `out` if the input extents or periods are invalid.
pub fn macd_resume(
    close: &[f64],
    fast: usize,
    slow: usize,
    from: usize,
    state: &[f64; 2],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if fast == 0 || slow == 0 || from > close.len() { return None; }
    let (fast, slow) = oscillator_periods(fast, slow);
    let (kf, ks) = (ema_k(fast), ema_k(slow));
    let n = close.len();
    let (mut pf, mut ps) = (state[0], state[1]);
    out.reserve(n.saturating_sub(from));
    for &x in &close[from..n] {
        pf = smoothing::ema(pf, x, kf);
        ps = smoothing::ema(ps, x, ks);
        out.push(pf - ps);
    }
    Some(vec![pf, ps])
}

/// Final MACD signal/histogram state `[pf, ps, sig, scale_lo, scale_hi]` ([`ScaledState`]): the line's
/// fast/slow EMAs plus the signal EMA (an SMA-seeded EMA of the line) and scale flag
/// (`0` plain, `1` lowered by `2^64`), all as of the last row. `None` if the signal never
/// seeds. Shared by macd.signal and macd.histogram (their per-row outputs differ — `sig`
/// vs `line − sig` — but the carried recursion is identical).
pub fn macd_signal_final_state(
    close: &[f64],
    fast: usize,
    slow: usize,
    signal: usize,
) -> Option<Vec<f64>> {
    let (fast, slow) = oscillator_periods(fast, slow);
    // The line over full history (its NaN warm-up is what the signal SMA-seeds past).
    let line = macd_line(close, fast, slow);
    if line.iter().any(|x| x.is_infinite()) {
        return macd_signal_scaled(close, &line, fast, slow, signal, false).1;
    }
    let (pf, ps) = macd_emas_final(close, fast, slow)?;
    let sig = kernels::sma_seeded_last(&line, signal, kernels::ema_step(signal))?;
    Some(ScaledState::plain([pf, ps, sig]).to_vec())
}

/// Resume MACD signal/histogram from `state = [pf, ps, sig, scale_lo, scale_hi]` ([`ScaledState`]) over
/// rows `[from, n)`. The `histogram` flag selects the per-row output (`line − sig` vs
/// `sig`); both advance the same fast/slow/signal recursion, bit-identical to the full
/// recompute. Reads only `close[from..]`.
/// Appends rows `[from, n)` to `out` and returns the carried state.
/// Returns `None` without changing `out` if the input extents, periods, or state scale
/// are invalid.
#[allow(clippy::too_many_arguments)] // one parameter per input, state and output sink
pub fn macd_signal_resume(
    close: &[f64],
    fast: usize,
    slow: usize,
    signal: usize,
    histogram: bool,
    from: usize,
    state: &[f64; ScaledState::<3>::WORDS],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if fast == 0 || slow == 0 || signal == 0 || from > close.len() { return None; }
    let st = ScaledState::<3>::from_upper_state_in::<false>(state)?;
    let (fast, slow) = oscillator_periods(fast, slow);
    let (kf, ks, ksig) = (ema_k(fast), ema_k(slow), ema_k(signal));
    let n = close.len();
    out.reserve(n.saturating_sub(from));
    if st.is_lowered() {
        return Some(macd_signal_resume_scaled(close, kf, ks, ksig, histogram, from, st, out));
    }
    let [mut pf, mut ps, mut sig] = st.words();
    for (offset, &x) in close[from..n].iter().enumerate() {
        let npf = smoothing::ema(pf, x, kf);
        let nps = smoothing::ema(ps, x, ks);
        let line = npf - nps;
        let nsig = smoothing::ema(sig, line, ksig);
        if !nsig.is_finite() && x.is_finite() && pf.is_finite() && ps.is_finite() && sig.is_finite() {
            return Some(macd_signal_resume_scaled(
                close, kf, ks, ksig, histogram, from + offset, ScaledState::plain([pf, ps, sig]), out,
            ));
        }
        (pf, ps, sig) = (npf, nps, nsig);
        out.push(if histogram { line - sig } else { sig });
    }
    Some(ScaledState::plain([pf, ps, sig]).to_vec())
}


/// Scalar single-row twin of [`macd_resume`]: the MACD line at `row` from `state =
/// [pf, ps]` (fast/slow EMA as of `row-1`), the state as of `row` written into `next`,
/// zero-alloc, bit-identical to one Vec-kernel iteration. Reads only `close[row]`.
pub fn macd_resume_one(
    close: &[f64],
    fast: usize,
    slow: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if fast == 0 || slow == 0 { return None; }
    let (fast, slow) = oscillator_periods(fast, slow);
    if state.len() != 2 || next.len() != 2 || row >= close.len() {
        return None;
    }
    let (kf, ks) = (ema_k(fast), ema_k(slow));
    let (pf, ps) = (state[0], state[1]);
    let x = close[row];
    let pf = smoothing::ema(pf, x, kf);
    let ps = smoothing::ema(ps, x, ks);
    next.copy_from_slice(&[pf, ps]);
    Some(pf - ps)
}

/// Scalar single-row twin of [`macd_signal_resume`]: the MACD signal (`histogram ==
/// false`) or histogram (`true`) at `row` from `state = [pf, ps, sig, scale_lo, scale_hi]` (as of
/// `row-1`), the state as of `row` written into `next`, zero-alloc, bit-identical to one
/// Vec-kernel iteration. Reads only `close[row]`.
#[allow(clippy::too_many_arguments)]
pub fn macd_signal_resume_one(
    close: &[f64],
    fast: usize,
    slow: usize,
    signal: usize,
    histogram: bool,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if fast == 0 || slow == 0 || signal == 0 { return None; }
    let (fast, slow) = oscillator_periods(fast, slow);
    if state.len() != ScaledState::<3>::WORDS || next.len() != ScaledState::<3>::WORDS || row >= close.len() {
        return None;
    }
    let mut st = ScaledState::<3>::from_upper_state_in::<false>(state)?;
    let (kf, ks, ksig) = (ema_k(fast), ema_k(slow), ema_k(signal));
    let value = macd_signal_step_row(&mut st, close[row], kf, ks, ksig, histogram);
    st.write_state(next);
    Some(value)
}

#[inline(always)]
fn macd_signal_step_row(
    st: &mut ScaledState<3>,
    x: f64,
    kf: f64,
    ks: f64,
    ksig: f64,
    histogram: bool,
) -> f64 {
    if !st.is_lowered() {
        let [pf, ps, sig] = st.values();
        let npf = smoothing::ema(pf, x, kf);
        let nps = smoothing::ema(ps, x, ks);
        let line = npf - nps;
        let nsig = smoothing::ema(sig, line, ksig);
        if nsig.is_finite() || !x.is_finite() || !(pf.is_finite() && ps.is_finite() && sig.is_finite()) {
            *st = ScaledState::plain([npf, nps, nsig]);
            return if histogram { line - nsig } else { nsig };
        }
    }
    macd_signal_step_scaled(st, x, kf, ks, ksig, histogram)
}

#[cold]
#[inline(never)]
fn macd_signal_step_scaled(
    st: &mut ScaledState<3>,
    x: f64,
    kf: f64,
    ks: f64,
    ksig: f64,
    histogram: bool,
) -> f64 {
    st.advance(|[pf, ps, sig], scale| {
        let x = x * scale;
        let pf = smoothing::ema(pf, x, kf);
        let ps = smoothing::ema(ps, x, ks);
        let line = pf - ps;
        [pf, ps, smoothing::ema(sig, line, ksig)]
    });
    macd_signal_output(st, histogram)
}

#[inline(always)]
fn macd_signal_output(st: &ScaledState<3>, histogram: bool) -> f64 {
    if histogram {
        st.read(|[pf, ps, sig]| (pf - ps) - sig)
    } else {
        st.read(|[_, _, sig]| sig)
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn macd_signal_resume_scaled(
    close: &[f64],
    kf: f64,
    ks: f64,
    ksig: f64,
    histogram: bool,
    from: usize,
    mut st: ScaledState<3>,
    out: &mut Vec<f64>,
) -> Vec<f64> {
    for &x in &close[from..] {
        out.push(macd_signal_step_row(&mut st, x, kf, ks, ksig, histogram));
    }
    let mut state = Vec::with_capacity(ScaledState::<3>::WORDS);
    st.state(&mut state);
    state
}

/// Cold path when the MACD line `fast EMA − slow EMA` exceeds `f64::MAX` on finite
/// inputs: keeps the signal seed and every prior row at unit scale until an overflow
/// actually occurs, then carries `[pf, ps, sig]` via [`ScaledState<3>`] so intermediate line
/// overflow never poisons signal or histogram and unit scale resumes after decay.
#[cold]
#[inline(never)]
fn macd_signal_scaled(
    close: &[f64],
    line: &[f64],
    fast: usize,
    slow: usize,
    signal: usize,
    histogram: bool,
) -> (Vec<f64>, Option<Vec<f64>>) {
    let n = close.len();
    let mut out = vec![f64::NAN; n];
    if signal == 0 {
        return (out, None);
    }
    let (sf, mut pf) = kernels::sma_seed(close, fast).expect("infinite line implies seeded fast EMA");
    let (ss, mut ps) = kernels::sma_seed(close, slow).expect("infinite line implies seeded slow EMA");
    let (kf, ks, ksig) = (ema_k(fast), ema_k(slow), ema_k(signal));
    for &x in &close[sf + 1..=ss] {
        pf = smoothing::ema(pf, x, kf);
    }
    let mut sig_sum = volas_numeric::wide::WideSum::default();
    let mut sig_cnt = 0usize;
    let mut seed_overflow = false;
    let mut seed_idx = None;
    for (i, &x) in close.iter().enumerate().skip(ss) {
        if i > ss {
            pf = smoothing::ema(pf, x, kf);
            ps = smoothing::ema(ps, x, ks);
        }
        let diff = pf - ps;
        if !diff.is_nan() {
            if diff.is_infinite() && pf.is_finite() && ps.is_finite() {
                seed_overflow = true;
            }
            sig_sum.add(volas_numeric::wide::Wide::difference(pf, ps));
            sig_cnt += 1;
            if sig_cnt == signal {
                seed_idx = Some(i);
                break;
            }
        }
    }
    let Some(si) = seed_idx else {
        return (out, None);
    };
    let mut st = if !seed_overflow {
        let (_, sig_plain) = kernels::sma_seed(&line[..=si], signal)
            .expect("counted signal non-NaN rows");
        ScaledState::plain([pf, ps, sig_plain])
    } else {
        let sig_wide = sig_sum.mean(signal);
        let sig_val = sig_wide.value();
        if sig_val.is_finite() && pf.is_finite() && ps.is_finite() && (pf - ps).is_finite() {
            ScaledState::plain([pf, ps, sig_val])
        } else {
            ScaledState::scaled([volas_numeric::scale::lower(pf), volas_numeric::scale::lower(ps), sig_wide.at(64)], volas_numeric::scale::ScalePower::LOWERED)
        }
    };
    out[si] = macd_signal_output(&st, histogram);
    for (dst, &x) in out[si + 1..].iter_mut().zip(&close[si + 1..]) {
        *dst = macd_signal_step_row(&mut st, x, kf, ks, ksig, histogram);
    }
    let mut state = Vec::with_capacity(ScaledState::<3>::WORDS);
    st.state(&mut state);
    (out, Some(state))
}

#[doc(hidden)]
pub fn macd_state_admits(state: &[f64]) -> bool { state.len() == 2 && state.iter().all(|w| w.is_finite()) }
#[doc(hidden)]
pub fn macd_signal_state_admits(state: &[f64]) -> bool {
    state.len() == ScaledState::<3>::WORDS && ScaledState::<3>::from_upper_state_in::<true>(state).is_some()
}

