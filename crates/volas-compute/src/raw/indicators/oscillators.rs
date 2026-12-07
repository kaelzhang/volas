mod rsi_pair;
pub(crate) use rsi_pair::rsi_pair_pass;

use super::stochastic::{stoch_fastk, stochrsi_fastk, stochrsi_fastk_with};
use volas_numeric::exact::{Accumulator, Csum};
use crate::missing;
use volas_numeric::algebra::fit;
use crate::raw::kernels::{self, canonical_zero};
use crate::raw::smoothing;

// ---------------------------------------------------------------------------
// Overbought / oversold
// ---------------------------------------------------------------------------

/// Lowest of low values.
pub fn llv(data: &[f64], period: usize) -> Vec<f64> {
    // Move the kernel's owned buffer out (no copy) rather than `to_vec`.
    kernels::rolling_min(data, period)

}

/// Highest of high values.
pub fn hhv(data: &[f64], period: usize) -> Vec<f64> {
    hhv_with(data, period, false)
}

/// Rolling maximum with an existing proof that all input values are finite.
#[doc(hidden)]
pub fn hhv_with(data: &[f64], period: usize, finite: bool) -> Vec<f64> {
    // TA-Lib's tracker wins for the default small period. With no proof, check
    // the input before entering it and leave missing windows to rolling_max.
    if period == 10 && period <= data.len() && (finite || !missing::any_missing(data)) {
        return hhv10_no_nan(data);
    }
    kernels::rolling_max(data, period)
}

fn hhv10_no_nan(data: &[f64]) -> Vec<f64> {
    let n = data.len();
    let mut out = crate::buf::OutBuf::warmup(n, 9);

    let src = data.as_ptr();
    let mut highest_idx = 0usize;
    let mut highest = unsafe { *src };
    for i in 1..10 {
        let value = unsafe { *src.add(i) };
        if value > highest {
            highest_idx = i;
            highest = value;
        }
    }
    // SAFETY: the caller admits only `n >= 10`, so row 9 is inside the buffer.
    unsafe { out.set(9, canonical_zero(highest)) };

    for today in 10..n {
        let trailing = today - 9;
        let x = unsafe { *src.add(today) };
        // An entering maximum also wins when the previous maximum has expired.
        if x >= highest {
            highest_idx = today;
            highest = x;
        } else if highest_idx < trailing {
            highest_idx = trailing;
            highest = unsafe { *src.add(trailing) };
            let mut idx = trailing + 1;
            while idx <= today {
                let value = unsafe { *src.add(idx) };
                if value > highest {
                    highest_idx = idx;
                    highest = value;
                }
                idx += 1;
            }
        }
        // SAFETY: `today < n`, the buffer's length.
        unsafe { out.set(today, canonical_zero(highest)) };
    }
    out.finish()
}

/// Raw Stochastic Value (未成熟随机值): [`rsv_value`] over each `period`-bar window —
/// NaN during the warm-up (no full window yet) and while the window holds a missing
/// value. Lookback `period-1`.
pub fn rsv(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    let Some(n) = super::same_len(&[high, low, close]).then_some(close.len()) else { return Vec::new() };
    let start = period.saturating_sub(1);
    if start >= n {
        return vec![f64::NAN; n];
    }
    let llv = kernels::rolling_min(low, period);
    let hhv = kernels::rolling_max(high, period);
    let pairs = close[start..].iter().zip(&hhv[start..n]).zip(&llv[start..n])
        .map(|((&c, &hh), &ll)| (c - ll, hh - ll));
    volas_numeric::algebra::percentages(start, pairs, |i| rsv_value(close[i], hhv[i], llv[i]))
}

/// The raw stochastic value of `close` in a window whose highest high is `hh` and
/// lowest low `ll`: `100·(close − ll)/(hh − ll)`, `0` for a flat range (`hh − ll == 0`,
/// exactly, as TA-Lib's STOCHF tests it — an absolute threshold would zero the real
/// ranges of a tiny-priced series). The one
/// owner of the RSV formula — [`rsv`] and KDJ both evaluate it. Missing when any of the
/// three is (the per-row term rule, [`missing::term`]): a missing range would otherwise
/// fall to the flat-range `0`.
#[inline]
pub(super) fn rsv_value(close: f64, hh: f64, ll: f64) -> f64 {
    let (delta, width) = (close - ll, hh - ll);
    // Two finite differences prove all three prices were present.
    if delta.is_finite() & width.is_finite() { rsv_ratio(delta, width) }
    else { rsv_wide([close, hh, ll], delta, width) }
}

#[inline(always)]
fn rsv_ratio(delta: f64, width: f64) -> f64 {
    if width != 0.0 { volas_numeric::algebra::ratio_product(delta, width, 100.0) } else { 0.0 }
}

#[cold]
#[inline(never)]
fn rsv_wide(reads: [f64; 3], delta: f64, width: f64) -> f64 {
    missing::term(&reads, volas_numeric::algebra::read_span(reads, delta, width, rsv_ratio))
}

/// StochRSI `.d` with an SMA `fastd_period` smoothing: `sma(stochrsi_fastk(..))`, row 0
/// at absolute position `origin`.
pub fn stochrsi_d_sma(
    close: &[f64],
    rsi_period: usize,
    fastk_period: usize,
    fastd_period: usize,
    origin: usize,
) -> Vec<f64> {
    stochrsi_d_sma_with(close, rsi_period, fastk_period, fastd_period, origin, false)
}

/// StochRSI smoothing with a recorded price bound for the RSI pass.
#[doc(hidden)]
pub fn stochrsi_d_sma_with(
    close: &[f64],
    rsi_period: usize,
    fastk_period: usize,
    fastd_period: usize,
    origin: usize,
    bounded: bool,
) -> Vec<f64> {
    let k = stochrsi_fastk_with(close, rsi_period, fastk_period, bounded);
    kernels::sma(&k, fastd_period, origin)
}

/// StochRSI's single continuation: RSI's Wilder pair, the recent RSI window,
/// and (for D) the generic MA stage including its input ring. The MA is seeded
/// from the same raw %K series passed to ma_typed by the full computation.
/// Returns `None` until the rows can hold the stage's seed and ring.
#[allow(clippy::too_many_arguments)]
pub fn stochrsi_final_state(close: &[f64], rsi_period: usize, fastk_period: usize, is_d: bool, fastd_period: usize, matype: usize, origin: usize) -> Option<Vec<f64>> {
    let c = fastk_period.checked_sub(1)?;
    let n = close.len();
    if n < rsi_period.saturating_add(c) || (is_d && fastd_period == 0) { return None; }
    let ma = if is_d { Some(super::MaStage::new(fastd_period, matype)?) } else { None };
    if ma.is_some_and(|ma| !ma.can_capture_chained(n)) { return None; }
    let mut state = rsi_final_state(close, rsi_period)?;
    let rsi = rsi(close, rsi_period);
    state.extend_from_slice(&rsi[n - c..]);
    if let Some(ma) = ma {
        let k = stochrsi_fastk(close, rsi_period, fastk_period);
        let stage = crate::guard::state_after(ma.chained_initial(n, origin)?, n, |row, prev, next| ma.step_chained(row, k[row], prev, next))?;
        state.extend(stage);
    }
    Some(state)
}

/// Append StochRSI rows, continuing RSI and every generic MA type from their own states.
#[allow(clippy::too_many_arguments)]
pub fn stochrsi_resume(close: &[f64], rsi_period: usize, fastk_period: usize, is_d: bool, fastd_period: usize, matype: usize, from: usize, state: &[f64], out: &mut Vec<f64>) -> Option<Vec<f64>> {
    stochrsi_resume_in(close, rsi_period, fastk_period, is_d, fastd_period, matype, from, state, out, None)
        .ok().flatten()
}

/// Continue StochRSI with all input-dependent buffers in the caller's workspace.
#[allow(clippy::too_many_arguments)]
pub fn stochrsi_resume_in(
    close: &[f64], rsi_period: usize, fastk_period: usize, is_d: bool, fastd_period: usize, matype: usize,
    from: usize, state: &[f64], out: &mut Vec<f64>, workspace: Option<volas_core::materialization::AdmittedWorkspace>,
) -> volas_core::Result<Option<Vec<f64>>> {
    if from == 0 || from > close.len() || rsi_period == 0 { return Ok(None); }
    let Some((c, ma)) = stochrsi_admits_in::<false>(fastk_period, is_d, fastd_period, matype, state) else {
        return Ok(None);
    };
    let input_end = RSI_STATE + c;
    let Some(mut pair) = GainLoss::from_state_in::<false>(&state[..RSI_STATE]) else { return Ok(None); };
    let appended = close.len() - from;
    let allocate = |count, resident| match &workspace {
        Some(workspace) => workspace.alloc_vec(count, resident),
        None => volas_core::reserve_rows(count, "stochrsi continuation"),
    };
    let out_bytes = out.capacity() as u128 * 8;
    let mut buf = allocate(c.saturating_add(appended), out_bytes)?;
    buf.extend_from_slice(&state[RSI_STATE..input_end]);
    pair.walk::<false>(smoothing::Wilder::new(rsi_period), &close[from - 1..],
        |_, pair| buf.push(pair.rsi::<false>()));
    let mut next = allocate(state.len(), out_bytes + buf.capacity() as u128 * 8)?;
    next.resize(RSI_STATE, 0.0);
    pair.write_state(&mut next);
    next.extend_from_slice(&buf[buf.len() - c..]);
    let resident = out_bytes + (buf.capacity() as u128 + next.capacity() as u128) * 8;
    let fk = match workspace {
        Some(ref workspace) => super::try_stoch_fastk_with(&buf, &buf, &buf, fastk_period, false, workspace.clone(), resident)?,
        None => stoch_fastk(&buf, &buf, &buf, fastk_period),
    };
    drop(buf);
    let resident = (fk.capacity() as u128 + next.capacity() as u128) * 8;
    let at = out.len();
    if let Some(workspace) = &workspace {
        workspace.reserve(out, appended, resident)?;
    } else {
        volas_core::reserve_row_storage(at.saturating_add(appended), "stochrsi continuation values", |_| out.try_reserve_exact(appended))?;
    }
    if let Some(ma) = ma {
        let state = &state[input_end..];
        let resident = resident + out.capacity() as u128 * 8;
        let mut current = allocate(state.len(), resident)?;
        current.extend_from_slice(state);
        let mut scratch = allocate(state.len(), resident + current.capacity() as u128 * 8)?;
        scratch.extend_from_slice(state);
        for (i, &value) in fk[c..].iter().enumerate() {
            let Some(value) = ma.step_chained(from + i, value, &current, &mut scratch) else {
                out.truncate(at);
                return Ok(None);
            };
            out.push(value);
            std::mem::swap(&mut current, &mut scratch);
        }
        next.extend(current);
    } else {
        out.extend_from_slice(&fk[c..]);
    }
    Ok(Some(next))
}

/// Relative Strength Index (TA-Lib RSI): `100·(avgGain/(avgGain+avgLoss))` over the
/// Wilder-averaged gains and losses ([`GainLoss`]). Single pass, single allocation: the
/// averages are seeded from the first `period` changes, emitted from index `period`, then
/// stepped per row.
pub fn rsi(close: &[f64], period: usize) -> Vec<f64> {
    rsi_pass(close, period, &mut ())
}

/// RSI batch values with the terminal Wilder pairs.
pub fn rsi_pass(close: &[f64], period: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    rsi_pass_with(close, period, false, states)
}

/// RSI with the caller's existing upper bound on the input magnitudes.
pub fn rsi_pass_with<S: crate::pass::StateSink>(close: &[f64], period: usize, bounded: bool, states: &mut S) -> Vec<f64> {
    if bounded {
        gain_loss_series::<true, S>(close, period, GainLoss::rsi::<true>, states)
    } else {
        gain_loss_series::<false, S>(close, period, GainLoss::rsi::<false>, states)
    }
}

pub(super) fn rsi_capture_layout(rows: usize, marks: usize) -> crate::pass::KernelCaptureLayout {
    let (arena, peak) = crate::pass::capture_arena_bytes(marks, RSI_STATE);
    let values = (rows as u128).saturating_mul(size_of::<f64>() as u128);
    let terminals = size_of::<[f64; RSI_STATE]>() as u128 * 2;
    let marks = (marks as u128).saturating_mul(size_of::<usize>() as u128);
    crate::pass::KernelCaptureLayout {
        kernel_words: RSI_STATE,
        retained_bytes: values.saturating_add(terminals).saturating_add(arena),
        peak_bytes: values.saturating_add(terminals).saturating_add(peak).saturating_add(marks),
    }
}

/// Chande Momentum Oscillator (TA-Lib CMO): `100·((avgGain−avgLoss)/(avgGain+avgLoss))`
/// over the same Wilder-averaged gains and losses as RSI ([`GainLoss`]); a flat window
/// (gain + loss = 0) yields 0. Lookback `period`. (Algebraically `2·RSI − 100`; computed
/// directly in TA-Lib's order rather than derived from RSI.)
pub fn cmo(close: &[f64], period: usize) -> Vec<f64> {
    cmo_with(close, period, false)
}

/// CMO with the caller's existing upper bound on the input magnitudes.
pub fn cmo_with(close: &[f64], period: usize, bounded: bool) -> Vec<f64> {
    if period == 1 && !close.is_empty() {
        let mut out = Vec::with_capacity(close.len());
        out.push(f64::NAN);
        out.extend(close.array_windows().map(cmo_change));
        return out;
    }
    cmo_pass_with(close, period, bounded, &mut ())
}

/// CMO with terminal and checkpoint state publication for periods greater than one.
#[doc(hidden)]
pub fn cmo_pass_with<S: crate::pass::StateSink>(close: &[f64], period: usize, bounded: bool, states: &mut S) -> Vec<f64> {
    if bounded {
        gain_loss_series::<true, S>(close, period, GainLoss::cmo::<true>, states)
    } else {
        gain_loss_series::<false, S>(close, period, GainLoss::cmo::<false>, states)
    }
}

#[inline(always)]
fn cmo_change(&[prior, current]: &[f64; 2]) -> f64 {
    // Period one has at most one nonzero Wilder side. The prices' ordering
    // determines the result even when a finite difference would overflow.
    let value = if current > prior { 100.0 } else if current < prior { -100.0 } else { 0.0 };
    missing::term(&[prior, current], value)
}

mod gain_loss;
pub(crate) use gain_loss::{GainLoss, RSI_STATE};

/// The full RSI / CMO series: NaN before index `period`, then `value` of the averages.
fn gain_loss_series<const BOUNDED: bool, S: crate::pass::StateSink>(close: &[f64], period: usize, value: impl Fn(GainLoss) -> f64, states: &mut S) -> Vec<f64> {
    let n = close.len();
    let Some(mut out) = states.output(n, f64::NAN) else { return Vec::new(); };
    if period == 0 || n <= period {
        return out;
    }
    let mut w = GainLoss::seed(close, period);
    out[period] = value(w);
    states.record_sized(period, n, RSI_STATE, |out| w.append_state(out));
    let avg = smoothing::Wilder::new(period);
    if S::CAPTURE {
        let mut from = period + 1;
        while from < n {
            let end = states.next_end(from + 1, n);
            w.walk::<BOUNDED>(avg, &close[from - 1..end], |i, w| out[from + i] = value(w));
            states.record_sized(end - 1, n, RSI_STATE, |out| w.append_state(out));
            from = end;
        }
    } else {
        w.walk::<BOUNDED>(avg, &close[period..], |i, w| out[period + 1 + i] = value(w));
    }
    out
}

/// The averages `[avg_gain, avg_loss, scale]` after a full RSI / CMO compute, or `None` if they
/// never seed (`period == 0 || n <= period`).
fn gain_loss_final_state(close: &[f64], period: usize) -> Option<Vec<f64>> {
    Some(gain_loss_final_pair(close, period)?.state())
}

pub(crate) fn gain_loss_final_pair(close: &[f64], period: usize) -> Option<GainLoss> {
    let n = close.len();
    if period == 0 || n <= period {
        return None;
    }
    let mut w = GainLoss::seed(close, period);
    w.walk::<false>(smoothing::Wilder::new(period), &close[period..], |_, _| {});
    Some(w)
}

/// Resume RSI / CMO (`value`) from `state = [avg_gain, avg_loss, scale]` over rows `[from, n)`.
/// `None` at `from == 0`. Reads only `close[from-1..]`.
fn gain_loss_resume(
    close: &[f64],
    period: usize,
    from: usize,
    state: &[f64],
    value: impl Fn(GainLoss) -> f64,
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if period == 0 || from == 0 || from > close.len() {
        return None;
    }
    let mut w = GainLoss::from_state_in::<false>(state)?;
    let avg = smoothing::Wilder::new(period);
    out.reserve(close.len().saturating_sub(from));
    w.walk::<false>(avg, &close[from - 1..], |_, w| out.push(value(w)));
    Some(w.state())
}

/// The single-row twin of [`gain_loss_resume`]: `value` at `row` continued from `state`
/// (as of `row - 1`), the state as of `row` written into `next` — no allocation. `None`
/// at `row == 0`, a `state` / `next` that is not three words, or `row` out of range.
fn gain_loss_resume_one(
    close: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
    value: impl Fn(GainLoss) -> f64,
) -> Option<f64> {
    if period == 0 || row == 0 || next.len() != RSI_STATE || row >= close.len() {
        return None;
    }
    let mut w = GainLoss::from_state_in::<false>(state)?;
    w.step::<false>(smoothing::Wilder::new(period), close[row], close[row - 1]);
    w.write_state(next);
    Some(value(w))
}

/// Final RSI state `[avg_gain, avg_loss, scale]` after a full [`rsi`] compute, or `None` if it
/// never seeds (`period == 0 || n <= period`).
pub fn rsi_final_state(close: &[f64], period: usize) -> Option<Vec<f64>> {
    gain_loss_final_state(close, period)
}

/// Resume [`rsi`] from `state = [avg_gain, avg_loss, scale]` over rows `[from, n)`. `None` at
/// `from == 0`. Reads only `close[from-1..]`; bit-identical to [`rsi`].
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn rsi_resume(
    close: &[f64],
    period: usize,
    from: usize,
    state: &[f64],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    gain_loss_resume(close, period, from, state, GainLoss::rsi::<false>, out)
}

/// Final CMO state `[avg_gain, avg_loss, scale]` after a full [`cmo`] compute, or `None` if it
/// never seeds.
pub fn cmo_final_state(close: &[f64], period: usize) -> Option<Vec<f64>> {
    gain_loss_final_state(close, period)
}

/// Resume [`cmo`] from `state = [avg_gain, avg_loss, scale]` over rows `[from, n)`. `None` at
/// `from == 0`. Reads only `close[from-1..]`; bit-identical to [`cmo`].
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn cmo_resume(
    close: &[f64],
    period: usize,
    from: usize,
    state: &[f64],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if period == 1 && from > 0 && from < close.len() {
        let mut pair = GainLoss::from_state_in::<false>(state)?;
        out.extend(close[from - 1..].array_windows().map(cmo_change));
        let n = close.len();
        pair.step::<false>(smoothing::Wilder::new(1), close[n - 1], close[n - 2]);
        return Some(pair.state());
    }
    gain_loss_resume(close, period, from, state, GainLoss::cmo::<false>, out)
}

/// Scalar single-row twin of [`rsi_resume`]: the RSI at `row` continued from
/// `state = [avg_gain, avg_loss, scale]` (as of `row - 1`), with the advanced state as of `row`
/// written into `next` — no allocation. `None` at `row == 0`, a `state` / `next` that is
/// not three words, or `row` out of range.
pub fn rsi_resume_one(
    close: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    gain_loss_resume_one(close, period, row, state, next, GainLoss::rsi::<false>)
}

/// Scalar single-row twin of [`cmo_resume`]: the CMO at `row` continued from
/// `state = [avg_gain, avg_loss, scale]` (as of `row - 1`), with the advanced state as of `row`
/// written into `next` — no allocation. `None` at `row == 0`, a `state` / `next` that is
/// not three words, or `row` out of range.
pub fn cmo_resume_one(
    close: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    gain_loss_resume_one(close, period, row, state, next, GainLoss::cmo::<false>)
}

/// Donchian middle channel (`(hhv + llv) / 2`).
pub fn donchian(high: &[f64], low: &[f64], period: usize) -> Vec<f64> {
    midprice(high, low, period)
}

/// Midpoint over `period` of a single series: `(max + min) / 2` (TA-Lib MIDPOINT).
/// Lookback `period-1`.
pub fn midpoint(data: &[f64], period: usize) -> Vec<f64> {
    midprice(data, data, period)
}

/// Midpoint price over `period`: `(max(high) + min(low)) / 2` (TA-Lib MIDPRICE).
/// Lookback `period-1`. (Same arithmetic as the Donchian middle channel.)
pub fn midprice(high: &[f64], low: &[f64], period: usize) -> Vec<f64> {
    midprice_with(high, low, period, false)
}

/// Midpoint price with an optional trusted input bound that keeps any pair sum finite.
pub fn midprice_with(high: &[f64], low: &[f64], period: usize, bounded: bool) -> Vec<f64> {
    let (mut out, ll) = kernels::rolling_max_min(high, low, period);
    if bounded {
        for (h, l) in out.iter_mut().zip(ll) {
            *h = volas_numeric::algebra::midpoint_with::<true>(*h, l);
        }
    } else {
        for (h, l) in out.iter_mut().zip(ll) {
            *h = volas_numeric::algebra::midpoint(*h, l);
        }
    }
    out
}

/// Center of Gravity oscillator (TradingView `ta.cog`, John Ehlers):
/// `-Σ((1+i)·close[i]) / Σ(close[i])` over the trailing `period`, where `close[i]`
/// is `i` bars back (newest weighted 1, oldest weighted `period`). A zero window
/// sum yields `NaN`. Lookback `period-1`.
///
/// An **O(n)** sliding recurrence ([`cog_row`]). A window holding a non-finite bar is
/// computed on its own rows (O(period)), and the slide is re-seeded from the
/// first clean window after it — a bad bar reaches only the windows holding it, and a
/// value never depends on the rows after it.
pub fn cog(close: &[f64], period: usize, _origin: usize) -> Vec<f64> {
    cog_pass(close, period, _origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn cog_pass<S: crate::pass::StateSink>(close: &[f64], period: usize, _origin: usize, states: &mut S) -> Vec<f64> {
    let n = close.len();
    let mut out = vec![f64::NAN; n];
    if period == 0 || period > n {
        return out;
    }
    let mut state = [0.0; COG_STATE];
    for (i, o) in out.iter_mut().enumerate() {
        // The pass has seen exactly i rows. Encode that count only for snapshots.
        *o = cog_row(close, period, i, i, &mut state);
        states.record(i, n, |out| {
            state[5] = (i + 1).min(period + 1) as f64;
            out.extend_from_slice(&state);
        });
    }
    out
}

/// The length of [`cog`]'s state: `[Σ(1+age)·price, Σprice]` (each a [`Csum`]), the
/// non-finite bars in the window, the bars seen (capped), whether the sums describe the
/// window.
const COG_STATE: usize = 2 * Csum::STATE + 3;

volas_numeric::fma_dispatch! {
/// One row of [`cog`] at `i`, advancing `st` (bars `0..i` already seen).
///
/// The first full window is seeded newest-first, then each bar slides it: dropping the
/// oldest (weight `period`) lowers every retained weight, so `num[i] = num[i-1] +
/// den[i-1] - (period+1)·leaving + close[i]` and `den[i] = den[i-1] - leaving +
/// close[i]` (the WMA-slide trick, mirrored to cog's newest-weighted-1 orientation).
/// The sums are exact and the weighted terms enter and leave exactly (see
/// [`volas_numeric::exact`]), so a window whose prices sum to zero reads exactly zero (`NaN`).
#[inline]
fn cog_row(close: &[f64], period: usize, i: usize, seen: usize, st: &mut [f64; COG_STATE]) -> f64 {
    let price = |j| close[j];
    let sum_at = |k: usize| Csum::from_state(&st[2 * k..2 * k + 2]).unwrap_or_default();
    let (mut num, mut den) = (sum_at(0), sum_at(1));
    let mut bad = st[4] as usize;
    let pf = period as f64;
    if crate::missing::is_missing(close[i]) {
        bad += 1;
    }
    if seen >= period && crate::missing::is_missing(close[i - period]) {
        bad -= 1;
    }
    let mut valid = st[6] != 0.0;
    let value = if seen < period - 1 {
        f64::NAN
    } else if bad > 0 {
        valid = false;
        let [num, den] = cog_sums(price, i, period);
        cog_value(num.value(), den.value())
    } else {
        // Re-anchoring at an absolute position, or when a slid sum went inexact, is
        // re-seeding the window (see `volas_numeric::exact`).
        let slid = valid && seen >= period;
        if slid {
            let leaving = close[i - period];
            num.add_sum(&den);
            num.sub_prod(pf + 1.0, leaving);
            num.add(close[i]);
            den.sub(leaving);
            den.add(close[i]);
        }
        if !(slid && num.is_exact() && den.is_exact()) {
            [num, den] = cog_sums(price, i, period);
            valid = true;
        }
        let (n, d) = (num.value(), den.value());
        // An overflowing denominator can yield a finite zero. Check the sums
        // before dividing, including a zero denominator from an inexact sum.
        if (n.is_finite() & d.is_finite()) && (d != 0.0 || den.is_exact()) {
            cog_value(n, d)
        } else {
            cog_recover(close, i, period)
        }
    };
    st[0..2].copy_from_slice(&num.state());
    st[2..4].copy_from_slice(&den.state());
    st[4] = bad as f64;
    st[6] = f64::from(u8::from(valid));
    value
}
}

/// `-num / den`, `NaN` for a window whose prices sum to zero.
#[inline]
fn cog_value(num: f64, den: f64) -> f64 {
    if den != 0.0 {
        -num / den
    } else {
        f64::NAN
    }
}

/// [`cog`]'s window sums `[Σ(1+age)·price, Σprice]` at `i`, seeded newest first —
/// exact (a window holding a non-finite bar takes their IEEE value). Out of the
/// slide's loop.
#[cold]
#[inline(never)]
fn cog_sums(price: impl Fn(usize) -> f64, i: usize, period: usize) -> [Csum; 2] {
    Csum::settle(cog_seed(&price, i, period), || cog_seed(&price, i, period))
}

/// Fit at most `period` prices of at most `period` units of weight each, then
/// round the two sums and divide in the same order as the ordinary path.
#[cold]
#[inline(never)]
fn cog_recover(close: &[f64], i: usize, period: usize) -> f64 {
    use volas_numeric::ieee::{shift, unbiased_exponent};
    use volas_numeric::wide::{wide_mean, Wide};

    let scale = fit(period) * fit(period);
    let inverse = 1.0 / scale;
    let prices = (0..period).map(|age| close[i - age]);
    if prices.clone().all(|p| (p * scale) * inverse == p) {
        let [num, den] = cog_sums(|j| close[j] * scale, i, period);
        return cog_value(num.value(), den.value());
    }

    // An input lost on lowering can survive cancellation. Lower each product
    // at its own scale and keep both words until the wide sums are rounded.
    let den = wide_mean(prices.clone().map(Wide::of), 1);
    if den.is_zero() { return f64::NAN; }
    let num = wide_mean(prices.enumerate().flat_map(|(age, price)| {
        let power = unbiased_exponent(price).unwrap_or(0);
        let (hi, lo) = volas_numeric::ieee::two_prod((age + 1) as f64, shift(price, -power));
        [Wide::new(hi, i64::from(power)), Wide::new(lo, i64::from(power))]
    }), 1);
    -(num / den).value()
}

volas_numeric::fma_dispatch! {
/// [`cog_sums`] over an [`Accumulator`], of the prices `price(j)`.
fn cog_seed[A: Accumulator, P: Fn(usize) -> f64]::[A, P](price: P, i: usize, period: usize) -> [A; 2] {
    let (mut num, mut den) = (A::default(), A::default());
    for age in 0..period {
        let price = price(i - age); // age 0 = newest
        num.add_prod((1 + age) as f64, price);
        den.add(price);
    }
    [num, den]
}
}

/// [`cog`]'s state after the rows of `close`.
pub fn cog_state(close: &[f64], period: usize, _origin: usize) -> Option<Vec<f64>> {
    if period == 0 { return None; }
    crate::guard::state_after(vec![0.0; COG_STATE], close.len(), |row, prev, next| {
        cog_step(close, period, row, prev, next)
    })
}

fn read_cog_state(period: usize, state: &[f64]) -> Option<([f64; COG_STATE], usize, usize)> {
    if period == 0 { return None; }
    let st = <[f64; COG_STATE]>::try_from(state).ok()?;
    let (bad, seen) = (crate::guard::decode_state_count(st[4])?, crate::guard::decode_state_count(st[5])?);
    let valid = matches!(st[6], 0.0 | 1.0)
        && !(st[6] == 1.0 && (seen < period || bad != 0))
        && bad <= seen.min(period)
        && seen <= period.saturating_add(1);
    valid.then_some((st, bad, seen))
}

/// One row of [`cog`] at `row`, from `state` into `next`.
pub fn cog_step(close: &[f64], period: usize, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    if row >= close.len() || next.len() != COG_STATE {
        return None;
    }
    let (mut st, bad, seen) = read_cog_state(period, state)?;
    if !crate::guard::holds_window(row, seen, period) {
        return None;
    }
    // a state counting no non-finite row against one leaving is not this window's
    if bad == 0 && seen >= period && crate::missing::is_missing(close[row - period]) {
        return None;
    }
    let value = cog_row(close, period, row, seen, &mut st);
    st[5] = (seen + 1).min(period.saturating_add(1)) as f64;
    next.copy_from_slice(&st);
    Some(value)
}

fn stochrsi_admits_in<const COMPLETE: bool>(
    fastk_period: usize, is_d: bool, fastd_period: usize, matype: usize, state: &[f64],
) -> Option<(usize, Option<super::MaStage>)> {
    let expected = stochrsi_state_len(fastk_period, is_d, fastd_period, matype)?;
    let c = fastk_period - 1;
    let ma = is_d.then(|| super::MaStage::new(fastd_period, matype).expect("checked by stochrsi_state_len"));
    let input_end = RSI_STATE + c;
    let valid = state.len() == expected
        && GainLoss::from_state_in::<COMPLETE>(&state[..RSI_STATE]).is_some()
        && state[RSI_STATE..input_end].iter().all(|w| (0.0..=100.0).contains(w) || (!COMPLETE && w.is_nan()))
        && ma.is_none_or(|m| m.admits_chained(&state[input_end..]));
    valid.then_some((c, ma))
}

#[doc(hidden)]
pub fn rsi_state_admits(state: &[f64]) -> bool { GainLoss::from_state_in::<true>(state).is_some() }

#[doc(hidden)]
pub fn stochrsi_state_len(
    fastk_period: usize, is_d: bool, fastd_period: usize, matype: usize,
) -> Option<usize> {
    let c = fastk_period.checked_sub(1)?;
    let ma = if is_d { super::MaStage::new(fastd_period, matype)?.chained_len() } else { 0 };
    RSI_STATE.checked_add(c)?.checked_add(ma)
}

#[doc(hidden)]
pub fn stochrsi_state_admits(
    fastk_period: usize, is_d: bool, fastd_period: usize, matype: usize, state: &[f64],
) -> bool {
    stochrsi_admits_in::<true>(fastk_period, is_d, fastd_period, matype, state).is_some()
}

#[doc(hidden)]
pub fn cog_state_admits(period: usize, state: &[f64]) -> bool {
    read_cog_state(period, state).is_some()
}


/// Rank Correlation Index (TradingView `ta.rci`): Spearman's rank correlation
/// between `close` and the bar index over `period` bars, scaled to `[-100, 100]`.
/// Computed as the Pearson correlation of the (average-tie) value ranks against
/// the time ranks `1..=period`, so ties are handled exactly. A degenerate
/// (zero-variance) window yields `NaN`. Lookback `period-1`. O(n·period·log period).
pub fn rci(close: &[f64], period: usize) -> Vec<f64> {
    let n = close.len();
    let mut out = vec![f64::NAN; n];
    if period < 2 || period > n {
        return out;
    }
    // time ranks 1..=period (ascending = chronological); their mean and variance
    // are constant across windows.
    let p = period as f64;
    let t_mean = (p + 1.0) / 2.0;
    let t_ss: f64 = (1..=period).map(|t| (t as f64 - t_mean).powi(2)).sum();
    let mut idx: Vec<usize> = Vec::with_capacity(period);
    let mut prank = vec![0.0f64; period];
    for i in (period - 1)..n {
        let w = &close[i + 1 - period..=i];
        // A missing value makes the rank order undefined — disqualify the window (NaN
        // out), matching the other window indicators; never let the sort fallback turn
        // a NaN window into a confident signal.
        if missing::any_missing(w) {
            continue;
        }
        // average ranks of the window values (ascending)
        idx.clear();
        idx.extend(0..period);
        idx.sort_by(|&a, &b| w[a].partial_cmp(&w[b]).unwrap_or(std::cmp::Ordering::Equal));
        let mut k = 0;
        while k < period {
            let mut j = k + 1;
            while j < period && w[idx[j]] == w[idx[k]] {
                j += 1;
            }
            // ranks k+1..=j share the average rank (1-based)
            let avg = ((k + 1 + j) as f64) / 2.0;
            for &pos in &idx[k..j] {
                prank[pos] = avg;
            }
            k = j;
        }
        // Pearson(prank, time-rank). prank mean == t_mean (both are 1..=period).
        let mut cov = 0.0;
        let mut p_ss = 0.0;
        for (t, &pr) in prank.iter().enumerate() {
            let dp = pr - t_mean;
            let dt = (t + 1) as f64 - t_mean;
            cov += dp * dt;
            p_ss += dp * dp;
        }
        let denom = (p_ss * t_ss).sqrt();
        out[i] = if denom > 0.0 { cov / denom * 100.0 } else { f64::NAN };
    }
    out
}

/// Fractal pivot detection (TradingView `ta.pivothigh` / `ta.pivotlow`). A bar
/// `p` is a pivot when its `source` value is the STRICT extremum of the window
/// `[p-left, p+right]` (every other bar strictly lower for a high / strictly
/// higher for a low — a tie disqualifies it, matching Pine). The pivot's value
/// is emitted at the CONFIRMATION bar `p+right`: causal, using only bars observed
/// through that row, never back-filled to `p`. It is `NaN` everywhere else. A missing input anywhere in the window
/// disqualifies the pivot. Lookback `left+right`. O(n·(left+right)).
pub fn pivot(source: &[f64], left: usize, right: usize, high: bool) -> Vec<f64> {
    pivot_with(source, left, right, high, false)
}

/// Pivot with a trusted all-finite input fact (`true` requires finite inputs).
/// Classification and missing-window repair stay outside the numerical loop.
pub fn pivot_with(source: &[f64], left: usize, right: usize, high: bool, complete: bool) -> Vec<f64> {
    let out = pivot_ieee(source, left, right, high);
    let span = left.saturating_add(right).saturating_add(1);
    if complete { out }
    else { missing::blank_owned_windows(out, source, span) }
}

#[inline(never)]
fn pivot_ieee(source: &[f64], left: usize, right: usize, high: bool) -> Vec<f64> {
    let n = source.len();
    let mut out = vec![f64::NAN; n];
    // saturating: a window past `usize` is one no series holds
    let win = left.saturating_add(right);
    #[allow(clippy::needless_range_loop)] // numeric kernel: index-loop kept for hot-path codegen stability
    for i in win..n {
        let p = i - right; // candidate pivot position
        let cand = source[p];
        if cand.is_nan() {
            continue;
        }
        let start = i - win; // = p - left
        let is_pivot = (start..=i).all(|j| {
            j == p || if high { source[j] < cand } else { source[j] > cand }
        });
        if is_pivot {
            out[i] = cand;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw::indicators::stochrsi_fastk;
    use crate::raw::indicators::test_support::*;

    /// A window containing a missing value (`NaN`) must NOT yield a confident rank
    /// correlation — it disqualifies the window (NaN out), like the other window
    /// indicators (`dev` / `mode` / `pivot`). The sort fallback used to turn
    /// `[1, NaN, 3]` into a perfect `100.0` signal.
    #[test]
    fn pivot_windows_treat_infinity_as_nan() {
        for high in [false, true] {
            for bad in [f64::INFINITY, f64::NEG_INFINITY] {
                for lane in 0..5 {
                    let mut inf = [1.0, 3.0, 2.0, 4.0, 1.0];
                    let mut nan = inf;
                    inf[lane] = bad;
                    nan[lane] = f64::NAN;
                    for (a, b) in pivot(&inf, 1, 1, high).iter().zip(pivot(&nan, 1, 1, high)) {
                        assert!(a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(),
                            "high={high}, lane={lane}, bad={bad}: {a} vs {b}");
                    }
                }
            }
        }
    }

    #[test]
    fn rci_nan_in_window_disqualifies() {
        let out = rci(&[1.0, f64::NAN, 3.0, 4.0, 5.0], 3);
        assert!(out[2].is_nan(), "window [1, NaN, 3] must be NaN, got {}", out[2]);
        assert!(out[3].is_nan(), "window [NaN, 3, 4] must be NaN, got {}", out[3]);
        assert!(out[4].is_finite(), "window [3, 4, 5] is clean -> finite, got {}", out[4]);
    }

    /// StochRSI `.k` and `.d` resumes, fed the carried RSI Wilder pair + context tail of
    /// a full compute over the head, reproduce the tail of a full compute over the whole
    /// input — bit-for-bit. The full `.d` is the SMA (matype 0) of the full `.k`.
    #[test]
    fn stochrsi_resume_is_bit_identical_to_full() {
        let close = series(200);
        let (rp, fk, fd) = (14usize, 14usize, 3usize);
        let k_full = stochrsi_fastk(&close, rp, fk);
        let d_full = crate::raw::indicators::ma(&k_full, fd, 0);

        // `from` past the deepest context (`.d` reach = rp + (fk-1) + (fd-1)) so the head
        // always carries a full finite-RSI context.
        for &from in &[60usize, 70, 120, 199] {
            let head = &close[..from];

            // `.k` line (is_d = false).
            let st = stochrsi_final_state(head, rp, fk, false, fd, 0, 0).unwrap();
            let mut tail = Vec::new();
            let _ = stochrsi_resume(&close, rp, fk, false, fd, 0, from, &st, &mut tail).unwrap();
            assert_bits(&tail, &k_full[from..], "stochrsi.k");

            // `.d` line (is_d = true): the carried running sum of the `.d` SMA continues
            // the full frame's own, so the two agree bit for bit — also when the resume
            // is chained one row at a time from each returned state.
            let st = stochrsi_final_state(head, rp, fk, true, fd, 0, 0).unwrap();
            let mut tail = Vec::new();
            let _ = stochrsi_resume(&close, rp, fk, true, fd, 0, from, &st, &mut tail).unwrap();
            assert_bits(&tail, &d_full[from..], "stochrsi.d");
            let mut st = st;
            for row in from..close.len() {
                let mut one = Vec::new();
                let next = stochrsi_resume(&close[..=row], rp, fk, true, fd, 0, row, &st, &mut one).unwrap();
                assert_bits(&one, &d_full[row..=row], "stochrsi.d chained");
                st = next;
            }
            // the default fused `.d` kernel is the same SMA
            let d_default = crate::raw::indicators::stochrsi_d_default_sma(&close, 0).unwrap();
            let st = stochrsi_final_state(head, 14, 5, true, 3, 0, 0).unwrap();
            let mut tail = Vec::new();
            let _ = stochrsi_resume(&close, 14, 5, true, 3, 0, from, &st, &mut tail).unwrap();
            assert_bits(&tail, &d_default[from..], "stochrsi.d default");
        }
    }

    /// StochRSI guards: a too-short close (RSI never accrues `C+1` finite rows) declines
    /// the final state; a bad state length / `from` declines the resume; and an embedded
    /// NaN in the close keeps the resumed RSI rows NaN — the resume carries on exactly as
    /// the full computation does (each window holding a NaN RSI is NaN).
    #[test]
    fn stochrsi_guards_decline() {
        let (rp, fk, fd) = (14usize, 14usize, 3usize);

        // n < c || n - c < rsi_period -> final state declines (oscillators.rs:135).
        let short = series(20);
        assert!(stochrsi_final_state(&short, rp, fk, false, fd, 0, 0).is_none());

        // Bad state length / from -> resume declines (oscillators.rs:159).
        let close = series(200);
        let st = stochrsi_final_state(&close[..120], rp, fk, false, fd, 0, 0).unwrap();
        let bad = vec![0.0; 1]; // wrong length (!= c + 2)
        assert!(stochrsi_resume(&close, rp, fk, false, fd, 0, 120, &bad, &mut Vec::new()).is_none());
        assert!(stochrsi_resume(&close, rp, fk, false, fd, 0, 0, &st, &mut Vec::new()).is_none()); // from == 0

        // A NaN late in the close poisons the raw RSI from row 150 on: the resumed tail
        // equals the full computation's, NaN windows included.
        let mut nanclose = series(200);
        nanclose[150] = f64::NAN;
        let st = stochrsi_final_state(&nanclose[..140], rp, fk, false, fd, 0, 0).unwrap();
        let mut tail = Vec::new();
        let _ = stochrsi_resume(&nanclose, rp, fk, false, fd, 0, 140, &st, &mut tail).unwrap();
        let full = stochrsi_fastk(&nanclose, rp, fk);
        assert!(tail.iter().zip(&full[140..]).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(tail[10..].iter().all(|v| v.is_nan()));
    }


    /// RSI / CMO resume parity plus the flat-window output arms. A strictly increasing
    /// close drives RSI's `avg_loss == 0` branch (output 100); a flat close drives CMO's
    /// `gain + loss == 0` branch (output 0).
    #[test]
    fn rsi_cmo_resume_and_flat_window_arms() {
        let close = series(120);
        let p = 14usize;
        let rsi_full = rsi(&close, p);
        let cmo_full = cmo(&close, p);
        for &from in &[p + 1, 30, 60, 119] {
            let st = rsi_final_state(&close[..from], p).unwrap();
            let mut tail = Vec::new();
            let _ = rsi_resume(&close, p, from, &st, &mut tail).unwrap();
            assert_bits(&tail, &rsi_full[from..], "rsi");

            let st = cmo_final_state(&close[..from], p).unwrap();
            let mut tail = Vec::new();
            let _ = cmo_resume(&close, p, from, &st, &mut tail).unwrap();
            assert_bits(&tail, &cmo_full[from..], "cmo");
        }

        // from == 0 -> both resumes decline (oscillators.rs:384, 440).
        let st = rsi_final_state(&close, p).unwrap();
        assert!(rsi_resume(&close, p, 0, &st, &mut Vec::new()).is_none());
        let st = cmo_final_state(&close, p).unwrap();
        assert!(cmo_resume(&close, p, 0, &st, &mut Vec::new()).is_none());

        // period == 0 / n <= period -> final states decline (oscillators.rs:355, 415).
        assert!(rsi_final_state(&[1.0, 2.0], 5).is_none());
        assert!(cmo_final_state(&[1.0, 2.0], 5).is_none());

        // Strictly increasing close: avg_loss == 0, so RSI's `emit` returns 100 in the
        // resume's flat-loss arm (oscillators.rs:391).
        let up: Vec<f64> = (0..40).map(|i| i as f64).collect();
        let st = rsi_final_state(&up[..20], p).unwrap();
        let mut tail = Vec::new();
        let _ = rsi_resume(&up, p, 20, &st, &mut tail).unwrap();
        assert!(tail.iter().all(|&x| x == 100.0), "rsi flat-loss -> 100");

        // FlatRun close: gain + loss == 0, so CMO's resume returns 0 (oscillators.rs:453).
        let flat = vec![7.0; 40];
        let st = cmo_final_state(&flat[..20], p).unwrap();
        let mut tail = Vec::new();
        let _ = cmo_resume(&flat, p, 20, &st, &mut tail).unwrap();
        assert!(tail.iter().all(|&x| x == 0.0), "cmo flat-window -> 0");
    }
}
