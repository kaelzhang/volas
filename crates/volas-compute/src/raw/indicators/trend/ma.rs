//! Moving averages: SMA / EMA / SMMA / WMA / BBI, with the EMA / SMMA state-carry
//! resumes (their steps are [`smoothing`]'s, shared with the cascade and MACD families).

use crate::accum::{Accumulator, Csum};
use crate::guard::{all_finite, own_sums, ring_push, state_after, Order, Slide, Window};
use crate::guard::{NonFiniteRows, RowGuard, Unguarded};
use crate::missing;
use super::MaStage;
use crate::raw::kernels;
use crate::raw::smoothing;

/// Simple moving average; row 0 is at absolute position `origin` (see
/// [`crate::accum`]).
pub fn ma(close: &[f64], period: usize, origin: usize) -> Vec<f64> {
    // Move the kernel's owned buffer out (no copy) rather than `to_vec`.
    kernels::sma(close, period, origin)
}

/// Exponential moving average (TA-Lib: SMA-seeded, `k = 2/(period+1)`).
pub fn ema(close: &[f64], period: usize) -> Vec<f64> {
    ema_pass(close, period, &mut ())
}

/// EMA batch values and the terminal recurrence states from the same pass.
pub fn ema_pass(close: &[f64], period: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    kernels::sma_seeded_pass(close, period, kernels::ema_step(period), states)
}

/// Smoothed moving average (Wilder's RMA: SMA-seeded, `alpha = 1/period`).
pub fn smma(close: &[f64], period: usize) -> Vec<f64> {
    kernels::wilder(close, period)
}

// --- EMA-family state-carry (additive; the full-recompute fallback stays correct) ---
//
// A recursive EMA-style indicator compresses its whole history into a small fixed
// state: the single carried EMA (ema), the Wilder running value (smma), or the vector
// of cascaded sub-EMA stage values (dema/tema/t3/trix/macd). `*_final_state` captures
// that state after a full compute (returning `None` before the indicator has seeded, so
// the caller keeps the correct fallback); `*_resume` continues the recursion over only
// the new rows `[from, n)`, reading nothing before `from`, with the kernel's own step
// ([`smoothing`]), so a resume is bit-identical to the full computation. `from` is the
// cache's `valid_rows`; the carried state is the internal state as of row `from - 1`,
// which the plumbing guarantees is at or past the seed (a fresh full compute captured it
// on a non-empty column, and a slice only carries it when its end reaches `valid_rows`).
// The resume never reads `data[< from]`, so it continues correctly across a head-dropping
// slice.

/// Final single-EMA state `[ema]` after a full [`ema`] compute, or `None` if `data`
/// never seeded (the column is all-NaN → nothing to carry, keep the fallback).
pub fn ema_final_state(data: &[f64], period: usize) -> Option<Vec<f64>> {
    Some(vec![kernels::sma_seeded_last(data, period, kernels::ema_step(period))?])
}

/// Resume [`ema`] from `state = [ema_{from-1}]` over rows `[from, n)`, bit-identical to a
/// full recompute. Reads only `data[from..]`.
/// Appends rows `[from, n)` to `out` and returns the carried state.
/// Returns `None` without changing `out` if the input extents or periods are invalid.
pub fn ema_resume(data: &[f64], period: usize, from: usize, state: &[f64; 1], out: &mut Vec<f64>) -> Option<Vec<f64>> {
    if period == 0 { return None; }
    let k = smoothing::ema_k(period);
    let tail = data.get(from..)?;
    let first = out.len();
    let mut e = state[0];
    out.reserve(tail.len());
    for &x in tail {
        e = smoothing::ema_plain(e, x, k);
        out.push(e);
    }
    // As in the batch EMA, a nonfinite intermediate cannot become finite again.
    if !e.is_finite() {
        e = repair_ema_tail(tail, k, state[0], &mut out[first..]);
    }
    Some(vec![e])
}

#[cold]
#[inline(never)]
fn repair_ema_tail(tail: &[f64], k: f64, mut e: f64, out: &mut [f64]) -> f64 {
    for (&x, slot) in tail.iter().zip(out) {
        e = smoothing::ema(e, x, k);
        *slot = e;
    }
    e
}

/// Single new-row EMA resume: the value at `row`, with the carried state as of `row`
/// (`[e]`, the value itself) written into `next` — no allocation (the live single-bar
/// fast path, bit-identical to [`ema_resume`] from the same state). `None` if the state
/// or `next` does not have exactly one word, or `row` is out of range.
pub fn ema_resume_one(
    data: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if period == 0 { return None; }
    let &[e] = state else { return None };
    let x = *data.get(row)?;
    let [slot] = next else { return None };
    *slot = smoothing::ema(e, x, smoothing::ema_k(period));
    Some(*slot)
}

/// Final Wilder/SMMA state `[rma]` after a full [`smma`] compute, or `None` if `data`
/// never seeded.
pub fn smma_final_state(data: &[f64], period: usize) -> Option<Vec<f64>> {
    Some(vec![kernels::wilder_last(data, period)?])
}

/// Resume [`smma`] from `state = [rma_{from-1}]` over rows `[from, n)`. Reads only
/// `data[from..]`.
/// Appends rows `[from, n)` to `out` and returns the carried state.
/// Returns `None` without changing `out` if the input extents or periods are invalid.
pub fn smma_resume(
    data: &[f64],
    period: usize,
    from: usize,
    state: &[f64; 1],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if period == 0 || from > data.len() { return None; }
    let wilder = smoothing::Wilder::new(period);
    let n = data.len();
    let mut w = state[0];
    out.reserve(n.saturating_sub(from));
    for &x in &data[from..n] {
        w = wilder.step(w, x);
        out.push(w);
    }
    Some(vec![w])
}

/// Single new-row SMMA resume: the value at `row`, with the state as of `row` (`[w]`,
/// the value itself) written into `next` — no allocation (bit-identical to
/// [`smma_resume`]). `None` if the state or `next` does not have exactly one word,
/// or `row` is out of range.
pub fn smma_resume_one(
    data: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if period == 0 { return None; }
    let &[w] = state else { return None };
    let x = *data.get(row)?;
    let [slot] = next else { return None };
    *slot = smoothing::Wilder::new(period).step(w, x);
    Some(*slot)
}

/// Weighted moving average — linearly increasing weights `1..=period`, the newest
/// bar weighted heaviest (TA-Lib WMA). O(n) via a running sum + running weighted
/// sum, both exact ([`Csum`], re-summed whenever one could not hold its sum; the
/// weighted terms exact products — [`wma_slide`]), so a window's average is its own
/// however long the slide — which is also why it does not depend on `_origin`, the
/// frame's position every kernel takes. Lookback `period-1`.
pub fn wma(data: &[f64], period: usize, _origin: usize) -> Vec<f64> {
    wma_pass(data, period, _origin, &mut ())
}

/// WMA batch pass with terminal-state publication.
pub fn wma_pass<S: crate::pass::StateSink>(data: &[f64], period: usize, _origin: usize, states: &mut S) -> Vec<f64> {
    let n = data.len();
    if period == 0 { return vec![f64::NAN; n]; }
    if period > n {
        if S::CAPTURE {
            let mut prev = wma_initial();
            let mut next = prev.clone();
            for i in 0..n {
                wma_row(period, i, &|j| data[j], &prev, &mut next);
                states.record(i, n, |out| out.extend_from_slice(&next));
                std::mem::swap(&mut prev, &mut next);
            }
        }
        return vec![f64::NAN; n];
    }
    // Skip a leading-NaN warm-up prefix (derived inputs — e.g. the stochastic %K line —
    // warm up with NaN): compute from the first finite value onward, mirroring sma/ema.
    let start = data.iter().position(|x| !x.is_nan()).unwrap_or(n);
    wma_publish_prefix(states, start, n);
    if period > n - start {
        if S::CAPTURE {
            let mut prev = wma_initial();
            let mut next = prev.clone();
            for i in start..n {
                wma_row(period, i, &|j| data[j], &prev, &mut next);
                states.record(i, n, |out| out.extend_from_slice(&next));
                std::mem::swap(&mut prev, &mut next);
            }
        }
        return vec![f64::NAN; n];
    }
    let (values, finite) = wma_with::<Unguarded, S>(&data[start..], period, states, start, n);
    let values = if finite {
        values
    } else {
        wma_nonfinite(data, period, states, start)
    };
    if start == 0 { values } else {
        let mut out = vec![f64::NAN; n];
        out[start..].copy_from_slice(&values);
        out
    }
}

#[cold]
#[inline(never)]
fn wma_nonfinite<S: crate::pass::StateSink>(data: &[f64], period: usize, states: &mut S, start: usize) -> Vec<f64> {
    states.restart();
    wma_publish_prefix(states, start, data.len());
    wma_with::<NonFiniteRows, S>(&data[start..], period, states, start, data.len()).0
}

/// Skipped leading NaNs carry the initial WMA state, including requested anchors.
/// Keep them in the same arena as the suffix, in the caller's row coordinates.
fn wma_publish_prefix<S: crate::pass::StateSink>(states: &mut S, start: usize, len: usize) {
    if !S::CAPTURE { return; }
    let mut from = 0;
    while from < start {
        let end = states.next_end(from + 1, len);
        if end > start { break; }
        states.record(end - 1, len, |out| out.extend_from_slice(&WMA_INITIAL));
        from = end;
    }
}

volas_core::fma_dispatch! {
/// The sliding WMA under a row guard (`period <= data.len()`); also returns whether
/// the running sums stayed finite. A window holding a non-finite row is weighted
/// directly on its own rows.
fn wma_with[G: RowGuard, S: crate::pass::StateSink]::[G, S](data: &[f64], period: usize, states: &mut S, start: usize, len: usize) -> (Vec<f64>, bool) {
    let n = data.len();
    let mut out = crate::buf::OutBuf::warmup(n, period - 1);
    let denom = wma_weight_sum(period);
    let pf = period as f64;
    let mut guard = G::default();
    let mut finite = true;
    // Re-sum at an anchor or when a sum went inexact. The fast pass stops once a
    // non-finite row has poisoned it (the careful pass recomputes every row); the
    // careful pass, whose sums hold finite rows only, always re-sums.
    let mut reanchor = |guard: &G, sum: &mut Csum, wsum: &mut Csum, end: usize| {
        finite &= sum.value().is_finite() && wsum.value().is_finite();
        if finite || !guard.counts(false) {
            (*sum, *wsum) = wma_sums(data[end + 1 - period..=end].iter().copied(), |x| guard.counts(!crate::missing::is_missing(x)));
        }
    };
    let exact = |a: &Csum, b: &Csum| a.is_exact() && b.is_exact();
    // Seed the first full window directly.
    let mut sum = Csum::default(); // plain window sum
    let mut wsum = Csum::default(); // weighted sum: newest bar * period ... oldest * 1
    let mut seeded = 0;
    if S::CAPTURE {
        // Publish partial windows during the seed, stopping only at requested
        // ends. The full-window seed and the sliding loop keep their own schedule.
        let mut end = states.next_end(start + 1, len);
        while end < start + period {
            for (j, &price) in data.iter().enumerate().take(end - start).skip(seeded) {
                if guard.enter(!crate::missing::is_missing(price)) {
                    wma_seed(&mut sum, &mut wsum, j, price);
                }
            }
            seeded = end - start;
            states.record(end - 1, len, |out| Slide::append_components(out, [sum, wsum], guard.bad(), seeded));
            end = states.next_end(end + 1, len);
        }
    }
    #[allow(clippy::needless_range_loop)] // numeric kernel: index-loop kept for hot-path codegen stability
    for j in seeded..period {
        if guard.enter(!crate::missing::is_missing(data[j])) {
            wma_seed(&mut sum, &mut wsum, j, data[j]);
        }
        if !exact(&sum, &wsum) && j + 1 == period {
            reanchor(&guard, &mut sum, &mut wsum, j);
        }
    }
    states.record(start + period - 1, len, |out| Slide::append_components(out, [sum, wsum], guard.bad(), period));
    // SAFETY: both callers admit `1 <= period <= n`, so row `period - 1` is inside the buffer.
    unsafe { out.set(period - 1, if guard.clean() { wma_mean(&wsum, denom, guard.counts(false), data[..period].iter().copied()) } else { f64::NAN }) };
    // Slide: dropping the oldest (weight 1) raises every retained weight by one.
    for i in period..n {
        let entering = data[i];
        let leaving = data[i - period];
        let came_in = guard.enter(!crate::missing::is_missing(entering));
        let went_out = guard.leave(!crate::missing::is_missing(leaving));
        wma_slide(&mut sum, &mut wsum, pf, came_in.then_some(entering), went_out.then_some(leaving));
        if !exact(&sum, &wsum) {
            reanchor(&guard, &mut sum, &mut wsum, i);
        }
        // SAFETY: `i < n`, the buffer's length.
        unsafe { out.set(i, if guard.clean() { wma_mean(&wsum, denom, guard.counts(false), data[i + 1 - period..=i].iter().copied()) } else { f64::NAN }) };
        states.record(start + i, len, |out| Slide::append_components(out, [sum, wsum], guard.bad(), period));
    }
    let unguarded = guard.counts(false);
    if unguarded && !(finite && sum.value().is_finite()) {
        // An input NaN may carry the debug buffer's unwritten-slot marker.
        return (Vec::new(), false);
    }
    let out = out.finish();
    let finite = !unguarded || crate::range::finite_means(&out, period - 1);
    (out, finite)
}
}

/// The weighted mean `Σw·x / denom` of a clean window from its exact weighted sum — or,
/// where finite rows carried that sum past the `f64` range, from the window's own `rows`
/// (oldest first, weight `1..`) scaled into it ([`crate::range::mean`]). The `fast` pass
/// reads its sum as it is: a poisoned one is left to the careful pass.
#[inline(always)]
fn wma_mean(wsum: &Csum, denom: f64, fast: bool, rows: impl Iterator<Item = f64>) -> f64 {
    if fast {
        return wsum.mean(denom);
    }
    crate::range::mean(wsum, denom, || rows.enumerate().map(|(j, x)| ((j + 1) as f64, x)))
}

/// The WMA sums `(Σx, Σw·x)` of one window, its rows oldest first (weight `1..`),
/// those `admit` keeps — the seed of a first window, and every re-sum (out of the
/// slide's loop).
#[cold]
#[inline(never)]
fn wma_sums(rows: impl Iterator<Item = f64> + Clone, admit: impl Fn(f64) -> bool) -> (Csum, Csum) {
    let [sum, wsum] = Csum::settle(wma_sums_in(rows.clone(), &admit), || wma_sums_in(rows, &admit));
    (sum, wsum)
}

volas_core::fma_dispatch! {
/// [`wma_sums`] over an [`Accumulator`].
fn wma_sums_in[A: Accumulator]::[A](rows: impl Iterator<Item = f64>, admit: &impl Fn(f64) -> bool) -> [A; 2] {
    let (mut sum, mut wsum) = (A::default(), A::default());
    for (j, x) in rows.enumerate() {
        if admit(x) {
            wma_seed(&mut sum, &mut wsum, j, x);
        }
    }
    [sum, wsum]
}
}

/// The sum of the WMA weights `1..=period`, `period·(period+1)/2`, formed in `u128` —
/// exact for every `period` — and rounded to `f64` once.
fn wma_weight_sum(period: usize) -> f64 {
    let q = period as u128;
    (q * (q + 1) / 2) as f64
}

/// Seed the first WMA window with its `j`-th row (weight `j + 1`), the weighted term
/// exact.
#[inline(always)]
fn wma_seed<A: Accumulator>(sum: &mut A, wsum: &mut A, j: usize, x: f64) {
    sum.add(x);
    wsum.add_prod(x, (j + 1) as f64);
}

/// Slide the WMA sums one row: the entering row (if in the sums) joins `Σw·x` at
/// weight `period` (exactly), every retained weight drops by one (`Σw·x` loses the old
/// `Σx`, both its words), then `Σx` takes the entering row and drops the leaving one.
#[inline(always)]
fn wma_slide(sum: &mut Csum, wsum: &mut Csum, pf: f64, entering: Option<f64>, leaving: Option<f64>) {
    if let Some(e) = entering {
        wsum.add_prod(pf, e);
    }
    wsum.sub_sum(sum);
    if let Some(e) = entering {
        sum.add(e);
    }
    if let Some(l) = leaving {
        sum.sub(l);
    }
}

/// Volume-Weighted Moving Average (TradingView `ta.vwma`): `Σ(close·volume, n) /
/// Σ(volume, n)` over each trailing `period` window. A window whose volume sums
/// to zero yields `NaN` (no weight). Row 0 is at absolute position `origin`. Lookback
/// `period-1`. O(n) sliding, exact sums ([`Csum`]).
pub fn vwma(close: &[f64], volume: &[f64], period: usize, origin: usize) -> Vec<f64> {
    vwma_pass(close, volume, period, origin, &mut ())
}

/// VWMA batch pass with terminal-state publication.
pub fn vwma_pass(close: &[f64], volume: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    vwma_pass_with(close, volume, period, origin, false, states)
}

/// Batch VWMA with an optional proof that each input is inside the magnitude band.
pub fn vwma_pass_with(close: &[f64], volume: &[f64], period: usize, origin: usize, within_band: bool, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    if close.len() != volume.len() { return Vec::new(); }
    if within_band { vwma_rows::<true>(close, volume, period, origin, states) }
    else { vwma_rows::<false>(close, volume, period, origin, states) }
}

fn vwma_rows<const BANDED: bool>(close: &[f64], volume: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    let n = close.len();
    if period == 0 || period > n || origin.checked_add(n).is_none() {
        return vec![f64::NAN; n];
    }
    let mut out = crate::buf::OutBuf::warmup(n, period - 1);
    let mut pv = Csum::default(); // Σ close·volume
    let mut vv = Csum::default(); // Σ volume
    let volume = &volume[..n];
    let reanchor = |i| {
        Csum::of_rows((i + 1 - period..=i).map(|j| [close[j] * volume[j], volume[j]]))
    };
    for (i, (&c, &v)) in close[..period].iter().zip(&volume[..period]).enumerate() {
        let entering = c * v;
        if !BANDED && crate::range::product_needs_recovery(entering, c, v) {
            return vwma_nonfinite(close, volume, period, origin, out, states);
        }
        pv.add(entering);
        vv.add(v);
        if i + 1 == period {
            if !(pv.is_exact() && vv.is_exact()) {
                if !(pv.value().is_finite() && vv.value().is_finite()) {
                    return vwma_nonfinite(close, volume, period, origin, out, states);
                }
                [pv, vv] = reanchor(i);
            }
            // SAFETY: `i < period <= n`, the buffer's length.
            unsafe { out.set(i, vwma_settled(close, volume, period, i, [pv.value(), vv.value()], vv.is_exact())) };
        }
        states.record(i, n, |out| Slide::append_components(out, [pv, vv], 0, origin + i + 1));
    }
    let mut start = period;
    while start < n {
        let end = states.next_end(start + 1, n);
        let entering_rows = close[start..end].iter().zip(&volume[start..end]);
        let leaving_rows = close[start - period..end - period].iter().zip(&volume[start - period..end - period]);
        for (offset, ((&c, &v), (&old_close, &old_volume))) in entering_rows.zip(leaving_rows).enumerate() {
            let i = start + offset;
            let entering = c * v;
            // Each term is admitted when it enters. Departures and re-anchoring
            // can form the same product without checking its lower bound again.
            if !BANDED && crate::range::product_needs_recovery(entering, c, v) {
                return vwma_nonfinite(close, volume, period, origin, out, states);
            }
            pv.add(entering);
            vv.add(v);
            pv.sub(old_close * old_volume);
            vv.sub(old_volume);
            if !(pv.is_exact() && vv.is_exact()) {
                if !(pv.value().is_finite() && vv.value().is_finite()) {
                    return vwma_nonfinite(close, volume, period, origin, out, states);
                }
                [pv, vv] = reanchor(i);
            }
            // SAFETY: `i` indexes `close[start..end]`, so `i < n`, the buffer's length.
            unsafe { out.set(i, vwma_settled(close, volume, period, i, [pv.value(), vv.value()], vv.is_exact())) };
        }
        states.record(end - 1, n, |out| Slide::append_components(out, [pv, vv], 0, origin + end));
        start = end;
    }
    out.finish()
}

#[inline(always)]
fn vwma_terms(close: f64, volume: f64) -> [f64; 2] {
    [crate::range::checked_product(close, volume), volume]
}

// Keep admission and window-local IEEE recovery out of the numerical loop's body.
#[cold]
#[inline(never)]
fn vwma_nonfinite(close: &[f64], volume: &[f64], period: usize, origin: usize, mut out: crate::buf::OutBuf, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    let n = close.len();
    states.restart();
    // A non-finite bar entered: window-local careful path (see `crate::guard`).
    crate::guard::window_sums_pass(n, period, Order::AddDrop, origin, |i| vwma_terms(close[i], volume[i]), |i, s| {
        // SAFETY: `window_sums_pass` emits rows below its `n`, the buffer's length.
        unsafe { out.set(i, vwma_settled(close, volume, period, i, s, false)) };
    }, states);
    out.finish()
}

/// Read a full window. A finite, nonzero quotient proves both sums are finite.
/// Even an exact pair of accumulator words can round to infinity when read.
#[inline(always)]
fn vwma_settled(close: &[f64], volume: &[f64], period: usize, i: usize, [pv, vv]: [f64; 2], exact_volume: bool) -> f64 {
    let value = pv / vv;
    if value != 0.0 && value.is_finite() {
        value
    } else {
        vwma_recover_value(close, volume, period, i, vv, value, exact_volume)
    }
}

#[cold]
#[inline(never)]
fn vwma_recover_value(close: &[f64], volume: &[f64], period: usize, i: usize, vv: f64, value: f64, exact_volume: bool) -> f64 {
    if value == 0.0 && vv.is_finite() {
        value
    } else if vv == 0.0 && exact_volume {
        // A zero subtotal from exact words needs no window scan.
        f64::NAN
    } else {
        vwma_wide(close, volume, period, i)
    }
}

#[cold]
#[inline(never)]
fn vwma_wide(close: &[f64], volume: &[f64], period: usize, i: usize) -> f64 {
    use volas_core::float::{wide_average, Wide};

    let rows = i + 1 - period..=i;
    if rows.clone().any(|j| crate::missing::any_of(&[close[j], volume[j]])) {
        return f64::NAN;
    }
    let volume_at = |j: usize| Wide::of(volume[j]);
    let pv = wide_average(rows.clone().map(|j| Wide::of(close[j]).mul(volume_at(j))), 1);
    let vv = wide_average(rows.map(volume_at), 1);
    if vv.is_zero() { f64::NAN } else { pv.div(vv).value() }
}

/// Arnaud Legoux Moving Average (TradingView `ta.alma`): a Gaussian-weighted
/// window MA. `m = offset·(period-1)` (NOT floored — matching Pine's standard
/// form), `s = period/sigma`, weight `wᵢ = exp(-(i-m)²/(2s²))` for `i = 0..period`
/// applied oldest→newest, normalized to sum 1. Lookback `period-1`.
pub fn alma(close: &[f64], period: usize, offset: f64, sigma: f64) -> Vec<f64> {
    let n = close.len();
    let mut out = vec![f64::NAN; n];
    if period == 0 || period > n {
        return out;
    }
    let m = offset * (period - 1) as f64;
    let s = period as f64 / sigma;
    let width = 2.0 * s * s;
    let mut w = vec![0.0; period];
    let mut norm = Csum::default();
    for (i, wi) in w.iter_mut().enumerate() {
        let d = i as f64 - m;
        *wi = (-(d * d) / width).exp();
        norm.add(*wi);
    }
    let norm = norm.value();
    let norm = if norm < f64::MIN_POSITIVE || width == 0.0 {
        alma_shift_weights(&mut w, m, s)
    } else {
        norm
    };
    for wi in w.iter_mut() {
        *wi /= norm;
    }
    let start = period - 1;
    for (value, prices) in out[start..].iter_mut().zip(close.windows(period)) {
        let mut acc = 0.0;
        for (&price, &weight) in prices.iter().zip(&w) {
            acc += price * weight;
        }
        *value = acc;
    }
    if missing::any_missing(&out[start..]) {
        crate::range::settle(&mut out, start, |i| alma_wide(&close[i - start..=i], &w));
    }
    out
}

#[cold]
#[inline(never)]
fn alma_shift_weights(weights: &mut [f64], centre: f64, scale: f64) -> f64 {
    let nearest = (centre - centre.round().clamp(0.0, (weights.len() - 1) as f64)).abs();
    let mut norm = Csum::default();
    for (i, weight) in weights.iter_mut().enumerate() {
        let distance = (i as f64 - centre).abs();
        let gap = distance - nearest;
        // Shift the exponents by the nearest sample's exponent. Factor the
        // difference of squares and divide separately so a tiny width stays usable.
        *weight = if gap == 0.0 { 1.0 } else {
            (-0.5 * (gap / scale) * ((distance + nearest) / scale)).exp()
        };
        norm.add(*weight);
    }
    norm.value()
}

#[cold]
#[inline(never)]
fn alma_wide(prices: &[f64], weights: &[f64]) -> f64 {
    use crate::range::{lower, raise};
    if missing::any_missing(prices) { return f64::NAN; }
    let (mut acc, mut low, mut high) = (0.0, f64::INFINITY, f64::NEG_INFINITY);
    for (&price, &weight) in prices.iter().zip(weights) {
        acc += lower(price) * weight;
        low = low.min(price);
        high = high.max(price);
    }
    // Rounding the normalised weights can move their convex combination past
    // the range of the window by an ulp, including past f64::MAX.
    raise(acc).clamp(low, high)
}

/// Hull Moving Average (TradingView `ta.hma`): `WMA(2·WMA(close, n/2) −
/// WMA(close, n), round(√n))`, with `n/2` floored. Lower lag than a plain WMA.
/// Row 0 is at absolute position `origin`. Lookback `n + round(√n) − 2`.
pub fn hma(close: &[f64], period: usize, origin: usize) -> Vec<f64> {
    hma_pass(close, period, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn hma_pass<S: crate::pass::StateSink>(close: &[f64], period: usize, origin: usize, states: &mut S) -> Vec<f64> {
    let n = close.len();
    if period == 0 || period > n {
        return vec![f64::NAN; n];
    }
    // period 1 is degenerate (half = 0 → `wma(close, 0)` is all-NaN); like the rest of
    // the MA family at period 1, keep finite inputs and publish missing otherwise.
    if period == 1 {
        return close.iter().map(|&v| missing::term(&[v], v)).collect();
    }
    let half = period / 2;
    let sq = (period as f64).sqrt().round() as usize;
    let (mut a, mut b, mut c) = (states.child(), states.child(), states.child());
    let wma_half = wma_pass(close, half, origin, &mut a);
    let wma_full = wma_pass(close, period, origin, &mut b);
    let raw = crate::range::compose(n, period - 1, false, |i| hma_blend_of(wma_half[i], wma_full[i]), |i| hma_blend(wma_half[i], wma_full[i]));
    let values = wma_pass(&raw, sq, origin, &mut c);
    states.compose(n, &[&a, &b, &c], |end, out| crate::guard::append_ring(out, &raw, end, sq));
    values
}

/// Symmetrically-Weighted Moving Average (TradingView `ta.swma`): fixed 4-bar
/// window, weights `[1/6, 2/6, 2/6, 1/6]` (oldest→newest). Lookback 3.
pub fn swma(close: &[f64]) -> Vec<f64> {
    swma_with(close, false)
}

/// SWMA with prices known finite and within the input magnitude limit.
pub fn swma_with(close: &[f64], bounded: bool) -> Vec<f64> {
    let rows = |i: usize| [close[i - 3], close[i - 2], close[i - 1], close[i]];
    crate::range::compose(close.len(), 3, bounded, |i| swma_mean(rows(i)), |i| {
        let window = rows(i);
        if window.iter().all(|x| x.is_finite()) {
            crate::range::symmetric_four_mean_wide(window, swma_mean)
        } else {
            f64::NAN
        }
    })
}

#[inline(always)]
fn swma_mean(rows: [f64; 4]) -> f64 {
    crate::range::symmetric_four_mean(rows, |[a, b, c, d]| a / 6.0 + b * 2.0 / 6.0 + c * 2.0 / 6.0 + d / 6.0, f64::is_finite)
}

/// HMA's blend `2·WMA(n/2) − WMA(n)`, the one owner of it for the full computation and
/// the step; finite averages whose blend overflows although it is a number are blended
/// scaled into range ([`crate::range::widened`]).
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
    crate::range::widened([half, full], 1, |[half, full]| hma_blend_of(half, full))
}

/// BBI's mean of its four averages, shared by batch and step.
#[inline(always)]
fn bbi_of<const BOUNDED: bool>(m: [f64; 4]) -> f64 {
    let plain = |[a, b, c, d]: [f64; 4]| ((a + b) + c + d) / 4.0;
    let value = plain(m);
    if !BOUNDED && value.is_infinite() { bbi_wide(m, plain) } else { value }
}

#[cold]
#[inline(never)]
fn bbi_wide(means: [f64; 4], plain: impl Fn([f64; 4]) -> f64) -> f64 {
    crate::range::fitted_value::<4, 4>(means, plain)
}

/// Bull and Bear Index (`mean of ma:a, ma:b, ma:c, ma:d`); row 0 at absolute position
/// `origin`.
pub fn bbi(close: &[f64], a: usize, b: usize, c: usize, d: usize, origin: usize) -> Vec<f64> {
    bbi_pass(close, a, b, c, d, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn bbi_pass<S: crate::pass::StateSink>(close: &[f64], a: usize, b: usize, c: usize, d: usize, origin: usize, states: &mut S) -> Vec<f64> {
    let data = close;
    let (mut sa, mut sb, mut sc, mut sd) = (states.child(), states.child(), states.child(), states.child());
    let ma_a = kernels::sma_pass(data, a, origin, &mut sa);
    let ma_b = kernels::sma_pass(data, b, origin, &mut sb);
    let ma_c = kernels::sma_pass(data, c, origin, &mut sc);
    let ma_d = kernels::sma_pass(data, d, origin, &mut sd);
    states.compose(close.len(), &[&sa, &sb, &sc, &sd], |_, _| {});
    if volas_core::missing::input_fact(data).is_bounded() {
        bbi_rows::<true>(ma_a, ma_b, ma_c, ma_d)
    } else {
        bbi_rows::<false>(ma_a, ma_b, ma_c, ma_d)
    }
}

fn bbi_rows<const BOUNDED: bool>(mut out: Vec<f64>, b: Vec<f64>, c: Vec<f64>, d: Vec<f64>) -> Vec<f64> {
    for (((a, b), c), d) in out.iter_mut().zip(b).zip(c).zip(d) { *a = bbi_of::<BOUNDED>([*a, b, c, d]); }
    out
}

// ---------------------------------------------------------------------------
// Resumable forms: each finite-window average carries the running sums of its full
// computation (in its exact operation order), so a resume of one row at a time is
// bit-identical to recomputing the whole column — and replacing the newest row costs
// one step.
// ---------------------------------------------------------------------------

/// The resumable state of [`wma`]: `[Σx, Σw·x]` (each a [`Csum`]), the non-finite rows
/// in the window, the rows since the first non-NaN value (the seed of the first window,
/// then the slide).
pub(crate) const WMA_STATE: usize = 2 * Csum::STATE + 2;
const WMA_INITIAL: [f64; WMA_STATE] = [0.0; WMA_STATE];

/// The state of a WMA before its first row.
pub(crate) fn wma_initial() -> Vec<f64> {
    WMA_INITIAL.to_vec()
}

pub(super) fn read_wma_state(state: &[f64]) -> Option<(Csum, Csum, usize, usize)> {
    let [sum, sum_error, weighted, weighted_error, bad, seen] = *<&[f64; WMA_STATE]>::try_from(state).ok()?;
    Some((
        Csum::from_state(&[sum, sum_error])?,
        Csum::from_state(&[weighted, weighted_error])?,
        crate::guard::decode_state_count(bad)?,
        crate::guard::decode_state_count(seen)?,
    ))
}

volas_core::fma_dispatch! {
/// One row of [`wma`] over the series `term` (the careful [`wma_with`] loop, its
/// leading-NaN skip included), from `state` into `next`.
pub(crate) fn wma_row(period: usize, row: usize, term: &impl Fn(usize) -> f64, state: &[f64], next: &mut [f64]) -> Option<f64> {
    // Every caller (`MaStage::step`, the HMA / DKX / Coppock steps) checks both lengths.
    debug_assert!(state.len() == WMA_STATE && next.len() == WMA_STATE);
    if period == 0 { return None; }
    let (mut sum, mut wsum, mut bad, seen) = read_wma_state(state)?;
    if !crate::guard::holds_window(row, seen, period) {
        return None;
    }
    let x = term(row);
    if seen == 0 && x.is_nan() {
        // the leading-NaN warm-up: skipped (not a row of the average yet)
        next.copy_from_slice(state);
        return Some(f64::NAN);
    }
    let denom = wma_weight_sum(period);
    let pf = period as f64;
    let value = if seen < period {
        // seed the first full window directly
        if !crate::missing::is_missing(x) {
            wma_seed(&mut sum, &mut wsum, seen, x);
        } else {
            bad += 1;
        }
        if seen + 1 == period {
            if !(sum.is_exact() && wsum.is_exact()) {
                (sum, wsum) = wma_sums((row + 1 - period..=row).map(term), |v| !crate::missing::is_missing(v));
            }
            if bad == 0 { wma_mean(&wsum, denom, false, (row + 1 - period..=row).map(term)) } else { f64::NAN }
        } else {
            f64::NAN
        }
    } else {
        let leaving = term(row - period);
        let came_in = !crate::missing::is_missing(x);
        let went_out = !crate::missing::is_missing(leaving);
        if !went_out {
            // a state counting no non-finite row against one leaving is not this window's
            bad = bad.checked_sub(1)?;
        }
        if !came_in {
            bad += 1;
        }
        wma_slide(&mut sum, &mut wsum, pf, came_in.then_some(x), went_out.then_some(leaving));
        if !(sum.is_exact() && wsum.is_exact()) {
            (sum, wsum) = wma_sums((row + 1 - period..=row).map(term), |v| !crate::missing::is_missing(v));
        }
        if bad == 0 { wma_mean(&wsum, denom, false, (row + 1 - period..=row).map(term)) } else { f64::NAN }
    };
    sum.write_state(&mut next[..2]);
    wsum.write_state(&mut next[2..4]);
    next[4] = bad as f64;
    next[5] = (seen + 1).min(period) as f64;
    Some(value)
}
}

/// The period `mavp` (TA-Lib MAVP) averages a row over: the row's `periods` value
/// truncated toward zero and clamped to `[min_period, max_period]`. `None` when that value
/// is missing — the row reads no average and is missing (the per-row term rule, see
/// [`crate::missing`]); a cast would read it as `0` and clamp it to `min_period`.
#[inline]
pub fn mavp_period(value: f64, min_period: usize, max_period: usize) -> Option<usize> {
    if missing::is_missing(value) || min_period > max_period {
        return None; // limits out of order hold no period
    }
    let limit = |p: usize| i64::try_from(p).unwrap_or(i64::MAX);
    Some((value as i64).clamp(limit(min_period), limit(max_period)) as usize)
}

/// [`ma`]'s state after the rows of `close` (row 0 at absolute position `origin`) —
/// see [`MaStage`].
pub fn ma_state(close: &[f64], period: usize, matype: usize, origin: usize) -> Option<Vec<f64>> {
    MaStage::new(period, matype)?.state(close.len(), origin, |j| close[j])
}

/// One row of [`ma`] (of `matype`) at `row`, from `state` into `next`.
pub fn ma_step(
    close: &[f64],
    period: usize,
    matype: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if row >= close.len() {
        return None;
    }
    MaStage::new(period, matype)?.step(row, |j| close[j], state, next)
}

/// [`vwma`]'s state (row 0 at absolute position `origin`): the [`Slide`] of `[Σc·v, Σv]`.
pub fn vwma_state(close: &[f64], volume: &[f64], period: usize, origin: usize) -> Option<Vec<f64>> {
    if period == 0 { return None; }
    if close.len() != volume.len() { return None; }
    state_after(Slide::<2>::initial(origin), close.len(), |row, prev, next| {
        vwma_step(close, volume, period, row, prev, next)
    })
}

/// One row of [`vwma`] at `row`, from `state` into `next`.
pub fn vwma_step(
    close: &[f64],
    volume: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if close.len() != volume.len() { return None; }
    if period == 0 || row >= close.len() || next.len() != Slide::<2>::STATE {
        return None;
    }
    let term = |i: usize| vwma_terms(close[i], volume[i]);
    let mut slide = Slide::<2>::from_state(state)?.counting(Order::AddDrop, period, row, |j| all_finite(term(j)).1)?;
    let value = match slide.row(Order::AddDrop, period, row, |j| all_finite(term(j))) {
        Window::Partial => f64::NAN,
        Window::Sums(s) => vwma_settled(close, volume, period, row, s.map(|c| c.value()), s[1].is_exact()),
        Window::Bad => vwma_settled(close, volume, period, row, own_sums(row + 1 - period..=row, term), false),
    };
    slide.write_state(next);
    Some(value)
}

/// [`hma`]'s state: its two WMAs of close, its WMA of their blend, and the last
/// `round(√period)` blended values that last WMA reads.
fn hma_parts(period: usize) -> (usize, usize) {
    (period / 2, (period as f64).sqrt().round() as usize)
}

/// The length of [`hma`]'s state.
fn hma_state_len(period: usize) -> usize {
    3 * WMA_STATE + hma_parts(period).1
}

/// [`hma`]'s state after the rows of `close` (row 0 at absolute position `origin`).
pub fn hma_state(close: &[f64], period: usize, _origin: usize) -> Option<Vec<f64>> {
    if period < 2 || hma_parts(period).1 > close.len() {
        return None;
    }
    let mut init = [wma_initial(), wma_initial(), wma_initial()].concat();
    init.resize(hma_state_len(period), 0.0);
    state_after(init, close.len(), |row, prev, next| {
        hma_step(close, period, row, prev, next)
    })
}

/// One row of [`hma`] at `row`, from `state` into `next`.
pub fn hma_step(
    close: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if period < 2 || row >= close.len() || state.len() != hma_state_len(period) || next.len() != state.len() {
        return None;
    }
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
    let value = wma_row(sq, row, &blend, s_out, n_out)?;
    next[..3 * WMA_STATE].copy_from_slice(&staged);
    ring_push(ring, raw, &mut next[3 * WMA_STATE..]);
    Some(value)
}

/// [`bbi`]'s state: the four SMAs of close (row 0 at absolute position `origin`).
pub fn bbi_state(close: &[f64], a: usize, b: usize, c: usize, d: usize, origin: usize) -> Option<Vec<f64>> {
    if [a, b, c, d].contains(&0) { return None; }
    state_after(Slide::<1>::initial(origin).repeat(4), close.len(), |row, prev, next| {
        bbi_step(close, a, b, c, d, row, prev, next)
    })
}

volas_core::fma_dispatch! {
/// One row of [`bbi`] at `row`, from `state` into `next`.
#[allow(clippy::too_many_arguments)]
pub fn bbi_step(
    close: &[f64],
    a: usize,
    b: usize,
    c: usize,
    d: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    const S: usize = kernels::SMA_STATE;
    if row >= close.len() || state.len() != 4 * S || next.len() != 4 * S {
        return None;
    }
    let term = |j: usize| close[j];
    let mut staged = [0.0; 4 * S];
    let mut m = [0.0; 4];
    for (k, p) in [a, b, c, d].into_iter().enumerate() {
        m[k] = kernels::sma_step(p, row, term, &state[k * S..(k + 1) * S], &mut staged[k * S..(k + 1) * S])?;
    }
    next.copy_from_slice(&staged);
    Some(bbi_of::<false>(m))
}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wma_leading_nan_terminal_states_match_the_row_owner() {
        for data in [vec![f64::NAN; 3], vec![f64::NAN, f64::NAN, 2.0]] {
            let mut expected_after = wma_initial();
            let mut expected_before = expected_after.clone();
            for row in 0..data.len() {
                let mut next = wma_initial();
                wma_row(2, row, &|j| data[j], &expected_after, &mut next).unwrap();
                expected_before = expected_after;
                expected_after = next;
            }
            let mut states = crate::pass::States::default();
            let values = wma_pass(&data, 2, 0, &mut states);
            assert!(values.iter().all(|value| value.is_nan()));
            assert_eq!(states.before, Some(expected_before));
            assert_eq!(states.after, Some(expected_after));
        }
    }

    #[test]
    fn wma_prefix_anchors_and_fallback_states_match_the_row_owner() {
        for data in [vec![f64::NAN; 8], vec![f64::NAN, f64::NAN, f64::NAN, f64::NAN, 2.0, 3.0, f64::INFINITY, 4.0]] {
            let mut states = crate::pass::States::with_marks(vec![2, 4, 6]);
            wma_pass(&data, 2, 0, &mut states);
            let expected = |end| state_after(wma_initial(), end, |row, prev, next| {
                wma_row(2, row, &|j| data[j], prev, next)
            }).unwrap();
            for end in [2, 4, 6] {
                assert_eq!(states.points.at(end), Some(expected(end).as_slice()));
            }
            assert_eq!(states.before, Some(expected(7)));
            assert_eq!(states.after, Some(expected(8)));
        }
    }

    /// `hma:1` is degenerate (`half = period / 2 = 0`); like every other MA at period 1
    /// (`sma` / `ema` / `wma` / `vwma` / `alma`), it returns the source rather than the
    /// all-NaN that `wma(close, 0)` used to produce.
    #[test]
    fn hma_period_one_returns_source() {
        assert_eq!(hma(&[1.0, 2.0, 3.0], 1, 0), vec![1.0, 2.0, 3.0]);
    }
}
