//! Moving averages: SMA / EMA / SMMA / WMA / BBI, with the EMA / SMMA state-carry
//! resumes (their steps are [`smoothing`]'s, shared with the cascade and MACD families).

#[cfg(test)]
use super::MaStage;
#[cfg(test)]
use crate::guard::{all_finite, own_sums, state_after, Order, Window};
#[cfg(test)]
pub use crate::raw::smoothing::SmoothingState;
mod wma;

use crate::guard::Slide;
use crate::guard::{RowGuard, Unguarded};
use crate::missing;
use crate::raw::kernels;
use volas_numeric::exact::{Accumulator, Csum};
use volas_numeric::wide::{Wide, WideExpansion};
use volas_numeric::{SpillBudget, SpillExhausted};

mod alma;
mod hma;
#[cfg(test)]
pub use alma::alma;
pub(crate) use alma::alma_with_workspace;
#[cfg(test)]
pub use hma::{hma, hma_pass, hma_state, hma_state_admits, hma_state_len, hma_step};

/// Simple moving average; row 0 is at absolute position `origin` (see
/// [`volas_numeric::exact`]).
pub fn ma(close: &[f64], period: usize, origin: usize) -> Vec<f64> {
    // Move the kernel's owned buffer out (no copy) rather than `to_vec`.
    kernels::sma(close, period, origin)
}

pub(crate) use crate::raw::smoothing::Smoothed;
pub use crate::raw::smoothing::SmoothingCodec;

/// Exponential moving average (TA-Lib: SMA-seeded, `k = 2/(period+1)`).
pub fn ema(close: &[f64], period: usize) -> Vec<f64> {
    ema_pass(close, period, &mut ())
}

/// EMA batch values and the terminal recurrence states from the same pass.
pub fn ema_pass<S: crate::pass::StateSink>(close: &[f64], period: usize, states: &mut S) -> Vec<f64> {
    if !S::CAPTURE {
        return crate::raw::smoothing::ema_values(close, period, states);
    }
    SmoothingCodec::ema(period).pass(close, states)
}

/// Smoothed moving average (Wilder's RMA: SMA-seeded, `alpha = 1/period`).
#[cfg(test)]
pub fn smma(close: &[f64], period: usize) -> Vec<f64> {
    SmoothingCodec::wilder(period).pass(close, &mut ())
}

/// Freeze the final seeded EMA activity for a later Rust continuation.
pub(crate) fn ema_final_state(data: &[f64], period: usize) -> Option<Vec<f64>> {
    capture_smoothing(SmoothingCodec::ema(period), data)
}

fn capture_smoothing(codec: SmoothingCodec, data: &[f64]) -> Option<Vec<f64>> {
    let live = codec.capture(data)?;
    let mut snapshot = Vec::with_capacity(SmoothingCodec::WORDS);
    live.snapshot_into(&mut snapshot);
    Some(snapshot)
}

/// Restore, advance and freeze an EMA at an explicit one-row snapshot boundary.
pub(crate) fn ema_resume_one(data: &[f64], period: usize, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    step_smoothing(SmoothingCodec::ema(period), *data.get(row)?, state, next)
}

fn step_smoothing(codec: SmoothingCodec, price: f64, state: &[f64], next: &mut [f64]) -> Option<f64> {
    let mut live = codec.restore(state)?;
    let value = codec.step(&mut live, price);
    live.write_snapshot(next).then_some(value)
}

pub fn ema_state_admits(state: &[f64]) -> bool {
    SmoothingCodec::ema(1).restore(state).is_some()
}

/// Weighted moving average — linearly increasing weights `1..=period`, the newest
/// bar weighted heaviest (TA-Lib WMA). O(n) via a running sum + running weighted
/// sum, both exact ([`Csum`], re-summed whenever one could not hold its sum; the
/// weighted terms exact products — [`wma_slide`]), so a window's average is its own
/// however long the slide — which is also why it does not depend on `_origin`, the
/// frame's position every kernel takes. Lookback `period-1`.
#[cfg(test)]
pub fn wma(data: &[f64], period: usize, _origin: usize) -> Vec<f64> {
    wma_pass(data, period, _origin, &mut ())
}

/// WMA batch pass with terminal-state publication.
pub fn wma_pass<S: crate::pass::StateSink>(data: &[f64], period: usize, _origin: usize, states: &mut S) -> Vec<f64> {
    let n = data.len();
    if period == 0 { return states.output(n, f64::NAN).unwrap_or_default(); }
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
        return states.output(n, f64::NAN).unwrap_or_default();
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
        return states.output(n, f64::NAN).unwrap_or_default();
    }
    let (values, finite) = wma_with::<Unguarded, S>(&data[start..], period, states, start, n, None)
        .expect("unrestricted WMA pass");
    let values = if finite {
        values
    } else {
        wma_nonfinite(data, period, states, start)
    };
    if values.is_empty() {
        return Vec::new();
    }
    if start == 0 { values } else {
        let Some(mut out) = states.with_resident(values.capacity() as u128 * 8, |states| states.output(n, f64::NAN)) else {
            return Vec::new();
        };
        out[start..].copy_from_slice(&values);
        out
    }
}

#[cold]
#[inline(never)]
fn wma_nonfinite<S: crate::pass::StateSink>(data: &[f64], period: usize, states: &mut S, start: usize) -> Vec<f64> {
    states.restart();
    wma_publish_prefix(states, start, data.len());
    let data_tail = &data[start..];
    if !data_tail.iter().any(|value| value.is_infinite()) {
        return wma::wma_careful(data_tail, period, states, start, data.len());
    }
    // The finite accumulator excludes infinities. Preserve their IEEE results
    // and the exact same cache words as single-row continuation.
    let Some(mut out) = states.reserve_output(data_tail.len()) else {
        return Vec::new();
    };
    let mut prev = WMA_INITIAL;
    let mut next = WMA_INITIAL;
    for i in 0..data_tail.len() {
        let row = start + i;
        let value = wma_row(period, row, &|j| data[j], &prev, &mut next)
            .expect("WMA state from the preceding row");
        states.record(row, data.len(), |out| out.extend_from_slice(&next));
        std::mem::swap(&mut prev, &mut next);
        out.push(value);
    }
    out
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

/// Dense finite WMA within the caller's already-admitted output and spill headroom.
pub(crate) fn wma_finite_in(data: &[f64], period: usize, budget: &SpillBudget) -> Result<Vec<f64>, SpillExhausted> {
    let (mut values, finite) = wma_with::<Unguarded, ()>(data, period, &mut (), 0, data.len(), Some(budget))?;
    if finite { return Ok(values); }
    values.clear();
    Ok(wma::wma_finite_wide(data, period, values))
}

volas_numeric::fma_dispatch! {
/// The sliding WMA under a row guard (`period <= data.len()`); also returns whether
/// the running sums stayed finite. A window holding a non-finite row is weighted
/// directly on its own rows.
fn wma_with[G: RowGuard, S: crate::pass::StateSink]::[G, S](data: &[f64], period: usize, states: &mut S, start: usize, len: usize, budget: Option<&SpillBudget>) -> Result<(Vec<f64>, bool), SpillExhausted> {
    let n = data.len();
    let Some(mut out) = states.output(n, f64::NAN) else { return Ok((Vec::new(), true)); };
    let denom = wma_weight_sum(period);
    let pf = period as f64;
    let mut guard = G::default();
    let mut finite = true;
    // Re-sum at an anchor or when a sum went inexact. The fast pass stops once a
    // non-finite row has poisoned it (the careful pass recomputes every row); the
    // careful pass, whose sums hold finite rows only, always re-sums.
    let mut reanchor = |guard: &G, sum: &mut Csum, wsum: &mut Csum, end: usize| -> Result<bool, SpillExhausted> {
        finite &= sum.value().is_finite() && wsum.value().is_finite();
        if budget.is_some() || finite || !guard.counts(false) {
            (*sum, *wsum) = wma_sums_in_budget(data[end + 1 - period..=end].iter().copied(),
                |x| guard.counts(!crate::missing::is_nan(x)), budget)?;
            finite &= sum.is_exact() && wsum.is_exact();
        }
        Ok(budget.is_some() && !finite)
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
                if guard.enter(!crate::missing::is_nan(price)) {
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
        if guard.enter(!crate::missing::is_nan(data[j])) {
            wma_seed(&mut sum, &mut wsum, j, data[j]);
        }
        if !exact(&sum, &wsum) && j + 1 == period && reanchor(&guard, &mut sum, &mut wsum, j)? {
            return Ok((out, false));
        }
    }
    states.record(start + period - 1, len, |out| Slide::append_components(out, [sum, wsum], guard.bad(), period));
    // SAFETY: both callers admit `1 <= period <= n`, so row `period - 1` is inside the buffer.
    out[period - 1] = if guard.clean() { wma_mean(&wsum, denom, guard.counts(false), data[..period].iter().copied()) } else { f64::NAN };
    // Slide: dropping the oldest (weight 1) raises every retained weight by one.
    for i in period..n {
        let entering = data[i];
        let leaving = data[i - period];
        let came_in = guard.enter(!crate::missing::is_nan(entering));
        let went_out = guard.leave(!crate::missing::is_nan(leaving));
        wma_slide(&mut sum, &mut wsum, pf, came_in.then_some(entering), went_out.then_some(leaving));
        if !exact(&sum, &wsum) && reanchor(&guard, &mut sum, &mut wsum, i)? {
            return Ok((out, false));
        }
        // SAFETY: `i < n`, the buffer's length.
        out[i] = if guard.clean() { wma_mean(&wsum, denom, guard.counts(false), data[i + 1 - period..=i].iter().copied()) } else { f64::NAN };
        states.record(start + i, len, |out| Slide::append_components(out, [sum, wsum], guard.bad(), period));
    }
    let unguarded = guard.counts(false);
    if unguarded && !(finite && sum.value().is_finite()) {
        // An input NaN may carry the debug buffer's unwritten-slot marker.
        return Ok((out, false));
    }
    let finite = !unguarded || crate::guard::finite_means(&out, period - 1);
    Ok((out, finite))
}
}

/// The weighted mean `Σw·x / denom` of a clean window from its exact weighted sum — or,
/// where finite rows carried that sum past the `f64` range, from the window's own `rows`
/// (oldest first, weight `1..`) scaled into it ([`volas_numeric::algebra::mean`]). The `fast` pass
/// reads its sum as it is: a poisoned one is left to the careful pass.
#[inline(always)]
fn wma_mean(wsum: &Csum, denom: f64, fast: bool, rows: impl Iterator<Item = f64>) -> f64 {
    wma_mean_in(wsum, denom, fast, rows, None).expect("unrestricted WMA recovery")
}

#[inline(always)]
fn wma_mean_in(
    wsum: &Csum, denom: f64, fast: bool, rows: impl Iterator<Item = f64>,
    budget: Option<&SpillBudget>,
) -> Result<f64, SpillExhausted> {
    let mean = wsum.mean(denom);
    if fast || mean.is_finite() { return Ok(mean); }
    wma_wide_mean(denom, rows, budget)
}

#[cold]
#[inline(never)]
fn wma_wide_mean(
    denom: f64, rows: impl Iterator<Item = f64>, budget: Option<&SpillBudget>,
) -> Result<f64, SpillExhausted> {
    let mut weighted = WideExpansion::with_budget(budget);
    let mut ieee = 0.0;
    for (j, value) in rows.enumerate() {
        if value.is_finite() {
            weighted.try_add_float_product(Wide::of(value), Wide::of((j + 1) as f64))?;
        } else {
            ieee += value;
        }
    }
    if ieee != 0.0 { Ok(ieee) } else { weighted.try_divided_by(Wide::of(denom)) }
}

/// The WMA sums `(Σx, Σw·x)` of one window, oldest first (weight `1..`).
#[cold]
#[inline(never)]
fn wma_sums(rows: impl Iterator<Item = f64> + Clone, admit: impl Fn(f64) -> bool) -> (Csum, Csum) {
    wma_sums_in_budget(rows, admit, None).expect("unrestricted WMA re-anchor")
}

#[cold]
fn wma_sums_in_budget(
    rows: impl Iterator<Item = f64> + Clone, admit: impl Fn(f64) -> bool,
    budget: Option<&SpillBudget>,
) -> Result<(Csum, Csum), SpillExhausted> {
    let [mut sum, mut weighted] = wma_sums_in::<Csum>(rows.clone(), &admit);
    if sum.is_exact() && weighted.is_exact() { return Ok((sum, weighted)); }
    let mut exact = WideExpansion::with_budget(budget);
    let mut weighted_exact = WideExpansion::with_budget(budget);
    let mut ieee = 0.0;
    for (j, value) in rows.enumerate().filter(|(_, value)| admit(*value)) {
        if value.is_finite() {
            if !sum.is_exact() { exact.try_add_f64(value)?; }
            if !weighted.is_exact() {
                weighted_exact.try_add_float_product(Wide::of(value), Wide::of((j + 1) as f64))?;
            }
        } else {
            ieee += value;
        }
    }
    let project = |sum: &mut Csum, expansion: WideExpansion<'_>| -> Result<(), SpillExhausted> {
        if !sum.is_exact() {
            let (hi, lo, exact) = if ieee != 0.0 { (ieee, 0.0, false) } else { expansion.try_csum_words()? };
            *sum = Csum::from_parts(hi, lo, exact);
        }
        Ok(())
    };
    project(&mut sum, exact)?;
    project(&mut weighted, weighted_exact)?;
    Ok((sum, weighted))
}

volas_numeric::fma_dispatch! {
/// [`wma_sums`] over an [`Accumulator`].
fn wma_sums_in[A: Accumulator]::[A](rows: impl Iterator<Item = f64>, admit: &impl Fn(f64) -> bool) -> [A; 2] {
    let (mut sum, mut wsum) = (A::default(), A::default());
    #[cfg(all(test, volas_test_work))]
    let mut visited = 0usize;
    for (j, x) in rows.enumerate() {
        #[cfg(all(test, volas_test_work))]
        {
            visited += 1;
        }
        if admit(x) {
            wma_seed(&mut sum, &mut wsum, j, x);
        }
    }
    #[cfg(all(test, volas_test_work))]
    volas_numeric::exact::work::count_work(visited);
    [sum, wsum]
}
}

/// The sum of the WMA weights `1..=period`, `period·(period+1)/2`, formed in `u128` —
/// exact for every `period` — and rounded to `f64` once.
pub(super) fn wma_weight_sum(period: usize) -> f64 {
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
#[cfg(test)]
pub fn vwma(close: &[f64], volume: &[f64], period: usize, origin: usize) -> Vec<f64> {
    vwma_pass(close, volume, period, origin, &mut ())
}

/// VWMA batch pass with terminal-state publication.
#[cfg(test)]
pub fn vwma_pass(close: &[f64], volume: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    vwma_pass_with(close, volume, period, origin, false, states)
}

/// Batch VWMA with an optional proof that each input is inside the magnitude band.
#[cfg(test)]
pub fn vwma_pass_with(close: &[f64], volume: &[f64], period: usize, origin: usize, within_band: bool, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    if close.len() != volume.len() { return Vec::new(); }
    if within_band { vwma_rows::<true>(close, volume, period, origin, states) }
    else { vwma_rows::<false>(close, volume, period, origin, states) }
}

#[cfg(test)]
fn vwma_rows<const BANDED: bool>(close: &[f64], volume: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    let n = close.len();
    if period == 0 || period > n || origin.checked_add(n).is_none() {
        return vec![f64::NAN; n];
    }
    let mut out = crate::buf::OutBuf::warmup(n, period - 1);
    let mut pv = Csum::default(); // Σ close·volume
    let mut vv = Csum::default(); // Σ volume
    let volume = &volume[..n];
    let reanchor = |i| Csum::of_rows((i + 1 - period..=i).map(|j| [close[j] * volume[j], volume[j]]));
    for (i, (&c, &v)) in close[..period].iter().zip(&volume[..period]).enumerate() {
        let entering = c * v;
        if !BANDED && volas_numeric::algebra::product_needs_recovery(entering, c, v) {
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
        states.record(i, n, |out| {
            Slide::append_components(out, [pv, vv], 0, origin + i + 1)
        });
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
            if !BANDED && volas_numeric::algebra::product_needs_recovery(entering, c, v) {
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
        states.record(end - 1, n, |out| {
            Slide::append_components(out, [pv, vv], 0, origin + end)
        });
        start = end;
    }
    out.finish()
}

#[inline(always)]
#[cfg(test)]
fn vwma_terms(close: f64, volume: f64) -> [f64; 2] {
    [volas_numeric::algebra::checked_product(close, volume), volume]
}

// Keep admission and window-local IEEE recovery out of the numerical loop's body.
#[cold]
#[inline(never)]
#[cfg(test)]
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
#[cfg(test)]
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
#[cfg(test)]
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
#[cfg(test)]
fn vwma_wide(close: &[f64], volume: &[f64], period: usize, i: usize) -> f64 {
    vwma_recover_window((i + 1 - period..=i).map(|j| (close[j], volume[j])))
}

pub(crate) fn vwma_recover_window(rows: impl Iterator<Item = (f64, f64)> + Clone) -> f64 {
    use volas_numeric::wide::{wide_mean, Wide};

    if rows.clone().any(|(price, volume)| crate::missing::any_of(&[price, volume])) {
        return f64::NAN;
    }
    let pv = wide_mean(rows.clone().map(|(price, volume)| Wide::of(price) * Wide::of(volume)), 1);
    let vv = wide_mean(rows.map(|(_, volume)| Wide::of(volume)), 1);
    if vv.is_zero() { f64::NAN } else { (pv / vv).value() }
}

/// Symmetrically-Weighted Moving Average (TradingView `ta.swma`): fixed 4-bar
/// window, weights `[1/6, 2/6, 2/6, 1/6]` (oldest→newest). Lookback 3.
#[cfg(test)]
pub fn swma(close: &[f64]) -> Vec<f64> {
    swma_with(close, false)
}

/// SWMA with prices known finite and within the input magnitude limit.
#[cfg(test)]
pub fn swma_with(close: &[f64], bounded: bool) -> Vec<f64> {
    swma_with_workspace(close, bounded, None).expect("swma allocation")
}

/// Fallible workspace-admitted version of [`swma_with`].
pub(crate) fn swma_with_workspace(
    close: &[f64], bounded: bool,
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    if close.iter().any(|x| x.abs() < 6.0 * f64::MIN_POSITIVE && *x != 0.0) {
        swma_series::<true>(close, bounded, workspace)
    } else {
        swma_series::<false>(close, bounded, workspace)
    }
}

fn swma_series<const SMALL: bool>(
    close: &[f64], bounded: bool,
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    let n = close.len();
    let start = 3.min(n);
    let mut out = match workspace {
        Some(workspace) => workspace.alloc_vec(n, 0)?,
        None => volas_core::reserve_rows(n, "swma output")?,
    };
    out.resize(start, f64::NAN);
    let rows = |i: usize| [close[i - 3], close[i - 2], close[i - 1], close[i]];
    let mut recover = false;
    for i in start..n {
        let value = swma_mean::<SMALL>(rows(i));
        recover |= !bounded && !value.is_finite();
        out.push(value);
    }
    if recover {
        for (offset, slot) in out[start..].iter_mut().enumerate() {
            if !slot.is_finite() {
                let window = rows(start + offset);
                *slot = if window.iter().all(|x| x.is_finite()) {
                    symmetric_four_mean_wide(window, swma_mean::<false>)
                } else {
                    f64::NAN
                };
            }
        }
    }
    Ok(out)
}

#[inline(always)]
fn swma_mean<const SMALL: bool>(rows: [f64; 4]) -> f64 {
    symmetric_four_mean(rows, |[a, b, c, d]| {
        let value = a / 6.0 + b * 2.0 / 6.0 + c * 2.0 / 6.0 + d / 6.0;
        if SMALL && value.abs() < volas_numeric::algebra::WEIGHTED_FLOOR && rows.iter().any(|x| x.abs() < 6.0 * f64::MIN_POSITIVE && *x != 0.0) {
            swma_small(rows)
        } else { value }
    }, f64::is_finite)
}

#[inline(always)]
pub(crate) fn symmetric_four_mean(
    rows: [f64; 4],
    plain: impl Fn([f64; 4]) -> f64,
    can_cancel: impl Fn(f64) -> bool,
) -> f64 {
    let [a, b, c, d] = rows;
    let value = plain(rows);
    let sign = (-0.0f64).to_bits();
    if ((a.to_bits() ^ d.to_bits()) == sign) & ((b.to_bits() ^ c.to_bits()) == sign) & can_cancel(value) {
        0.0
    } else {
        value
    }
}

#[cold]
#[inline(never)]
pub(crate) fn symmetric_four_mean_wide(rows: [f64; 4], plain: impl Fn([f64; 4]) -> f64) -> f64 {
    if rows.iter().all(|x| x.is_finite()) && rows.iter().any(|&x| x > 0.0) && rows.iter().any(|&x| x < 0.0) {
        let terms = [1.0, 2.0, 2.0, 1.0].into_iter().zip(rows)
            .map(|(w, x)| volas_numeric::wide::Wide::of(w) * volas_numeric::wide::Wide::of(x));
        volas_numeric::wide::wide_mean(terms, 6).value()
    } else {
        volas_numeric::algebra::fitted_value::<6, 4>(rows, plain)
    }
}

#[cold]
#[inline(never)]
fn swma_small(rows: [f64; 4]) -> f64 {
    use volas_numeric::wide::Wide;
    rows.into_iter().zip([1.0, 2.0, 2.0, 1.0]).fold(Wide::of(0.0), |sum, (price, weight)| {
        sum + (Wide::of(price) * Wide::of(weight)) / Wide::of(6.0)
    }).value()
}

#[cfg(test)]
#[allow(dead_code)]
pub const BBI_STATE_WORDS: usize = super::finite_linear::BBI_WORDS;

/// Bull and Bear Index (`mean of ma:a, ma:b, ma:c, ma:d`); row 0 at absolute position
/// `origin`.
#[cfg(test)]
pub fn bbi(close: &[f64], a: usize, b: usize, c: usize, d: usize, origin: usize) -> Vec<f64> {
    bbi_pass(close, a, b, c, d, origin, &mut ())
}

/// Batch computation with terminal-state publication.
#[cfg(test)]
pub fn bbi_pass<S: crate::pass::StateSink>(close: &[f64], a: usize, b: usize, c: usize, d: usize, origin: usize, states: &mut S) -> Vec<f64> {
    let rows = close.len();
    let periods = [a, b, c, d];
    if periods.into_iter().any(|p| p == 0 || p > rows)
        || (S::CAPTURE && !crate::guard::origin_in_range(origin, rows))
    {
        return states.output(rows, f64::NAN).unwrap_or_default();
    }
    let Some(composition) = super::FiniteComposition::bbi(periods) else {
        return states.output(rows, f64::NAN).unwrap_or_default();
    };
    composition.series(rows, |_, j| close.get(j).copied(), states)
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

pub(crate) fn read_wma_state(period: usize, state: &[f64]) -> Option<(Csum, Csum, usize, usize)> {
    if period == 0 { return None; }
    let [sum, sum_error, weighted, weighted_error, bad, seen] = *<&[f64; WMA_STATE]>::try_from(state).ok()?;
    let bad = crate::guard::decode_state_count(bad)?;
    let seen = crate::guard::decode_state_count(seen)?;
    if seen > period || bad > seen { return None; }
    Some((
        Csum::from_state(&[sum, sum_error])?,
        Csum::from_state(&[weighted, weighted_error])?,
        bad,
        seen,
    ))
}

pub(crate) fn wma_row(period: usize, row: usize, term: &impl Fn(usize) -> f64, state: &[f64], next: &mut [f64]) -> Option<f64> {
    wma_row_in(period, row, term, state, next, None).expect("unrestricted WMA row recovery")
}

volas_numeric::fma_dispatch! {
/// One row of [`wma`] over the series `term` (the careful [`wma_with`] loop, its
/// leading-NaN skip included), from `state` into `next`.
pub(crate) fn wma_row_in(
    period: usize, row: usize, term: &impl Fn(usize) -> f64, state: &[f64], next: &mut [f64],
    budget: Option<&SpillBudget>,
) -> Result<Option<f64>, SpillExhausted> {
    // Every caller (`MaStage::step`, the HMA / DKX / Coppock steps) checks both lengths.
    debug_assert!(state.len() == WMA_STATE && next.len() == WMA_STATE);
    let Some((mut sum, mut wsum, mut bad, seen)) = read_wma_state(period, state) else { return Ok(None); };
    if !crate::guard::holds_window(row, seen, period) {
        return Ok(None);
    }
    let x = term(row);
    if seen == 0 && x.is_nan() {
        // the leading-NaN warm-up: skipped (not a row of the average yet)
        next.copy_from_slice(state);
        return Ok(Some(f64::NAN));
    }
    let denom = wma_weight_sum(period);
    let pf = period as f64;
    let value = if seen < period {
        // seed the first full window directly
        if !crate::missing::is_nan(x) {
            wma_seed(&mut sum, &mut wsum, seen, x);
        } else {
            bad += 1;
        }
        if seen + 1 == period {
            if !(sum.is_exact() && wsum.is_exact()) {
                (sum, wsum) = wma_sums_in_budget((row + 1 - period..=row).map(term), |v| !crate::missing::is_nan(v), budget)?;
            }
            if bad == 0 { wma_mean_in(&wsum, denom, false, (row + 1 - period..=row).map(term), budget)? } else { f64::NAN }
        } else {
            f64::NAN
        }
    } else {
        let leaving = term(row - period);
        let came_in = !crate::missing::is_nan(x);
        let went_out = !crate::missing::is_nan(leaving);
        if !went_out {
            // a state counting no non-finite row against one leaving is not this window's
            let Some(remaining) = bad.checked_sub(1) else { return Ok(None); };
            bad = remaining;
        }
        if !came_in {
            bad += 1;
        }
        wma_slide(&mut sum, &mut wsum, pf, came_in.then_some(x), went_out.then_some(leaving));
        if !(sum.is_exact() && wsum.is_exact()) {
            (sum, wsum) = wma_sums_in_budget((row + 1 - period..=row).map(term), |v| !crate::missing::is_nan(v), budget)?;
        }
        if bad == 0 { wma_mean_in(&wsum, denom, false, (row + 1 - period..=row).map(term), budget)? } else { f64::NAN }
    };
    next[..2].copy_from_slice(&sum.state());
    next[2..4].copy_from_slice(&wsum.state());
    next[4] = bad as f64;
    next[5] = (seen + 1).min(period) as f64;
    Ok(Some(value))
}
}

/// The period `mavp` (TA-Lib MAVP) averages a row over: the row's `periods` value
/// truncated toward zero and clamped to `[min_period, max_period]`. `None` when that value
/// is missing — the row reads no average and is missing (the per-row term rule, see
/// [`crate::missing`]); a cast would read it as `0` and clamp it to `min_period`.
#[inline]
pub fn mavp_period(value: f64, min_period: usize, max_period: usize) -> Option<usize> {
    if missing::is_nan(value) || min_period > max_period {
        return None; // limits out of order hold no period
    }
    Some((value as usize).clamp(min_period, max_period))
}

/// [`ma`]'s state after the rows of `close` (row 0 at absolute position `origin`) —
/// see [`MaStage`].
#[cfg(test)]
pub fn ma_state(close: &[f64], period: usize, matype: usize, origin: usize) -> Option<Vec<f64>> {
    MaStage::new(period, matype)?.state(close.len(), origin, |j| close[j])
}

/// One row of [`ma`] (of `matype`) at `row`, from `state` into `next`.
#[cfg(test)]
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
#[cfg(test)]
pub fn vwma_state(close: &[f64], volume: &[f64], period: usize, origin: usize) -> Option<Vec<f64>> {
    if period == 0 { return None; }
    if close.len() != volume.len() { return None; }
    state_after(Slide::<2>::initial(origin), close.len(), |row, prev, next| vwma_step(close, volume, period, row, prev, next),
    )
}

/// One row of [`vwma`] at `row`, from `state` into `next`.
#[cfg(test)]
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

/// One row of [`bbi`] at `row`, from `state` into `next`.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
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
    super::FiniteComposition::bbi([a, b, c, d])?.slice_step(row, |_, j| close.get(j).copied(), state, next)
}

#[cfg(test)]
pub fn ma_state_admits(period: usize, matype: usize, state: &[f64]) -> bool {
    super::MaStage::new(period, matype).is_some_and(|stage| stage.admits_state(state))
}
#[cfg(test)]
#[allow(dead_code)]
pub fn vwma_state_admits(period: usize, state: &[f64]) -> bool {
    Slide::<2>::from_state_for(Order::AddDrop, period, state).is_some()
}
#[cfg(test)]
#[allow(dead_code)]
pub fn bbi_state_admits(periods: [usize; 4], state: &[f64]) -> bool {
    super::FiniteComposition::bbi(periods).is_some_and(|composition| composition.admits(state))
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
    fn wma_finite_reanchor_and_mean_use_the_same_spill_budget() {
        let data: Vec<_> = (-1000..=1000).step_by(71).map(|exp| 2.0_f64.powi(exp))
            .chain([f64::MAX, f64::MAX]).collect();
        let period = data.len();
        let row = period - 1;
        let at = |index| data[index];
        let mut previous = WMA_INITIAL;
        let mut next = WMA_INITIAL;
        for i in 0..row {
            wma_row(period, i, &at, &previous, &mut next).unwrap();
            std::mem::swap(&mut previous, &mut next);
        }
        let expected = wma_row(period, row, &at, &previous, &mut next).unwrap();
        assert!(expected.is_finite());
        let mut candidate = [17.0; WMA_STATE];
        let zero = SpillBudget::new(0);
        assert_eq!(wma_row_in(period, row, &at, &previous, &mut candidate, Some(&zero)), Err(SpillExhausted));
        assert_eq!(candidate, [17.0; WMA_STATE]);
        let admitted = SpillBudget::new(32 * 1024);
        let actual = wma_row_in(period, row, &at, &previous, &mut candidate, Some(&admitted)).unwrap().unwrap();
        assert_eq!(actual.to_bits(), expected.to_bits());
        assert_eq!(candidate.map(f64::to_bits), next.map(f64::to_bits));
        let mut input = data.clone();
        input.extend([-f64::MAX, -f64::MAX, 0.0, 1.0]);
        assert_eq!(wma_finite_in(&input, period, &zero), Err(SpillExhausted));
        let bounded = wma_finite_in(&input, period, &admitted).unwrap();
        let batch = wma(&input, period, 0);
        assert_eq!(bounded.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            batch.iter().map(|x| x.to_bits()).collect::<Vec<_>>());

        use volas_core::{Column, MemoryBudget, VolasError};
        let ordinary = Column::f64(vec![1.0; input.len()]);
        let spanning = Column::f64(input);
        let run = |column: &Column, budget: &mut MemoryBudget| {
            crate::indicators::wma(column, period, 0, Default::default(), budget)
        };
        let (mut low, mut high) = (0, 32 * 1024);
        while high - low > 1 {
            let cap = (low + high) / 2;
            if run(&ordinary, &mut MemoryBudget::with_cap(Some(cap))).is_ok() { high = cap; }
            else { low = cap; }
        }
        let mut budget = MemoryBudget::with_cap(Some(high));
        assert!(matches!(run(&spanning, &mut budget), Err(VolasError::Memory(message)) if message.contains("weighted moving average recovery")));
        assert_eq!(budget.committed(), 0);
        let output = run(&spanning, &mut MemoryBudget::with_cap(Some(32 * 1024))).unwrap();
        assert_eq!(output.null_count(), period - 1);
        assert!(batch[period - 1..].iter().enumerate().all(|(i, &want)| {
            output.get_f64(i + period - 1).to_bits() == want.to_bits()
        }));
    }

    #[test]
    fn wma_prefix_anchors_and_fallback_states_match_the_row_owner() {
        for data in [vec![f64::NAN; 8], vec![f64::NAN, f64::NAN, f64::NAN, f64::NAN, 2.0, 3.0, f64::INFINITY, 4.0]] {
            let mut states = crate::pass::States::with_marks(vec![2, 4, 6]);
            wma_pass(&data, 2, 0, &mut states);
            let expected = |end| {
                state_after(wma_initial(), end, |row, prev, next| {
                wma_row(2, row, &|j| data[j], prev, next)
            }).unwrap()
            };
            for end in [2, 4, 6] {
                assert_eq!(states.points.at(end), Some(expected(end).as_slice()));
            }
            for (state, end) in [(states.before, 7), (states.after, 8)] {
                let state = state.unwrap();
                assert_eq!(state.len(), WMA_STATE);
                assert_eq!(state.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                    expected(end).iter().map(|value| value.to_bits()).collect::<Vec<_>>());
            }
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
