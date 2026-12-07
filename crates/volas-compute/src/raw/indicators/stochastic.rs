//! Stochastic oscillator batch fast paths.

use volas_numeric::exact::StreamMean;
use volas_core::materialization::AdmittedWorkspace;
use crate::missing;
use crate::pass::KernelCaptureLayout;
use crate::raw::indicators::MaStage;
use crate::raw::kernels::{self, canonical_zero};

/// TA-Lib stochastic raw %K: `100·(close − LL) / (HH − LL)` over `period` (HH/LL the
/// highest high / lowest low). A flat range yields 0, but — unlike [`rsv`] — the
/// warm-up is NaN, so the smoothing MAs in `stoch`/`stochf` begin at the right row.
/// Lookback `period-1`.
pub fn stoch_fastk(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    stoch_fastk_with(high, low, close, period, false)
}

/// Raw stochastic %K with the caller's guarantee of bounded prices.
pub fn stoch_fastk_with(high: &[f64], low: &[f64], close: &[f64], period: usize, bounded: bool) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return Vec::new(); }
    if bounded { stoch_fastk_rows::<true, true>(high, low, close, period) }
    else { stoch_fastk_rows::<false, false>(high, low, close, period) }
}

fn stoch_fastk_rows<const BOUNDED: bool, const COMPLETE: bool>(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    // The TA-Lib-style tracker wins on short and medium default stochastic windows
    // by avoiding van-Herk scratch buffers. On long arrays the O(n) van-Herk path has
    // better streaming behavior, so keep this as a fixed-cost fast path only.
    if close.len() <= 4096 && period > 0 && period <= 16 && period <= close.len() {
        if let Some(out) = stoch_fastk_small_window::<BOUNDED, COMPLETE>(high, low, close, period) {
            return out;
        }
    }
    // One fused pass for max(high) and min(low) instead of two separate van Herk sweeps
    // (NaN while a window holds a missing high / low).
    let (mut hh, ll) = kernels::rolling_max_min(high, low, period);
    for ((hi, lo), &value) in hh.iter_mut().zip(ll).zip(close) {
        *hi = fastk_value::<BOUNDED>(value, *hi, lo);
    }
    hh
}

/// Raw %K from a close and its window's extremes `hh` / `ll`: [`fastk`], missing when any
/// of the three is (the per-row term rule, [`missing::term`]): a flat range would
/// otherwise read no close at all.
#[inline(always)]
fn fastk_value<const BOUNDED: bool>(close: f64, hh: f64, ll: f64) -> f64 {
    missing::term(&[close, hh, ll], fastk::<BOUNDED>(close, hh, ll))
}

/// The raw %K formula `(close − ll) / ((hh − ll) / 100)` (TA-Lib's order), `0` for a flat
/// range — the one owner of it for every stochastic path. The extremes' zeros are made `+0` first
/// ([`canonical_zero`]), so a path that kept the other signed zero gives the same bits.
#[inline(always)]
fn fastk<const BOUNDED: bool>(close: f64, hh: f64, ll: f64) -> f64 {
    let (hh, ll) = (canonical_zero(hh), canonical_zero(ll));
    let read = |delta, width| {
        // `ta_STOCHF.c`'s order: the range in percent points first, then the quotient.
        let diff: f64 = width / 100.0;
        if diff.abs() < f64::MIN_POSITIVE { fastk_small_width(delta, width) } else { delta / diff }
    };
    let (delta, width) = (close - ll, hh - ll);
    if BOUNDED { read(delta, width) }
    else { volas_numeric::algebra::read_span([close, hh, ll], delta, width, read) }
}

#[cold]
fn fastk_small_width(delta: f64, width: f64) -> f64 {
    if width == 0.0 { 0.0 } else { volas_numeric::algebra::ratio_product(delta, width, 100.0) }
}

fn stoch_fastk_small_window<const BOUNDED: bool, const COMPLETE: bool>(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    period: usize,
) -> Option<Vec<f64>> {
    let n = close.len();
    if high.len() != n || low.len() != n || period == 0 || period > n {
        return None;
    }
    let lookback = period - 1;
    let mut out = crate::buf::OutBuf::warmup(n, lookback);

    let high_ptr = high.as_ptr();
    let low_ptr = low.as_ptr();
    let close_ptr = close.as_ptr();
    let mut today = lookback;
    let mut trailing = 0usize;
    let mut highest_idx = usize::MAX;
    let mut lowest_idx = usize::MAX;
    let mut highest = 0.0;
    let mut lowest = 0.0;

    while today < n {
        // For the NaN-free OHLC hot path this mirrors TA-Lib's small-window tracker:
        // keep current extrema and rescan only when they fall out of the window.
        // If any input contains NaN, decline to the generic rolling kernel so the
        // existing NaN semantics stay centralized there.
        let low_today = unsafe { *low_ptr.add(today) };
        if !COMPLETE && missing::is_missing(low_today) {
            return None;
        }
        if lowest_idx == usize::MAX || lowest_idx < trailing {
            lowest_idx = trailing;
            lowest = unsafe { *low_ptr.add(trailing) };
            if !COMPLETE && missing::is_missing(lowest) {
                return None;
            }
            let mut idx = trailing + 1;
            while idx <= today {
                let value = unsafe { *low_ptr.add(idx) };
                if !COMPLETE && missing::is_missing(value) {
                    return None;
                }
                if value < lowest {
                    lowest_idx = idx;
                    lowest = value;
                }
                idx += 1;
            }
        } else if low_today <= lowest {
            lowest_idx = today;
            lowest = low_today;
        }

        let high_today = unsafe { *high_ptr.add(today) };
        if !COMPLETE && missing::is_missing(high_today) {
            return None;
        }
        if highest_idx == usize::MAX || highest_idx < trailing {
            highest_idx = trailing;
            highest = unsafe { *high_ptr.add(trailing) };
            if !COMPLETE && missing::is_missing(highest) {
                return None;
            }
            let mut idx = trailing + 1;
            while idx <= today {
                let value = unsafe { *high_ptr.add(idx) };
                if !COMPLETE && missing::is_missing(value) {
                    return None;
                }
                if value > highest {
                    highest_idx = idx;
                    highest = value;
                }
                idx += 1;
            }
        } else if high_today >= highest {
            highest_idx = today;
            highest = high_today;
        }

        let c = unsafe { *close_ptr.add(today) };
        if !COMPLETE && missing::is_missing(c) {
            return None;
        }
        // SAFETY: `today < n`, the buffer's length.
        unsafe { out.set(today, fastk::<BOUNDED>(c, highest, lowest)) };
        trailing += 1;
        today += 1;
    }
    Some(out.finish())
}

/// Default STOCHF `.d` (`fastk=5, fastd=3, SMA`) in one pass. This keeps the
/// TA-Lib-style 5-bar extremum tracker and maintains the 3-bar D sum as raw `%K`
/// values are produced, avoiding the full `fastk` buffer plus a second SMA pass.
/// Returns `None` on NaN or shape mismatch. Use `bounded` only with a known upper
/// magnitude bound on all three input columns.
pub fn stochf_d_default_sma(high: &[f64], low: &[f64], close: &[f64], bounded: bool) -> Option<Vec<f64>> {
    stoch_d_sma::<1>(high, low, close, bounded)
}

/// Default STOCH `.d` (`fastk=5, slowk=3 SMA, slowd=3 SMA`) in one pass. The raw
/// `%K`, slowK sum, and slowD sum advance together; only the requested slowD line is
/// materialized. `bounded` and the `None` result follow [`stochf_d_default_sma`].
pub fn stoch_d_default_sma(high: &[f64], low: &[f64], close: &[f64], bounded: bool) -> Option<Vec<f64>> {
    stoch_d_sma::<2>(high, low, close, bounded)
}

/// Fused default stochastic D, with its output reserved in the directive workspace.
pub fn try_stoch_d_default_sma<const STAGES: usize>(
    high: &[f64], low: &[f64], close: &[f64], bounded: bool,
    workspace: AdmittedWorkspace, live_bytes: u128,
) -> volas_core::Result<Option<Vec<f64>>> {
    stoch_d_sma_in::<STAGES>(high, low, close, bounded, Some(workspace), live_bytes)
}

fn stoch_d_sma<const STAGES: usize>(high: &[f64], low: &[f64], close: &[f64], bounded: bool) -> Option<Vec<f64>> {
    stoch_d_sma_in::<STAGES>(high, low, close, bounded, None, 0).ok().flatten()
}

fn stoch_d_sma_in<const STAGES: usize>(
    high: &[f64], low: &[f64], close: &[f64], bounded: bool,
    workspace: Option<AdmittedWorkspace>, live_bytes: u128,
) -> volas_core::Result<Option<Vec<f64>>> {
    let n = close.len();
    if high.len() != n || low.len() != n || n < 5 {
        return Ok(None);
    }
    let mut out = match &workspace {
        Some(workspace) => workspace.alloc_vec(n, live_bytes)?,
        None => volas_core::reserve_rows(n, "stochastic D values")?,
    };
    out.resize(n, f64::NAN);
    let filled = if bounded {
        stoch_d_sma_fused::<STAGES, true>(high, low, close, &mut out)
    } else {
        stoch_d_sma_fused::<STAGES, false>(high, low, close, &mut out)
    };
    Ok(filled.map(|()| out))
}

volas_numeric::fma_dispatch! {
/// Each 3-bar SMA is the fast path over the line it smooths.
fn stoch_d_sma_fused[const STAGES: usize, const BOUNDED: bool]::[STAGES, BOUNDED](
    high: &[f64],
    low: &[f64],
    close: &[f64],
    out: &mut [f64],
) -> Option<()> {
    let n = out.len();
    let high_ptr = high.as_ptr();
    let low_ptr = low.as_ptr();
    let close_ptr = close.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut today = 4usize;
    let mut trailing = 0usize;
    let mut highest_idx = usize::MAX;
    let mut lowest_idx = usize::MAX;
    let mut highest = 0.0;
    let mut lowest = 0.0;
    // raw %K starts at row 4, slowK (STAGES 2) at row 6
    let mut k_mean = StreamMean::<3>::new();
    let mut d_mean = StreamMean::<3>::new();

    while today < n {
        let low_today = unsafe { *low_ptr.add(today) };
        if missing::is_missing(low_today) {
            return None;
        }
        if lowest_idx == usize::MAX || lowest_idx < trailing {
            lowest_idx = trailing;
            lowest = unsafe { *low_ptr.add(trailing) };
            if missing::is_missing(lowest) {
                return None;
            }
            let mut idx = trailing + 1;
            while idx <= today {
                let value = unsafe { *low_ptr.add(idx) };
                if missing::is_missing(value) {
                    return None;
                }
                if value < lowest {
                    lowest_idx = idx;
                    lowest = value;
                }
                idx += 1;
            }
        } else if low_today <= lowest {
            lowest_idx = today;
            lowest = low_today;
        }

        let high_today = unsafe { *high_ptr.add(today) };
        if missing::is_missing(high_today) {
            return None;
        }
        if highest_idx == usize::MAX || highest_idx < trailing {
            highest_idx = trailing;
            highest = unsafe { *high_ptr.add(trailing) };
            if missing::is_missing(highest) {
                return None;
            }
            let mut idx = trailing + 1;
            while idx <= today {
                let value = unsafe { *high_ptr.add(idx) };
                if missing::is_missing(value) {
                    return None;
                }
                if value > highest {
                    highest_idx = idx;
                    highest = value;
                }
                idx += 1;
            }
        } else if high_today >= highest {
            highest_idx = today;
            highest = high_today;
        }

        let c = unsafe { *close_ptr.add(today) };
        if missing::is_missing(c) {
            return None;
        }
        let fastk = fastk::<BOUNDED>(c, highest, lowest);

        if let Some(slowk) = k_mean.push(fastk) {
            if STAGES == 1 {
                unsafe {
                    *out_ptr.add(today) = slowk;
                }
            } else if let Some(slowd) = d_mean.push(slowk) {
                unsafe {
                    *out_ptr.add(today) = slowd;
                }
            }
        }

        trailing += 1;
        today += 1;
    }
    // The generic path also recovers a subtotal that overflows only on read.
    if !(k_mean.finite() && d_mean.finite() && crate::guard::finite_means(out, 4 + 2 * STAGES)) {
        return None;
    }
    Some(())
}
}

fn stoch_fastk_same_series_small_window(data: &[f64], period: usize, out: &mut [f64]) -> bool {
    let n = data.len();
    let mut today = period - 1;
    let mut trailing = 0usize;
    let mut highest_idx = usize::MAX;
    let mut lowest_idx = usize::MAX;
    let mut highest = 0.0;
    let mut lowest = 0.0;
    while today < n {
        let x = data[today];
        if missing::is_missing(x) {
            return false;
        }
        if lowest_idx == usize::MAX
            || highest_idx == usize::MAX
            || lowest_idx < trailing
            || highest_idx < trailing
        {
            lowest_idx = trailing;
            lowest = data[trailing];
            highest_idx = trailing;
            highest = lowest;
            if missing::is_missing(lowest) {
                return false;
            }
            for (off, &value) in data[(trailing + 1)..=today].iter().enumerate() {
                if missing::is_missing(value) {
                    return false;
                }
                let idx = trailing + 1 + off;
                if value <= lowest {
                    lowest_idx = idx;
                    lowest = value;
                }
                if value >= highest {
                    highest_idx = idx;
                    highest = value;
                }
            }
        } else {
            if x <= lowest {
                lowest_idx = today;
                lowest = x;
            }
            if x >= highest {
                highest_idx = today;
                highest = x;
            }
        }

        out[today] = fastk::<true>(x, highest, lowest);
        trailing += 1;
        today += 1;
    }
    true
}

/// TA-Lib StochRSI raw %K: the stochastic %K of the RSI line — `stoch_fastk` applied
/// to `rsi(close, rsi_period)` over `fastk_period`. Because RSI itself warms up, the
/// %K is masked to NaN until a full `fastk_period` window of finite RSI is available
/// (index `rsi_period + fastk_period - 1`). The `fastd` line is then `ma_typed` of this.
pub fn stochrsi_fastk(close: &[f64], rsi_period: usize, fastk_period: usize) -> Vec<f64> {
    stochrsi_fastk_with(close, rsi_period, fastk_period, false)
}

/// StochRSI's raw K with a recorded bound for the underlying RSI pass.
#[doc(hidden)]
pub fn stochrsi_fastk_with(close: &[f64], rsi_period: usize, fastk_period: usize, bounded: bool) -> Vec<f64> {
    let rsi = super::rsi_pass_with(close, rsi_period, bounded, &mut ());
    stochrsi_from_rsi(&rsi, fastk_period)
}

/// StochRSI's raw K from the already computed RSI line, shared with state capture.
pub fn stochrsi_from_rsi(rsi: &[f64], fastk_period: usize) -> Vec<f64> {
    stochrsi_k(rsi, fastk_period, None, 0).expect("unchecked stochastic storage")
}

/// Compute raw K with buffers redeemed from the directive that owns the RSI line.
pub fn try_stochrsi_from_rsi(rsi: &[f64], fastk_period: usize, workspace: AdmittedWorkspace, live_bytes: u128) -> volas_core::Result<Vec<f64>> {
    stochrsi_k(rsi, fastk_period, Some(workspace), live_bytes)
}

type ExtremaPair = (f64, f64);

fn stochrsi_suffix_rows(rows: usize, period: usize) -> usize {
    if period <= rows { period } else { 0 }
}

/// The RSI pass and rolling scratch are priced separately for deferred K capture.
pub fn stochrsi_capture_layout(rows: usize, period: usize, marks: usize) -> (KernelCaptureLayout, u128) {
    let suffix = (stochrsi_suffix_rows(rows, period) as u128)
        .saturating_mul(size_of::<ExtremaPair>() as u128);
    (super::oscillators::rsi_capture_layout(rows, marks), suffix)
}

fn stochrsi_k(
    rsi: &[f64], period: usize, workspace: Option<AdmittedWorkspace>, live_bytes: u128,
) -> volas_core::Result<Vec<f64>> {
    let n = rsi.len();
    let mut out = match &workspace {
        Some(workspace) => workspace.alloc_vec(n, live_bytes)?,
        None => volas_core::reserve_rows(n, "stochastic RSI values")?,
    };
    if period > 8 {
        out.extend_from_slice(rsi);
        let live = live_bytes.saturating_add(out.capacity() as u128 * size_of::<f64>() as u128);
        stochrsi_k_in_place(&mut out, period, workspace, live)?;
        return Ok(out);
    }
    out.resize(n, f64::NAN);
    let start = rsi.iter().position(|&x| !missing::is_missing(x)).unwrap_or(n);
    let tail = &rsi[start..];
    let suffix_rows = stochrsi_suffix_rows(tail.len(), period);
    if suffix_rows == 0 {
        return Ok(out);
    }
    if period <= 8 && stoch_fastk_same_series_small_window(tail, period, &mut out[start..]) {
        return Ok(out);
    }
    let mut suffix = match workspace {
        Some(workspace) => workspace.alloc_vec::<ExtremaPair>(
            suffix_rows, live_bytes.saturating_add((out.capacity() as u128).saturating_mul(size_of::<f64>() as u128)),
        )?,
        None => volas_core::reserve_rows::<ExtremaPair>(suffix_rows, "stochastic RSI extrema")?,
    };
    suffix.resize(suffix_rows, (f64::NEG_INFINITY, f64::INFINITY));
    let out_tail = &mut out[start..];
    kernels::rolling_extrema(tail, tail, period, &mut suffix, |row, max, min| {
        out_tail[row] = fastk_value::<true>(tail[row], max, min);
    });
    missing::blank_windows(out_tail, tail, period);
    Ok(out)
}

/// Project K into the owned RSI column after the checkpoints have read it.
pub fn stochrsi_k_in_place(
    rsi: &mut [f64], period: usize, workspace: Option<AdmittedWorkspace>, live_bytes: u128,
) -> volas_core::Result<()> {
    let start = rsi.iter().position(|&x| !missing::is_missing(x)).unwrap_or(rsi.len());
    let (warmup, tail) = rsi.split_at_mut(start);
    warmup.fill(f64::NAN);
    if period == 0 || period > tail.len() {
        tail.fill(f64::NAN);
        return Ok(());
    }
    let mut prefix = match workspace {
        Some(workspace) => workspace.alloc_vec::<ExtremaPair>(period, live_bytes)?,
        None => volas_core::reserve_rows::<ExtremaPair>(period, "stochastic RSI extrema")?,
    };
    let identity = (f64::NEG_INFINITY, f64::INFINITY);
    prefix.resize(period, identity);
    let include = |(high, low): ExtremaPair, x| {
        if missing::is_missing(x) || high.is_nan() {
            (f64::NAN, f64::NAN)
        } else {
            (high.max(x), low.min(x))
        }
    };
    // Read each block's prefixes before overwriting it. Going backwards
    // keeps the preceding block intact for the other half of every window.
    for block in (1..tail.len().div_ceil(period)).rev() {
        let (earlier, rest) = tail.split_at_mut(block * period);
        let previous = &earlier[earlier.len() - period..];
        let width = rest.len().min(period);
        let current = &mut rest[..width];
        let mut head = identity;
        for (slot, &x) in prefix.iter_mut().zip(current.iter()) {
            head = include(head, x);
            *slot = head;
        }
        let mut suffix = previous[width..].iter().copied().fold(identity, include);
        for i in (0..width).rev() {
            let (high, low) = prefix[i];
            current[i] = if high.is_nan() || suffix.0.is_nan() {
                f64::NAN
            } else {
                fastk::<true>(current[i], high.max(suffix.0), low.min(suffix.1))
            };
            suffix = include(suffix, previous[i]);
        }
    }
    let (high, low) = tail[..period].iter().copied().fold(identity, include);
    tail[period - 1] = fastk_value::<true>(tail[period - 1], high, low);
    tail[..period - 1].fill(f64::NAN);
    Ok(())
}

/// Compute raw stochastic K over separate series within an admitted workspace.
pub fn try_stoch_fastk_with(
    high: &[f64], low: &[f64], close: &[f64], period: usize, bounded: bool, workspace: AdmittedWorkspace, live_bytes: u128,
) -> volas_core::Result<Vec<f64>> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return Ok(Vec::new()); }
    let mut out = workspace.alloc_vec(close.len(), live_bytes)?;
    out.resize(close.len(), f64::NAN);
    if period == 0 || period > close.len() { return Ok(out); }
    let capacity = out.capacity();
    if bounded {
        fill_stoch_from_extrema::<true>([high, low, close], period, &mut out, capacity, Some(workspace), live_bytes)?;
    } else {
        fill_stoch_from_extrema::<false>([high, low, close], period, &mut out, capacity, Some(workspace), live_bytes)?;
    }
    Ok(out)
}

fn fill_stoch_from_extrema<const BOUNDED: bool>(
    [high, low, close]: [&[f64]; 3], period: usize, out: &mut [f64],
    output_capacity: usize, workspace: Option<AdmittedWorkspace>, live_bytes: u128,
) -> volas_core::Result<()> {
    let identity = (f64::NEG_INFINITY, f64::INFINITY);
    let (mut low_values, mut suffix) = match workspace {
        Some(workspace) => {
            let live = live_bytes + output_capacity as u128 * 8;
            let low_values = workspace.alloc_vec(out.len(), live)?;
            let suffix = workspace.alloc_vec(period, live + low_values.capacity() as u128 * 8)?;
            (low_values, suffix)
        }
        None => (
            volas_core::reserve_rows(out.len(), "stochastic low values")?,
            volas_core::reserve_rows(period, "stochastic extrema suffix")?,
        ),
    };
    low_values.resize(out.len(), f64::NAN);
    suffix.resize(period, identity);
    kernels::rolling_max_min_into(high, low, period, out, &mut low_values, &mut suffix);
    for ((hi, lo), &value) in out.iter_mut().zip(low_values).zip(close) {
        *hi = fastk_value::<BOUNDED>(value, *hi, lo);
    }
    Ok(())
}

/// Default STOCHRSI `.d` (`rsi=14, fastk=5, fastd=3, SMA`) with the stochastic
/// and D-smoothing stages fused over the finite RSI tail. RSI itself remains the
/// single recursive source of truth; this only removes the intermediate fastK Vec.
pub fn stochrsi_d_default_sma(close: &[f64], _origin: usize) -> Option<Vec<f64>> {
    stochrsi_d_default_sma_with(close, false)
}

volas_numeric::fma_dispatch! {
/// Fused default StochRSI with a recorded bound for the underlying RSI pass.
#[doc(hidden)]
pub fn stochrsi_d_default_sma_with(close: &[f64], bounded: bool) -> Option<Vec<f64>> {
    let rsi = super::rsi_pass_with(close, 14, bounded, &mut ());
    stochrsi_d_default_from_rsi(&rsi)
}
}

volas_numeric::fma_dispatch! {
/// Fused default D smoothing over the already materialized RSI line.
pub fn stochrsi_d_default_from_rsi(rsi: &[f64]) -> Option<Vec<f64>> {
    let n = rsi.len();
    let start = rsi.iter().position(|&x| !missing::is_missing(x)).unwrap_or(n);
    let tail = &rsi[start..];
    if tail.len() < 7 {
        return Some(crate::buf::OutBuf::warmup(n, n).finish());
    }

    // The first full three-value D average lands two rows after the first K.
    let mut out = crate::buf::OutBuf::warmup(n, start + 6);
    let src = tail.as_ptr();
    let mut today = 4usize;
    let mut trailing = 0usize;
    let mut highest_idx = usize::MAX;
    let mut lowest_idx = usize::MAX;
    let mut highest = 0.0;
    let mut lowest = 0.0;
    // %K starts at (complete) row `start + 4`: `kernels::sma`'s fast path over it
    let mut k_mean = StreamMean::<3>::new();

    while today < tail.len() {
        let x = unsafe { *src.add(today) };
        if missing::is_missing(x) {
            return None;
        }
        if lowest_idx == usize::MAX
            || highest_idx == usize::MAX
            || lowest_idx < trailing
            || highest_idx < trailing
        {
            lowest_idx = trailing;
            lowest = unsafe { *src.add(trailing) };
            highest_idx = trailing;
            highest = lowest;
            if missing::is_missing(lowest) {
                return None; // LCOV_EXCL_LINE
            }
            let mut idx = trailing + 1;
            while idx <= today {
                let value = unsafe { *src.add(idx) };
                if missing::is_missing(value) {
                    return None; // LCOV_EXCL_LINE
                }
                if value <= lowest {
                    lowest_idx = idx;
                    lowest = value;
                }
                if value >= highest {
                    highest_idx = idx;
                    highest = value;
                }
                idx += 1;
            }
        } else {
            if x <= lowest {
                lowest_idx = today;
                lowest = x;
            }
            if x >= highest {
                highest_idx = today;
                highest = x;
            }
        }

        let fastk = fastk::<true>(x, highest, lowest);
        if let Some(d) = k_mean.push(fastk) {
            // SAFETY: `today < tail.len() = n - start`, so the row is inside the buffer.
            unsafe { out.set(start + today, d) };
        }

        trailing += 1;
        today += 1;
    }
    Some(out.finish())
}
}


/// Raw %K at row `i` alone (see [`stoch_fastk`]): the extremes of the window — exactly
/// what the rolling kernels reduce, NaN while it holds a missing high / low — so it
/// equals `stoch_fastk(..)[i]`.
pub fn stoch_fastk_at(high: &[f64], low: &[f64], close: &[f64], period: usize, i: usize) -> f64 {
    if i >= close.len() || !crate::raw::indicators::same_len(&[high, low, close]) { return f64::NAN; }
    stoch_fastk_at_with::<false>(high, low, close, period, i)
}

fn stoch_fastk_at_with<const COMPLETE: bool>(high: &[f64], low: &[f64], close: &[f64], period: usize, i: usize) -> f64 {
    if period == 0 || i + 1 < period {
        return f64::NAN;
    }
    let window = i + 1 - period..=i;
    let (hw, lw) = (&high[window.clone()], &low[window]);
    if !COMPLETE && (missing::holds_missing(hw) || missing::holds_missing(lw)) {
        return f64::NAN;
    }
    let hh = hw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let ll = lw.iter().copied().fold(f64::INFINITY, f64::min);
    if COMPLETE { fastk::<false>(close[i], hh, ll) } else { fastk_value::<false>(close[i], hh, ll) }
}

/// The smoothing stages of a stochastic line over raw %K: `[slowK]` / `[fastD]`, or
/// `[slowK, slowD]` — each a generic MA stage `(period, matype)`.
fn stoch_stages(stages: &[(usize, usize)]) -> Option<(MaStage, Option<MaStage>)> {
    match *stages {
        [(p, mt)] => Some((MaStage::new(p, mt)?, None)),
        [(p1, mt1), (p2, mt2)] => Some((MaStage::new(p1, mt1)?, Some(MaStage::new(p2, mt2)?))),
        _ => None,
    }
}

/// The length of a smoothed stochastic line's state: each stage's, plus for a second
/// stage the last values of the first it reads.
fn stoch_state_len((first, second): (MaStage, Option<MaStage>)) -> usize {
    first.state_len().saturating_add(second.map_or(0, |s| s.chained_len()))
}

/// A smoothed stochastic line's state after the rows (`stages` as in [`stoch_step`]),
/// row 0 at absolute position `origin`. A recursive seed must fit in the supplied rows.
pub fn stoch_state(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    fastk_period: usize,
    stages: &[(usize, usize)],
    origin: usize,
) -> Option<Vec<f64>> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return None; }
    let (first, second) = stoch_stages(stages)?;
    let n = close.len();
    if fastk_period == 0 { return None; }
    let mut init = first.initial(n, origin)?;
    if let Some(second) = second {
        init.extend(second.chained_initial(n, origin)?);
    }
    crate::guard::state_after(init, n, |row, prev, next| {
        stoch_step(high, low, close, fastk_period, stages, row, prev, next)
    })
}

/// One row of a smoothed stochastic line at `row`: raw %K over `fastk_period`, then one
/// or two generic MA stages `stages` (`(period, matype)`: `[slowK]` for `stoch.k`,
/// `[slowK, slowD]` for `stoch.d`, `[fastD]` for `stochf.d`), from `state` into `next`.
#[allow(clippy::too_many_arguments)]
pub fn stoch_step(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    fastk_period: usize,
    stages: &[(usize, usize)],
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    stoch_step_with::<false>(high, low, close, fastk_period, stages, row, state, next)
}

/// Stochastic continuation over raw HLC inputs already admitted as finite.
/// Its explicit MA stages still apply their own input rule to the generated K.
#[allow(clippy::too_many_arguments)]
pub fn stoch_step_complete(high: &[f64], low: &[f64], close: &[f64], fastk_period: usize, stages: &[(usize, usize)], row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    stoch_step_with::<true>(high, low, close, fastk_period, stages, row, state, next)
}

#[allow(clippy::too_many_arguments)]
fn stoch_step_with<const COMPLETE: bool>(high: &[f64], low: &[f64], close: &[f64], fastk_period: usize, stages: &[(usize, usize)], row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    if fastk_period == 0 || !crate::raw::indicators::same_len(&[high, low, close]) { return None; }
    let ma = stoch_stages(stages)?;
    if row >= close.len() {
        return None;
    }
    let len = stoch_state_len(ma);
    if state.len() != len || next.len() != len {
        return None;
    }
    let fastk = |j: usize| stoch_fastk_at_with::<COMPLETE>(high, low, close, fastk_period, j);
    let l1 = ma.0.state_len();
    let (n1, n_rest) = next.split_at_mut(l1);
    match ma.1 {
        Some(second) => ma.0.step_then(row, fastk, &state[..l1], n1, |value| {
            second.step_chained(row, value, &state[l1..], n_rest)
        }),
        None => ma.0.step(row, fastk, &state[..l1], n1),
    }
}

#[doc(hidden)]
pub fn stoch_state_len_for(stages: &[(usize, usize)]) -> Option<usize> {
    stoch_stages(stages).map(stoch_state_len)
}

#[doc(hidden)]
pub fn stoch_state_admits(stages: &[(usize, usize)], state: &[f64]) -> bool {
    let Some(ma) = stoch_stages(stages) else { return false };
    let l1 = ma.0.state_len();
    state.len() == stoch_state_len(ma)
        && ma.0.admits_state(&state[..l1])
        && ma.1.is_none_or(|s| s.admits_chained(&state[l1..]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_already_complete_rsi_series_keeps_its_first_stochastic_window() {
        let values = stochrsi_from_rsi(&[1.0, 2.0, 1.0], 2);
        assert!(values[0].is_nan());
        assert_eq!(values[1].to_bits(), 100.0f64.to_bits());
        assert_eq!(values[2].to_bits(), 0.0f64.to_bits());
    }

    fn ohlc(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let close: Vec<f64> = (0..n).map(|i| 100.0 + i as f64).collect();
        let high: Vec<f64> = close.iter().map(|v| v + 2.0).collect();
        let low: Vec<f64> = close.iter().map(|v| v - 2.0).collect();
        (high, low, close)
    }

    #[test]
    fn stochastic_small_window_paths_cover_nan_declines() {
        let (high, low, close) = ohlc(8);
        let out = stoch_fastk(&high, &low, &close, 5);
        assert!(out[3].is_nan());
        assert!(out[4].is_finite());

        let flat = vec![3.0; 8];
        let out = stoch_fastk_small_window::<false, false>(&flat, &flat, &flat, 5).unwrap();
        assert_eq!(out[4], 0.0);

        assert!(stoch_fastk_small_window::<false, false>(&high[..7], &low, &close, 5).is_none());

        let mut x = low.clone();
        x[4] = f64::NAN;
        assert!(stoch_fastk_small_window::<false, false>(&high, &x, &close, 5).is_none());
        let mut x = low.clone();
        x[0] = f64::NAN;
        assert!(stoch_fastk_small_window::<false, false>(&high, &x, &close, 5).is_none());
        let mut x = low.clone();
        x[2] = f64::NAN;
        assert!(stoch_fastk_small_window::<false, false>(&high, &x, &close, 5).is_none());

        let mut x = high.clone();
        x[4] = f64::NAN;
        assert!(stoch_fastk_small_window::<false, false>(&x, &low, &close, 5).is_none());
        let mut x = high.clone();
        x[0] = f64::NAN;
        assert!(stoch_fastk_small_window::<false, false>(&x, &low, &close, 5).is_none());
        let mut x = high.clone();
        x[2] = f64::NAN;
        assert!(stoch_fastk_small_window::<false, false>(&x, &low, &close, 5).is_none());

        let mut x = close.clone();
        x[4] = f64::NAN;
        assert!(stoch_fastk_small_window::<false, false>(&high, &low, &x, 5).is_none());
    }

    #[test]
    fn stochastic_fused_default_paths_cover_nan_declines() {
        let (high, low, close) = ohlc(12);
        assert!(stoch_d_sma::<1>(&high[..4], &low[..4], &close[..4], false).is_none());

        let out = stochf_d_default_sma(&high, &low, &close, false).unwrap();
        assert!(out[5].is_nan());
        assert!(out[6].is_finite());
        let out = stoch_d_default_sma(&high, &low, &close, false).unwrap();
        assert!(out[7].is_nan());
        assert!(out[8].is_finite());

        let flat = vec![3.0; 12];
        let out = stoch_d_sma::<2>(&flat, &flat, &flat, false).unwrap();
        assert_eq!(out[8], 0.0);

        let mut x = low.clone();
        x[4] = f64::NAN;
        assert!(stoch_d_sma::<2>(&high, &x, &close, false).is_none());
        let mut x = low.clone();
        x[0] = f64::NAN;
        assert!(stoch_d_sma::<2>(&high, &x, &close, false).is_none());
        let mut x = low.clone();
        x[2] = f64::NAN;
        assert!(stoch_d_sma::<2>(&high, &x, &close, false).is_none());

        let mut x = high.clone();
        x[4] = f64::NAN;
        assert!(stoch_d_sma::<2>(&x, &low, &close, false).is_none());
        let mut x = high.clone();
        x[0] = f64::NAN;
        assert!(stoch_d_sma::<2>(&x, &low, &close, false).is_none());
        let mut x = high.clone();
        x[2] = f64::NAN;
        assert!(stoch_d_sma::<2>(&x, &low, &close, false).is_none());

        let mut x = close.clone();
        x[4] = f64::NAN;
        assert!(stoch_d_sma::<2>(&high, &low, &x, false).is_none());
    }

    #[test]
    fn same_series_and_stochrsi_paths_cover_guard_branches() {
        let flat = vec![7.0; 8];
        let mut out = [f64::NAN; 8];
        assert!(stoch_fastk_same_series_small_window(&flat, 5, &mut out));
        assert_eq!(out[4], 0.0);

        let mut x = (0..8).map(|i| 10.0 + i as f64).collect::<Vec<_>>();
        x[4] = f64::NAN;
        assert!(!stoch_fastk_same_series_small_window(&x, 5, &mut out));
        let mut x = (0..8).map(|i| 10.0 + i as f64).collect::<Vec<_>>();
        x[0] = f64::NAN;
        assert!(!stoch_fastk_same_series_small_window(&x, 5, &mut out));
        let mut x = (0..8).map(|i| 10.0 + i as f64).collect::<Vec<_>>();
        x[2] = f64::NAN;
        assert!(!stoch_fastk_same_series_small_window(&x, 5, &mut out));

        let short = (0..20).map(|i| 100.0 + i as f64).collect::<Vec<_>>();
        let out = stochrsi_d_default_sma(&short, 0).unwrap();
        assert!(out.iter().all(|v| v.is_nan()));

        let long = (0..80)
            .map(|i| 100.0 + (i as f64 * 0.17).sin() * 4.0 + i as f64 * 0.1)
            .collect::<Vec<_>>();
        let out = stochrsi_d_default_sma(&long, 0).unwrap();
        assert!(out.iter().any(|v| v.is_finite()));

        let mut with_nan = long;
        with_nan[20] = f64::NAN;
        assert!(stochrsi_d_default_sma(&with_nan, 0).is_none());
    }
}
