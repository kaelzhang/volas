mod rsi_pair;
#[cfg(test)]
pub(crate) use rsi_pair::rsi_pair_pass;

#[cfg(test)]
use super::stochastic::stochrsi_fastk_with;
use crate::missing;
use crate::raw::kernels::{self};
#[cfg(test)]
use crate::raw::smoothing;
use volas_numeric::algebra::fit;
use volas_numeric::exact::{Accumulator, Csum};

// ---------------------------------------------------------------------------
// Overbought / oversold
// ---------------------------------------------------------------------------

/// Lowest of low values.
#[cfg(test)]
pub fn llv(data: &[f64], period: usize) -> Vec<f64> {
    // Move the kernel's owned buffer out (no copy) rather than `to_vec`.
    kernels::rolling_min(data, period)

}

/// Highest of high values.
#[cfg(test)]
pub fn hhv(data: &[f64], period: usize) -> Vec<f64> {
    hhv_with(data, period, false)
}

/// Rolling maximum with an existing proof that all input values are finite.
#[cfg(test)]
pub fn hhv_with(data: &[f64], period: usize, _finite: bool) -> Vec<f64> {
    kernels::rolling_max(data, period)
}

/// Raw Stochastic Value (未成熟随机值): [`rsv_value`] over each `period`-bar window —
/// NaN during the warm-up (no full window yet) and while the window holds a missing
/// value. Lookback `period-1`.
#[cfg(test)]
pub fn rsv(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    rsv_with_workspace(high, low, close, period, None).expect("rsv allocation")
}

/// Fallible workspace-admitted version of [`rsv`].
pub(crate) fn rsv_with_workspace(
    high: &[f64], low: &[f64], close: &[f64], period: usize,
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    let Some(n) = crate::missing::same_len(&[high, low, close]).then_some(close.len()) else {
        return Ok(Vec::new());
    };
    let start = period.saturating_sub(1);
    if start >= n {
        let mut out = match workspace {
            Some(workspace) => workspace.alloc_vec(n, 0)?,
            None => volas_core::reserve_rows(n, "rsv output")?,
        };
        out.resize(n, f64::NAN);
        return Ok(out);
    }
    let llv = kernels::rolling_min_in(low, period, workspace)?;
    let llv_live = llv.capacity() as u128 * size_of::<f64>() as u128;
    let hhv = kernels::rolling_max_in(high, period, workspace.map(|w| w.with_resident(llv_live)).as_ref())?;
    let both_live = llv_live + hhv.capacity() as u128 * size_of::<f64>() as u128;
    let mut out = match workspace {
        Some(workspace) => workspace.alloc_vec(n, both_live)?,
        None => volas_core::reserve_rows(n, "rsv output")?,
    };
    out.resize(start, f64::NAN);
    let mut recover = false;
    for ((&c, &hh), &ll) in close[start..].iter().zip(&hhv[start..n]).zip(&llv[start..n]) {
        let (delta, width) = (c - ll, hh - ll);
        let value = if width != 0.0 { delta / width * 100.0 } else { 0.0 };
        let normal = delta.is_finite()
            && width.is_finite()
            && value.is_finite()
            && (value == 0.0 || value.abs() >= f64::MIN_POSITIVE);
        recover |= !normal;
        out.push(if normal { value } else { f64::NAN });
    }
    if recover {
        for (i, slot) in out[start..].iter_mut().enumerate() {
            if slot.is_nan() {
                let row = start + i;
                *slot = rsv_value(close[row], hhv[row], llv[row]);
            }
        }
    }
    Ok(out)
}

/// The raw stochastic value of `close` in a window whose highest high is `hh` and
/// lowest low `ll`: `100·(close − ll)/(hh − ll)`, `0` for a flat range (`hh − ll == 0`,
/// exactly, as TA-Lib's STOCHF tests it — an absolute threshold would zero the real
/// ranges of a tiny-priced series). The one
/// owner of the RSV formula — [`rsv`] and KDJ both evaluate it. Missing when any of the
/// three is (the per-row term rule, [`missing::term`]): a missing range would otherwise
/// fall to the flat-range `0`.
#[inline]
pub(crate) fn rsv_value(close: f64, hh: f64, ll: f64) -> f64 {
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
#[cfg(test)]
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
#[cfg(test)]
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

/// Relative Strength Index (TA-Lib RSI): `100·(avgGain/(avgGain+avgLoss))` over the
/// Wilder-averaged gains and losses ([`GainLoss`]). Single pass, single allocation: the
/// averages are seeded from the first `period` changes, emitted from index `period`, then
/// stepped per row.
#[cfg(test)]
pub fn rsi(close: &[f64], period: usize) -> Vec<f64> {
    rsi_pass(close, period, &mut ())
}

/// RSI batch values with the terminal Wilder pairs.
#[cfg(test)]
pub fn rsi_pass(close: &[f64], period: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    rsi_pass_with(close, period, false, states)
}

/// RSI with the caller's existing upper bound on the input magnitudes.
#[cfg(test)]
pub fn rsi_pass_with<S: crate::pass::StateSink>(close: &[f64], period: usize, bounded: bool, states: &mut S) -> Vec<f64> {
    if bounded {
        gain_loss_series::<true, S>(close, period, GainLoss::rsi::<true>, states)
    } else {
        gain_loss_series::<false, S>(close, period, GainLoss::rsi::<false>, states)
    }
}

/// Chande Momentum Oscillator (TA-Lib CMO): `100·((avgGain−avgLoss)/(avgGain+avgLoss))`
/// over the same Wilder-averaged gains and losses as RSI ([`GainLoss`]); a flat window
/// (gain + loss = 0) yields 0. Lookback `period`. (Algebraically `2·RSI − 100`; computed
/// directly in TA-Lib's order rather than derived from RSI.)
#[cfg(test)]
pub fn cmo(close: &[f64], period: usize) -> Vec<f64> {
    cmo_with(close, period, false)
}

/// CMO with the caller's existing upper bound on the input magnitudes.
#[cfg(test)]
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
#[cfg(test)]
pub fn cmo_pass_with<S: crate::pass::StateSink>(close: &[f64], period: usize, bounded: bool, states: &mut S) -> Vec<f64> {
    if bounded {
        gain_loss_series::<true, S>(close, period, GainLoss::cmo::<true>, states)
    } else {
        gain_loss_series::<false, S>(close, period, GainLoss::cmo::<false>, states)
    }
}

#[inline(always)]
pub(crate) fn cmo_change(&[prior, current]: &[f64; 2]) -> f64 {
    // Period one has at most one nonzero Wilder side. When both prices are
    // finite, their ordering determines the result even if their difference
    // would overflow; any non-finite input yields NaN by IEEE arithmetic.
    if !prior.is_finite() || !current.is_finite() {
        return f64::NAN;
    }
    if current > prior { 100.0 } else if current < prior { -100.0 } else { 0.0 }
}

mod gain_loss;
pub(crate) use gain_loss::{GainLoss, RSI_STATE};

/// The full RSI / CMO series: NaN before index `period`, then `value` of the averages.
#[cfg(test)]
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

/// Donchian middle channel (`(hhv + llv) / 2`).
#[cfg(test)]
pub fn donchian(high: &[f64], low: &[f64], period: usize) -> Vec<f64> {
    midprice(high, low, period)
}

/// Midpoint over `period` of a single series: `(max + min) / 2` (TA-Lib MIDPOINT).
/// Lookback `period-1`.
#[cfg(test)]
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
#[cfg(test)]
#[allow(dead_code)]
pub fn cog(close: &[f64], period: usize, _origin: usize) -> Vec<f64> {
    cog_pass(close, period, _origin, &mut ())
}

/// Batch computation with terminal-state publication.
#[cfg(test)]
#[allow(dead_code)]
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
#[cfg(test)]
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
#[cfg(test)]
fn cog_row(close: &[f64], period: usize, i: usize, seen: usize, st: &mut [f64; COG_STATE]) -> f64 {
    let price = |j| close[j];
    let sum_at = |k: usize| Csum::from_state(&st[2 * k..2 * k + 2]).unwrap_or_default();
    let (mut num, mut den) = (sum_at(0), sum_at(1));
    let mut bad = st[4] as usize;
    let pf = period as f64;
    if crate::missing::is_nan(close[i]) {
        bad += 1;
    }
    if seen >= period && crate::missing::is_nan(close[i - period]) {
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
            cog_recover((0..period).map(|age| close[i - age]), period)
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
#[cfg(test)]
fn cog_sums(price: impl Fn(usize) -> f64, i: usize, period: usize) -> [Csum; 2] {
    cog_sums_newest_first((0..period).map(|age| price(i - age)))
}

#[cold]
#[inline(never)]
fn cog_sums_newest_first(prices: impl Iterator<Item = f64> + Clone) -> [Csum; 2] {
    Csum::settle(cog_seed(prices.clone()), || cog_seed(prices))
}

#[cold]
pub(crate) fn cog_window(prices: impl Iterator<Item = f64> + Clone, period: usize) -> f64 {
    let [num, den] = cog_sums_newest_first(prices.clone());
    let (n, d) = (num.value(), den.value());
    if n.is_finite() && d.is_finite() && (d != 0.0 || den.is_exact()) {
        cog_value(n, d)
    } else {
        cog_recover(prices, period)
    }
}

/// Fit at most `period` prices of at most `period` units of weight each, then
/// round the two sums and divide in the same order as the ordinary path.
#[cold]
#[inline(never)]
fn cog_recover(prices: impl Iterator<Item = f64> + Clone, period: usize) -> f64 {
    use volas_numeric::ieee::{shift, unbiased_exponent};
    use volas_numeric::wide::{wide_mean, Wide};

    let scale = fit(period) * fit(period);
    let inverse = 1.0 / scale;
    if prices.clone().all(|p| (p * scale) * inverse == p) {
        let [num, den] = cog_sums_newest_first(prices.map(|p| p * scale));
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
fn cog_seed[A: Accumulator, P: Iterator<Item = f64>]::[A, P](prices: P) -> [A; 2] {
    let (mut num, mut den) = (A::default(), A::default());
    for (age, price) in prices.enumerate() {
        num.add_prod((1 + age) as f64, price);
        den.add(price);
    }
    [num, den]
}
}

/// [`cog`]'s state after the rows of `close`.
#[cfg(test)]
pub fn cog_state(close: &[f64], period: usize, _origin: usize) -> Option<Vec<f64>> {
    if period == 0 { return None; }
    crate::guard::state_after(vec![0.0; COG_STATE], close.len(), |row, prev, next| {
        cog_step(close, period, row, prev, next)
    })
}

#[cfg(test)]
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
#[cfg(test)]
pub fn cog_step(close: &[f64], period: usize, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    if row >= close.len() || next.len() != COG_STATE {
        return None;
    }
    let (mut st, bad, seen) = read_cog_state(period, state)?;
    if !crate::guard::holds_window(row, seen, period) {
        return None;
    }
    // a state counting no non-finite row against one leaving is not this window's
    if bad == 0 && seen >= period && crate::missing::is_nan(close[row - period]) {
        return None;
    }
    let value = cog_row(close, period, row, seen, &mut st);
    st[5] = (seen + 1).min(period.saturating_add(1)) as f64;
    next.copy_from_slice(&st);
    Some(value)
}

#[cfg(test)]
#[allow(dead_code)]
pub fn cog_state_admits(period: usize, state: &[f64]) -> bool {
    read_cog_state(period, state).is_some()
}


/// Rank Correlation Index (TradingView `ta.rci`): Spearman's rank correlation
/// between `close` and the bar index over `period` bars, scaled to `[-100, 100]`.
/// Computed as the Pearson correlation of the (average-tie) value ranks against
/// the time ranks `1..=period`, so ties are handled exactly. A degenerate
/// (zero-variance) window yields `NaN`. Lookback `period-1`. O(n·period·log period).
#[cfg(test)]
pub fn rci(close: &[f64], period: usize) -> Vec<f64> {
    rci_with_workspace(close, period, None).expect("rci allocation")
}

/// Fallible workspace-admitted version of [`rci`].
pub(crate) fn rci_with_workspace(
    close: &[f64], period: usize,
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    let n = close.len();
    let mut out = match workspace {
        Some(workspace) => workspace.alloc_vec(n, 0)?,
        None => volas_core::reserve_rows(n, "rci output")?,
    };
    out.resize(n, f64::NAN);
    if period < 2 || period > n {
        return Ok(out);
    }
    // time ranks 1..=period (ascending = chronological); their mean and variance
    // are constant across windows.
    let p = period as f64;
    let t_mean = (p + 1.0) / 2.0;
    let t_ss: f64 = (1..=period).map(|t| (t as f64 - t_mean).powi(2)).sum();
    let out_live = out.capacity() as u128 * size_of::<f64>() as u128;
    let mut idx: Vec<usize> = match workspace {
        Some(workspace) => workspace.alloc_vec(period, out_live)?,
        None => volas_core::reserve_rows(period, "rci scratch indices")?,
    };
    let idx_live = out_live + idx.capacity() as u128 * size_of::<usize>() as u128;
    let mut prank: Vec<f64> = match workspace {
        Some(workspace) => workspace.alloc_vec(period, idx_live)?,
        None => volas_core::reserve_rows(period, "rci scratch ranks")?,
    };
    prank.resize(period, 0.0);
    for i in (period - 1)..n {
        let w = &close[i + 1 - period..=i];
        // A missing value makes the rank order undefined — disqualify the window (NaN
        // out), matching the other window indicators; never let the sort fallback turn
        // a NaN window into a confident signal.
        if missing::any_nan(w) {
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
    Ok(out)
}

/// Fractal pivot detection (TradingView `ta.pivothigh` / `ta.pivotlow`). A bar
/// `p` is a pivot when its `source` value is the STRICT extremum of the window
/// `[p-left, p+right]` (every other bar strictly lower for a high / strictly
/// higher for a low — a tie disqualifies it, matching Pine). The pivot's value
/// is emitted at the CONFIRMATION bar `p+right`: causal, using only bars observed
/// through that row, never back-filled to `p`. It is `NaN` everywhere else. A missing input anywhere in the window
/// disqualifies the pivot. Lookback `left+right`. O(n·(left+right)).
#[cfg(test)]
pub fn pivot(source: &[f64], left: usize, right: usize, high: bool) -> Vec<f64> {
    pivot_with(source, left, right, high, false)
}

/// Pivot with a trusted all-finite input fact (`true` requires finite inputs).
/// Classification and missing-window repair stay outside the numerical loop.
#[cfg(test)]
pub fn pivot_with(source: &[f64], left: usize, right: usize, high: bool, complete: bool) -> Vec<f64> {
    let out = pivot_ieee(source, left, right, high);
    let span = left.saturating_add(right).saturating_add(1);
    if complete { out }
    else { missing::blank_owned_windows(out, source, span) }
}

#[inline(never)]
#[cfg(test)]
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

    #[test]
    fn pivot_compares_infinity_with_finite_prices() {
        let hi = pivot(&[1.0, f64::INFINITY, 2.0], 1, 1, true);
        let lo = pivot(&[1.0, f64::NEG_INFINITY, 2.0], 1, 1, false);
        assert_eq!(hi[2], f64::INFINITY);
        assert_eq!(lo[2], f64::NEG_INFINITY);
    }

    #[test]
    fn rci_nan_in_window_disqualifies() {
        let out = rci(&[1.0, f64::NAN, 3.0, 4.0, 5.0], 3);
        assert!(out[2].is_nan(), "window [1, NaN, 3] must be NaN, got {}", out[2]);
        assert!(out[3].is_nan(), "window [NaN, 3, 4] must be NaN, got {}", out[3]);
        assert!(out[4].is_finite(), "window [3, 4, 5] is clean -> finite, got {}", out[4]);
    }

    #[test]
    fn stochrsi_resume_is_bit_identical_to_full() {
        use crate::raw::codec_test_support::{capture_words, resume_batch, resume_one};
        use crate::raw::indicators::MaStage;
        use crate::IndicatorKernel;
        let close = series(200);
        let (rp, fk, fd) = (14usize, 14usize, 3usize);
        let k_full = stochrsi_fastk(&close, rp, fk);
        let d_full = crate::raw::indicators::ma(&k_full, fd, 0);
        let k_kernel = IndicatorKernel::Stochastic { period: fk, stages: [None, None], rsi_period: Some(rp) };
        let d_kernel = IndicatorKernel::Stochastic { period: fk, stages: [Some(MaStage::new(fd, 0).unwrap()), None], rsi_period: Some(rp) };
        let d_default = crate::raw::indicators::stochrsi_d_default_sma(&close, 0).unwrap();
        let d_def_kernel = IndicatorKernel::Stochastic { period: 5, stages: [Some(MaStage::new(3, 0).unwrap()), None], rsi_period: Some(14) };

        for &from in &[60usize, 70, 120, 199] {
            let head = &close[..from];
            let st = capture_words(k_kernel.clone(), &[head], 0).unwrap();
            let (tail, _) = resume_batch(k_kernel.clone(), &[&close], 0, from, &st).unwrap();
            assert_bits(&tail, &k_full[from..], "stochrsi.k");

            let st = capture_words(d_kernel.clone(), &[head], 0).unwrap();
            let (tail, _) = resume_batch(d_kernel.clone(), &[&close], 0, from, &st).unwrap();
            assert_bits(&tail, &d_full[from..], "stochrsi.d");
            let mut st = st;
            for row in from..close.len() {
                let (one, next) = resume_one(d_kernel.clone(), &[&close], 0, row, &st).unwrap();
                assert_bits(&[one], &d_full[row..=row], "stochrsi.d chained");
                st = next;
            }
            let st = capture_words(d_def_kernel.clone(), &[head], 0).unwrap();
            let (tail, _) = resume_batch(d_def_kernel.clone(), &[&close], 0, from, &st).unwrap();
            assert_bits(&tail, &d_default[from..], "stochrsi.d default");
        }
    }

    #[test]
    fn stochrsi_guards_decline() {
        use crate::raw::codec_test_support::{capture_words, capture_words_with, resume_batch, resume_batch_with};
        use crate::IndicatorKernel;
        use volas_core::{IndicatorOptions, NanPolicy};
        let (rp, fk, fd) = (14usize, 14usize, 3usize);
        let _ = fd;
        let k_kernel = IndicatorKernel::Stochastic { period: fk, stages: [None, None], rsi_period: Some(rp) };

        let close = series(200);
        let st = capture_words(k_kernel.clone(), &[&close[..120]], 0).unwrap();
        assert!(resume_batch(k_kernel.clone(), &[&close], 0, 120, &[0.0]).is_err());
        assert!(resume_batch(k_kernel.clone(), &[&close], 0, 0, &st).is_err());

        let prop = IndicatorOptions { nan_policy: NanPolicy::Propagate, ..IndicatorOptions::default() };
        let mut nanclose = series(200);
        nanclose[150] = f64::NAN;
        let st = capture_words_with(k_kernel.clone(), prop, &[&nanclose[..140]], 0).unwrap();
        let (tail, _) = resume_batch_with(k_kernel, prop, &[&nanclose], 0, 140, &st).unwrap();
        let full = stochrsi_fastk(&nanclose, rp, fk);
        assert!(tail.iter().zip(&full[140..]).all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())));
        assert!(tail[10..].iter().all(|v| v.is_nan()));
    }

    #[test]
    fn rsi_cmo_resume_and_flat_window_arms() {
        use crate::column_kernel::gain_loss::GainLossCodec;
        use crate::raw::codec_test_support::{capture_words, resume_batch};
        use crate::IndicatorKernel;
        let close = series(120);
        let p = 14usize;
        let rsi_full = rsi(&close, p);
        let cmo_full = cmo(&close, p);
        let rsi_k = IndicatorKernel::GainLoss(GainLossCodec::rsi(p));
        let cmo_k = IndicatorKernel::GainLoss(GainLossCodec::cmo(p));
        for &from in &[p + 1, 30, 60, 119] {
            let st = capture_words(rsi_k.clone(), &[&close[..from]], 0).unwrap();
            let (tail, _) = resume_batch(rsi_k.clone(), &[&close], 0, from, &st).unwrap();
            assert_bits(&tail, &rsi_full[from..], "rsi");

            let st = capture_words(cmo_k.clone(), &[&close[..from]], 0).unwrap();
            let (tail, _) = resume_batch(cmo_k.clone(), &[&close], 0, from, &st).unwrap();
            assert_bits(&tail, &cmo_full[from..], "cmo");
        }

        let st = capture_words(rsi_k.clone(), &[&close], 0).unwrap();
        assert!(resume_batch(rsi_k.clone(), &[&close], 0, 0, &st).is_err());
        let st = capture_words(cmo_k.clone(), &[&close], 0).unwrap();
        assert!(resume_batch(cmo_k.clone(), &[&close], 0, 0, &st).is_err());

        let up: Vec<f64> = (0..40).map(|i| i as f64).collect();
        let st = capture_words(rsi_k.clone(), &[&up[..20]], 0).unwrap();
        let (tail, _) = resume_batch(rsi_k, &[&up], 0, 20, &st).unwrap();
        assert!(tail.iter().all(|&x| x == 100.0), "rsi flat-loss -> 100");

        let flat = vec![7.0; 40];
        let st = capture_words(cmo_k.clone(), &[&flat[..20]], 0).unwrap();
        let (tail, _) = resume_batch(cmo_k, &[&flat], 0, 20, &st).unwrap();
        assert!(tail.iter().all(|&x| x == 0.0), "cmo flat-window -> 0");
    }
}
