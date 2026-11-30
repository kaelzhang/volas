//! Group A non-TA-Lib indicators.
//!
//! Pure O(n) kernels, verified against the source-pinned reference oracle
//! (`test/oracle_reference.py`). The recursive members (pvt / nvi / pvi / efi / tsi /
//! mass_index) additionally carry a small `*_final_state` / `*_resume` pair so the
//! directive engine refreshes them on `append` in O(new rows) and continues them
//! bit-exactly past a head-dropping slice (verified by `test/test_group_a_mutation.py`).

use crate::missing;
use crate::range::Total;
use crate::guard::Slide;
use crate::guard::state_after;
use crate::raw::kernels;
use crate::raw::smoothing;

/// PSY (心理线): `100 * mean(up, n)`, where `up[i] = 1` when `close[i] > close[i-1]`. The
/// first bar has no prior close, so no flag: the first full window of `n` flags ends at
/// bar `n` (NaN before), and each value reads its `n + 1` closes only.
/// Source: Eastmoney 心理线. Row 0 is at absolute position `origin`.
pub fn psy(close: &[f64], n: usize, origin: usize) -> Vec<f64> {
    psy_with(close, n, origin, false)
}

/// PSY using the caller's remembered all-finite input fact.
pub fn psy_with(close: &[f64], n: usize, origin: usize, complete: bool) -> Vec<f64> {
    let up = missing::map_terms(close.len(), 1, complete, |i| [close[i], close[i - 1]], |_, [c, p]| psy_value(c, p));
    let mut out = kernels::sma(&up, n, origin);
    for x in &mut out { *x *= 100.0; }
    out
}

/// PSY's rising flag; the batch admission pass owns its original-input check.
#[inline(always)]
fn psy_value(current: f64, prior: f64) -> f64 { f64::from(current > prior) }

/// PVT Price Volume Trend (cumulative): `PVT_i = PVT_{i-1} + (C_i - C_{i-1}) / C_{i-1} * V_i`,
/// with `PVT_0 = 0`.
/// Source: StockCharts / Investopedia — Price Volume Trend.
pub fn pvt(close: &[f64], volume: &[f64]) -> Vec<f64> {
    pvt_totals(close, volume).0
}

/// PVT's batch pass and its total as of the last row ([`crate::range::totals`]).
fn pvt_totals(close: &[f64], volume: &[f64]) -> (Vec<f64>, Total) {
    crate::range::totals(close.len(), 0.0, false, |i| (close[i] - close[i - 1]) / close[i - 1] * volume[i],
        |acc, i| pvt_add(acc, close[i], close[i - 1], volume[i]))
}

/// NVI Negative Volume Index (base 1000): on a down-volume bar `*= 1 + ROC`, otherwise held.
/// Source: StockCharts — Negative Volume Index.
pub fn nvi(close: &[f64], volume: &[f64]) -> Vec<f64> {
    volume_index(close, volume, true)
}

/// PVI Positive Volume Index (base 1000): on an up-volume bar `*= 1 + ROC`, otherwise held.
/// Source: StockCharts — Positive Volume Index.
pub fn pvi(close: &[f64], volume: &[f64]) -> Vec<f64> {
    volume_index(close, volume, false)
}

/// Shared NVI / PVI engine. `on_down` selects the negative (volume-falling) variant.
fn volume_index(close: &[f64], volume: &[f64], on_down: bool) -> Vec<f64> {
    let out = volume_index_pass::<false>(close, volume, on_down);
    if out.last().is_some_and(|x| !x.is_finite()) {
        return volume_index_wide(close, volume, on_down);
    }
    out
}

// Once a plain index becomes non-finite its multiplicative updates stay
// non-finite. The last row therefore witnesses the need for recovery.
#[cold]
#[inline(never)]
fn volume_index_wide(close: &[f64], volume: &[f64], on_down: bool) -> Vec<f64> {
    volume_index_pass::<true>(close, volume, on_down)
}

fn volume_index_pass<const RECOVER: bool>(close: &[f64], volume: &[f64], on_down: bool) -> Vec<f64> {
    const BASE: f64 = 1000.0;
    if close.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(close.len());
    let mut index = BASE;
    out.push(index);
    out.extend((1..close.len()).map(|i| {
        let triggered = if on_down { volume[i] < volume[i - 1] } else { volume[i] > volume[i - 1] };
        let (c, p) = (close[i], close[i - 1]);
        if RECOVER {
            if triggered { index = index_advance(index, c, p); }
        } else {
            index = std::hint::select_unpredictable(triggered, index * index_growth(c, p), index);
        }
        index
    }));
    out
}

/// DPO Detrended Price Oscillator: `Price[(n/2 + 1) ago] - SMA_n`.
/// Source: StockCharts — Detrended Price Oscillator (displaced form).
pub fn dpo(close: &[f64], n: usize, origin: usize) -> Vec<f64> {
    dpo_pass(close, n, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn dpo_pass<S: crate::pass::StateSink>(close: &[f64], n: usize, origin: usize, states: &mut S) -> Vec<f64> {
    let sma = kernels::sma_pass(close, n, origin, states);
    let shift = n / 2 + 1;
    (0..close.len())
        .map(|i| if i >= shift { dpo_value(close[i - shift], sma[i], shift < n) } else { f64::NAN })
        .collect()
}

/// One row of [`dpo`]: the displaced price less the average. With `n < 3` the displaced
/// price lies before the averaged window (`averaged` is false), which then does not
/// carry its missing value: the term rule does.
#[inline(always)]
fn dpo_value(displaced: f64, sma: f64, averaged: bool) -> f64 {
    if averaged { displaced - sma } else { missing::term(&[displaced], displaced - sma) }
}

/// CMF Chaikin Money Flow: `sum_n(MFV) / sum_n(volume)`, `MFV = ((C-L)-(H-C))/(H-L) * V`
/// — AD's money flow volume, so a bar without range carries no flow (0, not 0/0).
/// Source: StockCharts / Fidelity — Chaikin Money Flow.
pub fn cmf(high: &[f64], low: &[f64], close: &[f64], volume: &[f64], n: usize, origin: usize) -> Vec<f64> {
    cmf_pass(high, low, close, volume, n, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn cmf_pass<S: crate::pass::StateSink>(high: &[f64], low: &[f64], close: &[f64], volume: &[f64], n: usize, origin: usize, states: &mut S) -> Vec<f64> {
    cmf_pass_with(high, low, close, volume, n, origin, false, states)
}

/// Batch pass using the caller's remembered all-finite input fact.
#[allow(clippy::too_many_arguments)]
pub fn cmf_pass_with<S: crate::pass::StateSink>(high: &[f64], low: &[f64], close: &[f64], volume: &[f64], n: usize, origin: usize, complete: bool, states: &mut S) -> Vec<f64> {
    let mut mfv = missing::map_terms_packed(close.len(), 0, complete, |i| [high[i], low[i], close[i]],
        |i, [h, l, c]| super::volume::money_flow_volume_parts(h, l, c, volume[i]));
    let (mut a, mut b) = (states.child(), states.child());
    let (sum_vol, volume_finite) = super::sum_source_pass_with_finiteness(volume, n, origin, &mut b);
    // The denominator already reads every volume and detects a non-finite sum.
    // Reuse that result; repair before the numerator publishes continuation state
    // so a no-flow bar with missing volume has exactly the scalar owner's state.
    if !complete && !volume_finite {
        missing::repair_terms(&mut mfv, 0, |i| [high[i], low[i], close[i], volume[i]]);
    }
    let (sum_mfv, flow_finite) = super::sum_internal_pass_with_finiteness(&mfv, n, origin, &mut a);
    let (sum_mfv, flow_finite) = if flow_finite { (sum_mfv, flow_finite) } else {
        cmf_recover_flows([high, low, close, volume], n, origin, &mut mfv, &mut a)
    };
    states.compose(close.len(), &[&a, &b], |_, _| {});
    // Both sum passes know whether every window's sum stayed finite: only where one
    // did not can a window of finite rows have carried its sum past the range.
    if volume_finite && flow_finite {
        return (0..close.len()).map(|i| sum_mfv[i] / sum_vol[i]).collect();
    }
    cmf_unbounded([high, low, close, volume], n, &sum_mfv, &sum_vol)
}

/// A non-finite sum witnesses any exceptional term. Reuse it to keep the
/// ordinary flow loop free of range checks, then republish the repaired state.
#[cold]
#[inline(never)]
fn cmf_recover_flows([high, low, close, volume]: [&[f64]; 4], n: usize, origin: usize, mfv: &mut [f64], states: &mut impl crate::pass::StateSink) -> (Vec<f64>, bool) {
    crate::range::settle(mfv, 0, |i| super::volume::money_flow_volume(high[i], low[i], close[i], volume[i]));
    states.restart();
    super::sum_internal_pass_with_finiteness(mfv, n, origin, states)
}

/// CMF's ratios where a window's sum was not finite ([`cmf_settled`]).
#[cold]
#[inline(never)]
fn cmf_unbounded(bars: [&[f64]; 4], n: usize, sum_mfv: &[f64], sum_vol: &[f64]) -> Vec<f64> {
    (0..sum_mfv.len()).map(|i| cmf_settled(bars, n, i, sum_mfv[i], sum_vol[i])).collect()
}

/// CMF `Σmfv / Σvolume` of the window ending at `i` from its sums, or — where finite
/// flows and volumes carried a sum past the range — from the window's rows lowered by
/// `2⁶⁴` (an exact scaling the ratio does not see). A window holding a missing input
/// keeps its IEEE ratio.
#[inline]
fn cmf_settled(bars: [&[f64]; 4], n: usize, i: usize, flow: f64, volume: f64) -> f64 {
    if flow.is_finite() && volume.is_finite() || n == 0 || i + 1 < n { flow / volume } else { cmf_wide(bars, n, i, flow / volume) }
}

#[cold]
#[inline(never)]
fn cmf_wide([high, low, close, volume]: [&[f64]; 4], n: usize, i: usize, value: f64) -> f64 {
    let rows = i + 1 - n..=i;
    if rows.clone().any(|j| missing::any_of(&[high[j], low[j], close[j], volume[j]])) {
        return value;
    }
    let lowered = |j: usize| [crate::range::lower(mfv(high, low, close, volume, j)), crate::range::lower(volume[j])];
    let [flow, volume] = crate::guard::own_sums(rows, lowered);
    flow / volume
}

/// CHOP Choppiness Index: `100 * log10( sum_n(TR) / (HHV_n(high) - LLV_n(low)) ) / log10(n)`.
/// Source: TradingView — Choppiness Index.
pub fn chop(high: &[f64], low: &[f64], close: &[f64], n: usize, origin: usize) -> Vec<f64> {
    let tr = super::tr(high, low, close);
    // TR[0] is NaN; `sma` skips the leading-NaN prefix, so `sma * n` is the n-window TR sum.
    // The ratio of that sum to the window's range is of degree 0: both are formed
    // fitted into range ([`crate::range::fit`] of the window's bars, the sum by its
    // factor), so finite prices whose TR sum or range would overflow still give their
    // index.
    let fit = crate::range::fit(n.max(2));
    let scale = n as f64 * fit;
    let sum_tr = kernels::sma_internal(&tr, n, origin);
    let (hh, ll) = kernels::rolling_max_min(&high[..close.len()], &low[..close.len()], n);
    let denom = (n as f64).log10();
    (0..close.len())
        .map(|i| {
            let range = hh[i] * fit - ll[i] * fit;
            100.0 * (sum_tr[i] * scale / range).log10() / denom
        })
        .collect()
}

/// KST Know Sure Thing (Pring): `1*RCMA1 + 2*RCMA2 + 3*RCMA3 + 4*RCMA4`, where
/// `RCMA1=SMA10(ROC10)`, `RCMA2=SMA10(ROC15)`, `RCMA3=SMA10(ROC20)`, `RCMA4=SMA15(ROC30)`.
/// Source: StockCharts — Know Sure Thing.
pub fn kst(close: &[f64], origin: usize) -> Vec<f64> {
    kst_pass(close, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn kst_pass<S: crate::pass::StateSink>(close: &[f64], origin: usize, states: &mut S) -> Vec<f64> {
    kst_pass_with(close, origin, false, states)
}

/// Batch pass using the caller's remembered all-finite input fact.
#[allow(clippy::too_many_arguments)]
pub fn kst_pass_with<S: crate::pass::StateSink>(close: &[f64], origin: usize, complete: bool, states: &mut S) -> Vec<f64> {
    let mut stages = Vec::new();
    let leg = |(p, n): (usize, usize)| {
        let roc = missing::map_terms(close.len(), p, complete, |i| [close[i], close[i - p]], |_, [c, p]| super::momentum::unguarded_roc_value(c, p));
        let mut s = states.child();
        let values = kernels::sma_internal_pass(&roc, n, origin, &mut s);
        stages.push(s);
        values
    };
    let [r1, r2, r3, r4] = KST_LEGS.map(leg);
    states.compose(close.len(), &stages.iter().collect::<Vec<_>>(), |_, _| {});
    (0..close.len())
        .map(|i| r1[i] + 2.0 * r2[i] + 3.0 * r3[i] + 4.0 * r4[i])
        .collect()
}

/// EMV Ease of Movement: `SMA_n(distance / box)`, `distance = mid - prev mid`,
/// `box = (volume / 1e8) / (high - low)`, `mid = (high + low) / 2`. The 1e8 volume scale is
/// StockCharts' presentation convention. Source: StockCharts — Ease of Movement.
pub fn emv(high: &[f64], low: &[f64], volume: &[f64], n: usize, origin: usize) -> Vec<f64> {
    emv_pass(high, low, volume, n, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn emv_pass<S: crate::pass::StateSink>(high: &[f64], low: &[f64], volume: &[f64], n: usize, origin: usize, states: &mut S) -> Vec<f64> {
    emv_pass_with(high, low, volume, n, origin, None, states)
}

/// Batch pass using the caller’s numeric input fact.
#[allow(clippy::too_many_arguments)]
pub fn emv_pass_with<S: crate::pass::StateSink>(high: &[f64], low: &[f64], volume: &[f64], n: usize, origin: usize, fact: Option<volas_core::missing::InputFact>, states: &mut S) -> Vec<f64> {
    use volas_core::missing::InputFact;
    let emv1 = match fact {
        Some(InputFact::WithinBand) => emv_terms::<true, true, true>(high, low, volume),
        Some(InputFact::Bounded) => emv_terms::<true, true, false>(high, low, volume),
        Some(InputFact::Finite) => emv_terms::<true, false, false>(high, low, volume),
        _ => emv_terms::<false, false, false>(high, low, volume),
    };
    kernels::sma_internal_pass(&emv1, n, origin, states)
}

// Keep the numerical pass separate from the SMA and state-publication frame so
// their live arguments do not prevent vectorisation. This is one call per column.
#[inline(never)]
fn emv_terms<const COMPLETE: bool, const BOUNDED: bool, const WITHIN_BAND: bool>(high: &[f64], low: &[f64], volume: &[f64]) -> Vec<f64> {
    let len = high.len();
    if len < 2 { return vec![f64::NAN; len]; }
    // Admit the slice lengths once. The original pass reads both through len;
    // empty/warm-up-only passes above do not require unused input rows.
    let low = &low[..len];
    let volume = &volume[..len];
    let mut out = crate::buf::OutBuf::warmup(len, 1);
    let mut finiteness = missing::Finiteness::default();
    let mut previous_midpoint = crate::range::midpoint_with::<BOUNDED>(high[0], low[0]);
    for i in 1..len {
        let midpoint = crate::range::midpoint_with::<BOUNDED>(high[i], low[i]);
        let distance = midpoint - previous_midpoint;
        let (value, witness) = if COMPLETE {
            let (_, _, ratio) = emv_box(high[i], low[i], volume[i]);
            (distance / ratio, ratio)
        } else {
            emv_value_parts(distance, high[i], low[i], volume[i])
        };
        if !WITHIN_BAND { finiteness.record(witness); }
        out.set(i, value);
        previous_midpoint = midpoint;
    }
    if !finiteness.all_finite() {
        if COMPLETE {
            let mut values = out.finish();
            emv_recover_zeros(&mut values, high, low, volume);
            return values;
        }
        missing::repair_slots(len, 1, |i| [high[i], low[i], high[i - 1], low[i - 1], volume[i]], |i, value| out.set(i, value));
    }
    out.finish()
}

/// TSI True Strength Index: `100 * EMA_short(EMA_long(m)) / EMA_short(EMA_long(|m|))`,
/// `m = C - prev C`. Source: StockCharts — True Strength Index.
pub fn tsi(close: &[f64], long: usize, short: usize) -> Vec<f64> {
    let m = tsi_momentum(close);
    let am: Vec<f64> = m.iter().map(|x| x.abs()).collect();
    let num = super::ema(&super::ema(&m, long), short);
    let den = super::ema(&super::ema(&am, long), short);
    (0..close.len()).map(|i| 100.0 * num[i] / den[i]).collect()
}

/// Mass Index: `sum_n( EMA9(H-L) / EMA9(EMA9(H-L)) )`.
/// Source: StockCharts — Mass Index. Row 0 is at absolute position `origin`.
pub fn mass_index(high: &[f64], low: &[f64], n: usize, origin: usize) -> Vec<f64> {
    let rng = mass_index_range(high, low);
    let single = super::ema(&rng, 9);
    let double = super::ema(&single, 9);
    let ratio: Vec<f64> = (0..high.len()).map(|i| single[i] / double[i]).collect();
    // `ratio` warms up with NaN, so use `sma * n` (which skips the leading NaN) rather than
    // the running `sum` (which would propagate it).
    let mut out = kernels::sma_internal(&ratio, n, origin);
    for x in &mut out { *x *= n as f64; }
    out
}

mod crsi;
mod efi;
mod trends;
pub use crsi::*;
pub use efi::*;
use trends::{index_advance, index_growth, pvt_add};

// --- state-carry (append O(new rows) + bit-exact slice continuation) ----------
//
// Each recursive member compresses its whole history into a small fixed state: the
// cumulative line value (pvt / nvi / pvi), the single carried EMA (efi), the four
// nested-EMA stage values (tsi), or the two EMA-cascade stages plus the rolling-sum
// window (mass_index). `*_final_state` captures it after a full compute (returning
// `None` before the indicator seeds, so the caller keeps the correct full-recompute
// fallback); `*_resume` continues over only the new rows `[from, n)`, reading nothing
// before `from`, with arithmetic bit-identical to each kernel's steady-state loop.

/// TSI's momentum series `m = C - prev C` (`NaN` at the first bar).
fn tsi_momentum(close: &[f64]) -> Vec<f64> {
    (0..close.len())
        .map(|i| if i > 0 { close[i] - close[i - 1] } else { f64::NAN })
        .collect()
}

/// Mass Index's high-low range series.
fn mass_index_range(high: &[f64], low: &[f64]) -> Vec<f64> {
    (0..high.len()).map(|i| high[i] - low[i]).collect()
}

/// `[pvt (Total words), prev_close]` after a full [`pvt`] — the seed a [`pvt_resume`] needs. `None` for
/// an empty series.
pub fn pvt_final_state(close: &[f64], volume: &[f64]) -> Option<Vec<f64>> {
    let n = close.len();
    if n == 0 {
        return None;
    }
    Some(pvt_totals(close, volume).1.state_with(&[close[n - 1]]))
}

/// Resume [`pvt`] from `[pvt_{from-1}, close_{from-1}]` over `[from, n)`, bit-identical to a
/// full recompute. Reads only `close[from..]` / `volume[from..]` plus the carried prev close.
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn pvt_resume(
    close: &[f64],
    volume: &[f64],
    from: usize,
    state: &[f64; 3],
    out: &mut Vec<f64>,
) -> Vec<f64> {
    let mut acc = Total::from_state(state);
    let mut prev = state[2];
    out.reserve(close.len().saturating_sub(from));
    for i in from..close.len() {
        pvt_add(&mut acc, close[i], prev, volume[i]);
        out.push(acc.value());
        prev = close[i];
    }
    acc.state_with(&[prev])
}

/// `[index, prev_close, prev_volume]` after a full [`volume_index`]. `None` for an empty
/// series. `on_down` selects the NVI (volume-falling) variant, matching the kernel.
fn volume_index_final_state(close: &[f64], volume: &[f64], on_down: bool) -> Option<Vec<f64>> {
    let n = close.len();
    if n == 0 {
        return None;
    }
    let mut val = 1000.0; // BASE
    for i in 1..n {
        let triggered = if on_down {
            volume[i] < volume[i - 1]
        } else {
            volume[i] > volume[i - 1]
        };
        if triggered {
            val = index_advance(val, close[i], close[i - 1]);
        }
    }
    Some(vec![val, close[n - 1], volume[n - 1]])
}

/// Resume [`volume_index`] from `[index_{from-1}, close_{from-1}, volume_{from-1}]` over
/// `[from, n)`, bit-identical to a full recompute.
fn volume_index_resume(
    close: &[f64],
    volume: &[f64],
    from: usize,
    state: &[f64; 3],
    on_down: bool,
    out: &mut Vec<f64>,
) -> Vec<f64> {
    let mut val = state[0];
    let mut prev_c = state[1];
    let mut prev_v = state[2];
    out.reserve(close.len().saturating_sub(from));
    for i in from..close.len() {
        let triggered = if on_down {
            volume[i] < prev_v
        } else {
            volume[i] > prev_v
        };
        if triggered {
            val = index_advance(val, close[i], prev_c);
        }
        out.push(val);
        prev_c = close[i];
        prev_v = volume[i];
    }
    vec![val, prev_c, prev_v]
}

/// `[nvi, prev_close, prev_volume]` after a full [`nvi`].
pub fn nvi_final_state(close: &[f64], volume: &[f64]) -> Option<Vec<f64>> {
    volume_index_final_state(close, volume, true)
}

/// Resume [`nvi`]; see [`volume_index_resume`].
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn nvi_resume(
    close: &[f64],
    volume: &[f64],
    from: usize,
    state: &[f64; 3],
    out: &mut Vec<f64>,
) -> Vec<f64> {
    volume_index_resume(close, volume, from, state, true, out)
}

/// `[pvi, prev_close, prev_volume]` after a full [`pvi`].
pub fn pvi_final_state(close: &[f64], volume: &[f64]) -> Option<Vec<f64>> {
    volume_index_final_state(close, volume, false)
}

/// Resume [`pvi`]; see [`volume_index_resume`].
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn pvi_resume(
    close: &[f64],
    volume: &[f64],
    from: usize,
    state: &[f64; 3],
    out: &mut Vec<f64>,
) -> Vec<f64> {
    volume_index_resume(close, volume, from, state, false, out)
}


/// `[inner_m, outer_m, inner_am, outer_am, prev_close]` after a full [`tsi`] — the two
/// nested EMA stages of the numerator (`m`) and denominator (`|m|`) chains as of the last
/// row. `None` before the outer EMA seeds.
pub fn tsi_final_state(close: &[f64], long: usize, short: usize) -> Option<Vec<f64>> {
    let n = close.len();
    let m = tsi_momentum(close);
    let am: Vec<f64> = m.iter().map(|x| x.abs()).collect();
    let inner_m = super::ema(&m, long);
    let inner_am = super::ema(&am, long);
    // The outer EMA seeding (`?`) gates the whole state: if it seeded, the inner EMA seeded
    // earlier, so `inner_*[n-1]` are finite steady-state values.
    let om = super::ema_final_state(&inner_m, short)?;
    let oa = super::ema_final_state(&inner_am, short)?;
    Some(vec![inner_m[n - 1], om[0], inner_am[n - 1], oa[0], close[n - 1]])
}

/// Resume [`tsi`] over `[from, n)`, advancing both nested EMA chains with the kernel's exact
/// steps ([`smoothing::ema`]).
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn tsi_resume(
    close: &[f64],
    long: usize,
    short: usize,
    from: usize,
    state: &[f64; 5],
    out: &mut Vec<f64>,
) -> Vec<f64> {
    let kl = smoothing::ema_k(long);
    let ks = smoothing::ema_k(short);
    let (mut im, mut om, mut ia, mut oa, mut prev) =
        (state[0], state[1], state[2], state[3], state[4]);
    out.reserve(close.len().saturating_sub(from));
    #[allow(clippy::needless_range_loop)] // numeric kernel: index-loop kept for hot-path codegen stability
    for i in from..close.len() {
        let mi = close[i] - prev;
        let ai = mi.abs();
        im = smoothing::ema(im, mi, kl);
        om = smoothing::ema(om, im, ks);
        ia = smoothing::ema(ia, ai, kl);
        oa = smoothing::ema(oa, ia, ks);
        out.push(100.0 * om / oa);
        prev = close[i];
    }
    vec![im, om, ia, oa, prev]
}

/// `[single_ema, double_ema, <the n-sum's slide>, ratio[len-n..len]…]` after a full
/// [`mass_index`] (row 0 at absolute position `origin`): the two EMA9-cascade stages, the
/// state of the guarded `n`-row sum of the ratios ([`kernels::sma_step`]'s [`Slide`]: the
/// exact sum, its count of non-finite rows and the next row's absolute position), and the
/// `n` ratios still in the window. `None` before the `n`-sum emits. The slide is
/// `kernels::sma`'s own, so a resume continues on identical bits — an infinite ratio
/// included.
pub fn mass_index_final_state(high: &[f64], low: &[f64], n: usize, origin: usize) -> Option<Vec<f64>> {
    let len = high.len();
    let rng = mass_index_range(high, low);
    let single = super::ema(&rng, 9);
    let double = super::ema(&single, 9);
    let ratio: Vec<f64> = (0..len).map(|i| single[i] / double[i]).collect();
    let start = ratio.iter().position(|x| !x.is_nan()).unwrap_or(len);
    if start.saturating_add(n) > len {
        return None; // the n-window sum has not emitted a valid value yet
    }
    let slide = state_after(Slide::<1>::initial(origin), len, |row, prev, next| {
        kernels::sma_internal_step(n, row, |j| ratio[j], prev, next)
    })?;
    let mut state = vec![single[len - 1], double[len - 1]];
    state.extend(slide);
    state.extend_from_slice(&ratio[len - n..len]);
    Some(state)
}

/// Where the carried ratios start in a [`mass_index`] state.
const MASS_RATIOS: usize = 2 + kernels::SMA_STATE;

volas_core::fma_dispatch! {
/// One row of [`mass_index`] from the carried `state` (see [`mass_index_final_state`]):
/// advance the EMA9 cascade by the row's range, form its ratio, and slide the guarded
/// `n`-sum over the window of carried ratios plus the new one; the state as of the row is
/// written into `next`. Returns `sum` (`mean·n`). The one step of the Vec and scalar resumes.
fn mass_index_step(range: f64, n: usize, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    let k = smoothing::ema_k(9); // EMA9
    let single = smoothing::ema(state[0], range, k);
    let double = smoothing::ema(state[1], single, k);
    let ratio = single / double;
    let ring = &state[MASS_RATIOS..MASS_RATIOS + n]; // the ratios of rows `row-n .. row-1`
    let term = |j: usize| if j == row { ratio } else { ring[j + n - row] };
    let mean = kernels::sma_internal_step(n, row, term, &state[2..MASS_RATIOS], &mut next[2..MASS_RATIOS])?;
    next[0] = single;
    next[1] = double;
    next[MASS_RATIOS..MASS_RATIOS + n - 1].copy_from_slice(&ring[1..]);
    next[MASS_RATIOS + n - 1] = ratio;
    Some(mean * n as f64)
}
}

/// Resume [`mass_index`] over `[from, n)`: one [`mass_index_step`] per row — bit-identical
/// to `kernels::sma(ratio, n) * n`. `None` for a state that is not this kernel's (the
/// caller then recomputes in full).
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn mass_index_resume(
    high: &[f64],
    low: &[f64],
    n: usize,
    from: usize,
    state: &[f64],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    let len = high.len();
    if n == 0 || from < n || state.len() != MASS_RATIOS + n {
        return None; // not this kernel's state: the caller recomputes in full
    }
    let mut prev = state.to_vec();
    let mut next = prev.clone();
    let at = out.len();
    out.reserve(len.saturating_sub(from));
    for i in from..len {
        let Some(value) = mass_index_step(high[i] - low[i], n, i, &prev, &mut next) else {
            out.truncate(at);
            return None;
        };
        out.push(value);
        std::mem::swap(&mut prev, &mut next);
    }
    Some(prev)
}


/// Scalar single-row twin of [`pvt_resume`]: PVT at `row` from
/// `[acc_{row-1}, close_{row-1}]`, the state as of `row` written into `next` (same
/// length), zero-alloc, bit-identical to one loop iteration.
pub fn pvt_resume_one(
    close: &[f64],
    volume: &[f64],
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if row == 0 || state.len() != Total::WORDS + 1 || next.len() != state.len() || row >= close.len() {
        return None;
    }
    let prev = state[2];
    let mut acc = Total::from_state(state);
    pvt_add(&mut acc, close[row], prev, volume[row]);
    acc.write_state(&[close[row]], next);
    Some(acc.value())
}

/// Scalar single-row twin of [`volume_index_resume`]; `on_down` selects NVI (true) vs
/// PVI (false), matching the kernel. Reads close/volume at `row`, carries prev close/vol;
/// the state as of `row` is written into `next` (same length).
fn volume_index_resume_one(
    close: &[f64],
    volume: &[f64],
    row: usize,
    state: &[f64],
    next: &mut [f64],
    on_down: bool,
) -> Option<f64> {
    if row == 0 || state.len() < 3 || next.len() != state.len() || row >= close.len() {
        return None;
    }
    let val = state[0];
    let prev_c = state[1];
    let prev_v = state[2];
    let triggered = if on_down { volume[row] < prev_v } else { volume[row] > prev_v };
    let val = if triggered { index_advance(val, close[row], prev_c) } else { val };
    next.copy_from_slice(state);
    next[..3].copy_from_slice(&[val, close[row], volume[row]]);
    Some(val)
}

/// Scalar single-row twin of [`nvi_resume`].
pub fn nvi_resume_one(
    close: &[f64],
    volume: &[f64],
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    volume_index_resume_one(close, volume, row, state, next, true)
}

/// Scalar single-row twin of [`pvi_resume`].
pub fn pvi_resume_one(
    close: &[f64],
    volume: &[f64],
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    volume_index_resume_one(close, volume, row, state, next, false)
}


/// Scalar single-row twin of [`tsi_resume`]: advance both nested EMA chains one step and
/// emit `100*outer_m/outer_am`; the state as of `row` is written into `next` (same
/// length). Bit-identical to one loop iteration.
pub fn tsi_resume_one(
    close: &[f64],
    long: usize,
    short: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if row == 0 || state.len() < 5 || next.len() != state.len() || row >= close.len() {
        return None;
    }
    let kl = smoothing::ema_k(long);
    let ks = smoothing::ema_k(short);
    let (mut im, mut om, mut ia, mut oa, prev) =
        (state[0], state[1], state[2], state[3], state[4]);
    let mi = close[row] - prev;
    let ai = mi.abs();
    im = smoothing::ema(im, mi, kl);
    om = smoothing::ema(om, im, ks);
    ia = smoothing::ema(ia, ai, kl);
    oa = smoothing::ema(oa, ia, ks);
    next.copy_from_slice(state);
    next[..5].copy_from_slice(&[im, om, ia, oa, close[row]]);
    Some(100.0 * om / oa)
}

/// Scalar single-row twin of [`mass_index_resume`]: one [`mass_index_step`] from `state`,
/// the state as of `row` written into `next`. Bit-identical to one loop iteration of the
/// Vec resume.
pub fn mass_index_resume_one(
    high: &[f64],
    low: &[f64],
    n: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if row >= high.len() || n == 0 || row < n || state.len() != MASS_RATIOS + n || next.len() != state.len() {
        return None;
    }
    mass_index_step(high[row] - low[row], n, row, state, next)
}


// ---------------------------------------------------------------------------
// Resumable forms: the running sums of each full computation, in its exact operation
// order, so a resume of one row at a time is bit-identical to recomputing the column.
// ---------------------------------------------------------------------------

/// One bar's money-flow volume, as [`cmf`] sums it: AD's own term.
#[inline]
fn mfv(high: &[f64], low: &[f64], close: &[f64], volume: &[f64], i: usize) -> f64 {
    missing::term(&[high[i], low[i], close[i], volume[i]],
        super::volume::money_flow_volume(high[i], low[i], close[i], volume[i]))
}

/// [`cmf`]'s state after the rows: its two sums' states.
pub fn cmf_state(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    n: usize,
    origin: usize,
) -> Option<Vec<f64>> {
    state_after(Slide::<1>::initial(origin).repeat(2), close.len(), |row, prev, next| {
        cmf_step(high, low, close, volume, n, row, prev, next)
    })
}

/// One row of [`cmf`] at `row`, from `state` into `next`.
#[allow(clippy::too_many_arguments)]
pub fn cmf_step(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    n: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    const S: usize = super::SUM_STATE;
    if row >= close.len() || state.len() != 2 * S || next.len() != 2 * S {
        return None;
    }
    let (n_mfv, n_vol) = next.split_at_mut(S);
    let flow = super::sum_internal_row(n, row, |j| mfv(high, low, close, volume, j), &state[..S], n_mfv)?;
    let vol = super::sum_row(n, row, |j| volume[j], &state[S..], n_vol)?;
    Some(cmf_settled([high, low, close, volume], n, row, flow, vol))
}

/// [`dpo`]'s state after the rows of `close`: its SMA's.
pub fn dpo_state(close: &[f64], n: usize, origin: usize) -> Option<Vec<f64>> {
    super::ma_state(close, n, 0, origin)
}

/// One row of [`dpo`] at `row`, from `state` into `next`.
pub fn dpo_step(close: &[f64], n: usize, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    let sma = super::ma_step(close, n, 0, row, state, next)?;
    let shift = n / 2 + 1;
    Some(if row >= shift { dpo_value(close[row - shift], sma, shift < n) } else { f64::NAN })
}

/// One bar's ease of movement, as [`emv`] averages it.
#[inline]
fn emv_term(high: &[f64], low: &[f64], volume: &[f64], i: usize) -> f64 {
    if i == 0 { return f64::NAN; }
    missing::term(&[high[i], low[i], high[i - 1], low[i - 1], volume[i]], emv_value(high, low, volume, i))
}

#[inline]
fn emv_value(high: &[f64], low: &[f64], volume: &[f64], i: usize) -> f64 {
    if i == 0 { return f64::NAN; }
    emv_bar([high[i], low[i], high[i - 1], low[i - 1], volume[i]])
}

#[inline(always)]
fn emv_bar([high, low, prior_high, prior_low, volume]: [f64; 5]) -> f64 {
    emv_parts([high, low, prior_high, prior_low, volume]).0
}

#[inline(always)]
fn emv_parts([high, low, prior_high, prior_low, volume]: [f64; 5]) -> (f64, f64) {
    emv_value_parts(crate::range::midpoint(high, low) - crate::range::midpoint(prior_high, prior_low), high, low, volume)
}

#[inline(always)]
fn emv_value_parts(distance: f64, high: f64, low: f64, volume: f64) -> (f64, f64) {
    let (range, scaled_volume, ratio) = emv_box(high, low, volume);
    let value = if ratio.is_infinite() { emv_wide(distance, range, scaled_volume, ratio) } else { distance / ratio };
    // A missing price makes distance non-finite; a missing volume then also
    // makes this witness non-finite. Overflow from finite prices stays IEEE.
    (value, distance + volume)
}

#[inline(always)]
fn emv_box(high: f64, low: f64, volume: f64) -> (f64, f64, f64) {
    const SCALE: f64 = 100_000_000.0;
    let scaled_volume = volume / SCALE;
    let range = high - low;
    (range, scaled_volume, scaled_volume / range)
}

/// With finite inputs an overflowed box can only hide a recoverable term if
/// the midpoint distance was finite. Its provisional output is then signed zero.
#[cold]
#[inline(never)]
fn emv_recover_zeros(values: &mut [f64], high: &[f64], low: &[f64], volume: &[f64]) {
    for (i, value) in values.iter_mut().enumerate().skip(1) {
        if *value == 0.0 {
            *value = emv_value(high, low, volume, i);
        }
    }
}

/// The box ratio overflowed although a non-flat bar can still move by a
/// representable amount. Flat or missing inputs retain their IEEE result.
#[cold]
#[inline(never)]
fn emv_wide(distance: f64, range: f64, volume: f64, ratio: f64) -> f64 {
    if range != 0.0 && volume.is_finite() && distance.is_finite() {
        crate::range::scaled_ratio_product(distance, volume, range, 1.0, 1.0)
    } else {
        distance / ratio
    }
}

/// [`emv`]'s state after the rows: its SMA's.
pub fn emv_state(high: &[f64], low: &[f64], volume: &[f64], n: usize, origin: usize) -> Option<Vec<f64>> {
    state_after(Slide::<1>::initial(origin), high.len(), |row, prev, next| {
        emv_step(high, low, volume, n, row, prev, next)
    })
}

volas_core::fma_dispatch! {
/// One row of [`emv`] at `row`, from `state` into `next`.
pub fn emv_step(
    high: &[f64],
    low: &[f64],
    volume: &[f64],
    n: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if row >= high.len() {
        return None;
    }
    kernels::sma_internal_step(n, row, |j| emv_term(high, low, volume, j), state, next)
}
}

/// KST's four `(rate-of-change period, SMA period)` pairs.
const KST_LEGS: [(usize, usize); 4] = [(10, 10), (15, 10), (20, 10), (30, 15)];

/// The `p`-bar rate of change of `close` at `i`, as [`kst`] averages it.
#[inline]
fn kst_roc(close: &[f64], p: usize, i: usize) -> f64 {
    super::momentum::unguarded_roc::<false>(close, p, i)
}

/// [`kst`]'s state after the rows of `close`: its four SMAs'.
pub fn kst_state(close: &[f64], origin: usize) -> Option<Vec<f64>> {
    state_after(Slide::<1>::initial(origin).repeat(4), close.len(), |row, prev, next| {
        kst_step(close, row, prev, next)
    })
}

volas_core::fma_dispatch! {
/// One row of [`kst`] at `row`, from `state` into `next`.
pub fn kst_step(close: &[f64], row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    const S: usize = kernels::SMA_STATE;
    if row >= close.len() || state.len() != 4 * S || next.len() != 4 * S {
        return None;
    }
    let mut r = [0.0; 4];
    for (k, (roc, sma)) in KST_LEGS.into_iter().enumerate() {
        let (s, n) = (&state[k * S..(k + 1) * S], &mut next[k * S..(k + 1) * S]);
        r[k] = kernels::sma_internal_step(sma, row, |j| kst_roc(close, roc, j), s, n)?;
    }
    Some(r[0] + 2.0 * r[1] + 3.0 * r[2] + 4.0 * r[3])
}
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw::indicators::test_support::*;

    /// The recursive `*_final_state` guards decline before the indicator can seed — the
    /// cumulative pair on an empty series, mass_index on a frame too short for its EMA9
    /// cascade + n-sum to emit — so the engine keeps the correct full-recompute fallback.
    #[test]
    fn final_state_declines_when_unseeded() {
        assert!(pvt_final_state(&[], &[]).is_none()); // n == 0
        assert!(nvi_final_state(&[], &[]).is_none()); // volume_index n == 0
        assert!(pvi_final_state(&[], &[]).is_none());
        let (high, low, _) = ohlc(20);
        assert!(mass_index_final_state(&high, &low, 25, 0).is_none()); // start + n > len
    }

    /// A state that is not Mass Index's own declines the resume (the caller recomputes
    /// in full) instead of panicking: a wrong length, a `from` inside the first window,
    /// a malformed slide, a zero period.
    #[test]
    fn mass_index_resume_declines_a_foreign_state() {
        let (high, low, _) = ohlc(120);
        let st = mass_index_final_state(&high[..80], &low[..80], 25, 0).unwrap();
        assert!(mass_index_resume(&high, &low, 25, 80, &st, &mut Vec::new()).is_some());
        assert!(mass_index_resume(&high, &low, 25, 80, &st[..st.len() - 1], &mut Vec::new()).is_none());
        assert!(mass_index_resume(&high, &low, 25, 10, &st, &mut Vec::new()).is_none());
        assert!(mass_index_resume(&high, &low, 0, 80, &st, &mut Vec::new()).is_none());
        let mut bad = st.clone();
        bad[2 + 2] = 0.5; // the slide's count of non-finite rows is not a whole number
        assert!(mass_index_resume(&high, &low, 25, 80, &bad, &mut Vec::new()).is_none());
    }

    /// Each resume, fed the carried state of a full compute over the head `[0, from)`,
    /// reproduces the tail of a full compute over the whole input — bit-for-bit. This is
    /// the property that makes the append + slice-continuation fast path safe.
    #[test]
    fn resume_is_bit_identical_to_full() {
        let (high, low, close) = ohlc(160);
        // A volume track that rises and falls so NVI's / PVI's up- and down-volume arms
        // both fire across the run.
        let vol: Vec<f64> = (0..160)
            .map(|i| 1000.0 + 300.0 * ((i as f64) * 0.27).sin())
            .collect();

        let pvt_full = pvt(&close, &vol);
        let nvi_full = nvi(&close, &vol);
        let pvi_full = pvi(&close, &vol);
        let efi_full = efi(&close, &vol, 13);
        let tsi_full = tsi(&close, 25, 13);
        let mi_full = mass_index(&high, &low, 25, 0);

        // Every `from` is past the slowest warm-up (tsi 37, mass_index 40).
        for &from in &[41usize, 60, 100, 159] {
            let (c, v) = (&close[..from], &vol[..from]);

            let st = pvt_final_state(c, v).unwrap();
            let mut tail = Vec::new();
            pvt_resume(&close, &vol, from, st.as_slice().try_into().unwrap(), &mut tail);
            assert_bits(&tail, &pvt_full[from..], "pvt");

            let st = nvi_final_state(c, v).unwrap();
            let mut tail = Vec::new();
            nvi_resume(&close, &vol, from, st.as_slice().try_into().unwrap(), &mut tail);
            assert_bits(&tail, &nvi_full[from..], "nvi");

            let st = pvi_final_state(c, v).unwrap();
            let mut tail = Vec::new();
            pvi_resume(&close, &vol, from, st.as_slice().try_into().unwrap(), &mut tail);
            assert_bits(&tail, &pvi_full[from..], "pvi");

            let st = efi_final_state(c, v, 13).unwrap();
            let mut tail = Vec::new();
            efi_resume(&close, &vol, 13, from, st.as_slice().try_into().unwrap(), &mut tail);
            assert_bits(&tail, &efi_full[from..], "efi");

            let st = tsi_final_state(c, 25, 13).unwrap();
            let mut tail = Vec::new();
            tsi_resume(&close, 25, 13, from, st.as_slice().try_into().unwrap(), &mut tail);
            assert_bits(&tail, &tsi_full[from..], "tsi");

            let st = mass_index_final_state(&high[..from], &low[..from], 25, 0).unwrap();
            let mut tail = Vec::new();
            mass_index_resume(&high, &low, 25, from, &st, &mut tail).unwrap();
            assert_bits(
                &tail,
                &mi_full[from..],
                "mass_index",
            );
        }
    }
}
