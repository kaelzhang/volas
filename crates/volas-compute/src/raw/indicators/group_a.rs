//! Group A non-TA-Lib indicators.
//!
//! Pure O(n) kernels, verified against the source-pinned reference oracle
//! (`test/oracle_reference.py`). The recursive members (pvt / nvi / pvi / efi / tsi /
//! mass_index) additionally carry a small `*_final_state` / `*_resume` pair so the
//! directive engine refreshes them on `append` in O(new rows) and continues them
//! bit-exactly past a head-dropping slice (verified by `test/test_group_a_mutation.py`).

use volas_numeric::window::{SlidingQuotientSum, SlidingWideSum, SlidingWideSums};
use crate::missing;
use volas_numeric::scale::Total;
use crate::guard::Slide;
use crate::guard::state_after;
use crate::raw::kernels;
use volas_core::missing::InputFact;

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
    if close.len() != volume.len() { return Vec::new(); }
    pvt_totals(close, volume).0
}

/// PVT's batch pass and its total as of the last row ([`volas_numeric::scale::totals`]).
fn pvt_totals(close: &[f64], volume: &[f64]) -> (Vec<f64>, Total) {
    use volas_numeric::algebra::relative_change_rounded;
    volas_numeric::scale::totals(close.len(), 0.0, false, |i| relative_change_rounded(close[i], close[i - 1]) * volume[i],
        |acc, i| pvt_add(acc, close[i], close[i - 1], volume[i]))
}

/// NVI Negative Volume Index (base 1000): on a down-volume bar `*= close / previous_close`, otherwise held.
/// Source: StockCharts — Negative Volume Index.
pub fn nvi(close: &[f64], volume: &[f64]) -> Vec<f64> {
    volume_index(close, volume, true)
}

/// PVI Positive Volume Index (base 1000): on an up-volume bar `*= close / previous_close`, otherwise held.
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

// The plain pass marks a quotient that loses precision with NaN. Any non-finite
// index then propagates through subsequent updates and is visible at the end.
#[cold]
#[inline(never)]
fn volume_index_wide(close: &[f64], volume: &[f64], on_down: bool) -> Vec<f64> {
    volume_index_pass::<true>(close, volume, on_down)
}

fn volume_index_pass<const RECOVER: bool>(close: &[f64], volume: &[f64], on_down: bool) -> Vec<f64> {
    if close.len() != volume.len() { return Vec::new(); }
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
            index = std::hint::select_unpredictable(triggered, volas_numeric::algebra::checked_ratio_product(c, p, index), index);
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
    let len = close.len();
    if n == 0 || n > len {
        return vec![f64::NAN; len];
    }
    let Some(mut slide) = Slide::<1>::for_unshifted::<S>(origin, len) else {
        return vec![f64::NAN; len];
    };
    let shift = n / 2 + 1;
    let mut out = Vec::with_capacity(len);
    let mut wide = None;
    let mut from = 0;
    while from < len {
        let end = states.next_end(from + 1, len);
        dpo_span(&mut slide, close, n, shift, from..end, &mut wide, &mut out);
        states.record_sized(end - 1, len, DPO_STATE, |out| append_dpo_state(&slide, &mut wide, out));
        from = end;
    }
    out
}

volas_numeric::fma_dispatch! {
fn dpo_span(
    slide: &mut Slide<1>, close: &[f64], n: usize, shift: usize, rows: std::ops::Range<usize>,
    wide: &mut Option<Box<SlidingWideSums<1>>>, out: &mut Vec<f64>,
) {
    // On x86 Vec::extend can outline the row closure outside the FMA build.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    for i in rows {
        out.push(dpo_row(slide, close, n, shift, i, wide));
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    out.extend(rows.map(|i| dpo_row(slide, close, n, shift, i, wide)));
}
}

/// One row of [`dpo`]: the displaced price less the unrounded window mean.
#[inline(always)]
fn dpo_row(
    slide: &mut Slide<1>, close: &[f64], n: usize, shift: usize, row: usize,
    wide: &mut Option<Box<SlidingWideSums<1>>>,
) -> f64 {
    use crate::guard::{Order, Window};
    if wide.is_some() {
        dpo_wide_sum(wide, close, n, row);
    }
    match slide.row_with_recovery(Order::AddDrop, n, row, |j| {
        let x = close[j];
        ([x], !missing::is_missing(x))
    }, |_| {
        let wide = dpo_wide_sum(wide, close, n, row);
        wide.csum_states()
    }) {
        Window::Partial | Window::Bad => f64::NAN,
        Window::Sums([sum]) if row >= shift => {
            let value = close[row - shift];
            volas_numeric::algebra::value_minus_window_mean(value, &sum, n, || {
                if !value.is_finite() {
                    return f64::NAN;
                }
                let wide = dpo_wide_sum(wide, close, n, row);
                volas_numeric::algebra::value_minus_mean(value, wide.sum(0).unwrap(), n)
            })
        }
        Window::Sums(_) => f64::NAN,
    }
}

#[cold]
#[inline(never)]
fn dpo_wide_sum<'a>(
    state: &'a mut Option<Box<SlidingWideSums<1>>>, close: &[f64], period: usize, row: usize,
) -> &'a SlidingWideSums<1> {
    let wide = state.get_or_insert_with(|| Box::new(SlidingWideSums::new(period)));
    wide.step_values(row, |i| dpo_term(close[i]));
    wide
}

fn dpo_term(value: f64) -> [f64; 1] {
    [if value.is_finite() { value } else { 0.0 }]
}

const DPO_WINDOW_STATE: usize = SlidingWideSums::FINITE_CHECKPOINT_WORDS;
const DPO_STATE: usize = Slide::<1>::STATE + DPO_WINDOW_STATE;

fn write_dpo_state(slide: &Slide<1>, wide: &mut Option<Box<SlidingWideSums<1>>>, out: &mut [f64]) {
    let (ordinary, expansion) = out.split_at_mut(Slide::<1>::STATE);
    slide.write_state(ordinary);
    if let Some(wide) = wide {
        wide.write_finite_checkpoint(expansion);
    } else {
        expansion.fill(0.0);
        expansion[0] = -1.0;
    }
}

fn append_dpo_state(slide: &Slide<1>, wide: &mut Option<Box<SlidingWideSums<1>>>, out: &mut Vec<f64>) {
    let at = out.len();
    out.resize(at + DPO_STATE, 0.0);
    write_dpo_state(slide, wide, &mut out[at..]);
}

fn decode_dpo_state(
    period: usize, row: usize, words: &[f64],
) -> Option<(Slide<1>, Option<Box<SlidingWideSums<1>>>)> {
    let (ordinary, expansion) = words.split_at_checked(Slide::<1>::STATE)?;
    if expansion.len() != DPO_WINDOW_STATE {
        return None;
    }
    let slide = Slide::from_state_for(crate::guard::Order::AddDrop, period, ordinary)?;
    let wide = if expansion[0] == -1.0 {
        None
    } else {
        Some(Box::new(SlidingWideSums::from_finite_checkpoint(period, row, expansion)?))
    };
    Some((slide, wide))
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
    if !crate::raw::indicators::same_len(&[high, low, close, volume]) { return Vec::new(); }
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
    states.compose(close.len(), &[&a, &b], 0, |_, _| {});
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
    volas_numeric::algebra::settle(mfv, 0, |i| super::volume::money_flow_volume(high[i], low[i], close[i], volume[i]));
    states.restart();
    super::sum_internal_pass_with_finiteness(mfv, n, origin, states)
}

/// CMF's ratios where a window's sum was not finite ([`cmf_settled`]).
#[cold]
#[inline(never)]
fn cmf_unbounded(bars: [&[f64]; 4], n: usize, sum_mfv: &[f64], sum_vol: &[f64]) -> Vec<f64> {
    let mut wide = None;
    (0..sum_mfv.len()).map(|i| cmf_settled(bars, n, i, sum_mfv[i], sum_vol[i], &mut wide)).collect()
}

/// CMF `Σmfv / Σvolume` of the window ending at `i` from its sums, or — where finite
/// flows or volumes carried a sum past the range — from its unrounded wide sums.
/// A window holding a missing input keeps its IEEE ratio.
#[inline]
fn cmf_settled(
    bars: [&[f64]; 4], n: usize, i: usize, flow: f64, volume: f64,
    wide: &mut Option<(SlidingQuotientSum<false>, SlidingWideSum)>,
) -> f64 {
    let value = flow / volume;
    if flow.is_finite() && volume.is_finite() || n == 0 || i + 1 < n {
        value
    } else {
        cmf_wide(bars, n, i, value, wide)
    }
}

#[cold]
#[inline(never)]
fn cmf_wide(
    [high, low, close, volume]: [&[f64]; 4], n: usize, i: usize, value: f64,
    wide: &mut Option<(SlidingQuotientSum<false>, SlidingWideSum)>,
) -> f64 {
    use volas_numeric::quotient::QuotientSum;
    use volas_numeric::wide::Wide;

    let (flow, total_volume) = wide.get_or_insert_with(|| (SlidingQuotientSum::new(n), SlidingWideSum::new(n)));
    flow.step(i, |j| {
        if missing::any_of(&[high[j], low[j], close[j], volume[j]]) {
            return None;
        }
        let mut term = QuotientSum::default();
        super::volume::add_money_flow_quotient(&mut term, high[j], low[j], close[j], volume[j]);
        Some(term)
    });
    total_volume.step(i, |j| Wide::of(volume[j]));
    flow.divided_by(total_volume.finite_expansion().expect("compact input domain")).unwrap_or(value)
}

/// CHOP Choppiness Index: `100 * log10( sum_n(TR) / (HHV_n(high) - LLV_n(low)) ) / log10(n)`.
/// Source: TradingView — Choppiness Index.
pub fn chop(high: &[f64], low: &[f64], close: &[f64], n: usize, origin: usize) -> Vec<f64> {
    chop_with(high, low, close, n, origin, false)
}

/// CHOP with a remembered bound on the price inputs.
pub fn chop_with(high: &[f64], low: &[f64], close: &[f64], n: usize, origin: usize, bounded: bool) -> Vec<f64> {
    chop_with_fact(high, low, close, n, origin, bounded.then_some(InputFact::Bounded))
}

/// Batch CHOP with any magnitude proof already established by the caller.
#[doc(hidden)]
pub fn chop_with_fact(high: &[f64], low: &[f64], close: &[f64], n: usize, origin: usize, fact: Option<InputFact>) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return Vec::new(); }
    let tr = super::tr_with(high, low, close, fact.is_some_and(|fact| fact != InputFact::NonFinite));
    let mut ratios = super::sum_internal(&tr, n, origin);
    let (hh, ll) = kernels::rolling_max_min(&high[..close.len()], &low[..close.len()], n);
    let denom = (n as f64).log10();
    let first = n.min(ratios.len());
    let ready = &mut ratios[first..];
    let extents = hh[first..].iter().zip(&ll[first..]);
    // In-band prices lie on a 2^-452 grid. A nonzero TR sum is between
    // 2^-452 and 2^465, and a nonzero width is between 2^-452 and 2^401.
    // All nonzero finite quotients are normal.
    if fact == Some(InputFact::WithinBand) {
        for (total, (&high, &low)) in ready.iter_mut().zip(extents) {
            *total = 100.0 * (*total / (high - low)).log10() / denom;
        }
        return ratios;
    }
    // TR starts at row 1. Form and mark quotients in a separate arithmetic
    // pass so the division can vectorize and the ordinary log loop stays plain.
    for (total, (&high, &low)) in ready.iter_mut().zip(extents) {
        let ratio = *total / (high - low);
        // An overflowing width gives a zero quotient (or NaN if the total also
        // overflowed). A subnormal sum can lose precision even for a normal ratio.
        let recover = total.is_infinite()
            | (total.abs() < f64::MIN_POSITIVE)
            | (ratio.abs() < f64::MIN_POSITIVE);
        *total = std::hint::select_unpredictable(recover, f64::INFINITY, ratio);
    }
    if missing::holds_missing(ready) {
        chop_finish_wide([high, low, close], &tr, [&hh, &ll], n, denom, ready);
    } else {
        for ratio in ready {
            *ratio = 100.0 * ratio.log10() / denom;
        }
    }
    ratios
}

#[cold]
#[inline(never)]
fn chop_finish_wide([high, low, close]: [&[f64]; 3], tr: &[f64], [hh, ll]: [&[f64]; 2], n: usize, denom: f64, ratios: &mut [f64]) {
    use volas_numeric::wide::Wide;

    let mut ranges = SlidingWideSum::new(n.max(1));
    let mut fitted = SlidingWideSum::new(n.max(1));
    let scale = volas_numeric::algebra::fit(n.saturating_mul(2));
    for (i, ratio) in (n..).zip(ratios) {
        let log = if ratio.is_infinite() {
            ranges.step(i, |j| Wide::of(tr[j]));
            let plain = ranges.total();
            let total = if plain.is_finite() || plain.value().is_nan() {
                plain
            } else {
                fitted.step(i, |j| Wide::of(super::tr_scaled([high[j], low[j], close[j - 1]], scale)));
                Wide::of(fitted.total().value()) / Wide::of(scale)
            };
            (total / Wide::difference(hh[i], ll[i])).log10()
        } else {
            ratio.log10()
        };
        *ratio = 100.0 * log / denom;
    }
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
    states.compose(close.len(), &stages.iter().collect::<Vec<_>>(), 0, |_, _| {});
    let first = close.len().min(KST_FIRST);
    let mut out = Vec::with_capacity(close.len());
    out.resize(first, f64::NAN);
    out.extend(r1[first..].iter().zip(&r2[first..]).zip(&r3[first..]).zip(&r4[first..])
        .map(|(((&a, &b), &c), &d)| kst_weighted_sum([a, b, c, d])));
    if missing::holds_missing(&out[first..]) {
        volas_numeric::algebra::settle(&mut out, first, |i| kst_value_wide(close, i, [r1[i], r2[i], r3[i], r4[i]]));
    }
    out
}

#[inline(always)]
fn kst_weighted_sum([a, b, c, d]: [f64; 4]) -> f64 {
    a + 2.0 * b + 3.0 * c + 4.0 * d
}

#[cold]
#[inline(never)]
fn kst_value_wide(close: &[f64], row: usize, legs: [f64; 4]) -> f64 {
    if legs.iter().all(|v| v.is_finite()) {
        return volas_numeric::scale::widened(legs, 1, kst_weighted_sum);
    }
    use volas_numeric::quotient::QuotientSum;
    use volas_numeric::wide::Wide;
    let mut sum = QuotientSum::default();
    // A common denominator keeps the weighted legs together until rounding.
    const DIVISOR: usize = 30;
    for (leg, (lag, width)) in KST_LEGS.into_iter().enumerate() {
        let weight = ((leg + 1) * DIVISOR / width) as f64;
        for bar in row + 1 - width..=row {
            super::momentum::add_wide_roc(&mut sum, close, lag, bar, weight);
        }
    }
    sum.divided_by(Wide::of(DIVISOR as f64))
}

mod emv;
pub use emv::*;

mod crsi;
mod efi;
mod mass_index;
mod trends;
mod tsi;
pub use crsi::*;
pub use efi::*;
pub use mass_index::*;
pub use tsi::*;
use trends::{index_advance, pvt_add};

// --- state-carry (append O(new rows) + bit-exact slice continuation) ----------
//
// Each recursive member compresses its whole history into a small fixed state: the
// cumulative line value (pvt / nvi / pvi), the single carried EMA (efi), the four
// nested-EMA stage values (tsi), or the two EMA-cascade stages plus the rolling-sum
// window (mass_index). `*_final_state` captures it after a full compute (returning
// `None` before the indicator seeds, so the caller keeps the correct full-recompute
// fallback); `*_resume` continues over only the new rows `[from, n)`, reading nothing
// before `from`, with arithmetic bit-identical to each kernel's steady-state loop.

/// `[pvt (Total words), prev_close]` after a full [`pvt`] — the seed a [`pvt_resume`] needs. `None` for
/// an empty series.
pub fn pvt_final_state(close: &[f64], volume: &[f64]) -> Option<Vec<f64>> {
    if close.len() != volume.len() { return None; }
    let n = close.len();
    if n == 0 {
        return None;
    }
    Some(pvt_totals(close, volume).1.state_with(&[close[n - 1]]))
}

fn pvt_decode<const COMPLETE: bool>(state: &[f64]) -> Option<(Total, f64)> {
    if state.len() != Total::WORDS + 1 { return None; }
    let acc = Total::from_upper_state_in::<false>(state)?;
    let prev = state[Total::WORDS];
    if COMPLETE && !prev.is_finite() { return None; }
    Some((acc, prev))
}

fn volume_index_decode<const COMPLETE: bool>(state: &[f64]) -> Option<[f64; 3]> {
    let &[val, prev_c, prev_v] = state else { return None };
    if COMPLETE && (!prev_c.is_finite() || !prev_v.is_finite()) { return None; }
    Some([val, prev_c, prev_v])
}

/// Resume [`pvt`] from `[pvt_{from-1}, close_{from-1}]` over `[from, n)`, bit-identical to a
/// full recompute. Reads only `close[from..]` / `volume[from..]` plus the carried prev close.
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn pvt_resume(
    close: &[f64],
    volume: &[f64],
    from: usize,
    state: &[f64; Total::WORDS + 1],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if from == 0 || from > close.len() || volume.len() != close.len() { return None; }
    let (mut acc, mut prev) = pvt_decode::<false>(state)?;
    out.reserve(close.len().saturating_sub(from));
    for i in from..close.len() {
        pvt_add(&mut acc, close[i], prev, volume[i]);
        out.push(acc.value());
        prev = close[i];
    }
    Some(acc.state_with(&[prev]))
}

/// `[index, prev_close, prev_volume]` after a full [`volume_index`]. `None` for an empty
/// series. `on_down` selects the NVI (volume-falling) variant, matching the kernel.
fn volume_index_final_state<const ON_DOWN: bool>(close: &[f64], volume: &[f64]) -> Option<Vec<f64>> {
    if close.len() != volume.len() { return None; }
    let (&first_close, close) = close.split_first()?;
    let (&first_volume, volume) = volume.split_first()?;
    let mut val = 1000.0; // BASE
    let (mut prev_c, mut prev_v) = (first_close, first_volume);
    for (&c, &v) in close.iter().zip(volume) {
        let triggered = if ON_DOWN { v < prev_v } else { v > prev_v };
        if triggered {
            val = index_advance(val, c, prev_c);
        }
        prev_c = c;
        prev_v = v;
    }
    Some(vec![val, prev_c, prev_v])
}

/// Resume [`volume_index`] from `[index_{from-1}, close_{from-1}, volume_{from-1}]` over
/// `[from, n)`, bit-identical to a full recompute.
fn volume_index_resume<const ON_DOWN: bool>(
    close: &[f64],
    volume: &[f64],
    from: usize,
    state: &[f64; 3],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if from == 0 || from > close.len() || close.len() != volume.len() { return None; }
    let [mut val, mut prev_c, mut prev_v] = volume_index_decode::<false>(state)?;
    out.extend(close[from..].iter().zip(&volume[from..]).map(|(&c, &v)| {
        let triggered = if ON_DOWN { v < prev_v } else { v > prev_v };
        if triggered {
            val = index_advance(val, c, prev_c);
        }
        prev_c = c;
        prev_v = v;
        val
    }));
    Some(vec![val, prev_c, prev_v])
}

/// `[nvi, prev_close, prev_volume]` after a full [`nvi`].
pub fn nvi_final_state(close: &[f64], volume: &[f64]) -> Option<Vec<f64>> {
    volume_index_final_state::<true>(close, volume)
}

/// Resume [`nvi`]; see [`volume_index_resume`].
/// Appends rows `[from, n)` to `out` and returns the carried state.
/// Returns `None` without changing `out` if the input extents or periods are invalid.
pub fn nvi_resume(
    close: &[f64],
    volume: &[f64],
    from: usize,
    state: &[f64; 3],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    volume_index_resume::<true>(close, volume, from, state, out)
}

/// `[pvi, prev_close, prev_volume]` after a full [`pvi`].
pub fn pvi_final_state(close: &[f64], volume: &[f64]) -> Option<Vec<f64>> {
    volume_index_final_state::<false>(close, volume)
}

/// Resume [`pvi`]; see [`volume_index_resume`].
/// Appends rows `[from, n)` to `out` and returns the carried state.
/// Returns `None` without changing `out` if the input extents or periods are invalid.
pub fn pvi_resume(
    close: &[f64],
    volume: &[f64],
    from: usize,
    state: &[f64; 3],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    volume_index_resume::<false>(close, volume, from, state, out)
}


/// Scalar single-row twin of [`pvt_resume`]: PVT at `row` from
/// `[acc_{row-1}, scale_lo, scale_hi, close_{row-1}]`, the state as of `row` written into `next` (same
/// length), zero-alloc, bit-identical to one loop iteration.
pub fn pvt_resume_one(
    close: &[f64],
    volume: &[f64],
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if row == 0 || next.len() != Total::WORDS + 1 || row >= close.len() || close.len() != volume.len() {
        return None;
    }
    let (mut acc, prev) = pvt_decode::<false>(state)?;
    pvt_add(&mut acc, close[row], prev, volume[row]);
    acc.write_state_with(&[close[row]], next);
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
    if row == 0 || next.len() != 3 || row >= close.len() || close.len() != volume.len() {
        return None;
    }
    let [val, prev_c, prev_v] = volume_index_decode::<false>(state)?;
    let triggered = if on_down { volume[row] < prev_v } else { volume[row] > prev_v };
    let val = if triggered { index_advance(val, close[row], prev_c) } else { val };
    next.copy_from_slice(&[val, close[row], volume[row]]);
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
    if n == 0 { return None; }
    if !crate::raw::indicators::same_len(&[high, low, close, volume]) { return None; }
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
    if !crate::raw::indicators::same_len(&[high, low, close, volume]) { return None; }
    const S: usize = super::SUM_STATE;
    if row >= close.len() || state.len() != 2 * S || next.len() != 2 * S {
        return None;
    }
    let mut staged = [0.0; 2 * S];
    let (n_mfv, n_vol) = staged.split_at_mut(S);
    let flow = super::sum_internal_row(n, row, |j| mfv(high, low, close, volume, j), &state[..S], n_mfv)?;
    let vol = super::sum_row(n, row, |j| volume[j], &state[S..], n_vol)?;
    next.copy_from_slice(&staged);
    Some(cmf_settled([high, low, close, volume], n, row, flow, vol, &mut None))
}

/// [`dpo`]'s state after the rows of `close`.
pub fn dpo_state(close: &[f64], n: usize, origin: usize) -> Option<Vec<f64>> {
    if n == 0 || !crate::guard::origin_in_range(origin, close.len()) {
        return None;
    }
    if n <= close.len() {
        let mut states = crate::pass::States::default();
        dpo_pass(close, n, origin, &mut states);
        return states.after;
    }
    let mut slide = Slide::at(origin);
    for (i, &x) in close.iter().enumerate() {
        slide.row(crate::guard::Order::AddDrop, n, i, |_| ([x], x.is_finite()));
    }
    let mut state = Vec::new();
    append_dpo_state(&slide, &mut None, &mut state);
    Some(state)
}

volas_numeric::fma_dispatch! {
/// One row of [`dpo`] at `row`, from `state` into `next`.
pub fn dpo_step(close: &[f64], n: usize, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    if row >= close.len() || next.len() != DPO_STATE {
        return None;
    }
    let (slide, mut wide) = decode_dpo_state(n, row, state)?;
    let mut slide = slide.counting(crate::guard::Order::AddDrop, n, row, |j| !missing::is_missing(close[j]))?;
    let value = dpo_row(&mut slide, close, n, n / 2 + 1, row, &mut wide);
    write_dpo_state(&slide, &mut wide, next);
    Some(value)
}
}

/// KST's four `(rate-of-change period, SMA period)` pairs.
const KST_LEGS: [(usize, usize); 4] = [(10, 10), (15, 10), (20, 10), (30, 15)];
const KST_FIRST: usize = KST_LEGS[3].0 + KST_LEGS[3].1 - 1;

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

volas_numeric::fma_dispatch! {
/// One row of [`kst`] at `row`, from `state` into `next`.
pub fn kst_step(close: &[f64], row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    const S: usize = kernels::SMA_STATE;
    if row >= close.len() || state.len() != 4 * S || next.len() != 4 * S {
        return None;
    }
    let mut staged = [0.0; 4 * S];
    let mut r = [0.0; 4];
    for (k, (roc, sma)) in KST_LEGS.into_iter().enumerate() {
        let (s, n) = (&state[k * S..(k + 1) * S], &mut staged[k * S..(k + 1) * S]);
        r[k] = kernels::sma_internal_step(sma, row, |j| kst_roc(close, roc, j), s, n)?;
    }
    next.copy_from_slice(&staged);
    let value = kst_weighted_sum(r);
    Some(if value.is_finite() || row < KST_FIRST { value } else { kst_value_wide(close, row, r) })
}
}

#[doc(hidden)]
pub fn pvt_state_admits(state: &[f64]) -> bool { pvt_decode::<true>(state).is_some() }
#[doc(hidden)]
pub fn volume_index_state_admits(state: &[f64]) -> bool { volume_index_decode::<true>(state).is_some() }
#[doc(hidden)]
pub fn cmf_state_admits(n: usize, state: &[f64]) -> bool {
    state.len() == 2 * super::SUM_STATE
        && state
            .chunks_exact(super::SUM_STATE)
            .all(|w| Slide::<1>::from_state_for(crate::guard::Order::AddReadDrop, n, w).is_some())
}
#[doc(hidden)]
pub fn dpo_state_admits(n: usize, state: &[f64]) -> bool {
    decode_dpo_state(n, 0, state).is_some()
}
#[doc(hidden)]
pub fn kst_state_admits(state: &[f64]) -> bool {
    state.len() == 4 * kernels::SMA_STATE
        && state
            .chunks_exact(kernels::SMA_STATE)
            .zip(KST_LEGS)
            .all(|(w, (_, sma))| Slide::<1>::from_state_for(crate::guard::Order::AddDrop, sma, w).is_some())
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
        bad[volas_numeric::scale::ScaledState::<2>::WORDS + 2] = 0.5; // the slide's count of non-finite rows is not a whole number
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
            nvi_resume(&close, &vol, from, st.as_slice().try_into().unwrap(), &mut tail).unwrap();
            assert_bits(&tail, &nvi_full[from..], "nvi");

            let st = pvi_final_state(c, v).unwrap();
            let mut tail = Vec::new();
            pvi_resume(&close, &vol, from, st.as_slice().try_into().unwrap(), &mut tail).unwrap();
            assert_bits(&tail, &pvi_full[from..], "pvi");

            let st = efi_final_state(c, v, 13).unwrap();
            let mut tail = Vec::new();
            efi_resume(&close, &vol, 13, from, st.as_slice().try_into().unwrap(), &mut tail).unwrap();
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
