//! Group A non-TA-Lib indicators.
//!
//! Pure O(n) kernels, verified against the source-pinned reference oracle
//! (`test/oracle_reference.py`). The recursive members (pvt / nvi / pvi / efi / tsi /
//! mass_index) additionally carry a small `*_final_state` / `*_resume` pair so the
//! directive engine refreshes them on `append` in O(new rows) and continues them
//! bit-exactly past a head-dropping slice (verified by `test/test_group_a_mutation.py`).

use volas_numeric::window::{SlidingWideSum, SlidingWideSums};
use crate::missing;
use volas_numeric::scale::Total;
use volas_numeric::wide::Wide;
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
    volas_numeric::scale::totals(close.len(), 0.0, false, |i| pvt_term(close[i], close[i - 1], volume[i], 1.0),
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
    if close.len() != volume.len() || close.is_empty() {
        return Vec::new();
    }
    let mut state = VolumeIndex::seed(close[0], volume[0]);
    let mut out = Vec::with_capacity(close.len());
    out.push(state.index.value());
    out.extend(close[1..].iter().zip(&volume[1..]).map(|(&c, &v)| state.step(c, v, on_down)));
    out
}

struct VolumeIndex {
    index: Wide,
    close: f64,
    volume: f64,
}

impl VolumeIndex {
    fn seed(close: f64, volume: f64) -> Self {
        Self { index: Wide::of(1000.0), close, volume }
    }

    fn step(&mut self, close: f64, volume: f64, on_down: bool) -> f64 {
        if (on_down && volume < self.volume) || (!on_down && volume > self.volume) {
            self.index = index_advance(self.index, close, self.close);
        }
        self.close = close;
        self.volume = volume;
        self.index.value()
    }

    fn words(&self) -> [f64; 5] {
        let [significand, lo, hi] = self.index.state_words();
        [significand, lo, hi, self.close, self.volume]
    }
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
            let mut exact = || {
                if !value.is_finite() {
                    return f64::NAN;
                }
                let wide = dpo_wide_sum(wide, close, n, row);
                volas_numeric::algebra::value_minus_mean(value, wide.sum(0).unwrap(), n)
            };
            if value.abs() <= f64::MIN_POSITIVE && sum.value() != 0.0
                && sum.value().abs() / n as f64 <= f64::MIN_POSITIVE
            {
                return exact();
            }
            volas_numeric::algebra::value_minus_window_mean(value, &sum, n, exact)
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
    if !crate::missing::same_len(&[high, low, close, volume]) { return Vec::new(); }
    let bars = [high, low, close, volume];
    let rows = close.len();
    let live = states.resident_bytes();
    let Some(mut flow) = crate::pass::scratch::<f64>(states, rows, live) else { return Vec::new(); };
    let flow_bytes = flow.capacity() as u128 * 8;
    let workspace = states.workspace();
    let term_scratch = std::cell::OnceCell::new();
    let term_budget = || crate::window::scratch::lazy_sum_recovery(&term_scratch, rows, workspace.as_ref(), live + flow_bytes);
    for row in 0..rows {
        match mfv_in(bars, row, term_budget) {
            Ok(value) => flow.push(value),
            Err(error) => {
                states.allocation_failed(error);
                return Vec::new();
            }
        }
    }
    let mut b = states.with_resident(live + flow_bytes, |states| states.child());
    let (sum_vol, volume_finite) = super::sum_source_pass_with_finiteness(volume, n, origin, &mut b);
    if sum_vol.len() != rows { states.adopt_errors(&[&b]); return Vec::new(); }
    let volume_bytes = sum_vol.capacity() as u128 * 8;
    let mut a = states.with_resident(live + flow_bytes + volume_bytes.max(b.resident_bytes()), |states| states.child());
    let (mut sum_mfv, flow_finite) = super::sum_internal_pass_with_finiteness(&flow, n, origin, &mut a);
    drop(flow);
    if sum_mfv.len() != rows { states.adopt_errors(&[&a, &b]); return Vec::new(); }
    let captured = std::cell::Cell::new((0, 0));
    states.compose(close.len(), &[&a, &b], 1, |end, out| {
        let (scanned, mut horizon) = captured.get();
        // Composition visits available marks and terminals in row order.
        for row in scanned..end {
            horizon = cmf_recovery_horizon(bars, n, row, horizon);
        }
        captured.set((end, horizon));
        out.push(horizon as f64);
    });
    drop((a, b));
    let live = sum_mfv.capacity() as u128 * 8 + volume_bytes + states.resident_bytes();
    let mut wide = None;
    let mut horizon = 0;
    for (i, (flow, vol)) in sum_mfv.iter_mut().zip(sum_vol).enumerate() {
        horizon = cmf_recovery_horizon(bars, n, i, horizon);
        let value = *flow / vol;
        *flow = if n > 0 && i + 1 >= n && (horizon != 0
            || (!volume_finite && vol.is_infinite())
            || (!flow_finite && flow.is_infinite()))
        {
            match cmf_wide(bars, n, i, value, &mut wide, workspace.as_ref(), live) {
                Ok(value) => value,
                Err(error) => {
                    states.allocation_failed(error);
                    return Vec::new();
                }
            }
        } else {
            value
        };
    }
    sum_mfv
}

/// Money-flow terms, volume sums and the flow sums reused as the output.
#[doc(hidden)]
pub fn cmf_workset(rows: usize) -> crate::raw::KernelWorkset {
    crate::raw::KernelWorkset::with_scratch::<f64>(rows, rows.saturating_mul(2))
}

/// At the kernel peak, the result and two scratch columns coexist with both
/// component snapshots and the initial parent arena. Composition drops the
/// money-flow terms before the parent arena reaches its final capacity.
#[doc(hidden)]
pub fn cmf_capture_layout(rows: usize, marks: usize) -> crate::pass::KernelCaptureLayout {
    use crate::pass::{KernelCaptureLayout, KernelPoints};
    let workset = cmf_workset(rows);
    let (arena, composition) = KernelPoints::reserved_capture_bytes(marks, CMF_STATE_WORDS);
    let (child_arena, child_growth) = crate::pass::capture_arena_bytes(marks, super::SUM_STATE);
    let word = size_of::<f64>() as u128;
    let mark_copies = 2 * marks as u128 * size_of::<usize>() as u128;
    let child_endpoints = 4 * super::SUM_STATE as u128 * word;
    let parent_endpoints = 2 * CMF_STATE_WORDS as u128 * word;
    let children = child_arena + child_growth + child_endpoints + mark_copies;
    let before_compose = workset.peak_bytes + children + arena;
    let composing = 2 * workset.retained_bytes + children + composition + parent_endpoints
        + 2 * size_of::<crate::pass::KernelCursor<'_>>() as u128;
    KernelCaptureLayout {
        kernel_words: CMF_STATE_WORDS,
        retained_bytes: workset.retained_bytes + arena + parent_endpoints,
        peak_bytes: before_compose.max(composing),
    }
}

#[inline]
fn cmf_recovery_horizon(bars: [&[f64]; 4], n: usize, row: usize, previous: usize) -> usize {
    #[cfg(test)]
    volas_numeric::exact::work::count_statistic_work(1);
    if super::volume::money_flow_needs_recovery(bars.map(|column| column[row])) {
        n
    } else {
        previous.saturating_sub(1)
    }
}

#[cold]
#[inline(never)]
fn cmf_wide(
    [high, low, close, volume]: [&[f64]; 4], n: usize, i: usize, value: f64,
    wide: &mut Option<(crate::window::scratch::QuotientRecovery<false>, SlidingWideSum)>,
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>, live: u128,
) -> volas_core::Result<f64> {
    use crate::window::scratch::{QuotientRecovery, recovery_capacity};
    use volas_numeric::quotient::QuotientSum;
    use volas_numeric::wide::Wide;

    let failure = || volas_core::VolasError::Memory("cannot reserve money flow recovery".into());
    let ring_bytes = SlidingWideSum::compact_storage(n).ok_or_else(failure)?;
    let limit = recovery_capacity(workspace, live + ring_bytes as u128, n, "money flow recovery")?;
    if wide.is_none() {
        let ring = SlidingWideSum::try_new(n, ring_bytes).map_err(|_| failure())?;
        *wide = Some((QuotientRecovery::new(n), ring));
    }
    let (flow, total_volume) = wide.as_mut().expect("admitted recovery workspaces");
    flow.budget.set_limit(limit).map_err(|_| failure())?;
    flow.sum.try_step_in(i, &flow.budget, |j| {
        let [h, l, c, v] = [high[j], low[j], close[j], volume[j]];
        if missing::any_of(&[h, l, c, v]) {
            return Ok(None);
        }
        let mut term = QuotientSum::default();
        if h > l && v != 0.0 {
            let location = super::volume::exact_flow_location(h, l, c);
            super::volume::add_money_flow_quotient_in(&mut term, location, h, l, v, &flow.budget)?;
        }
        Ok(Some(term))
    }).map_err(|_| failure())?;
    total_volume.try_step(i, |j| Wide::of(volume[j])).map_err(|_| failure())?;
    let divisor = total_volume.finite_expansion().expect("compact input domain");
    Ok(flow.sum.try_divided_by_in(divisor, &flow.budget).map_err(|_| failure())?.unwrap_or(value))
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
    if !crate::missing::same_len(&[high, low, close]) { return Vec::new(); }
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
    let rows = close.len();
    let Some(slide) = Slide::<1>::for_unshifted::<S>(origin, rows) else {
        return states.output(rows, f64::NAN).unwrap_or_default();
    };
    let mut previous = [0.0; KST_STATE_WORDS];
    for stage in previous.chunks_exact_mut(kernels::SMA_STATE) { slide.write_state(stage); }
    crate::raw::working_set::row_pass(rows, states, &mut previous, &mut [0.0; KST_STATE_WORDS], 0, |row, prev, next| {
        if complete {
            kst_row::<true>(close, row, prev, next)
        } else {
            kst_row::<false>(close, row, prev, next)
        }
    })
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
use trends::{index_advance, pvt_add, pvt_term};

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

fn volume_index_decode<const COMPLETE: bool>(state: &[f64]) -> Option<VolumeIndex> {
    let &[significand, lo, hi, close, volume] = state else { return None };
    if COMPLETE && (!close.is_finite() || !volume.is_finite()) { return None; }
    let index = Wide::from_state_words([significand, lo, hi])?;
    Some(VolumeIndex { index, close, volume })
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

/// Capture the wide index and prior inputs after the last row.
fn volume_index_final_state<const ON_DOWN: bool>(close: &[f64], volume: &[f64]) -> Option<Vec<f64>> {
    if close.len() != volume.len() { return None; }
    let (&first_close, close) = close.split_first()?;
    let (&first_volume, volume) = volume.split_first()?;
    let mut state = VolumeIndex::seed(first_close, first_volume);
    for (&c, &v) in close.iter().zip(volume) {
        state.step(c, v, ON_DOWN);
    }
    Some(state.words().to_vec())
}

fn volume_index_resume<const ON_DOWN: bool>(
    close: &[f64],
    volume: &[f64],
    from: usize,
    state: &[f64; 5],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if from == 0 || from > close.len() || close.len() != volume.len() { return None; }
    let mut state = volume_index_decode::<false>(state)?;
    out.extend(close[from..].iter().zip(&volume[from..]).map(|(&c, &v)| state.step(c, v, ON_DOWN)));
    Some(state.words().to_vec())
}

/// The wide index and prior inputs after a full [`nvi`].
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
    state: &[f64; 5],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    volume_index_resume::<true>(close, volume, from, state, out)
}

/// The wide index and prior inputs after a full [`pvi`].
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
    state: &[f64; 5],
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
    if row == 0 || next.len() != 5 || row >= close.len() || close.len() != volume.len() {
        return None;
    }
    let mut state = volume_index_decode::<false>(state)?;
    let result = state.step(close[row], volume[row], on_down);
    next.copy_from_slice(&state.words());
    Some(result)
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
fn mfv_in<'a>(
    bars: [&[f64]; 4], row: usize, budget: impl FnOnce() -> volas_core::Result<&'a volas_numeric::SpillBudget>,
) -> volas_core::Result<f64> {
    #[cfg(test)]
    volas_numeric::exact::work::count_statistic_work(1);
    super::volume::money_flow_volume_in(bars.map(|column| column[row]), budget)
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
    if !crate::missing::same_len(&[high, low, close, volume]) { return None; }
    let mut initial = Slide::<1>::initial(origin).repeat(2);
    initial.push(0.0);
    state_after(initial, close.len(), |row, prev, next| {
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
    cmf_step_in(high, low, close, volume, n, row, state, next, None, 0).ok().flatten()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cmf_step_in(
    high: &[f64], low: &[f64], close: &[f64], volume: &[f64], n: usize, row: usize,
    state: &[f64], next: &mut [f64], workspace: Option<&volas_core::materialization::AdmittedWorkspace>, resident: u128,
) -> volas_core::Result<Option<f64>> {
    if !crate::missing::same_len(&[high, low, close, volume]) { return Ok(None); }
    const S: usize = super::SUM_STATE;
    if row >= close.len() || state.len() != CMF_STATE_WORDS || next.len() != CMF_STATE_WORDS {
        return Ok(None);
    }
    let Some(previous) = crate::guard::decode_state_count(state[2 * S]).filter(|&horizon| horizon <= n) else {
        return Ok(None);
    };
    let mut staged = [0.0; CMF_STATE_WORDS];
    let (n_mfv, n_vol) = staged[..2 * S].split_at_mut(S);
    let bars = [high, low, close, volume];
    let scratch = std::cell::OnceCell::new();
    let budget = || crate::window::scratch::lazy_sum_recovery(&scratch, n, workspace, resident);
    let Some(flow) = super::math_ops::try_sum_row_with_terms::<true>(
        n, row, |j| mfv_in(bars, j, budget), &state[..S], n_mfv, budget,
    )? else { return Ok(None); };
    let Some(vol) = super::try_sum_row_in::<false>(n, row, |j| {
        #[cfg(test)]
        volas_numeric::exact::work::count_statistic_work(1);
        volume[j]
    }, &state[S..2 * S], n_vol, workspace, resident)? else { return Ok(None); };
    let value = flow / vol;
    let horizon = cmf_recovery_horizon(bars, n, row, previous);
    staged[2 * S] = horizon as f64;
    let recover = n > 0 && row + 1 >= n && (flow.is_infinite() || vol.is_infinite() || horizon != 0);
    let value = if recover { cmf_wide(bars, n, row, value, &mut None, workspace, resident)? } else { value };
    next.copy_from_slice(&staged);
    Ok(Some(value))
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

/// [`kst`]'s state after the rows of `close`: its four SMAs'.
pub fn kst_state(close: &[f64], origin: usize) -> Option<Vec<f64>> {
    state_after(Slide::<1>::initial(origin).repeat(4), close.len(), |row, prev, next| {
        kst_step(close, row, prev, next)
    })
}

/// One row of [`kst`] at `row`, from `state` into `next`.
pub fn kst_step(close: &[f64], row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    kst_row::<false>(close, row, state, next)
}

#[doc(hidden)]
pub const KST_STATE_WORDS: usize = 4 * kernels::SMA_STATE;

volas_numeric::fma_dispatch! {
#[inline]
fn kst_row[const COMPLETE: bool]::[COMPLETE](close: &[f64], row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    const S: usize = kernels::SMA_STATE;
    if row >= close.len() || state.len() != 4 * S || next.len() != 4 * S {
        return None;
    }
    let mut staged = [0.0; 4 * S];
    let mut r = [0.0; 4];
    for (k, (roc, sma)) in KST_LEGS.into_iter().enumerate() {
        let (s, n) = (&state[k * S..(k + 1) * S], &mut staged[k * S..(k + 1) * S]);
        r[k] = kernels::sma_internal_step(sma, row, |j| super::momentum::unguarded_roc::<COMPLETE>(close, roc, j), s, n)?;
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
pub const CMF_STATE_WORDS: usize = 2 * super::SUM_STATE + 1;

#[doc(hidden)]
pub fn cmf_state_admits(n: usize, state: &[f64]) -> bool {
    state.len() == CMF_STATE_WORDS
        && crate::guard::decode_state_count(state[CMF_STATE_WORDS - 1]).is_some_and(|horizon| horizon <= n)
        && state[..CMF_STATE_WORDS - 1]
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
