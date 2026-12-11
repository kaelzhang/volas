//! Group A non-TA-Lib indicators.
//!
//! Pure O(n) kernels, verified against the source-pinned reference oracle
//! (`test/oracle_reference.py`). The recursive members (pvt / nvi / pvi / efi / tsi /
//! mass_index) additionally carry a small `*_final_state` / `*_resume` pair so the
//! directive engine refreshes them on `append` in O(new rows) and continues them
//! bit-exactly past a head-dropping slice (verified by `test/test_group_a_mutation.py`).

use crate::guard::Slide;
use crate::missing;
use crate::raw::kernels;
#[cfg(test)]
use volas_numeric::scale::Total;
use volas_numeric::window::{SlidingWideSum, SlidingWideSums};
mod choppiness;
pub(crate) use choppiness::chop_with_workspace;

/// PSY (心理线): `100 * mean(up, n)`, where `up[i] = 1` when `close[i] > close[i-1]`. The
/// first bar has no prior close, so no flag: the first full window of `n` flags ends at
/// bar `n` (NaN before), and each value reads its `n + 1` closes only.
/// Source: Eastmoney 心理线. Row 0 is at absolute position `origin`.
#[cfg(test)]
pub fn psy(close: &[f64], n: usize, origin: usize) -> Vec<f64> {
    psy_with(close, n, origin, false)
}

/// PSY using the caller's remembered all-finite input fact.
#[cfg(test)]
pub fn psy_with(close: &[f64], n: usize, origin: usize, complete: bool) -> Vec<f64> {
    let up = missing::map_terms(close.len(), 1, complete, |i| [close[i], close[i - 1]], |_, [c, p]| psy_value(c, p));
    let mut out = kernels::sma(&up, n, origin);
    for x in &mut out { *x *= 100.0; }
    out
}

/// Fallible workspace-admitted version of [`psy_with`].
pub(crate) fn psy_with_workspace(
    close: &[f64], n: usize, origin: usize, complete: bool,
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    let up = missing::map_terms_in(
        close.len(), 1, complete, workspace, 0,
        |i| [close[i], close[i - 1]], |_, [c, p]| psy_value(c, p),
    )?;
    let up_live = up.capacity() as u128 * size_of::<f64>() as u128;
    let mut out = crate::pass::ValueSink::run(workspace.map(|w| w.with_resident(up_live)), |sink| {
        Ok(kernels::sma_pass(&up, n, origin, sink))
    })?;
    for x in &mut out { *x *= 100.0; }
    Ok(out)
}

/// PSY's rising flag; the batch admission pass owns its original-input check.
#[inline(always)]
fn psy_value(current: f64, prior: f64) -> f64 { f64::from(current > prior) }

/// PVT Price Volume Trend (cumulative): `PVT_i = PVT_{i-1} + (C_i - C_{i-1}) / C_{i-1} * V_i`,
/// with `PVT_0 = 0`.
/// Source: StockCharts / Investopedia — Price Volume Trend.
#[cfg(test)]
pub fn pvt(close: &[f64], volume: &[f64]) -> Vec<f64> {
    if close.len() != volume.len() { return Vec::new(); }
    let n = close.len();
    let mut out = Vec::with_capacity(n);
    if n == 0 { return out; }
    let mut acc = Total::of(0.0);
    out.push(0.0);
    for i in 1..n {
        pvt_add(&mut acc, close[i], close[i - 1], volume[i]);
        out.push(acc.value());
    }
    out
}

/// DPO Detrended Price Oscillator: `Price[(n/2 + 1) ago] - SMA_n`.
/// Source: StockCharts — Detrended Price Oscillator (displaced form).
#[cfg(test)]
pub fn dpo(close: &[f64], n: usize, origin: usize) -> Vec<f64> {
    dpo_pass(close, n, origin, &mut ())
}

/// Batch computation with terminal-state publication.
#[cfg(test)]
pub fn dpo_pass<S: crate::pass::StateSink>(close: &[f64], n: usize, origin: usize, states: &mut S) -> Vec<f64> {
    let len = close.len();
    if n == 0 || n > len {
        return states.output(len, f64::NAN).unwrap_or_default();
    }
    let Some(mut slide) = Slide::<1>::for_unshifted::<S>(origin, len) else {
        return states.output(len, f64::NAN).unwrap_or_default();
    };
    let Some(mut out) = crate::pass::scratch::<f64>(states, len, 0) else { return Vec::new(); };
    let live = crate::pass::output_resident(states, &out);
    let workspace = states.workspace();
    let spill = match crate::admission::admit_wide_spill(n, workspace.as_ref(), live, "detrended price recovery") {
        Ok(budget) => budget,
        Err(error) => { states.allocation_failed(error); return Vec::new(); }
    };
    let shift = n / 2 + 1;
    let mut wide = None;
    let mut from = 0;
    while from < len {
        let end = states.next_end(from + 1, len);
        if dpo_span(&mut slide, close, n, shift, from..end, &mut wide, Some(&spill), &mut out).is_err() {
            states.allocation_failed(volas_core::VolasError::Memory("cannot reserve detrended price recovery".into()));
            return Vec::new();
        }
        states.record_sized(end - 1, len, DPO_STATE, |out| {
            append_dpo_state(&slide, &mut wide, out)
        });
        from = end;
    }
    out
}

volas_numeric::fma_dispatch! {
#[allow(clippy::too_many_arguments)]
fn dpo_span['b](
    slide: &mut Slide<1>, close: &[f64], n: usize, shift: usize, rows: std::ops::Range<usize>,
    wide: &mut Option<Box<SlidingWideSums<'b, 1>>>, budget: Option<&'b volas_numeric::SpillBudget>,
    out: &mut Vec<f64>,
) -> Result<(), volas_numeric::SpillExhausted> {
    for i in rows {
        out.push(dpo_row(slide, close, n, shift, i, wide, budget)?);
    }
    Ok(())
}
}

/// One row of [`dpo`]: the displaced price less the unrounded window mean.
#[inline(always)]
#[allow(dead_code)]
fn dpo_row<'b>(
    slide: &mut Slide<1>, close: &[f64], n: usize, shift: usize, row: usize,
    wide: &mut Option<Box<SlidingWideSums<'b, 1>>>, budget: Option<&'b volas_numeric::SpillBudget>,
) -> Result<f64, volas_numeric::SpillExhausted> {
    use crate::guard::{Order, Window};
    if wide.is_some() {
        dpo_wide_sum(wide, close, n, row, budget)?;
    }
    let failed = std::cell::Cell::new(false);
    let window = slide.row_with_recovery(Order::AddDrop, n, row, |j| {
        let x = close[j];
        ([x], x.is_finite())
    }, |_| match dpo_wide_sum(wide, close, n, row, budget).and_then(SlidingWideSums::try_csum_states) {
            Ok(sums) => sums,
            Err(_) => { failed.set(true); [volas_numeric::exact::Csum::default(); 1] }
        },
    );
    if failed.get() { return Err(volas_numeric::SpillExhausted); }
    match window {
        Window::Partial | Window::Bad => Ok(f64::NAN),
        Window::Sums([sum]) if row >= shift => {
            let value = close[row - shift];
            let exact_failed = std::cell::Cell::new(false);
            let mut exact = || {
                if !value.is_finite() { return f64::NAN; }
                match dpo_wide_sum(wide, close, n, row, budget).and_then(|wide| {
                    volas_numeric::algebra::try_value_minus_mean(value, wide.sum(0).unwrap(), n)
                }) {
                    Ok(v) => v,
                    Err(_) => { exact_failed.set(true); f64::NAN }
                }
            };
            let result = if value.abs() <= f64::MIN_POSITIVE && sum.value() != 0.0
                && sum.value().abs() / n as f64 <= f64::MIN_POSITIVE
            {
                exact()
            } else {
                volas_numeric::algebra::value_minus_window_mean(value, &sum, n, exact)
            };
            if exact_failed.get() { Err(volas_numeric::SpillExhausted) } else { Ok(result) }
        }
        Window::Sums(_) => Ok(f64::NAN),
    }
}

#[cold]
#[inline(never)]
#[allow(dead_code)]
fn dpo_wide_sum<'a, 'b>(
    state: &'a mut Option<Box<SlidingWideSums<'b, 1>>>, close: &[f64], period: usize, row: usize,
    budget: Option<&'b volas_numeric::SpillBudget>,
) -> Result<&'a SlidingWideSums<'b, 1>, volas_numeric::SpillExhausted> {
    let wide = state.get_or_insert_with(|| Box::new(SlidingWideSums::with_budget(period, budget)));
    wide.try_step_values(row, |i| dpo_term(close[i]))?;
    Ok(wide)
}

#[allow(dead_code)]
fn dpo_term(value: f64) -> [f64; 1] {
    [if value.is_finite() { value } else { 0.0 }]
}

#[cfg(test)]
const DPO_WINDOW_STATE: usize = SlidingWideSums::FINITE_CHECKPOINT_WORDS;
#[cfg(test)]
const DPO_STATE: usize = Slide::<1>::STATE + DPO_WINDOW_STATE;

#[cfg(test)]
fn write_dpo_state(slide: &Slide<1>, wide: &mut Option<Box<SlidingWideSums<'_, 1>>>, out: &mut [f64]) {
    let (ordinary, expansion) = out.split_at_mut(Slide::<1>::STATE);
    slide.write_state(ordinary);
    if let Some(wide) = wide {
        wide.write_finite_checkpoint(expansion);
    } else {
        expansion.fill(0.0);
        expansion[0] = -1.0;
    }
}

#[cfg(test)]
fn append_dpo_state(slide: &Slide<1>, wide: &mut Option<Box<SlidingWideSums<'_, 1>>>, out: &mut Vec<f64>) {
    let at = out.len();
    out.resize(at + DPO_STATE, 0.0);
    write_dpo_state(slide, wide, &mut out[at..]);
}

/// CMF Chaikin Money Flow: `sum_n(MFV) / sum_n(volume)`, `MFV = ((C-L)-(H-C))/(H-L) * V`
/// — AD's money flow volume, so a bar without range carries no flow (0, not 0/0).
/// Source: StockCharts / Fidelity — Chaikin Money Flow.
#[cfg(test)]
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
    let term_budget = || {
        crate::admission::lazy_sum_recovery(&term_scratch, rows, workspace.as_ref(), live + flow_bytes)
    };
    for row in 0..rows {
        match mfv_in(bars.map(|column| column[row]), term_budget) {
            Ok(value) => flow.push(value),
            Err(error) => {
                states.allocation_failed(error);
                return Vec::new();
            }
        }
    }
    let mut b = states.with_resident(live + flow_bytes, |states| states.child());
    let (sum_vol, volume_finite) = super::sum_pass_with_finiteness(volume, n, origin, &mut b);
    if sum_vol.len() != rows { states.adopt_errors(&[&b]); return Vec::new(); }
    let volume_bytes = sum_vol.capacity() as u128 * 8;
    let mut a = states.with_resident(live + flow_bytes + volume_bytes.max(b.resident_bytes()), |states| states.child());
    let (mut sum_mfv, flow_finite) = super::sum_pass_with_finiteness(&flow, n, origin, &mut a);
    drop(flow);
    if sum_mfv.len() != rows { states.adopt_errors(&[&a, &b]); return Vec::new(); }
    let captured = std::cell::Cell::new((0, 0));
    states.compose(close.len(), &[&a, &b], 1, |end, out| {
        let (scanned, mut horizon) = captured.get();
        // Composition visits available marks and terminals in row order.
        for row in scanned..end {
            horizon = cmf_recovery_horizon(bars.map(|column| column[row]), n, horizon);
        }
        captured.set((end, horizon));
        out.push(horizon as f64);
    });
    drop((a, b));
    let live = sum_mfv.capacity() as u128 * 8 + volume_bytes + states.resident_bytes();
    let mut wide = None;
    let mut horizon = 0;
    for (i, (flow, vol)) in sum_mfv.iter_mut().zip(sum_vol).enumerate() {
        horizon = cmf_recovery_horizon(bars.map(|column| column[i]), n, horizon);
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
pub fn cmf_workset(rows: usize) -> crate::raw::KernelWorkset {
    crate::raw::KernelWorkset::with_scratch::<f64>(rows, rows.saturating_mul(2))
}

#[inline]
fn cmf_recovery_horizon(bar: [f64; 4], n: usize, previous: usize) -> usize {
    #[cfg(all(test, volas_test_work))]
    volas_numeric::exact::work::count_statistic_work(1);
    if super::volume::money_flow_needs_recovery(bar) {
        n
    } else {
        previous.saturating_sub(1)
    }
}

#[cold]
#[inline(never)]
fn cmf_wide(
    [high, low, close, volume]: [&[f64]; 4], n: usize, i: usize, value: f64,
    wide: &mut Option<(crate::admission::QuotientRecovery<false>, SlidingWideSum)>,
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>, live: u128,
) -> volas_core::Result<f64> {
    cmf_wide_at(|row| [high[row], low[row], close[row], volume[row]], n, i, value, wide, workspace, live)
}

#[allow(clippy::too_many_arguments)]
fn cmf_wide_at(
    bar: impl Fn(usize) -> [f64; 4], n: usize, i: usize, value: f64,
    wide: &mut Option<(crate::admission::QuotientRecovery<false>, SlidingWideSum)>,
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>, live: u128,
) -> volas_core::Result<f64> {
    use crate::admission::{admit_wide_rings, recovery_capacity, QuotientRecovery};
    use volas_numeric::quotient::QuotientSum;
    use volas_numeric::wide::Wide;

    let failure = || volas_core::VolasError::Memory("cannot reserve money flow recovery".into());
    let ring_bytes = if let Some((_, total_volume)) = wide.as_ref() {
        total_volume.storage_bytes() as u128
    } else {
        let ([ring], bytes) = admit_wide_rings::<1>(n, workspace, live, "money flow recovery")?;
        *wide = Some((QuotientRecovery::new(n), ring));
        bytes
    };
    let limit = recovery_capacity(workspace, live.saturating_add(ring_bytes), n, "money flow recovery")?;
    let (flow, total_volume) = wide.as_mut().expect("admitted recovery workspaces");
    flow.budget.set_limit(limit).map_err(|_| failure())?;
    flow.sum.try_step_in(i, &flow.budget, |j| {
        let [h, l, c, v] = bar(j);
        if missing::any_of(&[h, l, c, v]) {
            return Ok(None);
        }
        let mut term = QuotientSum::default();
        if h > l && v != 0.0 {
            if [h, l, c, v].iter().any(|value| !value.is_finite()) { return Ok(None); }
            let location = super::volume::exact_flow_location(h, l, c);
            super::volume::add_money_flow_quotient_in(&mut term, location, h, l, v, &flow.budget)?;
        }
        Ok(Some(term))
    }).map_err(|_| failure())?;
    total_volume.try_step(i, |j| Wide::of(bar(j)[3])).map_err(|_| failure())?;
    if !total_volume.total().is_finite() { return Ok(value); }
    let divisor = total_volume.finite_expansion().expect("compact input domain");
    Ok(flow.sum.try_divided_by_in(divisor, &flow.budget).map_err(|_| failure())?.unwrap_or(value))
}

/// KST Know Sure Thing (Pring): `1*RCMA1 + 2*RCMA2 + 3*RCMA3 + 4*RCMA4`, where
/// `RCMA1=SMA10(ROC10)`, `RCMA2=SMA10(ROC15)`, `RCMA3=SMA10(ROC20)`, `RCMA4=SMA15(ROC30)`.
/// Source: StockCharts — Know Sure Thing.
#[cfg(test)]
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
    let workspace = states.workspace();
    crate::raw::working_set::try_row_pass(rows, states, &mut previous, &mut [0.0; KST_STATE_WORDS], 0, |row, prev, next, live| {
        if complete {
            kst_step_at::<true>(|j| close[j], row, prev, next, workspace.as_ref(), live)
        } else {
            kst_step_at::<false>(|j| close[j], row, prev, next, workspace.as_ref(), live)
        }
    })
}

#[inline(always)]
fn kst_weighted_sum([a, b, c, d]: [f64; 4]) -> f64 {
    a + 2.0 * b + 3.0 * c + 4.0 * d
}

#[inline]
fn kst_roc<const COMPLETE: bool>(current: f64, prior: f64) -> f64 {
    if COMPLETE || (current.is_finite() && prior.is_finite()) {
        super::momentum::unguarded_roc_value(current, prior)
    } else {
        ((current - prior) / prior) * 100.0
    }
}

#[cold]
#[inline(never)]
fn kst_value_wide(
    close: impl Fn(usize) -> f64, row: usize, legs: [f64; 4], budget: &volas_numeric::SpillBudget,
) -> Result<f64, volas_numeric::SpillExhausted> {
    if legs.iter().all(|v| v.is_finite()) {
        return Ok(volas_numeric::scale::widened(legs, 1, kst_weighted_sum));
    }
    use volas_numeric::quotient::QuotientSum;
    use volas_numeric::wide::Wide;
    let term = |bar, lag| {
        let [current, prior] = [close(bar), close(bar - lag)];
        kst_roc::<false>(current, prior)
    };
    if KST_LEGS.into_iter().any(|(lag, width)| (row + 1 - width..=row).any(|bar| term(bar, lag).is_nan())) {
        return Ok(f64::NAN);
    }
    let mut sum = QuotientSum::default();
    const DIVISOR: f64 = 30.0;
    for (leg, (lag, width)) in KST_LEGS.into_iter().enumerate() {
        let weight = ((leg + 1) * 30 / width) as f64;
        for bar in row + 1 - width..=row {
            let [current, prior] = [close(bar), close(bar - lag)];
            let value = kst_roc::<false>(current, prior);
            if value.is_infinite() && current.is_finite() && prior.is_finite() && prior != 0.0 {
                let weight = Wide::of(weight * 100.0);
                let mut scaled = volas_numeric::wide::WideSum::default();
                scaled.try_add_float_product_bounded(Wide::of(prior), Wide::of(DIVISOR))?;
                sum.try_add_weighted_sum_ratio_in(
                    volas_numeric::wide::WideSum::from_wide(Wide::of(current)),
                    scaled, weight, budget,
                )?;
                sum.try_add_weighted_ratio_in(-weight, Wide::of(DIVISOR), Wide::of(1.0), budget)?;
            } else {
                sum.try_add_weighted_ratio_in(Wide::of(value), Wide::of(DIVISOR), Wide::of(weight), budget)?;
            }
        }
    }
    sum.try_total_in(budget)
}

mod emv;
pub use emv::*;

mod crsi;
mod efi;
mod mass_index;
mod trends;
mod tsi;
pub(crate) use crsi::*;
pub(crate) use efi::*;
pub use mass_index::*;
pub(crate) use trends::{index_advance, pvt_add};
pub(crate) use tsi::*;

// --- state-carry (append O(new rows) + bit-exact slice continuation) ----------
//
// Each recursive member compresses its whole history into a small fixed state: the
// cumulative line value (pvt / nvi / pvi), the single carried EMA (efi), the four
// nested-EMA stage values (tsi), or the two EMA-cascade stages plus the rolling-sum
// window (mass_index). `*_final_state` captures it after a full compute (returning
// `None` before the indicator seeds, so the caller keeps the correct full-recompute
// fallback); `*_resume` continues over only the new rows `[from, n)`, reading nothing
// before `from`, with arithmetic bit-identical to each kernel's steady-state loop.

// ---------------------------------------------------------------------------
// Resumable forms: the running sums of each full computation, in its exact operation
// order, so a resume of one row at a time is bit-identical to recomputing the column.
// ---------------------------------------------------------------------------

/// One bar's money-flow volume, as [`cmf`] sums it: AD's own term.
#[inline]
fn mfv_in<'a>(
    bar: [f64; 4], budget: impl FnOnce() -> volas_core::Result<&'a volas_numeric::SpillBudget>,
) -> volas_core::Result<f64> {
    #[cfg(all(test, volas_test_work))]
    volas_numeric::exact::work::count_statistic_work(1);
    super::volume::money_flow_volume_in(bar, budget)
}

/// [`cmf`]'s state after the rows: its two sums' states.
#[cfg(test)]
pub fn cmf_state(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    n: usize,
    origin: usize,
) -> volas_core::Result<Option<Vec<f64>>> {
    if n == 0 { return Ok(None); }
    if !crate::missing::same_len(&[high, low, close, volume]) { return Ok(None); }
    let mut initial = Slide::<1>::initial(origin).repeat(2);
    initial.push(0.0);
    crate::guard::try_state_after(initial, close.len(), |row, prev, next| {
        cmf_step_in(high, low, close, volume, n, row, prev, next, None, 0)
    })
}

/// One row of [`cmf`] at `row`, from `state` into `next`.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub fn cmf_step_in(
    high: &[f64], low: &[f64], close: &[f64], volume: &[f64], n: usize, row: usize,
    state: &[f64], next: &mut [f64], workspace: Option<&volas_core::materialization::AdmittedWorkspace>, resident: u128,
) -> volas_core::Result<Option<f64>> {
    if !crate::missing::same_len(&[high, low, close, volume]) { return Ok(None); }
    if row >= close.len() { return Ok(None); }
    cmf_step_at(|j| [high[j], low[j], close[j], volume[j]], n, row, state, next, workspace, resident)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cmf_step_at(
    bar: impl Fn(usize) -> [f64; 4], n: usize, row: usize,
    state: &[f64], next: &mut [f64], workspace: Option<&volas_core::materialization::AdmittedWorkspace>, resident: u128,
) -> volas_core::Result<Option<f64>> {
    const S: usize = super::SUM_STATE;
    if n == 0 || row == usize::MAX || state.len() != CMF_STATE_WORDS || next.len() != CMF_STATE_WORDS {
        return Ok(None);
    }
    let Some(previous) = crate::guard::decode_state_count(state[2 * S]).filter(|&horizon| horizon <= n) else {
        return Ok(None);
    };
    let mut staged = [0.0; CMF_STATE_WORDS];
    let (n_mfv, n_vol) = staged[..2 * S].split_at_mut(S);
    let horizon = cmf_recovery_horizon(bar(row), n, previous);
    let full = (row + 1 >= n).then_some(row + 1);
    let quote_fifo = || -> volas_core::Result<()> {
        let ring = SlidingWideSum::compact_storage(n)
            .ok_or_else(|| {
            volas_core::VolasError::Memory("cannot reserve money flow recovery".into())
        })?;
        crate::admission::recovery_capacity(
            workspace,
            resident.saturating_add(ring as u128),
            n,
            "money flow recovery",
        )?;
        Ok(())
    };
    if full.is_some() && horizon != 0 { quote_fifo()?; }
    let volume = |j| {
        #[cfg(all(test, volas_test_work))]
        volas_numeric::exact::work::count_statistic_work(1);
        bar(j)[3]
    };
    let volume_scratch = std::cell::OnceCell::new();
    let Some(vol) = super::math_ops::try_sum_row_with_terms(
        n, row, |j| Ok(volume(j)), &state[S..2 * S], n_vol, || {
            // The staged sum may need an exact re-sum before it can report
            // overflow. If the FIFO cannot fit, decide that prerequisite with
            // a fixed-size sum of the same finite terms.
            if let (Some(end), Err(refusal)) = (full, quote_fifo()) {
                let mut total = volas_numeric::exact::SliceSum::default();
                let all_finite = (end - n..end).map(volume).all(|value| {
                    if !value.is_finite() { return false; }
                    total.add(value);
                    true
                });
                if all_finite && total.total().is_infinite() { return Err(refusal); }
            }
            crate::admission::lazy_sum_recovery(&volume_scratch, n, workspace, resident)
        },
    )? else { return Ok(None); };
    if vol.is_infinite() { quote_fifo()?; }
    let scratch = std::cell::OnceCell::new();
    let budget = || crate::admission::lazy_sum_recovery(&scratch, n, workspace, resident);
    let Some(flow) = super::math_ops::try_sum_row_with_terms(
        n, row, |j| mfv_in(bar(j), budget), &state[..S], n_mfv, budget,
    )? else { return Ok(None); };
    let value = flow / vol;
    staged[2 * S] = horizon as f64;
    let recover = full.is_some() && (flow.is_infinite() || vol.is_infinite() || horizon != 0);
    let value = if recover { cmf_wide_at(bar, n, row, value, &mut None, workspace, resident)? } else { value };
    next.copy_from_slice(&staged);
    Ok(Some(value))
}

/// [`dpo`]'s state after the rows of `close`.
#[cfg(test)]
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

/// KST's four `(rate-of-change period, SMA period)` pairs.
const KST_LEGS: [(usize, usize); 4] = [(10, 10), (15, 10), (20, 10), (30, 15)];
pub(crate) const KST_FIRST: usize = KST_LEGS[3].0 + KST_LEGS[3].1 - 1;

pub const KST_STATE_WORDS: usize = 4 * kernels::SMA_STATE;

pub(crate) fn kst_step_at<const COMPLETE: bool>(
    close: impl Fn(usize) -> f64, row: usize, state: &[f64], next: &mut [f64],
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>, resident: u128,
) -> volas_core::Result<Option<f64>> {
    const S: usize = kernels::SMA_STATE;
    if state.len() != KST_STATE_WORDS || next.len() != KST_STATE_WORDS { return Ok(None); }
    let mut staged = [0.0; KST_STATE_WORDS];
    let mut legs = [0.0; 4];
    for (k, (roc, sma)) in KST_LEGS.into_iter().enumerate() {
        let range = k * S..(k + 1) * S;
        let term = |j: usize| {
            j.checked_sub(roc).map_or(f64::NAN, |prior| {
            kst_roc::<COMPLETE>(close(j), close(prior))
        })
        };
        let Some(leg) = kernels::sma_step(sma, row, term, &state[range.clone()], &mut staged[range]) else {
            return Ok(None);
        };
        legs[k] = leg;
    }
    let value = kst_weighted_sum(legs);
    let value = if value.is_finite() || row < KST_FIRST {
        value
    } else {
        let budget = crate::admission::admit_wide_spill(row + 1, workspace, resident, "KST recovery")?;
        kst_value_wide(close, row, legs, &budget).map_err(|_| {
            volas_core::VolasError::Memory("KST recovery exceeds request capacity".into())
        })?
    };
    next.copy_from_slice(&staged);
    Ok(Some(value))
}

pub const CMF_STATE_WORDS: usize = 2 * super::SUM_STATE + 1;

pub fn cmf_state_admits(n: usize, state: &[f64]) -> bool {
    state.len() == CMF_STATE_WORDS
        && crate::guard::decode_state_count(state[CMF_STATE_WORDS - 1]).is_some_and(|horizon| horizon <= n)
        && state[..CMF_STATE_WORDS - 1]
            .chunks_exact(super::SUM_STATE)
            .all(|w| Slide::<1>::from_state_for(crate::guard::Order::AddReadDrop, n, w).is_some())
}
pub fn kst_state_admits(state: &[f64]) -> bool {
    state.len() == 4 * kernels::SMA_STATE
        && state
            .chunks_exact(kernels::SMA_STATE)
            .zip(KST_LEGS)
            .all(|(w, (_, sma))| {
                Slide::<1>::from_state_for(crate::guard::Order::AddDrop, sma, w).is_some()
            })
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw::codec_test_support::{capture_words, resume_batch};
    use crate::raw::indicators::test_support::*;
    use crate::{IndicatorCodec, IndicatorKernel};
    use volas_core::IndicatorOptions;

    #[test]
    fn final_state_declines_when_unseeded() {
        let mut plan = volas_core::MaterializationPlan::new("empty cumulative", 0);
        let slot = plan.push_workspace(0, 1 << 12);
        let mut admitted = plan.admit(&mut volas_core::MemoryBudget::host_default()).unwrap();
        let ws = admitted.workspace(slot).unwrap();
        admitted.finish();
        let empty = volas_core::Column::f64(Vec::new());
        for kind in [
            crate::metadata::CumulativeVolume::Pvt,
            crate::metadata::CumulativeVolume::Nvi,
            crate::metadata::CumulativeVolume::Pvi,
        ] {
            let codec = IndicatorCodec::new(IndicatorKernel::CumulativeVolume(kind), IndicatorOptions::default()).unwrap();
            let state = codec.capture(&[&empty, &empty], 0, 0..0, &ws).unwrap();
            assert_eq!(state.cursor().last_observation, None);
        }
        let (high, low, _) = ohlc(20);
        assert!(mass_index(&high, &low, 25, 0).iter().all(|x| x.is_nan()));
    }

    #[test]
    fn mass_index_resume_declines_a_foreign_state() {
        let (high, low, _) = ohlc(120);
        let kernel = IndicatorKernel::MassIndex { period: 25 };
        let st = capture_words(kernel.clone(), &[&high[..80], &low[..80]], 0).unwrap();
        assert!(resume_batch(kernel.clone(), &[&high, &low], 0, 80, &st).is_ok());
        assert!(resume_batch(kernel.clone(), &[&high, &low], 0, 80, &st[..st.len() - 1]).is_err());
        assert!(resume_batch(kernel.clone(), &[&high, &low], 0, 10, &st).is_err());
        assert!(IndicatorCodec::new(IndicatorKernel::MassIndex { period: 0 }, IndicatorOptions::default()).is_err());
        let mut bad = st.clone();
        bad[31] = 0.5;
        assert!(resume_batch(kernel, &[&high, &low], 0, 80, &bad).is_err());
    }

    #[test]
    fn resume_is_bit_identical_to_full() {
        let (high, low, close) = ohlc(160);
        let vol: Vec<f64> = (0..160).map(|i| 1000.0 + 300.0 * ((i as f64) * 0.27).sin()).collect();

        let efi_full = efi(&close, &vol, 13);
        let tsi_full = tsi(&close, 25, 13);
        let mi_full = mass_index(&high, &low, 25, 0);
        let efi_k = IndicatorKernel::ElderForce { period: 13 };
        let tsi_k = IndicatorKernel::Tsi { long: 25, short: 13 };
        let mi_k = IndicatorKernel::MassIndex { period: 25 };

        for &from in &[41usize, 60, 100, 159] {
            let (c, v) = (&close[..from], &vol[..from]);
            let st = capture_words(efi_k.clone(), &[c, v], 0).unwrap();
            let (tail, _) = resume_batch(efi_k.clone(), &[&close, &vol], 0, from, &st).unwrap();
            assert_bits(&tail, &efi_full[from..], "efi");

            let st = capture_words(tsi_k.clone(), &[c], 0).unwrap();
            let (tail, _) = resume_batch(tsi_k.clone(), &[&close], 0, from, &st).unwrap();
            assert_bits(&tail, &tsi_full[from..], "tsi");

            let st = capture_words(mi_k.clone(), &[&high[..from], &low[..from]], 0).unwrap();
            let (tail, _) = resume_batch(mi_k.clone(), &[&high, &low], 0, from, &st).unwrap();
            assert_bits(&tail, &mi_full[from..], "mass_index");
        }
    }
}
