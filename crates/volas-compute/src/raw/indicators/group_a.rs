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
use volas_numeric::window::SlidingWideSum;
mod choppiness;
pub(crate) use choppiness::chop_with_workspace;

/// Fallible workspace-admitted version of [`psy_with`].
pub(crate) fn psy_with_workspace(
    close: &[f64], n: usize, complete: bool,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    let up = missing::map_terms_in(
        close.len(), 1, complete, workspace, 0,
        |i| [close[i], close[i - 1]], |_, [c, p]| psy_value(c, p),
    )?;
    let up_live = up.capacity() as u128 * size_of::<f64>() as u128;
    let mut out = kernels::sma_pass(&up, n, &workspace.with_resident(up_live))?;
    for x in &mut out { *x *= 100.0; }
    Ok(out)
}

/// PSY's rising flag; the batch admission pass owns its original-input check.
#[inline(always)]
fn psy_value(current: f64, prior: f64) -> f64 { f64::from(current > prior) }

/// Batch computation admitted under `workspace`.
pub fn cmf_pass(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    n: usize,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    if !crate::missing::same_len(&[high, low, close, volume]) { return Ok(Vec::new()); }
    let bars = [high, low, close, volume];
    let rows = close.len();
    let mut flow = workspace.alloc_vec::<f64>(rows, 0)?;
    let flow_bytes = flow.capacity() as u128 * 8;
    let term_scratch = std::cell::OnceCell::new();
    let term_budget = || crate::admission::lazy_sum_recovery(&term_scratch, rows, workspace, flow_bytes);
    for row in 0..rows {
        flow.push(mfv_in(bars.map(|column| column[row]), workspace, term_budget)?);
    }
    let (sum_vol, volume_finite) = super::sum_pass_with_finiteness(volume, n, &workspace.with_resident(flow_bytes))?;
    let volume_bytes = sum_vol.capacity() as u128 * 8;
    let (mut sum_mfv, flow_finite) = super::sum_pass_with_finiteness(&flow, n, &workspace.with_resident(flow_bytes + volume_bytes))?;
    drop(flow);
    let live = sum_mfv.capacity() as u128 * 8 + volume_bytes;
    let mut wide = None;
    let mut horizon = 0;
    for (i, (flow, vol)) in sum_mfv.iter_mut().zip(sum_vol).enumerate() {
        horizon = cmf_recovery_horizon(bars.map(|column| column[i]), n, horizon);
        let value = *flow / vol;
        *flow = if n > 0 && i + 1 >= n && (horizon != 0
            || (!volume_finite && vol.is_infinite())
            || (!flow_finite && flow.is_infinite()))
        {
            cmf_wide(bars, n, i, value, &mut wide, workspace, live)?
        } else {
            value
        };
    }
    Ok(sum_mfv)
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
    wide: &mut Option<(volas_numeric::window::SlidingQuotientSum<false>, SlidingWideSum)>,
    workspace: &volas_core::materialization::AdmittedWorkspace, live: u128,
) -> volas_core::Result<f64> {
    cmf_wide_at(|row| [high[row], low[row], close[row], volume[row]], n, i, value, wide, workspace, live)
}

#[allow(clippy::too_many_arguments)]
fn cmf_wide_at(
    bar: impl Fn(usize) -> [f64; 4], n: usize, i: usize, value: f64,
    wide: &mut Option<(volas_numeric::window::SlidingQuotientSum<false>, SlidingWideSum)>,
    workspace: &volas_core::materialization::AdmittedWorkspace, live: u128,
) -> volas_core::Result<f64> {
    use crate::admission::admit_wide_rings;
    use volas_numeric::window::SlidingQuotientSum;
    use volas_numeric::quotient::QuotientSum;
    use volas_numeric::wide::Wide;

    let failure = |_| crate::admission::spill_error(workspace, "money flow recovery");
    if let Some((flow, total_volume)) = wide.as_mut() {
        let resident = live.saturating_add(total_volume.storage_bytes() as u128);
        let limit = workspace.remaining_for(n, resident)?;
        flow.budget().set_limit(limit).map_err(failure)?;
    } else {
        let ([ring], bytes) = admit_wide_rings::<1>(n, workspace, live, "money flow recovery")?;
        let spill = crate::admission::admit_wide_spill(n, workspace, live.saturating_add(bytes))?;
        *wide = Some((SlidingQuotientSum::new(n, spill), ring));
    }
    let (flow, total_volume) = wide.as_mut().expect("admitted recovery workspaces");
    flow.try_step_in(i, |j, budget| {
        let [h, l, c, v] = bar(j);
        if missing::any_of(&[h, l, c, v]) {
            return Ok(None);
        }
        let mut term = QuotientSum::default();
        if h > l && v != 0.0 {
            if [h, l, c, v].iter().any(|value| !value.is_finite()) { return Ok(None); }
            let location = super::volume::exact_flow_location(h, l, c);
            super::volume::add_money_flow_quotient_in(&mut term, location, h, l, v, budget)?;
        }
        Ok(Some(term))
    }).map_err(failure)?;
    total_volume.try_step(i, |j| Wide::of(bar(j)[3]))
        .map_err(|err| crate::admission::wide_window_error(workspace, "money flow recovery", err))?;
    if !total_volume.total().is_finite() { return Ok(value); }
    let divisor = total_volume.finite_expansion().expect("compact input domain");
    Ok(flow.try_divided_by_in(divisor).map_err(failure)?.unwrap_or(value))
}

/// Batch computation admitted under `workspace`.
pub fn kst_pass(
    close: &[f64],
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    kst_pass_with(close, false, workspace)
}

/// Batch pass using the caller's remembered all-finite input fact.
#[allow(clippy::too_many_arguments)]
pub fn kst_pass_with(
    close: &[f64],
    complete: bool,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    let rows = close.len();
    let slide = Slide::<1>::at(0);
    let mut previous = [0.0; KST_STATE_WORDS];
    for stage in previous.chunks_exact_mut(kernels::SMA_STATE) { slide.write_state(stage); }
    crate::raw::working_set::try_row_pass(rows, workspace, &mut previous, &mut [0.0; KST_STATE_WORDS], 0, |row, prev, next, live| {
        if complete {
            kst_step_at::<true>(|j| close[j], row, prev, next, workspace, live)
        } else {
            kst_step_at::<false>(|j| close[j], row, prev, next, workspace, live)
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
                sum.try_add_weighted_expansion_ratio_in(
                    &volas_numeric::wide::WideSum::of(current),
                    &scaled,
                    weight,
                    budget,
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
mod trends;
mod tsi;
pub(crate) use crsi::*;
pub(crate) use efi::*;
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
    bar: [f64; 4],
    workspace: &volas_core::materialization::AdmittedWorkspace,
    budget: impl FnOnce() -> volas_core::Result<&'a volas_numeric::SpillBudget>,
) -> volas_core::Result<f64> {
    #[cfg(all(test, volas_test_work))]
    volas_numeric::exact::work::count_statistic_work(1);
    super::volume::money_flow_volume_in(bar, workspace, budget)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cmf_step_at(
    bar: impl Fn(usize) -> [f64; 4], n: usize, row: usize,
    state: &[f64], next: &mut [f64], workspace: &volas_core::materialization::AdmittedWorkspace, resident: u128,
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
            .ok_or_else(|| volas_core::materialization::capacity_overflow("money flow recovery"))?;
        workspace.remaining_for(n, resident.saturating_add(ring as u128))?;
        Ok(())
    };
    if full.is_some() && horizon != 0 { quote_fifo()?; }
    let volume = |j| {
        #[cfg(all(test, volas_test_work))]
        volas_numeric::exact::work::count_statistic_work(1);
        bar(j)[3]
    };
    let scratch = std::cell::OnceCell::new();
    let Some(vol) = super::math_ops::try_sum_row_with_terms(
        n, row, |j| Ok(volume(j)), &state[S..2 * S], n_vol, workspace, || {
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
            crate::admission::lazy_sum_recovery(&scratch, n, workspace, resident)
        },
    )? else { return Ok(None); };
    if vol.is_infinite() { quote_fifo()?; }
    let budget = || crate::admission::lazy_sum_recovery(&scratch, n, workspace, resident);
    let Some(flow) = super::math_ops::try_sum_row_with_terms(
        n, row, |j| mfv_in(bar(j), workspace, budget), &state[..S], n_mfv, workspace, budget,
    )? else { return Ok(None); };
    let value = flow / vol;
    staged[2 * S] = horizon as f64;
    let recover = full.is_some() && (flow.is_infinite() || vol.is_infinite() || horizon != 0);
    drop(scratch);
    let value = if recover { cmf_wide_at(bar, n, row, value, &mut None, workspace, resident)? } else { value };
    next.copy_from_slice(&staged);
    Ok(Some(value))
}

/// KST's four `(rate-of-change period, SMA period)` pairs.
const KST_LEGS: [(usize, usize); 4] = [(10, 10), (15, 10), (20, 10), (30, 15)];
pub(crate) const KST_FIRST: usize = KST_LEGS[3].0 + KST_LEGS[3].1 - 1;

pub const KST_STATE_WORDS: usize = 4 * kernels::SMA_STATE;

pub(crate) fn kst_step_at<const COMPLETE: bool>(
    close: impl Fn(usize) -> f64, row: usize, state: &[f64], next: &mut [f64],
    workspace: &volas_core::materialization::AdmittedWorkspace, resident: u128,
) -> volas_core::Result<Option<f64>> {
    const S: usize = kernels::SMA_STATE;
    if state.len() != KST_STATE_WORDS || next.len() != KST_STATE_WORDS { return Ok(None); }
    let spill = std::cell::OnceCell::new();
    let get_spill = || -> volas_core::Result<&volas_numeric::SpillBudget> {
        crate::admission::lazy_sum_recovery(&spill, row + 1, workspace, resident)
    };
    let mut staged = [0.0; KST_STATE_WORDS];
    let mut legs = [0.0; 4];
    for (k, (roc, sma)) in KST_LEGS.into_iter().enumerate() {
        let range = k * S..(k + 1) * S;
        let term = |j| kst_term::<COMPLETE>(&close, roc, j);
        let budget = get_spill()?;
        let Some(leg) = kernels::sma_step(sma, row, term, &state[range.clone()], &mut staged[range], budget)
            .map_err(|_| crate::admission::spill_error(workspace, "KST recovery"))?
        else {
            return Ok(None);
        };
        legs[k] = leg;
    }
    let value = kst_weighted_sum(legs);
    let value = if value.is_finite() || row < KST_FIRST {
        value
    } else {
        let budget = get_spill()?;
        kst_value_wide(close, row, legs, budget)
            .map_err(|_| crate::admission::spill_error(workspace, "KST recovery"))?
    };
    next.copy_from_slice(&staged);
    Ok(Some(value))
}

pub const CMF_STATE_WORDS: usize = 2 * super::SUM_STATE + 1;

pub(crate) fn cmf_checkpoint_matches(
    period: usize, seen: usize, bar: impl Fn(usize) -> [f64; 4], state: &[f64],
) -> bool {
    use crate::guard::Order::AddReadDrop;
    use crate::resume::ring::rolling::{matches_fallible_slide, matches_slide};
    const S: usize = super::SUM_STATE;
    if !cmf_state_admits(period, state) { return false; }
    let first = seen.saturating_sub(period);
    let mut horizon = if seen >= period {
        cmf_recovery_horizon(bar(first), period, 0).saturating_sub(period - 1)
    } else {
        0
    };
    // The flow certificate already derives whether each held bar needed
    // recovery. Use that same classification to verify the carried horizon.
    matches_slide(&state[S..2 * S], AddReadDrop, period, seen, |row| [bar(row)[3]])
        && matches_fallible_slide(&state[..S], AddReadDrop, period, seen, |row| {
            use volas_numeric::{quotient::QuotientSum, wide::{Wide, WideSum}};
            let [h, l, c, v] = bar(row);
            let (plain, wide) = super::volume::money_flow_checked(h, l, c, v);
            if !wide { return Some([plain]); }
            horizon = period - (seen - row - 1);
            let location = super::volume::exact_flow_location(h, l, c);
            if v == 0.0 { return Some([if location.is_negative() { -v } else { v }]); }
            let mut range = WideSum::of(h);
            range.add_f64(-l);
            QuotientSum::try_project_weighted_ratio(&location, &range, Wide::of(v), &crate::admission::INLINE_SPILL).ok().map(|term| [term])
        })
        && state[2 * S] == horizon as f64
}

pub(crate) fn kst_checkpoint_matches(seen: usize, close: impl Fn(usize) -> f64, state: &[f64]) -> bool {
    kst_state_admits(state) && state.chunks_exact(kernels::SMA_STATE).zip(KST_LEGS).all(|(words, (lag, period))| {
        crate::resume::ring::rolling::matches_slide(words, crate::guard::Order::AddDrop, period, seen, |row| {
            [kst_term::<false>(&close, lag, row)]
        })
    })
}

fn kst_term<const COMPLETE: bool>(close: &impl Fn(usize) -> f64, lag: usize, row: usize) -> f64 {
    row.checked_sub(lag).map_or(f64::NAN, |prior| kst_roc::<COMPLETE>(close(row), close(prior)))
}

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
    use crate::raw::codec_test_support::{capture_words, resume_batch};
    use crate::raw::indicators::test_support::*;
    use crate::{IndicatorCodec, IndicatorKernel};
    use crate::IndicatorOptions;

    #[test]
    fn final_state_declines_when_unseeded() {
        let mut plan = volas_core::MaterializationPlan::new("empty cumulative", 0);
        let slot = plan.push_workspace(0, 1 << 12);
        let mut _b = volas_core::MemoryBudget::host_default(); let mut _s = _b.scope();
        let mut admitted = plan.admit(&mut _s).unwrap();
        let ws = admitted.workspace(slot).unwrap();
        admitted.finish(); _s.commit();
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
        let mi_short = values(crate::indicators::mass_index(&col(&high), &col(&low), 25, 0, obs_options(), &mut budget()).unwrap());
        assert!(mi_short.iter().all(|x| x.is_nan()));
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

        let (hc, lc, cc, vc) = (col(&high), col(&low), col(&close), col(&vol));
        let efi_full = values(crate::indicators::efi(&cc, &vc, 13, obs_options(), &mut budget()).unwrap());
        let tsi_full = values(crate::indicators::tsi(&cc, 25, 13, obs_options(), &mut budget()).unwrap());
        let mi_full = values(crate::indicators::mass_index(&hc, &lc, 25, 0, obs_options(), &mut budget()).unwrap());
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
