//! Market indicators with cumulative, recursive and finite rolling activity.
//! The kernels own their running arithmetic and the typed codecs publish
//! the continuation records used to resume it.

use crate::guard::Slide;
use crate::missing;
use crate::raw::kernels;
use volas_core::budget::{capacity_overflow, try_alloc_exact_vec, MemoryReservation};
use volas_numeric::window::SlidingWideSum;
mod choppiness;
pub(crate) use choppiness::chop_in;

/// Fallible workspace-admitted version of [`psy_with`].
pub(crate) fn psy_in(
    close: &[f64], n: usize, complete: bool, res: &mut MemoryReservation,
) -> volas_core::Result<Vec<f64>> {
    let up = missing::map_terms_in(
        close.len(), 1, complete, res, |i| [close[i], close[i - 1]], |_, [c, p]| psy_value(c, p),
    )?;
    let mut out = kernels::sma_pass(up.as_slice(), n, res)?;
    crate::buf::drop_vec(up, res);
    for x in &mut out { *x *= 100.0; }
    Ok(out)
}

/// PSY's rising flag; the batch admission pass owns its original-input check.
#[inline(always)]
fn psy_value(current: f64, prior: f64) -> f64 { f64::from(current > prior) }

/// Batch computation admitted under `res`.
pub fn cmf_pass(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    n: usize, res: &mut MemoryReservation,
) -> volas_core::Result<Vec<f64>> {
    if !crate::missing::same_len(&[high, low, close, volume]) { return Ok(Vec::new()); }
    let bars = [high, low, close, volume];
    let rows = close.len();
    let mut flow = try_alloc_exact_vec::<f64>(rows, res, "cmf flow")?;
    let term_scratch = std::cell::OnceCell::new();
    for row in 0..rows {
        flow.push(mfv_in(bars.map(|column| column[row]), res, &term_scratch)?);
    }
    let (sum_vol, volume_finite) = super::sum_pass_with_finiteness(volume, n, res)?;
    let (mut sum_mfv, flow_finite) = super::sum_pass_with_finiteness(&flow, n, res)?;
    crate::buf::drop_vec(flow, res);
    let spill = crate::buf::dynamic_spill(res, "money flow recovery")?;
    let mut wide = None;
    let mut horizon = 0;
    let sum_vol_bytes = crate::buf::exact_array_bytes::<f64>(sum_vol.capacity());
    for (i, (flow, vol)) in sum_mfv.iter_mut().zip(sum_vol).enumerate() {
        horizon = cmf_recovery_horizon(bars.map(|column| column[i]), n, horizon);
        let value = *flow / vol;
        *flow = if n > 0 && i + 1 >= n && (horizon != 0
            || (!volume_finite && vol.is_infinite())
            || (!flow_finite && flow.is_infinite()))
        {
            cmf_wide(bars, n, i, value, &mut wide, &spill, res)?
        } else {
            value
        };
    }
    res.shrink(sum_vol_bytes);
    Ok(sum_mfv)
}

#[inline]
fn cmf_recovery_horizon(bar: [f64; 4], n: usize, previous: usize) -> usize {
    if super::volume::money_flow_needs_recovery(bar) {
        n
    } else {
        previous.saturating_sub(1)
    }
}

#[cold]
#[inline(never)]
fn cmf_wide<'a>(
    [high, low, close, volume]: [&[f64]; 4], n: usize, i: usize, value: f64,
    wide: &mut Option<(volas_numeric::window::SlidingQuotientSum<false>, SlidingWideSum<'a>)>,
    spill: &'a volas_numeric::SpillBudget, res: &MemoryReservation,
) -> volas_core::Result<f64> {
    cmf_wide_at(|row| [high[row], low[row], close[row], volume[row]], n, i, value, wide, spill, res)
}

#[allow(clippy::too_many_arguments)]
fn cmf_wide_at<'a>(
    bar: impl Fn(usize) -> [f64; 4], n: usize, i: usize, value: f64,
    wide: &mut Option<(volas_numeric::window::SlidingQuotientSum<false>, SlidingWideSum<'a>)>,
    spill: &'a volas_numeric::SpillBudget, res: &MemoryReservation,
) -> volas_core::Result<f64> {
    use crate::buf::admit_wide_rings;
    use volas_numeric::window::SlidingQuotientSum;
    use volas_numeric::quotient::QuotientSum;
    use volas_numeric::wide::Wide;

    if wide.is_none() {
        let [ring] = admit_wide_rings::<1>(n, spill, res, "money flow recovery")?;
        let q_spill = crate::buf::dynamic_spill(res, "money flow recovery")?;
        *wide = Some((SlidingQuotientSum::new(n, q_spill), ring));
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
    }).map_err(|_| res.spill_refusal_error("money flow recovery"))?;
    total_volume.try_step(i, |j| Wide::of(bar(j)[3]))
        .map_err(|err| crate::buf::wide_window_error(res, "money flow recovery", err))?;
    if !total_volume.total().is_finite() { return Ok(value); }
    let divisor = total_volume.finite_expansion().expect("compact input domain");
    Ok(flow.try_divided_by_in(divisor).map_err(|_| res.spill_refusal_error("money flow recovery"))?.unwrap_or(value))
}

/// Batch computation admitted under `res`.
pub fn kst_pass(
    close: &[f64], res: &mut MemoryReservation,
) -> volas_core::Result<Vec<f64>> {
    kst_pass_with(close, false, res)
}

/// Batch pass using the caller's remembered all-finite input fact.
#[allow(clippy::too_many_arguments)]
pub fn kst_pass_with(
    close: &[f64],
    complete: bool, res: &mut MemoryReservation,
) -> volas_core::Result<Vec<f64>> {
    let rows = close.len();
    let slide = Slide::<1>::at(0);
    let mut previous = [0.0; KST_STATE_WORDS];
    let mut next = [0.0; KST_STATE_WORDS];
    for stage in previous.chunks_exact_mut(kernels::SMA_STATE) { slide.write_state(stage); }
    let mut out = try_alloc_exact_vec::<f64>(rows, res, "kst")?;
    for row in 0..rows {
        let value = if complete {
            kst_step_at::<true>(|j| close[j], row, &previous, &mut next, res, 0)?
        } else {
            kst_step_at::<false>(|j| close[j], row, &previous, &mut next, res, 0)?
        }
        .unwrap_or(f64::NAN);
        out.push(value);
        previous.copy_from_slice(&next);
    }
    Ok(out)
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
                let scaled = volas_numeric::wide::FixedWide::<2>::from_f64_products([(prior, DIVISOR)]);
                sum.try_add_weighted_expansion_ratio_in(
                    volas_numeric::wide::FixedWide::<1>::of(current).as_expansion(),
                    scaled.as_expansion(),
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

// ---------------------------------------------------------------------------
// Resumable forms: the running sums of each full computation, in its exact operation
// order, so a resume of one row at a time is bit-identical to recomputing the column.
// ---------------------------------------------------------------------------

/// One bar's money-flow volume, as [`cmf`] sums it: AD's own term.
#[inline]
fn mfv_in(
    bar: [f64; 4], res: &mut MemoryReservation,
    spill_cell: &std::cell::OnceCell<volas_core::Result<volas_numeric::SpillBudget>>,
) -> volas_core::Result<f64> {
    super::volume::money_flow_volume_in(bar, res, spill_cell)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cmf_step_at(
    bar: impl Fn(usize) -> [f64; 4], n: usize, row: usize,
    state: &[f64], next: &mut [f64], res: &mut MemoryReservation, _resident: u128,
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
    let fifo_reserved = std::cell::Cell::new(0u64);
    let reserve_fifo = |ws: &mut MemoryReservation| -> volas_core::Result<()> {
        if fifo_reserved.get() != 0 {
            return Ok(());
        }
        let ring = SlidingWideSum::compact_storage(n)
            .ok_or_else(|| capacity_overflow("money flow recovery"))?;
        let ring_u64 = u64::try_from(ring).map_err(|_| capacity_overflow("money flow recovery"))?;
        ws.try_grow(u128::from(ring_u64), "money flow recovery")?;
        fifo_reserved.set(ring_u64);
        Ok(())
    };
    if full.is_some() && horizon != 0 {
        reserve_fifo(res)?;
    }
    let volume = |j| bar(j)[3];
    let scratch = std::cell::OnceCell::new();
    let Some(vol) = super::math_ops::try_sum_row_with_terms(
        n, row, |j, _| Ok(volume(j)), &state[S..2 * S], n_vol, res, |ws| {
            if let Some(end) = full {
                let mut total = volas_numeric::exact::SliceSum::default();
                let all_finite = (end - n..end).map(volume).all(|value| {
                    if !value.is_finite() { return false; }
                    total.add(value);
                    true
                });
                if all_finite && total.total().is_infinite() {
                    reserve_fifo(ws)?;
                }
            }
            crate::buf::lazy_spill(&scratch, ws, "money flow recovery")
        },
    )? else {
        let held = fifo_reserved.replace(0);
        if held != 0 { res.shrink(held); }
        return Ok(None);
    };
    if vol.is_infinite() {
        reserve_fifo(res)?;
    }
    let Some(flow) = super::math_ops::try_sum_row_with_terms(
        n, row, |j, ws| mfv_in(bar(j), ws, &scratch), &state[..S], n_mfv, res, |ws| crate::buf::lazy_spill(&scratch, ws, "money flow recovery"),
    )? else {
        let held = fifo_reserved.replace(0);
        if held != 0 { res.shrink(held); }
        return Ok(None);
    };
    let value = flow / vol;
    staged[2 * S] = horizon as f64;
    let recover = full.is_some() && (flow.is_infinite() || vol.is_infinite() || horizon != 0);
    drop(scratch);
    let held = fifo_reserved.replace(0);
    if held != 0 {
        res.shrink(held);
    }
    let value = if recover {
        let spill = crate::buf::dynamic_spill(res, "money flow recovery")?;
        let mut wide = None;
        cmf_wide_at(bar, n, row, value, &mut wide, &spill, res)?
    } else {
        value
    };
    next.copy_from_slice(&staged);
    Ok(Some(value))
}

/// KST's four `(rate-of-change period, SMA period)` pairs.
const KST_LEGS: [(usize, usize); 4] = [(10, 10), (15, 10), (20, 10), (30, 15)];
pub(crate) const KST_FIRST: usize = KST_LEGS[3].0 + KST_LEGS[3].1 - 1;

pub const KST_STATE_WORDS: usize = 4 * kernels::SMA_STATE;

pub(crate) fn kst_step_at<const COMPLETE: bool>(
    close: impl Fn(usize) -> f64, row: usize, state: &[f64], next: &mut [f64], res: &mut MemoryReservation, _resident: u128,
) -> volas_core::Result<Option<f64>> {
    const S: usize = kernels::SMA_STATE;
    if state.len() != KST_STATE_WORDS || next.len() != KST_STATE_WORDS { return Ok(None); }
    let spill = std::cell::OnceCell::new();
    let mut staged = [0.0; KST_STATE_WORDS];
    let mut legs = [0.0; 4];
    for (k, (roc, sma)) in KST_LEGS.into_iter().enumerate() {
        let range = k * S..(k + 1) * S;
        let term = |j| kst_term::<COMPLETE>(&close, roc, j);
        let budget = crate::buf::lazy_spill(&spill, res, "KST recovery")?;
        let Some(leg) = kernels::sma_step(sma, row, term, &state[range.clone()], &mut staged[range], budget)
            .map_err(|_| res.spill_refusal_error("KST recovery"))?
        else {
            return Ok(None);
        };
        legs[k] = leg;
    }
    let value = kst_weighted_sum(legs);
    let value = if value.is_finite() || row < KST_FIRST {
        value
    } else {
        let budget = crate::buf::lazy_spill(&spill, res, "KST recovery")?;
        kst_value_wide(close, row, legs, budget)
            .map_err(|_| res.spill_refusal_error("KST recovery"))?
    };
    next.copy_from_slice(&staged);
    Ok(Some(value))
}

pub const CMF_STATE_WORDS: usize = 2 * super::SUM_STATE + 1;

pub(crate) fn cmf_checkpoint(
    period: usize, seen: usize, bar: impl Fn(usize) -> [f64; 4], mut state: crate::guard::SlideRecord<'_>,
) -> bool {
    use crate::guard::Order::AddReadDrop;
    const S: usize = super::SUM_STATE;
    let first = seen.saturating_sub(period);
    let mut horizon = if seen >= period {
        cmf_recovery_horizon(bar(first), period, 0).saturating_sub(period - 1)
    } else {
        0
    };
    state.sub(S..2 * S).check(AddReadDrop, period, seen, |row| [bar(row)[3]])
        && state.sub(0..S).check_fallible(AddReadDrop, period, seen, |row| {
            use volas_numeric::{quotient::QuotientSum, wide::{FixedWide, Wide}};
            let [h, l, c, v] = bar(row);
            let (plain, wide) = super::volume::money_flow_checked(h, l, c, v);
            if !wide { return Some([plain]); }
            horizon = period - (seen - row - 1);
            let location = super::volume::exact_flow_location(h, l, c);
            if v == 0.0 { return Some([if location.is_negative() { -v } else { v }]); }
            let range = FixedWide::<2>::from_f64_terms([h, -l]);
            QuotientSum::try_project_weighted_ratio(location.as_expansion(), range.as_expansion(), Wide::of(v), &crate::buf::INLINE_SPILL).ok().map(|term| [term])
        })
        && state.scalar(2 * S, horizon as f64)
}

pub(crate) fn kst_checkpoint(seen: usize, close: impl Fn(usize) -> f64, mut state: crate::guard::SlideRecord<'_>) -> bool {
    const S: usize = kernels::SMA_STATE;
    KST_LEGS.into_iter().enumerate().all(|(index, (lag, period))| {
        state.sub(index * S..(index + 1) * S).check(crate::guard::Order::AddDrop, period, seen, |row| {
            [kst_term::<false>(&close, lag, row)]
        })
    })
}

fn kst_term<const COMPLETE: bool>(close: &impl Fn(usize) -> f64, lag: usize, row: usize) -> f64 {
    row.checked_sub(lag).map_or(f64::NAN, |prior| kst_roc::<COMPLETE>(close(row), close(prior)))
}


#[cfg(test)]
mod tests {
    use crate::raw::codec_test_support::{capture_words, resume_batch};
    use crate::raw::indicators::test_support::*;
    use crate::{IndicatorCodec, IndicatorKernel};
    use crate::IndicatorOptions;

    #[test]
    fn final_state_declines_when_unseeded() {
        let budget = volas_core::budget::MemoryBudget::tracked();
        let mut ws = budget.try_reserve(0, "empty cumulative").unwrap();
        let empty = volas_core::Column::f64(Vec::new());
        for kind in [
            crate::metadata::CumulativeVolume::Pvt,
            crate::metadata::CumulativeVolume::Nvi,
            crate::metadata::CumulativeVolume::Pvi,
        ] {
            let codec = IndicatorCodec::new(IndicatorKernel::CumulativeVolume(kind), IndicatorOptions::default()).unwrap();
            let state = codec.capture(&[&empty, &empty], 0, 0..0, &mut ws).unwrap();
            assert_eq!(state.cursor().last_observation, None);
        }
        let (high, low, _) = ohlc(20);
        let mi_short = values(crate::indicators::mass_index(&col(&high), &col(&low), 25, 0, obs_options(), &mut volas_core::budget::MemoryBudget::tracked()).unwrap());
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
