//! Resumable forms of the group-B finite-window indicators: the running sums of each
//! full computation, in its exact operation order, so a resume of one row at a time is
//! bit-identical to recomputing the column. The per-bar terms are shared with the full
//! computations in the parent module.

use volas_numeric::window::SlidingQuotientSum;
use crate::guard::{ring_push, Slide};
use crate::missing;
use crate::raw::indicators::{wma_row_in, WMA_STATE};
use crate::raw::kernels::{self, SMA_STATE};
use volas_core::materialization::AdmittedWorkspace;

/// The 4-bar symmetric weighted average of `x` at `i`, weights `[1, 2, 2, 1] / 6`
/// (NaN until 3 prior bars exist).
#[inline]
pub(super) fn swma4_at(x: impl Fn(usize) -> f64, i: usize) -> f64 {
    if i < 3 {
        return f64::NAN;
    }
    let rows = swma4_rows(x, i);
    let value = swma4_mean(rows, f64::is_finite);
    // finite rows whose weighted sum overflows: weighted scaled into range
    if value.is_finite() {
        value
    } else {
        swma4_wide(rows)
    }
}

/// The rows `[x(i), x(i−1), x(i−2), x(i−3)]` of [`swma4_at`].
#[inline(always)]
pub(super) fn swma4_rows(x: impl Fn(usize) -> f64, i: usize) -> [f64; 4] {
    [x(i), x(i - 1), x(i - 2), x(i - 3)]
}

/// [`swma4_at`] of its rows in plain arithmetic.
#[inline(always)]
pub(super) fn swma4_mean(rows: [f64; 4], can_cancel: impl Fn(f64) -> bool) -> f64 {
    crate::raw::indicators::symmetric_four_mean(
        rows,
        |[a, b, c, d]| (a + 2.0 * b + 2.0 * c + d) / 6.0,
        can_cancel,
    )
}

/// [`swma4_at`] of rows whose plain value is not finite.
#[cold]
#[inline(never)]
pub(super) fn swma4_wide(rows: [f64; 4]) -> f64 {
    // The source of this window may already have produced infinity.
    if rows.iter().all(|x| x.is_finite()) {
        crate::raw::indicators::symmetric_four_mean_wide(rows, |rows| swma4_mean(rows, |_| true))
    } else {
        swma4_mean(rows, f64::is_finite)
    }
}

/// WVAD's per-bar term `(C − O) / (H − L) · V`, with a no-flow bar at
/// nonpositive ranges. An overflowed range must also enter recovery because its
/// quotient could otherwise hide the overflow by rounding to zero.
#[inline(always)]
pub(super) fn wvad_plain<const WITHIN_BAND: bool>([o, h, l, c, v]: [f64; 5]) -> f64 {
    let range = h - l;
    if WITHIN_BAND {
        super::super::volume::range_flow_plain(c - o, range, v)
    } else {
        let flow = volas_numeric::algebra::checked_ratio_product(c - o, range, v);
        let flow = std::hint::select_unpredictable(range > 0.0, flow, 0.0);
        std::hint::select_unpredictable(range == f64::INFINITY, f64::NAN, flow)
    }
}

#[inline]
pub(super) fn wvad_term(
    [open, high, low, close, volume]: [&[f64]; 5],
    i: usize,
    workspace: &AdmittedWorkspace,
    live: u128,
) -> volas_core::Result<f64> {
    wvad_term_at([open[i], high[i], low[i], close[i], volume[i]], workspace, live)
}

fn wvad_term_at(
    reads: [f64; 5],
    workspace: &AdmittedWorkspace,
    live: u128,
) -> volas_core::Result<f64> {
    let value = wvad_plain::<false>(reads);
    if value.is_finite() {
        Ok(missing::term(&reads, value))
    } else {
        wvad_wide(reads, workspace, live)
    }
}

#[cold]
#[inline(never)]
pub(super) fn wvad_wide(
    [o, h, l, c, v]: [f64; 5],
    workspace: &AdmittedWorkspace,
    live: u128,
) -> volas_core::Result<f64> {
    use volas_numeric::wide::Wide;
    if missing::any_of(&[o, h, l, c, v]) {
        return Ok(f64::NAN);
    }
    if h <= l {
        return Ok(0.0);
    }
    let spill = crate::admission::admit_wide_spill(1, workspace, live)?;
    let memory = |_| crate::admission::spill_error(workspace, "wvad quotient recovery");
    let mut term = volas_numeric::quotient::QuotientSum::default();
    let (location, range) = wvad_exact_terms(o, h, l, c);
    term.try_add_weighted_expansion_ratio_in(&location, &range, Wide::of(v), &spill)
        .map_err(memory)?;
    term.try_total_in(&spill).map_err(memory)
}

fn wvad_exact_terms(o: f64, h: f64, l: f64, c: f64) -> (volas_numeric::wide::WideSum, volas_numeric::wide::WideSum) {
    use volas_numeric::wide::WideSum;
    let mut location = WideSum::of(c);
    let mut range = WideSum::of(h);
    location.add_f64(-o);
    range.add_f64(-l);
    (location, range)
}

/// VR's per-bar `(up, down, flat)` volumes at `i` (NaN at the first bar). They read the
/// close, the prior close and the volume, and are missing when one of them is (the
/// per-row term rule, [`missing::terms`]): a comparison with a missing close would read
/// as a flat day.
#[inline]
pub(super) fn vr_volumes<const COMPLETE: bool>(
    close: &[f64],
    volume: &[f64],
    i: usize,
) -> [f64; 3] {
    if i == 0 {
        return [f64::NAN; 3];
    }
    vr_bar::<COMPLETE>(close[i], close[i - 1], volume[i])
}

#[inline]
fn vr_bar<const COMPLETE: bool>(c: f64, prev: f64, v: f64) -> [f64; 3] {
    use std::hint::select_unpredictable;
    let (up, down) = (c > prev, c < prev);
    let split = [
        select_unpredictable(up, v, 0.0),
        select_unpredictable(down, v, 0.0),
        select_unpredictable(!(up | down), v, 0.0),
    ];
    if COMPLETE {
        split
    } else {
        missing::terms(&[c, prev, v], split)
    }
}

pub const COPPOCK_STATE_WORDS: usize = WMA_STATE;

#[allow(clippy::too_many_arguments)]
pub(super) fn coppock_row<const COMPLETE: bool>(
    close: &[f64],
    w: usize,
    lags: [usize; 2],
    row: usize,
    state: &[f64],
    next: &mut [f64],
    recovery: &mut Option<SlidingQuotientSum<true>>,
    workspace: &AdmittedWorkspace,
    live: u128,
) -> volas_core::Result<Option<f64>> {
    if row >= close.len() || state.len() != WMA_STATE || next.len() != WMA_STATE {
        return Ok(None);
    }
    coppock_step_from(
        w,
        lags,
        row,
        state,
        next,
        workspace,
        live,
        |lag, j| crate::raw::indicators::momentum::unguarded_roc::<COMPLETE>(close, lag, j),
        || super::coppock_recover(close, w, lags, row, recovery, workspace, live),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn coppock_step_at(
    close: impl Fn(usize) -> f64,
    w: usize,
    lags: [usize; 2],
    row: usize,
    state: &[f64],
    next: &mut [f64],
    workspace: &AdmittedWorkspace,
    live: u128,
) -> volas_core::Result<Option<f64>> {
    coppock_step_from(
        w,
        lags,
        row,
        state,
        next,
        workspace,
        live,
        |lag, j| coppock_roc(&close, lag, j),
        || {
            // The exact quotient owner takes a contiguous source. Materialize only
            // its current operand window, and only after the WMA detects recovery.
            let span = w + lags[0].max(lags[1]);
            let start = row + 1 - span;
            let mut retained = workspace.alloc_vec(span, live)?;
            retained.extend((start..=row).map(&close));
            let live = live + retained.capacity() as u128 * size_of::<f64>() as u128;
            super::coppock_recover(&retained, w, lags, span - 1, &mut None, workspace, live)
        },
    )
}

fn coppock_roc(close: &impl Fn(usize) -> f64, lag: usize, row: usize) -> f64 {
    row.checked_sub(lag).map_or(f64::NAN, |prior| {
        let [current, prior] = [close(row), close(prior)];
        missing::term(&[current, prior], super::super::momentum::unguarded_roc_value(current, prior))
    })
}

fn coppock_term(roc: &impl Fn(usize, usize) -> f64, lags: [usize; 2], row: usize) -> f64 {
    let value = roc(lags[0], row) + roc(lags[1], row);
    if value.is_finite() { value } else { f64::NAN }
}

pub(crate) fn coppock_checkpoint_matches(
    period: usize, lags: [usize; 2], seen: usize, close: impl Fn(usize) -> f64, state: &[f64],
) -> bool {
    let Some((sum, weighted, bad, count)) = crate::raw::indicators::read_wma_state(period, state)
    else { return false; };
    let age = seen.saturating_sub(lags[0].max(lags[1]));
    if count > age { return false; }
    let term = |row| coppock_term(&|lag, j| coppock_roc(&close, lag, j), lags, row);
    if (seen.saturating_sub(period)..seen - count).any(|row| term(row).is_finite()) {
        return false;
    }
    let mut expected = crate::raw::exact_average::Numerator::default();
    let mut expected_weighted = crate::raw::exact_average::Numerator::default();
    let mut gaps = 0;
    for (i, row) in (seen - count..seen).enumerate() {
        let value = term(row);
        if value.is_finite() {
            expected.add_product(value, 1);
            expected_weighted.add_product(value, i + 1);
        } else {
            gaps += 1;
        }
    }
    gaps == bad && expected.matches_sum(sum) && expected_weighted.matches_sum(weighted)
}

pub(crate) fn coppock_rebuild(
    period: usize, lags: [usize; 2], end: usize, close: impl Fn(usize) -> f64,
    previous_count: usize, skipped: usize, words: &mut [f64],
) {
    let term = |row| coppock_term(&|lag, j| coppock_roc(&close, lag, j), lags, row);
    let start = end.saturating_sub(period);
    let count = if previous_count == 0 {
        (start..end).find(|&row| term(row).is_finite()).map_or(0, |row| end - row)
    } else {
        previous_count.saturating_add(skipped).min(period)
    };
    let mut plain = crate::raw::exact_average::Numerator::default();
    let mut weighted = crate::raw::exact_average::Numerator::default();
    let mut bad = 0;
    for (index, row) in (end - count..end).enumerate() {
        let value = term(row);
        if value.is_finite() {
            plain.add_product(value, 1);
            weighted.add_product(value, index + 1);
        } else {
            bad += 1;
        }
    }
    words[..2].copy_from_slice(&plain.csum().state());
    words[2..4].copy_from_slice(&weighted.csum().state());
    words[4] = bad as f64;
    words[5] = count as f64;
}

#[allow(clippy::too_many_arguments)]
fn coppock_step_from(
    w: usize,
    lags: [usize; 2],
    row: usize,
    state: &[f64],
    next: &mut [f64],
    workspace: &AdmittedWorkspace,
    live: u128,
    roc: impl Fn(usize, usize) -> f64,
    recover: impl FnOnce() -> volas_core::Result<f64>,
) -> volas_core::Result<Option<f64>> {
    let sum = |j| coppock_term(&roc, lags, j);
    let mut staged = [0.0; WMA_STATE];
    let budget = crate::admission::admit_wide_spill(1, workspace, live)?;
    let value = wma_row_in(w, row, &sum, state, &mut staged, &budget)
        .map_err(|_| crate::admission::spill_error(workspace, "weighted moving average recovery"))?;
    let Some(value) = value else {
        return Ok(None);
    };
    let first = lags[0].max(lags[1]).saturating_add(w - 1);
    let value = if value.is_finite() || row < first {
        value
    } else {
        recover()?
    };
    next.copy_from_slice(&staged);
    Ok(Some(value))
}

/// The length of [`super::relative_vigor`]'s state (its two SMAs), plus with `signal`
/// the last three RVI values its smoother reads.
pub fn rvi_state_len(signal: bool) -> usize {
    2 * SMA_STATE + if signal { 3 } else { 0 }
}

volas_numeric::fma_dispatch! {
#[allow(clippy::too_many_arguments)]
pub(super) fn relative_vigor_row[const BOUNDED: bool]::[BOUNDED](
    open: &[f64], high: &[f64], low: &[f64], close: &[f64], n: usize, signal: bool,
    row: usize, state: &[f64], next: &mut [f64], workspace: &AdmittedWorkspace, live: u128,
) -> volas_core::Result<Option<f64>> {
    if !crate::missing::same_len(&[open, high, low, close]) { return Ok(None); }
    const S: usize = SMA_STATE;
    if row >= close.len() || state.len() != rvi_state_len(signal) || next.len() != state.len() {
        return Ok(None);
    }
    let difference = |a: f64, b: f64| if BOUNDED { a - b } else { missing::term(&[a, b], a - b) };
    let co = |j: usize| difference(close[j], open[j]);
    let hl = |j: usize| difference(high[j], low[j]);
    let mut staged = [0.0; 2 * S];
    let (n_num, rest) = staged.split_at_mut(S);
    let n_den = rest;
    let spill = crate::admission::admit_wide_spill(n, workspace, live)?;
    let memory = |_| crate::admission::spill_error(workspace, "rvi recovery");
    let Some(num) = kernels::sma_step(n, row, |j| swma4_at(co, j), &state[..S], n_num, &spill).map_err(memory)? else { return Ok(None); };
    let Some(den) = kernels::sma_step(n, row, |j| swma4_at(hl, j), &state[S..2 * S], n_den, &spill).map_err(memory)? else { return Ok(None); };
    next[..2 * S].copy_from_slice(&staged);
    let rvi = super::rvi::rvi_ratio([num, den], [open, high, low, close], n, row, workspace, live)?;
    if !signal {
        return Ok(Some(rvi));
    }
    // the RVI at row j: `ring` holds rows `row-3 .. row-1`, oldest first
    let ring = &state[2 * S..];
    let at = |j: usize| if j == row { rvi } else { ring[3 - (row - j)] };
    let value = swma4_at(at, row);
    let value = if value.is_finite() || row < n.saturating_add(5) {
        value
    } else {
        super::rvi::rvi_signal_wide(swma4_rows(at, row), [open, high, low, close], n, row, workspace, live)?
    };
    ring_push(ring, rvi, &mut next[2 * S..]);
    Ok(Some(value))
}
}

pub(crate) fn wvad_step_at(
    period: usize,
    row: usize,
    bar: impl Fn(usize) -> [f64; 5],
    state: &[f64],
    next: &mut [f64],
    workspace: &AdmittedWorkspace,
    resident: u128,
) -> volas_core::Result<Option<f64>> {
    let scratch = std::cell::OnceCell::new();
    let budget = || crate::admission::lazy_sum_recovery(&scratch, period, workspace, resident);
    super::super::math_ops::try_sum_row_with_terms(
        period, row, |j| wvad_term_at(bar(j), workspace, resident), state, next, workspace, budget,
    )
}

pub const VR_STATE_WORDS: usize = 3 * SMA_STATE;

volas_numeric::fma_dispatch! {
#[allow(clippy::too_many_arguments)]
pub(super) fn vr_row[const COMPLETE: bool]::[COMPLETE](
    close: &[f64], volume: &[f64], n: usize, row: usize, state: &[f64], next: &mut [f64],
    wide: &mut Option<[volas_numeric::window::SlidingWideSum; 2]>, workspace: &AdmittedWorkspace, live: u128,
) -> volas_core::Result<Option<f64>> {
    if close.len() != volume.len() { return Ok(None); }
    const S: usize = SMA_STATE;
    if row >= close.len() || state.len() != 3 * S || next.len() != 3 * S {
        return Ok(None);
    }
    let mut staged = [0.0; 3 * S];
    let mut means = [0.0; 3];
    let sma_live = live + wide.as_ref().map_or(0, |rings| {
        rings.iter().map(|ring| ring.storage_bytes() as u128).sum::<u128>()
    });
    for (k, mean) in means.iter_mut().enumerate() {
        let term = |j: usize| vr_volumes::<COMPLETE>(close, volume, j)[k];
        let Some(slide) = Slide::<1>::from_state(&state[k * S..(k + 1) * S]) else {
            return Ok(None);
        };
        let Some(value) = slide.try_sma_internal_step(
            n, row, term, &mut staged[k * S..(k + 1) * S], workspace, sma_live,
        )? else { return Ok(None); };
        *mean = value;
    }
    let value = super::vr_of(means, n, row, close, volume, wide, workspace, live)?;
    next.copy_from_slice(&staged);
    Ok(Some(value))
}
}

volas_numeric::fma_dispatch! {
/// Volume-ratio slide over retained observations, with recovery charged only when used.
pub(crate) fn vr_step_at(
    at: impl Fn(usize) -> [f64; 2], n: usize, row: usize, state: &[f64], next: &mut [f64],
    workspace: &AdmittedWorkspace, resident: u128,
) -> volas_core::Result<Option<f64>> {
    use volas_numeric::wide::Wide;
    use crate::admission::admit_wide_rings;

    let bar = |j| vr_term_at(&at, j);
    let mut means = [0.0; 3];
    for (channel, (mean, destination)) in means.iter_mut().zip(next.chunks_exact_mut(SMA_STATE)).enumerate() {
        let source = &state[channel * SMA_STATE..(channel + 1) * SMA_STATE];
        let slide = Slide::<1>::from_state(source).expect("validated volume-ratio slide");
        let Some(value) = slide.try_sma_internal_step(n, row, |j| bar(j)[channel],
            destination, workspace, resident)? else { return Ok(None); };
        *mean = value;
    }
    if row < n { return Ok(None); }
    let (num, den) = super::vr_parts(means, super::vr_scale(n));
    if num.is_finite() && den.is_finite() && !super::ratio_operands_need_tail_recovery(num, den) {
        return Ok(Some(volas_numeric::algebra::ratio_product(num, den, 100.0)));
    }
    let memory = |err| crate::admission::wide_window_error(workspace, "volume ratio recovery", err);
    let (mut rings, _) = admit_wide_rings::<2>(n, workspace, resident, "volume ratio recovery")?;
    let value = super::read_ratio(&mut rings, row, 100.0, |i| {
        let [up, down, flat] = bar(i);
        let half = Wide::new(flat, -1);
        [Wide::of(up) + half, Wide::of(down) + half]
    }).map_err(memory)?;
    Ok(Some(value))
}
}

pub(crate) fn vr_term_at(at: impl Fn(usize) -> [f64; 2], row: usize) -> [f64; 3] {
    if row == 0 { return [f64::NAN; 3]; }
    let [close, volume] = at(row);
    vr_bar::<false>(close, at(row - 1)[0], volume)
}

pub(crate) fn wvad_checkpoint(
    period: usize, seen: usize, bar: impl Fn(usize) -> [f64; 5], state: crate::guard::SlideRecord<'_>,
) -> bool {
    use volas_numeric::{quotient::QuotientSum, wide::Wide};
    state.check_fallible(
        crate::guard::Order::AddReadDrop, period, seen, |row| {
            let reads @ [o, h, l, c, v] = bar(row);
            let value = wvad_plain::<false>(reads);
            if value.is_finite() {
                return Some([missing::term(&reads, value)]);
            }
            if missing::any_of(&reads) { return Some([f64::NAN]); }
            if h <= l { return Some([0.0]); }
            let (location, range) = wvad_exact_terms(o, h, l, c);
            QuotientSum::try_project_weighted_ratio(&location, &range, Wide::of(v), &crate::admission::INLINE_SPILL).ok().map(|term| [term])
        },
    )
}
