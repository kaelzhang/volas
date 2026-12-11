//! Resumable forms of the group-B finite-window indicators: the running sums of each
//! full computation, in its exact operation order, so a resume of one row at a time is
//! bit-identical to recomputing the column. The per-bar terms are shared with the full
//! computations in the parent module.

use crate::admission::QuotientRecovery;
#[cfg(test)]
use crate::guard::state_after;
use crate::guard::{ring_push, Slide};
use crate::missing;
#[cfg(test)]
use crate::raw::indicators::{read_wma_state, wma_initial, FiniteComposition};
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
    workspace: Option<&AdmittedWorkspace>,
    live: u128,
) -> volas_core::Result<f64> {
    wvad_term_at([open[i], high[i], low[i], close[i], volume[i]], workspace, live)
}

fn wvad_term_at(
    reads: [f64; 5],
    workspace: Option<&AdmittedWorkspace>,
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
    workspace: Option<&AdmittedWorkspace>,
    live: u128,
) -> volas_core::Result<f64> {
    use volas_numeric::wide::Wide;
    if missing::any_of(&[o, h, l, c, v]) {
        return Ok(f64::NAN);
    }
    if h <= l {
        return Ok(0.0);
    }
    let spill = crate::admission::admit_wide_spill(1, workspace, live, "wvad quotient recovery")?;
    let memory = |_| volas_core::VolasError::Memory("cannot reserve wvad quotient recovery".into());
    let mut term = volas_numeric::quotient::QuotientSum::default();
    let mut location = volas_numeric::wide::WideSum::of(c);
    let mut range = volas_numeric::wide::WideSum::of(h);
    location.add_f64(-o);
    range.add_f64(-l);
    term.try_add_weighted_sum_ratio_in(location, range, Wide::of(v), &spill)
        .map_err(memory)?;
    term.divided_by(Wide::of(1.0), Some(&spill)).map_err(memory)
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

/// [`super::coppock`]'s state after the rows of `close`: its WMA's.
#[cfg(test)]
pub fn coppock_state(
    close: &[f64],
    w: usize,
    roc_long: usize,
    roc_short: usize,
    _origin: usize,
) -> volas_core::Result<Option<Vec<f64>>> {
    if w == 0 {
        return Ok(None);
    }
    crate::guard::try_state_after(wma_initial(), close.len(), |row, prev, next| {
        coppock_step_in(close, w, roc_long, roc_short, row, prev, next, None, 0)
    })
}

/// One row of [`super::coppock`] at `row`, from `state` into `next`.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub fn coppock_step_in(
    close: &[f64],
    w: usize,
    roc_long: usize,
    roc_short: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
    workspace: Option<&AdmittedWorkspace>,
    resident: u128,
) -> volas_core::Result<Option<f64>> {
    coppock_row::<false>(
        close,
        w,
        [roc_long, roc_short],
        row,
        state,
        next,
        &mut None,
        workspace,
        resident,
    )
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
    recovery: &mut Option<QuotientRecovery<true>>,
    workspace: Option<&AdmittedWorkspace>,
    live: u128,
) -> volas_core::Result<Option<f64>> {
    if w == 0 || row >= close.len() || state.len() != WMA_STATE || next.len() != WMA_STATE {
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
    workspace: Option<&AdmittedWorkspace>,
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
        |lag, j| {
            j.checked_sub(lag).map_or(f64::NAN, |prior| {
                let [current, prior] = [close(j), close(prior)];
                missing::term(
                    &[current, prior],
                    super::super::momentum::unguarded_roc_value(current, prior),
                )
            })
        },
        || {
            // The exact quotient owner takes a contiguous source. Materialize only
            // its current operand window, and only after the WMA detects recovery.
            let span = w + lags[0].max(lags[1]);
            let start = row + 1 - span;
            let mut retained = match workspace {
                Some(workspace) => workspace.alloc_vec(span, live)?,
                None => volas_core::reserve_rows(span, "weighted change recovery")?,
            };
            retained.extend((start..=row).map(&close));
            let live = live + retained.capacity() as u128 * size_of::<f64>() as u128;
            super::coppock_recover(&retained, w, lags, span - 1, &mut None, workspace, live)
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn coppock_step_from(
    w: usize,
    lags: [usize; 2],
    row: usize,
    state: &[f64],
    next: &mut [f64],
    workspace: Option<&AdmittedWorkspace>,
    live: u128,
    roc: impl Fn(usize, usize) -> f64,
    recover: impl FnOnce() -> volas_core::Result<f64>,
) -> volas_core::Result<Option<f64>> {
    let sum = |j| {
        let value = roc(lags[0], j) + roc(lags[1], j);
        if value.is_finite() {
            value
        } else {
            f64::NAN
        }
    };
    let mut staged = [0.0; WMA_STATE];
    let budget = workspace
        .and_then(AdmittedWorkspace::remaining_bytes)
        .map(|bytes| volas_numeric::SpillBudget::new(u128::from(bytes).saturating_sub(live)));
    let value = wma_row_in(w, row, &sum, state, &mut staged, budget.as_ref()).map_err(|_| {
        volas_core::VolasError::Memory(
            "weighted moving average recovery exceeds request capacity".into(),
        )
    })?;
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

/// [`super::relative_vigor`] (or its `signal`)'s state after the rows.
#[cfg(test)]
pub fn relative_vigor_state(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    signal: bool,
    origin: usize,
) -> Option<Vec<f64>> {
    if n == 0 {
        return None;
    }
    if !crate::missing::same_len(&[open, high, low, close]) {
        return None;
    }
    let mut init = Slide::<1>::initial(origin).repeat(2);
    init.resize(rvi_state_len(signal), 0.0);
    state_after(init, close.len(), |row, prev, next| {
        relative_vigor_step(open, high, low, close, n, signal, row, prev, next)
    })
}

/// One row of [`super::relative_vigor`] (or its `signal`) at `row`, from `state` into
/// `next`.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub fn relative_vigor_step(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    signal: bool,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    relative_vigor_row::<false>(open, high, low, close, n, signal, row, state, next)
}

volas_numeric::fma_dispatch! {
#[allow(clippy::too_many_arguments)]
pub(super) fn relative_vigor_row[const BOUNDED: bool]::[BOUNDED](
    open: &[f64], high: &[f64], low: &[f64], close: &[f64], n: usize, signal: bool,
    row: usize, state: &[f64], next: &mut [f64],
) -> Option<f64> {
    if !crate::missing::same_len(&[open, high, low, close]) { return None; }
    const S: usize = SMA_STATE;
    if row >= close.len() || state.len() != rvi_state_len(signal) || next.len() != state.len() {
        return None;
    }
    let difference = |a: f64, b: f64| if BOUNDED { a - b } else { missing::term(&[a, b], a - b) };
    let co = |j: usize| difference(close[j], open[j]);
    let hl = |j: usize| difference(high[j], low[j]);
    let mut staged = [0.0; 2 * S];
    let (n_num, rest) = staged.split_at_mut(S);
    let n_den = rest;
    let num = kernels::sma_step(n, row, |j| swma4_at(co, j), &state[..S], n_num)?;
    let den = kernels::sma_step(n, row, |j| swma4_at(hl, j), &state[S..2 * S], n_den)?;
    next[..2 * S].copy_from_slice(&staged);
    let rvi = super::rvi::rvi_ratio([num, den], [open, high, low, close], n, row);
    if !signal {
        return Some(rvi);
    }
    // the RVI at row j: `ring` holds rows `row-3 .. row-1`, oldest first
    let ring = &state[2 * S..];
    let at = |j: usize| if j == row { rvi } else { ring[3 - (row - j)] };
    let value = swma4_at(at, row);
    let value = if value.is_finite() || row < n.saturating_add(5) {
        value
    } else {
        super::rvi::rvi_signal_wide(swma4_rows(at, row), [open, high, low, close], n, row)
    };
    ring_push(ring, rvi, &mut next[2 * S..]);
    Some(value)
}
}

/// Width of the finite DKX projection checkpoint.
#[cfg(test)]
#[allow(dead_code)]
pub fn dkx_state_len(ma: Option<usize>) -> usize {
    FiniteComposition::dkx(ma).map_or(0, |operator| operator.state_words())
}

/// [`super::dkx`]'s state after the rows.
#[cfg(test)]
pub fn dkx_state(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    ma: Option<usize>,
    _origin: usize,
) -> Option<Vec<f64>> {
    if !crate::missing::same_len(&[open, high, low, close])
        || ma.is_some_and(|period| period == 0 || period > close.len())
    {
        return None;
    }
    FiniteComposition::dkx(ma)?.capture(close.len(), |slot, row| {
        [open, high, low, close][slot].get(row).copied()
    })
}

/// One row of [`super::dkx`] (or with `ma`, [`super::dkx_ma`]) at `row`, from `state` into `next`.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub fn dkx_step(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    ma: Option<usize>,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if !crate::missing::same_len(&[open, high, low, close]) || row >= close.len() {
        return None;
    }
    let operator = FiniteComposition::dkx(ma)?;
    let at = |slot: usize, row| [open, high, low, close][slot].get(row).copied();
    if row == 0 && state.len() == operator.state_words() && state.iter().all(|&word| word == 0.0) {
        operator.seed(row, at, next).ok().flatten()
    } else {
        operator.slice_step(row, at, state, next)
    }
}

/// [`super::wvad`]'s state after the rows: its rolling sum's.
#[cfg(test)]
pub fn wvad_state(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    n: usize,
    origin: usize,
) -> Option<Vec<f64>> {
    if n == 0 {
        return None;
    }
    if !crate::missing::same_len(&[open, high, low, close, volume]) {
        return None;
    }
    state_after(
        Slide::<1>::initial(origin),
        close.len(),
        |row, prev, next| wvad_step(open, high, low, close, volume, n, row, prev, next),
    )
}

volas_numeric::fma_dispatch! {
/// One row of [`super::wvad`] at `row`, from `state` into `next`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn wvad_step(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    n: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if !crate::missing::same_len(&[open, high, low, close, volume]) { return None; }
    if row >= close.len() {
        return None;
    }
    wvad_step_at(n, row, |j| [open[j], high[j], low[j], close[j], volume[j]], state, next)
}
}

pub(crate) fn wvad_step_at(
    period: usize,
    row: usize,
    bar: impl Fn(usize) -> [f64; 5],
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    super::super::math_ops::sum_internal_row(period, row, |j| wvad_term_at(bar(j), None, 0).expect("wvad quotient recovery"), state, next)
}

/// [`super::vr`]'s state after the rows: its three rolling sums'.
#[cfg(test)]
pub fn vr_state(
    close: &[f64],
    volume: &[f64],
    n: usize,
    origin: usize,
) -> volas_core::Result<Option<Vec<f64>>> {
    if n == 0 {
        return Ok(None);
    }
    if close.len() != volume.len() {
        return Ok(None);
    }
    crate::guard::try_state_after(
        Slide::<1>::initial(origin).repeat(3),
        close.len(),
        |row, prev, next| vr_step_in(close, volume, n, row, prev, next, None, 0),
    )
}

/// One row of [`super::vr`] at `row`, from `state` into `next`.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub fn vr_step_in(
    close: &[f64],
    volume: &[f64],
    n: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
    workspace: Option<&AdmittedWorkspace>,
    resident: u128,
) -> volas_core::Result<Option<f64>> {
    vr_row::<false>(
        close, volume, n, row, state, next, &mut None, workspace, resident,
    )
}

pub const VR_STATE_WORDS: usize = 3 * SMA_STATE;

volas_numeric::fma_dispatch! {
#[allow(clippy::too_many_arguments)]
pub(super) fn vr_row[const COMPLETE: bool]::[COMPLETE](
    close: &[f64], volume: &[f64], n: usize, row: usize, state: &[f64], next: &mut [f64],
    wide: &mut Option<[volas_numeric::window::SlidingWideSum; 2]>, workspace: Option<&AdmittedWorkspace>, live: u128,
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

    let bar = |j: usize| {
        if j == 0 { return [f64::NAN; 3]; }
        let [close, volume] = at(j);
        vr_bar::<false>(close, at(j - 1)[0], volume)
    };
    let mut means = [0.0; 3];
    for (channel, (mean, destination)) in means.iter_mut().zip(next.chunks_exact_mut(SMA_STATE)).enumerate() {
        let source = &state[channel * SMA_STATE..(channel + 1) * SMA_STATE];
        let slide = Slide::<1>::from_state(source).expect("validated volume-ratio slide");
        let Some(value) = slide.try_sma_internal_step(n, row, |j| bar(j)[channel],
            destination, Some(workspace), resident)? else { return Ok(None); };
        *mean = value;
    }
    if row < n { return Ok(None); }
    let (num, den) = super::vr_parts(means, super::vr_scale(n));
    if num.is_finite() && den.is_finite() && !super::ratio_operands_need_tail_recovery(num, den) {
        return Ok(Some(volas_numeric::algebra::ratio_product(num, den, 100.0)));
    }
    let memory = |_| volas_core::VolasError::Memory("cannot reserve volume ratio recovery".into());
    let (mut rings, _) = admit_wide_rings::<2>(n, Some(workspace), resident, "volume ratio recovery")?;
    let value = super::read_ratio(&mut rings, row, 100.0, |i| {
        let [up, down, flat] = bar(i);
        let half = Wide::new(flat, -1);
        [Wide::of(up) + half, Wide::of(down) + half]
    }).map_err(|_| memory(()))?;
    Ok(Some(value))
}
}

#[cfg(test)]
#[allow(dead_code)]
pub fn coppock_state_admits(w: usize, state: &[f64]) -> bool {
    read_wma_state(w, state).is_some()
}
#[cfg(test)]
#[allow(dead_code)]
pub fn relative_vigor_state_admits(n: usize, signal: bool, state: &[f64]) -> bool {
    state.len() == rvi_state_len(signal)
        && state[..2 * SMA_STATE]
            .chunks_exact(SMA_STATE)
            .all(|w| Slide::<1>::from_state_for(crate::guard::Order::AddDrop, n, w).is_some())
}
#[cfg(test)]
#[allow(dead_code)]
pub fn dkx_state_admits(ma: Option<usize>, state: &[f64]) -> bool {
    FiniteComposition::dkx(ma).is_some_and(|operator| operator.admits(state))
}
pub fn wvad_state_admits(n: usize, state: &[f64]) -> bool {
    Slide::<1>::from_state_for(crate::guard::Order::AddReadDrop, n, state).is_some()
}
pub fn vr_state_admits(n: usize, state: &[f64]) -> bool {
    state.len() == 3 * SMA_STATE
        && state
            .chunks_exact(SMA_STATE)
            .all(|w| Slide::<1>::from_state_for(crate::guard::Order::AddDrop, n, w).is_some())
}
