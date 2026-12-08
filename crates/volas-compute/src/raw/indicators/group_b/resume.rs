//! Resumable forms of the group-B finite-window indicators: the running sums of each
//! full computation, in its exact operation order, so a resume of one row at a time is
//! bit-identical to recomputing the column. The per-bar terms are shared with the full
//! computations in the parent module.

use crate::guard::{ring_push, state_after, Slide};
use crate::missing;
use crate::raw::indicators::{read_wma_state, wma_initial, wma_row, MaStage, WMA_STATE};
use crate::raw::kernels::{self, SMA_STATE};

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
    if value.is_finite() { value } else { swma4_wide(rows) }
}

/// The rows `[x(i), x(i−1), x(i−2), x(i−3)]` of [`swma4_at`].
#[inline(always)]
pub(super) fn swma4_rows(x: impl Fn(usize) -> f64, i: usize) -> [f64; 4] {
    [x(i), x(i - 1), x(i - 2), x(i - 3)]
}

/// [`swma4_at`] of its rows in plain arithmetic.
#[inline(always)]
pub(super) fn swma4_mean(rows: [f64; 4], can_cancel: impl Fn(f64) -> bool) -> f64 {
    volas_numeric::algebra::symmetric_four_mean(rows, |[a, b, c, d]| (a + 2.0 * b + 2.0 * c + d) / 6.0, can_cancel)
}

/// [`swma4_at`] of rows whose plain value is not finite.
#[cold]
#[inline(never)]
pub(super) fn swma4_wide(rows: [f64; 4]) -> f64 {
    // The source of this window may already have produced infinity.
    if rows.iter().all(|x| x.is_finite()) {
        volas_numeric::algebra::symmetric_four_mean_wide(rows, |rows| swma4_mean(rows, |_| true))
    } else {
        swma4_mean(rows, f64::is_finite)
    }
}

/// DKX's midpoint `(3·C + L + O + H) / 6` at `i`.
#[inline]
pub(super) fn dkx_mid(open: &[f64], high: &[f64], low: &[f64], close: &[f64], i: usize) -> f64 {
    let prices = dkx_prices(open, high, low, close, i);
    let value = dkx_mean(prices);
    // finite prices whose weighted sum overflows: weighted scaled into range
    if value.is_finite() { value } else { dkx_mid_wide(prices) }
}

/// The prices `[C, L, O, H]` of [`dkx_mid`] at `i`.
#[inline(always)]
pub(super) fn dkx_prices(open: &[f64], high: &[f64], low: &[f64], close: &[f64], i: usize) -> [f64; 4] {
    [close[i], low[i], open[i], high[i]]
}

/// [`dkx_mid`] of its prices in plain arithmetic.
#[inline(always)]
pub(super) fn dkx_mean([c, l, o, h]: [f64; 4]) -> f64 {
    (3.0 * c + l + o + h) / 6.0
}

/// [`dkx_mid`] of prices whose plain value is not finite.
#[cold]
#[inline(never)]
pub(super) fn dkx_mid_wide(prices: [f64; 4]) -> f64 {
    volas_numeric::algebra::recover_weighted_mean(prices, [3., 1., 1., 1.], 6, |rows| volas_numeric::scale::widened(rows, 1, dkx_mean))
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
pub(super) fn wvad_term(open: &[f64], high: &[f64], low: &[f64], close: &[f64], volume: &[f64], i: usize) -> f64 {
    let reads = [open[i], high[i], low[i], close[i], volume[i]];
    let value = wvad_plain::<false>(reads);
    if value.is_finite() { missing::term(&reads, value) } else { wvad_wide(reads) }
}

#[cold]
#[inline(never)]
pub(super) fn wvad_wide([o, h, l, c, v]: [f64; 5]) -> f64 {
    use volas_numeric::wide::Wide;
    if missing::any_of(&[o, h, l, c, v]) { return f64::NAN; }
    if h <= l { return 0.0; }
    let mut term = volas_numeric::quotient::QuotientSum::default();
    let mut location = volas_numeric::wide::WideSum::of(c);
    let mut range = volas_numeric::wide::WideSum::of(h);
    location.add_f64(-o);
    range.add_f64(-l);
    term.add_weighted_sum_ratio(location, range, Wide::of(v));
    term.divided_by(Wide::of(1.0))
}

/// VR's per-bar `(up, down, flat)` volumes at `i` (NaN at the first bar). They read the
/// close, the prior close and the volume, and are missing when one of them is (the
/// per-row term rule, [`missing::terms`]): a comparison with a missing close would read
/// as a flat day.
#[inline]
pub(super) fn vr_volumes<const COMPLETE: bool>(close: &[f64], volume: &[f64], i: usize) -> [f64; 3] {
    if i == 0 {
        return [f64::NAN; 3];
    }
    let (c, prev, v) = (close[i], close[i - 1], volume[i]);
    use std::hint::select_unpredictable;
    let (up, down) = (c > prev, c < prev);
    let split = [
        select_unpredictable(up, v, 0.0),
        select_unpredictable(down, v, 0.0),
        select_unpredictable(!(up | down), v, 0.0),
    ];
    if COMPLETE { split } else { missing::terms(&[c, prev, v], split) }
}

/// [`super::coppock`]'s state after the rows of `close`: its WMA's.
pub fn coppock_state(
    close: &[f64],
    w: usize,
    roc_long: usize,
    roc_short: usize,
    _origin: usize,
) -> Option<Vec<f64>> {
    if w == 0 { return None; }
    state_after(wma_initial(), close.len(), |row, prev, next| {
        coppock_step(close, w, roc_long, roc_short, row, prev, next)
    })
}

/// One row of [`super::coppock`] at `row`, from `state` into `next`.
pub fn coppock_step(
    close: &[f64],
    w: usize,
    roc_long: usize,
    roc_short: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    coppock_row::<false>(close, w, [roc_long, roc_short], row, state, next, &mut None, 0).ok().flatten()
}

#[doc(hidden)]
pub const COPPOCK_STATE_WORDS: usize = WMA_STATE;

#[allow(clippy::too_many_arguments)]
pub(super) fn coppock_row<const COMPLETE: bool>(
    close: &[f64], w: usize, lags: [usize; 2], row: usize, state: &[f64], next: &mut [f64],
    recovery: &mut Option<volas_numeric::window::SlidingQuotientSum<true>>, live: u128,
) -> volas_core::Result<Option<f64>> {
    if w == 0 || row >= close.len() || state.len() != WMA_STATE || next.len() != WMA_STATE {
        return Ok(None);
    }
    let [long, short] = lags;
    let sum = |j: usize| {
        crate::raw::indicators::momentum::unguarded_roc::<COMPLETE>(close, long, j)
            + crate::raw::indicators::momentum::unguarded_roc::<COMPLETE>(close, short, j)
    };
    let mut staged = [0.0; WMA_STATE];
    let Some(value) = wma_row(w, row, &sum, state, &mut staged) else { return Ok(None); };
    let first = long.max(short).saturating_add(w - 1);
    let value = if value.is_finite() || row < first { value } else {
        super::coppock_recover(close, w, lags, row, recovery, live)?
    };
    next.copy_from_slice(&staged);
    Ok(Some(value))
}

/// The length of [`super::relative_vigor`]'s state (its two SMAs), plus with `signal`
/// the last three RVI values its smoother reads.
#[doc(hidden)]
pub fn rvi_state_len(signal: bool) -> usize {
    2 * SMA_STATE + if signal { 3 } else { 0 }
}

/// [`super::relative_vigor`] (or its `signal`)'s state after the rows.
pub fn relative_vigor_state(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    signal: bool,
    origin: usize,
) -> Option<Vec<f64>> {
    if n == 0 { return None; }
    if !crate::missing::same_len(&[open, high, low, close]) { return None; }
    let mut init = Slide::<1>::initial(origin).repeat(2);
    init.resize(rvi_state_len(signal), 0.0);
    state_after(init, close.len(), |row, prev, next| {
        relative_vigor_step(open, high, low, close, n, signal, row, prev, next)
    })
}

/// One row of [`super::relative_vigor`] (or its `signal`) at `row`, from `state` into
/// `next`.
#[allow(clippy::too_many_arguments)]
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
    let num = kernels::sma_internal_step(n, row, |j| swma4_at(co, j), &state[..S], n_num)?;
    let den = kernels::sma_internal_step(n, row, |j| swma4_at(hl, j), &state[S..2 * S], n_den)?;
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

/// The length of [`super::dkx`]'s state (its WMA), plus with `ma` (the period of
/// [`super::dkx_ma`]) its SMA and the last `ma` DKX values that SMA reads.
#[doc(hidden)]
pub fn dkx_state_len(ma: Option<usize>) -> usize {
    ma.map_or(WMA_STATE, |m| (WMA_STATE + SMA_STATE).saturating_add(m))
}

pub(super) fn dkx_value(
    [open, high, low, close]: [&[f64]; 4], row: usize, ma: Option<usize>,
) -> f64 {
    let outer = ma.unwrap_or(1);
    if outer == 0 { return f64::NAN; }
    let Some(start) = (row + 1).checked_sub(outer).and_then(|j| j.checked_sub(19)) else {
        return f64::NAN;
    };
    super::super::trend::finite_linear::project(
        (start..=row).enumerate().flat_map(|(k, j)| {
            let first = (k + 1).saturating_sub(outer);
            let last = k.min(19);
            let weight = (last - first + 1) as f64 * (first + last + 2) as f64 * 0.5;
            dkx_prices(open, high, low, close, j).into_iter().zip([3.0, 1.0, 1.0, 1.0])
                .map(move |(value, factor)| (value, weight * factor))
        }),
        6.0 * 210.0 * outer as f64,
    )
}

/// [`super::dkx`] (or with `ma`, [`super::dkx_ma`])'s state after the rows.
pub fn dkx_state(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    ma: Option<usize>,
    origin: usize,
) -> Option<Vec<f64>> {
    if !crate::missing::same_len(&[open, high, low, close]) { return None; }
    let mut init = wma_initial();
    if let Some(m) = ma {
        init.extend(MaStage::new(m, 0)?.chained_initial(close.len(), origin)?);
    }
    state_after(init, close.len(), |row, prev, next| {
        dkx_step(open, high, low, close, ma, row, prev, next)
    })
}

/// One row of [`super::dkx`] (or with `ma`, [`super::dkx_ma`]) at `row`, from `state`
/// into `next`.
#[allow(clippy::too_many_arguments)]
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
    if !crate::missing::same_len(&[open, high, low, close]) { return None; }
    if row >= close.len() || state.len() != dkx_state_len(ma) || next.len() != state.len() {
        return None;
    }
    let mid = |j: usize| dkx_mid(open, high, low, close, j);
    let (n_wma, n_rest) = next.split_at_mut(WMA_STATE);
    let mut staged = [0.0; WMA_STATE];
    let dkx = wma_row(20, row, &mid, &state[..WMA_STATE], &mut staged)?;
    if let Some(m) = ma {
        MaStage::new(m, 0)?.step_chained(row, dkx_value([open, high, low, close], row, None), &state[WMA_STATE..], n_rest)?;
    }
    let value = if row + 1 < 20 { dkx } else { dkx_value([open, high, low, close], row, ma) };
    n_wma.copy_from_slice(&staged);
    Some(value)
}

/// [`super::wvad`]'s state after the rows: its rolling sum's.
pub fn wvad_state(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    n: usize,
    origin: usize,
) -> Option<Vec<f64>> {
    if n == 0 { return None; }
    if !crate::missing::same_len(&[open, high, low, close, volume]) { return None; }
    state_after(Slide::<1>::initial(origin), close.len(), |row, prev, next| {
        wvad_step(open, high, low, close, volume, n, row, prev, next)
    })
}

volas_numeric::fma_dispatch! {
/// One row of [`super::wvad`] at `row`, from `state` into `next`.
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
    super::super::math_ops::sum_internal_row(n, row, |j| wvad_term(open, high, low, close, volume, j), state, next)
}
}

/// [`super::vr`]'s state after the rows: its three rolling sums'.
pub fn vr_state(close: &[f64], volume: &[f64], n: usize, origin: usize) -> Option<Vec<f64>> {
    if n == 0 { return None; }
    if close.len() != volume.len() { return None; }
    state_after(Slide::<1>::initial(origin).repeat(3), close.len(), |row, prev, next| {
        vr_step(close, volume, n, row, prev, next)
    })
}

/// One row of [`super::vr`] at `row`, from `state` into `next`.
pub fn vr_step(close: &[f64], volume: &[f64], n: usize, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    vr_row::<false>(close, volume, n, row, state, next, &mut None, 0).ok().flatten()
}

#[doc(hidden)]
pub const VR_STATE_WORDS: usize = 3 * SMA_STATE;

volas_numeric::fma_dispatch! {
#[allow(clippy::too_many_arguments)]
pub(super) fn vr_row[const COMPLETE: bool]::[COMPLETE](
    close: &[f64], volume: &[f64], n: usize, row: usize, state: &[f64], next: &mut [f64],
    wide: &mut Option<[volas_numeric::window::SlidingWideSum; 2]>, live: u128,
) -> volas_core::Result<Option<f64>> {
    if close.len() != volume.len() { return Ok(None); }
    const S: usize = SMA_STATE;
    if row >= close.len() || state.len() != 3 * S || next.len() != 3 * S {
        return Ok(None);
    }
    let mut staged = [0.0; 3 * S];
    let mut means = [0.0; 3];
    for (k, mean) in means.iter_mut().enumerate() {
        let term = |j: usize| vr_volumes::<COMPLETE>(close, volume, j)[k];
        let Some(value) = kernels::sma_internal_step(n, row, term, &state[k * S..(k + 1) * S], &mut staged[k * S..(k + 1) * S]) else {
            return Ok(None);
        };
        *mean = value;
    }
    let value = super::vr_of(means, n, row, close, volume, wide, live)?;
    next.copy_from_slice(&staged);
    Ok(Some(value))
}
}

#[doc(hidden)]
pub fn coppock_state_admits(w: usize, state: &[f64]) -> bool {
    read_wma_state(w, state).is_some()
}
#[doc(hidden)]
pub fn relative_vigor_state_admits(n: usize, signal: bool, state: &[f64]) -> bool {
    state.len() == rvi_state_len(signal)
        && state[..2 * SMA_STATE]
            .chunks_exact(SMA_STATE)
            .all(|w| Slide::<1>::from_state_for(crate::guard::Order::AddDrop, n, w).is_some())
}
#[doc(hidden)]
pub fn dkx_state_admits(ma: Option<usize>, state: &[f64]) -> bool {
    state.len() == dkx_state_len(ma)
        && read_wma_state(20, &state[..WMA_STATE]).is_some()
        && ma.is_none_or(|m| MaStage::new(m, 0).is_some_and(|s| s.admits_chained(&state[WMA_STATE..])))
}
#[doc(hidden)]
pub fn wvad_state_admits(n: usize, state: &[f64]) -> bool {
    Slide::<1>::from_state_for(crate::guard::Order::AddReadDrop, n, state).is_some()
}
#[doc(hidden)]
pub fn vr_state_admits(n: usize, state: &[f64]) -> bool {
    state.len() == 3 * SMA_STATE
        && state
            .chunks_exact(SMA_STATE)
            .all(|w| Slide::<1>::from_state_for(crate::guard::Order::AddDrop, n, w).is_some())
}
