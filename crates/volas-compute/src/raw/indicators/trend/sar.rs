//! Parabolic SAR and the extended SAREXT, with their state-carry resume.

// `!(minus_dm1 > 0.0)` is exact TA-Lib parity: the initial trend is long unless −DM1
// is strictly positive, so a zero *or NaN* −DM1 goes long. Rewriting to `<= 0.0` would
// flip the NaN case to short. The negated form is deliberate, not a style slip.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use volas_numeric::wide::Wide;
use crate::raw::smoothing::{ema, ema_blend_plain};
use volas_core::missing::INPUT_MAGNITUDE_LIMIT;

// An input proof bounds previous/current prices and EP by INPUT_MAGNITUDE_LIMIT.
// After an offset of at most that limit, a reversal stop is within half STOP_LIMIT.
// When |stop| <= STOP_LIMIT/2, a [0, 1] step toward EP stays within STOP_LIMIT,
// even allowing rounding of the difference. Beyond half, the difference opposes
// stop and has magnitude <= 2*|stop|, so the step cannot increase its magnitude.
const STOP_LIMIT: f64 = 4.0 * INPUT_MAGNITUDE_LIMIT * INPUT_MAGNITUDE_LIMIT;

fn non_negative_finite(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

/// SAR's admitted acceleration parameters, with the step capped by the maximum.
#[derive(Clone, Copy)]
struct SarParams {
    af_init: f64,
    maximum: f64,
}

impl SarParams {
    fn admit(acceleration: f64, maximum: f64) -> Option<Self> {
        if !non_negative_finite(acceleration) || !non_negative_finite(maximum) {
            return None;
        }
        Some(Self { af_init: acceleration.min(maximum), maximum })
    }
}

fn bounded_nonunit_acceleration(af: f64) -> bool {
    (0.0..1.0).contains(&af)
}

fn bounded_prices_in_state(ep: f64, stop: f64, high: f64, low: f64) -> bool {
    stop.abs() <= STOP_LIMIT
        && [ep, high, low].into_iter().all(|price| price.abs() <= INPUT_MAGNITUDE_LIMIT)
}

#[inline(always)]
fn project_stop<const PROVEN: bool>(stop: f64, ep: f64, af: f64) -> f64 {
    if PROVEN { ema_blend_plain(stop, ep, af) } else { ema(stop, ep, af) }
}

/// Parabolic SAR (TA-Lib SAR). Faithful port of TA-Lib's recurrence: initial trend is
/// chosen from the first bar's −DM1; each step trails the stop by `af·(ep − sar)`,
/// `af` ramping by `acceleration` (capped at `maximum`) on every new extreme, resetting
/// on a reversal; the SAR is clamped within the prior two bars' range. Default
/// acceleration 0.02, maximum 0.2; lookback 1. Both parameters must be finite and
/// non-negative, otherwise every output row is NaN. (TA-Lib applies no rounding.)
pub fn sar(high: &[f64], low: &[f64], acceleration: f64, maximum: f64) -> Vec<f64> {
    sar_with(high, low, acceleration, maximum, false)
}

/// SAR with a cached proof that both input columns are within `INPUT_MAGNITUDE_LIMIT`.
#[doc(hidden)]
pub fn sar_with(high: &[f64], low: &[f64], acceleration: f64, maximum: f64, bounded: bool) -> Vec<f64> {
    if high.len() != low.len() { return Vec::new(); }
    let n = high.len();
    let Some(p) = SarParams::admit(acceleration, maximum) else {
        return vec![f64::NAN; n];
    };
    let mut out = crate::buf::OutBuf::warmup(n, 1);
    if n >= 2 {
        let mut st = sar_seed([high[0], low[0]], [high[1], low[1]], p.af_init);
        // SAFETY: `sar_rows` emits only rows of `high`, whose length is the buffer's.
        sar_rows([high, low], 1, &mut st, p, bounded, |i, value| unsafe { out.set(i, value) });
    }
    out.finish()
}

// SAR state-carry: the whole history compresses into the recurrence's loop state as of the
// last valid bar — `[is_long, af, ep, sar, prev_high, prev_low]`, where `prev_high`/`prev_low`
// are bar `from-1`'s high/low (the `new_high`/`new_low` that become `prev_*` at the next bar).
// The step reads only `high/low[from..]` plus this state, so a resume never indexes before
// `from` — sound after a head-dropping slice. A resume at `from < 2` (the SAR bootstrap reads
// bars 0 and 1) returns `None` and falls back; `sar_final_state` likewise returns `None` when
// `n < 2` (the column is all-NaN, no state to carry).

/// Final SAR state `[is_long, af, ep, sar, prev_high, prev_low]` after a full [`sar`] compute,
/// or `None` when `n < 2` (SAR never produces a value). Replays [`sar`]'s exact recurrence and
/// captures the loop variables as of the last bar (`n-1`) — i.e. the entering state for bar `n`.
pub fn sar_final_state(
    high: &[f64],
    low: &[f64],
    acceleration: f64,
    maximum: f64,
) -> Option<Vec<f64>> {
    sar_final_state_with(high, low, acceleration, maximum, false)
}

/// Capture SAR state with the same input proof as [`sar_with`].
#[doc(hidden)]
pub fn sar_final_state_with(
    high: &[f64],
    low: &[f64],
    acceleration: f64,
    maximum: f64,
    bounded: bool,
) -> Option<Vec<f64>> {
    if high.len() != low.len() || high.len() < 2 {
        return None;
    }
    let p = SarParams::admit(acceleration, maximum)?;
    let mut st = sar_seed([high[0], low[0]], [high[1], low[1]], p.af_init);
    sar_rows([high, low], 1, &mut st, p, bounded, |_, _| {});
    Some(st.to_vec())
}

/// Resume [`sar`] from `state = [is_long, af, ep, sar, prev_high, prev_low]` (as of row
/// `from - 1`) over rows `[from, n)`, bit-identical to a full recompute. `None` at `from < 2`
/// (the bootstrap needs bars 0 and 1, never re-run here). Reads only `high/low[from..]`; the
/// prior bar's extremes come from the carried state.
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn sar_resume(
    high: &[f64],
    low: &[f64],
    acceleration: f64,
    maximum: f64,
    from: usize,
    state: &[f64],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    sar_resume_with(high, low, acceleration, maximum, from, state, out, false)
}

/// Resume SAR with an input range proof. The carried prices are checked independently.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn sar_resume_with(
    high: &[f64],
    low: &[f64],
    acceleration: f64,
    maximum: f64,
    from: usize,
    state: &[f64],
    out: &mut Vec<f64>,
    bounded: bool,
) -> Option<Vec<f64>> {
    if high.len() != low.len() || from < 2 || from > high.len() {
        return None;
    }
    let p = SarParams::admit(acceleration, maximum)?;
    let mut st = read_sar_state_in::<false>(state)?;
    out.reserve(high.len().saturating_sub(from));
    sar_rows([high, low], from, &mut st, p, bounded, |_, value| out.push(value));
    Some(st.to_vec())
}

#[inline(always)]
fn sar_rows(
    [high, low]: [&[f64]; 2],
    from: usize,
    state: &mut [f64; 6],
    p: SarParams,
    bounded: bool,
    mut emit: impl FnMut(usize, f64),
) {
    let [_, af, ep, stop, previous_high, previous_low] = *state;
    if bounded && bounded_nonunit_acceleration(p.maximum)
        && bounded_nonunit_acceleration(af) && bounded_prices_in_state(ep, stop, previous_high, previous_low)
    {
        proven_rows([high, low], from, state, |state, prices, bar| {
            sar_advance::<true>(state, prices, bar, p.af_init, p.maximum)
        }, emit);
    } else {
        for i in from..high.len() {
            emit(i, sar_step(state, high[i], low[i], p.af_init, p.maximum));
        }
    }
}

/// SAR's bootstrap direction from the one-period −DM at bar 1: a positive −DM ⇒ short.
#[inline]
fn sar_starts_long([first_high, first_low]: [f64; 2], [high, low]: [f64; 2]) -> bool {
    let (mut diff_p, mut diff_m) = (high - first_high, first_low - low);
    if diff_p == f64::INFINITY && diff_m == f64::INFINITY {
        diff_p = high * 0.5 - first_high * 0.5;
        diff_m = first_low * 0.5 - low * 0.5;
    }
    let minus_dm1 = if diff_m > 0.0 && diff_p < diff_m { diff_m } else { 0.0 };
    !(minus_dm1 > 0.0)
}

/// SAR's state entering bar 1 (`n >= 2`): the bootstrap direction, its stop and extreme
/// point, and bar 1 "cheated" in as the prior bar (as TA-Lib does).
fn sar_seed(first: [f64; 2], bar: [f64; 2], af_init: f64) -> [f64; 6] {
    let is_long = sar_starts_long(first, bar);
    let [high, low] = bar;
    let (ep, sar) = if is_long { (high, first[1]) } else { (low, first[0]) };
    [is_long as u8 as f64, af_init, ep, sar, high, low]
}

/// Limit a stop to the prior and current bar's range, in TA-Lib's comparison order.
/// A computed NaN stop stays NaN; `f64::min` / `max` would replace it with a price.
/// Shared by SAR and SAREXT, for reversals and ordinary steps alike.
#[inline]
fn sar_limit(mut stop: f64, previous: f64, current: f64, long: bool) -> f64 {
    if if long { stop > previous } else { stop < previous } {
        stop = previous;
    }
    if if long { stop > current } else { stop < current } {
        stop = current;
    }
    stop
}

/// The direction and price constraints after testing this bar for a reversal.
struct Trail {
    long: bool,
    reverses: bool,
    previous: f64,
    current: f64,
    extreme: f64,
}

impl Trail {
    #[inline(always)]
    fn crosses(long: bool, stop: f64, [high, low]: [f64; 2]) -> bool {
        if long { low <= stop } else { high >= stop }
    }

    #[inline(always)]
    fn at(long: bool, stop: f64, previous: [f64; 2], prices: [f64; 2]) -> Self {
        let reverses = Self::crosses(long, stop, prices);
        Self::new(long ^ reverses, reverses, previous, prices)
    }

    #[inline(always)]
    fn new(long: bool, reverses: bool, [prev_high, prev_low]: [f64; 2], [high, low]: [f64; 2]) -> Self {
        let (previous, current, extreme) = if long {
            (prev_low, low, high)
        } else {
            (prev_high, high, low)
        };
        Self { long, reverses, previous, current, extreme }
    }

    #[inline(always)]
    fn extends(&self, ep: f64) -> bool {
        if self.long { self.extreme > ep } else { self.extreme < ep }
    }

    #[inline(always)]
    fn limit<const PROVEN: bool>(&self, stop: f64) -> f64 {
        if !PROVEN {
            return sar_limit(stop, self.previous, self.current, self.long);
        }
        // Finite bounds can be compared before the projection is ready. Keep the
        // previous bar on ties, including opposite signs of zero.
        if self.long {
            let limit = if self.current < self.previous { self.current } else { self.previous };
            if stop > limit { limit } else { stop }
        } else {
            let limit = if self.current > self.previous { self.current } else { self.previous };
            if stop < limit { limit } else { stop }
        }
    }
}

// The two SAR states have a common trailing [stop, previous_high, previous_low].
// Stay in a direction's loop until price crosses its stop. Returning to the
// caller at that crossing prevents the continuation from speculating a reversal
// projection and keeps the direction's arithmetic constant within its loop.
#[inline(always)]
fn proven_rows<const N: usize>(
    [high, low]: [&[f64]; 2],
    from: usize,
    state: &mut [f64; N],
    mut advance: impl FnMut(&mut [f64; N], [f64; 2], Trail) -> f64,
    mut emit: impl FnMut(usize, f64),
) {
    if from >= high.len() {
        return;
    }
    let mut bars = (from..).zip(high[from..].iter().zip(&low[from..high.len()]));
    let mut long = state[0] != 0.0;
    loop {
        let reversed = if long {
            direction_rows::<true, N>(&mut bars, state, &mut advance, &mut emit)
        } else {
            direction_rows::<false, N>(&mut bars, state, &mut advance, &mut emit)
        };
        if !reversed {
            break;
        }
        long = !long;
    }
}

#[inline(always)]
fn direction_rows<'a, const LONG: bool, const N: usize>(
    bars: &mut impl Iterator<Item = (usize, (&'a f64, &'a f64))>,
    state: &mut [f64; N],
    advance: &mut impl FnMut(&mut [f64; N], [f64; 2], Trail) -> f64,
    emit: &mut impl FnMut(usize, f64),
) -> bool {
    for (i, (&high, &low)) in bars {
        let price = [high, low];
        let previous = [state[N - 2], state[N - 1]];
        if Trail::crosses(LONG, state[N - 3], price) {
            emit(i, advance(state, price, Trail::new(!LONG, true, previous, price)));
            return true;
        }
        emit(i, advance(state, price, Trail::new(LONG, false, previous, price)));
    }
    false
}

/// One SAR bar — the full computation, [`sar_final_state`], [`sar_resume`] and
/// [`sar_resume_one`] all advance by it, so they cannot drift:
/// advances `st = [is_long, af, ep, sar, prev_high, prev_low]` over the bar
/// `(new_high, new_low)` and returns the bar's stop.
#[inline(always)]
fn sar_step(st: &mut [f64; 6], new_high: f64, new_low: f64, af_init: f64, maximum: f64) -> f64 {
    let [l, _, _, sar, prev_high, prev_low] = *st;
    let bar = Trail::at(l != 0.0, sar, [prev_high, prev_low], [new_high, new_low]);
    sar_advance::<false>(st, [new_high, new_low], bar, af_init, maximum)
}

#[inline(always)]
fn sar_advance<const PROVEN: bool>(
    st: &mut [f64; 6], [new_high, new_low]: [f64; 2], bar: Trail, af_init: f64, maximum: f64,
) -> f64 {
    let [_, mut af, mut ep, mut sar, ..] = *st;
    if bar.reverses {
        sar = bar.limit::<PROVEN>(ep);
        af = af_init;
        ep = bar.extreme;
    } else if bar.extends(ep) {
        ep = bar.extreme;
        af = (af + af_init).min(maximum);
    }
    // Select the inputs first, so just one projection runs for each bar.
    let next = bar.limit::<PROVEN>(project_stop::<PROVEN>(sar, ep, af));
    *st = [f64::from(bar.long), af, ep, next, new_high, new_low];
    sar
}

/// Parabolic SAR Extended (TA-Lib SAREXT). As [`sar`], but with separate long/short
/// acceleration (init/step/max), an optional start value (`>0` forces an initial long at
/// that level, `<0` an initial short at `|start|`, `0` = SAR's directional bootstrap), an
/// `offset_on_reverse` that nudges the stop on each reversal, and a **signed** output —
/// negative while short, positive while long — so reversals are visible. Lookback 1.
/// `start_value` must be finite; `offset_on_reverse` and all acceleration parameters must
/// be finite and non-negative, otherwise every output row is NaN.
#[allow(clippy::too_many_arguments)]
pub fn sarext(
    high: &[f64],
    low: &[f64],
    start_value: f64,
    offset_on_reverse: f64,
    accel_init_long: f64,
    accel_long: f64,
    accel_max_long: f64,
    accel_init_short: f64,
    accel_short: f64,
    accel_max_short: f64,
) -> Vec<f64> {
    sarext_with(
        high, low, start_value, offset_on_reverse, accel_init_long, accel_long,
        accel_max_long, accel_init_short, accel_short, accel_max_short, false,
    )
}

/// SAREXT with a cached proof that both input columns are within `INPUT_MAGNITUDE_LIMIT`.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn sarext_with(
    high: &[f64],
    low: &[f64],
    start_value: f64,
    offset_on_reverse: f64,
    accel_init_long: f64,
    accel_long: f64,
    accel_max_long: f64,
    accel_init_short: f64,
    accel_short: f64,
    accel_max_short: f64,
    bounded: bool,
) -> Vec<f64> {
    sarext_pass_with(
        high, low, start_value, offset_on_reverse, accel_init_long, accel_long,
        accel_max_long, accel_init_short, accel_short, accel_max_short, bounded, &mut (),
    )
}

/// Produce SAREXT values and the continuation states of that same pass.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn sarext_pass_with<S: crate::pass::StateSink>(
    high: &[f64],
    low: &[f64],
    start_value: f64,
    offset_on_reverse: f64,
    accel_init_long: f64,
    accel_long: f64,
    accel_max_long: f64,
    accel_init_short: f64,
    accel_short: f64,
    accel_max_short: f64,
    bounded: bool,
    states: &mut S,
) -> Vec<f64> {
    if high.len() != low.len() { return Vec::new(); }
    let n = high.len();
    let Some(p) = SarextParams::admit_with_start(
        start_value, offset_on_reverse, accel_init_long, accel_long, accel_max_long,
        accel_init_short, accel_short, accel_max_short,
    ) else {
        return vec![f64::NAN; n];
    };
    if n < 2 { return vec![f64::NAN; n]; }
    let st = sarext_seed([high[0], low[0]], [high[1], low[1]], start_value, &p);
    sarext_capture_rows(high, low, st, &p, bounded, states)
}

#[inline(always)]
fn sarext_capture_rows(
    high: &[f64],
    low: &[f64],
    mut st: [f64; 7],
    params: &SarextParams,
    bounded: bool,
    states: &mut impl crate::pass::StateSink,
) -> Vec<f64> {
    let n = high.len();
    let mut out = crate::buf::OutBuf::warmup(n, 1);
    let mut from = 1;
    while from < n {
        let end = states.next_end(from + 1, n);
        // SAFETY: `sarext_rows` emits only rows of `high[..end]`, a prefix of the buffer's `n` rows.
        if sarext_rows([&high[..end], &low[..end]], from, &mut st, params, bounded, |i, value| unsafe { out.set(i, value) }).is_none() {
            states.restart();
            return vec![f64::NAN; n];
        }
        states.record(end - 1, n, |words| words.extend_from_slice(&st));
        from = end;
    }
    out.finish()
}

// SAREXT state-carry: like SAR, but carry both per-direction acceleration factors —
// `[direction, af_long, af_short, ep, sar, prev_high, prev_low]`. The inactive direction's `af`
// is preserved across the active run (only ramped while in that direction, reset to its init on
// re-entry), so both must be carried for a bit-exact resume. `start_value` only steers the bar-1
// bootstrap, so it is irrelevant to a resume (`from >= 2`) and not threaded through `*_resume`;
// `offset_on_reverse` and the long/short accel step/cap still are. A resume at `from < 2` falls
// back (`None`), as does `*_final_state` when `n < 2`.

/// Final SAREXT state `[direction, af_long, af_short, ep, sar, prev_high, prev_low]` after a full
/// [`sarext`] compute, or `None` when `n < 2`. Replays [`sarext`]'s exact recurrence and captures
/// the loop variables as of the last bar (`n-1`) — the entering state for bar `n`.
#[allow(clippy::too_many_arguments)]
pub fn sarext_final_state(
    high: &[f64],
    low: &[f64],
    start_value: f64,
    offset_on_reverse: f64,
    accel_init_long: f64,
    accel_long: f64,
    accel_max_long: f64,
    accel_init_short: f64,
    accel_short: f64,
    accel_max_short: f64,
) -> Option<Vec<f64>> {
    sarext_final_state_with(
        high, low, start_value, offset_on_reverse, accel_init_long, accel_long,
        accel_max_long, accel_init_short, accel_short, accel_max_short, false,
    )
}

/// Capture SAREXT state with the same input proof as [`sarext_with`].
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn sarext_final_state_with(
    high: &[f64],
    low: &[f64],
    start_value: f64,
    offset_on_reverse: f64,
    accel_init_long: f64,
    accel_long: f64,
    accel_max_long: f64,
    accel_init_short: f64,
    accel_short: f64,
    accel_max_short: f64,
    bounded: bool,
) -> Option<Vec<f64>> {
    if high.len() != low.len() || high.len() < 2 {
        return None;
    }
    let p = SarextParams::admit_with_start(
        start_value, offset_on_reverse, accel_init_long, accel_long, accel_max_long,
        accel_init_short, accel_short, accel_max_short,
    )?;
    let mut st = sarext_seed([high[0], low[0]], [high[1], low[1]], start_value, &p);
    sarext_rows([high, low], 1, &mut st, &p, bounded, |_, _| {})?;
    Some(st.to_vec())
}

/// Resume [`sarext`] from `state = [direction, af_long, af_short, ep, sar, prev_high, prev_low]`
/// (as of row `from - 1`) over rows `[from, n)`, bit-identical to a full recompute. `None` at
/// `from < 2`. `start_value` is omitted (it only steers the bar-1 bootstrap, never re-run here).
/// Reads only `high/low[from..]`; the prior bar's extremes come from the carried state.
#[allow(clippy::too_many_arguments)]
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn sarext_resume(
    high: &[f64],
    low: &[f64],
    offset_on_reverse: f64,
    accel_init_long: f64,
    accel_long: f64,
    accel_max_long: f64,
    accel_init_short: f64,
    accel_short: f64,
    accel_max_short: f64,
    from: usize,
    state: &[f64],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    sarext_resume_with(
        high, low, offset_on_reverse, accel_init_long, accel_long, accel_max_long,
        accel_init_short, accel_short, accel_max_short, from, state, out, false,
    )
}

/// Resume SAREXT with an input range proof and check the carried stop separately.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn sarext_resume_with(
    high: &[f64],
    low: &[f64],
    offset_on_reverse: f64,
    accel_init_long: f64,
    accel_long: f64,
    accel_max_long: f64,
    accel_init_short: f64,
    accel_short: f64,
    accel_max_short: f64,
    from: usize,
    state: &[f64],
    out: &mut Vec<f64>,
    bounded: bool,
) -> Option<Vec<f64>> {
    if high.len() != low.len() || from < 2 || from > high.len() {
        return None;
    }
    let p = SarextParams::admit(
        offset_on_reverse, accel_init_long, accel_long, accel_max_long, accel_init_short,
        accel_short, accel_max_short,
    )?;
    let mut st = read_sarext_state_in::<false>(state)?;
    let at = out.len();
    out.reserve(high.len().saturating_sub(from));
    if sarext_rows([high, low], from, &mut st, &p, bounded, |_, value| out.push(value)).is_none() {
        out.truncate(at);
        return None;
    }
    Some(st.to_vec())
}

#[inline(always)]
fn sarext_rows(
    [high, low]: [&[f64]; 2],
    from: usize,
    state: &mut [f64; 7],
    params: &SarextParams,
    bounded: bool,
    mut emit: impl FnMut(usize, f64),
) -> Option<()> {
    let [direction, af_long, af_short, ep, stop, previous_high, previous_low] = *state;
    if bounded && params.proves_projection() && (0.0..=1.0).contains(&direction)
        && bounded_nonunit_acceleration(af_long) && bounded_nonunit_acceleration(af_short)
        && bounded_prices_in_state(ep, stop, previous_high, previous_low)
    {
        proven_rows([high, low], from, state, |state, prices, bar| {
            sarext_advance_proven(state, prices, bar, params)
        }, emit);
    } else {
        for i in from..high.len() {
            emit(i, sarext_step(state, high[i], low[i], params)?);
        }
    }
    Some(())
}

/// SAREXT's admitted parameters, with each acceleration capped by its maximum.
struct SarextParams {
    offset_on_reverse: f64,
    af_long_init: f64,
    accel_long: f64,
    accel_max_long: f64,
    af_short_init: f64,
    accel_short: f64,
    accel_max_short: f64,
}

impl SarextParams {
    #[allow(clippy::too_many_arguments)]
    fn admit(
        offset_on_reverse: f64,
        accel_init_long: f64,
        accel_long: f64,
        accel_max_long: f64,
        accel_init_short: f64,
        accel_short: f64,
        accel_max_short: f64,
    ) -> Option<Self> {
        if ![
            offset_on_reverse,
            accel_init_long,
            accel_long,
            accel_max_long,
            accel_init_short,
            accel_short,
            accel_max_short,
        ]
        .into_iter()
        .all(non_negative_finite)
        {
            return None;
        }
        Some(SarextParams {
            offset_on_reverse,
            af_long_init: accel_init_long.min(accel_max_long),
            accel_long: accel_long.min(accel_max_long),
            accel_max_long,
            af_short_init: accel_init_short.min(accel_max_short),
            accel_short: accel_short.min(accel_max_short),
            accel_max_short,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn admit_with_start(
        start_value: f64,
        offset_on_reverse: f64,
        accel_init_long: f64,
        accel_long: f64,
        accel_max_long: f64,
        accel_init_short: f64,
        accel_short: f64,
        accel_max_short: f64,
    ) -> Option<Self> {
        if !start_value.is_finite() {
            return None;
        }
        Self::admit(
            offset_on_reverse, accel_init_long, accel_long, accel_max_long, accel_init_short,
            accel_short, accel_max_short,
        )
    }

    fn proves_projection(&self) -> bool {
        self.offset_on_reverse <= INPUT_MAGNITUDE_LIMIT
            && bounded_nonunit_acceleration(self.accel_max_long)
            && bounded_nonunit_acceleration(self.accel_max_short)
    }
}

/// SAREXT's state entering bar 1 (`n >= 2`): a non-zero `start_value` forces the initial
/// direction (and, its magnitude, the stop), else SAR's bootstrap; bar 1 is "cheated" in
/// as the prior bar.
fn sarext_seed(first: [f64; 2], bar: [f64; 2], start_value: f64, p: &SarextParams) -> [f64; 7] {
    let is_long = if start_value == 0.0 { sar_starts_long(first, bar) } else { start_value > 0.0 };
    let [high, low] = bar;
    let (ep, sar) = if start_value == 0.0 {
        if is_long { (high, first[1]) } else { (low, first[0]) }
    } else if start_value > 0.0 {
        (high, start_value)
    } else {
        (low, start_value.abs())
    };
    [is_long as u8 as f64, p.af_long_init, p.af_short_init, ep, sar, high, low]
}

/// One SAREXT bar for compute, final-state capture and all resumes.
#[inline(always)]
fn sarext_step(st: &mut [f64; 7], new_high: f64, new_low: f64, p: &SarextParams) -> Option<f64> {
    let [direction, _, _, _, sar, prev_high, prev_low] = *st;
    // Ordinary direction words are 0 and 1. A wide stop stores its exponent here.
    let power = if (0.0..=1.0).contains(&direction) { 0.0 } else { direction.abs() - 2.0 };
    let value = if power == 0.0 { sar } else { sarext_wide_value([sar, power])? };
    let bar = Trail::at(direction > 0.0, value, [prev_high, prev_low], [new_high, new_low]);
    sarext_advance(st, [new_high, new_low], bar, power, p)
}

#[inline(always)]
fn sarext_update<const PROVEN: bool>(
    st: &[f64; 7], bar: &Trail, power: f64, p: &SarextParams,
) -> ([f64; 2], f64, f64, f64, f64) {
    let [_, mut af_long, mut af_short, mut ep, sar, ..] = *st;
    let mut af = if bar.long { af_long } else { af_short };
    let words = if bar.reverses {
        let stop = bar.limit::<PROVEN>(ep);
        ep = bar.extreme;
        af = if bar.long { p.af_long_init } else { p.af_short_init };
        sarext_shift::<PROVEN>(stop, p.offset_on_reverse, bar.long)
    } else {
        if bar.extends(ep) {
            ep = bar.extreme;
            af = if bar.long {
                (af + p.accel_long).min(p.accel_max_long)
            } else {
                (af + p.accel_short).min(p.accel_max_short)
            };
        }
        [sar, power]
    };
    if bar.long {
        af_long = af;
    } else {
        af_short = af;
    }
    (words, af_long, af_short, ep, af)
}

#[inline(always)]
fn sarext_advance_proven(
    st: &mut [f64; 7], [new_high, new_low]: [f64; 2], bar: Trail, p: &SarextParams,
) -> f64 {
    let (words, af_long, af_short, ep, af) = sarext_update::<true>(st, &bar, 0.0, p);
    let value = words[0];
    let next = bar.limit::<true>(project_stop::<true>(value, ep, af));
    *st = [f64::from(bar.long), af_long, af_short, ep, next, new_high, new_low];
    if bar.long { value } else { -value }
}

#[inline(always)]
fn sarext_advance(
    st: &mut [f64; 7], [new_high, new_low]: [f64; 2], bar: Trail, power: f64, p: &SarextParams,
) -> Option<f64> {
    let (words, af_long, af_short, ep, af) = sarext_update::<false>(st, &bar, power, p);
    let (out, direction, next) = sarext_finish(words, ep, af, bar)?;
    *st = [direction, af_long, af_short, ep, next, new_high, new_low];
    Some(out)
}

#[inline(always)]
fn sarext_shift<const PROVEN: bool>(stop: f64, offset: f64, long: bool) -> [f64; 2] {
    if offset == 0.0 {
        return [stop, 0.0];
    }
    let adjustment = stop * offset;
    let value = if long { stop - adjustment } else { stop + adjustment };
    if PROVEN || value.is_finite() { [value, 0.0] } else { sarext_offset_wide(stop, offset, long) }
}

#[inline(always)]
fn sarext_finish(
    words: [f64; 2], ep: f64, af: f64, bar: Trail,
) -> Option<(f64, f64, f64)> {
    let (value, direction, next) = if words[1] == 0.0 {
        let value = words[0];
        let next = bar.limit::<false>(project_stop::<false>(value, ep, af));
        (value, f64::from(bar.long), next)
    } else {
        sarext_project_wide(words, ep, af, bar.previous, bar.current, bar.long)?
    };
    Some((if bar.long { value } else { -value }, direction, next))
}

#[cold]
#[inline(never)]
fn sarext_wide_value(words: [f64; 2]) -> Option<f64> {
    Some(Wide::from_words(words)?.value())
}

#[cold]
#[inline(never)]
fn sarext_offset_wide(stop: f64, offset: f64, long: bool) -> [f64; 2] {
    let stop = Wide::of(stop);
    let adjustment = stop * Wide::of(if long { -offset } else { offset });
    let shifted = stop + adjustment;
    shifted.try_words().unwrap_or([shifted.value(), 0.0])
}

#[cold]
#[inline(never)]
fn sarext_project_wide(
    words: [f64; 2], ep: f64, af: f64, previous: f64, current: f64, long: bool,
) -> Option<(f64, f64, f64)> {
    let stop = Wide::from_words(words)?;
    let extreme = Wide::of(ep);
    let projected = if af == 1.0 {
        extreme
    } else {
        let distance = extreme.combine(stop, |a, b| a - b);
        stop + distance * Wide::of(af)
    };
    let limited = sar_limit(projected.value(), previous, current, long);
    let (direction, next) = if limited.is_finite() {
        (f64::from(long), limited)
    } else {
        let [word, power] = projected.try_words()?;
        if power == 0.0 {
            (f64::from(long), word)
        } else {
            (if long { power + 2.0 } else { -power - 2.0 }, word)
        }
    };
    Some((stop.value(), direction, next))
}

/// Scalar single-row twin of [`sar_resume`]: the SAR value at `row` from `state`
/// `[is_long, af, ep, sar, prev_high, prev_low]` (as of `row - 1`), the state as of `row`
/// written into `next`, no allocation — the same [`sar_step`] as the Vec kernel. Mirrors
/// the `from < 2` bootstrap guard.
pub fn sar_resume_one(
    high: &[f64],
    low: &[f64],
    acceleration: f64,
    maximum: f64,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if high.len() != low.len() || row < 2 || row >= high.len() {
        return None;
    }
    let p = SarParams::admit(acceleration, maximum)?;
    let st = read_sar_state_in::<false>(state)?;
    let Ok(out) = <&mut [f64; 6]>::try_from(next) else {
        return None;
    };
    *out = st;
    Some(sar_step(out, high[row], low[row], p.af_init, p.maximum))
}

/// Scalar single-row twin of [`sarext_resume`]: the signed SAREXT value at `row` from
/// `state` `[direction, af_long, af_short, ep, sar, prev_high, prev_low]` (as of `row - 1`),
/// the state as of `row` written into `next`, no allocation — the same [`sarext_step`] as
/// the Vec kernel. Mirrors the `from < 2` bootstrap guard.
#[allow(clippy::too_many_arguments)]
pub fn sarext_resume_one(
    high: &[f64],
    low: &[f64],
    offset_on_reverse: f64,
    accel_init_long: f64,
    accel_long: f64,
    accel_max_long: f64,
    accel_init_short: f64,
    accel_short: f64,
    accel_max_short: f64,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if high.len() != low.len() || row < 2 || row >= high.len() {
        return None;
    }
    let p = SarextParams::admit(
        offset_on_reverse, accel_init_long, accel_long, accel_max_long, accel_init_short,
        accel_short, accel_max_short,
    )?;
    let mut st = read_sarext_state_in::<false>(state)?;
    let Ok(out) = <&mut [f64; 7]>::try_from(next) else {
        return None;
    };
    let value = sarext_step(&mut st, high[row], low[row], &p)?;
    *out = st;
    Some(value)
}

fn read_sar_state_in<const COMPLETE: bool>(state: &[f64]) -> Option<[f64; 6]> {
    let st @ [is_long, af, ep, sar, prev_high, prev_low] = <[f64; 6]>::try_from(state).ok()?;
    let valid = matches!(is_long, 0.0 | 1.0)
        && af.is_finite()
        && af >= 0.0
        && (!COMPLETE || (ep.is_finite() && sar.is_finite() && prev_high.is_finite() && prev_low.is_finite()));
    valid.then_some(st)
}

fn read_sarext_state_in<const COMPLETE: bool>(state: &[f64]) -> Option<[f64; 7]> {
    let st @ [direction, af_long, af_short, ep, sar, prev_high, prev_low] = <[f64; 7]>::try_from(state).ok()?;
    let stop_ok = if matches!(direction, 0.0 | 1.0) {
        !COMPLETE || sar.is_finite()
    } else {
        direction.is_finite() && direction.abs() > 2.0 && Wide::admits_words([sar, direction.abs() - 2.0])
    };
    let valid = stop_ok
        && af_long.is_finite()
        && af_long >= 0.0
        && af_short.is_finite()
        && af_short >= 0.0
        && (!COMPLETE || (ep.is_finite() && prev_high.is_finite() && prev_low.is_finite()));
    valid.then_some(st)
}

#[doc(hidden)]
pub fn sar_state_admits(state: &[f64]) -> bool { read_sar_state_in::<true>(state).is_some() }
#[doc(hidden)]
pub fn sarext_state_admits(state: &[f64]) -> bool { read_sarext_state_in::<true>(state).is_some() }


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sarext_discards_partial_values_and_states_when_a_wide_stop_cannot_be_carried() {
        // Start at the largest encodable binary exponent with a long, negative
        // stop. Row 1 holds it unchanged. Row 2 extends the extreme and uses
        // acceleration 4, projecting the stop past the wire exponent bound.
        let power = (1_u64 << 40) as f64;
        let state = [power + 2.0, 0.0, 0.0, 1.0, -1.0, 1.0, f64::NAN];
        let params = SarextParams::admit(0.0, 0.0, 4.0, 4.0, 0.0, 0.0, 0.0).unwrap();
        let high = [1.0, 1.0, 2.0];
        let low = [f64::NAN; 3];
        let mut states = crate::pass::States::with_marks(vec![2]);
        let values = sarext_capture_rows(&high, &low, state, &params, false, &mut states);
        assert!(values.iter().all(|x| x.is_nan()));
        assert!(states.before.is_none() && states.after.is_none());
    }
}

/// Parabolic bootstrap and recurrence, shared with the contiguous kernels.
#[derive(Clone, Copy, Default)]
pub(crate) enum Parabolic {
    #[default]
    Empty,
    First([f64; 2]),
    Sar([f64; 6]),
    Extended([f64; 7]),
    Poisoned,
}

impl Parabolic {
    pub(crate) const WORDS: usize = 8;

    pub(crate) fn advance(
        &mut self, kernel: &crate::IndicatorKernel, bar: [f64; 2],
    ) -> volas_core::Result<Option<f64>> {
        use crate::IndicatorKernel;
        if matches!(self, Self::Empty) {
            *self = Self::First(bar);
            return Ok(None);
        }
        if bar.iter().any(|value| value.is_nan())
            || matches!(self, Self::Poisoned)
            || matches!(self, Self::First(first) if first.iter().any(|value| value.is_nan()))
        {
            *self = Self::Poisoned;
            return Ok(Some(f64::NAN));
        }
        let [high, low] = bar;
        match *kernel {
            IndicatorKernel::Sar { acceleration, maximum } => {
                let mut state = match *self {
                    Self::First(first) => sar_seed(first, bar, acceleration.min(maximum)),
                    Self::Sar(state) => state,
                    _ => unreachable!("SAR activity"),
                };
                let value = sar_step(&mut state, high, low, acceleration.min(maximum), maximum);
                *self = Self::Sar(state);
                Ok(Some(value))
            }
            IndicatorKernel::SarExt { start_value, offset_on_reverse, long, short } => {
                let [li, la, lm] = long;
                let [si, sa, sm] = short;
                let params = SarextParams::admit(offset_on_reverse, li, la, lm, si, sa, sm)
                    .expect("validated extended acceleration");
                let mut state = match *self {
                    Self::First(first) => sarext_seed(first, bar, start_value, &params),
                    Self::Extended(state) => state,
                    _ => unreachable!("extended SAR activity"),
                };
                let value = sarext_step(&mut state, high, low, &params).ok_or_else(|| {
                    volas_core::VolasError::Overflow("parabolic SAR stop exponent exceeds its state format".into())
                })?;
                *self = Self::Extended(state);
                Ok(Some(value))
            }
            _ => unreachable!("parabolic configuration"),
        }
    }

    pub(crate) fn write(self, words: &mut [f64]) {
        words.fill(0.0);
        match self {
            Self::Empty => {}
            Self::First(first) => {
                words[0] = 1.0;
                words[1..3].copy_from_slice(&first);
            }
            Self::Sar(state) => {
                words[0] = 2.0;
                words[1..7].copy_from_slice(&state);
            }
            Self::Extended(state) => {
                words[0] = 3.0;
                words[1..].copy_from_slice(&state);
            }
            Self::Poisoned => words[0] = 4.0,
        }
    }

    pub(crate) fn read(
        kernel: &crate::IndicatorKernel, words: crate::resume::Words<'_>, cursor: crate::IndicatorCursor,
    ) -> Option<Self> {
        use crate::IndicatorKernel;
        let enough = cursor.last_observation.is_some_and(|row| row > cursor.history_start);
        match crate::resume::read_u32(words.get(0))? {
            0 if cursor.last_observation.is_none() && words.sub(1, 7).is_zero() => Some(Self::Empty),
            1 if cursor.last_observation.is_some() && words.sub(3, 5).is_zero() => Some(Self::First(words.array(1))),
            2 if enough && words.get(7).to_bits() == 0 => {
                let IndicatorKernel::Sar { maximum, .. } = kernel else { return None; };
                let state = read_sar_state_in::<false>(&words.array::<6>(1))?;
                (state[1] <= *maximum).then_some(Self::Sar(state))
            }
            3 if enough => {
                let IndicatorKernel::SarExt { long, short, .. } = kernel else { return None; };
                let state = read_sarext_state_in::<false>(&words.array::<7>(1))?;
                (state[1] <= long[2] && state[2] <= short[2]).then_some(Self::Extended(state))
            }
            4 if enough && words.sub(1, 7).is_zero() => Some(Self::Poisoned),
            _ => None,
        }
    }
}
