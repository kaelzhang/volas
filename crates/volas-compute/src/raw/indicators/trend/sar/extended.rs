//! Extended SAR parameters, stop projection, and checkpoint state.

use volas_numeric::wide::Wide;

use super::{
    INPUT_MAGNITUDE_LIMIT, Trail, bounded_nonunit_acceleration, bounded_prices_in_state,
    non_negative_finite, project_stop, proven_rows, sar_limit, sar_starts_long,
};

/// Parabolic SAR Extended (TA-Lib SAREXT). As [`super::sar`], but with separate long/short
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
pub(super) struct SarextParams {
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
    pub(super) fn admit(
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
pub(super) fn sarext_seed(first: [f64; 2], bar: [f64; 2], start_value: f64, p: &SarextParams) -> [f64; 7] {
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
pub(super) fn sarext_step(st: &mut [f64; 7], new_high: f64, new_low: f64, p: &SarextParams) -> Option<f64> {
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

pub(super) fn read_sarext_state_in<const COMPLETE: bool>(state: &[f64]) -> Option<[f64; 7]> {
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
