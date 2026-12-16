//! Extended SAR parameters, stop projection, and checkpoint state.

use volas_numeric::wide::Wide;

use super::{
    Trail,
    non_negative_finite, project_stop, sar_limit, sar_starts_long,
};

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sarext_discards_partial_values_and_states_when_a_wide_stop_cannot_be_carried() {
        // Start at the largest encodable binary exponent with a long, negative
        // stop. Row 1 holds it unchanged. Row 2 extends the extreme and uses
        // acceleration 4, projecting the stop past the wire exponent bound.
        let power = (1_u64 << 40) as f64;
        let mut state = [power + 2.0, 0.0, 0.0, 1.0, -1.0, 1.0, f64::NAN];
        let params = SarextParams::admit(0.0, 0.0, 4.0, 4.0, 0.0, 0.0, 0.0).unwrap();
        // Row 1 holds the extreme; row 2 extends it and projects past the wire exponent bound.
        assert!(sarext_step(&mut state, 1.0, f64::NAN, &params).is_some());
        assert!(sarext_step(&mut state, 2.0, f64::NAN, &params).is_none());
    }
}
