//! Parabolic SAR and the extended SAREXT, with their state-carry resume.

// `!(minus_dm1 > 0.0)` is exact TA-Lib parity: the initial trend is long unless −DM1
// is strictly positive, so a zero *or NaN* −DM1 goes long. Rewriting to `<= 0.0` would
// flip the NaN case to short. The negated form is deliberate, not a style slip.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use crate::raw::smoothing::{ema, ema_blend_plain};
mod extended;
use extended::{read_sarext_state_in, sarext_seed, sarext_step, SarextParams};
// An input proof bounds previous/current prices and EP by INPUT_MAGNITUDE_LIMIT.
// After an offset of at most that limit, a reversal stop is within half STOP_LIMIT.
// When |stop| <= STOP_LIMIT/2, a [0, 1] step toward EP stays within STOP_LIMIT,
// even allowing rounding of the difference. Beyond half, the difference opposes
// stop and has magnitude <= 2*|stop|, so the step cannot increase its magnitude.
fn non_negative_finite(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

#[inline(always)]
fn project_stop<const PROVEN: bool>(stop: f64, ep: f64, af: f64) -> f64 {
    if PROVEN {
        ema_blend_plain(stop, ep, af)
    } else {
        ema(stop, ep, af)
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
    let minus_dm1 = if diff_m > 0.0 && diff_p < diff_m {
        diff_m
    } else {
        0.0
    };
    !(minus_dm1 > 0.0)
}

/// SAR's state entering bar 1 (`n >= 2`): the bootstrap direction, its stop and extreme
/// point, and bar 1 "cheated" in as the prior bar (as TA-Lib does).
fn sar_seed(first: [f64; 2], bar: [f64; 2], af_init: f64) -> [f64; 6] {
    let is_long = sar_starts_long(first, bar);
    let [high, low] = bar;
    let (ep, sar) = if is_long {
        (high, first[1])
    } else {
        (low, first[0])
    };
    [is_long as u8 as f64, af_init, ep, sar, high, low]
}

/// Limit a stop to the prior and current bar's range, in TA-Lib's comparison order.
/// A computed NaN stop stays NaN; `f64::min` / `max` would replace it with a price.
/// Shared by SAR and SAREXT, for reversals and ordinary steps alike.
#[inline]
fn sar_limit(mut stop: f64, previous: f64, current: f64, long: bool) -> f64 {
    if if long {
        stop > previous
    } else {
        stop < previous
    } {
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
        if long {
            low <= stop
        } else {
            high >= stop
        }
    }

    #[inline(always)]
    fn at(long: bool, stop: f64, previous: [f64; 2], prices: [f64; 2]) -> Self {
        let reverses = Self::crosses(long, stop, prices);
        Self::new(long ^ reverses, reverses, previous, prices)
    }

    #[inline(always)]
    fn new(
        long: bool,
        reverses: bool,
        [prev_high, prev_low]: [f64; 2],
        [high, low]: [f64; 2],
    ) -> Self {
        let (previous, current, extreme) = if long {
            (prev_low, low, high)
        } else {
            (prev_high, high, low)
        };
        Self {
            long,
            reverses,
            previous,
            current,
            extreme,
        }
    }

    #[inline(always)]
    fn extends(&self, ep: f64) -> bool {
        if self.long {
            self.extreme > ep
        } else {
            self.extreme < ep
        }
    }

    #[inline(always)]
    fn limit<const PROVEN: bool>(&self, stop: f64) -> f64 {
        if !PROVEN {
            return sar_limit(stop, self.previous, self.current, self.long);
        }
        // Finite bounds can be compared before the projection is ready. Keep the
        // previous bar on ties, including opposite signs of zero.
        if self.long {
            let limit = if self.current < self.previous {
                self.current
            } else {
                self.previous
            };
            if stop > limit {
                limit
            } else {
                stop
            }
        } else {
            let limit = if self.current > self.previous {
                self.current
            } else {
                self.previous
            };
            if stop < limit {
                limit
            } else {
                stop
            }
        }
    }
}

/// Advance a SAR bar for both the batch pass and the typed activity codec.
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
    st: &mut [f64; 6],
    [new_high, new_low]: [f64; 2],
    bar: Trail,
    af_init: f64,
    maximum: f64,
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

/// Dense Parabolic SAR pass keeping the six state scalars in registers across `1..len`.
/// Callers pass `proven = true` only when `high`/`low` are bounded and `maximum < 1.0`.
pub(crate) fn sar_pass(
    high: &[f64],
    low: &[f64],
    acceleration: f64,
    maximum: f64,
    proven: bool,
    res: &mut volas_core::budget::MemoryReservation,
) -> volas_core::Result<Vec<f64>> {
    if high.len() != low.len() {
        return Ok(Vec::new());
    }
    if proven && maximum < 1.0 {
        sar_pass_rows::<true>(high, low, acceleration, maximum, res)
    } else {
        sar_pass_rows::<false>(high, low, acceleration, maximum, res)
    }
}

fn sar_pass_rows<const PROVEN: bool>(
    high: &[f64],
    low: &[f64],
    acceleration: f64,
    maximum: f64,
    res: &mut volas_core::budget::MemoryReservation,
) -> volas_core::Result<Vec<f64>> {
    let len = high.len();
    let mut out = crate::buf::alloc_filled(res, len, f64::NAN, "indicator column bytes")?;
    if len < 2 {
        return Ok(out);
    }
    if !PROVEN && (high[0].is_nan() || low[0].is_nan()) {
        return Ok(out);
    }
    let af_init = acceleration.min(maximum);
    let mut is_long = sar_starts_long([high[0], low[0]], [high[1], low[1]]);
    let mut af = af_init;
    let (mut ep, mut sar) = if is_long {
        (high[1], low[0])
    } else {
        (low[1], high[0])
    };
    let mut prev_high = high[1];
    let mut prev_low = low[1];
    for (slot, (&new_high, &new_low)) in out[1..].iter_mut().zip(high[1..].iter().zip(&low[1..])) {
        if !PROVEN && (new_high.is_nan() || new_low.is_nan()) {
            break;
        }
        let bar = Trail::at(is_long, sar, [prev_high, prev_low], [new_high, new_low]);
        if bar.reverses {
            sar = bar.limit::<PROVEN>(ep);
            af = af_init;
            ep = bar.extreme;
        } else if bar.extends(ep) {
            ep = bar.extreme;
            af = (af + af_init).min(maximum);
        }
        let next = bar.limit::<PROVEN>(project_stop::<PROVEN>(sar, ep, af));
        *slot = sar;
        is_long = bar.long;
        sar = next;
        prev_high = new_high;
        prev_low = new_low;
    }
    Ok(out)
}

fn read_sar_state_in<const COMPLETE: bool>(state: &[f64]) -> Option<[f64; 6]> {
    let st @ [is_long, af, ep, sar, prev_high, prev_low] = <[f64; 6]>::try_from(state).ok()?;
    let valid = matches!(is_long, 0.0 | 1.0)
        && af.is_finite()
        && af >= 0.0
        && (!COMPLETE
            || (ep.is_finite()
                && sar.is_finite()
                && prev_high.is_finite()
                && prev_low.is_finite()));
    valid.then_some(st)
}

/// Parabolic configuration decoupled from the higher-level indicator kernel enum.
#[derive(Clone, Copy)]
pub(crate) enum ParabolicSpec {
    Sar {
        acceleration: f64,
        maximum: f64,
    },
    SarExt {
        start_value: f64,
        offset_on_reverse: f64,
        long: [f64; 3],
        short: [f64; 3],
    },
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
        &mut self,
        spec: ParabolicSpec,
        bar: [f64; 2],
    ) -> volas_core::Result<Option<f64>> {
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
        match spec {
            ParabolicSpec::Sar {
                acceleration,
                maximum,
            } => {
                let mut state = match *self {
                    Self::First(first) => sar_seed(first, bar, acceleration.min(maximum)),
                    Self::Sar(state) => state,
                    _ => unreachable!("SAR activity"),
                };
                let value = sar_step(&mut state, high, low, acceleration.min(maximum), maximum);
                *self = Self::Sar(state);
                Ok(Some(value))
            }
            ParabolicSpec::SarExt {
                start_value,
                offset_on_reverse,
                long,
                short,
            } => {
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
                    volas_core::VolasError::Overflow(
                        "parabolic SAR stop exponent exceeds its state format".into(),
                    )
                })?;
                *self = Self::Extended(state);
                Ok(Some(value))
            }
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
        spec: ParabolicSpec,
        words: crate::state_words::Words<'_>,
        last_observation: Option<usize>,
        history_start: usize,
    ) -> Option<Self> {
        let enough = last_observation.is_some_and(|row| row > history_start);
        match crate::state_words::read_u32(words.get(0))? {
            0 if last_observation.is_none() && words.sub(1, 7).is_zero() => Some(Self::Empty),
            1 if last_observation.is_some() && words.sub(3, 5).is_zero() => {
                Some(Self::First(words.array(1)))
            }
            2 if enough && words.get(7).to_bits() == 0 => {
                let ParabolicSpec::Sar { maximum, .. } = spec else {
                    return None;
                };
                let state = read_sar_state_in::<false>(&words.array::<6>(1))?;
                (state[1] <= maximum).then_some(Self::Sar(state))
            }
            3 if enough => {
                let ParabolicSpec::SarExt { long, short, .. } = spec else {
                    return None;
                };
                let state = read_sarext_state_in::<false>(&words.array::<7>(1))?;
                (state[1] <= long[2] && state[2] <= short[2]).then_some(Self::Extended(state))
            }
            4 if enough && words.sub(1, 7).is_zero() => Some(Self::Poisoned),
            _ => None,
        }
    }
}
