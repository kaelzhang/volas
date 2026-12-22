use crate::raw::smoothing;
use volas_core::budget::MemoryReservation;
use volas_core::Result;
use volas_numeric::scale::{lower, widened, ScalePower, ScaledState};
use volas_numeric::wide::Wide;

/// The Wilder-averaged gain and loss shared by RSI, CMO and their composites.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GainLoss(ScaledState<2>);

pub(crate) const RSI_STATE: usize = ScaledState::<2>::WORDS;

// Below this scale the whole prior pair is negligible beside any nonzero
// float64 price change, even after division by the longest period.
const LOWEST_POWER: i32 = -4096;
const CARRIED_EXPONENT: i32 = 128;
const CARRIED_LIMIT: f64 = f64::from_bits(((1023 + CARRIED_EXPONENT + 1) as u64) << 52);

impl GainLoss {
    pub(crate) fn from_state_in<const COMPLETE: bool>(state: &[f64]) -> Option<Self> {
        if state.len() != RSI_STATE {
            return None;
        }
        let values = ScaledState::<2>::from_nonneg_state_in::<COMPLETE>(state)?;
        if !values.scale().is_upper_range()
            && (!(1..=-i64::from(LOWEST_POWER)).contains(&values.scale().exponent())
                || values
                    .words()
                    .iter()
                    .any(|&x| !(0.0..=CARRIED_LIMIT).contains(&x))
                || !needs_scale(values.values(), values.words()))
        {
            return None;
        }
        Some(Self(values))
    }

    pub(crate) fn write_state(self, next: &mut [f64]) {
        self.0.write_state(next);
    }

    pub(crate) fn ordinary_seed(sums: [f64; 2], period: usize) -> Self {
        let averages = sums.map(|x| x / period as f64);
        if needs_scale(averages, sums) {
            let power = pair_power(sums, 0, 0.0);
            if power < 0 {
                let scale = ScalePower::from_exponent(-i64::from(power));
                return Self(ScaledState::scaled(
                    sums.map(|x| scale.input(x) / period as f64),
                    scale,
                ));
            }
        }
        Self(ScaledState::plain(averages))
    }

    pub(crate) fn overflow_seed(
        period: usize,
        plain: [f64; 2],
        wide: [Wide; 2],
        lowered: [Wide; 2],
        finite_prices: bool,
        finite_changes: bool,
    ) -> Self {
        let values = if finite_changes {
            wide.map(|sum| (sum / period as f64).value())
        } else {
            plain.map(|sum| sum / period as f64)
        };
        if values.iter().all(|x| x.is_finite()) || !finite_prices {
            Self(ScaledState::plain(values))
        } else {
            Self(ScaledState::scaled(
                lowered.map(|sum| (sum / period as f64).value()),
                ScalePower::LOWERED,
            ))
        }
    }

    #[inline(always)]
    pub(crate) fn step<const BOUNDED: bool>(
        &mut self,
        avg: smoothing::Wilder,
        current: f64,
        prior: f64,
    ) {
        let change = current - prior;
        if self.0.scale().exponent() > 0 {
            self.step_raised(avg, current, prior, change);
            return;
        }
        let before = self.0;
        if BOUNDED {
            let [gain, loss] = before.values();
            // Bounded prices and a usize-sized period keep the weighted sum
            // finite even before division by the period.
            let (gain, loss) = avg.gain_loss::<true>(gain, loss, change);
            self.0 = ScaledState::plain([gain, loss]);
        } else {
            if avg.is_identity() {
                self.0 = ScaledState::plain([0.0; 2]);
            }
            self.0.advance(|[gain, loss], scale| {
                let (gain, loss) =
                    avg.gain_loss::<false>(gain, loss, current * scale - prior * scale);
                [gain, loss]
            });
        }
        let next = self.0.read_scale_free(|values, _| values);
        let [gain, loss] = before.read_scale_free(|values, _| values);
        let contributing = [gain.max(change), loss.max(-change)];
        if !avg.is_identity() && needs_scale(next, contributing) && change.is_finite() {
            self.enter_raised(before.values(), avg, change);
        }
    }

    pub(crate) fn advance_positions(
        &mut self,
        period: usize,
        elapsed: usize,
        current: f64,
        prior: f64,
    ) {
        if period == 1 || elapsed == 1 || !current.is_finite() || !prior.is_finite() {
            self.step::<false>(smoothing::Wilder::new(period), current, prior);
            return;
        }
        let alpha = 1.0 / period as f64;
        let change = Wide::difference(current, prior);
        let zero = Wide::of(0.0);
        let incoming = if change < zero {
            [zero, Wide::difference(prior, current)]
        } else {
            [change, zero]
        };
        let previous = self.0.wide_values();
        let averages = std::array::from_fn::<_, 2, _>(|i| {
            smoothing::position_decay_wide(previous[i], incoming[i], alpha, elapsed, true)
        });
        let values = averages.map(Wide::value);
        let largest = averages.iter().filter_map(|value| value.exponent()).max();
        let scale = if largest.is_some_and(|power| power > 1023) {
            ScalePower::LOWERED
        } else if averages
            .iter()
            .zip(values)
            .any(|(wide, rounded)| !wide.is_zero() && rounded < f64::MIN_POSITIVE)
        {
            let power = largest
                .unwrap_or(0)
                .saturating_sub(i64::from(CARRIED_EXPONENT));
            ScalePower::from_exponent((-power).clamp(0, i64::from(-LOWEST_POWER)))
        } else {
            ScalePower::PLAIN
        };
        self.0 = ScaledState::scaled(
            averages.map(|value| value.scale_pow2(scale.exponent()).value()),
            scale,
        );
    }

    #[cold]
    #[inline(never)]
    fn enter_raised(&mut self, before: [f64; 2], avg: smoothing::Wilder, change: f64) {
        let power = pair_power(before, 0, change);
        if power < 0 {
            self.set_raised(avg, before, ScalePower::PLAIN, change, power);
        }
    }

    #[cold]
    #[inline(never)]
    fn step_raised(&mut self, avg: smoothing::Wilder, current: f64, prior: f64, change: f64) {
        let before = self.0.words();
        let scale = self.0.scale();
        let power = pair_power(
            before,
            i32::try_from(-scale.exponent()).expect("bounded pair scale"),
            change,
        );
        if avg.is_identity() || power >= 0 || !change.is_finite() {
            let values = before.map(|x| scale.unscale(x));
            *self = Self(ScaledState::plain(values));
            self.step::<false>(avg, current, prior);
        } else {
            self.set_raised(avg, before, scale, change, power);
        }
    }

    fn set_raised(
        &mut self,
        avg: smoothing::Wilder,
        before: [f64; 2],
        old: ScalePower,
        change: f64,
        power: i32,
    ) {
        let scale = ScalePower::from_exponent(-i64::from(power));
        let [gain, loss] = before.map(|x| scale.convert(x, old));
        let change = scale.input(change);
        let (gain, loss) = avg.gain_loss::<true>(gain, loss, change);
        let unraised = [gain, loss].map(|x| scale.unscale(x));
        *self = if !needs_scale(unraised, [gain, loss]) {
            Self(ScaledState::plain(unraised))
        } else {
            Self(ScaledState::scaled(
                [gain, loss],
                ScalePower::from_exponent(-i64::from(power.max(LOWEST_POWER))),
            ))
        };
    }

    /// RSI and CMO use the same exact zero test. A true zero gives 0 and tiny
    /// nonzero movement keeps its ratio.
    #[inline(always)]
    fn read<const BOUNDED: bool>(self, percent: impl Fn(f64, f64, f64) -> f64) -> f64 {
        self.0.read_unitless(|[gain, loss]| {
            let ratio = |[g, l]: [f64; 2]| {
                let total = g + l;
                if total == 0.0 {
                    0.0
                } else {
                    percent(g, l, total)
                }
            };
            if !BOUNDED && gain + loss == f64::INFINITY {
                widened([gain, loss], 0, ratio)
            } else {
                ratio([gain, loss])
            }
        })
    }

    #[inline(always)]
    pub(crate) fn rsi<const BOUNDED: bool>(self) -> f64 {
        self.read::<BOUNDED>(|gain, _, total| {
            volas_numeric::algebra::ratio_product(gain, total, 100.0)
        })
    }

    #[inline(always)]
    pub(crate) fn cmo<const BOUNDED: bool>(self) -> f64 {
        self.read::<BOUNDED>(|gain, loss, total| 100.0 * ((gain - loss) / total))
    }
}

#[inline(always)]
fn needs_scale([gain, loss]: [f64; 2], [up, down]: [f64; 2]) -> bool {
    (gain < f64::MIN_POSITIVE && up > 0.0) || (loss < f64::MIN_POSITIVE && down > 0.0)
}

fn pair_power([gain, loss]: [f64; 2], power: i32, change: f64) -> i32 {
    let largest = gain.max(loss);
    let carried = volas_numeric::ieee::unbiased_exponent(largest).map_or(i32::MIN, |e| e + power);
    let incoming = volas_numeric::ieee::unbiased_exponent(change).unwrap_or(i32::MIN);
    carried
        .max(incoming)
        .saturating_sub(CARRIED_EXPONENT)
        .max(LOWEST_POWER - 2048)
}

#[derive(Clone, Copy)]
struct Seed {
    sums: [f64; 2],
    wide: [Wide; 2],
    lowered: [Wide; 2],
    finite_prices: bool,
    finite_changes: bool,
}

impl Default for Seed {
    fn default() -> Self {
        Self {
            sums: [0.0; 2],
            wide: [Wide::of(0.0); 2],
            lowered: [Wide::of(0.0); 2],
            finite_prices: true,
            finite_changes: true,
        }
    }
}

impl Seed {
    fn push(&mut self, prior: f64, value: f64) {
        let change = value - prior;
        let side = usize::from(change < 0.0);
        let amount = if side == 0 { change } else { -change };
        self.sums[side] += amount;
        self.finite_changes &= change.is_finite();
        if self.finite_changes {
            self.wide[side] = self.wide[side] + Wide::of(amount);
        }
        self.finite_prices &= prior.is_finite() && value.is_finite();
        if self.finite_prices {
            let change = lower(value) - lower(prior);
            let side = usize::from(change < 0.0);
            self.lowered[side] = self.lowered[side] + Wide::of(change.abs());
        }
    }

    fn finish(self, period: usize) -> GainLoss {
        if self.sums.iter().all(|x| x.is_finite()) {
            GainLoss::ordinary_seed(self.sums, period)
        } else {
            GainLoss::overflow_seed(
                period,
                self.sums,
                self.wide,
                self.lowered,
                self.finite_prices,
                self.finite_changes,
            )
        }
    }
}

/// Dense Wilder RSI (`cmo == false`) and CMO (`cmo == true`) pass.
/// Preserves exact `(prev * (p - 1) + x) / p` rounding order, `gain == 0` semantics,
/// and scale-lifting across long flat runs and subnormal changes.
pub(crate) fn gain_loss_pass(
    close: &[f64],
    period: usize,
    cmo: bool,
    within_band: bool,
    bounded: bool,
    res: &mut MemoryReservation,
) -> Result<Vec<f64>> {
    let len = close.len();
    let mut out = crate::buf::alloc_filled(res, len, f64::NAN, "indicator column bytes")?;
    if period == 0 || period >= len {
        return Ok(out);
    }
    if period == 1 {
        if cmo {
            for (slot, &[prior, current]) in out[1..].iter_mut().zip(close.array_windows()) {
                *slot = super::cmo_change(&[prior, current]);
            }
        } else {
            for (slot, &[prior, current]) in out[1..].iter_mut().zip(close.array_windows()) {
                *slot = if bounded || (prior.is_finite() && current.is_finite()) {
                    if current > prior { 100.0 } else { 0.0 }
                } else if prior.is_nan() || current.is_nan() {
                    f64::NAN
                } else {
                    let mut seed = Seed::default();
                    seed.push(prior, current);
                    seed.finish(1).rsi::<false>()
                };
            }
        }
        return Ok(out);
    }
    let pair = if bounded {
        let mut sums = [0.0; 2];
        for &[prior, value] in close[..=period].array_windows() {
            let change = value - prior;
            let side = usize::from(change < 0.0);
            let amount = if side == 0 { change } else { -change };
            sums[side] += amount;
        }
        GainLoss::ordinary_seed(sums, period)
    } else {
        if close[0].is_nan() {
            return Ok(out);
        }
        let mut seed = Seed::default();
        for &[prior, value] in close[..=period].array_windows() {
            if value.is_nan() {
                return Ok(out);
            }
            seed.push(prior, value);
        }
        seed.finish(period)
    };
    match (bounded, cmo) {
        (true, false) => {
            out[period] = pair.rsi::<true>();
            gain_loss_steady::<true, false>(close, period, within_band, pair, &mut out);
        }
        (true, true) => {
            out[period] = pair.cmo::<true>();
            gain_loss_steady::<true, true>(close, period, within_band, pair, &mut out);
        }
        (false, false) => {
            out[period] = pair.rsi::<false>();
            gain_loss_steady::<false, false>(close, period, false, pair, &mut out);
        }
        (false, true) => {
            out[period] = pair.cmo::<false>();
            gain_loss_steady::<false, true>(close, period, false, pair, &mut out);
        }
    }
    Ok(out)
}

fn gain_loss_steady<const BOUNDED: bool, const CMO: bool>(
    close: &[f64],
    period: usize,
    within_band: bool,
    mut pair: GainLoss,
    out: &mut [f64],
) {
    let avg = smoothing::Wilder::new(period);
    let len = close.len();
    let mut start = period + 1;
    while start < len {
        let end = len.min(start.saturating_add(ScalePower::SPAN));
        let [g0, l0] = pair.0.words();
        if BOUNDED
            && within_band
            && pair.0.scale().is_plain()
            && (g0 == 0.0 || ScalePower::within_span(g0))
            && (l0 == 0.0 || ScalePower::within_span(l0))
        {
            let mut gain = g0;
            let mut loss = l0;
            let mut prior = close[start - 1];
            for (slot, &current) in out[start..end].iter_mut().zip(&close[start..end]) {
                let change = current - prior;
                prior = current;
                (gain, loss) = avg.gain_loss::<true>(gain, loss, change);
                let total = gain + loss;
                *slot = if total == 0.0 {
                    0.0
                } else if CMO {
                    100.0 * ((gain - loss) / total)
                } else {
                    volas_numeric::algebra::ratio_product(gain, total, 100.0)
                };
            }
            pair = GainLoss(ScaledState::plain([gain, loss]));
        } else {
            let mut prior = close[start - 1];
            for (slot, &current) in out[start..end].iter_mut().zip(&close[start..end]) {
                if !BOUNDED && current.is_nan() {
                    return;
                }
                pair.step::<BOUNDED>(avg, current, prior);
                prior = current;
                *slot = if CMO {
                    pair.cmo::<BOUNDED>()
                } else {
                    pair.rsi::<BOUNDED>()
                };
            }
        }
        start = end;
    }
}
