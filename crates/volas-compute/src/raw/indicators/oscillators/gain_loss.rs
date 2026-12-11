use crate::raw::smoothing;
#[cfg(test)]
use volas_numeric::scale::lower;
use volas_numeric::scale::{widened, ScalePower, ScaledState};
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

    #[cfg(test)]
    pub(super) fn append_state(self, state: &mut Vec<f64>) {
        let mut words = [0.0; RSI_STATE];
        self.write_state(&mut words);
        state.extend(words);
    }

    pub(crate) fn write_state(self, next: &mut [f64]) {
        self.0.write_state(next);
    }

    /// Seed by side, in the same order as Wilder's original recurrence.
    #[cfg(test)]
    pub(super) fn seed(close: &[f64], period: usize) -> Self {
        let change = |i: usize| close[i] - close[i - 1];
        let sums = smoothing::gain_loss_sums(period, change);
        let averages = sums.map(|x| x / period as f64);
        if !averages.iter().all(|x| x.is_finite()) {
            let (gain, loss) = smoothing::gain_loss_seed(period, change);
            return if gain.is_finite() && loss.is_finite() {
                Self(ScaledState::plain([gain, loss]))
            } else {
                Self::wide_seed(&close[..=period], period, [gain, loss])
            };
        }
        Self::ordinary_seed(sums, period)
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

    #[cold]
    #[inline(never)]
    #[cfg(test)]
    fn wide_seed(close: &[f64], period: usize, plain: [f64; 2]) -> Self {
        if crate::missing::any_nan(close) {
            return Self(ScaledState::plain(plain));
        }
        let (gain, loss) =
            smoothing::gain_loss_seed(period, |i| lower(close[i]) - lower(close[i - 1]));
        Self(ScaledState::scaled([gain, loss], ScalePower::LOWERED))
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

    /// A positive Wilder side can at most halve in a single update. For a
    /// block within the price band, a new nonzero change is at least one ulp
    /// of its smallest price, so its contribution after any usize period also
    /// fits. Take those blocks with the original recurrence in registers.
    #[cfg(test)]
    pub(super) fn walk<const BOUNDED: bool>(
        &mut self,
        avg: smoothing::Wilder,
        close: &[f64],
        mut emit: impl FnMut(usize, Self),
    ) {
        const ROWS: usize = 128;
        const LOW: f64 = f64::from_bits((1023 - 800) << 52);
        const HIGH: f64 = f64::from_bits((1023 + 500) << 52);
        for (block, tail) in close[1..].chunks(ROWS).enumerate() {
            let start = block * ROWS;
            let mut prior = close[start];
            let [mut gain, mut loss] = self.0.words();
            let in_band = |x| x == 0.0 || (LOW..=HIGH).contains(&x);
            if self.0.scale().is_plain()
                && in_band(gain)
                && in_band(loss)
                && volas_numeric::ieee::within(&close[start..=start + tail.len()], -400, 400)
            {
                for (i, &current) in tail.iter().enumerate() {
                    (gain, loss) = avg.gain_loss::<true>(gain, loss, current - prior);
                    prior = current;
                    emit(start + i, Self(ScaledState::plain([gain, loss])));
                }
                self.0 = ScaledState::plain([gain, loss]);
            } else {
                for (i, &current) in tail.iter().enumerate() {
                    self.step::<BOUNDED>(avg, current, prior);
                    prior = current;
                    emit(start + i, *self);
                }
            }
        }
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
