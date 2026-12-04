use crate::range::{self, Scaled};
use crate::raw::smoothing;

/// The Wilder-averaged gain and loss shared by RSI, CMO and their composites.
#[derive(Clone, Copy, Debug)]
pub(super) struct GainLoss {
    values: Scaled<2>,
    power: i32,
}

pub(crate) const RSI_STATE: usize = Scaled::<2>::WORDS;

// Below this scale the whole prior pair is negligible beside any nonzero
// float64 price change, even after division by the longest period.
const LOWEST_POWER: i32 = -4096;
const CARRIED_EXPONENT: i32 = 128;
const CARRIED_LIMIT: f64 = f64::from_bits(((1023 + CARRIED_EXPONENT + 1) as u64) << 52);
// The two original scale markers remain 0 and 1. Leave -1 invalid.
const RAISED_TAG_OFFSET: f64 = -1.0;

pub(crate) fn admit_rsi_state(state: &[f64]) -> Option<()> {
    GainLoss::from_state(state).map(|_| ())
}

impl GainLoss {
    pub(super) fn from_state(state: &[f64]) -> Option<Self> {
        let &[gain, loss, scale] = <&[f64; RSI_STATE]>::try_from(state).ok()?;
        let power = scale - RAISED_TAG_OFFSET;
        if (f64::from(LOWEST_POWER)..=-1.0).contains(&power) && power.fract() == 0.0
            && (0.0..=CARRIED_LIMIT).contains(&gain)
            && (0.0..=CARRIED_LIMIT).contains(&loss)
        {
            Some(Self { values: Scaled::plain([gain, loss]), power: power as i32 })
        } else {
            Some(Self::unraised(Scaled::from_nonneg_state(state)?))
        }
    }

    pub(super) fn state(self) -> Vec<f64> {
        let mut out = Vec::with_capacity(RSI_STATE);
        self.append_state(&mut out);
        out
    }

    pub(super) fn append_state(self, state: &mut Vec<f64>) {
        let mut words = [0.0; RSI_STATE];
        self.write_state(&mut words);
        state.extend(words);
    }

    pub(super) fn write_state(self, next: &mut [f64]) {
        self.values.write_state(&[], next);
        if self.power < 0 {
            next[RSI_STATE - 1] = f64::from(self.power) + RAISED_TAG_OFFSET;
        }
    }

    #[inline(always)]
    fn unraised(values: Scaled<2>) -> Self {
        Self { values, power: 0 }
    }

    /// Seed by side, in the same order as Wilder's original recurrence.
    pub(super) fn seed(close: &[f64], period: usize) -> Self {
        let change = |i: usize| close[i] - close[i - 1];
        let sums = smoothing::gain_loss_sums(period, change);
        let averages = sums.map(|x| x / period as f64);
        if !averages.iter().all(|x| x.is_finite()) {
            let (gain, loss) = smoothing::gain_loss_seed(period, change);
            return if gain.is_finite() && loss.is_finite() { Self::unraised(Scaled::plain([gain, loss])) }
            else { Self::wide_seed(&close[..=period], period, [gain, loss]) };
        }
        if needs_scale(averages, sums) {
            let power = pair_power(sums, 0, 0.0);
            if power < 0 {
                return Self {
                    values: Scaled::plain(sums.map(|x| volas_core::float::shift(x, -power) / period as f64)),
                    power,
                };
            }
        }
        Self::unraised(Scaled::plain(averages))
    }

    #[cold]
    #[inline(never)]
    fn wide_seed(close: &[f64], period: usize, plain: [f64; 2]) -> Self {
        if crate::missing::any_missing(close) {
            return Self::unraised(Scaled::plain(plain));
        }
        let (gain, loss) = smoothing::gain_loss_seed(period, |i| {
            crate::range::lower(close[i]) - crate::range::lower(close[i - 1])
        });
        Self::unraised(Scaled::lowered([gain, loss]))
    }

    #[inline(always)]
    pub(super) fn step<const BOUNDED: bool>(&mut self, avg: smoothing::Wilder, current: f64, prior: f64) {
        let change = current - prior;
        if self.power < 0 {
            self.step_raised(avg, current, prior, change);
            return;
        }
        let before = self.values;
        if BOUNDED {
            let [gain, loss] = before.values();
            // Bounded prices and a usize-sized period keep the weighted sum
            // finite even before division by the period.
            let (gain, loss) = avg.gain_loss::<true>(gain, loss, change);
            self.values = Scaled::plain([gain, loss]);
        } else {
            if avg.is_identity() {
                self.values = Scaled::plain([0.0; 2]);
            }
            self.values.advance(|[gain, loss], scale| {
                let (gain, loss) = avg.gain_loss::<false>(gain, loss, current * scale - prior * scale);
                [gain, loss]
            });
        }
        let next = self.values.read_scale_free(|values, _| values);
        let [gain, loss] = before.read_scale_free(|values, _| values);
        let contributing = [gain.max(change), loss.max(-change)];
        if !avg.is_identity() && needs_scale(next, contributing) && change.is_finite() {
            self.enter_raised(before.values(), avg, change);
        }
    }

    /// A positive Wilder side can at most halve in a single update. For a
    /// block within the price band, a new nonzero change is at least one ulp
    /// of its smallest price, so its contribution after any usize period also
    /// fits. Take those blocks with the original recurrence in registers.
    pub(super) fn walk<const BOUNDED: bool>(
        &mut self, avg: smoothing::Wilder, close: &[f64], mut emit: impl FnMut(usize, Self),
    ) {
        const ROWS: usize = 128;
        const LOW: f64 = f64::from_bits((1023 - 800) << 52);
        const HIGH: f64 = f64::from_bits((1023 + 500) << 52);
        for (block, tail) in close[1..].chunks(ROWS).enumerate() {
            let start = block * ROWS;
            let mut prior = close[start];
            let ([mut gain, mut loss], lowered) = self.values.read_scale_free(|values, lowered| (values, lowered));
            let in_band = |x| x == 0.0 || (LOW..=HIGH).contains(&x);
            if self.power == 0 && !lowered && in_band(gain) && in_band(loss)
                && range::within(&close[start..=start + tail.len()], -400, 400)
            {
                for (i, &current) in tail.iter().enumerate() {
                    (gain, loss) = avg.gain_loss::<true>(gain, loss, current - prior);
                    prior = current;
                    emit(start + i, Self::unraised(Scaled::plain([gain, loss])));
                }
                self.values = Scaled::plain([gain, loss]);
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
        if power < 0 { self.set_raised(avg, before, 0, change, power); }
    }

    #[cold]
    #[inline(never)]
    fn step_raised(&mut self, avg: smoothing::Wilder, current: f64, prior: f64, change: f64) {
        let before = self.values.values();
        let power = pair_power(before, self.power, change);
        if avg.is_identity() || power >= 0 || !change.is_finite() {
            let values = before.map(|x| volas_core::float::shift(x, self.power));
            *self = Self::unraised(Scaled::plain(values));
            self.step::<false>(avg, current, prior);
        } else {
            self.set_raised(avg, before, self.power, change, power);
        }
    }

    fn set_raised(&mut self, avg: smoothing::Wilder, before: [f64; 2], old: i32, change: f64, power: i32) {
        let [gain, loss] = before.map(|x| volas_core::float::shift(x, old - power));
        let change = volas_core::float::shift(change, -power);
        let (gain, loss) = avg.gain_loss::<true>(gain, loss, change);
        let unraised = [gain, loss].map(|x| volas_core::float::shift(x, power));
        *self = if !needs_scale(unraised, [gain, loss]) {
            Self::unraised(Scaled::plain(unraised))
        } else {
            Self { values: Scaled::plain([gain, loss]), power: power.max(LOWEST_POWER) }
        };
    }

    /// RSI and CMO use the same exact zero test. A true zero gives 0 and tiny
    /// nonzero movement keeps its ratio.
    #[inline(always)]
    fn read<const BOUNDED: bool>(self, percent: impl Fn(f64, f64, f64) -> f64) -> f64 {
        self.values.read_unitless(|[gain, loss]| {
            let ratio = |[g, l]: [f64; 2]| {
                let total = g + l;
                if total == 0.0 { 0.0 } else { percent(g, l, total) }
            };
            if !BOUNDED && gain + loss == f64::INFINITY {
                crate::range::widened([gain, loss], 0, ratio)
            } else {
                ratio([gain, loss])
            }
        })
    }

    #[inline(always)]
    pub(super) fn rsi<const BOUNDED: bool>(self) -> f64 {
        self.read::<BOUNDED>(|gain, _, total| crate::range::ratio_product(gain, total, 100.0))
    }

    #[inline(always)]
    pub(super) fn cmo<const BOUNDED: bool>(self) -> f64 {
        self.read::<BOUNDED>(|gain, loss, total| 100.0 * ((gain - loss) / total))
    }
}

#[inline(always)]
fn needs_scale([gain, loss]: [f64; 2], [up, down]: [f64; 2]) -> bool {
    (gain < f64::MIN_POSITIVE && up > 0.0) || (loss < f64::MIN_POSITIVE && down > 0.0)
}

fn pair_power([gain, loss]: [f64; 2], power: i32, change: f64) -> i32 {
    let largest = gain.max(loss);
    let carried = if largest == 0.0 { i32::MIN } else { volas_core::float::exponent(largest) + power };
    let incoming = if change == 0.0 { i32::MIN } else { volas_core::float::exponent(change) };
    carried.max(incoming).saturating_sub(CARRIED_EXPONENT).max(LOWEST_POWER - 2048)
}
