use volas_numeric::{scale::lower, wide::Wide};

use crate::column_kernel::row_input::IndicatorCursor;
use crate::raw::indicators::{GainLoss, RSI_STATE};
use crate::state_words::{read_integer, read_u32, write_integer, Words};

/// Wilder-smoothed gains and losses and their resulting oscillator line.
#[derive(Clone, Copy)]
pub struct GainLossCodec {
    period: usize,
    cmo: bool,
}

impl GainLossCodec {
    pub fn rsi(period: usize) -> Self {
        Self { period, cmo: false }
    }

    pub fn cmo(period: usize) -> Self {
        Self { period, cmo: true }
    }

    pub(crate) fn parameters(self) -> (usize, bool) {
        (self.period, self.cmo)
    }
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

#[derive(Clone)]
pub struct GainLossActivity {
    seed: Seed,
    pair: Option<GainLoss>,
    previous: Option<f64>,
    seen: usize,
    poisoned: bool,
}

impl GainLossActivity {
    pub(crate) const WORDS: usize = 20;

    pub(crate) fn new() -> Self {
        Self {
            seed: Seed::default(),
            pair: None,
            previous: None,
            seen: 0,
            poisoned: false,
        }
    }

    pub(crate) fn advance(
        &mut self,
        codec: GainLossCodec,
        value: f64,
        elapsed: usize,
    ) -> Option<f64> {
        let previous = self.previous.replace(value);
        self.seen = self
            .seen
            .saturating_add(1)
            .min(codec.period.saturating_add(1));
        if codec.period == 1 {
            let prior = previous?;
            if prior.is_nan() || value.is_nan() {
                return Some(f64::NAN);
            }
            if codec.cmo {
                return Some(crate::raw::indicators::cmo_change(&[prior, value]));
            }
            let mut seed = Seed::default();
            seed.push(prior, value);
            return Some(seed.finish(1).rsi::<false>());
        }
        self.poisoned |= value.is_nan();
        if self.poisoned {
            return (self.seen > codec.period).then_some(f64::NAN);
        }
        let prior = previous?;
        if let Some(pair) = &mut self.pair {
            pair.advance_positions(codec.period, elapsed, value, prior);
        } else {
            self.seed.push(prior, value);
            if self.seen <= codec.period {
                return None;
            }
            self.pair = Some(self.seed.finish(codec.period));
        }
        self.pair.map(|pair| {
            if codec.cmo {
                pair.cmo::<false>()
            } else {
                pair.rsi::<false>()
            }
        })
    }

    pub(crate) fn write(&self, words: &mut [f64]) {
        words.fill(0.0);
        write_integer(self.seen, &mut words[..2]);
        if self.poisoned {
            words[2] = 2.0;
            return;
        }
        words[3] = self.previous.unwrap_or(0.0);
        if let Some(pair) = self.pair {
            words[2] = 1.0;
            pair.write_state(&mut words[4..4 + RSI_STATE]);
        } else {
            words[4..6].copy_from_slice(&self.seed.sums);
            for (sum, out) in self
                .seed
                .wide
                .into_iter()
                .chain(self.seed.lowered)
                .zip(words[6..18].chunks_exact_mut(3))
            {
                out.copy_from_slice(&sum.state_words());
            }
            words[18] = f64::from(u8::from(self.seed.finite_prices));
            words[19] = f64::from(u8::from(self.seed.finite_changes));
        }
    }

    pub(crate) fn read(
        codec: GainLossCodec,
        words: Words<'_>,
        cursor: IndicatorCursor,
    ) -> Option<Self> {
        let seen = read_integer(&words.array::<2>(0))?;
        let maximum = cursor
            .last_observation
            .map_or(0, |row| row - cursor.history_start + 1);
        if (seen == 0) != cursor.last_observation.is_none()
            || seen > codec.period.saturating_add(1).min(maximum)
        {
            return None;
        }
        let mut out = Self::new();
        out.seen = seen;
        let identity = codec.period == 1;
        let tag = read_u32(words.get(2))?;
        if tag == 2 {
            if identity || seen == 0 || !words.sub(3, Self::WORDS - 3).is_zero() {
                return None;
            }
            out.poisoned = true;
            return Some(out);
        }
        let previous = words.get(3);
        if (!identity && previous.is_nan()) || (seen == 0 && previous.to_bits() != 0) {
            return None;
        }
        out.previous = (seen != 0).then_some(previous);
        match tag {
            0 if seen <= codec.period || identity => {
                let sums = words.array::<2>(4);
                if sums.iter().any(|value| *value < 0.0) {
                    return None;
                }
                let wide = [
                    Wide::from_state_words(words.array(6))?,
                    Wide::from_state_words(words.array(9))?,
                ];
                let lowered = [
                    Wide::from_state_words(words.array(12))?,
                    Wide::from_state_words(words.array(15))?,
                ];
                if wide.iter().chain(&lowered).any(|value| {
                    !value.is_finite()
                        || *value < Wide::of(0.0)
                        || value
                            .exponent()
                            .is_some_and(|exp| !(-1074..=1088).contains(&exp))
                }) {
                    return None;
                }
                let flag = |i| match read_u32(words.get(i))? {
                    0 => Some(false),
                    1 => Some(true),
                    _ => None,
                };
                let finite_prices = flag(18)?;
                let finite_changes = flag(19)?;
                if (seen < 2 || identity)
                    && (!finite_prices || !finite_changes || !words.sub(4, 14).is_zero())
                {
                    return None;
                }
                out.seed = Seed {
                    sums,
                    wide,
                    lowered,
                    finite_prices,
                    finite_changes,
                };
            }
            1 if seen > codec.period && !identity => {
                out.pair = Some(GainLoss::from_state_in::<false>(
                    &words.array::<RSI_STATE>(4),
                )?);
                if !words
                    .sub(4 + RSI_STATE, Self::WORDS - 4 - RSI_STATE)
                    .is_zero()
                {
                    return None;
                }
            }
            _ => return None,
        }
        Some(out)
    }
}
