use volas_core::{Clock, Column, IndicatorOptions, MemoryBudget, Result};
use volas_numeric::ieee::near_decay;

use super::super::{ATR_WORDS, atr_seed_small, tr_lowered, tr_value};
use super::{Atr, Projection, VolatilityCodec, Wilder, channel_band};
use crate::column_kernel::average::Stage;
use crate::resume::activity::RowInput;
use crate::resume::exact_average::Numerator;
use crate::resume::{
    IndicatorCodec, IndicatorCursor, IndicatorKernel, Words, read_integer, read_optional_row,
    read_u32, write_integer, write_optional_row,
};

impl VolatilityCodec {
    /// Evaluate a channel with independently observed close and true-range stages.
    pub(crate) fn channel_column(
        self,
        inputs: [&Column; 3],
        options: IndicatorOptions,
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        if !self.channel() {
            return Err(crate::resume::invalid_state());
        }
        IndicatorCodec::new(IndicatorKernel::Volatility(self), options)?.column(&inputs, 0, budget)
    }
}

/// Separate observation clocks for the center line, range and source lag.
pub(crate) struct ChannelActivity {
    midline: Stage,
    prior_close: Option<(usize, f64)>,
    prior_range: Option<usize>,
    seen: usize,
    sum: f64,
    lowered: Numerator,
    finite_seed: bool,
    atr: Option<Atr>,
}

const CLOSE: usize = Stage::WORDS;
const RANGE: usize = CLOSE + 4;
const COUNT: usize = RANGE + 3;
const SEED: usize = COUNT + 2;

impl ChannelActivity {
    pub(crate) const WORDS: usize = SEED + 2 + Numerator::WORDS;

    pub(crate) fn new(codec: VolatilityCodec) -> Self {
        Self {
            midline: Stage::periodic(codec.ema()),
            prior_close: None,
            prior_range: None,
            seen: 0,
            sum: 0.0,
            lowered: Numerator::default(),
            finite_seed: true,
            atr: None,
        }
    }

    pub(crate) fn advance(
        &mut self,
        codec: VolatilityCodec,
        row: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        let close = input.read([2], options.nan_policy)?.map(|[close]| close);
        let prior = self.prior_close.filter(|(prior, _)| {
            options.window_clock == Clock::Observations || prior.checked_add(1) == Some(row)
        });
        let range = if let Some((_, previous_close)) = prior {
            input
                .read([0, 1], options.nan_policy)?
                .map(|[high, low]| [high, low, previous_close])
        } else {
            None
        };
        if close.is_some() || options.window_clock == Clock::Positions {
            self.prior_close = close.map(|close| (row, close));
        }
        let mid = close.and_then(|close| {
            self.midline.advance(row, close, options.recursive_clock);
            self.midline.seeded()
        });
        let atr = range.and_then(|range| {
            self.advance_range(codec.atr_period, row, range, options.recursive_clock)
        });
        let result = atr.zip(mid).map(|(atr, mid)| match codec.projection {
            Projection::Band(mult, upper) => {
                channel_band(atr, mid, if upper { mult } else { -mult })
            }
            Projection::Width(mult) => atr.kcw(mid.scaled(), mult),
            _ => unreachable!("validated volatility channel"),
        });
        Ok((close.is_some() || range.is_some(), result))
    }

    fn advance_range(
        &mut self,
        period: usize,
        row: usize,
        reads: [f64; 3],
        clock: Clock,
    ) -> Option<Atr> {
        let elapsed = self
            .prior_range
            .replace(row)
            .map_or(1, |previous| row - previous);
        let nonfinite = reads.iter().any(|value| !value.is_finite());
        let term = if reads.iter().any(|value| value.is_nan()) {
            f64::NAN
        } else {
            tr_value(reads)
        };
        let wilder = Wilder::new(period);
        let atr = if let Some(live) = self.atr {
            if nonfinite || live.value().is_nan() {
                let value = if term.is_nan() || live.value().is_nan() {
                    f64::NAN
                } else {
                    wilder.plain(live.value(), term)
                };
                Atr::plain(value)
            } else if clock == Clock::Positions && elapsed > 1 {
                live.advance_positions(period, reads, elapsed)
            } else {
                live.step(wilder, reads)
            }
        } else if period == 1 {
            self.seen = 1;
            if nonfinite {
                Atr::plain(term)
            } else {
                Atr::plain(f64::NAN).step(wilder, reads)
            }
        } else {
            self.seen += 1;
            self.sum += term;
            if nonfinite {
                self.finite_seed = false;
                self.lowered = Numerator::default();
            } else if self.finite_seed {
                self.lowered.add_product(tr_lowered(reads), 1);
            }
            if self.seen < period {
                return None;
            }
            if self.sum.is_infinite() && self.finite_seed {
                Atr::from_lowered(self.lowered.mean([period, 1]))
            } else if near_decay(self.sum) {
                atr_seed_small(self.sum, period)
            } else {
                Atr::plain(self.sum / period as f64)
            }
        };
        self.atr = Some(atr);
        Some(atr)
    }

    pub(crate) fn write(&self, words: &mut [f64]) {
        words.fill(0.0);
        self.midline.write(&mut words[..CLOSE]);
        write_optional_row(
            self.prior_close.map(|(row, _)| row),
            &mut words[CLOSE..CLOSE + 3],
        );
        words[CLOSE + 3] = self.prior_close.map_or(0.0, |(_, value)| value);
        write_optional_row(self.prior_range, &mut words[RANGE..COUNT]);
        write_integer(self.seen, &mut words[COUNT..SEED]);
        if let Some(atr) = self.atr {
            words[SEED..SEED + ATR_WORDS].copy_from_slice(&atr.words());
        } else {
            words[SEED] = self.sum;
            words[SEED + 1] = f64::from(u8::from(self.finite_seed));
            self.lowered.write(&mut words[SEED + 2..]);
        }
    }

    pub(crate) fn read(
        codec: VolatilityCodec,
        words: Words<'_>,
        cursor: IndicatorCursor,
    ) -> Option<Self> {
        let range = cursor.range();
        let midline = Stage::read(
            codec.ema(),
            &words.array::<{ Stage::WORDS }>(0),
            &range,
            false,
        )?;
        let close = read_optional_row(&words.array::<3>(CLOSE))?;
        let close_value = words.get(CLOSE + 3);
        let prior_range = read_optional_row(&words.array::<3>(RANGE))?;
        let seen = read_integer(&words.array::<2>(COUNT))?;
        let max_ranges = prior_range.map_or(0, |row| row.saturating_sub(range.start));
        if [close, prior_range, midline.last_observation()]
            .into_iter()
            .flatten()
            .any(|row| !range.contains(&row))
            || close.is_some_and(|row| midline.last_observation() != Some(row))
            || (close.is_none() && close_value.to_bits() != 0)
            || cursor.last_observation != midline.last_observation().max(prior_range)
            || (seen == 0) != prior_range.is_none()
            || seen > codec.atr_period.min(max_ranges)
        {
            return None;
        }
        let payload = words.sub(SEED, Self::WORDS - SEED);
        let (sum, lowered, finite_seed, atr) = if seen == codec.atr_period {
            if !payload.sub(ATR_WORDS, payload.len - ATR_WORDS).is_zero() {
                return None;
            }
            let atr = Atr::from_state_in::<false>(&payload.array::<ATR_WORDS>(0))?;
            (0.0, Numerator::default(), true, Some(atr))
        } else {
            let sum = payload.get(0);
            let finite_seed = match read_u32(payload.get(1))? {
                0 => false,
                1 => true,
                _ => return None,
            };
            let lowered = Numerator::read(payload.sub(2, Numerator::WORDS))?;
            if (sum < 0.0)
                || (!finite_seed && lowered != Numerator::default())
                || (finite_seed && sum.is_nan())
                || (seen == 0
                    && (sum.to_bits() != 0 || !finite_seed || lowered != Numerator::default()))
            {
                return None;
            }
            (sum, lowered, finite_seed, None)
        };
        Some(Self {
            midline,
            prior_close: close.map(|row| (row, close_value)),
            prior_range,
            seen,
            sum,
            lowered,
            finite_seed,
            atr,
        })
    }
}
