use volas_core::Result;
use crate::IndicatorOptions;

use volas_numeric::scale::{ScalePower, ScaledState};
use volas_numeric::wide::Wide;

use crate::column_kernel::row_input::{Deferred, IndicatorCursor, RowInput};
use crate::raw::indicators::directional::{
    adx_next, di_read, dm_values, dx_read, wilder_advance, wilder_seed_bar, DirectionalLine,
};
use crate::raw::indicators::tr_value;
use crate::raw::kernels::clock;
use crate::raw::smoothing;
use crate::state_words::{
    read_integer, read_optional_row, read_u32, write_integer, write_optional_row, Words,
};

#[derive(Clone, Copy)]
struct Extremes {
    values: [f64; 2],
    close: Option<Deferred>,
}

#[derive(Clone, Copy)]
pub(crate) struct DirectionalStage {
    line: DirectionalLine,
    period: usize,
    seen: usize,
    previous: Option<usize>,
    sums: ScaledState<3>,
    dx: f64,
    adx: f64,
    adx_seen: usize,
    previous_dx: Option<usize>,
    extremes: Option<(usize, Extremes)>,
    poisoned: bool,
}

impl DirectionalStage {
    const EXTREMES: usize = 12;
    const CLOSE: usize = Self::EXTREMES + 5;
    const POISONED: usize = Self::CLOSE + 2;
    const SUMS: usize = Self::POISONED + 1;
    pub(crate) const WORDS: usize = Self::SUMS + ScaledState::<3>::WORDS;

    pub(crate) fn new(line: DirectionalLine, period: usize) -> Self {
        Self {
            line,
            period,
            seen: 0,
            previous: None,
            sums: ScaledState::plain([0.0; 3]),
            dx: 0.0,
            adx: 0.0,
            adx_seen: 0,
            previous_dx: None,
            extremes: None,
            poisoned: false,
        }
    }

    pub(crate) fn rating_endpoint(&self) -> (usize, f64) {
        let count = self
            .adx_seen
            .saturating_sub(self.period - 1)
            .min(self.period);
        (count, self.adx)
    }

    pub(crate) fn advance(
        &mut self,
        row: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        let policy = options.nan_policy;
        let movement = self.line.movement();
        let current = if movement {
            input.read([0, 1], policy)?.map(|values| Extremes {
                values,
                close: None,
            })
        } else {
            input
                .read([0, 1, 2], policy)?
                .map(|[high, low, close]| Extremes {
                    values: [high, low],
                    close: Some(Deferred::Number(close)),
                })
        };
        let mut next = *self;
        let prior = clock::advance_bar(&mut next.extremes, row, current, options.window_clock);
        let mut reads = None;
        if let Some((current, prior)) = current.zip(prior) {
            let [high, low] = current.values;
            let [prior_high, prior_low] = prior.values;
            let close = if movement {
                Some(Deferred::Number(0.0))
            } else {
                prior.close
            };
            if let Some(close) = close {
                reads = Some([high, prior_high, low, prior_low, close.read(policy)?]);
            }
        }
        let result = match reads {
            Some(reads) => next.advance_math(row, reads, options)?,
            None => None,
        };
        *self = next;
        Ok((reads.is_some(), result))
    }

    pub(crate) fn write(self, words: &mut [f64]) {
        words.fill(0.0);
        write_integer(self.seen, &mut words[..2]);
        write_optional_row(self.previous, &mut words[2..5]);
        words[5..7].copy_from_slice(&[self.dx, self.adx]);
        write_integer(self.adx_seen, &mut words[7..9]);
        write_optional_row(self.previous_dx, &mut words[9..12]);
        let extremes = Self::EXTREMES;
        write_optional_row(
            self.extremes.map(|(row, _)| row),
            &mut words[extremes..extremes + 3],
        );
        if let Some((_, bar)) = self.extremes {
            words[extremes + 3..Self::CLOSE].copy_from_slice(&bar.values);
            if let Some(close) = bar.close {
                close.write(&mut words[Self::CLOSE..Self::POISONED]);
            }
        }
        words[Self::POISONED] = f64::from(u8::from(self.poisoned));
        self.sums.write_state(&mut words[Self::SUMS..Self::WORDS]);
    }

    pub(crate) fn read(
        line: DirectionalLine,
        period: usize,
        words: Words<'_>,
        cursor: IndicatorCursor,
    ) -> Option<Self> {
        let seen = read_integer(&words.array::<2>(0))?;
        let previous = read_optional_row(&words.array::<3>(2))?;
        let previous_dx = read_optional_row(&words.array::<3>(9))?;
        let bar_row = read_optional_row(&words.array::<3>(Self::EXTREMES))?;
        let adx_seen = read_integer(&words.array::<2>(7))?;
        let dx = words.get(5);
        let adx = words.get(6);
        // DX is a percentage. ADX carries a sum until its seed is complete,
        // then Wilder averages percentages. Either stage can propagate NaN.
        if !(dx.is_nan() || (0.0..=100.0).contains(&dx))
            || !(adx.is_nan() || (adx.is_finite() && adx >= 0.0))
        {
            return None;
        }
        let poisoned = match read_u32(words.get(Self::POISONED))? {
            0 => false,
            1 => true,
            _ => return None,
        };
        let close = if words.sub(Self::CLOSE, 2).is_zero() {
            None
        } else {
            Some(Deferred::restore(words.array(Self::CLOSE))?)
        };
        let extremes = bar_row.map(|row| {
            (
                row,
                Extremes {
                    values: words.array(Self::EXTREMES + 3),
                    close,
                },
            )
        });
        if previous != cursor.last_observation
            || (seen == 0) != previous.is_none()
            || seen > previous.map_or(0, |row| row - cursor.history_start + 1)
            || [previous_dx, bar_row]
                .into_iter()
                .flatten()
                .any(|row| !cursor.range().contains(&row))
            || adx_seen > seen
            || previous_dx.is_some() && adx_seen == 0
            || (extremes.is_none() && !words.sub(Self::EXTREMES + 3, Self::POISONED - (Self::EXTREMES + 3)).is_zero())
            || close.is_some() != (extremes.is_some() && !line.movement())
            || matches!(close, Some(Deferred::OutsideFloatDomain(_)))
        {
            return None;
        }
        let sums = ScaledState::from_nonneg_state_in::<false>(
            &words.array::<{ ScaledState::<3>::WORDS }>(Self::SUMS),
        )?;
        let scale = sums.scale();
        if (scale != ScalePower::LOWERED && !scale.is_decay())
            || (seen == 0
                && (poisoned
                    || adx_seen != 0
                    || !words.sub(Self::SUMS, ScaledState::<3>::WORDS).is_zero()))
        {
            return None;
        }
        Some(Self {
            line,
            period,
            seen,
            previous,
            sums,
            dx,
            adx,
            adx_seen,
            previous_dx,
            extremes,
            poisoned,
        })
    }

    fn advance_math(
        &mut self,
        row: usize,
        reads: [f64; 5],
        options: IndicatorOptions,
    ) -> Result<Option<f64>> {
        use DirectionalLine::*;
        let period = self.period;
        self.seen = self.seen.saturating_add(1);
        let seen = self.seen;
        let elapsed = clock::elapsed(options.recursive_clock, row, self.previous.replace(row), 1);
        let movement = matches!(self.line, PlusMovement | MinusMovement);
        let warmup = if movement {
            wilder_seed_bar(period).expect("positive period")
        } else {
            period
        };
        self.poisoned = (period > 1 && self.poisoned) || crate::missing::any_of(&reads);
        let plus_movement = matches!(self.line, PlusMovement);
        let poisoned = self.poisoned;
        let terms = |units: f64| {
            let [high, prior_high, low, prior_low, prior_close] = reads.map(|value| value * units);
            let [mut plus, mut minus] = dm_values::<false>([high, prior_high, low, prior_low]);
            if movement {
                if plus_movement {
                    minus = 0.0;
                } else {
                    plus = 0.0;
                }
            }
            let tr = if movement {
                0.0
            } else {
                tr_value([high, low, prior_close])
            };
            if poisoned {
                [f64::NAN; 3]
            } else {
                [plus, minus, tr]
            }
        };
        let seeding = if movement {
            seen <= warmup
        } else {
            seen < warmup
        };
        if period == 1 {
            self.sums = ScaledState::plain([0.0; 3]);
        }
        wilder_advance(&mut self.sums, terms(1.0), terms, |sum, term| {
            if seeding {
                sum + term
            } else if period > 1 && elapsed > 1 {
                smoothing::position_decay_wide(
                    Wide::of(sum),
                    Wide::of(term),
                    1.0 / period as f64,
                    elapsed,
                    false,
                )
                .value()
            } else {
                smoothing::wilder_sum(sum, period as f64, term)
            }
        });
        if seen < warmup {
            return Ok(None);
        }
        Ok(match self.line {
            PlusMovement => Some(self.sums.values()[0]),
            MinusMovement => Some(self.sums.values()[1]),
            PlusIndicator => Some(di_read::<0>(self.sums, period, reads[0])),
            MinusIndicator => Some(di_read::<1>(self.sums, period, reads[0])),
            Dx => {
                self.dx = dx_read(self.sums, reads[0]).unwrap_or(self.dx);
                Some(self.dx)
            }
            Adx | Adxr => {
                let dx = dx_read(self.sums, reads[0]);
                if let Some(value) = dx {
                    if crate::missing::admit_value(Some(value), options.nan_policy)?
                        == crate::missing::KernelRow::Gap
                    {
                        return Ok(None);
                    }
                }
                self.adx_seen = self.adx_seen.saturating_add(1);
                let first = period;
                let elapsed = if dx.is_some() {
                    clock::elapsed(
                        options.recursive_clock,
                        row,
                        self.previous_dx.replace(row),
                        1,
                    )
                } else {
                    1
                };
                if self.adx_seen <= first {
                    self.adx += dx.unwrap_or(0.0);
                    if self.adx_seen < first {
                        return Ok(None);
                    }
                    self.adx /= period as f64;
                } else if period > 1 && elapsed > 1 {
                    self.adx = smoothing::position_decay_f64(
                        self.adx,
                        dx.expect("elapsed DX observation"),
                        1.0 / period as f64,
                        elapsed,
                    );
                } else {
                    self.adx = adx_next(self.adx, smoothing::Wilder::new(period), dx);
                }
                Some(self.adx)
            }
        })
    }
}
