//! Scaled numerator and width cascades for stochastic momentum.

use volas_core::Result;
use crate::IndicatorOptions;
use volas_numeric::algebra::{doubled_minus_midpoint, ratio_product};
use volas_numeric::ieee::near_decay;
use volas_numeric::scale::{Magnitude, ScalePower};

use super::pipeline::classify;
use super::{IndicatorCursor, SmoothingCodec, Stage, Words};

#[derive(Clone, Copy)]
pub(super) struct Momentum {
    stages: [Stage; 4],
    scale: ScalePower,
    identity: bool,
}

impl Momentum {
    pub(super) const WORDS: usize = 4 * Stage::WORDS + ScalePower::WORDS;

    pub(super) fn new(period: usize) -> Self {
        Self {
            stages: [Stage::periodic(SmoothingCodec::ema(period)); 4],
            scale: ScalePower::PLAIN,
            identity: period == 1,
        }
    }

    pub(super) fn advance(
        &mut self,
        row: usize,
        values: &[Option<f64>],
        options: IndicatorOptions,
    ) -> Result<Option<f64>> {
        let high = values[0].expect("ready stochastic high");
        let low = values[1].expect("ready stochastic low");
        let close = values[2].expect("ready stochastic close");
        let prices = [high, low, close];
        let differences = |[high, low, price]: [f64; 3]| {
            [doubled_minus_midpoint(price, high, low), high - low]
        };
        let plain = differences(prices);
        let carried = self.stages.each_ref().map(Stage::unit_magnitude);
        let next_scale = if self.scale.is_plain() && plain == [0.0; 2] && carried == [0.0; 4] {
            // An all-zero group already uses its canonical scale.
            self.scale
        } else if plain.iter().any(|value| value.is_infinite())
            && prices.iter().all(|value| value.is_finite())
        {
            ScalePower::LOWERED
        } else if self.identity {
            ScalePower::PLAIN.for_channels(Magnitude::ZERO, false, &plain)
        } else if self.scale == ScalePower::LOWERED {
            if carried
                .iter()
                .any(|value| value.abs() >= self.scale.input(f64::MAX / 4.0))
            {
                self.scale
            } else {
                ScalePower::PLAIN.for_channels(Magnitude::ZERO, false, &plain)
            }
        } else {
            self.scale.for_channels(
                Magnitude::peak(&carried),
                carried.into_iter().any(near_decay),
                &plain,
            )
        };
        if next_scale != self.scale {
            let change = next_scale.exponent() - self.scale.exponent();
            for stage in &mut self.stages {
                stage.change_units(change);
            }
            self.scale = next_scale;
        }
        let terms = if self.scale.is_plain() {
            plain
        } else {
            let scaled = prices.map(|price| self.scale.input(price));
            if scaled.iter().zip(prices).any(|(scaled, raw)| scaled.is_infinite() && raw.is_finite()) {
                plain.map(|value| self.scale.input(value))
            } else {
                differences(scaled)
            }
        };
        let mut result = [None; 2];
        for ((stages, term), destination) in self.stages.chunks_exact_mut(2).zip(terms).zip(&mut result) {
            if !classify(&[Some(term)], options.nan_policy)? {
                continue;
            }
            if let Some(first) = stages[0].advance(row, term, options.recursive_clock) {
                if classify(&[Some(first)], options.nan_policy)? {
                    stages[1].advance(row, first, options.recursive_clock);
                    *destination = stages[1]
                        .seeded()
                        .map(|stage| stage.scaled().wide_values()[0]);
                }
            }
        }
        Ok(result[0].zip(result[1]).and_then(|(numerator, width)| {
            // With no span and no displacement there is no SMI observation
            // for the signal to consume.
            if width.is_zero() && numerator.is_zero() {
                return None;
            }
            let (a, b) = (numerator.value(), width.value());
            Some(if (!a.is_finite() && numerator.is_finite())
                || (!b.is_finite() && width.is_finite())
                || (a == 0.0 && !numerator.is_zero())
                || (b == 0.0 && !width.is_zero())
            {
                ((numerator / width) * 100.0).value()
            } else {
                ratio_product(a, b, 100.0)
            })
        }))
    }

    pub(super) fn write(&self, words: &mut [f64]) {
        let (stages, scale) = words.split_at_mut(4 * Stage::WORDS);
        for (stage, words) in self
            .stages
            .iter()
            .zip(stages.chunks_exact_mut(Stage::WORDS))
        {
            stage.write(words);
        }
        scale.copy_from_slice(&self.scale.encode());
    }

    pub(super) fn read(period: usize, words: Words<'_>, cursor: IndicatorCursor) -> Option<Self> {
        let mut activity = Self::new(period);
        let scale = ScalePower::decode(&words.array::<{ ScalePower::WORDS }>(4 * Stage::WORDS))?;
        if scale != ScalePower::LOWERED && !scale.is_decay() {
            return None;
        }
        activity.scale = scale;
        let end = cursor
            .last_observation
            .map_or(cursor.history_start, |row| row + 1);
        let range = cursor.history_start..end;
        let spec = super::IndicatorKernel::StochasticMomentum {
            period: 1,
            smoothing: period,
            signal: None,
        }
        .activity_smooth_spec(0)?;
        for (i, stage) in activity.stages.iter_mut().enumerate() {
            *stage = spec.read_smooth(
                &words.array::<{ Stage::WORDS }>(i * Stage::WORDS),
                &range,
            )?;
        }
        for pair in activity.stages.chunks_exact(2) {
            if pair[1].last_observation() > pair[0].last_observation() {
                return None;
            }
        }
        Some(activity)
    }
}

#[cfg(test)]
mod tests {
    use crate::raw::codec_test_support::column_values;
    use crate::IndicatorKernel;

    // At this magnitude the input itself stays on the ordinary path. A
    // smoothing average can still move a nonzero value below the decay floor.
    const FLOOR: f64 = f64::from_bits((1023 - 900) << 52);

    fn smi(high: &[f64], low: &[f64], close: &[f64], k: usize, d: usize) -> Vec<f64> {
        let kernel = IndicatorKernel::StochasticMomentum { period: k, smoothing: d, signal: None };
        column_values(kernel, &[high, low, close], 0).unwrap()
    }

    #[test]
    fn smi_recovers_when_only_the_second_midpoint_ema_enters_decay() {
        let high = [8.0 * FLOOR; 3];
        let low = [-8.0 * FLOOR; 3];
        let close = [0.5 * FLOOR, 0.5 * FLOOR, -1.5 * FLOOR];
        // Midpoint differences [1, 1, -3] give first-EMA values [1, -5/3]
        // and second-EMA seed -1/3, in units of FLOOR. The range is 16 FLOOR.
        let values = smi(&high, &low, &close, 1, 2);
        assert!(values[..2].iter().all(|value| value.is_nan()));
        assert!((values[2] - (-100.0 / 48.0)).abs() < 1e-14);
    }

    #[test]
    fn smi_recovers_when_the_first_width_ema_averages_a_flat_bar() {
        // A width of FLOOR averaged with a flat bar seeds below the floor.
        let high = [0.5 * FLOOR, 0.0, 0.5 * FLOOR];
        let low = high.map(|value| -value);
        let values = smi(&high, &low, &[0.0; 3], 1, 2);
        assert!(values[..2].iter().all(|value| value.is_nan()));
        assert_eq!(values[2], 0.0);
    }

    #[test]
    fn smi_recovers_when_only_the_second_width_ema_enters_decay() {
        // Widths [0, 0, 2] FLOOR give [0, 4/3] outside decay in the first
        // EMA. The second seeds at 2/3 FLOOR.
        let high = [0.0, 0.0, FLOOR];
        let low = high.map(|value| -value);
        let values = smi(&high, &low, &[0.0; 3], 1, 2);
        assert!(values[..2].iter().all(|value| value.is_nan()));
        assert_eq!(values[2], 0.0);
    }

    #[test]
    fn identity_exit_from_lowered_state_lifts_subnormal_bar() {
        let sub = f64::from_bits(1);
        let high = [1e308, sub, sub];
        let low = [-1e308, 0.0, 0.0];
        let pos = smi(&high, &low, &[0.0, sub, sub], 1, 1);
        assert_eq!(pos, [0.0, 100.0, 100.0]);
        let neg = smi(&high, &low, &[0.0, 0.0, sub], 1, 1);
        assert_eq!(neg, [0.0, -100.0, 100.0]);
    }
}
