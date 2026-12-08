//! Scaled numerator and width cascades for stochastic momentum.

use volas_core::{IndicatorOptions, Result};
use volas_numeric::algebra::{doubled_minus_midpoint, ratio_product};
use volas_numeric::ieee::near_decay;
use volas_numeric::scale::{Magnitude, ScalePower};

use super::{IndicatorCursor, SmoothingCodec, Stage, Words, classify};

#[derive(Clone, Copy)]
pub(super) struct Momentum {
    stages: [Stage; 4],
    scale: ScalePower,
}

impl Momentum {
    pub(super) const WORDS: usize = 4 * Stage::WORDS + ScalePower::WORDS;

    pub(super) fn new(period: usize) -> Self {
        Self {
            stages: [Stage::periodic(SmoothingCodec::ema(period)); 4],
            scale: ScalePower::PLAIN,
        }
    }

    pub(super) fn advance(
        &mut self,
        row: usize,
        prices: [f64; 3],
        options: IndicatorOptions,
    ) -> Result<Option<f64>> {
        let differences =
            |[close, high, low]: [f64; 3]| [doubled_minus_midpoint(close, high, low), high - low];
        let plain = differences(prices);
        let carried = self.stages.map(|stage| stage.unit_magnitude());
        let next_scale = if plain.iter().any(|value| value.is_infinite())
            && prices.iter().all(|value| value.is_finite())
        {
            ScalePower::LOWERED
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
        let scaled = prices.map(|price| self.scale.input(price));
        let terms = if scaled
            .iter()
            .zip(prices)
            .any(|(scaled, raw)| scaled.is_infinite() && raw.is_finite())
        {
            plain.map(|value| self.scale.input(value))
        } else {
            differences(scaled)
        };
        let mut result = [None; 2];
        for ((stages, term), destination) in
            self.stages.chunks_exact_mut(2).zip(terms).zip(&mut result)
        {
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
        Ok(result[0].zip(result[1]).map(|(numerator, width)| {
            let (a, b) = (numerator.value(), width.value());
            if (!a.is_finite() && numerator.is_finite())
                || (!b.is_finite() && width.is_finite())
                || (a == 0.0 && !numerator.is_zero())
                || (b == 0.0 && !width.is_zero())
            {
                ((numerator / width) * 100.0).value()
            } else {
                ratio_product(a, b, 100.0)
            }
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
        let codec = SmoothingCodec::ema(period);
        let scale = ScalePower::decode(&words.array::<{ ScalePower::WORDS }>(4 * Stage::WORDS))?;
        if scale != ScalePower::LOWERED && !scale.is_decay() {
            return None;
        }
        activity.scale = scale;
        let end = cursor
            .last_observation
            .map_or(cursor.history_start, |row| row + 1);
        let range = cursor.history_start..end;
        for (i, stage) in activity.stages.iter_mut().enumerate() {
            *stage = Stage::read(
                codec,
                &words.array::<{ Stage::WORDS }>(i * Stage::WORDS),
                &range,
                false,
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
