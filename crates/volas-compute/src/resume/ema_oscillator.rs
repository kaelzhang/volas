//! Fixed-size activity for the EMA cascades in TSI and TRIX.

use super::{IndicatorCursor, SmoothingCodec, Stage, Words, zero};
use volas_core::Clock;
use volas_numeric::wide::Wide;

#[derive(Clone, Copy)]
pub(super) struct Tsi {
    prior: f64,
    signed: [Stage; 2],
    absolute: [Stage; 2],
}

impl Tsi {
    pub(super) const WORDS: usize = 1 + 4 * Stage::WORDS;

    pub(super) fn new(long: usize, short: usize) -> Self {
        let stages = [long, short].map(|period| Stage::periodic(SmoothingCodec::ema(period)));
        Self { prior: 0.0, signed: stages, absolute: stages }
    }

    pub(super) fn advance(&mut self, row: usize, current: f64, cursor: IndicatorCursor, clock: Clock) -> Option<f64> {
        let prior = std::mem::replace(&mut self.prior, current);
        cursor.last_observation?;
        let change = Wide::difference(current, prior);
        let numerator = cascade(&mut self.signed, row, change, clock);
        let denominator = cascade(&mut self.absolute, row, change.abs(), clock);
        numerator.zip(denominator).map(|(numerator, denominator)| {
            let n = numerator.value();
            let d = denominator.value();
            if numerator == Wide::of(n) && denominator == Wide::of(d) {
                crate::raw::indicators::tsi_percent(n, d)
            } else {
                (numerator * 100.0 / denominator).value()
            }
        })
    }

    pub(super) fn write(&self, words: &mut [f64]) {
        words[0] = self.prior;
        write_stages(&self.signed, &mut words[1..1 + 2 * Stage::WORDS]);
        write_stages(&self.absolute, &mut words[1 + 2 * Stage::WORDS..]);
    }

    pub(super) fn read(long: usize, short: usize, words: Words<'_>, cursor: IndicatorCursor) -> Option<Self> {
        let prior = words.get(0);
        let signed = read_stages([long, short], words.sub(1, 2 * Stage::WORDS), cursor, true)?;
        let absolute = read_stages([long, short], words.sub(1 + 2 * Stage::WORDS, 2 * Stage::WORDS), cursor, true)?;
        if cursor.last_observation.is_none() && !zero(&[prior]) { return None; }
        for (signed, absolute) in signed.iter().zip(&absolute) {
            if signed.last_observation() != absolute.last_observation()
                || signed.seed_remaining() != absolute.seed_remaining()
                || absolute.seeded().is_some_and(|value| value.value() < 0.0)
            {
                return None;
            }
        }
        if let Some(last) = signed[0].last_observation() {
            if Some(last) != cursor.last_observation || last == cursor.history_start { return None; }
        }
        Some(Self { prior, signed, absolute })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Trix([Stage; 3]);

impl Trix {
    pub(super) const WORDS: usize = 3 * Stage::WORDS;

    pub(super) fn new(period: usize) -> Self {
        Self([Stage::periodic(SmoothingCodec::ema(period)); 3])
    }

    pub(super) fn advance(&mut self, row: usize, current: f64, clock: Clock) -> Option<f64> {
        let prior = self.0[2].seeded();
        // Seeding still advances on every observation, including the one that
        // produces the first third-stage value.
        let result = cascade(&mut self.0, row, Wide::of(current), clock)?;
        let prior = prior?.scaled().wide_values()[0];
        let rate = crate::raw::indicators::roc_internal_value;
        let n = result.value();
        let d = prior.value();
        Some(if result == Wide::of(n) && prior == Wide::of(d) || prior.is_zero() {
            rate(n, d)
        } else {
            rate((result / prior).value(), 1.0)
        })
    }

    pub(super) fn write(&self, words: &mut [f64]) { write_stages(&self.0, words); }

    pub(super) fn read(period: usize, words: Words<'_>, cursor: IndicatorCursor) -> Option<Self> {
        let stages = read_stages([period; 3], words, cursor, false)?;
        (stages[0].last_observation() == cursor.last_observation).then_some(Self(stages))
    }
}

fn cascade(stages: &mut [Stage], row: usize, mut value: Wide, clock: Clock) -> Option<Wide> {
    for stage in stages {
        stage.advance_wide(row, value, clock)?;
        value = stage.seeded()?.scaled().wide_values()[0];
    }
    Some(value)
}

fn write_stages(stages: &[Stage], words: &mut [f64]) {
    for (stage, record) in stages.iter().zip(words.chunks_exact_mut(Stage::WORDS)) {
        stage.write(record);
    }
}

fn read_stages<const N: usize>(
    periods: [usize; N], words: Words<'_>, cursor: IndicatorCursor, momentum: bool,
) -> Option<[Stage; N]> {
    let codecs = periods.map(SmoothingCodec::ema);
    let mut stages = codecs.map(Stage::periodic);
    let mut previous = cursor.last_observation;
    let mut start = cursor.history_start.checked_add(usize::from(momentum))?.min(cursor.next_row);
    for (i, (stage, codec)) in stages.iter_mut().zip(codecs).enumerate() {
        let end = previous.map_or(start, |row| (row + 1).max(start));
        let record = words.array::<{ Stage::WORDS }>(i * Stage::WORDS);
        *stage = Stage::read_extended(codec, &record, &(start..end), false)?;
        if i > 0 && stage.last_observation() != previous { return None; }
        previous = if stage.seed_remaining() == 0 { stage.last_observation() } else { None };
        start = start.saturating_add(periods[i] - 1).min(cursor.next_row);
    }
    Some(stages)
}
