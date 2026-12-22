//! Smoothing stage state and checkpoint codec.

use std::ops::{Range, RangeInclusive};

use crate::Clock;
use volas_numeric::wide::{FixedWide, Wide};

use crate::raw::kernels::clock;
use crate::state_words::{
    read_integer, read_optional_row, write_integer, write_optional_row, zero,
};

use super::{ema, ema_k, Smoothed, SmoothingCodec, Weighted};

#[derive(Clone, Copy)]
enum StageAverage {
    Ema,
    Wilder,
    Initialized(f64),
    WeightedEma,
}

#[derive(Clone, Copy)]
struct StageSeed {
    remaining: usize,
    sum: f64,
    wide: Option<Wide>,
    residual: Wide,
}

impl StageSeed {
    fn exact_scale(self) -> Wide {
        self.wide.unwrap_or_else(|| Wide::of(self.sum))
    }

    fn exact_mean(self, period: usize) -> Wide {
        let scale = self.exact_scale();
        if scale.is_zero() && !self.residual.is_zero() {
            self.residual / period as f64
        } else {
            scale / period as f64
        }
    }
}

fn extreme_seed(previous: f64, value: f64) -> bool {
    const ORDINARY_LIMIT: f64 = 1e100;
    previous.abs() > ORDINARY_LIMIT
        || value.abs() > ORDINARY_LIMIT
        || volas_numeric::ieee::near_decay(previous)
        || volas_numeric::ieee::near_decay(value)
}

fn update_seed_residual(
    prior: Wide,
    previous_residual: Wide,
    incoming: Wide,
    next: Wide,
) -> Wide {
    if !prior.is_finite() || !incoming.is_finite() || !next.is_finite() {
        return Wide::default();
    }
    FixedWide::<4>::from_terms([
        prior,
        if previous_residual.is_zero() { Wide::of(0.0) } else { previous_residual },
        incoming,
        if next.is_zero() { Wide::of(0.0) } else { -next },
    ])
    .rounded_wide()
}

#[derive(Clone, Copy)]
enum StageActivity {
    Seeding(StageSeed),
    Ready(Smoothed),
    Poisoned { warmup: usize },
}

#[derive(Clone, Copy)]
pub(crate) struct Stage {
    codec: SmoothingCodec,
    average: StageAverage,
    alpha: f64,
    period: usize,
    activity: StageActivity,
    previous: Option<usize>,
}

impl Stage {
    pub(crate) const WORDS: usize = 13;

    fn new(average: StageAverage, period: usize) -> Self {
        let codec = match average {
            StageAverage::Ema | StageAverage::WeightedEma | StageAverage::Initialized(_) => {
                SmoothingCodec::ema(period)
            }
            StageAverage::Wilder => SmoothingCodec::wilder(period),
        };
        Self::with_codec(codec, average, period)
    }

    pub(crate) fn initialized(period: usize, init: f64) -> Self {
        Self::new(StageAverage::Initialized(init), period)
    }

    pub(crate) fn periodic(codec: SmoothingCodec) -> Self {
        let (tag, period) = codec.parameters();
        let average = if tag == 2 {
            StageAverage::Wilder
        } else {
            StageAverage::Ema
        };
        Self::with_codec(codec, average, period)
    }

    /// Restore the activity of a dense EMA scan with a proven normal seed.
    pub(crate) fn dense_ema(
        period: usize,
        row: usize,
        observed: usize,
        sum: f64,
        value: f64,
    ) -> Self {
        let mut stage = Self::periodic(SmoothingCodec::ema(period));
        stage.previous = Some(row);
        stage.activity = if observed < period {
            StageActivity::Seeding(StageSeed {
                remaining: period - observed,
                sum,
                wide: None,
                residual: Wide::default(),
            })
        } else {
            StageActivity::Ready(Smoothed::plain(value))
        };
        stage
    }

    /// Restore the activity of a dense SMMA (Wilder) scan with a proven normal seed.
    pub(crate) fn dense_smma(
        period: usize,
        row: usize,
        observed: usize,
        sum: f64,
        value: f64,
    ) -> Self {
        let mut stage = Self::periodic(SmoothingCodec::wilder(period));
        if observed == 0 {
            return stage;
        }
        stage.previous = Some(row);
        stage.activity = if observed < period {
            StageActivity::Seeding(StageSeed {
                remaining: period - observed,
                sum,
                wide: None,
                residual: Wide::default(),
            })
        } else {
            StageActivity::Ready(Smoothed::plain(value))
        };
        stage
    }

    pub(crate) fn cascade(codec: SmoothingCodec, weighted: bool) -> Self {
        if weighted {
            Self::with_codec(codec, StageAverage::WeightedEma, codec.parameters().1)
        } else {
            Self::periodic(codec)
        }
    }

    pub(crate) fn seed_remaining(&self) -> usize {
        match self.activity {
            StageActivity::Seeding(seed) => seed.remaining,
            StageActivity::Poisoned { warmup } => warmup,
            StageActivity::Ready(_) => 0,
        }
    }

    pub(crate) fn last_observation(&self) -> Option<usize> {
        self.previous
    }

    fn with_codec(codec: SmoothingCodec, average: StageAverage, period: usize) -> Self {
        let alpha = match average {
            StageAverage::Ema | StageAverage::WeightedEma => ema_k(period),
            _ => 1.0 / period as f64,
        };
        let activity = match average {
            StageAverage::Initialized(init) if init.is_nan() => {
                StageActivity::Poisoned { warmup: 0 }
            }
            StageAverage::Initialized(init) => StageActivity::Ready(Smoothed::plain(init)),
            _ => StageActivity::Seeding(StageSeed {
                remaining: period,
                sum: 0.0,
                wide: None,
                residual: Wide::default(),
            }),
        };
        Self {
            codec,
            average,
            alpha,
            period,
            activity,
            previous: None,
        }
    }

    pub(crate) fn advance(&mut self, row: usize, value: f64, clock: Clock) -> Option<f64> {
        self.advance_from(row, value, clock, 0)
    }

    pub(crate) fn advance_from(
        &mut self,
        row: usize,
        value: f64,
        clock: Clock,
        origin: usize,
    ) -> Option<f64> {
        self.advance_input(row, value, clock, origin, None, false)
    }

    pub(crate) fn advance_rounded_ema(
        &mut self,
        row: usize,
        value: f64,
        clock: Clock,
    ) -> Option<f64> {
        self.advance_input(row, value, clock, 0, None, true)
    }

    pub(crate) fn advance_wide(&mut self, row: usize, wide: Wide, clock: Clock) -> Option<f64> {
        let value = wide.value();
        let extended = (wide.is_finite() && wide != Wide::of(value)).then_some(wide);
        self.advance_input(row, value, clock, 0, extended, false)
    }

    pub(crate) fn advance_cascade_input(
        &mut self,
        row: usize,
        value: f64,
        clock: Clock,
        extended: Option<Wide>,
    ) -> Option<f64> {
        self.advance_input(row, value, clock, 0, extended, false)
    }

    #[inline]
    fn advance_input(
        &mut self,
        row: usize,
        value: f64,
        clock: Clock,
        origin: usize,
        extended: Option<Wide>,
        rounded_ema: bool,
    ) -> Option<f64> {
        let first = if matches!(self.average, StageAverage::Initialized(_)) {
            row - origin + 1
        } else {
            1
        };
        let elapsed = clock::elapsed(clock, row, self.previous.replace(row), first);
        if self.period == 1 {
            let normalized = if matches!(self.average, StageAverage::Wilder) { value } else { value + 0.0 };
            let live = extended.map_or_else(|| Smoothed::plain(normalized), Smoothed::from_wide);
            self.activity = if value.is_nan() {
                StageActivity::Poisoned { warmup: 0 }
            } else {
                StageActivity::Ready(live)
            };
            return Some(live.value());
        }
        match self.activity {
            StageActivity::Seeding(mut seed) => {
                seed.remaining -= 1;
                if value.is_nan() {
                    self.activity = StageActivity::Poisoned {
                        warmup: seed.remaining,
                    };
                    return (seed.remaining == 0).then_some(f64::NAN);
                }
                if self.period == 1 {
                    let seed = value + 0.0;
                    let live = extended.map_or_else(|| Smoothed::plain(seed), Smoothed::from_wide);
                    self.activity = StageActivity::Ready(live);
                    return Some(live.value());
                }
                let previous = seed.sum;
                let previous_wide = seed.wide;
                let previous_residual = seed.residual;
                seed.sum += value;
                seed.wide = if extended.is_none()
                    && (rounded_ema || previous_wide.is_none())
                    && previous.is_finite()
                    && value.is_finite()
                    && (seed.sum.is_normal() || seed.sum == 0.0)
                {
                    None
                } else {
                    let prior = if rounded_ema && previous.is_finite() {
                        None
                    } else {
                        previous_wide
                    };
                    Some(
                        prior.unwrap_or_else(|| Wide::of(previous))
                            + extended.unwrap_or_else(|| Wide::of(value)),
                    )
                };
                seed.residual = if rounded_ema
                    || (extended.is_none()
                        && previous_residual.is_zero()
                        && !extreme_seed(previous, value))
                {
                    Wide::default()
                } else {
                    update_seed_residual(
                        previous_wide.unwrap_or_else(|| Wide::of(previous)),
                        previous_residual,
                        extended.unwrap_or_else(|| Wide::of(value)),
                        seed.exact_scale(),
                    )
                };
                if seed.remaining > 0 {
                    self.activity = StageActivity::Seeding(seed);
                    return None;
                }
                let plain = seed.sum / self.period as f64;
                let mut live = Smoothed::plain(plain);
                if !plain.is_finite()
                    || (!rounded_ema
                        && (extended.is_some()
                            || plain == 0.0
                            || volas_numeric::ieee::near_decay(plain)))
                {
                    let mean = seed.exact_mean(self.period);
                    if !plain.is_finite() || !mean.is_zero() {
                        live = if rounded_ema {
                            Smoothed::plain(mean.value())
                        } else {
                            Smoothed::from_wide(mean)
                        };
                    }
                }
                self.activity = if live.value().is_nan() {
                    StageActivity::Poisoned { warmup: 0 }
                } else {
                    StageActivity::Ready(live)
                };
                Some(live.value())
            }
            StageActivity::Poisoned { warmup } => {
                let warmup = warmup.saturating_sub(1);
                self.activity = StageActivity::Poisoned { warmup };
                (warmup == 0).then_some(f64::NAN)
            }
            StageActivity::Ready(mut live) => {
                let result = if value.is_nan() {
                    f64::NAN
                } else if rounded_ema && elapsed == 1 {
                    let result = ema(live.value(), value, self.alpha);
                    live = Smoothed::plain(result);
                    result
                } else if matches!(self.average, StageAverage::WeightedEma)
                    && elapsed == 1
                    && (extended.is_some()
                        || volas_numeric::ieee::near_decay(value)
                        || volas_numeric::ieee::near_decay(live.value())
                        || (!live.scaled().scale().is_plain()
                            && live.scaled().wide_values()[0] != Wide::of(live.value())))
                {
                    let previous = live.scaled().wide_values()[0];
                    let incoming = extended.unwrap_or_else(|| Wide::of(value));
                    let weighted = Weighted::new(self.alpha);
                    live = Smoothed::from_wide(
                        previous.combine(incoming, |prev, next| weighted.step(prev, next)),
                    );
                    live.value()
                } else if let Some(wide) = extended {
                    self.codec.advance_extended(&mut live, wide, elapsed)
                } else if matches!(
                    self.average,
                    StageAverage::Initialized(_) | StageAverage::WeightedEma
                ) {
                    if elapsed > 1 {
                        self.codec
                            .advance_across_gap(&mut live, value, self.alpha, elapsed)
                    } else {
                        let step = Weighted::new(self.alpha);
                        let value = if matches!(self.average, StageAverage::WeightedEma) {
                            step.step(live.value(), value)
                        } else {
                            step.underflow_checked(live.value(), value)
                        };
                        live = Smoothed::plain(value);
                        live.value()
                    }
                } else {
                    let mut state = self.codec.bind_live(live);
                    let result = self
                        .codec
                        .advance_positions(&mut state, value, elapsed)
                        .expect("the stage owns its bound activity and advances its row");
                    live = state.live;
                    result
                };
                self.activity = if result.is_nan() {
                    StageActivity::Poisoned { warmup: 0 }
                } else {
                    StageActivity::Ready(live)
                };
                Some(result)
            }
        }
    }

    pub(crate) fn unit_magnitude(&self) -> f64 {
        match self.activity {
            StageActivity::Seeding(seed) => seed.wide.map_or(seed.sum, Wide::value),
            StageActivity::Ready(live) => live.value(),
            StageActivity::Poisoned { .. } => 0.0,
        }
    }

    pub(crate) fn change_units(&mut self, change: i64) {
        match &mut self.activity {
            StageActivity::Seeding(seed) => {
                seed.wide = Some(seed.exact_scale().scale_pow2(change));
                seed.residual = seed.residual.scale_pow2(change);
                seed.sum = volas_numeric::ieee::shift_wide_exp(seed.sum, change);
            }
            StageActivity::Ready(live) => *live = live.shifted(change),
            StageActivity::Poisoned { .. } => {}
        }
    }

    pub(crate) fn seeded(&self) -> Option<Smoothed> {
        match self.activity {
            StageActivity::Ready(live) => Some(live),
            StageActivity::Poisoned { warmup: 0 } => Some(Smoothed::plain(f64::NAN)),
            _ => None,
        }
    }

    pub(crate) fn write(&self, words: &mut [f64]) {
        words.fill(0.0);
        write_optional_row(self.previous, &mut words[1..4]);
        match self.activity {
            StageActivity::Seeding(seed) => {
                write_integer(seed.remaining, &mut words[4..6]);
                words[6] = seed.sum;
                words[7..10].copy_from_slice(&seed.exact_scale().state_words());
                words[10..13].copy_from_slice(&seed.residual.state_words());
            }
            StageActivity::Ready(live) => {
                words[0] = 1.0;
                assert!(live.write_snapshot(&mut words[4..4 + SmoothingCodec::WORDS]));
            }
            StageActivity::Poisoned { warmup } => {
                words[0] = 2.0;
                write_integer(warmup, &mut words[4..6]);
            }
        }
    }

    pub(crate) fn read_initialized(
        period: usize,
        init: f64,
        words: &[f64],
        last_observation: Option<usize>,
    ) -> Option<Self> {
        let mut stage = Self::initialized(period, init);
        let previous = read_optional_row(&words[1..4])?;
        if previous != last_observation {
            return None;
        }
        if previous.is_none() {
            let mut expected = [0.0; Self::WORDS];
            stage.write(&mut expected);
            return words
                .iter()
                .zip(expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
                .then_some(stage);
        }
        stage.activity = match words[0].to_bits() {
            tag if tag == 1.0_f64.to_bits() => {
                let end = 4 + SmoothingCodec::WORDS;
                let live = Smoothed::decode_in::<true>(&words[4..end])?;
                if live.value().is_nan() || !zero(&words[end..]) {
                    return None;
                }
                StageActivity::Ready(live)
            }
            tag if tag == 2.0_f64.to_bits() && zero(&words[4..]) => {
                StageActivity::Poisoned { warmup: 0 }
            }
            _ => return None,
        };
        stage.previous = previous;
        Some(stage)
    }

    pub(crate) fn read(
        codec: SmoothingCodec,
        words: &[f64],
        range: &Range<usize>,
        weighted: bool,
        extended: bool,
    ) -> Option<Self> {
        let exponent = if extended { -2200..=2115 } else { -1074..=1088 };
        Self::read_seed_range(codec, words, range, weighted, exponent)
    }

    fn read_seed_range(
        codec: SmoothingCodec,
        words: &[f64],
        range: &Range<usize>,
        weighted: bool,
        seed_exponents: RangeInclusive<i64>,
    ) -> Option<Self> {
        let mut stage = Self::cascade(codec, weighted);
        let (_, period) = codec.parameters();
        let previous = read_optional_row(&words[1..4])?;
        if previous.is_some_and(|row| !range.contains(&row)) {
            return None;
        }
        let max_seen = previous.map_or(0, |row| row - range.start + 1);
        let activity = match words[0].to_bits() {
            0 => {
                let remaining = read_integer(&words[4..6])?;
                let seen = period.checked_sub(remaining)?;
                let wide = Wide::from_state_words(words[7..10].try_into().ok()?)?;
                let residual = Wide::from_state_words(words[10..13].try_into().ok()?)?;
                let residual_min = seed_exponents.start().saturating_sub(53);
                if remaining == 0
                    || seen > max_seen
                    || previous.is_some() != (seen != 0)
                    || (seen == 0 && !zero(&words[6..]))
                    || wide
                        .exponent()
                        .is_some_and(|power| !seed_exponents.contains(&power))
                    || !residual.is_finite()
                    || residual
                        .exponent()
                        .is_some_and(|power| !(residual_min..=*seed_exponents.end()).contains(&power))
                {
                    return None;
                }
                let sum = words[6];
                let retained = wide.state_words().map(f64::to_bits)
                    != Wide::of(sum).state_words().map(f64::to_bits);
                StageActivity::Seeding(StageSeed {
                    remaining,
                    sum,
                    wide: retained.then_some(wide),
                    residual,
                })
            }
            tag if tag == 1.0_f64.to_bits() => {
                let end = 4 + SmoothingCodec::WORDS;
                let live = Smoothed::decode_in::<true>(&words[4..end])?;
                if max_seen < period || live.value().is_nan() || !zero(&words[end..]) {
                    return None;
                }
                StageActivity::Ready(live)
            }
            tag if tag == 2.0_f64.to_bits() => {
                let warmup = read_integer(&words[4..6])?;
                if warmup >= period || period - warmup > max_seen || !zero(&words[6..]) {
                    return None;
                }
                StageActivity::Poisoned { warmup }
            }
            _ => return None,
        };
        stage.activity = activity;
        stage.previous = previous;
        Some(stage)
    }
}
