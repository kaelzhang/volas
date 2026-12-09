//! Recursive averages with typed input gaps and explicitly initialized activity.

use volas_core::{Clock, Column, IndicatorOptions, MemoryBudget, Result};
use volas_numeric::wide::Wide;

use crate::missing::{KernelClock, KernelRow};
use crate::raw::kernels::clock;
use crate::raw::smoothing::{SmoothingCodec, Smoothed, Weighted};

use super::{contiguous_input, contiguous_input_bytes, dense_output, is_dense_float, output, period, run};

#[derive(Clone, Copy)]
pub(crate) enum Average {
    Ema,
    Wilder,
    Initialized(f64),
    WeightedEma,
}

#[derive(Clone, Copy)]
struct Seed {
    remaining: usize,
    sum: f64,
    wide: Option<Wide>,
}

impl Seed {
    fn exact_scale(self) -> Wide { self.wide.unwrap_or_else(|| Wide::of(self.sum)) }
}

#[derive(Clone, Copy)]
enum Activity {
    Seeding(Seed),
    Ready(Smoothed),
    Poisoned { warmup: usize },
}

#[derive(Clone, Copy)]
pub(crate) struct Stage {
    codec: SmoothingCodec,
    average: Average,
    alpha: f64,
    period: usize,
    activity: Activity,
    previous: Option<usize>,
}

impl Stage {
    fn new(average: Average, period: usize) -> Self {
        let codec = match average {
            Average::Ema | Average::WeightedEma | Average::Initialized(_) => SmoothingCodec::ema(period),
            Average::Wilder => SmoothingCodec::wilder(period),
        };
        Self::with_codec(codec, average, period)
    }

    pub(crate) fn initialized(period: usize, init: f64) -> Self {
        Self::new(Average::Initialized(init), period)
    }

    pub(crate) fn periodic(codec: SmoothingCodec) -> Self {
        let (tag, period) = codec.parameters();
        let average = if tag == 2 { Average::Wilder } else { Average::Ema };
        Self::with_codec(codec, average, period)
    }

    /// Restore the activity of a dense EMA scan with a proven normal seed.
    pub(crate) fn dense_ema(period: usize, row: usize, observed: usize, sum: f64, value: f64) -> Self {
        let mut stage = Self::periodic(SmoothingCodec::ema(period));
        stage.previous = Some(row);
        stage.activity = if observed < period {
            Activity::Seeding(Seed { remaining: period - observed, sum, wide: None })
        } else {
            Activity::Ready(Smoothed::plain(value))
        };
        stage
    }

    pub(crate) fn cascade(codec: SmoothingCodec, weighted: bool) -> Self {
        if weighted { Self::with_codec(codec, Average::WeightedEma, codec.parameters().1) } else { Self::periodic(codec) }
    }

    pub(crate) fn seed_remaining(&self) -> usize {
        match self.activity {
            Activity::Seeding(seed) => seed.remaining,
            Activity::Poisoned { warmup } => warmup,
            Activity::Ready(_) => 0,
        }
    }

    pub(crate) fn last_observation(&self) -> Option<usize> { self.previous }

    fn with_codec(codec: SmoothingCodec, average: Average, period: usize) -> Self {
        let alpha = match average {
            Average::Ema | Average::WeightedEma => crate::raw::smoothing::ema_k(period),
            _ => 1.0 / period as f64,
        };
        let activity = match average {
            Average::Initialized(init) if init.is_nan() => Activity::Poisoned { warmup: 0 },
            Average::Initialized(init) => Activity::Ready(Smoothed::plain(init)),
            _ => Activity::Seeding(Seed { remaining: period, sum: 0.0, wide: None }),
        };
        Self { codec, average, alpha, period, activity, previous: None }
    }

    pub(crate) fn advance(&mut self, row: usize, value: f64, clock: Clock) -> Option<f64> {
        self.advance_from(row, value, clock, 0)
    }

    pub(crate) fn advance_from(&mut self, row: usize, value: f64, clock: Clock, origin: usize) -> Option<f64> {
        self.advance_input(row, value, clock, origin, None, false)
    }

    pub(crate) fn advance_rounded_ema(&mut self, row: usize, value: f64, clock: Clock) -> Option<f64> {
        self.advance_input(row, value, clock, 0, None, true)
    }

    pub(crate) fn advance_observed_wide(&mut self, row: usize, wide: Wide) -> Option<f64> {
        self.advance_wide(row, wide, Clock::Observations)
    }

    pub(crate) fn advance_wide(&mut self, row: usize, wide: Wide, clock: Clock) -> Option<f64> {
        let value = wide.value();
        let extended = (wide.is_finite() && wide != Wide::of(value)).then_some(wide);
        self.advance_input(row, value, clock, 0, extended, false)
    }

    pub(crate) fn advance_cascade_input(&mut self, row: usize, value: f64, clock: Clock, extended: Option<Wide>) -> Option<f64> {
        self.advance_input(row, value, clock, 0, extended, false)
    }

    #[inline]
    fn advance_input(&mut self, row: usize, value: f64, clock: Clock, origin: usize, extended: Option<Wide>, rounded_ema: bool) -> Option<f64> {
        let first = if matches!(self.average, Average::Initialized(_)) { row - origin + 1 } else { 1 };
        let elapsed = clock::elapsed(clock, row, self.previous.replace(row), first);
        if self.period == 1 && matches!(self.average, Average::Wilder) {
            let live = extended.map_or_else(|| Smoothed::plain(value), Smoothed::from_wide);
            self.activity = if value.is_nan() {
                Activity::Poisoned { warmup: 0 }
            } else {
                Activity::Ready(live)
            };
            return Some(live.value());
        }
        match self.activity {
            Activity::Seeding(mut seed) => {
                seed.remaining -= 1;
                if value.is_nan() {
                    self.activity = Activity::Poisoned { warmup: seed.remaining };
                    return (seed.remaining == 0).then_some(f64::NAN);
                }
                if self.period == 1 {
                    let seed = value + 0.0;
                    let live = extended.map_or_else(|| Smoothed::plain(seed), Smoothed::from_wide);
                    self.activity = Activity::Ready(live);
                    return Some(live.value());
                }
                let previous = seed.sum;
                let previous_wide = seed.wide;
                seed.sum += value;
                seed.wide = if extended.is_none() && (rounded_ema || previous_wide.is_none())
                    && previous.is_finite() && value.is_finite() && (seed.sum.is_normal() || seed.sum == 0.0)
                {
                    // A normal sum or exact zero rounds the same in either
                    // exponent range. Lift it only if the seed needs recovery.
                    None
                } else {
                    let prior = if rounded_ema && previous.is_finite() { None } else { previous_wide };
                    Some(prior.unwrap_or_else(|| Wide::of(previous)) + extended.unwrap_or_else(|| Wide::of(value)))
                };
                if seed.remaining > 0 {
                    self.activity = Activity::Seeding(seed);
                    return None;
                }
                let plain = seed.sum / self.period as f64;
                let mut live = Smoothed::plain(plain);
                if !plain.is_finite() || (!rounded_ema
                    && (extended.is_some() || plain == 0.0 || volas_numeric::ieee::near_decay(plain)))
                {
                    let mean = seed.exact_scale() / self.period as f64;
                    if !plain.is_finite() || !mean.is_zero() {
                        live = if rounded_ema { Smoothed::plain(mean.value()) } else { Smoothed::from_wide(mean) };
                    }
                }
                self.activity = if live.value().is_nan() {
                    Activity::Poisoned { warmup: 0 }
                } else {
                    Activity::Ready(live)
                };
                Some(live.value())
            }
            Activity::Poisoned { warmup } => {
                let warmup = warmup.saturating_sub(1);
                self.activity = Activity::Poisoned { warmup };
                (warmup == 0).then_some(f64::NAN)
            }
            Activity::Ready(mut live) => {
                let result = if value.is_nan() {
                    f64::NAN
                } else if rounded_ema && elapsed == 1 {
                    let result = crate::raw::smoothing::ema(live.value(), value, self.alpha);
                    live = Smoothed::plain(result);
                    result
                } else if matches!(self.average, Average::WeightedEma)
                    && elapsed == 1
                    && (extended.is_some() || volas_numeric::ieee::near_decay(value)
                        || volas_numeric::ieee::near_decay(live.value())
                        || (!live.scaled().scale().is_plain()
                            && live.scaled().wide_values()[0] != Wide::of(live.value())))
                {
                    let previous = live.scaled().wide_values()[0];
                    let incoming = extended.unwrap_or_else(|| Wide::of(value));
                    let weighted = Weighted::new(self.alpha);
                    live = Smoothed::from_wide(previous.combine(incoming, |prev, next| weighted.step(prev, next)));
                    live.value()
                } else if let Some(wide) = extended {
                    self.codec.advance_extended(&mut live, wide, elapsed)
                } else if matches!(self.average, Average::Initialized(_) | Average::WeightedEma) {
                    if elapsed > 1 {
                        self.codec.advance_across_gap(&mut live, value, self.alpha, elapsed)
                    } else {
                        let step = Weighted::new(self.alpha);
                        let value = if matches!(self.average, Average::WeightedEma) {
                            step.step(live.value(), value)
                        } else {
                            step.underflow_checked(live.value(), value)
                        };
                        live = Smoothed::plain(value);
                        live.value()
                    }
                } else {
                    let mut state = self.codec.bind_live(live);
                    let result = self.codec.advance_positions(&mut state, value, elapsed)
                        .expect("the stage owns its bound activity and advances its row");
                    live = state.live;
                    result
                };
                self.activity = if result.is_nan() {
                    Activity::Poisoned { warmup: 0 }
                } else {
                    Activity::Ready(live)
                };
                Some(result)
            }
        }
    }
    pub(crate) fn unit_magnitude(&self) -> f64 {
        match self.activity {
            Activity::Seeding(seed) => seed.wide.map_or(seed.sum, Wide::value),
            Activity::Ready(live) => live.value(),
            Activity::Poisoned { .. } => 0.0,
        }
    }

    pub(crate) fn change_units(&mut self, change: i64) {
        match &mut self.activity {
            Activity::Seeding(seed) => {
                seed.wide = Some(seed.exact_scale().scale_pow2(change));
                seed.sum = volas_numeric::ieee::shift_wide_exp(seed.sum, change);
            }
            Activity::Ready(live) => *live = live.shifted(change),
            Activity::Poisoned { .. } => {}
        }
    }

    pub(crate) fn seeded(&self) -> Option<Smoothed> {
        match self.activity {
            Activity::Ready(live) => Some(live),
            Activity::Poisoned { warmup: 0 } => Some(Smoothed::plain(f64::NAN)),
            _ => None,
        }
    }

    pub(crate) const WORDS: usize = 10;

    pub(crate) fn write(&self, words: &mut [f64]) {
        use crate::resume::write_optional_row;
        words.fill(0.0);
        write_optional_row(self.previous, &mut words[1..4]);
        match self.activity {
            Activity::Seeding(seed) => {
                crate::resume::write_integer(seed.remaining, &mut words[4..6]);
                words[6] = seed.sum;
                words[7..].copy_from_slice(&seed.exact_scale().state_words());
            }
            Activity::Ready(live) => {
                words[0] = 1.0;
                assert!(live.write_snapshot(&mut words[4..4 + SmoothingCodec::WORDS]));
            }
            Activity::Poisoned { warmup } => {
                words[0] = 2.0;
                crate::resume::write_integer(warmup, &mut words[4..6]);
            }
        }
    }

    pub(crate) fn read_initialized(period: usize, init: f64, words: &[f64], cursor: crate::IndicatorCursor) -> Option<Self> {
        let mut stage = Self::initialized(period, init);
        let previous = crate::resume::read_optional_row(&words[1..4])?;
        if previous != cursor.last_observation {
            return None;
        }
        if previous.is_none() {
            let mut expected = [0.0; Self::WORDS];
            stage.write(&mut expected);
            return words.iter().zip(expected).all(|(a, b)| a.to_bits() == b.to_bits()).then_some(stage);
        }
        stage.activity = match words[0].to_bits() {
            tag if tag == 1.0_f64.to_bits() => {
                let end = 4 + SmoothingCodec::WORDS;
                let live = Smoothed::decode_in::<true>(&words[4..end])?;
                if live.value().is_nan() || !crate::resume::zero(&words[end..]) { return None; }
                Activity::Ready(live)
            }
            tag if tag == 2.0_f64.to_bits() && crate::resume::zero(&words[4..]) => Activity::Poisoned { warmup: 0 },
            _ => return None,
        };
        stage.previous = previous;
        Some(stage)
    }

    pub(crate) fn read(codec: SmoothingCodec, words: &[f64], range: &std::ops::Range<usize>, weighted: bool) -> Option<Self> {
        Self::read_seed_range(codec, words, range, weighted, -1074..=1088)
    }

    pub(crate) fn read_extended(codec: SmoothingCodec, words: &[f64], range: &std::ops::Range<usize>, weighted: bool) -> Option<Self> {
        Self::read_seed_range(codec, words, range, weighted, -2200..=2115)
    }

    fn read_seed_range(
        codec: SmoothingCodec, words: &[f64], range: &std::ops::Range<usize>, weighted: bool,
        seed_exponents: std::ops::RangeInclusive<i64>,
    ) -> Option<Self> {
        use crate::resume::{read_integer, read_optional_row, zero};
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
                let wide = Wide::from_state_words(words[7..].try_into().ok()?)?;
                if remaining == 0 || seen > max_seen || previous.is_some() != (seen != 0)
                    || (seen == 0 && !zero(&words[6..]))
                    || wide.exponent().is_some_and(|power| !seed_exponents.contains(&power))
                {
                    return None;
                }
                let sum = words[6];
                let retained = wide.state_words().map(f64::to_bits) != Wide::of(sum).state_words().map(f64::to_bits);
                Activity::Seeding(Seed { remaining, sum, wide: retained.then_some(wide) })
            }
            tag if tag == 1.0_f64.to_bits() => {
                let end = 4 + SmoothingCodec::WORDS;
                let live = Smoothed::decode_in::<true>(&words[4..end])?;
                if max_seen < period || live.value().is_nan() || !zero(&words[end..]) {
                    return None;
                }
                Activity::Ready(live)
            }
            tag if tag == 2.0_f64.to_bits() => {
                let warmup = read_integer(&words[4..6])?;
                if warmup >= period || period - warmup > max_seen || !zero(&words[6..]) {
                    return None;
                }
                Activity::Poisoned { warmup }
            }
            _ => return None,
        };
        stage.activity = activity;
        stage.previous = previous;
        Some(stage)
    }

}

pub(crate) fn smooth<const N: usize>(
    data: &Column, length: usize, average: Average, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    period(length)?;
    period(N)?;
    let len = data.len();
    if is_dense_float(data) {
        let lookback = match average {
            Average::Initialized(_) => 0,
            _ => N.saturating_mul(length - 1),
        };
        let scratch = len as u128 * size_of::<f64>() as u128 + contiguous_input_bytes(data);
        return dense_output(len, lookback, scratch, budget, |workspace| {
            let values = contiguous_input(data, workspace, 0)?;
            Ok(match average {
                Average::Initialized(init) => crate::raw::kernels::ewma_with_init(&values, length, init),
                _ => crate::raw::kernels::ema_cascade::<N>(&values, length),
            })
        });
    }
    run(&[data], KernelClock::Recursive, options, 1, budget, |rows, _, admitted, slot| {
        let mut stages = [Stage::new(average, length); N];
        output(admitted, slot, len, (0..len).map(|row| {
            if rows.row(row) == KernelRow::Gap {
                return None;
            }
            let mut value = data.get_f64(row);
            for stage in &mut stages {
                value = stage.advance(row, value, options.recursive_clock)?;
            }
            Some(value)
        }))
    })
}

pub(crate) fn difference(
    data: &Column, fast: usize, slow: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    period(fast)?;
    if fast > slow {
        return Err(volas_core::VolasError::Value("fast period exceeds the slow period".into()));
    }
    let len = data.len();
    if is_dense_float(data) {
        // The fused kernel may keep the first pass alive during recovery.
        let scratch = len as u128 * 2 * size_of::<f64>() as u128 + contiguous_input_bytes(data);
        return dense_output(len, slow - 1, scratch, budget, |workspace| {
            let values = contiguous_input(data, workspace, 0)?;
            Ok(crate::raw::kernels::ema_diff_seeded(&values, fast, slow))
        });
    }
    run(&[data], KernelClock::Recursive, options, 1, budget, |rows, _, admitted, slot| {
        let mut fast = Stage::new(Average::Ema, fast);
        let mut slow = Stage::new(Average::Ema, slow);
        output(admitted, slot, len, (0..len).map(|row| {
            if rows.row(row) == KernelRow::Gap {
                return None;
            }
            let value = data.get_f64(row);
            let fast = fast.advance(row, value, options.recursive_clock);
            let slow = slow.advance(row, value, options.recursive_clock);
            Some(fast? - slow?)
        }))
    })
}
