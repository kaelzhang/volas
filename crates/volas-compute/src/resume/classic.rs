//! Typed transitions for previous-close, MACD and pointwise indicators.

use super::activity::{read_deferred, Deferred, RowInput};
use super::pipeline::Projection;
use super::{
    IndicatorCursor, IndicatorKernel, IndicatorOptions, NanPolicy, Result, SmoothingCodec, Stage,
    Words,
};
use crate::raw::indicators as raw;
use crate::raw::kernels::clock;

#[derive(Default)]
pub(super) struct TrueRange {
    close: Option<Deferred>,
}

impl TrueRange {
    pub(super) const WORDS: usize = 2;

    pub(super) fn advance(
        &mut self,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        let policy = options.nan_policy;
        if options.window_clock == crate::Clock::Observations && !input.complete(3, policy) {
            return Ok((false, None));
        }
        let prior = clock::lagged(cursor.last_observation.zip(self.close), absolute, options.window_clock);
        let output = if let Some(close) = prior {
            read_deferred(
                [
                    input.deferred(0, policy),
                    input.deferred(1, policy),
                    Some(close),
                ],
                policy,
            )?
            .map(|values| {
                if values.iter().any(|value| value.is_nan()) {
                    f64::NAN
                } else {
                    raw::tr_value(values)
                }
            })
        } else {
            None
        };
        // Today's close is first used on a later row. Carry its domain status
        // so a suffix reports an error only if it actually reads this close.
        let close = input.deferred(2, policy);
        if close.is_some() {
            self.close = close;
        }
        Ok((close.is_some(), output))
    }

    pub(super) fn write(&self, words: &mut [f64]) {
        if let Some(close) = self.close {
            close.write(words);
        } else {
            words.fill(0.0);
        }
    }

    pub(super) fn read(words: Words<'_>, cursor: IndicatorCursor) -> Option<Self> {
        let close = if cursor.last_observation.is_some() {
            Some(Deferred::restore(words.array(0))?)
        } else {
            if !words.is_zero() {
                return None;
            }
            None
        };
        Some(Self { close })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Macd {
    fast: Stage,
    slow: Stage,
    signal: Option<Stage>,
}

impl Macd {
    pub(super) const WORDS: usize = 3 * Stage::WORDS;

    pub(super) fn new(fast: usize, slow: usize, signal: Option<usize>) -> Self {
        let stage = |period| Stage::periodic(SmoothingCodec::ema(period));
        Self {
            fast: stage(fast),
            slow: stage(slow),
            signal: signal.map(stage),
        }
    }

    pub(super) fn advance(
        &mut self,
        histogram: bool,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        let Some([value]) = input.read([0], options.nan_policy)? else {
            return Ok((false, None));
        };
        let mut next = *self;
        let clock = options.recursive_clock;
        let fast_value = next.fast.advance(absolute, value, clock);
        let slow_value = next.slow.advance(absolute, value, clock);
        let line = fast_value
            .zip(slow_value)
            .map(|(fast, slow)| project(next.fast, fast).difference(project(next.slow, slow)));
        let mut output = line.map(|line| line.value);
        if let Some(signal) = &mut next.signal {
            output = None;
            if let Some(line) = line {
                if super::classify(&[Some(line.value)], options.nan_policy)? {
                    let step = if line.is_extended() {
                        signal.advance_wide(absolute, line.signal_value(), clock)
                    } else {
                        signal.advance(absolute, line.value, clock)
                    };
                    if let Some(value) = step {
                        output = Some(if histogram {
                            let signal = project(*signal, value);
                            if line.is_extended() || signal.is_extended() {
                                line.difference(signal).value
                            } else {
                                line.value - value
                            }
                        } else {
                            value
                        });
                    }
                }
            }
        }
        *self = next;
        Ok((true, output))
    }

    pub(super) fn write(&self, words: &mut [f64]) {
        let width = Stage::WORDS;
        self.fast.write(&mut words[..width]);
        self.slow.write(&mut words[width..2 * width]);
        let tail = &mut words[2 * width..];
        if let Some(signal) = self.signal {
            signal.write(tail);
        } else {
            tail.fill(0.0);
        }
    }

    pub(super) fn read(
        fast: usize,
        slow: usize,
        signal: Option<usize>,
        words: Words<'_>,
        cursor: IndicatorCursor,
    ) -> Option<Self> {
        let width = Stage::WORDS;
        let stage = |period, index| {
            Stage::read(
                SmoothingCodec::ema(period),
                &words.array::<{ Stage::WORDS }>(index * width),
                &cursor.range(),
                false,
                false,
            )
        };
        let slow_stage = stage(slow, 1)?;
        let fast_stage = stage(fast, 0)?;
        let remaining = slow_stage.seed_remaining();
        let observed = slow - remaining;
        if slow_stage.last_observation() != cursor.last_observation
            || fast_stage.last_observation() != cursor.last_observation
            || fast_stage.seed_remaining() != fast.saturating_sub(observed)
        {
            return None;
        }
        let signal = if let Some(period) = signal {
            let stage = Stage::read(
                SmoothingCodec::ema(period),
                &words.array::<{ Stage::WORDS }>(2 * width),
                &cursor.range(),
                false,
                true,
            )?;
            if stage.last_observation() > cursor.last_observation
                || (remaining != 0 && stage.last_observation().is_some())
            {
                return None;
            }
            Some(stage)
        } else {
            if !words.sub(2 * width, width).is_zero() {
                return None;
            }
            None
        };
        Some(Self {
            fast: fast_stage,
            slow: slow_stage,
            signal,
        })
    }
}

fn project(stage: Stage, value: f64) -> Projection {
    let wide = stage
        .seeded()
        .expect("the stage projected")
        .scaled()
        .wide_values()[0];
    Projection::wide(value, wide)
}

pub(super) fn pointwise(
    kernel: &IndicatorKernel,
    input: RowInput<'_>,
    policy: NanPolicy,
) -> Result<Option<f64>> {
    Ok(match kernel {
        IndicatorKernel::AveragePrice => input
            .read([0, 1, 2, 3], policy)?
            .map(|[o, h, l, c]| raw::avgprice_value(o, h, l, c)),
        IndicatorKernel::MedianPrice => input
            .read([0, 1], policy)?
            .map(|[h, l]| raw::medprice_value(h, l)),
        IndicatorKernel::TypicalPrice => input
            .read([0, 1, 2], policy)?
            .map(|[h, l, c]| raw::typprice_value(h, l, c)),
        IndicatorKernel::WeightedClosePrice => input
            .read([0, 1, 2], policy)?
            .map(|[h, l, c]| raw::wclprice_value(h, l, c)),
        IndicatorKernel::BalanceOfPower => input
            .read([0, 1, 2, 3], policy)?
            .map(|[o, h, l, c]| raw::bop_value(o, h, l, c)),
        _ => unreachable!("pointwise kernel"),
    })
}

#[derive(Clone, Copy, Default)]
pub(super) struct Streak {
    previous: Option<f64>,
    length: f64,
}

impl Streak {
    pub(super) const WORDS: usize = 2;

    pub(super) fn advance(&mut self, value: f64) -> f64 {
        self.length = self.previous.replace(value).map_or(0.0, |previous| {
            raw::streak_next(previous, value, self.length)
        });
        self.length
    }

    pub(super) fn write(self, words: &mut [f64]) {
        words.copy_from_slice(&[self.previous.unwrap_or_default(), self.length]);
    }

    pub(super) fn read(
        [value, length]: [f64; Self::WORDS],
        cursor: IndicatorCursor,
    ) -> Option<Self> {
        let Some(last) = cursor.last_observation else {
            return super::zero(&[value, length]).then(Self::default);
        };
        if !length.is_finite()
            || length.fract() != 0.0
            || length.abs() > (last - cursor.history_start) as f64
        {
            return None;
        }
        Some(Self {
            previous: Some(value),
            length,
        })
    }
}

#[derive(Default)]
pub(super) struct Swing {
    previous: Option<[Deferred; 2]>,
    total: [f64; 2],
}

impl Swing {
    pub(super) const WORDS: usize = 6;

    pub(super) fn advance(
        &mut self,
        limit: f64,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        let policy = options.nan_policy;
        let Some([open, high, low, close]) = input.read([0, 1, 2, 3], policy)? else {
            return Ok((false, None));
        };
        let prior = clock::lagged(cursor.last_observation.zip(self.previous), absolute, options.window_clock);
        let endpoint = [Deferred::Number(open), Deferred::Number(close)];
        let Some([previous_open, previous_close]) = prior else {
            let first = self.previous.is_none();
            self.previous = Some(endpoint);
            return Ok((true, first.then_some(0.0)));
        };
        let bar = [open, high, low, close, previous_open.read(policy)?, previous_close.read(policy)?];
        self.previous = Some(endpoint);
        let result = if bar.iter().any(|value| value.is_nan()) {
            self.total = [f64::NAN, 0.0];
            f64::NAN
        } else {
            raw::asi_add(&mut self.total, bar, limit)
        };
        Ok((true, Some(result)))
    }

    pub(super) fn write(&self, words: &mut [f64]) {
        words[..2].copy_from_slice(&self.total);
        if let Some([open, close]) = self.previous {
            open.write(&mut words[2..4]);
            close.write(&mut words[4..6]);
        } else {
            words[2..].fill(0.0);
        }
    }

    pub(super) fn read(words: Words<'_>, cursor: IndicatorCursor) -> Option<Self> {
        let total = words.array(0);
        volas_numeric::wide::Wide::from_words(total)?;
        if cursor.last_observation.is_none() {
            return words.is_zero().then(Self::default);
        }
        let previous = Some([
            Deferred::restore(words.array(2))?,
            Deferred::restore(words.array(4))?,
        ]);
        Some(Self { previous, total })
    }
}

pub(super) struct Force {
    close: Option<Deferred>,
    average: Stage,
}

impl Force {
    pub(super) const WORDS: usize = 2 + Stage::WORDS;

    pub(super) fn new(period: usize) -> Self {
        Self {
            close: None,
            average: Stage::periodic(SmoothingCodec::ema(period)),
        }
    }

    pub(super) fn advance(
        &mut self,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        let policy = options.nan_policy;
        if !input.complete(2, policy) {
            return Ok((false, None));
        }
        let Some(close) = input.deferred(0, policy) else {
            return Ok((false, None));
        };
        let Some(prior) = self.close else {
            self.close = Some(close);
            return Ok((true, None));
        };
        let reads = [Some(close), Some(prior), input.deferred(1, policy)];
        let Some([price, prior, volume]) = read_deferred(reads, policy)? else {
            return Ok((false, None));
        };
        let force = raw::efi_force(price, prior, volume);
        if !super::classify(&[Some(force)], policy)? {
            self.close = Some(close);
            return Ok((true, None));
        }
        let force = raw::efi_wide_force(price, prior, volume, force);
        let value = self.average.advance_wide(absolute, force, options.recursive_clock);
        self.close = Some(close);
        Ok((true, value))
    }

    pub(super) fn write(&self, words: &mut [f64]) {
        if let Some(close) = self.close {
            close.write(&mut words[..2]);
        } else {
            words[..2].fill(0.0);
        }
        self.average.write(&mut words[2..]);
    }

    pub(super) fn read(period: usize, words: Words<'_>, cursor: IndicatorCursor) -> Option<Self> {
        let average = Stage::read(
            SmoothingCodec::ema(period),
            &words.array::<{ Stage::WORDS }>(2),
            &cursor.range(),
            false,
            true,
        )?;
        let close = if cursor.last_observation.is_some() {
            Some(Deferred::restore(words.array(0))?)
        } else {
            if !words.sub(0, 2).is_zero() {
                return None;
            }
            None
        };
        if average.last_observation() > cursor.last_observation
            || average.last_observation() == Some(cursor.history_start)
        {
            return None;
        }
        Some(Self { close, average })
    }
}

#[derive(Clone, Copy)]
enum IncreasePrev {
    F64(f64),
    I64(i64),
}

impl IncreasePrev {
    fn read_row(input: RowInput<'_>, policy: NanPolicy) -> Option<Self> {
        let filter_nan = |x: f64| (!(x.is_nan() && policy == NanPolicy::Omit)).then_some(Self::F64(x));
        match input {
            RowInput::Columns { inputs, row } => {
                let col = inputs[0];
                if !col.is_valid(row) {
                    return None;
                }
                if let Some(ints) = col.as_i64() {
                    Some(Self::I64(ints[row]))
                } else {
                    filter_nan(col.get_f64(row))
                }
            }
            RowInput::Scalars(values) => match values[0] {
                volas_core::Scalar::NA(_) => None,
                volas_core::Scalar::I64(v) => Some(Self::I64(v)),
                volas_core::Scalar::I32(v) => Some(Self::F64(f64::from(v))),
                volas_core::Scalar::F64(v) => filter_nan(v),
                volas_core::Scalar::F32(v) => filter_nan(f64::from(v)),
                volas_core::Scalar::Bool(b) => Some(Self::F64(f64::from(u8::from(b)))),
            },
            RowInput::Values(values) => values[0].and_then(filter_nan),
        }
    }

    fn is_nan(self) -> bool {
        matches!(self, Self::F64(x) if x.is_nan())
    }

    fn matches_direction(self, previous: Self, direction: i32) -> bool {
        use std::cmp::Ordering;
        let desired = match direction.signum() {
            1 => Some(Ordering::Greater),
            -1 => Some(Ordering::Less),
            _ => None,
        };
        let order = match (self, previous) {
            (Self::I64(a), Self::I64(b)) => Some(a.cmp(&b)),
            (Self::F64(a), Self::F64(b)) => a.partial_cmp(&b),
            (Self::I64(a), Self::F64(b)) => (a as f64).partial_cmp(&b),
            (Self::F64(a), Self::I64(b)) => a.partial_cmp(&(b as f64)),
        };
        desired.is_some_and(|want| order == Some(want))
    }
}

#[derive(Default, Clone, Copy)]
pub(super) struct Increase {
    prev: Option<IncreasePrev>,
    observed: usize,
    last_false: Option<usize>,
    last_unknown: Option<usize>,
}

impl Increase {
    pub(super) const WORDS: usize = 11;

    pub(super) fn advance(
        &mut self,
        repeat: usize,
        direction: i32,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        let curr = IncreasePrev::read_row(input, options.nan_policy);
        let (is_obs, truth) = if options.window_clock == crate::Clock::Positions {
            let Some(c) = curr else {
                self.prev = None;
                return Ok((false, self.step_kleene(repeat, None)));
            };
            let prior = (absolute > 0 && cursor.last_observation == Some(absolute - 1))
                .then_some(self.prev)
                .flatten();
            let truth = if let Some(p) = prior {
                if options.nan_policy == NanPolicy::Raise && repeat > 0 {
                    if p.is_nan() {
                        return Err(volas_core::VolasError::Value(format!(
                            "NaN in an indicator input at row {}",
                            absolute - 1
                        )));
                    }
                    if c.is_nan() {
                        return Err(volas_core::VolasError::Value(format!(
                            "NaN in an indicator input at row {absolute}"
                        )));
                    }
                }
                Some(c.matches_direction(p, direction))
            } else {
                None
            };
            self.prev = Some(c);
            (true, truth)
        } else {
            let Some(c) = curr else {
                return Ok((false, None));
            };
            let truth = if let Some(p) = self.prev {
                if options.nan_policy == NanPolicy::Raise && repeat > 0 {
                    if p.is_nan() {
                        let err_row = cursor.last_observation.unwrap_or(absolute);
                        return Err(volas_core::VolasError::Value(format!(
                            "NaN in an indicator input at row {err_row}"
                        )));
                    }
                    if c.is_nan() {
                        return Err(volas_core::VolasError::Value(format!(
                            "NaN in an indicator input at row {absolute}"
                        )));
                    }
                }
                Some(c.matches_direction(p, direction))
            } else {
                None
            };
            self.prev = Some(c);
            (true, truth)
        };
        Ok((is_obs, self.step_kleene(repeat, truth)))
    }

    fn step_kleene(&mut self, repeat: usize, truth: Option<bool>) -> Option<f64> {
        match truth {
            Some(true) => {}
            Some(false) => self.last_false = Some(self.observed),
            None => self.last_unknown = Some(self.observed),
        }
        let left = (self.observed + 1).saturating_sub(repeat);
        let has_false = self.last_false.is_some_and(|at| at >= left);
        let known = repeat != 0
            && (has_false || (self.observed + 1 >= repeat && self.last_unknown.is_none_or(|at| at < left)));
        self.observed += 1;
        known.then_some(if has_false { 0.0 } else { 1.0 })
    }

    pub(super) fn write(&self, words: &mut [f64]) {
        words.fill(0.0);
        match self.prev {
            None => {}
            Some(IncreasePrev::F64(v)) => {
                words[0] = 1.0;
                words[1] = v;
            }
            Some(IncreasePrev::I64(v)) => {
                let bits = v as u64;
                words[0] = 2.0;
                words[1] = (bits & 0xFFFF_FFFF) as f64;
                words[2] = (bits >> 32) as f64;
            }
        }
        crate::state_words::write_integer(self.observed, &mut words[3..5]);
        if let Some(at) = self.last_false {
            words[5] = 1.0;
            crate::state_words::write_integer(at, &mut words[6..8]);
        }
        if let Some(at) = self.last_unknown {
            words[8] = 1.0;
            crate::state_words::write_integer(at, &mut words[9..11]);
        }
    }

    pub(super) fn read(words: Words<'_>, cursor: IndicatorCursor) -> Option<Self> {
        use crate::state_words::{read_integer, read_u32};
        let prev = match read_u32(words.get(0))? {
            0 => {
                if words.get(1).to_bits() != 0 || words.get(2).to_bits() != 0 {
                    return None;
                }
                None
            }
            1 => {
                if words.get(2).to_bits() != 0 {
                    return None;
                }
                Some(IncreasePrev::F64(words.get(1)))
            }
            2 => {
                let lo = read_u32(words.get(1))?;
                let hi = read_u32(words.get(2))?;
                Some(IncreasePrev::I64((((hi as u64) << 32) | (lo as u64)) as i64))
            }
            _ => return None,
        };
        let observed = read_integer(&words.array::<2>(3))?;
        if observed > cursor.range().len() || (observed == 0 && prev.is_some()) {
            return None;
        }
        let last_false = match read_u32(words.get(5))? {
            0 => {
                if words.get(6).to_bits() != 0 || words.get(7).to_bits() != 0 {
                    return None;
                }
                None
            }
            1 => {
                let at = read_integer(&words.array::<2>(6))?;
                (at < observed).then_some(at)?
                    .into()
            }
            _ => return None,
        };
        let last_unknown = match read_u32(words.get(8))? {
            0 => {
                if words.get(9).to_bits() != 0 || words.get(10).to_bits() != 0 {
                    return None;
                }
                None
            }
            1 => {
                let at = read_integer(&words.array::<2>(9))?;
                (at < observed).then_some(at)?
                    .into()
            }
            _ => return None,
        };
        Some(Self { prev, observed, last_false, last_unknown })
    }
}
