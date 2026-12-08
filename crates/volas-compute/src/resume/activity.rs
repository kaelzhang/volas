//! Stage-local operand admission and fixed mathematical checkpoint bodies.

use super::{
    AdmittedWorkspace, Clock, Column, IndicatorCursor, IndicatorKernel, IndicatorOptions,
    NanPolicy, Result, Scalar, SmoothingCodec, Stage, VolasError, Words,
};
use super::classic::{Force, Macd, Swing, TrueRange, pointwise};
use crate::raw::indicators::{
    ChannelActivity, CumulativeActivity, GainLossActivity, HilbertActivity, Parabolic,
};

#[derive(Clone, Copy)]
pub(crate) enum RowInput<'a> {
    Columns {
        inputs: &'a [&'a Column],
        row: usize,
    },
    Values(&'a [Option<f64>]),
    Scalars(&'a [Scalar]),
}

#[derive(Clone, Copy)]
pub(crate) enum Deferred {
    Number(f64),
    OutsideFloatDomain,
}

impl Deferred {
    pub(crate) fn read(self, policy: NanPolicy) -> Result<f64> {
        match self {
            Self::Number(number) if number.is_nan() && policy == NanPolicy::Raise => Err(
                volas_core::VolasError::Value("NaN in an indicator operand".into()),
            ),
            Self::Number(number) => Ok(number),
            Self::OutsideFloatDomain => Err(volas_core::VolasError::Overflow(
                "integer outside the float input domain".into(),
            )),
        }
    }

    pub(crate) fn restore([tag, value]: [f64; 2]) -> Option<Self> {
        match super::read_u32(tag)? {
            1 => Some(Self::Number(value)),
            2 if value.to_bits() == 0 => Some(Self::OutsideFloatDomain),
            _ => None,
        }
    }

    pub(crate) fn write(self, words: &mut [f64]) {
        words.copy_from_slice(&match self {
            Self::Number(value) => [1.0, value],
            Self::OutsideFloatDomain => [2.0, 0.0],
        });
    }
}

/// Resolve a joint observation after testing presence in every slot.
pub(super) fn read_deferred<const N: usize>(
    values: [Option<Deferred>; N],
    policy: NanPolicy,
) -> Result<Option<[f64; N]>> {
    if values.iter().any(Option::is_none) {
        return Ok(None);
    }
    if policy == NanPolicy::Raise
        && values.iter().any(|value| matches!(value, Some(Deferred::Number(x)) if x.is_nan()))
    {
        return Err(VolasError::Value("NaN in an indicator operand".into()));
    }
    let mut output = [0.0; N];
    for (destination, value) in output.iter_mut().zip(values) {
        *destination = value.expect("joint observation").read(policy)?;
    }
    Ok(Some(output))
}

impl RowInput<'_> {
    pub(super) fn check_width(self, expected: usize) -> Result<()> {
        let actual = match self {
            Self::Columns { inputs, .. } => inputs.len(),
            Self::Values(values) => values.len(),
            Self::Scalars(values) => values.len(),
        };
        if actual != expected {
            return Err(VolasError::Shape("incorrect number of indicator operands".into()));
        }
        Ok(())
    }

    pub(crate) fn deferred(self, slot: usize, policy: NanPolicy) -> Option<Deferred> {
        let integer = |value: i64| {
            if volas_core::numeric::in_f64_domain(value) {
                Deferred::Number(value as f64)
            } else {
                Deferred::OutsideFloatDomain
            }
        };
        let value = match self {
            Self::Values(values) => Deferred::Number(values[slot]?),
            Self::Scalars(values) => match values[slot] {
                Scalar::NA(_) => return None,
                Scalar::F64(value) => Deferred::Number(value),
                Scalar::F32(value) => Deferred::Number(f64::from(value)),
                Scalar::I64(value) => integer(value),
                Scalar::I32(value) => Deferred::Number(f64::from(value)),
                Scalar::Bool(value) => Deferred::Number(f64::from(u8::from(value))),
            },
            Self::Columns { inputs, row } => {
                let column = inputs[slot];
                if !column.is_valid(row) {
                    return None;
                }
                if let Some(values) = column.as_i64() {
                    integer(values[row])
                } else {
                    Deferred::Number(column.get_f64(row))
                }
            }
        };
        (!matches!(value, Deferred::Number(x) if x.is_nan() && policy == NanPolicy::Omit))
            .then_some(value)
    }

    pub(crate) fn read<const N: usize>(
        self,
        indices: [usize; N],
        policy: NanPolicy,
    ) -> Result<Option<[f64; N]>> {
        read_deferred(indices.map(|i| self.deferred(i, policy)), policy)
    }

    pub(super) fn joint(
        self, count: usize, first_close: bool, policy: NanPolicy,
    ) -> Result<[Option<f64>; 8]> {
        let mut values = [None; 8];
        if first_close {
            if let Some([close]) = self.read([2], policy)? {
                values[..3].copy_from_slice(&[Some(0.0), Some(0.0), Some(close)]);
            }
            return Ok(values);
        }
        let mut read = [Some(Deferred::Number(0.0)); 8];
        for (slot, value) in read[..count].iter_mut().enumerate() {
            *value = self.deferred(slot, policy);
        }
        if let Some(row) = read_deferred(read, policy)? {
            for (value, input) in values[..count].iter_mut().zip(row) {
                *value = Some(input);
            }
        }
        Ok(values)
    }
}

pub(super) enum Activity {
    Channel(ChannelActivity),
    GainLoss(GainLossActivity),
    Hilbert(HilbertActivity),
    Cumulative(CumulativeActivity),
    Tillson([Stage; 6]),
    TrueRange(TrueRange),
    Macd(Macd),
    Pointwise,
    Parabolic(Parabolic),
    Swing(Swing),
    Force(Force),
}

impl Activity {
    pub(super) fn width(kernel: &IndicatorKernel) -> Option<usize> {
        match *kernel {
            IndicatorKernel::Volatility(codec) if codec.channel() => Some(ChannelActivity::WORDS),
            IndicatorKernel::GainLoss(_) => Some(GainLossActivity::WORDS),
            IndicatorKernel::Tillson { .. } => Some(6 * Stage::WORDS),
            IndicatorKernel::CumulativeVolume(_) => Some(CumulativeActivity::WORDS),
            IndicatorKernel::Hilbert { line, .. } => Some(HilbertActivity::word_len(line)),
            IndicatorKernel::TrueRange => Some(TrueRange::WORDS),
            IndicatorKernel::Sar { .. } | IndicatorKernel::SarExt { .. } => Some(Parabolic::WORDS),
            IndicatorKernel::AccumulativeSwing { .. } => Some(Swing::WORDS),
            IndicatorKernel::ElderForce { .. } => Some(Force::WORDS),
            IndicatorKernel::Macd { .. } => Some(Macd::WORDS),
            IndicatorKernel::AveragePrice | IndicatorKernel::MedianPrice | IndicatorKernel::TypicalPrice
            | IndicatorKernel::WeightedClosePrice | IndicatorKernel::BalanceOfPower => Some(0),
            _ => None,
        }
    }

    pub(super) fn new(kernel: &IndicatorKernel) -> Option<Self> {
        match *kernel {
            IndicatorKernel::Volatility(codec) if codec.channel() => {
                Some(Self::Channel(ChannelActivity::new(codec)))
            }
            IndicatorKernel::GainLoss(_) => Some(Self::GainLoss(GainLossActivity::new())),
            IndicatorKernel::Tillson { period, .. } => Some(Self::Tillson(
                [Stage::cascade(SmoothingCodec::ema(period), true); 6],
            )),
            IndicatorKernel::CumulativeVolume(kind) => {
                Some(Self::Cumulative(CumulativeActivity::new(kind)))
            }
            IndicatorKernel::Hilbert { line, .. } => {
                Some(Self::Hilbert(HilbertActivity::new(line)))
            }
            IndicatorKernel::TrueRange => Some(Self::TrueRange(TrueRange::default())),
            IndicatorKernel::Sar { .. } | IndicatorKernel::SarExt { .. } => Some(Self::Parabolic(Parabolic::default())),
            IndicatorKernel::AccumulativeSwing { .. } => Some(Self::Swing(Swing::default())),
            IndicatorKernel::ElderForce { period } => Some(Self::Force(Force::new(period))),
            IndicatorKernel::Macd { fast, slow, signal, .. } => Some(Self::Macd(Macd::new(fast, slow, signal))),
            IndicatorKernel::AveragePrice | IndicatorKernel::MedianPrice | IndicatorKernel::TypicalPrice
            | IndicatorKernel::WeightedClosePrice | IndicatorKernel::BalanceOfPower => Some(Self::Pointwise),
            _ => None,
        }
    }

    pub(super) fn advance(
        &mut self,
        kernel: &IndicatorKernel,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
        workspace: Option<&AdmittedWorkspace>,
    ) -> Result<(bool, Option<f64>)> {
        match (self, kernel) {
            (Self::Channel(state), IndicatorKernel::Volatility(codec)) => {
                state.advance(*codec, absolute, input, options)
            }
            (Self::GainLoss(state), IndicatorKernel::GainLoss(codec)) => {
                let Some([value]) = input.read([0], options.nan_policy)? else {
                    return Ok((false, None));
                };
                let elapsed = if options.recursive_clock == Clock::Positions {
                    cursor.last_observation.map_or(1, |row| absolute - row)
                } else {
                    1
                };
                Ok((true, state.advance(*codec, value, elapsed)))
            }
            (Self::Hilbert(state), IndicatorKernel::Hilbert { second, .. }) => {
                let Some([value]) = input.read([0], options.nan_policy)? else {
                    return Ok((false, None));
                };
                Ok((
                    true,
                    state.advance(value).map(|pair| pair[usize::from(*second)]),
                ))
            }
            (Self::Cumulative(state), IndicatorKernel::CumulativeVolume(kind)) => {
                state.advance(*kind, cursor, absolute, input, options, workspace)
            }
            (Self::Tillson(stages), IndicatorKernel::Tillson { period, vfactor }) => {
                let Some([value]) = input.read([0], options.nan_policy)? else {
                    return Ok((false, None));
                };
                let mut next = *stages;
                let output = super::borrowed::advance_cascade(
                    &mut next,
                    absolute,
                    value,
                    options.recursive_clock,
                    options.nan_policy,
                )?
                .map(|(values, _)| {
                    crate::raw::indicators::t3_projection(*period, *vfactor, &values)
                });
                *stages = next;
                Ok((true, output))
            }
            (Self::TrueRange(state), IndicatorKernel::TrueRange) => {
                state.advance(cursor, absolute, input, options)
            }
            (Self::Macd(state), IndicatorKernel::Macd { fast, histogram, .. }) => {
                state.advance(*fast, *histogram, absolute, input, options)
            }
            (Self::Parabolic(state), IndicatorKernel::Sar { .. } | IndicatorKernel::SarExt { .. }) => {
                let Some(bar) = input.read([0, 1], options.nan_policy)? else { return Ok((false, None)); };
                Ok((true, state.advance(kernel, bar)?))
            }
            (Self::Swing(state), IndicatorKernel::AccumulativeSwing { limit }) => {
                state.advance(*limit, input, options.nan_policy)
            }
            (Self::Force(state), IndicatorKernel::ElderForce { .. }) => {
                state.advance(absolute, input, options.nan_policy)
            }
            (Self::Pointwise, kernel) => {
                let result = pointwise(kernel, input, options.nan_policy)?;
                Ok((result.is_some(), result))
            }
            _ => unreachable!("activity matches its kernel"),
        }
    }

    pub(super) fn write(&self, words: &mut [f64], cursor: IndicatorCursor) {
        match self {
            Self::Channel(state) => state.write(words),
            Self::GainLoss(state) => state.write(words),
            Self::Cumulative(state) => state.write(words, cursor),
            Self::Tillson(stages) => {
                for (stage, words) in stages.iter().zip(words.chunks_exact_mut(Stage::WORDS)) {
                    stage.write(words);
                }
            }
            Self::Hilbert(state) => state.write(words),
            Self::TrueRange(state) => state.write(words),
            Self::Macd(state) => state.write(words),
            Self::Parabolic(state) => state.write(words),
            Self::Swing(state) => state.write(words),
            Self::Force(state) => state.write(words),
            Self::Pointwise => {}
        }
    }

    pub(super) fn read(
        kernel: &IndicatorKernel,
        words: Words<'_>,
        cursor: IndicatorCursor,
    ) -> Option<Self> {
        match *kernel {
            IndicatorKernel::Volatility(codec) if codec.channel() => {
                ChannelActivity::read(codec, words, cursor).map(Self::Channel)
            }
            IndicatorKernel::GainLoss(codec) => {
                GainLossActivity::read(codec, words, cursor).map(Self::GainLoss)
            }
            IndicatorKernel::Tillson { period, .. } => {
                let codec = SmoothingCodec::ema(period);
                let mut stages = [Stage::cascade(codec, true); 6];
                let mut last = cursor.last_observation;
                for (i, stage) in stages.iter_mut().enumerate() {
                    let end = last.map_or(cursor.history_start, |row| row + 1);
                    *stage = Stage::read(
                        codec,
                        &words.array::<{ Stage::WORDS }>(i * Stage::WORDS),
                        &(cursor.history_start..end),
                        true,
                    )?;
                    if i == 0 && stage.last_observation() != last {
                        return None;
                    }
                    last = stage.last_observation();
                }
                Some(Self::Tillson(stages))
            }
            IndicatorKernel::CumulativeVolume(kind) => {
                CumulativeActivity::read(kind, words, cursor).map(Self::Cumulative)
            }
            IndicatorKernel::Hilbert { line, .. } => {
                let maximum = cursor
                    .last_observation
                    .map_or(0, |row| row - cursor.history_start + 1);
                HilbertActivity::read(line, words, maximum).map(Self::Hilbert)
            }
            IndicatorKernel::TrueRange => TrueRange::read(words, cursor).map(Self::TrueRange),
            IndicatorKernel::Sar { .. } | IndicatorKernel::SarExt { .. } => Parabolic::read(kernel, words, cursor).map(Self::Parabolic),
            IndicatorKernel::AccumulativeSwing { .. } => Swing::read(words, cursor).map(Self::Swing),
            IndicatorKernel::ElderForce { period } => Force::read(period, words, cursor).map(Self::Force),
            IndicatorKernel::Macd { fast, slow, signal, .. } => {
                Macd::read(fast, slow, signal, words, cursor).map(Self::Macd)
            }
            IndicatorKernel::AveragePrice | IndicatorKernel::MedianPrice | IndicatorKernel::TypicalPrice
            | IndicatorKernel::WeightedClosePrice | IndicatorKernel::BalanceOfPower => Some(Self::Pointwise),
            _ => None,
        }
    }
}
