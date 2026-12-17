//! Operand reads and fixed mathematical checkpoint bodies.

use super::classic::{pointwise, Force, Increase, Macd, Swing, TrueRange};
use super::ema_oscillator::{Trix, Tsi};
use super::{
    AdmittedWorkspace, IndicatorCursor, IndicatorKernel, IndicatorOptions,
    Result, SmoothingCodec, Stage, Words,
};
use crate::column_kernel::gain_loss::GainLossActivity;
pub(crate) use crate::column_kernel::row_input::{read_deferred, Deferred, RowInput};
use crate::column_kernel::{
    hilbert::HilbertActivity, volatility_channel::ChannelActivity, volume::CumulativeActivity,
};
use crate::raw::indicators::{Parabolic, ParabolicSpec};

#[allow(
    clippy::large_enum_variant,
    reason = "retain inline storage without an additional heap allocation"
)]
pub(super) enum Activity {
    Channel(Box<ChannelActivity>),
    GainLoss(Box<GainLossActivity>),
    Hilbert(Box<HilbertActivity>),
    Cumulative(CumulativeActivity),
    Tillson(Box<[Stage; 6]>),
    TrueRange(TrueRange),
    Macd(Box<Macd>),
    Pointwise,
    Parabolic(Parabolic),
    Swing(Swing),
    Force(Force),
    Tsi(Box<Tsi>),
    Trix(Box<Trix>),
    Increase(Increase),
}

impl Activity {
    pub(super) fn copy_from(&mut self, src: &Self) -> bool {
        match (self, src) {
            (Self::GainLoss(d), Self::GainLoss(s)) => { d.clone_from(s); true }
            (Self::Hilbert(d), Self::Hilbert(s)) => { d.clone_from(s); true }
            (Self::Cumulative(d), Self::Cumulative(s)) => { d.clone_from(s); true }
            (Self::Tillson(d), Self::Tillson(s)) => { **d = **s; true }
            (Self::Macd(d), Self::Macd(s)) => { **d = **s; true }
            (Self::Pointwise, Self::Pointwise) => true,
            (Self::Parabolic(d), Self::Parabolic(s)) => { *d = *s; true }
            (Self::Tsi(d), Self::Tsi(s)) => { **d = **s; true }
            (Self::Trix(d), Self::Trix(s)) => { **d = **s; true }
            (Self::Increase(d), Self::Increase(s)) => { *d = *s; true }
            _ => false,
        }
    }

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
            IndicatorKernel::Tsi { .. } => Some(Tsi::WORDS),
            IndicatorKernel::Trix { .. } => Some(Trix::WORDS),
            IndicatorKernel::Increase { .. } => Some(Increase::WORDS),
            IndicatorKernel::AveragePrice
            | IndicatorKernel::MedianPrice
            | IndicatorKernel::TypicalPrice
            | IndicatorKernel::WeightedClosePrice
            | IndicatorKernel::BalanceOfPower => Some(0),
            _ => None,
        }
    }

    pub(super) fn new(kernel: &IndicatorKernel) -> Option<Self> {
        match *kernel {
            IndicatorKernel::Volatility(codec) if codec.channel() => {
                Some(Self::Channel(Box::new(ChannelActivity::new(codec))))
            }
            IndicatorKernel::GainLoss(_) => Some(Self::GainLoss(Box::new(GainLossActivity::new()))),
            IndicatorKernel::Tillson { period, .. } => Some(Self::Tillson(
                Box::new([Stage::cascade(SmoothingCodec::ema(period), true); 6]),
            )),
            IndicatorKernel::CumulativeVolume(kind) => {
                Some(Self::Cumulative(CumulativeActivity::new(kind)))
            }
            IndicatorKernel::Hilbert { line, .. } => {
                Some(Self::Hilbert(Box::new(HilbertActivity::new(line))))
            }
            IndicatorKernel::TrueRange => Some(Self::TrueRange(TrueRange::default())),
            IndicatorKernel::Sar { .. } | IndicatorKernel::SarExt { .. } => {
                Some(Self::Parabolic(Parabolic::default()))
            }
            IndicatorKernel::AccumulativeSwing { .. } => Some(Self::Swing(Swing::default())),
            IndicatorKernel::ElderForce { period } => Some(Self::Force(Force::new(period))),
            IndicatorKernel::Macd {
                fast, slow, signal, ..
            } => Some(Self::Macd(Box::new(Macd::new(fast, slow, signal)))),
            IndicatorKernel::Tsi { long, short } => Some(Self::Tsi(Box::new(Tsi::new(long, short)))),
            IndicatorKernel::Trix { period } => Some(Self::Trix(Box::new(Trix::new(period)))),
            IndicatorKernel::Increase { .. } => Some(Self::Increase(Increase::default())),
            IndicatorKernel::AveragePrice
            | IndicatorKernel::MedianPrice
            | IndicatorKernel::TypicalPrice
            | IndicatorKernel::WeightedClosePrice
            | IndicatorKernel::BalanceOfPower => Some(Self::Pointwise),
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
        workspace: &AdmittedWorkspace,
    ) -> Result<(bool, Option<f64>)> {
        if let (Self::Cumulative(state), IndicatorKernel::CumulativeVolume(kind)) = (&mut *self, kernel) {
            return state.advance(*kind, cursor, absolute, input, options, workspace);
        }
        self.advance_stage(kernel, cursor, absolute, input, options)
    }

    pub(super) fn validate_row(
        &mut self,
        kernel: &IndicatorKernel,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<bool> {
        if matches!(self, Self::Cumulative(_)) {
            let slots = kernel.inputs();
            let values = input.joint(slots, options.nan_policy)?;
            return Ok(values[..slots].iter().all(Option::is_some));
        }
        self.advance_stage(kernel, cursor, absolute, input, options)
            .map(|(observed, _)| observed)
    }

    fn advance_stage(
        &mut self,
        kernel: &IndicatorKernel,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        match (self, kernel) {
            (Self::Tsi(state), IndicatorKernel::Tsi { .. }) => {
                let Some([close]) = input.read([0], options.nan_policy)? else {
                    return Ok((false, None));
                };
                Ok((
                    true,
                    state.advance(absolute, close, cursor, options.recursive_clock),
                ))
            }
            (Self::Trix(state), IndicatorKernel::Trix { .. }) => {
                let Some([close]) = input.read([0], options.nan_policy)? else {
                    return Ok((false, None));
                };
                Ok((
                    true,
                    state.advance(absolute, close, options.recursive_clock),
                ))
            }
            (Self::Channel(state), IndicatorKernel::Volatility(codec)) => {
                state.advance(*codec, absolute, input, options)
            }
            (Self::GainLoss(state), IndicatorKernel::GainLoss(codec)) => {
                let Some([value]) = input.read([0], options.nan_policy)? else {
                    return Ok((false, None));
                };
                let elapsed = crate::raw::kernels::clock::elapsed(
                    options.recursive_clock,
                    absolute,
                    cursor.last_observation,
                    1,
                );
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
            (Self::Tillson(stages), IndicatorKernel::Tillson { period, vfactor }) => {
                let Some([value]) = input.read([0], options.nan_policy)? else {
                    return Ok((false, None));
                };
                let mut next = **stages;
                let output = super::borrowed::advance_cascade(
                    &mut next,
                    absolute,
                    volas_numeric::wide::Wide::of(value),
                    options.recursive_clock,
                    options.nan_policy,
                    true,
                )?
                .map(|values| {
                    crate::raw::indicators::t3_projection(*period, *vfactor, &values.rounded)
                });
                **stages = next;
                Ok((true, output))
            }
            (Self::TrueRange(state), IndicatorKernel::TrueRange) => {
                state.advance(cursor, absolute, input, options)
            }
            (Self::Increase(state), IndicatorKernel::Increase { repeat, direction }) => {
                state.advance(*repeat, *direction, cursor, absolute, input, options)
            }
            (Self::Macd(state), IndicatorKernel::Macd { histogram, .. }) => {
                state.advance(*histogram, absolute, input, options)
            }
            (
                Self::Parabolic(state),
                IndicatorKernel::Sar {
                    acceleration,
                    maximum,
                },
            ) => {
                let Some(bar) = input.read([0, 1], options.nan_policy)? else {
                    return Ok((false, None));
                };
                Ok((
                    true,
                    state.advance(
                        ParabolicSpec::Sar {
                            acceleration: *acceleration,
                            maximum: *maximum,
                        },
                        bar,
                    )?,
                ))
            }
            (
                Self::Parabolic(state),
                IndicatorKernel::SarExt {
                    start_value,
                    offset_on_reverse,
                    long,
                    short,
                },
            ) => {
                let Some(bar) = input.read([0, 1], options.nan_policy)? else {
                    return Ok((false, None));
                };
                let spec = ParabolicSpec::SarExt {
                    start_value: *start_value,
                    offset_on_reverse: *offset_on_reverse,
                    long: *long,
                    short: *short,
                };
                Ok((true, state.advance(spec, bar)?))
            }
            (Self::Swing(state), IndicatorKernel::AccumulativeSwing { limit }) => {
                state.advance(*limit, cursor, absolute, input, options)
            }
            (Self::Force(state), IndicatorKernel::ElderForce { .. }) => {
                state.advance(absolute, input, options)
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
            Self::Tsi(state) => state.write(words),
            Self::Trix(state) => state.write(words),
            Self::Increase(state) => state.write(words),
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
                let midline = kernel
                    .activity_smooth_spec(0)?
                    .read_smooth(&words.array::<{ Stage::WORDS }>(0), &cursor.range())?;
                ChannelActivity::read(codec, midline, words, cursor).map(|v| Self::Channel(Box::new(v)))
            }
            IndicatorKernel::GainLoss(codec) => {
                GainLossActivity::read(codec, words, cursor).map(|v| Self::GainLoss(Box::new(v)))
            }
            IndicatorKernel::Tillson { period, .. } => {
                let codec = SmoothingCodec::ema(period);
                let mut stages = [Stage::cascade(codec, true); 6];
                let mut last = cursor.last_observation;
                let spec = kernel.activity_smooth_spec(0)?;
                for (i, stage) in stages.iter_mut().enumerate() {
                    let end = last.map_or(cursor.history_start, |row| row + 1);
                    *stage = spec.read_smooth(
                        &words.array::<{ Stage::WORDS }>(i * Stage::WORDS),
                        &(cursor.history_start..end),
                    )?;
                    if i == 0 && stage.last_observation() != last {
                        return None;
                    }
                    last = stage.last_observation();
                }
                Some(Self::Tillson(Box::new(stages)))
            }
            IndicatorKernel::CumulativeVolume(kind) => {
                CumulativeActivity::read(kind, words, cursor).map(Self::Cumulative)
            }
            IndicatorKernel::Hilbert { line, .. } => {
                let maximum = cursor
                    .last_observation
                    .map_or(0, |row| row - cursor.history_start + 1);
                HilbertActivity::read(line, words, maximum).map(|h| Self::Hilbert(Box::new(h)))
            }
            IndicatorKernel::TrueRange => TrueRange::read(words, cursor).map(Self::TrueRange),
            IndicatorKernel::Increase { .. } => Increase::read(words, cursor).map(Self::Increase),
            IndicatorKernel::Sar {
                acceleration,
                maximum,
            } => Parabolic::read(
                ParabolicSpec::Sar {
                    acceleration,
                    maximum,
                },
                words,
                cursor.last_observation,
                cursor.history_start,
            )
            .map(Self::Parabolic),
            IndicatorKernel::SarExt {
                start_value,
                offset_on_reverse,
                long,
                short,
            } => {
                let spec = ParabolicSpec::SarExt {
                    start_value,
                    offset_on_reverse,
                    long,
                    short,
                };
                Parabolic::read(spec, words, cursor.last_observation, cursor.history_start)
                    .map(Self::Parabolic)
            }
            IndicatorKernel::AccumulativeSwing { .. } => {
                Swing::read(words, cursor).map(Self::Swing)
            }
            IndicatorKernel::ElderForce { .. } => {
                Force::read(kernel.activity_smooth_spec(0)?, words, cursor).map(Self::Force)
            }
            IndicatorKernel::Tsi { .. } => {
                let specs = [kernel.activity_smooth_spec(0)?, kernel.activity_smooth_spec(1)?];
                Tsi::read(specs, words, cursor).map(|v| Self::Tsi(Box::new(v)))
            }
            IndicatorKernel::Trix { .. } => {
                Trix::read(kernel.activity_smooth_spec(0)?, words, cursor).map(|v| Self::Trix(Box::new(v)))
            }
            IndicatorKernel::Macd { .. } => Macd::read(
                kernel.activity_smooth_spec(0)?,
                kernel.activity_smooth_spec(1)?,
                kernel.activity_smooth_spec(2),
                words,
                cursor,
            )
            .map(|v| Self::Macd(Box::new(v))),
            IndicatorKernel::AveragePrice
            | IndicatorKernel::MedianPrice
            | IndicatorKernel::TypicalPrice
            | IndicatorKernel::WeightedClosePrice
            | IndicatorKernel::BalanceOfPower => Some(Self::Pointwise),
            _ => None,
        }
    }
}
