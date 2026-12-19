//! Operand reads and fixed mathematical checkpoint bodies.

use super::classic::{pointwise, Force, Increase, Macd, Swing, TrueRange};
use super::ema_oscillator::{Trix, Tsi};
use super::gain_loss::GainLossActivity;
pub(crate) use super::row_input::{read_deferred, Deferred, RowInput};
use super::{
    hilbert::HilbertActivity, volatility_channel::ChannelActivity, volume::CumulativeActivity,
    AllocSink, IndicatorCursor, IndicatorKernel, IndicatorOptions, Result, SmoothingCodec,
    Stage, Words,
};
use crate::raw::indicators::{Parabolic, ParabolicSpec};

trait ActivityState: Sized {
    fn width(kernel: &IndicatorKernel) -> Option<usize>;
    fn try_new(kernel: &IndicatorKernel) -> Option<Self>;
    fn copy_from_state(&mut self, _src: &Self) -> bool {
        false
    }
    fn advance_stage(
        &mut self,
        kernel: &IndicatorKernel,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)>;
    fn advance(
        &mut self,
        kernel: &IndicatorKernel,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
        _workspace: &mut AllocSink<'_, '_>,
    ) -> Result<(bool, Option<f64>)> {
        self.advance_stage(kernel, cursor, absolute, input, options)
    }
    fn validate_row(
        &mut self,
        kernel: &IndicatorKernel,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<bool> {
        self.advance_stage(kernel, cursor, absolute, input, options)
            .map(|(observed, _)| observed)
    }
    fn encode(&self, words: &mut [f64], cursor: IndicatorCursor);
    fn decode(kernel: &IndicatorKernel, words: Words<'_>, cursor: IndicatorCursor) -> Option<Self>;
}

impl<T: ActivityState> ActivityState for Box<T> {
    fn width(kernel: &IndicatorKernel) -> Option<usize> {
        T::width(kernel)
    }
    fn try_new(kernel: &IndicatorKernel) -> Option<Self> {
        T::try_new(kernel).map(Box::new)
    }
    fn copy_from_state(&mut self, src: &Self) -> bool {
        (**self).copy_from_state(src)
    }
    fn advance_stage(
        &mut self,
        kernel: &IndicatorKernel,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        (**self).advance_stage(kernel, cursor, absolute, input, options)
    }
    fn advance(
        &mut self,
        kernel: &IndicatorKernel,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
        workspace: &mut AllocSink<'_, '_>,
    ) -> Result<(bool, Option<f64>)> {
        (**self).advance(kernel, cursor, absolute, input, options, workspace)
    }
    fn validate_row(
        &mut self,
        kernel: &IndicatorKernel,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<bool> {
        (**self).validate_row(kernel, cursor, absolute, input, options)
    }
    fn encode(&self, words: &mut [f64], cursor: IndicatorCursor) {
        (**self).encode(words, cursor)
    }
    fn decode(kernel: &IndicatorKernel, words: Words<'_>, cursor: IndicatorCursor) -> Option<Self> {
        T::decode(kernel, words, cursor).map(Box::new)
    }
}

pub(super) struct TillsonStages([Stage; 6]);
pub(super) struct PointwiseActivity;

impl ActivityState for ChannelActivity {
    fn width(kernel: &IndicatorKernel) -> Option<usize> {
        matches!(*kernel, IndicatorKernel::Volatility(codec) if codec.channel())
            .then_some(Self::WORDS)
    }
    fn try_new(kernel: &IndicatorKernel) -> Option<Self> {
        match *kernel {
            IndicatorKernel::Volatility(codec) if codec.channel() => Some(Self::new(codec)),
            _ => None,
        }
    }
    fn advance_stage(
        &mut self,
        kernel: &IndicatorKernel,
        _cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        let IndicatorKernel::Volatility(codec) = *kernel else {
            unreachable!("activity matches its kernel");
        };
        self.advance(codec, absolute, input, options)
    }
    fn encode(&self, words: &mut [f64], _cursor: IndicatorCursor) {
        self.write(words);
    }
    fn decode(kernel: &IndicatorKernel, words: Words<'_>, cursor: IndicatorCursor) -> Option<Self> {
        let IndicatorKernel::Volatility(codec) = *kernel else {
            return None;
        };
        if !codec.channel() {
            return None;
        }
        let midline = kernel
            .activity_smooth_spec(0)?
            .read_smooth(&words.array::<{ Stage::WORDS }>(0), &cursor.range())?;
        Self::read(codec, midline, words, cursor)
    }
}

impl ActivityState for GainLossActivity {
    fn width(kernel: &IndicatorKernel) -> Option<usize> {
        matches!(*kernel, IndicatorKernel::GainLoss(_)).then_some(Self::WORDS)
    }
    fn try_new(kernel: &IndicatorKernel) -> Option<Self> {
        matches!(*kernel, IndicatorKernel::GainLoss(_)).then(Self::new)
    }
    fn copy_from_state(&mut self, src: &Self) -> bool {
        self.clone_from(src);
        true
    }
    fn advance_stage(
        &mut self,
        kernel: &IndicatorKernel,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        let IndicatorKernel::GainLoss(codec) = *kernel else {
            unreachable!("activity matches its kernel");
        };
        let Some([value]) = input.read([0], options.nan_policy)? else {
            return Ok((false, None));
        };
        let elapsed = crate::raw::kernels::clock::elapsed(
            options.recursive_clock,
            absolute,
            cursor.last_observation,
            1,
        );
        Ok((true, self.advance(codec, value, elapsed)))
    }
    fn encode(&self, words: &mut [f64], _cursor: IndicatorCursor) {
        self.write(words);
    }
    fn decode(kernel: &IndicatorKernel, words: Words<'_>, cursor: IndicatorCursor) -> Option<Self> {
        let IndicatorKernel::GainLoss(codec) = *kernel else {
            return None;
        };
        Self::read(codec, words, cursor)
    }
}

impl ActivityState for HilbertActivity {
    fn width(kernel: &IndicatorKernel) -> Option<usize> {
        match *kernel {
            IndicatorKernel::Hilbert { line, .. } => Some(Self::word_len(line)),
            _ => None,
        }
    }
    fn try_new(kernel: &IndicatorKernel) -> Option<Self> {
        match *kernel {
            IndicatorKernel::Hilbert { line, .. } => Some(Self::new(line)),
            _ => None,
        }
    }
    fn copy_from_state(&mut self, src: &Self) -> bool {
        self.clone_from(src);
        true
    }
    fn advance_stage(
        &mut self,
        kernel: &IndicatorKernel,
        _cursor: IndicatorCursor,
        _absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        let IndicatorKernel::Hilbert { second, .. } = *kernel else {
            unreachable!("activity matches its kernel");
        };
        let Some([value]) = input.read([0], options.nan_policy)? else {
            return Ok((false, None));
        };
        Ok((true, self.advance(value).map(|pair| pair[usize::from(second)])))
    }
    fn encode(&self, words: &mut [f64], _cursor: IndicatorCursor) {
        self.write(words);
    }
    fn decode(kernel: &IndicatorKernel, words: Words<'_>, cursor: IndicatorCursor) -> Option<Self> {
        let IndicatorKernel::Hilbert { line, .. } = *kernel else {
            return None;
        };
        let maximum = cursor
            .last_observation
            .map_or(0, |row| row - cursor.history_start + 1);
        Self::read(line, words, maximum)
    }
}

impl ActivityState for CumulativeActivity {
    fn width(kernel: &IndicatorKernel) -> Option<usize> {
        matches!(*kernel, IndicatorKernel::CumulativeVolume(_)).then_some(Self::WORDS)
    }
    fn try_new(kernel: &IndicatorKernel) -> Option<Self> {
        match *kernel {
            IndicatorKernel::CumulativeVolume(kind) => Some(Self::new(kind)),
            _ => None,
        }
    }
    fn copy_from_state(&mut self, src: &Self) -> bool {
        self.clone_from(src);
        true
    }
    fn advance_stage(
        &mut self,
        _kernel: &IndicatorKernel,
        _cursor: IndicatorCursor,
        _absolute: usize,
        _input: RowInput<'_>,
        _options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        unreachable!("cumulative activity advances with workspace")
    }
    fn advance(
        &mut self,
        kernel: &IndicatorKernel,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
        workspace: &mut AllocSink<'_, '_>,
    ) -> Result<(bool, Option<f64>)> {
        let IndicatorKernel::CumulativeVolume(kind) = *kernel else {
            unreachable!("activity matches its kernel");
        };
        Self::advance(self, kind, cursor, absolute, input, options, workspace)
    }
    fn validate_row(
        &mut self,
        kernel: &IndicatorKernel,
        _cursor: IndicatorCursor,
        _absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<bool> {
        let slots = kernel.inputs();
        let values = input.joint(slots, options.nan_policy)?;
        Ok(values[..slots].iter().all(Option::is_some))
    }
    fn encode(&self, words: &mut [f64], cursor: IndicatorCursor) {
        self.write(words, cursor);
    }
    fn decode(kernel: &IndicatorKernel, words: Words<'_>, cursor: IndicatorCursor) -> Option<Self> {
        let IndicatorKernel::CumulativeVolume(kind) = *kernel else {
            return None;
        };
        Self::read(kind, words, cursor)
    }
}

impl ActivityState for TillsonStages {
    fn width(kernel: &IndicatorKernel) -> Option<usize> {
        matches!(*kernel, IndicatorKernel::Tillson { .. }).then_some(6 * Stage::WORDS)
    }
    fn try_new(kernel: &IndicatorKernel) -> Option<Self> {
        match *kernel {
            IndicatorKernel::Tillson { period, .. } => {
                Some(Self([Stage::cascade(SmoothingCodec::ema(period), true); 6]))
            }
            _ => None,
        }
    }
    fn copy_from_state(&mut self, src: &Self) -> bool {
        self.0 = src.0;
        true
    }
    fn advance_stage(
        &mut self,
        kernel: &IndicatorKernel,
        _cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        let IndicatorKernel::Tillson { period, vfactor } = *kernel else {
            unreachable!("activity matches its kernel");
        };
        let Some([value]) = input.read([0], options.nan_policy)? else {
            return Ok((false, None));
        };
        let mut next = self.0;
        let output = super::pipeline::advance_cascade(
            &mut next,
            absolute,
            volas_numeric::wide::Wide::of(value),
            options.recursive_clock,
            options.nan_policy,
            true,
        )?
        .map(|values| crate::raw::indicators::t3_projection(period, vfactor, &values.rounded));
        self.0 = next;
        Ok((true, output))
    }
    fn encode(&self, words: &mut [f64], _cursor: IndicatorCursor) {
        for (stage, words) in self.0.iter().zip(words.chunks_exact_mut(Stage::WORDS)) {
            stage.write(words);
        }
    }
    fn decode(kernel: &IndicatorKernel, words: Words<'_>, cursor: IndicatorCursor) -> Option<Self> {
        let IndicatorKernel::Tillson { period, .. } = *kernel else {
            return None;
        };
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
        Some(Self(stages))
    }
}

impl ActivityState for TrueRange {
    fn width(kernel: &IndicatorKernel) -> Option<usize> {
        matches!(*kernel, IndicatorKernel::TrueRange).then_some(Self::WORDS)
    }
    fn try_new(kernel: &IndicatorKernel) -> Option<Self> {
        matches!(*kernel, IndicatorKernel::TrueRange).then(Self::default)
    }
    fn advance_stage(
        &mut self,
        _kernel: &IndicatorKernel,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        self.advance(cursor, absolute, input, options)
    }
    fn encode(&self, words: &mut [f64], _cursor: IndicatorCursor) {
        self.write(words);
    }
    fn decode(_kernel: &IndicatorKernel, words: Words<'_>, cursor: IndicatorCursor) -> Option<Self> {
        Self::read(words, cursor)
    }
}

impl ActivityState for Macd {
    fn width(kernel: &IndicatorKernel) -> Option<usize> {
        matches!(*kernel, IndicatorKernel::Macd { .. }).then_some(Self::WORDS)
    }
    fn try_new(kernel: &IndicatorKernel) -> Option<Self> {
        match *kernel {
            IndicatorKernel::Macd { fast, slow, signal, .. } => Some(Self::new(fast, slow, signal)),
            _ => None,
        }
    }
    fn copy_from_state(&mut self, src: &Self) -> bool {
        *self = *src;
        true
    }
    fn advance_stage(
        &mut self,
        kernel: &IndicatorKernel,
        _cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        let IndicatorKernel::Macd { histogram, .. } = *kernel else {
            unreachable!("activity matches its kernel");
        };
        self.advance(histogram, absolute, input, options)
    }
    fn encode(&self, words: &mut [f64], _cursor: IndicatorCursor) {
        self.write(words);
    }
    fn decode(kernel: &IndicatorKernel, words: Words<'_>, cursor: IndicatorCursor) -> Option<Self> {
        Self::read(
            kernel.activity_smooth_spec(0)?,
            kernel.activity_smooth_spec(1)?,
            kernel.activity_smooth_spec(2),
            words,
            cursor,
        )
    }
}

impl ActivityState for PointwiseActivity {
    fn width(kernel: &IndicatorKernel) -> Option<usize> {
        matches!(
            *kernel,
            IndicatorKernel::AveragePrice
                | IndicatorKernel::MedianPrice
                | IndicatorKernel::TypicalPrice
                | IndicatorKernel::WeightedClosePrice
                | IndicatorKernel::BalanceOfPower
        )
        .then_some(0)
    }
    fn try_new(kernel: &IndicatorKernel) -> Option<Self> {
        Self::width(kernel).map(|_| Self)
    }
    fn copy_from_state(&mut self, _src: &Self) -> bool {
        true
    }
    fn advance_stage(
        &mut self,
        kernel: &IndicatorKernel,
        _cursor: IndicatorCursor,
        _absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        let result = pointwise(kernel, input, options.nan_policy)?;
        Ok((result.is_some(), result))
    }
    fn encode(&self, _words: &mut [f64], _cursor: IndicatorCursor) {}
    fn decode(kernel: &IndicatorKernel, _words: Words<'_>, _cursor: IndicatorCursor) -> Option<Self> {
        Self::try_new(kernel)
    }
}

impl ActivityState for Parabolic {
    fn width(kernel: &IndicatorKernel) -> Option<usize> {
        matches!(*kernel, IndicatorKernel::Sar { .. } | IndicatorKernel::SarExt { .. })
            .then_some(Self::WORDS)
    }
    fn try_new(kernel: &IndicatorKernel) -> Option<Self> {
        matches!(*kernel, IndicatorKernel::Sar { .. } | IndicatorKernel::SarExt { .. })
            .then(Self::default)
    }
    fn copy_from_state(&mut self, src: &Self) -> bool {
        *self = *src;
        true
    }
    fn advance_stage(
        &mut self,
        kernel: &IndicatorKernel,
        _cursor: IndicatorCursor,
        _absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        let spec = match *kernel {
            IndicatorKernel::Sar { acceleration, maximum } => {
                ParabolicSpec::Sar { acceleration, maximum }
            }
            IndicatorKernel::SarExt { start_value, offset_on_reverse, long, short } => {
                ParabolicSpec::SarExt { start_value, offset_on_reverse, long, short }
            }
            _ => unreachable!("activity matches its kernel"),
        };
        let Some(bar) = input.read([0, 1], options.nan_policy)? else {
            return Ok((false, None));
        };
        Ok((true, self.advance(spec, bar)?))
    }
    fn encode(&self, words: &mut [f64], _cursor: IndicatorCursor) {
        self.write(words);
    }
    fn decode(kernel: &IndicatorKernel, words: Words<'_>, cursor: IndicatorCursor) -> Option<Self> {
        let spec = match *kernel {
            IndicatorKernel::Sar { acceleration, maximum } => {
                ParabolicSpec::Sar { acceleration, maximum }
            }
            IndicatorKernel::SarExt { start_value, offset_on_reverse, long, short } => {
                ParabolicSpec::SarExt { start_value, offset_on_reverse, long, short }
            }
            _ => return None,
        };
        Self::read(spec, words, cursor.last_observation, cursor.history_start)
    }
}

impl ActivityState for Swing {
    fn width(kernel: &IndicatorKernel) -> Option<usize> {
        matches!(*kernel, IndicatorKernel::AccumulativeSwing { .. }).then_some(Self::WORDS)
    }
    fn try_new(kernel: &IndicatorKernel) -> Option<Self> {
        matches!(*kernel, IndicatorKernel::AccumulativeSwing { .. }).then(Self::default)
    }
    fn advance_stage(
        &mut self,
        kernel: &IndicatorKernel,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        let IndicatorKernel::AccumulativeSwing { limit } = *kernel else {
            unreachable!("activity matches its kernel");
        };
        self.advance(limit, cursor, absolute, input, options)
    }
    fn encode(&self, words: &mut [f64], _cursor: IndicatorCursor) {
        self.write(words);
    }
    fn decode(_kernel: &IndicatorKernel, words: Words<'_>, cursor: IndicatorCursor) -> Option<Self> {
        Self::read(words, cursor)
    }
}

impl ActivityState for Force {
    fn width(kernel: &IndicatorKernel) -> Option<usize> {
        matches!(*kernel, IndicatorKernel::ElderForce { .. }).then_some(Self::WORDS)
    }
    fn try_new(kernel: &IndicatorKernel) -> Option<Self> {
        match *kernel {
            IndicatorKernel::ElderForce { period } => Some(Self::new(period)),
            _ => None,
        }
    }
    fn advance_stage(
        &mut self,
        _kernel: &IndicatorKernel,
        _cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        self.advance(absolute, input, options)
    }
    fn encode(&self, words: &mut [f64], _cursor: IndicatorCursor) {
        self.write(words);
    }
    fn decode(kernel: &IndicatorKernel, words: Words<'_>, cursor: IndicatorCursor) -> Option<Self> {
        Self::read(kernel.activity_smooth_spec(0)?, words, cursor)
    }
}

impl ActivityState for Tsi {
    fn width(kernel: &IndicatorKernel) -> Option<usize> {
        matches!(*kernel, IndicatorKernel::Tsi { .. }).then_some(Self::WORDS)
    }
    fn try_new(kernel: &IndicatorKernel) -> Option<Self> {
        match *kernel {
            IndicatorKernel::Tsi { long, short } => Some(Self::new(long, short)),
            _ => None,
        }
    }
    fn copy_from_state(&mut self, src: &Self) -> bool {
        *self = *src;
        true
    }
    fn advance_stage(
        &mut self,
        _kernel: &IndicatorKernel,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        let Some([close]) = input.read([0], options.nan_policy)? else {
            return Ok((false, None));
        };
        Ok((true, self.advance(absolute, close, cursor, options.recursive_clock)))
    }
    fn encode(&self, words: &mut [f64], _cursor: IndicatorCursor) {
        self.write(words);
    }
    fn decode(kernel: &IndicatorKernel, words: Words<'_>, cursor: IndicatorCursor) -> Option<Self> {
        let specs = [kernel.activity_smooth_spec(0)?, kernel.activity_smooth_spec(1)?];
        Self::read(specs, words, cursor)
    }
}

impl ActivityState for Trix {
    fn width(kernel: &IndicatorKernel) -> Option<usize> {
        matches!(*kernel, IndicatorKernel::Trix { .. }).then_some(Self::WORDS)
    }
    fn try_new(kernel: &IndicatorKernel) -> Option<Self> {
        match *kernel {
            IndicatorKernel::Trix { period } => Some(Self::new(period)),
            _ => None,
        }
    }
    fn copy_from_state(&mut self, src: &Self) -> bool {
        *self = *src;
        true
    }
    fn advance_stage(
        &mut self,
        _kernel: &IndicatorKernel,
        _cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        let Some([close]) = input.read([0], options.nan_policy)? else {
            return Ok((false, None));
        };
        Ok((true, self.advance(absolute, close, options.recursive_clock)))
    }
    fn encode(&self, words: &mut [f64], _cursor: IndicatorCursor) {
        self.write(words);
    }
    fn decode(kernel: &IndicatorKernel, words: Words<'_>, cursor: IndicatorCursor) -> Option<Self> {
        Self::read(kernel.activity_smooth_spec(0)?, words, cursor)
    }
}

impl ActivityState for Increase {
    fn width(kernel: &IndicatorKernel) -> Option<usize> {
        matches!(*kernel, IndicatorKernel::Increase { .. }).then_some(Self::WORDS)
    }
    fn try_new(kernel: &IndicatorKernel) -> Option<Self> {
        matches!(*kernel, IndicatorKernel::Increase { .. }).then(Self::default)
    }
    fn copy_from_state(&mut self, src: &Self) -> bool {
        *self = *src;
        true
    }
    fn advance_stage(
        &mut self,
        kernel: &IndicatorKernel,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        let IndicatorKernel::Increase { repeat, direction } = *kernel else {
            unreachable!("activity matches its kernel");
        };
        self.advance(repeat, direction, cursor, absolute, input, options)
    }
    fn encode(&self, words: &mut [f64], _cursor: IndicatorCursor) {
        self.write(words);
    }
    fn decode(_kernel: &IndicatorKernel, words: Words<'_>, cursor: IndicatorCursor) -> Option<Self> {
        Self::read(words, cursor)
    }
}

macro_rules! dispatch_activity {
    ($( $variant:ident($storage:ty) ),+ $(,)?) => {
        #[allow(
            clippy::large_enum_variant,
            reason = "retain inline storage without an additional heap allocation"
        )]
        pub(super) enum Activity {
            $( $variant($storage), )+
        }

        impl Activity {
            pub(super) fn copy_from(&mut self, src: &Self) -> bool {
                match (self, src) {
                    $( (Self::$variant(d), Self::$variant(s)) => ActivityState::copy_from_state(d, s), )+
                    _ => false,
                }
            }

            pub(super) fn width(kernel: &IndicatorKernel) -> Option<usize> {
                $( if let Some(w) = <$storage as ActivityState>::width(kernel) { return Some(w); } )+
                None
            }

            pub(super) fn new(kernel: &IndicatorKernel) -> Option<Self> {
                $( if let Some(s) = <$storage as ActivityState>::try_new(kernel) { return Some(Self::$variant(s)); } )+
                None
            }

            pub(super) fn advance(
                &mut self,
                kernel: &IndicatorKernel,
                cursor: IndicatorCursor,
                absolute: usize,
                input: RowInput<'_>,
                options: IndicatorOptions,
                workspace: &mut AllocSink<'_, '_>,
            ) -> Result<(bool, Option<f64>)> {
                match self {
                    $( Self::$variant(s) => ActivityState::advance(s, kernel, cursor, absolute, input, options, workspace), )+
                }
            }

            pub(super) fn validate_row(
                &mut self,
                kernel: &IndicatorKernel,
                cursor: IndicatorCursor,
                absolute: usize,
                input: RowInput<'_>,
                options: IndicatorOptions,
            ) -> Result<bool> {
                match self {
                    $( Self::$variant(s) => ActivityState::validate_row(s, kernel, cursor, absolute, input, options), )+
                }
            }

            pub(super) fn write(&self, words: &mut [f64], cursor: IndicatorCursor) {
                match self {
                    $( Self::$variant(s) => ActivityState::encode(s, words, cursor), )+
                }
            }

            pub(super) fn read(
                kernel: &IndicatorKernel,
                words: Words<'_>,
                cursor: IndicatorCursor,
            ) -> Option<Self> {
                $(
                    if <$storage as ActivityState>::width(kernel).is_some() {
                        return <$storage as ActivityState>::decode(kernel, words, cursor).map(Self::$variant);
                    }
                )+
                None
            }
        }
    };
}

dispatch_activity! {
    Channel(Box<ChannelActivity>),
    GainLoss(Box<GainLossActivity>),
    Hilbert(Box<HilbertActivity>),
    Cumulative(CumulativeActivity),
    Tillson(Box<TillsonStages>),
    TrueRange(TrueRange),
    Macd(Box<Macd>),
    Pointwise(PointwiseActivity),
    Parabolic(Parabolic),
    Swing(Swing),
    Force(Force),
    Tsi(Box<Tsi>),
    Trix(Box<Trix>),
    Increase(Increase),
}
