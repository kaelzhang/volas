//! Pipeline stage graphs and their row and checkpoint contracts.

use std::ops::Range;

use super::{LOCAL, MAX_STAGES, PipelineSpec, PipelineStage, Projection, local_cursor};
use crate::missing::{KernelClock, validate_inputs};
use crate::resume::activity::{RowInput, read_deferred};
use crate::resume::ring::{WindowKind, WindowSpec};
use crate::resume::{AdmittedWorkspace, GainLossCodec, HilbertActivity, IndicatorCursor,
    IndicatorKernel, IndicatorOptions, KdjLine, MaStage, Result, StageSpec, Words, capacity_error,
    classify, invalid_state, write_optional_row};
use volas_core::Column;
use volas_numeric::wide::Wide;

impl PipelineSpec {
    pub(in crate::resume) fn of(kernel: &IndicatorKernel) -> Option<Self> {
        match *kernel {
            IndicatorKernel::MovingAverageDifference {
                fast,
                slow,
                signal,
                histogram,
            } => Some(Self::Difference {
                fast,
                slow,
                signal,
                histogram,
            }),
            IndicatorKernel::Stochastic {
                period,
                stages,
                rsi_period,
            } => Some(Self::Stochastic {
                period,
                stages,
                rsi_period,
            }),
            IndicatorKernel::StochasticMomentum {
                period,
                smoothing,
                signal,
            } => Some(Self::StochasticMomentum {
                period,
                smoothing,
                signal,
            }),
            IndicatorKernel::Kdj { period_rsv, period_k, period_d, init, line } => {
                Some(Self::Kdj { period_rsv, period_k, period_d, init, line })
            }
            IndicatorKernel::ConnorsRsi { rsi_len, streak_len, rank_len } => {
                Some(Self::ConnorsRsi { rsi_len, streak_len, rank_len })
            }
            IndicatorKernel::LaggedMomentum { period, metric } => Some(Self::LaggedMomentum { period, metric }),
            IndicatorKernel::WilliamsR { period } => Some(Self::WilliamsR { period }),
            IndicatorKernel::MassIndex { period } => Some(Self::MassIndex { period }),
            IndicatorKernel::HistoricalVolatility { period, annualization } => {
                Some(Self::HistoricalVolatility { period, annualization })
            }
            IndicatorKernel::DetrendedPrice { period } => Some(Self::DetrendedPrice { period }),
            _ => None,
        }
    }

    pub(in crate::resume) fn len(self) -> usize {
        match self {
            Self::HistoricalVolatility { .. } | Self::DetrendedPrice { .. } | Self::MassIndex { .. } => 2,
            Self::LaggedMomentum { .. } | Self::WilliamsR { .. } => 1,
            Self::ConnorsRsi { .. } => 4,
            Self::Kdj { line, .. } => if matches!(line, KdjLine::K) { 2 } else { 3 },
            Self::Difference { signal, .. } => 2 + usize::from(signal.is_some()),
            Self::StochasticMomentum { signal, .. } => 2 + usize::from(signal.is_some()),
            Self::Stochastic {
                stages, rsi_period, ..
            } => {
                1 + usize::from(rsi_period.is_some()) + stages.iter().flatten().count()
            }
        }
    }

    pub(in crate::resume) fn at(self, index: usize) -> StageSpec {
        match self {
            Self::DetrendedPrice { period } => match index {
                0 => StageSpec::Window(WindowSpec::new(period / 2 + 2, 2, WindowKind::LaggedPair)),
                _ => StageSpec::Window(WindowSpec::new(period, 1, WindowKind::Average(crate::raw::indicators::FiniteKind::Sma)).bank_average()),
            },
            Self::HistoricalVolatility { period, annualization } => match index {
                0 => StageSpec::Window(WindowSpec::new(2, 2, WindowKind::LaggedPair)),
                _ => StageSpec::Window(WindowSpec::new(period, 1, WindowKind::StandardDeviation {
                    multiplier: annualization, ddof: 1,
                })),
            },
            Self::MassIndex { period } => match index {
                0 => StageSpec::MassCascade,
                _ => StageSpec::Window(WindowSpec::new(period, 1, WindowKind::Reduction(volas_core::Reduction::Sum))),
            },
            Self::WilliamsR { period } => StageSpec::Window(WindowSpec::new(period, 2, WindowKind::Extrema)),
            Self::LaggedMomentum { period, .. } => {
                StageSpec::Window(WindowSpec::new(period + 1, 2, WindowKind::LaggedPair))
            }
            Self::ConnorsRsi { rsi_len, streak_len, rank_len } => match index {
                0 => StageSpec::Streak,
                1 => StageSpec::GainLoss(GainLossCodec::rsi(streak_len)),
                2 => StageSpec::GainLoss(GainLossCodec::rsi(rsi_len)),
                _ => StageSpec::Window(WindowSpec::new(rank_len + 2, 1, WindowKind::ConnorsRank)),
            },
            Self::Kdj { period_rsv, period_k, period_d, init, .. } => match index {
                0 => StageSpec::Window(WindowSpec::new(period_rsv, 2, WindowKind::PartialExtrema)),
                1 => StageSpec::Initialized { period: period_k, init },
                _ => StageSpec::Initialized { period: period_d, init },
            },
            Self::Difference {
                fast, slow, signal, ..
            } => {
                let stage = match index {
                    0 => fast,
                    1 => slow,
                    _ => signal.expect("configured signal"),
                };
                let (period, _) = stage.parameters();
                if index == 2 {
                    if let Some(finite) = stage.kind().finite().filter(|_| period > 1) {
                        return StageSpec::Window(WindowSpec::new(period, 6, WindowKind::Average(finite)).bank_average());
                    }
                    if stage.kind().is_kama() {
                        return StageSpec::Window(WindowSpec::new(period.saturating_add(1), 6, WindowKind::Kama));
                    }
                }
                StageSpec::ma_with_precision(stage, true).bank()
            }
            Self::StochasticMomentum {
                period,
                smoothing,
                signal,
            } => match index {
                0 => StageSpec::Window(WindowSpec::new(period, 2, WindowKind::Extrema)),
                1 => StageSpec::Momentum(smoothing),
                _ => StageSpec::ma(MaStage::ema(
                    signal.expect("configured stochastic momentum signal"),
                )),
            },
            Self::Stochastic {
                period,
                stages,
                rsi_period,
            } => {
                let first_window = usize::from(rsi_period.is_some());
                if index < first_window {
                    StageSpec::GainLoss(GainLossCodec::rsi(rsi_period.expect("configured RSI")))
                } else if index == first_window {
                    let (slots, kind) = if rsi_period.is_some() { (1, WindowKind::ScalarExtrema) }
                        else { (2, WindowKind::Extrema) };
                    StageSpec::Window(WindowSpec::new(period, slots, kind))
                } else {
                    StageSpec::ma(
                        stages[index - first_window - 1].expect("configured stochastic average"),
                    )
                    .bank()
                }
            }
        }
    }

    pub(in crate::resume) fn supports_recursive_position_clock(self) -> bool {
        match self {
            Self::Stochastic { stages, .. } => stages
                .into_iter()
                .flatten()
                .all(|stage| StageSpec::ma(stage).supports_recursive_position_clock()),
            _ => (0..self.len()).all(|index| self.at(index).supports_recursive_position_clock()),
        }
    }

    pub(in crate::resume) fn has_window(self) -> bool {
        (0..self.len()).any(|index| matches!(self.at(index), StageSpec::Window(_)))
    }

    pub(in crate::resume) fn can_finish_from_scalar_tail(self) -> bool {
        matches!(self, Self::Stochastic { rsi_period: Some(_), stages: [None, None], .. })
    }

    pub(in crate::resume) fn finish_from_scalar_tail(
        self, cursor: IndicatorCursor, absolute: usize, input: RowInput<'_>, options: IndicatorOptions,
        (mut current, mut next): (&[f64], &mut [f64]), workspace: &AdmittedWorkspace,
    ) -> Result<(bool, Option<f64>)> {
        self.advance(input, options, |_, stage, values| {
            let width = LOCAL + stage.for_prefix(cursor.range().len()).word_len()?;
            let next_width = LOCAL + stage.for_prefix(absolute + 1 - cursor.history_start).word_len()?;
            let source;
            (source, current) = current.split_at(width);
            let destination;
            (destination, next) = std::mem::take(&mut next).split_at_mut(next_width);
            let local = local_cursor(cursor, source[..LOCAL].try_into().expect("local cursor width"))
                .expect("owned local cursor");
            let last = if values[0].is_some() { Some(absolute) } else { local.last_observation };
            write_optional_row(last, &mut destination[..LOCAL]);
            if let StageSpec::Window(window) = stage {
                let at = |i| source[LOCAL + i];
                let words = Words { at: &at, start: 0, len: width - LOCAL };
                Ok(window.finish_scalar(
                    local, absolute, values[0], options.window_clock, (words, &mut destination[LOCAL..]), workspace,
                )?)
            } else {
                crate::resume::borrowed::advance_stage(stage, local, absolute, values,
                    options.recursive_clock, options.nan_policy, &source[LOCAL..], &mut destination[LOCAL..])
            }
        })
        .map_err(crate::resume::StepError::into_volas_error)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::resume) fn advance_words(
        self,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
        current: &[f64],
        candidate: &mut [f64],
        workspace: &AdmittedWorkspace,
    ) -> crate::resume::StepResult<(bool, Option<f64>)> {
        const WORDS: usize = MAX_STAGES * (LOCAL + HilbertActivity::MAX_WORDS);
        let mut scratch = [0.0; WORDS];
        let staged = &mut scratch[..current.len()];
        let mut offset = 0;
        let result = self.advance(input, options, |_, spec, values| {
            let width = LOCAL + spec.word_len()?;
            let source = &current[offset..offset + width];
            let destination = &mut staged[offset..offset + width];
            let local = local_cursor(
                cursor,
                source[..LOCAL].try_into().expect("stage cursor width"),
            )
            .ok_or_else(invalid_state)?;
            let last = if values.iter().all(Option::is_some) {
                Some(absolute)
            } else {
                local.last_observation
            };
            write_optional_row(last, &mut destination[..LOCAL]);
            offset += width;
            crate::resume::borrowed::advance_stage(
                spec,
                local,
                absolute,
                values,
                options.recursive_clock,
                options.nan_policy,
                &source[LOCAL..],
                &mut destination[LOCAL..],
            )
        })?;
        workspace.check(1, 0)?;
        candidate.copy_from_slice(staged);
        Ok(result)
    }

    pub(in crate::resume) fn sizes(self, rows: usize) -> Result<(usize, u128)> {
        let mut words = 0usize;
        let mut live = self.len() as u128 * size_of::<PipelineStage>() as u128;
        for i in 0..self.len() {
            let spec = self.at(i).for_prefix(rows);
            let width = spec.word_len()?;
            words = words
                .checked_add(LOCAL)
                .and_then(|words| words.checked_add(width))
                .ok_or_else(capacity_error)?;
            live += spec.live_bytes();
        }
        Ok((words, live))
    }

    pub(in crate::resume) fn advance(
        self,
        input: RowInput<'_>,
        options: IndicatorOptions,
        mut step: impl FnMut(usize, StageSpec, &[Option<f64>]) -> crate::resume::StepResult<Option<Projection>>,
    ) -> crate::resume::StepResult<(bool, Option<f64>)> {
        let scalar = |value: Option<Projection>| {
            let value = value.map(|output| output.value);
            Ok::<_, volas_core::VolasError>(if classify(&[value], options.nan_policy)? {
                value
            } else {
                None
            })
        };
        match self {
            Self::MassIndex { .. } => {
                let prices = input.read([0, 1], options.nan_policy)?;
                let range = prices.map_or([None; 3], |[high, low]| {
                    Wide::difference(high, low).state_words().map(Some)
                });
                let ratio = step(0, self.at(0), &range)?;
                let value = step(1, self.at(1), &[scalar(ratio)?])?;
                Ok((prices.is_some(), value.map(|output| output.value)))
            }
            Self::WilliamsR { .. } => {
                let bar = input.read([0, 1, 2], options.nan_policy)?;
                let range = step(0, self.at(0), &bar.map_or([None; 2], |[high, low, _]| [Some(high), Some(low)]))?;
                let value = range.zip(bar).map(|(range, [_, _, close])| {
                        if close.is_nan() || range.value.is_nan() || range.low.is_nan() {
                            f64::NAN
                        } else {
                            crate::raw::indicators::willr_value::<false>(range.value, range.low, close)
                        }
                });
                Ok((bar.is_some(), value))
            }
            Self::LaggedMomentum { .. } | Self::HistoricalVolatility { .. } | Self::DetrendedPrice { .. } => {
                let price = if matches!(self, Self::DetrendedPrice { .. }) {
                    input.read([0], options.nan_policy)?.map(|[price]| price)
                } else {
                    None
                };
                let value = input.deferred(0, options.nan_policy);
                let operands = value.map_or([None; 2], |value| {
                    let mut words = [0.0; 2];
                    value.write(&mut words);
                    words.map(Some)
                });
                let pair = step(0, self.at(0), &operands)?;
                let reads = if let Some(pair) = pair {
                    let operands = pair.deferred.expect("lagged endpoint pair");
                    read_deferred(operands.map(Some), options.nan_policy)?
                } else {
                    None
                };
                let result = if let Self::LaggedMomentum { metric, .. } = self {
                    reads.map(|[current, prior]| metric.value(current, prior))
                } else if matches!(self, Self::DetrendedPrice { .. }) {
                    let mean = step(1, self.at(1), &[price])?;
                    reads.zip(mean).map(|([_, previous], mean)| Projection::value(previous).difference(mean).value)
                } else {
                    let change = reads.map(|[current, prior]| {
                        Projection::value(crate::raw::indicators::log_return_value(current, prior))
                    });
                    step(1, self.at(1), &[scalar(change)?])?.map(|std| std.value)
                };
                Ok((value.is_some(), result))
            }
            Self::ConnorsRsi { .. } => {
                let close = input.read([0], options.nan_policy)?.map(|[close]| close);
                let streak = step(0, self.at(0), &[close])?.map(|line| line.value);
                let streak_rsi = step(1, self.at(1), &[streak])?;
                let close_rsi = step(2, self.at(2), &[close])?;
                let rank = step(3, self.at(3), &[close])?;
                let result = close_rsi.zip(streak_rsi).zip(rank)
                    .map(|((close, streak), rank)| (close.value + streak.value + rank.value) / 3.0);
                Ok((close.is_some(), result))
            }
            Self::Kdj { line, .. } => {
                let bar = input.read([0, 1, 2], options.nan_policy)?;
                let range = step(0, self.at(0), &bar.map_or([None; 2], |[high, low, _]| [Some(high), Some(low)]))?;
                let rsv = range.zip(bar).map(|(range, [_, _, close])| {
                    Projection::value(crate::raw::indicators::rsv_value(close, range.value, range.low))
                });
                let k = step(1, self.at(1), &[scalar(rsv)?])?;
                let output = match line {
                    KdjLine::K => k,
                    KdjLine::D | KdjLine::J => {
                        let d = step(2, self.at(2), &[scalar(k)?])?;
                        if matches!(line, KdjLine::D) { d } else {
                            k.zip(d).map(|(k, d)| Projection::value(crate::raw::indicators::kdj_j_value(k.value, d.value)))
                        }
                    }
                };
                Ok((bar.is_some(), output.map(|output| output.value)))
            }
            Self::Difference {
                signal, histogram, ..
            } => {
                let source = input.read([0], options.nan_policy)?.map(|[value]| value);
                let fast = step(0, self.at(0), &[source])?;
                let slow = step(1, self.at(1), &[source])?;
                let kama_signal = signal.is_some_and(|stage| stage.kind().is_kama());
                let difference = |left: Projection, right: Projection| {
                    if kama_signal { left.rounded_difference(right) } else { left.difference(right) }
                };
                let line = fast.zip(slow).map(|(fast, slow)| difference(fast, slow));
                let result = if let Some(signal_spec) = signal {
                    let input = scalar(line)?;
                    let (period, _) = signal_spec.parameters();
                    let spec = self.at(2);
                    let signal = if signal_spec.kind().is_windowed() && period > 1 {
                        let terms = input.and(line).map_or([None; 6], |line| line.signal_terms().map(Some));
                        step(2, spec, &terms)?
                    } else if matches!(spec, StageSpec::Smooth { .. } | StageSpec::Mama) {
                        let terms = input.and(line).map_or([None; 3], |line| line.signal_value().state_words().map(Some));
                        step(2, spec, &terms)?
                    } else {
                        step(2, spec, &[input])?
                    };
                    let signal = if signal_spec.parameters().0 == 1 && signal.is_some() {
                        line
                    } else {
                        signal
                    };
                    if histogram {
                        line.zip(signal)
                            .map(|(line, signal)| difference(line, signal))
                    } else {
                        signal
                    }
                } else {
                    line
                };
                Ok((source.is_some(), result.map(|output| output.value)))
            }
            Self::StochasticMomentum { signal, .. } => {
                let prices = input.read([0, 1, 2], options.nan_policy)?;
                let operands = prices.map_or([None; 2], |[high, low, _]| [Some(high), Some(low)]);
                let window = step(0, self.at(0), &operands)?;
                let reads = window.zip(prices).map_or([None; 3], |(window, [_, _, close])| {
                    [Some(window.value), Some(window.low), Some(close)]
                });
                let line = step(1, self.at(1), &reads)?;
                let result = if signal.is_some() {
                    step(2, self.at(2), &[scalar(line)?])?
                } else {
                    line
                };
                Ok((prices.is_some(), result.map(|result| result.value)))
            }
            Self::Stochastic { rsi_period, .. } => {
                let mut window = 0;
                let (high, low, price, observed) = if rsi_period.is_some() {
                    let price = input.read([0], options.nan_policy)?.map(|[price]| price);
                    let observed = price.is_some();
                    window = 1;
                    let price = scalar(step(0, self.at(0), &[price])?)?;
                    (price, price, price, observed)
                } else {
                    let bar = input.read([0, 1, 2], options.nan_policy)?;
                    (
                        bar.map(|[high, _, _]| high),
                        bar.map(|[_, low, _]| low),
                        bar.map(|[_, _, close]| close),
                        bar.is_some(),
                    )
                };
                let operands = [high, low];
                let slots = if rsi_period.is_some() { 1 } else { 2 };
                let extremes = step(window, self.at(window), &operands[..slots])?;
                let mut output = if let Some(extremes) = extremes {
                    price.map(|price| {
                        Projection::value(crate::raw::indicators::stochastic_value(
                            price,
                            extremes.value,
                            extremes.low,
                        ))
                    })
                } else {
                    None
                };
                for i in window + 1..self.len() {
                    output = step(i, self.at(i), &[scalar(output)?])?;
                }
                Ok((observed, output.map(|output| output.value)))
            }
        }
    }

    pub(in crate::resume) fn validate_inputs(
        self,
        inputs: &[&Column],
        origin: usize,
        rows: &Range<usize>,
        options: IndicatorOptions,
    ) -> Result<()> {
        match self {
            Self::Stochastic {
                period,
                rsi_period: None,
                ..
            }
            | Self::StochasticMomentum { period, .. }
            | Self::Kdj { period_rsv: period, .. }
            | Self::WilliamsR { period } => {
                crate::missing::validate_inputs_at(inputs, rows, origin, KernelClock::Window { span: period }, options.nan_policy)
            }
            Self::LaggedMomentum { .. } | Self::HistoricalVolatility { .. } => {
                let period = if let Self::LaggedMomentum { period, .. } = self { period } else { 1 };
                let source = inputs[0];
                validate_inputs(inputs, &(0..0), KernelClock::Pointwise, options.nan_policy)?;
                if rows.start > rows.end || rows.end > source.len() {
                    return Err(volas_core::VolasError::Shape("invalid lagged observation range".into()));
                }
                if options.nan_policy == volas_core::NanPolicy::Raise || source.as_i64().is_some() {
                    let value = |row| RowInput::Columns { inputs, row }.deferred(0, options.nan_policy);
                    let check = |(prior, current)| {
                        read_deferred([value(current), value(prior)], options.nan_policy)
                            .map_err(|error| crate::missing::input_error_at_row(error, origin + current))
                            .map(|_| ())
                    };
                    if options.window_clock == crate::Clock::Positions {
                        rows.clone().skip(period).map(|row| (row - period, row)).try_for_each(check)?;
                    } else {
                        let observed = rows.clone().filter(|&row| value(row).is_some());
                        observed.clone().zip(observed.skip(period)).try_for_each(check)?;
                    }
                }
                Ok(())
            }
            _ => crate::missing::validate_inputs_at(inputs, rows, origin, KernelClock::Pointwise, options.nan_policy),
        }
    }

    pub(in crate::resume) fn walk(
        self,
        words: Words<'_>,
        cursor: IndicatorCursor,
        mut on_stage: impl FnMut(StageSpec, Words<'_>, IndicatorCursor) -> Result<()>,
    ) -> Result<()> {
        let mut offset = 0usize;
        let mut preceding = cursor.last_observation;
        let rows = cursor.range().len();
        for i in 0..self.len() {
            let spec = self.at(i).for_prefix(rows);
            let width = spec.word_len()?;
            if offset + LOCAL + width > words.len {
                return Err(invalid_state());
            }
            let local =
                local_cursor(cursor, &words.array::<LOCAL>(offset)).ok_or_else(invalid_state)?;
            let source = i == 0 || matches!(self, Self::Difference { .. }) && i == 1;
            if (source && local.last_observation != cursor.last_observation)
                || local.last_observation > preceding
            {
                return Err(invalid_state());
            }
            on_stage(spec, words.sub(offset + LOCAL, width), local)?;
            preceding = local.last_observation;
            offset += LOCAL + width;
        }
        if offset != words.len {
            return Err(invalid_state());
        }
        Ok(())
    }

    pub(in crate::resume) fn inspect(self, words: Words<'_>, cursor: IndicatorCursor) -> Result<()> {
        self.walk(words, cursor, |spec, stage_words, local| {
            spec.inspect(stage_words, local)
                .then_some(())
                .ok_or_else(invalid_state)
        })
    }
}
