//! Typed stage graphs and transactional owned advancement.

use super::activity::{Deferred, RowInput, read_deferred};
use crate::raw::indicators::Momentum as Rate;
use super::exact_average::Numerator;
use super::ring::{WindowKind, WindowSpec, WindowUpdate};
use super::{
    AdmittedWorkspace, GainLossActivity, GainLossCodec, HilbertActivity, IndicatorCursor,
    IndicatorKernel, IndicatorOptions, KdjLine, MaStage, Momentum, Result,
    Stage, StageSpec, StageState, Streak, Words, capacity_error, classify, invalid_state,
    read_optional_row, write_optional_row,
};
use crate::missing::{KernelClock, KernelRow, classify_row, validate_inputs};
use std::ops::Range;
use volas_core::{Clock, Column};
use volas_numeric::wide::{Wide, WideSum};

pub(super) const LOCAL: usize = 3;
const MAX_STAGES: usize = 4;

#[derive(Clone, Copy)]
pub(super) struct Projection {
    pub(super) value: f64,
    pub(super) low: f64,
    exact: Option<(Numerator, [usize; 2])>,
    wide: Wide,
    pub(super) residual: Wide,
    deferred: Option<[Deferred; 2]>,
}

impl Projection {
    pub(super) fn average(value: f64, exact: Option<(Numerator, [usize; 2])>) -> Self {
        Self {
            value,
            low: 0.0,
            exact,
            wide: Wide::of(value),
            residual: Wide::of(0.0),
            deferred: None,
        }
    }

    pub(super) fn value(value: f64) -> Self {
        Self::average(value, None)
    }

    pub(super) fn with_residual(mut self, residual: Wide) -> Self {
        self.residual = residual;
        self
    }

    pub(super) fn lagged(current: Deferred, previous: Deferred) -> Self {
        Self { deferred: Some([current, previous]), ..Self::value(0.0) }
    }

    pub(super) fn extremes(high: f64, low: f64) -> Self {
        Self {
            low,
            ..Self::value(high)
        }
    }

    pub(super) fn wide(value: f64, wide: Wide) -> Self {
        Self {
            wide,
            ..Self::value(value)
        }
    }

    pub(super) fn difference(self, other: Self) -> Self {
        if self.is_extended() || other.is_extended() {
            let wide = self.wide - other.wide;
            return Self::wide(wide.value(), wide);
        }
        let (value, residual) = if self.exact.is_some() || other.exact.is_some() {
            crate::raw::indicators::mixed_average_difference(
                (self.value, self.exact),
                (other.value, other.exact),
            )
        } else if self.residual.is_zero() && other.residual.is_zero() {
            (self.value - other.value, Wide::of(0.0))
        } else {
            let mut difference = WideSum::of(self.value);
            difference.add_f64(-other.value);
            difference.add(self.residual);
            difference.add(-other.residual);
            return Self::value(difference.divided_by(Wide::of(1.0)));
        };
        if value.is_finite() && (!self.residual.is_zero() || !other.residual.is_zero()) {
            let mut difference = WideSum::of(value);
            difference.add(residual);
            difference.add(self.residual);
            difference.add(-other.residual);
            return Self::value(difference.divided_by(Wide::of(1.0)));
        }
        Self {
            residual,
            ..Self::value(value)
        }
    }

    fn is_extended(self) -> bool {
        self.wide.is_finite() && self.wide != Wide::of(self.value)
    }

    pub(super) fn percentage(self, slow: Self) -> f64 {
        let fast = self.wide;
        let base = slow.wide;
        if fast.is_finite()
            && base.is_finite()
            && (self.is_extended()
                || slow.is_extended()
                || volas_numeric::ieee::near_decay(self.value)
                || volas_numeric::ieee::near_decay(slow.value))
        {
            if base.is_zero() {
                return 0.0;
            }
            ((fast.combine(base, |f, s| f - s) / base) * 100.0).value()
        } else {
            crate::raw::indicators::percent_oscillator::<false>(self.value, slow.value)
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum PipelineSpec {
    Difference {
        fast: MaStage,
        slow: MaStage,
        signal: Option<MaStage>,
        histogram: bool,
    },
    Stochastic {
        period: usize,
        stages: [Option<MaStage>; 2],
        rsi_period: Option<usize>,
    },
    Kdj { period_rsv: usize, period_k: usize, period_d: usize, init: f64, line: KdjLine },
    ConnorsRsi { rsi_len: usize, streak_len: usize, rank_len: usize },
    LaggedMomentum { period: usize, metric: Rate },
    WilliamsR { period: usize },
    HistoricalVolatility { period: usize, annualization: f64 },
    DetrendedPrice { period: usize },
    StochasticMomentum {
        period: usize,
        smoothing: usize,
        signal: Option<usize>,
    },
}

impl PipelineSpec {
    pub(super) fn of(kernel: &IndicatorKernel) -> Option<Self> {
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
            IndicatorKernel::HistoricalVolatility { period, annualization } => {
                Some(Self::HistoricalVolatility { period, annualization })
            }
            IndicatorKernel::DetrendedPrice { period } => Some(Self::DetrendedPrice { period }),
            _ => None,
        }
    }

    pub(super) fn len(self) -> usize {
        match self {
            Self::HistoricalVolatility { .. } | Self::DetrendedPrice { .. } => 2,
            Self::LaggedMomentum { .. } | Self::WilliamsR { .. } => 1,
            Self::ConnorsRsi { .. } => 4,
            Self::Kdj { line, .. } => if matches!(line, KdjLine::K) { 2 } else { 3 },
            Self::Difference { signal, .. } => 2 + usize::from(signal.is_some()),
            Self::StochasticMomentum { signal, .. } => 2 + usize::from(signal.is_some()),
            Self::Stochastic {
                stages, rsi_period, ..
            } => {
                1 + usize::from(rsi_period.is_some_and(|period| period != 0))
                    + stages.iter().flatten().count()
            }
        }
    }

    pub(super) fn at(self, index: usize) -> StageSpec {
        match self {
            Self::DetrendedPrice { period } => match index {
                0 => StageSpec::Window(WindowSpec::new(period / 2 + 2, 2, WindowKind::LaggedPair)),
                _ => StageSpec::Window(WindowSpec::new(period, 1, WindowKind::Average(0)).bank_average()),
            },
            Self::HistoricalVolatility { period, annualization } => match index {
                0 => StageSpec::Window(WindowSpec::new(2, 2, WindowKind::LaggedPair)),
                _ => StageSpec::Window(WindowSpec::new(period, 1, WindowKind::StandardDeviation {
                    multiplier: annualization, ddof: 1,
                })),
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
                let (period, kind) = stage.parameters();
                if index == 2 && kind == 0 && period > 1 {
                    StageSpec::Window(WindowSpec::new(period, 2, WindowKind::Average(0)).bank_average())
                } else {
                    StageSpec::ma(stage).bank()
                }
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
                let rsi = rsi_period.filter(|&period| period != 0);
                let first_window = usize::from(rsi.is_some());
                if index < first_window {
                    StageSpec::GainLoss(GainLossCodec::rsi(rsi.expect("configured RSI")))
                } else if index == first_window {
                    StageSpec::Window(WindowSpec::new(period, 2, WindowKind::Extrema))
                } else {
                    StageSpec::ma(
                        stages[index - first_window - 1].expect("configured stochastic average"),
                    )
                    .bank()
                }
            }
        }
    }

    pub(super) fn has_window(self) -> bool {
        (0..self.len()).any(|index| matches!(self.at(index), StageSpec::Window(_)))
    }

    pub(super) fn advance_words(
        self,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
        current: &[f64],
        candidate: &mut [f64],
        workspace: &AdmittedWorkspace,
    ) -> Result<(bool, Option<f64>)> {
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
            super::borrowed::advance_stage(
                spec,
                local,
                absolute,
                values[0],
                options.recursive_clock,
                options.nan_policy,
                &source[LOCAL..],
                &mut destination[LOCAL..],
            )
        })?;
        workspace.check(1, (WORDS * size_of::<f64>()) as u128)?;
        candidate.copy_from_slice(staged);
        Ok(result)
    }

    pub(super) fn sizes(self) -> Result<(usize, u128)> {
        let mut words = 0usize;
        let mut live = self.len() as u128 * size_of::<PipelineStage>() as u128;
        for i in 0..self.len() {
            let spec = self.at(i);
            let width = spec.word_len()?;
            words = words
                .checked_add(LOCAL)
                .and_then(|words| words.checked_add(width))
                .ok_or_else(capacity_error)?;
            live += spec.live_bytes();
        }
        Ok((
            words,
            live + size_of::<[Option<Pending>; MAX_STAGES]>() as u128,
        ))
    }

    pub(super) fn advance(
        self,
        input: RowInput<'_>,
        options: IndicatorOptions,
        mut step: impl FnMut(usize, StageSpec, &[Option<f64>]) -> Result<Option<Projection>>,
    ) -> Result<(bool, Option<f64>)> {
        let scalar = |value: Option<Projection>| {
            let value = value.map(|output| output.value);
            Ok::<_, volas_core::VolasError>(if classify(&[value], options.nan_policy)? {
                value
            } else {
                None
            })
        };
        match self {
            Self::WilliamsR { .. } => {
                let extremes = input.read([0, 1], options.nan_policy)?;
                let range = step(0, self.at(0), &extremes.map_or([None; 2], |values| values.map(Some)))?;
                let value = if let Some(range) = range {
                    input.read([2], options.nan_policy)?.map(|[close]| {
                        if close.is_nan() || range.value.is_nan() || range.low.is_nan() {
                            f64::NAN
                        } else {
                            crate::raw::indicators::willr_value::<false>(range.value, range.low, close)
                        }
                    })
                } else {
                    None
                };
                Ok((extremes.is_some(), value))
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
                let close = input.deferred(2, options.nan_policy);
                let bar = if close.is_some() { input.read([0, 1], options.nan_policy)? } else { None };
                let range = step(0, self.at(0), &bar.map_or([None; 2], |values| values.map(Some)))?;
                let rsv = if let Some((range, close)) = range.zip(close) {
                    let close = close.read(options.nan_policy)?;
                    Some(Projection::value(crate::raw::indicators::rsv_value(close, range.value, range.low)))
                } else {
                    None
                };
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
                let line = fast.zip(slow).map(|(fast, slow)| fast.difference(slow));
                let result = if let Some(signal_spec) = signal {
                    let input = scalar(line)?;
                    let (period, kind) = signal_spec.parameters();
                    let signal = if kind == 0 && period > 1 {
                        let residual = input.and(line).map(|line| line.residual.value());
                        step(2, self.at(2), &[input, residual])?
                    } else {
                        step(2, self.at(2), &[input])?
                    };
                    let signal = if signal_spec.parameters().0 == 1 && signal.is_some() {
                        line
                    } else {
                        signal
                    };
                    if histogram {
                        line.zip(signal)
                            .map(|(line, signal)| line.difference(signal))
                    } else {
                        signal
                    }
                } else {
                    line
                };
                Ok((source.is_some(), result.map(|output| output.value)))
            }
            Self::StochasticMomentum { signal, .. } => {
                let extremes = input.read([0, 1], options.nan_policy)?;
                let operands = extremes.map_or([None; 2], |values| values.map(Some));
                let window = step(0, self.at(0), &operands)?;
                let reads = if let Some(window) = window {
                    if let Some([close]) = input.read([2], options.nan_policy)? {
                        [Some(close), Some(window.value), Some(window.low)]
                    } else {
                        [None; 3]
                    }
                } else {
                    [None; 3]
                };
                let line = step(1, self.at(1), &reads)?;
                let result = if signal.is_some() {
                    step(2, self.at(2), &[scalar(line)?])?
                } else {
                    line
                };
                Ok((extremes.is_some(), result.map(|result| result.value)))
            }
            Self::Stochastic { rsi_period, .. } => {
                let mut window = 0;
                let (high, low, price, observed) = if let Some(period) = rsi_period {
                    let price = input.read([0], options.nan_policy)?.map(|[price]| price);
                    let observed = price.is_some();
                    let price = if period == 0 {
                        price
                    } else {
                        window = 1;
                        scalar(step(0, self.at(0), &[price])?)?
                    };
                    (price, price, price, observed)
                } else {
                    let extremes = input.read([0, 1], options.nan_policy)?;
                    (
                        extremes.map(|[high, _]| high),
                        extremes.map(|[_, low]| low),
                        None,
                        extremes.is_some(),
                    )
                };
                let extremes = step(window, self.at(window), &[high, low])?;
                let mut output = if let Some(extremes) = extremes {
                    let price = if rsi_period.is_some() {
                        price
                    } else {
                        input.read([2], options.nan_policy)?.map(|[price]| price)
                    };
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

    pub(super) fn validate_inputs(
        self,
        inputs: &[&Column],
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
            | Self::WilliamsR { period } => {
                let extremes = &inputs[..2];
                validate_inputs(inputs, &(0..0), KernelClock::Pointwise, options.nan_policy)?;
                if rows.start > rows.end || rows.end > inputs[0].len() {
                    return Err(volas_core::VolasError::Shape(
                        "invalid stochastic observation range".into(),
                    ));
                }
                validate_inputs(
                    extremes,
                    rows,
                    KernelClock::Window { span: period },
                    options.nan_policy,
                )?;
                let mut used = 0;
                for row in rows.clone() {
                    if classify_row(extremes, row, options.nan_policy) == KernelRow::Gap {
                        if options.window_clock == Clock::Positions {
                            used = 0;
                        }
                    } else {
                        used = (used + 1).min(period);
                        if used == period {
                            validate_inputs(
                                &[inputs[2]],
                                &(row..row + 1),
                                KernelClock::Pointwise,
                                options.nan_policy,
                            )?;
                        }
                    }
                }
                Ok(())
            }
            Self::Kdj { period_rsv, .. } => {
                validate_inputs(inputs, &(0..0), KernelClock::Pointwise, options.nan_policy)?;
                if rows.start > rows.end || rows.end > inputs[0].len() {
                    return Err(volas_core::VolasError::Shape("invalid KDJ observation range".into()));
                }
                if options.nan_policy == volas_core::NanPolicy::Raise || inputs.iter().any(|input| input.as_i64().is_some()) {
                    let mut consecutive = 0usize;
                    for row in rows.clone() {
                        let input = RowInput::Columns { inputs, row };
                        let Some(close) = input.deferred(2, options.nan_policy) else {
                            consecutive = 0;
                            continue;
                        };
                        if input.read([0, 1], options.nan_policy)
                            .map_err(|error| crate::missing::input_error_at_row(error, row))?.is_none() {
                            consecutive = 0;
                            continue;
                        }
                        consecutive = (consecutive + 1).min(period_rsv);
                        if options.window_clock == volas_core::Clock::Observations
                            || consecutive == (row - rows.start + 1).min(period_rsv)
                        {
                            close.read(options.nan_policy)
                                .map_err(|error| crate::missing::input_error_at_row(error, row))?;
                        }
                    }
                }
                Ok(())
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
                            .map_err(|error| crate::missing::input_error_at_row(error, current))
                            .map(|_| ())
                    };
                    if options.window_clock == volas_core::Clock::Positions {
                        rows.clone().skip(period).map(|row| (row - period, row)).try_for_each(check)?;
                    } else {
                        let observed = rows.clone().filter(|&row| value(row).is_some());
                        observed.clone().zip(observed.skip(period)).try_for_each(check)?;
                    }
                }
                Ok(())
            }
            _ => validate_inputs(inputs, rows, KernelClock::Pointwise, options.nan_policy),
        }
    }

    pub(super) fn inspect(self, words: Words<'_>, cursor: IndicatorCursor) -> Result<()> {
        let mut offset = 0;
        let mut preceding = cursor.last_observation;
        for i in 0..self.len() {
            let spec = self.at(i);
            let width = spec.word_len()?;
            let local =
                local_cursor(cursor, &words.array::<LOCAL>(offset)).ok_or_else(invalid_state)?;
            let source = i == 0 || matches!(self, Self::Difference { .. }) && i == 1;
            if (source && local.last_observation != cursor.last_observation)
                || local.last_observation > preceding
                || !spec.inspect(words.sub(offset + LOCAL, width), local)
            {
                return Err(invalid_state());
            }
            preceding = local.last_observation;
            offset += LOCAL + width;
        }
        Ok(())
    }
}

pub(super) fn local_cursor(
    cursor: IndicatorCursor,
    words: &[f64; LOCAL],
) -> Option<IndicatorCursor> {
    let last_observation = read_optional_row(words)?;
    if last_observation.is_some_and(|row| !cursor.range().contains(&row)) {
        return None;
    }
    Some(IndicatorCursor {
        last_observation,
        ..cursor
    })
}

pub(super) struct Pipeline {
    stages: Vec<PipelineStage>,
}

struct PipelineStage {
    state: StageState,
    last: Option<usize>,
}

pub(super) enum Update {
    Hold,
    Smooth([Stage; 6]),
    Mama(HilbertActivity),
    Initialized(Stage),
    Streak(Streak),
    GainLoss(GainLossActivity),
    Momentum(Momentum),
    Window(WindowSpec, WindowUpdate),
}

impl Update {
    pub(super) fn commit(self, state: &mut StageState) {
        match self {
            Self::Hold => {}
            Self::Smooth(stages) => *state = StageState::Smooth(stages),
            Self::Mama(activity) => *state = StageState::Mama(activity),
            Self::Initialized(stage) => *state = StageState::Initialized(stage),
            Self::Streak(streak) => *state = StageState::Streak(streak),
            Self::GainLoss(activity) => *state = StageState::GainLoss(activity),
            Self::Momentum(activity) => *state = StageState::Momentum(activity),
            Self::Window(spec, update) => {
                let StageState::Window(window) = state else { unreachable!() };
                window.commit_pending(spec, update);
            }
        }
    }
}

struct Pending {
    update: Update,
    last: Option<usize>,
}

impl Pipeline {
    pub(super) fn start(spec: PipelineSpec, workspace: &AdmittedWorkspace) -> Result<Self> {
        let mut stages = workspace.alloc_vec(spec.len(), 0)?;
        for i in 0..spec.len() {
            stages.push(PipelineStage {
                state: spec.at(i).start(workspace)?,
                last: None,
            });
        }
        Ok(Self { stages })
    }

    pub(super) fn advance(
        &mut self,
        spec: PipelineSpec,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        let mut pending: [Option<Pending>; MAX_STAGES] = std::array::from_fn(|_| None);
        let result = spec.advance(input, options, |index, stage, values| {
            let local = IndicatorCursor {
                last_observation: self.stages[index].last,
                ..cursor
            };
            let (update, output) = preview(
                &self.stages[index].state,
                stage,
                local,
                absolute,
                values,
                options,
            )?;
            pending[index] = Some(Pending {
                update,
                last: if values.iter().all(Option::is_some) {
                    Some(absolute)
                } else {
                    local.last_observation
                },
            });
            Ok(output)
        })?;
        for (stage, pending) in self.stages.iter_mut().zip(pending) {
            let Pending { update, last } = pending.expect("all stages are evaluated");
            update.commit(&mut stage.state);
            stage.last = last;
        }
        Ok(result)
    }

    pub(super) fn write(&self, spec: PipelineSpec, mut words: &mut [f64]) {
        for (i, stage) in self.stages.iter().enumerate() {
            let math = spec.at(i);
            let width = math.word_len().expect("admitted stage width");
            write_optional_row(stage.last, &mut words[..LOCAL]);
            stage.state.write(math, &mut words[LOCAL..LOCAL + width]);
            words = &mut words[LOCAL + width..];
        }
    }

    pub(super) fn read(&mut self, spec: PipelineSpec, words: Words<'_>, cursor: IndicatorCursor) {
        let mut offset = 0;
        for (i, stage) in self.stages.iter_mut().enumerate() {
            let math = spec.at(i);
            let width = math.word_len().expect("admitted stage width");
            let local = local_cursor(cursor, &words.array::<LOCAL>(offset))
                .expect("validated stage cursor");
            stage.last = local.last_observation;
            stage
                .state
                .read(math, words.sub(offset + LOCAL, width), local);
            offset += LOCAL + width;
        }
    }
}

pub(super) fn preview(
    state: &StageState,
    spec: StageSpec,
    cursor: IndicatorCursor,
    row: usize,
    values: &[Option<f64>],
    options: IndicatorOptions,
) -> Result<(Update, Option<Projection>)> {
    if let (StageState::Window(window), StageSpec::Window(spec)) = (state, spec) {
        let Some(update) = window.preview(
            spec,
            cursor,
            row,
            values,
            options.window_clock,
            options.recursive_clock,
        )?
        else {
            return Ok((Update::Hold, None));
        };
        let output = window.project_pending(spec, &update, options.window_clock, cursor.history_start);
        return Ok((Update::Window(spec, update), output));
    }
    let Some(value) = values[0] else {
        return Ok((Update::Hold, None));
    };
    let (update, value) = match (state, spec) {
        (
            StageState::Smooth(stages),
            StageSpec::Smooth {
                codec,
                kind,
                stages: count,
            },
        ) => {
            let mut stages = *stages;
            let result = super::borrowed::advance_smooth(
                &mut stages,
                codec,
                kind,
                count,
                row,
                value,
                options.recursive_clock,
                options.nan_policy,
            )?;
            (Update::Smooth(stages), result)
        }
        (StageState::Streak(state), StageSpec::Streak) => {
            let mut next = *state;
            let output = next.advance(value);
            (Update::Streak(next), Some(Projection::value(output)))
        }
        (StageState::Initialized(state), StageSpec::Initialized { .. }) => {
            let mut next = *state;
            let output = next.advance_from(row, value, options.recursive_clock, cursor.history_start);
            (Update::Initialized(next), output.map(Projection::value))
        }
        (StageState::Mama(activity), StageSpec::Mama) => {
            let mut activity = activity.clone();
            let result = activity
                .advance(value)
                .map(|pair| Projection::wide(pair[0], activity.mama_wide()));
            (Update::Mama(activity), result)
        }
        (StageState::Momentum(activity), StageSpec::Momentum(_)) => {
            let mut activity = *activity;
            let prices = std::array::from_fn(|i| values[i].expect("joint momentum prices"));
            let result = activity.advance(row, prices, options)?;
            (Update::Momentum(activity), result.map(Projection::value))
        }
        (StageState::GainLoss(activity), StageSpec::GainLoss(codec)) => {
            let mut activity = activity.clone();
            let result =
                activity.advance(codec, value, elapsed(cursor, row, options.recursive_clock));
            (Update::GainLoss(activity), result.map(Projection::value))
        }
        _ => unreachable!("typed pipeline stage matches its specification"),
    };
    Ok((update, value))
}

pub(super) fn elapsed(cursor: IndicatorCursor, absolute: usize, clock: volas_core::Clock) -> usize {
    if clock == volas_core::Clock::Positions {
        cursor.last_observation.map_or(1, |row| absolute - row)
    } else {
        1
    }
}
