//! Indicator dispatch, configuration binding, and full-state sizing.
#![allow(dead_code)]

use super::{Activity, BINDING, Direction, HEADER, SCHEMA, IndicatorKernel, PipelineSpec,
    StageSpec, StageSpecs, VolatilityActivity, VolatilityCodec, WindowKind, WindowSpec,
    capacity_error, clock_word, invalid_state, ring, smoothing, write_integer};
use super::ring::Rolling;
use crate::raw::indicators::{BollLine, DirectionalLine, FiniteComposition, KdjLine, MaStage};
use crate::raw::smoothing::SmoothingCodec;
use volas_core::{NanPolicy, Reduction, Result, VolasError};
use crate::{Clock, IndicatorOptions};

pub(super) const TAG_BETA: u32 = 55;
pub(super) const TAG_WINDOW_REDUCTION: u32 = 5;
pub(super) const TAG_CORRELATION: u32 = 27;
pub(super) const TAG_RECURSIVE_PPO: u32 = 7;
pub(super) const TAG_MAVP: u32 = 8;
pub(super) const TAG_MA_DIFF: u32 = 12;
pub(super) const TAG_STOCHASTIC: u32 = 13;
pub(super) const TAG_DIRECTIONAL: u32 = 14;
pub(super) const TAG_STOCHASTIC_MOMENTUM: u32 = 15;
pub(super) const TAG_KDJ: u32 = 24;
pub(super) const TAG_CONNORS_RSI: u32 = 25;
pub(super) const TAG_LAGGED_MOMENTUM: u32 = 29;
pub(super) const TAG_WILLIAMS_R: u32 = 33;
pub(super) const TAG_HISTORICAL_VOLATILITY: u32 = 35;
pub(super) const TAG_LINEAR_REGRESSION: u32 = 36;
pub(super) const TAG_DETRENDED_PRICE: u32 = 39;
pub(super) const TAG_MASS_INDEX: u32 = 46;
pub(super) const TAG_ULTIMATE_OSCILLATOR: u32 = 53;

#[derive(Clone, Copy)]
pub(super) enum RingNodeCount {
    Fixed(usize),
    MavpSpan,
    OptionalArg { arg: usize, base: usize },
    Stochastic,
}

#[derive(Clone, Copy)]
pub(super) struct RingFamilyDescriptor {
    pub(super) tag: u32,
    pub(super) nodes: RingNodeCount,
    pub(super) has_local: bool,
    pub(super) unbounded_prefix: bool,
    pub(super) has_scalar_window: bool,
}

pub(super) const DEFAULT_RING_FAMILY: RingFamilyDescriptor = RingFamilyDescriptor {
    tag: 0,
    nodes: RingNodeCount::Fixed(1),
    has_local: false,
    unbounded_prefix: false,
    has_scalar_window: false,
};

const RING_FAMILIES: &[RingFamilyDescriptor] = &[
    RingFamilyDescriptor { tag: TAG_RECURSIVE_PPO, nodes: RingNodeCount::Fixed(2), has_local: false, unbounded_prefix: false, has_scalar_window: false },
    RingFamilyDescriptor { tag: TAG_MAVP, nodes: RingNodeCount::MavpSpan, has_local: false, unbounded_prefix: true, has_scalar_window: false },
    RingFamilyDescriptor { tag: TAG_MA_DIFF, nodes: RingNodeCount::OptionalArg { arg: 4, base: 2 }, has_local: true, unbounded_prefix: false, has_scalar_window: false },
    RingFamilyDescriptor { tag: TAG_STOCHASTIC, nodes: RingNodeCount::Stochastic, has_local: true, unbounded_prefix: false, has_scalar_window: true },
    RingFamilyDescriptor { tag: TAG_STOCHASTIC_MOMENTUM, nodes: RingNodeCount::OptionalArg { arg: 2, base: 2 }, has_local: true, unbounded_prefix: false, has_scalar_window: false },
    RingFamilyDescriptor { tag: TAG_KDJ, nodes: RingNodeCount::OptionalArg { arg: 3, base: 2 }, has_local: true, unbounded_prefix: false, has_scalar_window: false },
    RingFamilyDescriptor { tag: TAG_CONNORS_RSI, nodes: RingNodeCount::Fixed(4), has_local: true, unbounded_prefix: false, has_scalar_window: false },
    RingFamilyDescriptor { tag: TAG_LAGGED_MOMENTUM, nodes: RingNodeCount::Fixed(1), has_local: true, unbounded_prefix: false, has_scalar_window: false },
    RingFamilyDescriptor { tag: TAG_WILLIAMS_R, nodes: RingNodeCount::Fixed(1), has_local: true, unbounded_prefix: false, has_scalar_window: false },
    RingFamilyDescriptor { tag: TAG_HISTORICAL_VOLATILITY, nodes: RingNodeCount::Fixed(2), has_local: true, unbounded_prefix: false, has_scalar_window: false },
    RingFamilyDescriptor { tag: TAG_DETRENDED_PRICE, nodes: RingNodeCount::Fixed(2), has_local: true, unbounded_prefix: false, has_scalar_window: false },
    RingFamilyDescriptor { tag: TAG_MASS_INDEX, nodes: RingNodeCount::Fixed(2), has_local: true, unbounded_prefix: false, has_scalar_window: false },
    RingFamilyDescriptor { tag: TAG_ULTIMATE_OSCILLATOR, nodes: RingNodeCount::Fixed(2), has_local: false, unbounded_prefix: false, has_scalar_window: false },
];

pub(super) fn binding_arg(binding: &[f64], index: usize) -> Option<usize> {
    let start = 6 + index * 2;
    super::read_integer(binding.get(start..start + 2)?)
}

pub(super) fn ring_family_descriptor(tag: u32) -> RingFamilyDescriptor {
    RING_FAMILIES
        .iter()
        .copied()
        .find(|family| family.tag == tag)
        .unwrap_or(DEFAULT_RING_FAMILY)
}

/// Whether a continuation checkpoint is self-contained (`Fixed`) or may keep a
/// covered raw-input prefix (`CoveredPrefix`, currently `MAVP`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetentionPolicy {
    Fixed,
    CoveredPrefix,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RowValidation {
    Batch,
    UltimateOscillator,
    Rolling,
    Directional,
    Activity,
}

#[derive(Clone, Copy)]
struct KernelMeta {
    inputs: usize,
    recursive_position_clock: bool,
    row_validation: RowValidation,
}

impl IndicatorKernel {
    fn static_meta(&self) -> KernelMeta {
        let inputs = match self {
            Self::Volatility(_)
            | Self::Rsv { .. }
            | Self::Stochastic { rsi_period: None, .. }
            | Self::StochasticMomentum { .. }
            | Self::Kdj { .. }
            | Self::WilliamsR { .. }
            | Self::TrueRange
            | Self::TypicalPrice
            | Self::WeightedClosePrice
            | Self::CommodityChannel { .. }
            | Self::EaseOfMovement { .. }
            | Self::UltimateOscillator { .. }
            | Self::TtmSqueeze { .. } => 3,
            Self::CumulativeVolume(kind) => kind.inputs(),
            Self::MassIndex { .. }
            | Self::VolumeRatio { .. }
            | Self::AccelerationBand { .. }
            | Self::IntradayMomentum { .. }
            | Self::Beta { .. }
            | Self::MedianPrice
            | Self::Correlation { .. }
            | Self::VolumeWeightedAverage { .. }
            | Self::ElderForce { .. }
            | Self::Sar { .. }
            | Self::SarExt { .. }
            | Self::Mavp { .. } => 2,
            Self::WilliamsVariableAccumulationDistribution { .. } => 5,
            Self::ChaikinMoneyFlow { .. }
            | Self::MoneyFlowIndex { .. }
            | Self::AveragePrice
            | Self::BalanceOfPower
            | Self::AccumulativeSwing { .. }
            | Self::RelativeVigor { .. } => 4,
            Self::Directional { line, .. } => if line.movement() { 2 } else { 3 },
            Self::WindowReduction { reduction, .. } => {
                1 + usize::from(matches!(reduction, Reduction::Cov { .. } | Reduction::Corr))
            }
            Self::FiniteComposition(composition) => composition.inputs(),
            _ => 1,
        };
        let recursive_position_clock = if let Some(spec) = PipelineSpec::of(self) {
            spec.supports_recursive_position_clock()
        } else if let Some(specs) = self.stage_specs() {
            specs.supports_recursive_position_clock()
        } else {
            !matches!(
                self,
                Self::Sar { .. }
                    | Self::SarExt { .. }
                    | Self::AccumulativeSwing { .. }
                    | Self::Hilbert { .. }
                    | Self::Trix { .. }
                    | Self::Tsi { .. }
            )
        };
        let row_validation = if matches!(self, Self::UltimateOscillator { .. }) {
            RowValidation::UltimateOscillator
        } else if self.rolling().is_some() {
            RowValidation::Rolling
        } else if matches!(self, Self::Directional { .. }) {
            RowValidation::Directional
        } else if matches!(
            self,
            Self::CumulativeVolume(_)
                | Self::Tillson { .. }
                | Self::TrueRange
                | Self::Increase { .. }
                | Self::AccumulativeSwing { .. }
                | Self::ElderForce { .. }
        ) || matches!(self, Self::Volatility(codec) if codec.channel())
        {
            RowValidation::Activity
        } else {
            RowValidation::Batch
        };
        KernelMeta { inputs, recursive_position_clock, row_validation }
    }

    /// Single source of truth for whether a kernel's checkpoint width varies
    /// with the observed prefix length.
    pub fn is_variable_width(&self) -> bool {
        self.window().is_some()
            || matches!(
                self,
                Self::RecursivePpo(_)
                    | Self::Mavp { .. }
                    | Self::Directional { line: DirectionalLine::Adxr, .. }
            )
            || PipelineSpec::of(self).is_some_and(PipelineSpec::has_window)
            || matches!(self, Self::Volatility(codec) if !codec.channel())
    }

    pub fn retention_policy(&self) -> RetentionPolicy {
        match self {
            Self::Mavp { .. } => RetentionPolicy::CoveredPrefix,
            _ => RetentionPolicy::Fixed,
        }
    }

    pub(crate) fn inputs(&self) -> usize {
        self.static_meta().inputs
    }

    pub(super) fn row_validation(&self) -> RowValidation {
        self.static_meta().row_validation
    }

    pub(super) fn window(&self) -> Option<WindowSpec> {
        if let Some(rolling) = self.rolling() { return rolling.window(); }
        match self {
            Self::CommodityChannel { period } => Some(WindowSpec::new(*period, 3, WindowKind::CommodityChannel)),
            Self::RelativeVigor { period, signal } => Some(WindowSpec::new(period + 3 + 3 * usize::from(*signal),
                4, WindowKind::RelativeVigor { period: *period, signal: *signal })),
            Self::VolumeWeightedAverage { period } => Some(WindowSpec::new(*period, 2, WindowKind::VolumeWeightedAverage)),
            Self::LinearRegression { period, line } => Some(WindowSpec::new(*period, 1, WindowKind::LinearRegression(*line))),
            Self::CenterOfGravity { period } => Some(WindowSpec::new(*period, 1, WindowKind::CenterOfGravity)),
            Self::ExtremeIndex { period, maximum } => Some(WindowSpec::new(*period, 1, WindowKind::ExtremeIndex(*maximum))),
            Self::Correlation { period } => Some(WindowSpec::new(*period, 2, WindowKind::Correlation)),
            Self::StandardDeviation { period, multiplier } => Some(WindowSpec::new(*period, 1, WindowKind::StandardDeviation { multiplier: *multiplier, ddof: 0 })),
            Self::MovingAverage(stage) => match StageSpec::ma(*stage) {
                StageSpec::Window(spec) => Some(spec),
                _ => None,
            },
            Self::Bollinger { period, times, line } => Some(WindowSpec::new(*period, 1, WindowKind::Boll(*times, *line))),
            Self::WindowReduction { period, reduction } => Some(WindowSpec::new(*period, self.inputs(), WindowKind::Reduction(*reduction))),
            Self::FiniteComposition(composition) => Some(WindowSpec::new(composition.lookback() + 1, composition.inputs(), WindowKind::Composition)),
            _ => None,
        }
    }

    pub(super) fn rolling(&self) -> Option<Rolling> {
        match *self {
            Self::ChaikinMoneyFlow { period } => Some(Rolling::Chaikin(period)),
            Self::VolumeRatio { period } => Some(Rolling::VolumeRatio(period)),
            Self::Coppock { period, long, short } => Some(Rolling::Coppock { period, lags: [long, short] }),
            Self::MoneyFlowIndex { period } => Some(Rolling::MoneyFlow(period)),
            Self::Kst => Some(Rolling::Kst),
            Self::AccelerationBand { period, upper } => Some(Rolling::AccelerationBand { period, upper }),
            Self::IntradayMomentum { period } => Some(Rolling::IntradayMomentum(period)),
            Self::EaseOfMovement { period } => Some(Rolling::EaseOfMovement(period)),
            Self::UltimateOscillator { periods } => Some(Rolling::UltimateOscillator(periods)),
            Self::WilliamsVariableAccumulationDistribution { period } => Some(Rolling::WilliamsVariableAccumulationDistribution(period)),
            Self::Beta { period } => Some(Rolling::Beta(period)),
            _ => None,
        }
    }

    pub(super) fn stage_specs(&self) -> Option<StageSpecs> {
        match *self {
            Self::Smoothing(codec) => Some(StageSpecs::One(StageSpec::smooth(codec, false))),
            Self::MovingAverage(stage) => Some(StageSpecs::One(StageSpec::ma(stage))),
            Self::RecursivePpo(ppo) => Some(StageSpecs::Ppo(ppo.stages().0)),
            Self::Mavp { min_period, max_period, matype } => Some(StageSpecs::Mavp { min_period, max_period, matype }),
            _ => None,
        }
    }

    /// Single source of truth for the smoothing stage specification (including
    /// seed exponent range `extended`) of kernels that embed `Stage` outside
    /// `StageSpecs`.
    pub(super) fn activity_smooth_spec(&self, index: usize) -> Option<StageSpec> {
        match *self {
            Self::Volatility(codec) if codec.channel() => {
                Some(StageSpec::smooth(codec.ema(), false))
            }
            Self::Tillson { period, .. } => Some(StageSpec::Smooth {
                codec: SmoothingCodec::ema(period),
                kind: crate::raw::indicators::RecursiveKind::T3,
                stages: 6,
                rounded: false,
                extended: true,
            }),
            Self::Macd { fast, slow, signal, .. } => match index {
                0 => Some(StageSpec::smooth(SmoothingCodec::ema(fast), false)),
                1 => Some(StageSpec::smooth(SmoothingCodec::ema(slow), false)),
                2 => signal.map(|period| StageSpec::smooth(SmoothingCodec::ema(period), true)),
                _ => None,
            },
            Self::ElderForce { period } => {
                Some(StageSpec::smooth(SmoothingCodec::ema(period), true))
            }
            Self::Tsi { long, short } => match index {
                0 => Some(StageSpec::smooth(SmoothingCodec::ema(long), true)),
                1 => Some(StageSpec::smooth(SmoothingCodec::ema(short), true)),
                _ => None,
            },
            Self::Trix { period } => Some(StageSpec::smooth(SmoothingCodec::ema(period), true)),
            Self::StochasticMomentum { smoothing, .. } => {
                Some(StageSpec::smooth(SmoothingCodec::ema(smoothing), true))
            }
            _ => None,
        }
    }

    pub(super) fn uses_window_clock(&self) -> bool {
        if matches!(self, Self::Increase { .. } | Self::TtmSqueeze { .. }) {
            return true;
        }
        self.window().map_or_else(
            || {
                if let Self::Mavp { min_period, max_period, matype } = *self {
                    matype.is_finite() || (min_period == 1 && max_period == 1)
                } else {
                    false
                }
            },
            |spec| !matches!(spec.kind, WindowKind::Kama),
        )
    }

    pub(super) fn clock(&self, options: IndicatorOptions) -> Clock {
        if self.uses_window_clock() { options.window_clock } else { options.recursive_clock }
    }

    pub(super) fn with_clock(&self, mut options: IndicatorOptions, clock: Clock) -> IndicatorOptions {
        if self.uses_window_clock() {
            options.window_clock = clock;
        } else {
            options.recursive_clock = clock;
        }
        options
    }

    pub(super) fn smoothing(&self) -> Option<SmoothingCodec> {
        match *self { Self::Smoothing(codec) => Some(codec), _ => None }
    }

    pub(super) fn volatility(&self) -> Option<VolatilityCodec> {
        match *self { Self::Volatility(codec) => Some(codec), _ => None }
    }

    pub(super) fn dense_smoothing(&self) -> Option<SmoothingCodec> {
        match *self {
            Self::Smoothing(codec) => Some(codec),
            Self::MovingAverage(stage) => {
                let (period, _) = stage.parameters();
                stage.kind().is_ema().then(|| SmoothingCodec::ema(period))
            }
            _ => None,
        }
    }

    pub(super) fn composition(&self) -> Option<&FiniteComposition> {
        match self { Self::FiniteComposition(composition) => Some(composition), _ => None }
    }

    /// Whether this kernel supports `Clock::Positions` for `recursive_clock`.
    pub fn supports_recursive_position_clock(&self) -> bool {
        self.static_meta().recursive_position_clock
    }

    /// Whether this kernel's warm-up / finite window counts participating observations
    /// under `options` (rather than physical row positions).
    pub fn uses_observation_clock(&self, options: IndicatorOptions) -> bool {
        match self {
            // MAVP's bank needs enough complete inputs to leave its warm-up even
            // when the seeded averages subsequently consume physical positions.
            Self::Mavp { .. } => true,
            _ => options.window_clock == Clock::Observations,
        }
    }

    pub(super) fn finite_lookback(&self) -> Option<usize> {
        match *self {
            Self::TtmSqueeze { period, on, .. } => Some(if on { period } else { 2 * period.saturating_sub(1) }),
            Self::Increase { repeat, .. } => Some(repeat),
            Self::TrueRange => Some(1),
            Self::AveragePrice | Self::MedianPrice | Self::TypicalPrice | Self::WeightedClosePrice | Self::BalanceOfPower => Some(0),
            Self::Rsv { period } | Self::WilliamsR { period } => Some(period.saturating_sub(1)),
            Self::LaggedMomentum { period, .. } => Some(period),
            Self::HistoricalVolatility { period, .. } => Some(period),
            Self::DetrendedPrice { period } => Some(period.saturating_sub(1) + period / 2 + 1),
            Self::Stochastic { period, stages, rsi_period: None } => {
                let mut total = period.saturating_sub(1);
                for stage in stages.into_iter().flatten() {
                    if !stage.kind().is_finite() { return None; }
                    total = total.saturating_add(stage.lookback());
                }
                Some(total)
            }
            _ => self.window().and_then(|spec| {
                (!matches!(spec.kind, WindowKind::Kama)).then(|| spec.period.saturating_sub(1))
            }),
        }
    }

    /// Earliest row at or after `rows.start` whose output agrees with a full-history
    /// evaluation over `inputs`, given `prior` lookback observations and `options`.
    /// Returns `usize::MAX` when `rows` does not contain enough participating history.
    pub fn earliest_exact_row(
        &self,
        inputs: &[&volas_core::Column],
        rows: std::ops::Range<usize>,
        prior: usize,
        options: IndicatorOptions,
        budget: &mut volas_core::MemoryBudget,
    ) -> Result<usize> {
        if prior == 0 || !self.uses_observation_clock(options) {
            return Ok(rows.start.saturating_add(prior));
        }
        if rows.start > rows.end || rows.end.saturating_sub(rows.start) < prior {
            return Ok(usize::MAX);
        }
        if inputs.len() != self.inputs() || inputs.iter().any(|input| rows.end > input.len()) {
            return Err(VolasError::Shape("invalid indicator participation range".into()));
        }
        match *self {
            Self::HistoricalVolatility { period, .. } if options.nan_policy == NanPolicy::Omit => {
                let close = inputs[0];
                let mut previous = None;
                let mut remaining = period.saturating_sub(1);
                if remaining == 0 {
                    return Ok(rows.start);
                }
                for row in rows.clone() {
                    if crate::missing::classify_row(&[close], row, options.nan_policy) == crate::missing::KernelRow::Gap {
                        continue;
                    }
                    let price = close.get_f64(row);
                    if previous.is_some_and(|prior| {
                        !crate::raw::indicators::log_return_value(price, prior).is_nan()
                    }) {
                        remaining = remaining.saturating_sub(1);
                    }
                    if remaining == 0 {
                        return Ok((row + 1).max(rows.start));
                    }
                    previous = Some(price);
                }
                Ok(usize::MAX)
            }
            Self::Stochastic { period, stages, rsi_period: None } if stages[0].is_some() => {
                let mut first = crate::missing::observation_end(
                    inputs, rows.clone(), period.saturating_sub(1), options.nan_policy,
                );
                if first == usize::MAX {
                    return Ok(usize::MAX);
                }
                for (stage_index, stage) in stages.into_iter().enumerate() {
                    let Some(ma) = stage else { break; };
                    if ma.reach() == 0 {
                        return Ok(usize::MAX);
                    }
                    let lb = ma.lookback();
                    if lb == 0 {
                        continue;
                    }
                    if rows.end.saturating_sub(first) < lb {
                        return Ok(usize::MAX);
                    }
                    let prior_stages = match stage_index {
                        0 => [None, None],
                        _ => [stages[0], None],
                    };
                    let codec = super::IndicatorCodec::new(
                        Self::Stochastic { period, stages: prior_stages, rsi_period: None },
                        options,
                    )?;
                    first = budget.transient(|scope| {
                        let prior_output = if inputs.iter().all(|input| input.len() == rows.end) {
                            codec.column(inputs, 0, scope)?
                        } else {
                            let high = inputs[0].slice(0, rows.end)?;
                            let low = inputs[1].slice(0, rows.end)?;
                            let close = inputs[2].slice(0, rows.end)?;
                            codec.column(&[&high, &low, &close], 0, scope)?
                        };
                        Ok::<_, VolasError>(crate::missing::observation_end(
                            &[&prior_output], first..rows.end, lb, options.nan_policy,
                        ))
                    })?;
                    if first == usize::MAX {
                        return Ok(usize::MAX);
                    }
                }
                Ok(first)
            }
            _ => Ok(rows.start.max(crate::missing::observation_end(inputs, rows, prior, options.nan_policy))),
        }
    }

    pub(super) fn configuration(&self, options: IndicatorOptions) -> Result<[f64; BINDING]> {
        if options.recursive_clock == Clock::Positions && !self.supports_recursive_position_clock() {
            return Err(VolasError::Value("indicator does not support the recursive position clock".into()));
        }
        let mut words = [0.0; BINDING];
        words[0] = SCHEMA;
        words[1] = f64::from(options.nan_policy.code());
        words[2] = clock_word(options.recursive_clock);
        words[3] = clock_word(options.window_clock);
        let mut args = [0; 9];
        let mut real_args = [0.0; 7];
        let (tag, real) = match *self {
            Self::Smoothing(codec) => {
                let (rule, period) = codec.parameters();
                crate::resume::params::validate_period(period)?;
                args[..2].copy_from_slice(&[usize::from(rule), period]);
                (1.0, 0.0)
            }
            Self::Volatility(codec) => {
                let (kind, atr, ema, mult) = codec.parameters()?;
                args[..3].copy_from_slice(&[kind, atr, ema]);
                (2.0, mult)
            }
            Self::MovingAverage(stage) => {
                let (period, matype) = stage.parameters();
                crate::resume::params::validate_period(period)?;
                args[..2].copy_from_slice(&[period, matype]);
                (3.0, 0.0)
            }
            Self::Bollinger { period, times, line } => {
                crate::resume::params::validate_period(period)?;
                if !times.is_finite() { return Err(VolasError::Value("invalid Bollinger multiplier".into())); }
                args[0] = period;
                args[1] = match line { BollLine::Upper => 0, BollLine::Lower => 1, BollLine::Width => 2 };
                (4.0, times)
            }
            Self::WindowReduction { period, reduction } => {
                crate::resume::params::validate_period(period)?;
                let (operation, parameter) = ring::reduction_parameters(reduction).ok_or_else(|| {
                    VolasError::Value("unsupported indicator window reduction".into())
                })?;
                args[..3].copy_from_slice(&[period, operation, parameter]);
                (f64::from(TAG_WINDOW_REDUCTION), 0.0)
            }
            Self::FiniteComposition(ref composition) => {
                args = composition.parameters();
                (6.0, 0.0)
            }
            Self::RecursivePpo(ppo) => {
                let [fast, slow] = ppo.stages().0;
                let (fp, fm) = fast.parameters();
                let (sp, sm) = slow.parameters();
                args[..4].copy_from_slice(&[fp, fm, sp, sm]);
                (7.0, 0.0)
            }
            Self::Mavp { min_period, max_period, matype } => {
                super::check_mavp_periods(min_period, max_period)?;
                args[..3].copy_from_slice(&[min_period, max_period, matype.to_matype()]);
                (8.0, 1.0)
            }
            Self::GainLoss(codec) => {
                let (period, cmo) = codec.parameters();
                crate::resume::params::validate_period(period)?;
                args[..2].copy_from_slice(&[period, usize::from(cmo)]);
                (9.0, 0.0)
            }
            Self::Hilbert { line, second } => {
                let (kind, [fast, slow]) = line.parameters()?;
                if second && !line.has_pair() {
                    return Err(VolasError::Value("Hilbert projection has one line".into()));
                }
                let [low, high] = volas_numeric::state_words::split_u64(slow.to_bits());
                args[..4].copy_from_slice(&[kind, usize::from(second), low as usize, high as usize]);
                (10.0, fast)
            }
            Self::MovingAverageDifference { fast, slow, signal, histogram } => {
                let (fast_period, fast_kind) = fast.parameters();
                let (slow_period, slow_kind) = slow.parameters();
                let (signal_period, signal_kind) = signal.map_or((0, 0), MaStage::parameters);
                for period in [fast_period, slow_period] { crate::resume::params::validate_period(period)?; }
                if signal.is_some() { crate::resume::params::validate_period(signal_period)?; }
                if histogram && signal.is_none() { return Err(invalid_state()); }
                args[..7].copy_from_slice(&[fast_period, fast_kind, slow_period, slow_kind,
                    signal_period, signal_kind, usize::from(histogram)]);
                (12.0, 0.0)
            }
            Self::Rsv { period } => {
                crate::resume::params::validate_period(period)?;
                args[0] = period;
                args[8] = 1;
                (13.0, 0.0)
            }
            Self::Stochastic { period, stages, rsi_period } => {
                crate::resume::params::validate_period(period)?;
                if let Some(rsi_period) = rsi_period {
                    crate::resume::params::validate_period(rsi_period)?;
                }
                if stages[0].is_none() && stages[1].is_some() { return Err(invalid_state()); }
                args[0] = period;
                args[1] = usize::from(rsi_period.is_some());
                args[2] = rsi_period.unwrap_or(0);
                args[3] = stages.iter().flatten().count();
                for (i, stage) in stages.into_iter().flatten().enumerate() {
                    let (period, kind) = stage.parameters();
                    crate::resume::params::validate_period(period)?;
                    args[4 + i * 2..6 + i * 2].copy_from_slice(&[period, kind]);
                }
                (13.0, 0.0)
            }
            Self::StochasticMomentum { period, smoothing, signal } => {
                for period in [Some(period), Some(smoothing), signal].into_iter().flatten() {
                    crate::resume::params::validate_period(period)?;
                }
                args[..3].copy_from_slice(&[period, smoothing, signal.unwrap_or(0)]);
                (15.0, 0.0)
            }
            Self::Tillson { period, vfactor } => {
                crate::resume::params::validate_period(period)?;
                if !vfactor.is_finite() { return Err(VolasError::Value("indicator parameters must be finite".into())); }
                args[0] = period;
                (16.0, vfactor)
            }
            Self::TrueRange => (17.0, 0.0),
            Self::Macd { fast, slow, signal, histogram } => {
                for period in [Some(fast), Some(slow), signal].into_iter().flatten() {
                    crate::resume::params::validate_period(period)?;
                }
                if fast > slow || histogram && signal.is_none() {
                    return Err(VolasError::Value("invalid MACD configuration".into()));
                }
                args[..4].copy_from_slice(&[fast, slow, signal.unwrap_or(0), usize::from(histogram)]);
                (18.0, 0.0)
            }
            Self::AveragePrice => (19.0, 0.0),
            Self::MedianPrice => (20.0, 0.0),
            Self::TypicalPrice => (21.0, 0.0),
            Self::WeightedClosePrice => (22.0, 0.0),
            Self::BalanceOfPower => (23.0, 0.0),
            Self::Kdj { period_rsv, period_k, period_d, init, line } => {
                for period in [period_rsv, period_k, period_d] {
                    crate::resume::params::validate_period(period)?;
                }
                if !init.is_finite() { return Err(VolasError::Value("invalid KDJ seed".into())); }
                let line = match line { KdjLine::K => 0, KdjLine::D => 1, KdjLine::J => 2 };
                args[..4].copy_from_slice(&[period_rsv, period_k, period_d, line]);
                (24.0, init)
            }
            Self::ConnorsRsi { rsi_len, streak_len, rank_len } => {
                for period in [rsi_len, streak_len, rank_len] {
                    crate::resume::params::validate_period(period)?;
                }
                rank_len.checked_add(2).ok_or_else(capacity_error)?;
                args[..3].copy_from_slice(&[rsi_len, streak_len, rank_len]);
                (25.0, 0.0)
            }
            Self::ExtremeIndex { period, maximum } => {
                crate::resume::params::validate_period(period)?;
                args[..2].copy_from_slice(&[period, usize::from(maximum)]);
                (26.0, 0.0)
            }
            Self::Correlation { period } => {
                crate::resume::params::validate_period(period)?;
                args[0] = period;
                (f64::from(TAG_CORRELATION), 0.0)
            }
            Self::StandardDeviation { period, multiplier } => {
                crate::resume::params::validate_period(period)?;
                if !multiplier.is_finite() {
                    return Err(VolasError::Value("invalid standard deviation multiplier".into()));
                }
                args[0] = period;
                (28.0, multiplier)
            }
            Self::LaggedMomentum { period, metric } => {
                if !matches!(metric, crate::raw::indicators::Momentum::Change) {
                    crate::resume::params::validate_period(period)?;
                }
                period.checked_add(1).ok_or_else(capacity_error)?;
                let metric = match metric {
                    crate::raw::indicators::Momentum::Mom => 0,
                    crate::raw::indicators::Momentum::Roc => 1,
                    crate::raw::indicators::Momentum::Rocp => 2,
                    crate::raw::indicators::Momentum::Rocr => 3,
                    crate::raw::indicators::Momentum::Rocr100 => 4,
                    crate::raw::indicators::Momentum::Change => 5,
                };
                args[..2].copy_from_slice(&[period, metric]);
                (29.0, 0.0)
            }
            Self::Sar { acceleration, maximum } => {
                if [acceleration, maximum].into_iter().any(|x| !x.is_finite() || x < 0.0) {
                    return Err(VolasError::Value("invalid SAR acceleration".into()));
                }
                real_args[0] = maximum;
                (30.0, acceleration)
            }
            Self::SarExt { start_value, offset_on_reverse, long, short } => {
                real_args[0] = offset_on_reverse;
                real_args[1..4].copy_from_slice(&long);
                real_args[4..].copy_from_slice(&short);
                if !start_value.is_finite() || real_args.into_iter().any(|x| !x.is_finite() || x < 0.0) {
                    return Err(VolasError::Value("invalid extended SAR parameters".into()));
                }
                (31.0, start_value)
            }
            Self::AccumulativeSwing { limit } => {
                if !limit.is_finite() {
                    return Err(VolasError::Value("invalid swing index limit".into()));
                }
                (32.0, limit)
            }
            Self::WilliamsR { period } | Self::CenterOfGravity { period } => {
                crate::resume::params::validate_period(period)?;
                args[0] = period;
                let tag = if matches!(self, Self::WilliamsR { .. }) { 33.0 } else { 34.0 };
                (tag, 0.0)
            }
            Self::HistoricalVolatility { period, annualization } => {
                crate::resume::params::validate_period(period)?;
                if !annualization.is_finite() {
                    return Err(VolasError::Value("invalid historical volatility annualization".into()));
                }
                args[0] = period;
                (35.0, annualization)
            }
            Self::LinearRegression { period, line } => {
                use crate::raw::indicators::LinregLine;
                if period < crate::LINEAR_REGRESSION_MIN_PERIOD {
                    return Err(VolasError::Value("linear regression period must be >= 2".into()));
                }
                let line = match line {
                    LinregLine::Value => 0,
                    LinregLine::Slope => 1,
                    LinregLine::Intercept => 2,
                    LinregLine::Angle => 3,
                    LinregLine::Forecast => 4,
                };
                args[..2].copy_from_slice(&[period, line]);
                (f64::from(TAG_LINEAR_REGRESSION), 0.0)
            }
            Self::ElderForce { period } => {
                crate::resume::params::validate_period(period)?;
                args[0] = period;
                (37.0, 0.0)
            }
            Self::VolumeWeightedAverage { period } | Self::DetrendedPrice { period } => {
                crate::resume::params::validate_period(period)?;
                args[0] = period;
                let tag = if matches!(self, Self::VolumeWeightedAverage { .. }) { 38.0 } else { 39.0 };
                (tag, 0.0)
            }
            Self::Directional { line, period } => {
                crate::resume::params::validate_period(period)?;
                args[..2].copy_from_slice(&[line.tag(), period]);
                (14.0, 0.0)
            }
            Self::CommodityChannel { period } => {
                crate::resume::params::validate_period(period)?;
                args[0] = period;
                (40.0, 0.0)
            }
            Self::RelativeVigor { period, signal } => {
                crate::resume::params::validate_period(period)?;
                period.checked_add(3 + 3 * usize::from(signal)).ok_or_else(capacity_error)?;
                args[..2].copy_from_slice(&[period, usize::from(signal)]);
                (41.0, 0.0)
            }
            Self::ChaikinMoneyFlow { period } | Self::VolumeRatio { period } | Self::MoneyFlowIndex { period } => {
                crate::resume::params::validate_period(period)?;
                self.rolling().and_then(Rolling::window).ok_or_else(capacity_error)?;
                args[0] = period;
                let tag = match self {
                    Self::ChaikinMoneyFlow { .. } => 42.0,
                    Self::VolumeRatio { .. } => 43.0,
                    _ => 45.0,
                };
                (tag, 0.0)
            }
            Self::Coppock { period, long, short } => {
                for value in [period, long, short] { crate::resume::params::validate_period(value)?; }
                self.rolling().and_then(Rolling::window).ok_or_else(capacity_error)?;
                args[..3].copy_from_slice(&[period, long, short]);
                (44.0, 0.0)
            }
            Self::MassIndex { period } => {
                crate::resume::params::validate_period(period)?;
                args[0] = period;
                (46.0, 0.0)
            }
            Self::Kst => (47.0, 0.0),
            Self::Tsi { long, short } => {
                crate::resume::params::validate_period(long)?;
                crate::resume::params::validate_period(short)?;
                args[..2].copy_from_slice(&[long, short]);
                (48.0, 0.0)
            }
            Self::Trix { period } => {
                crate::resume::params::validate_period(period)?;
                args[0] = period;
                (49.0, 0.0)
            }
            Self::AccelerationBand { period, upper } => {
                crate::resume::params::validate_period(period)?;
                args[..2].copy_from_slice(&[period, usize::from(upper)]);
                (50.0, 0.0)
            }
            Self::IntradayMomentum { period } | Self::EaseOfMovement { period }
            | Self::WilliamsVariableAccumulationDistribution { period } | Self::Beta { period } => {
                crate::resume::params::validate_period(period)?;
                self.rolling().and_then(Rolling::window).ok_or_else(capacity_error)?;
                args[0] = period;
                let tag = match self {
                    Self::IntradayMomentum { .. } => 51.0,
                    Self::EaseOfMovement { .. } => 52.0,
                    Self::WilliamsVariableAccumulationDistribution { .. } => 54.0,
                    _ => f64::from(TAG_BETA),
                };
                (tag, 0.0)
            }
            Self::UltimateOscillator { periods } => {
                for period in periods { crate::resume::params::validate_period(period)?; }
                self.rolling().and_then(Rolling::window).ok_or_else(capacity_error)?;
                args[..3].copy_from_slice(&periods);
                (53.0, 0.0)
            }
            Self::CumulativeVolume(kind) => {
                let (kind, fast, slow) = kind.parameters()?;
                args[..3].copy_from_slice(&[kind, fast, slow]);
                (11.0, 0.0)
            }
            Self::Increase { repeat, direction } => {
                crate::resume::params::validate_period(repeat)?;
                let dir = match direction.signum() {
                    1 => 1,
                    -1 => 2,
                    _ => 0,
                };
                args[..2].copy_from_slice(&[repeat, dir]);
                (56.0, 0.0)
            }
            Self::TtmSqueeze { period, bb_mult, kc_mult, on } => {
                crate::resume::params::validate_period(period)?;
                if !on {
                    crate::raw::indicators::group_b::validate_momentum_period(period)?;
                }
                if !bb_mult.is_finite() || !kc_mult.is_finite() {
                    return Err(VolasError::Value("indicator parameters must be finite".into()));
                }
                let [low, high] = volas_numeric::state_words::split_u64(kc_mult.to_bits());
                args[..4].copy_from_slice(&[period, usize::from(on), low as usize, high as usize]);
                (57.0, bb_mult)
            }
        };
        words[4] = tag;
        words[5] = real;
        for (arg, pair) in args.into_iter().zip(words[6..].chunks_exact_mut(2)) {
            write_integer(arg, pair);
        }
        if matches!(self, Self::Sar { .. } | Self::SarExt { .. }) {
            words[6..13].copy_from_slice(&real_args);
        }
        Ok(words)
    }

    pub(super) fn prefix_body_sizes(&self, rows: usize) -> Result<(usize, u128)> {
        if matches!(self, Self::TtmSqueeze { .. }) {
            Ok((0, 0))
        } else if let Some(width) = Activity::width(self) {
            Ok((width, 0))
        } else if let Some(spec) = PipelineSpec::of(self) {
            spec.sizes(rows)
        } else if let Self::Directional { line, period } = *self {
            Direction::sizes(line, period, rows)
        } else if let Some(spec) = self.window() {
            let spec = spec.for_prefix(rows);
            Ok((spec.word_len(self.composition())?, spec.live_bytes(self.composition())))
        } else if let Some(codec) = self.volatility() {
            Ok((VolatilityActivity::word_len(codec, rows)?, VolatilityActivity::peak_bytes(codec, rows)))
        } else {
            self.stage_specs().ok_or_else(invalid_state)?.sizes(rows)
        }
    }

    pub(super) fn sizes(&self) -> Result<(usize, u128)> {
        if self.smoothing().is_some() {
            return Ok((smoothing::WORDS, 0));
        }
        let (words, bytes) = self.prefix_body_sizes(usize::MAX)?;
        let words = words.checked_add(HEADER).ok_or_else(capacity_error)?;
        if words > isize::MAX as usize / size_of::<f64>() { return Err(capacity_error()); }
        Ok((words, bytes))
    }
}
