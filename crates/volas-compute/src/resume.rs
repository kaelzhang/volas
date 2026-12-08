//! Typed indicator activity and the current mathematical checkpoint format.

use std::ops::Range;

use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Clock, Column, IndicatorOptions, MemoryBudget, NanPolicy, Reduction, Result, Scalar, Validity, VolasError};

use crate::column_kernel::average::Stage;
use crate::missing::{KernelClock, validate_inputs};
use crate::pass::{KernelPass, KernelPoints};
use crate::raw::indicators::{BollLine, CumulativeVolume, DirectionalLine, DirectionalStage, FiniteComposition, GainLossActivity, GainLossCodec, HilbertActivity, HilbertLine, KdjLine, MaStage, RecursivePpo, VolatilityCodec};
use crate::raw::smoothing::SmoothingCodec;

pub(crate) mod activity;
mod borrowed;
mod classic;
mod direction;
pub(crate) mod exact_average;
mod pipeline;
mod ring;
mod stochastic_momentum;
mod volatility;
pub use ring::write_ring_state;
use activity::{Activity, RowInput};
use borrowed::classify;
use direction::Direction;
use classic::Streak;
use ring::{Window, WindowKind, WindowSpec};
use pipeline::{Pipeline, PipelineSpec, Projection};
use volatility::VolatilityActivity;
use stochastic_momentum::Momentum;

#[derive(Clone)]
pub enum IndicatorKernel {
    Smoothing(SmoothingCodec),
    Volatility(VolatilityCodec),
    MovingAverage(MaStage),
    Bollinger { period: usize, times: f64, line: BollLine },
    WindowReduction { period: usize, reduction: Reduction },
    FiniteComposition(FiniteComposition),
    RecursivePpo(RecursivePpo),
    Mavp { min_period: usize, max_period: usize, matype: usize },
    GainLoss(GainLossCodec),
    Directional { line: DirectionalLine, period: usize },
    Hilbert { line: HilbertLine, second: bool },
    CumulativeVolume(CumulativeVolume),
    MovingAverageDifference { fast: MaStage, slow: MaStage, signal: Option<MaStage>, histogram: bool },
    Stochastic { period: usize, stages: [Option<MaStage>; 2], rsi_period: Option<usize> },
    StochasticMomentum { period: usize, smoothing: usize, signal: Option<usize> },
    Tillson { period: usize, vfactor: f64 },
    TrueRange,
    Macd { fast: usize, slow: usize, signal: Option<usize>, histogram: bool },
    AveragePrice,
    MedianPrice,
    TypicalPrice,
    WeightedClosePrice,
    BalanceOfPower,
    Kdj { period_rsv: usize, period_k: usize, period_d: usize, init: f64, line: KdjLine },
    ConnorsRsi { rsi_len: usize, streak_len: usize, rank_len: usize },
    ExtremeIndex { period: usize, maximum: bool },
    Correlation { period: usize },
    StandardDeviation { period: usize, multiplier: f64 },
    LaggedMomentum { period: usize, metric: crate::raw::indicators::Momentum },
    Sar { acceleration: f64, maximum: f64 },
    SarExt { start_value: f64, offset_on_reverse: f64, long: [f64; 3], short: [f64; 3] },
    AccumulativeSwing { limit: f64 },
    WilliamsR { period: usize },
    CenterOfGravity { period: usize },
    HistoricalVolatility { period: usize, annualization: f64 },
    LinearRegression { period: usize, line: crate::raw::indicators::LinregLine },
    ElderForce { period: usize },
    VolumeWeightedAverage { period: usize },
    DetrendedPrice { period: usize },
}

pub struct IndicatorCodec {
    kernel: IndicatorKernel,
    options: IndicatorOptions,
    binding: [f64; BINDING],
}

pub struct IndicatorState {
    // The state owns its configuration so single-operand callers can advance it directly.
    kernel: IndicatorKernel,
    options: IndicatorOptions,
    binding: [f64; BINDING],
    cursor: IndicatorCursor,
    body: Body,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndicatorCursor {
    pub history_start: usize,
    pub next_row: usize,
    pub last_observation: Option<usize>,
}

const MAMA_STAGE: HilbertLine = HilbertLine::Mama { fast_limit: 0.5, slow_limit: 0.05 };

const SCHEMA: f64 = 764_542.0;
const BINDING: usize = 24;
const HEADER: usize = BINDING + 7;

#[derive(Clone, Copy)]
enum StageSpec {
    Smooth { codec: SmoothingCodec, kind: usize, stages: usize },
    Mama,
    Initialized { period: usize, init: f64 },
    Streak,
    GainLoss(GainLossCodec),
    Momentum(usize),
    Window(WindowSpec),
}

enum Body {
    Stage(StageState),
    Window(Window),
    Volatility(VolatilityActivity),
    Activity(Activity),
    Direction(Direction),
    Pipeline(Pipeline),
    Bank { stages: Vec<StageState>, candidates: Vec<pipeline::Update> },
}

enum StageState {
    Smooth([Stage; 6]),
    Mama(HilbertActivity),
    Initialized(Stage),
    Streak(Streak),
    GainLoss(GainLossActivity),
    Momentum(Momentum),
    Window(Window),
}

pub(crate) fn invalid_state() -> VolasError {
    VolasError::Value("invalid indicator state".into())
}

fn capacity_error() -> VolasError {
    VolasError::Memory("indicator state capacity overflows".into())
}

pub(super) fn zero(words: &[f64]) -> bool {
    words.iter().all(|word| word.to_bits() == 0)
}

pub(super) fn write_integer(value: usize, words: &mut [f64]) {
    let value = value as u64;
    words.copy_from_slice(&[f64::from(value as u32), f64::from((value >> 32) as u32)]);
}

pub(super) fn read_u32(word: f64) -> Option<u32> {
    let value = word as u32;
    (f64::from(value).to_bits() == word.to_bits()).then_some(value)
}

pub(super) fn read_integer(words: &[f64]) -> Option<usize> {
    let lo = u64::from(read_u32(words[0])?);
    let hi = u64::from(read_u32(words[1])?);
    usize::try_from(lo | hi << 32).ok()
}

pub(super) fn write_optional_row(row: Option<usize>, words: &mut [f64]) {
    words[0] = if row.is_some() { 1.0 } else { 0.0 };
    write_integer(row.unwrap_or(0), &mut words[1..]);
}

pub(super) fn read_optional_row(words: &[f64]) -> Option<Option<usize>> {
    let row = read_integer(&words[1..])?;
    match read_u32(words[0])? {
        0 if row == 0 => Some(None),
        1 => Some(Some(row)),
        _ => None,
    }
}

fn clock_word(clock: Clock) -> f64 {
    match clock { Clock::Observations => 0.0, Clock::Positions => 1.0 }
}

fn read_position(word: f64) -> Option<usize> {
    // The core ring's position track uses canonical, exactly representable positions.
    crate::decode_state_count(word).filter(|&n| (n as f64).to_bits() == word.to_bits())
}

impl IndicatorCursor {
    fn new(history_start: usize) -> Self {
        Self { history_start, next_row: history_start, last_observation: None }
    }

    fn candidate(self, absolute: usize, observed: bool) -> Result<Self> {
        if absolute < self.next_row {
            return Err(VolasError::Value("indicator rows must advance".into()));
        }
        let next_row = absolute.checked_add(1).ok_or_else(invalid_state)?;
        let last_observation = if observed { Some(absolute) } else { self.last_observation };
        Ok(Self { next_row, last_observation, ..self })
    }

    pub(crate) fn range(self) -> Range<usize> { self.history_start..self.next_row }

    fn write(self, words: &mut [f64]) {
        write_integer(self.history_start, &mut words[..2]);
        write_integer(self.next_row, &mut words[2..4]);
        write_optional_row(self.last_observation, &mut words[4..7]);
    }

    fn read(words: &[f64]) -> Option<Self> {
        let history_start = read_integer(&words[..2])?;
        let next_row = read_integer(&words[2..4])?;
        let last_observation = read_optional_row(&words[4..7])?;
        let cursor = Self { history_start, next_row, last_observation };
        (history_start <= next_row
            && last_observation.is_none_or(|row| cursor.range().contains(&row))).then_some(cursor)
    }
}

/// A fixed-width, indexable view over the sole checkpoint representation.
#[derive(Clone, Copy)]
pub(crate) struct Words<'a> {
    at: &'a dyn Fn(usize) -> f64,
    start: usize,
    pub(crate) len: usize,
}

impl Words<'_> {
    pub(crate) fn get(self, at: usize) -> f64 { (self.at)(self.start + at) }

    pub(crate) fn sub(self, start: usize, len: usize) -> Self {
        debug_assert!(start <= self.len && len <= self.len - start);
        Self { start: self.start + start, len, ..self }
    }

    pub(crate) fn array<const N: usize>(self, start: usize) -> [f64; N] {
        std::array::from_fn(|i| self.get(start + i))
    }

    pub(crate) fn is_zero(self) -> bool {
        (0..self.len).all(|i| self.get(i).to_bits() == 0)
    }

    pub(crate) fn copy(self, out: &mut [f64]) {
        for (i, word) in out.iter_mut().enumerate() { *word = self.get(i); }
    }
}

impl IndicatorKernel {
    fn inputs(&self) -> usize {
        match self {
            Self::Volatility(_) | Self::Stochastic { rsi_period: None, .. } | Self::StochasticMomentum { .. } => 3,
            Self::CumulativeVolume(kind) => kind.inputs(),
            Self::Kdj { .. } | Self::WilliamsR { .. } | Self::TrueRange | Self::TypicalPrice | Self::WeightedClosePrice => 3,
            Self::MedianPrice | Self::Correlation { .. } | Self::VolumeWeightedAverage { .. } | Self::ElderForce { .. } | Self::Sar { .. } | Self::SarExt { .. } => 2,
            Self::AveragePrice | Self::BalanceOfPower | Self::AccumulativeSwing { .. } => 4,
            Self::Directional { line, .. } => if line.movement() { 2 } else { 3 },
            Self::Mavp { .. } => 2,
            Self::WindowReduction { reduction, .. } => {
                1 + usize::from(matches!(reduction, Reduction::Cov { .. } | Reduction::Corr))
            }
            Self::FiniteComposition(composition) => composition.inputs(),
            _ => 1,
        }
    }

    fn window(&self) -> Option<WindowSpec> {
        match self {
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

    fn stage_specs(&self) -> Option<StageSpecs> {
        match *self {
            Self::Smoothing(codec) => Some(StageSpecs::One(StageSpec::Smooth { codec, kind: 1, stages: 1 })),
            Self::MovingAverage(stage) => Some(StageSpecs::One(StageSpec::ma(stage))),
            Self::RecursivePpo(ppo) => Some(StageSpecs::Ppo(ppo.stages().0)),
            Self::Mavp { min_period, max_period, matype } => Some(StageSpecs::Mavp { min_period, max_period, matype }),
            _ => None,
        }
    }

    fn clock(&self, options: IndicatorOptions) -> Clock {
        self.window().map_or_else(|| {
            if let Self::Mavp { min_period, matype, .. } = *self {
                if matches!(matype, 0 | 2 | 5) || (min_period == 1 && matches!(self, Self::Mavp { max_period: 1, .. })) {
                    return options.window_clock;
                }
            }
            options.recursive_clock
        }, |spec| if matches!(spec.kind, WindowKind::Kama) { options.recursive_clock } else { options.window_clock })
    }

    fn dense_smoothing(&self) -> Option<SmoothingCodec> {
        match *self {
            Self::Smoothing(codec) => Some(codec),
            Self::MovingAverage(stage) => {
                let (period, kind) = stage.parameters();
                (kind == 1).then(|| SmoothingCodec::ema(period))
            }
            _ => None,
        }
    }

    fn composition(&self) -> Option<&FiniteComposition> {
        match self { Self::FiniteComposition(composition) => Some(composition), _ => None }
    }

    fn configuration(&self, options: IndicatorOptions) -> Result<[f64; BINDING]> {
        if options.recursive_clock == Clock::Positions
            && matches!(self, Self::Sar { .. } | Self::SarExt { .. } | Self::AccumulativeSwing { .. } | Self::ElderForce { .. })
        {
            return Err(VolasError::Value("indicator does not support the recursive position clock".into()));
        }
        let mut words = [0.0; BINDING];
        words[0] = SCHEMA;
        words[1] = match options.nan_policy {
            NanPolicy::Propagate => 0.0, NanPolicy::Omit => 1.0, NanPolicy::Raise => 2.0,
        };
        words[2] = clock_word(options.recursive_clock);
        words[3] = clock_word(options.window_clock);
        let mut args = [0; 9];
        let mut real_args = [0.0; 7];
        let (tag, real) = match *self {
            Self::Smoothing(codec) => {
                let (rule, period) = codec.parameters();
                crate::column_kernel::period(period)?;
                args[..2].copy_from_slice(&[usize::from(rule), period]);
                (1.0, 0.0)
            }
            Self::Volatility(codec) => {
                let (kind, atr, ema, mult) = codec.parameters().ok_or_else(invalid_state)?;
                args[..3].copy_from_slice(&[kind, atr, ema]);
                (2.0, mult)
            }
            Self::MovingAverage(stage) => {
                let (period, matype) = stage.parameters();
                crate::column_kernel::period(period)?;
                args[..2].copy_from_slice(&[period, matype]);
                (3.0, 0.0)
            }
            Self::Bollinger { period, times, line } => {
                crate::column_kernel::period(period)?;
                if !times.is_finite() { return Err(VolasError::Value("invalid Bollinger multiplier".into())); }
                args[0] = period;
                args[1] = match line { BollLine::Upper => 0, BollLine::Lower => 1, BollLine::Width => 2 };
                (4.0, times)
            }
            Self::WindowReduction { period, reduction } => {
                crate::column_kernel::period(period)?;
                let (operation, parameter) = ring::reduction_parameters(reduction).ok_or_else(|| {
                    VolasError::Value("unsupported indicator window reduction".into())
                })?;
                args[..3].copy_from_slice(&[period, operation, parameter]);
                (5.0, 0.0)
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
                if min_period == 0 || max_period < min_period || matype > 8 {
                    return Err(VolasError::Value("invalid MAVP period bounds or moving average type".into()));
                }
                args[..3].copy_from_slice(&[min_period, max_period, matype]);
                (8.0, 0.0)
            }
            Self::GainLoss(codec) => {
                let (period, cmo) = codec.parameters();
                crate::column_kernel::period(period)?;
                args[..2].copy_from_slice(&[period, usize::from(cmo)]);
                (9.0, 0.0)
            }
            Self::Hilbert { line, second } => {
                let (kind, [fast, slow]) = line.parameters()?;
                if second && !line.has_pair() {
                    return Err(VolasError::Value("Hilbert projection has one line".into()));
                }
                let bits = slow.to_bits();
                args[..4].copy_from_slice(&[kind, usize::from(second), bits as u32 as usize, (bits >> 32) as usize]);
                (10.0, fast)
            }
            Self::MovingAverageDifference { fast, slow, signal, histogram } => {
                let (fast_period, fast_kind) = fast.parameters();
                let (slow_period, slow_kind) = slow.parameters();
                let (signal_period, signal_kind) = signal.map_or((0, 0), MaStage::parameters);
                for period in [fast_period, slow_period] { crate::column_kernel::period(period)?; }
                if histogram && signal.is_none() || signal.is_some() && signal_period == 0 { return Err(invalid_state()); }
                args[..7].copy_from_slice(&[fast_period, fast_kind, slow_period, slow_kind,
                    signal_period, signal_kind, usize::from(histogram)]);
                (12.0, 0.0)
            }
            Self::Stochastic { period, stages, rsi_period } => {
                crate::column_kernel::period(period)?;
                if stages[0].is_none() && stages[1].is_some() { return Err(invalid_state()); }
                args[0] = period;
                args[1] = usize::from(rsi_period.is_some());
                args[2] = rsi_period.unwrap_or(0);
                args[3] = stages.iter().flatten().count();
                for (i, stage) in stages.into_iter().flatten().enumerate() {
                    let (period, kind) = stage.parameters();
                    crate::column_kernel::period(period)?;
                    args[4 + i * 2..6 + i * 2].copy_from_slice(&[period, kind]);
                }
                (13.0, 0.0)
            }
            Self::StochasticMomentum { period, smoothing, signal } => {
                for period in [Some(period), Some(smoothing), signal].into_iter().flatten() {
                    crate::column_kernel::period(period)?;
                }
                args[..3].copy_from_slice(&[period, smoothing, signal.unwrap_or(0)]);
                (15.0, 0.0)
            }
            Self::Tillson { period, vfactor } => {
                crate::column_kernel::period(period)?;
                if !vfactor.is_finite() { return Err(VolasError::Value("indicator parameters must be finite".into())); }
                args[0] = period;
                (16.0, vfactor)
            }
            Self::TrueRange => (17.0, 0.0),
            Self::Macd { fast, slow, signal, histogram } => {
                for period in [Some(fast), Some(slow), signal].into_iter().flatten() {
                    crate::column_kernel::period(period)?;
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
                    crate::column_kernel::period(period)?;
                }
                if !init.is_finite() { return Err(VolasError::Value("invalid KDJ seed".into())); }
                let line = match line { KdjLine::K => 0, KdjLine::D => 1, KdjLine::J => 2 };
                args[..4].copy_from_slice(&[period_rsv, period_k, period_d, line]);
                (24.0, init)
            }
            Self::ConnorsRsi { rsi_len, streak_len, rank_len } => {
                for period in [rsi_len, streak_len, rank_len] {
                    crate::column_kernel::period(period)?;
                }
                rank_len.checked_add(2).ok_or_else(capacity_error)?;
                args[..3].copy_from_slice(&[rsi_len, streak_len, rank_len]);
                (25.0, 0.0)
            }
            Self::ExtremeIndex { period, maximum } => {
                crate::column_kernel::period(period)?;
                args[..2].copy_from_slice(&[period, usize::from(maximum)]);
                (26.0, 0.0)
            }
            Self::Correlation { period } => {
                crate::column_kernel::period(period)?;
                args[0] = period;
                (27.0, 0.0)
            }
            Self::StandardDeviation { period, multiplier } => {
                crate::column_kernel::period(period)?;
                if !multiplier.is_finite() {
                    return Err(VolasError::Value("invalid standard deviation multiplier".into()));
                }
                args[0] = period;
                (28.0, multiplier)
            }
            Self::LaggedMomentum { period, metric } => {
                crate::column_kernel::period(period)?;
                period.checked_add(1).ok_or_else(capacity_error)?;
                let metric = match metric {
                    crate::raw::indicators::Momentum::Mom => 0,
                    crate::raw::indicators::Momentum::Roc => 1,
                    crate::raw::indicators::Momentum::Rocp => 2,
                    crate::raw::indicators::Momentum::Rocr => 3,
                    crate::raw::indicators::Momentum::Rocr100 => 4,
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
                crate::column_kernel::period(period)?;
                args[0] = period;
                let tag = if matches!(self, Self::WilliamsR { .. }) { 33.0 } else { 34.0 };
                (tag, 0.0)
            }
            Self::HistoricalVolatility { period, annualization } => {
                crate::column_kernel::period(period)?;
                if !annualization.is_finite() {
                    return Err(VolasError::Value("invalid historical volatility annualization".into()));
                }
                args[0] = period;
                (35.0, annualization)
            }
            Self::LinearRegression { period, line } => {
                use crate::raw::indicators::LinregLine;
                crate::column_kernel::period(period)?;
                let line = match line {
                    LinregLine::Value => 0,
                    LinregLine::Slope => 1,
                    LinregLine::Intercept => 2,
                    LinregLine::Angle => 3,
                    LinregLine::Forecast => 4,
                };
                args[..2].copy_from_slice(&[period, line]);
                (36.0, 0.0)
            }
            Self::ElderForce { period } => {
                crate::column_kernel::period(period)?;
                args[0] = period;
                (37.0, 0.0)
            }
            Self::VolumeWeightedAverage { period } | Self::DetrendedPrice { period } => {
                crate::column_kernel::period(period)?;
                args[0] = period;
                let tag = if matches!(self, Self::VolumeWeightedAverage { .. }) { 38.0 } else { 39.0 };
                (tag, 0.0)
            }
            Self::Directional { line, period } => {
                crate::column_kernel::period(period)?;
                args[..2].copy_from_slice(&[line.tag(), period]);
                (14.0, 0.0)
            }
            Self::CumulativeVolume(kind) => {
                let (kind, fast, slow) = kind.parameters()?;
                args[..3].copy_from_slice(&[kind, fast, slow]);
                (11.0, 0.0)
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

    fn sizes(&self) -> Result<(usize, u128)> {
        let (words, bytes) = if let Some(width) = Activity::width(self) {
            (width, 0)
        } else if let Some(spec) = PipelineSpec::of(self) {
            spec.sizes()?
        } else if let Self::Directional { line, period } = *self {
            Direction::sizes(line, period)?
        } else if let Some(spec) = self.window() {
            (spec.word_len(self.composition())?, spec.live_bytes(self.composition()))
        } else if let Self::Volatility(codec) = *self {
            (VolatilityActivity::word_len(codec)?, VolatilityActivity::live_bytes(codec))
        } else {
            self.stage_specs().ok_or_else(invalid_state)?.sizes()?
        };
        let words = words.checked_add(HEADER).ok_or_else(capacity_error)?;
        if words > isize::MAX as usize / size_of::<f64>() { return Err(capacity_error()); }
        Ok((words, bytes))
    }
}

impl IndicatorCodec {
    pub fn new(kernel: IndicatorKernel, options: IndicatorOptions) -> Result<Self> {
        let binding = kernel.configuration(options)?;
        Ok(Self { kernel, options, binding })
    }

    pub fn start(&self, history_start: usize, workspace: &AdmittedWorkspace) -> Result<IndicatorState> {
        workspace.check(1, self.peak_state_bytes()?)?;
        let body = self.start_body(workspace)?;
        Ok(self.assemble(IndicatorCursor::new(history_start), body))
    }

    fn assemble(&self, cursor: IndicatorCursor, body: Body) -> IndicatorState {
        IndicatorState { kernel: self.kernel.clone(), options: self.options, binding: self.binding, cursor, body }
    }

    fn start_body(&self, workspace: &AdmittedWorkspace) -> Result<Body> {
        if let Some(activity) = Activity::new(&self.kernel) {
            return Ok(Body::Activity(activity));
        }
        if let Some(spec) = PipelineSpec::of(&self.kernel) {
            return Ok(Body::Pipeline(Pipeline::start(spec, workspace)?));
        }
        if let IndicatorKernel::Directional { line, period } = self.kernel {
            return Ok(Body::Direction(Direction::new(line, period, workspace)?));
        }
        if let Some(spec) = self.kernel.window() {
            return Ok(Body::Window(Window::new(spec, self.kernel.composition(), workspace)?));
        }
        if let IndicatorKernel::Volatility(codec) = self.kernel {
            return Ok(Body::Volatility(VolatilityActivity::new(codec, workspace)?));
        }
        let specs = self.kernel.stage_specs().ok_or_else(invalid_state)?;
        if let StageSpecs::One(spec) = specs { return Ok(Body::Stage(spec.start(workspace)?)); }
        let mut stages = workspace.alloc_vec(specs.len(), 0)?;
        let resident = stages.capacity() as u128 * size_of::<StageState>() as u128;
        let candidates = workspace.alloc_vec(specs.len(), resident)?;
        let resident = resident + candidates.capacity() as u128 * size_of::<pipeline::Update>() as u128;
        let workspace = workspace.with_resident(resident);
        for index in 0..specs.len() { stages.push(specs.at(index).start(&workspace)?); }
        Ok(Body::Bank { stages, candidates })
    }

    pub fn capture(&self, inputs: &[&Column], origin: usize, rows: Range<usize>,
        workspace: &AdmittedWorkspace) -> Result<IndicatorState> {
        self.validate_inputs(inputs, origin, &rows)?;
        let mut state = self.start(origin + rows.start, workspace)?;
        for row in rows {
            state.step_columns(inputs, origin, row, workspace)?;
        }
        Ok(state)
    }

    pub fn capture_pass(&self, inputs: &[&Column], origin: usize, rows: Range<usize>,
        marks: &[usize], workspace: &AdmittedWorkspace) -> Result<KernelPass> {
        self.validate_inputs(inputs, origin, &rows)?;
        if marks.windows(2).any(|w| w[0] >= w[1])
            || marks.iter().any(|&mark| mark <= rows.start || mark > rows.end)
        {
            return Err(VolasError::Value("invalid indicator capture marks".into()));
        }
        let width = self.max_state_words()?;
        let state_bytes = self.peak_state_bytes()?;
        let points_bytes = KernelPoints::uniform_capture_bytes(marks.len(), width).1;
        let output_bytes = output_bytes(rows.len());
        let terminals = 2 * width as u128 * size_of::<f64>() as u128;
        workspace.check(rows.len(), state_bytes + points_bytes + output_bytes + terminals)?;
        let mut state = self.start(origin + rows.start, workspace)?;
        let mut points = KernelPoints::try_with_uniform_workspace(
            marks.len(), width, Some(workspace.with_resident(state_bytes + output_bytes + terminals)),
        )?;
        let mut after = workspace.alloc_vec(width, state_bytes + points_bytes + output_bytes)?;
        let mut before = workspace.alloc_vec(width, state_bytes + points_bytes + output_bytes + after.capacity() as u128 * 8)?;
        let mut values = workspace.alloc_vec(rows.len(), state_bytes + points_bytes + terminals)?;
        let mut flags = workspace.alloc_vec(rows.len(), state_bytes + points_bytes + terminals + values.capacity() as u128 * 8)?;
        let mut marks = marks.iter().copied().peekable();
        let end = rows.end;
        write_vec(&state, &mut before);
        for row in rows {
            if row + 1 == end { write_vec(&state, &mut before); }
            let value = state.step_columns(inputs, origin, row, workspace)?;
            values.push(value.unwrap_or_default());
            flags.push(value.is_some());
            if marks.next_if_eq(&(row + 1)).is_some() {
                points.try_capture(origin + row + 1, width, |words| {
                    let start = words.len();
                    words.resize(start + width, 0.0);
                    state.write(&mut words[start..]);
                })?;
            }
        }
        write_vec(&state, &mut after);
        let validity = Validity::from_valid_iter(values.len(), flags)?;
        Ok(KernelPass { values: Column::f64_with(values, validity)?, after, before, points })
    }

    pub fn column(&self, inputs: &[&Column], origin: usize, budget: &mut MemoryBudget) -> Result<Column> {
        let len = inputs.first().map_or(0, |input| input.len());
        self.validate_inputs(inputs, origin, &(0..len))?;
        if len == 0 { return Ok(Column::f64(vec![])); }
        if let Some(codec) = self.kernel.dense_smoothing() {
            let column = inputs[0];
            if let Some(data) = column.as_f64() {
                let period = codec.parameters().1;
                if !column.validity().has_nulls() && column.input_fact_with_floor() == volas_core::missing::InputFact::WithinBand
                    && dense_seed_admitted(data, period) {
                    return crate::column_kernel::admit(len, 1, 0, budget, |_, admitted, slot| {
                        let mut values = admitted.alloc_repeat(slot, 0.0, len)?;
                        codec.dense_values(data, &mut values);
                        let validity = admitted.alloc_validity_with_missing_prefix(slot, len, period - 1)?;
                        Column::f64_with(values, validity)
                    });
                }
            }
        }
        if crate::column_kernel::is_dense_float(inputs[0]) {
            if let Some(column) = self.contiguous_column(inputs, origin, budget)? {
                return Ok(column);
            }
        }
        let mut admitted_output = false;
        let result = crate::column_kernel::admit(len, 1, self.peak_state_bytes()?, budget, |workspace, admitted, slot| {
            admitted_output = true;
            let mut state = self.start(origin, workspace)?;
            let mut values = admitted.alloc_vec(slot, len)?;
            let mut validity = admitted.alloc_validity_builder(slot, len)?;
            for row in 0..len {
                let value = state.step_columns(inputs, origin, row, workspace)?;
                values.push(value.unwrap_or_default());
                validity.extend([value.is_some()]);
            }
            Column::f64_with(values, validity.finish())
        });
        if !admitted_output && self.options.nan_policy == NanPolicy::Raise && matches!(&result, Err(VolasError::Memory(_))) {
            // A failed reservation has no value pass. Check stage-local input
            // errors before returning the budget error.
            self.validate_unadmitted_activity(inputs, origin, 0..len)?;
        }
        result
    }

    fn validate_unadmitted_activity(&self, inputs: &[&Column], origin: usize, rows: Range<usize>) -> Result<()> {
        if let IndicatorKernel::Directional { line, period } = self.kernel {
            let mut stage = DirectionalStage::new(line, period);
            for row in rows {
                stage.advance(origin + row, RowInput::Columns { inputs, row }, self.options)
                    .map_err(|error| crate::missing::input_error_at_row(error, origin + row))?;
            }
        } else if matches!(self.kernel, IndicatorKernel::CumulativeVolume(_) | IndicatorKernel::Tillson { .. } | IndicatorKernel::TrueRange | IndicatorKernel::AccumulativeSwing { .. } | IndicatorKernel::ElderForce { .. })
            || matches!(self.kernel, IndicatorKernel::Volatility(codec) if codec.channel())
        {
            let mut activity = Activity::new(&self.kernel).expect("stage-local activity");
            let mut cursor = IndicatorCursor::new(origin + rows.start);
            for row in rows {
                let absolute = origin + row;
                let (observed, _) = activity.advance(&self.kernel, cursor, absolute,
                    RowInput::Columns { inputs, row }, self.options, None)
                    .map_err(|error| crate::missing::input_error_at_row(error, absolute))?;
                cursor = cursor.candidate(absolute, observed)?;
            }
        }
        Ok(())
    }

    fn contiguous_column(
        &self, inputs: &[&Column], origin: usize, budget: &mut MemoryBudget,
    ) -> Result<Option<Column>> {
        use crate::column_kernel::{contiguous_input, contiguous_input_bytes, dense_output, is_dense_float};
        use crate::raw::indicators as raw;
        let source = inputs[0];
        let len = source.len();
        let line_bytes = len as u128 * size_of::<f64>() as u128;
        let source_bytes = contiguous_input_bytes(source);
        match &self.kernel {
            IndicatorKernel::WindowReduction { period, reduction: Reduction::Sum } if source.as_f64().is_some() && source.input_fact().is_bounded() => {
                dense_output(len, period - 1, line_bytes, budget, |_| {
                    Ok(raw::sum(source.as_f64().expect("dense F64 input"), *period, origin))
                }).map(Some)
            }
            IndicatorKernel::MovingAverage(stage) => {
                let (period, kind) = stage.parameters();
                dense_output(len, stage.lookback(), source_bytes + stage.contiguous_bytes(len), budget, |workspace| {
                    let data = contiguous_input(source, workspace, 0)?;
                    Ok(raw::generic_ma(&data, period, kind, origin))
                }).map(Some)
            }
            IndicatorKernel::Bollinger { period, times, line } => {
                dense_output(len, period - 1, source_bytes + line_bytes, budget, |workspace| {
                    let data = contiguous_input(source, workspace, 0)?;
                    crate::pass::ValueSink::run(Some(workspace.with_resident(source_bytes)), |sink| {
                        Ok(raw::boll_band_pass(&data, *period, *times, *line, origin, sink))
                    })
                }).map(Some)
            }
            IndicatorKernel::FiniteComposition(composition) => {
                use std::borrow::Cow;
                if inputs.iter().any(|input| !is_dense_float(input)) { return Ok(None); }
                let staging: u128 = inputs.iter().map(|input| contiguous_input_bytes(input)).sum();
                dense_output(len, composition.lookback(), staging + line_bytes, budget, |workspace| {
                    let mut operands: [Cow<'_, [f64]>; 8] = std::array::from_fn(|_| Cow::Borrowed(&[] as &[f64]));
                    let mut live = 0;
                    for (destination, input) in operands.iter_mut().zip(inputs) {
                        *destination = contiguous_input(input, workspace, live)?;
                        live += contiguous_input_bytes(input);
                    }
                    crate::pass::ValueSink::run(Some(workspace.with_resident(live)), |sink| {
                        Ok(composition.series(len, |slot, row| Some(operands[slot][row]), sink))
                    })
                }).map(Some)
            }
            IndicatorKernel::MovingAverageDifference { fast, slow, signal, histogram } => {
                if let Some(signal) = signal {
                    let (fp, fm) = fast.parameters();
                    let (sp, sm) = slow.parameters();
                    let (op, om) = signal.parameters();
                    if fm == 1 && sm == 1 && om == 1 && origin == 0 {
                        let lookback = fp.max(sp).saturating_sub(1).saturating_add(op - 1);
                        return dense_output(len, lookback, source_bytes + 4 * line_bytes, budget, |workspace| {
                            let data = contiguous_input(source, workspace, 0)?;
                            Ok(if *histogram { raw::macd_histogram(&data, fp, sp, op) }
                                else { raw::macd_signal(&data, fp, sp, op) })
                        }).map(Some);
                    }
                }
                if let Some(composition) = FiniteComposition::difference(*fast, *slow, *signal, *histogram) {
                    return dense_output(len, composition.lookback(), source_bytes + line_bytes, budget, |workspace| {
                        let data = contiguous_input(source, workspace, 0)?;
                        crate::pass::ValueSink::run(Some(workspace.with_resident(source_bytes)), |sink| {
                            Ok(composition.series(len, |_, row| Some(data[row]), sink))
                        })
                    }).map(Some);
                }
                let lookback = fast.lookback().max(slow.lookback());
                let ready = lookback.saturating_add(signal.map_or(0, |stage| stage.lookback()));
                let signal_mean = signal.is_some_and(|stage| {
                    let (period, kind) = stage.parameters();
                    kind == 0 && period > 1
                });
                let residual_bytes = if *histogram || signal_mean {
                    len as u128 * size_of::<volas_numeric::wide::Wide>() as u128
                } else { 0 };
                let scratch = fast.contiguous_bytes(len)
                    .max(line_bytes + slow.contiguous_bytes(len))
                    .max(signal.map_or(0, |stage| line_bytes + stage.contiguous_bytes(len - lookback.min(len))))
                    + residual_bytes;
                dense_output(len, ready, source_bytes + scratch, budget, |workspace| {
                    let data = contiguous_input(source, workspace, 0)?;
                    self.contiguous_difference(&data, *fast, *slow, *signal, *histogram, origin, lookback,
                        &workspace.with_resident(source_bytes))
                }).map(Some)
            }

            IndicatorKernel::RecursivePpo(ppo) => ppo.dense_column(inputs[0], origin, budget),
            IndicatorKernel::Mavp { min_period, max_period, matype } => {
                if !is_dense_float(inputs[1]) { return Ok(None); }
                let selector_bytes = contiguous_input_bytes(inputs[1]);
                let stages = (*min_period..=*max_period).map(|period| {
                    MaStage::new(period, *matype).expect("validated moving average period bank")
                });
                let lookback = stages.clone().map(|stage| stage.lookback()).max().unwrap_or(0);
                let scratch = line_bytes + stages.clone().map(|stage| stage.contiguous_bytes(len)).max().unwrap_or(0);
                dense_output(len, lookback, source_bytes + selector_bytes + scratch, budget, |workspace| {
                    let data = contiguous_input(source, workspace, 0)?;
                    let selectors = contiguous_input(inputs[1], workspace, source_bytes)?;
                    let mut out = workspace.alloc_vec(len, source_bytes + selector_bytes)?;
                    out.resize(len, f64::NAN);
                    for stage in stages {
                        let (period, kind) = stage.parameters();
                        let selected = |row: usize| (selectors[row] as usize).clamp(*min_period, *max_period) == period;
                        if !(lookback..len).any(selected) { continue; }
                        let values = raw::generic_ma(&data, period, kind, origin);
                        for row in (lookback..len).filter(|&row| selected(row)) { out[row] = values[row]; }
                    }
                    Ok(out)
                }).map(Some)
            }
            IndicatorKernel::Tillson { period, vfactor } => {
                dense_output(len, (period - 1).saturating_mul(6), source_bytes + 2 * line_bytes, budget, |workspace| {
                    let data = contiguous_input(source, workspace, 0)?;
                    crate::pass::ValueSink::run(Some(workspace.with_resident(source_bytes)), |sink| {
                        Ok(raw::t3_admitted_pass(&data, *period, *vfactor, source.input_fact().is_bounded(), sink))
                    })
                }).map(Some)
            }
            _ => Ok(None),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn contiguous_difference(
        &self, data: &[f64], fast: MaStage, slow: MaStage, signal: Option<MaStage>, histogram: bool,
        origin: usize, lookback: usize, workspace: &AdmittedWorkspace,
    ) -> Result<Vec<f64>> {
        use crate::raw::indicators::generic_ma;
        use exact_average::{Numerator, RollingNumerator};
        let (fp, fm) = fast.parameters();
        let (sp, sm) = slow.parameters();
        let mut main = generic_ma(data, fp, fm, origin);
        let slower = generic_ma(data, sp, sm, origin);
        let mut fast_exact = RollingNumerator::new(data, fp, fm);
        let mut slow_exact = RollingNumerator::new(data, sp, sm);
        let signal_mean = signal.is_some_and(|stage| {
            let (period, kind) = stage.parameters();
            kind == 0 && period > 1
        });
        let mut residuals = if histogram || signal_mean {
            workspace.alloc_vec(data.len(), (main.capacity() + slower.capacity()) as u128 * size_of::<f64>() as u128)?
        } else {
            Vec::new()
        };
        for (row, (fast, slow)) in main.iter_mut().zip(slower).enumerate() {
            let left = fast_exact.as_mut().and_then(|state| state.advance(row));
            let right = slow_exact.as_mut().and_then(|state| state.advance(row));
            let line = Projection::average(*fast, left).difference(Projection::average(slow, right));
            *fast = line.value;
            if histogram || signal_mean { residuals.push(line.residual); }
        }
        let Some(signal) = signal else { return Ok(main); };
        let line = &main[lookback..];
        if self.options.nan_policy == NanPolicy::Raise {
            if let Some(row) = line.iter().position(|value| value.is_nan()) {
                return Err(crate::missing::input_error_at_row(
                    VolasError::Value("NaN in an indicator operand".into()), origin + lookback + row,
                ));
            }
        }
        let (period, kind) = signal.parameters();
        let mut projected = generic_ma(line, period, kind, origin + lookback);
        if signal_mean && line.iter().all(|value| value.is_finite()) {
            let mut numerator = Numerator::default();
            for (row, output) in projected.iter_mut().enumerate() {
                let residual = residuals[lookback + row];
                numerator.add_product(line[row], 1);
                numerator.add_product(residual.value(), 1);
                if row >= period {
                    numerator.add_product(-line[row - period], 1);
                    numerator.add_product(-residuals[lookback + row - period].value(), 1);
                }
                if row + 1 >= period {
                    let signal = Projection::average(numerator.mean([period, 1]), Some((numerator, [period, 1])));
                    *output = if histogram {
                        Projection::value(line[row]).with_residual(residual).difference(signal).value
                    } else {
                        signal.value
                    };
                }
            }
        } else if histogram {
            let mut exact = line.iter().all(|value| value.is_finite())
                .then(|| RollingNumerator::new(line, period, kind)).flatten();
            for (row, value) in projected.iter_mut().enumerate() {
                let signal_exact = exact.as_mut().and_then(|state| state.advance(row));
                if row >= signal.lookback() {
                    let main = Projection::value(line[row]).with_residual(residuals[lookback + row]);
                    let signal = if period == 1 { main } else { Projection::average(*value, signal_exact) };
                    *value = main.difference(signal).value;
                }
            }
        }
        main[lookback..].copy_from_slice(&projected);
        Ok(main)
    }

    fn validate_inputs(&self, inputs: &[&Column], origin: usize, rows: &Range<usize>) -> Result<()> {
        if inputs.len() != self.kernel.inputs() {
            return Err(VolasError::Shape("incorrect number of indicator operands".into()));
        }
        origin.checked_add(rows.end).ok_or_else(invalid_state)?;
        self.validate_column_inputs(inputs, rows)
            .map_err(|error| crate::missing::offset_input_error(error, origin))
    }

    fn validate_column_inputs(&self, inputs: &[&Column], rows: &Range<usize>) -> Result<()> {
        if let Some(spec) = PipelineSpec::of(&self.kernel) {
            return spec.validate_inputs(inputs, rows, self.options);
        }
        if matches!(self.kernel, IndicatorKernel::Directional { .. } | IndicatorKernel::CumulativeVolume(_)
            | IndicatorKernel::Tillson { .. } | IndicatorKernel::TrueRange | IndicatorKernel::AccumulativeSwing { .. } | IndicatorKernel::ElderForce { .. })
            || matches!(self.kernel, IndicatorKernel::Volatility(codec) if codec.channel())
        {
            // Stage-local reads validate the actual operands during the one pass.
            // Only the unpublished output and state are changed before success.
            validate_inputs(inputs, &(0..0), KernelClock::Pointwise, NanPolicy::Propagate)?;
            if rows.start > rows.end || rows.end > inputs[0].len() {
                return Err(VolasError::Shape("invalid indicator observation range".into()));
            }
            return Ok(());
        }
        if !matches!(self.kernel, IndicatorKernel::Volatility(_)) {
            return validate_inputs(inputs, rows, KernelClock::Recursive, self.options.nan_policy);
        }
        validate_inputs(inputs, &(0..0), KernelClock::Recursive, NanPolicy::Propagate)?;
        if rows.start > rows.end || rows.end > inputs[0].len() {
            return Err(VolasError::Shape("invalid volatility observation range".into()));
        }
        let close = inputs[2];
        let first = rows.clone().find(|&row| {
            close.is_valid(row)
                && !(self.options.nan_policy == NanPolicy::Omit && close.dtype().is_float() && close.get_f64(row).is_nan())
        });
        let Some(first) = first else { return Ok(()); };
        validate_inputs(&[close], &(first..first + 1), KernelClock::Recursive, self.options.nan_policy)?;
        validate_inputs(inputs, &(first + 1..rows.end), KernelClock::Recursive, self.options.nan_policy)
    }

    pub fn restore(&self, words: &[f64], workspace: &AdmittedWorkspace) -> Result<IndicatorState> {
        let at = |i| words[i];
        let reader = Words { at: &at, start: 0, len: words.len() };
        let (cursor, body) = self.inspect(reader)?;
        workspace.check(1, self.peak_state_bytes()?)?;
        let mut state = self.assemble(cursor, self.start_body(workspace)?);
        state.body.read(&self.kernel, body, cursor);
        Ok(state)
    }

    pub fn inspect_words(&self, len: usize, word_at: impl Fn(usize) -> f64) -> Result<IndicatorCursor> {
        self.inspect(Words { at: &word_at, start: 0, len }).map(|(cursor, _)| cursor)
    }

    fn inspect<'a>(&self, words: Words<'a>) -> Result<(IndicatorCursor, Words<'a>)> {
        if words.len != self.max_state_words()?
            || self.binding.iter().enumerate().any(|(i, word)| word.to_bits() != words.get(i).to_bits())
        {
            return Err(invalid_state());
        }
        let cursor = IndicatorCursor::read(&words.array::<7>(BINDING)).ok_or_else(invalid_state)?;
        let body = words.sub(HEADER, words.len - HEADER);
        let valid = if Activity::width(&self.kernel).is_some() {
            Activity::read(&self.kernel, body, cursor).is_some()
        } else if let Some(spec) = PipelineSpec::of(&self.kernel) {
            spec.inspect(body, cursor)?;
            true
        } else if let IndicatorKernel::Directional { line, period } = self.kernel {
            Direction::inspect(line, period, body, cursor)
        } else if let Some(spec) = self.kernel.window() {
            spec.inspect(body, cursor, self.kernel.composition())
        } else if let IndicatorKernel::Volatility(codec) = self.kernel {
            VolatilityActivity::inspect(codec, body, cursor)
        } else {
            let specs = self.kernel.stage_specs().ok_or_else(invalid_state)?;
            let mut offset = 0;
            let mut valid = true;
            for i in 0..specs.len() {
                let spec = specs.at(i);
                let width = spec.word_len()?;
                valid &= spec.inspect(body.sub(offset, width), cursor);
                offset += width;
            }
            valid
        };
        if !valid { return Err(invalid_state()); }
        Ok((cursor, body))
    }

    pub fn write_words(&self, state: &IndicatorState, words: &mut [f64]) -> Result<()> {
        self.require_state(state)?;
        if words.len() != state.word_len() { return Err(invalid_state()); }
        state.write(words);
        Ok(())
    }

    pub fn max_state_words(&self) -> Result<usize> { self.kernel.sizes().map(|(words, _)| words) }

    pub fn peak_state_bytes(&self) -> Result<u128> {
        self.kernel.sizes().map(|(_, bytes)| bytes + 2 * size_of::<IndicatorState>() as u128)
    }

    pub fn advance_row(&self, state: &mut IndicatorState, absolute: usize, values: &[Option<f64>],
        clock: Clock, workspace: &AdmittedWorkspace) -> Result<Option<f64>> {
        self.require_state(state)?;
        workspace.check(1, self.peak_state_bytes()?)?;
        state.step(absolute, values, clock, Some(workspace))
    }

    /// Advance from native numeric slots, validating a slot only when the kernel reads it.
    pub fn advance_scalar_row(
        &self, state: &mut IndicatorState, absolute: usize, values: &[Scalar],
        clock: Clock, workspace: &AdmittedWorkspace,
    ) -> Result<Option<f64>> {
        self.require_state(state)?;
        workspace.check(1, self.peak_state_bytes()?)?;
        state.step_input(absolute, RowInput::Scalars(values), clock, Some(workspace))
    }

    /// Advance a kernel with no rolling layout, using caller-owned checkpoint storage.
    ///
    /// The current words are read-only and any error leaves the candidate untouched.
    pub fn advance_words(&self, current: &[f64], candidate: &mut [f64], absolute: usize,
        values: &[Option<f64>], clock: Clock, workspace: &AdmittedWorkspace) -> Result<Option<f64>> {
        self.advance_input_words(current, candidate, absolute, RowInput::Values(values), clock, workspace)
    }

    /// Advance borrowed words from native numeric slots without eager float conversion.
    pub fn advance_scalar_words(
        &self, current: &[f64], candidate: &mut [f64], absolute: usize,
        values: &[Scalar], clock: Clock, workspace: &AdmittedWorkspace,
    ) -> Result<Option<f64>> {
        self.advance_input_words(current, candidate, absolute, RowInput::Scalars(values), clock, workspace)
    }

    fn advance_input_words(
        &self, current: &[f64], candidate: &mut [f64], absolute: usize,
        input: RowInput<'_>, clock: Clock, workspace: &AdmittedWorkspace,
    ) -> Result<Option<f64>> {
        input.check_width(self.kernel.inputs())?;
        if current.len() != candidate.len() || self.ring_node_count()? != 0 {
            return Err(invalid_state());
        }
        let at = |i| current[i];
        let (cursor, indexed_body) = self.inspect(Words { at: &at, start: 0, len: current.len() })?;
        if let Some(mut activity) = Activity::read(&self.kernel, indexed_body, cursor) {
            cursor.candidate(absolute, false)?;
            let mut options = self.options;
            options.recursive_clock = clock;
            let (observed, result) = activity.advance(&self.kernel, cursor, absolute, input, options, Some(workspace))?;
            let next = cursor.candidate(absolute, observed)?;
            workspace.check(1, 0)?;
            activity.write(&mut candidate[HEADER..], next);
            candidate[..BINDING].copy_from_slice(&self.binding);
            next.write(&mut candidate[BINDING..HEADER]);
            return Ok(result);
        }
        if let IndicatorKernel::Directional { line, period } = self.kernel {
            cursor.candidate(absolute, false)?;
            let mut options = self.options;
            options.recursive_clock = clock;
            let (observed, result) = Direction::advance_words(line, period, cursor, absolute, input,
                options, indexed_body, &mut candidate[HEADER..], workspace)?;
            let next = cursor.candidate(absolute, observed)?;
            candidate[..BINDING].copy_from_slice(&self.binding);
            next.write(&mut candidate[BINDING..HEADER]);
            return Ok(result);
        }
        if let Some(spec) = PipelineSpec::of(&self.kernel) {
            cursor.candidate(absolute, false)?;
            let mut options = self.options;
            options.recursive_clock = clock;
            let (observed, result) = spec.advance_words(cursor, absolute, input, options,
                &current[HEADER..], &mut candidate[HEADER..], workspace)?;
            let next = cursor.candidate(absolute, observed)?;
            candidate[..BINDING].copy_from_slice(&self.binding);
            next.write(&mut candidate[BINDING..HEADER]);
            return Ok(result);
        }
        let body = &current[HEADER..];
        let first_bar = matches!(self.kernel, IndicatorKernel::Volatility(_))
            && read_integer(&body[1..3]) == Some(0);
        let slots = self.kernel.inputs();
        let values = input.joint(slots, first_bar, self.options.nan_policy)?;
        let values = &values[..slots];
        let observed = values.iter().all(Option::is_some);
        let next_cursor = cursor.candidate(absolute, observed)?;
        let next_body = &mut candidate[HEADER..];
        let result = if let IndicatorKernel::Volatility(codec) = self.kernel {
            if observed {
                let bars = std::array::from_fn(|i| values[i].expect("joint volatility observation"));
                let elapsed = if clock == Clock::Positions {
                    cursor.last_observation.map_or(1, |row| absolute - row)
                } else { 1 };
                VolatilityActivity::advance_words(codec, body, next_body, bars, elapsed, workspace)?
            } else {
                workspace.check(1, 0)?;
                next_body.copy_from_slice(body);
                None
            }
        } else {
            let specs = self.kernel.stage_specs().ok_or_else(invalid_state)?;
            let scratch = (0..specs.len()).map(|i| specs.at(i).advance_scratch()).max().unwrap_or(0);
            workspace.check(1, scratch)?;
            let process = |destination: &mut [f64]| {
                let mut offset = 0;
                specs.advance(values, observed, |_, spec, value| {
                    let width = spec.word_len().expect("admitted stage width");
                    let words = offset..offset + width;
                    offset += width;
                    borrowed::advance_stage(spec, cursor, absolute, value, clock, self.options.nan_policy,
                        &body[words.clone()], &mut destination[words])
                })
            };
            if self.options.nan_policy == NanPolicy::Raise && specs.len() > 1 {
                let mut scratch = [0.0; 2 * HilbertActivity::MAX_WORDS];
                let words = &mut scratch[..next_body.len()];
                let result = process(words)?;
                next_body.copy_from_slice(words);
                result
            } else {
                process(next_body)?
            }
        };
        candidate[..BINDING].copy_from_slice(&self.binding);
        next_cursor.write(&mut candidate[BINDING..HEADER]);
        Ok(result)
    }

    fn require_state(&self, state: &IndicatorState) -> Result<()> {
        if self.binding.map(f64::to_bits) != state.binding.map(f64::to_bits) { return Err(invalid_state()); }
        Ok(())
    }
}

fn dense_seed_admitted(data: &[f64], period: usize) -> bool {
    if period == 1 || period > data.len() { return true; }
    let sum = data[..period].iter().sum::<f64>();
    let seed = sum / period as f64;
    seed.is_finite() && seed != 0.0 && !volas_numeric::ieee::near_decay(seed)
}

fn output_bytes(rows: usize) -> u128 {
    rows as u128 * 9 + volas_core::ValiditySpec::Bitmap { rows }.bytes() + 32 * size_of::<usize>() as u128
}

fn write_vec(state: &IndicatorState, words: &mut Vec<f64>) {
    words.resize(state.word_len(), 0.0);
    state.write(words);
}

impl IndicatorState {
    pub fn cursor(&self) -> IndicatorCursor { self.cursor }

    pub fn word_len(&self) -> usize {
        HEADER + self.body.word_len(&self.kernel)
    }

    pub fn advance(&mut self, absolute: usize, value: Option<f64>, clock: Clock) -> Result<Option<f64>> {
        self.step(absolute, &[value], clock, None)
    }

    fn step_columns(&mut self, inputs: &[&Column], origin: usize, row: usize, workspace: &AdmittedWorkspace) -> Result<Option<f64>> {
        let absolute = origin + row;
        self.step_input(absolute, RowInput::Columns { inputs, row }, self.kernel.clock(self.options), Some(workspace))
            .map_err(|error| crate::missing::input_error_at_row(error, absolute))
    }

    fn step(&mut self, absolute: usize, values: &[Option<f64>], clock: Clock, workspace: Option<&AdmittedWorkspace>) -> Result<Option<f64>> {
        self.step_input(absolute, RowInput::Values(values), clock, workspace)
    }

    fn step_input(
        &mut self, absolute: usize, input: RowInput<'_>, clock: Clock, workspace: Option<&AdmittedWorkspace>,
    ) -> Result<Option<f64>> {
        let slots = self.kernel.inputs();
        input.check_width(slots)?;
        if matches!(self.body, Body::Activity(_) | Body::Pipeline(_) | Body::Direction(_)) {
            let mut options = self.options;
            options.recursive_clock = clock;
            return self.step_activity(absolute, input, options, workspace);
        }
        let first_bar = matches!(&self.body, Body::Volatility(activity) if activity.seen == 0);
        let values = input.joint(slots, first_bar, self.options.nan_policy)?;
        let values = &values[..slots];
        let observed = values.iter().all(Option::is_some);
        let cursor = self.cursor.candidate(absolute, observed)?;
        let result = self.body.advance(&self.kernel, values, observed, absolute, clock, self.options, self.cursor)?;
        self.cursor = cursor;
        Ok(result)
    }

    fn step_activity(&mut self, absolute: usize, row: RowInput<'_>, options: IndicatorOptions, workspace: Option<&AdmittedWorkspace>) -> Result<Option<f64>> {
        self.cursor.candidate(absolute, false)?;
        let (observed, result) = match &mut self.body {
            Body::Activity(activity) => activity.advance(&self.kernel, self.cursor, absolute, row, options, workspace)?,
            Body::Direction(direction) => direction.advance(absolute, row, options)?,
            Body::Pipeline(pipeline) => {
                let spec = PipelineSpec::of(&self.kernel).expect("pipeline specification");
                pipeline.advance(spec, self.cursor, absolute, row, options)?
            }
            _ => unreachable!("stage-local operand state"),
        };
        self.cursor = self.cursor.candidate(absolute, observed)?;
        Ok(result)
    }

    fn write(&self, words: &mut [f64]) {
        words[..BINDING].copy_from_slice(&self.binding);
        self.cursor.write(&mut words[BINDING..HEADER]);
        self.body.write(&self.kernel, &mut words[HEADER..], self.cursor);
    }
}

#[derive(Clone, Copy)]
enum StageSpecs {
    One(StageSpec),
    Ppo([MaStage; 2]),
    Mavp { min_period: usize, max_period: usize, matype: usize },
}

impl StageSpecs {
    fn len(self) -> usize {
        match self {
            Self::One(_) => 1,
            Self::Ppo(_) => 2,
            Self::Mavp { min_period, max_period, .. } => max_period - min_period + 1,
        }
    }

    fn advance(self, values: &[Option<f64>], observed: bool,
        mut step: impl FnMut(usize, StageSpec, Option<f64>) -> Result<Option<Projection>>,
    ) -> Result<Option<f64>> {
        let value = if observed { values[0] } else { None };
        match self {
            Self::One(spec) => Ok(step(0, spec, value)?.map(|projection| projection.value)),
            Self::Ppo(_) => {
                let fast = step(0, self.at(0), value)?;
                let slow = step(1, self.at(1), value)?;
                Ok(fast.zip(slow).map(|(fast, slow)| fast.percentage(slow)))
            }
            Self::Mavp { min_period, max_period, .. } => {
                let selector = if observed { values[1] } else { None };
                let selected = selector.filter(|value| !value.is_nan())
                    .map_or(0, |value| (value as usize).clamp(min_period, max_period) - min_period);
                let value = if selector.is_some_and(f64::is_nan) { Some(f64::NAN) } else { value };
                let mut result = None;
                let mut ready = true;
                for index in 0..self.len() {
                    let output = step(index, self.at(index), value)?;
                    ready &= output.is_some();
                    if index == selected { result = output.map(|projection| projection.value); }
                }
                Ok((observed && ready).then_some(result).flatten())
            }
        }
    }

    fn enveloped(self) -> bool { !matches!(self, Self::One(_)) }

    fn sizes(self) -> Result<(usize, u128)> {
        let resident = if self.enveloped() {
            self.len() as u128 * (size_of::<StageState>() + size_of::<pipeline::Update>()) as u128
        } else { 0 };
        if let Self::Mavp { min_period, max_period, matype } = self {
            let count = self.len() as u128;
            // Each bank has either uniform stage widths or widths linear in
            // period, plus the finite window's packed validity track.
            let (words, bytes) = if matches!(matype, 0 | 2 | 5 | 6) {
                ring::bank_sizes(min_period, max_period, matype)?
            } else {
                let identity = usize::from(min_period == 1);
                let (first_words, first_bytes) = if identity == 1 {
                    (self.at(0).word_len()? as u128, self.at(0).live_bytes())
                } else { (0, 0) };
                let remaining = count - identity as u128;
                if remaining == 0 { return Ok((first_words as usize, resident + first_bytes)); }
                let first = self.at(identity);
                let first_width = first.word_len()? as u128;
                let first_bytes_at_period = first.live_bytes();
                let last = self.at(self.len() - 1);
                let sum = |a: u128, b: u128| {
                    remaining.checked_mul(a + b).map(|value| value / 2).ok_or_else(capacity_error)
                };
                (first_words + sum(first_width, last.word_len()? as u128)?,
                    first_bytes + sum(first_bytes_at_period, last.live_bytes())?)
            };
            return Ok((usize::try_from(words).map_err(|_| capacity_error())?, resident.checked_add(bytes).ok_or_else(capacity_error)?));
        }
        let mut words = 0usize;
        let mut bytes = resident;
        for index in 0..self.len() {
            let spec = self.at(index);
            words = words.checked_add(spec.word_len()?).ok_or_else(capacity_error)?;
            bytes += spec.live_bytes();
        }
        Ok((words, bytes))
    }

    fn at(self, index: usize) -> StageSpec {
        match self {
            Self::One(spec) => spec,
            Self::Ppo(stages) => {
                let stage = stages[index];
                if stage.parameters().0 == 1 {
                    // The other recursive leg carries any permanent NaN poison.
                    StageSpec::Window(WindowSpec::new(1, 1, WindowKind::Average(0)))
                } else {
                    StageSpec::ma(stage).bank()
                }
            }
            Self::Mavp { min_period, matype, .. } => {
                StageSpec::ma(MaStage::new(min_period + index, matype).expect("validated MAVP selector")).bank()
            }
        }
    }
}

impl StageSpec {
    fn ma(stage: MaStage) -> Self {
        let (period, kind) = stage.parameters();
        match kind {
            1 | 3 | 4 | 8 => Self::Smooth {
                codec: SmoothingCodec::ema(period),
                kind,
                stages: match kind { 3 => 2, 4 => 3, 8 => 6, _ => 1 },
            },
            6 => Self::Window(WindowSpec::new(period.saturating_add(1), 1, WindowKind::Kama)),
            7 => Self::Mama,
            _ => Self::Window(WindowSpec::new(period, 1, WindowKind::Average(kind))),
        }
    }

    fn bank(self) -> Self {
        match self {
            Self::Window(spec) => Self::Window(spec.bank_average()),
            _ => self,
        }
    }

    fn word_len(self) -> Result<usize> {
        match self {
            Self::Smooth { stages, .. } => Ok(stages * Stage::WORDS),
            Self::Mama => Ok(HilbertActivity::word_len(MAMA_STAGE)),
            Self::Initialized { .. } => Ok(Stage::WORDS),
            Self::Streak => Ok(Streak::WORDS),
            Self::GainLoss(_) => Ok(GainLossActivity::WORDS),
            Self::Momentum(_) => Ok(Momentum::WORDS),
            Self::Window(spec) => spec.word_len(None),
        }
    }

    fn advance_scratch(self) -> u128 {
        match self {
            Self::Mama => 2 * size_of::<HilbertActivity>() as u128,
            _ => 0,
        }
    }

    fn live_bytes(self) -> u128 {
        match self {
            Self::Smooth { .. } => 0,
            Self::Mama | Self::Initialized { .. } | Self::Streak | Self::GainLoss(_) | Self::Momentum(_) => 0,
            Self::Window(spec) => spec.live_bytes(None),
        }
    }

    fn start(self, workspace: &AdmittedWorkspace) -> Result<StageState> {
        Ok(match self {
            Self::Smooth { codec, kind, .. } => StageState::Smooth([Stage::cascade(codec, kind == 8); 6]),
            Self::Mama => StageState::Mama(HilbertActivity::new(MAMA_STAGE)),
            Self::Initialized { period, init } => StageState::Initialized(Stage::initialized(period, init)),
            Self::Streak => StageState::Streak(Streak::default()),
            Self::GainLoss(_) => StageState::GainLoss(GainLossActivity::new()),
            Self::Momentum(period) => StageState::Momentum(Momentum::new(period)),
            Self::Window(spec) => StageState::Window(Window::new(spec, None, workspace)?),
        })
    }

    fn inspect(self, words: Words<'_>, cursor: IndicatorCursor) -> bool {
        match self {
            Self::Smooth { codec, kind, stages } => {
                let mut end = cursor.last_observation.map_or(cursor.history_start, |row| row + 1);
                for i in 0..stages {
                    let range = cursor.history_start..end;
                    let Some(stage) = Stage::read(codec, &words.array::<{Stage::WORDS}>(i * Stage::WORDS), &range, kind == 8) else {
                        return false;
                    };
                    if i == 0 && stage.last_observation() != cursor.last_observation { return false; }
                    end = stage.last_observation().map_or(cursor.history_start, |row| row + 1);
                }
                true
            }
            Self::Mama => {
                let maximum = cursor.last_observation.map_or(0, |row| row - cursor.history_start + 1);
                HilbertActivity::read(MAMA_STAGE, words, maximum).is_some()
            }
            Self::Initialized { period, init } => {
                Stage::read_initialized(period, init, &words.array::<{ Stage::WORDS }>(0), cursor).is_some()
            }
            Self::Streak => Streak::read(words.array(0), cursor).is_some(),
            Self::GainLoss(codec) => GainLossActivity::read(codec, words, cursor).is_some(),
            Self::Momentum(period) => Momentum::read(period, words, cursor).is_some(),
            Self::Window(spec) => spec.inspect(words, cursor, None),
        }
    }
}

impl StageState {
    fn advance(&mut self, spec: StageSpec, cursor: IndicatorCursor, absolute: usize,
        value: Option<f64>, clock: Clock, options: IndicatorOptions) -> Result<Option<Projection>> {
        Ok(match (self, spec) {
            (Self::Smooth(stages), StageSpec::Smooth { codec, kind, stages: count }) => {
                let Some(value) = value else { return Ok(None); };
                let mut next = *stages;
                let output = borrowed::advance_smooth(&mut next, codec, kind, count, absolute, value, clock, options.nan_policy)?;
                *stages = next;
                output
            }
            (Self::Mama(activity), StageSpec::Mama) => {
                value.and_then(|value| activity.advance(value).map(|values| Projection::wide(values[0], activity.mama_wide())))
            }
            (Self::Window(window), StageSpec::Window(spec)) => {
                window.advance(spec, None, cursor, absolute, &[value], options.window_clock, clock)?.map(Projection::value)
            }
            _ => unreachable!("stage and mathematical state have the same specification"),
        })
    }

    fn write(&self, spec: StageSpec, words: &mut [f64]) {
        match (self, spec) {
            (Self::Smooth(stages), StageSpec::Smooth { .. }) => {
                for (stage, words) in stages.iter().zip(words.chunks_exact_mut(Stage::WORDS)) {
                    stage.write(words);
                }
            }
            (Self::Mama(activity), StageSpec::Mama) => activity.write(words),
            (Self::Initialized(stage), StageSpec::Initialized { .. }) => stage.write(words),
            (Self::Streak(state), StageSpec::Streak) => state.write(words),
            (Self::GainLoss(activity), StageSpec::GainLoss(_)) => activity.write(words),
            (Self::Momentum(activity), StageSpec::Momentum(_)) => activity.write(words),
            (Self::Window(window), StageSpec::Window(spec)) => window.write(spec, words),
            _ => unreachable!("stage and mathematical state have the same specification"),
        }
    }

    fn read(&mut self, spec: StageSpec, words: Words<'_>, cursor: IndicatorCursor) {
        match (self, spec) {
            (Self::Smooth(stages), StageSpec::Smooth { codec, kind, .. }) => {
                for (i, stage) in stages.iter_mut().take(words.len / Stage::WORDS).enumerate() {
                    *stage = Stage::read(codec, &words.array::<{Stage::WORDS}>(i * Stage::WORDS), &cursor.range(), kind == 8)
                        .expect("preflight validated smoothing activity");
                }
            }
            (Self::Mama(activity), StageSpec::Mama) => {
                let maximum = cursor.last_observation.map_or(0, |row| row - cursor.history_start + 1);
                *activity = HilbertActivity::read(MAMA_STAGE, words, maximum).expect("validated MAMA activity");
            }
            (Self::Initialized(stage), StageSpec::Initialized { period, init }) => {
                *stage = Stage::read_initialized(period, init, &words.array::<{ Stage::WORDS }>(0), cursor)
                    .expect("validated initialized smoothing activity");
            }
            (Self::Streak(state), StageSpec::Streak) => {
                *state = Streak::read(words.array(0), cursor).expect("validated streak");
            }
            (Self::Momentum(activity), StageSpec::Momentum(period)) => {
                *activity = Momentum::read(period, words, cursor).expect("validated stochastic momentum activity");
            }
            (Self::GainLoss(activity), StageSpec::GainLoss(codec)) => {
                *activity = GainLossActivity::read(codec, words, cursor).expect("validated gain/loss activity");
            }
            (Self::Window(window), StageSpec::Window(spec)) => window.read(spec, words),
            _ => unreachable!("stage and mathematical state have the same specification"),
        }
    }
}

impl Body {
    fn word_len(&self, kernel: &IndicatorKernel) -> usize {
        kernel.sizes().expect("admitted indicator layout").0 - HEADER
    }

    fn advance(&mut self, kernel: &IndicatorKernel, values: &[Option<f64>], observed: bool,
        absolute: usize, clock: Clock, options: IndicatorOptions, cursor: IndicatorCursor) -> Result<Option<f64>> {
        match self {
            Self::Activity(_) | Self::Pipeline(_) | Self::Direction(_) => unreachable!("activity uses stage-local operands"),
            Self::Window(window) => {
                let spec = kernel.window().expect("window state has a window specification");
                let gaps = [None; 8];
                window.advance(spec, kernel.composition(), cursor, absolute, if observed { values } else { &gaps[..values.len()] }, clock, clock)
            }
            Self::Stage(stage) => {
                let StageSpecs::One(spec) = kernel.stage_specs().expect("single stage specification") else { unreachable!() };
                let value = if observed { values[0] } else { None };
                Ok(stage.advance(spec, cursor, absolute, value, clock, options)?.map(|projection| projection.value))
            }
            Self::Volatility(activity) => {
                let IndicatorKernel::Volatility(codec) = *kernel else { unreachable!() };
                if !observed { return Ok(None); }
                let values = std::array::from_fn(|i| values[i].expect("joint observation"));
                let elapsed = if clock == Clock::Positions { cursor.last_observation.map_or(1, |row| absolute - row) } else { 1 };
                activity.advance(codec, values, elapsed)
            }
            Self::Bank { stages, candidates } => {
                let specs = kernel.stage_specs().expect("stage bank specification");
                let options = IndicatorOptions { recursive_clock: clock, ..options };
                candidates.clear();
                let result = specs.advance(values, observed, |i, spec, value| {
                    let (candidate, output) = pipeline::preview(&stages[i], spec, cursor, absolute, &[value], options)?;
                    candidates.push(candidate);
                    Ok(output)
                })?;
                for (stage, candidate) in stages.iter_mut().zip(candidates.drain(..)) {
                    candidate.commit(stage);
                }
                Ok(result)
            }
        }
    }

    fn write(&self, kernel: &IndicatorKernel, mut words: &mut [f64], cursor: IndicatorCursor) {
        match self {
            Self::Activity(activity) => activity.write(words, cursor),
            Self::Direction(direction) => direction.write(words),
            Self::Pipeline(pipeline) => pipeline.write(PipelineSpec::of(kernel).expect("pipeline specification"), words),
            Self::Window(window) => window.write(kernel.window().expect("window specification"), words),
            Self::Volatility(activity) => {
                let IndicatorKernel::Volatility(codec) = *kernel else { unreachable!() };
                activity.write(codec, words);
            }
            Self::Stage(stage) => stage.write(kernel.stage_specs().expect("stage specification").at(0), words),
            Self::Bank { stages, .. } => {
                let specs = kernel.stage_specs().expect("stage bank specification");
                for (i, stage) in stages.iter().enumerate() {
                    let spec = specs.at(i);
                    let (stage_words, rest) = words.split_at_mut(spec.word_len().expect("admitted stage width"));
                    stage.write(spec, stage_words);
                    words = rest;
                }
            }
        }
    }

    fn read(&mut self, kernel: &IndicatorKernel, words: Words<'_>, cursor: IndicatorCursor) {
        match self {
            Self::Pipeline(pipeline) => pipeline.read(PipelineSpec::of(kernel).expect("pipeline specification"), words, cursor),
            Self::Direction(direction) => {
                let IndicatorKernel::Directional { line, period } = *kernel else { unreachable!() };
                direction.read(line, period, words, cursor);
            }
            Self::Activity(activity) => {
                *activity = Activity::read(kernel, words, cursor).expect("preflight validated activity");
            }
            Self::Window(window) => window.read(kernel.window().expect("window specification"), words),
            Self::Volatility(activity) => {
                let IndicatorKernel::Volatility(codec) = *kernel else { unreachable!() };
                activity.read(codec, words);
            }
            Self::Stage(stage) => stage.read(kernel.stage_specs().expect("stage specification").at(0), words, cursor),
            Self::Bank { stages, .. } => {
                let specs = kernel.stage_specs().expect("stage bank specification");
                let mut offset = 0;
                for (i, stage) in stages.iter_mut().enumerate() {
                    let spec = specs.at(i);
                    let width = spec.word_len().expect("admitted stage width");
                    stage.read(spec, words.sub(offset, width), cursor);
                    offset += width;
                }
            }
        }
    }
}
