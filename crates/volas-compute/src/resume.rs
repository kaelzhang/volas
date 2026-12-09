//! Typed indicator activity and the current mathematical checkpoint format.

use std::ops::Range;

use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan};
use volas_core::{Clock, Column, IndicatorOptions, MemoryBudget, NanPolicy, Reduction, Result, Scalar, VolasError};

use crate::column_kernel::average::Stage;
use crate::pass::{KernelPass, KernelPoints};
use crate::raw::indicators::{BollLine, CumulativeVolume, DirectionalLine, FiniteComposition, GainLossActivity, GainLossCodec, HilbertActivity, HilbertLine, KdjLine, MaStage, RecursivePpo, VolatilityCodec};
use crate::raw::smoothing::SmoothingCodec;

pub(crate) mod activity;
mod batch;
mod borrowed;
mod classic;
mod direction;
mod ema_oscillator;
pub(crate) mod exact_average;
mod kernel;
mod mavp;
pub use mavp::{MavpQuote, MavpSource, MavpStepQuote};
mod pipeline;
mod ring;
mod smoothing;
mod stage;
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
#[allow(clippy::large_enum_variant, reason = "retain inline storage without an additional heap allocation")]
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
    CommodityChannel { period: usize },
    RelativeVigor { period: usize, signal: bool },
    ChaikinMoneyFlow { period: usize },
    VolumeRatio { period: usize },
    Coppock { period: usize, long: usize, short: usize },
    MoneyFlowIndex { period: usize },
    MassIndex { period: usize },
    Kst,
    Tsi { long: usize, short: usize },
    Trix { period: usize },
    AccelerationBand { period: usize, upper: bool },
    IntradayMomentum { period: usize },
    EaseOfMovement { period: usize },
    UltimateOscillator { periods: [usize; 3] },
    WilliamsVariableAccumulationDistribution { period: usize },
    Beta { period: usize },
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

fn mass_cascade() -> SmoothingCodec { SmoothingCodec::ema(crate::raw::indicators::MASS_EMA_PERIOD) }

const MAMA_STAGE: HilbertLine = HilbertLine::Mama { fast_limit: 0.5, slow_limit: 0.05 };

const SCHEMA: f64 = 764_544.0;
const BINDING: usize = 24;
const HEADER: usize = BINDING + 7;

#[derive(Clone, Copy)]
enum StageSpec {
    Smooth { codec: SmoothingCodec, kind: usize, stages: usize, extended: bool },
    Mama,
    MassCascade,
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
    MavpWarmup(mavp::Warmup),
    MavpCovered(mavp::covered::Covered),
    Bank { stages: Vec<StageState>, candidates: Vec<pipeline::Update> },
}

#[allow(clippy::large_enum_variant, reason = "retain inline storage without an additional heap allocation")]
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

impl IndicatorCodec {
    pub fn new(kernel: IndicatorKernel, options: IndicatorOptions) -> Result<Self> {
        if let IndicatorKernel::MovingAverageDifference { fast, slow, signal, histogram } = kernel {
            let finite = |stage: MaStage| matches!(stage.parameters().1, 0 | 2 | 5);
            if (!histogram || signal.is_some()) && finite(fast) && finite(slow) && signal.is_none_or(finite) {
                return Self::finite_difference(kernel, fast, slow, signal, histogram, options);
            }
        }
        Self::bind(kernel, options)
    }

    #[cold]
    fn finite_difference(kernel: IndicatorKernel, fast: MaStage, slow: MaStage, signal: Option<MaStage>,
        histogram: bool, options: IndicatorOptions,
    ) -> Result<Self> {
        if let Some(composition) = FiniteComposition::difference(fast, slow, signal, histogram) {
            Self::bind(IndicatorKernel::FiniteComposition(composition), options)
        } else {
            Self::bind(kernel, options)
        }
    }

    fn bind(kernel: IndicatorKernel, options: IndicatorOptions) -> Result<Self> {
        let binding = kernel.configuration(options)?;
        Ok(Self { kernel, options, binding })
    }

    pub fn start(&self, history_start: usize, workspace: &AdmittedWorkspace) -> Result<IndicatorState> {
        self.start_prefix(history_start, 0, workspace)
    }

    fn start_prefix(&self, history_start: usize, rows: usize, workspace: &AdmittedWorkspace) -> Result<IndicatorState> {
        let body = self.start_body(rows, workspace)?;
        Ok(self.assemble(IndicatorCursor::new(history_start), body))
    }

    fn assemble(&self, cursor: IndicatorCursor, body: Body) -> IndicatorState {
        IndicatorState { kernel: self.kernel.clone(), options: self.options, binding: self.binding, cursor, body }
    }

    fn start_body(&self, rows: usize, workspace: &AdmittedWorkspace) -> Result<Body> {
        if let Some(activity) = Activity::new(&self.kernel) {
            return Ok(Body::Activity(activity));
        }
        if let Some(spec) = PipelineSpec::of(&self.kernel) {
            return Ok(Body::Pipeline(Pipeline::start(spec, rows, workspace)?));
        }
        if let IndicatorKernel::Directional { line, period } = self.kernel {
            return Ok(Body::Direction(Direction::new(line, period, rows)));
        }
        if let Some(spec) = self.kernel.window() {
            return Ok(Body::Window(Window::new(spec.for_prefix(rows), self.kernel.composition(), workspace)?));
        }
        if let IndicatorKernel::Volatility(codec) = self.kernel {
            return Ok(Body::Volatility(VolatilityActivity::new(codec, rows, workspace)?));
        }
        let specs = self.kernel.stage_specs().ok_or_else(invalid_state)?;
        if let StageSpecs::One(spec) = specs { return Ok(Body::Stage(spec.start(workspace)?)); }
        if matches!(specs, StageSpecs::Mavp { .. }) { return Ok(Body::MavpWarmup(mavp::Warmup::default())); }
        specs.start_bank(rows, workspace)
    }
    pub fn restore(&self, words: &[f64], workspace: &AdmittedWorkspace) -> Result<IndicatorState> {
        let at = |i| words[i];
        let reader = Words { at: &at, start: 0, len: words.len() };
        if let IndicatorKernel::Smoothing(codec) = self.kernel {
            let (cursor, stage) = smoothing::read(codec, self.options, reader)?;
            return Ok(self.assemble(cursor, Body::Stage(StageState::Smooth([stage; 6]))));
        }
        let (cursor, body) = self.inspect(reader)?;
        if let Some(specs @ StageSpecs::Mavp { .. }) = self.kernel.stage_specs() {
            if mavp::covered::Covered::is_record(reader) {
                let state = mavp::covered::Covered::restore(self, specs, reader, workspace)?;
                return Ok(self.assemble(cursor, Body::MavpCovered(state)));
            }
            if mavp::Warmup::is_record(reader) {
                let warmup = mavp::Warmup::restore(reader, cursor, workspace)?;
                return Ok(self.assemble(cursor, Body::MavpWarmup(warmup)));
            }
            workspace.check(1, self.peak_state_bytes()?)?;
            let mut state = self.assemble(cursor, specs.start_bank(usize::MAX, workspace)?);
            state.body.read(&self.kernel, body, cursor);
            return Ok(state);
        }
        if let IndicatorKernel::Directional { line, period } = self.kernel {
            return Ok(self.assemble(cursor, Body::Direction(Direction::restore(line, period, body, cursor, workspace)?)));
        }
        let rows = if matches!(self.kernel, IndicatorKernel::Volatility(codec) if !codec.channel()) {
            if body.get(0) == 0.0 { read_integer(&body.array::<2>(1)).expect("validated seed count") } else { 0 }
        } else { cursor.range().len() };
        let mut state = self.assemble(cursor, self.start_body(rows, workspace)?);
        state.body.read(&self.kernel, body, cursor);
        Ok(state)
    }

    pub fn inspect_words(&self, len: usize, word_at: impl Fn(usize) -> f64) -> Result<IndicatorCursor> {
        let words = Words { at: &word_at, start: 0, len };
        if let IndicatorKernel::Smoothing(codec) = self.kernel {
            return smoothing::read(codec, self.options, words).map(|(cursor, _)| cursor);
        }
        self.inspect(words).map(|(cursor, _)| cursor)
    }

    fn inspect<'a>(&self, words: Words<'a>) -> Result<(IndicatorCursor, Words<'a>)> {
        if let Some(specs @ StageSpecs::Mavp { .. }) = self.kernel.stage_specs() {
            if mavp::covered::Covered::is_record(words) {
                return mavp::covered::Covered::inspect(self, specs, words).map(|(cursor, _)| (cursor, words));
            }
            if mavp::Warmup::is_record(words) {
                return mavp::Warmup::inspect(specs, self.options, words);
            }
        }
        if words.len < HEADER { return Err(invalid_state()); }
        let variable_width = self.kernel.window().is_some()
            || matches!(self.kernel, IndicatorKernel::RecursivePpo(_))
            || PipelineSpec::of(&self.kernel).is_some_and(PipelineSpec::has_window)
            || matches!(self.kernel, IndicatorKernel::Volatility(codec) if !codec.channel());
        let valid_width = match self.kernel {
            IndicatorKernel::Directional { line: DirectionalLine::Adxr, period } =>
                Direction::admits_width(period, words.len - HEADER),
            IndicatorKernel::Volatility(codec) if !codec.channel() =>
                VolatilityActivity::admits_width(codec, words.len - HEADER),
            _ => variable_width || words.len == self.kernel.sizes()?.0,
        };
        if !valid_width { return Err(invalid_state()); }
        if self.binding.iter().enumerate().any(|(i, word)| word.to_bits() != words.get(i).to_bits()) {
            return Err(invalid_state());
        }
        let cursor = IndicatorCursor::read(&words.array::<7>(BINDING)).ok_or_else(invalid_state)?;
        let body = words.sub(HEADER, words.len - HEADER);
        if variable_width && words.len != self.state_words_for_prefix(cursor.range().len())? {
            return Err(invalid_state());
        }
        let valid = if Activity::width(&self.kernel).is_some() {
            Activity::read(&self.kernel, body, cursor).is_some()
        } else if let Some(spec) = PipelineSpec::of(&self.kernel) {
            spec.inspect(body, cursor)?;
            true
        } else if let IndicatorKernel::Directional { line, period } = self.kernel {
            Direction::inspect(line, period, body, cursor)
        } else if let Some(spec) = self.kernel.window() {
            spec.for_prefix(cursor.range().len()).inspect(body, cursor, self.kernel.composition())
        } else if let IndicatorKernel::Volatility(codec) = self.kernel {
            VolatilityActivity::inspect(codec, body, cursor)
        } else {
            let specs = self.kernel.stage_specs().ok_or_else(invalid_state)?;
            let mut offset = 0;
            let mut valid = true;
            for i in 0..specs.len() {
                let spec = specs.at_prefix(i, cursor.range().len());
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

    pub fn max_state_words(&self) -> Result<usize> { self.state_words_for_prefix(usize::MAX) }

    /// The outer input clock of the bound kernel after resolving compositions.
    pub fn clock(&self) -> Clock { self.kernel.clock(self.options) }

    /// Bound the record width after a fresh history of at most `rows` physical rows.
    pub fn state_words_for_prefix(&self, rows: usize) -> Result<usize> {
        if let Some(specs @ StageSpecs::Mavp { .. }) = self.kernel.stage_specs() {
            let limit = mavp::warmup_rows(specs);
            let cold = mavp::Warmup::max_words(rows.min(limit - 1))?;
            if rows == 0 || (rows < limit && !mavp::can_seed_early(specs, self.options)) { return Ok(cold); }
            return Ok(cold.max(self.kernel.sizes()?.0));
        }
        if let IndicatorKernel::Directional { line, period } = self.kernel {
            let (words, _) = Direction::sizes(line, period, rows)?;
            return words.checked_add(HEADER).ok_or_else(capacity_error);
        }
        if let Some(spec) = self.kernel.window() {
            return spec.for_prefix(rows).word_len(self.kernel.composition())?
                .checked_add(HEADER).ok_or_else(capacity_error);
        }
        if let Some(spec) = PipelineSpec::of(&self.kernel) {
            return spec.sizes(rows)?.0.checked_add(HEADER).ok_or_else(capacity_error);
        }
        if let Some(specs @ StageSpecs::Ppo(_)) = self.kernel.stage_specs() {
            return specs.sizes(rows)?.0.checked_add(HEADER).ok_or_else(capacity_error);
        }
        if let IndicatorKernel::Volatility(codec) = self.kernel {
            if !codec.channel() {
                return VolatilityActivity::word_len(codec, rows)?.checked_add(HEADER).ok_or_else(capacity_error);
            }
        }
        self.kernel.sizes().map(|(words, _)| words)
    }

    pub fn peak_state_bytes(&self) -> Result<u128> {
        self.peak_state_bytes_for_prefix(usize::MAX)
    }

    /// Bound live activity and the warm-up-to-bank transition for a fresh history.
    pub fn peak_state_bytes_for_prefix(&self, rows: usize) -> Result<u128> {
        if let Some(specs @ StageSpecs::Mavp { .. }) = self.kernel.stage_specs() {
            let limit = mavp::warmup_rows(specs);
            let cold = mavp::Warmup::peak_bytes(rows.min(limit - 1));
            let can_seed = rows >= limit || (rows != 0 && mavp::can_seed_early(specs, self.options));
            let bank = if can_seed { self.kernel.sizes()?.1 } else { 0 };
            return Ok(cold + bank);
        }
        if let IndicatorKernel::Directional { line, period } = self.kernel {
            return Direction::sizes(line, period, rows).map(|(_, bytes)| bytes);
        }
        if let Some(spec) = self.kernel.window() {
            return Ok(spec.for_prefix(rows).live_bytes(self.kernel.composition()));
        }
        if let Some(spec) = PipelineSpec::of(&self.kernel) {
            return spec.sizes(rows).map(|(_, bytes)| bytes);
        }
        if let Some(specs @ StageSpecs::Ppo(_)) = self.kernel.stage_specs() {
            return specs.sizes(rows).map(|(_, bytes)| bytes);
        }
        if let IndicatorKernel::Volatility(codec) = self.kernel {
            if !codec.channel() { return Ok(VolatilityActivity::peak_bytes(codec, rows)); }
        }
        self.kernel.sizes().map(|(_, bytes)| bytes)
    }

    pub fn advance_row(&self, state: &mut IndicatorState, absolute: usize, values: &[Option<f64>],
        clock: Clock, workspace: &AdmittedWorkspace) -> Result<Option<f64>> {
        self.require_state(state)?;
        self.check_live_step(state, workspace)?;
        state.step(absolute, values, clock, Some(workspace))
    }

    /// Advance from native numeric slots, validating a slot only when the kernel reads it.
    pub fn advance_scalar_row(
        &self, state: &mut IndicatorState, absolute: usize, values: &[Scalar],
        clock: Clock, workspace: &AdmittedWorkspace,
    ) -> Result<Option<f64>> {
        self.require_state(state)?;
        self.check_live_step(state, workspace)?;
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
        if (current.len() != candidate.len() && !matches!(self.kernel, IndicatorKernel::Volatility(codec) if !codec.channel()))
            || self.ring_node_count()? != 0 {
            return Err(invalid_state());
        }
        let at = |i| current[i];
        let words = Words { at: &at, start: 0, len: current.len() };
        if let IndicatorKernel::Smoothing(codec) = self.kernel {
            let (cursor, stage) = smoothing::read(codec, self.options, words)?;
            let values = input.joint(1, self.options.nan_policy)?;
            let next = cursor.candidate(absolute, values[0].is_some())?;
            workspace.check(1, 0)?;
            let spec = self.kernel.stage_specs().expect("single smoothing stage").at(0);
            let mut state = StageState::Smooth([stage; 6]);
            let options = IndicatorOptions { recursive_clock: clock, ..self.options };
            let result = state.advance(spec, cursor, absolute, values[0], clock, options)?;
            let StageState::Smooth(stages) = state else { unreachable!("smoothing stage") };
            smoothing::write(codec, self.options, next, &stages[0], candidate);
            return Ok(result.map(|projection| projection.value));
        }
        let (cursor, indexed_body) = self.inspect(words)?;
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
        let slots = self.kernel.inputs();
        let values = input.joint(slots, self.options.nan_policy)?;
        let values = &values[..slots];
        let observed = values.iter().all(Option::is_some);
        let next_cursor = cursor.candidate(absolute, observed)?;
        if matches!(self.kernel, IndicatorKernel::Volatility(_))
            && candidate.len() != self.state_words_for_prefix(next_cursor.range().len())?
        {
            return Err(invalid_state());
        }
        let next_body = &mut candidate[HEADER..];
        let result = if let IndicatorKernel::Volatility(codec) = self.kernel {
            if observed {
                let bars = std::array::from_fn(|i| values[i].expect("joint volatility observation"));
                let elapsed = crate::raw::kernels::clock::elapsed(clock, absolute, cursor.last_observation, 1);
                VolatilityActivity::advance_words(codec, body, next_body, bars, elapsed, workspace)?
            } else {
                workspace.check(1, 0)?;
                next_body[..body.len()].copy_from_slice(body);
                next_body[body.len()..].fill(0.0);
                None
            }
        } else {
            let specs = self.kernel.stage_specs().ok_or_else(invalid_state)?;
            workspace.check(1, 0)?;
            let process = |destination: &mut [f64]| {
                let mut offset = 0;
                specs.advance(values, observed, |_, spec, value| {
                    let width = spec.word_len().expect("admitted stage width");
                    let words = offset..offset + width;
                    offset += width;
                    borrowed::advance_stage(spec, cursor, absolute, &[value], clock, self.options.nan_policy,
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

    fn check_live_step(&self, state: &IndicatorState, workspace: &AdmittedWorkspace) -> Result<()> {
        let bytes = match state.body {
            Body::MavpWarmup(_) | Body::MavpCovered(_) | Body::Direction(_) | Body::Window(_) | Body::Pipeline(_) | Body::Volatility(_) => 0,
            Body::Bank { .. } => self.peak_state_bytes_for_prefix(state.cursor.range().len().saturating_add(1))?,
            _ => self.peak_state_bytes()?,
        };
        workspace.check(1, bytes)
    }
}

impl IndicatorState {
    pub fn cursor(&self) -> IndicatorCursor { self.cursor }

    pub fn word_len(&self) -> usize {
        match &self.body {
            Body::MavpWarmup(warmup) => warmup.word_len(self.cursor),
            Body::MavpCovered(activity) => activity.word_len(self.kernel.stage_specs().expect("MAVP stages"), self.cursor),
            _ if matches!(self.kernel, IndicatorKernel::Smoothing(_)) => smoothing::WORDS,
            _ => HEADER + self.body.word_len(&self.kernel, self.cursor),
        }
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
        if matches!(self.body, Body::MavpCovered(_)) { return Err(invalid_state()); }
        if matches!(self.body, Body::Activity(_) | Body::Pipeline(_) | Body::Direction(_)) {
            let mut options = self.options;
            options.recursive_clock = clock;
            return self.step_activity(absolute, input, options, workspace);
        }
        if let (IndicatorKernel::UltimateOscillator { .. }, Body::Window(window)) = (&self.kernel, &mut self.body) {
            let spec = self.kernel.window().expect("ultimate oscillator window");
            let options = IndicatorOptions { window_clock: clock, ..self.options };
            let (cursor, result) = window.advance_ultimate(spec, self.cursor, absolute, input, options, workspace)?;
            self.cursor = cursor;
            return Ok(result);
        }
        let values = if let (Some(rolling), Body::Window(window)) = (self.kernel.rolling(), &self.body) {
            let has_price = window.has_price(rolling.prior_prices());
            rolling.input(input, has_price, clock, self.options.nan_policy)?
        } else {
            input.joint(slots, self.options.nan_policy)?
        };
        let values = &values[..slots];
        let observed = values.iter().all(Option::is_some);
        let cursor = self.cursor.candidate(absolute, observed)?;
        let result = if let Body::MavpWarmup(warmup) = &mut self.body {
            let specs = self.kernel.stage_specs().expect("MAVP stage specification");
            let (bank, value) = warmup.advance(specs, self.cursor, cursor, values, observed,
                clock, self.options, workspace.expect("multi-input indicator has workspace"))?;
            if let Some(bank) = bank { self.body = bank; }
            value
        } else {
            self.body.advance(&self.kernel, values, observed, absolute, clock, self.options, self.cursor, workspace)?
        };
        self.cursor = cursor;
        Ok(result)
    }

    fn step_activity(&mut self, absolute: usize, row: RowInput<'_>, options: IndicatorOptions, workspace: Option<&AdmittedWorkspace>) -> Result<Option<f64>> {
        self.cursor.candidate(absolute, false)?;
        let (observed, result) = match &mut self.body {
            Body::Activity(activity) => activity.advance(&self.kernel, self.cursor, absolute, row, options, workspace)?,
            Body::Direction(direction) => direction.advance(absolute, row, options, workspace.expect("directional workspace"))?,
            Body::Pipeline(pipeline) => {
                let spec = PipelineSpec::of(&self.kernel).expect("pipeline specification");
                pipeline.advance(spec, self.cursor, absolute, row, options, workspace)?
            }
            _ => unreachable!("stage-local operand state"),
        };
        self.cursor = self.cursor.candidate(absolute, observed)?;
        Ok(result)
    }

    fn write(&self, words: &mut [f64]) {
        if let Body::MavpCovered(activity) = &self.body {
            activity.write(self.kernel.stage_specs().expect("MAVP stages"), &self.binding, self.cursor, words);
            return;
        }
        if let Body::MavpWarmup(warmup) = &self.body {
            warmup.write(self.kernel.stage_specs().expect("MAVP stage specification"), self.options, self.cursor, words);
            return;
        }
        if let IndicatorKernel::Smoothing(codec) = self.kernel {
            let Body::Stage(StageState::Smooth(stages)) = &self.body else { unreachable!("smoothing stage") };
            smoothing::write(codec, self.options, self.cursor, &stages[0], words);
            return;
        }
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

impl Body {
    fn word_len(&self, kernel: &IndicatorKernel, cursor: IndicatorCursor) -> usize {
        if let Self::Direction(direction) = self { return direction.word_len(); }
        if let (Self::Volatility(_), IndicatorKernel::Volatility(codec)) = (self, kernel) {
            return VolatilityActivity::word_len(*codec, cursor.range().len()).expect("admitted volatility layout");
        }
        if let Some(spec) = kernel.window() {
            return spec.for_prefix(cursor.range().len()).word_len(kernel.composition()).expect("admitted window layout");
        }
        if let Some(spec) = PipelineSpec::of(kernel) {
            return spec.sizes(cursor.range().len()).expect("admitted pipeline layout").0;
        }
        if let Some(specs @ StageSpecs::Ppo(_)) = kernel.stage_specs() {
            return specs.sizes(cursor.range().len()).expect("admitted PPO layout").0;
        }
        kernel.sizes().expect("admitted indicator layout").0 - HEADER
    }

    #[allow(clippy::too_many_arguments)]
    fn advance_bank(&mut self, specs: StageSpecs, values: &[Option<f64>], observed: bool,
        absolute: usize, clock: Clock, options: IndicatorOptions, cursor: IndicatorCursor,
        workspace: Option<&AdmittedWorkspace>,
    ) -> Result<Option<f64>> {
        let Self::Bank { stages, candidates } = self else { unreachable!("stage bank") };
        let options = IndicatorOptions { recursive_clock: clock, ..options };
        if matches!(specs, StageSpecs::Ppo(_)) && options.nan_policy != NanPolicy::Raise {
            if let [StageState::Smooth(fast), StageState::Smooth(slow)] = stages.as_mut_slice() {
                let Some(value) = values[0].filter(|_| observed) else { return Ok(None); };
                // Once the price is admitted, neither cascade can reject a
                // generated NaN under these policies.
                let input = volas_numeric::wide::Wide::of(value);
                let a = borrowed::advance_smooth(fast, specs.at(0), absolute, input, clock, options.nan_policy)?;
                let b = borrowed::advance_smooth(slow, specs.at(1), absolute, input, clock, options.nan_policy)?;
                return Ok(a.zip(b).map(|(a, b)| a.percentage(b)));
            }
        }
        candidates.clear();
        let prefix = absolute + 1 - cursor.history_start;
        let mut resident = stages.capacity() as u128 * size_of::<StageState>() as u128
            + candidates.capacity() as u128 * size_of::<pipeline::Update>() as u128
            + stages.iter().map(|stage| match stage {
                StageState::Window(window) => window.allocated_bytes(),
                _ => 0,
            }).sum::<u128>();
        let result = specs.advance(values, observed, |i, spec, value| {
            let (candidate, output) = pipeline::preview(&stages[i], spec, cursor, absolute, &[value], options)?;
            if let pipeline::Update::Window(spec, _) = &candidate {
                let StageState::Window(window) = &mut stages[i] else { unreachable!("stage window") };
                let needed = spec.for_prefix(prefix);
                if window.needs_extent(needed) {
                    resident -= window.allocated_bytes();
                    let storage = workspace.map(|workspace| workspace.with_resident(resident));
                    window.reserve_extent(needed, storage.as_ref())?;
                    resident += window.allocated_bytes();
                }
            }
            candidates.push(candidate);
            Ok(output)
        })?;
        for (stage, candidate) in stages.iter_mut().zip(candidates.drain(..)) {
            candidate.commit(stage);
        }
        Ok(result)
    }

    #[allow(clippy::too_many_arguments)]
    fn advance(&mut self, kernel: &IndicatorKernel, values: &[Option<f64>], observed: bool,
        absolute: usize, clock: Clock, options: IndicatorOptions, cursor: IndicatorCursor,
        workspace: Option<&AdmittedWorkspace>,
    ) -> Result<Option<f64>> {
        match self {
            Self::Activity(_) | Self::Pipeline(_) | Self::Direction(_) | Self::MavpWarmup(_) | Self::MavpCovered(_) =>
                unreachable!("activity is advanced through its own operand path"),
            Self::Window(window) => {
                let spec = kernel.window().expect("window state has a window specification");
                let gaps = [None; 8];
                window.advance(spec, kernel.composition(), cursor, absolute, if observed || matches!(spec.kind, WindowKind::Rolling(_)) { values } else { &gaps[..values.len()] }, clock, clock, workspace)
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
                let elapsed = crate::raw::kernels::clock::elapsed(clock, absolute, cursor.last_observation, 1);
                activity.advance(codec, values, elapsed, workspace.expect("volatility workspace"))
            }
            Self::Bank { .. } => {
                let specs = kernel.stage_specs().expect("stage bank specification");
                self.advance_bank(specs, values, observed, absolute, clock, options, cursor, workspace)
            }
        }
    }

    fn write(&self, kernel: &IndicatorKernel, mut words: &mut [f64], cursor: IndicatorCursor) {
        match self {
            Self::MavpWarmup(_) | Self::MavpCovered(_) => unreachable!("MAVP writes its own record"),
            Self::Activity(activity) => activity.write(words, cursor),
            Self::Direction(direction) => direction.write(words),
            Self::Pipeline(pipeline) => pipeline.write(PipelineSpec::of(kernel).expect("pipeline specification"), cursor, words),
            Self::Window(window) => window.write(kernel.window().expect("window specification").for_prefix(cursor.range().len()), words),
            Self::Volatility(activity) => {
                let IndicatorKernel::Volatility(codec) = *kernel else { unreachable!() };
                activity.write(codec, words);
            }
            Self::Stage(stage) => stage.write(kernel.stage_specs().expect("stage specification").at(0), words),
            Self::Bank { stages, .. } => {
                let specs = kernel.stage_specs().expect("stage bank specification");
                for (i, stage) in stages.iter().enumerate() {
                    let spec = specs.at_prefix(i, cursor.range().len());
                    let (stage_words, rest) = words.split_at_mut(spec.word_len().expect("admitted stage width"));
                    stage.write(spec, stage_words);
                    words = rest;
                }
            }
        }
    }

    fn read(&mut self, kernel: &IndicatorKernel, words: Words<'_>, cursor: IndicatorCursor) {
        match self {
            Self::MavpWarmup(_) | Self::MavpCovered(_) => unreachable!("MAVP restores its own record"),
            Self::Pipeline(pipeline) => pipeline.read(PipelineSpec::of(kernel).expect("pipeline specification"), words, cursor),
            Self::Direction(_) => unreachable!("direction restores its own record"),
            Self::Activity(activity) => {
                *activity = Activity::read(kernel, words, cursor).expect("preflight validated activity");
            }
            Self::Window(window) => window.read(kernel.window().expect("window specification").for_prefix(cursor.range().len()), words),
            Self::Volatility(activity) => {
                let IndicatorKernel::Volatility(codec) = *kernel else { unreachable!() };
                activity.read(codec, words);
            }
            Self::Stage(stage) => stage.read(kernel.stage_specs().expect("stage specification").at(0), words, cursor),
            Self::Bank { stages, .. } => {
                let specs = kernel.stage_specs().expect("stage bank specification");
                let mut offset = 0;
                for (i, stage) in stages.iter_mut().enumerate() {
                    let spec = specs.at_prefix(i, cursor.range().len());
                    let width = spec.word_len().expect("admitted stage width");
                    stage.read(spec, words.sub(offset, width), cursor);
                    offset += width;
                }
            }
        }
    }
}
