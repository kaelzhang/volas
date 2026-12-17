//! Typed indicator activity and the current mathematical checkpoint format.

use volas_core::materialization::{AdmittedWorkspace, capacity_overflow};
use volas_core::{Column, DType, NanPolicy, Reduction, Result, Scalar, VolasError};
use crate::{Clock, IndicatorOptions};

use crate::column_kernel::gain_loss::{GainLossActivity, GainLossCodec};
use crate::column_kernel::hilbert::HilbertActivity;
pub use batch::{CapturePlan, CaptureRequest, IndicatorCapture, IndicatorInput};
pub use retention::{HistoryNeed, SqueezeObservations};

pub use crate::missing::{input_error_at_row, observation_end};
pub use crate::pass::{KernelPass, KernelPoints};
pub use crate::raw::indicators::{FiniteKind, MaKind, RecursiveKind};
use crate::raw::indicators::{BollLine, CumulativeVolume, DirectionalLine, FiniteComposition, HilbertLine, KdjLine, MaStage,
    RecursivePpo, VolatilityCodec,
};
use crate::raw::smoothing::{SmoothingCodec, Stage};
use crate::state_words::{
    read_integer, read_optional_row, read_u32, write_integer, write_optional_row, zero, Words,
};

pub(crate) mod activity;
mod batch;
mod borrowed;
mod classic;
pub(crate) use classic::step_kleene;
mod direction;
mod ema_oscillator;
mod kernel;
mod mavp;
pub use mavp::covered::MavpSource;
#[path = "params.rs"]
pub(crate) mod params;
pub use params::check_mavp_periods;
mod pipeline;
mod record;
pub(crate) mod retention;
pub(crate) mod ring;
mod smoothing;
mod stage;
mod state;
mod stochastic_momentum;
use state::StageSpecs;
mod volatility;
#[cfg(volas_test_work)]
pub mod work;

/// Interpret a Boolean projection word. Its validity is represented separately.
#[doc(hidden)]
pub fn decode_bool_word(word: f64) -> bool { word != 0.0 }

use activity::{Activity, RowInput};
use borrowed::classify;
use classic::Streak;
use direction::Direction;
use pipeline::{Pipeline, PipelineSpec, Projection};
use ring::{Window, WindowKind, WindowSpec};
use stochastic_momentum::Momentum;
use volatility::VolatilityActivity;

/// Outcome of advancing a bound indicator state by one absolute row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IndicatorStep {
    Value(Scalar),
    ReplayRequired,
}

/// Outcome of advancing an indicator checkpoint by one row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StepOutcome {
    Value(Option<f64>),
    RescaleDeclined,
}

#[derive(Debug)]
pub(super) enum StepError {
    Error(VolasError),
    RescaleDeclined,
}

impl StepError {
    pub(super) fn into_volas_error(self) -> VolasError {
        match self {
            Self::Error(error) => error,
            Self::RescaleDeclined => VolasError::Value("safe rescale not applicable".into()),
        }
    }
}

impl From<VolasError> for StepError {
    fn from(error: VolasError) -> Self {
        Self::Error(error)
    }
}

pub(super) type StepResult<T> = std::result::Result<T, StepError>;

pub(super) fn into_step_outcome(result: StepResult<Option<f64>>) -> Result<StepOutcome> {
    match result {
        Ok(value) => Ok(StepOutcome::Value(value)),
        Err(StepError::RescaleDeclined) => Ok(StepOutcome::RescaleDeclined),
        Err(StepError::Error(error)) => Err(error),
    }
}

pub(super) mod wire {
    use super::{invalid_state, IndicatorCursor, IndicatorOptions, Result, Words, BINDING, HEADER};

    pub(super) const SCHEMA_GENERAL: f64 = 764_544.0;
    pub(super) const SCHEMA_MAVP_WARMUP_BASE: u32 = 765_000;
    pub(super) const SCHEMA_MAVP_COVERED: f64 = 765_217.0;

    pub(super) fn options_code(options: IndicatorOptions) -> u32 {
        u32::from(options.nan_policy.code()) * 4
            + u32::from(options.recursive_clock.code())
            + 2 * u32::from(options.window_clock.code())
    }

    pub(super) fn read_standard_header(binding: &[f64; BINDING], words: Words<'_>) -> Result<IndicatorCursor> {
        if words.len < HEADER {
            return Err(invalid_state());
        }
        if binding.iter().enumerate().any(|(i, word)| word.to_bits() != words.get(i).to_bits()) {
            return Err(invalid_state());
        }
        IndicatorCursor::read(&words.array::<7>(BINDING)).ok_or_else(invalid_state)
    }

    pub(super) fn write_standard_header(binding: &[f64; BINDING], cursor: IndicatorCursor, out: &mut [f64]) {
        out[..BINDING].copy_from_slice(binding);
        cursor.write(&mut out[BINDING..HEADER]);
    }
}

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
    Mavp { min_period: usize, max_period: usize, matype: MaKind },
    GainLoss(GainLossCodec),
    Directional { line: DirectionalLine, period: usize },
    Hilbert { line: HilbertLine, second: bool },
    CumulativeVolume(CumulativeVolume),
    MovingAverageDifference { fast: MaStage, slow: MaStage, signal: Option<MaStage>, histogram: bool },
    Rsv { period: usize },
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
    Increase { repeat: usize, direction: i32 },
    TtmSqueeze { period: usize, bb_mult: f64, kc_mult: f64, on: bool },
}

impl IndicatorKernel {
    /// Output column dtype produced by this kernel (`DType::Bool` for `Increase`, `DType::F64` otherwise).
    pub fn output_dtype(&self) -> volas_core::DType {
        match self {
            Self::Increase { .. } => volas_core::DType::Bool,
            _ => volas_core::DType::F64,
        }
    }
}

#[derive(Clone)]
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

pub use crate::column_kernel::row_input::IndicatorCursor;
pub use kernel::RetentionPolicy;

fn mass_cascade() -> SmoothingCodec {
    const MASS_EMA_PERIOD: usize = 9;
    SmoothingCodec::ema(MASS_EMA_PERIOD)
}

const MAMA_STAGE: HilbertLine = HilbertLine::Mama { fast_limit: 0.5, slow_limit: 0.05 };

const SCHEMA: f64 = wire::SCHEMA_GENERAL;
const BINDING: usize = 24;
const HEADER: usize = BINDING + 7;

#[derive(Clone, Copy)]
enum StageSpec {
    Smooth { codec: SmoothingCodec, kind: crate::raw::indicators::RecursiveKind, stages: usize, rounded: bool, extended: bool },
    Mama,
    MassCascade,
    Initialized { period: usize, init: f64 },
    Streak,
    GainLoss(GainLossCodec),
    Momentum(usize),
    Window(WindowSpec),
}

#[allow(clippy::large_enum_variant)]
enum Body {
    Stage(StageState),
    Window(Box<Window>),
    Volatility(Box<VolatilityActivity>),
    Activity(Activity),
    Direction(Box<Direction>),
    Pipeline(Box<Pipeline>),
    MavpWarmup(mavp::Warmup),
    MavpCovered(mavp::covered::Covered),
    Bank { stages: Vec<StageState>, candidates: Vec<pipeline::Update> },
    TtmSqueeze,
}

#[allow(clippy::large_enum_variant, reason = "retain inline storage without an additional heap allocation")]
enum StageState {
    Smooth(Box<[Stage; 6]>),
    Mama(Box<HilbertActivity>),
    Initialized(Stage),
    Streak(Streak),
    GainLoss(GainLossActivity),
    Momentum(Momentum),
    Window(Box<Window>),
}

pub(crate) fn invalid_state() -> VolasError {
    VolasError::Value("invalid indicator state".into())
}

fn capacity_error() -> VolasError {
    capacity_overflow("indicator state")
}

fn clock_word(clock: Clock) -> f64 {
    f64::from(clock.code())
}

impl IndicatorCodec {
    pub fn new(kernel: IndicatorKernel, options: IndicatorOptions) -> Result<Self> {
        if let IndicatorKernel::MovingAverageDifference { fast, slow, signal, histogram } = kernel {
            let finite = |stage: MaStage| stage.kind().is_finite();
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
        if matches!(self.kernel, IndicatorKernel::TtmSqueeze { .. }) {
            return Ok(Body::TtmSqueeze);
        }
        if let Some(activity) = Activity::new(&self.kernel) {
            return Ok(Body::Activity(activity));
        }
        if let Some(spec) = PipelineSpec::of(&self.kernel) {
            return Ok(Body::Pipeline(Box::new(Pipeline::start(spec, rows, workspace)?)));
        }
        if let IndicatorKernel::Directional { line, period } = self.kernel {
            return Ok(Body::Direction(Box::new(Direction::new(line, period, rows))));
        }
        if let Some(spec) = self.kernel.window() {
            return Ok(Body::Window(Box::new(Window::new(spec.for_prefix(rows), self.kernel.composition(), workspace)?)));
        }
        if let Some(codec) = self.kernel.volatility() {
            return Ok(Body::Volatility(Box::new(VolatilityActivity::new(codec, rows, workspace)?)));
        }
        let specs = self.kernel.stage_specs().ok_or_else(invalid_state)?;
        if let StageSpecs::One(spec) = specs { return Ok(Body::Stage(spec.start(workspace)?)); }
        if matches!(specs, StageSpecs::Mavp { .. }) { return Ok(Body::MavpWarmup(mavp::Warmup::default())); }
        specs.start_bank(rows, workspace)
    }
    /// Restore a serialized checkpoint under the caller's admitted workspace.
    pub fn restore(&self, words: &[f64], workspace: &AdmittedWorkspace) -> Result<IndicatorState> {
        let at = |i| words[i];
        self.decode_words(Words { at: &at, start: 0, len: words.len() }, workspace)
    }

    fn decode_words(&self, reader: Words<'_>, workspace: &AdmittedWorkspace) -> Result<IndicatorState> {
        if let Some(codec) = self.kernel.smoothing() {
            let spec = self.kernel.stage_specs().expect("single smoothing stage").at(0);
            let (cursor, stage) = smoothing::read(spec, codec, self.options, reader)?;
            return Ok(self.assemble(cursor, Body::Stage(StageState::Smooth(Box::new([stage; 6])))));
        }
        if let Some(specs @ StageSpecs::Mavp { .. }) = self.kernel.stage_specs() {
            if mavp::covered::Covered::is_record(reader) {
                let (cursor, state) = mavp::covered::Covered::decode(self, specs, reader, None, workspace)?;
                return Ok(self.assemble(cursor, Body::MavpCovered(state)));
            }
            if mavp::Warmup::is_record(reader) {
                let (cursor, warmup) = mavp::Warmup::decode(specs, self.options, reader, workspace)?;
                return Ok(self.assemble(cursor, Body::MavpWarmup(warmup)));
            }
        }
        let (cursor, body) = self.read_header_and_body(reader)?;
        let decoded = if matches!(self.kernel, IndicatorKernel::TtmSqueeze { .. }) {
            if body.len != 0 { return Err(invalid_state()); }
            Body::TtmSqueeze
        } else if Activity::width(&self.kernel).is_some() {
            Body::Activity(Activity::read(&self.kernel, body, cursor).ok_or_else(invalid_state)?)
        } else if let Some(spec) = PipelineSpec::of(&self.kernel) {
            Body::Pipeline(Box::new(Pipeline::decode(spec, body, cursor, workspace)?))
        } else if let IndicatorKernel::Directional { line, period } = self.kernel {
            Body::Direction(Box::new(Direction::decode(line, period, body, cursor, workspace)?))
        } else if let Some(spec) = self.kernel.window() {
            let spec = spec.for_prefix(cursor.range().len());
            Body::Window(Box::new(Window::decode(spec, self.kernel.composition(), body, cursor, self.clock(), workspace)?))
        } else if let Some(codec) = self.kernel.volatility() {
            Body::Volatility(Box::new(VolatilityActivity::decode(codec, body, cursor, workspace)?))
        } else {
            let specs = self.kernel.stage_specs().ok_or_else(invalid_state)?;
            match specs {
                StageSpecs::One(spec) => Body::Stage(spec.decode(body, cursor, workspace)?),
                StageSpecs::Mavp { .. } => {
                    workspace.check(1, self.peak_state_bytes()?)?;
                    specs.decode_bank(usize::MAX, body, cursor, workspace)?
                }
                StageSpecs::Ppo(_) => {
                    specs.decode_bank(cursor.range().len(), body, cursor, workspace)?
                }
            }
        };
        Ok(self.assemble(cursor, decoded))
    }

    pub fn inspect_words(&self, len: usize, word_at: impl Fn(usize) -> f64) -> Result<IndicatorCursor> {
        let words = Words { at: &word_at, start: 0, len };
        if let Some(codec) = self.kernel.smoothing() {
            let spec = self.kernel.stage_specs().expect("single smoothing stage").at(0);
            return smoothing::read(spec, codec, self.options, words).map(|(cursor, _)| cursor);
        }
        self.inspect(words).map(|(cursor, _)| cursor)
    }

    fn read_header_and_body<'a>(&self, words: Words<'a>) -> Result<(IndicatorCursor, Words<'a>)> {
        if words.len < HEADER {
            return Err(invalid_state());
        }
        let prefix_sized = self.kernel.is_variable_width()
            && !matches!(
                self.kernel,
                IndicatorKernel::Mavp { .. } | IndicatorKernel::Directional { line: DirectionalLine::Adxr, .. }
            );
        let valid_width = if let IndicatorKernel::Directional { line: DirectionalLine::Adxr, period } = self.kernel {
            Direction::admits_width(period, words.len - HEADER)
        } else if let Some(codec) = self.kernel.volatility().filter(|codec| !codec.channel()) {
            VolatilityActivity::admits_width(codec, words.len - HEADER)
        } else {
            prefix_sized || words.len == self.kernel.sizes()?.0
        };
        if !valid_width {
            return Err(invalid_state());
        }
        let cursor = wire::read_standard_header(&self.binding, words)?;
        if prefix_sized && words.len != self.state_words_for_prefix(cursor.range().len())? {
            return Err(invalid_state());
        }
        Ok((cursor, words.sub(HEADER, words.len - HEADER)))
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
        let (cursor, body) = self.read_header_and_body(words)?;
        let valid = if matches!(self.kernel, IndicatorKernel::TtmSqueeze { .. }) {
            body.len == 0
        } else if Activity::width(&self.kernel).is_some() {
            Activity::read(&self.kernel, body, cursor).is_some()
        } else if let Some(spec) = PipelineSpec::of(&self.kernel) {
            spec.inspect(body, cursor)?;
            true
        } else if let IndicatorKernel::Directional { line, period } = self.kernel {
            Direction::inspect(line, period, body, cursor)
        } else if let Some(spec) = self.kernel.window() {
            spec.for_prefix(cursor.range().len()).inspect(body, cursor, self.kernel.composition(), self.clock())
        } else if let Some(codec) = self.kernel.volatility() {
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
        if self.kernel.smoothing().is_some() || self.kernel.volatility().is_some_and(VolatilityCodec::channel) {
            return self.kernel.sizes().map(|(words, _)| words);
        }
        self.kernel.prefix_body_sizes(rows)?.0.checked_add(HEADER).ok_or_else(capacity_error)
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
        if self.kernel.smoothing().is_some() || self.kernel.volatility().is_some_and(VolatilityCodec::channel) {
            return self.kernel.sizes().map(|(_, bytes)| bytes);
        }
        self.kernel.prefix_body_sizes(rows).map(|(_, bytes)| bytes)
    }

    /// Advance `state` by one absolute `row` from `input`.
    /// Returning `Err` or `IndicatorStep::ReplayRequired` leaves `state` and its debit unchanged.
    pub fn step(
        &self,
        state: &mut IndicatorState,
        input: IndicatorInput<'_>,
        row: usize,
        workspace: &AdmittedWorkspace,
    ) -> Result<IndicatorStep> {
        self.require_state(state)?;
        if input.columns.len() != self.kernel.inputs() {
            return Err(VolasError::Shape("incorrect number of indicator operands".into()));
        }
        let len = input.columns.first().map_or(0, |column| column.len());
        if input.columns.iter().any(|column| column.len() != len) {
            return Err(VolasError::Shape("indicator operand lengths differ".into()));
        }
        let local_row = row.checked_sub(input.origin)
            .filter(|&local| local < len)
            .ok_or_else(|| VolasError::Shape("row out of range for indicator input".into()))?;
        if state.cursor.next_row != row {
            return Err(invalid_state());
        }
        if matches!(&state.body, Body::TtmSqueeze) {
            return Ok(IndicatorStep::ReplayRequired);
        }
        if let Body::MavpCovered(activity) = &state.body {
            let keep_from = if activity.retained_to() == row { row + 1 } else { input.origin };
            let source = mavp::covered::MavpSource::new(
                input.columns[0],
                input.columns[1],
                input.origin..input.origin + len,
                keep_from,
            )?;
            let value = self.advance_mavp(state, &source, workspace)?;
            let scalar = value.map_or(Scalar::NA(DType::F64), Scalar::F64);
            return Ok(IndicatorStep::Value(scalar));
        }
        self.check_live_step(state, workspace)?;
        match state.step_input(row, RowInput::Columns { inputs: input.columns, row: local_row }, self.clock(), workspace) {
            Ok(value) => {
                let scalar = match self.output_dtype() {
                    DType::Bool => value.map_or(Scalar::NA(DType::Bool), |word| Scalar::Bool(decode_bool_word(word))),
                    _ => value.map_or(Scalar::NA(DType::F64), Scalar::F64),
                };
                Ok(IndicatorStep::Value(scalar))
            }
            Err(StepError::RescaleDeclined) => Ok(IndicatorStep::ReplayRequired),
            Err(StepError::Error(error)) => Err(crate::missing::input_error_at_row(error, row)),
        }
    }

    pub fn advance_row(&self, state: &mut IndicatorState, absolute: usize, values: &[Option<f64>],
        clock: Clock, workspace: &AdmittedWorkspace) -> Result<StepOutcome> {
        self.require_state(state)?;
        self.check_live_step(state, workspace)?;
        into_step_outcome(state.step(absolute, values, clock, workspace))
    }

    /// Advance from native numeric slots after validating their integer domains.
    pub fn advance_scalar_row(
        &self, state: &mut IndicatorState, absolute: usize, values: &[Scalar],
        clock: Clock, workspace: &AdmittedWorkspace,
    ) -> Result<StepOutcome> {
        self.require_state(state)?;
        self.check_live_step(state, workspace)?;
        into_step_outcome(state.step_input(absolute, RowInput::Scalars(values), clock, workspace))
    }

    /// Advance borrowed words from native numeric slots without eager float conversion.
    pub fn advance_scalar_words(
        &self, current: &[f64], candidate: &mut [f64], absolute: usize,
        values: &[Scalar], clock: Clock, workspace: &AdmittedWorkspace,
    ) -> Result<StepOutcome> {
        into_step_outcome(self.advance_input_words(current, candidate, absolute, RowInput::Scalars(values), clock, workspace))
    }

    fn advance_input_words(
        &self, current: &[f64], candidate: &mut [f64], absolute: usize,
        input: RowInput<'_>, clock: Clock, workspace: &AdmittedWorkspace,
    ) -> StepResult<Option<f64>> {
        input.check_width(self.kernel.inputs())?;
        if !matches!(self.kernel, IndicatorKernel::Increase { .. }) {
            input.validate_f64(absolute)?;
        }
        if (current.len() != candidate.len() && self.kernel.volatility().is_none_or(VolatilityCodec::channel))
            || self.ring_node_count()? != 0 {
            return Err(invalid_state().into());
        }
        let at = |i| current[i];
        let words = Words { at: &at, start: 0, len: current.len() };
        if let Some(codec) = self.kernel.smoothing() {
            let spec = self.kernel.stage_specs().expect("single smoothing stage").at(0);
            let (cursor, stage) = smoothing::read(spec, codec, self.options, words)?;
            let values = input.joint(1, self.options.nan_policy)?;
            let next = cursor.candidate(absolute, values[0].is_some())?;
            workspace.check(1, 0)?;
            let mut state = StageState::Smooth(Box::new([stage; 6]));
            let options = IndicatorOptions { recursive_clock: clock, ..self.options };
            let result = state.advance(spec, cursor, absolute, values[0], clock, options, workspace)?;
            let StageState::Smooth(stages) = state else { unreachable!("smoothing stage") };
            smoothing::write(codec, self.options, next, &stages[0], candidate);
            return Ok(result.map(|projection| projection.value));
        }
        let (cursor, indexed_body) = self.inspect(words)?;
        if let Some(mut activity) = Activity::read(&self.kernel, indexed_body, cursor) {
            cursor.candidate(absolute, false)?;
            let options = self.kernel.with_clock(self.options, clock);
            let (observed, result) = activity.advance(&self.kernel, cursor, absolute, input, options, workspace)?;
            let next = cursor.candidate(absolute, observed)?;
            workspace.check(1, 0)?;
            activity.write(&mut candidate[HEADER..], next);
            wire::write_standard_header(&self.binding, next, candidate);
            return Ok(result);
        }
        if let IndicatorKernel::Directional { line, period } = self.kernel {
            cursor.candidate(absolute, false)?;
            let mut options = self.options;
            options.recursive_clock = clock;
            let (observed, result) = Direction::advance_words(line, period, cursor, absolute, input,
                options, indexed_body, &mut candidate[HEADER..], workspace)?;
            let next = cursor.candidate(absolute, observed)?;
            wire::write_standard_header(&self.binding, next, candidate);
            return Ok(result);
        }
        if let Some(spec) = PipelineSpec::of(&self.kernel) {
            cursor.candidate(absolute, false)?;
            let mut options = self.options;
            options.recursive_clock = clock;
            let (observed, result) = spec.advance_words(cursor, absolute, input, options,
                &current[HEADER..], &mut candidate[HEADER..], workspace)?;
            let next = cursor.candidate(absolute, observed)?;
            wire::write_standard_header(&self.binding, next, candidate);
            return Ok(result);
        }
        let body = &current[HEADER..];
        let slots = self.kernel.inputs();
        let values = input.joint(slots, self.options.nan_policy)?;
        let values = &values[..slots];
        let observed = values.iter().all(Option::is_some);
        let next_cursor = cursor.candidate(absolute, observed)?;
        if self.kernel.volatility().is_some()
            && candidate.len() != self.state_words_for_prefix(next_cursor.range().len())?
        {
            return Err(invalid_state().into());
        }
        let next_body = &mut candidate[HEADER..];
        let result = if let Some(codec) = self.kernel.volatility() {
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
            let process = |destination: &mut [f64]| -> StepResult<Option<f64>> {
                let mut offset = 0;
                specs.advance(values, observed, |_, spec, value| {
                    let width = spec.word_len().expect("admitted stage width");
                    let words = offset..offset + width;
                    offset += width;
                    borrowed::advance_stage(spec, cursor, absolute, &[value], clock, self.options.nan_policy,
                        &body[words.clone()], &mut destination[words])
                })
            };
            if specs.len() > 1 {
                let mut scratch = [0.0; 2 * HilbertActivity::MAX_WORDS];
                let words = &mut scratch[..next_body.len()];
                let result = process(words)?;
                next_body.copy_from_slice(words);
                result
            } else {
                process(next_body)?
            }
        };
        wire::write_standard_header(&self.binding, next_cursor, candidate);
        Ok(result)
    }

    fn require_state(&self, state: &IndicatorState) -> Result<()> {
        if self.binding.map(f64::to_bits) != state.binding.map(f64::to_bits) { return Err(invalid_state()); }
        Ok(())
    }

    fn check_live_step(&self, state: &IndicatorState, workspace: &AdmittedWorkspace) -> Result<()> {
        let bytes = match &state.body {
            Body::MavpWarmup(_) | Body::MavpCovered(_) | Body::Direction(_) | Body::Window(_) | Body::Pipeline(_) | Body::Volatility(_) | Body::TtmSqueeze => 0,
            Body::Bank { .. } => {
                self.peak_state_bytes_for_prefix(state.cursor.range().len().saturating_add(1))?
            }
            _ => self.peak_state_bytes()?,
        };
        workspace.check(1, bytes)
    }
}
