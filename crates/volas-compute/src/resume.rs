//! Typed indicator activity and the current mathematical checkpoint format.

use volas_core::budget::{
    capacity_overflow, MemoryBudget, MemoryHold, MemoryReservation,
};
use volas_core::{Column, DType, NanPolicy, PhysicalRow, Reduction, Result, Scalar, VolasError};
use crate::{Clock, IndicatorOptions};

pub use crate::buf::HeldVec;

/// Temporary M26 Expand–Migrate bridge allowing migrated `resume` entrypoints to
/// accept both `&mut MemoryReservation` (AR7) and unmigrated
/// `&mut volas_core::materialization::AllocSink<'_, '_>` until Step 10 Contract.
#[doc(hidden)]
pub trait ReservationArg {
    fn with_ar7_reservation<R>(
        &mut self,
        role: &'static str,
        f: impl FnOnce(&mut MemoryReservation) -> Result<R>,
    ) -> Result<R>;
}

impl ReservationArg for MemoryReservation {
    #[inline]
    fn with_ar7_reservation<R>(
        &mut self,
        _role: &'static str,
        f: impl FnOnce(&mut MemoryReservation) -> Result<R>,
    ) -> Result<R> {
        f(self)
    }
}

// M26 compat: deleted in Step 10 Contract
impl ReservationArg for volas_core::materialization::AllocSink<'_, '_> {
    fn with_ar7_reservation<R>(
        &mut self,
        role: &'static str,
        f: impl FnOnce(&mut MemoryReservation) -> Result<R>,
    ) -> Result<R> {
        let budget = MemoryBudget::try_tracked_with_quantum(1)?;
        let mut res = budget.try_reserve(0, role)?;
        let out = f(&mut res)?;
        drop(res);
        let peak = budget.report().peak_reserved_bytes;
        if peak > 0 {
            let _guard = self.reserve(1, u128::from(peak))?;
        }
        Ok(out)
    }
}

pub(crate) mod directional;
pub(crate) mod gain_loss;
pub(crate) mod hilbert;
pub(crate) mod row_input;
pub(crate) mod volatility_channel;
pub(crate) mod volume;

use gain_loss::{GainLossActivity, GainLossCodec};
use hilbert::HilbertActivity;
pub use batch::{CapturePlan, CaptureRequest, IndicatorCapture, IndicatorInput};
pub use retention::HistoryNeed;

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
mod classic;
pub(crate) use classic::step_kleene;
mod direction;
mod ema_oscillator;
mod kernel;
mod mavp;
pub use mavp::covered::MavpSource;
pub use crate::params::check_mavp_periods;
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

/// Interpret a Boolean projection word. Its validity is represented separately.
pub fn decode_bool_word(word: f64) -> bool { word != 0.0 }

use activity::{Activity, RowInput};
use classic::Streak;
use direction::Direction;
use kernel::KernelDispatch;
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

/// Canonical specification of a parameterless [`IndicatorKernel`] published for
/// downstream command tables and arity checks.
#[derive(Clone)]
pub struct KernelSpec {
    pub id: IndicatorKernel,
    pub name: &'static str,
    pub arity: usize,
}

/// Canonical table of parameterless [`IndicatorKernel`]s and their input arities.
pub const KERNEL_SPECS: &[KernelSpec] = &[
    KernelSpec { id: IndicatorKernel::TrueRange, name: "tr", arity: 3 },
    KernelSpec { id: IndicatorKernel::AveragePrice, name: "avgprice", arity: 4 },
    KernelSpec { id: IndicatorKernel::MedianPrice, name: "medprice", arity: 2 },
    KernelSpec { id: IndicatorKernel::TypicalPrice, name: "typprice", arity: 3 },
    KernelSpec { id: IndicatorKernel::WeightedClosePrice, name: "wclprice", arity: 3 },
    KernelSpec { id: IndicatorKernel::BalanceOfPower, name: "bop", arity: 4 },
    KernelSpec { id: IndicatorKernel::Kst, name: "kst", arity: 1 },
    KernelSpec { id: IndicatorKernel::CumulativeVolume(CumulativeVolume::Obv), name: "obv", arity: 2 },
    KernelSpec { id: IndicatorKernel::CumulativeVolume(CumulativeVolume::Ad), name: "ad", arity: 4 },
    KernelSpec { id: IndicatorKernel::CumulativeVolume(CumulativeVolume::Pvt), name: "pvt", arity: 2 },
    KernelSpec { id: IndicatorKernel::CumulativeVolume(CumulativeVolume::Nvi), name: "nvi", arity: 2 },
    KernelSpec { id: IndicatorKernel::CumulativeVolume(CumulativeVolume::Pvi), name: "pvi", arity: 2 },
    KernelSpec { id: IndicatorKernel::CumulativeVolume(CumulativeVolume::Wad), name: "wad", arity: 3 },
];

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

pub use row_input::IndicatorCursor;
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
    Stage(Box<StageState>),
    Window(Box<Window>),
    Volatility(Box<VolatilityActivity>),
    Activity(Box<Activity>),
    Direction(Box<Direction>),
    Pipeline(Box<Pipeline>),
    MavpWarmup(mavp::Warmup),
    MavpCovered(mavp::covered::Covered),
    Bank {
        stages: Vec<StageState>,
        candidates: Vec<pipeline::Update>,
        // Drop backing Vecs above before refunding their MemoryHolds (AR7 §5.2).
        _holds: [MemoryHold; 2],
    },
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

    pub fn start(&self, history_start: usize, res: &mut impl ReservationArg) -> Result<IndicatorState> {
        res.with_ar7_reservation("indicator state", |res| self.start_prefix(history_start, 0, res))
    }

    fn start_prefix(&self, history_start: usize, rows: usize, res: &mut MemoryReservation) -> Result<IndicatorState> {
        let body = self.start_body(rows, res)?;
        Ok(self.assemble(IndicatorCursor::new(history_start), body))
    }

    fn assemble(&self, cursor: IndicatorCursor, body: Body) -> IndicatorState {
        IndicatorState { kernel: self.kernel.clone(), options: self.options, binding: self.binding, cursor, body }
    }

    fn start_body(&self, rows: usize, res: &mut MemoryReservation) -> Result<Body> {
        match self.kernel.dispatch()? {
            KernelDispatch::TtmSqueeze => Ok(Body::TtmSqueeze),
            KernelDispatch::Activity => Ok(Body::Activity(Box::new(Activity::new(&self.kernel).expect("activity kernel")))),
            KernelDispatch::Pipeline(spec) => Ok(Body::Pipeline(Box::new(Pipeline::start(spec, rows, res)?))),
            KernelDispatch::Direction { line, period } => Ok(Body::Direction(Box::new(Direction::new(line, period, rows)))),
            KernelDispatch::Window(spec) => {
                Ok(Body::Window(Box::new(Window::new(spec.for_prefix(rows), self.kernel.composition(), res)?)))
            }
            KernelDispatch::Volatility(codec) => {
                Ok(Body::Volatility(Box::new(VolatilityActivity::new(codec, rows, res)?)))
            }
            KernelDispatch::Stages(StageSpecs::One(spec)) => Ok(Body::Stage(Box::new(spec.start(res)?))),
            KernelDispatch::Stages(StageSpecs::Mavp { .. }) => Ok(Body::MavpWarmup(mavp::Warmup::default())),
            KernelDispatch::Stages(specs) => specs.start_bank(rows, res),
        }
    }
    /// Restore a serialized checkpoint under the caller's reservation.
    pub fn restore(&self, words: &[f64], res: &mut impl ReservationArg) -> Result<IndicatorState> {
        res.with_ar7_reservation("indicator state", |res| {
            let at = |i| words[i];
            self.decode_words(Words { at: &at, start: 0, len: words.len() }, res)
        })
    }

    fn decode_words(&self, reader: Words<'_>, res: &mut MemoryReservation) -> Result<IndicatorState> {
        if let Some(codec) = self.kernel.smoothing() {
            let spec = self.kernel.stage_specs().expect("single smoothing stage").at(0);
            let (cursor, stage) = smoothing::read(spec, codec, self.options, reader)?;
            return Ok(self.assemble(cursor, Body::Stage(Box::new(StageState::Smooth(Box::new([stage; 6]))))));
        }
        if let Some(specs @ StageSpecs::Mavp { .. }) = self.kernel.stage_specs() {
            if mavp::covered::Covered::is_record(reader) {
                let (cursor, state) = mavp::covered::Covered::decode(self, specs, reader, None, res)?;
                return Ok(self.assemble(cursor, Body::MavpCovered(state)));
            }
            if mavp::Warmup::is_record(reader) {
                let (cursor, warmup) = mavp::Warmup::decode(specs, self.options, reader, res)?;
                return Ok(self.assemble(cursor, Body::MavpWarmup(warmup)));
            }
        }
        let (cursor, body) = self.read_header_and_body(reader)?;
        let decoded = match self.kernel.dispatch()? {
            KernelDispatch::TtmSqueeze => {
                if body.len != 0 { return Err(invalid_state()); }
                Body::TtmSqueeze
            }
            KernelDispatch::Activity => {
                Body::Activity(Box::new(Activity::read(&self.kernel, body, cursor).ok_or_else(invalid_state)?))
            }
            KernelDispatch::Pipeline(spec) => {
                Body::Pipeline(Box::new(Pipeline::decode(spec, body, cursor, res)?))
            }
            KernelDispatch::Direction { line, period } => {
                Body::Direction(Box::new(Direction::decode(line, period, body, cursor, res)?))
            }
            KernelDispatch::Window(spec) => {
                let spec = spec.for_prefix(cursor.range().len());
                Body::Window(Box::new(Window::decode(spec, self.kernel.composition(), body, cursor, self.clock(), res)?))
            }
            KernelDispatch::Volatility(codec) => {
                Body::Volatility(Box::new(VolatilityActivity::decode(codec, body, cursor, res)?))
            }
            KernelDispatch::Stages(StageSpecs::One(spec)) => Body::Stage(Box::new(spec.decode(body, cursor, res)?)),
            KernelDispatch::Stages(specs @ StageSpecs::Mavp { .. }) => {
                specs.decode_bank(usize::MAX, body, cursor, res)?
            }
            KernelDispatch::Stages(specs @ StageSpecs::Ppo(_)) => {
                specs.decode_bank(cursor.range().len(), body, cursor, res)?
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
        let valid = match self.kernel.dispatch()? {
            KernelDispatch::TtmSqueeze => body.len == 0,
            KernelDispatch::Activity => Activity::read(&self.kernel, body, cursor).is_some(),
            KernelDispatch::Pipeline(spec) => {
                spec.inspect(body, cursor)?;
                true
            }
            KernelDispatch::Direction { line, period } => Direction::inspect(line, period, body, cursor),
            KernelDispatch::Window(spec) => {
                spec.for_prefix(cursor.range().len()).inspect(body, cursor, self.kernel.composition(), self.clock())
            }
            KernelDispatch::Volatility(codec) => VolatilityActivity::inspect(codec, body, cursor),
            KernelDispatch::Stages(specs) => {
                let mut offset = 0;
                let mut valid = true;
                for i in 0..specs.len() {
                    let spec = specs.at_prefix(i, cursor.range().len());
                    let width = spec.word_len()?;
                    valid &= spec.inspect(body.sub(offset, width), cursor);
                    offset += width;
                }
                valid
            }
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
        row: PhysicalRow,
        res: &mut impl ReservationArg,
    ) -> Result<IndicatorStep> {
        res.with_ar7_reservation("indicator step", |res| {
            let origin = input.origin.0;
            let row = row.0;
            self.require_state(state)?;
            if input.columns.len() != self.kernel.inputs() {
                return Err(VolasError::Shape("incorrect number of indicator operands".into()));
            }
            let len = input.columns.first().map_or(0, |column| column.len());
            if input.columns.iter().any(|column| column.len() != len) {
                return Err(VolasError::Shape("indicator operand lengths differ".into()));
            }
            let local_row = row.checked_sub(origin)
                .filter(|&local| local < len)
                .ok_or_else(|| VolasError::Shape("row out of range for indicator input".into()))?;
            if state.cursor.next_row != row {
                return Err(invalid_state());
            }
            if matches!(self.kernel, IndicatorKernel::Increase { .. }) {
                crate::missing::validate_numeric_shapes(input.columns, &(local_row..local_row + 1), origin)?;
            } else {
                crate::missing::validate_inputs_at(
                    input.columns,
                    &(local_row..local_row + 1),
                    origin,
                    crate::missing::KernelClock::Pointwise,
                    volas_core::NanPolicy::Propagate,
                )?;
            }
            if matches!(&state.body, Body::TtmSqueeze) {
                return Ok(IndicatorStep::ReplayRequired);
            }
            if let Body::MavpCovered(activity) = &state.body {
                let keep_from = if activity.retained_to() == row { row + 1 } else { origin };
                let source = mavp::covered::MavpSource::new(
                    input.columns[0],
                    input.columns[1],
                    origin..origin + len,
                    keep_from,
                )?;
                let value = self.advance_mavp(state, &source, res)?;
                let scalar = value.map_or(Scalar::NA(DType::F64), Scalar::F64);
                return Ok(IndicatorStep::Value(scalar));
            }
            match state.step_input(row, RowInput::Columns { inputs: input.columns, row: local_row }, self.clock(), res) {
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
        })
    }

    pub fn advance_row(
        &self,
        state: &mut IndicatorState,
        absolute: usize,
        values: &[Option<f64>],
        clock: Clock,
        res: &mut impl ReservationArg,
    ) -> Result<StepOutcome> {
        res.with_ar7_reservation("indicator step", |res| {
            self.require_state(state)?;
            into_step_outcome(state.step(absolute, values, clock, res))
        })
    }

    /// Advance `state` by one absolute row from native numeric scalars without allocating columns.
    pub fn advance_scalar_row(
        &self,
        state: &mut IndicatorState,
        absolute: usize,
        values: &[Scalar],
        clock: Clock,
        res: &mut impl ReservationArg,
    ) -> Result<StepOutcome> {
        res.with_ar7_reservation("indicator step", |res| {
            self.require_state(state)?;
            if matches!(&state.body, Body::TtmSqueeze | Body::MavpCovered(_)) {
                return Ok(StepOutcome::RescaleDeclined);
            }
            let input = RowInput::Scalars(values);
            input.check_width(self.kernel.inputs())?;
            if !matches!(self.kernel, IndicatorKernel::Increase { .. }) {
                input.validate_f64(absolute)?;
            }
            into_step_outcome(state.step_input(absolute, input, clock, res))
                .map_err(|error| crate::missing::input_error_at_row(error, absolute))
        })
    }

    fn require_state(&self, state: &IndicatorState) -> Result<()> {
        if self.binding.map(f64::to_bits) != state.binding.map(f64::to_bits) { return Err(invalid_state()); }
        Ok(())
    }
}
