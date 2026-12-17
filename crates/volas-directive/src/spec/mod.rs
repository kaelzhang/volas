//! Per-command metadata — the one owner of what a command line is: canonical
//! sub-command names, positional-argument defaults **and validation bounds**, operand
//! slots, and each line's structural facts ([`CommandSpec`]: history class, lookback,
//! row-position output, resume reach and coverage, bare usability). `bind` validates
//! against it once and stores the spec in the bound command, so `exec`, the resume
//! dispatch, `lookback` and `stringify` read the same facts and never re-derive them.

use std::borrow::Cow;
use volas_time::TimeFrame;
mod arg;
pub(crate) use arg::number_token;
pub use arg::{is_bare_command, ArgValue};
/// A positional-argument default. `Required` means the argument has no default
/// (the caller must supply it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ArgDefault {
    /// No default — required.
    Required,
    /// Integer default (periods).
    Int(usize),
    /// Float default (band multiples, KDJ seed).
    Float(f64),
    /// i64 default (e.g. trading days).
    I64(i64),
    /// Time-frame default (`hv`'s bar time frame).
    TimeFrame(TimeFrame),
}

impl ArgDefault {
    /// The default as a bound [`ArgValue`], used by `bind` to fill an omitted
    /// argument slot. `Required` has no default (the caller must supply it).
    pub fn value(&self) -> Option<ArgValue> {
        match self {
            ArgDefault::Required => None,
            ArgDefault::Int(n) => Some(ArgValue::Usize(*n)),
            ArgDefault::Float(f) => Some(ArgValue::F64(*f)),
            ArgDefault::I64(n) => Some(ArgValue::I64(*n)),
            ArgDefault::TimeFrame(tf) => Some(ArgValue::TimeFrame(*tf)),
        }
    }
}

/// A positional argument's legal domain — what values are a usable
/// *configuration* for this parameter. Checked once per supplied argument at
/// the exec boundary (defaults are valid by construction). The principle:
/// a value whose output is degenerate **by construction** — a no-signal column
/// (`ma:0` all-NaN, `cci:1` identically 0), a division-by-zero (`asi:0`), or an
/// arithmetic panic (`change:0`) — is an invalid configuration and errors,
/// while a merely *unusual* value (a period longer than the data: pure warm-up
/// NaN) stays legal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ArgBound {
    /// Integer >= `min`. `IntMin(1)` is the plain window / period / count
    /// (`0` would be a valid-shaped all-NaN column); `IntMin(2)` is the
    /// second-moment / regression family, whose formula is undefined or
    /// identically constant on a single sample.
    IntMin(usize),
    /// Integer within `[lo, hi]` — e.g. the TA-Lib matype selector (0..=8) or
    /// `mavp`'s period limits (whose cache allocates `max_period` slots, so it
    /// adopts TA-Lib's documented 100000 period ceiling).
    IntRange(usize, usize),
    /// i64 exactly one of the listed values (e.g. `increase`'s direction: +1
    /// rising / -1 falling; any other value can never match a run).
    OneOfI64(&'static [i64]),
    /// i64 >= `min` (e.g. `hv`'s annualization trading-days: 0 / negative
    /// would put 0 or NaN under the square root).
    I64Min(i64),
    /// Any finite float — band/deviation multipliers, sign-free like TA-Lib's
    /// `nbdev` (a negative multiplier flips the band; NaN/inf would poison the
    /// whole column silently).
    Finite,
    /// Finite float >= `lo` (e.g. SAR acceleration factors: TA-Lib's domain is
    /// non-negative; a negative factor walks the stop *away* from price).
    FloatMin(f64),
    /// Finite float > `lo` exclusive (e.g. `asi`'s limit-move divisor: the
    /// formula divides by it, so 0 yields ±inf).
    FloatGt(f64),
    /// Finite float within `[lo, hi]` (T3 vfactor 0..=1, KDJ seed 0..=100,
    /// MAMA limits 0.01..=0.99 — all TA-Lib / definitional domains).
    FloatRange(f64, f64),
    /// A bar time frame: one of the [`TimeFrame`] labels (`1m`, `15m`, `1h`, `1d`,
    /// `1w`, `1M`, …), parsed by the time-frame owner [`TimeFrame::from_label`].
    TimeFrame,
}

impl ArgBound {
    /// Parse a supplied argument token **once** against this bound, returning the
    /// typed [`ArgValue`] (validation and type conversion are the same single
    /// parse — there is no separate "validate then re-read" pass). `Err` carries
    /// the human-readable requirement (the caller adds command / position context).
    pub fn bind(&self, s: &str) -> std::result::Result<ArgValue, String> {
        match self {
            ArgBound::IntMin(min) => match s.parse::<usize>() {
                Ok(v) if v >= *min => Ok(ArgValue::Usize(v)),
                _ => Err(format!("must be an integer >= {min}")),
            },
            ArgBound::IntRange(lo, hi) => match s.parse::<usize>() {
                Ok(v) if v >= *lo && v <= *hi => Ok(ArgValue::Usize(v)),
                _ => Err(format!("must be an integer in [{lo}, {hi}]")),
            },
            ArgBound::OneOfI64(allowed) => match s.parse::<i64>() {
                Ok(v) if allowed.contains(&v) => Ok(ArgValue::I64(v)),
                _ => Err(format!(
                    "must be one of {}",
                    allowed
                        .iter()
                        .map(|v| v.to_string())
                        .collect::<Vec<_>>()
                        .join(" / ")
                )),
            },
            ArgBound::I64Min(min) => match s.parse::<i64>() {
                Ok(v) if v >= *min => Ok(ArgValue::I64(v)),
                _ => Err(format!("must be an integer >= {min}")),
            },
            ArgBound::Finite => match s.parse::<f64>() {
                Ok(v) if v.is_finite() => Ok(ArgValue::F64(v)),
                _ => Err("must be a finite number".to_string()),
            },
            ArgBound::FloatMin(lo) => match s.parse::<f64>() {
                Ok(v) if v.is_finite() && v >= *lo => Ok(ArgValue::F64(v)),
                _ => Err(format!("must be a finite number >= {lo}")),
            },
            ArgBound::FloatGt(lo) => match s.parse::<f64>() {
                Ok(v) if v.is_finite() && v > *lo => Ok(ArgValue::F64(v)),
                _ => Err(format!("must be a finite number > {lo}")),
            },
            ArgBound::FloatRange(lo, hi) => match s.parse::<f64>() {
                Ok(v) if v.is_finite() && v >= *lo && v <= *hi => Ok(ArgValue::F64(v)),
                _ => Err(format!("must be a number in [{lo}, {hi}]")),
            },
            ArgBound::TimeFrame => TimeFrame::from_label(s)
                .map(ArgValue::TimeFrame)
                .map_err(|_| "must be a time-frame label such as 1m / 15m / 1h / 1d / 1w / 1M".to_string()),
        }
    }
}

/// One positional argument: its default plus its validation bound, declared
/// together so the table below documents each parameter's meaning and domain
/// in a single place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Arg {
    pub default: ArgDefault,
    pub bound: ArgBound,
}

// --- argument constructors (the table's vocabulary) --------------------------
// Each names a parameter *kind*, so a spec arm reads as documentation:
// `p(20)` an optional window defaulting to 20; `p_req()` a required window;
// `p2(14)` a window needing >= 2 samples; `matype()` a TA-Lib MA selector;
// `mult(2.0)` a sign-free band multiplier; `frange/fmin/fgt` constrained floats.

/// Window / period / count argument with a default; >= 1.
const fn p(n: usize) -> Arg {
    Arg { default: ArgDefault::Int(n), bound: ArgBound::IntMin(1) }
}

/// Required window / period argument; >= 1.
const fn p_req() -> Arg {
    Arg { default: ArgDefault::Required, bound: ArgBound::IntMin(1) }
}

/// Second-moment / regression window with a default; >= 2 (variance, slope,
/// correlation and friends are undefined or identically constant on 1 sample).
const fn p2(n: usize) -> Arg {
    Arg { default: ArgDefault::Int(n), bound: ArgBound::IntMin(2) }
}

/// Required second-moment window; >= 2.
const fn p2_req() -> Arg {
    Arg { default: ArgDefault::Required, bound: ArgBound::IntMin(2) }
}

const fn min_req(min: usize) -> Arg {
    Arg { default: ArgDefault::Required, bound: ArgBound::IntMin(min) }
}

/// TA-Lib MA-type selector: 0 SMA, 1 EMA, 2 WMA, 3 DEMA, 4 TEMA, 5 TRIMA,
/// 6 KAMA, 7 MAMA, 8 T3.
const fn matype() -> Arg {
    Arg { default: ArgDefault::Int(0), bound: ArgBound::IntRange(0, 8) }
}

/// Required `mavp` period limit: >= 1 and <= TA-Lib's documented 100000 period
/// ceiling (the kernel's per-period cache allocates `max_period` slots, so an
/// unbounded value is a memory hazard). No dominant default — the caller supplies it.
const fn prange_req() -> Arg {
    Arg { default: ArgDefault::Required, bound: ArgBound::IntRange(1, 100_000) }
}

/// Sign-free finite multiplier (band / deviation multiples).
const fn mult(x: f64) -> Arg {
    Arg { default: ArgDefault::Float(x), bound: ArgBound::Finite }
}

/// Finite float bounded below (inclusive).
const fn fmin(x: f64, lo: f64) -> Arg {
    Arg { default: ArgDefault::Float(x), bound: ArgBound::FloatMin(lo) }
}

/// Finite float bounded below (exclusive).
const fn fgt(x: f64, lo: f64) -> Arg {
    Arg { default: ArgDefault::Float(x), bound: ArgBound::FloatGt(lo) }
}

/// Finite float within `[lo, hi]`.
const fn frange(x: f64, lo: f64, hi: f64) -> Arg {
    Arg { default: ArgDefault::Float(x), bound: ArgBound::FloatRange(lo, hi) }
}

/// i64 bounded below.
const fn i64min(x: i64, lo: i64) -> Arg {
    Arg { default: ArgDefault::I64(x), bound: ArgBound::I64Min(lo) }
}

/// i64 restricted to an explicit value set.
const fn one_of(x: i64, allowed: &'static [i64]) -> Arg {
    Arg { default: ArgDefault::I64(x), bound: ArgBound::OneOfI64(allowed) }
}

/// Bar time-frame argument.
const fn time_frame(tf: TimeFrame) -> Arg {
    Arg { default: ArgDefault::TimeFrame(tf), bound: ArgBound::TimeFrame }
}

/// `hv`'s default trading days per year (the US-equity convention).
pub(crate) const HV_TRADING_DAYS: i64 = 252;

/// `hv`'s default minutes of trading per day (a 24 h market).
pub(crate) const HV_SESSION_MINUTES: usize = 1440;

/// Minutes of regular trading per trading day: 1..=1440 (a day has 1440 minutes).
const fn session_minutes(n: usize) -> Arg {
    Arg { default: ArgDefault::Int(n), bound: ArgBound::IntRange(1, 1440) }
}

/// How a command's value at a row depends on the rows before it — the history class,
/// one structural fact per bound output line, read by every consumer: the missing-row
/// rule, the refresh's window recompute, resume dispatch and slice continuation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum History {
    /// A function of a fixed trailing window of its inputs whose computation carries
    /// nothing across windows: recomputing the window is exact.
    Window,
    /// A finite window whose full computation carries a running accumulator across the
    /// series (a sliding sum, sum of squares, weighted sum, …): a refresh resumes it from
    /// the kernel's state rather than recomputing its last window.
    Accumulating,
    /// A finite window whose values are counted from the history's start without
    /// carrying a recursive state across windows.
    Counted,
    /// Each value depends on every row before it (EMA / Wilder smoothing, cumulative
    /// lines, the Hilbert transform, SAR, …): it runs on the complete rows of its inputs
    /// (see `volas_compute::resume`).
    Recursive,
}

impl History {
    pub fn class(self) -> u8 {
        match self {
            History::Window => 1,
            History::Accumulating => 2,
            History::Counted | History::Recursive => 3,
        }
    }

    pub fn recursive(self) -> bool {
        matches!(self, History::Recursive)
    }
}

/// What continuing a cached column after new rows runs, beyond a recompute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resume {
    /// No carried state: a refresh recomputes (a trailing window, or the column).
    Recompute,
    /// A carried state continued over the new rows at once (no single-row step).
    Rows,
    /// A carried state continued one row at a time, with no allocation (the live path),
    /// or over several rows at once.
    Step,
}

/// A command's history rule: fixed, or decided by the generic moving averages it is
/// built of.
#[derive(Clone, Copy, Debug)]
enum HistoryRule {
    Fixed(History),
    /// `(period, matype)` argument positions of the generic moving averages this line
    /// runs: recursive when any selects a recursive average, else the fixed class.
    Averages(&'static [(usize, usize)], History),
}

/// A count of rows in a line's reach arithmetic. A period is any integer its slot
/// admits, so every sum and product here saturates: a reach past `usize` reads as more
/// rows than any frame holds — never as a wrapped, small count. [`MAX_LOOKBACK`] then
/// refuses such a directive where it is bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Rows(pub usize);

impl std::ops::Add for Rows {
    type Output = Rows;
    fn add(self, other: Rows) -> Rows { Rows(self.0.saturating_add(other.0)) }
}

impl std::ops::Add<usize> for Rows {
    type Output = Rows;
    fn add(self, other: usize) -> Rows { Rows(self.0.saturating_add(other)) }
}

impl std::ops::Add<Rows> for usize {
    type Output = Rows;
    fn add(self, other: Rows) -> Rows { Rows(self.saturating_add(other.0)) }
}

impl std::ops::Sub<usize> for Rows {
    type Output = Rows;
    fn sub(self, other: usize) -> Rows { Rows(self.0.saturating_sub(other)) }
}

impl std::ops::Mul<Rows> for usize {
    type Output = Rows;
    fn mul(self, other: Rows) -> Rows { Rows(self.saturating_mul(other.0)) }
}

impl std::ops::Mul<usize> for Rows {
    type Output = Rows;
    fn mul(self, other: usize) -> Rows { Rows(self.0.saturating_mul(other)) }
}

impl std::ops::Div<usize> for Rows {
    type Output = Rows;
    fn div(self, other: usize) -> Rows { Rows(self.0 / other) }
}

/// The longest lookback a directive may have: the most rows a frame holds
/// ([`volas_core::MAX_ROWS`]). A longer one can be met by no frame, so binding refuses
/// it ([`crate::bind`]) — and every reach derived from a bound directive's lookback (a
/// resume's, a recompute window's `2·(lookback + 1)`) is far inside `usize`.
pub const MAX_LOOKBACK: usize = volas_core::MAX_ROWS;

/// A command line's lookback, the history margin derived from its bound arguments.
pub type Lookback = fn(&[ArgValue]) -> Rows;

/// The command a line runs as under its bound arguments, with that command's own
/// arguments (`None` when it runs as itself).
pub type RunsAs = fn(&[ArgValue]) -> Option<(&'static str, Vec<ArgValue>)>;

/// Where a line's lookback comes from: its arguments, or a fixed count (a candlestick
/// pattern's average period, known when its spec is built).
#[derive(Clone, Copy, Debug)]
enum LookbackRule {
    Of(Lookback),
    Fixed(usize),
}

/// The metadata of one output line — a command and its canonical sub-command: its
/// argument domains and defaults, its operand slots, and the structural facts every
/// consumer reads from here alone — the history class, the lookback, whether its output
/// is a row position, how far a resume reads, which resume it has, and whether it can be
/// written bare. Built by [`command_spec`]; a bound command carries its own.
#[derive(Clone, Debug)]
pub struct CommandSpec {
    /// Per-position argument defaults + validation bounds.
    pub args: Cow<'static, [Arg]>,
    /// The `@` operand slots: each one's default column, or `""` for a required operand
    /// (`correl` / `beta` / `mavp`'s second series, `repeat`'s condition). A command
    /// takes at most this many operands.
    pub series: &'static [&'static str],
    history: HistoryRule,
    lookback: LookbackRule,
    emits_position: bool,
    reads_past: bool,
    resume_before: usize,
    resume_inputs: Option<Lookback>,
    resume: Resume,
    projected_difference: bool,
    /// Fixed position-clock window (ignores `Clock::Observations`).
    position_clock: bool,
    packed_window: bool,
    packed_ma: bool,
    bounded_batch: bool,
    output_dtype: volas_core::DType,
    native_operands: bool,
    /// Subset of `series` slots actually read by this sub-command (`None` = all slots).
    read_slots: Option<(u8, std::num::NonZeroU8)>,
    /// The recursive command a line runs as under the given arguments, with its
    /// arguments — `ma` at a recursive MA type is exactly that average's command.
    runs_as: Option<RunsAs>,
}

impl CommandSpec {
    /// A window line over `args` / `series` with no warm-up and no carried state; the
    /// table refines it.
    pub(crate) fn line(args: &'static [Arg], series: &'static [&'static str]) -> CommandSpec {
        CommandSpec::owned(Cow::Borrowed(args), series)
    }

    pub(crate) fn owned(args: Cow<'static, [Arg]>, series: &'static [&'static str]) -> CommandSpec {
        CommandSpec {
            args,
            series,
            history: HistoryRule::Fixed(History::Window),
            lookback: LookbackRule::Fixed(0),
            emits_position: false,
            reads_past: false,
            resume_before: 0,
            resume_inputs: None,
            resume: Resume::Recompute,
            projected_difference: false,
            position_clock: false,
            packed_window: false,
            packed_ma: false,
            bounded_batch: false,
            output_dtype: volas_core::DType::F64,
            native_operands: false,
            read_slots: None,
            runs_as: None,
        }
    }

    /// Its lookback.
    pub(crate) fn lookback(mut self, f: Lookback) -> Self {
        self.lookback = LookbackRule::Of(f);
        self
    }

    /// A fixed lookback.
    pub(crate) fn fixed_lookback(mut self, rows: usize) -> Self {
        self.lookback = LookbackRule::Fixed(rows);
        self
    }

    /// A finite window carried by a running accumulator.
    pub(crate) fn accumulating(mut self) -> Self {
        self.history = HistoryRule::Fixed(History::Accumulating);
        self
    }

    /// Recursive whatever its arguments.
    pub(crate) fn recursive(mut self) -> Self {
        self.history = HistoryRule::Fixed(History::Recursive);
        self.resume_before = 1;
        self
    }

    /// Built of generic moving averages at `slots`: recursive when one selects a
    /// recursive average, else accumulating.
    pub(crate) fn averages(mut self, slots: &'static [(usize, usize)]) -> Self {
        self.history = HistoryRule::Averages(slots, History::Accumulating);
        self
    }

    /// Its output is an absolute row position.
    pub(crate) fn position(mut self) -> Self {
        self.emits_position = true;
        self
    }

    /// Continuing it reads one row more than its lookback (KAMA's volatility sum, PSY's
    /// count of up days, the extremum-position window, SAR's bar before the previous
    /// one) — an accumulating line always does (the row its window drops).
    pub(crate) fn reads_past_lookback(mut self) -> Self {
        self.reads_past = true;
        self
    }

    /// A count over its window: class 3, kept by its window.
    pub(crate) fn counted(mut self) -> Self {
        self.history = HistoryRule::Fixed(History::Counted);
        self
    }

    /// It has a single-row step.
    pub(crate) fn step(mut self) -> Self {
        self.resume = Resume::Step;
        self
    }

    /// It continues over new rows at once only.
    pub(crate) fn rows(mut self) -> Self {
        self.resume = Resume::Rows;
        self
    }

    /// A difference of finite averages has a projected row kernel.
    fn projected_difference(mut self) -> Self {
        self.projected_difference = true;
        self
    }

    pub(crate) fn projects_difference(&self, args: &[ArgValue]) -> bool {
        self.projected_difference && match self.history {
            HistoryRule::Averages(slots, _) => slots.iter().all(|&(period, matype)| {
                volas_compute::metadata::MaStage::new(args[period].as_usize(), args[matype].as_usize())
                    .is_some_and(|stage| stage.reach() != 0)
            }),
            HistoryRule::Fixed(_) => true,
        }
    }

    /// Under some arguments it runs as another (recursive) command.
    pub(crate) fn runs_as(mut self, f: RunsAs) -> Self {
        self.runs_as = Some(f);
        self
    }

    /// Its finite window always counts physical row positions.
    pub(crate) fn position_clock(mut self) -> Self {
        self.position_clock = true;
        self
    }

    /// An exact comparison or truth operation over native inputs.
    pub(crate) fn native_boolean(mut self) -> Self {
        self.native_operands = true;
        self.output_dtype = volas_core::DType::Bool;
        self
    }

    #[allow(dead_code)]
    pub(crate) fn output_dtype(&self) -> volas_core::DType {
        self.output_dtype
    }

    /// Precision admission covers every declared Float64 input, including slots
    /// whose values do not participate in this output's window.
    pub(crate) fn precision_slots(&self) -> std::ops::Range<usize> {
        0..if self.native_operands { 0 } else { self.series.len() }
    }

    /// Declare the subset of `series` slots read by this sub-command.
    pub(crate) fn read_slots(mut self, slots: std::ops::Range<usize>) -> Self {
        let start = u8::try_from(slots.start).expect("slot index fits u8");
        let end = std::num::NonZeroU8::new(u8::try_from(slots.end).expect("slot end fits u8"))
            .expect("read_slots range is non-empty");
        self.read_slots = Some((start, end));
        self
    }

    pub(crate) fn bounded_batch(mut self) -> Self {
        self.bounded_batch = true;
        self
    }

    #[allow(dead_code)]
    pub(crate) fn has_bounded_batch(&self) -> bool {
        self.bounded_batch
    }

    pub(crate) fn packed_window(mut self) -> Self {
        self.packed_window = true;
        self
    }

    pub(crate) fn packed_ma(mut self) -> Self {
        self.packed_ma = true;
        self
    }

    /// Whether a batch output is exact from the trailing participating inputs.
    #[allow(dead_code)]
    pub(crate) fn bounded_window(&self, args: &[ArgValue]) -> bool {
        use volas_compute::resume::MaKind;

        let history = self.history(args);
        history != History::Recursive && (self.has_bounded_batch()
            || self.packed_window
            || self.packed_ma && matches!(
                MaKind::from_matype(volas_compute::generic_ma_type(args[0].as_usize(), args[1].as_usize())),
                Some(MaKind::Finite(_)),
            )
            || history == History::Window
                && (self.emits_position() || self.uses_position_clock() || self.lookback_of(args) == 0))
    }

    #[allow(dead_code)]
    pub(crate) fn uses_position_clock(&self) -> bool {
        self.position_clock
    }

    #[allow(dead_code)]
    pub(crate) fn read_slots_range(&self) -> std::ops::Range<usize> {
        match self.read_slots {
            Some((start, end)) => usize::from(start)..usize::from(end.get()),
            None => 0..self.series.len(),
        }
    }

    /// The history class under the bound arguments `args`.
    pub fn history(&self, args: &[ArgValue]) -> History {
        match self.history {
            HistoryRule::Fixed(h) => h,
            HistoryRule::Averages(slots, otherwise) => {
                let recursive = slots.iter().any(|&(p, m)| {
                    volas_compute::metadata::is_recursive_generic_ma(args[p].as_usize(), args[m].as_usize())
                });
                if recursive { History::Recursive } else { otherwise }
            }
        }
    }

    /// Whether the line is, by kind, a running accumulator — whatever its arguments: an
    /// accumulating line, or one of generic averages (even at a recursive type).
    pub fn accumulates(&self) -> bool {
        matches!(
            self.history,
            HistoryRule::Fixed(History::Accumulating) | HistoryRule::Averages(_, History::Accumulating)
        )
    }

    /// The retained history margin under the bound arguments `args`.
    pub fn lookback_of(&self, args: &[ArgValue]) -> usize {
        match self.lookback {
            LookbackRule::Of(f) => f(args).0,
            LookbackRule::Fixed(rows) => rows,
        }
    }

    /// Whether its output is an absolute row position (`maxindex` / `minindex` /
    /// `minmaxindex`), so it changes with where the series starts.
    pub fn emits_position(&self) -> bool {
        self.emits_position
    }

    /// Whether continuing it reads one row more than its lookback.
    pub fn reads_past(&self) -> bool {
        self.reads_past || self.accumulates()
    }

    /// Complete input rows a resume reads before its first new row.
    pub fn resume_reach(&self, args: &[ArgValue]) -> usize {
        if let Some(reads) = self.resume_inputs { return reads(args).0; }
        if self.reads_past() { self.lookback_of(args).saturating_add(1) } else { self.resume_before }
    }

    /// Prior inputs a finite-window kernel can read when continuing in place.
    pub(crate) fn window_resume_reach(&self, args: &[ArgValue]) -> usize {
        self.resume_reach(args).max(self.lookback_of(args))
    }

    pub(crate) fn resume_rows(mut self, rows: usize) -> Self {
        self.resume_before = rows;
        self
    }

    pub(crate) fn resume_inputs(mut self, reads: Lookback) -> Self {
        self.resume_inputs = Some(reads);
        self
    }

    /// The resume it has under the bound arguments `args`.
    pub fn resume(&self, args: &[ArgValue]) -> Resume {
        if let Some((name, args)) = self.runs_as_command(args) {
            return command_spec(name, None).map_or(Resume::Recompute, |spec| spec.resume(&args));
        }
        if self.projects_difference(args) { Resume::Step } else { self.resume }
    }

    /// The recursive command this line runs as under `args`, with its arguments.
    pub fn runs_as_command(&self, args: &[ArgValue]) -> Option<(&'static str, Vec<ArgValue>)> {
        self.runs_as.and_then(|f| f(args))
    }

    /// Whether the line can be written as a bare name (no colon, no arguments): every
    /// argument has a default, and every input a default column.
    pub fn usable_bare(&self) -> bool {
        self.args.iter().all(|a| a.default != ArgDefault::Required)
            && !self.series.is_empty()
            && self.series.iter().all(|s| !s.is_empty())
    }
}

mod validation;

pub use validation::{COMMANDS, canon_sub, is_command, normalize};

mod table;

pub use table::{canonical_outputs, command_spec};
