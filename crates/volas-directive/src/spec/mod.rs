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

/// A command line's lookback (warm-up rows) from its bound arguments.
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

    /// Declare the subset of `series` slots read by this sub-command.
    pub(crate) fn read_slots(mut self, slots: std::ops::Range<usize>) -> Self {
        let start = u8::try_from(slots.start).expect("slot index fits u8");
        let end = std::num::NonZeroU8::new(u8::try_from(slots.end).expect("slot end fits u8"))
            .expect("read_slots range is non-empty");
        self.read_slots = Some((start, end));
        self
    }

    pub(crate) fn uses_position_clock(&self) -> bool {
        self.position_clock
    }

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

    /// The lookback under the bound arguments `args`: the rows before its first value.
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

/// Canonicalize a sub-command alias (e.g. `macd.dif` -> main, `boll.u` ->
/// `upper`). Returns the canonical sub, or `None` for the main command.
pub fn canon_sub<'a>(name: &str, sub: Option<&'a str>) -> Option<Cow<'a, str>> {
    let sub = sub.map(ascii_lowercase);
    match (name, sub.as_deref()) {
        ("macd" | "macdext" | "macdfix", None | Some("dif")) => None,
        ("macd" | "macdext" | "macdfix", Some("s" | "signal" | "dea")) => Some("signal".into()),
        ("macd" | "macdext" | "macdfix", Some("h" | "histogram" | "macd")) => {
            Some("histogram".into())
        }
        ("aroon", Some("u" | "up")) => Some("up".into()),
        ("aroon", Some("d" | "down")) => Some("down".into()),
        ("stoch", Some("k" | "slowk")) => Some("k".into()),
        ("stoch", Some("d" | "slowd")) => Some("d".into()),
        ("stochf", Some("k" | "fastk")) => Some("k".into()),
        ("stochf", Some("d" | "fastd")) => Some("d".into()),
        ("stochrsi", Some("k" | "fastk")) => Some("k".into()),
        ("stochrsi", Some("d" | "fastd")) => Some("d".into()),
        ("boll" | "donchian", None | Some("middle" | "m")) => None,
        ("boll" | "donchian", Some("u" | "upper")) => Some("upper".into()),
        ("boll" | "donchian", Some("l" | "lower")) => Some("lower".into()),
        ("accbands", None | Some("middle" | "m")) => None,
        ("accbands", Some("u" | "upper")) => Some("upper".into()),
        ("accbands", Some("l" | "lower")) => Some("lower".into()),
        // Hilbert multi-output lines: primary line is the main command.
        ("ht_phasor", None | Some("i" | "inphase")) => None,
        ("ht_phasor", Some("q" | "quad" | "quadrature")) => Some("quadrature".into()),
        ("ht_sine", None | Some("sine")) => None,
        ("ht_sine", Some("lead" | "leadsine")) => Some("leadsine".into()),
        ("mama", None | Some("mama")) => None,
        ("mama", Some("fama")) => Some("fama".into()),
        // DMA (China 平行线差): the DDD difference line is the main command; AMA is its signal.
        ("dma", None | Some("ddd")) => None,
        ("dma", Some("ama")) => Some("ama".into()),
        // Vortex has no primary line — both outputs are required sub-commands.
        ("vortex", Some("p" | "plus")) => Some("plus".into()),
        ("vortex", Some("m" | "minus")) => Some("minus".into()),
        // Keltner: middle line (main) plus upper / lower bands.
        ("keltner", None | Some("middle" | "m")) => None,
        ("keltner", Some("u" | "upper")) => Some("upper".into()),
        ("keltner", Some("l" | "lower")) => Some("lower".into()),
        // Pivot Points: the pivot itself is the main line; the R/S levels are sub-commands.
        ("pivot_points", None | Some("p" | "pp")) => None,
        // Ichimoku: five required lines, no primary — accept the English aliases too.
        ("ichimoku", Some("tenkan" | "conversion")) => Some("tenkan".into()),
        ("ichimoku", Some("kijun" | "base")) => Some("kijun".into()),
        ("ichimoku", Some("senkou_a" | "span_a")) => Some("senkou_a".into()),
        ("ichimoku", Some("senkou_b" | "span_b")) => Some("senkou_b".into()),
        ("ichimoku", Some("chikou" | "lagging")) => Some("chikou".into()),
        // Supertrend: the trailing line is the main output; `.direction` gives the +1/−1 trend.
        ("supertrend", None | Some("line")) => None,
        ("supertrend", Some("direction" | "trend" | "d")) => Some("direction".into()),
        _ => sub,
    }
}

/// Every command name (the indicator vocabulary), as an enumerable list — the
/// single source `is_command` checks against and `scripts/count_indicators.py`
/// derives the documented indicator count from, so README / INDICATORS.md never
/// drift from the actual command set.
pub const COMMANDS: &[&str] = &[
    "ma", "ema", "smma", "apo", "ppo", "macdext", "macdfix", "wma", "dema", "tema",
    "trima", "t3", "kama", "mavp", "sar", "sarext", "accbands", "macd", "boll", "bbw",
    "rsv", "kdj", "rsi", "bbi", "psy", "pvt", "nvi", "pvi", "dpo", "cmf",
    "chop", "kst", "emv", "mass_index", "efi", "tsi", "crsi", "bias", "dma", "vortex",
    "brar", "vr", "coppock", "relative_vigor", "dkx", "wvad", "cdp", "mike", "keltner",
    "stoch_momentum", "ttm_squeeze", "pivot_points", "ichimoku", "wad", "asi", "supertrend",
    "tr", "atr", "llv", "hhv", "donchian", "hv", "increase", "style", "repeat", "change",
    "mom", "roc", "rocp", "rocr", "rocr100", "willr", "cmo", "cci", "trix", "imi", "mfi",
    "ultosc", "stoch", "stochf", "stochrsi", "plus_dm", "minus_dm", "plus_di", "minus_di",
    "dx", "adx", "adxr", "aroon", "aroonosc", "sum", "maxindex", "minindex", "minmax",
    "minmaxindex", "natr", "bop", "midpoint", "midprice", "linearreg", "linearreg_slope",
    "linearreg_intercept", "linearreg_angle", "tsf", "var", "stddev", "correl", "beta",
    "median", "quantile", "rank", "skew", "kurt", "sem",
    "vwma", "alma", "hma", "swma", "cog", "dev", "rci", "iii", "kcw", "mode",
    "pivothigh", "pivotlow",
    "obv", "ad", "adosc", "avgprice", "medprice", "typprice", "wclprice", "ht_dcperiod",
    "ht_dcphase", "ht_phasor", "ht_sine", "ht_trendline", "ht_trendmode", "mama",
];

/// Whether `name` is a known command (regardless of sub-command).
pub fn is_command(name: &str) -> bool {
    COMMANDS.contains(&name)
}

/// Canonicalize a command name: case-insensitive, with `cdl` aliased to the
/// `style` candlestick namespace. Borrows for the common already-lowercase case
/// (every built-in name), so binding an ordinary command costs no allocation.
pub fn normalize(name: &str) -> Cow<'_, str> {
    if name.eq_ignore_ascii_case("cdl") {
        Cow::Borrowed("style")
    } else {
        ascii_lowercase(name)
    }
}

fn ascii_lowercase(token: &str) -> Cow<'_, str> {
    if token.bytes().any(|b| b.is_ascii_uppercase()) {
        Cow::Owned(token.to_ascii_lowercase())
    } else {
        Cow::Borrowed(token)
    }
}

mod table;

pub use table::command_spec;

#[cfg(test)]
mod tests {
    use super::*;

    /// Every output line: each command with no sub-command and with every sub-command
    /// token the table names.
    fn every_line() -> Vec<(String, Option<String>, CommandSpec)> {
        let src = include_str!("table.rs");
        let mut tokens: Vec<String> = Vec::new();
        for part in src.split('"').skip(1).step_by(2) {
            if !part.is_empty() && part.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_') {
                tokens.push(part.to_string());
            }
        }
        let mut out = Vec::new();
        for &c in COMMANDS {
            for sub in std::iter::once(None).chain(tokens.iter().map(|t| Some(t.clone()))) {
                if let Some(spec) = command_spec(c, sub.as_deref()) {
                    if !out.iter().any(|(n, s, _): &(String, Option<String>, CommandSpec)| n == c && *s == sub) {
                        out.push((c.to_string(), sub, spec));
                    }
                }
            }
        }
        out
    }

    /// The bound default arguments of a line (a required argument at its bound's
    /// minimum).
    fn defaults(spec: &CommandSpec) -> Vec<ArgValue> {
        spec.args
            .iter()
            .map(|a| {
                a.default.value().unwrap_or_else(|| match a.bound {
                    ArgBound::IntMin(m) | ArgBound::IntRange(m, _) => ArgValue::Usize(m.max(2)),
                    _ => unreachable!("every required argument is an integer"), // LCOV_EXCL_LINE
                })
            })
            .collect()
    }

    /// A recursive line never emits a row position: the missing-row rule maps its
    /// outputs back by row, which a position-valued output would not survive. And every
    /// line's facts hold together: a position output, a resume that reads past the
    /// lookback, a resume of the class it declares.
    #[test]
    fn the_line_facts_hold_together() {
        let lines = every_line();
        assert!(lines.len() > 150, "{}", lines.len());
        let mut recursive = 0;
        for (name, sub, spec) in &lines {
            let args = defaults(spec);
            let history = spec.history(&args);
            recursive += usize::from(history == History::Recursive);
            assert!(!(history == History::Recursive && spec.emits_position()), "{name}.{sub:?}");
            if spec.accumulates() || spec.emits_position() {
                assert!(spec.reads_past(), "{name}.{sub:?}");
            }
            // a line that steps is recursive or carries a running state, or a formula of
            // its own row (the stateless price transforms and the momentum family)
            let _ = spec.lookback_of(&args);
            if spec.resume(&args) == Resume::Rows {
                assert!(history == History::Recursive || spec.accumulates() || spec.emits_position() || (history == History::Window && spec.resume_reach(&args) == 0), "{name}.{sub:?}");
            }
        }
        assert!(recursive >= 47, "{recursive}");
    }

    /// The history class is the bound sub-line's: `stochf.k` is a pure window whatever
    /// its unused D-line type, `stoch.k` reads only its %K smoothing, and a generic
    /// average decides by its own (period, type).
    #[test]
    fn the_history_class_is_the_lines() {
        let u = ArgValue::Usize;
        let k = command_spec("stochf", Some("k")).unwrap();
        assert_eq!(k.history(&[u(5), u(3), u(1)]), History::Window);
        let d = command_spec("stochf", Some("d")).unwrap();
        assert_eq!(d.history(&[u(5), u(3), u(1)]), History::Recursive);
        assert_eq!(d.history(&[u(5), u(3), u(0)]), History::Accumulating);
        let sk = command_spec("stoch", Some("k")).unwrap();
        assert_eq!(sk.history(&[u(5), u(3), u(0), u(3), u(1)]), History::Accumulating);
        let sd = command_spec("stoch", Some("d")).unwrap();
        assert_eq!(sd.history(&[u(5), u(3), u(0), u(3), u(1)]), History::Recursive);
        let ma = command_spec("ma", None).unwrap();
        assert_eq!(ma.history(&[u(5), u(1)]), History::Recursive);
        assert_eq!(ma.history(&[u(1), u(1)]), History::Accumulating); // period 1: the identity
        assert_eq!(ma.resume(&[u(5), u(7)]), Resume::Step); // MAMA can step once seeded
        assert_eq!(ma.resume(&[u(5), u(1)]), Resume::Step); // EMA steps
        assert_eq!(ma.runs_as_command(&[u(5), u(0)]), None);
        let apo = command_spec("apo", None).unwrap();
        assert_eq!(apo.resume(&[u(2), u(3), u(1)]), Resume::Rows);
        let srd = command_spec("stochrsi", Some("d")).unwrap();
        assert_eq!(srd.resume(&[u(14), u(5), u(3), u(0)]), Resume::Rows);
        assert_eq!(srd.resume(&[u(14), u(5), u(3), u(2)]), Resume::Rows);
    }

    #[test]
    fn the_spec_reports_the_bound_composite_row_kernel() {
        for (name, sub, args, expected) in [
            ("apo", None, &[2, 6, 0][..], Resume::Step),
            ("apo", None, &[1, 1, 1][..], Resume::Step),
            ("apo", None, &[2, 6, 1][..], Resume::Rows),
            ("ppo", None, &[2, 6, 0][..], Resume::Rows),
            ("macdext", None, &[2, 0, 6, 5][..], Resume::Step),
            ("macdext", Some("signal"), &[2, 0, 6, 5, 3, 1][..], Resume::Rows),
            ("macdext", Some("histogram"), &[2, 0, 6, 5, 3, 2][..], Resume::Step),
            ("dma", Some("ama"), &[2, 6, 3][..], Resume::Step),
        ] {
            let spec = command_spec(name, sub).unwrap();
            let args: Vec<_> = args.iter().copied().map(ArgValue::Usize).collect();
            assert_eq!(spec.resume(&args), expected, "{name}.{sub:?} {args:?}");
        }
    }

    /// A bare name is usable when every argument and every input has a default.
    #[test]
    fn bare_usability() {
        assert!(command_spec("obv", None).unwrap().usable_bare());
        assert!(command_spec("boll", None).unwrap().usable_bare());
        assert!(!command_spec("ema", None).unwrap().usable_bare()); // required period
        assert!(!command_spec("repeat", None).unwrap().usable_bare()); // required operand
        assert!(!command_spec("correl", None).unwrap().usable_bare());
    }

    /// Each argument constructor pairs its default with its kind's bound. (The table
    /// evaluates them at compile time; this checks the pairing itself.)
    #[test]
    fn argument_constructors_pair_default_and_bound() {
        use ArgBound as B;
        use ArgDefault as D;
        let arg = |default, bound| Arg { default, bound };
        assert_eq!(p(3), arg(D::Int(3), B::IntMin(1)));
        assert_eq!(p_req(), arg(D::Required, B::IntMin(1)));
        assert_eq!(p2(4), arg(D::Int(4), B::IntMin(2)));
        assert_eq!(p2_req(), arg(D::Required, B::IntMin(2)));
        assert_eq!(matype(), arg(D::Int(0), B::IntRange(0, 8)));
        assert_eq!(prange_req(), arg(D::Required, B::IntRange(1, 100_000)));
        assert_eq!(mult(2.0), arg(D::Float(2.0), B::Finite));
        assert_eq!(fmin(0.5, 0.0), arg(D::Float(0.5), B::FloatMin(0.0)));
        assert_eq!(fgt(3.0, 0.0), arg(D::Float(3.0), B::FloatGt(0.0)));
        assert_eq!(frange(0.7, 0.0, 1.0), arg(D::Float(0.7), B::FloatRange(0.0, 1.0)));
        assert_eq!(i64min(252, 1), arg(D::I64(252), B::I64Min(1)));
        assert_eq!(one_of(1, &[-1, 1]), arg(D::I64(1), B::OneOfI64(&[-1, 1])));
        assert_eq!(time_frame(TimeFrame::Day1), arg(D::TimeFrame(TimeFrame::Day1), B::TimeFrame));
        assert_eq!(session_minutes(1440), arg(D::Int(1440), B::IntRange(1, 1440)));
    }

    #[test]
    fn arg_default_value_per_kind() {
        assert_eq!(ArgDefault::Required.value(), None);
        assert_eq!(ArgDefault::Int(12).value(), Some(ArgValue::Usize(12)));
        assert_eq!(ArgDefault::Float(2.5).value(), Some(ArgValue::F64(2.5)));
        assert_eq!(ArgDefault::I64(-1).value(), Some(ArgValue::I64(-1)));
        assert_eq!(
            ArgDefault::TimeFrame(TimeFrame::Min15).value(),
            Some(ArgValue::TimeFrame(TimeFrame::Min15))
        );
    }

    #[test]
    fn arg_bound_bind_per_kind() {
        // Each kind parses once into its typed value, rejecting out-of-domain tokens.
        // IntMin: the period rule (>= 1) and the second-moment rule (>= 2).
        assert_eq!(ArgBound::IntMin(1).bind("1"), Ok(ArgValue::Usize(1)));
        assert!(ArgBound::IntMin(1).bind("0").is_err());
        assert!(ArgBound::IntMin(1).bind("-3").is_err()); // not a usize
        assert!(ArgBound::IntMin(1).bind("abc").is_err());
        assert!(ArgBound::IntMin(2).bind("2").is_ok());
        assert!(ArgBound::IntMin(2).bind("1").is_err());
        // IntRange: matype selector / mavp period ceiling.
        assert_eq!(ArgBound::IntRange(0, 8).bind("0"), Ok(ArgValue::Usize(0)));
        assert!(ArgBound::IntRange(0, 8).bind("8").is_ok());
        assert!(ArgBound::IntRange(0, 8).bind("9").is_err());
        // OneOfI64: increase's ±1 direction.
        assert_eq!(ArgBound::OneOfI64(&[-1, 1]).bind("-1"), Ok(ArgValue::I64(-1)));
        assert!(ArgBound::OneOfI64(&[-1, 1]).bind("0").is_err());
        assert!(ArgBound::OneOfI64(&[-1, 1]).bind("x").is_err());
        // I64Min: hv trading days.
        assert_eq!(ArgBound::I64Min(1).bind("252"), Ok(ArgValue::I64(252)));
        assert!(ArgBound::I64Min(1).bind("0").is_err());
        // Finite: multipliers take any sign but never NaN / inf.
        assert_eq!(ArgBound::Finite.bind("-2.5"), Ok(ArgValue::F64(-2.5)));
        assert!(ArgBound::Finite.bind("nan").is_err());
        assert!(ArgBound::Finite.bind("inf").is_err());
        // FloatMin / FloatGt: SAR acceleration (>= 0) vs ASI divisor (> 0).
        assert_eq!(ArgBound::FloatMin(0.0).bind("0"), Ok(ArgValue::F64(0.0)));
        assert!(ArgBound::FloatMin(0.0).bind("-0.1").is_err());
        assert!(ArgBound::FloatGt(0.0).bind("0.5").is_ok());
        assert!(ArgBound::FloatGt(0.0).bind("0").is_err());
        // FloatRange: T3 vfactor / KDJ seed / MAMA limits.
        assert_eq!(ArgBound::FloatRange(0.0, 1.0).bind("0.7"), Ok(ArgValue::F64(0.7)));
        assert!(ArgBound::FloatRange(0.0, 1.0).bind("1.5").is_err());
        assert!(ArgBound::FloatRange(0.0, 100.0).bind("150").is_err());
        // TimeFrame: the TimeFrame labels only (no rounding of seconds, no panic on a
        // multibyte character).
        assert_eq!(ArgBound::TimeFrame.bind("1d"), Ok(ArgValue::TimeFrame(TimeFrame::Day1)));
        assert_eq!(ArgBound::TimeFrame.bind("1W"), Ok(ArgValue::TimeFrame(TimeFrame::Week1)));
        for bad in ["30s", "10m", "0m", "5x", "xm", "1\u{e9}", ""] {
            assert!(ArgBound::TimeFrame.bind(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn every_directive_minimum_domain_executes_and_matches_compute() {
        use volas_core::{Column, DataFrame, NanPolicy};
        use volas_compute::IndicatorOptions;
        let n = 80usize;
        let mk = |f: fn(usize) -> f64| Column::f64((0..n).map(f).collect());
        let df = DataFrame::new(
            vec!["open".into(), "high".into(), "low".into(), "close".into(), "volume".into(), "flag".into()],
            vec![
                mk(|i| 100.0 + (i as f64) * 0.3),
                mk(|i| 102.0 + (i as f64) * 0.35 + ((i % 5) as f64)),
                mk(|i| 98.0 + (i as f64) * 0.25 - ((i % 3) as f64)),
                mk(|i| 100.5 + (i as f64) * 0.3 + ((i % 7) as f64) * 0.2),
                mk(|i| 1000.0 + (i as f64) * 10.0),
                Column::bool((0..n).map(|i| i % 2 == 0).collect()),
            ],
            None,
        ).unwrap();
        let min_gt1_allowed: &[(&str, Option<&str>, usize)] = &[
            ("aroon", Some("up"), 2), ("aroon", Some("down"), 2), ("aroonosc", None, 2),
            ("bbw", None, 2), ("beta", None, 2), ("boll", Some("upper"), 2), ("boll", Some("lower"), 2),
            ("cci", None, 2), ("change", None, 2), ("chop", None, 2), ("cog", None, 2),
            ("correl", None, 2), ("dev", None, 2), ("hv", None, 2), ("kurt", None, 4),
            ("linearreg", None, 2), ("linearreg_angle", None, 2), ("linearreg_intercept", None, 2),
            ("linearreg_slope", None, 2),
            ("median", None, 2), ("mode", None, 2), ("quantile", None, 2), ("rank", None, 2),
            ("rci", None, 2), ("sem", None, 2), ("skew", None, 3), ("stddev", None, 2),
            ("tsf", None, 2), ("ttm_squeeze", None, 2), ("ttm_squeeze", Some("on"), 2), ("var", None, 2),
        ];
        for (name, sub, spec) in every_line() {
            if let Some(Arg { bound: ArgBound::IntMin(min), .. }) = spec.args.first() {
                if *min >= 2 {
                    assert!(
                        min_gt1_allowed.contains(&(name.as_str(), sub.as_deref(), *min)),
                        "unexpected IntMin({min}) on {name}.{sub:?}; verify against compute owner"
                    );
                }
            }
            let args: Vec<String> = spec.args.iter().map(|a| match a.bound {
                ArgBound::IntMin(m) | ArgBound::IntRange(m, _) => m.to_string(),
                ArgBound::I64Min(m) => m.to_string(),
                ArgBound::OneOfI64(xs) => xs[0].to_string(),
                ArgBound::Finite => "1.0".into(),
                ArgBound::FloatMin(lo) | ArgBound::FloatRange(lo, _) => format!("{lo}"),
                ArgBound::FloatGt(lo) => format!("{}", lo + 0.5),
                ArgBound::TimeFrame => "1m".into(),
            }).collect();
            let head = match &sub {
                Some(s) => format!("{name}.{s}"),
                None => name.clone(),
            };
            let series = if name == "repeat" {
                "@flag"
            } else if spec.series.iter().any(|s| s.is_empty()) {
                "@close,close"
            } else {
                ""
            };
            let expr = if args.is_empty() {
                format!("{head}{series}")
            } else {
                format!("{head}:{}{series}", args.join(","))
            };
            let ast = crate::parse(&expr).unwrap_or_else(|e| panic!("min domain parse failed for {expr}: {e}"));
            let out = crate::execute(&df, &ast, IndicatorOptions::default())
                .unwrap_or_else(|e| panic!("min domain execute failed for {expr}: {e}"));
            assert_eq!(out.len(), n, "{expr}");
        }
        // All 8 statistic window directives follow the caller's nan_policy.
        let omit = IndicatorOptions { nan_policy: NanPolicy::Omit, ..Default::default() };
        for (name, args, expect) in [
            ("median", vec![ArgValue::Usize(3)], NanPolicy::Omit),
            ("quantile", vec![ArgValue::Usize(3), ArgValue::F64(0.5)], NanPolicy::Omit),
            ("rank", vec![ArgValue::Usize(3)], NanPolicy::Omit),
            ("skew", vec![ArgValue::Usize(3)], NanPolicy::Omit),
            ("kurt", vec![ArgValue::Usize(4)], NanPolicy::Omit),
            ("sem", vec![ArgValue::Usize(3)], NanPolicy::Omit),
            ("dev", vec![ArgValue::Usize(3)], NanPolicy::Omit),
            ("mode", vec![ArgValue::Usize(3)], NanPolicy::Omit),
        ] {
            let req = crate::exec::special::window_request(name, &args, omit).unwrap();
            assert_eq!(req.effective_nan_policy(), expect, "{name}");
        }
    }
}
