//! Keep compute-owned recurrence state live between explicit snapshots.

use std::borrow::Cow;

use crate::exec::{arg_f64, arg_usize};
use crate::operands::{Frame, Operands};
use crate::types::{ArgValue, Ast, Continuation};
use volas_compute::missing::{any_missing, is_missing};
use volas_compute::raw::indicators::{SmoothingCodec, SmoothingState, VolatilityCodec, VolatilityState};
use volas_core::dataframe::{LiveState, StateBuffer};
use volas_core::materialization::StateWorkspace;
use volas_core::{Column, DataFrame, Result};

#[derive(Clone, Copy)]
pub(super) enum Codec {
    Smoothing(SmoothingCodec),
    Volatility(VolatilityCodec),
}

pub(super) fn codec(name: &str, sub: Option<&str>, args: &[ArgValue]) -> Option<Codec> {
    let period = |i| arg_usize(args, i);
    let mult = |i| arg_f64(args, i);
    Some(match (name, sub) {
        ("ema", None) => Codec::Smoothing(SmoothingCodec::ema(period(0))),
        ("keltner", None) => Codec::Smoothing(SmoothingCodec::keltner_middle(period(0))),
        ("smma", None) => Codec::Smoothing(SmoothingCodec::wilder(period(0))),
        ("atr", None) => Codec::Volatility(VolatilityCodec::atr(period(0))),
        ("natr", None) => Codec::Volatility(VolatilityCodec::natr(period(0))),
        ("keltner", Some(band)) => Codec::Volatility(VolatilityCodec::keltner(period(0), period(1), mult(2), band == "upper")),
        ("kcw", None) => Codec::Volatility(VolatilityCodec::width(period(0), period(1), mult(2))),
        ("supertrend", line) => Codec::Volatility(VolatilityCodec::supertrend(period(0), mult(1), line.is_some())),
        _ => return None,
    })
}

impl Codec {
    pub(super) fn seed_rows(self) -> usize {
        match self {
            Self::Smoothing(codec) => codec.layout().seed_rows,
            Self::Volatility(codec) => codec.seed_rows(),
        }
    }

    pub(super) fn words(self) -> usize {
        match self {
            Self::Smoothing(codec) => codec.words(),
            Self::Volatility(codec) => codec.words(),
        }
    }

    pub(super) fn working_bytes(self, undo: bool, cache: bool) -> u128 {
        fn bytes<C: Recurrence>(_: C, undo: bool, cache: bool) -> u128 {
            let live = (1 + usize::from(undo)) * size_of::<C::State>();
            // The committed session keeps its own last-row record; a block or a
            // first write to a shared session stages one candidate beside it.
            let slots = if cache { 2 * StateBuffer::live_bytes::<ResumeSession<C>>() } else { 0 };
            (live + slots) as u128
        }
        match self {
            Self::Smoothing(codec) => bytes(codec, undo, cache),
            Self::Volatility(codec) => bytes(codec, undo, cache),
        }
    }

    pub(super) fn admits(self, snapshot: &[f64]) -> bool {
        match self {
            Self::Smoothing(codec) => codec.restore_bound(snapshot).is_some(),
            Self::Volatility(codec) => codec.restore_bound(snapshot).is_some(),
        }
    }

    pub(super) fn capture(self, ops: &Operands) -> Result<Option<Vec<f64>>> {
        match self {
            Self::Smoothing(codec) => capture(codec, ops),
            Self::Volatility(codec) => capture(codec, ops),
        }
    }

    pub(super) fn resume(
        self, ops: &Operands, from: usize, prior: &[f64], out: &mut Vec<f64>, resident: u128,
    ) -> Result<Option<Vec<f64>>> {
        match self {
            Self::Smoothing(codec) => resume(codec, ops, from, prior, out, resident),
            Self::Volatility(codec) => resume(codec, ops, from, prior, out, resident),
        }
    }

    pub(super) fn step(
        self, snapshot: &[f64], next: &mut [f64], row: [f64; 3],
    ) -> Option<f64> {
        match self {
            Self::Smoothing(codec) => step(codec, snapshot, next, row),
            Self::Volatility(codec) => step(codec, snapshot, next, row),
        }
    }
}

const HEADER_WORDS: usize = 6;

pub(crate) trait Recurrence: Copy + Send + Sync + 'static {
    type State: Copy + Send + Sync;

    const INPUTS: &'static [&'static str];

    fn words(self) -> usize;
    fn same_binding(self, other: Self) -> bool;
    fn capture(self, data: [&[f64]; 3]) -> Option<Self::State>;
    fn restore(self, snapshot: &[f64]) -> Option<Self::State>;
    fn write(self, state: Self::State, words: &mut [f64]) -> Result<()>;
    fn step(self, state: &mut Self::State, row: [f64; 3]) -> Result<f64>;
    fn advance(self, state: &mut Self::State, data: [&[f64]; 3], values: &mut [f64]) -> Result<()>;

    /// The history rows a row needs before this recurrence advances by it once seeded:
    /// `None` when any row advances it.
    fn seed_gate(self) -> Option<usize> {
        None
    }

    fn frame_words(self) -> usize {
        HEADER_WORDS + self.words() + Self::INPUTS.len()
    }
}

impl Recurrence for SmoothingCodec {
    type State = SmoothingState;

    const INPUTS: &'static [&'static str] = &["close"];

    fn words(self) -> usize { SmoothingCodec::BOUND_WORDS }
    fn same_binding(self, other: Self) -> bool { self.same_binding(other) }
    fn capture(self, data: [&[f64]; 3]) -> Option<Self::State> { self.capture(data[0]) }
    fn restore(self, snapshot: &[f64]) -> Option<Self::State> { self.restore_bound(snapshot) }
    fn write(self, state: Self::State, words: &mut [f64]) -> Result<()> { self.write_bound(state, words) }
    fn step(self, state: &mut Self::State, row: [f64; 3]) -> Result<f64> { self.advance(state, row[0]) }
    fn advance(self, state: &mut Self::State, data: [&[f64]; 3], values: &mut [f64]) -> Result<()> {
        self.advance_block(state, data[0], values)
    }
}

impl Recurrence for VolatilityCodec {
    type State = VolatilityState;

    const INPUTS: &'static [&'static str] = &["high", "low", "close"];

    fn words(self) -> usize { self.bound_words() }
    fn same_binding(self, other: Self) -> bool { self.same_binding(other) }
    fn capture(self, data: [&[f64]; 3]) -> Option<Self::State> { self.capture(data) }
    fn restore(self, snapshot: &[f64]) -> Option<Self::State> { self.restore_bound(snapshot) }
    fn write(self, state: Self::State, words: &mut [f64]) -> Result<()> { self.write_bound(state, words) }
    fn step(self, state: &mut Self::State, row: [f64; 3]) -> Result<f64> { self.advance(state, row) }
    fn advance(self, state: &mut Self::State, data: [&[f64]; 3], values: &mut [f64]) -> Result<()> {
        self.advance_block(state, data, values)
    }
    fn seed_gate(self) -> Option<usize> { Some(self.seed_rows()) }
}

fn inputs<'a>(names: &[&str], ops: &'a Operands) -> Result<[Cow<'a, [f64]>; 3]> {
    let mut data = std::array::from_fn(|_| Cow::Borrowed(&[] as &[f64]));
    for (i, name) in names.iter().enumerate() {
        data[i] = ops.f64(i, name)?;
    }
    Ok(data)
}

pub(super) fn bars<'a>(ops: &'a Operands) -> Result<[Cow<'a, [f64]>; 3]> {
    inputs(VolatilityCodec::INPUTS, ops)
}

pub(super) fn enough_rows(origin: usize, row: usize, since: usize, required: usize) -> bool {
    history_rows(origin, row, since).is_some_and(|rows| rows >= required)
}

/// The rows of a history starting at `since` through frame row `row`.
fn history_rows(origin: usize, row: usize, since: usize) -> Option<usize> {
    origin.checked_add(row).and_then(|at| at.checked_sub(since))
}

pub(super) fn has_volatility(name: &str, sub: Option<&str>, args: &[ArgValue]) -> bool {
    matches!(codec(name, sub, args), Some(Codec::Volatility(_)))
}

pub(crate) fn volatility_values(
    ops: &Operands, name: &str, sub: Option<&str>, args: &[ArgValue],
) -> Option<Result<Column>> {
    let Codec::Volatility(codec) = codec(name, sub, args)? else { return None; };
    Some(bars(ops).and_then(|bars| {
        // A multi-row normalized range can use the same bounded Wilder walk
        // as ATR. The period-one projection still reads its lifted activity.
        let bounded = (name == "atr" || (name == "natr" && arg_usize(args, 0) > 1))
            && ops.all_bounded();
        volas_compute::pass::ValueSink::run(ops.frame().storage(), |sink| {
            Ok(Column::f64(codec.pass(bars.each_ref().map(Cow::as_ref), bounded, sink)))
        })
    }))
}

fn capture<C: Recurrence>(codec: C, ops: &Operands) -> Result<Option<Vec<f64>>> {
    let data = continued!(super::propagate_memory(inputs(C::INPUTS, ops))?);
    let live = continued!(codec.capture(data.each_ref().map(Cow::as_ref)));
    let mut words = ops.frame().alloc(codec.words(), "recurrence snapshot", 0)?;
    words.resize(codec.words(), 0.0);
    codec.write(live, &mut words)?;
    Ok(Some(words))
}

fn resume<C: Recurrence>(
    codec: C, ops: &Operands, from: usize, snapshot: &[f64], out: &mut Vec<f64>, resident: u128,
) -> Result<Option<Vec<f64>>> {
    let mut live = continued!(codec.restore(snapshot));
    let data = continued!(super::propagate_memory(inputs(C::INPUTS, ops))?);
    if from > data[0].len() { return Ok(None); }
    let values = data.each_ref().map(|v| v.get(from..).unwrap_or_default());
    let frame = ops.frame();
    let resident = resident + size_of_val(snapshot) as u128;
    let mut next = frame.alloc(codec.words(), "recurrence snapshot", resident + out.capacity() as u128 * 8)?;
    let row = out.len();
    frame.reserve(out, values[0].len(), "directive output values", resident + next.capacity() as u128 * 8)?;
    out.resize(row + values[0].len(), 0.0);
    codec.advance(&mut live, values, &mut out[row..])?;
    next.resize(codec.words(), 0.0);
    codec.write(live, &mut next)?;
    Ok(Some(next))
}

fn step<C: Recurrence>(codec: C, snapshot: &[f64], next: &mut [f64], row: [f64; 3]) -> Option<f64> {
    let mut live = codec.restore(snapshot)?;
    let value = advance_row(codec, &mut live, row).ok()?;
    codec.write(live, next).ok().map(|()| value)
}

fn advance_row<C: Recurrence>(codec: C, live: &mut C::State, row: [f64; 3]) -> Result<f64> {
    if row[..C::INPUTS.len()].iter().copied().any(is_missing) {
        Ok(f64::NAN)
    } else {
        codec.step(live, row)
    }
}

/// One cached recurrence: its activity at the last row and the short record of
/// the row before, which a replaced last row or an export of that row reads.
#[derive(Clone, Copy)]
pub(crate) struct ResumeSession<C: Recurrence> {
    codec: C,
    activity: Activity<C::State>,
    header: [f64; HEADER_WORDS],
}

/// What a cached recurrence carries at its last row.
#[derive(Clone, Copy)]
enum Activity<S> {
    /// A seeded recurrence and, when kept, its activity at the row before.
    Seeded { live: S, undo: Option<S> },
    /// A recurrence still in its warm-up: `len` words, the session's storage, that
    /// carry `rows` complete rows, and whether the row before carried the same words.
    Unseeded { len: usize, rows: usize, undo: bool },
}

impl<C: Recurrence> LiveState for ResumeSession<C> {
    type Item = f64;

    fn snapshot_len(&self) -> usize {
        match self.activity {
            Activity::Seeded { .. } => self.codec.frame_words(),
            Activity::Unseeded { len, .. } => len,
        }
    }

    fn write_snapshot(&self, storage: &[f64], output: &mut [f64]) {
        match self.activity {
            Activity::Seeded { live, .. } => {
                output[..HEADER_WORDS].copy_from_slice(&self.header);
                // The session restored its activity with this codec and sized the output for it.
                self.codec.write(live, &mut output[HEADER_WORDS..HEADER_WORDS + self.codec.words()])
                    .expect("a resume session owns its activity");
            }
            Activity::Unseeded { .. } => output.copy_from_slice(storage),
        }
    }

    fn previous(&self) -> Option<Self> {
        let activity = match self.activity {
            Activity::Seeded { undo: Some(live), .. } => Activity::Seeded { live, undo: None },
            Activity::Unseeded { len, rows, undo: true } => Activity::Unseeded { len, rows, undo: false },
            _ => return None,
        };
        Some(Self { activity, ..*self })
    }

    fn storage_len(&self) -> usize {
        match self.activity {
            Activity::Seeded { .. } => 0,
            Activity::Unseeded { len, .. } => len,
        }
    }

    fn seed_storage(&self, words: &[f64], storage: &mut [f64]) -> Option<()> {
        let count = self.storage_len();
        if storage.len() != count {
            return None;
        }
        if count != 0 {
            if words.len() != count {
                return None;
            }
            storage.copy_from_slice(words);
        }
        Some(())
    }
}

impl<C: Recurrence> ResumeSession<C> {
    fn open(cmd: &super::BoundCommand, codec: C, state: &StateBuffer) -> Option<Self> {
        if let Some(session) = state.live::<Self>() {
            return codec.same_binding(session.codec).then_some(session);
        }
        Self::restore(cmd, codec, state.words()?)
    }

    /// A session of `words`: a seeded recurrence, or the complete rows of its warm-up.
    fn restore(cmd: &super::BoundCommand, codec: C, words: &[f64]) -> Option<Self> {
        let header = words.get(..HEADER_WORDS)?.try_into().ok()?;
        let activity = match super::state::live_kernel(cmd, words) {
            Some(kernel) => Activity::Seeded { live: codec.restore(kernel)?, undo: None },
            None => Activity::Unseeded { len: words.len(), rows: super::state::warm_up_rows(cmd, words)?, undo: false },
        };
        Some(Self { codec, activity, header })
    }

    /// The seeded activity, when the session has one.
    fn seeded(self) -> Option<C::State> {
        match self.activity {
            Activity::Seeded { live, .. } => Some(live),
            Activity::Unseeded { .. } => None,
        }
    }

    /// Advance one row, keeping the activity it leaves as the last-row record. A
    /// recurrence gated by its seed rows declines a row with fewer `history` rows than
    /// its seed (or than a warm-up carries); a warm-up advances only past a row with a
    /// missing input, which keeps its words, and declines any other.
    fn advance_one(&mut self, row: [f64; 3], history: Option<usize>) -> Result<Option<f64>> {
        if let Some(seed) = self.codec.seed_gate() {
            let required = match self.activity {
                Activity::Seeded { .. } => seed,
                Activity::Unseeded { rows, .. } => rows,
            };
            if history.is_none_or(|rows| rows < required) {
                return Ok(None);
            }
        }
        match &mut self.activity {
            Activity::Seeded { live, undo } => {
                *undo = Some(*live);
                advance_row(self.codec, live, row).map(Some)
            }
            Activity::Unseeded { undo, .. } => {
                if !row[..C::INPUTS.len()].iter().copied().any(is_missing) {
                    return Ok(None);
                }
                *undo = true;
                Ok(Some(f64::NAN))
            }
        }
    }
}

fn advance_block<C: Recurrence>(codec: C, live: &mut C::State, data: [&[f64]; 3], values: &mut [f64]) -> Result<()> {
    if data[..C::INPUTS.len()].iter().any(|&v| any_missing(v)) {
        for (i, value) in values.iter_mut().enumerate() {
            *value = advance_row(codec, live, data.map(|v| v.get(i).copied().unwrap_or(0.0)))?;
        }
        Ok(())
    } else {
        codec.advance(live, data, values)
    }
}

/// A cache endpoint before it is placed: frozen words, or a live session with the
/// words it was restored from (a warm-up keeps them as its storage).
enum Endpoint {
    Words(Vec<f64>),
    Smoothing(ResumeSession<SmoothingCodec>, Vec<f64>),
    Volatility(ResumeSession<VolatilityCodec>, Vec<f64>),
}

// The existing terminal-word allowance covers the fallback payloads.
pub(super) const CACHE_ENDPOINT_HEADERS: u128 = {
    let smoothing = StateBuffer::live_bytes::<ResumeSession<SmoothingCodec>>();
    let volatility = StateBuffer::live_bytes::<ResumeSession<VolatilityCodec>>();
    if smoothing > volatility { smoothing } else { volatility }
} as u128;

impl Endpoint {
    fn bytes(&self) -> u128 {
        match self {
            Self::Words(words) => StateBuffer::FROZEN_HEADER_BYTES as u128 + words.capacity() as u128 * 8,
            Self::Smoothing(session, _) => live_endpoint_bytes(session),
            Self::Volatility(session, _) => live_endpoint_bytes(session),
        }
    }

    fn materialize(self, workspace: &mut StateWorkspace) -> Result<StateBuffer> {
        match self {
            Self::Words(words) => StateBuffer::from_words_in(words, workspace),
            Self::Smoothing(session, words) => place_live(session, &words, workspace),
            Self::Volatility(session, words) => place_live(session, &words, workspace),
        }
    }
}

fn live_endpoint_bytes<C: Recurrence>(session: &ResumeSession<C>) -> u128 {
    StateBuffer::live_bytes::<ResumeSession<C>>() as u128 + session.storage_len() as u128 * 8
}

fn place_live<C: Recurrence>(session: ResumeSession<C>, words: &[f64], workspace: &mut StateWorkspace) -> Result<StateBuffer> {
    let mut slot = None;
    StateBuffer::stage_live(&mut slot, session.storage_len(), workspace, |storage| {
        session.seed_storage(words, storage).expect("restored continuation matches its storage");
        session
    })?;
    Ok(slot.expect("staged continuation"))
}

/// One live session at the last row, placed as `live` with the words it was restored
/// from. A restorable seeded earlier row becomes its record; an earlier row that is
/// not one stays frozen words. Words no session restores stay frozen.
fn session_pair<C: Recurrence>(
    cmd: &super::BoundCommand, codec: C, after: Vec<f64>, before: Option<Vec<f64>>,
    live: fn(ResumeSession<C>, Vec<f64>) -> Endpoint,
) -> (Endpoint, Option<Vec<f64>>) {
    let Some(mut session) = ResumeSession::restore(cmd, codec, &after) else { return (Endpoint::Words(after), before); };
    if let Activity::Seeded { undo, .. } = &mut session.activity {
        *undo = before.as_deref().and_then(|words| ResumeSession::restore(cmd, codec, words)).and_then(ResumeSession::seeded);
    }
    let before = before.filter(|_| session.previous().is_none());
    (live(session, after), before)
}

pub(super) fn cache_endpoints(
    frame: Frame<'_>, node: &Ast, after: Option<Vec<f64>>, before: Option<Vec<f64>>,
) -> Result<[Option<StateBuffer>; 2]> {
    let endpoints = endpoints(node, after, before);
    let bytes = endpoints.iter().flatten().map(Endpoint::bytes).sum();
    if bytes == 0 { return Ok([None, None]); }
    let storage = frame.storage().expect("cache execution is admitted");
    place(endpoints, &mut StateWorkspace::admit_in(&mut storage.state_credit("cache endpoints", 0, bytes)?)?)
}

/// The endpoint words a resume of `node` left, placed as its cache holds them (see
/// [`cache_endpoints`]) and admitted on the host with `resident` bytes still held.
pub(crate) fn resumed_endpoints(node: &Ast, after: Vec<f64>, before: Vec<f64>, resident: u128) -> Result<[Option<StateBuffer>; 2]> {
    let endpoints = endpoints(node, Some(after), Some(before));
    let bytes = endpoints.iter().flatten().map(Endpoint::bytes).sum();
    place(endpoints, &mut StateWorkspace::admit_host("continuation state", resident, bytes)?)
}

/// A recurrence's words become its live session (a warm-up included) with the row
/// before as its record; any other words stay frozen.
fn endpoints(node: &Ast, after: Option<Vec<f64>>, before: Option<Vec<f64>>) -> [Option<Endpoint>; 2] {
    let bound = match node.continuation() {
        Continuation::Own(cmd) => {
            let cmd = super::bound(cmd);
            codec(cmd.name, cmd.sub, cmd.args).map(|codec| (cmd, codec))
        }
        _ => None,
    };
    let (after, before) = match (&bound, after) {
        (Some((cmd, Codec::Smoothing(codec))), Some(words)) => {
            let (after, before) = session_pair(cmd, *codec, words, before, Endpoint::Smoothing);
            (Some(after), before)
        }
        (Some((cmd, Codec::Volatility(codec))), Some(words)) => {
            let (after, before) = session_pair(cmd, *codec, words, before, Endpoint::Volatility);
            (Some(after), before)
        }
        (_, after) => (after.map(Endpoint::Words), before),
    };
    [after, before.map(Endpoint::Words)]
}

fn place([after, before]: [Option<Endpoint>; 2], workspace: &mut StateWorkspace) -> Result<[Option<StateBuffer>; 2]> {
    let mut materialize = |endpoint: Option<Endpoint>| endpoint.map(|endpoint| endpoint.materialize(workspace)).transpose();
    let after = materialize(after)?;
    let before = match materialize(before)? {
        Some(before) => Some(before),
        None => after.as_ref().and_then(StateBuffer::previous),
    };
    Ok([after, before])
}

/// Whether this continuation can retain its active recurrence in the cache.
#[doc(hidden)]
pub fn uses_resume_cache(node: &Ast) -> bool {
    let Continuation::Own(cmd) = node.continuation() else { return false; };
    let bc = super::bound(cmd);
    codec(bc.name, bc.sub, bc.args).is_some()
}

/// One row of a cached recurrence, read before its continuation is lent: the live
/// session of its codec advances by these operands
/// ([`crate::frame_runtime::advance_cached`]).
pub(crate) enum LiveRow<'a> {
    Smoothing(LiveStep<'a, SmoothingCodec>),
    Volatility(LiveStep<'a, VolatilityCodec>),
    /// The row holds no operands a session can advance by.
    Unavailable,
}

/// The bound command, codec and operands of one live row, and the history rows
/// through it.
pub(crate) struct LiveStep<'a, C> {
    cmd: super::BoundCommand<'a>,
    codec: C,
    values: [f64; 3],
    history: Option<usize>,
}

impl<C: Recurrence> LiveStep<'_, C> {
    /// The committed session of this binding, or one restored from its words.
    pub(crate) fn open(&self, state: &StateBuffer) -> Option<ResumeSession<C>> {
        ResumeSession::open(&self.cmd, self.codec, state)
    }

    /// Advance the session by the row, keeping the row before as its record.
    pub(crate) fn advance(&self, session: &mut ResumeSession<C>) -> Result<Option<f64>> {
        session.advance_one(self.values, self.history)
    }
}

/// Row `row` of `node` as its live session advances it, reading operands from `df`
/// (the frame, or the frame preceded by its lead). `None` when the node is not a
/// recurrence, whose continuation is its live session alone.
pub(crate) fn live_row<'a>(df: &DataFrame, node: &'a Ast, (row, since): (usize, usize)) -> Option<LiveRow<'a>> {
    let Continuation::Own(cmd) = node.continuation() else { return None; };
    let bc = super::bound(cmd);
    let codec = codec(bc.name, bc.sub, bc.args)?;
    Some(live_values(df, node, cmd, &bc, (row, since)).map_or(LiveRow::Unavailable, |(values, history)| match codec {
        Codec::Smoothing(codec) => LiveRow::Smoothing(LiveStep { cmd: bc, codec, values, history }),
        Codec::Volatility(codec) => LiveRow::Volatility(LiveStep { cmd: bc, codec, values, history }),
    }))
}

/// The operands of row `row` and the history rows through it, when the frame holds them.
fn live_values(
    df: &DataFrame, node: &Ast, cmd: &crate::types::Command<crate::types::Bound>, bc: &super::BoundCommand,
    (row, since): (usize, usize),
) -> Option<([f64; 3], Option<usize>)> {
    if row >= df.height() || !super::holds_operands(df, node, row, since) { return None; }
    let mut values = [0.0; 3];
    for (slot, &name) in bc.spec.series.iter().enumerate() {
        values[slot] = super::row::operand(df, cmd, slot, name, row, &|_, _| None)?;
    }
    Some((values, history_rows(df.origin(), row, since)))
}

/// Values and the explicitly requested checkpoints from one cache continuation.
#[doc(hidden)]
pub struct CacheResume {
    pub output: Column,
    pub final_state: StateBuffer,
    pub before_last: StateBuffer,
    pub marked: Option<Vec<f64>>,
}

/// Reserve output and checkpoint slots before advancing a seeded cache entry.
#[doc(hidden)]
pub fn resume_cache(
    df: &DataFrame, node: &Ast, previous: &StateBuffer, rows: std::ops::Range<usize>,
    since: usize, mark: Option<usize>, resident: u128,
) -> Result<Option<CacheResume>> {
    let Continuation::Own(cmd) = node.continuation() else { return Ok(None); };
    let bc = super::bound(cmd);
    if rows.is_empty() || rows.end > df.height() || !super::holds_operands(df, node, rows.start, since) {
        return Ok(None);
    }
    df.check_computed_positions()?;
    if since > df.origin() + rows.start || mark.is_some_and(|end| end <= rows.start || end > rows.end) {
        return Ok(None);
    }
    let start = super::window_start(node, cmd, rows.start);
    match continued!(codec(bc.name, bc.sub, bc.args)) {
        Codec::Smoothing(codec) => resume_cache_block(codec, &bc, df.into(), node, previous, rows, start, mark, resident),
        Codec::Volatility(codec) => {
            if !enough_rows(df.origin(), rows.start, since, codec.seed_rows()) { return Ok(None); }
            resume_cache_block(codec, &bc, df.into(), node, previous, rows, start, mark, resident)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn resume_cache_block<C: Recurrence>(
    codec: C, cmd: &super::BoundCommand, df: Frame<'_>, node: &Ast, previous: &StateBuffer,
    rows: std::ops::Range<usize>, start: usize, mark: Option<usize>, resident: u128,
) -> Result<Option<CacheResume>> {
    // A block advances a seeded recurrence; a warm-up is replayed from its rows.
    let session = continued!(ResumeSession::open(cmd, codec, previous));
    let mut live = continued!(session.seeded());
    let resident = resident + previous.allocated_bytes();
    let words = codec.frame_words();
    let storage = super::plan::DirectiveExecPlan::resume_storage_in(df, node, rows.end - start, words, resident)?;
    let frame = df.with_storage(Some(&storage)).with_resident(resident);
    let operands = Operands::rows(frame, cmd.series, start, rows.end);
    let data = continued!(super::propagate_memory(inputs(C::INPUTS, &operands))?);
    let data = data.each_ref().map(|v| v.get(rows.start - start..).unwrap_or_default());
    let frame = operands.frame();
    let mut values = frame.alloc(rows.len(), "directive output values", 0)?;
    values.resize(rows.len(), 0.0);
    let values_bytes = values.capacity() as u128 * 8;
    let mut marked = mark.map(|_| frame.alloc(words, "recurrence checkpoint", values_bytes)).transpose()?;
    let resident = values_bytes + marked.as_ref().map_or(0, |words| words.capacity() as u128 * 8);
    let bytes = StateBuffer::live_bytes::<ResumeSession<C>>() as u128;
    let storage = frame.storage().expect("block continuation is admitted");
    let mut workspace = StateWorkspace::admit_in(&mut storage.state_credit("live continuation state", resident, bytes)?)?;
    // Provision the candidate before entering the recurrence. It is exclusive to
    // this operation, so the committed session stays intact until publication.
    let mut final_state = None;
    let final_slot = StateBuffer::stage_live(&mut final_state, 0, &mut workspace, |_| session)?;
    let mut position = 0;
    let mut advance = |end: usize| -> Result<C::State> {
        advance_block(codec, &mut live, data.map(|v| v.get(position..end).unwrap_or_default()), &mut values[position..end])?;
        position = end;
        Ok(live)
    };
    let seeded = |live, undo| ResumeSession { activity: Activity::Seeded { live, undo }, ..session };
    if let (Some(end), Some(snapshot)) = (mark.filter(|&end| end < rows.end), &mut marked)
    {
        snapshot.resize(words, 0.0);
        seeded(advance(end - rows.start)?, None).write_snapshot(&[], snapshot);
    }
    let before = advance(rows.len() - 1)?;
    let last = seeded(advance(rows.len())?, Some(before));
    *final_slot = last;
    if let Some(snapshot) = marked.as_mut().filter(|_| mark == Some(rows.end)) {
        snapshot.resize(words, 0.0);
        last.write_snapshot(&[], snapshot);
    }
    let final_state = final_state.expect("staged final endpoint");
    Ok(Some(CacheResume {
        output: Column::f64(values),
        before_last: final_state.previous().expect("a block keeps its last-row record"),
        final_state,
        marked,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoothing_reservations_count_the_prior_state_and_output() {
        let prices = vec![2.0, 4.0, 8.0, 16.0];
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64(prices.clone())], None).unwrap();
        for codec in [SmoothingCodec::ema(2), SmoothingCodec::wilder(2)] {
            let mut snapshot = Vec::new();
            codec.snapshot_bound(codec.capture(&prices[..2]).unwrap(), &mut snapshot).unwrap();
            let bytes = (2 * snapshot.len() + 1) * size_of::<f64>();
            let workspace = super::super::plan::test_workspace(bytes);
            let ops = Operands::new(Frame::from(&df).with_storage(Some(&workspace)), &[]);
            let mut output = vec![-0.0_f64];
            assert!(matches!(resume(codec, &ops, 2, &snapshot, &mut output, 0), Err(volas_core::VolasError::Memory(_))));
            assert_eq!(output.len(), 1);
            assert_eq!(output[0].to_bits(), (-0.0_f64).to_bits());
        }
    }

    #[test]
    fn cache_endpoint_reservation_counts_the_first_endpoint() {
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0, 4.0])], None).unwrap();
        let node = crate::parse("ema:2").unwrap();
        let Continuation::Own(cmd) = node.continuation() else { panic!("expected a command"); };
        let cmd = super::super::bound(cmd);
        let state = StateBuffer::try_from(super::super::initial_state(&df, &node, 2).unwrap().unwrap()).unwrap();
        let live = ResumeSession::open(&cmd, SmoothingCodec::ema(2), &state).unwrap();
        let workspace = super::super::plan::test_workspace(2 * StateBuffer::live_bytes::<ResumeSession<SmoothingCodec>>() - 1);
        let size = StateBuffer::live_bytes::<ResumeSession<SmoothingCodec>>() as u128;
        let mut admitted = StateWorkspace::admit_in(&mut workspace.state_credit("test endpoints", 0, 2 * size - 1).unwrap()).unwrap();
        let mut before = None;
        StateBuffer::stage_live(&mut before, 0, &mut admitted, |_| live).unwrap();
        let mut after = None;
        assert!(matches!(StateBuffer::stage_live(&mut after, 0, &mut admitted, |_| live), Err(volas_core::VolasError::Memory(_))));
        assert_eq!(before.unwrap().snapshot(0, &mut volas_core::MemoryBudget::host_default()).unwrap().as_ref(), state.words().unwrap());
    }

    /// A volatility session advances by a row only once the history through it holds its
    /// seed rows, or, in its warm-up, the rows it carries: a warm-up of three rows
    /// declines a row with two history rows, or with none known.
    #[test]
    fn a_volatility_session_declines_a_row_its_history_cannot_hold() {
        let prices = vec![2.0, 4.0, 6.0];
        let df = DataFrame::new(["high", "low", "close"].map(str::to_owned).into(), vec![Column::f64(prices); 3], None).unwrap();
        let node = crate::parse("atr:5").unwrap();
        let Continuation::Own(cmd) = node.continuation() else { panic!("expected a command"); };
        let cmd = super::super::bound(cmd);
        let Some(Codec::Volatility(codec)) = codec(cmd.name, cmd.sub, cmd.args) else { panic!("expected a volatility codec"); };
        let words = super::super::initial_state(&df, &node, 3).unwrap().unwrap();
        let mut session = ResumeSession::restore(&cmd, codec, &words).unwrap();
        assert!(matches!(session.activity, Activity::Unseeded { rows: 3, undo: false, .. }));
        let missing = [f64::NAN; 3];
        assert_eq!(session.advance_one(missing, Some(2)).unwrap(), None);
        assert_eq!(session.advance_one(missing, None).unwrap(), None);
        assert!(session.advance_one(missing, Some(3)).unwrap().unwrap().is_nan());
        assert!(matches!(session.activity, Activity::Unseeded { rows: 3, undo: true, .. }));
    }

    #[test]
    fn batch_resume_leaves_output_alone_when_the_smoothing_snapshot_is_invalid() {
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![8.0])], None).unwrap();
        let ops = Operands::rows(&df, &[], 0, 1);
        let mut output = vec![42.0];
        assert!(resume(SmoothingCodec::ema(2), &ops, 0, &[], &mut output, 0).unwrap().is_none());
        assert_eq!(output, [42.0]);
    }
}
