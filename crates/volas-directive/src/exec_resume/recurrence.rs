//! Keep compute-owned recurrence state live between explicit snapshots.

use std::borrow::Cow;

use crate::exec::{arg_f64, arg_usize};
use crate::operands::{Frame, Operands};
use crate::types::{ArgValue, Ast, Continuation};
use volas_compute::missing::{any_missing, is_missing};
use volas_compute::raw::indicators::{SmoothingCodec, SmoothingState, VolatilityCodec, VolatilityState};
use volas_core::dataframe::{LiveState, StateBuffer};
use volas_core::materialization::StateWorkspace;
use volas_core::{Column, DataFrame, MemoryBudget, Result};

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
            let slots = if cache { 3 * StateBuffer::live_bytes::<ResumeSession<C>>() } else { 0 };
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

trait Recurrence: Copy + Send + Sync + 'static {
    type State: Copy + Send + Sync;

    const INPUTS: &'static [&'static str];

    fn words(self) -> usize;
    fn same_binding(self, other: Self) -> bool;
    fn capture(self, data: [&[f64]; 3]) -> Option<Self::State>;
    fn restore(self, snapshot: &[f64]) -> Option<Self::State>;
    fn write(self, state: Self::State, words: &mut [f64]) -> Result<()>;
    fn step(self, state: &mut Self::State, row: [f64; 3]) -> Result<f64>;
    fn advance(self, state: &mut Self::State, data: [&[f64]; 3], values: &mut [f64]) -> Result<()>;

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
    origin.checked_add(row).and_then(|at| at.checked_sub(since)).is_some_and(|rows| rows >= required)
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

#[derive(Clone, Copy)]
struct ResumeSession<C: Recurrence> {
    codec: C,
    live: C::State,
    header: [f64; HEADER_WORDS],
}

impl<C: Recurrence> LiveState for ResumeSession<C> {
    type Item = ();

    fn snapshot_len(&self) -> usize {
        self.codec.frame_words()
    }

    fn write_snapshot(&self, _: &[()], output: &mut [f64]) {
        output[..HEADER_WORDS].copy_from_slice(&self.header);
        // The session restored its activity with this codec and sized the output for it.
        self.codec.write(self.live, &mut output[HEADER_WORDS..HEADER_WORDS + self.codec.words()])
            .expect("a resume session owns its activity");
    }
}

impl<C: Recurrence> ResumeSession<C> {
    fn open(cmd: &super::BoundCommand, codec: C, state: &StateBuffer) -> Option<Self> {
        if let Some(session) = state.live::<Self>() {
            return codec.same_binding(session.codec).then_some(*session);
        }
        Self::restore(cmd, codec, state.words()?)
    }

    fn restore(cmd: &super::BoundCommand, codec: C, words: &[f64]) -> Option<Self> {
        let kernel = super::state::live_kernel(cmd, words)?;
        let header = words[..HEADER_WORDS].try_into().ok()?;
        Some(Self { codec, live: codec.restore(kernel)?, header })
    }

    fn advance(&mut self, data: [&[f64]; 3], values: &mut [f64]) -> Result<()> {
        if data[..C::INPUTS.len()].iter().any(|&v| any_missing(v)) {
            for (i, value) in values.iter_mut().enumerate() {
                *value = advance_row(self.codec, &mut self.live, data.map(|v| v.get(i).copied().unwrap_or(0.0)))?;
            }
            Ok(())
        } else {
            self.codec.advance(&mut self.live, data, values)
        }
    }
}

enum Endpoint {
    Words(Vec<f64>),
    Smoothing(ResumeSession<SmoothingCodec>),
    Volatility(ResumeSession<VolatilityCodec>),
}

// The existing terminal-word allowance covers the fallback payloads.
pub(super) const CACHE_ENDPOINT_HEADERS: u128 = 2 * {
    let smoothing = StateBuffer::live_bytes::<ResumeSession<SmoothingCodec>>();
    let volatility = StateBuffer::live_bytes::<ResumeSession<VolatilityCodec>>();
    if smoothing > volatility { smoothing } else { volatility }
} as u128;

impl Endpoint {
    fn bytes(&self) -> u128 {
        match self {
            Self::Words(words) => StateBuffer::FROZEN_HEADER_BYTES as u128 + words.capacity() as u128 * 8,
            Self::Smoothing(_) => StateBuffer::live_bytes::<ResumeSession<SmoothingCodec>>() as u128,
            Self::Volatility(_) => StateBuffer::live_bytes::<ResumeSession<VolatilityCodec>>() as u128,
        }
    }

    fn materialize(self, workspace: &mut StateWorkspace) -> Result<StateBuffer> {
        let mut slot = None;
        match self {
            Self::Words(words) => return StateBuffer::from_words_in(words, workspace),
            Self::Smoothing(session) => { StateBuffer::stage_live(&mut slot, 0, workspace, |_| session)?; }
            Self::Volatility(session) => { StateBuffer::stage_live(&mut slot, 0, workspace, |_| session)?; }
        }
        Ok(slot.expect("staged continuation"))
    }
}

pub(super) fn cache_endpoints(
    frame: Frame<'_>, node: &Ast, after: Option<Vec<f64>>, before: Option<Vec<f64>>,
) -> Result<[Option<StateBuffer>; 2]> {
    let bound = match node.continuation() {
        Continuation::Own(cmd) => {
            let cmd = super::bound(cmd);
            codec(cmd.name, cmd.sub, cmd.args).map(|codec| (cmd, codec))
        }
        _ => None,
    };
    let endpoints = [after, before].map(|words| words.map(|words| {
        let live = match &bound {
            Some((cmd, Codec::Smoothing(codec))) => ResumeSession::restore(cmd, *codec, &words).map(Endpoint::Smoothing),
            Some((cmd, Codec::Volatility(codec))) => ResumeSession::restore(cmd, *codec, &words).map(Endpoint::Volatility),
            None => None,
        };
        live.unwrap_or(Endpoint::Words(words))
    }));
    let bytes = endpoints.iter().flatten().map(Endpoint::bytes).sum();
    if bytes == 0 { return Ok([None, None]); }
    let storage = frame.storage().expect("cache execution is admitted");
    let mut workspace = StateWorkspace::admit_in(&mut storage.state_credit("cache endpoints", 0, bytes)?)?;
    let [after, before] = endpoints;
    let mut materialize = |endpoint: Option<Endpoint>| endpoint.map(|endpoint| endpoint.materialize(&mut workspace)).transpose();
    Ok([materialize(after)?, materialize(before)?])
}

/// Whether this continuation can retain its active recurrence in the cache.
#[doc(hidden)]
pub fn uses_resume_cache(node: &Ast) -> bool {
    let Continuation::Own(cmd) = node.continuation() else { return false; };
    let bc = super::bound(cmd);
    codec(bc.name, bc.sub, bc.args).is_some()
}

/// Stage one row's activity in an admitted slot. Keep the prior activity as
/// the undo record until the cache publishes the value and new state.
#[doc(hidden)]
pub fn step_resume_cache(
    df: &DataFrame, node: &Ast, (row, since): (usize, usize), previous: &StateBuffer,
    next: &mut Option<StateBuffer>, undo: u128,
) -> Result<Option<f64>> {
    let Continuation::Own(cmd) = node.continuation() else { return Ok(None); };
    let bc = super::bound(cmd);
    let codec = continued!(codec(bc.name, bc.sub, bc.args));
    if row >= df.height() || !super::holds_operands(df, node, row, since) { return Ok(None); }
    if let Codec::Volatility(codec) = codec {
        if !enough_rows(df.origin(), row, since, codec.seed_rows()) { return Ok(None); }
    }
    let mut values = [0.0; 3];
    for (slot, &name) in bc.spec.series.iter().enumerate() {
        values[slot] = continued!(super::row::operand(df, cmd, slot, name, row, &|_, _| None));
    }
    match codec {
        Codec::Smoothing(codec) => stage_step(codec, &bc, df.into(), previous, next, values, undo),
        Codec::Volatility(codec) => stage_step(codec, &bc, df.into(), previous, next, values, undo),
    }
}

#[allow(clippy::too_many_arguments)]
fn stage_step<C: Recurrence>(
    codec: C, cmd: &super::BoundCommand, df: Frame<'_>, previous: &StateBuffer,
    next: &mut Option<StateBuffer>, values: [f64; 3], undo: u128,
) -> Result<Option<f64>> {
    let session = continued!(ResumeSession::open(cmd, codec, previous));
    let resident = previous.allocated_bytes() + undo;
    let workspace = df.storage();
    if workspace.is_none() {
        let budget = MemoryBudget::host_default();
        if let Some(staged) = StateBuffer::reuse_fixed::<ResumeSession<C>>(next, resident, &budget)? {
            *staged = session;
            return advance_row(codec, &mut staged.live, values).map(Some);
        }
    }
    stage_step_cold(session, next, workspace, resident, values)
}

#[cold]
#[inline(never)]
fn stage_step_cold<C: Recurrence>(
    session: ResumeSession<C>, next: &mut Option<StateBuffer>,
    workspace: Option<volas_core::materialization::AdmittedWorkspace>, resident: u128, values: [f64; 3],
) -> Result<Option<f64>> {
    let bytes = StateBuffer::stage_bytes::<ResumeSession<C>>(next, 0)?;
    let mut storage = match workspace {
        Some(workspace) => StateWorkspace::admit_in(&mut workspace.state_credit("live continuation state", resident, bytes)?)?,
        None => StateWorkspace::admit("live continuation state", resident, bytes, &mut MemoryBudget::host_default())?,
    };
    let staged = StateBuffer::stage_live(next, 0, &mut storage, |_| session)?;
    advance_row(session.codec, &mut staged.live, values).map(Some)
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
    let mut session = continued!(ResumeSession::open(cmd, codec, previous));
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
    let bytes = 2 * StateBuffer::live_bytes::<ResumeSession<C>>() as u128;
    let storage = frame.storage().expect("block continuation is admitted");
    let mut workspace = StateWorkspace::admit_in(&mut storage.state_credit("live continuation state", resident, bytes)?)?;
    // Provision both slots before entering the recurrence. Both are exclusive
    // to this operation, so updating their headers never redeems another slot.
    let mut before_last = None;
    let mut final_state = None;
    let before_slot = StateBuffer::stage_live(&mut before_last, 0, &mut workspace, |_| session)?;
    let final_slot = StateBuffer::stage_live(&mut final_state, 0, &mut workspace, |_| session)?;
    let mut position = 0;
    let mut advance = |end: usize| -> Result<ResumeSession<C>> {
        session.advance(data.map(|v| v.get(position..end).unwrap_or_default()), &mut values[position..end])?;
        position = end;
        Ok(session)
    };
    if let (Some(end), Some(snapshot)) = (mark.filter(|&end| end < rows.end), &mut marked)
    {
        snapshot.resize(words, 0.0);
        advance(end - rows.start)?.write_snapshot(&[], snapshot);
    }
    let before = advance(rows.len() - 1)?;
    let last = advance(rows.len())?;
    *before_slot = before;
    *final_slot = last;
    if let Some(snapshot) = marked.as_mut().filter(|_| mark == Some(rows.end)) {
        snapshot.resize(words, 0.0);
        last.write_snapshot(&[], snapshot);
    }
    Ok(Some(CacheResume {
        output: Column::f64(values),
        final_state: final_state.expect("staged final endpoint"),
        before_last: before_last.expect("staged prior endpoint"),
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
        assert_eq!(before.unwrap().snapshot(0, &mut MemoryBudget::host_default()).unwrap().as_ref(), state.words().unwrap());
    }

    #[test]
    fn batch_resume_leaves_output_alone_when_the_smoothing_snapshot_is_invalid() {
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![8.0])], None).unwrap();
        let ops = Operands::rows(&df, &[], 0, 1);
        let mut output = vec![42.0];
        assert!(resume(SmoothingCodec::ema(2), &ops, 0, &[], &mut output, 0).unwrap().is_none());
        assert_eq!(output, [42.0]);
    }

    #[test]
    fn a_replaced_bar_keeps_its_cache_state_when_a_volatility_slot_is_refused() {
        let frame = |prices: Vec<f64>| {
            DataFrame::new(
                ["high", "low", "close"].map(str::to_owned).into(),
                vec![Column::f64(prices); 3],
                None,
            ).unwrap()
        };
        let mut df = frame(vec![2.0, 4.0, 8.0, 16.0]);
        let node = crate::parse("atr:2").unwrap();
        let name = "atr:2";
        let (values, last, before, _) = crate::exec::execute_for_cache(&df, &node).unwrap();
        df.set_computed_column(name, values, std::sync::Arc::new(()), crate::lookback::reach(&node)).unwrap();
        df.set_computed_states(name, last, before).unwrap();
        let old_value = df.column(name).unwrap().get_f64(3);
        assert_eq!(old_value, 5.5);
        // Replace the still-forming bar. The previous complete ATR was 3,
        // so replacing the last true range of 8 with 4 produces 3.5.
        df.replace_last_row(&frame(vec![12.0]), 0).unwrap();
        let prior = df.computed_resume_state(name).unwrap().0.to_vec();
        let Continuation::Own(cmd) = node.continuation() else { panic!("expected a command"); };
        let cmd = super::super::bound(cmd);
        let codec = VolatilityCodec::atr(2);
        let mut checked = false;
        let refused = df.resume_computed(name, |df, previous, next, undo| {
            let occupied = previous.allocated_bytes() + undo + next.as_ref().map_or(0, StateBuffer::allocated_bytes);
            let required = occupied + StateBuffer::live_bytes::<ResumeSession<VolatilityCodec>>() as u128;
            let workspace = super::super::plan::test_workspace(required as usize - 1);
            checked = true;
            stage_step(codec, &cmd, Frame::from(df).with_storage(Some(&workspace)),
                previous, next, [12.0; 3], undo)
        });
        assert!(checked);
        assert!(matches!(refused, Err(volas_core::VolasError::Memory(_))));
        assert!(df.has_stale_computed());
        assert_eq!(df.column(name).unwrap().get_f64(3), old_value);
        assert_eq!(df.computed_resume_state(name).unwrap().0, prior);
        let retried = df.resume_computed(name, |df, previous, next, undo| {
            step_resume_cache(df, &node, (3, 0), previous, next, undo)
        }).unwrap();
        assert_eq!(retried, Some(3.5));
        assert_eq!(df.column(name).unwrap().get_f64(3), 3.5);
        assert!(!df.has_stale_computed());
    }
}
