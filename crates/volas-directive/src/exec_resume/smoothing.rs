//! Bind scalar averages to their compute-owned state and keep it live across a block.

use crate::exec::arg_usize;
use crate::operands::{Frame, Operands};
use crate::types::{ArgValue, Ast, Continuation};
use volas_compute::raw::indicators::{SmoothingCodec, SmoothingState};
use volas_core::dataframe::{LiveState, StateBuffer};
use volas_core::{Column, DataFrame, Result};

pub(super) fn codec(name: &str, sub: Option<&str>, args: &[ArgValue]) -> Option<SmoothingCodec> {
    match (name, sub) {
        ("ema", None) => Some(SmoothingCodec::ema(arg_usize(args, 0))),
        ("keltner", None) => Some(SmoothingCodec::keltner_middle(arg_usize(args, 0))),
        ("smma", None) => Some(SmoothingCodec::wilder(arg_usize(args, 0))),
        _ => None,
    }
}

/// One seeded scalar continuation. Opening and freezing are explicit boundaries.
#[derive(Clone, Copy)]
struct ResumeSession {
    codec: SmoothingCodec,
    live: SmoothingState,
}

const HEADER_WORDS: usize = 6;
const FRAME_WORDS: usize = HEADER_WORDS + SmoothingCodec::BOUND_WORDS + 1;

/// The cache retains the activity and the framing needed to publish it on request.
#[derive(Clone, Copy)]
struct CachedSmoothing {
    session: ResumeSession,
    header: [f64; HEADER_WORDS],
}

impl CachedSmoothing {
    fn open(cmd: &super::BoundCommand, codec: SmoothingCodec, state: &StateBuffer) -> Option<Self> {
        if let Some(live) = state.live::<Self>() {
            return codec.same_binding(live.session.codec).then_some(*live);
        }
        let kernel = super::state::smoothing_kernel(cmd, state)?;
        let header = state[..HEADER_WORDS].try_into().ok()?;
        Some(Self { session: ResumeSession::restore(codec, kernel)?, header })
    }

    fn into_buffer(self, frame: Frame<'_>, resident: u128) -> Result<StateBuffer> {
        let mut slot = None;
        StateBuffer::stage_live_in(&mut slot, self, frame.storage(), resident)?;
        Ok(slot.expect("staged continuation"))
    }
}

impl LiveState for CachedSmoothing {
    type Snapshot = [f64; FRAME_WORDS];

    fn snapshot(&self) -> Self::Snapshot {
        let mut words = [0.0; FRAME_WORDS];
        words[..HEADER_WORDS].copy_from_slice(&self.header);
        self.session.codec.write_bound(
            self.session.live,
            &mut words[HEADER_WORDS..FRAME_WORDS - 1],
        );
        words
    }
}

pub(super) const CACHE_SLOT_BYTES: usize = StateBuffer::live_bytes::<CachedSmoothing>();

/// Advance the cache's smoothing activity using its current state and a reusable
/// slot. The previous slot is the undo record until core publishes the value.
#[doc(hidden)]
pub fn step_smoothing_cache(
    df: &DataFrame,
    node: &Ast,
    (row, since): (usize, usize),
    previous: &StateBuffer,
    next: &mut Option<StateBuffer>,
    undo: u128,
) -> Result<Option<f64>> {
    let Continuation::Own(cmd) = node.continuation() else { return Ok(None); };
    let bc = super::bound(cmd);
    let codec = continued!(codec(bc.name, bc.sub, bc.args));
    if row >= df.height() || !super::holds_operands(df, node, row, since) {
        return Ok(None);
    }
    let price = continued!(super::row::operand(df, cmd, 0, "close", row, &|_, _| None));
    let live = continued!(CachedSmoothing::open(&bc, codec, previous));
    let resident = previous.allocated_bytes() + undo;
    let storage = if StateBuffer::can_reuse_live::<CachedSmoothing>(next) {
        None
    } else {
        let occupied = resident + next.as_ref().map_or(0, StateBuffer::allocated_bytes);
        Some(super::plan::DirectiveExecPlan::resume_storage_in(
            df.into(), node, 1, FRAME_WORDS, occupied,
        )?)
    };
    let staged = StateBuffer::stage_live_in(next, live, storage, resident)?;
    Ok(Some(staged.session.step(price)))
}

/// Whether this continuation can retain a smoothing activity in the cache.
#[doc(hidden)]
pub fn uses_smoothing_cache(node: &Ast) -> bool {
    let Continuation::Own(cmd) = node.continuation() else { return false; };
    let bc = super::bound(cmd);
    codec(bc.name, bc.sub, bc.args).is_some()
}

impl ResumeSession {
    fn restore(codec: SmoothingCodec, snapshot: &[f64]) -> Option<Self> {
        Some(Self {
            codec,
            live: codec.restore_bound(snapshot)?,
        })
    }

    fn advance(&mut self, prices: &[f64], sink: &mut [f64]) {
        self.codec.advance_block(&mut self.live, prices, sink);
    }

    fn advance_cache(&mut self, prices: &[f64], sink: &mut [f64]) {
        if volas_compute::missing::any_missing(prices) {
            for (&price, value) in prices.iter().zip(sink) {
                *value = self.step(price);
            }
        } else {
            self.advance(prices, sink);
        }
    }

    fn step(&mut self, price: f64) -> f64 {
        if volas_compute::missing::is_missing(price) {
            f64::NAN
        } else {
            self.codec.advance(&mut self.live, price)
        }
    }

    fn snapshot_into(&self, snapshot: &mut Vec<f64>) {
        self.codec.snapshot_bound(self.live, snapshot);
    }
}

pub(super) fn capture(codec: SmoothingCodec, ops: &Operands) -> Result<Option<Vec<f64>>> {
    let values = continued!(super::propagate_memory(ops.f64(0, "close"))?);
    let live = continued!(codec.capture(&values));
    let mut snapshot = ops
        .frame()
        .alloc(codec.layout().snapshot_words, "smoothing state", 0)?;
    codec.snapshot_bound(live, &mut snapshot);
    Ok(Some(snapshot))
}

pub(super) fn resume(
    codec: SmoothingCodec,
    ops: &Operands,
    from: usize,
    snapshot: &[f64],
    out: &mut Vec<f64>,
    resident: u128,
) -> Result<Option<Vec<f64>>> {
    let Some(mut session) = ResumeSession::restore(codec, snapshot) else {
        return Ok(None);
    };
    let prices = continued!(super::propagate_memory(ops.f64(0, "close"))?);
    let prices = continued!(prices.get(from..));
    let frame: Frame<'_> = ops.frame();
    let resident = resident + size_of_val(snapshot) as u128;
    let mut next = frame.alloc(codec.layout().snapshot_words, "smoothing state", resident + out.capacity() as u128 * 8)?;
    let row = out.len();
    frame.reserve(out, prices.len(), "directive output values", resident + next.capacity() as u128 * 8)?;
    out.resize(row + prices.len(), 0.0);
    session.advance(prices, &mut out[row..]);
    session.snapshot_into(&mut next);
    Ok(Some(next))
}

pub(super) fn step(
    codec: SmoothingCodec,
    price: f64,
    snapshot: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    let mut session = ResumeSession::restore(codec, snapshot)?;
    let value = session.step(price);
    session
        .codec
        .write_bound(session.live, next)
        .then_some(value)
}

/// Values and the explicitly requested checkpoints produced by one cache continuation.
#[doc(hidden)]
pub struct SmoothingResume {
    pub output: Column,
    pub final_state: StateBuffer,
    pub before_last: StateBuffer,
    pub marked: Option<Vec<f64>>,
}

/// Open one scalar average for an entire cache refresh. Reserve the output and
/// endpoint snapshots before advancing, so a refusal publishes nothing.
#[doc(hidden)]
pub fn resume_smoothing_cache(
    df: &DataFrame,
    node: &Ast,
    previous: &StateBuffer,
    rows: std::ops::Range<usize>,
    since: usize,
    mark: Option<usize>,
    resident: u128,
) -> Result<Option<SmoothingResume>> {
    use super::plan::DirectiveExecPlan;
    let Continuation::Own(cmd) = node.continuation() else {
        return Ok(None);
    };
    let bc = super::bound(cmd);
    let Some(codec) = codec(bc.name, bc.sub, bc.args) else {
        return Ok(None);
    };
    if rows.start > rows.end
        || rows.end > df.height()
        || rows.is_empty()
        || !super::holds_operands(df, node, rows.start, since)
    {
        return Ok(None);
    }
    df.check_computed_positions()?;
    if since > df.origin() + rows.start
        || mark.is_some_and(|end| end <= rows.start || end > rows.end)
    {
        return Ok(None);
    }
    let mut live = continued!(CachedSmoothing::open(&bc, codec, previous));
    let start = super::window_start(node, cmd, rows.start);
    let df: Frame<'_> = df.into();
    let resident = resident + previous.allocated_bytes();
    let storage = DirectiveExecPlan::resume_storage_in(df, node, rows.end - start, FRAME_WORDS, resident)?;
    let frame = df.with_storage(Some(storage)).with_resident(resident);
    let operands = Operands::rows(frame, bc.series, start, rows.end);
    let close = continued!(super::propagate_memory(operands.f64(0, "close"))?);
    let close = &close[rows.start - start..];
    let frame = operands.frame();
    let mut values = frame.alloc(rows.len(), "directive output values", 0)?;
    values.resize(rows.len(), 0.0);
    let values_bytes = values.capacity() as u128 * 8;
    let mut marked = mark
        .map(|_| frame.alloc(FRAME_WORDS, "smoothing checkpoint", values_bytes))
        .transpose()?;
    let resident = values_bytes + marked.as_ref().map_or(0, |words| words.capacity() as u128 * 8);
    let before_buffer = live.into_buffer(frame, resident)?;
    let resident = resident + before_buffer.allocated_bytes();
    let mut before_last = Some(before_buffer);
    let mut final_state = Some(live.into_buffer(frame, resident)?);
    let last = rows.len() - 1;
    let mut position = 0;
    let mut advance = |end: usize| {
        live.session.advance_cache(&close[position..end], &mut values[position..end]);
        position = end;
        live
    };
    if let Some(snapshot) = &mut marked {
        if let Some(end) = mark.filter(|&end| end < rows.end) {
            snapshot.extend(advance(end - rows.start).snapshot());
        }
    }
    let before = advance(last);
    let last = advance(rows.len());
    StateBuffer::stage_live_in(&mut before_last, before, frame.storage(), resident)?;
    StateBuffer::stage_live_in(&mut final_state, last, frame.storage(), resident)?;
    if let Some(snapshot) = &mut marked {
        if mark == Some(rows.end) {
            snapshot.extend(last.snapshot());
        }
    }
    Ok(Some(SmoothingResume {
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
            codec.snapshot_bound(codec.capture(&prices[..2]).unwrap(), &mut snapshot);
            let bytes = (2 * snapshot.len() + 1) * size_of::<f64>();
            let workspace = super::super::plan::test_workspace(bytes);
            let ops = Operands::new(Frame::from(&df).with_storage(Some(workspace)), &[]);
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
        let state = super::super::initial_state(&df, &node, 2).unwrap().unwrap().into();
        let live = CachedSmoothing::open(&cmd, SmoothingCodec::ema(2), &state).unwrap();
        let workspace = super::super::plan::test_workspace(2 * CACHE_SLOT_BYTES - 1);
        let frame = Frame::from(&df).with_storage(Some(workspace));
        let before = live.into_buffer(frame, 0).unwrap();
        assert!(matches!(live.into_buffer(frame, before.allocated_bytes()), Err(volas_core::VolasError::Memory(_))));
        assert_eq!(&*before, &*state);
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
