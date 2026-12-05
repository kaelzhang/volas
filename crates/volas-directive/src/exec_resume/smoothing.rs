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

    fn into_buffer(self) -> Result<StateBuffer> {
        let mut slot = None;
        StateBuffer::stage_live(&mut slot, self)?;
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
) -> Result<Option<f64>> {
    let Continuation::Own(cmd) = node.continuation() else { return Ok(None); };
    let bc = super::bound(cmd);
    let codec = continued!(codec(bc.name, bc.sub, bc.args));
    if row >= df.height() || !super::holds_operands(df, node, row, since) {
        return Ok(None);
    }
    let price = continued!(super::row::operand(df, cmd, 0, "close", row, &|_, _| None));
    let live = continued!(CachedSmoothing::open(&bc, codec, previous));
    let staged = StateBuffer::stage_live(next, live)?;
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
        .alloc(codec.layout().snapshot_words, "smoothing state")?;
    codec.snapshot_bound(live, &mut snapshot);
    Ok(Some(snapshot))
}

pub(super) fn resume(
    codec: SmoothingCodec,
    ops: &Operands,
    from: usize,
    snapshot: &[f64],
    out: &mut Vec<f64>,
) -> Result<Option<Vec<f64>>> {
    let Some(mut session) = ResumeSession::restore(codec, snapshot) else {
        return Ok(None);
    };
    let prices = continued!(super::propagate_memory(ops.f64(0, "close"))?);
    let prices = continued!(prices.get(from..));
    let frame: Frame<'_> = ops.frame();
    let mut next = frame.alloc(codec.layout().snapshot_words, "smoothing state")?;
    let row = out.len();
    frame.reserve(out, prices.len(), "directive output values")?;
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
    let storage = DirectiveExecPlan::resume_storage(df, node, rows.end - start, FRAME_WORDS)?;
    let frame = df.with_storage(Some(&storage));
    let operands = Operands::rows(frame, bc.series, start, rows.end);
    let close = continued!(super::propagate_memory(operands.f64(0, "close"))?);
    let close = &close[rows.start - start..];
    let mut values = frame.alloc(rows.len(), "directive output values")?;
    values.resize(rows.len(), 0.0);
    let mut marked = mark
        .map(|_| frame.alloc(FRAME_WORDS, "smoothing checkpoint"))
        .transpose()?;
    let mut before_last = Some(live.into_buffer()?);
    let mut final_state = Some(live.into_buffer()?);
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
    StateBuffer::stage_live(&mut before_last, before)?;
    StateBuffer::stage_live(&mut final_state, last)?;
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
    fn batch_resume_leaves_output_alone_when_the_smoothing_snapshot_is_invalid() {
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![8.0])], None).unwrap();
        let ops = Operands::rows(&df, &[], 0, 1);
        let mut output = vec![42.0];
        assert!(resume(SmoothingCodec::ema(2), &ops, 0, &[], &mut output).unwrap().is_none());
        assert_eq!(output, [42.0]);
    }
}
