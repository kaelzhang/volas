//! Compute-owned carried continuation state for single and chained directives.

use std::fmt;

use volas_compute::resume::IndicatorState;
use volas_compute::IndicatorOptions;
use volas_core::materialization::{AdmittedVec, AllocSink, BudgetScope};
use volas_core::{Column, MemoryBudget, Result, VolasError};

use crate::types::{Ast, Continuation};

/// Per-stage state inside a chained directive continuation.
pub(crate) struct ChainStageState {
    pub(crate) state: IndicatorState,
    /// Trailing stage output values (up to `plan.span` rows), ending at `next_row`.
    pub(crate) tail: Column,
}

/// Carried continuation state for a `Continuation::Chain` directive.
pub(crate) struct ChainState {
    pub(crate) next_row: usize,
    pub(crate) stages: AdmittedVec<ChainStageState>,
}

/// Carried continuation state for any resumable directive.
#[allow(clippy::large_enum_variant)]
pub(crate) enum CarriedState {
    /// Single indicator command (`Continuation::Own`) backed by Compute's `IndicatorState`.
    Single(IndicatorState),
    /// Composed directive (`Continuation::Chain`) with per-stage states and output tails.
    Chain(ChainState),
}

impl fmt::Debug for CarriedState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Single(state) => f.debug_struct("CarriedState::Single")
                .field("next_row", &state.next_row())
                .finish(),
            Self::Chain(chain) => f.debug_struct("CarriedState::Chain")
                .field("next_row", &chain.next_row)
                .field("stages", &chain.stages.len())
                .finish(),
        }
    }
}

impl CarriedState {
    pub(crate) fn next_row(&self) -> usize {
        match self {
            Self::Single(state) => state.next_row(),
            Self::Chain(chain) => chain.next_row,
        }
    }

    pub(crate) fn has_mavp_covered(&self) -> bool {
        match self {
            Self::Single(state) => state.is_mavp_covered(),
            Self::Chain(chain) => chain.stages.as_slice().iter().any(|s| s.state.is_mavp_covered()),
        }
    }

    pub(crate) fn copy_from(&mut self, src: &Self) -> bool {
        match (self, src) {
            (Self::Single(dst), Self::Single(s)) => dst.copy_from(s),
            (Self::Chain(dst), Self::Chain(s)) => {
                if dst.stages.len() != s.stages.len() {
                    return false;
                }
                for (d_st, s_st) in dst.stages.as_mut_slice().iter_mut().zip(s.stages.as_slice()) {
                    if !d_st.state.copy_from(&s_st.state) {
                        return false;
                    }
                    d_st.tail = s_st.tail.clone();
                }
                dst.next_row = s.next_row;
                true
            }
            _ => false,
        }
    }

    pub(crate) fn fork(&self, sink: &mut AllocSink<'_, '_>) -> Result<Self> {
        match self {
            Self::Single(state) => state.fork(sink).map(Self::Single),
            Self::Chain(chain) => {
                let mut stages = sink.vec(chain.stages.len())?;
                for stage in chain.stages.as_slice() {
                    stages.try_push(
                        ChainStageState {
                            state: stage.state.fork(sink)?,
                            tail: stage.tail.clone(),
                        },
                        sink,
                    )?;
                }
                Ok(Self::Chain(ChainState { next_row: chain.next_row, stages }))
            }
        }
    }

    pub(crate) fn admit_storage_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        if let Self::Chain(chain) = self {
            for stage in chain.stages.as_slice() {
                stage.tail.admit_storage_in(scope)?;
            }
        }
        Ok(())
    }

    pub(crate) fn encode(
        &self,
        node: &Ast,
        options: IndicatorOptions,
        out: &mut AdmittedVec<u8>,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<()> {
        match (self, node.continuation()) {
            (Self::Single(state), Continuation::Own(cmd)) => {
                let Some((codec, _)) = crate::exec_resume::recurrence::typed_codec(
                    &crate::exec_resume::bound(cmd),
                    options,
                )? else {
                    return Err(VolasError::Value("directive has no indicator codec".into()));
                };
                out.try_push(0u8, sink)?;
                let mut payload = sink.vec::<u8>(0)?;
                codec.encode_state(state, &mut payload, sink)?;
                write_u64(out, payload.len() as u64, sink)?;
                out.try_extend_from_slice(payload.as_slice(), sink)?;
                Ok(())
            }
            (Self::Chain(chain), Continuation::Chain(plan)) => {
                if chain.stages.len() != plan.nodes.len() {
                    return Err(VolasError::Value("chain stage count mismatch".into()));
                }
                out.try_push(1u8, sink)?;
                write_u64(out, chain.next_row as u64, sink)?;
                write_u64(out, chain.stages.len() as u64, sink)?;
                for (stage, stage_node) in chain.stages.as_slice().iter().zip(&plan.nodes) {
                    let Continuation::Own(cmd) = stage_node.continuation() else {
                        return Err(VolasError::Value("invalid chain stage node".into()));
                    };
                    let Some((codec, _)) = crate::exec_resume::recurrence::typed_codec(
                        &crate::exec_resume::bound(cmd),
                        options,
                    )? else {
                        return Err(VolasError::Value("chain stage has no indicator codec".into()));
                    };
                    let mut state_bytes = sink.vec::<u8>(0)?;
                    codec.encode_state(&stage.state, &mut state_bytes, sink)?;
                    write_u64(out, state_bytes.len() as u64, sink)?;
                    out.try_extend_from_slice(state_bytes.as_slice(), sink)?;

                    let mut tail_bytes = sink.vec::<u8>(0)?;
                    stage.tail.encode_record(&mut tail_bytes, sink)?;
                    write_u64(out, tail_bytes.len() as u64, sink)?;
                    out.try_extend_from_slice(tail_bytes.as_slice(), sink)?;
                }
                Ok(())
            }
            _ => Err(VolasError::Value("carried state does not match directive continuation".into())),
        }
    }

    pub(crate) fn decode(
        node: &Ast,
        options: IndicatorOptions,
        bytes: &[u8],
        frame: Option<crate::operands::Frame<'_>>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let mut cursor = bytes;
        let tag = read_u8(&mut cursor)?;
        let decode_cmd = |cmd: &crate::types::Command<crate::types::Bound>,
                          payload: &[u8],
                          stage_frame: Option<crate::operands::Frame<'_>>,
                          budget: &mut MemoryBudget|
         -> Result<(volas_compute::resume::IndicatorCodec, IndicatorState)> {
            crate::exec_resume::recurrence::decode_state_command(
                &crate::exec_resume::bound(cmd),
                options,
                payload,
                stage_frame,
                budget,
            )
        };
        let result = match (tag, node.continuation()) {
            (0, Continuation::Own(cmd)) => {
                let payload = read_slice(&mut cursor)?;
                if !cursor.is_empty() {
                    return Err(VolasError::Value("trailing bytes in carried indicator state".into()));
                }
                let (_, state) = decode_cmd(cmd, payload, frame, budget)?;
                Self::Single(state)
            }
            (1, Continuation::Chain(plan)) => {
                let next_row = read_usize(&mut cursor)?;
                let count = read_usize(&mut cursor)?;
                if count != plan.nodes.len() {
                    return Err(VolasError::Value("chain stage count mismatch".into()));
                }
                let mut stages = {
                    let mut scope = budget.scope();
                    let v = scope.sink("decoded carried state").vec(count)?;
                    scope.commit();
                    v
                };
                for stage_node in &plan.nodes {
                    let Continuation::Own(cmd) = stage_node.continuation() else {
                        return Err(VolasError::Value("invalid chain stage node".into()));
                    };
                    let state_bytes = read_slice(&mut cursor)?;
                    let tail_bytes = read_slice(&mut cursor)?;
                    let (codec, state) = decode_cmd(cmd, state_bytes, None, budget)?;
                    if state.next_row() != next_row {
                        return Err(VolasError::Value("chain stage cursor mismatch".into()));
                    }
                    let tail = Column::decode_record(tail_bytes, budget)?;
                    if tail.len() > plan.span || tail.dtype() != codec.output_dtype() {
                        return Err(VolasError::Value("invalid chain stage tail".into()));
                    }
                    let mut scope = budget.scope();
                    {
                        let mut sink = scope.sink("decoded carried state");
                        stages.try_push(ChainStageState { state, tail }, &mut sink)?;
                    }
                    scope.commit();
                }
                if !cursor.is_empty() {
                    return Err(VolasError::Value("trailing bytes in carried chain state".into()));
                }
                Self::Chain(ChainState { next_row, stages })
            }
            _ => {
                return Err(VolasError::Value("carried state tag does not match directive".into()));
            }
        };
        Ok(result)
    }
}

fn write_u64(out: &mut AdmittedVec<u8>, value: u64, sink: &mut AllocSink<'_, '_>) -> Result<()> {
    out.try_extend_from_slice(&value.to_le_bytes(), sink)
}

fn read_u8(cursor: &mut &[u8]) -> Result<u8> {
    let (&first, rest) = cursor
        .split_first()
        .ok_or_else(|| VolasError::Value("truncated carried state".into()))?;
    *cursor = rest;
    Ok(first)
}

fn read_usize(cursor: &mut &[u8]) -> Result<usize> {
    if cursor.len() < 8 {
        return Err(VolasError::Value("truncated carried state".into()));
    }
    let (head, rest) = cursor.split_at(8);
    *cursor = rest;
    let raw = u64::from_le_bytes(head.try_into().expect("8 bytes"));
    usize::try_from(raw).map_err(|_| VolasError::Value("carried state length out of range".into()))
}

fn read_slice<'a>(cursor: &mut &'a [u8]) -> Result<&'a [u8]> {
    let len = read_usize(cursor)?;
    if cursor.len() < len {
        return Err(VolasError::Value("truncated carried state payload".into()));
    }
    let (head, rest) = cursor.split_at(len);
    *cursor = rest;
    Ok(head)
}
