//! Compute-owned carried continuation state for single and chained directives.

use std::fmt;

use volas_compute::resume::IndicatorState;
use volas_compute::IndicatorOptions;
use volas_core::budget::{
    try_alloc_exact_vec, try_extend_exact_vec, try_push_exact_vec, MemoryHold, MemoryReservation,
    OwnerDescriptor, OwnerId,
};
use volas_core::{Column, Result, VolasError};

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
    // Field order is load-bearing: `stages` drops strictly before `_hold` (AR7 §5.2).
    pub(crate) stages: Vec<ChainStageState>,
    _hold: MemoryHold,
    owner_id: OwnerId,
}

impl ChainState {
    /// Assemble a `ChainState`, carving the backing `stages` capacity hold from `res`.
    pub(crate) fn try_new(
        next_row: usize,
        stages: Vec<ChainStageState>,
        res: &mut MemoryReservation,
        role: &'static str,
    ) -> Result<Self> {
        let bytes = vec_capacity_bytes(&stages);
        let hold = if bytes == 0 {
            MemoryHold::empty()
        } else {
            match res.carve_retained(bytes, role) {
                Ok(carved) => carved.into_hold()?,
                Err(err) => {
                    // Ensure `stages` frees before returning so no unowned backing outlives its credit.
                    drop(stages);
                    res.shrink(bytes);
                    return Err(err);
                }
            }
        };
        Ok(Self {
            next_row,
            stages,
            _hold: hold,
            owner_id: OwnerId::next(),
        })
    }

    pub(crate) fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        let bytes = vec_capacity_bytes(&self.stages);
        if bytes > 0 {
            push_owner(
                out,
                OwnerDescriptor::from_hold(self.owner_id, &self._hold, bytes),
            )?;
        }
        for stage in &self.stages {
            stage.state.collect_owners(out)?;
            stage.tail.collect_owners(out)?;
        }
        Ok(())
    }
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
            Self::Single(state) => f
                .debug_struct("CarriedState::Single")
                .field("next_row", &state.next_row())
                .finish(),
            Self::Chain(chain) => f
                .debug_struct("CarriedState::Chain")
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
            Self::Chain(chain) => chain.stages.iter().any(|s| s.state.is_mavp_covered()),
        }
    }

    pub(crate) fn copy_from(&mut self, src: &Self) -> bool {
        match (self, src) {
            (Self::Single(dst), Self::Single(s)) => dst.copy_from(s),
            (Self::Chain(dst), Self::Chain(s)) => {
                if dst.stages.len() != s.stages.len() {
                    return false;
                }
                for (d_st, s_st) in dst.stages.iter_mut().zip(&s.stages) {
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

    pub(crate) fn fork(&self, res: &mut MemoryReservation) -> Result<Self> {
        match self {
            Self::Single(state) => state.fork(res).map(Self::Single),
            Self::Chain(chain) => {
                let mut stages =
                    try_alloc_exact_vec::<ChainStageState>(chain.stages.len(), res, "chain state")?;
                let stages_bytes = vec_capacity_bytes(&stages);
                for stage in &chain.stages {
                    match stage.state.fork(res) {
                        Ok(forked_state) => stages.push(ChainStageState {
                            state: forked_state,
                            tail: stage.tail.clone(),
                        }),
                        Err(err) => {
                            drop(stages);
                            res.shrink(stages_bytes);
                            return Err(err);
                        }
                    }
                }
                ChainState::try_new(chain.next_row, stages, res, "chain state stages")
                    .map(Self::Chain)
            }
        }
    }

    pub(crate) fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        match self {
            Self::Single(state) => state.collect_owners(out),
            Self::Chain(chain) => chain.collect_owners(out),
        }
    }

    pub(crate) fn encode(
        &self,
        node: &Ast,
        options: IndicatorOptions,
        out: &mut Vec<u8>,
        res: &mut MemoryReservation,
    ) -> Result<()> {
        match (self, node.continuation()) {
            (Self::Single(state), Continuation::Own(cmd)) => {
                let Some((codec, _)) = crate::exec_resume::recurrence::typed_codec(
                    &crate::exec_resume::bound(cmd),
                    options,
                )?
                else {
                    return Err(VolasError::Value("directive has no indicator codec".into()));
                };
                try_push_exact_vec(out, 0u8, res, "carried state record")?;
                let mut payload = Vec::new();
                let write_res = (|| -> Result<()> {
                    codec.encode_state_funded(state, &mut payload, res)?;
                    write_u64(out, payload.len() as u64, res)?;
                    try_extend_exact_vec(out, &payload, res, "carried state record")
                })();
                drop_vec_shrink(payload, res);
                write_res
            }
            (Self::Chain(chain), Continuation::Chain(plan)) => {
                if chain.stages.len() != plan.nodes.len() {
                    return Err(VolasError::Value("chain stage count mismatch".into()));
                }
                try_push_exact_vec(out, 1u8, res, "carried state record")?;
                write_u64(out, chain.next_row as u64, res)?;
                write_u64(out, chain.stages.len() as u64, res)?;
                for (stage, stage_node) in chain.stages.iter().zip(&plan.nodes) {
                    let Continuation::Own(cmd) = stage_node.continuation() else {
                        return Err(VolasError::Value("invalid chain stage node".into()));
                    };
                    let Some((codec, _)) = crate::exec_resume::recurrence::typed_codec(
                        &crate::exec_resume::bound(cmd),
                        options,
                    )?
                    else {
                        return Err(VolasError::Value(
                            "chain stage has no indicator codec".into(),
                        ));
                    };
                    let mut state_bytes = Vec::new();
                    let state_res = (|| -> Result<()> {
                        codec.encode_state_funded(&stage.state, &mut state_bytes, res)?;
                        write_u64(out, state_bytes.len() as u64, res)?;
                        try_extend_exact_vec(out, &state_bytes, res, "carried state record")
                    })();
                    drop_vec_shrink(state_bytes, res);
                    state_res?;

                    let mut tail_bytes = Vec::new();
                    let tail_res = (|| -> Result<()> {
                        stage.tail.encode_record_funded(&mut tail_bytes, res)?;
                        write_u64(out, tail_bytes.len() as u64, res)?;
                        try_extend_exact_vec(out, &tail_bytes, res, "carried state record")
                    })();
                    drop_vec_shrink(tail_bytes, res);
                    tail_res?;
                }
                Ok(())
            }
            _ => Err(VolasError::Value(
                "carried state does not match directive continuation".into(),
            )),
        }
    }

    pub(crate) fn decode(
        node: &Ast,
        options: IndicatorOptions,
        bytes: &[u8],
        frame: Option<crate::operands::Frame<'_>>,
        res: &mut MemoryReservation,
    ) -> Result<Self> {
        let budget = res.budget().ok_or_else(|| {
            VolasError::Value("carried state decode requires a budget-backed reservation".into())
        })?;
        let mut cursor = bytes;
        let tag = read_u8(&mut cursor)?;
        let decode_cmd = |cmd: &crate::types::Command<crate::types::Bound>,
                          payload: &[u8],
                          stage_frame: Option<crate::operands::Frame<'_>>|
         -> Result<(volas_compute::resume::IndicatorCodec, IndicatorState)> {
            crate::exec_resume::recurrence::decode_state_command(
                &crate::exec_resume::bound(cmd),
                options,
                payload,
                stage_frame,
                &budget,
            )
        };
        let result = match (tag, node.continuation()) {
            (0, Continuation::Own(cmd)) => {
                let payload = read_slice(&mut cursor)?;
                if !cursor.is_empty() {
                    return Err(VolasError::Value(
                        "trailing bytes in carried indicator state".into(),
                    ));
                }
                let (_, state) = decode_cmd(cmd, payload, frame)?;
                Self::Single(state)
            }
            (1, Continuation::Chain(plan)) => {
                let next_row = read_usize(&mut cursor)?;
                let count = read_usize(&mut cursor)?;
                if count != plan.nodes.len() {
                    return Err(VolasError::Value("chain stage count mismatch".into()));
                }
                let mut stages =
                    try_alloc_exact_vec::<ChainStageState>(count, res, "decoded carried state")?;
                let stages_bytes = vec_capacity_bytes(&stages);
                let fill_res = (|| -> Result<()> {
                    for stage_node in &plan.nodes {
                        let Continuation::Own(cmd) = stage_node.continuation() else {
                            return Err(VolasError::Value("invalid chain stage node".into()));
                        };
                        let state_bytes = read_slice(&mut cursor)?;
                        let tail_bytes = read_slice(&mut cursor)?;
                        let (codec, state) = decode_cmd(cmd, state_bytes, None)?;
                        if state.next_row() != next_row {
                            return Err(VolasError::Value("chain stage cursor mismatch".into()));
                        }
                        let tail = Column::decode_record_funded(tail_bytes, &budget)?;
                        if tail.len() > plan.span || tail.dtype() != codec.output_dtype() {
                            return Err(VolasError::Value("invalid chain stage tail".into()));
                        }
                        stages.push(ChainStageState { state, tail });
                    }
                    if !cursor.is_empty() {
                        return Err(VolasError::Value(
                            "trailing bytes in carried chain state".into(),
                        ));
                    }
                    Ok(())
                })();
                if let Err(err) = fill_res {
                    drop(stages);
                    res.shrink(stages_bytes);
                    return Err(err);
                }
                Self::Chain(ChainState::try_new(next_row, stages, res, "chain state stages")?)
            }
            _ => {
                return Err(VolasError::Value(
                    "carried state tag does not match directive".into(),
                ));
            }
        };
        Ok(result)
    }
}

#[inline]
fn vec_capacity_bytes<T>(vec: &Vec<T>) -> u64 {
    (vec.capacity() as u128)
        .saturating_mul(std::mem::size_of::<T>() as u128)
        .min(u64::MAX as u128) as u64
}

#[inline]
fn drop_vec_shrink<T>(vec: Vec<T>, res: &mut MemoryReservation) {
    let bytes = vec_capacity_bytes(&vec);
    drop(vec);
    res.shrink(bytes);
}

#[inline]
fn push_owner(out: &mut Vec<OwnerDescriptor>, desc: OwnerDescriptor) -> Result<()> {
    out.try_reserve(1)
        .map_err(|_| VolasError::allocator_failure(1, "carried state owner descriptors"))?;
    out.push(desc);
    Ok(())
}

fn write_u64(out: &mut Vec<u8>, value: u64, res: &mut MemoryReservation) -> Result<()> {
    try_extend_exact_vec(out, &value.to_le_bytes(), res, "carried state record")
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

#[cfg(test)]
mod tests {
    use volas_core::budget::MemoryBudget;

    use super::{vec_capacity_bytes, ChainStageState, ChainState};

    #[test]
    fn chain_state_try_new_zero_capacity_uses_empty_hold() {
        let budget = MemoryBudget::tracked_with_quantum(1);
        let mut res = budget.try_reserve(0, "zero chain stages").unwrap();
        let state = ChainState::try_new(7, Vec::new(), &mut res, "chain test").unwrap();
        assert_eq!(state.next_row, 7);
        assert!(state.stages.is_empty());
        assert_eq!(budget.report().reserved_bytes, 0);
        let mut owners = Vec::new();
        state.collect_owners(&mut owners).unwrap();
        assert!(owners.is_empty());
    }

    #[test]
    fn chain_state_try_new_carve_failure_drops_stages_and_shrinks_reservation() {
        let budget = MemoryBudget::tracked_with_quantum(1);
        let stages = Vec::<ChainStageState>::with_capacity(2);
        let bytes = vec_capacity_bytes(&stages);
        assert!(bytes > 1);
        let mut res = budget
            .try_reserve(u128::from(bytes - 1), "underfunded chain stages")
            .unwrap();
        assert_eq!(budget.report().reserved_bytes, bytes - 1);

        let err = ChainState::try_new(3, stages, &mut res, "chain test").err();
        assert!(
            err.is_some(),
            "carve_retained must fail when reservation is smaller than capacity",
        );
        assert_eq!(
            budget.report().reserved_bytes,
            0,
            "failed ChainState::try_new must shrink remaining reservation credit back to ledger",
        );
    }
}
