//! Proofs for the carried rows of a cached column.

use super::{CheckpointBinding, CheckpointPhase, ComputedMeta, DataFrame};
use crate::materialization::state::{share_bytes, StateShare};
use crate::{MemoryBudget, Result};

type Bindings = [Option<CheckpointBinding>; 2];

#[derive(Debug)]
pub(super) struct StateProof {
    forming: CheckpointBinding,
    closed: CheckpointBinding,
}

impl StateProof {
    fn new(binding: CheckpointBinding) -> Self {
        Self {
            forming: CheckpointBinding { phase: CheckpointPhase::Forming, ..binding.clone() },
            closed: CheckpointBinding { phase: CheckpointPhase::Closed, ..binding },
        }
    }
}

pub(super) type StateProofs = StateShare<[Option<StateProof>; 2]>;
pub(super) const STATE_PROOF_BYTES: u128 = share_bytes::<[Option<StateProof>; 2]>() as u128;

pub(super) fn own_state_proofs(bindings: Bindings) -> Result<Option<StateProofs>> {
    if bindings.iter().all(Option::is_none) {
        return Ok(None);
    }
    const ROLE: &str = "computed endpoint proofs";
    MemoryBudget::host_default().check_transient(1, STATE_PROOF_BYTES, ROLE)?;
    StateShare::try_new(bindings.map(|binding| binding.map(StateProof::new)), None, ROLE).map(Some)
}

pub(super) struct PreparedStateProofs {
    bindings: Bindings,
    replacement: Option<StateProofs>,
}

impl PreparedStateProofs {
    pub(super) fn land(self, meta: &mut ComputedMeta) {
        if let Some(proofs) = self.replacement {
            meta.state_bindings = Some(proofs);
        } else {
            let proofs = meta.state_bindings.as_mut().and_then(StateShare::get_mut).expect("exclusive endpoint proofs");
            *proofs = self.bindings.map(|binding| binding.map(StateProof::new));
        }
    }
}

impl DataFrame {
    pub(super) fn prepare_step_proofs(&mut self, name: &str, prior: CheckpointBinding) -> Result<PreparedStateProofs> {
        let next = self.checkpoint_binding(prior.key.clone(), prior.options, prior.history_start, prior.covered.end + 1)?;
        self.computed.get_mut(name).expect("lent by this call").stage_state_proofs([Some(next), Some(prior)])
    }
}

impl ComputedMeta {
    pub(super) fn proof_at(&self, end: usize, forming: bool) -> Option<&CheckpointBinding> {
        self.state_bindings.as_ref()?.get().iter().flatten()
            .find(|proof| proof.closed.covered.end == end)
            .map(|proof| if forming { &proof.forming } else { &proof.closed })
    }

    pub(super) fn stage_state_proofs(&mut self, bindings: Bindings) -> Result<PreparedStateProofs> {
        let replacement = if self.state_bindings.as_mut().and_then(StateShare::get_mut).is_some() {
            None
        } else {
            own_state_proofs(bindings.clone())?
        };
        Ok(PreparedStateProofs { bindings, replacement })
    }

    #[cfg(test)]
    pub(super) fn displace_state_proof(&mut self, end: usize) {
        let proofs = self.state_bindings.as_mut().and_then(StateShare::get_mut).unwrap();
        for proof in proofs.iter_mut().flatten() {
            if proof.closed.covered.end == end {
                proof.closed.covered.end = usize::MAX;
                proof.forming.covered.end = usize::MAX;
            }
        }
    }
}
