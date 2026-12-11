//! Admitted shared checkpoint binding proofs.

use std::ops::Deref;

use volas_core::materialization::state::{share_bytes, StateShare};
use volas_core::{MemoryBudget, Result};

use super::CheckpointBinding;

/// Batch sizing and publication helper for checkpoint binding proofs.
pub(super) struct ProofBatch {
    count: usize,
}

impl ProofBatch {
    pub(super) fn new(count: usize) -> Self {
        Self { count }
    }

    pub(super) fn allocated_bytes(&self) -> u128 {
        (self.count as u128).saturating_mul(Proof::BYTES)
    }

    pub(super) fn publish<T>(
        self,
        next: impl FnMut() -> Result<(CheckpointBinding, T)>,
        push: impl FnMut(Proof, T),
    ) -> Result<()> {
        self.publish_in(next, push, &mut MemoryBudget::host_default())
    }

    pub(super) fn publish_in<T>(
        self,
        mut next: impl FnMut() -> Result<(CheckpointBinding, T)>,
        mut push: impl FnMut(Proof, T),
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        if self.count == 0 {
            return Ok(());
        }
        budget.check_transient(self.count, self.allocated_bytes(), "checkpoint binding")?;
        for _ in 0..self.count {
            let (binding, value) = next()?;
            let proof = StateShare::try_new(binding, None, "checkpoint binding")?;
            push(Proof(proof), value);
        }
        Ok(())
    }
}

/// One-word shared handle to an admitted [`CheckpointBinding`].
#[derive(Clone)]
pub(super) struct Proof(StateShare<CheckpointBinding>);

impl Proof {
    const BYTES: u128 = share_bytes::<CheckpointBinding>() as u128;

    pub(super) fn new(binding: CheckpointBinding) -> Result<Self> {
        Self::new_in(binding, &mut MemoryBudget::host_default())
    }

    pub(super) fn new_in(binding: CheckpointBinding, budget: &mut MemoryBudget) -> Result<Self> {
        budget.check_transient(1, Self::BYTES, "checkpoint binding")?;
        StateShare::try_new(binding, None, "checkpoint binding").map(Self)
    }

    pub(super) fn allocated_bytes(&self) -> u128 {
        Self::BYTES
    }

    pub(super) fn resident_bytes(&self, _previous: &mut Option<usize>) -> u128 {
        Self::BYTES
    }
}

impl Deref for Proof {
    type Target = CheckpointBinding;

    fn deref(&self) -> &CheckpointBinding {
        self.0.get()
    }
}

impl std::fmt::Debug for Proof {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.deref().fmt(f)
    }
}

impl PartialEq for Proof {
    fn eq(&self, other: &Self) -> bool {
        self.0.identity() == other.0.identity() || **self == **other
    }
}
