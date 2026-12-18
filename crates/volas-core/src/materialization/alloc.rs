//! Shared workspace handles for fallible allocation admission.

use crate::error::Result;

use super::budget::BudgetLedger;
use super::reservation_error;

#[derive(Clone)]
pub(super) enum WorkspaceLedger {
    Shared(super::state::StateShare<super::state::Capacity>),
    Ephemeral { limit: u128 },
}

/// Allocation access to a shared ledger.
#[derive(Clone)]
pub struct AdmittedWorkspace {
    pub(super) role: &'static str,
    cap_source: super::budget::CapSource,
    pub(super) ledger: WorkspaceLedger,
}

impl AdmittedWorkspace {
    /// Exact header byte cost charged when attaching a `volas_numeric::SpillBudget`
    /// to this workspace's ledger via [`Self::admit_wide_spill`].
    pub const WIDE_SPILL_HEADER_BYTES: u128 = super::ownership::LEDGER_SPILL_HEADER_BYTES;

    #[inline]
    pub(super) fn from_budget(role: &'static str, budget: &super::MemoryBudget) -> Self {
        let ledger = match budget.ledger() {
            BudgetLedger::Shared(capacity) => WorkspaceLedger::Shared(capacity.clone()),
            BudgetLedger::Ephemeral { limit } => WorkspaceLedger::Ephemeral { limit: *limit },
        };
        Self {
            role,
            cap_source: budget.cap_source(),
            ledger,
        }
    }

    #[inline]
    pub(super) fn cap_source(&self) -> super::budget::CapSource {
        self.cap_source
    }

    pub(crate) fn capacity(&self) -> u128 {
        match &self.ledger {
            WorkspaceLedger::Shared(capacity) => capacity.get().remaining(),
            WorkspaceLedger::Ephemeral { limit } => *limit,
        }
    }

    /// Report the caller's cap when a spill cannot fit the admitted workspace.
    #[doc(hidden)]
    #[cold]
    #[inline(never)]
    pub fn over_budget_for_spill(&self, role: &str) -> crate::VolasError {
        self.cap_source.workspace_exhausted(1, role)
    }

    pub(super) fn state_capacity(
        &self,
        role: &'static str,
    ) -> Result<&super::state::StateShare<super::state::Capacity>> {
        match &self.ledger {
            WorkspaceLedger::Shared(capacity) => Ok(capacity),
            WorkspaceLedger::Ephemeral { .. } => Err(reservation_error(1, role)),
        }
    }

    /// Name the allocation for a refusal while preserving the admitted capacity.
    pub fn with_role(&self, role: &'static str) -> Self {
        Self {
            role,
            ..self.clone()
        }
    }
}

#[cfg(test)]
std::thread_local! {
    static FAIL_ALLOC_VEC_COUNTDOWN: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) fn should_fail_alloc_vec() -> bool {
    FAIL_ALLOC_VEC_COUNTDOWN.with(|cell| match cell.get() {
        Some(0) => {
            cell.set(None);
            true
        }
        Some(n) => {
            cell.set(Some(n - 1));
            false
        }
        None => false,
    })
}

#[cfg(test)]
pub(crate) struct FailAllocVecGuard;

#[cfg(test)]
impl Drop for FailAllocVecGuard {
    fn drop(&mut self) {
        FAIL_ALLOC_VEC_COUNTDOWN.with(|cell| cell.set(None));
    }
}

#[cfg(test)]
pub(crate) fn fail_next_alloc_vec(skip: usize) -> FailAllocVecGuard {
    FAIL_ALLOC_VEC_COUNTDOWN.with(|cell| cell.set(Some(skip)));
    FailAllocVecGuard
}
