//! Shared workspace handles for fallible allocation admission.

use crate::error::Result;

use super::reservation_error;

/// Allocation access to a shared ledger.
#[derive(Clone)]
pub struct AdmittedWorkspace {
    pub(super) role: &'static str,
    cap_source: super::budget::CapSource,
    state_capacity: Option<super::state::StateShare<super::state::Capacity>>,
    inline_capacity: u128,
}

impl AdmittedWorkspace {
    #[inline]
    pub(super) fn from_budget(role: &'static str, budget: &super::MemoryBudget) -> Self {
        Self {
            role,
            cap_source: budget.cap_source(),
            state_capacity: budget.state_capacity(role).ok(),
            inline_capacity: 0,
        }
    }

    /// Zero-allocation host-cap workspace for in-place scalar steps that perform no heap reserves.
    #[doc(hidden)]
    #[inline]
    pub fn host_inline(role: &'static str, remaining: u128) -> Self {
        Self {
            role,
            cap_source: super::budget::CapSource::HostPhysical(remaining.min(u128::from(u64::MAX)) as u64),
            state_capacity: None,
            inline_capacity: remaining,
        }
    }

    #[inline]
    pub(super) fn is_host_inline(&self) -> bool {
        self.state_capacity.is_none()
    }

    /// Heap storage for the workspace's shared capacity token.
    #[doc(hidden)]
    pub const fn owner_bytes() -> u128 {
        super::state::share_bytes::<super::state::Capacity>() as u128
    }

    #[inline]
    pub(super) fn cap_source(&self) -> super::budget::CapSource {
        self.cap_source
    }

    pub(crate) fn capacity(&self) -> u128 {
        self.state_capacity
            .as_ref()
            .map_or(self.inline_capacity, |capacity| capacity.get().remaining())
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
        self.state_capacity
            .as_ref()
            .ok_or_else(|| reservation_error(1, role))
    }

    /// Reserve a disjoint, single-use state allocation grant.
    #[doc(hidden)]
    pub fn state_credit(
        &self,
        role: &'static str,
        resident: u128,
        bytes: u128,
    ) -> Result<super::StateCredit> {
        super::StateCredit::reserve(role, resident, bytes, self)
    }

    /// Name the allocation for a refusal while preserving the admitted capacity.
    pub fn with_role(&self, role: &'static str) -> Self {
        Self { role, ..self.clone() }
    }

    /// Check a concurrent allocation against this workspace's admitted capacity.
    pub fn check(&self, count: usize, bytes: u128) -> Result<()> {
        if bytes <= self.capacity() {
            Ok(())
        } else {
            Err(self.cap_source.workspace_exhausted(count, self.role))
        }
    }

    /// Allocate a vector with a fallible exact reservation.
    pub fn alloc_vec<T>(&self, capacity: usize, live_bytes: u128) -> Result<Vec<T>> {
        let bytes = std::alloc::Layout::array::<T>(capacity)
            .map_err(|_| super::capacity_overflow(self.role))?.size() as u128;
        self.check(capacity, live_bytes.saturating_add(bytes))?;
        let mut values = Vec::new();
        values.try_reserve_exact(capacity).map_err(|_| reservation_error(capacity, self.role))?;
        Ok(values)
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
