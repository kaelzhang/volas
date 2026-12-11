//! Cumulative memory budget and rollback scope shared across all plans.

use std::ops::{Deref, DerefMut};

use crate::{host_memory, Result, VolasError};

use super::state::{Capacity, StateShare};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CapSource {
    HostPhysical(u64),
    ExplicitCap { cap: u64, host: u64 },
}

/// Cumulative memory budget ledger bounding both transient peak and committed
/// persistent bytes against the host's physical memory (or a lower explicit cap).
#[derive(Debug)]
pub struct MemoryBudget {
    limit: u128,
    plan_committed: u128,
    cap_source: CapSource,
    state_capacity: Option<StateShare<Capacity>>,
}

/// Rollback guard for a multi-step operation sharing one [`MemoryBudget`].
/// Dropping the scope without calling [`BudgetScope::commit`] restores
/// `committed` to its entry baseline so failed operations never leak budget.
#[derive(Debug)]
pub struct BudgetScope<'a> {
    budget: &'a mut MemoryBudget,
    checkpoint: u128,
    committed: bool,
}

impl MemoryBudget {
    /// Default budget bounded by the host's physical memory (`host_memory()`).
    #[inline]
    pub fn host_default() -> Self {
        let host = host_memory();
        Self {
            limit: u128::from(host),
            plan_committed: 0,
            state_capacity: None,
            cap_source: CapSource::HostPhysical(host),
        }
    }

    /// Budget capped at `min(max_bytes, host_memory())`. Never permits raising
    /// the limit above the host's physical memory.
    #[inline]
    pub fn with_cap(max_bytes: Option<u64>) -> Self {
        let host = host_memory();
        match max_bytes {
            Some(cap) if cap < host => Self {
                limit: u128::from(cap),
                plan_committed: 0,
                state_capacity: None,
                cap_source: CapSource::ExplicitCap { cap, host },
            },
            _ => Self {
                limit: u128::from(host),
                plan_committed: 0,
                state_capacity: None,
                cap_source: CapSource::HostPhysical(host),
            },
        }
    }

    /// Effective byte ceiling (`min(cap, host_memory())`).
    #[inline]
    pub fn limit(&self) -> u128 {
        self.limit
    }

    /// Persistent bytes currently committed in this budget.
    #[inline]
    pub fn committed(&self) -> u128 {
        self.state_capacity.as_ref().map_or(self.plan_committed, |capacity| u128::from(capacity.get().used()))
    }

    pub(super) fn state_capacity(&mut self, role: &'static str) -> Result<StateShare<Capacity>> {
        if self.state_capacity.is_none() {
            self.state_capacity = Some(StateShare::try_new(
                Capacity::new(self.limit as u64, self.plan_committed as u64), None, role,
            )?);
        }
        Ok(self.state_capacity.as_ref().expect("initialized capacity").clone())
    }

    #[doc(hidden)]
    pub fn owns_state<T>(&self, share: &StateShare<T>) -> bool {
        self.state_capacity.as_ref().is_some_and(|capacity| share.is_charged_to(capacity))
    }

    /// Remaining bytes available before hitting [`Self::limit`].
    #[inline]
    pub fn remaining(&self) -> u128 {
        self.limit.saturating_sub(self.committed())
    }

    /// Begin a rollback-protected nested scope on this budget.
    #[inline]
    pub fn scope(&mut self) -> BudgetScope<'_> {
        let checkpoint = self.plan_committed;
        BudgetScope {
            budget: self,
            checkpoint,
            committed: false,
        }
    }

    /// Charge `bytes` of persistent storage immediately (for streaming /
    /// progressive paths). Leaves `committed` unchanged on error.
    #[inline]
    pub fn charge_persistent(&mut self, count: usize, bytes: u128, role: &'static str) -> Result<()> {
        self.admit_peak_and_commit(count, bytes, bytes, role)
    }

    /// Verify that `committed + bytes <= limit` without increasing `committed`.
    #[inline]
    pub fn check_transient(&self, count: usize, bytes: u128, role: &'static str) -> Result<()> {
        self.check_transient_str(count, bytes, role)
    }

    /// Internal dynamic-role variant used by legacy-signature single-shot checks.
    #[inline]
    pub(crate) fn check_transient_str(&self, count: usize, bytes: u128, role: &str) -> Result<()> {
        let total = self.committed().saturating_add(bytes);
        if total <= self.limit {
            Ok(())
        } else {
            Err(self.over_limit(count, role, total))
        }
    }

    /// Atomically check `committed + peak <= limit`, then commit `persistent`.
    #[inline]
    #[doc(hidden)]
    pub fn admit_peak_and_commit(
        &mut self,
        count: usize,
        peak: u128,
        persistent: u128,
        role: &'static str,
    ) -> Result<()> {
        let peak = peak.max(persistent);
        if peak > self.limit {
            return Err(self.over_limit(count, role, self.committed().saturating_add(peak)));
        }
        if let Some(capacity) = &self.state_capacity {
            capacity.get().reserve(peak as u64, persistent as u64)
                .map_err(|used| self.over_limit(count, role, u128::from(used) + peak))?;
        } else {
            self.check_transient(count, peak, role)?;
        }
        self.plan_committed = self.plan_committed.saturating_add(persistent);
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn over_limit(&self, count: usize, role: &str, bytes: u128) -> VolasError {
        match self.cap_source {
            CapSource::HostPhysical(host) => VolasError::Memory(format!(
                "cannot reserve {count} {role}: {bytes} bytes exceed the host's physical memory of {host} bytes"
            )),
            CapSource::ExplicitCap { cap: _, host } if bytes > u128::from(host) => {
                VolasError::Memory(format!(
                    "cannot reserve {count} {role}: {bytes} bytes exceed the host's physical memory of {host} bytes"
                ))
            }
            CapSource::ExplicitCap { cap, .. } => VolasError::Memory(format!(
                "cannot reserve {count} {role}: {bytes} bytes exceed the memory budget of {cap} bytes"
            )),
        }
    }
}

impl BudgetScope<'_> {
    /// Keep all persistent charges made within this scope.
    #[inline]
    pub fn commit(mut self) {
        self.committed = true;
    }
}

impl Deref for BudgetScope<'_> {
    type Target = MemoryBudget;
    #[inline]
    fn deref(&self) -> &MemoryBudget {
        self.budget
    }
}

impl DerefMut for BudgetScope<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut MemoryBudget {
        self.budget
    }
}

impl Drop for BudgetScope<'_> {
    #[inline]
    fn drop(&mut self) {
        if !self.committed {
            if let Some(capacity) = &self.budget.state_capacity {
                capacity.get().refund((self.budget.plan_committed - self.checkpoint) as u64);
            }
            self.budget.plan_committed = self.checkpoint;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admit_peak_and_commit_enforces_peak_at_least_persistent() {
        let mut budget = MemoryBudget::with_cap(Some(100));
        let err = budget
            .admit_peak_and_commit(1, 50, 200, "test")
            .unwrap_err();
        assert!(
            matches!(err, VolasError::Memory(_)),
            "unexpected error: {err:?}"
        );
        assert_eq!(budget.committed(), 0);
    }
}
