//! Shared byte accounting and rollback scopes.

use std::ops::{Deref, DerefMut};

use crate::{host_memory, Result, VolasError};

use super::ownership::PendingAdmission;
use super::state::{Capacity, StateShare};
use super::AdmittedWorkspace;

/// Public memory admission and peak report for observation and boundary contract assertions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryReport {
    pub limit_bytes: u128,
    pub committed_bytes: u128,
    pub peak_committed_bytes: u128,
    pub explicit_cap: bool,
    pub refusal_count: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CapSource {
    HostPhysical(u64),
    ExplicitCap { cap: u64, host: u64 },
}

impl CapSource {
    #[cold]
    #[inline(never)]
    pub(super) fn workspace_exhausted(self, count: usize, role: &str) -> VolasError {
        match self {
            Self::HostPhysical(host) => VolasError::memory_failure(
                format!(
                    "cannot reserve {count} {role}: exceeds the host's physical memory of {host} bytes"
                ),
                false,
                u128::from(host),
                0,
            ),
            Self::ExplicitCap { cap, .. } => VolasError::memory_failure(
                format!("cannot reserve {count} {role}: exceeds the memory budget of {cap} bytes"),
                true,
                u128::from(cap),
                0,
            ),
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn over_limit(&self, count: usize, role: &str, bytes: u128) -> VolasError {
        match self {
            CapSource::HostPhysical(host) => VolasError::memory_failure(
                format!(
                    "cannot reserve {count} {role}: {bytes} bytes exceed the host's physical memory of {host} bytes"
                ),
                false,
                u128::from(*host),
                bytes,
            ),
            CapSource::ExplicitCap { cap: _, host } if bytes > u128::from(*host) => {
                VolasError::memory_failure(
                    format!(
                        "cannot reserve {count} {role}: {bytes} bytes exceed the host's physical memory of {host} bytes"
                    ),
                    false,
                    u128::from(*host),
                    bytes,
                )
            }
            CapSource::ExplicitCap { cap, .. } => VolasError::memory_failure(
                format!(
                    "cannot reserve {count} {role}: {bytes} bytes exceed the memory budget of {cap} bytes"
                ),
                true,
                u128::from(*cap),
                bytes,
            ),
        }
    }

    pub(super) fn is_explicit_cap_refusal(self, error: &VolasError) -> bool {
        let (Self::ExplicitCap { cap, .. }, VolasError::Memory(failure)) = (self, error) else {
            return false;
        };
        failure.explicit_cap && failure.limit_bytes == u128::from(cap)
    }
}

#[derive(Debug)]
pub(super) enum BudgetLedger {
    Shared(StateShare<Capacity>),
    Ephemeral { limit: u128 },
}

impl Clone for BudgetLedger {
    #[inline]
    fn clone(&self) -> Self {
        match self {
            Self::Shared(capacity) => Self::Shared(StateShare::clone(capacity)),
            Self::Ephemeral { limit } => Self::Ephemeral { limit: *limit },
        }
    }
}

/// Shared limit for live allocations and scoped peak charges.
#[derive(Debug)]
pub struct MemoryBudget {
    limit: u128,
    cap_source: CapSource,
    ledger: BudgetLedger,
    admissions: Vec<PendingAdmission>,
    scope_depth: usize,
}

impl Clone for MemoryBudget {
    #[inline]
    fn clone(&self) -> Self {
        debug_assert_eq!(self.scope_depth, 0);
        Self {
            limit: self.limit,
            cap_source: self.cap_source,
            ledger: self.ledger.clone(),
            admissions: Vec::new(),
            scope_depth: 0,
        }
    }
}

/// Rolls back newly attached cross-ledger charges if staging is abandoned.
/// A nested commit leaves its admissions subject to the enclosing scope.
#[must_use = "commit a BudgetScope to retain staged admissions"]
#[derive(Debug)]
pub struct BudgetScope<'a> {
    budget: &'a mut MemoryBudget,
    entry_committed: u128,
    entry_admissions: usize,
    scope_debits: u64,
    transient_debits: u64,
    committed: bool,
}

impl MemoryBudget {
    /// Default budget bounded by the host's physical memory (`host_memory()`).
    #[inline]
    pub fn host_default() -> Self {
        let host = host_memory();
        let cap_source = CapSource::HostPhysical(host);
        let capacity = StateShare::new_infallible(Capacity::new(host, cap_source, true));
        Self {
            limit: u128::from(host),
            cap_source,
            ledger: BudgetLedger::Shared(capacity),
            admissions: Vec::new(),
            scope_depth: 0,
        }
    }

    /// Ephemeral host-bounded budget for unbudgeted convenience methods whose
    /// budget is dropped immediately on return.
    #[doc(hidden)]
    #[inline]
    pub fn ephemeral_host() -> Self {
        let host = host_memory();
        Self {
            limit: u128::from(host),
            cap_source: CapSource::HostPhysical(host),
            ledger: BudgetLedger::Ephemeral {
                limit: u128::from(host),
            },
            admissions: Vec::new(),
            scope_depth: 0,
        }
    }

    #[inline]
    pub(crate) fn is_ephemeral(&self) -> bool {
        matches!(self.ledger, BudgetLedger::Ephemeral { .. })
    }

    /// Budget capped at `min(max_bytes, host_memory())`. Never permits raising
    /// the limit above the host's physical memory, and never silently degrades
    /// to an untracked ledger.
    #[inline]
    pub fn with_cap(max_bytes: Option<u64>) -> Self {
        let host = host_memory();
        let (limit_u64, cap_source) = match max_bytes {
            Some(cap) if cap < host => (cap, CapSource::ExplicitCap { cap, host }),
            _ => (host, CapSource::HostPhysical(host)),
        };
        let capacity = StateShare::new_infallible(Capacity::new(limit_u64, cap_source, true));
        Self {
            limit: u128::from(limit_u64),
            cap_source,
            ledger: BudgetLedger::Shared(capacity),
            admissions: Vec::new(),
            scope_depth: 0,
        }
    }

    #[inline]
    pub(super) fn ledger(&self) -> &BudgetLedger {
        &self.ledger
    }

    /// Effective caller cap (`min(cap, host_memory())`).
    #[inline]
    pub fn limit(&self) -> u128 {
        self.limit
    }

    /// Snapshot of this budget's limit, live committed bytes, peak committed bytes, and refusals.
    #[inline]
    pub fn report(&self) -> MemoryReport {
        let (committed_bytes, peak_committed_bytes, refusal_count) = match &self.ledger {
            BudgetLedger::Shared(capacity) => {
                let (used, peak, refusals) = capacity.get().snapshot();
                (u128::from(used), u128::from(peak), refusals)
            }
            BudgetLedger::Ephemeral { .. } => (0, 0, 0),
        };
        MemoryReport {
            limit_bytes: self.limit,
            committed_bytes,
            peak_committed_bytes,
            explicit_cap: matches!(self.cap_source, CapSource::ExplicitCap { .. }),
            refusal_count,
        }
    }

    /// Reset the recorded peak committed bytes to the current live committed bytes.
    #[inline]
    pub fn reset_peak(&self) {
        if let BudgetLedger::Shared(capacity) = &self.ledger {
            capacity.get().reset_peak();
        }
    }

    /// Returns `true` iff `error` was produced by an explicit cap refusal on
    /// this `MemoryBudget::with_cap(Some(_))` rather than host physical memory
    /// or allocator OOM.
    #[inline]
    pub fn is_explicit_cap_refusal(&self, error: &VolasError) -> bool {
        self.cap_source.is_explicit_cap_refusal(error)
    }

    /// Share allocation access to this budget's ledger.
    #[inline]
    pub fn workspace(&self, role: &'static str) -> AdmittedWorkspace {
        AdmittedWorkspace::from_budget(role, self)
    }

    #[inline]
    pub(super) fn cap_source(&self) -> CapSource {
        self.cap_source
    }

    /// Bytes currently charged on this ledger.
    #[inline]
    pub fn committed(&self) -> u128 {
        match &self.ledger {
            BudgetLedger::Shared(capacity) => u128::from(capacity.get().used()),
            BudgetLedger::Ephemeral { .. } => 0,
        }
    }

    pub(super) fn state_capacity(&self, role: &'static str) -> Result<StateShare<Capacity>> {
        match &self.ledger {
            BudgetLedger::Shared(capacity) => Ok(capacity.clone()),
            BudgetLedger::Ephemeral { .. } => Err(super::reservation_error(1, role)),
        }
    }

    /// Remaining bytes available before hitting [`Self::limit`].
    #[inline]
    pub fn remaining(&self) -> u128 {
        self.limit.saturating_sub(self.committed())
    }

    /// Begin a rollback-protected nested scope on this budget.
    #[inline]
    pub fn scope(&mut self) -> BudgetScope<'_> {
        let entry_committed = self.committed();
        let entry_admissions = self.admissions.len();
        self.scope_depth += 1;
        BudgetScope {
            budget: self,
            entry_committed,
            entry_admissions,
            scope_debits: 0,
            transient_debits: 0,
            committed: false,
        }
    }

    /// Format an over-budget refusal message for a plan requiring `peak` additional
    /// bytes when `committed + peak > limit`. Returns `None` if `peak` fits within
    /// the budget.
    #[doc(hidden)]
    pub fn over_budget_message(
        &self,
        peak: u128,
        action: &str,
        cap_label: &str,
    ) -> Option<String> {
        let bytes = self.committed().saturating_add(peak);
        if bytes <= self.limit {
            return None;
        }
        let over = match self.cap_source {
            CapSource::ExplicitCap { cap, .. } => format!("{cap_label}={cap}"),
            CapSource::HostPhysical(host) => {
                format!("the host's physical memory of {host} bytes")
            }
        };
        Some(format!("{action} would materialize {bytes} bytes, over {over}"))
    }

    /// Build a [`VolasError::Memory`] reporting this budget's real cap when a
    /// spill allocation cannot fit without fabricating a synthetic byte count.
    #[cold]
    #[inline(never)]
    pub(crate) fn spill_over_budget(&self, count: usize, role: &'static str) -> VolasError {
        self.cap_source.workspace_exhausted(count, role)
    }
}

impl BudgetScope<'_> {
    /// Share the ledger for the full lifetime of the workspace's allocations.
    pub fn workspace(&self, role: &'static str) -> AdmittedWorkspace {
        AdmittedWorkspace::from_budget(role, self.budget)
    }

    pub(super) fn matches_ledger(&self, capacity: &StateShare<Capacity>) -> bool {
        matches!(
            &self.budget.ledger,
            BudgetLedger::Shared(ledger) if ledger.identity() == capacity.identity()
        )
    }

    pub(super) fn reserve_admission(&mut self, role: &'static str) -> Result<()> {
        self.budget
            .admissions
            .try_reserve(1)
            .map_err(|_| super::reservation_error(1, role))
    }

    pub(super) fn record_admission(&mut self, admission: PendingAdmission) {
        self.budget.admissions.push(admission);
    }

    /// Charge `bytes` of persistent storage directly on `Capacity`.
    /// Rolled back automatically if the scope is dropped uncommitted;
    /// leaves `committed` unchanged on error.
    #[inline]
    pub fn charge_persistent(&mut self, count: usize, bytes: u128, role: &'static str) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        match &self.budget.ledger {
            BudgetLedger::Shared(capacity) => {
                let ledger = capacity.get();
                let Ok(bytes_u64) = u64::try_from(bytes) else {
                    ledger.record_refusal();
                    return Err(ledger.over_budget_error(count, role, ledger.used(), bytes));
                };
                ledger
                    .reserve(bytes_u64, bytes_u64)
                    .map_err(|used| ledger.over_budget_error(count, role, used, bytes))?;
                self.scope_debits = self.scope_debits.saturating_add(bytes_u64);
                Ok(())
            }
            BudgetLedger::Ephemeral { limit } => {
                if bytes > *limit {
                    return Err(self.budget.cap_source.over_limit(count, role, bytes));
                }
                Ok(())
            }
        }
    }

    /// Net additional bytes held since this scope began, including live shared state.
    #[doc(hidden)]
    pub fn added_bytes(&self) -> u128 {
        self.budget.committed().saturating_sub(self.entry_committed)
    }

    /// Mark all debits charged via [`Self::charge_persistent`] in this scope as
    /// transient preparation. They stay charged while subsequent allocations
    /// execute, and [`Self::commit`] infallibly refunds them.
    #[inline]
    pub fn mark_transient(&mut self) {
        self.transient_debits = self.scope_debits;
    }

    /// Commit persistent charges made within this scope, refunding any
    /// transient debits marked via [`Self::mark_transient`].
    #[inline]
    pub fn commit(mut self) {
        if self.transient_debits > 0 {
            if let BudgetLedger::Shared(capacity) = &self.budget.ledger {
                capacity.get().refund(self.transient_debits);
            }
        }
        self.committed = true;
    }

    /// Commit the measured `persistent` byte size of the retained object(s)
    /// produced by this scope, refunding excess debits or charging the delta.
    #[inline]
    pub fn commit_net(
        mut self,
        count: usize,
        persistent: u128,
        role: &'static str,
    ) -> Result<()> {
        let scope_charged = u128::from(self.scope_debits);
        if persistent <= scope_charged {
            let refund = (scope_charged - persistent) as u64;
            if let BudgetLedger::Shared(capacity) = &self.budget.ledger {
                capacity.get().refund(refund);
            }
            self.scope_debits -= refund;
        } else {
            let extra = persistent - scope_charged;
            self.charge_persistent(count, extra, role)?;
        }
        self.committed = true;
        Ok(())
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
            for admission in self.budget.admissions.drain(self.entry_admissions..).rev() {
                admission.cancel();
            }
            if self.scope_debits > 0 {
                if let BudgetLedger::Shared(capacity) = &self.budget.ledger {
                    capacity.get().refund(self.scope_debits);
                }
            }
        }
        self.budget.scope_depth -= 1;
        if self.budget.scope_depth == 0 {
            self.budget.admissions = Vec::new();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::materialization::AdmittedArc;

    fn charge_base(budget: &mut MemoryBudget, bytes: u128, role: &'static str) {
        let mut scope = budget.scope();
        scope.charge_persistent(1, bytes, role).unwrap();
        scope.commit();
    }

    #[test]
    fn dropped_scope_refunds_uncommitted_charges() {
        let mut budget = MemoryBudget::with_cap(Some(1024));
        {
            let mut scope = budget.scope();
            scope.charge_persistent(16, 128, "abandoned charge").unwrap();
            assert_eq!(scope.committed(), 128);
        }
        assert_eq!(
            budget.committed(),
            0,
            "dropping an uncommitted BudgetScope must refund its persistent charge"
        );

        charge_base(&mut budget, 32, "baseline");
        {
            let mut scope = budget.scope();
            scope
                .charge_persistent(8, 64, "abandoned scoped charge")
                .unwrap();
            assert_eq!(scope.committed(), 32 + 64);
        }
        assert_eq!(budget.committed(), 32);
    }

    #[test]
    fn mark_transient_commits_only_net_persistent_and_checks_coexisting_peak() {
        let mut budget = MemoryBudget::with_cap(Some(200));
        charge_base(&mut budget, 20, "base");

        // Transient (100) + persistent (90) = 190 > remaining (180) must fail and roll back.
        let fail: Result<()> = (|| {
            let mut scope = budget.scope();
            scope.charge_persistent(1, 100, "prep")?;
            scope.mark_transient();
            scope.charge_persistent(1, 90, "out")?;
            scope.commit();
            Ok(())
        })();
        assert!(matches!(fail, Err(VolasError::Memory(_))));
        assert_eq!(budget.committed(), 20);

        // Transient (100) + persistent (80) = 180 == remaining (180) succeeds and keeps only 80.
        {
            let mut scope = budget.scope();
            scope.charge_persistent(1, 100, "prep").unwrap();
            scope.mark_transient();
            scope.charge_persistent(1, 80, "out").unwrap();
            assert_eq!(scope.committed(), 200);
            scope.commit();
        }
        assert_eq!(budget.committed(), 20 + 80);
    }

    #[test]
    fn admitted_arc_inside_scope_is_not_double_charged_with_mark_transient() {
        let arc_cost = AdmittedArc::<u64>::allocation_bytes();
        let transient = 100u128;
        let persistent_plan = 64u128;
        let cap = (transient + arc_cost + persistent_plan) as u64;
        let mut budget = MemoryBudget::with_cap(Some(cap));
        let held = {
            let mut scope = budget.scope();
            scope
                .charge_persistent(1, transient, "transient prep")
                .unwrap();
            scope.mark_transient();
            let ws = scope.workspace("arc");
            let held = ws.arc(42u64).unwrap();
            scope
                .charge_persistent(1, persistent_plan, "persistent output")
                .unwrap();
            scope.commit();
            held
        };
        assert_eq!(
            budget.committed(),
            persistent_plan + arc_cost,
            "AdmittedArc must be accounted once, never double-charged",
        );
        drop(held);
        assert_eq!(budget.committed(), persistent_plan);
    }

    #[test]
    fn commit_net_preserves_exact_net_growth() {
        let mut budget = MemoryBudget::with_cap(Some(256));
        {
            let mut scope = budget.scope();
            scope.charge_persistent(1, 128, "peak").unwrap();
            scope.commit_net(1, 48, "net").unwrap();
        }
        assert_eq!(budget.committed(), 48);
    }

    #[test]
    fn spill_over_budget_reports_real_cap_without_fabricating_bytes() {
        let budget = MemoryBudget::with_cap(Some(512));
        let msg = budget
            .spill_over_budget(4, "reduction moment spill")
            .to_string();
        assert!(msg.contains("memory budget of 512 bytes"), "unexpected {msg:?}");
        assert!(
            !msg.contains("513 bytes"),
            "must not fabricate cap+1 in {msg:?}"
        );

        let ws = budget.workspace("spill ws");
        let ws_msg = ws.over_budget_for_spill("spill").to_string();
        assert!(
            ws_msg.contains("memory budget of 512 bytes"),
            "unexpected {ws_msg:?}"
        );
        assert!(
            !ws_msg.contains("513 bytes"),
            "must not fabricate cap+1 in {ws_msg:?}"
        );
    }
}
