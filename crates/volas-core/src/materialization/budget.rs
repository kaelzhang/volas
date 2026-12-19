//! Shared byte accounting and rollback scopes.

use crate::{host_memory, Result, VolasError};

use super::alloc::AllocSink;
use super::ownership::{PendingAdmission, ServingLeases};
use super::state::{Capacity, StateShare};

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
    pub(super) fn workspace_exhausted(
        self,
        count: usize,
        role: &str,
        requested_bytes: u128,
    ) -> VolasError {
        match self {
            Self::HostPhysical(host) => {
                let message = if requested_bytes > 0 {
                    format!(
                        "cannot reserve {count} {role}: {requested_bytes} bytes exceed the operation's pre-reserved plan (internal accounting error)"
                    )
                } else {
                    format!(
                        "cannot reserve {count} {role}: exceeds the operation's pre-reserved plan (internal accounting error)"
                    )
                };
                VolasError::memory_failure(message, false, u128::from(host), requested_bytes)
            }
            Self::ExplicitCap { cap, .. } => {
                let message = if requested_bytes > 0 {
                    format!(
                        "cannot reserve {count} {role}: {requested_bytes} bytes exceed the memory budget of {cap} bytes"
                    )
                } else {
                    format!("cannot reserve {count} {role}: exceeds the memory budget of {cap} bytes")
                };
                VolasError::memory_failure(message, true, u128::from(cap), requested_bytes)
            }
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
    Unbounded { limit: u128 },
    Shared(StateShare<Capacity>),
}

impl Clone for BudgetLedger {
    #[inline]
    fn clone(&self) -> Self {
        match self {
            Self::Unbounded { limit } => Self::Unbounded { limit: *limit },
            Self::Shared(capacity) => Self::Shared(StateShare::clone(capacity)),
        }
    }
}

/// Thread-safe shared capacity ledger (no rollback journal).
///
/// Accounting inspection (`limit`, `committed`, `report`, `reset_peak`) exists
/// exclusively on this handle. Share across threads or concurrent transactions
/// by cloning this handle and calling [`Self::open_budget`] to create a
/// per-transaction [`MemoryBudget`] with its own rollback journal.
#[derive(Clone, Debug)]
pub struct BudgetLedgerHandle {
    ledger: StateShare<Capacity>,
    cap_source: CapSource,
    limit: u128,
}

impl BudgetLedgerHandle {
    /// Create a shared ledger capped at `min(max_bytes, host_memory())`.
    #[inline]
    pub fn with_cap(max_bytes: u64) -> Self {
        let host = host_memory();
        let (limit_u64, cap_source) = if max_bytes < host {
            (max_bytes, CapSource::ExplicitCap { cap: max_bytes, host })
        } else {
            (host, CapSource::HostPhysical(host))
        };
        let ledger = StateShare::new_infallible(Capacity::new(limit_u64, cap_source, true));
        Self {
            ledger,
            cap_source,
            limit: u128::from(limit_u64),
        }
    }

    /// Create a host-bounded shared ledger with live accounting and [`Self::report`].
    #[inline]
    pub fn tracked() -> Self {
        let host = host_memory();
        let cap_source = CapSource::HostPhysical(host);
        let ledger = StateShare::new_infallible(Capacity::new(host, cap_source, true));
        Self {
            ledger,
            cap_source,
            limit: u128::from(host),
        }
    }

    /// Open a fresh per-thread / per-transaction [`MemoryBudget`] sharing this
    /// ledger's [`Capacity`] with an independent rollback journal.
    #[inline]
    pub fn open_budget(&self) -> MemoryBudget {
        MemoryBudget {
            ledger: BudgetLedger::Shared(StateShare::clone(&self.ledger)),
            cap_source: self.cap_source,
            limit: self.limit,
            admissions: Vec::new(),
            scope_depth: 0,
        }
    }

    /// Effective cap (`min(cap, host_memory())`).
    #[inline]
    pub fn limit(&self) -> u128 {
        self.limit
    }

    /// Bytes currently charged on this ledger.
    #[inline]
    pub fn committed(&self) -> u128 {
        u128::from(self.ledger.get().used())
    }

    /// Snapshot of this ledger's limit, live committed bytes, peak committed bytes, and refusals.
    #[inline]
    pub fn report(&self) -> MemoryReport {
        let (used, peak, refusal_count) = self.ledger.get().snapshot();
        MemoryReport {
            limit_bytes: self.limit,
            committed_bytes: u128::from(used),
            peak_committed_bytes: u128::from(peak),
            explicit_cap: matches!(self.cap_source, CapSource::ExplicitCap { .. }),
            refusal_count,
        }
    }

    /// Reset the recorded peak committed bytes to the current live committed bytes.
    #[inline]
    pub fn reset_peak(&self) {
        self.ledger.get().reset_peak();
    }

    /// Returns `true` iff `error` was produced by an explicit cap refusal on this ledger.
    #[inline]
    pub fn is_explicit_cap_refusal(&self, error: &VolasError) -> bool {
        self.cap_source.is_explicit_cap_refusal(error)
    }
}

/// Per-transaction budget & rollback journal (`!Clone` — share via [`BudgetLedgerHandle`]).
#[derive(Debug)]
pub struct MemoryBudget {
    ledger: BudgetLedger,
    cap_source: CapSource,
    limit: u128,
    admissions: Vec<PendingAdmission>,
    scope_depth: usize,
}

/// Rolls back newly attached cross-ledger charges if staging is abandoned.
/// A nested commit leaves its admissions subject to the enclosing scope;
/// only the outermost commit (`scope_depth == 1`) marks them permanently committed.
/// Use [`Self::commit_leased`] to tie committed foreign ledger entries to a
/// derived view's lifetime via [`ServingLeases`].
#[must_use = "commit or commit_leased a BudgetScope to retain staged admissions"]
#[derive(Debug)]
pub struct BudgetScope<'b> {
    budget: &'b mut MemoryBudget,
    entry_admissions: usize,
    committed: bool,
}

impl MemoryBudget {
    /// Zero-allocation host-bounded budget for unbudgeted operations.
    /// Enforces per-request `<= host_memory()` only, with no ledger state.
    #[inline]
    pub fn unbounded() -> Self {
        let host = host_memory();
        let limit = u128::from(host);
        Self {
            ledger: BudgetLedger::Unbounded { limit },
            cap_source: CapSource::HostPhysical(host),
            limit,
            admissions: Vec::new(),
            scope_depth: 0,
        }
    }

    /// Budget capped at `min(max_bytes, host_memory())`. Never permits raising
    /// the limit above the host's physical memory, and never silently degrades
    /// to an untracked ledger.
    #[inline]
    pub fn with_cap(max_bytes: u64) -> Self {
        BudgetLedgerHandle::with_cap(max_bytes).open_budget()
    }

    /// Host-bounded budget with shared live accounting for [`BudgetLedgerHandle::report`].
    #[inline]
    pub fn tracked() -> Self {
        BudgetLedgerHandle::tracked().open_budget()
    }

    /// Return a shareable [`BudgetLedgerHandle`] for `Shared` budgets, or `None`
    /// for zero-allocation [`Self::unbounded`] budgets.
    #[inline]
    pub fn shared_handle(&self) -> Option<BudgetLedgerHandle> {
        match &self.ledger {
            BudgetLedger::Shared(ledger) => Some(BudgetLedgerHandle {
                ledger: StateShare::clone(ledger),
                cap_source: self.cap_source,
                limit: self.limit,
            }),
            BudgetLedger::Unbounded { .. } => None,
        }
    }

    /// Returns `true` iff `error` was produced by an explicit cap refusal on
    /// this [`MemoryBudget::with_cap`] rather than host physical memory or
    /// allocator OOM.
    #[inline]
    pub fn is_explicit_cap_refusal(&self, error: &VolasError) -> bool {
        self.cap_source.is_explicit_cap_refusal(error)
    }

    /// Begin a rollback-protected scope on this budget.
    #[inline]
    pub fn scope(&mut self) -> BudgetScope<'_> {
        let entry_admissions = self.admissions.len();
        self.scope_depth += 1;
        BudgetScope {
            budget: self,
            entry_admissions,
            committed: false,
        }
    }

    #[inline]
    pub(crate) fn is_unbounded(&self) -> bool {
        matches!(self.ledger, BudgetLedger::Unbounded { .. })
    }

    #[inline]
    pub(super) fn ledger(&self) -> &BudgetLedger {
        &self.ledger
    }

    #[inline]
    pub(super) fn cap_source(&self) -> CapSource {
        self.cap_source
    }

    #[inline]
    pub(super) fn limit_internal(&self) -> u128 {
        self.limit
    }

    pub(super) fn state_capacity(&self, role: &'static str) -> Result<StateShare<Capacity>> {
        match &self.ledger {
            BudgetLedger::Shared(capacity) => Ok(capacity.clone()),
            BudgetLedger::Unbounded { .. } => Err(super::reservation_error(1, role)),
        }
    }
}

impl<'b> BudgetScope<'b> {
    /// Open a direct allocation sink funded against this scope's budget.
    #[inline]
    pub fn sink<'s>(&'s mut self, role: &'static str) -> AllocSink<'s, 'b> {
        AllocSink::direct(self, role)
    }

    /// Atomically pre-reserve `bytes` on this scope's budget and return a
    /// pre-funded [`AllocSink`] that carves allocations fail-closed from that
    /// credit.
    #[inline]
    pub fn pre_reserve<'s>(
        &'s mut self,
        role: &'static str,
        count: usize,
        bytes: u128,
    ) -> Result<AllocSink<'s, 'b>> {
        AllocSink::pre_reserved(self, role, count, bytes)
    }

    /// Open a rollback-protected nested scope sharing this scope's budget.
    #[inline]
    pub fn nested_scope(&mut self) -> BudgetScope<'_> {
        let entry_admissions = self.budget.admissions.len();
        self.budget.scope_depth += 1;
        BudgetScope {
            budget: self.budget,
            entry_admissions,
            committed: false,
        }
    }

    /// Commit staged admissions in this scope. Nested commits leave admissions
    /// provisional until the outermost scope (`scope_depth == 1`) commits.
    #[inline]
    pub fn commit(mut self) {
        self.committed = true;
        if self.budget.scope_depth == 1 {
            for admission in self.budget.admissions.drain(..) {
                admission.commit();
            }
        }
    }

    /// Commit staged foreign-ledger admissions in this scope and bind their
    /// lifetime to the returned [`ServingLeases`]. Dropping the last clone of
    /// the returned leases refunds those foreign entries immediately even while
    /// the source storage remains alive.
    #[inline]
    pub fn commit_leased(mut self) -> ServingLeases {
        self.committed = true;
        if self.entry_admissions == self.budget.admissions.len() {
            return ServingLeases::default();
        }
        let handles = self
            .budget
            .admissions
            .drain(self.entry_admissions..)
            .map(PendingAdmission::commit_leased)
            .collect();
        ServingLeases::from_handles(handles)
    }

    #[inline]
    pub(crate) fn budget_mut(&mut self) -> &mut MemoryBudget {
        self.budget
    }

    #[inline]
    pub(crate) fn is_unbounded(&self) -> bool {
        self.budget.is_unbounded()
    }

    #[inline]
    pub(super) fn ledger(&self) -> &BudgetLedger {
        self.budget.ledger()
    }

    #[inline]
    pub(super) fn cap_source(&self) -> CapSource {
        self.budget.cap_source()
    }

    #[inline]
    pub(super) fn limit_internal(&self) -> u128 {
        self.budget.limit_internal()
    }

    #[inline]
    pub(super) fn state_capacity(&self, role: &'static str) -> Result<StateShare<Capacity>> {
        self.budget.state_capacity(role)
    }

    #[inline]
    pub(super) fn check_unbounded_request(
        &self,
        count: usize,
        bytes: u128,
        role: &'static str,
    ) -> Result<()> {
        if bytes > self.budget.limit {
            return Err(self.budget.cap_source.over_limit(count, role, bytes));
        }
        Ok(())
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
}

impl Drop for BudgetScope<'_> {
    #[inline]
    fn drop(&mut self) {
        if !self.committed {
            for admission in self.budget.admissions.drain(self.entry_admissions..).rev() {
                admission.cancel();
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

    #[test]
    fn budget_ledger_handle_shares_capacity_across_independent_budgets() {
        let handle = BudgetLedgerHandle::with_cap(1024);
        let mut a = handle.open_budget();
        let b = handle.open_budget();
        let b_handle = b.shared_handle().unwrap();

        let held = {
            let mut scope = a.scope();
            let mut sink = scope.sink("vec a");
            let v = sink.vec::<u64>(16).unwrap();
            drop(sink);
            scope.commit();
            v
        };
        assert_eq!(handle.committed(), 128);
        assert_eq!(b_handle.committed(), 128);
        assert_eq!(handle.limit() - handle.committed(), 1024 - 128);

        drop(held);
        assert_eq!(handle.committed(), 0);
        assert_eq!(b_handle.committed(), 0);
    }

    #[test]
    fn shared_handle_is_some_for_tracked_and_capped_and_none_for_unbounded() {
        assert!(MemoryBudget::unbounded().shared_handle().is_none());
        assert!(MemoryBudget::tracked().shared_handle().is_some());
        assert!(MemoryBudget::with_cap(512).shared_handle().is_some());
    }

    #[test]
    fn dropped_scope_refunds_uncommitted_charges() {
        let mut source = MemoryBudget::unbounded();
        let make_owner = |source: &mut MemoryBudget, bytes: usize| {
            let mut scope = source.scope();
            let mut sink = scope.sink("source owner");
            let v = sink.vec::<u8>(bytes).unwrap();
            drop(sink);
            scope.commit();
            v.into_parts().1
        };

        let handle = BudgetLedgerHandle::with_cap(1024);
        let mut budget = handle.open_budget();
        let owner128 = make_owner(&mut source, 128);
        {
            let mut scope = budget.scope();
            owner128.admit_in(&mut scope).unwrap();
            assert_eq!(handle.committed(), 128);
        }
        assert_eq!(
            handle.committed(),
            0,
            "dropping an uncommitted BudgetScope must refund its staged admission"
        );

        let base = {
            let mut scope = budget.scope();
            let mut sink = scope.sink("baseline");
            let v = sink.vec::<u8>(32).unwrap();
            drop(sink);
            scope.commit();
            v
        };
        assert_eq!(handle.committed(), 32);

        let owner64 = make_owner(&mut source, 64);
        {
            let mut scope = budget.scope();
            owner64.admit_in(&mut scope).unwrap();
            assert_eq!(handle.committed(), 32 + 64);
        }
        assert_eq!(handle.committed(), 32);
        drop((base, owner128, owner64));
        assert_eq!(handle.committed(), 0);
    }

    #[test]
    fn scratch_and_persistent_output_coexist_under_cap() {
        let handle = BudgetLedgerHandle::with_cap(200);
        let mut budget = handle.open_budget();
        let base = {
            let mut scope = budget.scope();
            let mut sink = scope.sink("base");
            let v = sink.vec::<u8>(20).unwrap();
            drop(sink);
            scope.commit();
            v
        };
        assert_eq!(handle.committed(), 20);

        // Scratch (100) + persistent (90) = 190 > remaining (180) must fail and roll back.
        let fail: Result<()> = (|| {
            let mut scope = budget.scope();
            let mut sink = scope.sink("prep");
            let _scratch = sink.vec::<u8>(100)?;
            let _out = sink.with_role("out").vec::<u8>(90)?;
            drop(sink);
            scope.commit();
            Ok(())
        })();
        assert!(matches!(fail, Err(VolasError::Memory(_))));
        assert_eq!(handle.committed(), 20);

        // Scratch (100) + persistent (80) = 180 == remaining (180) succeeds and keeps only 80.
        let out = {
            let mut scope = budget.scope();
            let mut sink = scope.sink("prep");
            let scratch = sink.vec::<u8>(100).unwrap();
            let out = sink.with_role("out").vec::<u8>(80).unwrap();
            assert_eq!(handle.committed(), 200);
            drop(scratch);
            drop(sink);
            scope.commit();
            out
        };
        assert_eq!(handle.committed(), 20 + 80);
        drop(out);
        assert_eq!(handle.committed(), 20);
        drop(base);
        assert_eq!(handle.committed(), 0);
    }

    #[test]
    fn admitted_arc_inside_scope_is_counted_once_beside_scratch_and_retained_debit() {
        let arc_cost = super::super::AdmittedArc::<u64>::allocation_bytes();
        let scratch_bytes = 100u128;
        let persistent_plan = 64u128;
        let cap = (scratch_bytes + arc_cost + persistent_plan) as u64;
        let handle = BudgetLedgerHandle::with_cap(cap);
        let mut budget = handle.open_budget();
        let (held, retained) = {
            let mut scope = budget.scope();
            let mut sink = scope.sink("transient prep");
            let scratch = sink.vec::<u8>(scratch_bytes as usize).unwrap();
            let held = sink.with_role("arc").arc(42u64).unwrap();
            let retained = sink
                .with_role("persistent output")
                .vec::<u8>(persistent_plan as usize)
                .unwrap();
            assert_eq!(handle.committed(), u128::from(cap));
            drop(scratch);
            drop(sink);
            scope.commit();
            (held, retained)
        };
        assert_eq!(
            handle.committed(),
            persistent_plan + arc_cost,
            "AdmittedArc must be accounted once, never double-charged",
        );
        drop(held);
        assert_eq!(handle.committed(), persistent_plan);
        drop(retained);
        assert_eq!(handle.committed(), 0);
    }

    #[test]
    fn pre_reserved_sink_settles_to_net_persistent_debit_on_drop() {
        let handle = BudgetLedgerHandle::with_cap(256);
        let mut budget = handle.open_budget();
        let kept = {
            let mut scope = budget.scope();
            let kept = {
                let mut sink = scope.pre_reserve("peak", 1, 128).unwrap();
                assert_eq!(handle.committed(), 128);
                let kept = sink.with_role("net").vec::<u8>(48).unwrap();
                assert_eq!(sink.remaining_credit(), Some(80));
                kept
            };
            // Dropping `sink` refunds unused pre-reserved credit automatically.
            assert_eq!(handle.committed(), 48);
            scope.commit();
            kept
        };
        assert_eq!(handle.committed(), 48);
        drop(kept);
        assert_eq!(handle.committed(), 0);
    }

    #[test]
    fn unbounded_repeated_scratch_allocations_do_not_leak_monotonically() {
        // V-06 regression: unbounded() enforces per-request <= host_memory() only.
        let mut budget = MemoryBudget::unbounded();
        let mut scope = budget.scope();
        for _ in 0..32 {
            let mut sink = scope.sink("scratch");
            let v = sink.vec::<u8>(4096).unwrap();
            drop(v);
        }
        scope.commit();
    }

    #[test]
    fn commit_leased_refunds_foreign_entry_when_lease_drops_while_source_lives() {
        let mut source = MemoryBudget::unbounded();
        let owner = {
            let mut scope = source.scope();
            let mut sink = scope.sink("source owner");
            let v = sink.vec::<u8>(256).unwrap();
            drop(sink);
            scope.commit();
            v.into_parts().1
        };

        let handle = BudgetLedgerHandle::tracked();
        let mut view_budget = handle.open_budget();
        let lease = {
            let mut scope = view_budget.scope();
            owner.admit_in(&mut scope).unwrap();
            scope.commit_leased()
        };
        assert_eq!(handle.committed(), 256);

        let lease_clone = lease.clone();
        drop(lease);
        assert_eq!(handle.committed(), 256, "cloned lease must keep debit alive");

        drop(lease_clone);
        assert_eq!(
            handle.committed(),
            0,
            "dropping last ServingLeases must refund foreign entry even while source owner lives"
        );
        drop(owner);
    }
}
