//! Shared byte accounting and rollback scopes.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::{host_memory, Result, VolasError};

/// Maximum 48-bit scope identifier stored inline in `LedgerEntry`'s padding.
pub(super) const MAX_SCOPE_ID: u64 = (1u64 << 48) - 1;

static NEXT_SCOPE_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_scope_id() -> u64 {
    // Saturate below `MAX_SCOPE_ID` so `max_scope` (capped at `MAX_SCOPE_ID`)
    // would always fall back to `has_pending` if 2^48 scopes were ever reached.
    let id = NEXT_SCOPE_ID.fetch_add(1, Ordering::Relaxed);
    id.min(MAX_SCOPE_ID - 1)
}

#[cfg(test)]
std::thread_local! {
    static HAS_PENDING_SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn reset_has_pending_scans() {
    HAS_PENDING_SCANS.with(|cell| cell.set(0));
}

#[cfg(test)]
pub(super) fn has_pending_scans() -> usize {
    HAS_PENDING_SCANS.with(|cell| cell.get())
}

use super::alloc::AllocSink;
use super::bookkeeping_layout::{PendingAdmissionLayout, ServingLeasesLayout};
use super::layout::AllocLayout as _;
use super::ownership::{PendingAdmission, ServingLeases};
use super::state::{Capacity, StateShare};
use super::{capacity_overflow, reservation_error, AdmittedVec, MemoryReservation};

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

    #[cold]
    #[inline(never)]
    pub(super) fn spill_over_limit(&self, role: &str) -> VolasError {
        match self {
            CapSource::HostPhysical(host) => VolasError::memory_failure(
                format!(
                    "cannot reserve 1 {role}: exceeds the host's physical memory of {host} bytes"
                ),
                false,
                u128::from(*host),
                0,
            ),
            CapSource::ExplicitCap { cap, .. } => VolasError::memory_failure(
                format!("cannot reserve 1 {role}: exceeds the memory budget of {cap} bytes"),
                true,
                u128::from(*cap),
                0,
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

/// RAII handle keeping [`Capacity::live_handles`] accurate for every
/// [`BudgetLedgerHandle`] and [`MemoryBudget`] without counting debits or leases.
#[derive(Debug)]
struct LiveLedger(StateShare<Capacity>);

impl LiveLedger {
    #[inline]
    fn new(share: StateShare<Capacity>) -> Self {
        share.get().inc_live_handle();
        Self(share)
    }

    #[inline]
    fn share(&self) -> &StateShare<Capacity> {
        &self.0
    }
}

impl Clone for LiveLedger {
    #[inline]
    fn clone(&self) -> Self {
        self.0.get().inc_live_handle();
        Self(StateShare::clone(&self.0))
    }
}

impl Drop for LiveLedger {
    #[inline]
    fn drop(&mut self) {
        self.0.get().dec_live_handle();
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
    ledger: LiveLedger,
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
        let ledger = LiveLedger::new(StateShare::new_infallible(Capacity::new(
            limit_u64, cap_source,
        )));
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
        let ledger = LiveLedger::new(StateShare::new_infallible(Capacity::new(host, cap_source)));
        Self {
            ledger,
            cap_source,
            limit: u128::from(host),
        }
    }

    /// Fallible variant of [`Self::tracked`] for internal entry points that
    /// must return `Err(VolasError::Memory)` on allocator failure.
    #[inline]
    pub(crate) fn try_tracked() -> Result<Self> {
        let host = host_memory();
        let cap_source = CapSource::HostPhysical(host);
        let ledger = LiveLedger::new(StateShare::try_new(
            Capacity::new(host, cap_source),
            "memory budget",
        )?);
        Ok(Self {
            ledger,
            cap_source,
            limit: u128::from(host),
        })
    }

    /// Open a fresh per-thread / per-transaction [`MemoryBudget`] sharing this
    /// ledger's [`Capacity`] with an independent rollback journal.
    #[inline]
    pub fn open_budget(&self) -> MemoryBudget {
        MemoryBudget {
            admissions: AdmittedVec::empty(),
            ledger: self.ledger.clone(),
            cap_source: self.cap_source,
            limit: self.limit,
            scope_depth: 0,
        }
    }

    /// Stable identity of this ledger for cross-scope ledger equality checks.
    #[inline]
    pub fn ledger_id(&self) -> usize {
        self.ledger.share().identity()
    }

    /// Effective cap (`min(cap, host_memory())`).
    #[inline]
    pub fn limit(&self) -> u128 {
        self.limit
    }

    /// Bytes currently charged on this ledger.
    #[inline]
    pub fn committed(&self) -> u128 {
        u128::from(self.ledger.share().get().used())
    }

    /// Snapshot of this ledger's limit, live committed bytes, peak committed bytes, and refusals.
    #[inline]
    pub fn report(&self) -> MemoryReport {
        let (used, peak, refusal_count) = self.ledger.share().get().snapshot();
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
        self.ledger.share().get().reset_peak();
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
    admissions: AdmittedVec<PendingAdmission>,
    ledger: LiveLedger,
    cap_source: CapSource,
    limit: u128,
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
    scope_id: u64,
    committed: bool,
}

impl MemoryBudget {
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

    /// Temporary M26 migration helper creating an AR7 budget with the same cap
    /// for unmigrated downstream callers during Steps 3–9 (deleted in Step 10 Contract).
    #[doc(hidden)]
    #[inline]
    pub fn ar7_mirror(&self) -> crate::budget::MemoryBudget {
        if matches!(self.cap_source, CapSource::ExplicitCap { .. }) {
            let cap = self.limit.min(u128::from(u64::MAX)) as u64;
            crate::budget::MemoryBudget::with_cap(cap)
        } else {
            crate::budget::MemoryBudget::tracked()
        }
    }

    #[inline]
    pub(crate) fn try_tracked() -> Result<Self> {
        Ok(BudgetLedgerHandle::try_tracked()?.open_budget())
    }

    /// Return a shareable [`BudgetLedgerHandle`] for this budget's ledger.
    #[inline]
    pub fn ledger(&self) -> BudgetLedgerHandle {
        BudgetLedgerHandle {
            ledger: self.ledger.clone(),
            cap_source: self.cap_source,
            limit: self.limit,
        }
    }

    /// Returns `true` iff `error` was produced by an explicit cap refusal on
    /// this [`MemoryBudget::with_cap`] rather than host physical memory,
    /// allocator OOM, or internal plan exhaustion.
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
            scope_id: next_scope_id(),
            committed: false,
        }
    }
}

impl<'b> BudgetScope<'b> {
    /// Return a shareable [`BudgetLedgerHandle`] for this scope's ledger.
    #[inline]
    pub fn ledger(&self) -> BudgetLedgerHandle {
        self.budget.ledger()
    }

    /// Open a direct allocation sink funded against this scope's budget.
    #[inline]
    pub fn sink<'s>(&'s mut self, role: &'static str) -> AllocSink<'s, 'b> {
        AllocSink::direct(self, role)
    }

    /// Open a rollback-protected nested scope sharing this scope's budget.
    #[inline]
    pub fn nested_scope(&mut self) -> BudgetScope<'_> {
        let entry_admissions = self.budget.admissions.len();
        self.budget.scope_depth += 1;
        BudgetScope {
            budget: self.budget,
            entry_admissions,
            scope_id: next_scope_id(),
            committed: false,
        }
    }

    /// Commit staged admissions in this scope. Nested commits leave admissions
    /// provisional until the outermost scope (`scope_depth == 1`) commits.
    #[inline]
    pub fn commit(mut self) {
        self.committed = true;
        if self.budget.scope_depth == 1 {
            for admission in self.budget.admissions.drain_all() {
                admission.commit();
            }
        }
    }

    /// Commit staged foreign-ledger admissions in this scope and bind their
    /// lifetime to the returned [`ServingLeases`]. Dropping the last clone of
    /// the returned leases refunds those foreign entries immediately even while
    /// the source storage remains alive.
    ///
    /// Lease-set bookkeeping is funded on this scope's ledger before allocating
    /// (`V-03`). On failure, all staged admissions remain uncommitted and are
    /// rolled back when this scope drops.
    pub fn commit_leased(mut self) -> Result<ServingLeases> {
        let count = self.budget.admissions.len() - self.entry_admissions;
        if count == 0 {
            self.committed = true;
            return Ok(ServingLeases::default());
        }
        // Fund and allocate both the handle vector and the Arc node BEFORE
        // draining `admissions`, so any cap/OOM failure leaves `committed == false`
        // and rolls back cleanly in `Drop`.
        let (mut handles, slot) = {
            let mut sink = self.sink("serving leases");
            ServingLeasesLayout::new(count).allocate_parts(&mut sink)?
        };
        for admission in self.budget.admissions.drain_range(self.entry_admissions..) {
            handles.push_reserved(admission.commit_leased());
        }
        self.committed = true;
        Ok(ServingLeases::from_handles(handles, slot))
    }

    #[inline]
    pub(crate) fn budget_mut(&mut self) -> &mut MemoryBudget {
        self.budget
    }

    #[inline]
    pub(super) fn capacity_share(&self) -> &StateShare<Capacity> {
        self.budget.ledger.share()
    }

    #[inline]
    pub(super) fn cap_source(&self) -> CapSource {
        self.budget.cap_source
    }

    #[inline]
    pub(super) fn matches_ledger(&self, capacity: &StateShare<Capacity>) -> bool {
        self.budget.ledger.share().identity() == capacity.identity()
    }

    pub(super) fn reserve_admission(&mut self, role: &'static str) -> Result<()> {
        if self.budget.admissions.len() < self.budget.admissions.capacity() {
            return Ok(());
        }
        let cap = self.budget.admissions.capacity();
        let needed = cap
            .checked_add(1)
            .ok_or_else(|| capacity_overflow(role))?;
        let capacity = self.budget.ledger.share().clone();
        let elem_size = std::mem::size_of::<PendingAdmission>();
        let remaining = capacity.get().remaining();
        let max_elems = (remaining.min(isize::MAX as u128) as usize) / elem_size.max(1);
        let target = needed.max(cap.saturating_mul(2).min(max_elems));
        let (debit, bytes) = PendingAdmissionLayout::new(target).reserve_debit(&capacity, role)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(target)
            .map_err(|_| reservation_error(target, role))?;
        let actual = PendingAdmissionLayout::new(values.capacity()).exact_bytes()?;
        let reservation = MemoryReservation {
            debit: Some(debit),
            reserved: bytes,
            count: target,
            role,
        };
        let owner = reservation.into_owner(actual)?;
        let mut replacement = AdmittedVec::from_parts(values, owner);
        replacement.append_from(&mut self.budget.admissions);
        self.budget.admissions = replacement;
        Ok(())
    }

    #[inline]
    pub(super) fn scope_id(&self) -> u64 {
        self.scope_id
    }

    pub(super) fn has_pending(&self, admissions: &StateShare<super::ownership::Admissions>) -> bool {
        let id = admissions.identity();
        let slice = &self.budget.admissions.as_slice()[self.entry_admissions..];
        #[cfg(test)]
        HAS_PENDING_SCANS.with(|cell| cell.set(cell.get().saturating_add(slice.len())));
        slice.iter().any(|p| p.admissions.identity() == id)
    }

    pub(super) fn record_admission(&mut self, admission: PendingAdmission) {
        self.budget.admissions.push_reserved(admission);
    }

    pub(super) fn release_empty_admissions(&mut self) {
        if self.budget.admissions.is_empty() {
            self.budget.admissions = AdmittedVec::empty();
        }
    }
}

impl Drop for BudgetScope<'_> {
    #[inline]
    fn drop(&mut self) {
        if !self.committed {
            for admission in self
                .budget
                .admissions
                .drain_range(self.entry_admissions..)
                .rev()
            {
                admission.cancel();
            }
        }
        self.budget.scope_depth -= 1;
        if self.budget.scope_depth == 0 || self.budget.admissions.is_empty() {
            self.budget.admissions = AdmittedVec::empty();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::materialization::{
        AdmissionsLayout, AllocLayout, AllocPlan, ArcLayout, LedgerEntryLayout,
        PendingAdmissionLayout, ServingLeasesLayout, VecLayout,
    };

    fn first_admission_retained_bytes() -> u128 {
        AdmissionsLayout::new().exact_bytes().unwrap()
            + LedgerEntryLayout::new().exact_bytes().unwrap()
    }

    fn first_admission_peak_bytes() -> u128 {
        first_admission_retained_bytes() + PendingAdmissionLayout::new(1).exact_bytes().unwrap()
    }

    #[test]
    fn budget_ledger_handle_shares_capacity_across_independent_budgets() {
        let handle = BudgetLedgerHandle::with_cap(1024);
        let mut a = handle.open_budget();
        let b = handle.open_budget();
        let b_handle = b.ledger();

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
    fn ledger_accessor_is_infallible_for_tracked_and_capped() {
        let tracked = MemoryBudget::tracked();
        assert_eq!(tracked.ledger().committed(), 0);
        let capped = MemoryBudget::with_cap(512);
        assert_eq!(capped.ledger().limit(), 512);
    }

    #[test]
    fn dropped_scope_refunds_uncommitted_charges() {
        let mut source = MemoryBudget::tracked();
        let make_owner = |source: &mut MemoryBudget, bytes: usize| {
            let mut scope = source.scope();
            let mut sink = scope.sink("source owner");
            let v = sink.vec::<u8>(bytes).unwrap();
            drop(sink);
            scope.commit();
            v.into_parts().1
        };

        let book_peak = first_admission_peak_bytes();
        let handle = BudgetLedgerHandle::with_cap(1024);
        let mut budget = handle.open_budget();
        let owner128 = make_owner(&mut source, 128);
        {
            let mut scope = budget.scope();
            owner128.admit_in(&mut scope).unwrap();
            assert_eq!(handle.committed(), 128 + book_peak);
        }
        assert_eq!(
            handle.committed(),
            0,
            "dropping an uncommitted BudgetScope must refund its staged admission and bookkeeping"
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
            assert_eq!(handle.committed(), 32 + 64 + book_peak);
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
        let arc_cost = ArcLayout::<u64>::new().exact_bytes().unwrap();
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
    fn funded_plan_settles_to_net_persistent_debit_on_drop() {
        let mut plan = AllocPlan::empty();
        let scratch_tok = plan.scratch(VecLayout::<u8>::new(80)).unwrap();
        let kept_tok = plan.output(VecLayout::<u8>::new(48)).unwrap();
        assert_eq!(plan.peak_bytes(), 128);
        assert_eq!(plan.retained_bytes(), 48);

        let handle = BudgetLedgerHandle::with_cap(256);
        let mut budget = handle.open_budget();
        let kept = {
            let mut scope = budget.scope();
            let kept = {
                let funded = plan.fund(&mut scope, "peak", 1).unwrap();
                assert_eq!(handle.committed(), 128);
                assert_eq!(funded.remaining_credit(), 128);
                let kept = funded.with_role("net").alloc(kept_tok).unwrap();
                assert_eq!(funded.remaining_credit(), 80);
                let _ = scratch_tok;
                kept
            };
            // Dropping `funded` refunds unused credit automatically.
            assert_eq!(handle.committed(), 48);
            scope.commit();
            kept
        };
        assert_eq!(handle.committed(), 48);
        drop(kept);
        assert_eq!(handle.committed(), 0);
    }

    #[test]
    fn repeated_scratch_allocations_release_on_tracked_budget() {
        let handle = BudgetLedgerHandle::tracked();
        let mut budget = handle.open_budget();
        let mut scope = budget.scope();
        {
            let mut sink = scope.sink("loop scratch");
            for _ in 0..32 {
                let scratch = sink.vec::<u8>(4_096).unwrap();
                assert_eq!(handle.committed(), 4_096);
                drop(scratch);
                assert_eq!(handle.committed(), 0);
            }
        }
        scope.commit();
        assert_eq!(handle.committed(), 0);
        assert_eq!(handle.report().peak_committed_bytes, 4_096);
    }

    #[test]
    fn commit_leased_refunds_foreign_entry_when_lease_drops_while_source_lives() {
        let mut source = MemoryBudget::tracked();
        let owner = {
            let mut scope = source.scope();
            let mut sink = scope.sink("source owner");
            let v = sink.vec::<u8>(256).unwrap();
            drop(sink);
            scope.commit();
            v.into_parts().1
        };

        let expected_live = 256
            + first_admission_retained_bytes()
            + ServingLeasesLayout::new(1).exact_bytes().unwrap();
        let handle = BudgetLedgerHandle::tracked();
        let mut view_budget = handle.open_budget();
        let lease = {
            let mut scope = view_budget.scope();
            owner.admit_in(&mut scope).unwrap();
            scope.commit_leased().unwrap()
        };
        assert_eq!(handle.committed(), expected_live);

        let lease_clone = lease.clone();
        drop(lease);
        assert_eq!(
            handle.committed(),
            expected_live,
            "cloned lease must keep debit alive"
        );

        drop(lease_clone);
        assert_eq!(
            handle.committed(),
            0,
            "dropping last ServingLeases must refund foreign entry and bookkeeping even while source owner lives"
        );
        drop(owner);
    }
}
