//! Cumulative memory budget, rollback scope, and RAII live-object reservations.
//!
//! # Accounting Invariant
//!
//! Every [`MemoryBudget`] maintains one unified ledger against `limit`:
//! - **Plan/scope charges** (`MaterializationPlan::admit`, [`BudgetScope::charge_persistent`]):
//!   scoped to an enclosing [`BudgetScope`]. Dropping an uncommitted `BudgetScope`
//!   refunds its plan charges automatically with zero heap allocation.
//! - **RAII live-object reservations** ([`MemoryReservation`]): held by streaming
//!   objects (`LiveFrame`, `FormingBar`, `Cumulator`), resized to measured resident
//!   bytes (checking headroom before publishing), and refunded automatically on drop.
//! - **RAII state shares** (`StateWorkspace` / `StateShare`): charged when allocated and
//!   refunded automatically when the last handle drops.
//!
//! [`MemoryBudget::committed`] reports the exact sum of all live categories against
//! [`MemoryBudget::limit`]. Callers use:
//! - [`MemoryBudget::transient`] for pure-transient work (released on both `Ok` and `Err`);
//! - [`BudgetScope::mark_transient`] + [`BudgetScope::commit`] when transient preparation
//!   coexists with persistent allocation at peak and is dropped before committing;
//! - [`BudgetScope::commit_net`] when a scope retains a single object whose measured size
//!   replaces its peak intermediates;
//! - [`MemoryReservation`] for all persistent live-object byte tracking across streaming
//!   sessions.

use std::ops::{Deref, DerefMut};

use crate::{host_memory, Result, VolasError};

use super::state::{Capacity, StateShare};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CapSource {
    HostPhysical(u64),
    ExplicitCap { cap: u64, host: u64 },
}

/// Memory budget ledger bounding both transient peak and live resident bytes
/// against the host's physical memory (or a lower explicit cap).
///
/// For streaming sessions (`LiveFrame`, `FormingBar`, `Cumulator`), each live
/// object holds an RAII reservation on this budget's shared ledger: `committed()`
/// equals the allocated backing capacity currently held by live objects charged
/// to this budget (with copy-on-write buffers charged conservatively per holder),
/// dropping a live object refunds its reservation automatically, returned snapshots
/// are admitted as transient peaks only, and a failed operation leaves the object
/// and `committed()` unchanged.
#[derive(Debug)]
pub struct MemoryBudget {
    limit: u128,
    /// Inline plan-committed counter used until `state_capacity` is materialized.
    /// Always `0` once `state_capacity` is `Some`.
    inline_plan_committed: u128,
    cap_source: CapSource,
    state_capacity: Option<StateShare<Capacity>>,
}

/// RAII byte reservation tying a live object's resident footprint to a
/// [`MemoryBudget`]'s shared ledger.
///
/// Growing checks `committed + delta <= limit` before committing; shrinking
/// infallibly refunds the released bytes; dropping refunds the entire
/// reserved amount automatically.
#[doc(hidden)]
#[derive(Debug, Default)]
pub struct MemoryReservation {
    capacity: Option<StateShare<Capacity>>,
    bytes: u64,
}

/// Rollback guard for a multi-step operation sharing one [`MemoryBudget`].
///
/// Dropping a `BudgetScope` without committing restores `plan_committed` to its
/// entry baseline (while any dropped RAII `StateShare` or `MemoryReservation`
/// refunds itself on drop), leaving `committed()` unchanged on failure.
///
/// Calling [`BudgetScope::mark_transient`] records the exact transient prefix
/// charged so far in this scope; it remains charged while subsequent persistent
/// allocations check peak memory, and [`BudgetScope::commit`] infallibly refunds
/// that exact transient byte count.
#[must_use = "commit a BudgetScope with commit() or commit_net(), or use MemoryBudget::transient()"]
#[derive(Debug)]
pub struct BudgetScope<'a> {
    budget: &'a mut MemoryBudget,
    entry_plan: u128,
    transient_bytes: u128,
    committed: bool,
}

impl MemoryBudget {
    /// Default budget bounded by the host's physical memory (`host_memory()`).
    #[inline]
    pub fn host_default() -> Self {
        let host = host_memory();
        Self {
            limit: u128::from(host),
            inline_plan_committed: 0,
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
                inline_plan_committed: 0,
                state_capacity: None,
                cap_source: CapSource::ExplicitCap { cap, host },
            },
            _ => Self {
                limit: u128::from(host),
                inline_plan_committed: 0,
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

    /// Derive a read-only workspace ceiling from this budget's remaining capacity,
    /// preserving the source budget's effective limit and cap source.
    #[doc(hidden)]
    #[inline]
    pub fn workspace(&self, role: &'static str) -> super::AdmittedWorkspace {
        super::AdmittedWorkspace::from_budget(role, self)
    }

    #[inline]
    pub(super) fn from_derived(parent_limit: u128, remaining: u128, cap_source: CapSource) -> Self {
        Self {
            limit: parent_limit,
            inline_plan_committed: parent_limit.saturating_sub(remaining),
            cap_source,
            state_capacity: None,
        }
    }

    #[inline]
    pub(super) fn cap_source(&self) -> CapSource {
        self.cap_source
    }

    /// Run `f` against this budget and return both its result and the net
    /// committed byte delta produced during the call.
    #[inline]
    pub(crate) fn measure_committed<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<(T, u128)> {
        let before = self.committed();
        let value = f(self)?;
        Ok((value, self.committed().saturating_sub(before)))
    }

    /// Bytes currently charged to this budget (unified total of active
    /// plan/scope charges, live RAII [`MemoryReservation`] handles sized to
    /// allocated capacity, and live RAII `StateShare` allocations).
    /// Dropping a live object or shrinking its reservation during compaction
    /// or rollover refunds the released capacity automatically.
    #[inline]
    pub fn committed(&self) -> u128 {
        self.state_capacity
            .as_ref()
            .map_or(self.inline_plan_committed, |capacity| {
                u128::from(capacity.get().used())
            })
    }

    /// Bytes currently held by live `StateShare` allocations charged to this budget.
    #[doc(hidden)]
    #[inline]
    pub fn state_committed(&self) -> u128 {
        self.state_capacity
            .as_ref()
            .map_or(0, |capacity| u128::from(capacity.get().state_committed()))
    }

    #[inline]
    fn plan_committed(&self) -> u128 {
        self.state_capacity
            .as_ref()
            .map_or(self.inline_plan_committed, |capacity| {
                u128::from(capacity.get().plan_committed())
            })
    }

    #[inline]
    fn refund_plan(&mut self, bytes: u128) {
        let bytes = bytes.min(self.plan_committed());
        if bytes == 0 {
            return;
        }
        if let Some(capacity) = &self.state_capacity {
            capacity.get().refund_plan(bytes as u64);
        } else {
            self.inline_plan_committed -= bytes;
        }
    }

    #[inline]
    fn restore_plan(&mut self, bytes: u128) {
        if bytes == 0 {
            return;
        }
        if let Some(capacity) = &self.state_capacity {
            capacity.get().restore_plan(bytes as u64);
        } else {
            self.inline_plan_committed = self.inline_plan_committed.saturating_add(bytes);
        }
    }

    pub(super) fn state_capacity(&mut self, role: &'static str) -> Result<StateShare<Capacity>> {
        if self.state_capacity.is_none() {
            let initial = self.inline_plan_committed;
            let cap = StateShare::try_new(
                Capacity::new(self.limit as u64, initial as u64, self.limit, self.cap_source),
                None,
                role,
            )?;
            self.inline_plan_committed = 0;
            self.state_capacity = Some(cap);
        }
        Ok(self.state_capacity.as_ref().expect("initialized capacity").clone())
    }

    #[doc(hidden)]
    pub fn owns_state<T>(&self, share: &StateShare<T>) -> bool {
        self.state_capacity
            .as_ref()
            .is_some_and(|capacity| share.is_charged_to(capacity))
    }

    #[doc(hidden)]
    pub fn state_bytes<T>(&self, share: &StateShare<T>) -> u128 {
        self.state_capacity
            .as_ref()
            .map_or(0, |capacity| share.charged_bytes_on(capacity))
    }

    /// Remaining bytes available before hitting [`Self::limit`].
    #[inline]
    pub fn remaining(&self) -> u128 {
        self.limit.saturating_sub(self.committed())
    }

    /// Begin a rollback-protected nested scope on this budget.
    #[doc(hidden)]
    #[inline]
    pub fn scope(&mut self) -> BudgetScope<'_> {
        let entry_plan = self.plan_committed();
        BudgetScope {
            budget: self,
            entry_plan,
            transient_bytes: 0,
            committed: false,
        }
    }

    /// Run `f` inside a transient-only scope: all plan charges made during `f`
    /// count toward peak admission while `f` executes and are automatically
    /// released when `f` returns (on both success and failure). Live RAII
    /// `StateShare` allocations returned by `f` remain governed by their own
    /// ownership lifetime.
    #[doc(hidden)]
    #[inline]
    pub fn transient<R>(&mut self, f: impl FnOnce(&mut BudgetScope<'_>) -> R) -> R {
        let mut scope = self.scope();
        f(&mut scope)
    }

    /// Verify that `committed + bytes <= limit` without increasing `committed`.
    #[doc(hidden)]
    #[inline]
    pub fn check_transient(&self, count: usize, bytes: u128, role: &'static str) -> Result<()> {
        self.check_transient_str(count, bytes, role)
    }

    /// Internal dynamic-role variant used by single-shot checks.
    #[inline]
    pub(crate) fn check_transient_str(&self, count: usize, bytes: u128, role: &str) -> Result<()> {
        let total = self.committed().saturating_add(bytes);
        if total <= self.limit {
            Ok(())
        } else {
            Err(self.over_limit(count, role, total))
        }
    }

    /// Reserve room in `out` for `bytes` additional UTF-8 bytes under this budget,
    /// accounting for `overhead` already-live transient bytes and capping geometric
    /// doubling at the remaining headroom so peak `(overhead + old_cap + new_cap)`
    /// stays within [`Self::limit`].
    #[doc(hidden)]
    pub fn reserve_text(
        &self,
        out: &mut String,
        bytes: usize,
        overhead: u128,
        role: &'static str,
    ) -> Result<()> {
        let capacity = out.capacity();
        if bytes <= capacity - out.len() {
            return Ok(());
        }
        let old_cap = capacity as u128;
        let needed = (out.len() as u128).saturating_add(bytes as u128);
        let remaining = self.remaining().min(isize::MAX as u128);
        let max_grown = remaining.saturating_sub(overhead.saturating_add(old_cap));
        let grown = old_cap.saturating_mul(2).min(max_grown).max(needed);
        let peak = overhead.saturating_add(old_cap).saturating_add(grown);
        self.check_transient(bytes, peak, role)?;
        let additional = grown
            .saturating_sub(out.len() as u128)
            .min(usize::MAX as u128) as usize;
        super::reserve_row_storage(additional, role, |n| out.try_reserve_exact(n))
    }

    /// Atomically check `committed + peak <= limit`, then commit `persistent`.
    #[inline]
    fn admit_peak_and_commit(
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
            capacity
                .get()
                .reserve_plan(peak as u64, persistent as u64)
                .map_err(|used| self.over_limit(count, role, u128::from(used) + peak))?;
        } else {
            self.check_transient(count, peak, role)?;
            self.inline_plan_committed = self.inline_plan_committed.saturating_add(persistent);
        }
        Ok(())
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
        self.spill_over_budget_str(count, role)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn spill_over_budget_str(&self, count: usize, role: &str) -> VolasError {
        match self.cap_source {
            CapSource::HostPhysical(host) => VolasError::Memory(format!(
                "cannot reserve {count} {role}: exceeds the host's physical memory of {host} bytes"
            )),
            CapSource::ExplicitCap { cap, .. } => VolasError::Memory(format!(
                "cannot reserve {count} {role}: exceeds the memory budget of {cap} bytes"
            )),
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn over_limit(&self, count: usize, role: &str, bytes: u128) -> VolasError {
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

impl MemoryReservation {
    /// Empty untracked reservation (zero heap allocation, zero budget charges).
    #[inline]
    pub const fn untracked() -> Self { Self { capacity: None, bytes: 0 } }

    /// Bytes currently reserved by this handle.
    #[inline]
    pub fn bytes(&self) -> u128 { u128::from(self.bytes) }

    /// Whether this reservation is attached to `budget`'s shared ledger.
    #[inline]
    pub fn is_tracked_by(&self, budget: &MemoryBudget) -> bool {
        matches!((&self.capacity, &budget.state_capacity), (Some(a), Some(b)) if a.identity() == b.identity())
    }

    /// Reserve `bytes` on `budget`'s shared ledger, returning an RAII handle
    /// that refunds those bytes on drop.
    pub fn try_reserve(
        budget: &mut MemoryBudget,
        count: usize,
        bytes: u128,
        role: &'static str,
    ) -> Result<Self> {
        if bytes > budget.limit {
            return Err(budget.over_limit(count, role, budget.committed().saturating_add(bytes)));
        }
        let capacity = budget.state_capacity(role)?;
        if bytes > 0 {
            capacity
                .get()
                .reserve_reservation(bytes as u64)
                .map_err(|used| budget.over_limit(count, role, u128::from(used).saturating_add(bytes)))?;
        }
        Ok(Self {
            capacity: Some(capacity),
            bytes: bytes as u64,
        })
    }

    /// Resize this reservation to `new_bytes` on `budget`.
    ///
    /// - If already attached to `budget`: growing checks `committed + delta <= limit`
    ///   atomically; shrinking refunds the excess infallibly.
    /// - If untracked or attached to a different budget: reserves `new_bytes` on
    ///   `budget` first; on error leaves `self` unchanged; on success releases the
    ///   previous reservation automatically.
    pub fn try_resize(
        &mut self,
        budget: &mut MemoryBudget,
        count: usize,
        new_bytes: u128,
        role: &'static str,
    ) -> Result<()> {
        if self.is_tracked_by(budget) {
            let old = u128::from(self.bytes);
            if new_bytes == old {
                return Ok(());
            }
            if new_bytes < old {
                let refund = (old - new_bytes) as u64;
                if let Some(cap) = &self.capacity {
                    cap.get().refund_reservation(refund);
                }
                self.bytes = new_bytes as u64;
                return Ok(());
            }
            let delta = new_bytes - old;
            if delta > budget.limit {
                return Err(budget.over_limit(count, role, budget.committed().saturating_add(delta)));
            }
            if let Some(cap) = &self.capacity {
                cap.get()
                    .reserve_reservation(delta as u64)
                    .map_err(|used| {
                        budget.over_limit(count, role, u128::from(used).saturating_add(delta))
                    })?;
            }
            self.bytes = new_bytes as u64;
            return Ok(());
        }
        let next = Self::try_reserve(budget, count, new_bytes, role)?;
        *self = next;
        Ok(())
    }

    /// Infallibly shrink this reservation to `new_bytes` if smaller than current.
    #[inline]
    pub fn shrink_to(&mut self, new_bytes: u128) {
        let old = u128::from(self.bytes);
        if new_bytes < old {
            if let Some(cap) = &self.capacity {
                cap.get().refund_reservation((old - new_bytes) as u64);
            }
            self.bytes = new_bytes as u64;
        }
    }

    /// Infallibly refund all reserved bytes and detach from the ledger.
    #[inline]
    pub fn release(&mut self) {
        if self.bytes > 0 {
            if let Some(cap) = &self.capacity {
                cap.get().refund_reservation(self.bytes);
            }
            self.bytes = 0;
        }
        self.capacity = None;
    }
}

impl Drop for MemoryReservation {
    #[inline]
    fn drop(&mut self) {
        self.release();
    }
}

impl BudgetScope<'_> {
    /// Charge `bytes` of persistent storage to this scope (for streaming /
    /// progressive paths). Rolled back automatically if the scope is dropped
    /// uncommitted; leaves `committed` unchanged on error.
    #[inline]
    pub fn charge_persistent(&mut self, count: usize, bytes: u128, role: &'static str) -> Result<()> {
        self.budget.admit_peak_and_commit(count, bytes, bytes, role)
    }

    /// Atomically check `committed + peak <= limit` and charge `persistent` to
    /// this scope (rolled back automatically if the scope is dropped uncommitted).
    #[inline]
    #[doc(hidden)]
    pub fn admit_peak_and_commit(
        &mut self,
        count: usize,
        peak: u128,
        persistent: u128,
        role: &'static str,
    ) -> Result<()> {
        self.budget.admit_peak_and_commit(count, peak, persistent, role)
    }

    /// Mark all plan charges made since entering this scope as transient
    /// preparation. They stay charged while subsequent persistent allocations
    /// execute (so the combined peak `transient + persistent` is enforced), and
    /// [`Self::commit`] infallibly refunds that exact transient byte count.
    #[inline]
    pub fn mark_transient(&mut self) {
        self.transient_bytes = self.budget.plan_committed().saturating_sub(self.entry_plan);
    }

    /// Commit persistent charges made within this scope.
    ///
    /// If [`Self::mark_transient`] was called, the recorded transient byte count
    /// is infallibly refunded regardless of any inner refunds.
    #[inline]
    pub fn commit(mut self) {
        self.budget.refund_plan(self.transient_bytes);
        self.committed = true;
    }

    /// Commit the measured `persistent` byte size of the retained object(s)
    /// produced by this scope (e.g. `out.allocated_bytes()` or `out.storage_bytes()`).
    ///
    /// When `persistent` is at most the plan bytes already admitted in this
    /// scope (the common peak-to-net case), excess bytes are refunded infallibly
    /// with no drop-and-recharge window. If `persistent` exceeds what was
    /// admitted, the difference is checked and charged atomically; on error the
    /// scope drops and rolls back completely.
    #[inline]
    pub fn commit_net(
        mut self,
        count: usize,
        persistent: u128,
        role: &'static str,
    ) -> Result<()> {
        let scope_charged = self.budget.plan_committed().saturating_sub(self.entry_plan);
        if persistent <= scope_charged {
            self.budget.refund_plan(scope_charged - persistent);
        } else {
            let extra = persistent - scope_charged;
            self.budget.admit_peak_and_commit(count, extra, extra, role)?;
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
            let current = self.budget.plan_committed();
            if current >= self.entry_plan {
                self.budget.refund_plan(current - self.entry_plan);
            } else {
                self.budget.restore_plan(self.entry_plan - current);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::materialization::state::{share_bytes, StateWorkspace};
    use crate::materialization::{BufferKind, MaterializationPlan};

    fn charge_base(budget: &mut MemoryBudget, bytes: u128, role: &'static str) {
        let mut scope = budget.scope();
        scope.charge_persistent(1, bytes, role).unwrap();
        scope.commit();
    }

    #[test]
    fn admit_peak_and_commit_enforces_peak_at_least_persistent() {
        let mut budget = MemoryBudget::with_cap(Some(100));
        let mut scope = budget.scope();
        let err = scope.admit_peak_and_commit(1, 50, 200, "test").unwrap_err();
        drop(scope);
        assert!(matches!(err, VolasError::Memory(_)), "unexpected error: {err:?}");
        assert_eq!(budget.committed(), 0);
    }

    #[test]
    fn dropped_scope_with_abandoned_admitted_plan_refunds_budget() {
        let mut budget = MemoryBudget::with_cap(Some(1024));
        {
            let mut scope = budget.scope();
            let (plan, _slot) = MaterializationPlan::single("abandoned plan", 16, BufferKind::RawWords { count: 16, elem_bytes: 8 });
            let admitted = plan.admit(&mut scope).unwrap();
            assert_eq!(scope.committed(), 128);
            drop(admitted);
        }
        assert_eq!(budget.committed(), 0, "dropping an uncommitted BudgetScope must refund its persistent charge");

        charge_base(&mut budget, 32, "baseline");
        {
            let mut scope = budget.scope();
            let (plan2, _slot2) = MaterializationPlan::single("abandoned scoped plan", 8, BufferKind::RawWords { count: 8, elem_bytes: 8 });
            let admitted2 = plan2.admit(&mut scope).unwrap();
            assert_eq!(scope.committed(), 32 + 64);
            drop(admitted2);
        }
        assert_eq!(budget.committed(), 32);
    }

    #[test]
    fn transient_scope_releases_on_success_and_error_and_checks_peak() {
        let mut budget = MemoryBudget::with_cap(Some(200));
        charge_base(&mut budget, 50, "base");

        // Peak checked and released on success.
        let val = budget.transient(|b| {
            b.charge_persistent(1, 150, "tmp").unwrap();
            assert_eq!(b.committed(), 200);
            assert!(b.check_transient(1, 1, "over").is_err());
            7usize
        });
        assert_eq!(val, 7);
        assert_eq!(budget.committed(), 50);

        // Released on error.
        let res: Result<()> = budget.transient(|b| {
            b.charge_persistent(1, 100, "tmp").unwrap();
            assert_eq!(b.committed(), 150);
            Err(VolasError::Value("boom".into()))
        });
        assert!(res.is_err());
        assert_eq!(budget.committed(), 50);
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
    fn state_share_inside_scope_is_not_double_charged_with_mark_transient() {
        let share_cost = share_bytes::<u64>() as u128;
        let transient = 100u128;
        let persistent_plan = 64u128;
        // Exact peak cap: transient + share_cost + persistent_plan.
        let cap = (transient + share_cost + persistent_plan) as u64;
        let mut budget = MemoryBudget::with_cap(Some(cap));
        let held = {
            let mut scope = budget.scope();
            scope.charge_persistent(1, transient, "transient prep").unwrap();
            scope.mark_transient();
            let mut ws = StateWorkspace::admit("state", 0, share_cost, &mut scope).unwrap();
            let mut claim = ws.claim(1, share_cost).unwrap();
            let held = claim.share(42u64).unwrap();
            scope.charge_persistent(1, persistent_plan, "persistent output").unwrap();
            scope.commit();
            held
        };
        assert_eq!(
            budget.committed(),
            persistent_plan + share_cost,
            "StateShare must be accounted once, never double-charged",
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
    fn memory_reservation_grows_shrinks_rebinds_and_refunds_on_drop() {
        let mut budget = MemoryBudget::with_cap(Some(1024));
        let mut r1 = MemoryReservation::try_reserve(&mut budget, 1, 200, "live").unwrap();
        assert_eq!(r1.bytes(), 200);
        assert_eq!(budget.committed(), 200);

        // Grow and shrink on the same budget.
        r1.try_resize(&mut budget, 1, 350, "live").unwrap();
        assert_eq!(budget.committed(), 350);
        r1.try_resize(&mut budget, 1, 120, "live").unwrap();
        assert_eq!(budget.committed(), 120);
        r1.shrink_to(100);
        assert_eq!(budget.committed(), 100);

        // Second live object shares the same budget independently.
        let r2 = MemoryReservation::try_reserve(&mut budget, 1, 300, "live2").unwrap();
        assert_eq!(budget.committed(), 400);

        // Over-limit grow fails atomically and leaves both reservations intact.
        let err = r1.try_resize(&mut budget, 1, 800, "live").unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)));
        assert_eq!(r1.bytes(), 100);
        assert_eq!(budget.committed(), 400);

        // Coexistence with RAII StateShare.
        let share_cost = share_bytes::<u64>() as u128;
        let held = {
            let mut ws = StateWorkspace::admit("state", 0, share_cost, &mut budget).unwrap();
            ws.claim(1, share_cost).unwrap().share(99u64).unwrap()
        };
        assert_eq!(budget.state_committed(), share_cost);
        assert_eq!(budget.committed(), 400 + share_cost);
        drop(held);
        assert_eq!(budget.state_committed(), 0);
        assert_eq!(budget.committed(), 400);

        // Rebinding to another budget reserves on target first and refunds source.
        let mut other = MemoryBudget::with_cap(Some(256));
        assert!(matches!(r1.try_resize(&mut other, 1, 300, "live"), Err(VolasError::Memory(_))));
        assert_eq!(budget.committed(), 400);
        assert_eq!(other.committed(), 0);
        r1.try_resize(&mut other, 1, 150, "live").unwrap();
        assert_eq!(budget.committed(), 300);
        assert_eq!(other.committed(), 150);

        drop(r1);
        drop(r2);
        assert_eq!(budget.committed(), 0);
        assert_eq!(other.committed(), 0);
    }

    #[test]
    fn budget_scope_refunds_exact_transient_bytes_under_inner_shrink() {
        for (transient, shrink, expected) in [(300u128, 4000u128, 6000u128), (5000, 1000, 9000)] {
            let mut budget = MemoryBudget::with_cap(Some(20_000));
            charge_base(&mut budget, 10_000, "base");
            {
                let mut scope = budget.scope();
                scope.charge_persistent(1, transient, "prep").unwrap();
                scope.mark_transient();
                scope.budget.refund_plan(shrink);
                scope.commit();
            }
            assert_eq!(budget.committed(), expected);
        }
    }

    #[test]
    fn budget_scope_drop_restores_plan_committed_when_lowered_below_entry_plan() {
        let mut budget = MemoryBudget::with_cap(Some(4096));
        charge_base(&mut budget, 1000, "base");
        {
            let scope = budget.scope();
            scope.budget.refund_plan(400);
            assert_eq!(scope.committed(), 600);
            // Dropped uncommitted: must restore entry_plan (1000).
        }
        assert_eq!(budget.committed(), 1000);
    }

    #[test]
    fn spill_over_budget_reports_real_cap_without_fabricating_bytes() {
        let budget = MemoryBudget::with_cap(Some(512));
        let msg = budget.spill_over_budget(4, "reduction moment spill").to_string();
        assert!(msg.contains("memory budget of 512 bytes"), "unexpected {msg:?}");
        assert!(!msg.contains("513 bytes"), "must not fabricate cap+1 in {msg:?}");

        let ws = budget.workspace("spill ws");
        let ws_msg = ws.over_budget_for_spill("spill", 1).to_string();
        assert!(ws_msg.contains("memory budget of 512 bytes"), "unexpected {ws_msg:?}");
        assert!(!ws_msg.contains("513 bytes"), "must not fabricate cap+1 in {ws_msg:?}");
    }

    #[test]
    fn admit_committed_semantics_across_scope_and_state_capacity_matrix() {
        let make_plan = || MaterializationPlan::single("matrix plan", 8, BufferKind::RawWords { count: 8, elem_bytes: 8 });
        let (plan_bytes, base_plan, share_cost) = (64u128, 32u128, share_bytes::<u64>() as u128);

        // 1. Uncommitted scope (abandoned plan), without existing state_capacity.
        {
            let mut budget = MemoryBudget::with_cap(Some(256));
            charge_base(&mut budget, base_plan, "base");
            assert!(budget.state_capacity.is_none());
            assert_eq!(budget.committed(), base_plan);
            {
                let mut scope = budget.scope();
                let (plan, _slot) = make_plan();
                let admitted = plan.admit(&mut scope).unwrap();
                assert!(scope.state_capacity.is_none());
                assert_eq!(scope.committed(), base_plan + plan_bytes);
                drop(admitted);
            }
            assert_eq!(budget.committed(), base_plan);
            assert!(budget.state_capacity.is_none());
        }

        // 2. Committed scope (finished plan), without existing state_capacity.
        {
            let mut budget = MemoryBudget::with_cap(Some(256));
            charge_base(&mut budget, base_plan, "base");
            assert!(budget.state_capacity.is_none());
            {
                let mut scope = budget.scope();
                let (plan, slot) = make_plan();
                let mut admitted = plan.admit(&mut scope).unwrap();
                assert!(scope.state_capacity.is_none());
                let _v = admitted.alloc_vec::<u64>(slot, 8).unwrap();
                admitted.finish();
                assert_eq!(scope.committed(), base_plan + plan_bytes);
                scope.commit();
            }
            assert_eq!(budget.committed(), base_plan + plan_bytes);
            assert!(budget.state_capacity.is_none());
        }

        // 3. Uncommitted scope (abandoned plan), with existing state_capacity (and live StateShare).
        {
            let mut budget = MemoryBudget::with_cap(Some(512));
            charge_base(&mut budget, base_plan, "base");
            let mut ws = StateWorkspace::admit("state", 0, share_cost, &mut budget).unwrap();
            let held = ws.claim(1, share_cost).unwrap().share(7u64).unwrap();
            assert!(budget.state_capacity.is_some());
            let base = base_plan + share_cost;
            assert_eq!(budget.committed(), base);
            {
                let mut scope = budget.scope();
                let (plan, _slot) = make_plan();
                let admitted = plan.admit(&mut scope).unwrap();
                assert_eq!(scope.committed(), base + plan_bytes);
                drop(admitted);
            }
            assert_eq!(budget.committed(), base);
            drop(held);
            assert_eq!(budget.committed(), base_plan);
        }

        // 4. Committed scope (finished plan), with existing state_capacity (and live StateShare).
        {
            let mut budget = MemoryBudget::with_cap(Some(512));
            charge_base(&mut budget, base_plan, "base");
            let mut ws = StateWorkspace::admit("state", 0, share_cost, &mut budget).unwrap();
            let held = ws.claim(1, share_cost).unwrap().share(9u64).unwrap();
            let base = base_plan + share_cost;
            assert_eq!(budget.committed(), base);
            {
                let mut scope = budget.scope();
                let (plan, slot) = make_plan();
                let mut admitted = plan.admit(&mut scope).unwrap();
                let _v = admitted.alloc_vec::<u64>(slot, 8).unwrap();
                admitted.finish();
                assert_eq!(scope.committed(), base + plan_bytes);
                scope.commit();
            }
            assert_eq!(budget.committed(), base + plan_bytes);
            drop(held);
            assert_eq!(budget.committed(), base_plan + plan_bytes);
        }
    }

    #[test]
    fn workspace_sub_budget_preserves_caller_cap_source_and_limit() {
        let mut budget = MemoryBudget::with_cap(Some(1024));
        charge_base(&mut budget, 400, "base");
        let ws = budget.workspace("derived");
        assert_eq!(ws.remaining_for(1, 124).unwrap(), 500);
        let sub = ws.sub_budget(1, 124).unwrap();
        assert_eq!(sub.limit(), 1024);
        assert_eq!(sub.remaining(), 500);
        let err = sub.check_transient(1, 501, "child").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("memory budget of 1024 bytes"), "expected caller cap 1024 in {msg:?}");
        assert!(!msg.contains("500 bytes"), "must not forge local remaining cap in {msg:?}");

        // Over-budget at sub_budget boundary fails immediately without fabricating 0 bytes.
        let err = ws.sub_budget(1, 700).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("cannot reserve 1 derived"), "unexpected {msg:?}");
        assert!(!msg.contains("memory budget of 0 bytes"), "unexpected {msg:?}");

        // Host-default workspace never reports an explicit memory budget.
        let host_budget = MemoryBudget::host_default();
        let host_ws = host_budget.workspace("host derived");
        let host_sub = host_ws.sub_budget(1, 64).unwrap();
        let err = host_sub.check_transient(1, u128::from(host_memory()), "too big").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("physical memory"), "expected physical memory in {msg:?}");
        assert!(!msg.contains("exceed the memory budget of"), "must not forge explicit cap in {msg:?}");
    }

    #[test]
    fn reserve_text_caps_geometric_growth_at_remaining_budget() {
        let budget = MemoryBudget::with_cap(Some(130));
        let mut out = String::with_capacity(60);
        out.push_str(&"a".repeat(60));
        // Doubling to 120 would peak at 60 + 120 = 180 > 130, so growth caps at 70 (peak 130).
        budget.reserve_text(&mut out, 1, 0, "text bytes").unwrap();
        assert!(out.capacity() >= 61 && out.capacity() <= 70);
        // With 10 bytes of overhead, peak 10 + cap + needed > 130 must fail.
        let tight = MemoryBudget::with_cap(Some(100));
        let mut s = String::with_capacity(60);
        s.push_str(&"a".repeat(60));
        assert!(matches!(tight.reserve_text(&mut s, 1, 0, "text bytes"), Err(VolasError::Memory(_))));
    }
}
