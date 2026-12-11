//! Cumulative memory budget and rollback scope shared across all plans.
//!
//! # Accounting Invariant
//!
//! Every [`MemoryBudget`] maintains one unified ledger against `limit`:
//! - **Plan/scope charges** (`MaterializationPlan::admit`, [`BudgetScope::charge_persistent`]):
//!   scoped to an enclosing [`BudgetScope`]. Dropping an uncommitted `BudgetScope`
//!   refunds its plan charges automatically with zero heap allocation.
//! - **RAII state shares** (`StateWorkspace` / `StateShare`): charged when allocated and
//!   refunded automatically when the last handle drops.
//!
//! [`MemoryBudget::committed`] reports the exact sum of both live categories against
//! [`MemoryBudget::limit`]. Callers never subtract [`MemoryBudget::committed`] snapshots
//! or re-charge after dropping a scope; instead, they use:
//! - [`MemoryBudget::transient`] for pure-transient work (released on both `Ok` and `Err`);
//! - [`BudgetScope::mark_transient`] + [`BudgetScope::commit`] when transient preparation
//!   coexists with persistent allocation at peak and is dropped before committing;
//! - [`BudgetScope::commit_net`] when a scope retains a single object whose measured size
//!   (e.g. `out.allocated_bytes()` or `out.storage_bytes()`) replaces its peak intermediates.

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
    /// Inline plan-committed counter used until `state_capacity` is materialized.
    /// Always `0` once `state_capacity` is `Some`.
    inline_plan_committed: u128,
    cap_source: CapSource,
    state_capacity: Option<StateShare<Capacity>>,
}

/// Rollback guard for a multi-step operation sharing one [`MemoryBudget`].
///
/// Dropping a `BudgetScope` without committing refunds all plan charges made
/// within the scope (while any dropped RAII `StateShare` refunds itself on drop),
/// restoring `committed()` to its entry baseline.
///
/// Calling [`BudgetScope::mark_transient`] marks all plan charges made so far in
/// this scope as transient preparation; they remain charged while subsequent
/// persistent allocations check peak memory, and [`BudgetScope::commit`]
/// infallibly refunds that transient prefix while keeping the net persistent
/// growth (never double-charging live `StateShare` allocations).
#[must_use = "commit a BudgetScope with commit() or commit_net(), or use MemoryBudget::transient()"]
#[derive(Debug)]
pub struct BudgetScope<'a> {
    budget: &'a mut MemoryBudget,
    entry_plan: u128,
    transient_end: u128,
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

    /// Persistent bytes currently committed in this budget (unified total of
    /// active plan/scope charges and live RAII `StateShare` allocations).
    #[inline]
    pub fn committed(&self) -> u128 {
        self.state_capacity
            .as_ref()
            .map_or(self.inline_plan_committed, |capacity| {
                u128::from(capacity.get().used())
            })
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
        if bytes == 0 {
            return;
        }
        if let Some(capacity) = &self.state_capacity {
            capacity.get().refund_plan(bytes as u64);
        } else {
            self.inline_plan_committed = self.inline_plan_committed.saturating_sub(bytes);
        }
    }

    pub(super) fn state_capacity(&mut self, role: &'static str) -> Result<StateShare<Capacity>> {
        if self.state_capacity.is_none() {
            let initial = self.inline_plan_committed;
            let cap = StateShare::try_new(
                Capacity::new(self.limit as u64, initial as u64),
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

    /// Remaining bytes available before hitting [`Self::limit`].
    #[inline]
    pub fn remaining(&self) -> u128 {
        self.limit.saturating_sub(self.committed())
    }

    /// Begin a rollback-protected nested scope on this budget.
    #[inline]
    pub fn scope(&mut self) -> BudgetScope<'_> {
        let entry_plan = self.plan_committed();
        BudgetScope {
            budget: self,
            entry_plan,
            transient_end: entry_plan,
            committed: false,
        }
    }

    /// Run `f` inside a transient-only scope: all plan charges made during `f`
    /// count toward peak admission while `f` executes and are automatically
    /// released when `f` returns (on both success and failure). Live RAII
    /// `StateShare` allocations returned by `f` remain governed by their own
    /// ownership lifetime.
    #[inline]
    pub fn transient<R>(&mut self, f: impl FnOnce(&mut BudgetScope<'_>) -> R) -> R {
        let mut scope = self.scope();
        f(&mut scope)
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
    /// [`Self::commit`] infallibly refunds them, committing only the net
    /// persistent growth made after this mark.
    #[inline]
    pub fn mark_transient(&mut self) {
        self.transient_end = self.budget.plan_committed();
    }

    /// Commit persistent charges made within this scope.
    ///
    /// If [`Self::mark_transient`] was called, the marked transient prefix is
    /// infallibly refunded so only charges made after the mark remain committed.
    /// Live RAII `StateShare` allocations are untouched and never double-charged.
    #[inline]
    pub fn commit(mut self) {
        let scope_charged = self.budget.plan_committed().saturating_sub(self.entry_plan);
        let transient = self
            .transient_end
            .saturating_sub(self.entry_plan)
            .min(scope_charged);
        self.budget.refund_plan(transient);
        self.committed = true;
    }

    /// Commit the measured `persistent` byte size of the retained object(s)
    /// produced by this scope (e.g. `out.allocated_bytes()` or `out.storage_bytes()`).
    ///
    /// Callers must pass the retained object's measured size rather than
    /// hand-computed byte arithmetic over transient buffers; use
    /// [`Self::mark_transient`] + [`Self::commit`] or [`MemoryBudget::transient`]
    /// when transient preparation is separated by lifetime.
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
            let delta = self.budget.plan_committed().saturating_sub(self.entry_plan);
            self.budget.refund_plan(delta);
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
        let err = scope
            .admit_peak_and_commit(1, 50, 200, "test")
            .unwrap_err();
        drop(scope);
        assert!(
            matches!(err, VolasError::Memory(_)),
            "unexpected error: {err:?}"
        );
        assert_eq!(budget.committed(), 0);
    }

    #[test]
    fn dropped_scope_with_abandoned_admitted_plan_refunds_budget() {
        let mut budget = MemoryBudget::with_cap(Some(1024));
        {
            let mut scope = budget.scope();
            let (plan, _slot) = MaterializationPlan::single(
                "abandoned plan",
                16,
                BufferKind::RawWords { count: 16, elem_bytes: 8 },
            );
            let admitted = plan.admit(&mut scope).unwrap();
            assert_eq!(scope.committed(), 128);
            drop(admitted);
        }
        assert_eq!(
            budget.committed(),
            0,
            "dropping an uncommitted BudgetScope with an abandoned AdmittedPlan must refund its persistent charge",
        );

        charge_base(&mut budget, 32, "baseline");
        {
            let mut scope = budget.scope();
            let (plan2, _slot2) = MaterializationPlan::single(
                "abandoned scoped plan",
                8,
                BufferKind::RawWords { count: 8, elem_bytes: 8 },
            );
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
    fn admit_committed_semantics_across_scope_and_state_capacity_matrix() {
        let make_plan = || {
            MaterializationPlan::single(
                "matrix plan",
                8,
                BufferKind::RawWords { count: 8, elem_bytes: 8 },
            )
        };
        let plan_bytes = 64u128;
        let base_plan = 32u128;
        let share_cost = share_bytes::<u64>() as u128;

        // 1. Uncommitted scope (abandoned plan), without existing state_capacity (stays inline, zero extra alloc).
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

        // 2. Committed scope (finished plan), without existing state_capacity (stays inline, zero extra alloc).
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
            let mut claim = ws.claim(1, share_cost).unwrap();
            let held = claim.share(7u64).unwrap();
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
            let mut claim = ws.claim(1, share_cost).unwrap();
            let held = claim.share(9u64).unwrap();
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
}
