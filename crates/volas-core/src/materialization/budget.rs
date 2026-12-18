//! Shared byte accounting and rollback scopes.

use std::ops::{Deref, DerefMut};

use crate::{host_memory, Result, VolasError};

use super::ownership::PendingAdmission;
use super::state::{Capacity, StateShare};
use super::{AdmittedWorkspace, StateLock};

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
                format!("cannot reserve {count} {role}: exceeds the host's physical memory of {host} bytes"),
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

/// Shared limit for live allocations and scoped peak charges.
#[derive(Debug)]
pub struct MemoryBudget {
    limit: u128,
    cap_source: CapSource,
    state: StateLock<BudgetState>,
    admissions: Vec<PendingAdmission>,
    scope_depth: usize,
    ephemeral: bool,
}

#[derive(Debug, Default)]
struct BudgetState {
    plan_committed: u128,
    peak_committed: u128,
    refusal_count: u64,
    capacity: Option<StateShare<Capacity>>,
}

/// Rolls back newly attached cross-ledger charges if staging is abandoned.
/// A nested commit leaves its admissions subject to the enclosing scope.
#[must_use = "commit a BudgetScope to retain staged admissions"]
#[derive(Debug)]
pub struct BudgetScope<'a> {
    budget: &'a mut MemoryBudget,
    entry_plan: u128,
    entry_committed: u128,
    entry_admissions: usize,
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
            state: StateLock::default(),
            admissions: Vec::new(),
            scope_depth: 0,
            cap_source: CapSource::HostPhysical(host),
            ephemeral: false,
        }
    }

    /// Ephemeral host-bounded budget for unbudgeted convenience methods whose
    /// budget is dropped immediately on return.
    #[inline]
    pub(crate) fn ephemeral_host() -> Self {
        let mut budget = Self::host_default();
        budget.ephemeral = true;
        budget
    }

    #[inline]
    pub(crate) fn is_ephemeral(&self) -> bool {
        self.ephemeral
    }

    /// Budget capped at `min(max_bytes, host_memory())`. Never permits raising
    /// the limit above the host's physical memory.
    #[inline]
    pub fn with_cap(max_bytes: Option<u64>) -> Self {
        let host = host_memory();
        match max_bytes {
            Some(cap) if cap < host => {
                let cap_source = CapSource::ExplicitCap { cap, host };
                let capacity = StateShare::try_new_capacity(
                    Capacity::new(cap, 0, 0, 0, u128::from(cap), cap_source, true),
                    "memory budget",
                )
                .ok();
                Self {
                    limit: u128::from(cap),
                    state: StateLock::new(BudgetState {
                        plan_committed: 0,
                        peak_committed: 0,
                        refusal_count: 0,
                        capacity,
                    }),
                    admissions: Vec::new(),
                    scope_depth: 0,
                    cap_source,
                    ephemeral: false,
                }
            }
            _ => Self {
                limit: u128::from(host),
                state: StateLock::default(),
                admissions: Vec::new(),
                scope_depth: 0,
                cap_source: CapSource::HostPhysical(host),
                ephemeral: false,
            },
        }
    }

    /// Effective caller cap (`min(cap, host_memory())`).
    #[inline]
    pub fn limit(&self) -> u128 {
        self.limit
    }

    /// Snapshot of this budget's limit, live committed bytes, peak committed bytes, and refusals.
    #[inline]
    pub fn report(&self) -> MemoryReport {
        let state = self.state.lock();
        let (committed_bytes, peak_committed_bytes, refusal_count) = match &state.capacity {
            Some(capacity) => {
                let (used, peak, refusals) = capacity.get().snapshot();
                (u128::from(used), u128::from(peak), refusals)
            }
            None => (state.plan_committed, state.peak_committed, state.refusal_count),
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
        let mut state = self.state.lock();
        if let Some(capacity) = &state.capacity {
            capacity.get().reset_peak();
        } else {
            state.peak_committed = state.plan_committed;
        }
    }

    #[inline]
    pub(super) fn record_refusal(&self) {
        let mut state = self.state.lock();
        if let Some(capacity) = &state.capacity {
            capacity.get().record_refusal();
        } else {
            state.refusal_count = state.refusal_count.saturating_add(1);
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
    pub fn workspace(&self, role: &'static str) -> super::AdmittedWorkspace {
        super::AdmittedWorkspace::from_budget(role, self)
    }

    #[inline]
    pub(super) fn cap_source(&self) -> CapSource {
        self.cap_source
    }

    /// Bytes currently charged on this ledger.
    #[inline]
    pub fn committed(&self) -> u128 {
        let state = self.state.lock();
        state.capacity.as_ref().map_or(
            state.plan_committed,
            |capacity| u128::from(capacity.get().used()),
        )
    }

    #[inline]
    fn plan_committed(&self) -> u128 {
        self.state.lock().plan_committed
    }

    #[inline]
    fn refund_plan(&mut self, bytes: u128) {
        let state = self.state.get_mut();
        let bytes = bytes.min(state.plan_committed);
        if bytes == 0 {
            return;
        }
        state.plan_committed -= bytes;
        if let Some(capacity) = &state.capacity {
            capacity.get().refund(bytes as u64);
        }
    }

    #[inline]
    fn restore_plan(&mut self, bytes: u128) {
        if bytes == 0 {
            return;
        }
        let state = self.state.get_mut();
        state.plan_committed += bytes;
        if state.plan_committed > state.peak_committed {
            state.peak_committed = state.plan_committed;
        }
        if let Some(capacity) = &state.capacity {
            capacity.get().restore(bytes as u64);
        }
    }

    pub(super) fn state_capacity(&self, role: &'static str) -> Result<StateShare<Capacity>> {
        let mut state = self.state.lock();
        if let Some(capacity) = &state.capacity {
            return Ok(capacity.clone());
        }
        let capacity = StateShare::try_new_capacity(
            Capacity::new(
                self.limit as u64,
                state.plan_committed as u64,
                state.peak_committed as u64,
                state.refusal_count,
                self.limit,
                self.cap_source,
                true,
            ),
            role,
        )?;
        state.capacity = Some(capacity.clone());
        Ok(capacity)
    }

    #[doc(hidden)]
    pub fn state_bytes<T>(&self, share: &StateShare<T>) -> u128 {
        let state = self.state.lock();
        state.capacity.as_ref().map_or(0, |capacity| share.charged_bytes_on(capacity))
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
        let entry_committed = self.committed();
        let entry_admissions = self.admissions.len();
        self.scope_depth += 1;
        BudgetScope {
            budget: self,
            entry_plan,
            entry_committed,
            entry_admissions,
            transient_bytes: 0,
            committed: false,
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
            self.record_refusal();
            return Err(self.over_limit(count, role, self.committed().saturating_add(peak)));
        }
        let state = self.state.get_mut();
        if let Some(capacity) = &state.capacity {
            capacity
                .get()
                .reserve(peak as u64, persistent as u64)
                .map_err(|used| self.cap_source.over_limit(count, role, u128::from(used) + peak))?;
            state.plan_committed += persistent;
        } else {
            let total = state.plan_committed.saturating_add(peak);
            if total > self.limit {
                state.refusal_count = state.refusal_count.saturating_add(1);
                return Err(self.cap_source.over_limit(count, role, total));
            }
            if total > state.peak_committed {
                state.peak_committed = total;
            }
            state.plan_committed += persistent;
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
        self.cap_source.workspace_exhausted(count, role)
    }

    pub(super) fn over_limit(&self, count: usize, role: &str, bytes: u128) -> VolasError {
        self.cap_source.over_limit(count, role, bytes)
    }
}

impl BudgetScope<'_> {
    /// Share the ledger for the full lifetime of the workspace's allocations.
    pub fn workspace(&self, role: &'static str) -> AdmittedWorkspace {
        AdmittedWorkspace::from_budget(role, self.budget)
    }

    pub(super) fn matches_ledger(&self, capacity: &StateShare<Capacity>) -> bool {
        self.budget.state.lock().capacity.as_ref()
            .is_some_and(|ledger| ledger.identity() == capacity.identity())
    }

    pub(super) fn reserve_admission(&mut self, role: &'static str) -> Result<()> {
        self.budget.admissions.try_reserve(1).map_err(|_| super::reservation_error(1, role))
    }

    pub(super) fn record_admission(&mut self, admission: PendingAdmission) {
        self.budget.admissions.push(admission);
    }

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

    /// Net additional bytes held since this scope began, including live shared state.
    #[doc(hidden)]
    pub fn added_bytes(&self) -> u128 {
        self.budget.committed().saturating_sub(self.entry_committed)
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
    pub fn commit(self) {
        let mut scope = self;
        scope.budget.refund_plan(scope.transient_bytes);
        scope.committed = true;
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
            for admission in self.budget.admissions.drain(self.entry_admissions..).rev() {
                admission.cancel();
            }
            let current = self.budget.plan_committed();
            if current >= self.entry_plan {
                self.budget.refund_plan(current - self.entry_plan);
            } else {
                self.budget.restore_plan(self.entry_plan - current);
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
    use crate::materialization::state::{share_bytes, StateWorkspace};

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
    fn dropped_scope_refunds_uncommitted_charges() {
        let mut budget = MemoryBudget::with_cap(Some(1024));
        {
            let mut scope = budget.scope();
            scope.charge_persistent(16, 128, "abandoned charge").unwrap();
            assert_eq!(scope.committed(), 128);
        }
        assert_eq!(budget.committed(), 0, "dropping an uncommitted BudgetScope must refund its persistent charge");

        charge_base(&mut budget, 32, "baseline");
        {
            let mut scope = budget.scope();
            scope.charge_persistent(8, 64, "abandoned scoped charge").unwrap();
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
        let ws_msg = ws.over_budget_for_spill("spill").to_string();
        assert!(ws_msg.contains("memory budget of 512 bytes"), "unexpected {ws_msg:?}");
        assert!(!ws_msg.contains("513 bytes"), "must not fabricate cap+1 in {ws_msg:?}");
    }

    #[test]
    fn admit_committed_semantics_across_scope_and_state_capacity_matrix() {
        let (plan_bytes, base_plan, share_cost) = (64u128, 32u128, share_bytes::<u64>() as u128);

        // 1. Uncommitted scope, without existing state_capacity.
        {
            let mut budget = MemoryBudget::with_cap(Some(256));
            charge_base(&mut budget, base_plan, "base");
            assert_eq!(budget.committed(), base_plan);
            {
                let mut scope = budget.scope();
                scope.charge_persistent(8, plan_bytes, "matrix charge").unwrap();
                assert_eq!(scope.committed(), base_plan + plan_bytes);
            }
            assert_eq!(budget.committed(), base_plan);
        }

        // 2. Committed scope, without existing state_capacity.
        {
            let mut budget = MemoryBudget::with_cap(Some(256));
            charge_base(&mut budget, base_plan, "base");
            {
                let mut scope = budget.scope();
                scope.charge_persistent(8, plan_bytes, "matrix charge").unwrap();
                assert_eq!(scope.committed(), base_plan + plan_bytes);
                scope.commit();
            }
            assert_eq!(budget.committed(), base_plan + plan_bytes);
        }

        // 3. Uncommitted scope, with existing state_capacity (and live StateShare).
        {
            let mut budget = MemoryBudget::with_cap(Some(512));
            charge_base(&mut budget, base_plan, "base");
            let mut ws = StateWorkspace::admit("state", 0, share_cost, &mut budget).unwrap();
            let held = ws.claim(1, share_cost).unwrap().share(7u64).unwrap();
            let base = base_plan + share_cost;
            assert_eq!(budget.committed(), base);
            {
                let mut scope = budget.scope();
                scope.charge_persistent(8, plan_bytes, "matrix charge").unwrap();
                assert_eq!(scope.committed(), base + plan_bytes);
            }
            assert_eq!(budget.committed(), base);
            drop(held);
            assert_eq!(budget.committed(), base_plan);
        }

        // 4. Committed scope, with existing state_capacity (and live StateShare).
        {
            let mut budget = MemoryBudget::with_cap(Some(512));
            charge_base(&mut budget, base_plan, "base");
            let mut ws = StateWorkspace::admit("state", 0, share_cost, &mut budget).unwrap();
            let held = ws.claim(1, share_cost).unwrap().share(9u64).unwrap();
            let base = base_plan + share_cost;
            assert_eq!(budget.committed(), base);
            {
                let mut scope = budget.scope();
                scope.charge_persistent(8, plan_bytes, "matrix charge").unwrap();
                assert_eq!(scope.committed(), base + plan_bytes);
                scope.commit();
            }
            assert_eq!(budget.committed(), base + plan_bytes);
            drop(held);
            assert_eq!(budget.committed(), base_plan + plan_bytes);
        }
    }
}
