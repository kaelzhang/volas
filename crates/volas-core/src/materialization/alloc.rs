//! Sealed allocation token returned by [`MaterializationPlan::admit`].

use crate::error::Result;
use crate::strbuf::StrBufferBuilder;
use crate::validity::{words_for, Validity, ValidityBuilder};

use super::plan::PlanSlot;
use super::reservation_error;

/// A workspace registered in a materialization plan.
pub struct WorkspaceSlot {
    persistent: (PlanSlot, u128),
    transient: (PlanSlot, u128),
}

impl WorkspaceSlot {
    pub(super) fn new(persistent: (PlanSlot, u128), transient: (PlanSlot, u128)) -> Self {
        Self {
            persistent,
            transient,
        }
    }
}

/// Allocation ceiling for a workspace whose simultaneous buffers were admitted
/// together. A caller supplying multiple buffers must account for their overlap.
#[derive(Clone)]
pub struct AdmittedWorkspace {
    role: &'static str,
    parent_limit: u128,
    remaining: Option<u64>,
    cap_source: super::budget::CapSource,
    state_capacity: Option<super::state::StateShare<super::state::Capacity>>,
    state_budget: Option<super::state::StateShare<super::state::Capacity>>,
}

impl AdmittedWorkspace {
    #[inline]
    pub(super) fn from_budget(role: &'static str, budget: &super::MemoryBudget) -> Self {
        Self {
            role,
            parent_limit: budget.limit(),
            remaining: Some(u64::try_from(budget.remaining()).unwrap_or(u64::MAX)),
            cap_source: budget.cap_source(),
            state_capacity: None,
            state_budget: None,
        }
    }

    /// Heap storage for the workspace's shared capacity token.
    #[doc(hidden)]
    pub const fn owner_bytes() -> u128 {
        super::state::share_bytes::<super::state::Capacity>() as u128
    }

    #[inline]
    pub(super) fn parent_limit(&self) -> u128 {
        self.parent_limit
    }

    #[inline]
    pub(super) fn cap_source(&self) -> super::budget::CapSource {
        self.cap_source
    }

    pub(crate) fn capacity(&self) -> u128 {
        self.remaining.map_or(0, u128::from)
    }

    /// Derive a child [`super::MemoryBudget`] bounded by this workspace's remaining
    /// capacity after `live_bytes`, preserving the source budget's limit and cap source.
    #[doc(hidden)]
    pub fn sub_budget(&self, count: usize, live_bytes: u128) -> Result<super::MemoryBudget> {
        let remaining = self.remaining_for(count, live_bytes)?;
        Ok(super::MemoryBudget::from_derived(
            self.parent_limit,
            remaining,
            self.cap_source,
        ))
    }

    /// Checked remaining byte headroom after accounting for `live_bytes`.
    #[doc(hidden)]
    pub fn remaining_for(&self, count: usize, live_bytes: u128) -> Result<u128> {
        self.check(count, live_bytes)?;
        Ok(self.capacity() - live_bytes)
    }

    /// Build a [`crate::VolasError::Memory`] reporting this workspace's true budget
    /// limit and cap source when a spill allocation of `requested_bytes` cannot fit.
    #[doc(hidden)]
    #[cold]
    #[inline(never)]
    pub fn over_budget_for_spill(&self, role: &str, requested_bytes: u128) -> crate::VolasError {
        let budget =
            super::MemoryBudget::from_derived(self.parent_limit, self.capacity(), self.cap_source);
        let used = self.parent_limit.saturating_sub(self.capacity());
        let total = used.saturating_add(requested_bytes);
        if total > self.parent_limit {
            budget.over_limit(1, role, total)
        } else {
            budget.spill_over_budget_str(1, role)
        }
    }

    pub(super) fn state_capacity(
        &self,
        role: &'static str,
    ) -> Result<&super::state::StateShare<super::state::Capacity>> {
        self.state_capacity
            .as_ref()
            .ok_or_else(|| reservation_error(1, role))
    }

    pub(super) fn state_budget(&self) -> Option<&super::state::StateShare<super::state::Capacity>> {
        self.state_budget.as_ref()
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

    /// Pass the remaining workspace to an operation while these bytes are live.
    pub fn with_resident(&self, live_bytes: u128) -> Self {
        let remaining = self.remaining.and_then(|remaining| {
            u128::from(remaining)
                .checked_sub(live_bytes)
                .map(|bytes| bytes as u64)
        });
        Self {
            remaining,
            ..self.clone()
        }
    }

    /// Check a concurrent allocation against this workspace's admitted capacity.
    pub fn check(&self, count: usize, bytes: u128) -> Result<()> {
        let Some(remaining) = self.remaining else {
            if self.state_capacity.is_none() {
                super::MemoryBudget::from_derived(self.parent_limit, 0, self.cap_source)
                    .check_transient(count, bytes.max(1), self.role)?;
            }
            return Err(reservation_error(count, self.role));
        };
        let capacity = u128::from(remaining);
        if bytes > capacity {
            if self.state_capacity.is_none() {
                super::MemoryBudget::from_derived(self.parent_limit, capacity, self.cap_source)
                    .check_transient(count, bytes, self.role)?;
            }
            return Err(reservation_error(count, self.role));
        }
        Ok(())
    }

    /// Reserve a buffer with its sibling buffers still live in the workspace.
    pub fn reserve<T>(
        &self,
        values: &mut Vec<T>,
        additional: usize,
        live_bytes: u128,
    ) -> Result<()> {
        let count = values.len().saturating_add(additional);
        let bytes = (count.max(values.capacity()) as u128).saturating_mul(size_of::<T>() as u128);
        self.check(count, live_bytes.saturating_add(bytes))?;
        values
            .try_reserve_exact(additional)
            .map_err(|_| reservation_error(count, self.role))
    }

    /// Allocate a vector with a fallible exact reservation.
    pub fn alloc_vec<T>(&self, capacity: usize, live_bytes: u128) -> Result<Vec<T>> {
        let mut values = Vec::new();
        self.reserve(&mut values, capacity, live_bytes)?;
        Ok(values)
    }
}

#[cfg(debug_assertions)]
#[derive(Debug)]
pub(super) struct DebugSlotAudit {
    pub(super) admitted_bytes: u128,
    pub(super) used_bytes: u128,
    pub(super) consumed: bool,
    pub(super) zero_copy: bool,
}

/// Inline small-vector for debug slot auditing (`<= N` slots stay on the stack).
#[cfg(debug_assertions)]
pub(super) enum SmallSlots<const N: usize> {
    Inline {
        buf: [Option<DebugSlotAudit>; N],
        len: usize,
    },
    Heap(Vec<DebugSlotAudit>),
}

#[cfg(debug_assertions)]
impl<const N: usize> SmallSlots<N> {
    #[inline]
    pub(super) fn new() -> Self {
        Self::Inline {
            buf: [const { None }; N],
            len: 0,
        }
    }

    #[inline]
    pub(super) fn push(&mut self, item: DebugSlotAudit) -> bool {
        match self {
            Self::Inline { buf, len } if *len < N => {
                buf[*len] = Some(item);
                *len += 1;
                true
            }
            Self::Inline { buf, len } => {
                let mut vec = Vec::new();
                if vec.try_reserve(*len + 1).is_err() {
                    return false;
                }
                for slot in &mut buf[..*len] {
                    vec.push(slot.take().expect("initialized inline slot"));
                }
                vec.push(item);
                *self = Self::Heap(vec);
                true
            }
            Self::Heap(vec) => {
                if vec.try_reserve(1).is_err() {
                    return false;
                }
                vec.push(item);
                true
            }
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len,
            Self::Heap(vec) => vec.len(),
        }
    }

    #[inline]
    fn get_mut(&mut self, idx: usize) -> Option<&mut DebugSlotAudit> {
        match self {
            Self::Inline { buf, len } => {
                if idx < *len {
                    buf[idx].as_mut()
                } else {
                    None
                }
            }
            Self::Heap(vec) => vec.get_mut(idx),
        }
    }

    fn verify_all_consumed(&self, role: &'static str) {
        let check = |idx: usize, entry: &DebugSlotAudit| {
            assert!(
                entry.consumed || entry.zero_copy || entry.admitted_bytes == 0,
                "AdmittedPlan({role}): slot {idx} admitted {} bytes but was never consumed",
                entry.admitted_bytes,
            );
        };
        match self {
            Self::Inline { buf, len } => {
                for (idx, slot) in buf[..*len].iter().enumerate() {
                    if let Some(entry) = slot {
                        check(idx, entry);
                    }
                }
            }
            Self::Heap(vec) => {
                for (idx, entry) in vec.iter().enumerate() {
                    check(idx, entry);
                }
            }
        }
    }
}

/// Admitted allocation token constructed exclusively by [`MaterializationPlan::admit`].
/// Every allocation redeemed through it is fallible; debug builds additionally
/// assert that each slot's cumulative allocated bytes never exceed its admitted
/// bytes and that every non-zero-cost slot is consumed before [`Self::finish`].
///
/// **Rollback invariant:** rollback lives in the admitting [`super::BudgetScope`];
/// dropping the scope without committing refunds all plan charges with zero
/// heap allocation.
pub struct AdmittedPlan {
    role: &'static str,
    parent_limit: u128,
    cap_source: super::budget::CapSource,
    #[cfg(debug_assertions)]
    slots: SmallSlots<8>,
}

impl AdmittedPlan {
    /// Derive a sub-budget carrying this plan's real limit and cap source with
    /// `remaining` bytes of headroom.
    #[inline]
    pub(crate) fn derive_budget(&self, remaining: usize) -> super::MemoryBudget {
        super::MemoryBudget::from_derived(self.parent_limit, remaining as u128, self.cap_source)
    }

    /// Redeem a workspace for staged reuse within the admitted working set.
    pub fn workspace(&mut self, slot: WorkspaceSlot) -> Result<AdmittedWorkspace> {
        self.conditional_workspace(slot, 0)
    }

    pub(super) fn conditional_workspace(
        &mut self,
        slot: WorkspaceSlot,
        headroom: u128,
    ) -> Result<AdmittedWorkspace> {
        let ((persistent_slot, persistent), (transient_slot, transient)) =
            (slot.persistent, slot.transient);
        let capacity = u64::try_from(
            persistent
                .saturating_add(transient)
                .saturating_add(headroom),
        )
        .expect("admitted within host memory");
        let state_capacity = super::state::StateShare::try_new(
            super::state::Capacity::new(capacity, 0),
            None,
            self.role,
        )?;
        self.charge_slot(persistent_slot, persistent);
        self.charge_slot(transient_slot, transient);
        Ok(AdmittedWorkspace {
            role: self.role,
            parent_limit: self.parent_limit,
            remaining: Some(capacity),
            cap_source: self.cap_source,
            state_capacity: Some(state_capacity),
            state_budget: None,
        })
    }

    /// Account for state allocations as they materialize in this workspace.
    /// The plan bills their upper bound as transient, so persistent charges
    /// come solely from the physical state owners.
    #[doc(hidden)]
    pub fn workspace_in_state_budget(
        &mut self,
        slot: WorkspaceSlot,
        budget: &mut super::MemoryBudget,
    ) -> Result<AdmittedWorkspace> {
        let mut workspace = self.workspace(slot)?;
        workspace.state_budget = Some(budget.state_capacity(self.role)?);
        Ok(workspace)
    }

    #[inline]
    pub(super) fn new(
        role: &'static str,
        parent_limit: u128,
        cap_source: super::budget::CapSource,
        #[cfg(debug_assertions)] slots: SmallSlots<8>,
    ) -> Self {
        Self {
            role,
            parent_limit,
            cap_source,
            #[cfg(debug_assertions)]
            slots,
        }
    }

    #[inline]
    fn charge_slot(&mut self, slot: PlanSlot, actual_bytes: u128) {
        #[cfg(debug_assertions)]
        {
            let idx = slot.0 as usize;
            let len = self.slots.len();
            let entry = self.slots.get_mut(idx).unwrap_or_else(|| {
                panic!(
                    "AdmittedPlan({}): invalid PlanSlot({idx}) (len={len})",
                    self.role
                )
            });
            assert!(
                !entry.zero_copy || actual_bytes == 0,
                "AdmittedPlan({}): slot {idx} was planned as ZeroCopy but attempted to allocate {actual_bytes} bytes",
                self.role,
            );
            entry.used_bytes = entry.used_bytes.saturating_add(actual_bytes);
            entry.consumed = true;
            assert!(
                entry.used_bytes <= entry.admitted_bytes,
                "AdmittedPlan({}): slot {idx} overran budget: used {} bytes > admitted {} bytes",
                self.role,
                entry.used_bytes,
                entry.admitted_bytes,
            );
        }
        #[cfg(not(debug_assertions))]
        {
            let _ = (slot, actual_bytes);
        }
    }

    #[doc(hidden)]
    pub fn share<T>(&mut self, slot: PlanSlot, value: T) -> Result<super::state::StateShare<T>> {
        self.charge_slot(slot, super::state::share_bytes::<T>() as u128);
        super::state::StateShare::try_new(value, None, self.role)
    }

    /// Redeem a fixed-width `Vec<T>` with exact capacity `capacity`.
    #[inline]
    pub fn alloc_vec<T>(&mut self, slot: PlanSlot, capacity: usize) -> Result<Vec<T>> {
        let bytes = (capacity as u128).saturating_mul(std::mem::size_of::<T>() as u128);
        self.charge_slot(slot, bytes);
        #[cfg(test)]
        if should_fail_alloc_vec() {
            return Err(reservation_error(capacity, self.role));
        }
        let mut values = Vec::new();
        values
            .try_reserve_exact(capacity)
            .map_err(|_| reservation_error(capacity, self.role))?;
        Ok(values)
    }

    /// Redeem a `Vec<T>` filled with `count` copies of `value`.
    #[inline]
    pub fn alloc_repeat<T: Copy>(
        &mut self,
        slot: PlanSlot,
        value: T,
        count: usize,
    ) -> Result<Vec<T>> {
        let mut values = self.alloc_vec(slot, count)?;
        values.resize(count, value);
        Ok(values)
    }

    /// Redeem a single-allocation [`StrBufferBuilder`] holding `rows + spare_rows`
    /// cells and `payload_bytes + spare_bytes` UTF-8 bytes.
    pub fn alloc_str_builder(
        &mut self,
        slot: PlanSlot,
        rows: usize,
        spare_rows: usize,
        payload_bytes: usize,
        spare_bytes: usize,
    ) -> Result<StrBufferBuilder> {
        let total_rows = rows
            .checked_add(spare_rows)
            .ok_or_else(|| reservation_error(rows, self.role))?;
        let offset_entries = total_rows
            .checked_add(1)
            .ok_or_else(|| reservation_error(rows, self.role))?;
        let total_payload = payload_bytes
            .checked_add(spare_bytes)
            .ok_or_else(|| reservation_error(rows, self.role))?;
        let bytes = (offset_entries as u128)
            .saturating_mul(std::mem::size_of::<i64>() as u128)
            .saturating_add(total_payload as u128);
        self.charge_slot(slot, bytes);
        StrBufferBuilder::try_with_capacities_admitted(total_rows, total_payload)
    }

    /// Redeem an all-missing [`Validity`] bitmap for `len` cells.
    pub fn alloc_validity_all_missing(&mut self, slot: PlanSlot, len: usize) -> Result<Validity> {
        let storage = self.alloc_repeat::<u64>(slot, 0, words_for(len))?;
        Ok(Validity::from_all_missing_words(storage, len))
    }

    /// Redeem inline validity for a known warm-up prefix and a fully valid suffix.
    pub fn alloc_validity_with_missing_prefix(
        &mut self,
        slot: PlanSlot,
        len: usize,
        missing: usize,
    ) -> Result<Validity> {
        self.charge_slot(slot, 0);
        Ok(Validity::missing_prefix(len, missing))
    }

    /// Redeem a [`Validity`] bitmap built from `iter` (`true` = present) for `len` cells.
    pub fn alloc_validity_from_iter(
        &mut self,
        slot: PlanSlot,
        len: usize,
        iter: impl IntoIterator<Item = bool>,
    ) -> Result<Validity> {
        let storage = self.alloc_repeat::<u64>(slot, 0, words_for(len))?;
        Ok(Validity::from_valid_words_iter(storage, len, iter))
    }

    /// Redeem a validity bitmap whose flags arrive in consecutive batches.
    pub fn alloc_validity_builder(
        &mut self,
        slot: PlanSlot,
        len: usize,
    ) -> Result<ValidityBuilder> {
        let storage = self.alloc_repeat::<u64>(slot, 0, words_for(len))?;
        Ok(ValidityBuilder::new(storage, len))
    }

    /// Fallibly reserve `additional` elements on an existing `Vec<T>` under `slot`.
    pub fn reserve_existing<T>(
        &mut self,
        slot: PlanSlot,
        vec: &mut Vec<T>,
        additional: usize,
    ) -> Result<()> {
        let needed = vec
            .len()
            .checked_add(additional)
            .ok_or_else(|| reservation_error(additional, self.role))?;
        let charged = if needed > vec.capacity() {
            (needed as u128).saturating_mul(std::mem::size_of::<T>() as u128)
        } else {
            0
        };
        self.charge_slot(slot, charged);
        vec.try_reserve_exact(additional)
            .map_err(|_| reservation_error(additional, self.role))
    }

    /// Account for an externally-allocated buffer (e.g., `Buffer::try_reserve_from`,
    /// Arrow bitmaps, Python lists/arrays, formatted strings) against `slot`.
    #[inline]
    pub fn claim_external(&mut self, slot: PlanSlot, actual_bytes: u128) {
        self.charge_slot(slot, actual_bytes);
    }

    /// Complete execution of the plan. Debug builds assert that every
    /// non-zero-cost planned slot was consumed.
    #[inline]
    pub fn finish(self) {
        #[cfg(debug_assertions)]
        self.slots.verify_all_consumed(self.role);
    }
}

#[cfg(test)]
std::thread_local! {
    static FAIL_ALLOC_VEC_COUNTDOWN: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn should_fail_alloc_vec() -> bool {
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
