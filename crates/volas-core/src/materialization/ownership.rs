//! Reservations fund a physical allocation before it is made. The owner keeps
//! its debit alive for as long as the backing storage can be used.

use std::alloc::Layout;
use std::sync::{Arc, OnceLock};

use volas_numeric::{SpillAccount, SpillExhausted};

use crate::{AdmittedValidityBuilder, Buffer, Element, Result, VolasError};

use super::budget::CapSource;
use super::state::{Capacity, StateShare};
use super::{
    capacity_overflow, growth_target, reservation_error, AdmittedArc, AdmittedWorkspace,
    BudgetScope, StateLock,
};

/// Pending funding for one allocation. Dropping it cancels the reservation.
#[derive(Debug)]
#[must_use]
pub struct MemoryReservation {
    debit: Option<Debit>,
    reserved: u128,
    count: usize,
    role: &'static str,
}

/// The debit stays with the physical backing store, including through views.
#[must_use]
pub struct AllocationOwner {
    original: Option<StateShare<Capacity>>,
    bytes: u64,
    role: &'static str,
    admitted: OnceLock<StateShare<Admissions>>,
}

impl std::fmt::Debug for AllocationOwner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AllocationOwner")
            .field("bytes", &self.bytes)
            .field("role", &self.role)
            .field("has_original", &self.original.is_some())
            .field("has_admitted", &self.admitted.get().is_some())
            .finish()
    }
}

/// Storage with a debit for its current capacity.
#[derive(Debug)]
pub struct AdmittedVec<T> {
    // Drop the contents and allocation before releasing their debit.
    values: Vec<T>,
    owner: AllocationOwner,
}

/// Splittable pre-funded allocation batch backed by a single atomic `Capacity`
/// reservation. Every `take_*` method checks `needed <= remaining` fail-closed;
/// dropping the batch refunds any unused remainder to `Capacity`.
#[derive(Debug)]
#[must_use]
pub struct AdmittedBatch {
    debit: Option<Debit>,
    remaining: u128,
    cap_source: CapSource,
}

#[derive(Debug)]
struct Debit {
    capacity: Option<StateShare<Capacity>>,
    bytes: u64,
}

impl Debit {
    fn reserve(
        capacity: &StateShare<Capacity>,
        count: usize,
        bytes: u128,
        role: &'static str,
    ) -> Result<Self> {
        let ledger = capacity.get();
        let refused = |used| ledger.over_budget_error(count, role, used, bytes);
        let Ok(bytes) = u64::try_from(bytes) else {
            ledger.record_refusal();
            return Err(refused(ledger.used()));
        };
        ledger.reserve(bytes, bytes).map_err(refused)?;
        Ok(Self {
            capacity: Some(capacity.clone()),
            bytes,
        })
    }

    fn capacity(&self) -> &StateShare<Capacity> {
        self.capacity.as_ref().expect("active debit holds capacity")
    }

    fn refund_unused(&mut self, actual: u64) {
        if let Some(cap) = &self.capacity {
            cap.get().refund(self.bytes - actual);
        }
        self.bytes = actual;
    }

    fn into_capacity(mut self) -> StateShare<Capacity> {
        self.bytes = 0;
        self.capacity.take().expect("active debit holds capacity")
    }
}

impl Drop for Debit {
    fn drop(&mut self) {
        if let Some(cap) = &self.capacity {
            cap.get().refund(self.bytes);
        }
    }
}

impl AdmittedWorkspace {
    /// Acquire funding for the allocation's full capacity bound.
    pub fn reserve(&self, count: usize, upper_bytes: u128) -> Result<MemoryReservation> {
        match &self.ledger {
            super::alloc::WorkspaceLedger::Shared(capacity) => {
                let debit = Debit::reserve(capacity, count, upper_bytes, self.role)?;
                Ok(MemoryReservation {
                    debit: Some(debit),
                    reserved: upper_bytes,
                    count,
                    role: self.role,
                })
            }
            super::alloc::WorkspaceLedger::Ephemeral { limit } => {
                if upper_bytes > *limit {
                    return Err(self.cap_source().over_limit(count, self.role, upper_bytes));
                }
                Ok(MemoryReservation {
                    debit: None,
                    reserved: upper_bytes,
                    count,
                    role: self.role,
                })
            }
        }
    }

    /// Atomically reserve `peak_bytes` once on `Capacity` and return a
    /// splittable [`AdmittedBatch`] that carves individual allocations without
    /// exceeding the reserved peak.
    pub fn admit_batch(&self, count: usize, peak_bytes: u128) -> Result<AdmittedBatch> {
        match &self.ledger {
            super::alloc::WorkspaceLedger::Shared(capacity) => {
                let debit = Debit::reserve(capacity, count, peak_bytes, self.role)?;
                Ok(AdmittedBatch {
                    debit: Some(debit),
                    remaining: peak_bytes,
                    cap_source: self.cap_source(),
                })
            }
            super::alloc::WorkspaceLedger::Ephemeral { limit } => {
                if peak_bytes > *limit {
                    return Err(self.cap_source().over_limit(count, self.role, peak_bytes));
                }
                Ok(AdmittedBatch {
                    debit: None,
                    remaining: peak_bytes,
                    cap_source: self.cap_source(),
                })
            }
        }
    }

    /// Allocate a vector with a checked exact capacity request.
    pub fn vec<T>(&self, capacity: usize) -> Result<AdmittedVec<T>> {
        let bytes = checked_vec_bytes::<T>(capacity, self.role)?;
        let reservation = self.reserve(capacity, bytes)?;
        let mut values = Vec::new();
        #[cfg(test)]
        if bytes != 0 && super::alloc::should_fail_alloc_vec() {
            return Err(reservation_error(capacity, self.role));
        }
        values
            .try_reserve_exact(capacity)
            .map_err(|_| reservation_error(capacity, self.role))?;
        // Global's exact vector request covers the entire usable capacity.
        // Measure and validate while both the allocation and reservation are local.
        let actual = checked_vec_bytes::<T>(values.capacity(), self.role)?;
        let owner = reservation.into_owner(actual)?;
        Ok(AdmittedVec { values, owner })
    }

    /// Reserve `upper_bytes` before running an external runtime allocation
    /// (CPython / NumPy / Arrow C-Data / DLPack), then settle to the actual
    /// allocated bytes and bind the returned object to its [`AllocationOwner`].
    pub fn admit_external<T, E>(
        &self,
        count: usize,
        upper_bytes: u128,
        alloc: impl FnOnce() -> std::result::Result<(T, u128), E>,
        map_err: impl FnOnce(VolasError) -> E,
    ) -> std::result::Result<(T, AllocationOwner), E> {
        let reservation = match self.reserve(count, upper_bytes) {
            Ok(reservation) => reservation,
            Err(error) => return Err(map_err(error)),
        };
        let (value, actual_bytes) = alloc()?;
        match reservation.into_owner(actual_bytes) {
            Ok(owner) => Ok((value, owner)),
            Err(error) => {
                drop(value);
                Err(map_err(error))
            }
        }
    }

    /// Charge Numeric's live spill allocations to this workspace's ledger.
    pub fn admit_wide_spill(&self) -> Result<volas_numeric::SpillBudget> {
        if let super::alloc::WorkspaceLedger::Ephemeral { limit } = &self.ledger {
            return Ok(volas_numeric::SpillBudget::new(*limit));
        }
        let capacity = self.state_capacity(self.role)?;
        let header_bytes = LEDGER_SPILL_HEADER_BYTES;
        let account = capacity.get().try_cached_spill(|| {
            let _header = self.reserve(1, header_bytes)?.into_owner(header_bytes)?;
            Ok(Arc::new(LedgerSpill {
                capacity: capacity.clone(),
                _header,
            }))
        })?;
        Ok(volas_numeric::SpillBudget::with_account(account))
    }
}

impl AdmittedBatch {
    /// Unused bytes remaining in this batch.
    #[inline]
    pub fn remaining(&self) -> u128 {
        self.remaining
    }

    /// Refund `bytes` (clamped to `self.remaining`) back to `Capacity` immediately.
    /// Used by `map_columns_with_preflight` to hand off one column's pre-reserved
    /// share right before an opaque `apply(&mut MemoryBudget)` closure runs.
    pub fn release(&mut self, bytes: u128) {
        let released = bytes.min(self.remaining);
        if released == 0 {
            return;
        }
        self.remaining -= released;
        if let Some(debit) = &mut self.debit {
            let released_u64 = u64::try_from(released).expect("debit bytes fit in u64");
            debit.refund_unused(debit.bytes - released_u64);
        }
    }

    /// Atomically reserve `extra_bytes` from the same `Capacity` into this batch.
    /// Leaves the batch unchanged and records a refusal on error.
    pub fn reserve_more(
        &mut self,
        count: usize,
        extra_bytes: u128,
        role: &'static str,
    ) -> Result<()> {
        if extra_bytes == 0 {
            return Ok(());
        }
        match &mut self.debit {
            Some(debit) => {
                let ledger = debit.capacity().get();
                let refused = |used| ledger.over_budget_error(count, role, used, extra_bytes);
                let Ok(extra_u64) = u64::try_from(extra_bytes) else {
                    ledger.record_refusal();
                    return Err(refused(ledger.used()));
                };
                ledger.reserve(extra_u64, extra_u64).map_err(refused)?;
                debit.bytes = debit.bytes.saturating_add(extra_u64);
                self.remaining = self.remaining.saturating_add(extra_bytes);
                Ok(())
            }
            None => {
                let total = self.remaining.saturating_add(extra_bytes);
                let limit = match self.cap_source {
                    CapSource::HostPhysical(host) => u128::from(host),
                    CapSource::ExplicitCap { cap, .. } => u128::from(cap),
                };
                if total > limit {
                    return Err(self.cap_source.over_limit(count, role, total));
                }
                self.remaining = total;
                Ok(())
            }
        }
    }

    #[inline]
    fn check_remaining(&self, count: usize, needed: u128, role: &'static str) -> Result<()> {
        if needed > self.remaining {
            if let Some(debit) = &self.debit {
                debit.capacity().get().record_refusal();
            }
            return Err(self.cap_source.workspace_exhausted(count, role));
        }
        Ok(())
    }

    pub(crate) fn carve_owner(
        &mut self,
        count: usize,
        bytes: u128,
        role: &'static str,
    ) -> Result<AllocationOwner> {
        self.check_remaining(count, bytes, role)?;
        let bytes_u64 = u64::try_from(bytes).map_err(|_| capacity_overflow(role))?;
        self.remaining -= bytes;
        let original = match &mut self.debit {
            Some(debit) => {
                debit.bytes -= bytes_u64;
                if bytes_u64 == 0 {
                    None
                } else {
                    Some(debit.capacity().clone())
                }
            }
            None => None,
        };
        Ok(AllocationOwner::new(original, bytes_u64, role))
    }

    /// Carve and fallibly allocate an `AdmittedVec<T>` of exact capacity `cap`.
    pub fn take_vec<T>(&mut self, cap: usize, role: &'static str) -> Result<AdmittedVec<T>> {
        let bytes = checked_vec_bytes::<T>(cap, role)?;
        self.check_remaining(cap, bytes, role)?;
        let mut values = Vec::new();
        #[cfg(test)]
        if bytes != 0 && super::alloc::should_fail_alloc_vec() {
            return Err(reservation_error(cap, role));
        }
        values
            .try_reserve_exact(cap)
            .map_err(|_| reservation_error(cap, role))?;
        let actual = checked_vec_bytes::<T>(values.capacity(), role)?;
        let owner = self.carve_owner(cap, actual, role)?;
        Ok(AdmittedVec { values, owner })
    }

    /// Carve and fallibly allocate an `AdmittedString` of exact capacity `cap`.
    pub fn take_string(&mut self, cap: usize, role: &'static str) -> Result<super::AdmittedString> {
        if cap > isize::MAX as usize {
            return Err(capacity_overflow(role));
        }
        let bytes = cap as u128;
        self.check_remaining(cap, bytes, role)?;
        let mut value = String::new();
        value
            .try_reserve_exact(cap)
            .map_err(|_| reservation_error(cap, role))?;
        let actual = value.capacity() as u128;
        let owner = self.carve_owner(cap, actual, role)?;
        Ok(super::AdmittedString::from_parts(value, owner))
    }

    /// Publish an `AdmittedVec<T>` as a `Buffer<T>`, carving
    /// `Buffer::<T>::VEC_OWNER_BYTES` from `self.remaining`.
    pub fn take_buffer<T: Element>(&mut self, values: AdmittedVec<T>) -> Result<Buffer<T>> {
        Buffer::from_admitted_in_batch(values, self)
    }

    /// Create a lazy validity builder funded from this batch (carving
    /// `validity_bytes(len)` on demand if a packed bitmap is materialized).
    pub fn take_validity(&mut self, len: usize) -> Result<AdmittedValidityBuilder<'_>> {
        AdmittedValidityBuilder::from_batch(len, self)
    }

    /// Carve and fallibly allocate an `AdmittedArc<T>` from `self.remaining`.
    pub fn take_arc<T>(&mut self, value: T, role: &'static str) -> Result<AdmittedArc<T>> {
        let bytes = AdmittedArc::<T>::allocation_bytes();
        let owner = self.carve_owner(1, bytes, role)?;
        AdmittedArc::from_parts(value, owner, role)
    }

    /// Drop `scratch` and transfer its freed debit directly back into
    /// `self.remaining` without releasing it to `Capacity`.
    pub fn reclaim_scratch<T>(&mut self, scratch: AdmittedVec<T>) {
        let (values, mut owner) = scratch.into_parts();
        // Release the physical buffer before reclaiming its debit.
        drop(values);
        let reclaimed = owner.bytes;
        if reclaimed == 0 {
            return;
        }
        match (&mut self.debit, &owner.original) {
            (Some(debit), Some(owner_cap))
                if debit
                    .capacity
                    .as_ref()
                    .is_some_and(|c| c.identity() == owner_cap.identity()) =>
            {
                owner.original = None;
                owner.bytes = 0;
                debit.bytes = debit.bytes.saturating_add(reclaimed);
                self.remaining = self.remaining.saturating_add(u128::from(reclaimed));
            }
            (None, None) => {
                self.remaining = self.remaining.saturating_add(u128::from(reclaimed));
            }
            _ => {
                drop(owner);
            }
        }
    }
}

impl MemoryReservation {
    /// Consume a funded reservation for a newly created physical allocation
    /// whose drop unconditionally releases its debit (no pre-existing view
    /// shares it). Validates `actual_bytes <= reserved` and refunds unused
    /// bytes in every build.
    pub fn into_owner(self, actual_bytes: u128) -> Result<AllocationOwner> {
        let (debit, bytes, role) = self.into_debit(actual_bytes)?;
        Ok(AllocationOwner::new(
            debit.map(Debit::into_capacity),
            bytes,
            role,
        ))
    }

    /// Transfer a funded reservation to a physical owner during staging.
    pub fn publish_from_scope(
        self,
        scope: &mut BudgetScope<'_>,
        actual_bytes: u128,
    ) -> Result<AllocationOwner> {
        let Some(ref debit) = self.debit else {
            let (_, bytes, role) = self.into_debit(actual_bytes)?;
            return Ok(AllocationOwner::new(None, bytes, role));
        };
        if !scope.matches_ledger(debit.capacity()) {
            return Err(super::state::state_protocol_error(
                self.role,
                "reservation belongs to a different ledger",
            ));
        }
        let (debit, bytes, role) = self.into_debit(actual_bytes)?;
        let owner = AllocationOwner::new(None, bytes, role);
        if let Some(debit) = debit {
            if debit.bytes != 0 {
                // The allocation may be newly constructed or already visible in
                // a live input. Cancellation must undo its provisional debit in
                // both cases, even if a view still owns the backing store.
                owner.attach(scope, debit)?;
            }
        }
        Ok(owner)
    }

    fn into_debit(mut self, actual_bytes: u128) -> Result<(Option<Debit>, u64, &'static str)> {
        if actual_bytes > self.reserved {
            return Err(VolasError::memory_failure(
                format!(
                    "cannot publish {} {}: allocation used {actual_bytes} bytes, {} bytes were funded",
                    self.count, self.role, self.reserved,
                ),
                false,
                self.reserved,
                actual_bytes,
            ));
        }
        let bytes = u64::try_from(actual_bytes).map_err(|_| capacity_overflow(self.role))?;
        if let Some(debit) = &mut self.debit {
            debit.refund_unused(bytes);
        }
        Ok((self.debit, bytes, self.role))
    }
}

impl AllocationOwner {
    #[inline]
    fn new(original: Option<StateShare<Capacity>>, bytes: u64, role: &'static str) -> Self {
        Self {
            original,
            bytes,
            role,
            admitted: OnceLock::new(),
        }
    }

    #[inline]
    pub(crate) fn untracked(role: &'static str) -> Self {
        Self::new(None, 0, role)
    }

    #[inline]
    pub(crate) fn untracked_with_bytes(bytes: u128, role: &'static str) -> Self {
        let bytes = u64::try_from(bytes).expect("static owner bytes fit in u64");
        Self::new(None, bytes, role)
    }

    #[inline]
    pub(crate) fn is_tracked(&self) -> bool {
        self.original.is_some() || self.admitted.get().is_some()
    }

    #[doc(hidden)]
    #[inline]
    pub fn shares_workspace(&self, ws: &AdmittedWorkspace) -> bool {
        let Ok(ws_cap) = ws.state_capacity(self.role) else {
            return false;
        };
        let ws_id = ws_cap.identity();
        if self
            .original
            .as_ref()
            .is_some_and(|cap| cap.identity() == ws_id)
        {
            return true;
        }
        if let Some(existing) = self.admitted.get() {
            return existing
                .charges
                .lock()
                .iter()
                .any(|d| d.capacity().identity() == ws_id);
        }
        false
    }

    /// Attach this same storage to the serving ledger. The original charge
    /// continues to follow the backing store, including through old views.
    pub fn admit_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        if self.bytes == 0
            || scope.is_ephemeral()
            || self
                .original
                .as_ref()
                .is_some_and(|capacity| scope.matches_ledger(capacity))
        {
            return Ok(());
        }

        let capacity = scope.state_capacity(self.role)?;
        self.attach_charge(scope, capacity.identity(), self.role, || {
            Debit::reserve(&capacity, 1, u128::from(self.bytes), self.role)
        })
    }

    /// Admit either this owner's recorded charge or, when untracked (`bytes == 0`),
    /// an explicit `bytes` charge for the underlying storage.
    pub(crate) fn admit_bytes_in(
        &self,
        scope: &mut BudgetScope<'_>,
        count: usize,
        bytes: u128,
        role: &'static str,
    ) -> Result<()> {
        if self.bytes != 0 {
            return self.admit_in(scope);
        }
        if bytes == 0 || scope.is_ephemeral() {
            return Ok(());
        }
        let capacity = scope.state_capacity(role)?;
        self.attach_charge(scope, capacity.identity(), role, || {
            Debit::reserve(&capacity, count, bytes, role)
        })
    }

    fn attach(&self, scope: &mut BudgetScope<'_>, debit: Debit) -> Result<()> {
        self.attach_charge(scope, debit.capacity().identity(), self.role, || Ok(debit))
    }

    fn get_or_init_admissions(&self, role: &'static str) -> Result<StateShare<Admissions>> {
        if let Some(existing) = self.admitted.get() {
            return Ok(existing.clone());
        }
        let fresh = StateShare::try_new(Admissions::default(), role)?;
        match self.admitted.set(fresh.clone()) {
            Ok(()) => Ok(fresh),
            Err(_) => Ok(self
                .admitted
                .get()
                .expect("admitted initialized by racing thread")
                .clone()),
        }
    }

    fn attach_charge(
        &self,
        scope: &mut BudgetScope<'_>,
        ledger_id: usize,
        role: &'static str,
        debit: impl FnOnce() -> Result<Debit>,
    ) -> Result<()> {
        if let Some(existing) = self.admitted.get() {
            if existing
                .charges
                .lock()
                .iter()
                .any(|d| d.capacity().identity() == ledger_id)
            {
                return Ok(());
            }
        }
        let debit = debit()?;
        let admissions = self.get_or_init_admissions(role)?;
        let mut charges = admissions.get().charges.lock();
        if charges
            .iter()
            .any(|d| d.capacity().identity() == ledger_id)
        {
            return Ok(());
        }
        scope.reserve_admission(role)?;
        charges
            .try_reserve(1)
            .map_err(|_| reservation_error(1, role))?;
        charges.push(debit);
        scope.record_admission(PendingAdmission {
            admissions: admissions.clone(),
            ledger_id,
        });
        Ok(())
    }

    pub fn bytes(&self) -> u128 {
        u128::from(self.bytes)
    }
}

impl Drop for AllocationOwner {
    fn drop(&mut self) {
        if let Some(capacity) = &self.original {
            capacity.get().refund(self.bytes);
        }
        // A scope may hold an undo record longer than the physical allocation.
        // Release the charges now; that record then has nothing to cancel.
        if let Some(admissions) = self.admitted.get() {
            *admissions.get().charges.lock() = Vec::new();
        }
    }
}

#[derive(Debug, Default)]
struct Admissions {
    charges: StateLock<Vec<Debit>>,
}

#[derive(Debug)]
pub(super) struct PendingAdmission {
    admissions: StateShare<Admissions>,
    ledger_id: usize,
}

impl PendingAdmission {
    pub(super) fn cancel(self) {
        let mut charges = self.admissions.get().charges.lock();
        if let Some(index) = charges
            .iter()
            .position(|debit| debit.capacity().identity() == self.ledger_id)
        {
            charges.swap_remove(index);
        }
        if charges.is_empty() {
            *charges = Vec::new();
        }
    }
}

struct LedgerSpill {
    capacity: StateShare<Capacity>,
    _header: AllocationOwner,
}

pub(super) const LEDGER_SPILL_HEADER_BYTES: u128 =
    (std::mem::size_of::<LedgerSpill>() + 2 * std::mem::size_of::<usize>()) as u128;

impl SpillAccount for LedgerSpill {
    fn try_acquire(&self, bytes: u128) -> std::result::Result<(), SpillExhausted> {
        let Ok(bytes) = u64::try_from(bytes) else {
            self.capacity.get().record_refusal();
            return Err(SpillExhausted);
        };
        self.capacity
            .get()
            .reserve(bytes, bytes)
            .map_err(|_| SpillExhausted)
    }

    fn release(&self, bytes: u128) {
        let bytes = u64::try_from(bytes).expect("spill only releases acquired bytes");
        self.capacity.get().refund(bytes);
    }
}

impl<T> AdmittedVec<T> {
    pub(crate) fn from_parts(values: Vec<T>, owner: AllocationOwner) -> Self {
        Self { values, owner }
    }

    pub fn as_slice(&self) -> &[T] {
        &self.values
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.values
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.values.capacity()
    }

    pub fn try_reserve_exact(
        &mut self,
        additional: usize,
        workspace: &AdmittedWorkspace,
    ) -> Result<()> {
        let needed = self
            .len()
            .checked_add(additional)
            .ok_or_else(|| capacity_overflow(workspace.role))?;
        if needed > self.capacity() {
            self.replace(needed, workspace)?;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn push_reserved(&mut self, value: T) {
        debug_assert!(self.values.len() < self.values.capacity());
        self.values.push(value);
    }

    pub fn try_push(&mut self, value: T, workspace: &AdmittedWorkspace) -> Result<()> {
        if self.len() == self.capacity() {
            let needed = self
                .len()
                .checked_add(1)
                .ok_or_else(|| capacity_overflow(workspace.role))?;
            let target = growth_target(self.capacity(), needed, size_of::<T>(), workspace);
            self.replace(target, workspace)?;
        }
        self.values.push(value);
        Ok(())
    }

    pub fn try_extend_from_slice(
        &mut self,
        values: &[T],
        workspace: &AdmittedWorkspace,
    ) -> Result<()>
    where
        T: Copy,
    {
        let needed = self
            .len()
            .checked_add(values.len())
            .ok_or_else(|| capacity_overflow(workspace.role))?;
        if needed > self.capacity() {
            let target = growth_target(self.capacity(), needed, size_of::<T>(), workspace);
            self.replace(target, workspace)?;
        }
        self.values.extend_from_slice(values);
        Ok(())
    }

    pub(crate) fn resize_within_capacity(&mut self, len: usize, value: T)
    where
        T: Clone,
    {
        debug_assert!(len <= self.values.capacity());
        self.values.resize(len, value);
    }

    pub fn into_parts(self) -> (Vec<T>, AllocationOwner) {
        (self.values, self.owner)
    }

    fn replace(&mut self, capacity: usize, workspace: &AdmittedWorkspace) -> Result<()> {
        let mut replacement = workspace.vec(capacity)?;
        replacement.values.append(&mut self.values);
        *self = replacement;
        Ok(())
    }
}

fn checked_vec_bytes<T>(capacity: usize, role: &str) -> Result<u128> {
    Layout::array::<T>(capacity)
        .map(|layout| layout.size() as u128)
        .map_err(|_| capacity_overflow(role))
}
