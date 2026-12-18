//! Reservations fund a physical allocation before it is made. The owner keeps
//! its debit alive for as long as the backing storage can be used.

use std::alloc::Layout;
use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::Arc;

use volas_numeric::{SpillAccount, SpillExhausted};

use crate::{Result, VolasError};

use super::state::{Capacity, SharedBlock, StateShare};
use super::{capacity_overflow, reservation_error, AdmittedWorkspace, BudgetScope, StateLock};

const OWNER_BYTES_BITS: u32 = 48;
const OWNER_BYTES_MASK: u64 = (1u64 << OWNER_BYTES_BITS) - 1;

#[derive(Clone, Copy)]
struct StaticRolePtr(*const u8);

// SAFETY: always constructed from a `&'static str` byte pointer.
unsafe impl Send for StaticRolePtr {}
unsafe impl Sync for StaticRolePtr {}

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
    /// Low 48 bits hold the charged byte count; high 16 bits hold `role.len()`.
    bytes_and_role_len: u64,
    role_ptr: StaticRolePtr,
    admitted: AtomicPtr<SharedBlock<Admissions>>,
}

const _: () = assert!(std::mem::size_of::<AllocationOwner>() == 32);

impl std::fmt::Debug for AllocationOwner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AllocationOwner")
            .field("bytes", &self.bytes_u64())
            .field("role", &self.role())
            .field("has_original", &self.original.is_some())
            .field("has_admitted", &(!self.admitted.load(Ordering::Relaxed).is_null()))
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

#[derive(Debug)]
struct Debit {
    capacity: StateShare<Capacity>,
    bytes: u64,
}

impl Debit {
    fn reserve(capacity: &StateShare<Capacity>, count: usize, bytes: u128, role: &'static str) -> Result<Self> {
        let ledger = capacity.get();
        let refused = |used| ledger.over_budget_error(count, role, used, bytes);
        let Ok(bytes) = u64::try_from(bytes) else {
            ledger.record_refusal();
            return Err(refused(ledger.used()));
        };
        ledger.reserve(bytes, bytes).map_err(refused)?;
        Ok(Self { capacity: capacity.clone(), bytes })
    }

    fn refund_unused(&mut self, actual: u64) {
        self.capacity.get().refund(self.bytes - actual);
        self.bytes = actual;
    }
    fn into_capacity(self) -> StateShare<Capacity> {
        // SAFETY: transferring the debit's responsibility to `AllocationOwner` without refunding.
        let capacity = unsafe { ptr::read(&self.capacity) };
        std::mem::forget(self);
        capacity
    }
}

impl Drop for Debit {
    fn drop(&mut self) {
        self.capacity.get().refund(self.bytes);
    }
}

impl AdmittedWorkspace {
    /// Acquire funding for the allocation's full capacity bound.
    pub fn reserve(&self, count: usize, upper_bytes: u128) -> Result<MemoryReservation> {
        match &self.ledger {
            super::alloc::WorkspaceLedger::Shared(Some(capacity)) => {
                let debit = Debit::reserve(capacity, count, upper_bytes, self.role)?;
                Ok(MemoryReservation {
                    debit: Some(debit),
                    reserved: upper_bytes,
                    count,
                    role: self.role,
                })
            }
            super::alloc::WorkspaceLedger::Shared(None) => Err(reservation_error(count, self.role)),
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

    /// Allocate a vector with a checked exact capacity request.
    pub fn vec<T>(&self, capacity: usize) -> Result<AdmittedVec<T>> {
        let bytes = vec_bytes::<T>(capacity, self.role)?;
        let reservation = self.reserve(capacity, bytes)?;
        let mut values = Vec::new();
        #[cfg(test)]
        if bytes != 0 && super::alloc::should_fail_alloc_vec() {
            return Err(reservation_error(capacity, self.role));
        }
        values.try_reserve_exact(capacity).map_err(|_| reservation_error(capacity, self.role))?;
        // Global's exact vector request covers the entire usable capacity.
        // Measure and validate while both the allocation and reservation are local.
        let actual = vec_bytes::<T>(values.capacity(), self.role)?;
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
        let header_bytes = (std::mem::size_of::<LedgerSpill>()
            + 2 * std::mem::size_of::<usize>()) as u128;
        let account = capacity.get().try_cached_spill(|| {
            let _header = self.reserve(1, header_bytes)?.into_owner(header_bytes)?;
            Ok(Arc::new(LedgerSpill { capacity: capacity.clone(), _header }))
        })?;
        Ok(volas_numeric::SpillBudget::with_account(account))
    }
}

impl MemoryReservation {
    /// Consume a funded reservation for a newly created physical allocation
    /// whose drop unconditionally releases its debit (no pre-existing view
    /// shares it). Validates `actual_bytes <= reserved` and refunds unused
    /// bytes in every build.
    pub fn into_owner(self, actual_bytes: u128) -> Result<AllocationOwner> {
        let (debit, bytes, role) = self.into_debit(actual_bytes)?;
        Ok(AllocationOwner::new(debit.map(Debit::into_capacity), bytes, role))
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
        if !scope.matches_ledger(&debit.capacity) {
            return Err(super::state::state_protocol_error(self.role, "reservation belongs to a different ledger"));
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
        let bytes = u64::try_from(actual_bytes)
            .ok()
            .filter(|&bytes| bytes <= OWNER_BYTES_MASK)
            .ok_or_else(|| capacity_overflow(self.role))?;
        if let Some(debit) = &mut self.debit {
            debit.refund_unused(bytes);
        }
        Ok((self.debit, bytes, self.role))
    }
}

impl AllocationOwner {
    #[inline]
    fn new(original: Option<StateShare<Capacity>>, bytes: u64, role: &'static str) -> Self {
        debug_assert!(bytes <= OWNER_BYTES_MASK);
        let role_len = u16::try_from(role.len()).expect("static allocation role exceeds u16::MAX bytes");
        Self {
            original,
            bytes_and_role_len: (u64::from(role_len) << OWNER_BYTES_BITS) | (bytes & OWNER_BYTES_MASK),
            role_ptr: StaticRolePtr(role.as_ptr()),
            admitted: AtomicPtr::new(ptr::null_mut()),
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
    fn bytes_u64(&self) -> u64 {
        self.bytes_and_role_len & OWNER_BYTES_MASK
    }

    #[inline]
    fn role(&self) -> &'static str {
        let len = (self.bytes_and_role_len >> OWNER_BYTES_BITS) as usize;
        // SAFETY: `role_ptr` and `len` came from a valid `&'static str`.
        unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(self.role_ptr.0, len)) }
    }

    #[inline]
    pub(crate) fn is_tracked(&self) -> bool {
        self.original.is_some() || !self.admitted.load(Ordering::Acquire).is_null()
    }

    #[doc(hidden)]
    #[inline]
    pub fn shares_workspace(&self, ws: &AdmittedWorkspace) -> bool {
        let Ok(ws_cap) = ws.state_capacity(self.role()) else {
            return false;
        };
        let ws_id = ws_cap.identity();
        if self.original.as_ref().is_some_and(|cap| cap.identity() == ws_id) {
            return true;
        }
        let ptr = self.admitted.load(Ordering::Acquire);
        if !ptr.is_null() {
            // SAFETY: non-null `admitted` stays live until `self` drops.
            let existing = unsafe { StateShare::borrow_raw(ptr) };
            return existing.charges.lock().iter().any(|d| d.capacity.identity() == ws_id);
        }
        false
    }

    /// Attach this same storage to the serving ledger. The original charge
    /// continues to follow the backing store, including through old views.
    pub fn admit_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        let bytes = self.bytes_u64();
        if bytes == 0
            || self.original.as_ref().is_some_and(|capacity| scope.matches_ledger(capacity))
        {
            return Ok(());
        }

        let role = self.role();
        let capacity = scope.state_capacity(role)?;
        self.attach_charge(scope, capacity.identity(), role, || {
            Debit::reserve(&capacity, 1, u128::from(bytes), role)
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
        if self.bytes_u64() != 0 {
            return self.admit_in(scope);
        }
        if bytes == 0 {
            return Ok(());
        }
        let capacity = scope.state_capacity(role)?;
        self.attach_charge(scope, capacity.identity(), role, || {
            Debit::reserve(&capacity, count, bytes, role)
        })
    }

    fn attach(&self, scope: &mut BudgetScope<'_>, debit: Debit) -> Result<()> {
        let role = self.role();
        self.attach_charge(scope, debit.capacity.identity(), role, || Ok(debit))
    }

    fn get_or_init_admissions(&self, role: &'static str) -> Result<StateShare<Admissions>> {
        let ptr = self.admitted.load(Ordering::Acquire);
        if !ptr.is_null() {
            // SAFETY: non-null `admitted` holds an owned `StateShare<Admissions>` until `Drop`.
            return Ok(unsafe { StateShare::clone_raw(ptr) });
        }
        let fresh = StateShare::try_new(Admissions::default(), None, role)?;
        let raw = fresh.clone().into_raw();
        match self.admitted.compare_exchange(
            ptr::null_mut(),
            raw,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => Ok(fresh),
            Err(existing) => {
                // SAFETY: CAS failed so we still own `raw`; `existing` is owned by `self.admitted`.
                unsafe { drop(StateShare::from_raw(raw)) };
                Ok(unsafe { StateShare::clone_raw(existing) })
            }
        }
    }

    fn attach_charge(
        &self,
        scope: &mut BudgetScope<'_>,
        ledger_id: usize,
        role: &'static str,
        debit: impl FnOnce() -> Result<Debit>,
    ) -> Result<()> {
        let ptr = self.admitted.load(Ordering::Acquire);
        if !ptr.is_null() {
            // SAFETY: non-null `admitted` stays live until `self` drops.
            let existing = unsafe { StateShare::borrow_raw(ptr) };
            if existing.charges.lock().iter().any(|d| d.capacity.identity() == ledger_id) {
                return Ok(());
            }
        }
        let debit = debit()?;
        let admissions = self.get_or_init_admissions(role)?;
        let mut charges = admissions.get().charges.lock();
        if charges.iter().any(|d| d.capacity.identity() == ledger_id) {
            return Ok(());
        }
        scope.reserve_admission(role)?;
        charges.try_reserve(1).map_err(|_| reservation_error(1, role))?;
        charges.push(debit);
        scope.record_admission(PendingAdmission { admissions: admissions.clone(), ledger_id });
        Ok(())
    }

    pub fn bytes(&self) -> u128 {
        u128::from(self.bytes_u64())
    }
}

impl Drop for AllocationOwner {
    fn drop(&mut self) {
        if let Some(capacity) = &self.original {
            capacity.get().refund(self.bytes_u64());
        }
        // A scope may hold an undo record longer than the physical allocation.
        // Release the charges now; that record then has nothing to cancel.
        let ptr = *self.admitted.get_mut();
        if !ptr.is_null() {
            // SAFETY: exclusive `&mut self` in Drop; reclaim the owned `StateShare<Admissions>`.
            let admissions = unsafe { StateShare::from_raw(ptr) };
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
        if let Some(index) = charges.iter().position(|debit| debit.capacity.identity() == self.ledger_id) {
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

impl SpillAccount for LedgerSpill {
    fn try_acquire(&self, bytes: u128) -> std::result::Result<(), SpillExhausted> {
        let Ok(bytes) = u64::try_from(bytes) else {
            self.capacity.get().record_refusal();
            return Err(SpillExhausted);
        };
        self.capacity.get().reserve(bytes, bytes).map_err(|_| SpillExhausted)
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
        let needed = self.len().checked_add(additional).ok_or_else(|| capacity_overflow(workspace.role))?;
        if needed > self.capacity() {
            self.replace(needed, workspace)?;
        }
        Ok(())
    }

    pub fn try_push(&mut self, value: T, workspace: &AdmittedWorkspace) -> Result<()> {
        if self.len() == self.capacity() {
            let needed = self.len().checked_add(1).ok_or_else(|| capacity_overflow(workspace.role))?;
            let target = self.growth_target(needed, workspace);
            self.replace(target, workspace)?;
        }
        self.values.push(value);
        Ok(())
    }

    pub fn try_extend_from_slice(
        &mut self,
        values: &[T],
        workspace: &AdmittedWorkspace,
    ) -> Result<()> where T: Copy {
        let needed = self.len().checked_add(values.len()).ok_or_else(|| capacity_overflow(workspace.role))?;
        if needed > self.capacity() {
            let target = self.growth_target(needed, workspace);
            self.replace(target, workspace)?;
        }
        self.values.extend_from_slice(values);
        Ok(())
    }

    pub fn into_parts(self) -> (Vec<T>, AllocationOwner) {
        (self.values, self.owner)
    }

    fn growth_target(&self, needed: usize, workspace: &AdmittedWorkspace) -> usize {
        let width = size_of::<T>();
        if width == 0 {
            return needed;
        }
        let max = (workspace.capacity().min(isize::MAX as u128) as usize) / width;
        needed.max(self.capacity().saturating_mul(2).min(max))
    }

    fn replace(&mut self, capacity: usize, workspace: &AdmittedWorkspace) -> Result<()> {
        let mut replacement = workspace.vec(capacity)?;
        replacement.values.append(&mut self.values);
        *self = replacement;
        Ok(())
    }
}

fn vec_bytes<T>(capacity: usize, role: &str) -> Result<u128> {
    Layout::array::<T>(capacity)
        .map(|layout| layout.size() as u128)
        .map_err(|_| capacity_overflow(role))
}
