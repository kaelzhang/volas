//! Reservations fund a physical allocation before it is made. The owner keeps
//! its debit alive for as long as the backing storage can be used.

use std::alloc::Layout;
use std::sync::Arc;

use volas_numeric::{SpillAccount, SpillExhausted};

use crate::{Result, VolasError};

use super::state::{Capacity, StateShare};
use super::{capacity_overflow, reservation_error, AdmittedWorkspace, BudgetScope, StateLock};

/// Pending funding for one allocation. Dropping it cancels the reservation.
#[derive(Debug)]
#[must_use]
pub struct MemoryReservation {
    debit: Debit,
    count: usize,
    role: &'static str,
}

/// The debit stays with the physical backing store, including through views.
#[derive(Debug)]
#[must_use]
pub struct AllocationOwner {
    original: Option<Debit>,
    bytes: u64,
    role: &'static str,
    admitted: StateLock<Option<StateShare<Admissions>>>,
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
        let bytes = u64::try_from(bytes).map_err(|_| refused(ledger.used()))?;
        ledger.reserve_reservation(bytes).map_err(refused)?;
        Ok(Self { capacity: capacity.clone(), bytes })
    }

    fn refund_unused(&mut self, actual: u64) {
        self.capacity.get().refund_reservation(self.bytes - actual);
        self.bytes = actual;
    }
}

impl Drop for Debit {
    fn drop(&mut self) {
        self.capacity.get().refund_reservation(self.bytes);
    }
}

impl AdmittedWorkspace {
    /// Acquire funding for the allocation's full capacity bound.
    pub fn reserve(&self, count: usize, upper_bytes: u128) -> Result<MemoryReservation> {
        let debit = Debit::reserve(self.state_capacity(self.role)?, count, upper_bytes, self.role)?;
        Ok(MemoryReservation { debit, count, role: self.role })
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

    /// Charge an already-allocated `Vec<T>` to this workspace without copying.
    #[doc(hidden)]
    pub fn adopt_vec<T>(&self, values: Vec<T>) -> Result<AdmittedVec<T>> {
        let actual = vec_bytes::<T>(values.capacity(), self.role)?;
        let owner = self.reserve(values.capacity(), actual)?.into_owner(actual)?;
        Ok(AdmittedVec { values, owner })
    }

    /// Charge Numeric's live spill allocations to this workspace's ledger.
    pub fn admit_wide_spill(&self) -> Result<volas_numeric::SpillBudget> {
        if self.is_host_inline()
            && matches!(self.cap_source(), super::budget::CapSource::HostPhysical(_))
        {
            return Ok(volas_numeric::SpillBudget::new(self.capacity()));
        }
        let header_bytes = (std::mem::size_of::<LedgerSpill>()
            + 2 * std::mem::size_of::<usize>()) as u128;
        let _header = self.reserve(1, header_bytes)?.into_owner(header_bytes)?;
        let capacity = self.state_capacity(self.role)?.clone();
        Ok(volas_numeric::SpillBudget::with_account(Arc::new(LedgerSpill { capacity, _header })))
    }
}

impl MemoryReservation {
    /// Consume a funded reservation for a newly created physical allocation
    /// whose drop unconditionally releases its debit (no pre-existing view
    /// shares it). Validates `actual_bytes <= reserved` and refunds unused
    /// bytes in every build.
    pub fn into_owner(self, actual_bytes: u128) -> Result<AllocationOwner> {
        let (debit, role) = self.into_debit(actual_bytes)?;
        Ok(AllocationOwner {
            bytes: debit.bytes,
            original: Some(debit),
            role,
            admitted: StateLock::new(None),
        })
    }

    /// Transfer a funded reservation to a physical owner during staging.
    pub fn publish_from_scope(
        self,
        scope: &mut BudgetScope<'_>,
        actual_bytes: u128,
    ) -> Result<AllocationOwner> {
        if !scope.matches_ledger(&self.debit.capacity) {
            return Err(super::state::state_protocol_error(self.role, "reservation belongs to a different ledger"));
        }
        let (debit, role) = self.into_debit(actual_bytes)?;
        let owner = AllocationOwner {
            bytes: debit.bytes,
            original: None,
            role,
            admitted: StateLock::new(None),
        };
        if debit.bytes != 0 {
            // The allocation may be newly constructed or already visible in
            // a live input. Cancellation must undo its provisional debit in
            // both cases, even if a view still owns the backing store.
            owner.attach(scope, debit)?;
        }
        Ok(owner)
    }

    fn into_debit(mut self, actual_bytes: u128) -> Result<(Debit, &'static str)> {
        if actual_bytes > u128::from(self.debit.bytes) {
            return Err(VolasError::Memory(format!(
                "cannot publish {} {}: allocation used {actual_bytes} bytes, {} bytes were funded",
                self.count, self.role, self.debit.bytes,
            )));
        }
        self.debit.refund_unused(actual_bytes as u64);
        Ok((self.debit, self.role))
    }
}

impl AllocationOwner {
    /// Attach this same storage to the serving ledger. The original charge
    /// continues to follow the backing store, including through old views.
    pub fn admit_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        if self.bytes == 0
            || self.original.as_ref().is_some_and(|debit| scope.matches_ledger(&debit.capacity))
        {
            return Ok(());
        }

        let capacity = scope.state_capacity(self.role)?;
        self.attach_charge(scope, capacity.identity(), || {
            Debit::reserve(&capacity, 1, self.bytes(), self.role)
        })
    }

    fn attach(&self, scope: &mut BudgetScope<'_>, debit: Debit) -> Result<()> {
        self.attach_charge(scope, debit.capacity.identity(), || Ok(debit))
    }

    fn attach_charge(
        &self,
        scope: &mut BudgetScope<'_>,
        ledger_id: usize,
        debit: impl FnOnce() -> Result<Debit>,
    ) -> Result<()> {
        let mut admitted = self.admitted.lock();
        if admitted.as_ref().is_some_and(|admissions| {
            admissions.get().charges.lock().iter().any(|debit| debit.capacity.identity() == ledger_id)
        }) {
            return Ok(());
        }
        let debit = debit()?;
        let admissions = match &*admitted {
            Some(admissions) => admissions.clone(),
            None => StateShare::try_new(Admissions::default(), None, self.role)?,
        };
        let mut charges = admissions.get().charges.lock();
        scope.reserve_admission(self.role)?;
        charges.try_reserve(1).map_err(|_| reservation_error(1, self.role))?;
        charges.push(debit);
        scope.record_admission(PendingAdmission { admissions: admissions.clone(), ledger_id });
        drop(charges);
        *admitted = Some(admissions);
        Ok(())
    }

    pub fn bytes(&self) -> u128 {
        u128::from(self.bytes)
    }
}

impl Drop for AllocationOwner {
    fn drop(&mut self) {
        // A scope may hold an undo record longer than the physical allocation.
        // Release the charges now; that record then has nothing to cancel.
        if let Some(admissions) = self.admitted.get_mut().take() {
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
        let bytes = u64::try_from(bytes).map_err(|_| SpillExhausted)?;
        self.capacity.get().reserve_reservation(bytes).map_err(|_| SpillExhausted)
    }

    fn release(&self, bytes: u128) {
        let bytes = u64::try_from(bytes).expect("spill only releases acquired bytes");
        self.capacity.get().refund_reservation(bytes);
    }
}

impl<T> AdmittedVec<T> {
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
        let width = std::mem::size_of::<T>();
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
