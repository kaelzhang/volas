//! Reservations fund a physical allocation before it is made. The owner keeps
//! its debit alive for as long as the backing storage can be used, or until
//! all [`ServingLeases`] for a foreign ledger are dropped.

use std::alloc::Layout;
use std::ops::Index;
use std::sync::{Arc, OnceLock};

use volas_numeric::{SpillAccount, SpillExhausted};

use crate::{Result, VolasError};

use super::alloc::{AllocSink, CreditInner};
use super::state::{Capacity, StateShare};
use super::{capacity_overflow, growth_target, reservation_error, BudgetScope, StateLock};

/// Pending funding for one allocation. Dropping it cancels the reservation.
#[derive(Debug)]
#[must_use]
pub struct MemoryReservation {
    pub(super) debit: Option<Debit>,
    pub(super) reserved: u128,
    pub(super) count: usize,
    pub(super) role: &'static str,
}

/// The debit stays with the physical backing store, including through views.
#[must_use]
pub struct AllocationOwner {
    pub(super) original: Option<StateShare<Capacity>>,
    pub(super) bytes: u64,
    pub(super) credit_id: u64,
    role: &'static str,
    admitted: OnceLock<StateShare<Admissions>>,
}

impl std::fmt::Debug for AllocationOwner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AllocationOwner")
            .field("bytes", &self.bytes)
            .field("credit_id", &self.credit_id)
            .field("role", &self.role)
            .field("has_original", &self.original.is_some())
            .field("has_admitted", &self.admitted.get().is_some())
            .finish()
    }
}

/// Lifetime handle tying foreign-ledger admissions committed via
/// [`BudgetScope::commit_leased`] to a derived view.
///
/// Cloning shares the same lease set; dropping the last clone decrements each
/// foreign entry's lease count and frees its debit as soon as `pending == 0 && leases == 0`
/// (unless permanently pinned by a non-leased [`BudgetScope::commit`]).
#[derive(Clone, Debug, Default)]
pub struct ServingLeases(#[allow(dead_code)] Option<Arc<Vec<LeaseHandle>>>);

impl ServingLeases {
    pub(super) fn from_handles(handles: Vec<LeaseHandle>) -> Self {
        if handles.is_empty() {
            Self(None)
        } else {
            Self(Some(Arc::new(handles)))
        }
    }
}

#[derive(Debug)]
pub(super) struct LeaseHandle {
    admissions: StateShare<Admissions>,
    ledger_id: usize,
}

impl Drop for LeaseHandle {
    fn drop(&mut self) {
        let mut charges = self.admissions.get().charges.lock();
        if let Some(index) = charges
            .iter()
            .position(|entry| entry.debit.capacity().identity() == self.ledger_id)
        {
            let entry = &mut charges[index];
            entry.leases = entry.leases.saturating_sub(1);
            if !entry.pinned && entry.pending == 0 && entry.leases == 0 {
                charges.swap_remove(index);
            }
        }
        if charges.is_empty() {
            *charges = Vec::new();
        }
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
pub(super) struct Debit {
    pub(super) capacity: Option<StateShare<Capacity>>,
    pub(super) bytes: u64,
}

impl Debit {
    pub(super) fn reserve(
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

    pub(super) fn capacity(&self) -> &StateShare<Capacity> {
        self.capacity.as_ref().expect("active debit holds capacity")
    }

    pub(super) fn refund_unused(&mut self, actual: u64) {
        if let Some(cap) = &self.capacity {
            cap.get().refund(self.bytes.saturating_sub(actual));
        }
        self.bytes = actual;
    }

    pub(super) fn into_capacity(mut self) -> StateShare<Capacity> {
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
            0,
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
            return Ok(AllocationOwner::new(None, bytes, 0, role));
        };
        if !scope.matches_ledger(debit.capacity()) {
            return Err(super::state::state_protocol_error(
                self.role,
                "reservation belongs to a different ledger",
            ));
        }
        let (debit, bytes, role) = self.into_debit(actual_bytes)?;
        let owner = AllocationOwner::new(None, bytes, 0, role);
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
        Ok((self.debit.take(), bytes, self.role))
    }
}

impl AllocationOwner {
    #[inline]
    pub(super) fn new(
        original: Option<StateShare<Capacity>>,
        bytes: u64,
        credit_id: u64,
        role: &'static str,
    ) -> Self {
        Self {
            original,
            bytes,
            credit_id,
            role,
            admitted: OnceLock::new(),
        }
    }

    #[inline]
    pub(crate) fn untracked(role: &'static str) -> Self {
        Self::new(None, 0, 0, role)
    }

    #[inline]
    pub(crate) fn untracked_with_bytes(bytes: u128, role: &'static str) -> Self {
        let bytes = u64::try_from(bytes).expect("static owner bytes fit in u64");
        Self::new(None, bytes, 0, role)
    }

    #[inline]
    pub(crate) fn is_tracked(&self) -> bool {
        self.original.is_some()
            || self
                .admitted
                .get()
                .is_some_and(|existing| !existing.charges.lock().is_empty())
    }

    /// Returns `true` iff this owner is already committed on `sink`'s ledger
    /// (either as its `original` ledger or via a committed/leased foreign entry).
    #[doc(hidden)]
    #[inline]
    pub fn shares_ledger(&self, sink: &AllocSink<'_, '_>) -> bool {
        let Some(ledger_id) = sink.ledger_id() else {
            return false;
        };
        if self
            .original
            .as_ref()
            .is_some_and(|cap| cap.identity() == ledger_id)
        {
            return true;
        }
        if let Some(existing) = self.admitted.get() {
            return existing.charges.lock().iter().any(|entry| {
                entry.debit.capacity().identity() == ledger_id && entry.is_committed()
            });
        }
        false
    }

    /// Attach this same storage to the serving ledger. The original charge
    /// continues to follow the backing store, including through old views.
    pub fn admit_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        if self.bytes == 0
            || scope.is_unbounded()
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
        if bytes == 0 || scope.is_unbounded() {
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
        make_debit: impl FnOnce() -> Result<Debit>,
    ) -> Result<()> {
        // V-08: Hold the Admissions lock across lookup + first Debit::reserve + push
        // so concurrent first admissions onto one ledger never race for 2x headroom.
        let admissions = self.get_or_init_admissions(role)?;
        let mut charges = admissions.get().charges.lock();
        if let Some(entry) = charges
            .iter_mut()
            .find(|entry| entry.debit.capacity().identity() == ledger_id)
        {
            if entry.pinned {
                return Ok(());
            }
            scope.reserve_admission(role)?;
            entry.pending += 1;
            scope.record_admission(PendingAdmission {
                admissions: admissions.clone(),
                ledger_id,
            });
            return Ok(());
        }
        scope.reserve_admission(role)?;
        charges
            .try_reserve(1)
            .map_err(|_| reservation_error(1, role))?;
        let debit = make_debit()?;
        charges.push(LedgerEntry {
            debit,
            pending: 1,
            leases: 0,
            pinned: false,
        });
        scope.record_admission(PendingAdmission {
            admissions: admissions.clone(),
            ledger_id,
        });
        Ok(())
    }

    pub fn bytes(&self) -> u128 {
        u128::from(self.bytes)
    }

    #[cfg(test)]
    pub(crate) fn admitted_entry_count(&self) -> usize {
        self.admitted
            .get()
            .map_or(0, |existing| existing.charges.lock().len())
    }
}

impl Drop for AllocationOwner {
    fn drop(&mut self) {
        if let Some(capacity) = &self.original {
            capacity.get().refund(self.bytes);
        }
        // A scope or lease may hold an undo/lease record longer than the physical
        // allocation. Release the charges now; those records then have nothing to free.
        if let Some(admissions) = self.admitted.get() {
            *admissions.get().charges.lock() = Vec::new();
        }
    }
}

#[derive(Debug)]
struct LedgerEntry {
    debit: Debit,
    pending: usize,
    leases: usize,
    pinned: bool,
}

impl LedgerEntry {
    #[inline]
    fn is_committed(&self) -> bool {
        self.pinned || self.leases > 0
    }
}

#[derive(Debug, Default)]
struct Admissions {
    charges: StateLock<Vec<LedgerEntry>>,
}

#[derive(Debug)]
pub(super) struct PendingAdmission {
    admissions: StateShare<Admissions>,
    ledger_id: usize,
}

impl PendingAdmission {
    pub(super) fn commit(self) {
        let mut charges = self.admissions.get().charges.lock();
        if let Some(entry) = charges
            .iter_mut()
            .find(|entry| entry.debit.capacity().identity() == self.ledger_id)
        {
            entry.pinned = true;
            entry.pending = entry.pending.saturating_sub(1);
        }
    }

    pub(super) fn commit_leased(self) -> LeaseHandle {
        {
            let mut charges = self.admissions.get().charges.lock();
            if let Some(entry) = charges
                .iter_mut()
                .find(|entry| entry.debit.capacity().identity() == self.ledger_id)
            {
                entry.leases += 1;
                entry.pending = entry.pending.saturating_sub(1);
            }
        }
        LeaseHandle {
            admissions: self.admissions,
            ledger_id: self.ledger_id,
        }
    }

    pub(super) fn cancel(self) {
        let mut charges = self.admissions.get().charges.lock();
        if let Some(index) = charges
            .iter()
            .position(|entry| entry.debit.capacity().identity() == self.ledger_id)
        {
            let entry = &mut charges[index];
            entry.pending = entry.pending.saturating_sub(1);
            if !entry.pinned && entry.pending == 0 && entry.leases == 0 {
                charges.swap_remove(index);
            }
        }
        if charges.is_empty() {
            *charges = Vec::new();
        }
    }
}

pub(super) struct LedgerSpill {
    capacity: StateShare<Capacity>,
    _header: AllocationOwner,
}

impl LedgerSpill {
    pub(super) fn new(capacity: StateShare<Capacity>, header: AllocationOwner) -> Self {
        Self {
            capacity,
            _header: header,
        }
    }
}

pub(super) struct PreReservedSpill {
    credit: Arc<StateLock<CreditInner>>,
    capacity: StateShare<Capacity>,
    _header: AllocationOwner,
}

impl PreReservedSpill {
    pub(super) fn new(
        credit: Arc<StateLock<CreditInner>>,
        capacity: StateShare<Capacity>,
        header: AllocationOwner,
    ) -> Self {
        Self {
            credit,
            capacity,
            _header: header,
        }
    }
}

const fn max_usize(a: usize, b: usize) -> usize {
    if a > b { a } else { b }
}

pub(super) const LEDGER_SPILL_HEADER_BYTES: u128 = (max_usize(
    std::mem::size_of::<LedgerSpill>(),
    std::mem::size_of::<PreReservedSpill>(),
) + 2 * std::mem::size_of::<usize>()) as u128;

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

impl SpillAccount for PreReservedSpill {
    fn try_acquire(&self, bytes: u128) -> std::result::Result<(), SpillExhausted> {
        let Ok(bytes_u64) = u64::try_from(bytes) else {
            self.capacity.get().record_refusal();
            return Err(SpillExhausted);
        };
        let mut inner = self.credit.lock();
        if inner.closed || bytes > inner.remaining {
            self.capacity.get().record_refusal();
            return Err(SpillExhausted);
        }
        inner.remaining -= bytes;
        inner.spill_held = inner.spill_held.saturating_add(bytes_u64);
        Ok(())
    }

    fn release(&self, bytes: u128) {
        let bytes_u64 = u64::try_from(bytes).expect("spill only releases acquired bytes");
        let mut inner = self.credit.lock();
        inner.spill_held = inner.spill_held.saturating_sub(bytes_u64);
        if inner.closed {
            let held = inner.spill_held;
            if let Some(debit) = &mut inner.debit {
                debit.refund_unused(held);
            }
        } else {
            inner.remaining = inner.remaining.saturating_add(bytes);
        }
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
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<()> {
        let needed = self
            .len()
            .checked_add(additional)
            .ok_or_else(|| capacity_overflow(sink.role()))?;
        if needed > self.capacity() {
            self.replace(needed, sink)?;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn push_reserved(&mut self, value: T) {
        debug_assert!(self.values.len() < self.values.capacity());
        self.values.push(value);
    }

    pub fn try_push(&mut self, value: T, sink: &mut AllocSink<'_, '_>) -> Result<()> {
        if self.len() == self.capacity() {
            let needed = self
                .len()
                .checked_add(1)
                .ok_or_else(|| capacity_overflow(sink.role()))?;
            let target = growth_target(self.capacity(), needed, size_of::<T>(), sink);
            self.replace(target, sink)?;
        }
        self.values.push(value);
        Ok(())
    }

    pub fn try_extend_from_slice(
        &mut self,
        values: &[T],
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<()>
    where
        T: Copy,
    {
        let needed = self
            .len()
            .checked_add(values.len())
            .ok_or_else(|| capacity_overflow(sink.role()))?;
        if needed > self.capacity() {
            let target = growth_target(self.capacity(), needed, size_of::<T>(), sink);
            self.replace(target, sink)?;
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

    fn replace(&mut self, capacity: usize, sink: &mut AllocSink<'_, '_>) -> Result<()> {
        let mut replacement = sink.vec(capacity)?;
        replacement.values.append(&mut self.values);
        *self = replacement;
        Ok(())
    }
}

impl<T> Index<usize> for AdmittedVec<T> {
    type Output = T;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.values[index]
    }
}

pub(super) fn checked_vec_bytes<T>(capacity: usize, role: &str) -> Result<u128> {
    Layout::array::<T>(capacity)
        .map(|layout| layout.size() as u128)
        .map_err(|_| capacity_overflow(role))
}
