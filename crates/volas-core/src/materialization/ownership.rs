//! Reservations fund a physical allocation before it is made. The owner keeps
//! its debit alive for as long as the backing storage can be used, or until
//! all [`ServingLeases`] for a foreign ledger are dropped.

use std::alloc::Layout;
use std::ops::Index;
use std::sync::OnceLock;

use volas_numeric::{SpillAccount, SpillExhausted};

use crate::{Result, VolasError};

use super::alloc::{AllocSink, CreditInner};
use super::arc::{AdmittedArc, ArcSlot};
use super::bookkeeping_layout::{AdmissionsLayout, LedgerEntryLayout};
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

#[allow(dead_code)]
#[derive(Debug)]
pub(super) enum LeaseNode {
    Leaf(AdmittedVec<LeaseHandle>),
    Pair(AdmittedArc<LeaseNode>, AdmittedArc<LeaseNode>),
}

impl LeaseNode {
    fn is_any_ledger_live(&self, owner: &AllocationOwner) -> bool {
        match self {
            Self::Leaf(_) => owner
                .original
                .as_ref()
                .is_none_or(|cap| cap.get().is_live()),
            Self::Pair(lhs, rhs) => {
                lhs.is_any_ledger_live(lhs.owner()) || rhs.is_any_ledger_live(rhs.owner())
            }
        }
    }
}

/// Lifetime handle tying foreign-ledger admissions committed via
/// [`BudgetScope::commit_leased`] to a derived view.
///
/// Cloning shares the same lease set; dropping the last clone decrements each
/// foreign entry's lease count and frees its debit as soon as `pending == 0 && leases == 0`
/// (unless permanently pinned by a non-leased [`BudgetScope::commit`]).
#[derive(Clone, Debug, Default)]
pub struct ServingLeases(Option<AdmittedArc<LeaseNode>>);

impl ServingLeases {
    pub(super) fn from_handles(
        handles: AdmittedVec<LeaseHandle>,
        slot: ArcSlot<LeaseNode>,
    ) -> Self {
        if handles.is_empty() {
            drop(slot);
            Self(None)
        } else {
            Self(Some(slot.init(LeaseNode::Leaf(handles))))
        }
    }

    /// Returns `true` when no foreign-ledger leases are held.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }

    /// Returns `true` when at least one held lease belongs to a ledger with a
    /// live [`super::BudgetLedgerHandle`] or [`super::MemoryBudget`].
    #[inline]
    pub fn is_ledger_live(&self) -> bool {
        self.0
            .as_ref()
            .is_some_and(|node| node.is_any_ledger_live(node.owner()))
    }

    /// Merge `other` into `self` without dropping any prior live leases (`V-02`).
    /// Dead-ledger leases are pruned instead of retaining unreachable ledgers.
    /// The combined lease-set node is funded on the lease set's ledger before
    /// allocation (`V-03`).
    pub fn merge(&mut self, other: ServingLeases) -> Result<()> {
        if !other.is_ledger_live() {
            if !self.is_ledger_live() {
                self.0 = None;
            }
            return Ok(());
        }
        if !self.is_ledger_live() {
            self.0 = other.0;
            return Ok(());
        }
        let Some(rhs) = other.0 else {
            return Ok(());
        };
        let Some(lhs) = self.0.as_ref() else {
            self.0 = Some(rhs);
            return Ok(());
        };
        if AdmittedArc::ptr_eq(lhs, &rhs) {
            return Ok(());
        }
        let capacity = rhs
            .owner()
            .original
            .as_ref()
            .or_else(|| lhs.owner().original.as_ref())
            .expect("ServingLeases node is always funded on a ledger")
            .clone();
        let bytes = AdmittedArc::<LeaseNode>::allocation_bytes();
        let debit = Debit::reserve(&capacity, 1, bytes, "serving leases")?;
        let bytes_u64 = u64::try_from(bytes).expect("lease node bytes fit in u64");
        let owner = AllocationOwner::new(Some(debit.into_capacity()), bytes_u64, "serving leases");
        let slot = ArcSlot::<LeaseNode>::try_alloc(owner, "serving leases")?;
        let lhs = self.0.take().expect("checked Some above");
        self.0 = Some(slot.init(LeaseNode::Pair(lhs, rhs)));
        Ok(())
    }
}

#[derive(Debug)]
pub(super) struct LeaseHandle {
    admissions: StateShare<Admissions>,
    ledger_id: usize,
}

impl Drop for LeaseHandle {
    fn drop(&mut self) {
        let mut inner = self.admissions.get().inner.lock();
        if let Some(index) = inner
            .charges
            .iter()
            .position(|entry| entry.debit.capacity().identity() == self.ledger_id)
        {
            let entry = &mut inner.charges[index];
            entry.leases = entry.leases.saturating_sub(1);
            if !entry.pinned && entry.pending == 0 && entry.leases == 0 {
                inner.charges.swap_remove(index);
            }
        }
        inner.clear_if_empty();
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

    pub(super) fn empty(capacity: StateShare<Capacity>) -> Self {
        Self {
            capacity: Some(capacity),
            bytes: 0,
        }
    }

    pub(super) fn absorb(&mut self, other: &mut Self) {
        debug_assert!(
            self.capacity().identity() == other.capacity().identity(),
            "cannot absorb a debit from a different ledger"
        );
        self.bytes = self
            .bytes
            .checked_add(other.bytes)
            .expect("same-ledger live debits fit in u64");
        other.bytes = 0;
        other.capacity = None;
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
        let original = match debit {
            Some(debit) if bytes > 0 => Some(debit.into_capacity()),
            _ => None,
        };
        Ok(AllocationOwner::new(original, bytes, role))
    }

    /// Transfer a funded reservation to a physical owner during staging.
    pub fn publish_from_scope(
        self,
        scope: &mut BudgetScope<'_>,
        actual_bytes: u128,
    ) -> Result<AllocationOwner> {
        let Some(ref debit) = self.debit else {
            return Err(super::state::state_protocol_error(
                self.role,
                "cannot publish a scratch reservation into a scope",
            ));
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
        Ok((self.debit.take(), bytes, self.role))
    }
}

impl AllocationOwner {
    #[inline]
    pub(super) fn new(
        original: Option<StateShare<Capacity>>,
        bytes: u64,
        role: &'static str,
    ) -> Self {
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
        self.original.is_some()
            || self
                .admitted
                .get()
                .is_some_and(|existing| !existing.inner.lock().charges.is_empty())
    }

    /// Returns `true` iff this owner is already committed on `sink`'s ledger
    /// (either as its `original` ledger or via a committed/leased foreign entry).
    #[doc(hidden)]
    #[inline]
    pub fn shares_ledger(&self, sink: &AllocSink<'_, '_>) -> bool {
        let ledger_id = sink.ledger_id();
        if self
            .original
            .as_ref()
            .is_some_and(|cap| cap.identity() == ledger_id)
        {
            return true;
        }
        if let Some(existing) = self.admitted.get() {
            return existing.inner.lock().charges.iter().any(|entry| {
                entry.debit.capacity().identity() == ledger_id && entry.is_committed()
            });
        }
        false
    }

    /// Attach this same storage to the serving ledger. The original charge
    /// continues to follow the backing store, including through old views.
    pub fn admit_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        if self.bytes == 0
            || self
                .original
                .as_ref()
                .is_some_and(|capacity| scope.matches_ledger(capacity))
        {
            return Ok(());
        }

        let capacity = scope.capacity_share().clone();
        self.attach_charge(scope, &capacity, self.role, || {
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
        if bytes == 0 {
            return Ok(());
        }
        let capacity = scope.capacity_share().clone();
        self.attach_charge(scope, &capacity, role, || {
            Debit::reserve(&capacity, count, bytes, role)
        })
    }

    fn attach(&self, scope: &mut BudgetScope<'_>, debit: Debit) -> Result<()> {
        let capacity = debit.capacity().clone();
        self.attach_charge(scope, &capacity, self.role, || Ok(debit))
    }

    fn get_or_init_admissions(
        &self,
        capacity: &StateShare<Capacity>,
        role: &'static str,
    ) -> Result<(StateShare<Admissions>, Option<Debit>)> {
        if let Some(existing) = self.admitted.get() {
            return Ok((existing.clone(), None));
        }
        let adm_debit = AdmissionsLayout::new().reserve_debit(capacity, role)?;
        let fresh = StateShare::try_new(Admissions::default(), role)?;
        match self.admitted.set(fresh.clone()) {
            Ok(()) => Ok((fresh, Some(adm_debit))),
            Err(_) => {
                // Another thread won the race; drop `fresh` and `adm_debit`
                // before locking `inner` so racing same-ledger threads do not
                // hold duplicate `Admissions` debits while contending on the lock.
                drop(fresh);
                drop(adm_debit);
                Ok((
                    self.admitted
                        .get()
                        .expect("admitted initialized by racing thread")
                        .clone(),
                    None,
                ))
            }
        }
    }

    fn attach_charge(
        &self,
        scope: &mut BudgetScope<'_>,
        capacity: &StateShare<Capacity>,
        role: &'static str,
        make_debit: impl FnOnce() -> Result<Debit>,
    ) -> Result<()> {
        let ledger_id = capacity.identity();
        // Hold the Admissions lock across lookup + first Debit::reserve + push
        // so concurrent first admissions onto one ledger never race for 2x headroom.
        let (admissions, mut adm_debit) = self.get_or_init_admissions(capacity, role)?;
        let mut inner = admissions.get().inner.lock();
        if let Some(entry) = inner
            .charges
            .iter_mut()
            .find(|entry| entry.debit.capacity().identity() == ledger_id)
        {
            drop(adm_debit);
            let scope_id = scope.scope_id();
            if entry.pinned
                || (entry.pending > 0
                    && (entry.max_scope() == scope_id
                        || (entry.max_scope() > scope_id && scope.has_pending(&admissions))))
            {
                return Ok(());
            }
            scope.reserve_admission(role)?;
            entry.pending += 1;
            entry.record_scope(scope_id);
            scope.record_admission(PendingAdmission {
                admissions: admissions.clone(),
                ledger_id,
            });
            return Ok(());
        }

        // Reclaim entries belonging to unreachable ledgers (no live handle or
        // budget can ever observe them again) before reserving growth capacity.
        inner
            .charges
            .retain(|entry| entry.pending > 0 || entry.debit.capacity().get().is_live());

        let mut adm_debit = match adm_debit.take() {
            Some(debit) => debit,
            None => AdmissionsLayout::new().reserve_debit(capacity, role)?,
        };
        let mut entry_debit = LedgerEntryLayout::new().reserve_debit(capacity, role)?;

        let grown_charges = if inner.charges.len() == inner.charges.capacity() {
            let needed = inner
                .charges
                .len()
                .checked_add(1)
                .ok_or_else(|| capacity_overflow(role))?;
            let mut new_vec = Vec::new();
            new_vec
                .try_reserve_exact(needed)
                .map_err(|_| reservation_error(needed, role))?;
            Some(new_vec)
        } else {
            None
        };

        scope.reserve_admission(role)?;
        let mut debit = match make_debit() {
            Ok(debit) => debit,
            Err(err) => {
                scope.release_empty_admissions();
                return Err(err);
            }
        };

        if let Some(mut new_vec) = grown_charges {
            new_vec.append(&mut inner.charges);
            inner.charges = new_vec;
        }
        debit.absorb(&mut adm_debit);
        debit.absorb(&mut entry_debit);
        let scope_id = scope.scope_id();
        let mut entry = LedgerEntry {
            debit,
            pending: 1,
            leases: 0,
            max_scope_lo: 0,
            max_scope_hi: 0,
            pinned: false,
        };
        entry.record_scope(scope_id);
        inner.charges.push(entry);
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
            .map_or(0, |existing| existing.inner.lock().charges.len())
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
            let mut inner = admissions.get().inner.lock();
            inner.charges = Vec::new();
        }
    }
}

#[derive(Debug)]
pub(super) struct LedgerEntry {
    debit: Debit,
    pending: usize,
    leases: usize,
    max_scope_lo: u32,
    max_scope_hi: u16,
    pinned: bool,
}

impl LedgerEntry {
    #[inline]
    fn is_committed(&self) -> bool {
        self.pinned || self.leases > 0
    }

    #[inline]
    fn max_scope(&self) -> u64 {
        u64::from(self.max_scope_lo) | (u64::from(self.max_scope_hi) << 32)
    }

    #[inline]
    fn record_scope(&mut self, scope_id: u64) {
        let next = self.max_scope().max(scope_id).min(super::budget::MAX_SCOPE_ID);
        self.max_scope_lo = next as u32;
        self.max_scope_hi = (next >> 32) as u16;
    }
}

#[derive(Debug, Default)]
struct AdmissionsInner {
    charges: Vec<LedgerEntry>,
}

impl AdmissionsInner {
    fn clear_if_empty(&mut self) {
        if self.charges.is_empty() {
            self.charges = Vec::new();
        }
    }
}

#[derive(Debug, Default)]
pub(super) struct Admissions {
    inner: StateLock<AdmissionsInner>,
}

#[derive(Debug)]
pub(super) struct PendingAdmission {
    pub(super) admissions: StateShare<Admissions>,
    ledger_id: usize,
}

impl PendingAdmission {
    pub(super) fn commit(self) {
        let mut inner = self.admissions.get().inner.lock();
        if let Some(entry) = inner
            .charges
            .iter_mut()
            .find(|entry| entry.debit.capacity().identity() == self.ledger_id)
        {
            entry.pinned = true;
            entry.pending = entry.pending.saturating_sub(1);
        }
    }

    pub(super) fn commit_leased(self) -> LeaseHandle {
        {
            let mut inner = self.admissions.get().inner.lock();
            if let Some(entry) = inner
                .charges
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
        let mut inner = self.admissions.get().inner.lock();
        if let Some(index) = inner
            .charges
            .iter()
            .position(|entry| entry.debit.capacity().identity() == self.ledger_id)
        {
            let entry = &mut inner.charges[index];
            entry.pending = entry.pending.saturating_sub(1);
            if !entry.pinned && entry.pending == 0 && entry.leases == 0 {
                inner.charges.swap_remove(index);
            }
        }
        inner.clear_if_empty();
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
    credit: AdmittedArc<StateLock<CreditInner>>,
    capacity: StateShare<Capacity>,
    _header: AllocationOwner,
}

impl PreReservedSpill {
    pub(super) fn new(
        credit: AdmittedArc<StateLock<CreditInner>>,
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

#[repr(C)]
struct StdArcInnerLayout<T> {
    strong: std::sync::atomic::AtomicUsize,
    weak: std::sync::atomic::AtomicUsize,
    data: T,
}

pub(super) const fn std_arc_bytes<T>() -> u128 {
    std::mem::size_of::<StdArcInnerLayout<T>>() as u128
}

pub(super) const DIRECT_SPILL_HEADER_BYTES: u128 = std_arc_bytes::<LedgerSpill>();

pub(super) const FUNDED_SPILL_PROMOTION_BYTES: u128 =
    AdmittedArc::<StateLock<CreditInner>>::allocation_bytes();

pub(super) const FUNDED_SPILL_ACCOUNT_BYTES: u128 = std_arc_bytes::<PreReservedSpill>();

pub(super) const WIDE_SPILL_EXACT_BYTES: u128 =
    FUNDED_SPILL_PROMOTION_BYTES + FUNDED_SPILL_ACCOUNT_BYTES;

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
        let from_credit = if inner.closed {
            0
        } else {
            bytes.min(inner.remaining)
        };
        let from_credit_u64 =
            u64::try_from(from_credit).expect("from_credit <= bytes fits in u64");
        let from_ledger_u64 = bytes_u64 - from_credit_u64;
        if from_ledger_u64 > 0 {
            self.capacity
                .get()
                .reserve(from_ledger_u64, from_ledger_u64)
                .map_err(|_| SpillExhausted)?;
        }
        inner.remaining -= from_credit;
        inner.spill_held = inner.spill_held.saturating_add(from_credit_u64);
        inner.spill_direct_held = inner.spill_direct_held.saturating_add(from_ledger_u64);
        Ok(())
    }

    fn release(&self, bytes: u128) {
        let bytes_u64 = u64::try_from(bytes).expect("spill only releases acquired bytes");
        let mut inner = self.credit.lock();
        let to_ledger = bytes_u64.min(inner.spill_direct_held);
        if to_ledger > 0 {
            inner.spill_direct_held -= to_ledger;
            self.capacity.get().refund(to_ledger);
        }
        let to_credit = bytes_u64 - to_ledger;
        if to_credit > 0 {
            inner.spill_held = inner.spill_held.saturating_sub(to_credit);
            if inner.closed {
                let held = inner.spill_held;
                inner.debit.refund_unused(held);
            } else {
                inner.remaining = inner.remaining.saturating_add(u128::from(to_credit));
            }
        }
    }
}

impl<T> AdmittedVec<T> {
    pub fn empty() -> Self {
        Self {
            values: Vec::new(),
            owner: AllocationOwner::untracked("empty vector"),
        }
    }

    pub(crate) fn from_parts(values: Vec<T>, owner: AllocationOwner) -> Self {
        Self { values, owner }
    }

    pub(super) fn append_from(&mut self, other: &mut Self) {
        self.values.append(&mut other.values);
    }

    pub(super) fn drain_range(
        &mut self,
        range: std::ops::RangeFrom<usize>,
    ) -> std::vec::Drain<'_, T> {
        self.values.drain(range)
    }

    pub(super) fn drain_all(&mut self) -> std::vec::Drain<'_, T> {
        self.values.drain(..)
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
    pub fn push_reserved(&mut self, value: T) {
        debug_assert!(self.values.len() < self.values.capacity());
        self.values.push(value);
    }

    #[inline]
    pub fn clear(&mut self) {
        self.values.clear();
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
