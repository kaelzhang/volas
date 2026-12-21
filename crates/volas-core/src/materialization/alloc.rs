//! Unified allocation sink (`AllocSink<'s, 'b>`) for direct streaming allocations
//! and pre-funded [`super::FundedPlan`] execution.

use std::alloc::Layout;
use std::collections::VecDeque;
use std::hash::{BuildHasher, Hash};
use std::sync::Arc;

use crate::error::{Result, VolasError};
use crate::{AdmittedValidityBuilder, Buffer, Element};

use super::arc::{AdmittedArc, ArcSlot};
use super::bookkeeping_layout::DirectWideSpillLayout;
use super::budget::{BudgetScope, CapSource};
use super::containers::{
    deque_upper_capacity, AdmittedDeque, AdmittedHashMap, AdmittedHashSet, AdmittedString,
};
use super::layout::AllocLayout as _;
use super::ownership::{
    checked_vec_bytes, Debit, LedgerSpill, PreReservedSpill, FUNDED_SPILL_ACCOUNT_BYTES,
    FUNDED_SPILL_PROMOTION_BYTES,
};
use super::state::{Capacity, StateShare};
use super::{
    capacity_overflow, reservation_error, AdmittedVec, AllocationOwner, MemoryReservation,
    StateLock,
};

#[derive(Debug)]
pub(super) struct CreditInner {
    pub(super) debit: Debit,
    pub(super) remaining: u128,
    pub(super) spill_held: u64,
    pub(super) spill_direct_held: u64,
    pub(super) closed: bool,
}

#[derive(Debug)]
enum CreditStorage {
    Inline(CreditInner),
    Shared(AdmittedArc<StateLock<CreditInner>>),
}

#[derive(Debug)]
pub(super) struct ReservedCredit {
    storage: StateLock<CreditStorage>,
}

impl ReservedCredit {
    pub(super) fn new(debit: Debit, remaining: u128) -> Self {
        Self {
            storage: StateLock::new(CreditStorage::Inline(CreditInner {
                debit,
                remaining,
                spill_held: 0,
                spill_direct_held: 0,
                closed: false,
            })),
        }
    }

    pub(super) fn with_inner<R>(&self, f: impl FnOnce(&CreditInner) -> R) -> R {
        let guard = self.storage.lock();
        match &*guard {
            CreditStorage::Inline(inner) => f(inner),
            CreditStorage::Shared(shared) => f(&shared.lock()),
        }
    }

    pub(super) fn with_inner_mut<R>(&self, f: impl FnOnce(&mut CreditInner) -> R) -> R {
        let mut guard = self.storage.lock();
        match &mut *guard {
            CreditStorage::Inline(inner) => f(inner),
            CreditStorage::Shared(shared) => f(&mut shared.lock()),
        }
    }

    pub(super) fn remaining(&self) -> u128 {
        self.with_inner(|inner| inner.remaining)
    }

    pub(super) fn return_scratch(&self, bytes: u128) {
        if bytes == 0 {
            return;
        }
        self.with_inner_mut(|inner| {
            if !inner.closed {
                inner.remaining = inner.remaining.saturating_add(bytes);
                debug_assert!(
                    inner.remaining.saturating_add(u128::from(inner.spill_held))
                        <= u128::from(inner.debit.bytes),
                    "scratch return exceeded funded debit"
                );
            }
        });
    }

    pub(super) fn deduct_pre_reserved(&self, consumed: u128, scratch: bool) {
        if consumed == 0 {
            return;
        }
        self.with_inner_mut(|inner| {
            inner.remaining = inner.remaining.saturating_sub(consumed);
            if !scratch {
                let consumed_u64 =
                    u64::try_from(consumed).expect("hash table allocation fits in u64");
                inner.debit.bytes = inner.debit.bytes.saturating_sub(consumed_u64);
            }
        });
    }

    /// Promote inline credit storage to a ledger-funded `AdmittedArc<StateLock<CreditInner>>`
    /// and carve the `PreReservedSpill` account header (`V-03`).
    fn promote_for_spill(
        &self,
        role: &'static str,
    ) -> Result<(AdmittedArc<StateLock<CreditInner>>, AllocationOwner)> {
        let mut guard = self.storage.lock();
        let account_bytes = FUNDED_SPILL_ACCOUNT_BYTES;
        match &mut *guard {
            CreditStorage::Shared(shared) => {
                let header = {
                    let mut inner = shared.lock();
                    if account_bytes > inner.remaining {
                        inner.debit.capacity().get().record_refusal();
                        return Err(VolasError::PlanExhausted {
                            role,
                            count: 1,
                            requested_bytes: account_bytes,
                        });
                    }
                    let account_u64 =
                        u64::try_from(account_bytes).map_err(|_| capacity_overflow(role))?;
                    inner.remaining -= account_bytes;
                    inner.debit.bytes -= account_u64;
                    AllocationOwner::new(
                        Some(inner.debit.capacity().clone()),
                        account_u64,
                        role,
                    )
                };
                Ok((shared.clone(), header))
            }
            CreditStorage::Inline(inner) => {
                let promo_bytes = FUNDED_SPILL_PROMOTION_BYTES;
                let total = promo_bytes.saturating_add(account_bytes);
                if total > inner.remaining {
                    inner.debit.capacity().get().record_refusal();
                    return Err(VolasError::PlanExhausted {
                        role,
                        count: 1,
                        requested_bytes: total,
                    });
                }
                let promo_u64 =
                    u64::try_from(promo_bytes).map_err(|_| capacity_overflow(role))?;
                let account_u64 =
                    u64::try_from(account_bytes).map_err(|_| capacity_overflow(role))?;
                let capacity = inner.debit.capacity().clone();
                // Transfer `promo_u64` from `inner.debit` to `promo_owner` BEFORE
                // calling `try_alloc` so an OOM drop of `promo_owner` refunds once
                // and leaves `inner.debit.bytes` exact.
                inner.remaining -= promo_bytes;
                inner.debit.bytes -= promo_u64;
                let promo_owner = AllocationOwner::new(Some(capacity.clone()), promo_u64, role);
                let slot = ArcSlot::<StateLock<CreditInner>>::try_alloc(promo_owner, role)?;
                inner.remaining -= account_bytes;
                inner.debit.bytes -= account_u64;
                let header = AllocationOwner::new(Some(capacity.clone()), account_u64, role);
                let placeholder = CreditInner {
                    debit: Debit {
                        capacity: None,
                        bytes: 0,
                    },
                    remaining: 0,
                    spill_held: 0,
                    spill_direct_held: 0,
                    closed: true,
                };
                let CreditStorage::Inline(moved) =
                    std::mem::replace(&mut *guard, CreditStorage::Inline(placeholder))
                else {
                    unreachable!("checked inline storage");
                };
                let shared = slot.init(StateLock::new(moved));
                *guard = CreditStorage::Shared(shared.clone());
                Ok((shared, header))
            }
        }
    }

    pub(super) fn refund_on_drop(&self) {
        self.with_inner_mut(|inner| {
            inner.closed = true;
            inner.remaining = 0;
            // Refund all unused bytes; keep only bytes currently lent to a live spill.
            inner.debit.refund_unused(inner.spill_held);
        });
    }
}

#[derive(Debug)]
enum SinkBackend<'s, 'b> {
    Direct(&'s mut BudgetScope<'b>),
    DirectRef {
        capacity: &'s StateShare<Capacity>,
        cap_source: CapSource,
    },
    Funded {
        credit: &'s ReservedCredit,
        capacity: &'s StateShare<Capacity>,
        cap_source: CapSource,
        scratch: bool,
    },
}

/// Direct allocation surface funded on a [`BudgetScope`]'s ledger (or internally
/// backed by a [`super::FundedPlan`]'s pre-funded credit during [`super::AllocLayout::allocate`]).
#[must_use = "spend an AllocSink; never drop as a dry-run preflight"]
#[derive(Debug)]
pub struct AllocSink<'s, 'b> {
    backend: SinkBackend<'s, 'b>,
    role: &'static str,
}

impl<'s, 'b> AllocSink<'s, 'b> {
    #[inline]
    pub(super) fn direct(scope: &'s mut BudgetScope<'b>, role: &'static str) -> Self {
        Self {
            backend: SinkBackend::Direct(scope),
            role,
        }
    }

    #[inline]
    pub(super) fn direct_ref(
        capacity: &'s StateShare<Capacity>,
        cap_source: CapSource,
        role: &'static str,
    ) -> Self {
        Self {
            backend: SinkBackend::DirectRef {
                capacity,
                cap_source,
            },
            role,
        }
    }

    #[inline]
    pub(super) fn funded(
        credit: &'s ReservedCredit,
        capacity: &'s StateShare<Capacity>,
        cap_source: CapSource,
        role: &'static str,
        scratch: bool,
    ) -> Self {
        Self {
            backend: SinkBackend::Funded {
                credit,
                capacity,
                cap_source,
                scratch,
            },
            role,
        }
    }

    /// Reborrow this sink under a different refusal `role`, sharing the same
    /// ledger and any pre-funded plan credit.
    #[inline]
    pub fn with_role<'r>(&'r mut self, role: &'static str) -> AllocSink<'r, 'b> {
        let backend = match &mut self.backend {
            SinkBackend::Direct(scope) => SinkBackend::Direct(scope),
            SinkBackend::DirectRef {
                capacity,
                cap_source,
            } => SinkBackend::DirectRef {
                capacity,
                cap_source: *cap_source,
            },
            SinkBackend::Funded {
                credit,
                capacity,
                cap_source,
                scratch,
            } => SinkBackend::Funded {
                credit,
                capacity,
                cap_source: *cap_source,
                scratch: *scratch,
            },
        };
        AllocSink { backend, role }
    }

    /// Crate-internal borrow of the underlying [`BudgetScope`] (direct mode only).
    #[inline]
    pub(crate) fn scope_mut(&mut self) -> &mut BudgetScope<'b> {
        match &mut self.backend {
            SinkBackend::Direct(scope) => scope,
            SinkBackend::DirectRef { .. } | SinkBackend::Funded { .. } => {
                panic!("AllocSink::scope_mut is only valid on a direct BudgetScope::sink")
            }
        }
    }

    /// Role label reported in memory refusal errors.
    #[inline]
    pub fn role(&self) -> &'static str {
        self.role
    }

    #[inline]
    pub(super) fn capacity_share(&self) -> &StateShare<Capacity> {
        match &self.backend {
            SinkBackend::Direct(scope) => scope.capacity_share(),
            SinkBackend::DirectRef { capacity, .. } | SinkBackend::Funded { capacity, .. } => {
                capacity
            }
        }
    }

    #[inline]
    pub(super) fn cap_source(&self) -> CapSource {
        match &self.backend {
            SinkBackend::Direct(scope) => scope.cap_source(),
            SinkBackend::DirectRef { cap_source, .. } | SinkBackend::Funded { cap_source, .. } => {
                *cap_source
            }
        }
    }

    #[inline]
    pub(super) fn funded_credit(&self) -> Option<(&ReservedCredit, bool)> {
        match &self.backend {
            SinkBackend::Funded {
                credit, scratch, ..
            } => Some((*credit, *scratch)),
            SinkBackend::Direct(_) | SinkBackend::DirectRef { .. } => None,
        }
    }

    #[inline]
    pub(crate) fn capacity(&self) -> u128 {
        if let Some((credit, _)) = self.funded_credit() {
            return credit.remaining();
        }
        self.capacity_share().get().remaining()
    }

    #[inline]
    pub(super) fn ledger_id(&self) -> usize {
        self.capacity_share().identity()
    }

    /// Report the caller's cap (or plan exhaustion in funded mode) when a spill
    /// cannot fit the admitted sink.
    #[doc(hidden)]
    #[cold]
    #[inline(never)]
    pub fn over_budget_for_spill(&self, role: &str) -> VolasError {
        if self.funded_credit().is_some() {
            return VolasError::PlanExhausted {
                role: self.role,
                count: 1,
                requested_bytes: 0,
            };
        }
        self.cap_source().spill_over_limit(role)
    }

    #[inline]
    fn check_credit_remaining(&self, count: usize, needed: u128) -> Result<()> {
        if let Some((credit, _)) = self.funded_credit() {
            let fits = credit.with_inner(|inner| {
                if needed > inner.remaining {
                    inner.debit.capacity().get().record_refusal();
                    false
                } else {
                    true
                }
            });
            if !fits {
                return Err(VolasError::PlanExhausted {
                    role: self.role,
                    count,
                    requested_bytes: needed,
                });
            }
        }
        Ok(())
    }

    /// Acquire funding for a single direct allocation's upper capacity bound.
    /// When this sink is backed by a [`super::FundedPlan`], carves from its
    /// pre-funded credit and returns [`VolasError::PlanExhausted`] if under-quoted.
    pub fn reserve(&mut self, count: usize, upper_bytes: u128) -> Result<MemoryReservation> {
        if let Some((credit, scratch)) = self.funded_credit() {
            let role = self.role;
            let debit = credit.with_inner_mut(|inner| {
                if upper_bytes > inner.remaining {
                    inner.debit.capacity().get().record_refusal();
                    return Err(VolasError::PlanExhausted {
                        role,
                        count,
                        requested_bytes: upper_bytes,
                    });
                }
                let bytes_u64 =
                    u64::try_from(upper_bytes).map_err(|_| capacity_overflow(role))?;
                inner.remaining -= upper_bytes;
                if scratch {
                    Ok(None)
                } else {
                    inner.debit.bytes -= bytes_u64;
                    Ok(Some(Debit {
                        capacity: Some(inner.debit.capacity().clone()),
                        bytes: bytes_u64,
                    }))
                }
            })?;
            return Ok(MemoryReservation {
                debit,
                reserved: upper_bytes,
                count,
                role: self.role,
            });
        }

        let debit = Debit::reserve(self.capacity_share(), count, upper_bytes, self.role)?;
        Ok(MemoryReservation {
            debit: Some(debit),
            reserved: upper_bytes,
            count,
            role: self.role,
        })
    }

    /// Carve a [`Debit`] for `bytes` from pre-funded credit, or reserve directly
    /// on the ledger in direct mode.
    pub(super) fn carve_debit(&mut self, count: usize, bytes: u128) -> Result<Debit> {
        if let Some((credit, scratch)) = self.funded_credit() {
            let role = self.role;
            return credit.with_inner_mut(|inner| {
                if bytes > inner.remaining {
                    inner.debit.capacity().get().record_refusal();
                    return Err(VolasError::PlanExhausted {
                        role,
                        count,
                        requested_bytes: bytes,
                    });
                }
                let bytes_u64 = u64::try_from(bytes).map_err(|_| capacity_overflow(role))?;
                inner.remaining -= bytes;
                if scratch {
                    Ok(Debit {
                        capacity: None,
                        bytes: bytes_u64,
                    })
                } else {
                    inner.debit.bytes -= bytes_u64;
                    Ok(Debit {
                        capacity: Some(inner.debit.capacity().clone()),
                        bytes: bytes_u64,
                    })
                }
            });
        }
        Debit::reserve(self.capacity_share(), count, bytes, self.role)
    }

    /// Carve an [`AllocationOwner`] for `bytes` from pre-funded credit, or
    /// reserve directly on the ledger in direct mode.
    pub(crate) fn carve_owner(&mut self, count: usize, bytes: u128) -> Result<AllocationOwner> {
        if let Some((credit, scratch)) = self.funded_credit() {
            let role = self.role;
            let (original, bytes_u64) = credit.with_inner_mut(|inner| {
                if bytes > inner.remaining {
                    inner.debit.capacity().get().record_refusal();
                    return Err(VolasError::PlanExhausted {
                        role,
                        count,
                        requested_bytes: bytes,
                    });
                }
                let bytes_u64 = u64::try_from(bytes).map_err(|_| capacity_overflow(role))?;
                inner.remaining -= bytes;
                if scratch {
                    Ok((None, bytes_u64))
                } else {
                    inner.debit.bytes -= bytes_u64;
                    let original = if bytes_u64 == 0 {
                        None
                    } else {
                        Some(inner.debit.capacity().clone())
                    };
                    Ok((original, bytes_u64))
                }
            })?;
            return Ok(AllocationOwner::new(original, bytes_u64, self.role));
        }

        let debit = Debit::reserve(self.capacity_share(), count, bytes, self.role)?;
        let bytes_u64 = debit.bytes;
        let original = if bytes_u64 == 0 {
            None
        } else {
            Some(debit.into_capacity())
        };
        Ok(AllocationOwner::new(original, bytes_u64, self.role))
    }

    /// Allocate a vector with a checked exact capacity request.
    pub fn vec<T>(&mut self, cap: usize) -> Result<AdmittedVec<T>> {
        let bytes = checked_vec_bytes::<T>(cap, self.role)?;
        if self.funded_credit().is_some() {
            self.check_credit_remaining(cap, bytes)?;
            let mut values = Vec::new();
            #[cfg(test)]
            if bytes != 0 && should_fail_alloc_vec() {
                return Err(reservation_error(cap, self.role));
            }
            values
                .try_reserve_exact(cap)
                .map_err(|_| reservation_error(cap, self.role))?;
            let actual = checked_vec_bytes::<T>(values.capacity(), self.role)?;
            let owner = self.carve_owner(cap, actual)?;
            return Ok(AdmittedVec::from_parts(values, owner));
        }

        let debit = Debit::reserve(self.capacity_share(), cap, bytes, self.role)?;
        let reservation = MemoryReservation {
            debit: Some(debit),
            reserved: bytes,
            count: cap,
            role: self.role,
        };
        let mut values = Vec::new();
        #[cfg(test)]
        if bytes != 0 && should_fail_alloc_vec() {
            return Err(reservation_error(cap, self.role));
        }
        values
            .try_reserve_exact(cap)
            .map_err(|_| reservation_error(cap, self.role))?;
        let actual = checked_vec_bytes::<T>(values.capacity(), self.role)?;
        let owner = reservation.into_owner(actual)?;
        Ok(AdmittedVec::from_parts(values, owner))
    }

    /// Allocate a UTF-8 string with a checked exact capacity request.
    pub fn string(&mut self, cap: usize) -> Result<AdmittedString> {
        if cap > isize::MAX as usize {
            return Err(capacity_overflow(self.role));
        }
        let bytes = cap as u128;
        if self.funded_credit().is_some() {
            self.check_credit_remaining(cap, bytes)?;
            let mut value = String::new();
            value
                .try_reserve_exact(cap)
                .map_err(|_| reservation_error(cap, self.role))?;
            let actual = value.capacity() as u128;
            let owner = self.carve_owner(cap, actual)?;
            return Ok(AdmittedString::from_parts(value, owner));
        }

        let debit = Debit::reserve(self.capacity_share(), cap, bytes, self.role)?;
        let reservation = MemoryReservation {
            debit: Some(debit),
            reserved: bytes,
            count: cap,
            role: self.role,
        };
        let mut value = String::new();
        value
            .try_reserve_exact(cap)
            .map_err(|_| reservation_error(cap, self.role))?;
        let actual = value.capacity() as u128;
        let owner = reservation.into_owner(actual)?;
        Ok(AdmittedString::from_parts(value, owner))
    }

    /// Allocate a double-ended queue with a checked capacity request.
    pub fn deque<T>(&mut self, cap: usize) -> Result<AdmittedDeque<T>> {
        let upper_cap = deque_upper_capacity::<T>(cap, self.role)?;
        let upper_bytes = Layout::array::<T>(upper_cap)
            .map_err(|_| capacity_overflow(self.role))?
            .size() as u128;
        if self.funded_credit().is_some() {
            self.check_credit_remaining(cap, upper_bytes)?;
            let mut values = VecDeque::new();
            values
                .try_reserve_exact(cap)
                .map_err(|_| reservation_error(cap, self.role))?;
            let actual = Layout::array::<T>(values.capacity())
                .map_err(|_| capacity_overflow(self.role))?
                .size() as u128;
            let owner = self.carve_owner(cap, actual)?;
            return Ok(AdmittedDeque::from_parts(values, owner));
        }

        let debit = Debit::reserve(self.capacity_share(), cap, upper_bytes, self.role)?;
        let reservation = MemoryReservation {
            debit: Some(debit),
            reserved: upper_bytes,
            count: cap,
            role: self.role,
        };
        let mut values = VecDeque::new();
        values
            .try_reserve_exact(cap)
            .map_err(|_| reservation_error(cap, self.role))?;
        let actual = Layout::array::<T>(values.capacity())
            .map_err(|_| capacity_overflow(self.role))?
            .size() as u128;
        let owner = reservation.into_owner(actual)?;
        Ok(AdmittedDeque::from_parts(values, owner))
    }

    /// Publish an [`AdmittedVec<T>`] as a [`Buffer<T>`], funding
    /// `Buffer::<T>::VEC_OWNER_BYTES` from this sink.
    pub fn buffer<T: Element>(&mut self, values: AdmittedVec<T>) -> Result<Buffer<T>> {
        Buffer::from_admitted(values, self)
    }

    /// Create a lazy validity builder funded from this sink.
    pub fn validity(&mut self, len: usize) -> Result<AdmittedValidityBuilder<'_, 'b>> {
        AdmittedValidityBuilder::new(len, self.with_role("validity words"))
    }

    /// Allocate a budget-admitted shared pointer.
    pub fn arc<T>(&mut self, value: T) -> Result<AdmittedArc<T>> {
        AdmittedArc::try_new(value, self)
    }

    /// Allocate a hash map backed by `hashbrown` + `BudgetAllocator`.
    pub fn hash_map<K: Eq + Hash, V, S: BuildHasher + Default>(
        &mut self,
        cap: usize,
    ) -> Result<AdmittedHashMap<K, V, S>> {
        AdmittedHashMap::try_with_capacity(cap, self)
    }

    /// Allocate a hash set backed by `hashbrown` + `BudgetAllocator`.
    pub fn hash_set<T: Eq + Hash, S: BuildHasher + Default>(
        &mut self,
        cap: usize,
    ) -> Result<AdmittedHashSet<T, S>> {
        AdmittedHashSet::try_with_capacity(cap, self)
    }

    /// Charge Numeric's live spill allocations to this sink's ledger, carving
    /// from pre-funded credit when this sink is backed by a [`super::FundedPlan`]
    /// (`V-03`, `V-06`).
    pub fn admit_wide_spill(&mut self) -> Result<volas_numeric::SpillBudget> {
        let capacity = self.capacity_share().clone();
        if let Some((credit, _scratch)) = self.funded_credit() {
            let (shared, header) = credit.promote_for_spill(self.role)?;
            let account: Arc<dyn volas_numeric::SpillAccount> =
                Arc::new(PreReservedSpill::new(shared, capacity, header));
            return Ok(volas_numeric::SpillBudget::with_account(account));
        }
        let account = capacity.get().try_cached_spill(|| {
            let header = self.carve_owner(1, DirectWideSpillLayout::new().exact_bytes()?)?;
            Ok(Arc::new(LedgerSpill::new(capacity.clone(), header)))
        })?;
        Ok(volas_numeric::SpillBudget::with_account(account))
    }
}

#[cfg(test)]
std::thread_local! {
    static FAIL_ALLOC_VEC_COUNTDOWN: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) fn should_fail_alloc_vec() -> bool {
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
