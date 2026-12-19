//! Unified allocation sink (`AllocSink<'s, 'b>`) for direct streaming allocations
//! and pre-reserved multi-buffer plans.

use std::alloc::Layout;
use std::collections::VecDeque;
use std::hash::{BuildHasher, Hash};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::error::{Result, VolasError};
use crate::{AdmittedValidityBuilder, Buffer, Element};

use super::budget::{BudgetLedger, BudgetScope};
use super::containers::{
    deque_upper_capacity, AdmittedDeque, AdmittedHashMap, AdmittedHashSet, AdmittedString,
};
use super::ownership::{
    checked_vec_bytes, Debit, LedgerSpill, PreReservedSpill, LEDGER_SPILL_HEADER_BYTES,
};
use super::state::state_protocol_error;
use super::{
    capacity_overflow, reservation_error, AdmittedArc, AdmittedVec, AllocationOwner,
    MemoryReservation, StateLock,
};

static NEXT_CREDIT_ID: AtomicU64 = AtomicU64::new(1);

fn next_credit_id() -> u64 {
    loop {
        let id = NEXT_CREDIT_ID.fetch_add(1, Ordering::Relaxed);
        if id != 0 {
            return id;
        }
    }
}

#[derive(Debug)]
pub(super) struct CreditInner {
    pub(super) debit: Option<Debit>,
    pub(super) remaining: u128,
    pub(super) spill_held: u64,
    pub(super) closed: bool,
}

#[derive(Debug)]
enum CreditStorage {
    Inline(CreditInner),
    Shared(Arc<StateLock<CreditInner>>),
}

#[derive(Debug)]
pub(super) struct ReservedCredit {
    storage: CreditStorage,
    credit_id: u64,
}

impl ReservedCredit {
    fn new(debit: Option<Debit>, remaining: u128) -> Self {
        Self {
            storage: CreditStorage::Inline(CreditInner {
                debit,
                remaining,
                spill_held: 0,
                closed: false,
            }),
            credit_id: next_credit_id(),
        }
    }

    fn with_inner<R>(&self, f: impl FnOnce(&CreditInner) -> R) -> R {
        match &self.storage {
            CreditStorage::Inline(inner) => f(inner),
            CreditStorage::Shared(shared) => f(&shared.lock()),
        }
    }

    fn with_inner_mut<R>(&mut self, f: impl FnOnce(&mut CreditInner) -> R) -> R {
        match &mut self.storage {
            CreditStorage::Inline(inner) => f(inner),
            CreditStorage::Shared(shared) => f(&mut shared.lock()),
        }
    }

    pub(super) fn remaining(&self) -> u128 {
        self.with_inner(|inner| inner.remaining)
    }

    pub(super) fn credit_id(&self) -> u64 {
        self.credit_id
    }

    pub(super) fn deduct_pre_reserved(&mut self, consumed: u128) {
        if consumed == 0 {
            return;
        }
        self.with_inner_mut(|inner| {
            inner.remaining = inner.remaining.saturating_sub(consumed);
            if let Some(debit) = &mut inner.debit {
                let consumed_u64 =
                    u64::try_from(consumed).expect("hash table allocation fits in u64");
                debit.bytes = debit.bytes.saturating_sub(consumed_u64);
            }
        });
    }

    fn promote_shared(&mut self) -> Arc<StateLock<CreditInner>> {
        match &self.storage {
            CreditStorage::Shared(shared) => Arc::clone(shared),
            CreditStorage::Inline(_) => {
                let placeholder = CreditInner {
                    debit: None,
                    remaining: 0,
                    spill_held: 0,
                    closed: true,
                };
                let old = std::mem::replace(&mut self.storage, CreditStorage::Inline(placeholder));
                let CreditStorage::Inline(inner) = old else {
                    unreachable!("checked inline storage");
                };
                let shared = Arc::new(StateLock::new(inner));
                self.storage = CreditStorage::Shared(Arc::clone(&shared));
                shared
            }
        }
    }

    fn refund_on_drop(mut self) {
        self.with_inner_mut(|inner| {
            inner.closed = true;
            inner.remaining = 0;
            if let Some(debit) = &mut inner.debit {
                // Refund all unused bytes; keep only bytes currently lent to a live spill.
                debit.refund_unused(inner.spill_held);
            }
        });
    }
}

#[derive(Debug)]
enum SinkCredit<'s> {
    None,
    Owned(ReservedCredit),
    Borrowed(&'s mut ReservedCredit),
}

impl SinkCredit<'_> {
    fn as_ref(&self) -> Option<&ReservedCredit> {
        match self {
            Self::None => None,
            Self::Owned(credit) => Some(credit),
            Self::Borrowed(credit) => Some(credit),
        }
    }

    fn as_mut(&mut self) -> Option<&mut ReservedCredit> {
        match self {
            Self::None => None,
            Self::Owned(credit) => Some(credit),
            Self::Borrowed(credit) => Some(credit),
        }
    }
}

/// Single allocation and funding surface for both direct streaming allocations
/// and pre-reserved multi-buffer plans. Unused pre-reserved credit is refunded
/// automatically on `Drop`.
#[must_use = "spend an AllocSink; never drop as a dry-run preflight"]
#[derive(Debug)]
pub struct AllocSink<'s, 'b> {
    scope: &'s mut BudgetScope<'b>,
    role: &'static str,
    credit: SinkCredit<'s>,
}

impl<'s, 'b> AllocSink<'s, 'b> {
    /// Exact header byte cost charged when attaching a `volas_numeric::SpillBudget`
    /// to this sink's ledger via [`Self::admit_wide_spill`].
    pub const WIDE_SPILL_HEADER_BYTES: u128 = LEDGER_SPILL_HEADER_BYTES;

    #[inline]
    pub(super) fn direct(scope: &'s mut BudgetScope<'b>, role: &'static str) -> Self {
        Self {
            scope,
            role,
            credit: SinkCredit::None,
        }
    }

    pub(super) fn pre_reserved(
        scope: &'s mut BudgetScope<'b>,
        role: &'static str,
        count: usize,
        bytes: u128,
    ) -> Result<Self> {
        let debit = match scope.ledger() {
            BudgetLedger::Shared(capacity) => {
                Some(Debit::reserve(capacity, count, bytes, role)?)
            }
            BudgetLedger::Unbounded { .. } => {
                scope.check_unbounded_request(count, bytes, role)?;
                None
            }
        };
        Ok(Self {
            scope,
            role,
            credit: SinkCredit::Owned(ReservedCredit::new(debit, bytes)),
        })
    }

    /// Reborrow this sink under a different refusal `role`, sharing the same
    /// scope and any pre-reserved credit.
    #[inline]
    pub fn with_role<'r>(&'r mut self, role: &'static str) -> AllocSink<'r, 'b> {
        let credit = match &mut self.credit {
            SinkCredit::None => SinkCredit::None,
            SinkCredit::Owned(c) => SinkCredit::Borrowed(c),
            SinkCredit::Borrowed(c) => SinkCredit::Borrowed(c),
        };
        AllocSink {
            scope: self.scope,
            role,
            credit,
        }
    }

    /// Crate-internal borrow of the underlying [`BudgetScope`].
    #[inline]
    pub(crate) fn scope_mut(&mut self) -> &mut BudgetScope<'b> {
        self.scope
    }

    /// Role label reported in memory refusal errors.
    #[inline]
    pub fn role(&self) -> &'static str {
        self.role
    }

    /// Unused bytes remaining in this sink's pre-reserved credit, or `None` in direct mode.
    #[inline]
    pub fn remaining_credit(&self) -> Option<u128> {
        self.credit.as_ref().map(ReservedCredit::remaining)
    }

    #[inline]
    pub(super) fn credit_mut(&mut self) -> Option<&mut ReservedCredit> {
        self.credit.as_mut()
    }

    #[inline]
    pub(crate) fn capacity(&self) -> u128 {
        if let Some(credit) = self.credit.as_ref() {
            return credit.remaining();
        }
        match self.scope.ledger() {
            BudgetLedger::Shared(capacity) => capacity.get().remaining(),
            BudgetLedger::Unbounded { limit } => *limit,
        }
    }

    #[inline]
    pub(super) fn ledger_id(&self) -> Option<usize> {
        match self.scope.ledger() {
            BudgetLedger::Shared(capacity) => Some(capacity.identity()),
            BudgetLedger::Unbounded { .. } => None,
        }
    }

    /// Report the caller's cap when a spill cannot fit the admitted sink.
    #[doc(hidden)]
    #[cold]
    #[inline(never)]
    pub fn over_budget_for_spill(&self, role: &str) -> VolasError {
        self.scope.cap_source().workspace_exhausted(1, role, 0)
    }

    #[inline]
    fn check_credit_remaining(&self, count: usize, needed: u128) -> Result<()> {
        if let Some(credit) = self.credit.as_ref() {
            let fits = credit.with_inner(|inner| {
                if needed > inner.remaining {
                    if let Some(debit) = &inner.debit {
                        debit.capacity().get().record_refusal();
                    }
                    false
                } else {
                    true
                }
            });
            if !fits {
                return Err(self
                    .scope
                    .cap_source()
                    .workspace_exhausted(count, self.role, needed));
            }
        }
        Ok(())
    }

    /// Acquire funding for a single direct allocation's upper capacity bound.
    /// When this sink is pre-reserved, carves from its pre-reserved credit.
    pub fn reserve(&mut self, count: usize, upper_bytes: u128) -> Result<MemoryReservation> {
        if let Some(credit) = self.credit.as_mut() {
            let role = self.role;
            let cap_source = self.scope.cap_source();
            let debit = credit.with_inner_mut(|inner| {
                if upper_bytes > inner.remaining {
                    if let Some(debit) = &inner.debit {
                        debit.capacity().get().record_refusal();
                    }
                    return Err(cap_source.workspace_exhausted(count, role, upper_bytes));
                }
                let bytes_u64 =
                    u64::try_from(upper_bytes).map_err(|_| capacity_overflow(role))?;
                inner.remaining -= upper_bytes;
                let carved = match &mut inner.debit {
                    Some(debit) => {
                        debit.bytes -= bytes_u64;
                        Some(Debit {
                            capacity: Some(debit.capacity().clone()),
                            bytes: bytes_u64,
                        })
                    }
                    None => None,
                };
                Ok(carved)
            })?;
            return Ok(MemoryReservation {
                debit,
                reserved: upper_bytes,
                count,
                role: self.role,
            });
        }

        match self.scope.ledger() {
            BudgetLedger::Shared(capacity) => {
                let debit = Debit::reserve(capacity, count, upper_bytes, self.role)?;
                Ok(MemoryReservation {
                    debit: Some(debit),
                    reserved: upper_bytes,
                    count,
                    role: self.role,
                })
            }
            BudgetLedger::Unbounded { .. } => {
                self.scope
                    .check_unbounded_request(count, upper_bytes, self.role)?;
                Ok(MemoryReservation {
                    debit: None,
                    reserved: upper_bytes,
                    count,
                    role: self.role,
                })
            }
        }
    }

    /// Carve an [`AllocationOwner`] for `bytes` from pre-reserved credit, or
    /// reserve directly on the ledger in direct mode.
    pub(crate) fn carve_owner(&mut self, count: usize, bytes: u128) -> Result<AllocationOwner> {
        if let Some(credit) = self.credit.as_mut() {
            let role = self.role;
            let cap_source = self.scope.cap_source();
            let credit_id = credit.credit_id();
            let (original, bytes_u64) = credit.with_inner_mut(|inner| {
                if bytes > inner.remaining {
                    if let Some(debit) = &inner.debit {
                        debit.capacity().get().record_refusal();
                    }
                    return Err(cap_source.workspace_exhausted(count, role, bytes));
                }
                let bytes_u64 = u64::try_from(bytes).map_err(|_| capacity_overflow(role))?;
                inner.remaining -= bytes;
                let original = match &mut inner.debit {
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
                Ok((original, bytes_u64))
            })?;
            return Ok(AllocationOwner::new(original, bytes_u64, credit_id, self.role));
        }

        match self.scope.ledger() {
            BudgetLedger::Shared(capacity) => {
                let debit = Debit::reserve(capacity, count, bytes, self.role)?;
                let bytes_u64 = debit.bytes;
                let original = if bytes_u64 == 0 {
                    None
                } else {
                    Some(debit.into_capacity())
                };
                Ok(AllocationOwner::new(original, bytes_u64, 0, self.role))
            }
            BudgetLedger::Unbounded { .. } => {
                self.scope.check_unbounded_request(count, bytes, self.role)?;
                let bytes_u64 = u64::try_from(bytes).map_err(|_| capacity_overflow(self.role))?;
                Ok(AllocationOwner::new(None, bytes_u64, 0, self.role))
            }
        }
    }

    /// Allocate a vector with a checked exact capacity request.
    pub fn vec<T>(&mut self, cap: usize) -> Result<AdmittedVec<T>> {
        let bytes = checked_vec_bytes::<T>(cap, self.role)?;
        if self.credit.as_ref().is_some() {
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

        match self.scope.ledger() {
            BudgetLedger::Shared(capacity) => {
                let debit = Debit::reserve(capacity, cap, bytes, self.role)?;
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
            BudgetLedger::Unbounded { .. } => {
                self.scope.check_unbounded_request(cap, bytes, self.role)?;
                let mut values = Vec::new();
                #[cfg(test)]
                if bytes != 0 && should_fail_alloc_vec() {
                    return Err(reservation_error(cap, self.role));
                }
                values
                    .try_reserve_exact(cap)
                    .map_err(|_| reservation_error(cap, self.role))?;
                let actual = checked_vec_bytes::<T>(values.capacity(), self.role)?;
                if actual > bytes {
                    return Err(VolasError::memory_failure(
                        format!(
                            "cannot publish {} {}: allocation used {actual} bytes, {bytes} bytes were funded",
                            cap, self.role,
                        ),
                        false,
                        bytes,
                        actual,
                    ));
                }
                let actual_u64 = u64::try_from(actual).map_err(|_| capacity_overflow(self.role))?;
                Ok(AdmittedVec::from_parts(
                    values,
                    AllocationOwner::new(None, actual_u64, 0, self.role),
                ))
            }
        }
    }

    /// Allocate a UTF-8 string with a checked exact capacity request.
    pub fn string(&mut self, cap: usize) -> Result<AdmittedString> {
        if cap > isize::MAX as usize {
            return Err(capacity_overflow(self.role));
        }
        let bytes = cap as u128;
        if self.credit.as_ref().is_some() {
            self.check_credit_remaining(cap, bytes)?;
            let mut value = String::new();
            value
                .try_reserve_exact(cap)
                .map_err(|_| reservation_error(cap, self.role))?;
            let actual = value.capacity() as u128;
            let owner = self.carve_owner(cap, actual)?;
            return Ok(AdmittedString::from_parts(value, owner));
        }

        match self.scope.ledger() {
            BudgetLedger::Shared(capacity) => {
                let debit = Debit::reserve(capacity, cap, bytes, self.role)?;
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
            BudgetLedger::Unbounded { .. } => {
                self.scope.check_unbounded_request(cap, bytes, self.role)?;
                let mut value = String::new();
                value
                    .try_reserve_exact(cap)
                    .map_err(|_| reservation_error(cap, self.role))?;
                let actual = value.capacity() as u128;
                if actual > bytes {
                    return Err(VolasError::memory_failure(
                        format!(
                            "cannot publish {} {}: allocation used {actual} bytes, {bytes} bytes were funded",
                            cap, self.role,
                        ),
                        false,
                        bytes,
                        actual,
                    ));
                }
                let actual_u64 = u64::try_from(actual).map_err(|_| capacity_overflow(self.role))?;
                Ok(AdmittedString::from_parts(
                    value,
                    AllocationOwner::new(None, actual_u64, 0, self.role),
                ))
            }
        }
    }

    /// Allocate a double-ended queue with a checked capacity request.
    pub fn deque<T>(&mut self, cap: usize) -> Result<AdmittedDeque<T>> {
        let upper_cap = deque_upper_capacity::<T>(cap, self.role)?;
        let upper_bytes = Layout::array::<T>(upper_cap)
            .map_err(|_| capacity_overflow(self.role))?
            .size() as u128;
        if self.credit.as_ref().is_some() {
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

        match self.scope.ledger() {
            BudgetLedger::Shared(capacity) => {
                let debit = Debit::reserve(capacity, cap, upper_bytes, self.role)?;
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
            BudgetLedger::Unbounded { .. } => {
                self.scope
                    .check_unbounded_request(cap, upper_bytes, self.role)?;
                let mut values = VecDeque::new();
                values
                    .try_reserve_exact(cap)
                    .map_err(|_| reservation_error(cap, self.role))?;
                let actual = Layout::array::<T>(values.capacity())
                    .map_err(|_| capacity_overflow(self.role))?
                    .size() as u128;
                if actual > upper_bytes {
                    return Err(VolasError::memory_failure(
                        format!(
                            "cannot publish {} {}: allocation used {actual} bytes, {upper_bytes} bytes were funded",
                            cap, self.role,
                        ),
                        false,
                        upper_bytes,
                        actual,
                    ));
                }
                let actual_u64 = u64::try_from(actual).map_err(|_| capacity_overflow(self.role))?;
                Ok(AdmittedDeque::from_parts(
                    values,
                    AllocationOwner::new(None, actual_u64, 0, self.role),
                ))
            }
        }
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

    /// Atomically reserve `extra` additional bytes into this sink's pre-reserved
    /// credit. In direct mode this is a no-op.
    pub fn extend_credit(&mut self, count: usize, extra: u128) -> Result<()> {
        if extra == 0 {
            return Ok(());
        }
        let Some(credit) = self.credit.as_mut() else {
            return Ok(());
        };
        let role = self.role;
        let limit = self.scope.limit_internal();
        let cap_source = self.scope.cap_source();
        credit.with_inner_mut(|inner| match &mut inner.debit {
            Some(debit) => {
                let ledger = debit.capacity().get();
                let refused = |used| ledger.over_budget_error(count, role, used, extra);
                let Ok(extra_u64) = u64::try_from(extra) else {
                    ledger.record_refusal();
                    return Err(refused(ledger.used()));
                };
                ledger.reserve(extra_u64, extra_u64).map_err(refused)?;
                debit.bytes = debit.bytes.saturating_add(extra_u64);
                inner.remaining = inner.remaining.saturating_add(extra);
                Ok(())
            }
            None => {
                let next = inner.remaining.saturating_add(extra);
                if next > limit {
                    return Err(cap_source.over_limit(count, role, next));
                }
                inner.remaining = next;
                Ok(())
            }
        })
    }

    /// Drop `vec` and return its freed debit to this sink's pre-reserved credit.
    /// Verifies `owner.credit_id == self.credit_id` in pre-reserved mode so
    /// foreign or untracked vectors cannot inject credit.
    pub fn reclaim_scratch<T>(&mut self, vec: AdmittedVec<T>) -> Result<()> {
        let (values, mut owner) = vec.into_parts();
        // Release the physical buffer before reclaiming its debit.
        drop(values);
        let reclaimed = owner.bytes;
        if reclaimed == 0 {
            return Ok(());
        }
        let Some(credit) = self.credit.as_mut() else {
            drop(owner);
            return Ok(());
        };
        if owner.credit_id == 0 || owner.credit_id != credit.credit_id() {
            drop(owner);
            return Err(state_protocol_error(
                self.role,
                "scratch allocation does not belong to this pre-reserved credit",
            ));
        }
        owner.original = None;
        owner.bytes = 0;
        owner.credit_id = 0;
        credit.with_inner_mut(|inner| {
            if let Some(debit) = &mut inner.debit {
                debit.bytes = debit.bytes.saturating_add(reclaimed);
            }
            inner.remaining = inner.remaining.saturating_add(u128::from(reclaimed));
        });
        Ok(())
    }

    /// Charge Numeric's live spill allocations to this sink's ledger, carving
    /// from pre-reserved credit when this sink is pre-reserved (`V-06`).
    pub fn admit_wide_spill(&mut self) -> Result<volas_numeric::SpillBudget> {
        if let BudgetLedger::Unbounded { limit } = self.scope.ledger() {
            return Ok(volas_numeric::SpillBudget::new(*limit));
        }
        let capacity = self.scope.state_capacity(self.role)?;
        let header_bytes = LEDGER_SPILL_HEADER_BYTES;
        if self.credit.as_ref().is_some() {
            let header = self.carve_owner(1, header_bytes)?;
            let shared = self
                .credit
                .as_mut()
                .expect("pre-reserved credit")
                .promote_shared();
            let account: Arc<dyn volas_numeric::SpillAccount> =
                Arc::new(PreReservedSpill::new(shared, capacity, header));
            return Ok(volas_numeric::SpillBudget::with_account(account));
        }
        let account = capacity.get().try_cached_spill(|| {
            let header = self.carve_owner(1, header_bytes)?;
            Ok(Arc::new(LedgerSpill::new(capacity.clone(), header)))
        })?;
        Ok(volas_numeric::SpillBudget::with_account(account))
    }

    #[inline]
    fn refund_owned_credit(&mut self) {
        if let SinkCredit::Owned(credit) = std::mem::replace(&mut self.credit, SinkCredit::None) {
            credit.refund_on_drop();
        }
    }
}

impl Drop for AllocSink<'_, '_> {
    #[inline]
    fn drop(&mut self) {
        self.refund_owned_credit();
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
