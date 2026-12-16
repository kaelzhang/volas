//! Capacity claimed by state storage from a materialization plan.

use std::alloc::{alloc, Layout};
use std::num::NonZeroUsize;
use std::ptr::NonNull;
use std::sync::atomic::{fence, AtomicU64, AtomicUsize, Ordering};

use crate::Result;

mod cold;
pub(super) use cold::Ticket;
use cold::ColdCredit;

use super::budget::CapSource;
use super::{reservation_error, AdmittedWorkspace, MemoryBudget};

/// Bytes held in a budget or in one admitted portion of a plan.
///
/// Tracks one unified ledger for `used` (`plan_committed + reservation_committed +
/// live StateShare bytes`) alongside sub-counters for `plan_committed`
/// ([`super::BudgetScope`] / [`super::AdmittedPlan`]) and `reservation_committed`
/// ([`super::MemoryReservation`]). `StateShare` allocations update `used` via RAII
/// `Credit::drop`.
#[derive(Debug)]
pub(super) struct Capacity {
    limit: u64,
    parent_limit: u128,
    cap_source: CapSource,
    budget_ledger: bool,
    used: AtomicU64,
    plan_committed: AtomicU64,
    reservation_committed: AtomicU64,
}

impl Capacity {
    pub(super) fn new(
        limit: u64,
        plan_committed: u64,
        parent_limit: u128,
        cap_source: CapSource,
        budget_ledger: bool,
    ) -> Self {
        Self {
            limit,
            parent_limit,
            cap_source,
            budget_ledger,
            used: AtomicU64::new(plan_committed),
            plan_committed: AtomicU64::new(plan_committed),
            reservation_committed: AtomicU64::new(0),
        }
    }

    pub(super) fn parent_limit(&self) -> u128 {
        self.parent_limit
    }

    pub(super) fn cap_source(&self) -> CapSource {
        self.cap_source
    }

    pub(super) fn over_budget_error(
        &self,
        count: usize,
        role: &'static str,
        used: u64,
        peak: u128,
    ) -> crate::VolasError {
        if self.budget_ledger {
            self.cap_source.over_limit(count, role, u128::from(used).saturating_add(peak))
        } else {
            self.cap_source.workspace_exhausted(count, role)
        }
    }

    pub(super) fn used(&self) -> u64 {
        self.used.load(Ordering::Relaxed)
    }

    pub(super) fn plan_committed(&self) -> u64 {
        self.plan_committed.load(Ordering::Relaxed)
    }

    pub(super) fn state_committed(&self) -> u64 {
        self.used
            .load(Ordering::Relaxed)
            .saturating_sub(self.plan_committed.load(Ordering::Relaxed))
            .saturating_sub(self.reservation_committed.load(Ordering::Relaxed))
    }

    pub(super) fn reserve(&self, peak: u64, retained: u64) -> std::result::Result<(), u64> {
        let peak = peak.max(retained);
        self.used
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                (peak <= self.limit.saturating_sub(used)).then(|| used.saturating_add(retained))
            })
            .map(drop)
    }

    pub(super) fn refund(&self, bytes: u64) {
        self.used.fetch_sub(bytes, Ordering::Relaxed);
    }

    pub(super) fn can_adopt_reservation(&self, budget: &MemoryBudget, bytes: u64) -> bool {
        self.used() == bytes
            && self.reservation_committed.load(Ordering::Relaxed) == bytes
            && self.limit as u128 == budget.ceiling()
            && self.parent_limit == budget.limit()
            && self.cap_source == budget.cap_source()
    }

    pub(super) fn reserve_reservation(&self, bytes: u64) -> std::result::Result<(), u64> {
        self.reserve(bytes, bytes)?;
        if bytes > 0 {
            self.reservation_committed.fetch_add(bytes, Ordering::Relaxed);
        }
        Ok(())
    }

    pub(super) fn reservation_to_plan(&self, bytes: u64) {
        self.reservation_committed.fetch_sub(bytes, Ordering::Relaxed);
        self.plan_committed.fetch_add(bytes, Ordering::Relaxed);
    }

    pub(super) fn plan_to_reservation(&self, bytes: u64) {
        self.plan_committed.fetch_sub(bytes, Ordering::Relaxed);
        self.reservation_committed.fetch_add(bytes, Ordering::Relaxed);
    }

    fn state_to_reservation(&self, bytes: u64) {
        self.reservation_committed.fetch_add(bytes, Ordering::Relaxed);
    }

    pub(super) fn refund_reservation(&self, bytes: u64) {
        if bytes > 0 {
            self.reservation_committed.fetch_sub(bytes, Ordering::Relaxed);
            self.used.fetch_sub(bytes, Ordering::Relaxed);
        }
    }

    pub(super) fn reserve_plan(&self, peak: u64, retained: u64) -> std::result::Result<(), u64> {
        self.reserve(peak, retained)?;
        if retained > 0 {
            self.plan_committed.fetch_add(retained, Ordering::Relaxed);
        }
        Ok(())
    }

    pub(super) fn refund_plan(&self, bytes: u64) {
        if bytes > 0 {
            self.plan_committed.fetch_sub(bytes, Ordering::Relaxed);
            self.used.fetch_sub(bytes, Ordering::Relaxed);
        }
    }

    pub(super) fn restore_plan(&self, bytes: u64) {
        if bytes > 0 {
            self.plan_committed.fetch_add(bytes, Ordering::Relaxed);
            self.used.fetch_add(bytes, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod capacity_tests {
    use super::{CapSource, Capacity};

    #[test]
    fn capacity_reserve_enforces_peak_at_least_retained() {
        let cap = Capacity::new(100, 0, 100, CapSource::ExplicitCap { cap: 100, host: 100 }, true);
        assert!(cap.reserve(50, 200).is_err());
        assert_eq!(cap.used(), 0);
    }

    #[test]
    fn capacity_reserve_saturates_when_used_exceeds_limit() {
        let cap = Capacity::new(100, 0, 100, CapSource::ExplicitCap { cap: 100, host: 100 }, true);
        cap.restore_plan(150);
        assert_eq!(cap.used(), 150);
        assert_eq!(cap.reserve(1, 1), Err(150));
        assert_eq!(cap.used(), 150);
    }
}

struct Credit {
    capacity: StateShare<Capacity>,
    bytes: u64,
}

impl Credit {
    fn reserve(
        capacity: &StateShare<Capacity>,
        count: usize,
        bytes: u64,
        resident: u128,
        role: &'static str,
    ) -> Result<Self> {
        let peak_u128 = u128::from(bytes).saturating_add(resident);
        let Ok(peak) = u64::try_from(peak_u128) else {
            let cap = capacity.get();
            return Err(cap.over_budget_error(count, role, cap.used(), peak_u128));
        };
        capacity
            .get()
            .reserve(peak, bytes)
            .map_err(|used| capacity.get().over_budget_error(count, role, used, peak_u128))?;
        Ok(Self {
            capacity: capacity.clone(),
            bytes,
        })
    }

    fn split(&mut self, bytes: u64) -> Self {
        self.bytes -= bytes;
        Self {
            capacity: self.capacity.clone(),
            bytes,
        }
    }
}

impl Drop for Credit {
    fn drop(&mut self) {
        self.capacity.get().refund(self.bytes);
    }
}

impl MemoryBudget {
    /// Admit one shared state value directly on the caller's ledger.
    #[doc(hidden)]
    pub fn share_state<T>(&mut self, role: &'static str, resident: u128, value: T) -> Result<StateShare<T>> {
        self.share_state_bytes(role, resident, 0, value)
    }

    /// Adopt an already allocated payload and give its shared owner the
    /// capacity credit for both the header and the vector.
    #[doc(hidden)]
    pub fn adopt_state_vec<T>(&mut self, role: &'static str, values: Vec<T>) -> Result<StateShare<Vec<T>>> {
        let bytes = values.capacity() as u128 * size_of::<T>() as u128;
        self.share_state_bytes(role, 0, bytes, values)
    }

    fn share_state_bytes<T>(
        &mut self, role: &'static str, resident: u128, payload_bytes: u128, value: T,
    ) -> Result<StateShare<T>> {
        if self.state_capacity.is_some() || self.cold_bytes() != 0 {
            return self.adopt_state(role, resident, payload_bytes, value);
        }
        let bytes = payload_bytes.saturating_add(StateShare::<T>::header_bytes(true) as u128);
        self.check_transient(1, resident.saturating_add(bytes), role)?;
        let bytes = u64::try_from(bytes).map_err(|_| super::capacity_overflow(role))?;
        let ticket = Ticket::new();
        let state = StateShare::try_cold(value, ticket, bytes, role)?;
        self.cold_state = Some(ticket);
        Ok(state)
    }

    /// Move an existing payload directly onto the caller's state ledger.
    #[doc(hidden)]
    pub fn adopt_state<T>(
        &mut self, role: &'static str, resident: u128, payload_bytes: u128, value: T,
    ) -> Result<StateShare<T>> {
        let bytes = payload_bytes.saturating_add(share_bytes::<T>() as u128);
        self.check_transient(1, resident.saturating_add(bytes), role)?;
        let bytes = u64::try_from(bytes).map_err(|_| super::capacity_overflow(role))?;
        // Allocate the candidate before promoting a cold credit. A refusal of
        // either allocation leaves the old credit and physical owner in place.
        let state = StateShare::try_new(value, None, role)?;
        let capacity = self.state_capacity(role)?;
        let mut budget = Credit::reserve(&capacity, 1, bytes, resident, role)?;
        let charge = StateCharge {
            _local: budget.split(0),
            _budget: Some(budget),
            _upstream: None,
        };
        // SAFETY: The newly allocated state has not been shared or published.
        unsafe { state.block().as_mut().charge = Some(charge) };
        Ok(state)
    }
}

/// Charge kept by the physical owner. Allocations from a subplan also keep its
/// portion of the upstream plan occupied until the last owner releases it.
#[doc(hidden)]
pub struct StateCharge {
    _local: Credit,
    _budget: Option<Credit>,
    _upstream: Option<StateShare<Credit>>,
}

/// A single-use grant from an upstream operation.
#[doc(hidden)]
pub struct StateCredit {
    role: &'static str,
    credit: Option<Credit>,
    budget: Option<StateShare<Capacity>>,
}

impl StateCredit {
    pub(super) fn reserve(
        role: &'static str,
        resident: u128,
        bytes: u128,
        workspace: &AdmittedWorkspace,
    ) -> Result<Self> {
        workspace.check(1, resident.saturating_add(bytes))?;
        let bytes = u64::try_from(bytes)
            .map_err(|_| workspace.cap_source().workspace_exhausted(1, role))?;
        let capacity = workspace.state_capacity(role)?;
        let occupied = u128::from(capacity.get().limit).saturating_sub(workspace.capacity());
        let credit = Credit::reserve(capacity, 1, bytes, resident.saturating_add(occupied), role)?;
        Ok(Self {
            role,
            credit: Some(credit),
            budget: workspace.state_budget().cloned(),
        })
    }
}

pub(super) fn state_protocol_error(role: &str, detail: &str) -> crate::VolasError {
    crate::VolasError::Value(format!("{role}: {detail}"))
}

/// An exclusive share of a plan for simultaneously resident state buffers.
#[doc(hidden)]
pub struct StateWorkspace {
    role: &'static str,
    capacity: StateShare<Capacity>,
    budget: Option<StateShare<Capacity>>,
    upstream: Option<StateShare<Credit>>,
    local_resident: u128,
    budget_resident: u128,
}

impl StateWorkspace {
    fn new(
        role: &'static str,
        bytes: u128,
        parent_limit: u128,
        cap_source: CapSource,
        budget: Option<StateShare<Capacity>>,
    ) -> Result<Self> {
        let bytes = u64::try_from(bytes).map_err(|_| {
            cap_source.workspace_exhausted(1, role)
        })?;
        Ok(Self {
            role,
            capacity: StateShare::try_new(
                Capacity::new(bytes, 0, parent_limit, cap_source, false),
                None,
                role,
            )?,
            budget,
            upstream: None,
            local_resident: 0,
            budget_resident: 0,
        })
    }

    /// Admit the simultaneous peak. The budget is charged as buffers are allocated.
    pub fn admit(
        role: &'static str,
        resident: u128,
        bytes: u128,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        budget.check_transient(1, resident.saturating_add(bytes), role)?;
        let parent_limit = budget.limit();
        let cap_source = budget.cap_source();
        let mut workspace = Self::new(
            role,
            bytes,
            parent_limit,
            cap_source,
            Some(budget.state_capacity(role)?),
        )?;
        workspace.budget_resident = resident;
        Ok(workspace)
    }

    /// Redeem one upstream grant. A spent grant cannot be used again, even
    /// after all its buffers have been released.
    pub fn admit_in(grant: &mut StateCredit) -> Result<Self> {
        let credit = grant.credit.as_ref().ok_or_else(|| {
            state_protocol_error(grant.role, "state grant already redeemed")
        })?;
        let mut workspace = Self::new(
            grant.role,
            u128::from(credit.bytes),
            credit.capacity.get().parent_limit(),
            credit.capacity.get().cap_source(),
            None,
        )?;
        workspace.upstream = Some(StateShare::try_new_with(
            || grant.credit.take().expect("state grant was checked"), None, grant.role,
        )?);
        workspace.budget = grant.budget.take();
        Ok(workspace)
    }

    /// Share the upstream accounting for a phased operation whose earlier
    /// allocations can stay resident while it builds replacement buffers.
    #[doc(hidden)]
    pub fn within(role: &'static str, workspace: &AdmittedWorkspace) -> Result<Self> {
        let capacity = workspace.state_capacity(role)?.clone();
        let local_resident = u128::from(capacity.get().limit).saturating_sub(workspace.capacity());
        Ok(Self {
            role,
            capacity,
            budget: workspace.state_budget().cloned(),
            upstream: None,
            local_resident,
            budget_resident: 0,
        })
    }

    #[doc(hidden)]
    pub fn shares_capacity(&self, workspace: &AdmittedWorkspace) -> bool {
        workspace.state_capacity(self.role)
            .is_ok_and(|capacity| self.capacity.identity() == capacity.identity())
    }

    #[doc(hidden)]
    pub fn set_phase(&mut self, workspace: &AdmittedWorkspace) -> Result<()> {
        if self.capacity.identity() != workspace.state_capacity(self.role)?.identity() {
            return Err(state_protocol_error(self.role, "phase belongs to a different state ledger"));
        }
        self.local_resident =
            u128::from(self.capacity.get().limit).saturating_sub(workspace.capacity());
        Ok(())
    }

    #[doc(hidden)]
    pub fn claim(&mut self, count: usize, bytes: u128) -> Result<StateReservation<'_>> {
        self.claim_with_resident(count, bytes, 0)
    }

    #[doc(hidden)]
    pub fn claim_with_resident(
        &mut self,
        count: usize,
        bytes: u128,
        resident: u128,
    ) -> Result<StateReservation<'_>> {
        let resident = resident.saturating_add(self.local_resident);
        let peak = bytes.saturating_add(resident);
        let cap = self.capacity.get();
        let used = cap.used();
        if peak > u128::from(cap.limit.saturating_sub(used)) {
            return Err(cap.over_budget_error(count, self.role, used, peak));
        }
        let bytes = bytes as u64;
        let local = Credit::reserve(&self.capacity, count, bytes, resident, self.role)?;
        let budget = self
            .budget
            .as_ref()
            .map(|budget| Credit::reserve(budget, count, bytes, self.budget_resident, self.role))
            .transpose()?;
        let charge = StateCharge {
            _local: local,
            _budget: budget,
            _upstream: self.upstream.clone(),
        };
        Ok(StateReservation {
            workspace: self,
            charge,
            unused: bytes,
            pending: 0,
        })
    }

    #[doc(hidden)]
    pub fn owns<T>(&self, share: &StateShare<T>) -> bool {
        share
            .charge()
            .is_some_and(|charge| charge._local.capacity.identity() == self.capacity.identity())
    }
}

/// A fallible allocation group. Unattached storage remains private to the
/// group until it is moved into its charged owner.
#[doc(hidden)]
pub struct StateReservation<'a> {
    workspace: &'a mut StateWorkspace,
    charge: StateCharge,
    unused: u64,
    pending: u64,
}

impl StateReservation<'_> {
    /// Preflight an entire owner before it begins allocating from this claim.
    #[doc(hidden)]
    pub fn check_capacity(&self, count: usize, bytes: u128) -> Result<()> {
        if bytes > u128::from(self.unused) {
            let capacity = self.workspace.capacity.get();
            return Err(capacity.over_budget_error(
                count, self.workspace.role, capacity.used(), bytes - u128::from(self.unused),
            ));
        }
        Ok(())
    }

    fn hold(&mut self, bytes: u64) -> Result<()> {
        self.unused = self
            .unused
            .checked_sub(bytes)
            .ok_or_else(|| state_protocol_error(self.workspace.role, "allocation exceeds the state claim"))?;
        Ok(())
    }

    fn allocate(&mut self, bytes: usize) -> Result<()> {
        self.hold(bytes as u64)?;
        self.pending += bytes as u64;
        Ok(())
    }

    #[doc(hidden)]
    pub fn alloc_vec<T>(&mut self, count: usize) -> Result<Vec<T>> {
        let role = self.workspace.role;
        let layout = Layout::array::<T>(count).map_err(|_| super::capacity_overflow(role))?;
        let bytes = layout.size();
        self.allocate(bytes)?;
        let mut values = Vec::new();
        let reserve = values.try_reserve_exact(count).map_err(|_| reservation_error(count, role))
            .and_then(|()| self.allocate(values.capacity() * size_of::<T>() - bytes));
        if let Err(error) = reserve {
            self.pending -= bytes as u64;
            self.unused += bytes as u64;
            return Err(error);
        }
        Ok(values)
    }

    #[doc(hidden)]
    pub fn adopt_vec<T>(&mut self, values: &Vec<T>) -> Result<()> {
        self.allocate(values.capacity().saturating_mul(size_of::<T>()))
    }

    #[doc(hidden)]
    pub fn alloc_box<T>(&mut self, value: T) -> Result<Box<T>> {
        let bytes = size_of::<T>() as u64;
        self.allocate(size_of::<T>())?;
        try_box(value, self.workspace.role).inspect_err(|_| {
            self.pending -= bytes;
            self.unused += bytes;
        })
    }

    #[doc(hidden)]
    pub fn share<T>(&mut self, value: T) -> Result<StateShare<T>> {
        self.allocate(share_bytes::<T>())?;
        let state = StateShare::try_new(value, None, self.workspace.role).inspect_err(|_| {
            let bytes = share_bytes::<T>() as u64;
            self.pending -= bytes;
            self.unused += bytes;
        })?;
        // SAFETY: The newly allocated state has not been shared or published.
        unsafe { state.block().as_mut().charge = Some(self.charge()) };
        Ok(state)
    }

    #[doc(hidden)]
    pub fn charge(&mut self) -> StateCharge {
        let bytes = std::mem::take(&mut self.pending);
        StateCharge {
            _local: self.charge._local.split(bytes),
            _budget: self
                .charge
                ._budget
                .as_mut()
                .map(|credit| credit.split(bytes)),
            _upstream: self.charge._upstream.clone(),
        }
    }
}

#[doc(hidden)]
pub fn try_box<T>(value: T, role: &'static str) -> Result<Box<T>> {
    try_box_with(|| value, role)
}

fn try_box_with<T>(value: impl FnOnce() -> T, role: &'static str) -> Result<Box<T>> {
    let layout = Layout::new::<T>();
    if layout.size() == 0 {
        return Ok(Box::new(value()));
    }
    // SAFETY: Layout::new describes T exactly. After initialization Box
    // owns the value and frees it with the same global allocator and layout.
    unsafe {
        let ptr =
            NonNull::new(alloc(layout).cast::<T>()).ok_or_else(|| reservation_error(1, role))?;
        let mut storage = Box::from_raw(ptr.cast::<std::mem::MaybeUninit<T>>().as_ptr());
        storage.write(value());
        Ok(storage.assume_init())
    }
}

/// Layout of a shared allocation including its reference count and padding.
#[doc(hidden)]
pub const fn share_bytes<T>() -> usize {
    Layout::new::<SharedBlock<T>>().size()
}

struct SharedBlock<T> {
    refs: AtomicUsize,
    value: T,
    charge: Option<StateCharge>,
}

/// One allocation carries the first share and its independently tracked credit.
#[repr(C)]
struct ColdBlock<T> {
    credit: ColdCredit,
    state: SharedBlock<T>,
}

#[cfg(any(test, volas_test_work))]
mod release_watch {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};

    static COUNT: AtomicUsize = AtomicUsize::new(0);
    static WATCHERS: OnceLock<Mutex<HashMap<usize, Arc<AtomicBool>>>> = OnceLock::new();

    fn table() -> &'static Mutex<HashMap<usize, Arc<AtomicBool>>> {
        WATCHERS.get_or_init(|| Mutex::new(HashMap::new()))
    }

    pub(super) fn register(id: usize) -> Arc<AtomicBool> {
        let mut map = table().lock().expect("release watcher lock");
        map.entry(id)
            .or_insert_with(|| {
                COUNT.fetch_add(1, Ordering::Relaxed);
                Arc::new(AtomicBool::new(false))
            })
            .clone()
    }

    pub(super) fn notify(id: usize) {
        if COUNT.load(Ordering::Relaxed) == 0 {
            return;
        }
        let watcher = table().lock().expect("release watcher lock").remove(&id);
        if let Some(flag) = watcher {
            COUNT.fetch_sub(1, Ordering::Relaxed);
            flag.store(true, Ordering::Release);
        }
    }
}

/// Reference-counted state allocation with a fallible constructor. There are
/// no weak references, so uniqueness requires only a single acquire load.
#[doc(hidden)]
pub struct StateShare<T>(NonNull<SharedBlock<T>>);

// SAFETY: like Arc, shared access needs Sync and the last release can drop T
// from any owning thread, so both Send and Sync are required.
unsafe impl<T: Send + Sync> Send for StateShare<T> {}
// SAFETY: all mutation of T requires exclusive ownership of the allocation.
unsafe impl<T: Send + Sync> Sync for StateShare<T> {}

// SharedBlock alignment leaves one low address bit for the cold allocation.
const COLD: usize = 1;

impl<T> StateShare<T> {
    #[doc(hidden)]
    pub fn try_new(value: T, charge: Option<StateCharge>, role: &'static str) -> Result<Self> {
        Self::try_new_with(|| value, charge, role)
    }

    fn try_new_with(value: impl FnOnce() -> T, charge: Option<StateCharge>, role: &'static str) -> Result<Self> {
        let block = try_box_with(
            || SharedBlock { refs: AtomicUsize::new(1), value: value(), charge },
            role,
        )?;
        Ok(Self(NonNull::from(Box::leak(block))))
    }

    /// Layout used when the first shared state carries the cold credit.
    #[doc(hidden)]
    pub const fn cold_allocation_layout() -> Layout {
        Layout::new::<ColdBlock<T>>()
    }

    const fn header_bytes(cold: bool) -> usize {
        if cold { Self::cold_allocation_layout().size() } else { share_bytes::<T>() }
    }

    /// Heap capacity of this share's owner, including a cold credit if present.
    #[doc(hidden)]
    pub fn allocated_header_bytes(&self) -> usize {
        Self::header_bytes(self.0.addr().get() & COLD != 0)
    }

    fn try_cold(value: T, ticket: Ticket, bytes: u64, role: &'static str) -> Result<Self> {
        let block = try_box(ColdBlock {
            credit: ColdCredit::new(ticket, bytes),
            state: SharedBlock { refs: AtomicUsize::new(1), value, charge: None },
        }, role)?;
        let block = Box::into_raw(block);
        // SAFETY: The registered credit stays at this address until the last
        // reference releases the block. Both fields have been initialized.
        unsafe {
            ColdCredit::register(NonNull::new_unchecked(&raw mut (*block).credit));
            let state = NonNull::new_unchecked(&raw mut (*block).state);
            Ok(Self(state.map_addr(|address| address | NonZeroUsize::MIN)))
        }
    }

    fn block(&self) -> NonNull<SharedBlock<T>> {
        self.0.map_addr(|address| NonZeroUsize::new(address.get() & !COLD).expect("block address"))
    }

    fn cold_block(&self) -> Option<NonNull<ColdBlock<T>>> {
        if self.0.addr().get() & COLD == 0 {
            return None;
        }
        // SAFETY: The tag identifies the state field in a live ColdBlock<T>.
        Some(unsafe {
            self.block().cast::<u8>().sub(std::mem::offset_of!(ColdBlock<T>, state)).cast()
        })
    }

    pub(super) fn cold_ticket(&self) -> Option<Ticket> {
        // SAFETY: This share keeps the block alive.
        self.cold_block().map(|block| unsafe { block.as_ref().credit.ticket() })
    }

    fn charge(&self) -> Option<&StateCharge> {
        // SAFETY: This handle owns one live strong reference.
        unsafe { self.block().as_ref().charge.as_ref() }
    }

    pub(super) fn charged_bytes_on(&self, capacity: &StateShare<Capacity>) -> u128 {
        if let Some(block) = self.cold_block() {
            // SAFETY: The share keeps the block alive during the credit lookup.
            return u128::from(unsafe { block.as_ref().credit.charged_bytes_on(capacity) });
        }
        self.charge()
            .and_then(|charge| charge._budget.as_ref())
            .filter(|credit| credit.capacity.identity() == capacity.identity())
            .map_or(0, |credit| u128::from(credit.bytes))
    }

    /// Shared standalone credit stays with the original owner's allocation.
    #[doc(hidden)]
    pub fn has_shared_budget_credit(&mut self) -> bool {
        // SAFETY: This handle keeps the allocation alive. With one strong
        // reference an exclusive borrow prevents any concurrent new alias.
        if unsafe { self.block().as_ref().refs.load(Ordering::Acquire) } == 1 {
            return false;
        }
        if let Some(cold) = self.cold_block() {
            // SAFETY: The cold credit remains live as long as this handle.
            return unsafe { cold.as_ref().credit.has_budget_credit() };
        }
        self.charge().and_then(|charge| charge._budget.as_ref()).is_some_and(|credit| credit.bytes != 0)
    }

    /// Remove a standalone credit once an exclusive value has landed in a holder.
    /// A credit on the holder's ledger is reclassified without changing its total.
    /// A credit on another ledger is refunded after the holder has admitted the value.
    pub(super) fn settle_budget_credit(&mut self, capacity: &StateShare<Capacity>) -> u64 {
        // SAFETY: One reference and an exclusive borrow let us take the block's
        // charge without touching values or credits still owned by another reader.
        let credit = unsafe {
            let mut block = self.block();
            if block.as_ref().refs.load(Ordering::Acquire) != 1 {
                return 0;
            }
            if let Some(cold) = self.cold_block() {
                cold.as_ref().credit.take()
            } else {
                block.as_mut().charge.as_mut().and_then(|charge| charge._budget.take())
            }
        };
        let Some(mut credit) = credit else { return 0; };
        if credit.capacity.identity() != capacity.identity() {
            return 0;
        }
        let bytes = std::mem::take(&mut credit.bytes);
        capacity.get().state_to_reservation(bytes);
        bytes
    }

    #[doc(hidden)]
    pub fn try_unwrap(self) -> std::result::Result<T, Self> {
        // SAFETY: the handle owns a live reference. If that is the only
        // reference, no other thread can acquire one after the load.
        unsafe {
            if self.block().as_ref().refs.load(Ordering::Acquire) != 1 {
                return Err(self);
            }
            let ptr = self.block().as_ptr();
            let cold = self.cold_block();
            #[cfg(any(test, volas_test_work))]
            self.observe_release();
            std::mem::forget(self);
            let SharedBlock { value, .. } = if let Some(block) = cold {
                block.as_ref().credit.ticket().detach();
                let ColdBlock { state, .. } = *Box::from_raw(block.as_ptr());
                state
            } else {
                *Box::from_raw(ptr)
            };
            Ok(value)
        }
    }

    #[doc(hidden)]
    pub fn get(&self) -> &T {
        // SAFETY: this handle owns one live strong reference.
        unsafe { &self.block().as_ref().value }
    }

    #[doc(hidden)]
    pub fn get_mut(&mut self) -> Option<&mut T> {
        // SAFETY: the handle is live. With one strong reference and an
        // exclusive borrow of it, no other handle or active borrow can exist.
        unsafe {
            let mut block = self.block();
            if block.as_ref().refs.load(Ordering::Acquire) == 1 {
                Some(&mut block.as_mut().value)
            } else {
                None
            }
        }
    }

    #[cfg(any(test, volas_test_work))]
    #[doc(hidden)]
    pub fn is_released(&self) -> impl Fn() -> bool + use<T> {
        let release = release_watch::register(self.identity());
        move || release.load(Ordering::Acquire)
    }

    #[cfg(any(test, volas_test_work))]
    fn observe_release(&self) {
        release_watch::notify(self.identity());
    }

    #[doc(hidden)]
    pub fn identity(&self) -> usize {
        self.block().as_ptr().addr()
    }
}

impl super::MemoryReservation {
    /// Return temporary reservation credit to the surrounding operation.
    #[doc(hidden)]
    pub fn return_to_plan(self) {
        self.commit_to_plan();
    }

    /// Publish a resident allocation while the candidate is still charged to its
    /// rollback scope. A successful callback transfers plan credit on the same
    /// ledger and releases any former credit on a different ledger.
    #[doc(hidden)]
    pub fn publish_from_scope<E: From<crate::VolasError>>(
        &mut self,
        mut scope: super::BudgetScope<'_>,
        count: usize,
        peak: u128,
        retained: u128,
        role: &'static str,
        publish: impl FnOnce(&mut super::MemoryBudget) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        let covered = self.covered_bytes(&scope);
        let extra = peak.max(retained).saturating_sub(covered);
        let active = super::MemoryReservation::active_plan_bytes(&scope);
        let workspace = scope.added_bytes().min(active);
        scope.charge_persistent(count, extra.saturating_sub(workspace), role)?;
        let ledger = Self::try_reserve(&mut scope, count, 0, role)?;
        let candidate = Self::hold_plan_bytes(&mut scope, retained.saturating_sub(covered), role)?;
        let before_publish = Self::active_plan_bytes(&scope);
        publish(&mut scope)?;
        let published = Self::active_plan_bytes(&scope).saturating_sub(before_publish);
        if covered != 0 {
            std::mem::take(self).commit_to_plan();
        }
        candidate.commit_to_plan();
        *self = if retained == 0 {
            ledger
        } else {
            Self::hold_plan_bytes(&mut scope, retained, role)
                .expect("publication preflight funds the resident allocation")
        };
        scope.commit_net(count, published, role).expect("callback plan credit is retained");
        Ok(())
    }
}

impl<T> std::ops::Deref for StateShare<T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.get()
    }
}

impl<T> Clone for StateShare<T> {
    fn clone(&self) -> Self {
        // SAFETY: our reference keeps the block alive during the increment.
        let old = unsafe { self.block().as_ref().refs.fetch_add(1, Ordering::Relaxed) };
        if old > isize::MAX as usize {
            std::process::abort(); // LCOV_EXCL_LINE (strong references exceed the address space)
        }
        Self(self.0)
    }
}

impl<T> Drop for StateShare<T> {
    fn drop(&mut self) {
        // SAFETY: this handle owns one reference. Only the last drop can
        // reclaim the original Box after synchronizing with other releases.
        unsafe {
            let block = self.block();
            if block.as_ref().refs.fetch_sub(1, Ordering::Release) == 1 {
                fence(Ordering::Acquire);
                #[cfg(any(test, volas_test_work))]
                self.observe_release();
                if let Some(cold) = self.cold_block() {
                    cold.as_ref().credit.ticket().detach();
                    drop(Box::from_raw(cold.as_ptr()));
                } else {
                    drop(Box::from_raw(block.as_ptr()));
                }
            }
        }
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for StateShare<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.get().fmt(f)
    }
}

#[cfg(test)]
#[test]
fn zero_sized_state_allocations_and_debug_views_preserve_the_ledger() {
    let mut budget = MemoryBudget::with_cap(Some(32));
    let mut workspace = StateWorkspace::admit("zero sized state", 0, 0, &mut budget).unwrap();
    let mut claim = workspace.claim(1, 0).unwrap();
    assert_eq!(size_of_val(&*claim.alloc_box(()).unwrap()), 0);
    assert_eq!(budget.committed(), 0);
    assert!(format!("{budget:?}").contains("used: 0"));
}

#[cfg(test)]
mod release_tests {
    use super::*;

    #[test]
    fn observing_release_preserves_unique_mutation_and_real_aliasing() {
        let mut budget = MemoryBudget::host_default();
        let mut state = budget.share_state("watched state", 0, 7u64).unwrap();
        let released = state.is_released();
        assert_eq!(state.get_mut().map(|value| *value), Some(7));
        *state.get_mut().unwrap() = 19;
        let mut alias = state.clone();
        assert!(state.get_mut().is_none());
        assert!(alias.get_mut().is_none());
        assert!(!released());
        drop(state);
        assert_eq!(alias.get_mut().map(|value| *value), Some(19));
        assert!(!released());
        assert_eq!(alias.try_unwrap().ok(), Some(19));
        assert!(released());
        assert_eq!(budget.committed(), 0);

        let state = budget.share_state("watched state", 0, 23u64).unwrap();
        let released = state.is_released();
        drop(state);
        assert!(released());
        assert_eq!(budget.committed(), 0);
    }
}
