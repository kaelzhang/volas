//! Capacity claimed by state storage from a materialization plan.

use std::alloc::{alloc, dealloc, Layout};
use std::num::NonZeroUsize;
use std::ptr::NonNull;
use std::sync::atomic::{fence, AtomicU64, AtomicUsize, Ordering};

use crate::Result;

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

    pub(super) fn reserve_reservation(&self, bytes: u64) -> std::result::Result<(), u64> {
        self.reserve(bytes, bytes)?;
        if bytes > 0 {
            self.reservation_committed.fetch_add(bytes, Ordering::Relaxed);
        }
        Ok(())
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
        let bytes = share_bytes::<T>() as u64;
        self.check_transient(1, resident.saturating_add(u128::from(bytes)), role)?;
        let Some(capacity) = &self.state_capacity else {
            let (capacity, mut state) = StateShare::try_pair_with_ledger(
                value, self.new_state_capacity(), role,
            )?;
            let credit = Credit::reserve(&capacity, 1, bytes, resident, role)?;
            state.set_paired_credit(credit);
            self.inline_plan_committed = 0;
            self.state_capacity = Some(capacity);
            return Ok(state);
        };
        let mut budget = Credit::reserve(capacity, 1, bytes, resident, role)?;
        let charge = StateCharge {
            _local: budget.split(0),
            _budget: Some(budget),
            _upstream: None,
        };
        StateShare::try_new(value, Some(charge), role)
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
    budget_resident: u128,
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
            budget_resident: 0,
        })
    }

    /// Admit independently owned persistent state on the caller's ledger.
    #[doc(hidden)]
    pub fn from_budget(
        role: &'static str,
        resident: u128,
        bytes: u128,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        budget.check_transient(1, resident.saturating_add(bytes), role)?;
        let local = StateShare::try_new(
            Capacity::new(bytes as u64, 0, budget.limit(), budget.cap_source(), false),
            None,
            role,
        )?;
        let credit = Credit::reserve(&local, 1, bytes as u64, 0, role)?;
        Ok(Self {
            role,
            credit: Some(credit),
            budget: Some(budget.state_capacity(role)?),
            budget_resident: resident,
        })
    }

    pub(super) fn into_charge(mut self, bytes: u64) -> Result<StateCharge> {
        let mut grant = self.credit.take().ok_or_else(|| reservation_error(1, self.role))?;
        if bytes > grant.bytes {
            return Err(grant.capacity.get().cap_source.workspace_exhausted(1, self.role));
        }
        let budget = self.budget.as_ref()
            .map(|capacity| Credit::reserve(capacity, 1, bytes, self.budget_resident, self.role))
            .transpose()?;
        Ok(StateCharge {
            _local: grant.split(bytes),
            _budget: budget,
            _upstream: None,
        })
    }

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
        upstream: Option<StateShare<Credit>>,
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
            upstream,
            local_resident: 0,
            budget_resident: 0,
        })
    }

    /// Admit a standalone operation whose state owners only share this ledger.
    /// The caller includes existing allocations that coexist with the workspace.
    pub fn admit_host(role: &'static str, resident: u128, bytes: u128) -> Result<Self> {
        let budget = MemoryBudget::with_cap(None);
        budget.check_transient(1, resident.saturating_add(bytes), role)?;
        Self::new(role, bytes, budget.limit(), budget.cap_source(), None, None)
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
            None,
        )?;
        workspace.budget_resident = resident;
        Ok(workspace)
    }

    /// Redeem one upstream grant. A spent grant cannot be used again, even
    /// after all its buffers have been released.
    pub fn admit_in(grant: &mut StateCredit) -> Result<Self> {
        let credit = grant
            .credit
            .take()
            .ok_or_else(|| reservation_error(1, grant.role))?;
        let bytes = u128::from(credit.bytes);
        let parent_limit = credit.capacity.get().parent_limit();
        let cap_source = credit.capacity.get().cap_source();
        let upstream = StateShare::try_new(credit, None, grant.role)?;
        let mut workspace = Self::new(
            grant.role,
            bytes,
            parent_limit,
            cap_source,
            grant.budget.take(),
            Some(upstream),
        )?;
        workspace.budget_resident = grant.budget_resident;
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
    pub fn set_phase(&mut self, workspace: &AdmittedWorkspace) -> Result<()> {
        if self.capacity.identity() != workspace.state_capacity(self.role)?.identity() {
            return Err(reservation_error(1, self.role));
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
    fn hold(&mut self, bytes: u64) -> Result<()> {
        self.unused = self
            .unused
            .checked_sub(bytes)
            .ok_or_else(|| reservation_error(1, self.workspace.role))?;
        Ok(())
    }

    fn allocate(&mut self, bytes: usize) -> Result<()> {
        self.hold(bytes as u64)?;
        self.pending += bytes as u64;
        Ok(())
    }

    #[doc(hidden)]
    pub fn alloc_vec<T>(&mut self, count: usize) -> Result<Vec<T>> {
        let layout =
            Layout::array::<T>(count).map_err(|_| reservation_error(count, self.workspace.role))?;
        self.allocate(layout.size())?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| reservation_error(count, self.workspace.role))?;
        Ok(values)
    }

    #[doc(hidden)]
    pub fn adopt_vec<T>(&mut self, values: &Vec<T>) -> Result<()> {
        self.allocate(values.capacity().saturating_mul(size_of::<T>()))
    }

    #[doc(hidden)]
    pub fn alloc_box<T>(&mut self, value: T) -> Result<Box<T>> {
        self.allocate(size_of::<T>())?;
        try_box(value, self.workspace.role)
    }

    #[doc(hidden)]
    pub fn share<T>(&mut self, value: T) -> Result<StateShare<T>> {
        self.allocate(share_bytes::<T>())?;
        let charge = self.charge();
        StateShare::try_new(value, Some(charge), self.workspace.role)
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
    let layout = Layout::new::<T>();
    if layout.size() == 0 {
        return Ok(Box::new(value));
    }
    // SAFETY: Layout::new describes T exactly. After initialization Box
    // owns the value and frees it with the same global allocator and layout.
    unsafe {
        let ptr =
            NonNull::new(alloc(layout).cast::<T>()).ok_or_else(|| reservation_error(1, role))?;
        ptr.as_ptr().write(value);
        Ok(Box::from_raw(ptr.as_ptr()))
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

/// One physical allocation for the first shared value and the cold ledger.
/// The two blocks keep separate reference counts so dropping either one
/// releases its value and credit without invalidating the other block.
#[repr(C)]
struct PairedBlock<T> {
    header: PairedHeader,
    capacity: SharedBlock<Capacity>,
    state: SharedBlock<T>,
}

struct PairedHeader {
    blocks: AtomicUsize,
    layout: Layout,
}

struct PairedBacking(NonNull<PairedHeader>);

impl Drop for PairedBacking {
    fn drop(&mut self) {
        // SAFETY: This handle owns one of the two blocks. The last block
        // deallocates the shared storage after both blocks have been dropped.
        unsafe {
            let header = self.0.as_ref();
            if header.blocks.fetch_sub(1, Ordering::Release) == 1 {
                fence(Ordering::Acquire);
                let layout = header.layout;
                dealloc(self.0.cast().as_ptr(), layout);
            }
        }
    }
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

    pub(super) fn is_watched(id: usize) -> bool {
        COUNT.load(Ordering::Relaxed) != 0
            && table()
                .lock()
                .expect("release watcher lock")
                .contains_key(&id)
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

// SharedBlock contains an AtomicUsize, leaving two low address bits for
// the rare co-allocated handles without changing the layout of any block.
const PAIRED_LEDGER: usize = 1;
const PAIRED_STATE: usize = 2;
const PAIRED_MASK: usize = PAIRED_LEDGER | PAIRED_STATE;

impl<T> StateShare<T> {
    #[doc(hidden)]
    pub fn try_new(value: T, charge: Option<StateCharge>, role: &'static str) -> Result<Self> {
        let block = try_box(
            SharedBlock {
                refs: AtomicUsize::new(1),
                value,
                charge,
            },
            role,
        )?;
        Ok(Self(NonNull::from(Box::leak(block))))
    }

    /// Layout used when the first shared state also creates its budget ledger.
    #[doc(hidden)]
    pub const fn cold_allocation_layout() -> Layout {
        Layout::new::<PairedBlock<T>>()
    }

    fn try_pair_with_ledger(
        value: T, capacity: Capacity, role: &'static str,
    ) -> Result<(StateShare<Capacity>, Self)> {
        let layout = Self::cold_allocation_layout();
        // SAFETY: Allocate the exact layout and initialize each field before
        // handing out owning handles. The header is at the allocation base.
        unsafe {
            let ptr = NonNull::new(alloc(layout).cast::<PairedBlock<T>>())
                .ok_or_else(|| reservation_error(1, role))?.as_ptr();
            let header = NonNull::new_unchecked(&raw mut (*ptr).header);
            header.as_ptr().write(PairedHeader { blocks: AtomicUsize::new(2), layout });
            let ledger = NonNull::new_unchecked(&raw mut (*ptr).capacity);
            ledger.as_ptr().write(SharedBlock {
                refs: AtomicUsize::new(1),
                value: capacity,
                charge: None,
            });
            let state = NonNull::new_unchecked(&raw mut (*ptr).state);
            state.as_ptr().write(SharedBlock {
                refs: AtomicUsize::new(1),
                value,
                charge: None,
            });
            Ok((
                StateShare(StateShare::<Capacity>::tag(ledger, PAIRED_LEDGER)),
                Self(Self::tag(state, PAIRED_STATE)),
            ))
        }
    }

    fn tag(block: NonNull<SharedBlock<T>>, kind: usize) -> NonNull<SharedBlock<T>> {
        debug_assert_eq!(block.addr().get() & PAIRED_MASK, 0);
        block.map_addr(|address| address | NonZeroUsize::new(kind).expect("paired block kind"))
    }

    fn block(&self) -> NonNull<SharedBlock<T>> {
        self.0.map_addr(|address| NonZeroUsize::new(address.get() & !PAIRED_MASK).expect("block address"))
    }

    /// Recover the header only while taking the last reference to this block.
    fn paired_backing(&self) -> Option<PairedBacking> {
        let offset = match self.0.addr().get() & PAIRED_MASK {
            0 => return None,
            PAIRED_LEDGER => std::mem::offset_of!(PairedBlock<()>, capacity),
            PAIRED_STATE => std::mem::offset_of!(PairedBlock<T>, state),
            _ => unreachable!("invalid shared block tag"),
        };
        // SAFETY: The tag identifies the field of the paired allocation.
        // Both offsets are from its base, which is the header address.
        let header = unsafe { self.block().cast::<u8>().sub(offset).cast::<PairedHeader>() };
        Some(PairedBacking(header))
    }

    fn set_paired_credit(&mut self, mut budget: Credit) {
        // SAFETY: Called before the first state share leaves its constructor.
        unsafe { self.block().as_mut() }.charge = Some(StateCharge {
            _local: budget.split(0),
            _budget: Some(budget),
            _upstream: None,
        });
    }

    fn charge(&self) -> Option<&StateCharge> {
        // SAFETY: This handle owns one live strong reference.
        unsafe { self.block().as_ref().charge.as_ref() }
    }

    pub(super) fn is_charged_to(&self, capacity: &StateShare<Capacity>) -> bool {
        self.charge()
            .and_then(|charge| charge._budget.as_ref())
            .is_some_and(|credit| credit.capacity.identity() == capacity.identity())
    }

    pub(super) fn charged_bytes_on(&self, capacity: &StateShare<Capacity>) -> u128 {
        self.charge()
            .and_then(|charge| charge._budget.as_ref())
            .filter(|credit| credit.capacity.identity() == capacity.identity())
            .map_or(0, |credit| u128::from(credit.bytes))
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
            #[cfg(any(test, volas_test_work))]
            let id = ptr.addr();
            let backing = self.paired_backing();
            std::mem::forget(self);
            let SharedBlock { value, .. } = if backing.is_some() {
                ptr.read()
            } else {
                *Box::from_raw(ptr)
            };
            #[cfg(any(test, volas_test_work))]
            release_watch::notify(id);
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
        #[cfg(any(test, volas_test_work))]
        if release_watch::is_watched(self.identity()) {
            return None;
        }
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

    #[doc(hidden)]
    pub fn identity(&self) -> usize {
        self.block().as_ptr().addr()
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
                release_watch::notify(block.addr().get());
                if let Some(_backing) = self.paired_backing() {
                    block.as_ptr().drop_in_place();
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
