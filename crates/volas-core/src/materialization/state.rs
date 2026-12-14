//! Capacity claimed by state storage from a materialization plan.

use std::alloc::{alloc, Layout};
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
    ) -> Self {
        Self {
            limit,
            parent_limit,
            cap_source,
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
        let rem = u128::from(self.limit.saturating_sub(used));
        let budget = MemoryBudget::from_derived(self.parent_limit, rem, self.cap_source);
        let total = budget.committed().saturating_add(peak);
        if total > self.parent_limit {
            budget.over_limit(count, role, total)
        } else {
            budget.spill_over_budget_str(count, role)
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
        let cap = Capacity::new(100, 0, 100, CapSource::ExplicitCap { cap: 100, host: 100 });
        assert!(cap.reserve(50, 200).is_err());
        assert_eq!(cap.used(), 0);
    }

    #[test]
    fn capacity_reserve_saturates_when_used_exceeds_limit() {
        let cap = Capacity::new(100, 0, 100, CapSource::ExplicitCap { cap: 100, host: 100 });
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
        let bytes = u64::try_from(bytes).map_err(|_| {
            MemoryBudget::from_derived(
                workspace.parent_limit(),
                workspace.capacity(),
                workspace.cap_source(),
            )
            .over_limit(1, role, bytes)
        })?;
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
            MemoryBudget::from_derived(parent_limit, 0, cap_source).over_limit(1, role, bytes)
        })?;
        Ok(Self {
            role,
            capacity: StateShare::try_new(
                Capacity::new(bytes, 0, parent_limit, cap_source),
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
        let host = crate::host_memory();
        let cap_source = CapSource::HostPhysical(host);
        let parent_limit = u128::from(host);
        MemoryBudget::from_derived(parent_limit, parent_limit, cap_source)
            .check_transient(1, resident.saturating_add(bytes), role)?;
        Self::new(role, bytes, parent_limit, cap_source, None, None)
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
        Self::new(
            grant.role,
            bytes,
            parent_limit,
            cap_source,
            grant.budget.take(),
            Some(upstream),
        )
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

    fn charge(&self) -> Option<&StateCharge> {
        // SAFETY: this handle owns one live strong reference.
        unsafe { self.0.as_ref().charge.as_ref() }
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
            if self.0.as_ref().refs.load(Ordering::Acquire) != 1 {
                return Err(self);
            }
            let ptr = self.0.as_ptr();
            #[cfg(any(test, volas_test_work))]
            let id = ptr.addr();
            std::mem::forget(self);
            let SharedBlock { value, .. } = *Box::from_raw(ptr);
            #[cfg(any(test, volas_test_work))]
            release_watch::notify(id);
            Ok(value)
        }
    }

    #[doc(hidden)]
    pub fn get(&self) -> &T {
        // SAFETY: this handle owns one live strong reference.
        unsafe { &self.0.as_ref().value }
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
            if self.0.as_ref().refs.load(Ordering::Acquire) == 1 {
                Some(&mut self.0.as_mut().value)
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
        self.0.as_ptr().addr()
    }
}

impl<T> Clone for StateShare<T> {
    fn clone(&self) -> Self {
        // SAFETY: our reference keeps the block alive during the increment.
        let old = unsafe { self.0.as_ref().refs.fetch_add(1, Ordering::Relaxed) };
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
            if self.0.as_ref().refs.fetch_sub(1, Ordering::Release) == 1 {
                fence(Ordering::Acquire);
                #[cfg(any(test, volas_test_work))]
                release_watch::notify(self.0.as_ptr().addr());
                drop(Box::from_raw(self.0.as_ptr()));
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
