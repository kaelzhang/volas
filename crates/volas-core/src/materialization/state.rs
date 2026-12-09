//! Capacity claimed by state storage from a materialization plan.

use std::alloc::{alloc, Layout};
use std::ptr::NonNull;
use std::sync::atomic::{fence, AtomicU64, AtomicUsize, Ordering};

use crate::Result;

use super::{reservation_error, AdmittedWorkspace, MemoryBudget};

/// Bytes held in a budget or in one admitted portion of a plan.
#[derive(Debug)]
pub(super) struct Capacity {
    limit: u64,
    used: AtomicU64,
}

impl Capacity {
    pub(super) fn new(limit: u64, used: u64) -> Self {
        Self { limit, used: AtomicU64::new(used) }
    }

    pub(super) fn used(&self) -> u64 {
        self.used.load(Ordering::Relaxed)
    }

    pub(super) fn reserve(&self, peak: u64, retained: u64) -> std::result::Result<(), u64> {
        self.used.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
            (peak <= self.limit - used).then(|| used + retained)
        }).map(drop)
    }

    pub(super) fn refund(&self, bytes: u64) {
        self.used.fetch_sub(bytes, Ordering::Relaxed);
    }
}

struct Credit {
    capacity: StateShare<Capacity>,
    bytes: u64,
}

impl Credit {
    fn reserve(
        capacity: &StateShare<Capacity>, count: usize, bytes: u64, resident: u128, role: &'static str,
    ) -> Result<Self> {
        let peak = u64::try_from(u128::from(bytes).saturating_add(resident))
            .map_err(|_| reservation_error(count, role))?;
        capacity.get().reserve(peak, bytes).map_err(|_| reservation_error(count, role))?;
        Ok(Self { capacity: capacity.clone(), bytes })
    }

    fn split(&mut self, bytes: u64) -> Self {
        self.bytes -= bytes;
        Self { capacity: self.capacity.clone(), bytes }
    }

}

impl Drop for Credit {
    fn drop(&mut self) {
        self.capacity.get().refund(self.bytes);
    }
}

/// Charge kept by the physical owner. Allocations from a subplan also keep its
/// portion of the upstream plan occupied until the last owner releases it.
pub(crate) struct StateCharge {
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
        role: &'static str, resident: u128, bytes: u128, workspace: &AdmittedWorkspace,
    ) -> Result<Self> {
        workspace.check(1, resident.saturating_add(bytes))?;
        let bytes = u64::try_from(bytes).map_err(|_| reservation_error(1, role))?;
        let capacity = workspace.state_capacity(role)?;
        let occupied = capacity.get().limit as u128 - workspace.capacity();
        let credit = Credit::reserve(capacity, 1, bytes, resident.saturating_add(occupied), role)?;
        Ok(Self { role, credit: Some(credit), budget: workspace.state_budget().cloned() })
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
        role: &'static str, bytes: u128, budget: Option<StateShare<Capacity>>, upstream: Option<StateShare<Credit>>,
    ) -> Result<Self> {
        let bytes = u64::try_from(bytes).map_err(|_| reservation_error(1, role))?;
        Ok(Self {
            role,
            capacity: StateShare::try_new(Capacity::new(bytes, 0), None, role)?,
            budget,
            upstream,
            local_resident: 0,
            budget_resident: 0,
        })
    }

    /// Admit a standalone operation whose state owners only share this ledger.
    /// The caller includes existing allocations that coexist with the workspace.
    pub fn admit_host(role: &'static str, resident: u128, bytes: u128) -> Result<Self> {
        MemoryBudget::host_default().check_transient(1, resident.saturating_add(bytes), role)?;
        Self::new(role, bytes, None, None)
    }

    /// Admit the simultaneous peak. The budget is charged as buffers are allocated.
    pub fn admit(role: &'static str, resident: u128, bytes: u128, budget: &mut MemoryBudget) -> Result<Self> {
        budget.check_transient(1, resident.saturating_add(bytes), role)?;
        let mut workspace = Self::new(role, bytes, Some(budget.state_capacity(role)?), None)?;
        workspace.budget_resident = resident;
        Ok(workspace)
    }

    /// Redeem one upstream grant. A spent grant cannot be used again, even
    /// after all its buffers have been released.
    pub fn admit_in(grant: &mut StateCredit) -> Result<Self> {
        let credit = grant.credit.take().ok_or_else(|| reservation_error(1, grant.role))?;
        let bytes = u128::from(credit.bytes);
        let upstream = StateShare::try_new(credit, None, grant.role)?;
        Self::new(grant.role, bytes, grant.budget.take(), Some(upstream))
    }

    /// Share the upstream accounting for a phased operation whose earlier
    /// allocations can stay resident while it builds replacement buffers.
    pub(crate) fn within(role: &'static str, workspace: &AdmittedWorkspace) -> Result<Self> {
        let capacity = workspace.state_capacity(role)?.clone();
        let local_resident = capacity.get().limit as u128 - workspace.capacity();
        Ok(Self {
            role, capacity, budget: workspace.state_budget().cloned(), upstream: None,
            local_resident, budget_resident: 0,
        })
    }

    pub(crate) fn set_phase(&mut self, workspace: &AdmittedWorkspace) -> Result<()> {
        if self.capacity.identity() != workspace.state_capacity(self.role)?.identity() {
            return Err(reservation_error(1, self.role));
        }
        self.local_resident = self.capacity.get().limit as u128 - workspace.capacity();
        Ok(())
    }

    pub(crate) fn claim(&mut self, count: usize, bytes: u128) -> Result<StateReservation<'_>> {
        self.claim_with_resident(count, bytes, 0)
    }

    pub(crate) fn claim_with_resident(
        &mut self, count: usize, bytes: u128, resident: u128,
    ) -> Result<StateReservation<'_>> {
        let resident = resident.saturating_add(self.local_resident);
        let peak = bytes.saturating_add(resident);
        if peak > u128::from(self.capacity.get().limit - self.capacity.get().used()) {
            MemoryBudget::host_default().check_transient(count, peak, self.role)?;
            return Err(reservation_error(count, self.role));
        }
        let bytes = bytes as u64;
        let local = Credit::reserve(&self.capacity, count, bytes, resident, self.role)?;
        let budget = self.budget.as_ref().map(|budget| Credit::reserve(budget, count, bytes, self.budget_resident, self.role)).transpose()?;
        let charge = StateCharge { _local: local, _budget: budget, _upstream: self.upstream.clone() };
        Ok(StateReservation { workspace: self, charge, unused: bytes, pending: 0 })
    }

    pub(crate) fn owns<T>(&self, share: &StateShare<T>) -> bool {
        share.charge().is_some_and(|charge| charge._local.capacity.identity() == self.capacity.identity())
    }
}

/// A fallible allocation group. Unattached storage remains private to the
/// group until it is moved into its charged owner.
pub(crate) struct StateReservation<'a> {
    workspace: &'a mut StateWorkspace,
    charge: StateCharge,
    unused: u64,
    pending: u64,
}

impl StateReservation<'_> {
    fn hold(&mut self, bytes: u64) -> Result<()> {
        self.unused = self.unused.checked_sub(bytes)
            .ok_or_else(|| reservation_error(1, self.workspace.role))?;
        Ok(())
    }

    fn allocate(&mut self, bytes: usize) -> Result<()> {
        self.hold(bytes as u64)?;
        self.pending += bytes as u64;
        Ok(())
    }

    pub(crate) fn alloc_vec<T>(&mut self, count: usize) -> Result<Vec<T>> {
        let layout = Layout::array::<T>(count).map_err(|_| reservation_error(count, self.workspace.role))?;
        self.allocate(layout.size())?;
        let mut values = Vec::new();
        values.try_reserve_exact(count).map_err(|_| reservation_error(count, self.workspace.role))?;
        Ok(values)
    }

    pub(crate) fn adopt_vec<T>(&mut self, values: &Vec<T>) -> Result<()> {
        self.allocate(values.capacity().saturating_mul(size_of::<T>()))
    }

    pub(crate) fn alloc_box<T>(&mut self, value: T) -> Result<Box<T>> {
        self.allocate(size_of::<T>())?;
        try_box(value, self.workspace.role)
    }

    pub(crate) fn share<T>(&mut self, value: T) -> Result<StateShare<T>> {
        self.allocate(share_bytes::<T>())?;
        let charge = self.charge();
        StateShare::try_new(value, Some(charge), self.workspace.role)
    }

    pub(crate) fn charge(&mut self) -> StateCharge {
        let bytes = std::mem::take(&mut self.pending);
        StateCharge {
            _local: self.charge._local.split(bytes),
            _budget: self.charge._budget.as_mut().map(|credit| credit.split(bytes)),
            _upstream: self.charge._upstream.clone(),
        }
    }

}

pub(crate) fn try_box<T>(value: T, role: &'static str) -> Result<Box<T>> {
    let layout = Layout::new::<T>();
    if layout.size() == 0 {
        return Ok(Box::new(value));
    }
    // SAFETY: Layout::new describes T exactly. After initialization Box
    // owns the value and frees it with the same global allocator and layout.
    unsafe {
        let ptr = NonNull::new(alloc(layout).cast::<T>())
            .ok_or_else(|| reservation_error(1, role))?;
        ptr.as_ptr().write(value);
        Ok(Box::from_raw(ptr.as_ptr()))
    }
}

/// Layout of a shared allocation including its reference count and padding.
pub(crate) const fn share_bytes<T>() -> usize {
    Layout::new::<SharedBlock<T>>().size()
}

struct SharedBlock<T> {
    refs: AtomicUsize,
    value: T,
    charge: Option<StateCharge>,
    #[cfg(test)]
    release: std::sync::OnceLock<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

/// Reference-counted state allocation with a fallible constructor. There are
/// no weak references, so uniqueness requires only a single acquire load.
pub(crate) struct StateShare<T>(NonNull<SharedBlock<T>>);

// SAFETY: like Arc, shared access needs Sync and the last release can drop T
// from any owning thread, so both Send and Sync are required.
unsafe impl<T: Send + Sync> Send for StateShare<T> {}
// SAFETY: all mutation of T requires exclusive ownership of the allocation.
unsafe impl<T: Send + Sync> Sync for StateShare<T> {}

impl<T> StateShare<T> {
    pub(crate) fn try_new(value: T, charge: Option<StateCharge>, role: &'static str) -> Result<Self> {
        let block = try_box(SharedBlock {
            refs: AtomicUsize::new(1),
            value,
            charge,
            #[cfg(test)]
            release: std::sync::OnceLock::new(),
        }, role)?;
        Ok(Self(NonNull::from(Box::leak(block))))
    }

    fn charge(&self) -> Option<&StateCharge> {
        // SAFETY: this handle owns one live strong reference.
        unsafe { self.0.as_ref().charge.as_ref() }
    }

    pub(super) fn is_charged_to(&self, capacity: &StateShare<Capacity>) -> bool {
        self.charge().and_then(|charge| charge._budget.as_ref())
            .is_some_and(|credit| credit.capacity.identity() == capacity.identity())
    }

    pub(crate) fn try_unwrap(self) -> std::result::Result<T, Self> {
        // SAFETY: the handle owns a live reference. If that is the only
        // reference, no other thread can acquire one after the load.
        unsafe {
            if self.0.as_ref().refs.load(Ordering::Acquire) != 1 {
                return Err(self);
            }
            let ptr = self.0.as_ptr();
            std::mem::forget(self);
            let SharedBlock { value, .. } = *Box::from_raw(ptr);
            Ok(value)
        }
    }

    pub(crate) fn get(&self) -> &T {
        // SAFETY: this handle owns one live strong reference.
        unsafe { &self.0.as_ref().value }
    }

    pub(crate) fn get_mut(&mut self) -> Option<&mut T> {
        // SAFETY: the handle is live. With one strong reference and an
        // exclusive borrow of it, no other handle or active borrow can exist.
        #[cfg(test)]
        if unsafe { self.0.as_ref().release.get().is_some() } {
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

    #[cfg(test)]
    pub(crate) fn is_released(&self) -> impl Fn() -> bool + use<T> {
        use std::sync::{atomic::AtomicBool, Arc};
        // SAFETY: this handle holds a live reference throughout registration.
        let release = unsafe { self.0.as_ref() }.release.get_or_init(|| Arc::new(AtomicBool::new(false))).clone();
        move || release.load(Ordering::Acquire)
    }

    pub(crate) fn identity(&self) -> usize {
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
                #[cfg(test)]
                if let Some(release) = self.0.as_ref().release.get() {
                    release.store(true, Ordering::Release);
                }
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
