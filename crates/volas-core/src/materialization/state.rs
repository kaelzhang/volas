//! Capacity claimed by shared state storage on a budget ledger.

use std::alloc::{alloc, Layout};
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::ptr::NonNull;
use std::sync::atomic::{fence, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

use volas_numeric::SpillAccount;

use crate::Result;

use super::budget::CapSource;
use super::{reservation_error, AdmittedWorkspace, MemoryBudget, StateLock};

struct SpillSlot(StateLock<Option<Weak<dyn SpillAccount>>>);

impl SpillSlot {
    fn new() -> Self {
        Self(StateLock::new(None))
    }
}

impl std::fmt::Debug for SpillSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SpillSlot")
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct CapacityCounters {
    used: u64,
    peak: u64,
    refusal_count: u64,
}

/// Bytes held in a budget or in one admitted portion of a plan.
///
/// Tracks `used`, `peak`, and `refusal_count` under a single [`StateLock`]
/// so concurrent readers never observe torn counters.
#[derive(Debug)]
pub(super) struct Capacity {
    limit: u64,
    parent_limit: u128,
    cap_source: CapSource,
    budget_ledger: bool,
    counters: StateLock<CapacityCounters>,
    spill: SpillSlot,
}

impl Capacity {
    pub(super) fn new(
        limit: u64,
        initial_used: u64,
        initial_peak: u64,
        initial_refusals: u64,
        parent_limit: u128,
        cap_source: CapSource,
        budget_ledger: bool,
    ) -> Self {
        Self {
            limit,
            parent_limit,
            cap_source,
            budget_ledger,
            counters: StateLock::new(CapacityCounters {
                used: initial_used,
                peak: initial_peak.max(initial_used),
                refusal_count: initial_refusals,
            }),
            spill: SpillSlot::new(),
        }
    }

    pub(super) fn try_cached_spill(
        &self,
        make: impl FnOnce() -> Result<Arc<dyn SpillAccount>>,
    ) -> Result<Arc<dyn SpillAccount>> {
        let mut slot = self.spill.0.lock();
        if let Some(account) = slot.as_ref().and_then(Weak::upgrade) {
            return Ok(account);
        }
        let account = make()?;
        *slot = Some(Arc::downgrade(&account));
        Ok(account)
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
        self.counters.lock().used
    }

    pub(super) fn remaining(&self) -> u128 {
        u128::from(self.limit.saturating_sub(self.counters.lock().used))
    }

    pub(super) fn snapshot(&self) -> (u64, u64, u64) {
        let c = *self.counters.lock();
        (c.used, c.peak, c.refusal_count)
    }

    pub(super) fn reset_peak(&self) {
        let mut c = self.counters.lock();
        c.peak = c.used;
    }

    pub(super) fn record_refusal(&self) {
        let mut c = self.counters.lock();
        c.refusal_count = c.refusal_count.saturating_add(1);
    }

    pub(super) fn reserve(&self, peak: u64, retained: u64) -> std::result::Result<(), u64> {
        let peak = peak.max(retained);
        let mut c = self.counters.lock();
        if peak > self.limit.saturating_sub(c.used) {
            c.refusal_count = c.refusal_count.saturating_add(1);
            return Err(c.used);
        }
        let high = c.used.saturating_add(peak);
        if high > c.peak {
            c.peak = high;
        }
        c.used = c.used.saturating_add(retained);
        Ok(())
    }

    pub(super) fn refund(&self, bytes: u64) {
        if bytes > 0 {
            let mut c = self.counters.lock();
            c.used = c.used.saturating_sub(bytes);
        }
    }

    pub(super) fn restore(&self, bytes: u64) {
        if bytes > 0 {
            let mut c = self.counters.lock();
            c.used = c.used.saturating_add(bytes);
            if c.used > c.peak {
                c.peak = c.used;
            }
        }
    }
}

#[cfg(test)]
mod capacity_tests {
    use super::{CapSource, Capacity};

    #[test]
    fn capacity_reserve_enforces_peak_at_least_retained() {
        let cap = Capacity::new(100, 0, 0, 0, 100, CapSource::ExplicitCap { cap: 100, host: 100 }, true);
        assert!(cap.reserve(50, 200).is_err());
        assert_eq!(cap.used(), 0);
        assert_eq!(cap.snapshot(), (0, 0, 1));
    }

    #[test]
    fn capacity_reserve_saturates_when_used_exceeds_limit() {
        let cap = Capacity::new(100, 0, 0, 0, 100, CapSource::ExplicitCap { cap: 100, host: 100 }, true);
        cap.restore(150);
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
            cap.record_refusal();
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
        self.adopt_state(role, resident, 0, value)
    }

    /// Adopt an already allocated payload and give its shared owner the
    /// capacity credit for both the header and the vector.
    #[doc(hidden)]
    pub fn adopt_state_vec<T>(&mut self, role: &'static str, values: Vec<T>) -> Result<StateShare<Vec<T>>> {
        let bytes = values.capacity() as u128 * size_of::<T>() as u128;
        self.adopt_state(role, 0, bytes, values)
    }

    /// Move an existing payload directly onto the caller's state ledger.
    #[doc(hidden)]
    pub fn adopt_state<T>(
        &mut self, role: &'static str, resident: u128, payload_bytes: u128, value: T,
    ) -> Result<StateShare<T>> {
        let bytes = payload_bytes.saturating_add(share_bytes::<T>() as u128);
        let bytes = u64::try_from(bytes).map_err(|_| super::capacity_overflow(role))?;
        let capacity = self.state_capacity(role)?;
        let mut budget = Credit::reserve(&capacity, 1, bytes, resident, role)?;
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
}

impl StateCredit {
    pub(super) fn reserve(
        role: &'static str,
        resident: u128,
        bytes: u128,
        workspace: &AdmittedWorkspace,
    ) -> Result<Self> {
        let capacity = workspace.state_capacity(role)?;
        let Ok(bytes) = u64::try_from(bytes) else {
            capacity.get().record_refusal();
            return Err(workspace.cap_source().workspace_exhausted(1, role));
        };
        let credit = Credit::reserve(capacity, 1, bytes, resident, role)?;
        Ok(Self {
            role,
            credit: Some(credit),
            budget: None,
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
            capacity: StateShare::try_new_capacity(
                Capacity::new(bytes, 0, 0, 0, parent_limit, cap_source, false),
                role,
            )?,
            budget,
            upstream: None,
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
        let used = budget.committed();
        let peak = resident.saturating_add(bytes);
        if peak > budget.limit().saturating_sub(used) {
            budget.record_refusal();
            return Err(budget.over_limit(1, role, used.saturating_add(peak)));
        }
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
        Ok(Self {
            role,
            capacity,
            budget: None,
            upstream: None,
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
        let Ok(bytes) = u64::try_from(bytes) else {
            let cap = self.capacity.get();
            cap.record_refusal();
            return Err(cap.over_budget_error(count, self.role, cap.used(), bytes.saturating_add(resident)));
        };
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

pub(super) struct SharedBlock<T> {
    refs: AtomicUsize,
    value: T,
    charge: Option<StateCharge>,
}

const CAPACITY_SLAB_LEN: usize = 64;

struct CapacitySlab {
    in_use: AtomicU64,
    slots: [UnsafeCell<MaybeUninit<SharedBlock<Capacity>>>; CAPACITY_SLAB_LEN],
}

// SAFETY: each slot is exclusively owned by the thread that claims its bit in
// `in_use` (Acquire) until the last `StateShare<Capacity>` drops and clears it (Release).
unsafe impl Sync for CapacitySlab {}

static CAPACITY_SLAB: CapacitySlab = CapacitySlab {
    in_use: AtomicU64::new(0),
    slots: [const { UnsafeCell::new(MaybeUninit::uninit()) }; CAPACITY_SLAB_LEN],
};

#[inline]
fn capacity_slab_index(addr: usize) -> Option<usize> {
    let stride = size_of::<UnsafeCell<MaybeUninit<SharedBlock<Capacity>>>>();
    let base = CAPACITY_SLAB.slots.as_ptr().addr();
    let end = base + CAPACITY_SLAB_LEN * stride;
    if addr >= base && addr < end {
        Some((addr - base) / stride)
    } else {
        None
    }
}

#[inline]
fn release_capacity_slab_slot(idx: usize) {
    CAPACITY_SLAB.in_use.fetch_and(!(1u64 << idx), Ordering::Release);
}

impl StateShare<Capacity> {
    pub(super) fn try_new_capacity(value: Capacity, role: &'static str) -> Result<Self> {
        let mut mask = CAPACITY_SLAB.in_use.load(Ordering::Relaxed);
        while mask != u64::MAX {
            let idx = (!mask).trailing_zeros() as usize;
            let bit = 1u64 << idx;
            match CAPACITY_SLAB.in_use.compare_exchange_weak(
                mask,
                mask | bit,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    let slot = CAPACITY_SLAB.slots[idx].get();
                    // SAFETY: we exclusively own `slot` via its claimed bit in `in_use`.
                    let block_ptr = unsafe {
                        (*slot).write(SharedBlock {
                            refs: AtomicUsize::new(1),
                            value,
                            charge: None,
                        }) as *mut SharedBlock<Capacity>
                    };
                    return Ok(Self(NonNull::new(block_ptr).expect("static slab slot is non-null")));
                }
                Err(current) => mask = current,
            }
        }
        Self::try_new(value, None, role)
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
        Self::try_new_with(|| value, charge, role)
    }

    fn try_new_with(value: impl FnOnce() -> T, charge: Option<StateCharge>, role: &'static str) -> Result<Self> {
        let block = try_box_with(
            || SharedBlock { refs: AtomicUsize::new(1), value: value(), charge },
            role,
        )?;
        Ok(Self(NonNull::from(Box::leak(block))))
    }

    /// Heap capacity of this share's owner.
    #[doc(hidden)]
    pub fn allocated_header_bytes(&self) -> usize {
        share_bytes::<T>()
    }

    fn block(&self) -> NonNull<SharedBlock<T>> {
        self.0
    }

    fn charge(&self) -> Option<&StateCharge> {
        // SAFETY: This handle owns one live strong reference.
        unsafe { self.block().as_ref().charge.as_ref() }
    }

    pub(super) fn charged_bytes_on(&self, capacity: &StateShare<Capacity>) -> u128 {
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
        self.charge().and_then(|charge| charge._budget.as_ref()).is_some_and(|credit| credit.bytes != 0)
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
            self.observe_release();
            std::mem::forget(self);
            if let Some(slot) = capacity_slab_index(ptr.addr()) {
                let SharedBlock { value, .. } = std::ptr::read(ptr);
                release_capacity_slab_slot(slot);
                return Ok(value);
            }
            let SharedBlock { value, .. } = *Box::from_raw(ptr);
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

    #[inline]
    pub(super) fn into_raw(self) -> *mut SharedBlock<T> {
        let ptr = self.0.as_ptr();
        std::mem::forget(self);
        ptr
    }

    #[inline]
    pub(super) unsafe fn from_raw(ptr: *mut SharedBlock<T>) -> Self {
        Self(NonNull::new_unchecked(ptr))
    }

    #[inline]
    pub(super) unsafe fn borrow_raw<'a>(ptr: *const SharedBlock<T>) -> &'a T {
        &(*ptr).value
    }

    #[inline]
    pub(super) unsafe fn clone_raw(ptr: *mut SharedBlock<T>) -> Self {
        let old = (*ptr).refs.fetch_add(1, Ordering::Relaxed);
        if old > isize::MAX as usize {
            std::process::abort();
        }
        Self(NonNull::new_unchecked(ptr))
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
                if let Some(slot) = capacity_slab_index(block.as_ptr().addr()) {
                    std::ptr::drop_in_place(block.as_ptr());
                    release_capacity_slab_slot(slot);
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
fn zero_sized_state_allocations_preserve_the_ledger() {
    let mut budget = MemoryBudget::with_cap(Some(32));
    let mut workspace = StateWorkspace::admit("zero sized state", 0, 0, &mut budget).unwrap();
    let mut claim = workspace.claim(1, 0).unwrap();
    assert_eq!(size_of_val(&*claim.alloc_box(()).unwrap()), 0);
    assert_eq!(budget.committed(), 0);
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
