//! Capacity ledger and unified strong-only reference-counted storage.

use std::alloc::{alloc, Layout};
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{fence, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

use volas_numeric::SpillAccount;

use crate::Result;

use super::budget::CapSource;
use super::{reservation_error, StateLock};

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

/// Bytes held in a budget ledger.
///
/// Tracks `used`, `peak`, and `refusal_count` under a single [`StateLock`]
/// so concurrent readers never observe torn counters.
#[derive(Debug)]
pub(super) struct Capacity {
    limit: u64,
    cap_source: CapSource,
    budget_ledger: bool,
    counters: StateLock<CapacityCounters>,
    spill: SpillSlot,
}

impl Capacity {
    pub(super) fn new(limit: u64, cap_source: CapSource, budget_ledger: bool) -> Self {
        Self {
            limit,
            cap_source,
            budget_ledger,
            counters: StateLock::new(CapacityCounters::default()),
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

    pub(super) fn over_budget_error(
        &self,
        count: usize,
        role: &'static str,
        used: u64,
        peak: u128,
    ) -> crate::VolasError {
        if self.budget_ledger {
            self.cap_source
                .over_limit(count, role, u128::from(used).saturating_add(peak))
        } else {
            self.cap_source.workspace_exhausted(count, role, peak)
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

    #[cfg(test)]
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

pub(super) fn state_protocol_error(role: &str, detail: &str) -> crate::VolasError {
    crate::VolasError::Value(format!("{role}: {detail}"))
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

/// Single unified strong-only reference-counted heap block.
///
/// `value` is declared before `meta` so dropping the block drops the payload
/// before releasing any ledger debit stored in `meta`.
#[derive(Debug)]
pub(super) struct RefBlock<T, C> {
    refs: AtomicUsize,
    value: T,
    meta: C,
}

/// Sole `unsafe` strong-only reference-counted handle backing [`StateShare`]
/// (`C = ()`) and [`super::AdmittedArc`] (`C = AllocationOwner`).
pub(super) struct RefHandle<T, C>(NonNull<RefBlock<T, C>>);

// SAFETY: shared access requires `T: Sync` and `C: Sync`; the last release may
// drop both `value` and `meta` from any owning thread, requiring `Send`.
unsafe impl<T: Send + Sync, C: Send + Sync> Send for RefHandle<T, C> {}
unsafe impl<T: Send + Sync, C: Send + Sync> Sync for RefHandle<T, C> {}

impl<T, C> RefHandle<T, C> {
    #[inline]
    pub(super) const fn allocation_bytes() -> u128 {
        std::mem::size_of::<RefBlock<T, C>>() as u128
    }

    pub(super) fn try_new(value: T, meta: C, role: &'static str) -> Result<Self> {
        let boxed = try_box(
            RefBlock {
                refs: AtomicUsize::new(1),
                value,
                meta,
            },
            role,
        )?;
        Ok(Self(NonNull::from(Box::leak(boxed))))
    }

    pub(super) fn new_infallible(value: T, meta: C) -> Self {
        let boxed = Box::new(RefBlock {
            refs: AtomicUsize::new(1),
            value,
            meta,
        });
        Self(NonNull::from(Box::leak(boxed)))
    }

    #[inline]
    fn block(&self) -> &RefBlock<T, C> {
        // SAFETY: this handle owns one live strong reference.
        unsafe { self.0.as_ref() }
    }

    #[inline]
    pub(super) fn get(&self) -> &T {
        &self.block().value
    }

    #[inline]
    pub(super) fn meta(&self) -> &C {
        &self.block().meta
    }

    #[inline]
    pub(super) fn strong_count(&self) -> usize {
        self.block().refs.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn get_mut(&mut self) -> Option<&mut T> {
        if self.block().refs.load(Ordering::Acquire) == 1 {
            // SAFETY: sole strong reference and exclusive borrow of `self`.
            Some(unsafe { &mut self.0.as_mut().value })
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn try_unwrap(self) -> std::result::Result<T, Self> {
        if self.block().refs.load(Ordering::Acquire) != 1 {
            return Err(self);
        }
        let ptr = self.0.as_ptr();
        std::mem::forget(self);
        // SAFETY: sole strong reference; reclaim the Box and drop `meta` after moving `value` out.
        let RefBlock { value, .. } = unsafe { *Box::from_raw(ptr) };
        Ok(value)
    }

    #[inline]
    pub(super) fn identity(&self) -> usize {
        self.0.as_ptr().addr()
    }

    #[inline]
    pub(super) fn ptr_eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<T, C> Clone for RefHandle<T, C> {
    #[inline]
    fn clone(&self) -> Self {
        let old = self.block().refs.fetch_add(1, Ordering::Relaxed);
        if old > isize::MAX as usize {
            std::process::abort();
        }
        Self(self.0)
    }
}

impl<T, C> Drop for RefHandle<T, C> {
    fn drop(&mut self) {
        if self.block().refs.fetch_sub(1, Ordering::Release) == 1 {
            fence(Ordering::Acquire);
            // SAFETY: this was the last strong reference to the Box-allocated block.
            unsafe { drop(Box::from_raw(self.0.as_ptr())) };
        }
    }
}

/// Layout of a shared allocation including its reference count and padding.
#[doc(hidden)]
pub const fn share_bytes<T>() -> usize {
    std::mem::size_of::<RefBlock<T, ()>>()
}

/// Reference-counted state allocation with a fallible constructor. There are
/// no weak references, so uniqueness requires only a single acquire load.
#[doc(hidden)]
pub struct StateShare<T>(RefHandle<T, ()>);

impl<T> StateShare<T> {
    #[doc(hidden)]
    pub fn try_new(value: T, role: &'static str) -> Result<Self> {
        Ok(Self(RefHandle::try_new(value, (), role)?))
    }

    pub(super) fn new_infallible(value: T) -> Self {
        Self(RefHandle::new_infallible(value, ()))
    }

    #[doc(hidden)]
    #[inline]
    pub fn get(&self) -> &T {
        self.0.get()
    }

    #[doc(hidden)]
    #[inline]
    pub fn get_mut(&mut self) -> Option<&mut T> {
        self.0.get_mut()
    }

    #[doc(hidden)]
    #[inline]
    pub fn try_unwrap(self) -> std::result::Result<T, Self> {
        self.0.try_unwrap().map_err(Self)
    }

    #[doc(hidden)]
    #[inline]
    pub fn identity(&self) -> usize {
        self.0.identity()
    }
}

impl<T> Deref for StateShare<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        self.get()
    }
}

impl<T> Clone for StateShare<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for StateShare<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.get().fmt(f)
    }
}

#[cfg(test)]
mod capacity_tests {
    use super::{CapSource, Capacity};

    #[test]
    fn capacity_reserve_enforces_peak_at_least_retained() {
        let cap = Capacity::new(100, CapSource::ExplicitCap { cap: 100, host: 100 }, true);
        assert!(cap.reserve(50, 200).is_err());
        assert_eq!(cap.used(), 0);
        assert_eq!(cap.snapshot(), (0, 0, 1));
    }

    #[test]
    fn capacity_reserve_saturates_when_used_exceeds_limit() {
        let cap = Capacity::new(100, CapSource::ExplicitCap { cap: 100, host: 100 }, true);
        cap.restore(150);
        assert_eq!(cap.used(), 150);
        assert_eq!(cap.reserve(1, 1), Err(150));
        assert_eq!(cap.used(), 150);
    }
}
