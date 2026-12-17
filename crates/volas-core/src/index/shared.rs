use std::cell::UnsafeCell;
use std::mem::ManuallyDrop;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering, fence};

use super::Index;
use crate::Result;
use crate::materialization::state::try_box;

struct Allocation {
    strong: AtomicUsize,
    // The live strong group owns one weak reference.
    weak: AtomicUsize,
    index: UnsafeCell<ManuallyDrop<Index>>,
    charge: crate::buffer::StorageCharge,
}

/// A shared index with a fallible allocation and non-owning observers.
pub struct SharedIndex(NonNull<Allocation>);

// SAFETY: these handles have atomic ownership counts. Index permits shared
// access from any thread, and mutation is restricted to exclusive ownership.
unsafe impl Send for SharedIndex {}
unsafe impl Sync for SharedIndex {}

#[doc(hidden)]
pub struct WeakIndex(NonNull<Allocation>);

// SAFETY: weak handles access only the atomic counts until upgraded.
unsafe impl Send for WeakIndex {}
unsafe impl Sync for WeakIndex {}

impl SharedIndex {
    #[doc(hidden)]
    pub const BYTES: u128 = size_of::<Allocation>() as u128;

    /// Allocate an index holder and return a memory error on allocation refusal.
    pub fn try_new(index: Index) -> Result<Self> {
        let allocation = try_box(Allocation {
            strong: AtomicUsize::new(1),
            weak: AtomicUsize::new(1),
            index: UnsafeCell::new(ManuallyDrop::new(index)),
            charge: Default::default(),
        }, "frame shared index")?;
        Ok(Self(NonNull::from(Box::leak(allocation))))
    }

    pub(crate) fn try_new_in(index: Index, scope: &mut crate::BudgetScope<'_>) -> Result<Self> {
        let bytes = Self::BYTES + index.name.as_ref().map_or(0, |name| name.capacity() as u128);
        let reservation = scope.workspace("frame shared index").reserve(1, bytes)?;
        let owner = reservation.publish_from_scope(scope, bytes)?;
        let allocation = try_box(Allocation {
            strong: AtomicUsize::new(1),
            weak: AtomicUsize::new(1),
            index: UnsafeCell::new(ManuallyDrop::new(index)),
            charge: crate::buffer::StorageCharge::owned(owner),
        }, "frame shared index")?;
        Ok(Self(NonNull::from(Box::leak(allocation))))
    }

    pub(crate) fn admit_storage_in(&self, scope: &mut crate::BudgetScope<'_>) -> Result<()> {
        let bytes = Self::BYTES + self.name.as_ref().map_or(0, |name| name.capacity() as u128);
        // SAFETY: a live strong reference keeps the allocation alive.
        unsafe { self.0.as_ref() }.charge.admit(scope, 1, bytes, "frame shared index")?;
        self.as_ref().admit_storage_in(scope)
    }

    pub fn ptr_eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }

    #[doc(hidden)]
    pub fn downgrade(&self) -> WeakIndex {
        // SAFETY: a live strong handle keeps the allocation alive.
        let weak = unsafe { &self.0.as_ref().weak };
        let mut count = weak.load(Ordering::Relaxed);
        loop {
            if count == usize::MAX {
                std::hint::spin_loop();
                count = weak.load(Ordering::Relaxed);
                continue;
            }
            match weak.compare_exchange_weak(count, increment(count), Ordering::Acquire, Ordering::Relaxed) {
                Ok(_) => return WeakIndex(self.0),
                Err(current) => count = current,
            }
        }
    }

    pub(crate) fn is_exclusive(&self) -> bool {
        // SAFETY: the handle owns a live strong reference.
        let allocation = unsafe { self.0.as_ref() };
        if allocation.weak.compare_exchange(1, usize::MAX, Ordering::Acquire, Ordering::Relaxed).is_err() {
            return false;
        }
        let exclusive = allocation.strong.load(Ordering::Acquire) == 1;
        allocation.weak.store(1, Ordering::Release);
        exclusive
    }

    pub(crate) fn get_mut(&mut self) -> Option<&mut Index> {
        if !self.is_exclusive() {
            return None;
        }
        // SAFETY: no other strong or weak handle exists, and the mutable
        // borrow excludes creation of a handle or reference.
        Some(unsafe { &mut *self.0.as_ref().index.get() })
    }
}

impl std::fmt::Debug for SharedIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_ref().fmt(f)
    }
}

impl PartialEq for SharedIndex {
    fn eq(&self, other: &Self) -> bool {
        self.as_ref() == other.as_ref()
    }
}

impl AsRef<Index> for SharedIndex {
    fn as_ref(&self) -> &Index {
        // SAFETY: the strong reference keeps the initialized index alive.
        unsafe { &*self.0.as_ref().index.get() }
    }
}

impl Deref for SharedIndex {
    type Target = Index;

    fn deref(&self) -> &Index {
        self.as_ref()
    }
}

impl Clone for SharedIndex {
    fn clone(&self) -> Self {
        // SAFETY: our strong reference keeps the index and counters alive.
        let count = unsafe { self.0.as_ref() }.strong.fetch_add(1, Ordering::Relaxed);
        increment(count);
        Self(self.0)
    }
}

impl Drop for SharedIndex {
    fn drop(&mut self) {
        // SAFETY: we own a strong reference. The last strong reference drops
        // the index, then releases the implicit weak reference.
        unsafe {
            let allocation = self.0.as_ref();
            if allocation.strong.fetch_sub(1, Ordering::Release) == 1 {
                fence(Ordering::Acquire);
                let weak = WeakIndex(self.0);
                ManuallyDrop::drop(&mut *allocation.index.get());
                drop(weak);
            }
        }
    }
}

impl WeakIndex {
    pub fn upgrade(&self) -> Option<SharedIndex> {
        // SAFETY: the weak handle keeps the counters alive. A successful
        // nonzero increment prevents the last strong reference from dropping.
        let strong = unsafe { &self.0.as_ref().strong };
        strong.fetch_update(Ordering::Acquire, Ordering::Relaxed, |count| {
            (count != 0).then(|| increment(count))
        }).ok()?;
        Some(SharedIndex(self.0))
    }
}

impl Clone for WeakIndex {
    fn clone(&self) -> Self {
        // SAFETY: an existing weak observer prevents the uniqueness lock.
        let count = unsafe { self.0.as_ref() }.weak.fetch_add(1, Ordering::Relaxed);
        increment(count);
        Self(self.0)
    }
}

impl Drop for WeakIndex {
    fn drop(&mut self) {
        // SAFETY: we own a weak reference. Once the last weak reference
        // retires the index has already been dropped.
        unsafe {
            if self.0.as_ref().weak.fetch_sub(1, Ordering::Release) == 1 {
                fence(Ordering::Acquire);
                drop(Box::from_raw(self.0.as_ptr()));
            }
        }
    }
}

fn increment(count: usize) -> usize {
    if count >= isize::MAX as usize {
        std::process::abort();
    }
    count + 1
}
