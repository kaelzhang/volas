//! Fallible, budget-admitted shared pointer replacing raw `Arc::new` / `Arc::make_mut`.

use std::any::Any;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{fence, AtomicUsize, Ordering};
use std::sync::Arc;

use crate::Result;

use super::{try_box, AdmittedWorkspace, AllocationOwner};

#[derive(Debug)]
struct ArcBlock<T> {
    refs: AtomicUsize,
    // Drop the payload before releasing its ledger debit.
    value: T,
    owner: AllocationOwner,
}

/// Budget-admitted shared pointer backed by a single fallible heap allocation.
pub struct AdmittedArc<T> {
    ptr: NonNull<ArcBlock<T>>,
}

// SAFETY: like Arc, shared access requires Sync and the last drop can run on any thread.
unsafe impl<T: Send + Sync> Send for AdmittedArc<T> {}
unsafe impl<T: Send + Sync> Sync for AdmittedArc<T> {}

impl<T: std::fmt::Debug> std::fmt::Debug for AdmittedArc<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.block().value.fmt(f)
    }
}

impl<T> Clone for AdmittedArc<T> {
    #[inline]
    fn clone(&self) -> Self {
        let old = self.block().refs.fetch_add(1, Ordering::Relaxed);
        if old > isize::MAX as usize {
            std::process::abort();
        }
        Self { ptr: self.ptr }
    }
}

impl<T> Drop for AdmittedArc<T> {
    fn drop(&mut self) {
        if self.block().refs.fetch_sub(1, Ordering::Release) == 1 {
            fence(Ordering::Acquire);
            // SAFETY: this was the last strong reference to the Box-allocated block.
            unsafe { drop(Box::from_raw(self.ptr.as_ptr())) };
        }
    }
}

impl<T> Deref for AdmittedArc<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        &self.block().value
    }
}

impl<T: PartialEq> PartialEq for AdmittedArc<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.ptr == other.ptr || self.block().value == other.block().value
    }
}

impl<T: Eq> Eq for AdmittedArc<T> {}

impl<T> AdmittedArc<T> {
    #[inline]
    fn block(&self) -> &ArcBlock<T> {
        // SAFETY: this handle owns one live strong reference.
        unsafe { self.ptr.as_ref() }
    }

    #[inline]
    pub(crate) const fn allocation_bytes() -> u128 {
        std::mem::size_of::<ArcBlock<T>>() as u128
    }

    /// Admit and fallibly heap-allocate a shared `value` on `ws`.
    pub fn try_new(value: T, ws: &AdmittedWorkspace) -> Result<Self> {
        let bytes = Self::allocation_bytes();
        let reservation = ws.reserve(1, bytes)?;
        let owner = reservation.into_owner(bytes)?;
        let boxed = try_box(ArcBlock { refs: AtomicUsize::new(1), value, owner }, ws.role)?;
        Ok(Self { ptr: NonNull::from(Box::leak(boxed)) })
    }

    /// Construct an unbudgeted shared allocation for convenience constructors
    /// that do not take a workspace; subsequent `admit_storage_in` attaches a
    /// ledger charge to this block's `AllocationOwner`.
    pub(crate) fn new_untracked(value: T, role: &'static str) -> Self {
        let owner = AllocationOwner::untracked_with_bytes(Self::allocation_bytes(), role);
        let boxed = Box::new(ArcBlock { refs: AtomicUsize::new(1), value, owner });
        Self { ptr: NonNull::from(Box::leak(boxed)) }
    }

    /// Mutable access when this handle is the sole owner (no other strong handles).
    #[inline]
    pub fn get_mut(this: &mut Self) -> Option<&mut T> {
        if this.block().refs.load(Ordering::Acquire) == 1 {
            // SAFETY: sole strong reference and exclusive borrow of `this`.
            Some(unsafe { &mut this.ptr.as_mut().value })
        } else {
            None
        }
    }

    /// Ensure exclusive mutable access, funding a clone via `ws` when shared.
    pub fn try_make_mut<'a>(this: &'a mut Self, ws: &AdmittedWorkspace) -> Result<&'a mut T>
    where
        T: Clone,
    {
        if this.block().refs.load(Ordering::Acquire) == 1 {
            // SAFETY: sole strong reference and exclusive borrow of `this`.
            return Ok(unsafe { &mut this.ptr.as_mut().value });
        }
        let cloned = Self::try_new(this.block().value.clone(), ws)?;
        *this = cloned;
        // SAFETY: freshly created single-owner handle.
        Ok(unsafe { &mut this.ptr.as_mut().value })
    }

    /// Number of strong handles sharing this allocation.
    #[inline]
    pub fn strong_count(this: &Self) -> usize {
        this.block().refs.load(Ordering::Acquire)
    }

    /// Ledger owner backing this shared allocation's control block.
    #[inline]
    pub fn owner(&self) -> &AllocationOwner {
        &self.block().owner
    }

    #[inline]
    pub(crate) fn try_unwrap(this: Self) -> std::result::Result<T, Self> {
        if this.block().refs.load(Ordering::Acquire) != 1 {
            return Err(this);
        }
        let ptr = this.ptr.as_ptr();
        std::mem::forget(this);
        // SAFETY: sole strong reference; reclaim the Box and drop owner after moving value out.
        let ArcBlock { value, .. } = unsafe { *Box::from_raw(ptr) };
        Ok(value)
    }

    #[inline]
    pub(crate) fn keepalive(&self) -> Arc<dyn Any + Send + Sync>
    where
        T: Send + Sync + 'static,
    {
        Arc::new(self.clone()) as Arc<dyn Any + Send + Sync>
    }
}
