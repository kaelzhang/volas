//! Unified strong-only reference-counted heap storage with fallible allocation.

use std::alloc::{alloc, dealloc, Layout};
use std::mem::ManuallyDrop;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{fence, AtomicUsize, Ordering};

use crate::Result;

use super::lease::OwnerId;
use super::reservation_error;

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
    owner_id: OwnerId,
    value: T,
    meta: C,
}

/// Pre-allocated, uninitialized [`RefBlock`] slot that can be initialized
/// infallibly via [`Self::init`]. Dropping before `init` frees the physical
/// block before dropping `meta`.
#[doc(hidden)]
pub struct RefSlot<T, C> {
    ptr: NonNull<RefBlock<T, C>>,
    meta: ManuallyDrop<C>,
}

// SAFETY: `RefSlot` exclusively owns the uninitialized allocation and `meta`.
unsafe impl<T: Send, C: Send> Send for RefSlot<T, C> {}

impl<T, C> RefSlot<T, C> {
    #[doc(hidden)]
    pub fn try_alloc(meta: C, role: &'static str) -> Result<Self> {
        let layout = Layout::new::<RefBlock<T, C>>();
        debug_assert!(layout.size() > 0, "RefBlock always contains AtomicUsize");
        // SAFETY: `layout` has non-zero size (`AtomicUsize`).
        let raw = unsafe { alloc(layout) }.cast::<RefBlock<T, C>>();
        let ptr = NonNull::new(raw).ok_or_else(|| reservation_error(1, role))?;
        Ok(Self {
            ptr,
            meta: ManuallyDrop::new(meta),
        })
    }

    #[doc(hidden)]
    pub fn init(mut self, value: T) -> RefHandle<T, C> {
        let ptr = self.ptr;
        // SAFETY: `self` is forgotten immediately after taking `meta`, so `Drop`
        // will not double-drop `meta` or free `ptr`.
        let meta = unsafe { ManuallyDrop::take(&mut self.meta) };
        std::mem::forget(self);
        // SAFETY: `ptr` was allocated with `Layout::new::<RefBlock<T, C>>()`
        // and is uniquely owned.
        unsafe {
            ptr.as_ptr().write(RefBlock {
                refs: AtomicUsize::new(1),
                owner_id: OwnerId::next(),
                value,
                meta,
            });
        }
        RefHandle(ptr)
    }
}

impl<T, C> Drop for RefSlot<T, C> {
    fn drop(&mut self) {
        let layout = Layout::new::<RefBlock<T, C>>();
        // Free physical storage before dropping `meta` (which refunds the debit).
        // SAFETY: `self.ptr` was allocated with `layout` and never initialized.
        unsafe { dealloc(self.ptr.as_ptr().cast::<u8>(), layout) };
        // SAFETY: `meta` has not been taken because `init` forgets `self`.
        unsafe { ManuallyDrop::drop(&mut self.meta) };
    }
}

/// Pre-allocated, uninitialized [`RefBlock`] slot whose `value` and `meta` are
/// supplied later via infallible [`Self::init`]. Dropping before `init` frees
/// the raw allocation without dropping any uninitialized payload.
pub(crate) struct UninitRefSlot<T, C>(NonNull<RefBlock<T, C>>);

// SAFETY: `UninitRefSlot` exclusively owns the uninitialized allocation.
unsafe impl<T: Send, C: Send> Send for UninitRefSlot<T, C> {}

impl<T, C> UninitRefSlot<T, C> {
    pub(crate) fn try_alloc(role: &'static str) -> Result<Self> {
        let layout = Layout::new::<RefBlock<T, C>>();
        debug_assert!(layout.size() > 0, "RefBlock always contains AtomicUsize");
        // SAFETY: `layout` has non-zero size (`AtomicUsize`).
        let raw = unsafe { alloc(layout) }.cast::<RefBlock<T, C>>();
        let ptr = NonNull::new(raw).ok_or_else(|| reservation_error(1, role))?;
        Ok(Self(ptr))
    }

    #[inline]
    pub(crate) fn init(self, value: T, meta: C) -> RefHandle<T, C> {
        let ptr = self.0;
        std::mem::forget(self);
        // SAFETY: `ptr` was allocated with `Layout::new::<RefBlock<T, C>>()`
        // and is uniquely owned.
        unsafe {
            ptr.as_ptr().write(RefBlock {
                refs: AtomicUsize::new(1),
                owner_id: OwnerId::next(),
                value,
                meta,
            });
        }
        RefHandle(ptr)
    }
}

impl<T, C> Drop for UninitRefSlot<T, C> {
    fn drop(&mut self) {
        let layout = Layout::new::<RefBlock<T, C>>();
        // SAFETY: `self.0` was allocated with `layout` and never initialized.
        unsafe { dealloc(self.0.as_ptr().cast::<u8>(), layout) };
    }
}

/// Sole `unsafe` strong-only reference-counted handle backing [`StateShare`]
/// (`C = ()`) and `TrackedHandle` (`C = (MemoryHold, u64)`).
#[doc(hidden)]
pub struct RefHandle<T, C>(NonNull<RefBlock<T, C>>);

// SAFETY: shared access requires `T: Sync` and `C: Sync`; the last release may
// drop both `value` and `meta` from any owning thread, requiring `Send`.
unsafe impl<T: Send + Sync, C: Send + Sync> Send for RefHandle<T, C> {}
unsafe impl<T: Send + Sync, C: Send + Sync> Sync for RefHandle<T, C> {}

impl<T, C> RefHandle<T, C> {
    #[inline]
    pub(crate) const fn allocation_bytes() -> u128 {
        std::mem::size_of::<RefBlock<T, C>>() as u128
    }

    #[doc(hidden)]
    pub fn try_new(value: T, meta: C, role: &'static str) -> Result<Self> {
        let boxed = try_box(
            RefBlock {
                refs: AtomicUsize::new(1),
                owner_id: OwnerId::next(),
                value,
                meta,
            },
            role,
        )?;
        Ok(Self(NonNull::from(Box::leak(boxed))))
    }

    pub(crate) fn new_infallible(value: T, meta: C) -> Self {
        let boxed = Box::new(RefBlock {
            refs: AtomicUsize::new(1),
            owner_id: OwnerId::next(),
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
    #[doc(hidden)]
    pub fn get(&self) -> &T {
        &self.block().value
    }

    #[inline]
    #[doc(hidden)]
    pub fn meta(&self) -> &C {
        &self.block().meta
    }

    #[inline]
    #[doc(hidden)]
    pub fn strong_count(&self) -> usize {
        self.block().refs.load(Ordering::Acquire)
    }

    #[inline]
    #[doc(hidden)]
    pub fn get_mut(&mut self) -> Option<&mut T> {
        if self.block().refs.load(Ordering::Acquire) == 1 {
            // SAFETY: sole strong reference and exclusive borrow of `self`.
            Some(unsafe { &mut self.0.as_mut().value })
        } else {
            None
        }
    }

    #[inline]
    #[doc(hidden)]
    pub fn try_unwrap(self) -> std::result::Result<T, Self> {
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
    #[doc(hidden)]
    pub fn identity(&self) -> usize {
        self.0.as_ptr().addr()
    }

    #[inline]
    #[doc(hidden)]
    pub fn owner_id(&self) -> OwnerId {
        self.block().owner_id
    }

    #[inline]
    #[doc(hidden)]
    pub fn ptr_eq(&self, other: &Self) -> bool {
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
    #[inline]
    pub(crate) const fn allocation_bytes() -> u128 {
        RefHandle::<T, ()>::allocation_bytes()
    }

    #[doc(hidden)]
    pub fn try_new(value: T, role: &'static str) -> Result<Self> {
        Ok(Self(RefHandle::try_new(value, (), role)?))
    }

    pub(crate) fn new_infallible(value: T) -> Self {
        Self(RefHandle::new_infallible(value, ()))
    }

    #[inline]
    pub(crate) fn from_ref_handle(handle: RefHandle<T, ()>) -> Self {
        Self(handle)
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
    pub fn strong_count(&self) -> usize {
        self.0.strong_count()
    }

    #[doc(hidden)]
    #[inline]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        self.0.ptr_eq(&other.0)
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

    #[doc(hidden)]
    #[inline]
    pub fn owner_id(&self) -> OwnerId {
        self.0.owner_id()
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

impl<T: PartialEq> PartialEq for StateShare<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.ptr_eq(&other.0) || self.0.get() == other.0.get()
    }
}

impl<T: Eq> Eq for StateShare<T> {}

impl<T: std::fmt::Debug> std::fmt::Debug for StateShare<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.get().fmt(f)
    }
}
