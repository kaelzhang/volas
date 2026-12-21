//! Fallible type-erased keepalive handle for Arrow / DLPack / foreign buffers
//! with strict payload-before-refund teardown ordering (AR7 §5.1).

use std::any::Any;
use std::ptr::NonNull;
use std::sync::atomic::{fence, AtomicUsize, Ordering};

use crate::materialization::state::try_box;
use crate::{Result, VolasError};

use super::lease::LeaseBag;
use super::ledger::{MemoryHold, MemoryReservation};

// Rust drops struct fields in declaration order while requiring unsized fields
// (`T: ?Sized`) last; `ManuallyDrop` enforces strict `payload -> leases -> hold`
// teardown order (AR7 §5.2) so storage and foreign C Data release callbacks
// finish before any ledger debit or lease is refunded.
struct OrderedKeepAliveBlock<T: ?Sized> {
    refs: AtomicUsize,
    _hold: std::mem::ManuallyDrop<MemoryHold>,
    _leases: std::mem::ManuallyDrop<LeaseBag>,
    payload: std::mem::ManuallyDrop<T>,
}

impl<T: ?Sized> Drop for OrderedKeepAliveBlock<T> {
    fn drop(&mut self) {
        // SAFETY: each `ManuallyDrop` field is dropped exactly once, strictly
        // in payload -> leases -> hold order so storage / foreign C Data
        // release finishes BEFORE debits refund.
        unsafe {
            std::mem::ManuallyDrop::drop(&mut self.payload);
            std::mem::ManuallyDrop::drop(&mut self._leases);
            std::mem::ManuallyDrop::drop(&mut self._hold);
        }
    }
}

/// Fallible, type-erased strong keepalive replacing infallible
/// `Arc<dyn Any + Send + Sync>` on foreign import and export boundaries.
pub struct KeepAlive {
    ptr: Option<NonNull<OrderedKeepAliveBlock<dyn Any + Send + Sync>>>,
}

// SAFETY: `payload` is `Send + Sync + 'static`, `MemoryHold` and `LeaseBag`
// are `Send + Sync`, and the last reference frees via `Box::from_raw`.
unsafe impl Send for KeepAlive {}
unsafe impl Sync for KeepAlive {}

impl std::fmt::Debug for KeepAlive {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeepAlive")
            .field("active", &self.ptr.is_some())
            .finish()
    }
}

impl Default for KeepAlive {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl KeepAlive {
    #[inline]
    pub const fn empty() -> Self {
        Self { ptr: None }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ptr.is_none()
    }

    /// Fallibly allocate a [`KeepAlive`] owning `payload`, `hold`, and `leases`.
    /// On allocator OOM, drops `payload` strictly before `hold` and `leases`,
    /// returning `Err(VolasError::Memory)` with `MemoryRefusalOrigin::Allocator`.
    pub fn try_new<T: Send + Sync + 'static>(
        payload: T,
        hold: MemoryHold,
        leases: LeaseBag,
        role: &'static str,
    ) -> Result<Self> {
        let block = OrderedKeepAliveBlock {
            refs: AtomicUsize::new(1),
            _hold: std::mem::ManuallyDrop::new(hold),
            _leases: std::mem::ManuallyDrop::new(leases),
            payload: std::mem::ManuallyDrop::new(payload),
        };
        let boxed: Box<OrderedKeepAliveBlock<T>> =
            try_box(block, role).map_err(|_| VolasError::allocator_failure(1, role))?;
        let unsized_box: Box<OrderedKeepAliveBlock<dyn Any + Send + Sync>> = boxed;
        Ok(Self {
            ptr: Some(NonNull::from(Box::leak(unsized_box))),
        })
    }

    /// Atomic fallible constructor transferring a [`MemoryReservation`] into a
    /// [`KeepAlive`]. On allocator OOM, `payload` is destroyed strictly before
    /// `res` refunds the ledger.
    pub fn try_from_reservation<T: Send + Sync + 'static>(
        payload: T,
        res: MemoryReservation,
        leases: LeaseBag,
        role: &'static str,
    ) -> Result<Self> {
        Self::try_new(payload, res.into_hold_infallible(), leases, role)
    }
}

impl Clone for KeepAlive {
    #[inline]
    fn clone(&self) -> Self {
        if let Some(ptr) = self.ptr {
            // SAFETY: `self` holds a live strong reference.
            let prev = unsafe { ptr.as_ref() }.refs.fetch_add(1, Ordering::Relaxed);
            if prev > isize::MAX as usize {
                std::process::abort();
            }
        }
        Self { ptr: self.ptr }
    }
}

impl Drop for KeepAlive {
    #[inline]
    fn drop(&mut self) {
        let Some(ptr) = self.ptr else {
            return;
        };
        // SAFETY: `self` holds a live strong reference.
        if unsafe { ptr.as_ref() }.refs.fetch_sub(1, Ordering::Release) == 1 {
            fence(Ordering::Acquire);
            // SAFETY: last strong reference; pointer originated from `Box::leak`.
            unsafe { drop(Box::from_raw(ptr.as_ptr())) };
        }
    }
}
