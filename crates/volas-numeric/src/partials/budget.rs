//! Byte allowance for live heap-backed expansion words.

use std::ops::DerefMut;
use std::ptr::NonNull;
use std::sync::atomic::{fence, AtomicUsize, Ordering};
use std::sync::Arc;

/// A small inline lock for state owners whose cold path has a zero-allocation
/// bound.
///
/// On Apple targets (`target_vendor = "apple"`), `std::sync::Mutex` on older
/// macOS / libSystem toolchains lazily heap-allocates a 64-byte boxed
/// `pthread_mutex_t` on first lock, before an exhausted ledger can refuse.
/// Wrapping `os_unfair_lock` inline avoids any hidden heap allocation while
/// providing kernel-mediated priority-inheriting sleep under contention. On
/// non-Apple targets `std::sync::Mutex` is already an inline futex-backed lock.
#[cfg(target_vendor = "apple")]
mod platform {
    use std::cell::UnsafeCell;
    use std::marker::PhantomData;
    use std::ops::{Deref, DerefMut};

    #[repr(C)]
    struct OsUnfairLock {
        opaque: u32,
    }

    const OS_UNFAIR_LOCK_INIT: OsUnfairLock = OsUnfairLock { opaque: 0 };

    // `os_unfair_lock_lock` and `os_unfair_lock_unlock` are standard
    // libSystem entry points always linked by Rust's `std` on Apple targets.
    extern "C" {
        fn os_unfair_lock_lock(lock: *mut OsUnfairLock);
        fn os_unfair_lock_unlock(lock: *mut OsUnfairLock);
    }

    pub struct StateLock<T> {
        lock: UnsafeCell<OsUnfairLock>,
        value: UnsafeCell<T>,
    }

    // SAFETY: Shared access to the value requires holding the native lock.
    unsafe impl<T: Send> Sync for StateLock<T> {}

    impl<T> StateLock<T> {
        pub const fn new(value: T) -> Self {
            Self {
                lock: UnsafeCell::new(OS_UNFAIR_LOCK_INIT),
                value: UnsafeCell::new(value),
            }
        }

        pub fn lock(&self) -> impl DerefMut<Target = T> + '_ {
            // SAFETY: The lock is initialized and the borrow pins its address
            // for as long as the non-Send guard can hold it.
            unsafe { os_unfair_lock_lock(self.lock.get()) };
            Guard {
                owner: self,
                _thread: PhantomData,
            }
        }
    }

    struct Guard<'a, T> {
        owner: &'a StateLock<T>,
        _thread: PhantomData<*mut ()>,
    }

    impl<T> Deref for Guard<'_, T> {
        type Target = T;

        fn deref(&self) -> &T {
            // SAFETY: The guard holds the lock.
            unsafe { &*self.owner.value.get() }
        }
    }

    impl<T> DerefMut for Guard<'_, T> {
        fn deref_mut(&mut self) -> &mut T {
            // SAFETY: The guard has exclusive access while holding the lock.
            unsafe { &mut *self.owner.value.get() }
        }
    }

    impl<T> Drop for Guard<'_, T> {
        fn drop(&mut self) {
            // SAFETY: This thread locked the owner and has not unlocked it.
            unsafe { os_unfair_lock_unlock(self.owner.lock.get()) };
        }
    }
}

#[cfg(not(target_vendor = "apple"))]
mod platform {
    use std::ops::DerefMut;
    use std::sync::{Mutex, PoisonError};

    pub struct StateLock<T>(Mutex<T>);

    impl<T> StateLock<T> {
        pub const fn new(value: T) -> Self {
            Self(Mutex::new(value))
        }

        pub fn lock(&self) -> impl DerefMut<Target = T> + '_ {
            self.0.lock().unwrap_or_else(PoisonError::into_inner)
        }
    }
}

pub use platform::StateLock;

impl<T: Default> Default for StateLock<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for StateLock<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.lock().deref_mut().fmt(f)
    }
}

/// Parent ledger for the live allocations of a numeric operation.
pub trait SpillAccount: Send + Sync {
    fn try_acquire(&self, bytes: u128) -> std::result::Result<(), SpillExhausted>;
    fn release(&self, bytes: u128);
}

struct AccountBox<A: ?Sized> {
    refs: AtomicUsize,
    account: A,
}

/// Fallibly constructed reference-counted handle to a [`SpillAccount`].
///
/// Uses [`try_box`] + manual atomic reference counting so callers on stable
/// Rust 1.96.0 never invoke infallible `Arc::new` when bridging spill accounts.
pub struct SpillAccountHandle {
    ptr: NonNull<AccountBox<dyn SpillAccount>>,
}

// SAFETY: `SpillAccount: Send + Sync`; dropping the last handle frees the box
// with `Box::from_raw` on the releasing thread.
unsafe impl Send for SpillAccountHandle {}
unsafe impl Sync for SpillAccountHandle {}

impl SpillAccountHandle {
    /// Allocate a new [`SpillAccountHandle`] fallibly, returning
    /// `Err(SpillExhausted)` on allocator failure without aborting.
    pub fn try_new<A: SpillAccount + 'static>(account: A) -> Result<Self, SpillExhausted> {
        let boxed: Box<AccountBox<A>> = try_box(AccountBox {
            refs: AtomicUsize::new(1),
            account,
        })?;
        let unsized_box: Box<AccountBox<dyn SpillAccount>> = boxed;
        Ok(Self {
            ptr: NonNull::from(Box::leak(unsized_box)),
        })
    }

    #[inline]
    fn as_account(&self) -> &dyn SpillAccount {
        // SAFETY: this handle owns one live reference to the control block.
        unsafe { &self.ptr.as_ref().account }
    }
}

impl Clone for SpillAccountHandle {
    #[inline]
    fn clone(&self) -> Self {
        // SAFETY: this handle owns one live reference to the control block.
        let prev = unsafe { self.ptr.as_ref() }
            .refs
            .fetch_add(1, Ordering::Relaxed);
        if prev > isize::MAX as usize {
            std::process::abort();
        }
        Self { ptr: self.ptr }
    }
}

impl Drop for SpillAccountHandle {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: this handle owns one live reference to the control block.
        if unsafe { self.ptr.as_ref() }
            .refs
            .fetch_sub(1, Ordering::Release)
            == 1
        {
            fence(Ordering::Acquire);
            // SAFETY: last strong reference; pointer originated from `Box::leak`.
            unsafe { drop(Box::from_raw(self.ptr.as_ptr())) };
        }
    }
}

enum AccountRef {
    Handle(SpillAccountHandle),
    // Retained temporarily during M26 Expand–Migrate until AR7 Contract deletes it.
    Arc(Arc<dyn SpillAccount>),
}

impl AccountRef {
    #[inline]
    fn as_account(&self) -> &dyn SpillAccount {
        match self {
            Self::Handle(handle) => handle.as_account(),
            Self::Arc(arc) => arc.as_ref(),
        }
    }
}

/// The allowance shared by expansions within one request.
pub struct SpillBudget {
    account: Option<AccountRef>,
    usage: StateLock<Usage>,
}

#[derive(Clone, Copy, Debug)]
struct Usage {
    limit: u128,
    live: u128,
    peak: u128,
    refusals: u64,
}

/// Snapshot of live, peak, and refused allocations on a [`SpillBudget`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpillReport {
    pub live_bytes: u128,
    pub peak_bytes: u128,
    pub refusal_count: u64,
}

impl std::fmt::Debug for SpillBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let usage = *self.usage.lock();
        f.debug_struct("SpillBudget").field("usage", &usage).finish()
    }
}

#[derive(Debug)]
pub(crate) struct Charge<'a> {
    budget: &'a SpillBudget,
    bytes: u128,
}

impl<'a> Charge<'a> {
    pub(crate) fn from_charged(budget: &'a SpillBudget, bytes: u128) -> Self {
        Self { budget, bytes }
    }

    pub(crate) fn absorb(&mut self, extra: Self) {
        assert!(std::ptr::eq(self.budget, extra.budget));
        self.bytes += extra.bytes;
        std::mem::forget(extra);
    }

    pub(crate) fn bytes(&self) -> u128 {
        self.bytes
    }

    pub(crate) fn into_bytes(self) -> u128 {
        let bytes = self.bytes;
        std::mem::forget(self);
        bytes
    }
}

/// Storage paired with its continuous [`Charge`], declaring `value` before
/// `charge` so dropping frees backing allocations strictly before releasing
/// credit back to the [`SpillBudget`].
pub(crate) struct Charged<'a, T> {
    value: T,
    charge: Charge<'a>,
}

impl<'a, T> Charged<'a, T> {
    pub(crate) fn new(value: T, charge: Charge<'a>) -> Self {
        Self { value, charge }
    }

    pub(crate) fn zero(value: T, budget: &'a SpillBudget) -> Self {
        Self {
            value,
            charge: Charge::from_charged(budget, 0),
        }
    }

    pub(crate) fn as_ref(&self) -> &T {
        &self.value
    }

    pub(crate) fn commit(self) -> (T, u128) {
        (self.value, self.charge.into_bytes())
    }
}

impl Drop for Charge<'_> {
    fn drop(&mut self) {
        self.budget.release(self.bytes);
    }
}

/// The request or allocator could not supply expansion storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpillExhausted;

/// A proof-backed bounded operation can use inline storage only.
pub(crate) static INLINE_ONLY: SpillBudget = SpillBudget::new(0);

impl SpillBudget {
    pub const fn new(bytes: u128) -> Self {
        Self {
            account: None,
            usage: StateLock::new(Usage {
                limit: bytes,
                live: 0,
                peak: 0,
                refusals: 0,
            }),
        }
    }

    pub fn with_account(account: std::sync::Arc<dyn SpillAccount>) -> Self {
        Self {
            account: Some(AccountRef::Arc(account)),
            ..Self::new(u128::MAX)
        }
    }

    /// Construct a [`SpillBudget`] backed by a fallibly allocated
    /// [`SpillAccountHandle`].
    pub fn with_account_handle(account: SpillAccountHandle) -> Self {
        Self {
            account: Some(AccountRef::Handle(account)),
            ..Self::new(u128::MAX)
        }
    }

    pub fn report(&self) -> SpillReport {
        let usage = *self.usage.lock();
        SpillReport {
            live_bytes: usage.live,
            peak_bytes: usage.peak,
            refusal_count: usage.refusals,
        }
    }

    pub fn reset_peak(&self) {
        let mut usage = self.usage.lock();
        usage.peak = usage.live;
    }

    pub(crate) fn hold(&self, bytes: u128) -> Result<Charge<'_>, SpillExhausted> {
        self.charge(bytes)?;
        Ok(Charge {
            budget: self,
            bytes,
        })
    }

    pub(crate) fn charge(&self, bytes: u128) -> Result<(), SpillExhausted> {
        if bytes == 0 {
            return Ok(());
        }
        if let Some(account) = &self.account {
            if let Err(err) = account.as_account().try_acquire(bytes) {
                let mut usage = self.usage.lock();
                usage.refusals = usage.refusals.saturating_add(1);
                return Err(err);
            }
        }
        let result = {
            let mut usage = self.usage.lock();
            if let Some(live) = usage
                .live
                .checked_add(bytes)
                .filter(|&live| live <= usage.limit)
            {
                usage.live = live;
                usage.peak = usage.peak.max(live);
                Ok(())
            } else {
                usage.refusals = usage.refusals.saturating_add(1);
                Err(SpillExhausted)
            }
        };
        if let (Err(_), Some(account)) = (result, &self.account) {
            account.as_account().release(bytes);
        }
        result
    }

    pub(crate) fn release(&self, bytes: u128) {
        if bytes == 0 {
            return;
        }
        {
            let mut usage = self.usage.lock();
            debug_assert!(
                usage.live >= bytes,
                "SpillBudget underflow: live={} < release={}",
                usage.live,
                bytes
            );
            usage.live -= bytes;
        }
        if let Some(account) = &self.account {
            account.as_account().release(bytes);
        }
    }
}

#[inline]
pub(crate) fn ordinary<T>(result: Result<T, SpillExhausted>) -> T {
    result.expect("cannot allocate numeric expansion storage")
}

/// Allocate a `Box<T>` fallibly under the unified `SpillExhausted` protocol.
/// The caller charges the box through `SpillBudget` (e.g. via `RecoveryBox`).
pub(crate) fn try_box<T>(value: T) -> Result<Box<T>, SpillExhausted> {
    let mut storage = Vec::new();
    storage.try_reserve_exact(1).map_err(|_| SpillExhausted)?;
    storage.push(value);
    let boxed: Box<[T; 1]> = storage
        .into_boxed_slice()
        .try_into()
        .map_err(|_| SpillExhausted)?;
    // SAFETY: a one-element array has the same layout as its element.
    Ok(unsafe { Box::from_raw(Box::into_raw(boxed).cast::<T>()) })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use super::*;

    struct DropCountingAccount {
        cap: u128,
        live: StateLock<u128>,
        acquires: AtomicUsize,
        releases: AtomicUsize,
        drops: Arc<AtomicUsize>,
    }

    impl SpillAccount for DropCountingAccount {
        fn try_acquire(&self, bytes: u128) -> Result<(), SpillExhausted> {
            let mut live = self.live.lock();
            let next = live.checked_add(bytes).filter(|&v| v <= self.cap).ok_or(SpillExhausted)?;
            *live = next;
            self.acquires.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }

        fn release(&self, bytes: u128) {
            let mut live = self.live.lock();
            *live -= bytes;
            self.releases.fetch_add(1, Ordering::Relaxed);
        }
    }

    impl Drop for DropCountingAccount {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn spill_account_handle_try_new_refcounts_and_drops_once() {
        let drops = Arc::new(AtomicUsize::new(0));
        let handle = SpillAccountHandle::try_new(DropCountingAccount {
            cap: 256,
            live: StateLock::new(0),
            acquires: AtomicUsize::new(0),
            releases: AtomicUsize::new(0),
            drops: Arc::clone(&drops),
        })
        .unwrap();
        let clone = handle.clone();
        let budget = SpillBudget::with_account_handle(handle);

        budget.charge(128).unwrap();
        assert_eq!(budget.report().live_bytes, 128);
        assert_eq!(budget.charge(200), Err(SpillExhausted));
        assert_eq!(budget.report().refusal_count, 1);
        assert_eq!(budget.charge(u128::MAX), Err(SpillExhausted));
        assert_eq!(budget.report().refusal_count, 2);
        budget.release(128);
        assert_eq!(budget.report().live_bytes, 0);

        drop(budget);
        assert_eq!(drops.load(Ordering::Relaxed), 0);
        drop(clone);
        assert_eq!(drops.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn spill_account_handle_zero_cap_refuses_cleanly() {
        let drops = Arc::new(AtomicUsize::new(0));
        let handle = SpillAccountHandle::try_new(DropCountingAccount {
            cap: 0,
            live: StateLock::new(0),
            acquires: AtomicUsize::new(0),
            releases: AtomicUsize::new(0),
            drops: Arc::clone(&drops),
        })
        .unwrap();
        let budget = SpillBudget::with_account_handle(handle);
        assert_eq!(budget.charge(8), Err(SpillExhausted));
        assert_eq!(budget.report().live_bytes, 0);
        assert_eq!(budget.report().refusal_count, 1);
        drop(budget);
        assert_eq!(drops.load(Ordering::Relaxed), 1);
    }
}
