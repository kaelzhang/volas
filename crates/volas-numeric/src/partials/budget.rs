//! Byte allowance for live heap-backed expansion words.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, Ordering};

/// The allowance shared by expansions within one request.
pub struct SpillBudget {
    locked: AtomicBool,
    usage: UnsafeCell<Usage>,
}

// SAFETY: every read and write of Usage is serialized by with_usage.
unsafe impl Sync for SpillBudget {}

#[derive(Clone, Copy, Debug)]
struct Usage {
    limit: u128,
    live: u128,
    peak: u128,
}

impl std::fmt::Debug for SpillBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let usage = self.with_usage(|usage| *usage);
        f.debug_struct("SpillBudget").field("usage", &usage).finish()
    }
}

#[derive(Debug)]
pub(crate) struct Charge<'a> {
    budget: &'a SpillBudget,
    bytes: u128,
}

impl Charge<'_> {
    pub(crate) fn absorb(&mut self, extra: Self) {
        assert!(std::ptr::eq(self.budget, extra.budget));
        self.bytes += extra.bytes;
        std::mem::forget(extra);
    }

    pub(crate) fn bytes(&self) -> u128 { self.bytes }
}

impl Drop for Charge<'_> {
    fn drop(&mut self) {
        self.budget.release(self.bytes);
    }
}

/// Borrowed or shared handle to a request's [`SpillBudget`].
#[derive(Clone, Debug)]
pub(crate) enum BudgetRef<'a> {
    Borrowed(&'a SpillBudget),
    #[cfg(test)]
    Shared(std::sync::Arc<SpillBudget>),
}

impl std::ops::Deref for BudgetRef<'_> {
    type Target = SpillBudget;

    #[inline]
    fn deref(&self) -> &SpillBudget {
        match self {
            Self::Borrowed(budget) => budget,
            #[cfg(test)]
            Self::Shared(budget) => budget,
        }
    }
}

/// The request or allocator could not supply expansion storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpillExhausted;

impl SpillBudget {
    pub fn new(bytes: u128) -> Self {
        Self { locked: AtomicBool::new(false), usage: UnsafeCell::new(Usage { limit: bytes, live: 0, peak: 0 }) }
    }

    // These sections only update the three counters. On macOS, std::sync::Mutex
    // allocates a platform lock on first use, before an exhausted ledger can refuse.
    fn with_usage<T>(&self, update: impl FnOnce(&mut Usage) -> T) -> T {
        struct Unlock<'a>(&'a AtomicBool);
        impl Drop for Unlock<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        while self.locked.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
            while self.locked.load(Ordering::Relaxed) {
                std::hint::spin_loop();
            }
        }
        let _unlock = Unlock(&self.locked);
        // SAFETY: this thread owns the lock until _unlock is dropped.
        update(unsafe { &mut *self.usage.get() })
    }

    /// Change the allowance when another phase takes or returns resident bytes.
    #[doc(hidden)]
    pub fn set_limit(&self, bytes: u128) -> Result<(), SpillExhausted> {
        self.with_usage(|usage| {
            if usage.live > bytes {
                return Err(SpillExhausted);
            }
            usage.limit = bytes;
            Ok(())
        })
    }

    #[doc(hidden)]
    pub fn live_bytes(&self) -> u128 {
        self.with_usage(|usage| usage.live)
    }

    #[doc(hidden)]
    pub fn peak_bytes(&self) -> u128 {
        self.with_usage(|usage| usage.peak)
    }

    pub(crate) fn hold(&self, bytes: u128) -> Result<Charge<'_>, SpillExhausted> {
        self.charge(bytes)?;
        Ok(Charge { budget: self, bytes })
    }

    pub(crate) fn charge(&self, bytes: u128) -> Result<(), SpillExhausted> {
        self.with_usage(|usage| {
            let live = usage.live.checked_add(bytes).filter(|&live| live <= usage.limit).ok_or(SpillExhausted)?;
            usage.live = live;
            usage.peak = usage.peak.max(live);
            Ok(())
        })
    }

    pub(crate) fn release(&self, bytes: u128) {
        self.with_usage(|usage| {
            debug_assert!(usage.live >= bytes, "SpillBudget underflow: live={} < release={}", usage.live, bytes);
            usage.live = usage.live.saturating_sub(bytes);
        });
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
    let boxed: Box<[T; 1]> = storage.into_boxed_slice().try_into().map_err(|_| SpillExhausted)?;
    // SAFETY: a one-element array has the same layout as its element.
    Ok(unsafe { Box::from_raw(Box::into_raw(boxed).cast::<T>()) })
}
