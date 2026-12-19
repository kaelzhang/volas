//! Byte allowance for live heap-backed expansion words.

use std::cell::UnsafeCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Parent ledger for the live allocations of a numeric operation.
pub trait SpillAccount: Send + Sync {
    fn try_acquire(&self, bytes: u128) -> std::result::Result<(), SpillExhausted>;
    fn release(&self, bytes: u128);
}

/// The allowance shared by expansions within one request.
pub struct SpillBudget {
    account: Option<Arc<dyn SpillAccount>>,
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

/// The request or allocator could not supply expansion storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpillExhausted;

/// A proof-backed bounded operation can use inline storage only.
pub(crate) static INLINE_ONLY: SpillBudget = SpillBudget::new(0);

impl SpillBudget {
    pub const fn new(bytes: u128) -> Self {
        Self {
            account: None,
            locked: AtomicBool::new(false),
            usage: UnsafeCell::new(Usage { limit: bytes, live: 0, peak: 0, refusals: 0 }),
        }
    }

    pub fn with_account(account: std::sync::Arc<dyn SpillAccount>) -> Self {
        Self { account: Some(account), ..Self::new(u128::MAX) }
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
        const SPIN_LIMIT: u32 = 64;
        let mut spins = 0u32;
        while self.locked.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
            while self.locked.load(Ordering::Relaxed) {
                if spins < SPIN_LIMIT {
                    spins += 1;
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
        }
        let _unlock = Unlock(&self.locked);
        // SAFETY: this thread owns the lock until _unlock is dropped.
        update(unsafe { &mut *self.usage.get() })
    }

    pub fn report(&self) -> SpillReport {
        self.with_usage(|usage| SpillReport {
            live_bytes: usage.live,
            peak_bytes: usage.peak,
            refusal_count: usage.refusals,
        })
    }

    pub fn reset_peak(&self) {
        self.with_usage(|usage| usage.peak = usage.live);
    }

    pub(crate) fn hold(&self, bytes: u128) -> Result<Charge<'_>, SpillExhausted> {
        self.charge(bytes)?;
        Ok(Charge { budget: self, bytes })
    }

    pub(crate) fn charge(&self, bytes: u128) -> Result<(), SpillExhausted> {
        if bytes == 0 { return Ok(()); }
        if let Some(account) = &self.account {
            if let Err(err) = account.try_acquire(bytes) {
                self.with_usage(|usage| {
                    usage.refusals = usage.refusals.saturating_add(1);
                });
                return Err(err);
            }
        }
        let result = self.with_usage(|usage| {
            let Some(live) = usage.live.checked_add(bytes).filter(|&live| live <= usage.limit) else {
                usage.refusals = usage.refusals.saturating_add(1);
                return Err(SpillExhausted);
            };
            usage.live = live;
            usage.peak = usage.peak.max(live);
            Ok(())
        });
        if let (Err(_), Some(account)) = (result, &self.account) {
            account.release(bytes);
        }
        result
    }

    pub(crate) fn release(&self, bytes: u128) {
        if bytes == 0 { return; }
        self.with_usage(|usage| {
            debug_assert!(usage.live >= bytes, "SpillBudget underflow: live={} < release={}", usage.live, bytes);
            usage.live -= bytes;
        });
        if let Some(account) = &self.account {
            account.release(bytes);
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
    let boxed: Box<[T; 1]> = storage.into_boxed_slice().try_into().map_err(|_| SpillExhausted)?;
    // SAFETY: a one-element array has the same layout as its element.
    Ok(unsafe { Box::from_raw(Box::into_raw(boxed).cast::<T>()) })
}
