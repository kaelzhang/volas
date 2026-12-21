//! Shared quantized capacity ledger, mutable operator reservations, and
//! backing-owner holds (AR7 §1, §6.5, §6.6).

use std::ops::Deref;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use crate::error::MemoryRefusalOrigin;
use super::refcount::StateShare;
use crate::{host_memory, Result, VolasError};

use super::lease::LeaseRegistry;
use super::spill::LentSpill;

/// Default quantization granularity (64 KiB).
pub const DEFAULT_QUANTUM_BYTES: u64 = 65_536;

#[derive(Clone, Copy, Debug, Default)]
struct CapacityCounters {
    used: u64,
    peak: u64,
    refusal_count: u64,
}

/// Shared ledger state. Lock order invariant: `lease_registry` is ALWAYS
/// acquired before `counters` (never `counters` before `lease_registry`).
pub(super) struct LedgerInner {
    limit: u64,
    quantum: u64,
    explicit_cap: bool,
    host_limit: u64,
    counters: Mutex<CapacityCounters>,
    live_handles: AtomicUsize,
    lease_registry: Mutex<LeaseRegistry>,
}

impl std::fmt::Debug for LedgerInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let c = self.lock_counters();
        f.debug_struct("LedgerInner")
            .field("limit", &self.limit)
            .field("quantum", &self.quantum)
            .field("explicit_cap", &self.explicit_cap)
            .field("used", &c.used)
            .field("peak", &c.peak)
            .field("refusal_count", &c.refusal_count)
            .finish()
    }
}

/// Canonical single rounding rule (AR7 §1.1):
/// `Q(0) = 0`, otherwise `min(ceil(n / q) * q, limit)` computed in `u128`.
#[inline]
pub(super) fn quantize(n: u128, q: u64, limit: u64) -> u64 {
    if n == 0 {
        return 0;
    }
    let q = u128::from(q);
    let rounded = n.div_ceil(q).saturating_mul(q);
    rounded.min(u128::from(limit)) as u64
}

impl LedgerInner {
    fn new(limit: u64, quantum: u64, explicit_cap: bool, host_limit: u64) -> Self {
        Self {
            limit,
            quantum,
            explicit_cap,
            host_limit,
            counters: Mutex::new(CapacityCounters::default()),
            live_handles: AtomicUsize::new(0),
            lease_registry: Mutex::new(LeaseRegistry::default()),
        }
    }

    #[inline]
    fn lock_counters(&self) -> std::sync::MutexGuard<'_, CapacityCounters> {
        self.counters.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[inline]
    pub(super) fn lock_lease_registry(&self) -> std::sync::MutexGuard<'_, LeaseRegistry> {
        self.lease_registry
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    #[inline]
    pub(super) fn inc_live_handle(&self) {
        self.live_handles.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn dec_live_handle(&self) {
        self.live_handles.fetch_sub(1, Ordering::Release);
    }

    #[inline]
    pub(super) fn is_live(&self) -> bool {
        self.live_handles.load(Ordering::Acquire) > 0
    }

    #[inline]
    pub(super) fn limit(&self) -> u64 {
        self.limit
    }

    #[inline]
    pub(super) fn quantum(&self) -> u64 {
        self.quantum
    }

    fn origin_for(&self, requested_or_total: u128) -> (MemoryRefusalOrigin, u128) {
        if self.explicit_cap && requested_or_total <= u128::from(self.host_limit) {
            (MemoryRefusalOrigin::ExplicitCap, u128::from(self.limit))
        } else {
            (MemoryRefusalOrigin::HostCap, u128::from(self.host_limit))
        }
    }

    #[cold]
    #[inline(never)]
    fn refusal_error(
        &self,
        role: &str,
        requested_bytes: u128,
        additional_debit_bytes: u128,
        used: u64,
    ) -> VolasError {
        let available = self.limit.saturating_sub(used);
        let total = u128::from(used).saturating_add(additional_debit_bytes);
        let (origin, effective_limit) = self.origin_for(total.max(requested_bytes));
        let message = match origin {
            MemoryRefusalOrigin::ExplicitCap => format!(
                "cannot reserve {role}: {requested_bytes} bytes requested ({additional_debit_bytes} additional reserved bytes needed, {available} available under memory budget of {effective_limit} bytes)"
            ),
            MemoryRefusalOrigin::HostCap => format!(
                "cannot reserve {role}: {requested_bytes} bytes requested ({additional_debit_bytes} additional reserved bytes needed, {available} available under the host's physical memory of {effective_limit} bytes)"
            ),
            MemoryRefusalOrigin::Allocator => format!("cannot reserve {role}"),
        };
        VolasError::quantized_memory_failure(
            message,
            origin,
            requested_bytes,
            additional_debit_bytes,
            available,
            effective_limit,
        )
    }

    pub(super) fn record_early_refusal(&self, role: &str, requested_bytes: u128) -> VolasError {
        let used = {
            let mut c = self.lock_counters();
            c.refusal_count = c.refusal_count.saturating_add(1);
            c.used
        };
        self.refusal_error(role, requested_bytes, requested_bytes, used)
    }

    pub(super) fn try_debit(
        &self,
        requested_bytes: u128,
        additional_debit: u64,
        role: &str,
    ) -> Result<()> {
        if additional_debit == 0 {
            return Ok(());
        }
        let mut c = self.lock_counters();
        let available = self.limit.saturating_sub(c.used);
        if additional_debit > available {
            c.refusal_count = c.refusal_count.saturating_add(1);
            let used = c.used;
            drop(c);
            return Err(self.refusal_error(
                role,
                requested_bytes,
                u128::from(additional_debit),
                used,
            ));
        }
        c.used += additional_debit;
        if c.used > c.peak {
            c.peak = c.used;
        }
        Ok(())
    }

    pub(super) fn refund(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let mut c = self.lock_counters();
        debug_assert!(
            c.used >= bytes,
            "AR7 ledger underflow: used={} < refund={}",
            c.used,
            bytes
        );
        c.used = c.used.saturating_sub(bytes);
    }

    pub(super) fn report(&self) -> MemoryReport {
        let c = *self.lock_counters();
        MemoryReport {
            limit_bytes: u128::from(self.limit),
            reserved_bytes: c.used,
            peak_reserved_bytes: c.peak,
            quantum_bytes: self.quantum,
            explicit_cap: self.explicit_cap,
            refusal_count: c.refusal_count,
        }
    }

    pub(super) fn reset_peak(&self) {
        let mut c = self.lock_counters();
        c.peak = c.used;
    }

    pub(super) fn spill_refusal_error(&self, role: &str) -> VolasError {
        let used = self.lock_counters().used;
        let available = self.limit.saturating_sub(used);
        let (origin, effective_limit) = if self.explicit_cap {
            (MemoryRefusalOrigin::ExplicitCap, u128::from(self.limit))
        } else {
            (MemoryRefusalOrigin::HostCap, u128::from(self.host_limit))
        };
        let message = match origin {
            MemoryRefusalOrigin::ExplicitCap => {
                format!("cannot reserve 1 {role}: exceeds the memory budget of {effective_limit} bytes")
            }
            MemoryRefusalOrigin::HostCap => {
                format!("cannot reserve 1 {role}: exceeds the host's physical memory of {effective_limit} bytes")
            }
            MemoryRefusalOrigin::Allocator => format!("cannot reserve 1 {role}"),
        };
        VolasError::quantized_memory_failure(message, origin, 0, 0, available, effective_limit)
    }
}

/// RAII wrapper maintaining `LedgerInner::live_handles` for every live
/// [`MemoryBudget`] handle (excluding debits, holds, and leases).
#[derive(Debug)]
struct LiveLedger(StateShare<LedgerInner>);

impl LiveLedger {
    #[inline]
    fn new(share: StateShare<LedgerInner>) -> Self {
        // Eagerly initialize std::sync::Mutex internals on platforms (macOS)
        // that lazily allocate on first lock, so subsequent reservations and
        // OOM fault-injection paths never allocate inside `Mutex::lock()`.
        drop(share.get().lock_counters());
        drop(share.get().lock_lease_registry());
        share.get().inc_live_handle();
        Self(share)
    }

    #[inline]
    fn share(&self) -> &StateShare<LedgerInner> {
        &self.0
    }
}

impl Clone for LiveLedger {
    #[inline]
    fn clone(&self) -> Self {
        self.0.get().inc_live_handle();
        Self(StateShare::clone(&self.0))
    }
}

impl Drop for LiveLedger {
    #[inline]
    fn drop(&mut self) {
        self.0.get().dec_live_handle();
    }
}

/// Public snapshot of an AR7 quantized [`MemoryBudget`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryReport {
    pub limit_bytes: u128,
    pub reserved_bytes: u64,
    pub peak_reserved_bytes: u64,
    pub quantum_bytes: u64,
    pub explicit_cap: bool,
    pub refusal_count: u64,
}

/// Shared, thread-safe quantized capacity ledger (AR7 §1).
///
/// Cloning shares the same underlying ledger, cap, and immutable quantum.
#[derive(Clone, Debug)]
pub struct MemoryBudget {
    ledger: LiveLedger,
}

impl MemoryBudget {
    /// Host-bounded shared ledger with [`DEFAULT_QUANTUM_BYTES`] (M15: always tracked).
    #[inline]
    pub fn tracked() -> Self {
        Self::tracked_with_quantum(DEFAULT_QUANTUM_BYTES)
    }

    /// Host-bounded shared ledger with custom positive quantum `quantum >= 1`.
    pub fn tracked_with_quantum(quantum: u64) -> Self {
        assert!(quantum >= 1, "memory budget quantum must be >= 1");
        let host = host_memory();
        let share = StateShare::new_infallible(LedgerInner::new(host, quantum, false, host));
        Self {
            ledger: LiveLedger::new(share),
        }
    }

    /// Shared ledger capped at `min(max_bytes, host_memory())` with [`DEFAULT_QUANTUM_BYTES`].
    #[inline]
    pub fn with_cap(max_bytes: u64) -> Self {
        Self::with_cap_and_quantum(max_bytes, DEFAULT_QUANTUM_BYTES)
    }

    /// Shared ledger capped at `min(max_bytes, host_memory())` with custom positive quantum `quantum >= 1`.
    pub fn with_cap_and_quantum(max_bytes: u64, quantum: u64) -> Self {
        assert!(quantum >= 1, "memory budget quantum must be >= 1");
        let host = host_memory();
        let (limit, explicit_cap) = if max_bytes < host {
            (max_bytes, true)
        } else {
            (host, false)
        };
        let share = StateShare::new_infallible(LedgerInner::new(limit, quantum, explicit_cap, host));
        Self {
            ledger: LiveLedger::new(share),
        }
    }

    /// Fallible variant of [`Self::tracked`].
    pub fn try_tracked() -> Result<Self> {
        Self::try_tracked_with_quantum(DEFAULT_QUANTUM_BYTES)
    }

    /// Fallible variant of [`Self::tracked_with_quantum`].
    pub fn try_tracked_with_quantum(quantum: u64) -> Result<Self> {
        if quantum == 0 {
            return Err(VolasError::Value("memory budget quantum must be >= 1".into()));
        }
        let host = host_memory();
        let share = StateShare::try_new(
            LedgerInner::new(host, quantum, false, host),
            "memory budget",
        )?;
        Ok(Self {
            ledger: LiveLedger::new(share),
        })
    }

    /// Fallible variant of [`Self::with_cap`].
    pub fn try_with_cap(max_bytes: u64) -> Result<Self> {
        Self::try_with_cap_and_quantum(max_bytes, DEFAULT_QUANTUM_BYTES)
    }

    /// Fallible variant of [`Self::with_cap_and_quantum`].
    pub fn try_with_cap_and_quantum(max_bytes: u64, quantum: u64) -> Result<Self> {
        if quantum == 0 {
            return Err(VolasError::Value("memory budget quantum must be >= 1".into()));
        }
        let host = host_memory();
        let (limit, explicit_cap) = if max_bytes < host {
            (max_bytes, true)
        } else {
            (host, false)
        };
        let share = StateShare::try_new(
            LedgerInner::new(limit, quantum, explicit_cap, host),
            "memory budget",
        )?;
        Ok(Self {
            ledger: LiveLedger::new(share),
        })
    }

    #[inline]
    pub(super) fn from_share(share: StateShare<LedgerInner>) -> Self {
        Self {
            ledger: LiveLedger::new(share),
        }
    }

    #[inline]
    pub(super) fn share(&self) -> &StateShare<LedgerInner> {
        self.ledger.share()
    }

    /// Stable identity of this shared ledger.
    #[inline]
    pub fn ledger_id(&self) -> usize {
        self.ledger.share().identity()
    }

    /// Effective cap (`min(requested_cap, host_memory())`).
    #[inline]
    pub fn limit(&self) -> u64 {
        self.ledger.share().get().limit()
    }

    /// Immutable quantization granularity in bytes.
    #[inline]
    pub fn quantum(&self) -> u64 {
        self.ledger.share().get().quantum()
    }

    /// Coherent snapshot of reserved, peak, quantum, and refusal counters.
    #[inline]
    pub fn report(&self) -> MemoryReport {
        self.ledger.share().get().report()
    }

    /// Reset recorded peak reserved bytes to current live reserved bytes.
    #[inline]
    pub fn reset_peak(&self) {
        self.ledger.share().get().reset_peak();
    }

    /// Returns `true` iff `error` is an explicit cap refusal on this ledger.
    #[inline]
    pub fn is_explicit_cap_refusal(&self, error: &VolasError) -> bool {
        let VolasError::Memory(failure) = error else {
            return false;
        };
        let inner = self.ledger.share().get();
        inner.explicit_cap
            && failure.origin == MemoryRefusalOrigin::ExplicitCap
            && failure.limit_bytes == u128::from(inner.limit)
    }

    /// Format a spill exhaustion error bound to this ledger's cap/origin (Gap #1).
    #[doc(hidden)]
    #[inline]
    pub fn spill_refusal_error(&self, role: &str) -> VolasError {
        self.ledger.share().get().spill_refusal_error(role)
    }

    /// Reserve an initial `bytes` logical demand on this ledger (quantized by `Q(n)`).
    /// Reserving `0` bytes performs zero heap allocation and takes no ledger lock.
    pub fn try_reserve(&self, bytes: u128, role: &'static str) -> Result<MemoryReservation> {
        let mut res = MemoryReservation {
            ledger: Some(StateShare::clone(self.ledger.share())),
            logical: 0,
            held: 0,
            role,
        };
        if bytes > 0 {
            res.try_grow(bytes, role)?;
        }
        Ok(res)
    }

    /// Create a dynamic [`volas_numeric::SpillBudget`] backed by this ledger.
    #[doc(hidden)]
    pub fn try_spill_budget(&self, role: &'static str) -> Result<volas_numeric::SpillBudget> {
        super::spill::try_dynamic_spill_budget(self, role)
    }
}

/// Mutable RAII operator reservation with quantized headroom (AR7 §1).
///
/// Sub-quantum `try_grow` calls stay completely lock-free on local fields.
#[derive(Debug)]
#[must_use]
pub struct MemoryReservation {
    ledger: Option<StateShare<LedgerInner>>,
    logical: u64,
    held: u64,
    role: &'static str,
}

impl MemoryReservation {
    /// Detached zero-byte reservation (zero heap allocation).
    #[inline]
    pub const fn empty() -> Self {
        Self {
            ledger: None,
            logical: 0,
            held: 0,
            role: "empty reservation",
        }
    }

    #[inline]
    pub fn logical_bytes(&self) -> u64 {
        self.logical
    }

    #[inline]
    pub fn held_bytes(&self) -> u64 {
        self.held
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.held == 0
    }

    #[inline]
    pub fn ledger_id(&self) -> Option<usize> {
        self.ledger.as_ref().map(StateShare::identity)
    }

    #[inline]
    pub fn budget(&self) -> Option<MemoryBudget> {
        self.ledger
            .as_ref()
            .map(|share| MemoryBudget::from_share(StateShare::clone(share)))
    }

    #[doc(hidden)]
    #[inline]
    pub fn spill_refusal_error(&self, role: &str) -> VolasError {
        match &self.ledger {
            Some(share) => share.get().spill_refusal_error(role),
            None => VolasError::allocator_failure(1, role),
        }
    }

    /// Grow logical demand by `delta` bytes before allocating.
    ///
    /// Absorbed lock-free when `logical + delta <= held`; otherwise reserves
    /// only the quantized shortfall `Q(logical + delta - held)`.
    pub fn try_grow(&mut self, delta: u128, role: &'static str) -> Result<()> {
        if delta == 0 {
            return Ok(());
        }
        let new_logical = u128::from(self.logical).saturating_add(delta);
        if new_logical <= u128::from(self.held) {
            self.logical = new_logical as u64;
            return Ok(());
        }
        let Some(share) = &self.ledger else {
            return Err(VolasError::Value(format!(
                "{role}: cannot grow a detached zero-byte reservation"
            )));
        };
        let inner = share.get();
        let limit = inner.limit();
        if new_logical > u128::from(limit) {
            return Err(inner.record_early_refusal(role, delta));
        }
        let need = new_logical - u128::from(self.held);
        let inc = quantize(need, inner.quantum(), limit).min(limit.saturating_sub(self.held));
        let target_held = self.held.saturating_add(inc);
        inner.try_debit(delta, inc, role)?;
        self.logical = new_logical as u64;
        self.held = target_held;
        self.role = role;
        Ok(())
    }

    /// Resize logical demand to `new_logical` bytes (grows or shrinks via `Q`).
    pub fn try_resize(&mut self, new_logical: u128, role: &'static str) -> Result<()> {
        let current = u128::from(self.logical);
        if new_logical > current {
            self.try_grow(new_logical - current, role)
        } else {
            self.shrink((current - new_logical) as u64);
            Ok(())
        }
    }

    /// Reduce logical demand by `bytes`, refunding `old_held - min(old_held, Q(new_logical))`.
    pub fn shrink(&mut self, bytes: u64) {
        if bytes == 0 || self.logical == 0 {
            return;
        }
        let new_logical = self.logical.saturating_sub(bytes);
        self.logical = new_logical;
        let Some(share) = &self.ledger else {
            return;
        };
        let inner = share.get();
        let new_held = self
            .held
            .min(quantize(u128::from(new_logical), inner.quantum(), inner.limit()));
        let refund = self.held - new_held;
        self.held = new_held;
        inner.refund(refund);
    }

    /// Release all reserved capacity back to the ledger.
    pub fn free(&mut self) {
        let held = std::mem::replace(&mut self.held, 0);
        self.logical = 0;
        if held > 0 {
            if let Some(share) = &self.ledger {
                share.get().refund(held);
            }
        }
    }

    /// Convert this reservation into an immutable [`MemoryHold`].
    ///
    /// Valid only when no live unowned storage depends on `self` (or `held == 0`);
    /// for publishing live storage, use an atomic fallible constructor (AR7 §5.1).
    #[inline]
    pub fn into_hold(mut self) -> Result<MemoryHold> {
        let held = std::mem::replace(&mut self.held, 0);
        self.logical = 0;
        if held == 0 {
            return Ok(MemoryHold::empty());
        }
        Ok(MemoryHold {
            ledger: self.ledger.take(),
            held,
        })
    }

    /// Workspace-internal scratch-to-retained credit transfer (AR7 §1.2).
    ///
    /// Preserves total held bytes (`child.held + self.held == old_held`) without
    /// touching the shared ledger.
    #[doc(hidden)]
    pub fn carve_retained(&mut self, bytes: u64, role: &'static str) -> Result<MemoryReservation> {
        if bytes > self.logical {
            return Err(VolasError::Value(format!(
                "{role}: cannot carve {bytes} bytes from reservation with {} logical bytes",
                self.logical
            )));
        }
        if bytes == 0 {
            return Ok(MemoryReservation {
                ledger: self.ledger.clone(),
                logical: 0,
                held: 0,
                role,
            });
        }
        if bytes == self.logical {
            let child = MemoryReservation {
                ledger: self.ledger.clone(),
                logical: self.logical,
                held: self.held,
                role,
            };
            self.logical = 0;
            self.held = 0;
            return Ok(child);
        }
        // Partial transfer: child receives exact `bytes` (zero slack), parent keeps
        // remaining logical demand plus original rounding slack.
        debug_assert!(self.held >= bytes);
        self.logical -= bytes;
        self.held -= bytes;
        Ok(MemoryReservation {
            ledger: self.ledger.clone(),
            logical: bytes,
            held: bytes,
            role,
        })
    }

    /// Carve reusable lent spill credit from this reservation (AR7 §6.4).
    #[doc(hidden)]
    pub fn try_lend_spill(&mut self, bytes: u64, role: &'static str) -> Result<LentSpill> {
        super::spill::try_lent_spill(self, bytes, role)
    }

    /// Reset logical demand to `0` while keeping prepaid `held` headroom intact.
    ///
    /// Call ONLY on a fresh reservation holding no live unowned allocations yet
    /// (e.g., right after pre-reserving an aggregate multi-column floor or
    /// carving from an envelope). Subsequent `try_grow` calls consume the
    /// prepaid headroom lock-free, and `Drop` still refunds `held` on unwind.
    #[doc(hidden)]
    #[inline]
    pub fn clear_logical_for_prepaid(&mut self) {
        self.logical = 0;
    }

    /// Refund any unspent prepaid headroom above `Q(self.logical)` back to the ledger.
    #[doc(hidden)]
    pub fn trim_to_logical(&mut self) {
        let Some(share) = &self.ledger else {
            return;
        };
        let inner = share.get();
        let target = self
            .held
            .min(quantize(u128::from(self.logical), inner.quantum(), inner.limit()));
        let refund = self.held - target;
        self.held = target;
        inner.refund(refund);
    }

    #[inline]
    pub(crate) fn into_hold_infallible(mut self) -> MemoryHold {
        let held = std::mem::replace(&mut self.held, 0);
        self.logical = 0;
        if held == 0 {
            return MemoryHold::empty();
        }
        MemoryHold {
            ledger: self.ledger.take(),
            held,
        }
    }
}

impl Drop for MemoryReservation {
    #[inline]
    fn drop(&mut self) {
        self.free();
    }
}

/// Immutable capacity hold owned by a backing allocation (AR7 §1, §3).
///
/// Inline representation (zero extra heap allocation); dropping refunds `held`
/// bytes back to the originating ledger.
#[derive(Debug, Default)]
#[must_use]
pub struct MemoryHold {
    ledger: Option<StateShare<LedgerInner>>,
    held: u64,
}

impl MemoryHold {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            ledger: None,
            held: 0,
        }
    }

    #[inline]
    pub fn held_bytes(&self) -> u64 {
        self.held
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.held == 0
    }

    #[inline]
    pub fn ledger_id(&self) -> Option<usize> {
        self.ledger.as_ref().map(StateShare::identity)
    }

    #[doc(hidden)]
    #[inline]
    pub fn shares_ledger(&self, budget: &MemoryBudget) -> bool {
        self.ledger_id() == Some(budget.ledger_id())
    }
}

impl Drop for MemoryHold {
    #[inline]
    fn drop(&mut self) {
        let held = std::mem::replace(&mut self.held, 0);
        if held > 0 {
            if let Some(share) = &self.ledger {
                share.get().refund(held);
            }
        }
    }
}

/// Budget-backed owned UTF-8 string whose storage frees strictly before its
/// [`MemoryHold`] refunds the ledger (AR7 §6.3 — replaces `AdmittedString` for
/// CSV text output and `IndexName` transfer).
#[derive(Debug)]
pub struct HeldString {
    // Field order is load-bearing: `inner` drops before `_hold`.
    inner: String,
    _hold: MemoryHold,
}

impl HeldString {
    /// Pair an already-allocated `String` with its [`MemoryHold`].
    #[inline]
    pub fn from_parts(inner: String, hold: MemoryHold) -> Self {
        Self { inner, _hold: hold }
    }

    /// Atomically bind `inner` to `res`, freeing `inner` before refunding on drop.
    #[inline]
    pub fn try_from_reservation(inner: String, res: MemoryReservation) -> Result<Self> {
        let hold = res.into_hold_infallible();
        Ok(Self { inner, _hold: hold })
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        self.inner.as_str()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    #[inline]
    pub fn hold(&self) -> &MemoryHold {
        &self._hold
    }

    #[doc(hidden)]
    #[inline]
    pub fn into_parts(self) -> (String, MemoryHold) {
        (self.inner, self._hold)
    }
}

impl Deref for HeldString {
    type Target = str;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.inner.as_str()
    }
}

impl AsRef<str> for HeldString {
    #[inline]
    fn as_ref(&self) -> &str {
        self.inner.as_str()
    }
}

impl PartialEq for HeldString {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
}

impl Eq for HeldString {}

impl PartialEq<str> for HeldString {
    #[inline]
    fn eq(&self, other: &str) -> bool {
        self.inner == other
    }
}

impl PartialEq<&str> for HeldString {
    #[inline]
    fn eq(&self, other: &&str) -> bool {
        self.inner == *other
    }
}
