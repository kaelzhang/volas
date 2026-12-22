//! Cross-ledger serving leases with race-free mutex-serialized refcounting,
//! identity-keyed cleanup, deadlock-free global ordering, and dead-ledger
//! pruning (AR7 §4).

use std::collections::HashMap;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::refcount::{try_box, RefHandle, StateShare, UninitRefSlot};
use crate::{Result, VolasError};

use super::ledger::{LedgerInner, MemoryBudget, MemoryHold, MemoryReservation};

/// Monotonic process-unique backing owner identifier (never recycled on heap address reuse).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OwnerId(std::num::NonZeroU64);

impl OwnerId {
    #[inline]
    pub fn next() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let raw = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        match std::num::NonZeroU64::new(raw) {
            Some(id) => Self(id),
            None => std::process::abort(),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) const fn from_raw(raw: u64) -> Self {
        match std::num::NonZeroU64::new(raw) {
            Some(id) => Self(id),
            None => panic!("OwnerId::from_raw(0)"),
        }
    }
}

/// Ownership and charging classification for every backing storage owner (AR7 §4.1).
#[derive(Debug, Default)]
pub enum OwnerChargeClass {
    /// Allocated on an originating ledger `A`, retaining `chargeable_bytes`.
    Tracked {
        hold: MemoryHold,
        chargeable_bytes: u64,
    },
    /// Constructed without a budget, but chargeable when admitted onto a serving ledger.
    UntrackedChargeable { chargeable_bytes: u64 },
    /// Borrowed external producer storage excluded under M10 (0 chargeable bytes).
    #[default]
    ExcludedProducer,
}

impl OwnerChargeClass {
    #[inline]
    pub fn descriptor(&self, owner_id: OwnerId) -> OwnerDescriptor {
        match self {
            Self::Tracked {
                hold,
                chargeable_bytes,
            } => OwnerDescriptor {
                owner_id,
                ledger_id: hold.ledger_id(),
                chargeable_bytes: *chargeable_bytes,
                excluded: false,
            },
            Self::UntrackedChargeable { chargeable_bytes } => OwnerDescriptor {
                owner_id,
                ledger_id: None,
                chargeable_bytes: *chargeable_bytes,
                excluded: false,
            },
            Self::ExcludedProducer => OwnerDescriptor {
                owner_id,
                ledger_id: None,
                chargeable_bytes: 0,
                excluded: true,
            },
        }
    }

    #[inline]
    pub fn ledger_id(&self) -> Option<usize> {
        match self {
            Self::Tracked { hold, .. } => hold.ledger_id(),
            Self::UntrackedChargeable { .. } | Self::ExcludedProducer => None,
        }
    }
}

/// Lightweight owner identity & charging metadata for lease acquisition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OwnerDescriptor {
    pub owner_id: OwnerId,
    pub ledger_id: Option<usize>,
    pub chargeable_bytes: u64,
    pub excluded: bool,
}

impl OwnerDescriptor {
    #[inline]
    pub fn from_hold(owner_id: OwnerId, hold: &MemoryHold, chargeable_bytes: u64) -> Self {
        Self {
            owner_id,
            ledger_id: hold.ledger_id(),
            chargeable_bytes,
            excluded: false,
        }
    }
}

pub(super) struct LeaseNode {
    lease_id: u64,
    owner_id: OwnerId,
    refs: AtomicUsize,
    ledger: StateShare<LedgerInner>,
    reservation: Option<MemoryReservation>,
}

struct RegistryEntry {
    lease_id: u64,
    node: NonNull<LeaseNode>,
}

// SAFETY: `RegistryEntry.node` is only dereferenced while `LeaseRegistry`'s
// mutex is held, and `LeaseNode`'s `1 -> 0` drop transition also acquires that
// mutex before freeing the pointer.
unsafe impl Send for RegistryEntry {}
unsafe impl Sync for RegistryEntry {}

#[derive(Default)]
pub(super) struct LeaseRegistry {
    next_lease_id: u64,
    entries: HashMap<OwnerId, RegistryEntry>,
}

/// Strong reference-counted cross-ledger serving lease (AR7 §4.2).
///
/// Enforces at most one live lease per `(owner_id, serving_ledger_id)`,
/// refunds under `lease_registry` before entry removal (zero one-lease-cap
/// reacquire race), and exposes `is_ledger_live()` for dead-ledger pruning.
pub struct ServingLeaseHandle(NonNull<LeaseNode>);

// SAFETY: `LeaseNode` fields are thread-safe (`AtomicUsize`, `StateShare`,
// `MemoryReservation`); final drop runs under `ledger.lease_registry`.
unsafe impl Send for ServingLeaseHandle {}
unsafe impl Sync for ServingLeaseHandle {}

impl std::fmt::Debug for ServingLeaseHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // SAFETY: `self` owns a live strong reference to `LeaseNode`.
        let node = unsafe { self.0.as_ref() };
        f.debug_struct("ServingLeaseHandle")
            .field("lease_id", &node.lease_id)
            .field("owner_id", &node.owner_id)
            .field("ledger_id", &node.ledger.identity())
            .finish()
    }
}

impl ServingLeaseHandle {
    #[inline]
    pub fn ledger_id(&self) -> usize {
        // SAFETY: `self` owns a live strong reference.
        unsafe { self.0.as_ref() }.ledger.identity()
    }

    #[inline]
    pub fn owner_id(&self) -> OwnerId {
        // SAFETY: `self` owns a live strong reference.
        unsafe { self.0.as_ref() }.owner_id
    }

    /// Returns `true` while at least one [`MemoryBudget`] handle still points
    /// at this lease's serving ledger (prevents dead ephemeral-ledger leaks).
    #[inline]
    pub fn is_ledger_live(&self) -> bool {
        // SAFETY: `self` owns a live strong reference.
        unsafe { self.0.as_ref() }.ledger.get().is_live()
    }
}

impl Clone for ServingLeaseHandle {
    #[inline]
    fn clone(&self) -> Self {
        // SAFETY: `self` owns a live strong reference.
        let prev = unsafe { self.0.as_ref() }
            .refs
            .fetch_add(1, Ordering::Relaxed);
        if prev > isize::MAX as usize {
            std::process::abort();
        }
        Self(self.0)
    }
}

impl Drop for ServingLeaseHandle {
    fn drop(&mut self) {
        // SAFETY: `self` owns a live strong reference until decremented below.
        let node = unsafe { self.0.as_ref() };
        // Fast path: decrement without locking when `refs > 1`.
        let mut cur = node.refs.load(Ordering::Relaxed);
        while cur > 1 {
            match node.refs.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
        // Potential `1 -> 0` transition: serialize with `admit_owner_on` under
        // `lease_registry` so a concurrent acquirer never sees a freed node
        // and refund completes before removal.
        let ledger = StateShare::clone(&node.ledger);
        let free_node = {
            let mut reg = ledger.get().lock_lease_registry();
            if node.refs.fetch_sub(1, Ordering::AcqRel) == 1 {
                // SAFETY: `refs` reached 0 under `lease_registry`; we are the
                // sole owner of `self.0`.
                let mut boxed = unsafe { Box::from_raw(self.0.as_ptr()) };
                // Refund BEFORE removing registry entry (AR7 §4.2).
                drop(boxed.reservation.take());
                if reg
                    .entries
                    .get(&boxed.owner_id)
                    .is_some_and(|e| e.lease_id == boxed.lease_id)
                {
                    reg.entries.remove(&boxed.owner_id);
                }
                Some(boxed)
            } else {
                None
            }
        };
        // Drop `boxed` (including `boxed.ledger`) strictly after unlocking.
        drop(free_node);
    }
}

/// Admit `desc` onto `serving` with per-`(owner_id, serving_ledger_id)` dedup (AR7 §4.2).
pub fn admit_owner_on(
    desc: OwnerDescriptor,
    serving: &MemoryBudget,
    role: &'static str,
) -> Result<Option<ServingLeaseHandle>> {
    if desc.excluded || desc.chargeable_bytes == 0 {
        return Ok(None);
    }
    if desc.ledger_id == Some(serving.ledger_id()) {
        return Ok(None);
    }
    let ledger_share = StateShare::clone(serving.share());
    let mut reg = ledger_share.get().lock_lease_registry();
    if let Some(entry) = reg.entries.get(&desc.owner_id) {
        // SAFETY: `lease_registry` is held across `1 -> 0` drop, so `entry.node`
        // is guaranteed alive (`refs >= 1`).
        let prev = unsafe { entry.node.as_ref() }
            .refs
            .fetch_add(1, Ordering::AcqRel);
        if prev > isize::MAX as usize {
            std::process::abort();
        }
        return Ok(Some(ServingLeaseHandle(entry.node)));
    }
    // Reserve full retained capacity on `serving` (locks `counters`, strictly
    // after `lease_registry`).
    let res = serving.try_reserve(u128::from(desc.chargeable_bytes), role)?;
    reg.entries
        .try_reserve(1)
        .map_err(|_| VolasError::allocator_failure(1, "serving lease registry"))?;
    let lease_id = reg.next_lease_id;
    let boxed = try_box(
        LeaseNode {
            lease_id,
            owner_id: desc.owner_id,
            refs: AtomicUsize::new(1),
            ledger: StateShare::clone(&ledger_share),
            reservation: Some(res),
        },
        "serving lease",
    )?;
    let node = NonNull::from(Box::leak(boxed));
    reg.entries
        .insert(desc.owner_id, RegistryEntry { lease_id, node });
    reg.next_lease_id = lease_id.wrapping_add(1);
    Ok(Some(ServingLeaseHandle(node)))
}

/// Compact shareable set of active [`ServingLeaseHandle`]s carried by views,
/// columns, frames, and export keepalives (AR7 §4.3).
///
/// Empty bags take 8 bytes and perform zero heap allocations.
#[derive(Clone, Debug, Default)]
pub struct LeaseBag(Option<StateShare<Vec<ServingLeaseHandle>>>);

impl LeaseBag {
    #[inline]
    pub const fn empty() -> Self {
        Self(None)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.as_ref().is_none_or(|v| v.is_empty())
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.0.as_ref().map_or(0, |v| v.len())
    }

    #[inline]
    pub fn as_slice(&self) -> &[ServingLeaseHandle] {
        self.0.as_ref().map_or(&[], |v| v.as_slice())
    }

    /// Acquire deduplicated leases for `owners` on `serving` in ascending
    /// `owner_id` order (deadlock-free, AR7 §4.3).
    pub fn admit_owners(
        owners: impl IntoIterator<Item = OwnerDescriptor>,
        serving: &MemoryBudget,
        role: &'static str,
    ) -> Result<Self> {
        let mut list: Vec<OwnerDescriptor> = Vec::new();
        for d in owners {
            if !d.excluded && d.chargeable_bytes > 0 && d.ledger_id != Some(serving.ledger_id()) {
                list.try_reserve(1)
                    .map_err(|_| VolasError::allocator_failure(1, "serving leases"))?;
                list.push(d);
            }
        }
        if list.is_empty() {
            return Ok(Self::empty());
        }
        list.sort_unstable_by_key(|d| d.owner_id);
        list.dedup_by_key(|d| d.owner_id);
        let mut handles = Vec::new();
        handles
            .try_reserve_exact(list.len())
            .map_err(|_| VolasError::allocator_failure(list.len(), "serving leases"))?;
        for desc in list {
            if let Some(handle) = admit_owner_on(desc, serving, role)? {
                handles.push(handle);
            }
        }
        Self::from_handles(handles)
    }

    /// Acquire leases across multiple `(serving_budget, owner)` pairs in global
    /// ascending `(serving_ledger_id, owner_id)` order (deadlock-free, AR7 §4.3).
    pub fn admit_multi_ledger(
        pairs: &mut [(MemoryBudget, OwnerDescriptor)],
        role: &'static str,
    ) -> Result<Self> {
        pairs.sort_unstable_by_key(|(b, d)| (b.ledger_id(), d.owner_id));
        let mut handles = Vec::new();
        let mut last: Option<(usize, OwnerId)> = None;
        for (budget, desc) in pairs.iter() {
            let key = (budget.ledger_id(), desc.owner_id);
            if last == Some(key) {
                continue;
            }
            last = Some(key);
            if let Some(handle) = admit_owner_on(*desc, budget, role)? {
                handles
                    .try_reserve(1)
                    .map_err(|_| VolasError::allocator_failure(1, "serving leases"))?;
                handles.push(handle);
            }
        }
        handles.sort_unstable_by_key(|h| (h.owner_id(), h.ledger_id()));
        Self::from_handles(handles)
    }

    /// Admit one non-core `MemoryHold` onto `serving` and merge into `self` (Gap #2/#3).
    pub fn admit_hold(
        &mut self,
        owner_id: OwnerId,
        hold: &MemoryHold,
        chargeable_bytes: u64,
        serving: &MemoryBudget,
        role: &'static str,
    ) -> Result<()> {
        let desc = OwnerDescriptor::from_hold(owner_id, hold, chargeable_bytes);
        let Some(handle) = admit_owner_on(desc, serving, role)? else {
            return Ok(());
        };
        let mut next = self.live_handles_vec()?;
        let key = (handle.owner_id(), handle.ledger_id());
        if let Err(idx) = next.binary_search_by_key(&key, |h| (h.owner_id(), h.ledger_id())) {
            next.try_reserve(1)
                .map_err(|_| VolasError::allocator_failure(1, "serving leases"))?;
            next.insert(idx, handle);
        }
        *self = Self::from_handles(next)?;
        Ok(())
    }

    /// Merge live leases from `other` into `self`, pruning dead ephemeral ledgers.
    pub fn merge_from(&mut self, other: &Self) -> Result<()> {
        if other.is_empty() {
            self.prune_dead()?;
            return Ok(());
        }
        if self.is_empty() {
            if other.as_slice().iter().all(ServingLeaseHandle::is_ledger_live) {
                *self = other.clone();
            } else {
                let live = other.live_handles_vec()?;
                *self = Self::from_handles(live)?;
            }
            return Ok(());
        }
        if self
            .0
            .as_ref()
            .zip(other.0.as_ref())
            .is_some_and(|(a, b)| a.identity() == b.identity())
        {
            self.prune_dead()?;
            return Ok(());
        }
        let next = merge_sorted_slices(self.as_slice(), other.as_slice(), None)?;
        *self = Self::from_handles(next)?;
        Ok(())
    }

    /// Returns `true` if `self` contains at least one live lease for `owner_id`.
    #[inline]
    pub fn has_live_owner(&self, owner_id: OwnerId) -> bool {
        owner_slice(self.as_slice(), owner_id)
            .iter()
            .any(ServingLeaseHandle::is_ledger_live)
    }

    /// Returns `true` if `self` contains a live lease for `(owner_id, ledger_id)` in O(log N).
    #[inline]
    pub fn has_live_owner_on_ledger(&self, owner_id: OwnerId, ledger_id: usize) -> bool {
        let slice = self.as_slice();
        slice
            .binary_search_by_key(&(owner_id, ledger_id), |h| (h.owner_id(), h.ledger_id()))
            .is_ok_and(|idx| slice[idx].is_ledger_live())
    }

    /// Attach only live leases in `source` belonging to `owner_id` in O(log N).
    pub fn attach_for_owner(&mut self, owner_id: OwnerId, source: &Self) -> Result<()> {
        let matching = owner_slice(source.as_slice(), owner_id);
        if !matching.iter().any(ServingLeaseHandle::is_ledger_live) {
            return Ok(());
        }
        if self.is_empty()
            && matching.len() == source.len()
            && matching.iter().all(ServingLeaseHandle::is_ledger_live)
        {
            *self = source.clone();
            return Ok(());
        }
        let next = merge_sorted_slices(self.as_slice(), matching, None)?;
        *self = Self::from_handles(next)?;
        Ok(())
    }

    /// Replace all leases for `ledger_id` with `replacement`, preserving live
    /// leases belonging to other ledgers (AR7 §6.3).
    pub fn replace_for_ledger(&mut self, ledger_id: usize, replacement: Self) -> Result<()> {
        if replacement.is_empty()
            && self
                .as_slice()
                .iter()
                .all(|h| h.ledger_id() != ledger_id && h.is_ledger_live())
        {
            return Ok(());
        }
        if self.is_empty()
            && replacement
                .as_slice()
                .iter()
                .all(ServingLeaseHandle::is_ledger_live)
        {
            *self = replacement;
            return Ok(());
        }
        let next = merge_sorted_slices(self.as_slice(), replacement.as_slice(), Some(ledger_id))?;
        *self = Self::from_handles(next)?;
        Ok(())
    }

    /// Replace leases for `ledger_id` in `self` with only the live leases in
    /// `replacement` matching `owner_id` in O(log N), preserving live leases
    /// for other ledgers and maintaining `(owner_id, ledger_id)` sort order.
    pub fn replace_for_ledger_owner(
        &mut self,
        ledger_id: usize,
        owner_id: OwnerId,
        replacement: &Self,
    ) -> Result<()> {
        let matching = owner_slice(replacement.as_slice(), owner_id);
        let has_live_replacement = matching.iter().any(ServingLeaseHandle::is_ledger_live);
        if !has_live_replacement
            && self
                .as_slice()
                .iter()
                .all(|h| h.ledger_id() != ledger_id && h.is_ledger_live())
        {
            return Ok(());
        }
        if self.is_empty()
            && has_live_replacement
            && matching.len() == replacement.len()
            && matching.iter().all(ServingLeaseHandle::is_ledger_live)
        {
            *self = replacement.clone();
            return Ok(());
        }
        let next = merge_sorted_slices(self.as_slice(), matching, Some(ledger_id))?;
        *self = Self::from_handles(next)?;
        Ok(())
    }

    /// Return a new bag keeping only live leases on ledgers other than `excluded_ledger_id`.
    pub fn retain_other_ledgers(&self, excluded_ledger_id: usize) -> Result<Self> {
        let mut next = Vec::new();
        for h in self.as_slice() {
            if h.ledger_id() != excluded_ledger_id && h.is_ledger_live() {
                next.try_reserve(1)
                    .map_err(|_| VolasError::allocator_failure(1, "serving leases"))?;
                next.push(h.clone());
            }
        }
        Self::from_handles(next)
    }

    /// Drop leases whose serving ledger no longer has any live [`MemoryBudget`].
    pub fn prune_dead(&mut self) -> Result<()> {
        if self.as_slice().iter().all(ServingLeaseHandle::is_ledger_live) {
            return Ok(());
        }
        let next = self.live_handles_vec()?;
        *self = Self::from_handles(next)?;
        Ok(())
    }

    fn live_handles_vec(&self) -> Result<Vec<ServingLeaseHandle>> {
        let mut next = Vec::new();
        for h in self.as_slice() {
            if h.is_ledger_live() {
                next.try_reserve(1)
                    .map_err(|_| VolasError::allocator_failure(1, "serving leases"))?;
                next.push(h.clone());
            }
        }
        Ok(next)
    }

    fn from_handles(handles: Vec<ServingLeaseHandle>) -> Result<Self> {
        #[cfg(debug_assertions)]
        debug_assert!(handles
            .windows(2)
            .all(|w| (w[0].owner_id(), w[0].ledger_id()) < (w[1].owner_id(), w[1].ledger_id())));
        if handles.is_empty() {
            Ok(Self::empty())
        } else {
            Ok(Self(Some(StateShare::try_new(handles, "serving leases")?)))
        }
    }
}

#[inline]
fn owner_slice(slice: &[ServingLeaseHandle], owner_id: OwnerId) -> &[ServingLeaseHandle] {
    let start = slice.partition_point(|h| h.owner_id() < owner_id);
    let mut end = start;
    while end < slice.len() && slice[end].owner_id() == owner_id {
        end += 1;
    }
    &slice[start..end]
}

fn merge_sorted_slices(
    left: &[ServingLeaseHandle],
    right: &[ServingLeaseHandle],
    exclude_left_ledger: Option<usize>,
) -> Result<Vec<ServingLeaseHandle>> {
    let mut next = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < left.len() || j < right.len() {
        while i < left.len()
            && (!left[i].is_ledger_live() || exclude_left_ledger == Some(left[i].ledger_id()))
        {
            i += 1;
        }
        while j < right.len() && !right[j].is_ledger_live() {
            j += 1;
        }
        let pick = match (left.get(i), right.get(j)) {
            (Some(ha), Some(hb)) => {
                let ka = (ha.owner_id(), ha.ledger_id());
                let kb = (hb.owner_id(), hb.ledger_id());
                match ka.cmp(&kb) {
                    std::cmp::Ordering::Less => {
                        i += 1;
                        ha
                    }
                    std::cmp::Ordering::Greater => {
                        j += 1;
                        hb
                    }
                    std::cmp::Ordering::Equal => {
                        i += 1;
                        j += 1;
                        ha
                    }
                }
            }
            (Some(ha), None) => {
                i += 1;
                ha
            }
            (None, Some(hb)) => {
                j += 1;
                hb
            }
            (None, None) => break,
        };
        next.try_reserve(1)
            .map_err(|_| VolasError::allocator_failure(1, "serving leases"))?;
        next.push(pick.clone());
    }
    Ok(next)
}

/// Pre-allocated, uninitialized [`TrackedHandle`] slot that can be initialized
/// infallibly via [`Self::init`].
pub(crate) struct TrackedSlot<T>(UninitRefSlot<T, (MemoryHold, u64)>);

impl<T> TrackedSlot<T> {
    #[inline]
    pub(crate) fn init(
        self,
        value: T,
        res: MemoryReservation,
        chargeable_bytes: u64,
    ) -> TrackedHandle<T> {
        let hold = res.into_hold_infallible();
        TrackedHandle {
            inner: self.0.init(value, (hold, chargeable_bytes)),
        }
    }
}

/// Fallibly allocated, reference-counted owner wrapper for crate-owned shared
/// state (`volas-time` / `volas-directive`), keeping `value` dropped strictly
/// before `MemoryHold` refunds and supporting cross-ledger serving admission.
pub struct TrackedHandle<T> {
    inner: RefHandle<T, (MemoryHold, u64)>,
}

impl<T> TrackedHandle<T> {
    pub(crate) fn try_alloc_slot(role: &'static str) -> Result<TrackedSlot<T>> {
        Ok(TrackedSlot(UninitRefSlot::try_alloc(role)?))
    }
    /// Atomically publish `value` with `res` (dropping `value` BEFORE `res` on OOM).
    pub fn try_new(
        value: T,
        res: MemoryReservation,
        chargeable_bytes: u64,
        role: &'static str,
    ) -> Result<Self> {
        let hold = res.into_hold_infallible();
        match RefHandle::try_new(value, (hold, chargeable_bytes), role) {
            Ok(inner) => Ok(Self { inner }),
            Err(err) => Err(err),
        }
    }

    /// Publish an untracked-but-chargeable `value` whose `chargeable_bytes` will be
    /// debited upon cross-ledger serving admission.
    pub fn try_new_untracked(
        value: T,
        chargeable_bytes: u64,
        role: &'static str,
    ) -> Result<Self> {
        let inner = RefHandle::try_new(value, (MemoryHold::empty(), chargeable_bytes), role)?;
        Ok(Self { inner })
    }

    /// Infallible untracked-chargeable constructor for convenience builders.
    pub(crate) fn new_untracked_infallible(value: T, chargeable_bytes: u64) -> Self {
        Self {
            inner: RefHandle::new_infallible(value, (MemoryHold::empty(), chargeable_bytes)),
        }
    }

    #[inline]
    pub(crate) fn from_raw(inner: RefHandle<T, (MemoryHold, u64)>) -> Self {
        Self { inner }
    }

    #[inline]
    pub fn owner_id(&self) -> OwnerId {
        self.inner.owner_id()
    }

    #[doc(hidden)]
    #[inline]
    pub fn get_mut(&mut self) -> Option<&mut T> {
        self.inner.get_mut()
    }

    #[inline]
    pub fn hold(&self) -> &MemoryHold {
        &self.inner.meta().0
    }

    #[inline]
    pub fn chargeable_bytes(&self) -> u64 {
        self.inner.meta().1
    }

    #[inline]
    pub fn descriptor(&self) -> OwnerDescriptor {
        OwnerDescriptor::from_hold(self.owner_id(), self.hold(), self.chargeable_bytes())
    }

    /// Admit this shared object onto `serving` and record its lease in `leases`.
    pub fn admit_on(
        &self,
        serving: &MemoryBudget,
        leases: &mut LeaseBag,
        role: &'static str,
    ) -> Result<()> {
        leases.admit_hold(
            self.owner_id(),
            self.hold(),
            self.chargeable_bytes(),
            serving,
            role,
        )
    }
}

impl<T> Clone for TrackedHandle<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl<T> Deref for TrackedHandle<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.inner.get()
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for TrackedHandle<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.inner.get().fmt(f)
    }
}
