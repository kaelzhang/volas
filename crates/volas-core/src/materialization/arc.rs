//! Fallible, budget-admitted shared pointer replacing raw `Arc::new` / `Arc::make_mut`.

use std::ops::Deref;

use crate::Result;

use super::state::{RefHandle, RefSlot};
use super::{AllocSink, AllocationOwner};

/// Pre-allocated, budget-admitted slot for an [`AdmittedArc<T>`].
///
/// Returned by [`super::ArcLayout`] allocation; call [`Self::init`] to
/// initialize the value infallibly. Dropping before `init` frees the block
/// and refunds its ledger debit.
#[must_use = "initialize an ArcSlot via init()"]
pub struct ArcSlot<T> {
    slot: RefSlot<T, AllocationOwner>,
}

impl<T> std::fmt::Debug for ArcSlot<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ArcSlot(..)")
    }
}

impl<T> ArcSlot<T> {
    pub(super) fn try_alloc(owner: AllocationOwner, role: &'static str) -> Result<Self> {
        Ok(Self {
            slot: RefSlot::try_alloc(owner, role)?,
        })
    }

    /// Initialize the pre-allocated slot with `value`, returning an [`AdmittedArc<T>`].
    #[inline]
    pub fn init(self, value: T) -> AdmittedArc<T> {
        AdmittedArc {
            inner: self.slot.init(value),
        }
    }
}

/// Budget-admitted shared pointer backed by a single fallible heap allocation.
pub struct AdmittedArc<T> {
    inner: RefHandle<T, AllocationOwner>,
}

impl<T: std::fmt::Debug> std::fmt::Debug for AdmittedArc<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.inner.get().fmt(f)
    }
}

impl<T> Clone for AdmittedArc<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl<T> Deref for AdmittedArc<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        self.inner.get()
    }
}

impl<T: PartialEq> PartialEq for AdmittedArc<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.inner.ptr_eq(&other.inner) || self.inner.get() == other.inner.get()
    }
}

impl<T: Eq> Eq for AdmittedArc<T> {}

impl<T> AdmittedArc<T> {
    /// Exact byte footprint of one `AdmittedArc<T>` control block + payload.
    #[inline]
    pub(crate) const fn allocation_bytes() -> u128 {
        RefHandle::<T, AllocationOwner>::allocation_bytes()
    }

    /// Admit and fallibly heap-allocate a shared `value` on `sink`.
    pub fn try_new(value: T, sink: &mut AllocSink<'_, '_>) -> Result<Self> {
        let slot = Self::try_alloc_slot(sink)?;
        Ok(slot.init(value))
    }

    pub(super) fn try_alloc_slot(sink: &mut AllocSink<'_, '_>) -> Result<ArcSlot<T>> {
        let bytes = Self::allocation_bytes();
        let owner = sink.carve_owner(1, bytes)?;
        ArcSlot::try_alloc(owner, sink.role())
    }

    /// Construct an unbudgeted shared allocation for convenience constructors
    /// that do not take a workspace; subsequent `admit_storage_in` attaches a
    /// ledger charge to this block's `AllocationOwner`.
    pub(crate) fn new_untracked(value: T, role: &'static str) -> Self {
        let owner = AllocationOwner::untracked_with_bytes(Self::allocation_bytes(), role);
        Self {
            inner: RefHandle::new_infallible(value, owner),
        }
    }

    /// Fallibly construct an unbudgeted shared allocation for constructors
    /// without a workspace that must still return `Err(VolasError::Memory)` on OOM.
    pub(crate) fn try_new_untracked(value: T, role: &'static str) -> Result<Self> {
        let owner = AllocationOwner::untracked_with_bytes(Self::allocation_bytes(), role);
        Ok(Self {
            inner: RefHandle::try_new(value, owner, role)?,
        })
    }

    /// Mutable access when this handle is the sole owner (no other strong handles).
    #[inline]
    pub fn get_mut(this: &mut Self) -> Option<&mut T> {
        this.inner.get_mut()
    }

    /// Ensure exclusive mutable access, funding a clone via `sink` when shared.
    pub fn try_make_mut<'a>(this: &'a mut Self, sink: &mut AllocSink<'_, '_>) -> Result<&'a mut T>
    where
        T: Clone,
    {
        if this.inner.strong_count() == 1 {
            return Ok(this.inner.get_mut().expect("sole strong reference"));
        }
        let cloned = Self::try_new(this.inner.get().clone(), sink)?;
        *this = cloned;
        Ok(this.inner.get_mut().expect("fresh single-owner handle"))
    }

    /// Number of strong handles sharing this allocation.
    #[inline]
    pub fn strong_count(this: &Self) -> usize {
        this.inner.strong_count()
    }

    /// Ledger owner backing this shared allocation's control block.
    #[inline]
    pub fn owner(&self) -> &AllocationOwner {
        self.inner.meta()
    }

    /// Whether two handles point to the same allocation.
    #[inline]
    pub fn ptr_eq(this: &Self, other: &Self) -> bool {
        this.inner.ptr_eq(&other.inner)
    }

    #[inline]
    pub(crate) fn from_ref_handle(inner: RefHandle<T, AllocationOwner>) -> Self {
        Self { inner }
    }

    #[inline]
    pub(crate) fn allocation_id(this: &Self) -> usize {
        this.inner.identity()
    }

    #[inline]
    pub(crate) fn try_unwrap(this: Self) -> std::result::Result<T, Self> {
        this.inner.try_unwrap().map_err(|inner| Self { inner })
    }
}
