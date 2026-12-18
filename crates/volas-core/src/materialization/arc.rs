//! Fallible, budget-admitted shared pointer replacing raw `Arc::new` / `Arc::make_mut`.

use std::ops::Deref;

use crate::Result;

use super::state::RefHandle;
use super::{AdmittedWorkspace, AllocationOwner};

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
    pub const fn allocation_bytes() -> u128 {
        RefHandle::<T, AllocationOwner>::allocation_bytes()
    }

    /// Admit and fallibly heap-allocate a shared `value` on `ws`.
    pub fn try_new(value: T, ws: &AdmittedWorkspace) -> Result<Self> {
        let bytes = Self::allocation_bytes();
        let reservation = ws.reserve(1, bytes)?;
        let owner = reservation.into_owner(bytes)?;
        Self::from_parts(value, owner, ws.role)
    }

    pub(super) fn from_parts(value: T, owner: AllocationOwner, role: &'static str) -> Result<Self> {
        Ok(Self {
            inner: RefHandle::try_new(value, owner, role)?,
        })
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

    /// Ensure exclusive mutable access, funding a clone via `ws` when shared.
    pub fn try_make_mut<'a>(this: &'a mut Self, ws: &AdmittedWorkspace) -> Result<&'a mut T>
    where
        T: Clone,
    {
        if this.inner.strong_count() == 1 {
            return Ok(this.inner.get_mut().expect("sole strong reference"));
        }
        let cloned = Self::try_new(this.inner.get().clone(), ws)?;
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
    pub(crate) fn try_unwrap(this: Self) -> std::result::Result<T, Self> {
        this.inner.try_unwrap().map_err(|inner| Self { inner })
    }
}
