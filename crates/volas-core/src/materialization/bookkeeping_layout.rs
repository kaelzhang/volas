//! Typed [`AllocLayout`] definitions for internal ledger bookkeeping and direct
//! spill headers (`M17`, `V-03`).
//!
//! Production charging paths and boundary tests both price these allocations
//! through the same layout types so there is a single definition for each cost.

use crate::Result;

use super::alloc::AllocSink;
use super::arc::ArcSlot;
use super::layout::{AllocLayout, ArcLayout, VecLayout};
use super::ownership::{
    checked_vec_bytes, Admissions, Debit, LeaseHandle, LeaseNode, LedgerEntry, PendingAdmission,
    DIRECT_SPILL_HEADER_BYTES,
};
use super::state::{share_bytes, Capacity, StateShare};
use super::{capacity_overflow, AdmittedVec, MemoryReservation};

/// Exact layout for an [`super::AllocationOwner`]'s shared cross-ledger admissions table (`V-03`).
#[derive(Clone, Copy, Debug, Default)]
pub struct AdmissionsLayout;

impl AdmissionsLayout {
    #[inline]
    pub const fn new() -> Self {
        Self
    }

    #[inline]
    pub(super) fn reserve_debit(
        self,
        capacity: &StateShare<Capacity>,
        role: &'static str,
    ) -> Result<Debit> {
        Debit::reserve(capacity, 1, self.exact_bytes()?, role)
    }
}

impl AllocLayout for AdmissionsLayout {
    type Output = MemoryReservation;

    #[inline]
    fn exact_bytes(&self) -> Result<u128> {
        Ok(share_bytes::<Admissions>() as u128)
    }

    #[inline]
    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
        sink.reserve(1, self.exact_bytes()?)
    }
}

/// Exact layout for one per-ledger entry slot inside an owner's admissions table (`V-03`).
#[derive(Clone, Copy, Debug, Default)]
pub struct LedgerEntryLayout;

impl LedgerEntryLayout {
    #[inline]
    pub const fn new() -> Self {
        Self
    }

    #[inline]
    pub(super) fn reserve_debit(
        self,
        capacity: &StateShare<Capacity>,
        role: &'static str,
    ) -> Result<Debit> {
        Debit::reserve(capacity, 1, self.exact_bytes()?, role)
    }
}

impl AllocLayout for LedgerEntryLayout {
    type Output = MemoryReservation;

    #[inline]
    fn exact_bytes(&self) -> Result<u128> {
        Ok(std::mem::size_of::<LedgerEntry>() as u128)
    }

    #[inline]
    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
        sink.reserve(1, self.exact_bytes()?)
    }
}

/// Exact layout for `count` pending-admission journal slots in a [`super::MemoryBudget`] (`V-03`).
#[derive(Clone, Copy, Debug)]
pub struct PendingAdmissionLayout {
    count: usize,
}

impl PendingAdmissionLayout {
    #[inline]
    pub const fn new(count: usize) -> Self {
        Self { count }
    }

    #[inline]
    pub const fn count(&self) -> usize {
        self.count
    }

    #[inline]
    pub(super) fn reserve_debit(
        self,
        capacity: &StateShare<Capacity>,
        role: &'static str,
    ) -> Result<(Debit, u128)> {
        let bytes = self.exact_bytes()?;
        let debit = Debit::reserve(capacity, self.count, bytes, role)?;
        Ok((debit, bytes))
    }
}

impl AllocLayout for PendingAdmissionLayout {
    type Output = MemoryReservation;

    #[inline]
    fn exact_bytes(&self) -> Result<u128> {
        checked_vec_bytes::<PendingAdmission>(self.count, "pending admissions")
    }

    #[inline]
    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
        sink.reserve(self.count, self.exact_bytes()?)
    }
}

/// Exact layout for a [`super::ServingLeases`] handle set covering `count` foreign admissions (`V-03`).
#[derive(Clone, Copy, Debug)]
pub struct ServingLeasesLayout {
    count: usize,
}

impl ServingLeasesLayout {
    #[inline]
    pub const fn new(count: usize) -> Self {
        Self { count }
    }

    #[inline]
    pub const fn count(&self) -> usize {
        self.count
    }

    #[inline]
    pub(super) fn allocate_parts(
        self,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<(AdmittedVec<LeaseHandle>, ArcSlot<LeaseNode>)> {
        let handles = VecLayout::<LeaseHandle>::new(self.count).allocate(sink)?;
        let slot = ArcLayout::<LeaseNode>::new().allocate(sink)?;
        Ok((handles, slot))
    }
}

impl AllocLayout for ServingLeasesLayout {
    type Output = MemoryReservation;

    #[inline]
    fn exact_bytes(&self) -> Result<u128> {
        if self.count == 0 {
            return Ok(0);
        }
        VecLayout::<LeaseHandle>::new(self.count)
            .exact_bytes()?
            .checked_add(ArcLayout::<LeaseNode>::new().exact_bytes()?)
            .ok_or_else(|| capacity_overflow("serving leases"))
    }

    #[inline]
    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
        sink.reserve(self.count, self.exact_bytes()?)
    }
}

/// Exact layout for attaching a direct (non-funded) `volas_numeric::SpillBudget`
/// via [`AllocSink::admit_wide_spill`] (`V-03`).
#[derive(Clone, Copy, Debug, Default)]
pub struct DirectWideSpillLayout;

impl DirectWideSpillLayout {
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl AllocLayout for DirectWideSpillLayout {
    type Output = volas_numeric::SpillBudget;

    #[inline]
    fn exact_bytes(&self) -> Result<u128> {
        Ok(DIRECT_SPILL_HEADER_BYTES)
    }

    #[inline]
    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
        sink.admit_wide_spill()
    }
}
