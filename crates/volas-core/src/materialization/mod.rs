//! Shared memory budgets, typed allocation layouts, and fallible allocation ownership.

mod alloc;
mod arc;
mod bookkeeping_layout;
mod budget;
mod containers;
mod layout;
mod ownership;
mod plan;
#[doc(hidden)]
pub mod state;
mod state_lock;

#[cfg(test)]
mod layout_tests;
#[cfg(test)]
mod ownership_tests;

#[cfg(any(test, feature = "test-support"))]
pub mod test_support;

#[cfg(test)]
pub(crate) use alloc::fail_next_alloc_vec;
pub use alloc::AllocSink;
pub use arc::{AdmittedArc, ArcSlot};
pub use bookkeeping_layout::{
    AdmissionsLayout, DirectWideSpillLayout, LedgerEntryLayout, PendingAdmissionLayout,
    ServingLeasesLayout,
};
pub use budget::{BudgetLedgerHandle, BudgetScope, MemoryBudget, MemoryReport};
pub use containers::{AdmittedDeque, AdmittedHashMap, AdmittedHashSet, AdmittedString};
pub use layout::{
    AdmittedBufferBuilder, AdmittedUtf8Builder, AdmittedValidityBuilder, AllocLayout, ArcLayout,
    BufferLayout, DequeLayout, ExternalLayout, HashMapLayout, HashSetLayout, StringLayout,
    Utf8BufferLayout, ValidityLayout, VecLayout, WideSpillLayout,
};
pub use ownership::{AdmittedVec, AllocationOwner, MemoryReservation, ServingLeases};
pub use plan::{AllocPlan, FundedPlan, LayoutToken, ScratchGuard};
pub(crate) use state::try_box;
#[doc(hidden)]
pub use state_lock::StateLock;

use crate::{Result, VolasError};

/// Shared growth target for `AdmittedVec`, `AdmittedString`, and `AdmittedDeque`:
/// doubles `cap` up to the remaining sink capacity, while always satisfying `needed`.
#[inline]
pub(super) fn growth_target(
    cap: usize,
    needed: usize,
    elem_size: usize,
    sink: &AllocSink<'_, '_>,
) -> usize {
    if elem_size == 0 {
        return needed;
    }
    let max = (sink.capacity().min(isize::MAX as u128) as usize) / elem_size;
    needed.max(cap.saturating_mul(2).min(max))
}

/// Checked array shape for export. Even an empty array must be able to
/// represent strides across its nonzero dimensions.
#[doc(hidden)]
pub fn checked_array_cells(shape: &[usize], itemsize: usize, role: &str) -> Result<usize> {
    let stride = itemsize.max(1);
    let bytes = shape
        .iter()
        .filter(|&&dim| dim != 0)
        .try_fold(stride, |bytes, &dim| bytes.checked_mul(dim))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| capacity_overflow(role))?;
    Ok(if shape.contains(&0) { 0 } else { bytes / stride })
}

#[cold]
#[inline(never)]
#[doc(hidden)]
pub fn reservation_error(count: usize, storage: &str) -> VolasError {
    VolasError::memory_failure(format!("cannot reserve {count} {storage}"), false, 0, 0)
}

#[cold]
#[inline(never)]
#[doc(hidden)]
pub fn capacity_overflow(role: &str) -> VolasError {
    VolasError::Overflow(format!("cannot reserve {role}: capacity overflow"))
}

#[inline]
#[doc(hidden)]
pub fn growth_capacity(held: usize, needed: usize) -> usize {
    if needed > held {
        needed.max(held.saturating_mul(2))
    } else {
        needed
    }
}
