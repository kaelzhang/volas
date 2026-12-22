//! Operator-level quantized memory budgets, reservations, backing-owner holds,
//! cross-ledger serving leases, exact-capacity containers, and spill bridges (AR7).

mod containers;
mod held_vec;
mod keepalive;
mod lease;
mod ledger;
mod refcount;
mod spill;

#[cfg(any(test, feature = "test-support"))]
pub mod test_support;

pub use ledger::{
    HeldString, MemoryBudget, MemoryHold, MemoryReport, MemoryReservation, DEFAULT_QUANTUM_BYTES,
};

#[cfg(test)]
pub(crate) use containers::fail_next_alloc_vec;
#[doc(hidden)]
pub use containers::{
    alloc_pre_funded_vec, carve_vec_hold, exact_array_bytes, try_alloc_exact_deque,
    try_alloc_exact_string, try_alloc_exact_vec, try_extend_exact_vec, try_grow_exact_deque,
    try_grow_exact_string, try_grow_exact_vec, try_push_exact_vec, try_push_str_exact,
    vec_cap_bytes, ReservationHashAllocator, ReservationHashMap, ReservationHashSet,
};
#[doc(hidden)]
pub use held_vec::{HeldVec, HeldVecIntoIter};
#[doc(hidden)]
pub use keepalive::KeepAlive;
#[doc(hidden)]
pub use lease::{
    admit_owner_on, LeaseBag, OwnerChargeClass, OwnerDescriptor, OwnerId, ServingLeaseHandle,
    TrackedHandle,
};
pub(crate) use refcount::{RefHandle, UninitRefSlot};
#[doc(hidden)]
pub use refcount::{try_box, StateShare};
#[doc(hidden)]
pub use spill::LentSpill;

#[doc(hidden)]
pub use crate::strbuf::FundedStrBuilder;
#[doc(hidden)]
pub use crate::validity::{set_bit_range, FundedValidityBuilder};

use crate::{Result, VolasError};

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
    VolasError::allocator_failure(count, storage)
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

#[cfg(test)]
mod tests;
