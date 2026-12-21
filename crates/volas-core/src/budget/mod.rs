//! Operator-level quantized memory budgets, reservations, backing-owner holds,
//! cross-ledger serving leases, exact-capacity containers, and spill bridges (AR7).

mod containers;
mod keepalive;
mod lease;
mod ledger;
mod spill;

pub use ledger::{
    HeldString, MemoryBudget, MemoryHold, MemoryReport, MemoryReservation, DEFAULT_QUANTUM_BYTES,
};

#[doc(hidden)]
pub use containers::{
    try_alloc_exact_deque, try_alloc_exact_string, try_alloc_exact_vec, try_extend_exact_vec,
    try_grow_exact_deque, try_grow_exact_string, try_grow_exact_vec, try_push_exact_vec,
    try_push_str_exact, ReservationHashAllocator, ReservationHashMap, ReservationHashSet,
};
#[doc(hidden)]
pub use keepalive::KeepAlive;
#[doc(hidden)]
pub use lease::{
    admit_owner_on, LeaseBag, OwnerChargeClass, OwnerDescriptor, ServingLeaseHandle, TrackedHandle,
};
#[doc(hidden)]
pub use spill::LentSpill;

#[doc(hidden)]
pub use crate::strbuf::FundedStrBuilder;
#[doc(hidden)]
pub use crate::validity::FundedValidityBuilder;
#[doc(hidden)]
pub use crate::materialization::state::{try_box, RefHandle, RefSlot, StateShare};
#[doc(hidden)]
pub use crate::materialization::{
    capacity_overflow, checked_array_cells, growth_capacity, reservation_error,
};

#[cfg(test)]
mod tests;
