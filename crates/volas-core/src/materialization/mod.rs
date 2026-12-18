//! Shared memory budgets and fallible allocation ownership.

mod alloc;
mod arc;
mod budget;
mod containers;
mod ownership;
#[doc(hidden)]
pub mod state;
mod state_lock;

#[cfg(test)]
mod ownership_tests;

#[cfg(test)]
pub(crate) use alloc::fail_next_alloc_vec;
pub use alloc::AdmittedWorkspace;
pub use arc::AdmittedArc;
pub use budget::{BudgetScope, MemoryBudget, MemoryReport};
pub use containers::{AdmittedDeque, AdmittedHashMap, AdmittedHashSet, AdmittedString};
pub use ownership::{AdmittedVec, AllocationOwner, MemoryReservation};
pub use state::{StateCredit, StateWorkspace};
pub(crate) use state::try_box;
#[doc(hidden)]
pub use state_lock::StateLock;

use crate::{Result, VolasError};

/// SwissTable control-group width (16 bytes on SSE2/NEON; upper bound on 8-byte
/// fallback platforms).
const HASH_GROUP_WIDTH: u128 = 16;

/// Exact bucket count `hashbrown` allocates for `entries` elements.
#[inline]
const fn hashbrown_buckets(entries: usize) -> u128 {
    if entries == 0 {
        return 0;
    }
    if entries < 8 {
        return if entries < 4 { 4 } else { 8 };
    }
    // `entries` is a `usize` (at most 64 bits), so `entries * 8 / 7` fits well
    // within `u128` and `next_power_of_two` cannot overflow.
    ((entries as u128) * 8 / 7).next_power_of_two()
}

/// Exact byte footprint of a `hashbrown` table holding `entries` slots of
/// `slot_bytes` bytes with `slot_align`-byte alignment (data array rounded up
/// to `max(slot_align, HASH_GROUP_WIDTH)`, plus `buckets + HASH_GROUP_WIDTH`
/// control bytes).
#[inline]
const fn hashtable_layout_bytes(entries: usize, slot_bytes: usize, slot_align: usize) -> u128 {
    let buckets = hashbrown_buckets(entries);
    if buckets == 0 {
        return 0;
    }
    let ctrl_align = if (slot_align as u128) > HASH_GROUP_WIDTH {
        slot_align as u128
    } else {
        HASH_GROUP_WIDTH
    };
    let data_bytes = buckets.saturating_mul(slot_bytes as u128);
    let ctrl_offset = data_bytes.div_ceil(ctrl_align).saturating_mul(ctrl_align);
    ctrl_offset
        .saturating_add(buckets)
        .saturating_add(HASH_GROUP_WIDTH)
}

/// Byte footprint of a `hashbrown` table holding `entries` slots of
/// `slot_bytes` each (data array aligned to `HASH_GROUP_WIDTH`, plus one
/// control byte per bucket and the 16-byte mirrored SwissTable control tail).
#[inline]
pub const fn hashtable_bytes(entries: usize, slot_bytes: usize) -> u128 {
    hashtable_layout_bytes(entries, slot_bytes, 1)
}

/// Exact byte footprint of a `HashSet<K>` holding `count` entries.
#[inline]
pub const fn hashset_table_bytes<K>(count: usize) -> u128 {
    hashtable_layout_bytes(count, std::mem::size_of::<K>(), std::mem::align_of::<K>())
}

/// Exact byte footprint of a `HashMap<K, V>` holding `count` entries.
#[inline]
pub const fn hashmap_table_bytes<K, V>(count: usize) -> u128 {
    hashtable_layout_bytes(
        count,
        std::mem::size_of::<(K, V)>(),
        std::mem::align_of::<(K, V)>(),
    )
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
