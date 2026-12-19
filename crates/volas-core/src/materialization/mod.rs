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

#[cfg(feature = "test-support")]
pub mod test_support;

#[cfg(test)]
pub(crate) use alloc::fail_next_alloc_vec;
pub use alloc::AllocSink;
pub use arc::AdmittedArc;
pub use budget::{BudgetLedgerHandle, BudgetScope, MemoryBudget, MemoryReport};
pub use containers::{AdmittedDeque, AdmittedHashMap, AdmittedHashSet, AdmittedString};
pub use ownership::{AdmittedVec, AllocationOwner, MemoryReservation, ServingLeases};
pub(crate) use state::try_box;
#[doc(hidden)]
pub use state_lock::StateLock;

use crate::{Buffer, Element, Result, Validity, VolasError};

/// Exact byte footprint of a `Vec<T>` with capacity `cap`.
#[inline]
pub const fn vec_bytes<T>(cap: usize) -> u128 {
    (cap as u128).saturating_mul(std::mem::size_of::<T>() as u128)
}

/// Exact byte footprint of a [`Buffer<T>`] of length `len` (payload + owner header).
#[inline]
pub const fn buffer_bytes<T: Element>(len: usize) -> u128 {
    if len == 0 {
        0
    } else {
        vec_bytes::<T>(len).saturating_add(Buffer::<T>::VEC_OWNER_BYTES as u128)
    }
}

/// Exact byte footprint of a UTF-8 string buffer of `rows` rows and `payload_bytes` payload bytes.
#[inline]
pub const fn utf8_buffer_bytes(rows: usize, payload_bytes: usize) -> u128 {
    buffer_bytes::<i64>(rows.saturating_add(1)).saturating_add(buffer_bytes::<u8>(payload_bytes))
}

/// Exact byte footprint of a materialized [`Validity`] bitmap covering `len` rows.
#[inline]
pub const fn validity_bytes(len: usize) -> u128 {
    if len == 0 {
        0
    } else {
        vec_bytes::<u64>(len.div_ceil(64)).saturating_add(Validity::OWNER_BYTES as u128)
    }
}

/// Exact header byte cost of attaching a wide spill budget via [`AllocSink::admit_wide_spill`].
#[inline]
pub const fn wide_spill_bytes() -> u128 {
    AllocSink::WIDE_SPILL_HEADER_BYTES
}

/// Exact byte footprint of one [`AdmittedArc<T>`] allocation.
#[inline]
pub const fn arc_bytes<T>() -> u128 {
    AdmittedArc::<T>::allocation_bytes()
}

/// Exact SwissTable control-group width for `hashbrown 0.15.5` on the current target:
/// 16 bytes on x86/x86_64 with SSE2, and `size_of::<usize>()` (8 on 64-bit including
/// aarch64 NEON `uint8x8_t`, 4 on 32-bit) on all other targets.
#[cfg(all(
    target_feature = "sse2",
    any(target_arch = "x86", target_arch = "x86_64"),
    not(miri),
))]
const HASH_GROUP_WIDTH: u128 = 16;

#[cfg(not(all(
    target_feature = "sse2",
    any(target_arch = "x86", target_arch = "x86_64"),
    not(miri),
)))]
const HASH_GROUP_WIDTH: u128 = std::mem::size_of::<usize>() as u128;

/// Exact bucket count `hashbrown 0.15.5` allocates for `entries` elements.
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

/// Exact byte footprint of a `hashbrown 0.15.5` table holding `entries` slots of
/// `slot_bytes` bytes with `slot_align`-byte alignment.
#[inline]
const fn hashbrown_table_bytes(entries: usize, slot_bytes: usize, slot_align: usize) -> u128 {
    if entries == 0 {
        return 0;
    }
    // `hashbrown 0.15.5` enforces a minimum capacity for small slots so control
    // groups stay at least one SIMD group wide relative to slot storage.
    let min_cap = match (HASH_GROUP_WIDTH, slot_bytes) {
        (16, 0..=1) => 14,
        (16, 2..=3) | (8, 0..=1) => 7,
        _ => 3,
    };
    let effective = if entries < min_cap { min_cap } else { entries };
    let buckets = hashbrown_buckets(effective);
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

/// Byte footprint of a `hashbrown 0.15.5` table holding `entries` slots of
/// `slot_bytes` each.
#[inline]
pub const fn hashtable_bytes(entries: usize, slot_bytes: usize) -> u128 {
    hashbrown_table_bytes(entries, slot_bytes, 1)
}

/// Exact byte footprint of a `hashbrown 0.15.5` `HashSet<K>` holding `count` entries.
#[inline]
pub const fn hashset_table_bytes<K>(count: usize) -> u128 {
    hashbrown_table_bytes(count, std::mem::size_of::<K>(), std::mem::align_of::<K>())
}

/// Exact byte footprint of a `hashbrown 0.15.5` `HashMap<K, V>` holding `count` entries.
#[inline]
pub const fn hashmap_table_bytes<K, V>(count: usize) -> u128 {
    hashbrown_table_bytes(
        count,
        std::mem::size_of::<(K, V)>(),
        std::mem::align_of::<(K, V)>(),
    )
}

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
