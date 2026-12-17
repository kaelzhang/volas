//! Shared memory budgets and fallible allocation ownership.

mod alloc;
#[doc(hidden)]
pub mod state;
mod state_lock;
#[doc(hidden)]
pub use state_lock::StateLock;
pub use state::{StateCredit, StateWorkspace};
pub(crate) use state::try_box;
mod budget;
mod ownership;

#[cfg(test)]
mod ownership_tests;

#[cfg(test)]
pub(crate) use alloc::fail_next_alloc_vec;
pub use alloc::AdmittedWorkspace;
pub use budget::{BudgetScope, MemoryBudget};
pub use ownership::{AdmittedVec, AllocationOwner, MemoryReservation};

use crate::{Result, VolasError};

/// Heap header overhead of a Vec-backed [`crate::Buffer`].
pub const BUFFER_OWNER_BYTES: u128 = crate::Buffer::<u8>::VEC_OWNER_BYTES as u128;

/// Heap header overhead of a shared [`crate::validity::Bitmap`].
pub const VALIDITY_OWNER_BYTES: u128 = crate::validity::Bitmap::SHARED_BYTES as u128;

/// Initial slot budget for progressive hash-table reservations so early
/// duplicates do not materialize a full-size table on the first rows.
const INITIAL_HASH_CAP: usize = 4096;

/// Conservative byte footprint of a hashbrown table holding `entries` slots of
/// `slot_bytes` each (plus one control byte per bucket and the 16-byte
/// mirrored SwissTable control tail).
#[inline]
pub const fn hashtable_bytes(entries: usize, slot_bytes: usize) -> u128 {
    if entries == 0 {
        return 0;
    }
    let min_buckets = (entries as u128).saturating_mul(8).div_ceil(7);
    let min_buckets = if min_buckets < 4 { 4 } else { min_buckets };
    // A usize holds at most 64 bits, so rounding ceil(entries * 8 / 7) uses at most 2^65.
    let buckets = min_buckets.next_power_of_two();
    buckets
        .saturating_mul((slot_bytes as u128).saturating_add(1))
        .saturating_add(16)
}

/// Conservative byte footprint of a `HashSet<K>` holding `count` entries.
#[inline]
pub fn hashset_table_bytes<K>(count: usize) -> u128 {
    hashtable_bytes(count, std::mem::size_of::<K>())
}

/// Conservative byte footprint of a `HashMap<K, V>` holding `count` entries.
#[inline]
pub fn hashmap_table_bytes<K, V>(count: usize) -> u128 {
    hashtable_bytes(count, std::mem::size_of::<(K, V)>())
}

/// Progressively admit against `budget` (including `existing_transient` bytes
/// held in sibling containers) and fallibly reserve the next chunk of slots in
/// `set` toward `total` entries.
pub fn grow_hashset_in_budget<K: Eq + std::hash::Hash>(
    budget: &MemoryBudget,
    set: &mut crate::SeededHashSet<K>,
    total: usize,
    storage: &'static str,
) -> Result<()> {
    grow_hashset_with_base(budget, 0, set, total, storage)
}

/// Variant of [`grow_hashset_in_budget`] accounting for `base_bytes` already
/// resident in sibling transient structures.
pub fn grow_hashset_with_base<K: Eq + std::hash::Hash>(
    budget: &MemoryBudget,
    base_bytes: u128,
    set: &mut crate::SeededHashSet<K>,
    total: usize,
    storage: &'static str,
) -> Result<()> {
    let capacity = set.capacity();
    let target = next_hash_target(set.len(), capacity, total);
    check_hash_growth(budget, base_bytes, capacity, target, storage, hashset_table_bytes::<K>)?;
    let additional = target.saturating_sub(set.len());
    reserve_row_storage(target, storage, |_| set.try_reserve(additional))
}

/// Progressively admit against `budget` (accounting for `base_bytes` already
/// resident in sibling transient structures) and fallibly reserve the next
/// chunk of slots in `map` toward `total` entries.
pub(crate) fn grow_hashmap_with_base<K: Eq + std::hash::Hash, V>(
    budget: &MemoryBudget,
    base_bytes: u128,
    map: &mut crate::SeededHashMap<K, V>,
    total: usize,
    storage: &'static str,
) -> Result<()> {
    let capacity = map.capacity();
    let target = next_hash_target(map.len(), capacity, total);
    check_hash_growth(budget, base_bytes, capacity, target, storage, hashmap_table_bytes::<K, V>)?;
    let additional = target.saturating_sub(map.len());
    reserve_row_storage(target, storage, |_| map.try_reserve(additional))
}

fn check_hash_growth(
    budget: &MemoryBudget,
    base_bytes: u128,
    capacity: usize,
    target: usize,
    storage: &'static str,
    table_bytes: impl Fn(usize) -> u128,
) -> Result<()> {
    let mut peak = base_bytes.saturating_add(table_bytes(capacity));
    if target > capacity {
        // Rehashing allocates the new buckets before releasing the old table.
        peak = peak.saturating_add(table_bytes(target));
    }
    budget.check_transient(target, peak, storage)
}

/// Progressively admit against `budget` (accounting for `base_bytes` already
/// resident in sibling transient structures) and fallibly reserve the next
/// chunk of capacity in `vec` toward `total` elements.
pub fn grow_vec_with_base<T>(
    budget: &MemoryBudget,
    base_bytes: u128,
    vec: &mut Vec<T>,
    total: usize,
    storage: &'static str,
) -> Result<()> {
    let target = next_hash_target(vec.len(), vec.capacity(), total);
    // A realloc that moves the vector may keep the old allocation until its copy finishes.
    let elements = vec.capacity() as u128 + target as u128;
    let bytes = elements.saturating_mul(std::mem::size_of::<T>() as u128);
    budget.check_transient(target, base_bytes.saturating_add(bytes), storage)?;
    let additional = target.saturating_sub(vec.len());
    reserve_row_storage(target, storage, |_| vec.try_reserve_exact(additional))
}

#[inline]
fn next_hash_target(len: usize, cap: usize, total: usize) -> usize {
    if cap == 0 {
        total.clamp(1, INITIAL_HASH_CAP)
    } else {
        len.saturating_mul(2).min(total).max(len.saturating_add(1))
    }
}

/// Prepare storage for `count` rows of `T` against host physical memory.
#[inline]
pub fn reserve_rows<T>(count: usize, storage: &'static str) -> Result<Vec<T>> {
    let bytes = std::alloc::Layout::array::<T>(count)
        .map_err(|_| capacity_overflow(storage))?
        .size() as u128;
    admit_bytes(count, bytes, storage)?;
    #[cfg(test)]
    if alloc::should_fail_alloc_vec() {
        return Err(reservation_error(count, storage));
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| reservation_error(count, storage))?;
    Ok(values)
}

/// Give an existing collection a fallible reservation before writing rows.
#[inline]
pub fn reserve_row_storage(
    count: usize,
    storage: &'static str,
    reserve: impl FnOnce(usize) -> std::result::Result<(), std::collections::TryReserveError>,
) -> Result<()> {
    reserve(count).map_err(|_| reservation_error(count, storage))
}

/// Materialize `count` copies of `value` against host physical memory.
#[inline]
pub fn repeat_rows<T: Copy>(value: T, count: usize, storage: &'static str) -> Result<Vec<T>> {
    let mut values = reserve_rows(count, storage)?;
    values.resize(count, value);
    Ok(values)
}

/// Admit `bytes` for `count` items against host physical memory before allocating.
#[inline]
pub fn admit_bytes(count: usize, bytes: u128, storage: &str) -> Result<()> {
    MemoryBudget::host_default().check_transient_str(count, bytes, storage)
}

/// Checked array shape for export. Even an empty array must be able to
/// represent strides across its nonzero dimensions.
#[doc(hidden)]
pub fn checked_array_cells(shape: &[usize], itemsize: usize, role: &str) -> Result<usize> {
    let stride = itemsize.max(1);
    let bytes = shape.iter()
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
    VolasError::Memory(format!("cannot reserve {count} {storage}"))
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
mod tests {
    use super::*;
    use crate::host_memory;

    #[test]
    fn storage_past_the_host_memory_is_refused_before_any_reservation() {
        let host = host_memory();
        let words = usize::try_from(host / 8).unwrap();
        assert!(matches!(
            reserve_rows::<u64>(words + 1, "words"),
            Err(VolasError::Memory(m)) if m.contains("physical memory")
        ));
        assert!(matches!(repeat_rows(0u64, words + 1, "words"), Err(VolasError::Memory(_))));
        assert_eq!(reserve_rows::<u64>(3, "words").unwrap().capacity(), 3);
        assert!(admit_bytes(1, u128::from(host), "names").is_ok());
        let error = admit_bytes(1, u128::from(host) + 1, "names").unwrap_err();
        assert_eq!(
            error,
            VolasError::Memory(format!(
                "cannot reserve 1 names: {} bytes exceed the host's physical memory of {host} bytes",
                u128::from(host) + 1
            ))
        );
    }

    #[test]
    fn hash_table_bytes_and_progressive_growth_admit_and_reserve() {
        assert_eq!(hashset_table_bytes::<&i64>(0), 0);
        assert_eq!(hashset_table_bytes::<&i64>(4096), 8192 * 9 + 16);
        assert_eq!(hashset_table_bytes::<&str>(4096), 8192 * 17 + 16);
        assert_eq!(hashmap_table_bytes::<i64, usize>(0), 0);
        assert_eq!(hashmap_table_bytes::<i64, usize>(4096), 8192 * 17 + 16);
        assert!(MemoryBudget::host_default().check_transient(4096, hashset_table_bytes::<&i64>(4096), "index label uniqueness table").is_ok());
        let host = host_memory();
        let over = usize::try_from(host / 9).unwrap_or(usize::MAX).saturating_add(1);
        assert!(matches!(
            MemoryBudget::host_default().check_transient(over, hashset_table_bytes::<&i64>(over), "index label uniqueness table"),
            Err(VolasError::Memory(m)) if m.contains("physical memory")
        ));

        let mut seen = crate::SeededHashSet::<usize>::default();
        grow_hashset_in_budget(&MemoryBudget::host_default(), &mut seen, 10_000, "index label uniqueness table").unwrap();
        let first_cap = seen.capacity();
        assert!((INITIAL_HASH_CAP..10_000).contains(&first_cap));
        for i in 0..first_cap {
            assert!(seen.insert(i));
        }
        grow_hashset_in_budget(&MemoryBudget::host_default(), &mut seen, 10_000, "index label uniqueness table").unwrap();
        assert!(seen.capacity() >= 10_000);

        let mut map = crate::SeededHashMap::<usize, usize>::default();
        let tight = MemoryBudget::with_cap(Some(1024));
        assert!(matches!(
            grow_hashmap_with_base(&tight, 0, &mut map, 10_000, "frequency table"),
            Err(VolasError::Memory(_))
        ));
        let host_budget = MemoryBudget::host_default();
        grow_hashmap_with_base(&host_budget, 0, &mut map, 10_000, "frequency table").unwrap();
        let map_first = map.capacity();
        for i in 0..map_first {
            map.insert(i, i);
        }
        grow_hashmap_with_base(&host_budget, 0, &mut map, 10_000, "frequency table").unwrap();
        assert!(map.capacity() >= 10_000);
    }
}
