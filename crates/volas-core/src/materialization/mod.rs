//! Unified memory budgets, materialization plans, and fallible allocation tokens.

mod alloc;
#[doc(hidden)]
pub mod state;
mod state_lock;
#[doc(hidden)]
pub use state_lock::StateLock;
pub use state::{StateCredit, StateWorkspace};
pub(crate) use state::try_box;
mod budget;
mod plan;
mod reservation;

#[cfg(test)]
pub(crate) use alloc::fail_next_alloc_vec;
pub use alloc::{AdmittedPlan, AdmittedWorkspace, WorkspaceSlot};
pub use budget::{BudgetScope, MemoryBudget};
pub use reservation::{MemoryReservation, ReservationCommit, ReservationStage};
pub use plan::{
    hashtable_bytes, BufferKind, Lifetime, MaterializationPlan, PlanSlot, ShareKey, SharingMode,
    ValiditySpec,
};
pub(crate) use plan::fixed_elem_bytes;

use crate::{Result, VolasError};

/// Heap header overhead of a Vec-backed [`crate::Buffer`].
pub const BUFFER_OWNER_BYTES: u128 = crate::Buffer::<u8>::VEC_OWNER_BYTES as u128;

/// Heap header overhead of a shared [`crate::validity::Bitmap`].
pub const VALIDITY_OWNER_BYTES: u128 = crate::validity::Bitmap::SHARED_BYTES as u128;

/// Byte footprint of a [`crate::DataFrame`]'s schema lookup table, column name
/// keys, and `Arc` container shells.
#[inline]
pub fn frame_shell_bytes(width: usize, name_bytes: usize) -> u128 {
    let owners = (std::mem::size_of::<Vec<String>>()
        + std::mem::size_of::<crate::SeededHashMap<String, usize>>()
        + std::mem::size_of::<crate::Index>()
        + 6 * std::mem::size_of::<usize>()) as u128;
    plan::hashtable_bytes(width, std::mem::size_of::<(String, usize)>())
        .saturating_add(name_bytes as u128)
        .saturating_add(owners)
}

/// Initial slot budget for progressive hash-table reservations so early
/// duplicates do not materialize a full-size table on the first rows.
const INITIAL_HASH_CAP: usize = 4096;

/// Conservative byte footprint of a `HashSet<K>` holding `count` entries.
#[inline]
pub fn hashset_table_bytes<K>(count: usize) -> u128 {
    plan::hashtable_bytes(count, std::mem::size_of::<K>())
}

/// Conservative byte footprint of a `HashMap<K, V>` holding `count` entries.
#[inline]
pub fn hashmap_table_bytes<K, V>(count: usize) -> u128 {
    plan::hashtable_bytes(count, std::mem::size_of::<(K, V)>())
}

/// Admit a `HashSet<K>` of up to `count` entries against host physical memory.
#[inline]
pub fn admit_hashset<K>(count: usize, storage: &str) -> Result<()> {
    admit_bytes(count, hashset_table_bytes::<K>(count), storage)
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

/// Progressively admit against host physical memory and fallibly reserve the
/// next chunk of slots in `set` toward `total` entries.
#[inline]
pub fn grow_hashset<K: Eq + std::hash::Hash>(
    set: &mut crate::SeededHashSet<K>,
    total: usize,
    storage: &'static str,
) -> Result<()> {
    grow_hashset_in_budget(&MemoryBudget::host_default(), set, total, storage)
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

/// Admit a single-slot persistent owned plan against host physical memory and
/// execute `f` with the admitted plan and its slot handle.
#[inline]
pub(crate) fn with_single_admitted<R>(
    role: &'static str,
    row_count: usize,
    kind: BufferKind,
    f: impl FnOnce(&mut AdmittedPlan, PlanSlot) -> Result<R>,
) -> Result<R> {
    let (plan, slot) = MaterializationPlan::single(role, row_count, kind);
    let mut admitted = plan.admit_host_ephemeral()?;
    let out = f(&mut admitted, slot)?;
    admitted.finish();
    Ok(out)
}

/// Prepare storage for `count` rows of `T` via a single-slot [`MaterializationPlan`].
#[inline]
pub fn reserve_rows<T>(count: usize, storage: &'static str) -> Result<Vec<T>> {
    with_single_admitted(
        storage,
        count,
        BufferKind::RawWords {
            count,
            elem_bytes: std::mem::size_of::<T>(),
        },
        |admitted, slot| admitted.alloc_vec(slot, count),
    )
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

/// Materialize `count` copies of `value` via a single-slot [`MaterializationPlan`].
#[inline]
pub fn repeat_rows<T: Copy>(value: T, count: usize, storage: &'static str) -> Result<Vec<T>> {
    with_single_admitted(
        storage,
        count,
        BufferKind::RawWords {
            count,
            elem_bytes: std::mem::size_of::<T>(),
        },
        |admitted, slot| admitted.alloc_repeat(slot, value, count),
    )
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
    use crate::{host_memory, DType};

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
        assert!(admit_hashset::<&i64>(4096, "index label uniqueness table").is_ok());
        let host = host_memory();
        let over = usize::try_from(host / 9).unwrap_or(usize::MAX).saturating_add(1);
        assert!(matches!(
            admit_hashset::<&i64>(over, "index label uniqueness table"),
            Err(VolasError::Memory(m)) if m.contains("physical memory")
        ));

        let mut seen = crate::SeededHashSet::<usize>::default();
        grow_hashset(&mut seen, 10_000, "index label uniqueness table").unwrap();
        let first_cap = seen.capacity();
        assert!((INITIAL_HASH_CAP..10_000).contains(&first_cap));
        for i in 0..first_cap {
            assert!(seen.insert(i));
        }
        grow_hashset(&mut seen, 10_000, "index label uniqueness table").unwrap();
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

    #[test]
    fn budget_scope_and_materialization_plan_contracts() {
        let mut budget = MemoryBudget::with_cap(Some(256));
        assert_eq!(budget.limit(), 256);
        assert_eq!(budget.committed(), 0);
        assert_eq!(budget.remaining(), 256);
        assert_eq!(MemoryBudget::with_cap(None).limit(), u128::from(host_memory()));
        assert_eq!(MemoryBudget::with_cap(Some(u64::MAX)).limit(), u128::from(host_memory()));

        // Uncommitted scope rolls back on drop.
        {
            let mut scope = budget.scope();
            scope.charge_persistent(10, 100, "stage").unwrap();
            assert_eq!(scope.committed(), 100);
            assert_eq!(scope.remaining(), 156);
            assert!(scope.check_transient(10, 156, "tmp").is_ok());
            assert!(scope.check_transient(10, 157, "tmp").is_err());
        }
        assert_eq!(budget.committed(), 0);

        // Committed scope persists charges.
        {
            let mut scope = budget.scope();
            scope.charge_persistent(10, 64, "stage").unwrap();
            scope.commit();
        }
        assert_eq!(budget.committed(), 64);

        // Shared deduplication, ZeroCopy, and transient stage peak separation.
        let mut plan = MaterializationPlan::new("test plan", 8);
        let key = ShareKey::ExternalPtr { tag: 1, ptr: 0x1000, len: 8 };
        let s0 = plan.push(
            BufferKind::FixedColumn {
                dtype: DType::F64,
                rows: 8,
                spare: 0,
                validity: ValiditySpec::None,
            },
            SharingMode::Shared(key),
            Lifetime::Persistent,
        );
        let _s1 = plan.push(
            BufferKind::FixedColumn {
                dtype: DType::F64,
                rows: 8,
                spare: 0,
                validity: ValiditySpec::None,
            },
            SharingMode::Shared(key),
            Lifetime::Persistent,
        );
        let _s2 = plan.push(
            BufferKind::RawWords { count: 8, elem_bytes: 8 },
            SharingMode::ZeroCopy,
            Lifetime::Persistent,
        );
        let s3 = plan.push(
            BufferKind::RawWords { count: 4, elem_bytes: 8 },
            SharingMode::Owned,
            Lifetime::Transient { stage: 0 },
        );
        let s4 = plan.push(
            BufferKind::RawWords { count: 6, elem_bytes: 8 },
            SharingMode::Owned,
            Lifetime::Transient { stage: 1 },
        );
        assert_eq!(plan.persistent_bytes(), 64);
        assert_eq!(plan.peak_bytes(), 64 + 48);
        assert!(!plan.is_zero_cost());

        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope).unwrap();
        assert_eq!(scope.committed(), 128);
        let _v0 = admitted.alloc_vec::<f64>(s0, 8).unwrap();
        let mut v3 = Vec::<f64>::new();
        admitted.reserve_existing(s3, &mut v3, 4).unwrap();
        admitted.claim_external(s4, 48);
        admitted.finish();
        scope.commit();
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "overran budget")]
    fn debug_admitted_plan_panics_on_slot_overrun() {
        let mut budget = MemoryBudget::with_cap(Some(1024));
        let (plan, slot) = MaterializationPlan::single(
            "overrun",
            4,
            BufferKind::RawWords { count: 4, elem_bytes: 4 },
        );
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope).unwrap();
        let _ = admitted.alloc_vec::<u64>(slot, 4);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "was never consumed")]
    fn debug_admitted_plan_panics_on_unconsumed_slot() {
        let mut budget = MemoryBudget::with_cap(Some(1024));
        let (plan, _slot) = MaterializationPlan::single(
            "unconsumed",
            4,
            BufferKind::RawWords { count: 4, elem_bytes: 4 },
        );
        let mut scope = budget.scope();
        let admitted = plan.admit(&mut scope).unwrap();
        admitted.finish();
        scope.commit();
    }
}
