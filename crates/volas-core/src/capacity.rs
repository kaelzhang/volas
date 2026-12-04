//! Spare retained by a clone-then-grow Vec, before any transaction publication.
//! Byte capacity and allocation errors still belong to Vec::try_reserve.
use crate::{host_memory, Result, VolasError};

/// Initial slot budget for progressive hash-set reservations so early duplicates
/// do not materialize a full-size uniqueness table before inspecting the first rows.
const INITIAL_HASHSET_CAP: usize = 4096;

/// Conservative byte footprint of a `HashSet<K>` holding `count` entries:
/// hashbrown allocates `next_power_of_two(ceil(count * 8 / 7))` buckets,
/// each holding a `K` slot plus one control byte.
#[inline]
pub fn hashset_table_bytes<K>(count: usize) -> u128 {
    if count == 0 {
        return 0;
    }
    let min_buckets = (count as u128)
        .saturating_mul(8)
        .div_ceil(7)
        .max(4);
    min_buckets
        .next_power_of_two()
        .saturating_mul(std::mem::size_of::<K>() as u128 + 1)
}

/// Admit a `HashSet<K>` of up to `count` entries against the host's physical
/// memory before reserving any buckets.
#[inline]
pub fn admit_hashset<K>(count: usize, storage: &str) -> Result<()> {
    admit_bytes(count, hashset_table_bytes::<K>(count), storage)
}

/// Fallibly reserve the next chunk of slots in `set` toward `total` entries,
/// capping the initial reservation at [`INITIAL_HASHSET_CAP`] so early duplicates
/// do not materialize a full-size table.
pub(crate) fn grow_hashset<K: Eq + std::hash::Hash>(
    set: &mut crate::SeededHashSet<K>,
    total: usize,
    storage: &'static str,
) -> Result<()> {
    let target = if set.capacity() == 0 {
        total.min(INITIAL_HASHSET_CAP)
    } else {
        set.len().saturating_mul(2).min(total)
    };
    let additional = target.saturating_sub(set.len());
    reserve_row_storage(target, storage, |_| set.try_reserve(additional))
}

/// Prepare storage before walking a row count that may have no buffer behind it:
/// admitted against the host's memory ([`admit_storage`]), then reserved fallibly.
/// Use `storage` to name what the caller is about to materialize.
#[inline]
pub fn reserve_rows<T>(count: usize, storage: &'static str) -> Result<Vec<T>> {
    admit_storage::<T>(count, storage)?;
    let mut values = Vec::new();
    reserve_row_storage(count, storage, |count| values.try_reserve_exact(count))?;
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

/// Materialize one copyable value per row after reserving the entire output.
#[inline]
pub fn repeat_rows<T: Copy>(value: T, count: usize, storage: &'static str) -> Result<Vec<T>> {
    let mut values = reserve_rows(count, storage)?;
    values.resize(count, value);
    Ok(values)
}

/// Admit `count` values of `T` before any is materialized. A count can be declared
/// with no memory behind it — a lazy `range`, a zero-stride array, a buffer-less
/// column — and an allocator that overcommits grants such a reservation, then kills
/// the process touching it; so their bytes are refused past the host's physical
/// memory ([`host_memory`]), never left to allocator failure. `storage` names them.
#[inline]
pub fn admit_storage<T>(count: usize, storage: &str) -> Result<()> {
    admit_bytes(count, count as u128 * std::mem::size_of::<T>() as u128, storage)
}

/// [`admit_storage`]'s rule for `count` items whose cost is not one `size_of` each: an
/// item that holds memory past its slot (a string's text, a masked cell's flag) is
/// charged `bytes` in all, so what is admitted is what will be held.
#[inline]
pub fn admit_bytes(count: usize, bytes: u128, storage: &str) -> Result<()> {
    if bytes <= u128::from(host_memory()) { Ok(()) } else { Err(over_host(count, storage, bytes)) }
}

#[cold]
#[inline(never)]
fn over_host(count: usize, storage: &str, bytes: u128) -> VolasError {
    let host = host_memory();
    VolasError::Memory(format!("cannot reserve {count} {storage}: {bytes} bytes exceed the host's physical memory of {host} bytes"))
}

#[cold]
#[inline(never)]
pub(crate) fn reservation_error(count: usize, storage: &str) -> VolasError {
    VolasError::Memory(format!("cannot reserve {count} {storage}"))
}

#[inline]
pub(crate) fn growth_capacity(held: usize, needed: usize) -> usize {
    if needed > held { needed.max(held.saturating_mul(2)) } else { needed }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_past_the_host_memory_is_refused_before_any_reservation() {
        let host = host_memory();
        let words = usize::try_from(host / 8).unwrap();
        assert!(admit_storage::<u64>(words, "words").is_ok());
        let error = admit_storage::<u64>(words + 1, "words").unwrap_err();
        let expected = format!("cannot reserve {} words: {} bytes exceed the host's physical memory of {host} bytes", words + 1, (words as u128 + 1) * 8);
        assert_eq!(error, VolasError::Memory(expected));
        // bytes, not items, meet the budget; a count past the address space too
        assert!(admit_storage::<u8>(usize::try_from(host).unwrap_or(usize::MAX), "bytes").is_ok());
        assert!(matches!(admit_storage::<u128>(usize::MAX, "cells"), Err(VolasError::Memory(_))));
        assert!(matches!(reserve_rows::<u64>(words + 1, "words"), Err(VolasError::Memory(m)) if m.contains("physical memory")));
        assert!(matches!(repeat_rows(0u64, words + 1, "words"), Err(VolasError::Memory(_))));
        assert_eq!(reserve_rows::<u64>(3, "words").unwrap().capacity(), 3);
        // items charged by the bytes they hold, past their slots
        assert!(admit_bytes(1, u128::from(host), "names").is_ok());
        let error = admit_bytes(1, u128::from(host) + 1, "names").unwrap_err();
        assert_eq!(error, VolasError::Memory(format!("cannot reserve 1 names: {} bytes exceed the host's physical memory of {host} bytes", u128::from(host) + 1)));
    }

    #[test]
    fn hashset_table_bytes_and_progressive_growth_admit_and_reserve() {
        assert_eq!(hashset_table_bytes::<&i64>(0), 0);
        assert_eq!(hashset_table_bytes::<&i64>(4096), 8192 * 9);
        assert_eq!(hashset_table_bytes::<&str>(4096), 8192 * 17);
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
        assert!((INITIAL_HASHSET_CAP..10_000).contains(&first_cap));
        for i in 0..first_cap {
            assert!(seen.insert(i));
        }
        grow_hashset(&mut seen, 10_000, "index label uniqueness table").unwrap();
        assert!(seen.capacity() >= 10_000);
    }
}
