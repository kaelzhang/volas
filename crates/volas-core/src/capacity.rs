//! Spare retained by a clone-then-grow Vec, before any transaction publication.
//! Byte capacity and allocation errors still belong to Vec::try_reserve.
use crate::{Result, VolasError};

/// Prepare storage before walking a row count that may have no buffer behind it.
/// Use `storage` to name what the caller is about to materialize.
#[inline]
pub fn reserve_rows<T>(count: usize, storage: &'static str) -> Result<Vec<T>> {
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

#[cold]
#[inline(never)]
pub(crate) fn reservation_error(count: usize, storage: &str) -> VolasError {
    VolasError::Memory(format!("cannot reserve {count} {storage}"))
}

#[inline]
pub(crate) fn growth_capacity(held: usize, needed: usize) -> usize {
    if needed > held { needed.max(held.saturating_mul(2)) } else { needed }
}
