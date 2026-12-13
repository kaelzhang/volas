//! Checked position, range and distinct-position validation shared by fallible
//! `volas-core` APIs so bad caller indices return `VolasError` instead of panicking.

use crate::{Result, SeededHashSet, VolasError};

/// Validate a half-open range `[start, end)` against `len`, returning `end - start`.
#[inline]
pub(crate) fn check_range(start: usize, end: usize, len: usize, what: &str) -> Result<usize> {
    if start > end {
        return Err(VolasError::Index(format!("{what} start {start} exceeds end {end}")));
    }
    if end > len {
        return Err(VolasError::Index(format!("{what} end {end} exceeds length {len}")));
    }
    Ok(end - start)
}

/// Validate a single position `pos < len`.
#[doc(hidden)]
#[inline]
pub fn check_pos(pos: usize, len: usize, role: &str) -> Result<()> {
    if pos >= len {
        return Err(VolasError::Index(format!("{role} {pos} out of bounds for length {len}")));
    }
    Ok(())
}

/// Validate an inclusive start cursor `pos <= len`.
#[inline]
pub(crate) fn check_start(pos: usize, len: usize, what: &str) -> Result<()> {
    if pos > len {
        return Err(VolasError::Index(format!("{what} {pos} out of bounds for length {len}")));
    }
    Ok(())
}

/// Validate every position in `positions` is `< len`.
#[inline]
pub(crate) fn check_positions(
    positions: impl IntoIterator<Item = usize>,
    len: usize,
    what: &str,
) -> Result<()> {
    for pos in positions {
        check_pos(pos, len, what)?;
    }
    Ok(())
}

/// Validate every `Some(pos)` in `positions` is `< len`.
#[inline]
pub(crate) fn check_optional_positions(
    positions: impl IntoIterator<Item = Option<usize>>,
    len: usize,
    what: &str,
) -> Result<()> {
    for pos in positions.into_iter().flatten() {
        check_pos(pos, len, what)?;
    }
    Ok(())
}

/// Validate every position in `positions` is `< len` and all positions are distinct.
/// Returns `VolasError::Index` for out-of-range and `VolasError::Value` for duplicates.
pub(crate) fn check_distinct_positions(
    positions: impl IntoIterator<Item = usize>,
    len: usize,
    what: &str,
) -> Result<()> {
    let mut seen = SeededHashSet::default();
    for pos in positions {
        check_pos(pos, len, what)?;
        if !seen.insert(pos) {
            return Err(VolasError::Value(format!("duplicate {what} {pos}")));
        }
    }
    Ok(())
}
