//! Checked position and range validation shared by fallible
//! `volas-core` APIs so bad caller indices return `VolasError` instead of panicking.

use crate::{Result, VolasError};

/// The most rows a frame (and the index it shares with its series) holds: every row of
/// its widest representation — an 8-byte value or label per row — fits one allocation
/// of at most `isize::MAX` bytes, the bound Rust and NumPy put on an array. Stored
/// columns and labels never exceed it; a row count that arrives without storage (a
/// range index, a zero-column batch, an append of unlabelled rows) is admitted against
/// it ([`admit_rows`]) before anything is sized by it.
pub const MAX_ROWS: usize = isize::MAX as usize / std::mem::size_of::<i64>();

/// The row-capacity rule: `rows` is a height a frame can have, or a `Value` error.
#[inline]
pub fn admit_rows(rows: usize) -> Result<()> {
    if rows > MAX_ROWS {
        return Err(row_capacity_error(rows));
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn row_capacity_error(rows: usize) -> VolasError {
    VolasError::Value(format!("a frame holds at most {MAX_ROWS} rows, not {rows}"))
}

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
