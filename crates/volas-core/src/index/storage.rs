//! Label storage capacity and invariants.

use super::*;
use crate::bounds::admit_rows;
use crate::budget::{capacity_overflow, growth_capacity};

impl Index {
    /// Byte footprint of materializing `[start, end)` of this index.
    #[doc(hidden)] #[inline]
    pub fn slice_bytes(&self, start: usize, end: usize) -> u128 {
        match &self.kind {
            IndexKind::Range { .. } | IndexKind::IntRange(_) => 0,
            IndexKind::Int64(_) | IndexKind::Datetime(_, _) => ((end - start) as u128).saturating_mul(8),
            IndexKind::Str(v) => v.slice_bytes(start, end),
        }
    }

    /// Capacity of the backing label allocations held by this index.
    #[doc(hidden)] #[inline]
    pub fn allocated_bytes(&self) -> u128 {
        match &self.kind {
            IndexKind::Range { .. } | IndexKind::IntRange(_) => 0,
            IndexKind::Int64(v) | IndexKind::Datetime(v, _) => v.allocated_bytes(),
            IndexKind::Str(v) => v.allocated_bytes(),
        }
    }

    pub(in crate::index) fn materializes_range_for(&self, explicit_integer: bool) -> bool {
        matches!(&self.kind, IndexKind::IntRange(_))
            || (explicit_integer && matches!(&self.kind, IndexKind::Range { .. }))
    }

    pub(in crate::index) fn string_growth_needs_staging(&self, added: usize, bytes: usize) -> Result<bool> {
        match &self.kind {
            IndexKind::Str(labels) if added != 0 => Ok(!labels.is_growth_prepared(added, bytes, false)),
            _ => Ok(false),
        }
    }

    pub(crate) fn materialized_range_capacity(&self, added: usize) -> Result<usize> {
        let held = self.len();
        let needed = held.checked_add(added).ok_or_else(|| capacity_overflow("integer index labels"))?;
        admit_rows(needed)?;
        Ok(growth_capacity(held, needed).min(crate::MAX_ROWS))
    }
}

/// The range invariant shared by explicit construction and append plans.
#[inline]
pub(super) fn validate_range(start: i64, len: usize) -> Result<()> {
    admit_rows(len)?;
    // an admitted length's last offset is an int64 (`MAX_ROWS < i64::MAX`)
    if len > 0 && start.checked_add((len - 1) as i64).is_none() {
        return Err(range_overflow());
    }
    Ok(())
}

/// Keep allocation and error construction out of positional factories and steps.
#[cold]
#[inline(never)]
pub(super) fn range_overflow() -> VolasError { VolasError::Overflow("range index labels overflow int64".into()) }

pub(super) fn datetime_order_error() -> VolasError {
    VolasError::Value("a DatetimeIndex must be strictly increasing (monotonic, time-sorted); sort the rows by time first".into())
}

pub(super) fn duplicate_label_error(kind: &str) -> VolasError {
    VolasError::Value(format!("cannot use a {kind} column with duplicate labels as an index (label access assumes unique labels)"))
}

/// Reject building an index from a column that carries `volas.NA`: with no
/// missing-label representation for `int64` / `str`, the NA's physical
/// placeholder (`0` / `""`) would become an ordinary, lookup-matchable label.
pub(super) fn require_no_missing_labels(col: &Column, kind: &str) -> Result<()> {
    if col.null_count() > 0 {
        return Err(VolasError::Value(format!(
            "cannot use a {kind} column containing volas.NA as an index (a missing \
             label has no {kind} representation); drop or fill the NA rows first"
        )));
    }
    Ok(())
}

/// The first label `k` unlabelled rows take after the integer labels `labels`
/// (`last + 1`, or 0 after none), with checked arithmetic over the continued labels
/// `next ..= next + k - 1`. Whether one of them is already held is the frame's rule
/// over the rows it retains ([`Index::continuation_clash`]). No rows (`k == 0`) take
/// no label.
pub(super) fn continuation(labels: &[i64], k: usize) -> Result<i64> {
    continuation_from(labels.last().copied(), k)
}

pub(super) fn continuation_from(last: Option<i64>, k: usize) -> Result<i64> {
    let overflow = || {
        VolasError::Overflow(format!(
            "cannot continue the integer index past {} with {k} unlabelled rows",
            last.unwrap_or(0)
        ))
    };
    let next = match last {
        Some(last) if k > 0 => last.checked_add(1).ok_or_else(overflow)?,
        Some(last) => return Ok(last), // no rows: nothing continues
        None => 0,
    };
    let Some(span) = k.checked_sub(1) else { return Ok(next);
    };
    i64::try_from(span).ok().and_then(|s| next.checked_add(s)).ok_or_else(overflow)?;
    Ok(next)
}
