//! Label storage capacity and invariants.

use super::*;
use crate::column::capacity::{
    buffer_growth_layout, resident_buffer, string_growth_layout, visit_string_allocations,
    ResidentAllocation,
};
use crate::datetime::NAT;
use crate::materialization::{capacity_overflow, growth_capacity};

impl Index {
    /// Byte footprint of materializing `[start, end)` of this index.
    #[doc(hidden)] #[inline]
    pub fn slice_bytes(&self, start: usize, end: usize) -> u128 {
        self.slice_buffer_kind(start, end).bytes()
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

    pub(crate) fn visit_resident_allocations(&self, mut visit: impl FnMut(ResidentAllocation, u128)) {
        match &self.kind {
            IndexKind::Range { .. } | IndexKind::IntRange(_) => (),
            IndexKind::Int64(buffer) | IndexKind::Datetime(buffer, _) => {
                let (id, bytes) = resident_buffer(buffer);
                visit(id, bytes);
            }
            IndexKind::Str(buffer) => visit_string_allocations(buffer, visit),
        }
    }

    pub(in crate::index) fn materializes_range_for(&self, explicit_integer: bool) -> bool {
        matches!(&self.kind, IndexKind::IntRange(_))
            || (explicit_integer && matches!(&self.kind, IndexKind::Range { .. }))
    }

    pub(in crate::index) fn string_growth_needs_staging(&self, added: usize, bytes: usize) -> Result<bool> {
        match &self.kind {
            IndexKind::Str(labels) if added != 0 => Ok(labels.growth_bytes(added, bytes, false)? != 0),
            _ => Ok(false),
        }
    }

    pub(crate) fn materialized_range_capacity(&self, added: usize) -> Result<usize> {
        let held = self.len();
        let needed = held.checked_add(added).ok_or_else(|| capacity_overflow("integer index labels"))?;
        admit_rows(needed)?;
        Ok(growth_capacity(held, needed))
    }

    /// Capacity after appending `added` labels and `str_bytes` of UTF-8 payload.
    /// A last-row replacement keeps its index label. A positional range stays
    /// implicit when extended by unlabelled rows.
    #[doc(hidden)]
    pub fn allocated_bytes_after_growth(
        &self,
        added: usize,
        str_bytes: usize,
        replaces: bool,
    ) -> Result<u128> {
        if replaces && added == 0 {
            return Ok(self.allocated_bytes());
        }
        let mut total = 0;
        let staged = self.string_growth_needs_staging(added, str_bytes)?;
        self.visit_growth_layout(added, str_bytes, false, staged, |_, current, grown| {
            total += if grown == 0 { current } else { grown };
        })?;
        Ok(total)
    }

    pub(crate) fn visit_frame_growth(
        &self,
        incoming: &Index,
        added: usize,
        replaces: bool,
        shared_index: bool,
        visit: impl FnMut(ResidentAllocation, u128, u128),
    ) -> Result<()> {
        let explicit_integer = match &incoming.kind {
            IndexKind::Int64(_) | IndexKind::IntRange(_) => true,
            IndexKind::Range { .. } => !incoming.is_unlabelled(),
            _ => false,
        };
        let materializes_range = !(replaces && added == 0)
            && self.materializes_range_for(explicit_integer);
        let bytes = match &incoming.kind {
            IndexKind::Str(labels) if added != 0 => {
                labels.slice_payload_bytes(usize::from(replaces), incoming.len())
            }
            _ => 0,
        };
        let bytes = usize::try_from(bytes)
            .map_err(|_| crate::materialization::capacity_overflow("index growth"))?;
        let staged = shared_index || self.string_growth_needs_staging(added, bytes)?;
        self.visit_growth_layout(added, bytes, materializes_range, staged, visit)
    }

    /// Peak backing capacity while growing the existing index kind.
    #[doc(hidden)]
    pub fn growth_peak_bytes(&self, added: usize, str_bytes: usize) -> Result<u128> {
        let mut total = 0;
        let staged = self.string_growth_needs_staging(added, str_bytes)?;
        self.visit_growth_layout(added, str_bytes, false, staged, |_, current, grown| {
            total += current + grown;
        })?;
        Ok(total)
    }

    pub(crate) fn visit_growth_layout(
        &self,
        added: usize,
        str_bytes: usize,
        materializes_range: bool,
        cloned: bool,
        mut visit: impl FnMut(ResidentAllocation, u128, u128),
    ) -> Result<()> {
        if added == 0 && !materializes_range {
            self.visit_resident_allocations(|id, bytes| visit(id, bytes, 0));
            return Ok(());
        }
        match &self.kind {
            IndexKind::Range { .. } if !materializes_range => (),
            IndexKind::Range { .. } | IndexKind::IntRange(_) => {
                let bytes = self.materialized_range_capacity(added)? as u128 * size_of::<i64>() as u128;
                let empty = ResidentAllocation::Values(crate::buffer::BufferAllocation::RustVec(0));
                visit(empty, 0, bytes);
            }
            IndexKind::Int64(buffer) | IndexKind::Datetime(buffer, _) => {
                let (id, current, grown) = buffer_growth_layout(buffer, buffer.len(), added, cloned)?;
                visit(id, current, grown);
            }
            IndexKind::Str(buffer) => {
                // The label at a replaced row is retained, so only the tail is written.
                for (id, current, grown) in string_growth_layout(buffer, added, str_bytes, false, cloned)? {
                    visit(id, current, grown);
                }
            }
        }
        Ok(())
    }
}

/// The single label-invariant owner, used by every explicit constructor.
pub(super) fn validate_labels(kind: &IndexKind, budget: &crate::MemoryBudget) -> Result<LabelOrder> {
    match kind {
        IndexKind::Datetime(labels, _) => {
            if labels.first() == Some(&NAT) || labels.windows(2).any(|w| w[1] == NAT || w[0] >= w[1]) {
                return invalid_datetime_labels(labels, budget);
            }
            Ok(LabelOrder::ascending(labels.len()))
        }
        IndexKind::Int64(labels) => require_unique_labels(labels.as_slice(), "int64", budget),
        IndexKind::IntRange(labels) => Ok(labels.order()),
        IndexKind::Str(labels) => require_unique_labels(&labels.cells(), "str", budget),
        IndexKind::Range { start, len } => {
            validate_range(*start, *len)?;
            Ok(LabelOrder::ascending(*len))
        }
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

/// Detailed failures stay off the valid, single-pass datetime construction path.
#[cold]
#[inline(never)]
fn invalid_datetime_labels(labels: &[i64], budget: &crate::MemoryBudget) -> Result<LabelOrder> {
    if labels.contains(&NAT) {
        return Err(VolasError::Value(
            "a DatetimeIndex must be without NaT; drop or fill the missing index timestamps first".into()));
    }
    require_unique_labels(labels, "datetime", budget)?;
    Err(datetime_order_error())
}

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

/// Label access assumes unique labels (a duplicate-label
/// index makes `.loc[label]` ill-defined (one row or many?), so it is rejected
/// at creation — the same creation-time guard as the NA-label rule above.
fn require_unique_labels<R: LabelRun + ?Sized>(labels: &R, kind: &str,
    budget: &crate::MemoryBudget,
) -> Result<LabelOrder> {
    if labels.strictly(true) {
        // The same pass proves uniqueness and order for an increasing index.
        return Ok(LabelOrder { increasing: true, decreasing: labels.count() <= 1 });
    }
    unique_unordered_labels_in_budget(labels, kind, budget)
}

#[cfg(test)]
pub(super) fn unique_unordered_labels<R: LabelRun + ?Sized>(labels: &R, kind: &str) -> Result<LabelOrder> {
    unique_unordered_labels_in_budget(labels, kind, &crate::MemoryBudget::host_default())
}

/// Strictly decreasing labels also prove uniqueness without a set. Only
/// unordered labels need hashing, admitted against `budget` and reserved
/// fallibly in progressive chunks so early duplicates avoid full preallocation.
#[cold]
#[inline(never)]
fn unique_unordered_labels_in_budget<R: LabelRun + ?Sized>(
    labels: &R,
    kind: &str,
    budget: &crate::MemoryBudget,
) -> Result<LabelOrder> {
    if labels.strictly(false) {
        return Ok(LabelOrder { increasing: labels.count() <= 1, decreasing: true });
    }
    let total = labels.count();
    let bytes = crate::materialization::hashtable_bytes(total, size_of::<&R::Label>());
    budget.check_transient(total, bytes, "index label uniqueness table")?;
    let mut seen = crate::SeededHashSet::default();
    crate::grow_hashset_in_budget(budget, &mut seen, total, "index label uniqueness table")?;
    for i in 0..total {
        let label = labels.at(i);
        if seen.len() == seen.capacity() {
            crate::grow_hashset_in_budget(
                budget,
                &mut seen, total, "index label uniqueness table",
            )?;
        }
        if !seen.insert(label) {
            return Err(duplicate_label_error(kind));
        }
    }
    Ok(LabelOrder::NONE)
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
