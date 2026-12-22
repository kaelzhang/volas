//! Validation proofs owned by Index. No caller can fabricate labels or an append
//! plan; construction, contiguous derivation and append publish through this owner.
use super::*;
mod growth;
pub(crate) use growth::{AppendMode, AppendPlan, PreparedIndex};
pub use growth::{AppendTail, IndexInput, RangeStep, Replacement, RowPlan};

fn index_reservation_error(error: VolasError, rows: usize, role: &str) -> VolasError {
    match error {
        VolasError::Memory(failure)
            if failure.origin == crate::MemoryRefusalOrigin::Allocator =>
        {
            crate::budget::reservation_error(rows, role)
        }
        other => other,
    }
}

pub(super) struct ValidatedLabels {
    kind: IndexKind,
    order: LabelOrder,
}

impl ValidatedLabels {
    #[inline]
    pub(super) fn range(start: i64, len: usize) -> Result<Self> {
        validate_range(start, len)?;
        Ok(Self { kind: IndexKind::Range { start, len }, order: LabelOrder::ascending(len) })
    }

    /// A checked Column owns valid Rust storage. Its length is bounded by a
    /// real slice/Vec allocation (at most isize::MAX bytes), so positional i64
    /// labels cannot overflow. No independent arbitrary length enters here.
    pub(super) fn extent(extent: crate::column::ColumnExtent) -> Self {
        let len = extent.len();
        Self { kind: IndexKind::Range { start: 0, len }, order: LabelOrder::ascending(len) }
    }

    pub(super) fn into_parts(self) -> (IndexKind, LabelOrder) { (self.kind, self.order) }
}

/// A contiguous part of an opaque, already validated index. Borrowing its storage
/// preserves uniqueness and datetime order without revalidating either history.
pub(super) struct ValidatedSlice<'a> {
    labels: Labels<'a>,
    order: LabelOrder,
}

enum Labels<'a> {
    Range { labels: RangeLabels, unlabelled: bool },
    Int64(&'a [i64]),
    Datetime(&'a [i64]),
    Str(StrCells<'a>),
}

impl IndexKind {
    pub(super) fn range_labels(&self) -> Option<RangeLabels> {
        match self {
            Self::Range { start, len } => Some(RangeLabels::unit(*start, *len)),
            Self::IntRange(range) => Some(*range),
            Self::Int64(_) | Self::Datetime(_, _) | Self::Str(_) => None,
        }
    }
}

impl ValidatedSlice<'_> {
    pub(super) fn len(&self) -> usize {
        match &self.labels {
            Labels::Range { labels, .. } => labels.len(),
            Labels::Int64(v) | Labels::Datetime(v) => v.len(),
            Labels::Str(s) => s.len(),
        }
    }
}

impl Index {
    pub(super) fn validated_slice(&self, start: usize, end: usize) -> ValidatedSlice<'_> {
        let start = start.min(self.len());
        let end = end.max(start).min(self.len());
        let subset_order = |order: LabelOrder| {
            if end - start <= 1 { LabelOrder::EMPTY } else { order
            }
        };
        let (labels, order) = match &self.kind {
            IndexKind::Range { .. } | IndexKind::IntRange(_) => {
                let labels = self.range_labels().unwrap().slice(start, end);
                let unlabelled = start == 0 && self.is_unlabelled();
                (Labels::Range { labels, unlabelled }, labels.order())
            }
            IndexKind::Int64(v) => {
                let labels = &v[start..end];
                let order = if self.order.increasing || self.order.decreasing || (start == 0 && end == self.len()) { self.order } else { LabelOrder::of(labels) };
                (Labels::Int64(labels), subset_order(order))
            }
            IndexKind::Datetime(v, _) => (Labels::Datetime(&v[start..end]), LabelOrder::ascending(end - start)),
            IndexKind::Str(v) => {
                let labels = v.cells().range(start..end).expect("the range is clamped to the labels");
                let order = if self.order.increasing || self.order.decreasing || (start == 0 && end == self.len()) { self.order } else { LabelOrder::of(&labels) };
                (Labels::Str(labels), subset_order(order))
            }
        };
        ValidatedSlice { labels, order }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_reservation_context_preserves_other_error_categories() {
        for error in [
            crate::budget::capacity_overflow("label layout"),
            VolasError::Value("invalid range".into()),
            VolasError::quantized_memory_failure(
                "cannot reserve datetime index labels: budget cap",
                crate::MemoryRefusalOrigin::ExplicitCap,
                64,
                64,
                0,
                32,
            ),
            VolasError::quantized_memory_failure(
                "cannot reserve datetime index labels: host cap",
                crate::MemoryRefusalOrigin::HostCap,
                64,
                64,
                0,
                32,
            ),
        ] {
            assert_eq!(index_reservation_error(error.clone(), 2, "datetime index labels"), error);
        }
        let refused = crate::budget::reservation_error(2, "buffer values");
        assert_eq!(
            index_reservation_error(refused, 2, "datetime index labels"),
            VolasError::allocator_failure(2, "datetime index labels"),
        );
    }
}
