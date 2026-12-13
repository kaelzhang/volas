//! Validation proofs owned by Index. No caller can fabricate labels or an append
//! plan; construction, contiguous derivation and append publish through this owner.
use super::*;
use crate::BufferKind;

pub(super) struct ValidatedLabels {
    kind: IndexKind,
    order: LabelOrder,
}

impl ValidatedLabels {
    pub(super) fn check_in_budget(kind: IndexKind, budget: &crate::MemoryBudget) -> Result<Self> {
        let order = validate_labels(&kind, budget)?;
        Ok(Self { kind, order })
    }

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
    Range { labels: RangeLabels, positional: bool, unlabelled: bool },
    Int64(&'a [i64]),
    Datetime(&'a [i64], &'a Tz),
    Str(StrCells<'a>),
}

/// Label source and exact storage for a validated selection.
pub(crate) struct IndexTakeLayout<'a> {
    name: &'a Option<String>,
    rows: usize,
    labels: IndexLabels<'a>,
    str_payload: u128,
}

pub(super) enum IndexLabels<'a> {
    Range(RangeLabels),
    Int64(&'a [i64]),
    Datetime(&'a [i64], &'a Tz),
    Str(&'a StrBuffer),
}

impl IndexKind {
    pub(super) fn labels(&self) -> IndexLabels<'_> {
        match self {
            Self::Range { start, len } => IndexLabels::Range(RangeLabels::unit(*start, *len)),
            Self::IntRange(range) => IndexLabels::Range(*range),
            Self::Int64(values) => IndexLabels::Int64(values.as_slice()),
            Self::Datetime(values, tz) => IndexLabels::Datetime(values.as_slice(), tz),
            Self::Str(values) => IndexLabels::Str(values),
        }
    }

    pub(super) fn range_labels(&self) -> Option<RangeLabels> {
        match self.labels() {
            IndexLabels::Range(range) => Some(range),
            _ => None,
        }
    }
}

impl IndexTakeLayout<'_> {
    pub(crate) fn buffer_kind(&self) -> BufferKind {
        let rows = self.rows.saturating_add(usize::from(matches!(&self.labels, IndexLabels::Str(_))));
        BufferKind::IndexStorage {
            rows,
            spare_rows: 0,
            elem_bytes: size_of::<i64>(),
            str_payload: self.str_payload,
            str_spare: 0,
        }
    }
}

impl ValidatedSlice<'_> {
    fn len(&self) -> usize {
        match &self.labels {
            Labels::Range { labels, .. } => labels.len(),
            Labels::Int64(v) | Labels::Datetime(v, _) => v.len(),
            Labels::Str(v) => v.len(),
        }
    }

    pub(super) fn to_index_in_budget(
        &self,
        name: Option<String>,
        budget: &mut crate::MemoryBudget,
    ) -> Result<Index> {
        let (plan, slot) = crate::MaterializationPlan::single(
            self.role(),
            self.len(),
            self.buffer_kind(),
        );
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        let out = self.to_index_admitted(name, &mut admitted, slot)?;
        admitted.finish();
        scope.commit();
        Ok(out)
    }

    pub(super) fn role(&self) -> &'static str {
        match &self.labels {
            Labels::Datetime(_, _) => "datetime index labels",
            Labels::Str(_) => "string index labels",
            Labels::Range { .. } | Labels::Int64(_) => "integer index labels",
        }
    }

    pub(super) fn buffer_kind(&self) -> crate::BufferKind {
        match &self.labels {
            Labels::Range { .. } => crate::BufferKind::IndexStorage {
                rows: 0,
                spare_rows: 0,
                elem_bytes: 0,
                str_payload: 0,
                str_spare: 0,
            },
            Labels::Int64(v) | Labels::Datetime(v, _) => crate::BufferKind::IndexStorage {
                rows: v.len(),
                spare_rows: 0,
                elem_bytes: std::mem::size_of::<i64>(),
                str_payload: 0,
                str_spare: 0,
            },
            Labels::Str(v) => crate::BufferKind::IndexStorage {
                rows: v.len().saturating_add(1),
                spare_rows: 0,
                elem_bytes: std::mem::size_of::<i64>(),
                str_payload: v.byte_len() as u128,
                str_spare: 0,
            },
        }
    }

    pub(super) fn to_index_admitted(
        &self,
        name: Option<String>,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Index> {
        let kind = match &self.labels {
            Labels::Range { labels, positional: true, .. } => {
                let (start, _, len) = labels.parts();
                IndexKind::Range { start, len }
            }
            Labels::Range { labels, positional: false, .. } => IndexKind::IntRange(*labels),
            Labels::Int64(v) => {
                let mut out = admitted.alloc_vec::<i64>(slot, v.len())?;
                out.extend_from_slice(v);
                IndexKind::Int64(out.into())
            }
            Labels::Datetime(v, tz) => {
                let mut out = admitted.alloc_vec::<i64>(slot, v.len())?;
                out.extend_from_slice(v);
                IndexKind::Datetime(out.into(), (*tz).clone())
            }
            Labels::Str(v) => {
                let mut builder = admitted.alloc_str_builder(slot, v.len(), 0, v.byte_len(), 0)?;
                for cell in v.iter() {
                    builder.push(cell);
                }
                IndexKind::Str(builder.finish())
            }
        };
        Ok(Index::from_validated(name, ValidatedLabels { kind, order: self.order }))
    }
}

#[doc(hidden)]
#[derive(Clone, Copy)]
pub enum AppendMode {
    Extend,
    Rows { from: usize, shown: usize },
    NewRows,
}

/// Kind admission borrows its exact target until routing consumes it. Conversion
/// of incoming values does not change these source labels.
#[doc(hidden)]
pub struct IndexInput<'target, 'rows> {
    target: &'target Index,
    rows: &'rows Index,
}
/// Checked positional continuation, consumed only by the frame's append owner.
#[doc(hidden)]
pub struct RangeStep { len: usize, added: usize }
#[doc(hidden)]
pub struct Replacement { _private: () }

/// The minimal proof for a row operation: replacements have no appended labels
/// or capacity work. Only a genuine appended tail needs the general plan.
#[doc(hidden)]
pub enum RowPlan<'a> {
    Range(RangeStep),
    Replacement(Replacement),
    Append(AppendTail<'a>),
}
/// A general row tail, sealed by Index's row router. A replacement carried by
/// this type always has appended rows; zero-growth replacements use their own
/// proof. Other modules cannot wrap an arbitrary generic Index plan as a tail.
#[doc(hidden)]
#[repr(transparent)]
pub struct AppendTail<'a> { plan: AppendPlan<'a> }
impl<'a> AppendTail<'a> {
    #[inline]
    pub(crate) fn as_plan(&self) -> &AppendPlan<'a> { &self.plan }
    #[inline]
    pub(crate) fn into_plan(self) -> AppendPlan<'a> { self.plan }
}

/// Prepared index storage held between prepare and commit so a failed or dropped
/// append never converts a `Range`/`IntRange` in place.
pub(crate) enum PreparedIndex {
    InPlace,
    Materialized(Vec<i64>),
}

impl RowPlan<'_> {
    #[doc(hidden)]
    pub fn appended(&self) -> usize { match self { Self::Range(s) => s.added, Self::Replacement(_) => 0, Self::Append(p) => p.plan.appended() } }
    #[doc(hidden)]
    pub fn replaces(&self) -> bool { match self { Self::Replacement(_) => true, Self::Append(p) => p.plan.replaces(), _ => false } }
    #[doc(hidden)]
    pub fn compact_from(&self) -> usize {
        match self {
            Self::Append(p) => p.plan.compact_from(),
            _ => 0,
        }
    }
}
impl<'rows> IndexInput<'_, 'rows> {
    pub(crate) fn range_step(&self) -> Result<Option<RangeStep>> {
        let (IndexKind::Range { start, len }, IndexKind::Range { start: 0, len: added }) = (&self.target.kind, &self.rows.kind) else { return Ok(None); };
        // admitted lengths: their sum cannot wrap
        let total = len + added;
        validate_range(*start, total)?;
        Ok(Some(RangeStep { len: total, added: *added }))
    }

    #[inline]
    pub(super) fn same_last(&self) -> bool {
        if self.rows.is_unlabelled() || self.target.is_empty() || self.rows.is_empty() { return false; }
        self.target.same_label(self.target.len() - 1, self.rows, 0)
    }

    #[doc(hidden)]
    pub fn row_plan(self, from: usize, shown: usize) -> Result<RowPlan<'rows>> {
        if let Some(step) = self.range_step()? { return Ok(RowPlan::Range(step)); }
        if self.rows.len() == 1 {
            let replaces = self.same_last();
            if replaces { return Ok(RowPlan::Replacement(Replacement { _private: () })); }
            return self.target.plan_routed(self.rows, AppendMode::Rows { from, shown }, false).map(|plan| RowPlan::Append(AppendTail { plan }));
        }
        self.target.plan_compatible(self.rows, AppendMode::Rows { from, shown }).map(|plan| RowPlan::Append(AppendTail { plan }))
    }

    pub(crate) fn plan(self, mode: AppendMode) -> Result<AppendPlan<'rows>> {
        self.target.plan_compatible(self.rows, mode)
    }
}

/// Proof that the appended portion is disjoint from all retained labels. Only
/// this module constructs one. Frame admission holds it until its single commit;
/// it never re-routes or rechecks individual labels after writing values.
#[doc(hidden)]
pub struct AppendPlan<'a> {
    labels: ValidatedSlice<'a>,
    replaces: bool,
    compact: usize,
    next: Option<i64>,
}

impl AppendPlan<'_> {
    pub(crate) fn replaces(&self) -> bool { self.replaces }
    pub(crate) fn appended(&self) -> usize { self.labels.len()
    }
    pub(crate) fn compact_from(&self) -> usize {
        self.compact
    }
}

impl Index {
    pub(crate) fn apply_range_step(&mut self, step: RangeStep) {
        let IndexKind::Range { len, .. } = &mut self.kind else { unreachable!("range admission binds the target kind") }; // LCOV_EXCL_LINE
        *len = step.len;
        self.order = LabelOrder::ascending(step.len);
    }

    /// Exact [`crate::BufferKind`] for slicing `[start, end)` of this index.
    #[inline]
    #[doc(hidden)]
    pub fn slice_buffer_kind(&self, start: usize, end: usize) -> crate::BufferKind {
        let start = start.min(self.len());
        let end = end.max(start).min(self.len());
        match &self.kind {
            IndexKind::Range { .. } | IndexKind::IntRange(_) => crate::BufferKind::IndexStorage {
                rows: 0,
                spare_rows: 0,
                elem_bytes: 0,
                str_payload: 0,
                str_spare: 0,
            },
            IndexKind::Int64(_) | IndexKind::Datetime(_, _) => crate::BufferKind::IndexStorage {
                rows: end - start,
                spare_rows: 0,
                elem_bytes: std::mem::size_of::<i64>(),
                str_payload: 0,
                str_spare: 0,
            },
            IndexKind::Str(v) => crate::BufferKind::IndexStorage {
                rows: (end - start).saturating_add(1),
                spare_rows: 0,
                elem_bytes: std::mem::size_of::<i64>(),
                str_payload: v.slice_payload_bytes(start, end),
                str_spare: 0,
            },
        }
    }

    /// Fallible `[start, end)` slice redeemed from `admitted` under `slot`.
    #[doc(hidden)]
    pub fn try_slice_admitted(
        &self,
        start: usize,
        end: usize,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Index> {
        self.validated_slice(start, end)
            .to_index_admitted(self.name.clone(), admitted, slot)
    }

    /// Fallible `[start, end)` slice admitted against `budget`.
    #[doc(hidden)]
    pub fn try_slice_in_budget(
        &self,
        start: usize,
        end: usize,
        budget: &mut crate::MemoryBudget,
    ) -> Result<Index> {
        self.validated_slice(start, end)
            .to_index_in_budget(self.name.clone(), budget)
    }

    /// Fallible `[start, end)` slice admitted against host physical memory.
    #[doc(hidden)]
    pub fn try_slice(&self, start: usize, end: usize) -> Result<Index> {
        self.try_slice_in_budget(start, end, &mut crate::MemoryBudget::host_default())
    }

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
                let positional = matches!(&self.kind, IndexKind::Range { .. });
                let unlabelled = start == 0 && self.is_unlabelled();
                (Labels::Range { labels, positional, unlabelled }, labels.order())
            }
            IndexKind::Int64(v) => {
                let labels = &v[start..end];
                let order = if self.order.increasing || self.order.decreasing || (start == 0 && end == self.len()) { self.order } else { LabelOrder::of(labels) };
                (Labels::Int64(labels), subset_order(order))
            }
            IndexKind::Datetime(v, tz) => (Labels::Datetime(&v[start..end], tz), LabelOrder::ascending(end - start)),
            IndexKind::Str(v) => {
                let labels = v.cells().range(start..end).expect("the range is clamped to the labels");
                let order = if self.order.increasing || self.order.decreasing || (start == 0 && end == self.len()) { self.order } else { LabelOrder::of(&labels) };
                (Labels::Str(labels), subset_order(order))
            }
        };
        ValidatedSlice { labels, order }
    }

    #[doc(hidden)]
    pub fn plan_append<'a>(&self, other: &'a Index, mode: AppendMode) -> Result<AppendPlan<'a>> {
        self.admit_input(other)?.plan(mode)
    }

    #[doc(hidden)]
    pub fn admit_input<'t, 'r>(&'t self, other: &'r Index) -> Result<IndexInput<'t, 'r>> {
        self.check_append(other)?;
        Ok(IndexInput { target: self, rows: other })
    }

    fn plan_compatible<'a>(&self, other: &'a Index, mode: AppendMode) -> Result<AppendPlan<'a>> {
        let replaces = matches!(mode, AppendMode::Rows { .. }) && !other.is_unlabelled()
            && !self.is_empty() && !other.is_empty() && self.same_label(self.len() - 1, other, 0);
        self.plan_routed(other, mode, replaces)
    }

    pub(super) fn continuation_clash(&self, k: usize, rows: std::ops::Range<usize>) -> Option<i64> {
        if self.order.increasing || k == 0 {
            return None;
        }
        match &self.kind {
            IndexKind::Int64(labels) => {
                let next = continuation(labels, k).ok()?;
                let end = next + (k - 1) as i64;
                labels.get(rows)?.iter().find(|&&l| l >= next && l <= end).copied()
            }
            IndexKind::IntRange(labels) => {
                let next = continuation_from(labels.last(), k).ok()?;
                if rows.start > rows.end || rows.end > labels.len() { return None; }
                labels.slice(rows.start, rows.end).first_overlap(RangeLabels::unit(next, k))
            }
            _ => None,
        }
    }

    fn plan_routed<'a>(&self, other: &'a Index, mode: AppendMode, replaces: bool) -> Result<AppendPlan<'a>> {
        let (from, shown) = match mode {
            AppendMode::Rows { from, shown } => (from, shown),
            _ => (0, 0),
        };
        // Checked datetime sources already prove their internal order. Every
        // append mode shares the one cross-boundary comparison below.
        if matches!(mode, AppendMode::NewRows) && !matches!(&other.kind, IndexKind::Datetime(..)) {
            self.check_new_rows(other)?;
        }
        let labels = other.validated_slice(usize::from(replaces), other.len());
        let mut plan = AppendPlan { labels, replaces, compact: 0, next: None };
        let added = plan.appended();
        let mut compact = 0;
        // The rows after the append are a height a frame can have (both counts are
        // admitted ones, so the sum cannot wrap): a range's are unbacked, an integer
        // index's are materialized as labels.
        admit_rows(self.len() + added)?;
        match &plan.labels.labels {
            Labels::Range { labels, unlabelled: true, .. } => {
                let len = labels.len();
                match &self.kind {
                    IndexKind::Range { start, len: held } => {
                        // The same range invariant as explicit construction.
                        validate_range(*start, held + len)?;
                        if len > 0 { plan.next = Some((*start as i128 + *held as i128) as i64); }
                    }
                    IndexKind::Int64(_) | IndexKind::IntRange(_) => {
                        let last = match &self.kind {
                            IndexKind::Int64(v) => v.last().copied(),
                            IndexKind::IntRange(labels) => labels.last(),
                            _ => unreachable!("integer kind admitted"), // LCOV_EXCL_LINE
                        };
                        plan.next = Some(continuation_from(last, len)?);
                        if let Some(dup) = self.continuation_clash(len, from..self.len()) {
                            return Err(if matches!(mode, AppendMode::Extend) { duplicate_label_error("int64") }
                                else { VolasError::Value(format!("cannot append unlabelled rows: the next label {dup} is already in the index (label the rows explicitly)")) });
                        }
                        if from > 0 && self.continuation_clash(len, 0..from).is_some() { compact = from; }
                    }
                    _ => unreachable!("kind admitted"), // LCOV_EXCL_LINE
                }
            }
            Labels::Datetime(v, _) => {
                if let (IndexKind::Datetime(held, _), Some(first)) = (&self.kind, v.first()) {
                    if let Some(last) = held.last().filter(|&last| last >= first) {
                        return Err(match mode {
                            AppendMode::Extend => datetime_order_error(),
                            AppendMode::NewRows => VolasError::Value(format!("cannot start a new row labelled {first}: it does not follow the last row (labelled {last})")),
                            AppendMode::Rows { .. } => VolasError::Value(format!("cannot append a row labelled {first}: a datetime index only increases (only the last row can be replaced)")),
                        });
                    }
                }
            }
            Labels::Int64(v) => {
                for &label in *v { note_overlap(self.find_integer(label), &mut compact, from, shown, mode, "int64", || label.to_string())?; }
            }
            Labels::Range { labels, .. } => {
                let (dropped, retained) = self.range_overlaps(*labels, from);
                if dropped { compact = from; }
                if let Some((position, label)) = retained {
                    note_overlap(Some(position), &mut compact, from, shown, mode, "int64", || label.to_string())?;
                }
            }
            Labels::Str(v) => {
                let IndexKind::Str(held) = &self.kind else { unreachable!() }; // LCOV_EXCL_LINE
                for label in v.iter() { note_overlap(self.order.find(&held.cells(), label), &mut compact, from, shown, mode, "str", || format!("{label:?}"))?; }
            }
        }
        plan.compact = if replaces { compact.min(self.len() - 1) } else { compact };
        Ok(plan)
    }

    fn find_integer(&self, label: i64) -> Option<usize> {
        match &self.kind {
            IndexKind::Range { start, len } => usize::try_from(label as i128 - *start as i128).ok().filter(|i| i < len),
            IndexKind::IntRange(labels) => labels.position(label),
            IndexKind::Int64(v) => self.order.find(v.as_slice(), &label),
            _ => unreachable!("integer kind admission precedes label routing"), // LCOV_EXCL_LINE
        }
    }

    /// The discarded prefix may need compaction. Among retained matches, the
    /// incoming range's first match determines the same error as row routing.
    fn range_overlaps(&self, incoming: RangeLabels, from: usize) -> (bool, Option<(usize, i64)>) {
        if let Some(held) = self.range_labels() {
            let dropped = incoming.first_overlap(held.slice(0, from)).is_some();
            let retained = incoming.first_overlap(held.slice(from, held.len()))
                .map(|label| (held.position(label).unwrap(), label));
            return (dropped, retained);
        }
        let IndexKind::Int64(held) = &self.kind else { unreachable!("integer kind admitted") }; // LCOV_EXCL_LINE
        // A one-row append can use the stored index order directly.
        if incoming.len() == 1 {
            let label = incoming.at(0);
            let position = self.order.find(held.as_slice(), &label);
            return (position.is_some_and(|i| i < from), position.filter(|&i| i >= from).map(|i| (i, label)));
        }
        let Some(last) = incoming.last() else { return (false, None);
        };
        let (lo, hi) = (incoming.at(0).min(last), incoming.at(0).max(last));
        let (begin, end) = if self.order.increasing {
            (held.partition_point(|&label| label < lo), held.partition_point(|&label| label <= hi))
        } else if self.order.decreasing {
            (held.partition_point(|&label| label > hi), held.partition_point(|&label| label >= lo))
        } else {
            (0, held.len())
        };
        let from = from.clamp(begin, end);
        let dropped = held[begin..from].iter().any(|&label| incoming.position(label).is_some());
        let retained = held[from..end].iter().enumerate().filter_map(|(i, &label)| {
            incoming.position(label).map(|rank| (rank, (from + i, label)))
        }).min_by_key(|&(rank, _)| rank).map(|(_, hit)| hit);
        (dropped, retained)
    }

    #[inline]
    fn same_label(&self, at: usize, other: &Index, row: usize) -> bool {
        match (&self.kind, &other.kind) {
            (IndexKind::Str(a), IndexKind::Str(b)) => a.get(at) == b.get(row),
            (IndexKind::Datetime(a, _), IndexKind::Datetime(b, _)) | (IndexKind::Int64(a), IndexKind::Int64(b)) => a[at] == b[row],
            (IndexKind::Range { start: a, .. }, IndexKind::Range { start: b, .. }) => {
                *a as i128 + at as i128 == *b as i128 + row as i128
            }
            (IndexKind::Range { start, .. }, IndexKind::Int64(b)) => {
                *start as i128 + at as i128 == b[row] as i128
            }
            (IndexKind::Int64(a), IndexKind::Range { start, .. }) => {
                a[at] as i128 == *start as i128 + row as i128
            }
            (IndexKind::IntRange(_), _) | (_, IndexKind::IntRange(_)) => {
                self.label_at(at) == other.label_at(row)
            }
            _ => false,
        }
    }

    fn check_new_rows(&self, other: &Index) -> Result<()> {
        let mut previous = self.len().checked_sub(1).map(|i| self.label_at(i));
        // Two labels prove the direction of any arithmetic range. Check the
        // cross-boundary and first internal pair using the usual error owner.
        let check = if other.range_labels().is_some() { other.len().min(2) } else { other.len() };
        for k in 0..check {
            let label = other.label_at(k);
            if let Some(p) = &previous {
                if !matches!((p, &label), (Label::I64(a), Label::I64(b)) if a < b) {
                    return Err(VolasError::Value(format!("cannot start a new row labelled {}: it does not follow the last row (labelled {})", label_text(&label), label_text(p))));
                }
            }
            previous = Some(label);
        }
        Ok(())
    }

    #[inline]
    fn materializes_range(&self, plan: &AppendPlan<'_>) -> bool {
        matches!(
            (&self.kind, &plan.labels.labels),
            (IndexKind::Range { .. }, Labels::Int64(_) | Labels::Range { unlabelled: false, .. })
                | (IndexKind::IntRange(_), _)
        )
    }

    #[inline]
    pub(crate) fn append_mutates(&self, plan: &AppendPlan<'_>) -> bool {
        plan.appended() > 0 || self.materializes_range(plan)
    }

    #[inline]
    pub(crate) fn is_growth_prepared(&self, plan: &AppendPlan<'_>) -> bool {
        let added = plan.appended();
        match (&self.kind, &plan.labels.labels) {
            (IndexKind::Range { .. }, Labels::Range { unlabelled: true, .. }) => true,
            (IndexKind::Datetime(a, _), Labels::Datetime(_, _))
            | (IndexKind::Int64(a), Labels::Int64(_))
            | (IndexKind::Int64(a), Labels::Range { .. }) => {
                added == 0 || a.is_reserved_from(a.len(), added)
            }
            (IndexKind::Str(a), Labels::Str(b)) => {
                added == 0 || a.is_growth_prepared(added, b.byte_len(), false)
            }
            (IndexKind::Range { .. } | IndexKind::IntRange(_), _) => false,
            _ => unreachable!("kind admitted"), // LCOV_EXCL_LINE
        }
    }

    pub(crate) fn growth_role(&self) -> &'static str {
        match &self.kind {
            IndexKind::Datetime(_, _) => "datetime index labels",
            IndexKind::Str(_) => "string index labels",
            IndexKind::Range { .. } | IndexKind::IntRange(_) | IndexKind::Int64(_) => {
                "integer index labels"
            }
        }
    }

    pub(crate) fn growth_count(&self, plan: &AppendPlan<'_>) -> usize {
        let added = plan.appended();
        if self.materializes_range(plan) {
            let held = self.len();
            crate::materialization::growth_capacity(held, held + added)
        } else {
            self.len().saturating_add(added)
        }
    }

    pub(crate) fn growth_bytes(&self, plan: &AppendPlan<'_>) -> Result<u128> {
        let added = plan.appended();
        match (&self.kind, &plan.labels.labels) {
            (IndexKind::Range { .. }, Labels::Range { unlabelled: true, .. }) => Ok(0),
            (IndexKind::Datetime(a, _), Labels::Datetime(_, _))
            | (IndexKind::Int64(a), Labels::Int64(_))
            | (IndexKind::Int64(a), Labels::Range { .. }) => {
                if added == 0 { Ok(0) } else { a.growth_bytes(a.len(), added) }
            }
            (IndexKind::Str(a), Labels::Str(b)) => {
                if added == 0 { Ok(0) } else { a.growth_bytes(added, b.byte_len(), false) }
            }
            (IndexKind::Range { .. } | IndexKind::IntRange(_), _) => {
                let held = self.len();
                let cap = crate::materialization::growth_capacity(held, held + added);
                Ok((cap as u128).saturating_mul(std::mem::size_of::<i64>() as u128))
            }
            _ => unreachable!("kind admitted"), // LCOV_EXCL_LINE
        }
    }

    /// Fallibly admit and reserve every buffer [`commit_append`](Self::commit_append)
    /// will grow, without mutating labels, kind or order.
    pub(crate) fn prepare_append(&mut self, plan: &AppendPlan<'_>) -> Result<PreparedIndex> {
        let bytes = self.growth_bytes(plan)?;
        let mut budget = crate::MemoryBudget::host_default();
        let (mat, slot) = crate::MaterializationPlan::single(
            self.growth_role(),
            self.growth_count(plan),
            crate::BufferKind::Overhead { bytes },
        );
        let mut scope = budget.scope();
        let mut admitted = mat.admit(&mut scope)?;
        let out = self.prepare_append_admitted(plan, &mut admitted, slot)?;
        admitted.finish();
        scope.commit();
        Ok(out)
    }

    /// Fallibly reserve index label buffers against an already-admitted [`crate::AdmittedPlan`].
    pub(crate) fn prepare_append_admitted(
        &mut self,
        plan: &AppendPlan<'_>,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<PreparedIndex> {
        let added = plan.appended();
        match (&mut self.kind, &plan.labels.labels) {
            (IndexKind::Range { .. }, Labels::Range { unlabelled: true, .. }) => Ok(PreparedIndex::InPlace),
            (IndexKind::Datetime(a, _), Labels::Datetime(_, _)) => {
                if added > 0 {
                    a.try_reserve_from_admitted(a.len(), added, admitted, slot)
                        .map_err(|_| {
                            crate::materialization::reservation_error(added, "datetime index labels")
                        })?;
                }
                Ok(PreparedIndex::InPlace)
            }
            (IndexKind::Int64(a), Labels::Int64(_))
            | (IndexKind::Int64(a), Labels::Range { .. }) => {
                if added > 0 {
                    a.try_reserve_from_admitted(a.len(), added, admitted, slot)
                        .map_err(|_| {
                            crate::materialization::reservation_error(added, "integer index labels")
                        })?;
                }
                Ok(PreparedIndex::InPlace)
            }
            (IndexKind::Str(a), Labels::Str(b)) => {
                if added > 0 {
                    a.prepare_growth_admitted(added, b.byte_len(), false, admitted, slot)
                        .map_err(|_| {
                            crate::materialization::reservation_error(added, "string index labels")
                        })?;
                }
                Ok(PreparedIndex::InPlace)
            }
            (IndexKind::Range { .. } | IndexKind::IntRange(_), _) => {
                let held = self.range_labels().unwrap();
                let len = held.len();
                let cap = crate::materialization::growth_capacity(len, len + added);
                let mut values = admitted
                    .alloc_vec::<i64>(slot, cap)
                    .map_err(|_| {
                    crate::materialization::reservation_error(cap, "integer index labels")
                })?;
                values.extend(held.iter());
                Ok(PreparedIndex::Materialized(values))
            }
            _ => unreachable!("kind admitted"), // LCOV_EXCL_LINE
        }
    }

    /// Consume the proof and prepared storage without allocating or failing.
    pub(crate) fn commit_append(&mut self, plan: AppendPlan<'_>, prepared: PreparedIndex) {
        let added = plan.appended();
        let order = self.order;
        match (&mut self.kind, plan.labels.labels) {
            (IndexKind::Range { start, len }, Labels::Range { unlabelled: true, .. }) => {
                if *len == 0 && added > 0 { *start = plan.next.unwrap(); }
                *len += added;
                self.order = LabelOrder { increasing: true, decreasing: *len <= 1 };
            }
            (IndexKind::Datetime(a, _), Labels::Datetime(b, _)) => {
                if !b.is_empty() {
                    a.extend_from_slice(b);
                    self.order = LabelOrder { increasing: true, decreasing: a.len() <= 1 };
                }
            }
            (IndexKind::Int64(a), Labels::Int64(b)) => {
                if !b.is_empty() {
                    let next_order = joined_order(order, a.last(), plan.labels.order, b.first(), a.is_empty(), false);
                    a.extend_from_slice(b);
                    self.order = next_order;
                }
            }
            (IndexKind::Str(a), Labels::Str(b)) => {
                if !b.is_empty() {
                    let next_order = joined_order(order, a.cells().last(), plan.labels.order, b.first(), a.is_empty(), false);
                    a.extend(b.iter());
                    self.order = next_order;
                }
            }
            (IndexKind::Int64(a), Labels::Range { labels, .. }) => {
                if added > 0 {
                    let labels = plan.next.map_or(labels, |next| RangeLabels::unit(next, added));
                    let next_order = joined_order(order, a.last(), labels.order(), Some(&labels.at(0)), a.is_empty(), false);
                    labels.append_prepared(a);
                    self.order = next_order;
                }
            }
            (kind @ (IndexKind::Range { .. } | IndexKind::IntRange(_)), labels) => {
                let held = kind.range_labels().unwrap();
                let mut values = match prepared {
                    PreparedIndex::Materialized(values) => values,
                    PreparedIndex::InPlace => {
                        unreachable!("range materialization prepares a buffer")
                    } // LCOV_EXCL_LINE
                };
                let (tail_order, first) = match labels {
                    Labels::Int64(v) => { values.extend_from_slice(v); (plan.labels.order, v.first().copied()) }
                    Labels::Range { labels, .. } => {
                        let labels = plan.next.map_or(labels, |next| RangeLabels::unit(next, added));
                        labels.extend_at(&mut values, 0..labels.len());
                        (labels.order(), (added > 0).then(|| labels.at(0)))
                    }
                    _ => unreachable!("kind admitted"), // LCOV_EXCL_LINE
                };
                self.order = joined_order(order, held.last().as_ref(), tail_order, first.as_ref(), held.len() == 0, added == 0);
                *kind = IndexKind::Int64(values.into());
            }
            _ => unreachable!("kind admitted"), // LCOV_EXCL_LINE
        }
    }

    /// Validate positions for [`Index::take`] without reading the index labels.
    pub(crate) fn validate_take(&self, idx: &[usize]) -> Result<()> {
        if idx.iter().any(|&i| i >= self.len()) {
            return Err(VolasError::Shape("index selection position out of bounds".into()));
        }
        // Every index already owns unique labels (and strictly increasing ones for
        // Datetime), so duplicate or misordered positions are rejected on the integer
        // positions alone before materializing any label bytes.
        match &self.kind {
            IndexKind::Datetime(_, _) => {
                if !idx.windows(2).all(|w| w[0] < w[1]) {
                    if has_duplicate_positions(idx, self.len())? {
                        return Err(duplicate_label_error("datetime"));
                    }
                    return Err(datetime_order_error());
                }
            }
            IndexKind::Str(_) => {
                if has_duplicate_positions(idx, self.len())? {
                    return Err(duplicate_label_error("str"));
                }
            }
            IndexKind::Range { .. } | IndexKind::IntRange(_) | IndexKind::Int64(_) => {
                if has_duplicate_positions(idx, self.len())? {
                    return Err(duplicate_label_error("int64"));
                }
            }
        }
        Ok(())
    }

    /// Price the output for positions already known to satisfy this index's
    /// bounds, uniqueness, and ordering rules.
    pub(crate) fn take_layout(&self, positions: impl ExactSizeIterator<Item = usize>) -> IndexTakeLayout<'_> {
        let mut layout = self.take_layout_for_count(positions.len());
        if let IndexLabels::Str(values) = &layout.labels {
            layout.str_payload = positions.map(|i| values.get(i).len() as u128).sum();
        }
        layout
    }

    /// Price the fixed labels or string offsets before reading selected labels.
    pub(crate) fn take_layout_for_count(&self, rows: usize) -> IndexTakeLayout<'_> {
        IndexTakeLayout { name: &self.name, rows, labels: self.kind.labels(), str_payload: 0 }
    }

    /// Materialize an already-validated [`Self::validate_take`] selection from `admitted`.
    pub(crate) fn take_admitted(
        &self,
        idx: &[usize],
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Index> {
        Self::take_prepriced_admitted(idx, self.take_layout(idx.iter().copied()), admitted, slot)
    }

    /// Materialize the same positions that were used to price `layout`.
    pub(crate) fn take_prepriced_admitted(
        idx: &[usize],
        layout: IndexTakeLayout<'_>,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Index> {
        let IndexTakeLayout { name, rows, labels, str_payload } = layout;
        let (kind, order) = match labels {
            IndexLabels::Range(range) => {
                let mut labels = admitted
                    .alloc_vec::<i64>(slot, rows)
                    .map_err(|_| {
                    crate::materialization::reservation_error(rows, "integer index labels")
                })?;
                range.extend_at(&mut labels, idx.iter().copied());
                let order = LabelOrder::of(labels.as_slice());
                (IndexKind::Int64(labels.into()), order)
            }
            IndexLabels::Int64(v) => {
                let mut labels = admitted
                    .alloc_vec::<i64>(slot, rows)
                    .map_err(|_| {
                    crate::materialization::reservation_error(rows, "integer index labels")
                })?;
                labels.extend(idx.iter().map(|&i| v[i]));
                let order = LabelOrder::of(labels.as_slice());
                (IndexKind::Int64(labels.into()), order)
            }
            IndexLabels::Datetime(v, tz) => {
                let mut labels = admitted
                    .alloc_vec::<i64>(slot, rows)
                    .map_err(|_| {
                    crate::materialization::reservation_error(rows, "datetime index labels")
                })?;
                labels.extend(idx.iter().map(|&i| v[i]));
                let order = LabelOrder::ascending(labels.len());
                (IndexKind::Datetime(labels.into(), tz.clone()), order)
            }
            IndexLabels::Str(values) => {
                let payload = usize::try_from(str_payload)
                    .map_err(|_| {
                    crate::materialization::reservation_error(rows, "string index labels")
                })?;
                let mut builder = admitted.alloc_str_builder(slot, rows, 0, payload, 0)?;
                for &i in idx {
                    builder.push(values.get(i));
                }
                let taken = builder.finish();
                let order = LabelOrder::of(&taken.cells());
                (IndexKind::Str(taken), order)
            }
        };
        Ok(Index::from_validated(name.clone(), ValidatedLabels { kind, order }))
    }

    pub(super) fn take_validated(&self, idx: &[usize]) -> Result<Index> {
        self.validate_take(idx)?;
        let mut budget = crate::MemoryBudget::host_default();
        let role = self.growth_role();
        budget.check_transient(idx.len(), self.take_layout_for_count(idx.len()).buffer_kind().bytes(), role)?;
        let layout = self.take_layout(idx.iter().copied());
        let (plan, slot) = crate::MaterializationPlan::single(role, idx.len(), layout.buffer_kind());
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        let out = Self::take_prepriced_admitted(idx, layout, &mut admitted, slot)?;
        admitted.finish();
        scope.commit();
        Ok(out)
    }
}

fn has_duplicate_positions(idx: &[usize], domain: usize) -> Result<bool> {
    if idx.len() <= 1 {
        return Ok(false);
    }
    if idx.len() > domain {
        return Ok(true);
    }
    if idx.windows(2).all(|w| w[0] < w[1]) || idx.windows(2).all(|w| w[0] > w[1]) {
        return Ok(false);
    }
    let total = idx.len();
    crate::admit_hashset::<usize>(total, "index selection positions")?;
    let mut seen = crate::SeededHashSet::default();
    crate::materialization::grow_hashset(&mut seen, total, "index selection positions")?;
    for &i in idx {
        if seen.len() == seen.capacity() {
            crate::materialization::grow_hashset(&mut seen, total, "index selection positions")?;
        }
        if !seen.insert(i) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn note_overlap(position: Option<usize>, compact: &mut usize, from: usize, shown: usize, mode: AppendMode, kind: &str, text: impl FnOnce() -> String) -> Result<()> {
    let Some(position) = position else { return Ok(());
    };
    if position < from { *compact = from; return Ok(()); }
    if matches!(mode, AppendMode::Extend) { return Err(duplicate_label_error(kind)); }
    Err(if position < shown {
        VolasError::value_conflict(crate::ValueConflict::RetainedInHiddenMargin { label: text() })
    } else {
        VolasError::Value(format!(
            "cannot append a row labelled {}: an earlier row has that label (only the last row can be replaced)",
            text()
        ))
    })
}

fn joined_order<T: Ord + ?Sized>(a: LabelOrder, last: Option<&T>, b: LabelOrder, first: Option<&T>, a_empty: bool, b_empty: bool) -> LabelOrder {
    if a_empty { return b; }
    if b_empty { return a; }
    LabelOrder {
        increasing: a.increasing && b.increasing && last <= first,
        decreasing: a.decreasing && b.decreasing && last >= first,
    }
}

fn label_text(label: &Label) -> String {
    match label { Label::I64(v) => v.to_string(), Label::Str(v) => format!("{v:?}") }
}

#[cfg(test)]
mod label_tests {
    use super::*;

#[test]
fn unlike_label_domains_never_compare_equal_in_the_owner() {
    let integer = Index::new(None, IndexKind::Int64(vec![1].into())).unwrap();
    let string = Index::new(None, IndexKind::Str(["1"].into_iter().collect())).unwrap();
    assert!(!integer.same_label(0, &string, 0));
    assert!(integer.admit_input(&string).is_err());
}
}
