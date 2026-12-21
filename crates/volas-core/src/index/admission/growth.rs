//! Reserve and publish the label storage of an admitted append.

use super::*;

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
pub struct RangeStep { start: i64, len: usize, added: usize }
#[doc(hidden)]
pub struct Replacement { target_len: usize }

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
    pub(crate) fn new_rows(plan: AppendPlan<'a>) -> RowPlan<'a> {
        debug_assert!(!plan.replaces());
        RowPlan::Append(Self { plan })
    }

    #[inline]
    pub(crate) fn as_plan(&self) -> &AppendPlan<'a> { &self.plan }
    #[inline]
    pub(crate) fn into_plan(self) -> AppendPlan<'a> { self.plan }
}

/// Prepared index storage held between prepare and commit so a failed or dropped
/// append never converts a `Range`/`IntRange` in place.
pub(crate) enum PreparedIndex {
    InPlace,
    Materialized(crate::Buffer<i64>),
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

    /// Check the original geometry and revalidate label admission on the
    /// actual target, including a candidate with the planned prefix removed.
    pub(crate) fn validate_target(&self, target: &Index, rows: &Index) -> Result<()> {
        let incompatible = || VolasError::Shape("row append plan does not match the target or rows".into());
        let input = target.admit_input(rows)?;
        let valid = match self {
            Self::Range(step) => input.range_step()?.is_some_and(|actual| {
                (actual.start, actual.len, actual.added) == (step.start, step.len, step.added)
            }),
            Self::Replacement(proof) => {
                target.len() == proof.target_len && rows.len() == 1 && input.same_last()
            }
            Self::Append(tail) => {
                let plan = tail.as_plan();
                if target.len() != plan.target_len - plan.compact
                    || !std::ptr::eq(rows, plan.source)
                {
                    return Err(incompatible());
                }
                let mode = match plan.mode {
                    AppendMode::Rows { from, shown } => AppendMode::Rows {
                        from: from.saturating_sub(plan.compact),
                        shown: shown.saturating_sub(plan.compact),
                    },
                    mode => mode,
                };
                let actual = target.plan_routed(rows, mode, plan.replaces && input.same_last())?;
                actual.replaces == plan.replaces && actual.compact == 0
                    && (actual.next == plan.next || (plan.compact != 0 && target.is_empty()))
            }
        };
        if valid { Ok(()) } else { Err(incompatible()) }
    }
}
impl<'rows> IndexInput<'_, 'rows> {
    pub(crate) fn range_step(&self) -> Result<Option<RangeStep>> {
        let (IndexKind::Range { start, len }, IndexKind::Range { start: 0, len: added }) = (&self.target.kind, &self.rows.kind) else { return Ok(None); };
        // admitted lengths: their sum cannot wrap
        let total = len + added;
        validate_range(*start, total)?;
        Ok(Some(RangeStep { start: *start, len: total, added: *added }))
    }

    #[inline]
    pub(in crate::index) fn same_last(&self) -> bool {
        if self.rows.is_unlabelled() || self.target.is_empty() || self.rows.is_empty() { return false; }
        self.target.same_label(self.target.len() - 1, self.rows, 0)
    }

    #[doc(hidden)]
    pub fn row_plan(self, from: usize, shown: usize) -> Result<RowPlan<'rows>> {
        self.target.check_append_window(from, shown)?;
        if let Some(step) = self.range_step()? { return Ok(RowPlan::Range(step)); }
        if self.rows.len() == 1 {
            let replaces = self.same_last();
            if replaces { return Ok(RowPlan::Replacement(Replacement { target_len: self.target.len() })); }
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
    source: &'a Index,
    target_len: usize,
    mode: AppendMode,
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
    pub(crate) fn check_append_window(&self, from: usize, shown: usize) -> Result<()> {
        if from > shown || shown > self.len() {
            return Err(VolasError::Shape(
                "retained rows must satisfy from <= shown <= frame height".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn apply_range_step(&mut self, step: RangeStep) {
        let IndexKind::Range { len, .. } = &mut self.kind else { unreachable!("range admission binds the target kind") }; // LCOV_EXCL_LINE
        *len = step.len;
        self.order = LabelOrder::ascending(step.len);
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

    pub(in crate::index) fn continuation_clash(&self, k: usize, rows: std::ops::Range<usize>) -> Option<i64> {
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
        let from = match mode {
            AppendMode::Rows { from, shown } => {
                self.check_append_window(from, shown)?;
                from
            }
            _ => 0,
        };
        // Checked datetime sources already prove their internal order. Every
        // append mode shares the one cross-boundary comparison below.
        if matches!(mode, AppendMode::NewRows) && !matches!(&other.kind, IndexKind::Datetime(..)) {
            self.check_new_rows(other)?;
        }
        let labels = other.validated_slice(usize::from(replaces), other.len());
        let mut plan = AppendPlan { source: other, target_len: self.len(), mode, labels, replaces, compact: 0, next: None };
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
                            let position = self.find_integer(dup).expect("existing continuation label");
                            return Err(VolasError::DuplicateIndexLabel { label: dup.to_string(), position });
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
                for &label in *v { note_overlap(self.find_integer(label), &mut compact, from, || label.to_string())?; }
            }
            Labels::Range { labels, .. } => {
                let (dropped, retained) = self.range_overlaps(*labels, from);
                if dropped { compact = from; }
                if let Some((position, label)) = retained {
                    note_overlap(Some(position), &mut compact, from, || label.to_string())?;
                }
            }
            Labels::Str(v) => {
                let IndexKind::Str(held) = &self.kind else { unreachable!() }; // LCOV_EXCL_LINE
                for label in v.iter() { note_overlap(self.order.find(&held.cells(), label), &mut compact, from, || format!("{label:?}"))?; }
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
        let explicit_integer = matches!(&plan.labels.labels,
            Labels::Int64(_) | Labels::Range { unlabelled: false, .. });
        self.materializes_range_for(explicit_integer)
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

    pub(crate) fn growth_needs_staging(&self, plan: &AppendPlan<'_>) -> Result<bool> {
        match &plan.labels.labels {
            Labels::Str(labels) => self.string_growth_needs_staging(plan.appended(), labels.byte_len()),
            _ => Ok(false),
        }
    }

    pub(crate) fn append_growth_bytes(&self, plan: &AppendPlan<'_>) -> Result<u128> {
        use crate::materialization::{AllocLayout as _, BufferLayout};
        let added = plan.appended();
        Ok(match (&self.kind, &plan.labels.labels) {
            (IndexKind::Range { .. }, Labels::Range { unlabelled: true, .. }) => 0,
            (IndexKind::Datetime(values, _), Labels::Datetime(_, _)) => {
                values.growth_bytes_after_clone(values.len(), added)?
            }
            (IndexKind::Int64(values), Labels::Int64(_) | Labels::Range { .. }) => {
                values.growth_bytes_after_clone(values.len(), added)?
            }
            (IndexKind::Str(values), Labels::Str(rows)) => {
                if added == 0 {
                    0
                } else {
                    let (offsets, data) = values.buffers();
                    offsets
                        .growth_bytes_after_clone(offsets.len(), added)?
                        .saturating_add(data.growth_bytes_after_clone(data.len(), rows.byte_len())?)
                }
            }
            (IndexKind::Range { .. } | IndexKind::IntRange(_), _) => {
                BufferLayout::<i64>::new(self.materialized_range_capacity(added)?).exact_bytes()?
            }
            _ => unreachable!("kind admitted"),
        })
    }

    /// Payload-only index append growth bytes (omits AR6 header bookkeeping under M20).
    pub(crate) fn append_growth_payload_bytes(&self, plan: &AppendPlan<'_>) -> Result<u128> {
        let added = plan.appended();
        Ok(match (&self.kind, &plan.labels.labels) {
            (IndexKind::Range { .. }, Labels::Range { unlabelled: true, .. }) => 0,
            (IndexKind::Datetime(values, _), Labels::Datetime(_, _)) => {
                values.growth_payload_bytes_after_clone(values.len(), added)?
            }
            (IndexKind::Int64(values), Labels::Int64(_) | Labels::Range { .. }) => {
                values.growth_payload_bytes_after_clone(values.len(), added)?
            }
            (IndexKind::Str(values), Labels::Str(rows)) => {
                if added == 0 {
                    0
                } else {
                    let (offsets, data) = values.buffers();
                    offsets
                        .growth_payload_bytes_after_clone(offsets.len(), added)?
                        .saturating_add(
                            data.growth_payload_bytes_after_clone(data.len(), rows.byte_len())?,
                        )
                }
            }
            (IndexKind::Range { .. } | IndexKind::IntRange(_), _) => {
                (self.materialized_range_capacity(added)? as u128).saturating_mul(8)
            }
            _ => unreachable!("kind admitted"),
        })
    }

    pub(crate) fn prepare_append_in(
        &mut self,
        plan: &AppendPlan<'_>,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<PreparedIndex> {
        let added = plan.appended();
        match (&mut self.kind, &plan.labels.labels) {
            (IndexKind::Range { .. }, Labels::Range { unlabelled: true, .. }) => {
                Ok(PreparedIndex::InPlace)
            }
            (IndexKind::Datetime(values, _), Labels::Datetime(_, _)) => {
                let len = values.len();
                crate::column::capacity::reserve_buffer_in(values, len, added, sink)
                    .map_err(|err| index_reservation_error(err, added, "datetime index labels"))?;
                Ok(PreparedIndex::InPlace)
            }
            (IndexKind::Int64(values), Labels::Int64(_) | Labels::Range { .. }) => {
                let len = values.len();
                crate::column::capacity::reserve_buffer_in(values, len, added, sink)
                    .map_err(|err| index_reservation_error(err, added, "integer index labels"))?;
                Ok(PreparedIndex::InPlace)
            }
            (IndexKind::Str(values), Labels::Str(rows)) => {
                if added != 0 {
                    values
                        .prepare_growth_in(added, rows.byte_len(), false, sink)
                        .map_err(|err| index_reservation_error(err, added, "string index labels"))?;
                }
                Ok(PreparedIndex::InPlace)
            }
            (IndexKind::Range { .. } | IndexKind::IntRange(_), _) => {
                let held = self.range_labels().expect("range kind");
                let capacity = self.materialized_range_capacity(added)?;
                let mut idx_sink = sink.with_role("integer index labels");
                let mut labels = idx_sink.vec::<i64>(capacity)?;
                for label in held.iter() {
                    labels.try_push(label, &mut idx_sink)?;
                }
                let buf = idx_sink.buffer(labels)?;
                drop(idx_sink);
                Ok(PreparedIndex::Materialized(buf))
            }
            _ => unreachable!("kind admitted"),
        }
    }

    pub(crate) fn prepare_append_funded(
        &mut self,
        plan: &AppendPlan<'_>,
        res: &mut crate::budget::MemoryReservation,
    ) -> Result<PreparedIndex> {
        let added = plan.appended();
        match (&mut self.kind, &plan.labels.labels) {
            (IndexKind::Range { .. }, Labels::Range { unlabelled: true, .. }) => {
                Ok(PreparedIndex::InPlace)
            }
            (IndexKind::Datetime(values, _), Labels::Datetime(_, _)) => {
                let len = values.len();
                values
                    .try_reserve_from_funded(len, added, res)
                    .map_err(|err| index_reservation_error(err, added, "datetime index labels"))?;
                Ok(PreparedIndex::InPlace)
            }
            (IndexKind::Int64(values), Labels::Int64(_) | Labels::Range { .. }) => {
                let len = values.len();
                values
                    .try_reserve_from_funded(len, added, res)
                    .map_err(|err| index_reservation_error(err, added, "integer index labels"))?;
                Ok(PreparedIndex::InPlace)
            }
            (IndexKind::Str(values), Labels::Str(rows)) => {
                if added != 0 {
                    values
                        .prepare_growth_ar7(added, rows.byte_len(), false, res)
                        .map_err(|err| index_reservation_error(err, added, "string index labels"))?;
                }
                Ok(PreparedIndex::InPlace)
            }
            (IndexKind::Range { .. } | IndexKind::IntRange(_), _) => {
                let held = self.range_labels().expect("range kind");
                let capacity = self.materialized_range_capacity(added)?;
                let mut labels = crate::budget::try_alloc_exact_vec::<i64>(
                    capacity,
                    res,
                    "integer index labels",
                )?;
                for label in held.iter() {
                    labels.push(label);
                }
                let bytes = (labels.capacity() as u128)
                    .saturating_mul(8)
                    .min(u64::MAX as u128) as u64;
                let carved = res.carve_retained(bytes, "integer index labels")?;
                let buf = crate::Buffer::try_from_vec_with_reservation(labels, carved)?;
                Ok(PreparedIndex::Materialized(buf))
            }
            _ => unreachable!("kind admitted"),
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
                        labels.append_prepared(&mut values);
                        (labels.order(), (added > 0).then(|| labels.at(0)))
                    }
                    _ => unreachable!("kind admitted"), // LCOV_EXCL_LINE
                };
                self.order = joined_order(order, held.last().as_ref(), tail_order, first.as_ref(), held.is_empty(), added == 0);
                *kind = IndexKind::Int64(values);
            }
            _ => unreachable!("kind admitted"), // LCOV_EXCL_LINE
        }
    }

}

fn joined_order<T: Ord + ?Sized>(a: LabelOrder, last: Option<&T>, b: LabelOrder, first: Option<&T>, a_empty: bool, b_empty: bool) -> LabelOrder {
    if a_empty { return b; }
    if b_empty { return a; }
    LabelOrder {
        increasing: a.increasing && b.increasing && last <= first,
        decreasing: a.decreasing && b.decreasing && last >= first,
    }
}

fn note_overlap(position: Option<usize>, compact: &mut usize, from: usize, text: impl FnOnce() -> String) -> Result<()> {
    let Some(position) = position else { return Ok(()); };
    if position < from {
        *compact = from;
        return Ok(());
    }
    Err(VolasError::DuplicateIndexLabel { label: text(), position })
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
