//! Validation proofs owned by Index. No caller can fabricate labels or an append
//! plan; construction, contiguous derivation and append publish through this owner.
use super::*;
mod growth;
pub use growth::{AppendMode, AppendPlan, AppendTail, IndexInput, RangeStep, Replacement, RowPlan};
pub(crate) use growth::PreparedIndex;

fn index_reservation_error(error: VolasError, rows: usize, role: &str) -> VolasError {
    match error {
        VolasError::Memory(mut failure)
            if failure.message.contains("memory budget") || failure.message.contains("physical memory") =>
        {
            failure.message = failure.message.replace("column growth", role);
            VolasError::Memory(failure)
        }
        VolasError::Memory(_) => crate::materialization::reservation_error(rows, role),
        other => other,
    }
}

pub(super) struct ValidatedLabels {
    kind: IndexKind,
    order: LabelOrder,
}

impl ValidatedLabels {
    pub(super) fn check_in(kind: IndexKind, sink: &mut AllocSink<'_, '_>) -> Result<Self> {
        let order = validate_labels(&kind, sink)?;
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

pub(super) enum IndexLabels<'a> {
    Range(RangeLabels),
    Int64(&'a [i64]),
    Datetime(&'a [i64]),
    Str,
}

impl IndexKind {
    pub(super) fn labels(&self) -> IndexLabels<'_> {
        match self {
            Self::Range { start, len } => IndexLabels::Range(RangeLabels::unit(*start, *len)),
            Self::IntRange(range) => IndexLabels::Range(*range),
            Self::Int64(values) => IndexLabels::Int64(values.as_slice()),
            Self::Datetime(values, _) => IndexLabels::Datetime(values.as_slice()),
            Self::Str(_) => IndexLabels::Str,
        }
    }

    pub(super) fn range_labels(&self) -> Option<RangeLabels> {
        match self.labels() {
            IndexLabels::Range(range) => Some(range),
            _ => None,
        }
    }
}

impl ValidatedSlice<'_> {
    pub(super) fn len(&self) -> usize {
        match &self.labels {
            Labels::Range { labels, .. } => labels.len(),
            Labels::Int64(v) | Labels::Datetime(v, _) => v.len(),
            Labels::Str(s) => s.len(),
        }
    }

    pub(super) fn to_index_in(
        &self,
        name: Option<String>,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<Index> {
        let kind = match &self.labels {
            Labels::Range { labels, positional: true, .. } => {
                let (start, _, len) = labels.parts();
                IndexKind::Range { start, len }
            }
            Labels::Range { labels, positional: false, .. } => IndexKind::IntRange(*labels),
            Labels::Int64(v) => {
                let mut val_sink = sink.with_role("integer index labels");
                let mut out = val_sink.vec::<i64>(v.len())?;
                out.try_extend_from_slice(v, &mut val_sink)?;
                let buf = val_sink.buffer(out)?;
                drop(val_sink);
                IndexKind::Int64(buf)
            }
            Labels::Datetime(v, tz) => {
                let mut val_sink = sink.with_role("datetime index labels");
                let mut out = val_sink.vec::<i64>(v.len())?;
                out.try_extend_from_slice(v, &mut val_sink)?;
                let buf = val_sink.buffer(out)?;
                drop(val_sink);
                IndexKind::Datetime(buf, (*tz).clone())
            }
            Labels::Str(v) => {
                let mut str_sink = sink.with_role("string index labels");
                let count = v
                    .len()
                    .checked_add(1)
                    .ok_or_else(|| crate::materialization::capacity_overflow("string index labels"))?;
                let mut offsets = str_sink.vec::<i64>(count)?;
                offsets.try_push(0, &mut str_sink)?;
                let mut data = str_sink.vec::<u8>(v.byte_len())?;
                for cell in v.iter() {
                    data.try_extend_from_slice(cell.as_bytes(), &mut str_sink)?;
                    let offset = i64::try_from(data.len())
                        .map_err(|_| crate::materialization::capacity_overflow("string index labels"))?;
                    offsets.try_push(offset, &mut str_sink)?;
                }
                let buf = StrBuffer::from_admitted_parts_in(offsets, data, &mut str_sink)?;
                drop(str_sink);
                IndexKind::Str(buf)
            }
        };
        Ok(Index::from_validated(name, ValidatedLabels { kind, order: self.order }))
    }
}

impl Index {
    pub(crate) fn slice_batch_bytes(&self, start: usize, end: usize) -> u128 {
        let start = start.min(self.len());
        let end = end.max(start).min(self.len());
        let len = end - start;
        match &self.kind {
            IndexKind::Range { .. } | IndexKind::IntRange(_) => 0,
            IndexKind::Int64(_) | IndexKind::Datetime(_, _) => {
                crate::materialization::buffer_bytes::<i64>(len)
            }
            IndexKind::Str(v) => {
                let payload = v.slice_payload_bytes(start, end) as usize;
                crate::materialization::utf8_buffer_bytes(len, payload)
            }
        }
    }

    pub(crate) fn try_slice_in(
        &self,
        start: usize,
        end: usize,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<Index> {
        let mut slice_sink = sink.with_role(self.growth_role());
        let res = self
            .validated_slice(start, end)
            .to_index_in(self.name.clone(), &mut slice_sink)
            .map_err(|error| {
                index_reservation_error(
                    error,
                    end.min(self.len()).saturating_sub(start),
                    self.growth_role(),
                )
            });
        drop(slice_sink);
        res
    }

    /// Fallible `[start, end)` slice admitted against `budget`.
    #[doc(hidden)]
    pub fn try_slice_in_budget(
        &self,
        start: usize,
        end: usize,
        budget: &mut crate::MemoryBudget,
    ) -> Result<Index> {
        let mut scope = budget.scope();
        let mut sink = scope.sink(self.growth_role());
        let index = self.try_slice_in(start, end, &mut sink)?;
        drop(sink);
        scope.commit();
        Ok(index)
    }

    /// Fallible `[start, end)` slice admitted against host physical memory.
    #[doc(hidden)]
    pub fn try_slice(&self, start: usize, end: usize) -> Result<Index> {
        self.try_slice_in_budget(start, end, &mut crate::MemoryBudget::unbounded())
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

    /// Validate positions for [`Index::take`] without reading the index labels.
    pub(crate) fn validate_take(&self, idx: &[usize], budget: &mut crate::MemoryBudget) -> Result<()> {
        crate::bounds::check_positions(idx.iter().copied(), self.len(), "index selection position")?;
        // Every index already owns unique labels (and strictly increasing ones for
        // Datetime), so duplicate or misordered positions are rejected on the integer
        // positions alone before materializing any label bytes.
        match &self.kind {
            IndexKind::Datetime(_, _) => {
                if !idx.windows(2).all(|w| w[0] < w[1]) {
                    if has_duplicate_positions(idx, self.len(), budget)? {
                        return Err(duplicate_label_error("datetime"));
                    }
                    return Err(datetime_order_error());
                }
            }
            IndexKind::Str(_) => {
                if has_duplicate_positions(idx, self.len(), budget)? {
                    return Err(duplicate_label_error("str"));
                }
            }
            IndexKind::Range { .. } | IndexKind::IntRange(_) | IndexKind::Int64(_) => {
                if has_duplicate_positions(idx, self.len(), budget)? {
                    return Err(duplicate_label_error("int64"));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn gather_in(
        &self,
        rows: impl ExactSizeIterator<Item = usize> + Clone,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<Self> {
        fn integers(
            rows: impl ExactSizeIterator<Item = usize>,
            value: impl Fn(usize) -> i64,
            sink: &mut AllocSink<'_, '_>,
        ) -> Result<crate::Buffer<i64>> {
            let mut label_sink = sink.with_role("selected index labels");
            let mut labels = label_sink.vec(rows.len())?;
            for row in rows {
                labels.try_push(value(row), &mut label_sink)?;
            }
            let buf = label_sink.buffer(labels)?;
            drop(label_sink);
            Ok(buf)
        }
        let kind = match &self.kind {
            IndexKind::Range { .. } | IndexKind::IntRange(_) => {
                let range = self.range_labels().expect("range kind");
                IndexKind::Int64(integers(rows, |row| range.at(row), sink)?)
            }
            IndexKind::Int64(labels) => IndexKind::Int64(integers(rows, |row| labels[row], sink)?),
            IndexKind::Datetime(labels, tz) => {
                IndexKind::Datetime(integers(rows, |row| labels[row], sink)?, tz.clone())
            }
            IndexKind::Str(labels) => {
                let cells = rows.clone().map(|row| labels.get(row));
                let bytes = cells
                    .clone()
                    .try_fold(0usize, |total, cell| total.checked_add(cell.len()))
                    .ok_or_else(|| crate::materialization::capacity_overflow("index label bytes"))?;
                IndexKind::Str(StrBuffer::build_in(rows.len(), bytes, cells.map(Ok), sink)?)
            }
        };
        let labels = ValidatedLabels::check_in(kind, sink)?;
        let index = Self::from_validated(self.name.clone(), labels);
        index.admit_storage_in(sink.scope_mut())?;
        Ok(index)
    }

    pub(super) fn take_validated(
        &self,
        idx: &[usize],
        budget: &mut crate::MemoryBudget,
    ) -> Result<Index> {
        self.validate_take(idx, budget)?;
        let mut scope = budget.scope();
        let mut sink = scope.sink("selected index labels");
        let out = self.gather_in(idx.iter().copied(), &mut sink)?;
        drop(sink);
        scope.commit();
        Ok(out)
    }
}

fn has_duplicate_positions(idx: &[usize], domain: usize, budget: &mut crate::MemoryBudget) -> Result<bool> {
    if idx.len() <= 1 {
        return Ok(false);
    }
    if idx.len() > domain {
        return Ok(true);
    }
    if idx.windows(2).all(|w| w[0] < w[1]) || idx.windows(2).all(|w| w[0] > w[1]) {
        return Ok(false);
    }
    let role = "index selection positions";
    let mut scope = budget.scope();
    let mut sink = scope.sink(role);
    let mut seen = sink.hash_set::<usize, crate::SeededHashBuilder>(0)?;
    for &i in idx {
        if !seen.try_insert(i, &mut sink)? {
            drop(sink);
            scope.commit();
            return Ok(true);
        }
    }
    drop(sink);
    scope.commit();
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_reservation_context_preserves_other_error_categories() {
        for error in [
            crate::materialization::capacity_overflow("label layout"),
            VolasError::Value("invalid range".into()),
        ] {
            assert_eq!(index_reservation_error(error.clone(), 2, "datetime index labels"), error);
        }
        let refused = crate::materialization::reservation_error(2, "buffer values");
        assert_eq!(
            index_reservation_error(refused, 2, "datetime index labels"),
            VolasError::memory_failure("cannot reserve 2 datetime index labels", false, 0, 0),
        );
    }
}
