//! Validation proofs owned by Index. No caller can fabricate labels or an append
//! plan; construction, contiguous derivation and append publish through this owner.
use super::*;
use crate::BufferKind;
mod growth;
pub use growth::{AppendMode, AppendPlan, AppendTail, IndexInput, RangeStep, Replacement, RowPlan};
pub(crate) use growth::PreparedIndex;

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

impl Index {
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

    /// Validate positions for [`Index::take`] without reading the index labels.
    pub(crate) fn validate_take(&self, idx: &[usize], budget: &crate::MemoryBudget) -> Result<()> {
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
                    crate::materialization::capacity_overflow("string index labels")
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

    pub(super) fn take_validated(
        &self,
        idx: &[usize],
        budget: &mut crate::MemoryBudget,
    ) -> Result<Index> {
        self.validate_take(idx, budget)?;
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

fn has_duplicate_positions(idx: &[usize], domain: usize, budget: &crate::MemoryBudget) -> Result<bool> {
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
    let total = idx.len();
    budget.check_transient(total, crate::hashset_table_bytes::<usize>(total), role)?;
    let mut seen = crate::SeededHashSet::default();
    crate::grow_hashset_in_budget(budget, &mut seen, total, role)?;
    for &i in idx {
        if seen.len() == seen.capacity() {
            crate::grow_hashset_in_budget(budget, &mut seen, total, role)?;
        }
        if !seen.insert(i) {
            return Ok(true);
        }
    }
    Ok(false)
}
