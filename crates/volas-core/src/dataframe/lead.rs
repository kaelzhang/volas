//! The **lead** of a frame: the data rows just before its row 0 that its cached columns
//! read to recompute their first rows. A contiguous selection keeps it (see `derive`):
//! each cached column whose history starts before the selection needs the fewer of its
//! [`Reach::lead`](super::Reach::lead) and its history's rows there — and a recursion the
//! rows after the point of its history it replays from: its checkpoint, or its whole
//! history when it keeps no checkpoint (a recursion whose history starts nearby).
//!
//! The lead is history: it is never written. Its values keep the dtype they had; when a
//! data column is later replaced by one of another dtype, a recompute reads both in their
//! lossless common dtype (never rounded, never made missing), and a replacement whose
//! dtype cannot hold the lead's values exactly is refused before it is written.

use crate::column::join::{ColumnSegment, JoinSegmentPlan};
use crate::column::ColumnData;
use std::sync::Arc;

use crate::column::Column;
use crate::error::{Result, VolasError};
use crate::materialization::{
    AdmittedPlan, AdmittedWorkspace, BufferKind, Lifetime, MaterializationPlan, MemoryBudget, PlanSlot, SharingMode,
};
use crate::seeded_hash::SeededHashMap;

use super::{ComputedMeta, DataFrame, History};

/// Incremental lossless-join compatibility across every historical segment of one
/// data column (visible rows, lead rows, and every retained raw warm-up checkpoint).
pub(super) struct HistoryCompat<'a> {
    dtype: crate::DType,
    unchecked_i64: Vec<&'a Column>,
}

impl<'a> HistoryCompat<'a> {
    pub(super) fn of(column: &'a Column) -> Self {
        let mut unchecked_i64 = Vec::new();
        if column.dtype() == crate::DType::I64 {
            unchecked_i64.push(column);
        }
        Self { dtype: column.dtype(), unchecked_i64 }
    }

    pub(super) fn admit(&mut self, column: &'a Column) -> Result<()> {
        let next = Column::history_join_dtype(self.dtype, column.dtype())?;
        if next == crate::DType::F64 {
            for prev in self.unchecked_i64.drain(..) {
                if let Some(value) = prev.inexact_i64_for_float(0, prev.len()) {
                    return Err(VolasError::DType(format!("{value} is not exactly representable as F64")));
                }
            }
            if let Some(value) = column.inexact_i64_for_float(0, column.len()) {
                return Err(VolasError::DType(format!("{value} is not exactly representable as F64")));
            }
        } else if column.dtype() == crate::DType::I64 {
            self.unchecked_i64.push(column);
        }
        self.dtype = next;
        Ok(())
    }
}

/// The rows `[from, to)` of the data columns of a frame's schema — the schema of the
/// frame it was taken for (`name_to_idx`, shared with it), one column per name,
/// `None` for a cached column's — whose row `to` would be the frame's row 0. A lead that
/// is most of its source's rows shares the source's buffers; a shorter one is a copy of
/// just its rows. Packed float columns may share the copied lead rows and selected
/// visible rows in one bounded slab; it never pins the source history. Removing
/// columns may retain the other copied ranges until the lead is copied again.
#[derive(Clone, Debug)]
pub(super) struct Lead {
    name_to_idx: Arc<SeededHashMap<String, usize>>,
    columns: Vec<Option<Column>>,
    /// The rows each held column has.
    height: usize,
    from: usize,
    to: usize,
}

/// How many rows before absolute row `first` the cached columns in `metas` read (see the
/// module docs).
fn wanted_of<'a>(metas: impl Iterator<Item = &'a ComputedMeta>, first: usize) -> usize {
    metas
        .filter(|m| m.since < first)
        .map(|m| match m.reach.history {
            History::Carried => {
                let from = m.checkpoint.as_ref().map_or(m.since, |point| {
                    // A warm-up checkpoint already holds its raw prefix. A state
                    // checkpoint reads its resume operands from the frame or lead.
                    let resume = if point.state.is_some() { m.reach.resume } else { 0 };
                    (point.position() + 1).saturating_sub(resume)
                });
                first.saturating_sub(from.max(m.since))
            }
            _ => m.reach.lead().min(first - m.since),
        })
        .max()
        .unwrap_or(0)
}

/// How many rows before absolute row `first` the cached columns `computed` read (see the
/// module docs).
fn wanted(computed: &SeededHashMap<Arc<str>, ComputedMeta>, first: usize) -> usize {
    wanted_of(computed.values(), first)
}

/// Fixed-capacity stack list of up to 4 contiguous segments contributing to one
/// joined lead column (`[raw_pad, raw_slice, older_lead, own_rows]`).
struct SegmentList<'a> {
    items: [ColumnSegment<'a>; 4],
    len: usize,
}

impl<'a> SegmentList<'a> {
    #[inline]
    fn new() -> Self {
        Self {
            items: [const { ColumnSegment::Missing(0) }; 4],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, seg: ColumnSegment<'a>) {
        if seg.len() > 0 {
            self.items[self.len] = seg;
            self.len += 1;
        }
    }

    #[inline]
    fn as_slice(&self) -> &[ColumnSegment<'a>] {
        &self.items[..self.len]
    }
}

/// Planned lead-before allocation integrated into the caller's [`MaterializationPlan`].
pub(super) enum LeadBeforePlan {
    Empty,
    Shared {
        start: usize,
        own: usize,
        data_count: usize,
        raw_prefix: bool,
    },
    FloatSlab {
        start: usize,
        own: usize,
        data_count: usize,
        raw_prefix: bool,
        total: usize,
        slot: PlanSlot,
    },
    Segmented {
        start: usize,
        own: usize,
        older: usize,
        raw_older: usize,
        total_len: usize,
        columns: Vec<Option<(JoinSegmentPlan, PlanSlot)>>,
    },
}

impl LeadBeforePlan {
    pub(super) fn rows(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Shared { own, .. } | Self::FloatSlab { own, .. } => *own,
            Self::Segmented { total_len, .. } => *total_len,
        }
    }

    /// Whether executing this plan will clone `frame.columns[col_idx]` into the
    /// retained lead, making it shared before in-place compaction can run.
    pub(super) fn shares_column(
        &self,
        col_idx: usize,
        frame: &DataFrame,
        computed: &SeededHashMap<Arc<str>, ComputedMeta>,
    ) -> bool {
        match *self {
            LeadBeforePlan::Shared {
                data_count,
                raw_prefix,
                ..
            } => {
                if raw_prefix {
                    col_idx < data_count
                } else {
                    frame.first_computed.is_none_or(|first| col_idx < first)
                        || !computed.contains_key(frame.names[col_idx].as_str())
                }
            }
            _ => false,
        }
    }
}

impl Lead {
    /// A lead of `rows` rows over a frame's schema (`name_to_idx`): `columns` holds, per
    /// column of the frame, its `rows` rows before row 0 (`None` where none is held).
    pub(super) fn holding(name_to_idx: Arc<SeededHashMap<String, usize>>, columns: Vec<Option<Column>>, rows: usize) -> Lead {
        Lead { name_to_idx, columns, height: rows, from: 0, to: rows }
    }

    /// Admit the cumulative byte footprint of exporting every held lead column slice.
    pub(super) fn admit_export(&self, names: &[String]) -> Result<()> {
        if self.from == 0 && self.to == self.height {
            return Ok(());
        }
        crate::admit_column_bytes(
            self.len(),
            names.iter().filter_map(|name| self.column(name)),
            "lead history bytes",
            |c| c.slice_bytes(self.from, self.to),
        )
    }

    /// The rows the lead keeps of column `name`, if it holds the column.
    pub(super) fn rows_of(&self, name: &str) -> Result<Option<Column>> {
        self.column(name)
            .map(|column| {
                if self.from == 0 && self.to == self.height {
                    Ok(column.clone())
                } else {
                    column.slice(self.from, self.to)
                }
            })
            .transpose()
    }

    /// How many rows the lead keeps.
    pub(super) fn len(&self) -> usize {
        self.to - self.from
    }

    /// Column `name` as the lead holds it (all its rows), if it does.
    fn column(&self, name: &str) -> Option<&Column> {
        self.columns[*self.name_to_idx.get(name)?].as_ref()
    }

    /// This lead over the data columns of `frame` (the frame it was taken for, less some
    /// columns): those it holds, in `frame`'s schema.
    pub(super) fn over(&self, frame: &DataFrame) -> Lead {
        let held = |n: &String| self.column(n).filter(|_| !frame.computed.contains_key(n.as_str())).cloned();
        let columns = frame.names.iter().map(held).collect();
        Lead { name_to_idx: Arc::clone(&frame.name_to_idx), columns, ..*self }
    }

    /// Cumulative byte footprint of trimming this lead to its last `rows` rows.
    pub(super) fn trimmed_bytes(&self, rows: usize) -> u128 {
        let rows = rows.min(self.len());
        if rows == 0 || 2 * rows >= self.height {
            return 0;
        }
        let from = self.to - rows;
        crate::sum_column_bytes(self.columns.iter().flatten(), |c| c.slice_bytes(from, self.to))
    }

    /// This lead keeping its last `rows` rows only, copied out of the buffers they would
    /// no longer be most of; `None` for none.
    fn trimmed(&self, rows: usize) -> Result<Option<Lead>> {
        let rows = rows.min(self.len());
        if rows == 0 {
            return Ok(None);
        }
        let from = self.to - rows;
        if 2 * rows >= self.height {
            return Ok(Some(Lead { from, ..self.clone() }));
        }
        let mut mat = MaterializationPlan::new("lead history bytes", rows);
        let slots: Vec<Option<PlanSlot>> = self
            .columns
            .iter()
            .map(|c| {
                c.as_ref().map(|col| {
                    mat.push(
                        col.slice_buffer_kind(from, self.to, 0),
                        SharingMode::Owned,
                        Lifetime::Persistent,
                    )
                })
            })
            .collect();
        let mut budget = MemoryBudget::host_default();
        let mut admitted = mat.admit(&mut budget)?;
        let columns = self
            .columns
            .iter()
            .zip(slots)
            .map(|(c, slot)| {
                c.as_ref()
                    .map(|col| col.slice_admitted(from, self.to, &mut admitted, slot.expect("planned lead slot")))
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        admitted.finish();
        Ok(Some(Lead { columns, height: rows, from: 0, to: rows, ..self.clone() }))
    }

    #[cfg(debug_assertions)]
    pub(super) fn debug_check(&self) {
        assert_eq!(self.columns.len(), self.name_to_idx.len(), "one lead column per name");
        assert!(self.columns.iter().flatten().all(|c| c.len() == self.height), "the lead's columns are alike");
        assert!(self.from <= self.to && self.to <= self.height, "the lead's rows are its columns'");
    }
}

impl DataFrame {
    /// A short float selection may copy its visible rows and raw lead into one
    /// immutable allocation. Older lead or mostly-shared history follows `lead_before`.
    pub(super) fn copied_slab_lead_rows(&self, start: usize, computed: &SeededHashMap<Arc<str>, ComputedMeta>) -> usize {
        let rows = wanted(computed, self.origin + start);
        if rows > 0 && rows <= start && rows < self.height - rows && computed.len() < self.width() {
            rows
        } else {
            0
        }
    }

    /// Raw inputs precede the cached suffix: copy each input's adjacent lead and
    /// visible rows together into one slab redeemed from `admitted`.
    pub(super) fn copy_float_prefix_rows_admitted(
        &self,
        range: std::ops::Range<usize>,
        raw: usize,
        lead_rows: usize,
        total: usize,
        admitted: &mut AdmittedPlan,
        slot: PlanSlot,
    ) -> Result<(Vec<Column>, Lead)> {
        let (start, end) = (range.start, range.end);
        let rows = end - start;
        let mut values = admitted.alloc_vec::<f64>(slot, total)?;
        for (i, col) in self.columns.iter().enumerate() {
            let from = if i < raw { start - lead_rows } else { start };
            values.extend_from_slice(&col.as_f64().expect("checked floats")[from..end]);
        }
        let owner = Arc::new(values);
        let mut columns = Vec::with_capacity(self.width());
        let mut history = Vec::with_capacity(self.width());
        for (i, col) in self.columns.iter().enumerate() {
            let clean = col.known_has_nan() == Some(false);
            let input = col.known_input_fact();
            let buffer = |range| {
                let values = crate::buffer::Buffer::from_shared_known_range(
                    Arc::clone(&owner), range, clean, input,
                ).expect("copied prefix slab range");
                Column { data: ColumnData::F64(values, crate::Validity::dense()) }
            };
            let from = if i < raw { i * (rows + lead_rows) } else { i * rows + raw * lead_rows };
            let visible = if i < raw { from + lead_rows } else { from };
            columns.push(buffer(visible..visible + rows));
            history.push((i < raw).then(|| buffer(from..from + lead_rows)));
        }
        let lead = Lead { name_to_idx: Arc::clone(&self.name_to_idx), columns: history, height: lead_rows, from: 0, to: lead_rows };
        Ok((columns, lead))
    }

    /// Finish the bounded copied slab, preserving the visible prefix and adding only
    /// raw operand rows. The caller checked that all columns are float64.
    pub(super) fn finish_copied_slab_lead(
        &self, start: usize, computed: &SeededHashMap<Arc<str>, ComputedMeta>, rows: usize, mut values: Vec<f64>,
    ) -> (Arc<Vec<f64>>, Option<Lead>) {
        if rows == 0 {
            return (Arc::new(values), None);
        }
        let data_count = self.width() - computed.len();
        let raw_prefix = self.first_computed == Some(data_count);
        let data = |i: usize| if raw_prefix { i < data_count } else {
            !computed.contains_key(self.names[i].as_str())
        };
        let mut offset = values.len();
        for (i, col) in self.columns.iter().enumerate() {
            if data(i) {
                values.extend_from_slice(&col.as_f64().expect("checked floats")[start - rows..start]);
            }
        }
        let owner = Arc::new(values);
        let columns = self.columns.iter().enumerate().map(|(i, col)| data(i).then(|| {
            let range = offset..offset + rows;
            offset += rows;
            let buffer = crate::buffer::Buffer::from_shared_known_range(
                        Arc::clone(&owner), range, col.known_has_nan() == Some(false),
                        col.known_input_fact(),
                    ).expect("copied lead slab range");
            Column { data: ColumnData::F64(buffer, crate::Validity::dense()) }
        })).collect();
        let lead = Lead { name_to_idx: Arc::clone(&self.name_to_idx), columns, height: rows, from: 0, to: rows };
        (owner, Some(lead))
    }

    /// Split the lead needed before local row `start` across this frame's rows (`own`),
    /// its existing lead (`older`), and retained raw checkpoints (`raw_older`).
    fn lead_before_counts(&self, start: usize, computed: &SeededHashMap<Arc<str>, ComputedMeta>) -> (usize, usize, usize) {
        let first = self.origin + start;
        let wanted = wanted(computed, first);
        let own = wanted.min(start);
        let held = self.lead.as_ref().map_or(0, Lead::len);
        let older = (wanted - own).min(held);
        let raw_older = if own + older < wanted && self.raw_checkpoints != 0 {
            self.raw_checkpoint_lead_rows(self.origin - held, wanted - own - older)
        } else {
            0
        };
        (own, older, raw_older)
    }

    /// Build the ordered contiguous segments forming one lead column before `start`.
    fn lead_column_segments<'a>(
        &'a self,
        col_idx: usize,
        start: usize,
        own: usize,
        older: usize,
        raw_older: usize,
    ) -> SegmentList<'a> {
        let mut segs = SegmentList::new();
        let name = &self.names[col_idx];
        let col = &self.columns[col_idx];
        let held = self.lead.as_ref().map_or(0, Lead::len);
        if raw_older > 0 {
            let before_held = self.origin - held;
            let need_from = before_held - raw_older;
            match self.find_raw_checkpoint(name, before_held) {
                Some((raw_start, cp_col)) => {
                    let take_from = need_from.max(raw_start);
                    if take_from > need_from {
                        segs.push(ColumnSegment::Missing(take_from - need_from));
                    }
                    segs.push(ColumnSegment::Slice(
                        cp_col,
                        (take_from - raw_start)..(before_held - raw_start),
                    ));
                }
                None => segs.push(ColumnSegment::Missing(raw_older)),
            }
        }
        if older > 0 {
            match self.lead.as_ref().and_then(|l| l.column(name).map(|c| (l.to, c))) {
                Some((to, lc)) => segs.push(ColumnSegment::Slice(lc, (to - older)..to)),
                None => segs.push(ColumnSegment::Missing(older)),
            }
        }
        if own > 0 {
            segs.push(ColumnSegment::Slice(col, (start - own)..start));
        }
        segs
    }

    /// Plan the lead before `start` into the caller's [`MaterializationPlan`] so
    /// visible columns, index, and lead are admitted as one unit and allocated
    /// with exact 1x capacity.
    pub(super) fn plan_lead_before(
        &self,
        start: usize,
        computed: &SeededHashMap<Arc<str>, ComputedMeta>,
        mat: &mut MaterializationPlan,
    ) -> Result<LeadBeforePlan> {
        let (own, older, raw_older) = self.lead_before_counts(start, computed);
        let total_len = own + older + raw_older;
        if total_len == 0 {
            return Ok(LeadBeforePlan::Empty);
        }
        let data_count = self.width().saturating_sub(computed.len());
        let raw_prefix = self.first_computed == Some(data_count);
        if older == 0 && raw_older == 0 && 2 * own >= self.height {
            return Ok(LeadBeforePlan::Shared {
                start,
                own,
                data_count,
                raw_prefix,
            });
        }
        if older == 0
            && raw_older == 0
            && data_count > 1
            && self.columns.iter().all(|col| matches!(col, Column { data: ColumnData::F64(_, valid) } if !valid.has_nulls()))
        {
            let total = own
                .checked_mul(data_count)
                .ok_or_else(|| crate::materialization::reservation_error(own, "float lead values"))?;
            let slot = mat.push(
                BufferKind::RawWords {
                    count: total,
                    elem_bytes: std::mem::size_of::<f64>(),
                },
                SharingMode::Owned,
                Lifetime::Persistent,
            );
            return Ok(LeadBeforePlan::FloatSlab {
                start,
                own,
                data_count,
                raw_prefix,
                total,
                slot,
            });
        }
        let is_data = |i: usize| {
            if raw_prefix {
                i < data_count
            } else {
                self.first_computed.is_none_or(|first| i < first)
                    || !computed.contains_key(self.names[i].as_str())
            }
        };
        let mut columns = Vec::with_capacity(self.columns.len());
        for (i, col) in self.columns.iter().enumerate() {
            if !is_data(i) {
                columns.push(None);
                continue;
            }
            let segs = self.lead_column_segments(i, start, own, older, raw_older);
            let join_plan = Column::plan_join_segments(segs.as_slice(), col.dtype())?;
            let slot = mat.push(
                join_plan.buffer_kind(),
                SharingMode::Owned,
                Lifetime::Persistent,
            );
            columns.push(Some((join_plan, slot)));
        }
        Ok(LeadBeforePlan::Segmented {
            start,
            own,
            older,
            raw_older,
            total_len,
            columns,
        })
    }

    /// Execute a planned [`LeadBeforePlan`] by redeeming every buffer from `admitted`.
    pub(super) fn execute_lead_before(
        &self,
        plan: LeadBeforePlan,
        computed: &SeededHashMap<Arc<str>, ComputedMeta>,
        admitted: &mut AdmittedPlan,
    ) -> Result<Option<Lead>> {
        let name_to_idx = Arc::clone(&self.name_to_idx);
        match plan {
            LeadBeforePlan::Empty => Ok(None),
            LeadBeforePlan::Shared {
                start,
                own,
                data_count,
                raw_prefix,
            } => {
                let data = |i: usize| {
                    if raw_prefix {
                        i < data_count
                    } else {
                        self.first_computed.is_none_or(|first| i < first)
                            || !computed.contains_key(self.names[i].as_str())
                    }
                };
                let columns = self
                    .columns
                    .iter()
                    .enumerate()
                    .map(|(i, c)| data(i).then(|| c.clone()))
                    .collect();
                Ok(Some(Lead {
                    name_to_idx,
                    columns,
                    height: self.height,
                    from: start - own,
                    to: start,
                }))
            }
            LeadBeforePlan::FloatSlab {
                start,
                own,
                data_count,
                raw_prefix,
                total,
                slot,
            } => {
                let data = |i: usize| {
                    if raw_prefix {
                        i < data_count
                    } else {
                        self.first_computed.is_none_or(|first| i < first)
                            || !computed.contains_key(self.names[i].as_str())
                    }
                };
                let mut values = admitted.alloc_vec::<f64>(slot, total)?;
                for (i, col) in self.columns.iter().enumerate() {
                    if data(i) {
                        values.extend_from_slice(&col.as_f64().expect("checked floats")[start - own..start]);
                    }
                }
                let owner = Arc::new(values);
                let mut offset = 0;
                let columns = self
                    .columns
                    .iter()
                    .enumerate()
                    .map(|(i, col)| {
                        data(i).then(|| {
                            let from = offset;
                            offset += own;
                            let buffer = crate::buffer::Buffer::from_shared_known_range(
                                Arc::clone(&owner),
                                from..offset,
                                col.known_has_nan() == Some(false),
                                col.known_input_fact(),
                            )
                            .expect("copied slab range");
                            Column { data: ColumnData::F64(buffer, crate::Validity::dense()) }
                        })
                    })
                    .collect();
                Ok(Some(Lead {
                    name_to_idx,
                    columns,
                    height: own,
                    from: 0,
                    to: own,
                }))
            }
            LeadBeforePlan::Segmented {
                start,
                own,
                older,
                raw_older,
                total_len,
                columns: planned_cols,
            } => {
                let mut columns = Vec::with_capacity(planned_cols.len());
                for (i, entry) in planned_cols.into_iter().enumerate() {
                    let Some((join_plan, slot)) = entry else {
                        columns.push(None);
                        continue;
                    };
                    let segs = self.lead_column_segments(i, start, own, older, raw_older);
                    let built =
                        Column::join_segments_admitted(segs.as_slice(), join_plan, admitted, slot)?;
                    columns.push(Some(built));
                }
                Ok(Some(Lead {
                    name_to_idx,
                    columns,
                    height: total_len,
                    from: 0,
                    to: total_len,
                }))
            }
        }
    }

    /// Bytes required to trim the current lead after excluding computed columns matching
    /// `excluded`. Returns 0 when no lead trim allocates.
    pub(super) fn lead_trim_bytes_without(&self, excluded: impl Fn(&str) -> bool) -> u128 {
        let Some(lead) = &self.lead else {
            return 0;
        };
        let remaining = wanted_of(
            self.computed.iter().filter(|(k, _)| !excluded(k.as_ref())).map(|(_, m)| m),
            self.origin,
        );
        if remaining < lead.len() { lead.trimmed_bytes(remaining) } else { 0 }
    }

    /// Prepare the trimmed lead after excluding computed columns matching `excluded`,
    /// before mutating `self`. Returns `Ok(None)` when `self.lead` needs no change.
    pub(super) fn prepared_trimmed_lead(&self, excluded: impl Fn(&str) -> bool) -> Result<Option<Option<Lead>>> {
        let Some(lead) = &self.lead else {
            return Ok(None);
        };
        let remaining = wanted_of(
            self.computed.iter().filter(|(k, _)| !excluded(k.as_ref())).map(|(_, m)| m),
            self.origin,
        );
        if remaining < lead.len() {
            Ok(Some(lead.trimmed(remaining)?))
        } else {
            Ok(None)
        }
    }

    /// The lead trimmed to what the cached columns read now — after the set of cached
    /// columns, or what they carry, changed (a column dropped, a checkpoint formed): the
    /// rows no column reads any longer are released.
    pub(super) fn retrim_lead(&mut self) -> Result<()> {
        if let Some(lead) = &self.lead {
            let wanted = wanted(&self.computed, self.origin);
            if wanted < lead.len() {
                self.lead = lead.trimmed(wanted)?;
            }
        }
        Ok(())
    }

    /// A column promoted to a cache no longer provides raw rows before row 0.
    /// Keep the lead's row extent and the history held for other columns.
    pub(super) fn discard_raw_lead_column(&mut self, name: &str) {
        if let Some(lead) = &mut self.lead {
            if let Some(&pos) = lead.name_to_idx.get(name) {
                lead.columns[pos] = None;
            }
        }
    }

    /// Whether a write may need to check historical inputs (a retained lead or a
    /// raw warm-up checkpoint, at any origin).
    #[inline]
    pub(super) fn has_retained_inputs(&self) -> bool {
        self.lead.is_some() || self.raw_checkpoints != 0
    }

    /// Validate incoming cells against the dtype they will share with the retained
    /// history. Only int64 into float64 can lose precision.
    pub(super) fn check_lead_values(&self, name: &str, col: &Column, from: usize, end: usize) -> Result<()> {
        if self.has_retained_inputs() {
            if let Some(value) = col.inexact_i64_for_float(from, end) {
                return self.check_history_integer(name, value);
            }
        }
        Ok(())
    }

    #[cold]
    pub(super) fn check_history_integer(&self, name: &str, value: i64) -> Result<()> {
        if self.lead.as_ref().filter(|lead| lead.len() > 0).and_then(|lead| lead.column(name))
            .is_some_and(|held| held.dtype().is_float())
        {
            return Err(lead_inexact(name, value));
        }
        for (cached, held) in self.raw_checkpoint_inputs(name) {
            if held.dtype().is_float() {
                return Err(checkpoint_dtype_error(name, cached, crate::DType::I64, format_args!(
                    "{value} is not exactly representable as F64"
                )));
            }
        }
        Ok(())
    }

    /// Whether column `name` may take `col` in place of its values: the lead's rows of
    /// it (the history before row 0, which no write changes) must read with `col`'s
    /// values in a lossless common dtype — else the write is refused before it is made.
    pub(super) fn check_lead_dtype(&self, name: &str, col: &Column) -> Result<()> {
        let Some(lead) = &self.lead else { return Ok(()) };
        let Some(held) = lead.column(name).filter(|_| lead.len() > 0) else {
            return Ok(());
        };
        self.check_lead_values(name, col, 0, col.len())?;
        held.slice(lead.from, lead.to)?.check_join_lossless(col).map_err(|e| {
            VolasError::DType(format!(
                "cannot replace column \"{name}\" with {} values: this frame's cached columns read \
                 its rows before the frame's first row, which hold {} values ({e})",
                col.dtype(),
                held.dtype()
            ))
        })
    }

    /// A whole-column replacement must still join every retained raw checkpoint.
    pub(super) fn check_checkpoint_dtype(&self, name: &str, col: &Column) -> Result<()> {
        if self.raw_checkpoints == 0 {
            return Ok(());
        }
        for (cached, held) in self.raw_checkpoint_inputs(name) {
            held.check_join_lossless(col).map_err(|error| checkpoint_dtype_error(name, cached, col.dtype(), error))?;
        }
        Ok(())
    }

    pub(super) fn changed_column_start(&self, name: &str) -> usize {
        let lead_start = self.lead.as_ref().filter(|lead| lead.column(name).is_some())
            .map_or(self.origin, |lead| self.origin - lead.len());
        self.computed.values().fold(lead_start, |start, meta| {
            let held = meta.checkpoint.iter().chain(&meta.pending)
                .filter(|point| point.reads_raw_column(name))
                .map(|point| point.binding().covered.start)
                .fold(start, usize::min);
            meta.anchors.raw_history_start(name).map_or(held, |start| start.min(held))
        })
    }

    fn raw_checkpoint_inputs<'a>(&'a self, name: &'a str) -> impl Iterator<Item = (&'a str, &'a Column)> {
        self.computed.iter().filter_map(move |(cached, meta)| {
            let point = meta.checkpoint.as_ref()?;
            let (_, held) = point.raw.iter().find(|(input, _)| input == name)?;
            Some((cached.as_ref(), held))
        })
    }

    /// Extra rows before `before_held` available from retained raw warm-up checkpoints
    /// when a selection advances past a raw checkpoint into a state checkpoint whose lead
    /// reaches past `self.lead`.
    #[cold]
    fn raw_checkpoint_lead_rows(&self, before_held: usize, missing: usize) -> usize {
        self.computed
            .values()
            .filter_map(|m| m.checkpoint.as_ref())
            .filter_map(|cp| {
                let (raw_start, raw_end) = cp.raw_span()?;
                (raw_end >= before_held && raw_start < before_held)
                    .then(|| (before_held - raw_start).min(missing))
            })
            .max()
            .unwrap_or(0)
    }

    #[cold]
    fn find_raw_checkpoint(&self, name: &str, before_held: usize) -> Option<(usize, &Column)> {
        self.computed
            .values()
            .filter_map(|m| m.checkpoint.as_ref())
            .filter_map(|cp| {
                let (raw_start, raw_end) = cp.raw_span()?;
                let (_, held) = cp.raw.iter().find(|(input, _)| input == name)?;
                (raw_end >= before_held && raw_start < before_held && held.len() == cp.raw_rows)
                    .then_some((raw_start, held))
            })
            .min_by_key(|&(raw_start, _)| raw_start)
    }

    /// How many data rows before row 0 this frame keeps in its lead (see the module docs).
    pub fn lead_rows(&self) -> usize {
        self.lead.as_ref().map_or(0, Lead::len)
    }

    /// `frame` — this frame's rows over some of its data columns (the frame a cached
    /// column recomputes over) — preceded by the last `rows` rows of this frame's lead
    /// (all of it when it holds fewer): the frame a recompute that reads before row 0 runs
    /// over, its row 0 at the absolute position of the first lead row it takes. A column
    /// the lead does not hold is missing on its rows; one whose dtype changed reads in the
    /// lossless common dtype. Its labels are positions (no computation reads labels).
    pub fn led(&self, frame: &DataFrame, rows: usize) -> Result<DataFrame> {
        self.materialize_lead(frame, rows, None, 0)
    }

    fn materialize_lead(
        &self, frame: &DataFrame, rows: usize, workspace: Option<&AdmittedWorkspace>, resident: u128,
    ) -> Result<DataFrame> {
        let Some(lead) = self.lead.as_ref().filter(|_| rows > 0) else {
            return Ok(frame.clone());
        };
        let take = rows.min(lead.len());
        let origin = frame.origin.checked_sub(take).ok_or_else(|| {
            VolasError::Shape(format!("lead of {take} rows exceeds origin {}", frame.origin))
        })?;
        let lead_range = (lead.to - take)..lead.to;
        let out_rows = frame.height.checked_add(take).ok_or_else(|| VolasError::Overflow("lead rows".into()))?;
        crate::index::admit_origin(origin, out_rows, false)?;
        let mut budget = match workspace {
            Some(workspace) => workspace.memory_budget(out_rows, resident)?,
            None => MemoryBudget::host_default(),
        };
        let source = self.source_for_selection(&self.computed, origin, out_rows, 0, &mut budget)?;
        let mut mat = MaterializationPlan::new("lead history bytes", out_rows);
        let width = frame.columns.len();
        let plan_size = size_of::<(JoinSegmentPlan, PlanSlot)>() as u128;
        budget.check_transient(width, width as u128 * plan_size, "lead join plans")?;
        let mut planned: Vec<(JoinSegmentPlan, PlanSlot)> = crate::reserve_rows(width, "lead join plans")?;
        let planning_bytes = planned.capacity() as u128 * plan_size;
        let planning_slot = mat.push(
            BufferKind::Overhead { bytes: planning_bytes }, SharingMode::Owned, Lifetime::Transient { stage: 0 },
        );
        let metadata_bytes = lead_frame_metadata_bytes(width);
        let metadata_slot = mat.push(
            BufferKind::Overhead { bytes: metadata_bytes }, SharingMode::Owned, Lifetime::Persistent,
        );
        for (name, col) in frame.names.iter().zip(&frame.columns) {
            let lead_seg = match lead.column(name) {
                Some(lc) => ColumnSegment::Slice(lc, lead_range.clone()),
                None => ColumnSegment::Missing(take),
            };
            let segs = [lead_seg, ColumnSegment::Slice(col, 0..col.len())];
            let join_plan = Column::plan_join_segments(&segs, col.dtype())?;
            let slot = mat.push(
                join_plan.buffer_kind(),
                SharingMode::Owned,
                Lifetime::Persistent,
            );
            planned.push((join_plan, slot));
        }
        let mut admitted = mat.admit(&mut budget)?;
        admitted.claim_external(planning_slot, planning_bytes);
        let mut columns = crate::reserve_rows(width, "lead frame columns")?;
        admitted.claim_external(metadata_slot, metadata_bytes);
        for ((name, col), (join_plan, slot)) in frame.names.iter().zip(&frame.columns).zip(planned) {
            let lead_seg = match lead.column(name) {
                Some(lc) => ColumnSegment::Slice(lc, lead_range.clone()),
                None => ColumnSegment::Missing(take),
            };
            let segs = [lead_seg, ColumnSegment::Slice(col, 0..col.len())];
            columns.push(Column::join_segments_admitted(&segs, join_plan, &mut admitted, slot)?);
        }
        admitted.finish();
        Ok(DataFrame {
            names: Arc::clone(&frame.names),
            name_to_idx: Arc::clone(&frame.name_to_idx),
            columns,
            index: Arc::new(crate::Index::positional(out_rows)?),
            height: out_rows,
            origin,
            computed: SeededHashMap::default(),
            first_computed: None,
            stale_by: super::STALE_BY_APPEND,
            lead: None,
            raw_checkpoints: 0,
            source,
        })
    }
}

/// Materialize the replay's lead and visible rows inside its request workspace.
#[doc(hidden)]
pub fn lead_frame_in(
    frame: &DataFrame, rows: usize, workspace: &AdmittedWorkspace, resident: u128,
) -> Result<DataFrame> {
    frame.materialize_lead(frame, rows, Some(workspace), resident)
}

/// Storage retained by a materialized lead in addition to its column buffers.
#[doc(hidden)]
pub fn lead_frame_metadata_bytes(width: usize) -> u128 {
    width as u128 * size_of::<Column>() as u128
        + (size_of::<crate::Index>() + 2 * size_of::<usize>()) as u128
}

#[cold]
fn checkpoint_dtype_error(name: &str, cached: &str, dtype: crate::DType, error: impl std::fmt::Display) -> VolasError {
    VolasError::DType(format!(
        "cannot write {dtype} values to column \"{name}\": cached column \"{cached}\" reads its checkpoint ({error})"
    ))
}

fn lead_inexact(name: &str, value: i64) -> VolasError {
    VolasError::DType(format!(
        "cannot write column \"{name}\": {value} is not exactly representable as float64, \
         the common dtype of its new values and its rows before the frame's first row"
    ))
}
