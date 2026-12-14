//! The lead of a [`LiveFrame`]: data rows just before row 0 that its cached columns
//! read to recompute their first rows.

use std::sync::Arc;

use volas_core::column::join::{ColumnSegment, JoinSegmentPlan};
use volas_core::materialization::{
    AdmittedPlan, AdmittedWorkspace, BufferKind, Lifetime, MaterializationPlan, MemoryBudget,
    PlanSlot, SharingMode,
};
use volas_core::{
    Buffer, Column, DType, Index, Result, SeededHashMap, Validity, VolasError,
};

use super::window::WindowState;
use super::{ComputedMeta, History, LiveFrame, StaleCause};

pub(super) struct HistoryCompat<'a> {
    dtype: DType,
    unchecked_i64: Vec<&'a Column>,
}

impl<'a> HistoryCompat<'a> {
    pub(super) fn of(column: &'a Column) -> Self {
        let mut unchecked_i64 = Vec::new();
        if column.dtype() == DType::I64 {
            unchecked_i64.push(column);
        }
        Self { dtype: column.dtype(), unchecked_i64 }
    }

    pub(super) fn admit(&mut self, column: &'a Column) -> Result<()> {
        let next = Column::history_join_dtype(self.dtype, column.dtype())?;
        if next == DType::F64 {
            for prev in self.unchecked_i64.drain(..) {
                if let Some(value) = prev.inexact_i64_for_float(0, prev.len()) {
                    return Err(volas_core::numeric::err_precision_loss(&value, volas_core::numeric::ExactTarget::F64));
                }
            }
            if let Some(value) = column.inexact_i64_for_float(0, column.len()) {
                return Err(volas_core::numeric::err_precision_loss(&value, volas_core::numeric::ExactTarget::F64));
            }
        } else if column.dtype() == DType::I64 {
            self.unchecked_i64.push(column);
        }
        self.dtype = next;
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub(super) struct Lead {
    name_to_idx: Arc<SeededHashMap<String, usize>>,
    columns: Vec<Option<Column>>,
    height: usize,
    from: usize,
    to: usize,
}

impl Lead {
    pub(super) fn metadata_bytes(&self) -> u128 {
        self.columns.capacity() as u128 * size_of::<Option<Column>>() as u128
    }

    pub(super) fn columns(&self) -> impl Iterator<Item = &Column> {
        self.columns.iter().flatten()
    }
}

fn wanted_of<'a>(metas: impl Iterator<Item = &'a ComputedMeta>, first: usize) -> usize {
    metas
        .filter(|m| m.since < first)
        .map(|m| match m.reach.history {
            History::Recursive => {
                let from = m.checkpoint.as_ref().map_or(m.since, |point| {
                    let resume = if point.state.is_some() { m.reach.resume } else { 0 };
                    (point.position() + 1).saturating_sub(resume.max(m.checkpoint_lead_rows))
                });
                first.saturating_sub(from.max(m.since))
            }
            _ => m.reach.lead().min(first - m.since),
        })
        .max()
        .unwrap_or(0)
}

fn wanted(computed: &SeededHashMap<Arc<str>, ComputedMeta>, first: usize) -> usize {
    wanted_of(computed.values(), first)
}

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
        if !seg.is_empty() {
            self.items[self.len] = seg;
            self.len += 1;
        }
    }

    #[inline]
    fn as_slice(&self) -> &[ColumnSegment<'a>] {
        &self.items[..self.len]
    }
}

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

    pub(super) fn shares_column(
        &self,
        col_idx: usize,
        frame: &LiveFrame,
        computed: &SeededHashMap<Arc<str>, ComputedMeta>,
    ) -> bool {
        match *self {
            LeadBeforePlan::Shared {
                data_count,
                raw_prefix,
                ..
            } => frame.is_data_column(col_idx, data_count, raw_prefix, computed),
            _ => false,
        }
    }
}

impl Lead {
    pub(super) fn holding(name_to_idx: Arc<SeededHashMap<String, usize>>, columns: Vec<Option<Column>>, rows: usize) -> Lead {
        Lead { name_to_idx, columns, height: rows, from: 0, to: rows }
    }

    pub(super) fn admit_export(&self, names: &[String]) -> Result<()> {
        if self.from == 0 && self.to == self.height {
            return Ok(());
        }
        volas_core::admit_column_bytes(
            self.len(),
            names.iter().filter_map(|name| self.column(name)),
            "lead history bytes",
            |c| c.slice_bytes(self.from, self.to),
        )
    }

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

    pub(super) fn len(&self) -> usize {
        self.to - self.from
    }

    pub(super) fn has_dense_suffix(
        &self, name: &str, rows: usize, gap: &impl Fn(&Column, usize) -> bool,
    ) -> bool {
        rows <= self.len() && self.column(name).is_some_and(|column| {
            (self.to - rows..self.to).all(|row| !gap(column, row))
        })
    }

    fn column(&self, name: &str) -> Option<&Column> {
        self.columns[*self.name_to_idx.get(name)?].as_ref()
    }

    pub(super) fn over(&self, frame: &LiveFrame) -> Lead {
        let held = |n: &String| {
            self.column(n).filter(|_| !frame.computed.contains_key(n.as_str())).cloned()
        };
        let columns = frame.frame.names().iter().map(held).collect();
        Lead { name_to_idx: frame.frame.name_to_idx_arc(), columns, ..*self }
    }

    fn trimmed(&self, rows: usize, budget: &mut MemoryBudget) -> Result<Option<Lead>> {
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
        let mut scope = budget.scope();
        let mut admitted = mat.admit(&mut scope)?;
        let columns = self
            .columns
            .iter()
            .zip(slots)
            .map(|(c, slot)| {
                c.as_ref()
                    .map(|col| {
                        col.slice_admitted(from, self.to, &mut admitted, slot.expect("planned lead slot"))
                    })
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        admitted.finish();
        scope.commit();
        Ok(Some(Lead { columns, height: rows, from: 0, to: rows, ..self.clone() }))
    }
}

impl LiveFrame {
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

    fn lead_column_segments<'a>(
        &'a self,
        col_idx: usize,
        start: usize,
        own: usize,
        older: usize,
        raw_older: usize,
    ) -> SegmentList<'a> {
        let mut segs = SegmentList::new();
        let name = &self.frame.names()[col_idx];
        let col = &self.frame.columns()[col_idx];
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

    pub(super) fn copied_slab_lead_rows(
        &self,
        start: usize,
        computed: &SeededHashMap<Arc<str>, ComputedMeta>,
    ) -> usize {
        let rows = wanted(computed, self.origin + start);
        if rows > 0
            && rows <= start
            && rows < self.frame.height() - rows
            && computed.len() < self.frame.width()
        {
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
        for (i, col) in self.frame.columns().iter().enumerate() {
            let from = if i < raw { start - lead_rows } else { start };
            values.extend_from_slice(&col.as_f64().expect("checked floats")[from..end]);
        }
        let owner = Arc::new(values);
        let width = self.frame.width();
        let mut columns = Vec::with_capacity(width);
        let mut history = Vec::with_capacity(width);
        for (i, col) in self.frame.columns().iter().enumerate() {
            let clean = col.known_has_nan() == Some(false);
            let input = col.known_input_fact();
            let buffer = |range| {
                let values = volas_core::Buffer::from_shared_known_range(
                    Arc::clone(&owner),
                    range,
                    clean,
                    input,
                )
                .expect("copied prefix slab range");
                Column::from_f64_buffer(values, volas_core::Validity::dense())
                    .expect("copied prefix slab column")
            };
            let from = if i < raw {
                i * (rows + lead_rows)
            } else {
                i * rows + raw * lead_rows
            };
            let visible = if i < raw { from + lead_rows } else { from };
            columns.push(buffer(visible..visible + rows));
            history.push((i < raw).then(|| buffer(from..from + lead_rows)));
        }
        let lead = Lead {
            name_to_idx: self.frame.name_to_idx_arc(),
            columns: history,
            height: lead_rows,
            from: 0,
            to: lead_rows,
        };
        Ok((columns, lead))
    }

    /// Finish the bounded copied slab, preserving the visible prefix and adding only
    /// raw operand rows. The caller checked that all columns are float64.
    pub(super) fn finish_copied_slab_lead(
        &self,
        start: usize,
        computed: &SeededHashMap<Arc<str>, ComputedMeta>,
        rows: usize,
        mut values: Vec<f64>,
    ) -> (Arc<Vec<f64>>, Option<Lead>) {
        if rows == 0 {
            return (Arc::new(values), None);
        }
        let data_count = self.frame.width() - computed.len();
        let raw_prefix = self.first_computed == Some(data_count);
        let data = |i: usize| self.is_data_column(i, data_count, raw_prefix, computed);
        let mut offset = values.len();
        for (i, col) in self.frame.columns().iter().enumerate() {
            if data(i) {
                values
                    .extend_from_slice(&col.as_f64().expect("checked floats")[start - rows..start]);
            }
        }
        let owner = Arc::new(values);
        let columns = self
            .frame
            .columns()
            .iter()
            .enumerate()
            .map(|(i, col)| {
                data(i).then(|| {
                    let range = offset..offset + rows;
                    offset += rows;
                    let buffer = volas_core::Buffer::from_shared_known_range(
                        Arc::clone(&owner),
                        range,
                        col.known_has_nan() == Some(false),
                        col.known_input_fact(),
                    )
                    .expect("copied lead slab range");
                    Column::from_f64_buffer(buffer, volas_core::Validity::dense())
                        .expect("copied lead slab column")
                })
            })
            .collect();
        let lead = Lead {
            name_to_idx: self.frame.name_to_idx_arc(),
            columns,
            height: rows,
            from: 0,
            to: rows,
        };
        (owner, Some(lead))
    }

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
        let width = self.frame.width();
        let height = self.frame.height();
        let cols = self.frame.columns();
        let data_count = width.saturating_sub(computed.len());
        let raw_prefix = self.first_computed == Some(data_count);
        if older == 0 && raw_older == 0 && 2 * own >= height {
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
            && cols.iter().all(|col| col.dtype() == DType::F64 && !col.has_missing())
        {
            let total = own
                .checked_mul(data_count)
                .ok_or_else(|| {
                volas_core::materialization::reservation_error(own, "float lead values")
            })?;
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
        let is_data = |i: usize| self.is_data_column(i, data_count, raw_prefix, computed);
        let mut columns = Vec::with_capacity(cols.len());
        for (i, col) in cols.iter().enumerate() {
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

    pub(super) fn execute_lead_before(
        &self,
        plan: LeadBeforePlan,
        computed: &SeededHashMap<Arc<str>, ComputedMeta>,
        admitted: &mut AdmittedPlan,
    ) -> Result<Option<Lead>> {
        let name_to_idx = self.frame.name_to_idx_arc();
        let cols = self.frame.columns();
        match plan {
            LeadBeforePlan::Empty => Ok(None),
            LeadBeforePlan::Shared {
                start,
                own,
                data_count,
                raw_prefix,
            } => {
                let data = |i: usize| self.is_data_column(i, data_count, raw_prefix, computed);
                let columns = cols
                    .iter()
                    .enumerate()
                    .map(|(i, c)| data(i).then(|| c.clone()))
                    .collect();
                Ok(Some(Lead {
                    name_to_idx,
                    columns,
                    height: self.frame.height(),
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
                let data = |i: usize| self.is_data_column(i, data_count, raw_prefix, computed);
                let mut values = admitted.alloc_vec::<f64>(slot, total)?;
                for (i, col) in cols.iter().enumerate() {
                    if data(i) {
                        values.extend_from_slice(&col.as_f64().expect("checked floats")[start - own..start]);
                    }
                }
                let owner = Arc::new(values);
                let mut offset = 0;
                let mut columns = Vec::with_capacity(cols.len());
                for (i, col) in cols.iter().enumerate() {
                    if data(i) {
                        let from = offset;
                        offset += own;
                        let buffer = Buffer::from_shared_known_range(
                            Arc::clone(&owner),
                            from..offset,
                            col.known_has_nan() == Some(false),
                            col.known_input_fact(),
                        )
                        .expect("copied slab range");
                        columns.push(Some(Column::from_f64_buffer(buffer, Validity::dense())?));
                    } else {
                        columns.push(None);
                    }
                }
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

    pub(super) fn prepared_trimmed_lead(
        &self,
        excluded: impl Fn(&str) -> bool,
        budget: &mut MemoryBudget,
    ) -> Result<Option<Option<Lead>>> {
        let Some(lead) = &self.lead else {
            return Ok(None);
        };
        let remaining = wanted_of(
            self.computed.iter().filter(|(k, _)| !excluded(k.as_ref())).map(|(_, m)| m),
            self.origin,
        );
        if remaining < lead.len() {
            Ok(Some(lead.trimmed(remaining, budget)?))
        } else {
            Ok(None)
        }
    }

    pub(super) fn retrim_lead(&mut self, budget: &mut MemoryBudget) -> Result<()> {
        if let Some(lead) = &self.lead {
            let wanted = wanted(&self.computed, self.origin);
            if wanted < lead.len() {
                self.lead = lead.trimmed(wanted, budget)?;
            }
        }
        Ok(())
    }

    pub(super) fn discard_raw_lead_column(&mut self, name: &str) {
        if let Some(lead) = &mut self.lead {
            if let Some(&pos) = lead.name_to_idx.get(name) {
                lead.columns[pos] = None;
            }
        }
    }

    #[inline]
    pub(super) fn has_retained_inputs(&self) -> bool {
        self.lead.is_some() || self.raw_checkpoints != 0
    }

    pub(super) fn check_lead_values(&self, name: &str, col: &Column, from: usize, end: usize) -> Result<()> {
        if self.has_retained_inputs() {
            if let Some(value) = col.inexact_i64_for_float(from, end) {
                return self.check_history_integer(name, value);
            }
        }
        Ok(())
    }

    #[cold]
    /// Validate an `i64` cell value against retained floating-point lead or raw
    /// checkpoint history for column `name`.
    #[doc(hidden)]
    pub fn check_history_integer(&self, name: &str, value: i64) -> Result<()> {
        if volas_core::numeric::in_f64_domain(value) {
            return Ok(());
        }
        if self.lead.as_ref().filter(|lead| lead.len() > 0).and_then(|lead| lead.column(name))
            .is_some_and(|held| held.dtype().is_float())
        {
            return Err(lead_inexact(name, value));
        }
        for (cached, held) in self.raw_checkpoint_inputs(name) {
            if held.dtype().is_float() {
                return Err(checkpoint_error(
                    name, cached, DType::I64,
                    volas_core::numeric::err_precision_loss(&value, volas_core::numeric::ExactTarget::F64),
                ));
            }
        }
        Ok(())
    }

    pub(super) fn check_lead_dtype(&self, name: &str, col: &Column) -> Result<()> {
        let Some(lead) = &self.lead else { return Ok(());
        };
        let Some(held) = lead.column(name).filter(|_| lead.len() > 0) else {
            return Ok(());
        };
        self.check_lead_values(name, col, 0, col.len())?;
        held.slice(lead.from, lead.to)?.check_join_lossless(col).map_err(|e| {
            let new_dtype = col.dtype();
            let old_dtype = held.dtype();
            e.map_message(|m| {
                format!(
                    "cannot replace column \"{name}\" with {new_dtype} values: this frame's cached columns read \
                     its rows before the frame's first row, which hold {old_dtype} values ({m})"
                )
            })
        })
    }

    pub(super) fn check_checkpoint_dtype(&self, name: &str, col: &Column) -> Result<()> {
        if self.raw_checkpoints == 0 {
            return Ok(());
        }
        for (cached, held) in self.raw_checkpoint_inputs(name) {
            held.check_join_lossless(col).map_err(|error| checkpoint_error(name, cached, col.dtype(), error))?;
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

    #[inline]
    fn is_data_column(
        &self,
        i: usize,
        data_count: usize,
        raw_prefix: bool,
        computed: &SeededHashMap<Arc<str>, ComputedMeta>,
    ) -> bool {
        if raw_prefix {
            i < data_count
        } else {
            self.first_computed.is_none_or(|first| i < first)
                || !computed.contains_key(self.frame.names()[i].as_str())
        }
    }

    #[doc(hidden)]
    pub fn lead_rows(&self) -> usize {
        self.lead.as_ref().map_or(0, Lead::len)
    }

    #[doc(hidden)]
    pub fn led_in(
        &self,
        target: &LiveFrame,
        rows: usize,
        budget: &mut MemoryBudget,
    ) -> Result<LiveFrame> {
        self.materialize_lead_in(target, rows, budget)
    }

    fn materialize_lead_in(
        &self,
        target: &LiveFrame,
        rows: usize,
        budget: &mut MemoryBudget,
    ) -> Result<LiveFrame> {
        let Some(lead) = self.lead.as_ref().filter(|_| rows > 0) else {
            return target.try_clone(budget);
        };
        let take = rows.min(lead.len());
        let origin = target.origin.checked_sub(take).ok_or_else(|| {
            VolasError::Shape(format!("lead of {take} rows exceeds origin {}", target.origin))
        })?;
        let lead_range = (lead.to - take)..lead.to;
        let out_rows = target.frame.height().checked_add(take).ok_or_else(|| VolasError::Overflow("lead rows".into()))?;
        WindowState::admit_origin(origin, out_rows, false)?;
        let mut scope = budget.scope();
        let source = self.source_for_selection(&self.computed, origin, out_rows, 0, &mut scope)?;
        let mut mat = MaterializationPlan::new("lead history bytes", out_rows);
        let width = target.frame.width();
        let plan_size = size_of::<(JoinSegmentPlan, PlanSlot)>() as u128;
        scope.check_transient(width, width as u128 * plan_size, "lead join plans")?;
        let mut planned: Vec<(JoinSegmentPlan, PlanSlot)> = volas_core::reserve_rows(width, "lead join plans")?;
        let planning_bytes = planned.capacity() as u128 * plan_size;
        let planning_slot = mat.push(
            BufferKind::Overhead { bytes: planning_bytes }, SharingMode::Owned, Lifetime::Transient { stage: 0 },
        );
        let metadata_bytes = lead_frame_metadata_bytes(width);
        let metadata_slot = mat.push(
            BufferKind::Overhead { bytes: metadata_bytes }, SharingMode::Owned, Lifetime::Persistent,
        );
        // Keep the execution dtype equal to the target's dtype whenever the held
        // values can be represented exactly. Otherwise the original segments
        // still need a common lossless dtype.
        let mut cast_scope = scope.scope();
        let casts_bytes = width as u128 * size_of::<Option<Column>>() as u128;
        cast_scope.charge_persistent(width, casts_bytes, "lead cast directory")?;
        let mut casts = volas_core::reserve_rows(width, "lead cast directory")?;
        for (name, col) in target.frame.names().iter().zip(target.frame.columns()) {
            let cast = match lead.column(name) {
                Some(held) if held.dtype() != col.dtype() && held.dtype().is_numeric() && col.dtype().is_numeric() => {
                    let held = held.slice(lead_range.start, lead_range.end)?;
                    let cast = cast_scope.transient(|cast_budget| held.convert_lossless(col.dtype(), cast_budget));
                    match cast {
                        Ok(cast) if super::computed::same_indicator_f64_prefix(&held, &cast, take) => {
                            let existing = held.allocated_bytes();
                            let both = volas_core::DataFrame::allocated_storage_bytes([&held, &cast], None);
                            cast_scope.charge_persistent(take, both - existing, "exact lead cast")?;
                            Some(cast)
                        }
                        Ok(_) | Err(VolasError::PrecisionLoss(_) | VolasError::Overflow(_) | VolasError::DType(_) | VolasError::InvalidCastValue(_)) => None,
                        Err(error) => return Err(error),
                    }
                }
                _ => None,
            };
            casts.push(cast);
        }
        let leading = |pos: usize, name: &str| match &casts[pos] {
            Some(cast) => ColumnSegment::Slice(cast, 0..take),
            None => lead.column(name).map_or(ColumnSegment::Missing(take), |column| {
                ColumnSegment::Slice(column, lead_range.clone())
            }),
        };
        for (pos, (name, col)) in target.frame.names().iter().zip(target.frame.columns()).enumerate() {
            let segs = [leading(pos, name), ColumnSegment::Slice(col, 0..col.len())];
            let join_plan = Column::plan_join_segments(&segs, col.dtype())?;
            let slot = mat.push(
                join_plan.buffer_kind(),
                SharingMode::Owned,
                Lifetime::Persistent,
            );
            planned.push((join_plan, slot));
        }
        let mut admitted = mat.admit(&mut cast_scope)?;
        admitted.claim_external(planning_slot, planning_bytes);
        let mut columns = volas_core::reserve_rows(width, "lead frame columns")?;
        admitted.claim_external(metadata_slot, metadata_bytes);
        for (pos, ((name, col), (join_plan, slot))) in target.frame.names().iter()
            .zip(target.frame.columns()).zip(planned).enumerate()
        {
            let segs = [leading(pos, name), ColumnSegment::Slice(col, 0..col.len())];
            columns.push(Column::join_segments_admitted(&segs, join_plan, &mut admitted, slot)?);
        }
        admitted.finish();
        let frame = target.frame.same_schema(columns, Index::positional(out_rows)?)?;
        drop(casts);
        drop(cast_scope);
        scope.charge_persistent(out_rows, frame.allocated_bytes() + metadata_bytes, "lead history bytes")?;
        scope.commit();
        Ok(LiveFrame {
            frame,
            computed: SeededHashMap::default(),
            first_computed: None,
            origin,
            stale_by: StaleCause::Append,
            lead: None,
            raw_checkpoints: 0,
            source,
            window: None,
            reservation: volas_core::materialization::MemoryReservation::untracked(),
        })
    }
}

pub(crate) fn lead_frame_in(
    frame: &LiveFrame, rows: usize, workspace: &AdmittedWorkspace, resident: u128,
) -> Result<LiveFrame> {
    let Some(lead) = frame.lead.as_ref().filter(|_| rows > 0) else {
        let mut budget = workspace.sub_budget(frame.frame.height(), resident)?;
        return frame.try_clone(&mut budget);
    };
    let take = rows.min(lead.len());
    let out_rows = frame.frame.height().checked_add(take).ok_or_else(|| VolasError::Overflow("lead rows".into()))?;
    let mut budget = workspace.sub_budget(out_rows, resident)?;
    frame.materialize_lead_in(frame, rows, &mut budget)
}

pub(crate) fn lead_frame_metadata_bytes(width: usize) -> u128 {
    width as u128 * size_of::<Column>() as u128
        + (size_of::<Index>() + 2 * size_of::<usize>()) as u128
}

#[cold]
fn checkpoint_error(name: &str, cached: &str, dtype: DType, error: VolasError) -> VolasError {
    error.map_message(|m| {
        format!(
            "cannot write {dtype} values to column \"{name}\": cached column \"{cached}\" reads its checkpoint ({m})"
        )
    })
}

fn lead_inexact(name: &str, value: i64) -> VolasError {
    volas_core::numeric::err_precision_loss(&value, volas_core::numeric::ExactTarget::F64).map_message(|m| {
        format!(
            "cannot write column \"{name}\": {m}, \
             the common dtype of its new values and its rows before the frame's first row"
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use volas_compute::IndicatorOptions;
    use volas_core::DataFrame;

    #[test]
    fn narrowed_execution_keeps_recursive_history_with_window_lead() {
        let sample = |row: usize| if row == 0 { 8.0 } else { row as f64 };
        let data = |from, to, narrowed| {
            let values = if narrowed {
                Column::i32((from..to).map(|row| sample(row) as i32).collect())
            } else {
                Column::f64((from..to).map(sample).collect())
            };
            DataFrame::new(vec!["close".into()], vec![values], None).unwrap()
        };
        for delayed in [false, true] {
            let mut budget = MemoryBudget::host_default();
            let mut live = LiveFrame::bounded(
                data(0, 40, false), 6, &["ema:3", "ma:4"], IndicatorOptions::default(), &mut budget,
            ).unwrap();
            let (start, rows) = live.logical_range();
            let first = live.origin() + start;
            let values = data(first, first + rows, true).column("close").unwrap().clone();
            live.assign_column_with_tf("close", values, None, &mut budget).unwrap();
            if !delayed {
                live.refresh_cached(None, &mut budget).unwrap();
            }
            live.append_rows(&data(40, 55, true), &mut budget).unwrap();
            live.refresh_cached(None, &mut budget).unwrap();
            let mut ema = (sample(0) + sample(1) + sample(2)) / 3.0;
            let ema_col = live.frame().column("ema:3").unwrap();
            let (start, rows) = live.logical_range();
            for absolute in 3..55 {
                ema += (sample(absolute) - ema) * 0.5;
                if (live.origin() + start..live.origin() + start + rows).contains(&absolute) {
                    let row = absolute - live.origin();
                    assert!(ema_col.is_valid(row));
                    assert_eq!(ema_col.get_f64(row).to_bits(), ema.to_bits(), "{absolute}, {delayed}");
                }
            }
            assert!(!live.is_stale_by_write());
        }
    }
}
