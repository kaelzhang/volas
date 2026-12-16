//! The lead of a [`LiveFrame`]: data rows just before row 0 that its cached columns
//! read to recompute their first rows.

use std::sync::Arc;

use volas_core::materialization::state::StateShare;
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
    name_to_idx: StateShare<SeededHashMap<String, usize>>,
    columns: Vec<Option<Column>>,
    height: usize,
    from: usize,
    to: usize,
}

impl Lead {
    pub(super) fn recorded_name(&self, name: &str) -> bool {
        self.name_to_idx.contains_key(name)
    }

    pub(super) fn metadata_bytes(&self) -> u128 {
        self.columns.capacity() as u128 * size_of::<Option<Column>>() as u128
    }

    pub(super) fn columns(&self) -> impl Iterator<Item = &Column> {
        self.columns.iter().flatten()
    }
}

fn wanted_of<'a>(metas: impl Iterator<Item = &'a ComputedMeta>, first: usize, bounded: bool) -> usize {
    metas
        .filter(|m| m.since < first)
        .map(|m| {
            if let Some(point) = m.checkpoint.as_ref().filter(|point| bounded && point.observation_positions().is_some()) {
                return first.saturating_sub(point.binding().covered.end);
            }
            match m.reach.history {
                History::Recursive => {
                    let from = m.checkpoint.as_ref().map_or(m.since, |point| {
                        let resume = if point.state.is_some() { m.reach.resume } else { 0 };
                        (point.position() + 1).saturating_sub(resume.max(m.checkpoint_lead_rows))
                    });
                    first.saturating_sub(from.max(m.since))
                }
                _ => m.reach.lead().min(first - m.since),
            }
        })
        .max()
        .unwrap_or(0)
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
    pub(super) fn holding(name_to_idx: StateShare<SeededHashMap<String, usize>>, columns: Vec<Option<Column>>, rows: usize) -> Lead {
        Lead { name_to_idx, columns, height: rows, from: 0, to: rows }
    }

    pub(super) fn export_in(
        &self, names: &[String], budget: &mut volas_core::BudgetScope<'_>,
    ) -> Result<Vec<(String, Column)>> {
        let columns = || names.iter().filter_map(|name| self.column(name).map(|col| (name, col)));
        let count = columns().count();
        let role = "continuation lead";
        let directory = count as u128 * size_of::<(String, Column)>() as u128;
        let whole = self.from == 0 && self.to == self.height;
        let peak = columns().fold(directory, |bytes, (name, column)| {
            let copy = if whole { 0 } else { column.slice_bytes(self.from, self.to) };
            bytes.saturating_add(name.len() as u128).saturating_add(copy)
        });
        budget.check_transient(self.len(), peak, role)?;
        budget.charge_persistent(count, directory, role)?;
        let mut out = volas_core::reserve_rows(count, role)?;
        for (name, column) in columns() {
            budget.charge_persistent(self.len(), name.len() as u128, role)?;
            let column = if whole {
                column.clone()
            } else {
                let workspace = budget.workspace(role);
                let column = crate::exec::slice_operand(column, self.from, self.to, &workspace)?;
                budget.charge_persistent(self.len(), column.allocated_bytes(), role)?;
                column
            };
            out.push((name.clone(), column));
        }
        Ok(out)
    }

    pub(super) fn len(&self) -> usize {
        self.to - self.from
    }

    fn column(&self, name: &str) -> Option<&Column> {
        self.columns[*self.name_to_idx.get().get(name)?].as_ref()
    }

    pub(super) fn over(&self, frame: &LiveFrame) -> Lead {
        let held = |n: &String| {
            self.column(n).filter(|_| !frame.computed.contains_key(n.as_str())).cloned()
        };
        let columns = frame.frame.names().iter().map(held).collect();
        Lead { name_to_idx: frame.frame.name_directory(), columns, ..*self }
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
        let wanted = wanted_of(computed.values(), first, self.window.is_some());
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
        let rows = wanted_of(computed.values(), self.origin + start, self.window.is_some());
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
            name_to_idx: self.frame.name_directory(),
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
            name_to_idx: self.frame.name_directory(),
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
                volas_core::materialization::capacity_overflow("float lead values")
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
        let name_to_idx = self.frame.name_directory();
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
            self.window.is_some(),
        );
        if remaining < lead.len() {
            Ok(Some(lead.trimmed(remaining, budget)?))
        } else {
            Ok(None)
        }
    }

    pub(super) fn retrim_lead(&mut self, budget: &mut MemoryBudget) -> Result<()> {
        if let Some(lead) = &self.lead {
            let wanted = wanted_of(self.computed.values(), self.origin, self.window.is_some());
            if wanted < lead.len() {
                self.lead = lead.trimmed(wanted, budget)?;
            }
        }
        Ok(())
    }

    pub(super) fn discard_raw_lead_column(&mut self, name: &str) {
        if let Some(lead) = &mut self.lead {
            if let Some(&pos) = lead.name_to_idx.get().get(name) {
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
        let segments = [ColumnSegment::Slice(held, lead.from..lead.to), ColumnSegment::Slice(col, 0..col.len())];
        Column::plan_join_segments(&segments, col.dtype()).map(|_| ()).map_err(|e| {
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
                if cp.observation_positions().is_some() {
                    return None;
                }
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
                if cp.observation_positions().is_some() {
                    return None;
                }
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

}

mod selection;
pub(crate) use selection::lead_frame_in;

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
