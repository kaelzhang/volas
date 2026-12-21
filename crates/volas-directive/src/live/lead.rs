//! Retained lead rows just before row 0 of a [`LiveFrame`] so cached directives
//! can evaluate or replay their first rows after slicing or compaction.

use volas_core::column::ColumnSegment;
use volas_core::materialization::{
    AdmittedArc, AdmittedHashMap, AdmittedString, AdmittedVec, AllocLayout, AllocPlan, AllocSink,
    ArcLayout, BudgetScope, BufferLayout, HashMapLayout, StringLayout, Utf8BufferLayout,
    ValidityLayout, VecLayout,
};
use volas_core::{Column, DType, DataFrame, Index, MemoryBudget, Result};

use super::{ComputedMeta, History, LiveFrame};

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
        Self {
            dtype: column.dtype(),
            unchecked_i64,
        }
    }

    pub(super) fn admit(&mut self, column: &'a Column) -> Result<()> {
        self.admit_range(column, 0, column.len())
    }

    pub(super) fn admit_range(&mut self, column: &'a Column, start: usize, end: usize) -> Result<()> {
        let next = Column::history_join_dtype(self.dtype, column.dtype())?;
        if next == DType::F64 {
            for prev in self.unchecked_i64.drain(..) {
                if let Some(value) = prev.inexact_i64_for_float(0, prev.len()) {
                    return Err(volas_core::numeric::err_precision_loss(
                        &value,
                        volas_core::numeric::ExactTarget::F64,
                    ));
                }
            }
            if let Some(value) = column.inexact_i64_for_float(start, end) {
                return Err(volas_core::numeric::err_precision_loss(
                    &value,
                    volas_core::numeric::ExactTarget::F64,
                ));
            }
        } else if column.dtype() == DType::I64 {
            self.unchecked_i64.push(column);
        }
        self.dtype = next;
        Ok(())
    }
}

pub(crate) fn join_segments_plan(segments: &[ColumnSegment<'_>]) -> Result<AllocPlan> {
    let spec = Column::plan_join_segments(segments, DType::F64)?;
    let n = spec.total_len;
    let mut plan = AllocPlan::empty();
    match spec.dtype {
        DType::F64 => {
            plan.output(BufferLayout::<f64>::new(n))?;
        }
        DType::I64 | DType::Datetime => {
            plan.output(BufferLayout::<i64>::new(n))?;
        }
        DType::F32 => {
            plan.output(BufferLayout::<f32>::new(n))?;
        }
        DType::I32 => {
            plan.output(BufferLayout::<i32>::new(n))?;
        }
        DType::Bool => {
            plan.output(BufferLayout::<bool>::new(n))?;
        }
        DType::Utf8 => {
            let payload = usize::try_from(spec.str_payload)
                .map_err(|_| volas_core::materialization::capacity_overflow("string bytes"))?;
            plan.output(Utf8BufferLayout::new(n, payload))?;
        }
    }
    if spec.has_nulls {
        plan.output(ValidityLayout::new(n))?;
    }
    Ok(plan)
}

#[derive(Clone)]
pub(crate) struct JoinSegmentsLayout<'a> {
    segments: [Option<ColumnSegment<'a>>; 2],
    count: usize,
    bytes: u128,
}

impl<'a> JoinSegmentsLayout<'a> {
    pub(crate) fn one(seg: ColumnSegment<'a>) -> Result<Self> {
        let bytes = join_segments_plan(std::slice::from_ref(&seg))?.peak_bytes();
        Ok(Self {
            segments: [Some(seg), None],
            count: 1,
            bytes,
        })
    }

    pub(crate) fn two(first: ColumnSegment<'a>, second: ColumnSegment<'a>) -> Result<Self> {
        let bytes = join_segments_plan(&[first.clone(), second.clone()])?.peak_bytes();
        Ok(Self {
            segments: [Some(first), Some(second)],
            count: 2,
            bytes,
        })
    }
}

impl<'a> AllocLayout for JoinSegmentsLayout<'a> {
    type Output = Column;

    fn exact_bytes(&self) -> Result<u128> {
        Ok(self.bytes)
    }

    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Column> {
        match self.count {
            1 => {
                let [Some(s0), _] = self.segments else {
                    unreachable!("one segment")
                };
                volas_core::column::join::join_segments_in(&[s0], sink)
            }
            2 => {
                let [Some(s0), Some(s1)] = self.segments else {
                    unreachable!("two segments")
                };
                volas_core::column::join::join_segments_in(&[s0, s1], sink)
            }
            _ => volas_core::column::join::join_segments_in(&[], sink),
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Lead {
    columns: Option<AdmittedArc<AdmittedHashMap<String, Column>>>,
    len: usize,
    from: usize,
    to: usize,
}

impl Lead {
    pub(super) fn new_in(
        columns: AdmittedHashMap<String, Column>,
        len: usize,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<Self> {
        let columns = if columns.is_empty() {
            None
        } else {
            Some(sink.arc(columns)?)
        };
        Ok(Self {
            columns,
            len,
            from: 0,
            to: len,
        })
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn from(&self) -> usize {
        self.from
    }

    pub(super) fn to(&self) -> usize {
        self.to
    }

    fn is_whole(&self) -> bool {
        self.from == 0
            && self
                .columns
                .as_ref()
                .and_then(|cols| cols.iter().next())
                .is_none_or(|(_, col)| self.to == col.len())
    }

    pub(super) fn column(&self, name: &str) -> Option<&Column> {
        self.columns.as_ref().and_then(|cols| cols.get(name))
    }

    pub(super) fn is_empty_columns(&self) -> bool {
        self.columns.as_ref().is_none_or(|cols| cols.is_empty())
    }

    pub(super) fn admit_storage_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        let Some(columns) = &self.columns else {
            return Ok(());
        };
        columns.owner().admit_in(scope)?;
        for (_, col) in columns.iter() {
            col.admit_storage_in(scope)?;
        }
        Ok(())
    }

    pub(super) fn export_ordered_in(
        &self,
        names: &[String],
        scope: &mut BudgetScope<'_>,
    ) -> Result<AdmittedVec<(String, Column)>> {
        let Some(columns) = &self.columns else {
            return Ok(AdmittedVec::empty());
        };
        let count = names
            .iter()
            .filter(|name| columns.contains_key(name.as_str()))
            .count();
        let whole = self.is_whole();
        if whole {
            let mut sink = scope.sink("lead export");
            let mut out = sink.vec::<(String, Column)>(count)?;
            for name in names {
                if let Some(col) = columns.get(name.as_str()) {
                    out.try_push((name.clone(), col.clone()), &mut sink)?;
                }
            }
            return Ok(out);
        }
        let mut plan = AllocPlan::empty();
        let out_tok = plan.output(VecLayout::<(String, Column)>::new(count))?;
        for name in names {
            if let Some(col) = columns.get(name.as_str()) {
                plan.include(&join_segments_plan(&[ColumnSegment::Slice(
                    col,
                    self.from..self.to,
                )])?)?;
            }
        }
        let funded = plan.fund(scope, "lead export bytes", self.len)?;
        let mut out = funded.alloc(out_tok)?;
        for name in names {
            if let Some(col) = columns.get(name.as_str()) {
                let mut step_plan = AllocPlan::empty();
                let col_tok = step_plan.output(JoinSegmentsLayout::one(ColumnSegment::Slice(
                    col,
                    self.from..self.to,
                ))?)?;
                let sliced = funded.alloc(col_tok)?;
                out.push_reserved((name.clone(), sliced));
            }
        }
        Ok(out)
    }

    pub(super) fn over_in(
        &self,
        frame: &LiveFrame,
        budget: &mut MemoryBudget,
    ) -> Result<Option<Self>> {
        if self.len == 0 {
            return Ok(None);
        }
        let Some(src_columns) = &self.columns else {
            return Ok(Some(Self {
                columns: None,
                len: self.len,
                from: self.from,
                to: self.to,
            }));
        };
        let count = frame
            .frame
            .names()
            .iter()
            .filter(|name| !frame.is_computed(name) && src_columns.contains_key(name.as_str()))
            .count();
        if count == 0 {
            return Ok(Some(Self {
                columns: None,
                len: self.len,
                from: self.from,
                to: self.to,
            }));
        }
        let mut plan = AllocPlan::empty();
        let map_tok = plan.output(HashMapLayout::<String, Column>::new(count))?;
        let arc_tok = plan.output(ArcLayout::<AdmittedHashMap<String, Column>>::new())?;
        let mut scope = budget.scope();
        let columns = {
            let funded = plan.fund(&mut scope, "lead history map", count)?;
            let mut map = funded.alloc(map_tok)?;
            let arc_slot = funded.alloc(arc_tok)?;
            let mut growth = funded.growth_sink();
            for name in frame.frame.names() {
                if !frame.is_computed(name) {
                    if let Some(col) = src_columns.get(name.as_str()) {
                        map.try_insert(name.clone(), col.clone(), &mut growth)?;
                    }
                }
            }
            arc_slot.init(map)
        };
        scope.commit();
        Ok(Some(Self {
            columns: Some(columns),
            len: self.len,
            from: self.from,
            to: self.to,
        }))
    }

    pub(super) fn trimmed(&self, keep: usize, budget: &mut MemoryBudget) -> Result<Option<Self>> {
        let keep = keep.min(self.len);
        if keep == 0 {
            return Ok(None);
        }
        if keep == self.len {
            return Ok(Some(self.clone()));
        }
        let start = self.to - keep;
        let Some(src_columns) = &self.columns else {
            return Ok(Some(Self {
                columns: None,
                len: keep,
                from: start,
                to: self.to,
            }));
        };
        let can_share = src_columns
            .iter()
            .next()
            .is_some_and(|(_, col)| keep.saturating_mul(2) >= col.len());
        if can_share {
            return Ok(Some(Self {
                columns: Some(src_columns.clone()),
                len: keep,
                from: start,
                to: self.to,
            }));
        }
        let mut plan = AllocPlan::empty();
        let map_tok = plan.output(HashMapLayout::<String, Column>::new(src_columns.len()))?;
        let arc_tok = plan.output(ArcLayout::<AdmittedHashMap<String, Column>>::new())?;
        for (_, col) in src_columns.iter() {
            plan.include(&join_segments_plan(&[ColumnSegment::Slice(
                col,
                start..self.to,
            )])?)?;
        }
        let mut scope = budget.scope();
        let columns = {
            let funded = plan.fund(&mut scope, "lead trim bytes", keep)?;
            let mut map = funded.alloc(map_tok)?;
            let arc_slot = funded.alloc(arc_tok)?;
            for (name, col) in src_columns.iter() {
                let mut step_plan = AllocPlan::empty();
                let col_tok = step_plan.output(JoinSegmentsLayout::one(ColumnSegment::Slice(
                    col,
                    start..self.to,
                ))?)?;
                let sliced = funded.alloc(col_tok)?;
                map.try_insert(name.clone(), sliced, &mut funded.growth_sink())?;
            }
            arc_slot.init(map)
        };
        scope.commit();
        Ok(Some(Self {
            columns: Some(columns),
            len: keep,
            from: 0,
            to: keep,
        }))
    }

    pub(super) fn extended_from_frame_plan(
        existing: Option<&Self>,
        frame: &LiveFrame,
        drop_rows: usize,
        want: usize,
    ) -> Result<AllocPlan> {
        let existing_len = existing.map_or(0, Self::len);
        let available = existing_len + drop_rows;
        let keep = want.min(available);
        if keep == 0 {
            return Ok(AllocPlan::empty());
        }
        let from_frame = keep.min(drop_rows);
        let from_existing = keep - from_frame;
        let frame_start = drop_rows - from_frame;
        if from_existing == 0 && from_frame.saturating_mul(2) >= frame.frame.height() {
            return Ok(AllocPlan::empty());
        }
        if from_frame == 0
            && existing.is_some_and(|prev| {
                prev.columns
                    .as_ref()
                    .and_then(|cols| cols.iter().next())
                    .is_some_and(|(_, col)| keep.saturating_mul(2) >= col.len())
            })
        {
            return Ok(AllocPlan::empty());
        }
        let existing_end = existing.map_or(0, Self::to);
        let existing_start = existing_end - from_existing;
        let mut plan = AllocPlan::empty();
        for (name, col) in frame.frame.names().iter().zip(frame.frame.columns()) {
            if frame.is_computed(name) {
                continue;
            }
            let col_plan = match (from_existing, existing.and_then(|l| l.column(name)), from_frame) {
                (0, _, f) => join_segments_plan(&[ColumnSegment::Slice(
                    col,
                    frame_start..frame_start + f,
                )])?,
                (e, Some(prev), 0) => join_segments_plan(&[ColumnSegment::Slice(
                    prev,
                    existing_start..existing_start + e,
                )])?,
                (e, Some(prev), f) => join_segments_plan(&[
                    ColumnSegment::Slice(prev, existing_start..existing_start + e),
                    ColumnSegment::Slice(col, frame_start..frame_start + f),
                ])?,
                (e, None, f) => join_segments_plan(&[
                    ColumnSegment::Missing(e),
                    ColumnSegment::Slice(col, frame_start..frame_start + f),
                ])?,
            };
            plan.include(&col_plan)?;
        }
        Ok(plan)
    }

    pub(super) fn extended_from_frame(
        existing: Option<&Self>,
        frame: &LiveFrame,
        drop_rows: usize,
        want: usize,
        budget: &mut MemoryBudget,
    ) -> Result<Option<Self>> {
        let existing_len = existing.map_or(0, Self::len);
        let available = existing_len + drop_rows;
        let keep = want.min(available);
        if keep == 0 {
            return Ok(None);
        }
        let from_frame = keep.min(drop_rows);
        let from_existing = keep - from_frame;
        let frame_start = drop_rows - from_frame;
        let data_count = frame
            .frame
            .names()
            .iter()
            .filter(|name| !frame.is_computed(name))
            .count();
        if from_existing == 0 && from_frame.saturating_mul(2) >= frame.frame.height() {
            if data_count == 0 {
                return Ok(Some(Self {
                    columns: None,
                    len: keep,
                    from: frame_start,
                    to: frame_start + from_frame,
                }));
            }
            let mut scope = budget.scope();
            let columns = {
                let mut sink = scope.sink("lead history map");
                let mut map = sink.hash_map(data_count)?;
                for (name, col) in frame.frame.names().iter().zip(frame.frame.columns()) {
                    if !frame.is_computed(name) {
                        map.try_insert(name.clone(), col.clone(), &mut sink)?;
                    }
                }
                sink.arc(map)?
            };
            scope.commit();
            return Ok(Some(Self {
                columns: Some(columns),
                len: keep,
                from: frame_start,
                to: frame_start + from_frame,
            }));
        }
        if from_frame == 0 {
            if let Some(prev) = existing {
                if prev
                    .columns
                    .as_ref()
                    .and_then(|cols| cols.iter().next())
                    .is_some_and(|(_, col)| keep.saturating_mul(2) >= col.len())
                {
                    if data_count == 0 {
                        return Ok(Some(Self {
                            columns: None,
                            len: keep,
                            from: prev.to - keep,
                            to: prev.to,
                        }));
                    }
                    let mut scope = budget.scope();
                    let columns = {
                        let mut sink = scope.sink("lead history map");
                        let mut map = sink.hash_map(data_count)?;
                        for name in frame.frame.names() {
                            if !frame.is_computed(name) {
                                if let Some(col) = prev.column(name) {
                                    map.try_insert(name.clone(), col.clone(), &mut sink)?;
                                }
                            }
                        }
                        if map.is_empty() {
                            None
                        } else {
                            Some(sink.arc(map)?)
                        }
                    };
                    scope.commit();
                    return Ok(Some(Self {
                        columns,
                        len: keep,
                        from: prev.to - keep,
                        to: prev.to,
                    }));
                }
            }
        }
        if data_count == 0 {
            return Ok(Some(Self {
                columns: None,
                len: keep,
                from: 0,
                to: keep,
            }));
        }
        let existing_end = existing.map_or(0, Self::to);
        let existing_start = existing_end - from_existing;

        let mut plan = Self::extended_from_frame_plan(existing, frame, drop_rows, want)?;
        let map_tok = plan.output(HashMapLayout::<String, Column>::new(data_count))?;
        let arc_tok = plan.output(ArcLayout::<AdmittedHashMap<String, Column>>::new())?;
        let mut scope = budget.scope();
        let columns = {
            let funded = plan.fund(&mut scope, "lead history bytes", keep)?;
            let mut map = funded.alloc(map_tok)?;
            let arc_slot = funded.alloc(arc_tok)?;
            for (name, col) in frame.frame.names().iter().zip(frame.frame.columns()) {
                if frame.is_computed(name) {
                    continue;
                }
                let layout = match (from_existing, existing.and_then(|l| l.column(name)), from_frame) {
                    (0, _, f) => JoinSegmentsLayout::one(ColumnSegment::Slice(
                        col,
                        frame_start..frame_start + f,
                    ))?,
                    (e, Some(prev), 0) => JoinSegmentsLayout::one(ColumnSegment::Slice(
                        prev,
                        existing_start..existing_start + e,
                    ))?,
                    (e, Some(prev), f) => JoinSegmentsLayout::two(
                        ColumnSegment::Slice(prev, existing_start..existing_start + e),
                        ColumnSegment::Slice(col, frame_start..frame_start + f),
                    )?,
                    (e, None, f) => JoinSegmentsLayout::two(
                        ColumnSegment::Missing(e),
                        ColumnSegment::Slice(col, frame_start..frame_start + f),
                    )?,
                };
                let mut step_plan = AllocPlan::empty();
                let col_tok = step_plan.output(layout)?;
                let joined = funded.alloc(col_tok)?;
                map.try_insert(name.clone(), joined, &mut funded.growth_sink())?;
            }
            arc_slot.init(map)
        };
        scope.commit();
        Ok(Some(Self {
            columns: Some(columns),
            len: keep,
            from: 0,
            to: keep,
        }))
    }
}

pub(super) fn wanted_of<'a>(
    metas: impl Iterator<Item = &'a ComputedMeta>,
    first: usize,
) -> usize {
    metas
        .filter(|m| m.since < first)
        .map(|m| {
            let checkpoint_need = m.checkpoint.as_ref().map(|point| {
                let resume = if point.state.is_some() {
                    if m.reach.history == History::Recursive {
                        m.reach.resume
                    } else {
                        m.reach.resume.max(m.reach.lookback)
                    }
                } else {
                    0
                };
                let from = (point.position() + 1).saturating_sub(resume);
                first.saturating_sub(from.max(m.since))
            });
            match m.reach.history {
                History::Recursive => checkpoint_need.unwrap_or(first - m.since),
                _ => {
                    let window_need = m.reach.lead().min(first - m.since);
                    checkpoint_need.map_or(window_need, |cp| cp.max(window_need))
                }
            }
        })
        .max()
        .unwrap_or(0)
}

/// Construct a temporary DataFrame joining `live.lead` + `live.frame[0..frame_rows]` data columns
/// for executing or replaying directives that read retained lead rows.
pub(crate) fn lead_frame_prefix_in(
    live: &LiveFrame,
    frame_rows: usize,
    budget: &mut MemoryBudget,
) -> Result<DataFrame> {
    let take_rows = frame_rows.min(live.height());
    let lead_len = live.lead_rows();
    if lead_len == 0 {
        if take_rows == live.height() {
            return live.data_frame_in_budget(budget).map(std::borrow::Cow::into_owned);
        }
        return live.data_slice_in_budget(0, take_rows, budget);
    }
    let total_rows = lead_len + take_rows;
    let lead_ref = live.lead.as_ref();
    let (lead_from, lead_to) = lead_ref.map_or((0, 0), |l| (l.from(), l.to()));
    let data_count = live
        .frame
        .names()
        .iter()
        .filter(|name| !live.is_computed(name))
        .count();
    let mut plan = AllocPlan::empty();
    let names_tok = plan.output(VecLayout::<AdmittedString>::new(data_count))?;
    let cols_tok = plan.output(VecLayout::<Column>::new(data_count))?;
    for (name, col) in live.frame.names().iter().zip(live.frame.columns()) {
        if live.is_computed(name) {
            continue;
        }
        plan.output(StringLayout::new(name.len()))?;
        let col_plan = match lead_ref.and_then(|l| l.column(name)) {
            Some(prev) => join_segments_plan(&[
                ColumnSegment::Slice(prev, lead_from..lead_to),
                ColumnSegment::Slice(col, 0..take_rows),
            ])?,
            None => join_segments_plan(&[
                ColumnSegment::Missing(lead_len),
                ColumnSegment::Slice(col, 0..take_rows),
            ])?,
        };
        plan.include(&col_plan)?;
    }
    let index = Index::new_in_budget(
        None,
        volas_core::IndexKind::Range { start: 0, len: total_rows },
        budget,
    )?;
    let mut scope = budget.scope();
    let (names, columns) = {
        let funded = plan.fund(&mut scope, "lead frame bytes", total_rows)?;
        let mut names = funded.alloc(names_tok)?;
        let mut columns = funded.alloc(cols_tok)?;
        for (name, col) in live.frame.names().iter().zip(live.frame.columns()) {
            if live.is_computed(name) {
                continue;
            }
            let layout = match lead_ref.and_then(|l| l.column(name)) {
                Some(prev) => JoinSegmentsLayout::two(
                    ColumnSegment::Slice(prev, lead_from..lead_to),
                    ColumnSegment::Slice(col, 0..take_rows),
                )?,
                None => JoinSegmentsLayout::two(
                    ColumnSegment::Missing(lead_len),
                    ColumnSegment::Slice(col, 0..take_rows),
                )?,
            };
            let mut step_plan = AllocPlan::empty();
            let name_tok = step_plan.output(StringLayout::new(name.len()))?;
            let col_tok = step_plan.output(layout)?;
            let mut name_str = funded.alloc(name_tok)?;
            name_str.try_push_str(name, &mut funded.growth_sink())?;
            let joined = funded.alloc(col_tok)?;
            names.push_reserved(name_str);
            columns.push_reserved(joined);
        }
        (names, columns)
    };
    let df = DataFrame::from_admitted_parts_funded(names, columns, index, &mut scope)?;
    scope.commit();
    Ok(df)
}

/// Construct a temporary DataFrame joining `live.lead` + `live.frame` data columns
/// for executing or replaying directives that read retained lead rows.
pub(crate) fn lead_frame_in(live: &LiveFrame, budget: &mut MemoryBudget) -> Result<DataFrame> {
    lead_frame_prefix_in(live, live.height(), budget)
}

fn check_float_precision_compat(
    held: &Column,
    col: &Column,
    start: usize,
    end: usize,
) -> Result<()> {
    if held.dtype().is_float() {
        if let Some(value) = col.inexact_i64_for_float(start, end) {
            return Err(volas_core::numeric::err_precision_loss(
                &value,
                volas_core::numeric::ExactTarget::F64,
            ));
        }
    } else if col.dtype().is_float() {
        if let Some(value) = held.inexact_i64_for_float(0, held.len()) {
            return Err(volas_core::numeric::err_precision_loss(
                &value,
                volas_core::numeric::ExactTarget::F64,
            ));
        }
    }
    Ok(())
}

pub(super) fn check_retained_values(
    lead: Option<&Lead>,
    computed: &super::ComputedMap,
    name: &str,
    col: &Column,
    start: usize,
    end: usize,
) -> Result<()> {
    if let Some(lead) = lead {
        if let Some(lead_col) = lead.column(name) {
            let has_warmed_lead = computed.iter().any(|(_, m)| {
                m.first_present.is_some()
                    && if m.reach.history == History::Recursive {
                        m.checkpoint.is_some() && m.reach.resume > 0
                    } else {
                        m.reach.lead() > 0
                    }
            });
            if has_warmed_lead {
                let mut compat = HistoryCompat::of(lead_col);
                compat.admit_range(col, start, end)?;
            } else {
                check_float_precision_compat(lead_col, col, start, end)?;
            }
        }
    }
    for (_, meta) in computed.iter() {
        if let Some(cp) = &meta.checkpoint {
            for (raw_name, raw_col) in cp.raw.iter() {
                if raw_name == name {
                    check_float_precision_compat(raw_col, col, start, end)?;
                }
            }
        }
    }
    Ok(())
}

impl LiveFrame {
    pub(crate) fn lead_rows(&self) -> usize {
        self.lead.as_ref().map_or(0, Lead::len)
    }

    pub(crate) fn retained_start(&self) -> usize {
        self.origin.saturating_sub(self.lead_rows())
    }

    pub(super) fn has_retained_inputs(&self) -> bool {
        self.lead.is_some()
            || self
                .computed
                .iter()
                .any(|(_, m)| m.checkpoint.as_ref().is_some_and(|cp| !cp.raw.is_empty()))
    }

    pub(super) fn check_lead_values(
        &self,
        name: &str,
        col: &Column,
        start: usize,
        end: usize,
    ) -> Result<()> {
        check_retained_values(self.lead.as_ref(), &self.computed, name, col, start, end)
    }

    pub(super) fn retrim_lead(&mut self, budget: &mut MemoryBudget) -> Result<()> {
        let want = wanted_of(self.computed.iter().map(|(_, m)| m), self.origin);
        self.lead = match &self.lead {
            Some(lead) => lead.trimmed(want, budget)?,
            None => None,
        };
        Ok(())
    }

    pub(super) fn extend_lead_on_drop(
        &self,
        drop_rows: usize,
        metas: &super::ComputedMap,
        new_origin: usize,
        _new_height: usize,
        budget: &mut MemoryBudget,
    ) -> Result<Option<Lead>> {
        let want = wanted_of(metas.iter().map(|(_, m)| m), new_origin);
        Lead::extended_from_frame(self.lead.as_ref(), self, drop_rows, want, budget)
    }
}

#[cfg(test)]
mod tests {
    use super::{join_segments_plan, JoinSegmentsLayout};
    use volas_core::column::ColumnSegment;
    use volas_core::materialization::{AllocLayout, AllocPlan, BufferLayout, VecLayout};
    use volas_core::{Column, VolasError};

    #[test]
    fn multi_column_join_refused_without_owner_headers_and_succeeds_with_exact_cost() {
        let k = 16usize;
        let rows = 32usize;
        let src: Vec<Column> = (0..k)
            .map(|c| Column::f64((0..rows).map(|r| (c * rows + r) as f64).collect()))
            .collect();

        let owner_header = BufferLayout::<f64>::new(1).exact_bytes().unwrap()
            - VecLayout::<f64>::new(1).exact_bytes().unwrap();
        assert!(owner_header > 0);
        let payload_only = (k as u128) * VecLayout::<f64>::new(rows).exact_bytes().unwrap();
        let exact_total = (k as u128) * BufferLayout::<f64>::new(rows).exact_bytes().unwrap();
        assert_eq!(exact_total - payload_only, (k as u128) * owner_header);

        let mut plan = AllocPlan::empty();
        for col in &src {
            plan.include(&join_segments_plan(&[ColumnSegment::Slice(col, 0..rows)]).unwrap())
                .unwrap();
        }
        assert_eq!(plan.peak_bytes(), exact_total);

        // Short by k owner headers: refused upfront before materializing any column.
        let (short_handle, mut short) =
            volas_core::materialization::test_support::capped_budget(payload_only as u64);
        {
            let mut scope = short.scope();
            let err = plan.fund(&mut scope, "multi-column join", rows).unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
        }
        let short_report = short_handle.report();
        assert_eq!(short_report.committed_bytes, 0);
        assert_eq!(short_report.peak_committed_bytes, 0);
        assert_eq!(short_report.refusal_count, 1);

        // Exact payload + exact owner headers: succeeds and commits exact_total.
        let (exact_handle, mut exact) =
            volas_core::materialization::test_support::capped_budget(exact_total as u64);
        let mut joined = Vec::with_capacity(k);
        {
            let mut scope = exact.scope();
            {
                let funded = plan.fund(&mut scope, "multi-column join", rows).unwrap();
                for col in &src {
                    let mut step = AllocPlan::empty();
                    let tok = step
                        .output(JoinSegmentsLayout::one(ColumnSegment::Slice(col, 0..rows)).unwrap())
                        .unwrap();
                    joined.push(funded.alloc(tok).unwrap());
                }
            }
            scope.commit();
        }
        assert_eq!(joined.len(), k);
        let exact_report = exact_handle.report();
        assert_eq!(exact_report.committed_bytes, exact_total);
        assert_eq!(exact_report.peak_committed_bytes, exact_total);
        assert_eq!(exact_report.refusal_count, 0);
    }
}
