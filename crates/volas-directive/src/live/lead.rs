//! Retained lead rows just before row 0 of a [`LiveFrame`] so cached directives
//! can evaluate or replay their first rows after slicing or compaction.

use std::sync::Arc;

use volas_core::column::ColumnSegment;
use volas_core::materialization::{
    buffer_bytes, utf8_buffer_bytes, validity_bytes, AdmittedBatch, AdmittedWorkspace, BudgetScope,
};
use volas_core::{
    Column, ColumnView, DType, DataFrame, Index, MemoryBudget, Result, SeededHashMap, StrBuffer,
    Validity,
};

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

pub(crate) fn join_segments_exact_bytes(segments: &[ColumnSegment<'_>]) -> Result<u128> {
    let plan = Column::plan_join_segments(segments, DType::F64)?;
    let n = plan.total_len;
    let data_bytes = match plan.dtype {
        DType::F64 => buffer_bytes::<f64>(n),
        DType::I64 | DType::Datetime => buffer_bytes::<i64>(n),
        DType::F32 => buffer_bytes::<f32>(n),
        DType::I32 => buffer_bytes::<i32>(n),
        DType::Bool => buffer_bytes::<bool>(n),
        DType::Utf8 => {
            let payload = usize::try_from(plan.str_payload)
                .map_err(|_| volas_core::materialization::capacity_overflow("string bytes"))?;
            utf8_buffer_bytes(n, payload)
        }
    };
    let valid_bytes = if plan.has_nulls {
        validity_bytes(n)
    } else {
        0
    };
    Ok(data_bytes.saturating_add(valid_bytes))
}

pub(crate) fn join_segments_batch(
    segments: &[ColumnSegment<'_>],
    batch: &mut AdmittedBatch,
    ws: &AdmittedWorkspace,
) -> Result<Column> {
    let plan = Column::plan_join_segments(segments, DType::F64)?;
    let n = plan.total_len;
    let validity = if !plan.has_nulls {
        Validity::dense()
    } else {
        let mut builder = batch.take_validity(n)?;
        for seg in segments {
            match seg {
                ColumnSegment::Missing(k) => {
                    for _ in 0..*k {
                        builder.push(false)?;
                    }
                }
                ColumnSegment::Slice(col, r) => {
                    for i in r.clone() {
                        builder.push(col.is_valid(i))?;
                    }
                }
            }
        }
        builder.finish()?
    };
    match plan.dtype {
        DType::F64 => {
            let mut out = batch.take_vec::<f64>(n, "joined column bytes")?;
            for seg in segments {
                match seg {
                    ColumnSegment::Missing(k) => {
                        for _ in 0..*k {
                            out.try_push(0.0, ws)?;
                        }
                    }
                    ColumnSegment::Slice(col, r) => match col.view() {
                        ColumnView::F64(b, _) => {
                            out.try_extend_from_slice(&b.as_slice()[r.clone()], ws)?;
                        }
                        ColumnView::F32(b, v) => {
                            for i in r.clone() {
                                out.try_push(if v.is_valid(i) { f64::from(b[i]) } else { 0.0 }, ws)?;
                            }
                        }
                        ColumnView::I64(b, v) => {
                            for i in r.clone() {
                                out.try_push(if v.is_valid(i) { b[i] as f64 } else { 0.0 }, ws)?;
                            }
                        }
                        ColumnView::I32(b, v) => {
                            for i in r.clone() {
                                out.try_push(if v.is_valid(i) { f64::from(b[i]) } else { 0.0 }, ws)?;
                            }
                        }
                        ColumnView::Bool(b, v) => {
                            for i in r.clone() {
                                let val = if v.is_valid(i) && b[i] { 1.0 } else { 0.0 };
                                out.try_push(val, ws)?;
                            }
                        }
                        _ => unreachable!("checked common F64 dtype"),
                    },
                }
            }
            Column::from_f64_buffer(batch.take_buffer(out)?, validity)
        }
        DType::F32 => {
            let mut out = batch.take_vec::<f32>(n, "joined column bytes")?;
            for seg in segments {
                match seg {
                    ColumnSegment::Missing(k) => {
                        for _ in 0..*k {
                            out.try_push(0.0, ws)?;
                        }
                    }
                    ColumnSegment::Slice(col, r) => match col.view() {
                        ColumnView::F32(b, _) => {
                            out.try_extend_from_slice(&b.as_slice()[r.clone()], ws)?;
                        }
                        _ => unreachable!("checked common F32 dtype"),
                    },
                }
            }
            Column::from_f32_buffer(batch.take_buffer(out)?, validity)
        }
        DType::I64 => {
            let mut out = batch.take_vec::<i64>(n, "joined column bytes")?;
            for seg in segments {
                match seg {
                    ColumnSegment::Missing(k) => {
                        for _ in 0..*k {
                            out.try_push(0, ws)?;
                        }
                    }
                    ColumnSegment::Slice(col, r) => match col.view() {
                        ColumnView::I64(b, _) => {
                            out.try_extend_from_slice(&b.as_slice()[r.clone()], ws)?;
                        }
                        ColumnView::I32(b, _) => {
                            for &x in &b.as_slice()[r.clone()] {
                                out.try_push(i64::from(x), ws)?;
                            }
                        }
                        ColumnView::Bool(b, _) => {
                            for &x in &b.as_slice()[r.clone()] {
                                out.try_push(i64::from(x), ws)?;
                            }
                        }
                        _ => unreachable!("checked common I64 dtype"),
                    },
                }
            }
            Column::from_i64_buffer(batch.take_buffer(out)?, validity)
        }
        DType::I32 => {
            let mut out = batch.take_vec::<i32>(n, "joined column bytes")?;
            for seg in segments {
                match seg {
                    ColumnSegment::Missing(k) => {
                        for _ in 0..*k {
                            out.try_push(0, ws)?;
                        }
                    }
                    ColumnSegment::Slice(col, r) => match col.view() {
                        ColumnView::I32(b, _) => {
                            out.try_extend_from_slice(&b.as_slice()[r.clone()], ws)?;
                        }
                        ColumnView::Bool(b, _) => {
                            for &x in &b.as_slice()[r.clone()] {
                                out.try_push(i32::from(x), ws)?;
                            }
                        }
                        _ => unreachable!("checked common I32 dtype"),
                    },
                }
            }
            Column::from_i32_buffer(batch.take_buffer(out)?, validity)
        }
        DType::Bool => {
            let mut out = batch.take_vec::<bool>(n, "joined column bytes")?;
            for seg in segments {
                match seg {
                    ColumnSegment::Missing(k) => {
                        for _ in 0..*k {
                            out.try_push(false, ws)?;
                        }
                    }
                    ColumnSegment::Slice(col, r) => match col.view() {
                        ColumnView::Bool(b, _) => {
                            out.try_extend_from_slice(&b.as_slice()[r.clone()], ws)?;
                        }
                        _ => unreachable!("checked common Bool dtype"),
                    },
                }
            }
            Column::from_bool_buffer(batch.take_buffer(out)?, validity)
        }
        DType::Datetime => {
            let mut out = batch.take_vec::<i64>(n, "joined column bytes")?;
            for seg in segments {
                match seg {
                    ColumnSegment::Missing(k) => {
                        for _ in 0..*k {
                            out.try_push(0, ws)?;
                        }
                    }
                    ColumnSegment::Slice(col, r) => match col.view() {
                        ColumnView::Datetime(b, _) => {
                            out.try_extend_from_slice(&b.as_slice()[r.clone()], ws)?;
                        }
                        _ => unreachable!("checked common Datetime dtype"),
                    },
                }
            }
            Column::from_datetime_buffer(batch.take_buffer(out)?, validity)
        }
        DType::Utf8 => {
            let payload = usize::try_from(plan.str_payload)
                .map_err(|_| volas_core::materialization::capacity_overflow("string bytes"))?;
            let offsets_len = n
                .checked_add(1)
                .ok_or_else(|| volas_core::materialization::capacity_overflow("string offsets"))?;
            let mut offsets = batch.take_vec::<i64>(offsets_len, "string offsets")?;
            offsets.try_push(0, ws)?;
            let mut data = batch.take_vec::<u8>(payload, "string bytes")?;
            for seg in segments {
                match seg {
                    ColumnSegment::Missing(k) => {
                        let cur = data.len() as i64;
                        for _ in 0..*k {
                            offsets.try_push(cur, ws)?;
                        }
                    }
                    ColumnSegment::Slice(col, r) => match col.view() {
                        ColumnView::Str(b, v) => {
                            for i in r.clone() {
                                if v.is_valid(i) {
                                    data.try_extend_from_slice(b.get(i).as_bytes(), ws)?;
                                }
                                let offset = i64::try_from(data.len()).map_err(|_| {
                                    volas_core::materialization::capacity_overflow("string offsets")
                                })?;
                                offsets.try_push(offset, ws)?;
                            }
                        }
                        _ => unreachable!("checked common Utf8 dtype"),
                    },
                }
            }
            let offsets_buf = batch.take_buffer(offsets)?;
            let data_buf = batch.take_buffer(data)?;
            let str_buf = StrBuffer::try_from_buffers(offsets_buf, data_buf, &validity)?;
            Column::from_str_buffer(str_buf, validity)
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Lead {
    columns: SeededHashMap<String, Column>,
    len: usize,
    from: usize,
    to: usize,
}

impl Lead {
    pub(super) fn new(columns: SeededHashMap<String, Column>, len: usize) -> Self {
        Self {
            columns,
            len,
            from: 0,
            to: len,
        }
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
                .values()
                .next()
                .is_none_or(|col| self.to == col.len())
    }

    pub(super) fn column(&self, name: &str) -> Option<&Column> {
        self.columns.get(name)
    }

    pub(super) fn admit_storage_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        for col in self.columns.values() {
            col.admit_storage_in(scope)?;
        }
        Ok(())
    }

    pub(super) fn export_ordered_in(
        &self,
        names: &[String],
        budget: &mut MemoryBudget,
    ) -> Result<Vec<(String, Column)>> {
        let whole = self.is_whole();
        let scope = budget.scope();
        let workspace = scope.workspace("lead export bytes");
        let mut batch = if whole {
            None
        } else {
            let mut total_bytes = 0u128;
            for name in names {
                if let Some(col) = self.columns.get(name) {
                    let seg = [ColumnSegment::Slice(col, self.from..self.to)];
                    total_bytes = total_bytes.saturating_add(join_segments_exact_bytes(&seg)?);
                }
            }
            Some(workspace.admit_batch(self.len, total_bytes)?)
        };
        let mut out = Vec::new();
        for name in names {
            if let Some(col) = self.columns.get(name) {
                let sliced = match &mut batch {
                    None => col.clone(),
                    Some(batch) => join_segments_batch(
                        &[ColumnSegment::Slice(col, self.from..self.to)],
                        batch,
                        &workspace,
                    )?,
                };
                out.push((name.clone(), sliced));
            }
        }
        scope.commit();
        Ok(out)
    }

    pub(super) fn over(&self, frame: &LiveFrame) -> Option<Self> {
        if self.len == 0 {
            return None;
        }
        let mut columns = SeededHashMap::default();
        for name in frame.frame.names() {
            if !frame.is_computed(name) {
                if let Some(col) = self.columns.get(name) {
                    columns.insert(name.clone(), col.clone());
                }
            }
        }
        Some(Self {
            columns,
            len: self.len,
            from: self.from,
            to: self.to,
        })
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
        let can_share = self
            .columns
            .values()
            .next()
            .is_some_and(|col| keep.saturating_mul(2) >= col.len());
        if can_share {
            return Ok(Some(Self {
                columns: self.columns.clone(),
                len: keep,
                from: start,
                to: self.to,
            }));
        }
        let scope = budget.scope();
        let workspace = scope.workspace("lead trim bytes");
        let mut total_bytes = 0u128;
        for col in self.columns.values() {
            let seg = [ColumnSegment::Slice(col, start..self.to)];
            total_bytes = total_bytes.saturating_add(join_segments_exact_bytes(&seg)?);
        }
        let mut batch = workspace.admit_batch(keep, total_bytes)?;
        let mut columns = SeededHashMap::default();
        for (name, col) in &self.columns {
            let sliced = join_segments_batch(
                &[ColumnSegment::Slice(col, start..self.to)],
                &mut batch,
                &workspace,
            )?;
            columns.insert(name.clone(), sliced);
        }
        scope.commit();
        Ok(Some(Self {
            columns,
            len: keep,
            from: 0,
            to: keep,
        }))
    }

    pub(super) fn extended_from_frame_bytes(
        existing: Option<&Self>,
        frame: &LiveFrame,
        drop_rows: usize,
        want: usize,
    ) -> Result<u128> {
        let existing_len = existing.map_or(0, Self::len);
        let available = existing_len + drop_rows;
        let keep = want.min(available);
        if keep == 0 {
            return Ok(0);
        }
        let from_frame = keep.min(drop_rows);
        let from_existing = keep - from_frame;
        let frame_start = drop_rows - from_frame;
        if from_existing == 0 && from_frame.saturating_mul(2) >= frame.frame.height() {
            return Ok(0);
        }
        if from_frame == 0
            && existing.is_some_and(|prev| {
                prev.columns
                    .values()
                    .next()
                    .is_some_and(|col| keep.saturating_mul(2) >= col.len())
            })
        {
            return Ok(0);
        }
        let existing_end = existing.map_or(0, Self::to);
        let existing_start = existing_end - from_existing;
        let mut total_bytes = 0u128;
        for (name, col) in frame.frame.names().iter().zip(frame.frame.columns()) {
            if frame.is_computed(name) {
                continue;
            }
            let bytes = match (from_existing, existing.and_then(|l| l.column(name)), from_frame) {
                (0, _, f) => join_segments_exact_bytes(&[ColumnSegment::Slice(
                    col,
                    frame_start..frame_start + f,
                )])?,
                (e, Some(prev), 0) => join_segments_exact_bytes(&[ColumnSegment::Slice(
                    prev,
                    existing_start..existing_start + e,
                )])?,
                (e, Some(prev), f) => join_segments_exact_bytes(&[
                    ColumnSegment::Slice(prev, existing_start..existing_start + e),
                    ColumnSegment::Slice(col, frame_start..frame_start + f),
                ])?,
                (e, None, f) => join_segments_exact_bytes(&[
                    ColumnSegment::Missing(e),
                    ColumnSegment::Slice(col, frame_start..frame_start + f),
                ])?,
            };
            total_bytes = total_bytes.saturating_add(bytes);
        }
        Ok(total_bytes)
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
        if from_existing == 0 && from_frame.saturating_mul(2) >= frame.frame.height() {
            let mut columns = SeededHashMap::default();
            for (name, col) in frame.frame.names().iter().zip(frame.frame.columns()) {
                if !frame.is_computed(name) {
                    columns.insert(name.clone(), col.clone());
                }
            }
            return Ok(Some(Self {
                columns,
                len: keep,
                from: frame_start,
                to: frame_start + from_frame,
            }));
        }
        if from_frame == 0 {
            if let Some(prev) = existing {
                if prev
                    .columns
                    .values()
                    .next()
                    .is_some_and(|col| keep.saturating_mul(2) >= col.len())
                {
                    let mut columns = SeededHashMap::default();
                    for name in frame.frame.names() {
                        if !frame.is_computed(name) {
                            if let Some(col) = prev.column(name) {
                                columns.insert(name.clone(), col.clone());
                            }
                        }
                    }
                    return Ok(Some(Self {
                        columns,
                        len: keep,
                        from: prev.to - keep,
                        to: prev.to,
                    }));
                }
            }
        }
        let existing_end = existing.map_or(0, Self::to);
        let existing_start = existing_end - from_existing;

        let scope = budget.scope();
        let workspace = scope.workspace("lead history bytes");
        let total_bytes = Self::extended_from_frame_bytes(existing, frame, drop_rows, want)?;
        let mut batch = workspace.admit_batch(keep, total_bytes)?;
        let mut columns = SeededHashMap::default();
        for (name, col) in frame.frame.names().iter().zip(frame.frame.columns()) {
            if frame.is_computed(name) {
                continue;
            }
            let joined = match (from_existing, existing.and_then(|l| l.column(name)), from_frame) {
                (0, _, f) => join_segments_batch(
                    &[ColumnSegment::Slice(col, frame_start..frame_start + f)],
                    &mut batch,
                    &workspace,
                )?,
                (e, Some(prev), 0) => join_segments_batch(
                    &[ColumnSegment::Slice(prev, existing_start..existing_start + e)],
                    &mut batch,
                    &workspace,
                )?,
                (e, Some(prev), f) => join_segments_batch(
                    &[
                        ColumnSegment::Slice(prev, existing_start..existing_start + e),
                        ColumnSegment::Slice(col, frame_start..frame_start + f),
                    ],
                    &mut batch,
                    &workspace,
                )?,
                (e, None, f) => join_segments_batch(
                    &[
                        ColumnSegment::Missing(e),
                        ColumnSegment::Slice(col, frame_start..frame_start + f),
                    ],
                    &mut batch,
                    &workspace,
                )?,
            };
            columns.insert(name.clone(), joined);
        }
        scope.commit();
        Ok(Some(Self {
            columns,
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
            return live.data_frame_in(budget).map(std::borrow::Cow::into_owned);
        }
        return live.data_slice_in_budget(0, take_rows, budget);
    }
    let mut scope = budget.scope();
    let total_rows = lead_len + take_rows;
    let lead_ref = live.lead.as_ref();
    let (lead_from, lead_to) = lead_ref.map_or((0, 0), |l| (l.from(), l.to()));
    let mut total_bytes = 0u128;
    for (name, col) in live.frame.names().iter().zip(live.frame.columns()) {
        if live.is_computed(name) {
            continue;
        }
        let bytes = match lead_ref.and_then(|l| l.column(name)) {
            Some(prev) => join_segments_exact_bytes(&[
                ColumnSegment::Slice(prev, lead_from..lead_to),
                ColumnSegment::Slice(col, 0..take_rows),
            ])?,
            None => join_segments_exact_bytes(&[
                ColumnSegment::Missing(lead_len),
                ColumnSegment::Slice(col, 0..take_rows),
            ])?,
        };
        total_bytes = total_bytes.saturating_add(bytes);
    }
    let workspace = scope.workspace("lead frame bytes");
    let mut batch = workspace.admit_batch(total_rows, total_bytes)?;
    let data_count = live
        .frame
        .names()
        .iter()
        .filter(|name| !live.is_computed(name))
        .count();
    let mut names = workspace.vec::<String>(data_count)?;
    let mut columns = workspace.vec::<Column>(data_count)?;
    for (name, col) in live.frame.names().iter().zip(live.frame.columns()) {
        if live.is_computed(name) {
            continue;
        }
        let joined = match lead_ref.and_then(|l| l.column(name)) {
            Some(prev) => join_segments_batch(
                &[
                    ColumnSegment::Slice(prev, lead_from..lead_to),
                    ColumnSegment::Slice(col, 0..take_rows),
                ],
                &mut batch,
                &workspace,
            )?,
            None => join_segments_batch(
                &[
                    ColumnSegment::Missing(lead_len),
                    ColumnSegment::Slice(col, 0..take_rows),
                ],
                &mut batch,
                &workspace,
            )?,
        };
        names.try_push(name.clone(), &workspace)?;
        columns.try_push(joined, &workspace)?;
    }
    drop(batch);
    let index = Index::new_in_budget(
        None,
        volas_core::IndexKind::Range { start: 0, len: total_rows },
        &mut scope,
    )?;
    let df = DataFrame::from_admitted_parts(names, columns, index, &mut scope)?;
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
    computed: &SeededHashMap<Arc<str>, ComputedMeta>,
    name: &str,
    col: &Column,
    start: usize,
    end: usize,
) -> Result<()> {
    if let Some(lead) = lead {
        if let Some(lead_col) = lead.column(name) {
            let has_warmed_lead = computed.values().any(|m| {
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
    for meta in computed.values() {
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
                .values()
                .any(|m| m.checkpoint.as_ref().is_some_and(|cp| !cp.raw.is_empty()))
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
        let want = wanted_of(self.computed.values(), self.origin);
        self.lead = match &self.lead {
            Some(lead) => lead.trimmed(want, budget)?,
            None => None,
        };
        Ok(())
    }

    pub(super) fn extend_lead_on_drop(
        &self,
        drop_rows: usize,
        metas: &SeededHashMap<Arc<str>, ComputedMeta>,
        new_origin: usize,
        _new_height: usize,
        budget: &mut MemoryBudget,
    ) -> Result<Option<Lead>> {
        let want = wanted_of(metas.values(), new_origin);
        Lead::extended_from_frame(self.lead.as_ref(), self, drop_rows, want, budget)
    }
}

#[cfg(test)]
mod tests {
    use super::{join_segments_batch, join_segments_exact_bytes};
    use volas_core::column::ColumnSegment;
    use volas_core::materialization::{buffer_bytes, vec_bytes};
    use volas_core::{Buffer, Column, MemoryBudget, VolasError};

    #[test]
    fn multi_column_join_refused_without_owner_headers_and_succeeds_with_exact_cost() {
        let k = 16usize;
        let rows = 32usize;
        let src: Vec<Column> = (0..k)
            .map(|c| Column::f64((0..rows).map(|r| (c * rows + r) as f64).collect()))
            .collect();

        let payload_only = (k as u128) * vec_bytes::<f64>(rows);
        let exact_total = (k as u128) * buffer_bytes::<f64>(rows);
        assert_eq!(
            exact_total - payload_only,
            (k as u128) * (Buffer::<f64>::VEC_OWNER_BYTES as u128)
        );

        let mut planned = 0u128;
        for col in &src {
            planned += join_segments_exact_bytes(&[ColumnSegment::Slice(col, 0..rows)]).unwrap();
        }
        assert_eq!(planned, exact_total);

        // Short by k * VEC_OWNER_BYTES: refused upfront before materializing any column.
        let mut short = MemoryBudget::with_cap(Some(payload_only as u64));
        {
            let scope = short.scope();
            let ws = scope.workspace("multi-column join");
            let err = ws.admit_batch(rows, planned).unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
        }
        let short_report = short.report();
        assert_eq!(short_report.committed_bytes, 0);
        assert_eq!(short_report.peak_committed_bytes, 0);
        assert_eq!(short_report.refusal_count, 1);

        // Exact payload + exact owner headers: succeeds and commits exact_total.
        let mut exact = MemoryBudget::with_cap(Some(exact_total as u64));
        let mut joined = Vec::with_capacity(k);
        {
            let scope = exact.scope();
            let ws = scope.workspace("multi-column join");
            let mut batch = ws.admit_batch(rows, planned).unwrap();
            for col in &src {
                joined.push(
                    join_segments_batch(&[ColumnSegment::Slice(col, 0..rows)], &mut batch, &ws)
                        .unwrap(),
                );
            }
            drop(batch);
            scope.commit();
        }
        assert_eq!(joined.len(), k);
        let exact_report = exact.report();
        assert_eq!(exact_report.committed_bytes, exact_total);
        assert_eq!(exact_report.peak_committed_bytes, exact_total);
        assert_eq!(exact_report.refusal_count, 0);
    }
}
