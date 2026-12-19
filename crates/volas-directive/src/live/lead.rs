//! Retained lead rows just before row 0 of a [`LiveFrame`] so cached directives
//! can evaluate or replay their first rows after slicing or compaction.

use std::sync::Arc;

use volas_core::column::ColumnSegment;
use volas_core::materialization::{
    buffer_bytes, utf8_buffer_bytes, validity_bytes, vec_bytes, BudgetScope,
};
use volas_core::{Column, DType, DataFrame, Index, MemoryBudget, Result, SeededHashMap};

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

    pub(super) fn is_empty_columns(&self) -> bool {
        self.columns.is_empty()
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
        scope: &mut BudgetScope<'_>,
    ) -> Result<Vec<(String, Column)>> {
        let whole = self.is_whole();
        if whole {
            let mut out = Vec::new();
            for name in names {
                if let Some(col) = self.columns.get(name) {
                    out.push((name.clone(), col.clone()));
                }
            }
            return Ok(out);
        }
        let mut total_bytes = 0u128;
        for name in names {
            if let Some(col) = self.columns.get(name) {
                let seg = [ColumnSegment::Slice(col, self.from..self.to)];
                total_bytes = total_bytes.saturating_add(join_segments_exact_bytes(&seg)?);
            }
        }
        let mut out = Vec::new();
        {
            let mut lead_sink = scope.pre_reserve("lead export bytes", self.len, total_bytes)?;
            for name in names {
                if let Some(col) = self.columns.get(name) {
                    let sliced = volas_core::column::join::join_segments_in(
                        &[ColumnSegment::Slice(col, self.from..self.to)],
                        &mut lead_sink,
                    )?;
                    out.push((name.clone(), sliced));
                }
            }
        }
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
        let mut scope = budget.scope();
        let mut total_bytes = 0u128;
        for col in self.columns.values() {
            let seg = [ColumnSegment::Slice(col, start..self.to)];
            total_bytes = total_bytes.saturating_add(join_segments_exact_bytes(&seg)?);
        }
        let mut columns = SeededHashMap::default();
        {
            let mut sink = scope.pre_reserve("lead trim bytes", keep, total_bytes)?;
            for (name, col) in &self.columns {
                let sliced = volas_core::column::join::join_segments_in(
                    &[ColumnSegment::Slice(col, start..self.to)],
                    &mut sink,
                )?;
                columns.insert(name.clone(), sliced);
            }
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

        let mut scope = budget.scope();
        let total_bytes = Self::extended_from_frame_bytes(existing, frame, drop_rows, want)?;
        let mut columns = SeededHashMap::default();
        {
            let mut sink = scope.pre_reserve("lead history bytes", keep, total_bytes)?;
            for (name, col) in frame.frame.names().iter().zip(frame.frame.columns()) {
                if frame.is_computed(name) {
                    continue;
                }
                let joined = match (from_existing, existing.and_then(|l| l.column(name)), from_frame) {
                    (0, _, f) => volas_core::column::join::join_segments_in(
                        &[ColumnSegment::Slice(col, frame_start..frame_start + f)],
                        &mut sink,
                    )?,
                    (e, Some(prev), 0) => volas_core::column::join::join_segments_in(
                        &[ColumnSegment::Slice(prev, existing_start..existing_start + e)],
                        &mut sink,
                    )?,
                    (e, Some(prev), f) => volas_core::column::join::join_segments_in(
                        &[
                            ColumnSegment::Slice(prev, existing_start..existing_start + e),
                            ColumnSegment::Slice(col, frame_start..frame_start + f),
                        ],
                        &mut sink,
                    )?,
                    (e, None, f) => volas_core::column::join::join_segments_in(
                        &[
                            ColumnSegment::Missing(e),
                            ColumnSegment::Slice(col, frame_start..frame_start + f),
                        ],
                        &mut sink,
                    )?,
                };
                columns.insert(name.clone(), joined);
            }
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
            return live.data_frame_in_budget(budget).map(std::borrow::Cow::into_owned);
        }
        return live.data_slice_in_budget(0, take_rows, budget);
    }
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
    let data_count = live
        .frame
        .names()
        .iter()
        .filter(|name| !live.is_computed(name))
        .count();
    let dir_bytes = vec_bytes::<String>(data_count).saturating_add(vec_bytes::<Column>(data_count));
    let index = Index::new_in_budget(
        None,
        volas_core::IndexKind::Range { start: 0, len: total_rows },
        budget,
    )?;
    let mut scope = budget.scope();
    let (names, columns) = {
        let mut sink = scope.pre_reserve(
            "lead frame bytes",
            total_rows,
            total_bytes.saturating_add(dir_bytes),
        )?;
        let mut names = sink.vec::<String>(data_count)?;
        let mut columns = sink.vec::<Column>(data_count)?;
        for (name, col) in live.frame.names().iter().zip(live.frame.columns()) {
            if live.is_computed(name) {
                continue;
            }
            let joined = match lead_ref.and_then(|l| l.column(name)) {
                Some(prev) => volas_core::column::join::join_segments_in(
                    &[
                        ColumnSegment::Slice(prev, lead_from..lead_to),
                        ColumnSegment::Slice(col, 0..take_rows),
                    ],
                    &mut sink,
                )?,
                None => volas_core::column::join::join_segments_in(
                    &[
                        ColumnSegment::Missing(lead_len),
                        ColumnSegment::Slice(col, 0..take_rows),
                    ],
                    &mut sink,
                )?,
            };
            names.try_push(name.clone(), &mut sink)?;
            columns.try_push(joined, &mut sink)?;
        }
        (names, columns)
    };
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
    use super::join_segments_exact_bytes;
    use volas_core::column::ColumnSegment;
    use volas_core::materialization::{buffer_bytes, vec_bytes};
    use volas_core::{Buffer, Column, VolasError};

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
        let (short_handle, mut short) =
            volas_core::materialization::test_support::capped_budget(payload_only as u64);
        {
            let mut scope = short.scope();
            let err = scope.pre_reserve("multi-column join", rows, planned).unwrap_err();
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
                let mut sink = scope.pre_reserve("multi-column join", rows, planned).unwrap();
                for col in &src {
                    joined.push(
                        volas_core::column::join::join_segments_in(
                            &[ColumnSegment::Slice(col, 0..rows)],
                            &mut sink,
                        )
                        .unwrap(),
                    );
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
