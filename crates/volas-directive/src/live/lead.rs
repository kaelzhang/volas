//! Retained lead rows just before row 0 of a [`LiveFrame`] so cached directives
//! can evaluate or replay their first rows after slicing or compaction.

use volas_core::budget::{
    capacity_overflow, try_alloc_exact_string, try_alloc_exact_vec, MemoryBudget, MemoryHold,
    MemoryReservation, OwnerDescriptor, ReservationHashMap, TrackedHandle,
};
use volas_core::column::ColumnSegment;
use volas_core::index::SharedIndex;
use volas_core::{Column, DType, DataFrame, Index, IndexKind, Result, VolasError};

use super::{ComputedMeta, History, LiveFrame};

pub(super) struct HistoryCompat<'a> {
    dtype: DType,
    unchecked_i64: Vec<(&'a Column, usize, usize)>,
}

impl<'a> HistoryCompat<'a> {
    pub(super) fn of(column: &'a Column) -> Self {
        Self::of_range(column, 0, column.len())
    }

    pub(super) fn of_range(column: &'a Column, start: usize, end: usize) -> Self {
        let mut unchecked_i64 = Vec::new();
        if column.dtype() == DType::I64 {
            unchecked_i64.push((column, start, end));
        }
        Self {
            dtype: column.dtype(),
            unchecked_i64,
        }
    }

    pub(super) fn admit(&mut self, column: &'a Column) -> Result<()> {
        self.admit_range(column, 0, column.len())
    }

    pub(super) fn admit_range(
        &mut self,
        column: &'a Column,
        start: usize,
        end: usize,
    ) -> Result<()> {
        let next = Column::history_join_dtype(self.dtype, column.dtype())?;
        if next == DType::F64 {
            for (prev, prev_start, prev_end) in self.unchecked_i64.drain(..) {
                if let Some(value) = prev.inexact_i64_for_float(prev_start, prev_end) {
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
            self.unchecked_i64.push((column, start, end));
        }
        self.dtype = next;
        Ok(())
    }
}

fn join_missing_and_slice_funded(
    missing: usize,
    col: &Column,
    start: usize,
    end: usize,
    budget: &MemoryBudget,
) -> Result<Column> {
    if start == 0 && end == col.len() {
        col.prepend_missing_funded(missing, budget)
    } else {
        let mut res = budget.try_reserve(0, "lead column slice")?;
        let sliced = col.slice_funded(start, end, 0, &mut res)?;
        drop(res);
        let out = sliced.prepend_missing_funded(missing, budget)?;
        drop(sliced);
        Ok(out)
    }
}

#[derive(Clone, Debug)]
pub(super) struct Lead {
    columns: Option<TrackedHandle<ReservationHashMap<String, Column>>>,
    len: usize,
    from: usize,
    to: usize,
}

impl Lead {
    pub(super) fn new_in(
        columns: ReservationHashMap<String, Column>,
        len: usize,
        budget: &MemoryBudget,
    ) -> Result<Self> {
        let columns = if columns.is_empty() {
            None
        } else {
            let struct_bytes =
                std::mem::size_of::<ReservationHashMap<String, Column>>() as u64;
            let chargeable = columns.logical_bytes().saturating_add(struct_bytes);
            let res = budget.try_reserve(u128::from(struct_bytes), "lead history map")?;
            Some(TrackedHandle::try_new(
                columns,
                res,
                chargeable,
                "lead history map",
            )?)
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

    pub(super) fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        let Some(columns) = &self.columns else {
            return Ok(());
        };
        out.try_reserve(1)
            .map_err(|_| VolasError::allocator_failure(1, "lead owner descriptors"))?;
        out.push(columns.descriptor());
        for (_, col) in columns.iter() {
            col.collect_owners(out)?;
        }
        Ok(())
    }

    pub(super) fn export_ordered_in(
        &self,
        names: &[String],
        budget: &MemoryBudget,
    ) -> Result<(Vec<(String, Column)>, MemoryHold)> {
        let Some(columns) = &self.columns else {
            return Ok((Vec::new(), MemoryHold::empty()));
        };
        let count = names
            .iter()
            .filter(|name| columns.contains_key(name.as_str()))
            .count();
        if count == 0 {
            return Ok((Vec::new(), MemoryHold::empty()));
        }
        let whole = self.is_whole();
        let mut res = budget.try_reserve(0, "lead export bytes")?;
        if whole {
            let mut out =
                try_alloc_exact_vec::<(String, Column)>(count, &mut res, "lead export")?;
            for name in names {
                if let Some(col) = columns.get(name.as_str()) {
                    let mut owned = try_alloc_exact_string(name.len(), &mut res, "lead export")?;
                    owned.push_str(name);
                    out.push((owned, col.clone()));
                }
            }
            let hold = carve_export_hold(&out, &mut res)?;
            return Ok((out, hold));
        }

        // Preflight total sliced bytes across all exported lead columns upfront.
        let mut total_bytes = 0u128;
        for name in names {
            if let Some(col) = columns.get(name.as_str()) {
                total_bytes = total_bytes.saturating_add(Column::join_segments_bytes(
                    &[ColumnSegment::Slice(col, self.from..self.to)],
                    col.dtype(),
                )?);
            }
        }
        let mut preflight = budget.try_reserve(total_bytes, "lead export bytes")?;
        let mut out =
            try_alloc_exact_vec::<(String, Column)>(count, &mut res, "lead export bytes")?;
        let mut col_res = budget.try_reserve(0, "lead export bytes")?;
        for name in names {
            if let Some(col) = columns.get(name.as_str()) {
                let col_bytes = Column::join_segments_bytes(
                    &[ColumnSegment::Slice(col, self.from..self.to)],
                    col.dtype(),
                )?
                .min(u64::MAX as u128) as u64;
                preflight.shrink(col_bytes);
                let sliced = col.slice_funded(self.from, self.to, 0, &mut col_res)?;
                let mut owned =
                    try_alloc_exact_string(name.len(), &mut res, "lead export bytes")?;
                owned.push_str(name);
                out.push((owned, sliced));
            }
        }
        drop(preflight);
        drop(col_res);
        let hold = carve_export_hold(&out, &mut res)?;
        Ok((out, hold))
    }

    pub(super) fn over_in(
        &self,
        frame: &LiveFrame,
        budget: &MemoryBudget,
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
        let mut map =
            ReservationHashMap::try_with_capacity(count, budget, "lead history map")?;
        for name in frame.frame.names() {
            if !frame.is_computed(name) {
                if let Some(col) = src_columns.get(name.as_str()) {
                    map.try_insert(name.clone(), col.clone())?;
                }
            }
        }
        let mut lead = Self::new_in(map, self.len, budget)?;
        lead.from = self.from;
        lead.to = self.to;
        Ok(Some(lead))
    }

    pub(super) fn trimmed(&self, keep: usize, budget: &MemoryBudget) -> Result<Option<Self>> {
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
        let mut total_bytes = 0u128;
        for (_, col) in src_columns.iter() {
            total_bytes = total_bytes.saturating_add(Column::join_segments_bytes(
                &[ColumnSegment::Slice(col, start..self.to)],
                col.dtype(),
            )?);
        }
        let mut preflight = budget.try_reserve(total_bytes, "lead trim bytes")?;
        let mut map =
            ReservationHashMap::try_with_capacity(src_columns.len(), budget, "lead trim bytes")?;
        let mut col_res = budget.try_reserve(0, "lead trim bytes")?;
        for (name, col) in src_columns.iter() {
            let col_bytes = Column::join_segments_bytes(
                &[ColumnSegment::Slice(col, start..self.to)],
                col.dtype(),
            )?
            .min(u64::MAX as u128) as u64;
            preflight.shrink(col_bytes);
            let sliced = col.slice_funded(start, self.to, 0, &mut col_res)?;
            map.try_insert(name.clone(), sliced)?;
        }
        drop(preflight);
        drop(col_res);
        Self::new_in(map, keep, budget).map(Some)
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
                    .as_ref()
                    .and_then(|cols| cols.iter().next())
                    .is_some_and(|(_, col)| keep.saturating_mul(2) >= col.len())
            })
        {
            return Ok(0);
        }
        let existing_end = existing.map_or(0, Self::to);
        let existing_start = existing_end - from_existing;
        let mut total = 0u128;
        for (name, col) in frame.frame.names().iter().zip(frame.frame.columns()) {
            if frame.is_computed(name) {
                continue;
            }
            let col_bytes = match (
                from_existing,
                existing.and_then(|l| l.column(name)),
                from_frame,
            ) {
                (0, _, f) => Column::join_segments_bytes(
                    &[ColumnSegment::Slice(col, frame_start..frame_start + f)],
                    col.dtype(),
                )?,
                (e, Some(prev), 0) => Column::join_segments_bytes(
                    &[ColumnSegment::Slice(prev, existing_start..existing_start + e)],
                    prev.dtype(),
                )?,
                (e, Some(prev), f) => Column::join_segments_bytes(
                    &[
                        ColumnSegment::Slice(prev, existing_start..existing_start + e),
                        ColumnSegment::Slice(col, frame_start..frame_start + f),
                    ],
                    col.dtype(),
                )?,
                (e, None, f) => Column::join_segments_bytes(
                    &[
                        ColumnSegment::Missing(e),
                        ColumnSegment::Slice(col, frame_start..frame_start + f),
                    ],
                    col.dtype(),
                )?,
            };
            total = total.saturating_add(col_bytes);
        }
        Ok(total)
    }

    pub(super) fn extended_from_frame(
        existing: Option<&Self>,
        frame: &LiveFrame,
        drop_rows: usize,
        want: usize,
        budget: &MemoryBudget,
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
            let mut map =
                ReservationHashMap::try_with_capacity(data_count, budget, "lead history map")?;
            for (name, col) in frame.frame.names().iter().zip(frame.frame.columns()) {
                if !frame.is_computed(name) {
                    map.try_insert(name.clone(), col.clone())?;
                }
            }
            let mut lead = Self::new_in(map, keep, budget)?;
            lead.from = frame_start;
            lead.to = frame_start + from_frame;
            return Ok(Some(lead));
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
                    let mut map = ReservationHashMap::try_with_capacity(
                        data_count,
                        budget,
                        "lead history map",
                    )?;
                    for name in frame.frame.names() {
                        if !frame.is_computed(name) {
                            if let Some(col) = prev.column(name) {
                                map.try_insert(name.clone(), col.clone())?;
                            }
                        }
                    }
                    let mut lead = Self::new_in(map, keep, budget)?;
                    lead.from = prev.to - keep;
                    lead.to = prev.to;
                    return Ok(Some(lead));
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

        let total_bytes = Self::extended_from_frame_bytes(existing, frame, drop_rows, want)?;
        let mut preflight = budget.try_reserve(total_bytes, "lead history bytes")?;
        let mut map =
            ReservationHashMap::try_with_capacity(data_count, budget, "lead history bytes")?;
        let mut col_res = budget.try_reserve(0, "lead history bytes")?;
        for (name, col) in frame.frame.names().iter().zip(frame.frame.columns()) {
            if frame.is_computed(name) {
                continue;
            }
            let joined = match (
                from_existing,
                existing.and_then(|l| l.column(name)),
                from_frame,
            ) {
                (0, _, f) => {
                    let b = Column::join_segments_bytes(
                        &[ColumnSegment::Slice(col, frame_start..frame_start + f)],
                        col.dtype(),
                    )?
                    .min(u64::MAX as u128) as u64;
                    preflight.shrink(b);
                    col.slice_funded(frame_start, frame_start + f, 0, &mut col_res)?
                }
                (e, Some(prev), 0) => {
                    let b = Column::join_segments_bytes(
                        &[ColumnSegment::Slice(prev, existing_start..existing_start + e)],
                        prev.dtype(),
                    )?
                    .min(u64::MAX as u128) as u64;
                    preflight.shrink(b);
                    prev.slice_funded(existing_start, existing_start + e, 0, &mut col_res)?
                }
                (e, Some(prev), f) => {
                    let b = Column::join_segments_bytes(
                        &[
                            ColumnSegment::Slice(prev, existing_start..existing_start + e),
                            ColumnSegment::Slice(col, frame_start..frame_start + f),
                        ],
                        col.dtype(),
                    )?
                    .min(u64::MAX as u128) as u64;
                    preflight.shrink(b);
                    Column::join_segments_funded(
                        &[
                            (prev, existing_start, existing_start + e),
                            (col, frame_start, frame_start + f),
                        ],
                        0,
                        &mut col_res,
                    )?
                }
                (e, None, f) => {
                    let b = Column::join_segments_bytes(
                        &[
                            ColumnSegment::Missing(e),
                            ColumnSegment::Slice(col, frame_start..frame_start + f),
                        ],
                        col.dtype(),
                    )?
                    .min(u64::MAX as u128) as u64;
                    preflight.shrink(b);
                    join_missing_and_slice_funded(e, col, frame_start, frame_start + f, budget)?
                }
            };
            map.try_insert(name.clone(), joined)?;
        }
        drop(preflight);
        drop(col_res);
        Self::new_in(map, keep, budget).map(Some)
    }
}

fn carve_export_hold(
    out: &Vec<(String, Column)>,
    res: &mut MemoryReservation,
) -> Result<MemoryHold> {
    let bytes = (out.capacity() as u128)
        .saturating_mul(std::mem::size_of::<(String, Column)>() as u128)
        .saturating_add(out.iter().map(|(s, _)| s.capacity() as u128).sum::<u128>())
        .min(u64::MAX as u128) as u64;
    res.carve_retained(bytes, "lead export")?.into_hold()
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
    budget: &MemoryBudget,
) -> Result<DataFrame> {
    let take_rows = frame_rows.min(live.height());
    let lead_len = live.lead_rows();
    if lead_len == 0 {
        if take_rows == live.height() {
            return live
                .data_frame_funded(budget)
                .map(std::borrow::Cow::into_owned);
        }
        return live.data_slice_funded(0, take_rows, budget);
    }
    let total_rows = lead_len
        .checked_add(take_rows)
        .ok_or_else(|| capacity_overflow("lead frame rows"))?;
    let lead_ref = live.lead.as_ref();
    let (lead_from, lead_to) = lead_ref.map_or((0, 0), |l| (l.from(), l.to()));
    let data_count = live
        .frame
        .names()
        .iter()
        .filter(|name| !live.is_computed(name))
        .count();

    let mut total_col_bytes = 0u128;
    for (name, col) in live.frame.names().iter().zip(live.frame.columns()) {
        if live.is_computed(name) {
            continue;
        }
        let col_bytes = match lead_ref.and_then(|l| l.column(name)) {
            Some(prev) => Column::join_segments_bytes(
                &[
                    ColumnSegment::Slice(prev, lead_from..lead_to),
                    ColumnSegment::Slice(col, 0..take_rows),
                ],
                col.dtype(),
            )?,
            None => Column::join_segments_bytes(
                &[
                    ColumnSegment::Missing(lead_len),
                    ColumnSegment::Slice(col, 0..take_rows),
                ],
                col.dtype(),
            )?,
        };
        total_col_bytes = total_col_bytes.saturating_add(col_bytes);
    }
    let index = Index::new_funded(
        None,
        IndexKind::Range {
            start: 0,
            len: total_rows,
        },
        budget,
    )?;
    let shared_index = SharedIndex::try_new_funded(index)?;

    let mut preflight = budget.try_reserve(total_col_bytes, "lead frame bytes")?;
    let mut res = budget.try_reserve(0, "lead frame bytes")?;
    let mut names = try_alloc_exact_vec::<String>(data_count, &mut res, "lead frame names")?;
    let mut columns = try_alloc_exact_vec::<Column>(data_count, &mut res, "lead frame columns")?;
    let mut col_res = budget.try_reserve(0, "lead frame bytes")?;
    for (name, col) in live.frame.names().iter().zip(live.frame.columns()) {
        if live.is_computed(name) {
            continue;
        }
        let joined = match lead_ref.and_then(|l| l.column(name)) {
            Some(prev) => {
                let b = Column::join_segments_bytes(
                    &[
                        ColumnSegment::Slice(prev, lead_from..lead_to),
                        ColumnSegment::Slice(col, 0..take_rows),
                    ],
                    col.dtype(),
                )?
                .min(u64::MAX as u128) as u64;
                preflight.shrink(b);
                Column::join_segments_funded(
                    &[(prev, lead_from, lead_to), (col, 0, take_rows)],
                    0,
                    &mut col_res,
                )?
            }
            None => {
                let b = Column::join_segments_bytes(
                    &[
                        ColumnSegment::Missing(lead_len),
                        ColumnSegment::Slice(col, 0..take_rows),
                    ],
                    col.dtype(),
                )?
                .min(u64::MAX as u128) as u64;
                preflight.shrink(b);
                join_missing_and_slice_funded(lead_len, col, 0, take_rows, budget)?
            }
        };
        let mut owned = try_alloc_exact_string(name.len(), &mut res, "lead frame names")?;
        owned.push_str(name);
        names.push(owned);
        columns.push(joined);
    }
    drop(preflight);
    drop(col_res);
    let cols_bytes = (columns.capacity() as u128)
        .saturating_mul(std::mem::size_of::<Column>() as u128)
        .min(u64::MAX as u128) as u64;
    let cols_hold = res
        .carve_retained(cols_bytes, "lead frame columns")?
        .into_hold()?;
    DataFrame::try_from_funded_parts(
        names,
        columns,
        cols_hold,
        shared_index,
        Some(total_rows),
        &mut res,
        budget,
    )
}

/// Construct a temporary DataFrame joining `live.lead` + `live.frame` data columns
/// for executing or replaying directives that read retained lead rows.
pub(crate) fn lead_frame_in(live: &LiveFrame, budget: &MemoryBudget) -> Result<DataFrame> {
    lead_frame_prefix_in(live, live.height(), budget)
}

fn check_float_precision_compat(
    held: &Column,
    held_start: usize,
    held_end: usize,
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
        if let Some(value) = held.inexact_i64_for_float(held_start, held_end) {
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
                let mut compat = HistoryCompat::of_range(lead_col, lead.from(), lead.to());
                compat.admit_range(col, start, end)?;
            } else {
                check_float_precision_compat(lead_col, lead.from(), lead.to(), col, start, end)?;
            }
        }
    }
    for (_, meta) in computed.iter() {
        if let Some(cp) = &meta.checkpoint {
            for (raw_name, raw_col) in cp.raw.iter() {
                if raw_name == name {
                    check_float_precision_compat(raw_col, 0, raw_col.len(), col, start, end)?;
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

    pub(super) fn retrim_lead(&mut self, budget: &MemoryBudget) -> Result<()> {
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
        budget: &MemoryBudget,
    ) -> Result<Option<Lead>> {
        let want = wanted_of(metas.iter().map(|(_, m)| m), new_origin);
        Lead::extended_from_frame(self.lead.as_ref(), self, drop_rows, want, budget)
    }
}

#[cfg(test)]
mod tests {
    use volas_core::budget::MemoryBudget;
    use volas_core::{Column, DataFrame, VolasError};

    use super::LiveFrame;
    use crate::live::ServiceError;

    #[test]
    fn multi_column_join_refused_below_exact_bytes_and_succeeds_at_exact_cost() {
        let k = 16usize;
        let rows = 32usize;
        let keep = 16usize;
        let make_live = || {
            let mut setup = MemoryBudget::tracked_with_quantum(1);
            let names: Vec<String> = (0..k).map(|c| format!("col_{c}")).collect();
            let cols: Vec<Column> = (0..k)
                .map(|c| Column::f64((0..rows).map(|r| (c * rows + r) as f64).collect()))
                .collect();
            let df = DataFrame::new(names, cols, None).unwrap();
            let mut live = LiveFrame::new_in_budget(df, &mut setup).unwrap();
            let ast = crate::bind_live_frame(&live, &crate::parse("ma:4@col_0").unwrap()).unwrap();
            live.install_computed("ma:4@col_0", ast, Default::default(), &mut setup)
                .unwrap();
            (live, setup)
        };

        // Measure exact multi-column lead+slice peak for `slice_rows`.
        let (live, _setup) = make_live();
        let mut measure_slice = MemoryBudget::tracked_with_quantum(1);
        let probed_slice = live.slice_rows(keep, rows, &mut measure_slice).unwrap();
        let slice_peak = measure_slice.report().peak_reserved_bytes;
        let slice_retained = measure_slice.report().reserved_bytes;
        assert_eq!(probed_slice.height(), rows - keep);
        assert_eq!(probed_slice.origin(), keep);
        assert_eq!(probed_slice.lead_rows(), 4);
        assert!(slice_retained > 0);
        drop(probed_slice);
        assert_eq!(measure_slice.report().reserved_bytes, 0);

        // Short by 1 byte: `slice_rows` refuses and leaves zero reserved bytes.
        let mut short_slice = MemoryBudget::with_cap_and_quantum(slice_peak - 1, 1);
        let err = live
            .slice_rows(keep, rows, &mut short_slice)
            .err()
            .expect("expected slice refusal below exact peak");
        assert!(matches!(err, ServiceError::Core(VolasError::Memory(_))), "{err:?}");
        assert_eq!(short_slice.report().reserved_bytes, 0);
        assert!(short_slice.report().refusal_count >= 1);

        // Exact budget: `slice_rows` succeeds and reclaims cleanly on drop.
        let mut exact_slice = MemoryBudget::with_cap_and_quantum(slice_peak, 1);
        let sliced = live.slice_rows(keep, rows, &mut exact_slice).unwrap();
        assert_eq!(sliced.height(), rows - keep);
        assert_eq!(sliced.origin(), keep);
        assert_eq!(sliced.lead_rows(), 4);
        assert_eq!(exact_slice.report().reserved_bytes, slice_retained);
        assert_eq!(exact_slice.report().refusal_count, 0);
        drop(sliced);
        assert_eq!(exact_slice.report().reserved_bytes, 0);
        drop(live);

        // Measure exact multi-column lead+compaction peak for `compact_to`.
        let (mut probe_live, _probe_setup) = make_live();
        let mut measure_compact = MemoryBudget::tracked_with_quantum(1);
        probe_live.compact_to(keep, &mut measure_compact).unwrap();
        let compact_peak = measure_compact.report().peak_reserved_bytes;
        let compact_retained = measure_compact.report().reserved_bytes;
        assert_eq!(probe_live.height(), keep);
        assert_eq!(probe_live.origin(), rows - keep);
        assert_eq!(probe_live.lead_rows(), 4);
        drop(probe_live);
        assert_eq!(measure_compact.report().reserved_bytes, 0);

        // Tight vs exact budget for `compact_to`.
        let (mut compact_live, _compact_setup) = make_live();
        let mut short_compact = MemoryBudget::with_cap_and_quantum(compact_peak - 1, 1);
        let err = compact_live.compact_to(keep, &mut short_compact).unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
        assert_eq!(compact_live.height(), rows);
        assert_eq!(compact_live.origin(), 0);
        assert_eq!(short_compact.report().reserved_bytes, 0);
        assert!(short_compact.report().refusal_count >= 1);

        let mut exact_compact = MemoryBudget::with_cap_and_quantum(compact_peak, 1);
        compact_live.compact_to(keep, &mut exact_compact).unwrap();
        assert_eq!(compact_live.height(), keep);
        assert_eq!(compact_live.origin(), rows - keep);
        assert_eq!(compact_live.lead_rows(), 4);
        assert_eq!(exact_compact.report().reserved_bytes, compact_retained);
        assert_eq!(exact_compact.report().refusal_count, 0);
        drop(compact_live);
        assert_eq!(exact_compact.report().reserved_bytes, 0);
    }
}
