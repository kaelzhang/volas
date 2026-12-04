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

use crate::column::ColumnData;
use std::sync::Arc;

use crate::column::Column;
use crate::error::{Result, VolasError};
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

/// Materialized byte footprint of joining `lead_col[lead_range]` (or missing cells when
/// absent) ahead of `col[col_range]` in their lossless common dtype.
fn joined_lead_bytes(
    lead_col: Option<&Column>,
    lead_range: std::ops::Range<usize>,
    col: &Column,
    col_range: std::ops::Range<usize>,
) -> u128 {
    let lead_len = lead_range.end - lead_range.start;
    let col_len = col_range.end - col_range.start;
    if lead_len == 0 {
        return col.slice_bytes(col_range.start, col_range.end);
    }
    let total = lead_len.saturating_add(col_len);
    if col.dtype() == crate::DType::Utf8 {
        let lead_bytes = match lead_col {
            Some(lc) if lc.dtype() == crate::DType::Utf8 => lc.slice_bytes(lead_range.start, lead_range.end),
            _ => crate::na_storage_bytes(crate::DType::Utf8, lead_len),
        };
        let col_bytes = col.slice_bytes(col_range.start, col_range.end);
        return lead_bytes.saturating_add(col_bytes).saturating_sub(8);
    }
    let dt = match lead_col {
        Some(lc) => Column::history_join_dtype(lc.dtype(), col.dtype()).unwrap_or(col.dtype()),
        None => col.dtype(),
    };
    let nullable = matches!(dt, crate::DType::I64 | crate::DType::I32 | crate::DType::Bool);
    let has_nulls = nullable && (lead_col.is_none_or(Column::has_missing) || col.has_missing());
    crate::dtype_storage_bytes(dt, total)
        .saturating_add(if has_nulls { total.div_ceil(8) as u128 } else { 0 })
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

    /// The last `n` (at most [`len`](Self::len)) rows of column `name` as the lead holds
    /// them (in the dtype they had), or `n` missing cells of `dtype` when it does not
    /// hold the column (one added after it: no column whose history starts before the
    /// frame reads it).
    fn tail(&self, name: &str, n: usize, dtype: crate::DType) -> Result<Column> {
        match self.column(name) {
            Some(c) => c.slice(self.to - n, self.to),
            None => Column::na_of(dtype, n),
        }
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
        crate::admit_bytes(rows, self.trimmed_bytes(rows), "lead history bytes")?;
        let columns = self
            .columns
            .iter()
            .map(|c| c.as_ref().map(|c| c.slice(from, self.to)).transpose())
            .collect::<Result<Vec<_>>>()?;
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
    /// visible rows together. Every column still has its own COW range and NaN fact.
    pub(super) fn copy_float_prefix_rows(&self, start: usize, end: usize, raw: usize, lead_rows: usize) -> Result<(Vec<Column>, Lead)> {
        let rows = end - start;
        let total = rows
            .checked_mul(self.width())
            .and_then(|v| lead_rows.checked_mul(raw).and_then(|l| v.checked_add(l)))
            .ok_or_else(|| crate::capacity::reservation_error(rows, "float slab values"))?;
        let mut values = crate::reserve_rows::<f64>(total, "float slab values")?;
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
                Column { data: ColumnData::F64(values) }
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
            Column { data: ColumnData::F64(buffer) }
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

    /// Cumulative byte footprint that [`lead_before`](Self::lead_before) will allocate.
    pub(super) fn lead_before_bytes(&self, start: usize, computed: &SeededHashMap<Arc<str>, ComputedMeta>) -> u128 {
        let (own, older, raw_older) = self.lead_before_counts(start, computed);
        if own + older + raw_older == 0 {
            return 0;
        }
        if older == 0 && raw_older == 0 && 2 * own >= self.height {
            return 0;
        }
        let data_count = self.width().saturating_sub(computed.len());
        let raw_prefix = self.first_computed == Some(data_count);
        let is_data = |i: usize| if raw_prefix { i < data_count } else {
            self.first_computed.is_none_or(|first| i < first)
                || !computed.contains_key(self.names[i].as_str())
        };
        if older == 0 && raw_older == 0 {
            return crate::sum_column_bytes(
                self.columns.iter().enumerate().filter(|&(i, _)| is_data(i)).map(|(_, c)| c),
                |c| c.slice_bytes(start - own, start),
            );
        }
        let held = self.lead.as_ref().map_or(0, Lead::len);
        let before_held = self.origin - held;
        let lead_range = self.lead.as_ref().map_or(0..0, |l| (l.to - older)..l.to);
        self.columns
            .iter()
            .enumerate()
            .filter(|&(i, _)| is_data(i))
            .fold(0u128, |sum, (i, col)| {
                let lead_col = self.lead.as_ref().and_then(|l| l.column(&self.names[i]));
                let mut bytes = joined_lead_bytes(lead_col, lead_range.clone(), col, (start - own)..start);
                if raw_older > 0 {
                    bytes = bytes.saturating_add(self.raw_checkpoint_prefix_bytes(
                        &self.names[i],
                        before_held - raw_older,
                        before_held,
                        col.dtype(),
                    ));
                }
                sum.saturating_add(bytes)
            })
    }

    /// The lead of the selection starting at row `start` whose cached columns are
    /// `computed`: the rows they read before it (see the module docs), taken from this
    /// frame's rows before `start`, then its own lead. `None` when no column reads
    /// before it.
    pub(super) fn lead_before(&self, start: usize, computed: &SeededHashMap<Arc<str>, ComputedMeta>) -> Result<Option<Lead>> {
        let (own, older, raw_older) = self.lead_before_counts(start, computed);
        if own + older + raw_older == 0 {
            return Ok(None);
        }
        let held = self.lead.as_ref().map_or(0, Lead::len);
        let data_count = self.width().saturating_sub(computed.len());
        // When every raw column precedes the cached suffix, its count and the
        // memoized first cached position agree. No per-column key lookup is needed.
        let raw_prefix = self.first_computed == Some(data_count);
        let data = |i: usize| if raw_prefix { i < data_count } else {
            self.first_computed.is_none_or(|first| i < first)
                || !computed.contains_key(self.names[i].as_str())
        };
        let name_to_idx = Arc::clone(&self.name_to_idx);
        if older == 0 && raw_older == 0 && 2 * own >= self.height {
            // most of this frame's rows: share its buffers rather than copy them
            let columns = self.columns.iter().enumerate().map(|(i, c)| data(i).then(|| c.clone())).collect();
            return Ok(Some(Lead { name_to_idx, columns, height: self.height, from: start - own, to: start }));
        }
        if older == 0 && raw_older == 0 && data_count > 1
            && self.columns.iter().all(|col| matches!(col, Column { data: ColumnData::F64(_) }))
        {
            // One bounded copy for the raw float lead, not a separate Vec and Arc
            // per column. The visible columns remain independent value copies.
            let total = own
                .checked_mul(data_count)
                .ok_or_else(|| crate::capacity::reservation_error(own, "float lead values"))?;
            let mut values = crate::reserve_rows::<f64>(total, "float lead values")?;
            for (i, col) in self.columns.iter().enumerate() {
                if data(i) {
                    values.extend_from_slice(&col.as_f64().expect("checked floats")[start - own..start]);
                }
            }
            let owner = Arc::new(values);
            let mut offset = 0;
            let columns = self.columns.iter().enumerate().map(|(i, _)| {
                data(i).then(|| {
                    let from = offset;
                    offset += own;
                    let buffer = crate::buffer::Buffer::from_shared_range(Arc::clone(&owner), from..offset)
                        .expect("copied slab range");
                    Column { data: ColumnData::F64(buffer) }
                })
            }).collect();
            return Ok(Some(Lead { name_to_idx, columns, height: own, from: 0, to: own }));
        }
        let len = own + older + raw_older;
        crate::admit_bytes(len, self.lead_before_bytes(start, computed), "lead history bytes")?;
        let before_held = self.origin - held;
        let columns = self
            .columns
            .iter()
            .enumerate()
            .map(|(i, col)| -> Result<Option<Column>> {
                if !data(i) {
                    return Ok(None);
                }
                let own_rows = col.slice(start - own, start)?;
                let with_lead = match &self.lead {
                    Some(lead) if older > 0 => lead.tail(&self.names[i], older, col.dtype())?.join_lossless(&own_rows)?,
                    _ => own_rows,
                };
                Ok(Some(if raw_older > 0 {
                    self.raw_checkpoint_prefix(&self.names[i], before_held - raw_older, before_held, with_lead.dtype())?
                        .join_lossless(&with_lead)?
                } else {
                    with_lead
                }))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(Lead { name_to_idx, columns, height: len, from: 0, to: len }))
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
    fn check_history_integer(&self, name: &str, value: i64) -> Result<()> {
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

    /// Check a fold through the column owner, then validate its already computed
    /// integer aggregate against the historical lead. No second pass or allocation.
    pub(super) fn check_fold_with_lead<'a>(
        &self, col: usize, dst: &Column, (row, op, restart): (usize, crate::CombineOp, bool),
        cells: impl IntoIterator<Item = (&'a Column, usize)>,
    ) -> Result<()> {
        let value = dst.checked_fold_value(row, op, restart, cells)?;
        if let (Column { data: ColumnData::I64(..) }, Some(value)) = (dst, value) {
            if self.has_retained_inputs() && crate::numeric::i64_to_f64_exact(value).is_none() {
                self.check_history_integer(&self.names[col], value)?;
            }
        }
        Ok(())
    }

    /// Whether column `name` may take `col` in place of its values: the lead's rows of
    /// it (the history before row 0, which no write changes) must read with `col`'s
    /// values in a lossless common dtype — else the write is refused before it is made.
    pub(super) fn check_lead_dtype(&self, name: &str, col: &Column) -> Result<()> {
        let Some(lead) = &self.lead else { return Ok(()) };
        if lead.column(name).is_none() || lead.len() == 0 {
            return Ok(());
        }
        self.check_lead_values(name, col, 0, col.len())?;
        lead.tail(name, lead.len(), col.dtype())?.check_join_lossless(col).map_err(|e| {
            VolasError::DType(format!(
                "cannot replace column \"{name}\" with {} values: this frame's cached columns read \
                 its rows before the frame's first row, which hold {} values ({e})",
                col.dtype(),
                lead.column(name).map(|c| c.dtype().to_string()).unwrap_or_default()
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

    #[cold]
    fn raw_checkpoint_prefix_bytes(&self, name: &str, need_from: usize, before_held: usize, dtype: crate::DType) -> u128 {
        match self.find_raw_checkpoint(name, before_held) {
            Some((raw_start, held)) => {
                let take_from = need_from.max(raw_start);
                let tail_bytes = held.slice_bytes(take_from - raw_start, before_held - raw_start);
                let pad = take_from - need_from;
                let pad_bytes = if pad > 0 { crate::na_storage_bytes(held.dtype(), pad) } else { 0 };
                tail_bytes.saturating_add(pad_bytes)
            }
            None => crate::na_storage_bytes(dtype, before_held - need_from),
        }
    }

    #[cold]
    fn raw_checkpoint_prefix(&self, name: &str, need_from: usize, before_held: usize, dtype: crate::DType) -> Result<Column> {
        match self.find_raw_checkpoint(name, before_held) {
            Some((raw_start, held)) => {
                let take_from = need_from.max(raw_start);
                let tail = held.slice(take_from - raw_start, before_held - raw_start)?;
                if take_from > need_from {
                    let pad = take_from - need_from;
                    let total = crate::na_storage_bytes(tail.dtype(), pad).saturating_add(tail.storage_bytes());
                    crate::admit_bytes(before_held - need_from, total, "checkpoint prefix bytes")?;
                    let mut padded = Column::na_of(tail.dtype(), pad)?;
                    padded.append(&tail)?;
                    Ok(padded)
                } else {
                    Ok(tail)
                }
            }
            None => Column::na_of(dtype, before_held - need_from),
        }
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
        let Some(lead) = self.lead.as_ref().filter(|_| rows > 0) else {
            return Ok(frame.clone());
        };
        let take = rows.min(lead.len());
        let origin = frame.origin.checked_sub(take).ok_or_else(|| {
            VolasError::Shape(format!("lead of {take} rows exceeds origin {}", frame.origin))
        })?;
        let lead_range = (lead.to - take)..lead.to;
        let total_bytes = frame.names.iter().zip(&frame.columns).fold(0u128, |sum, (name, col)| {
            sum.saturating_add(joined_lead_bytes(lead.column(name), lead_range.clone(), col, 0..col.len()))
        });
        crate::admit_bytes(frame.height.saturating_add(take), total_bytes, "lead history bytes")?;
        let columns = frame
            .names
            .iter()
            .zip(&frame.columns)
            .map(|(name, col)| lead.tail(name, take, col.dtype())?.join_lossless(col))
            .collect::<Result<Vec<_>>>()?;
        DataFrame::from_columns(frame.names.to_vec(), columns, frame.height + take)?.with_origin(origin)
    }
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
