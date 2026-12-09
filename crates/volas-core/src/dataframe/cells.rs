//! Cell writes into a [`DataFrame`]: the one owner of "write values into cells in
//! place" — every positional, label and mask write (`iloc` / `loc` / `iat` / `at`
//! assignment, `df[mask] = v`) lands through it.
//!
//! A write runs in two phases, as rows entering the frame do ([`super::admit`]).
//! [`DataFrame::check_writes`] checks the whole batch first — every column and row in
//! range, every source of a length the rows take and converted losslessly to its
//! column's dtype ([`Column::assignable`]) — and hands back the checked batch holding
//! the frame it was checked against, so it can land nowhere else. [`CellWrites::land`]
//! then writes it in place, by steps that cannot fail. So a refused batch leaves the
//! frame exactly as it was, and a landed one costs O(cells written): each column's
//! buffer is written where it lies (copied once only while shared, copy-on-write), never
//! rebuilt.

use crate::column::Column;
use crate::dtype::DType;
use crate::error::{Result, VolasError};

use super::DataFrame;

/// One cell write: `values` into column `col` at the row positions `rows` — one value
/// (broadcast to every row) or one per row; a later repeat of a row wins.
#[derive(Clone, Debug)]
pub struct CellWrite {
    /// The column position.
    pub col: usize,
    /// The row positions written.
    pub rows: Vec<usize>,
    /// The values written: length 1 (broadcast) or `rows.len()`.
    pub values: Column,
}

#[derive(Debug)]
struct CheckedWrite {
    col: usize,
    rows: Vec<usize>,
    action: WriteAction,
}

#[derive(Debug)]
enum WriteAction {
    /// Fixed-width in-place scatter (cannot fail once admitted).
    InPlace(Column),
    /// Pre-admitted and rebuilt string column (swapped in O(1) on land).
    Replace(Column),
}

type SourceEdit = (usize, super::generation::SourceDirectory, Vec<(std::sync::Arc<str>, super::Anchors)>);

/// A batch of [`CellWrite`]s checked against a frame ([`DataFrame::check_writes`]),
/// holding that frame: each write selects at least one row, and its values are of its
/// column's dtype. It lands on that frame alone ([`land`](Self::land)), which cannot
/// fail; dropped unlanded, it leaves the frame as it was.
#[derive(Debug)]
pub struct CellWrites<'a> {
    frame: &'a mut DataFrame,
    writes: Vec<CheckedWrite>,
    staged_validity: Vec<(usize, Option<std::sync::Arc<crate::Bitmap>>)>,
    next_lead: Option<Option<super::lead::Lead>>,
    next_names: Option<std::sync::Arc<Vec<String>>>,
    source_edit: Option<SourceEdit>,
}

impl CellWrites<'_> {
    /// The frame, as it is before the writes land.
    pub fn frame(&self) -> &DataFrame {
        self.frame
    }

    /// Whether these writes may change row `row` of the frame as a bar of its data
    /// columns: they write a cell of that row, or a cached column — which they turn
    /// into data. When they cannot, the row's data cells and the frame's data columns
    /// stay as they are. O(cells written).
    pub fn may_change_data_row(&self, row: usize) -> bool {
        let frame = self.frame();
        self.writes.iter().any(|w| frame.is_computed(&frame.names[w.col]) || w.rows.contains(&row))
    }

    /// Row `row` of the frame as the writes leave it, before they land: a one-row frame
    /// of the columns that are data after them — a written cached column becomes data —
    /// at the row's label. O(columns + cells written): the rest of the frame is never
    /// touched.
    pub fn data_row_after(&self, row: usize) -> Result<DataFrame> {
        let frame = self.frame();
        let written = |j: usize| self.writes.iter().any(|w| w.col == j);
        let keep: Vec<usize> = (0..frame.columns.len())
            .filter(|&j| !frame.is_computed(&frame.names[j]) || written(j))
            .collect();
        crate::admit_column_bytes(1, keep.iter().map(|&j| &frame.columns[j]), "frame slice bytes", |c| {
            c.slice_bytes(row, row + 1)
        })?;
        let mut cells: Vec<Column> = keep
            .iter()
            .map(|&j| frame.columns[j].slice(row, row + 1))
            .collect::<Result<Vec<_>>>()?;
        for w in &self.writes {
            let Some(k) = w.rows.iter().rposition(|&r| r == row) else { continue };
            let at = keep.binary_search(&w.col).expect("a written column is kept");
            match &w.action {
                WriteAction::InPlace(values) => {
                    let value = match values.len() {
                        1 => values.clone(),
                        _ => values.slice(k, k + 1)?,
                    };
                    cells[at].scatter_fixed(&[0], &value);
                }
                WriteAction::Replace(column) => {
                    cells[at] = column.slice(row, row + 1)?;
                }
            }
        }
        Ok(frame.row_frame(&keep, cells, row, row + 1))
    }
}

impl CellWrites<'_> {
    /// Land the writes in place on their frame — the second phase of a cell write;
    /// cannot fail. Writing in place keeps every cached column's identity: a written
    /// cached column **drops its computed status** (it becomes plain data, so a later
    /// `fulfill` can never silently clobber the override), and every other one goes
    /// stale.
    pub fn land(self) {
        let frame = self.frame;
        if let Some(names) = self.next_names {
            frame.names = names;
        }
        for (col, staged) in self.staged_validity {
            frame.columns[col].install_staged_validity(staged);
        }
        for w in &self.writes {
            match &w.action {
                WriteAction::InPlace(values) => frame.columns[w.col].scatter_fixed(&w.rows, values),
                WriteAction::Replace(column) => frame.columns[w.col] = column.clone(),
            }
            frame.remove_computed_role(w.col);
        }
        for w in &self.writes {
            frame.columns[w.col].finish_growth();
        }
        if let Some(lead) = self.next_lead {
            frame.lead = lead;
        }
        if let Some((at, source, anchors)) = self.source_edit {
            frame.source = source;
            frame.install_kept_anchors(anchors);
            frame.invalidate_cached_suffix(at, super::STALE_BY_WRITE);
        }
        #[cfg(debug_assertions)]
        frame.debug_check();
    }
}

impl DataFrame {
    /// Check `writes` against this frame — the first phase of a cell write (see the
    /// module doc). In order, for each write: its column is in range, its values are
    /// one or one per row, its rows are in range, and its values convert to the
    /// column's dtype ([`Column::assignable`]); the first failure is the error. A write
    /// selecting no row changes nothing: it is dropped unchecked.
    pub fn check_writes(&mut self, writes: Vec<CellWrite>) -> Result<CellWrites<'_>> {
        // Phase 1: validate every write before rebuilding any string column.
        let mut validated: Vec<(usize, Vec<usize>, Column)> = Vec::with_capacity(writes.len());
        for CellWrite { col, rows, values } in writes {
            if rows.is_empty() {
                continue;
            }
            let Some(column) = self.columns.get(col) else {
                return Err(VolasError::Shape(format!(
                    "column position {col} is out of range (width {})",
                    self.columns.len()
                )));
            };
            let n = rows.len();
            if values.len() != 1 && values.len() != n {
                return Err(VolasError::Shape(format!(
                    "cannot assign {} values to {n} selected rows",
                    values.len()
                )));
            }
            if let Some(&p) = rows.iter().find(|&&p| p >= self.height) {
                return Err(VolasError::Shape(format!(
                    "row position {p} is out of range (height {})",
                    self.height
                )));
            }
            let values = column.assignable(&values)?;
            self.check_lead_values(&self.names[col], &values, 0, values.len())?;
            validated.push((col, rows, values));
        }

        let mut final_cells = crate::SeededHashSet::default();
        let may_repeat = validated.len() > 1 || validated.first().is_some_and(|(_, rows, _)| rows.len() > 1);
        let mut changed = None;
        for (col, rows, values) in validated.iter().rev() {
            if self.is_computed(&self.names[*col]) {
                let at = self.changed_column_start(&self.names[*col]);
                changed = Some(changed.map_or(at, |earlier: usize| earlier.min(at)));
                continue;
            }
            for (src, &row) in rows.iter().enumerate().rev() {
                let cell = (*col, row);
                if may_repeat {
                    if final_cells.contains(&cell) { continue; }
                    crate::reserve_row_storage(1, "written cells", |count| final_cells.try_reserve(count))?;
                    final_cells.insert(cell);
                }
                let from = if values.len() == 1 { 0 } else { src };
                if !super::computed::same_cell(&self.columns[*col], row, values, from) {
                    let at = self.origin + row;
                    changed = Some(changed.map_or(at, |earlier| earlier.min(at)));
                }
            }
        }
        let mut budget = crate::MemoryBudget::host_default();
        let source_edit = changed.map(|at| {
            Ok::<_, VolasError>((at, self.source.rewrite(at, self.origin + self.height, &mut budget)?, self.prepare_cached_suffix(at)?))
        }).transpose()?;

        // Phase 2: build one MaterializationPlan across the whole batch
        // (including any lead trim triggered by invalidating a cached column,
        // rebuilt strings, fixed-width COW, and newly materialized validity masks)
        // before allocating any buffer.
        let mut mat = crate::MaterializationPlan::new("cell write bytes", validated.len());
        let mut str_slots = Vec::new();
        let mut fixed_prep: crate::SeededHashMap<usize, (usize, bool)> = Default::default();
        let mut written_computed = crate::SeededHashSet::default();
        for (idx, (col, rows, values)) in validated.iter().enumerate() {
            let column = &self.columns[*col];
            if self.is_computed(&self.names[*col]) {
                written_computed.insert(self.names[*col].as_str());
            }
            if column.dtype() == DType::Utf8 {
                let extra_val = if !column.has_missing() && values.has_missing() {
                    crate::ValiditySpec::Bitmap { rows: column.len() }.bytes()
                } else {
                    0
                };
                let bytes = scatter_str_bytes(column, rows, values).saturating_add(extra_val);
                let slot = mat.push(
                    crate::BufferKind::Overhead { bytes },
                    crate::SharingMode::Owned,
                    crate::Lifetime::Persistent,
                );
                str_slots.push((idx, bytes, slot));
            } else {
                let min_row = rows.iter().copied().min().unwrap();
                let missing = values.has_missing();
                fixed_prep
                    .entry(*col)
                    .and_modify(|(from, has_missing)| {
                        *from = (*from).min(min_row);
                        *has_missing |= missing;
                    })
                    .or_insert((min_row, missing));
            }
        }
        let mut fixed_slots = Vec::with_capacity(fixed_prep.len());
        for (col, (from, has_missing)) in fixed_prep {
            let bytes = self.columns[col].scatter_growth_bytes(from, has_missing)?;
            let slot = mat.push(
                crate::BufferKind::Overhead { bytes },
                crate::SharingMode::Owned,
                crate::Lifetime::Persistent,
            );
            fixed_slots.push((col, from, has_missing, slot));
        }
        let lead_trim_bytes = if written_computed.is_empty() {
            0
        } else {
            self.lead_trim_bytes_without(|name| written_computed.contains(name))
        };
        let lead_slot = mat.push(
            crate::BufferKind::Overhead { bytes: lead_trim_bytes },
            crate::SharingMode::Owned,
            crate::Lifetime::Persistent,
        );
        let mut admitted = mat.admit(&mut budget)?;
        let next_lead = if written_computed.is_empty() {
            None
        } else {
            admitted.claim_external(lead_slot, lead_trim_bytes);
            self.prepared_trimmed_lead(|name| written_computed.contains(name))?
        };
        let next_names = (!written_computed.is_empty() && std::sync::Arc::strong_count(&self.names) > 1)
            .then(|| std::sync::Arc::new((*self.names).clone()));

        // Phase 3: rebuild admitted string columns and prepare fixed-width COW +
        // validity masks fallibly so `CellWrites::land` cannot allocate or fail.
        let mut checked: Vec<CheckedWrite> = Vec::with_capacity(validated.len());
        let mut next_str = str_slots.into_iter().peekable();
        for (idx, (col, rows, values)) in validated.into_iter().enumerate() {
            let column = &self.columns[col];
            let action = if column.dtype() == DType::Utf8 {
                let (_, bytes, slot) = next_str.next_if(|&(i, _, _)| i == idx).expect("planned string slot");
                admitted.claim_external(slot, bytes);
                let mut next = checked
                    .iter()
                    .rev()
                    .find_map(|w| match (&w.action, w.col == col) {
                        (WriteAction::Replace(c), true) => Some(c.clone()),
                        _ => None,
                    })
                    .unwrap_or_else(|| column.clone());
                next.scatter_assignable(&rows, &values)?;
                WriteAction::Replace(next)
            } else {
                WriteAction::InPlace(values)
            };
            checked.push(CheckedWrite { col, rows, action });
        }
        let mut staged_validity = Vec::with_capacity(fixed_slots.len());
        for (col, from, has_missing, slot) in fixed_slots {
            let staged = self.columns[col].stage_scatter_admitted(from, has_missing, &mut admitted, slot)?;
            staged_validity.push((col, staged));
        }
        admitted.finish();
        Ok(CellWrites { frame: self, writes: checked, staged_validity, next_lead, next_names, source_edit })
    }

    /// Rows `[start, end)` as bars of this frame's data columns (every column but the
    /// cached ones), at their labels — a time-frame frame's forming row (or none, when
    /// the frame is empty) as its fold reads it. O(columns × rows).
    pub fn data_rows(&self, start: usize, end: usize) -> Result<DataFrame> {
        let keep: Vec<usize> = (0..self.columns.len()).filter(|&j| !self.is_computed(&self.names[j])).collect();
        let kept = end.saturating_sub(start);
        let mut mat = crate::MaterializationPlan::new("frame slice bytes", kept);
        let index_slot = mat.push(
            self.index.slice_buffer_kind(start, end),
            crate::SharingMode::Owned,
            crate::Lifetime::Persistent,
        );
        let slots: Vec<crate::PlanSlot> = keep
            .iter()
            .map(|&j| {
                mat.push(
                    self.columns[j].slice_buffer_kind(start, end, 0),
                    crate::SharingMode::Owned,
                    crate::Lifetime::Persistent,
                )
            })
            .collect();
        let mut budget = crate::MemoryBudget::host_default();
        let mut admitted = mat.admit(&mut budget)?;
        let cells = keep
            .iter()
            .zip(slots)
            .map(|(&j, slot)| self.columns[j].slice_admitted(start, end, &mut admitted, slot))
            .collect::<Result<Vec<_>>>()?;
        let index = self.index.try_slice_admitted(start, end, &mut admitted, index_slot)?;
        admitted.finish();
        let names = keep.iter().map(|&j| self.names[j].clone()).collect();
        DataFrame::new(names, cells, Some(index))
    }

    /// A frame of the columns at positions `keep` holding `cells`, the rows
    /// `[start, end)` at their labels.
    fn row_frame(&self, keep: &[usize], cells: Vec<Column>, start: usize, end: usize) -> DataFrame {
        let names = keep.iter().map(|&j| self.names[j].clone()).collect();
        DataFrame::new(names, cells, Some(self.index.slice(start, end)))
            .expect("the rows of distinct columns of one frame")
    }
}

fn scatter_str_bytes(column: &Column, rows: &[usize], values: &Column) -> u128 {
    let (crate::column::ColumnData::Str(v, _), crate::column::ColumnData::Str(s, sv)) =
        (&column.data, &values.data)
    else {
        unreachable!("caller checked DType::Utf8"); // LCOV_EXCL_LINE
    };
    let cell_len = |k: usize| {
        let i = if s.len() == 1 { 0 } else { k };
        if sv.is_valid(i) { s.get(i).len() as u128 } else { 0 }
    };
    if let &[p] = rows {
        return v
            .storage_bytes()
            .saturating_sub(v.get(p).len() as u128)
            .saturating_add(cell_len(0));
    }
    let mut delta_sub = 0u128;
    let mut delta_add = 0u128;
    if rows.windows(2).all(|w| w[0] < w[1]) {
        for (k, &p) in rows.iter().enumerate() {
            delta_sub = delta_sub.saturating_add(v.get(p).len() as u128);
            delta_add = delta_add.saturating_add(cell_len(k));
        }
        return v.storage_bytes().saturating_sub(delta_sub).saturating_add(delta_add);
    }
    let mut latest = crate::SeededHashMap::default();
    for (k, &p) in rows.iter().enumerate() {
        latest.insert(p, cell_len(k));
    }
    for (p, new_len) in latest {
        delta_sub = delta_sub.saturating_add(v.get(p).len() as u128);
        delta_add = delta_add.saturating_add(new_len);
    }
    v.storage_bytes().saturating_sub(delta_sub).saturating_add(delta_add)
}

#[cfg(test)]
impl DataFrame {
    /// One checked-then-landed write (the two phases at once).
    pub(crate) fn write_one(&mut self, col: usize, rows: &[usize], values: &Column) -> Result<()> {
        self.check_writes(vec![CellWrite { col, rows: rows.to_vec(), values: values.clone() }])?.land();
        Ok(())
    }
}
