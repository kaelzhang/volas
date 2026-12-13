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

use crate::column::{CellReplacement, Column};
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
    action: WriteAction,
}

#[derive(Debug)]
enum WriteAction {
    /// Fixed-width in-place scatter (cannot fail once admitted).
    InPlace { rows: Vec<usize>, values: Column },
    /// Pre-admitted and rebuilt string column (swapped in O(1) on land).
    Replace { rows: Vec<Vec<usize>>, column: Column },
}

/// A batch of [`CellWrite`]s checked against a frame ([`DataFrame::check_writes`]),
/// holding that frame: each write selects at least one row, and its values are of its
/// column's dtype. It lands on that frame alone ([`land`](Self::land)), which cannot
/// fail; dropped unlanded, it leaves the frame as it was.
#[derive(Debug)]
pub struct CellWrites<'a> {
    frame: &'a mut DataFrame,
    writes: Vec<CheckedWrite>,
    staged_validity: Vec<(usize, Option<std::sync::Arc<crate::Bitmap>>)>,
}

impl CellWrites<'_> {
    /// The frame, as it is before the writes land.
    pub fn frame(&self) -> &DataFrame {
        self.frame
    }

    /// Whether these writes touch row `row`. O(cells written).
    pub fn may_change_data_row(&self, row: usize) -> bool {
        self.writes.iter().any(|w| match &w.action {
            WriteAction::InPlace { rows, .. } => rows.contains(&row),
            WriteAction::Replace { rows, .. } => rows.iter().any(|r| r.contains(&row)),
        })
    }

    /// Row `row` of the frame as the writes leave it, before they land: a one-row
    /// frame at the row's label. O(columns + cells written).
    pub fn data_row_after(&self, row: usize) -> Result<DataFrame> {
        let frame = self.frame();
        crate::bounds::check_pos(row, frame.height(), "row")?;
        let keep: Vec<usize> = (0..frame.columns.len()).collect();
        crate::admit_column_bytes(1, frame.columns.iter(), "frame slice bytes", |c| {
            c.slice_bytes(row, row + 1)
        })?;
        let mut cells: Vec<Column> = frame
            .columns
            .iter()
            .map(|c| c.slice(row, row + 1))
            .collect::<Result<Vec<_>>>()?;
        for w in &self.writes {
            match &w.action {
                WriteAction::InPlace { rows, values } => {
                    let Some(k) = rows.iter().rposition(|&r| r == row) else {
                        continue;
                    };
                    let value = match values.len() {
                        1 => values.clone(),
                        _ => values.slice(k, k + 1)?,
                    };
                    cells[w.col].scatter_fixed(&[0], &value);
                }
                WriteAction::Replace { rows, column } => {
                    if rows.iter().any(|r| r.contains(&row)) {
                        cells[w.col] = column.slice(row, row + 1)?;
                    }
                }
            }
        }
        frame.row_frame(&keep, cells, row, row + 1)
    }

    /// Land the writes in place on their frame — the second phase of a cell write;
    /// cannot fail.
    pub fn land(mut self) {
        let frame = self.frame;
        for (col, staged) in &mut self.staged_validity {
            frame.columns[*col].install_staged_validity(staged.take());
        }
        for w in self.writes {
            match w.action {
                WriteAction::InPlace { rows, values } => frame.columns[w.col].scatter_fixed(&rows, &values),
                WriteAction::Replace { column, .. } => frame.columns[w.col] = column,
            }
        }
        for (col, _) in self.staged_validity {
            frame.columns[col].finish_growth();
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
    #[doc(hidden)]
    pub fn check_writes(
        &mut self,
        writes: Vec<CellWrite>,
        budget: &mut crate::MemoryBudget,
    ) -> Result<CellWrites<'_>> {
        // Phase 1: validate every write before rebuilding any string column.
        let mut scope = budget.scope();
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
            let values = column.assignable(&values, &mut scope)?;
            validated.push((col, rows, values));
        }
        scope.mark_transient();

            // Phase 2: group Utf8 writes by column so repeated writes rebuild once, and
            // build one MaterializationPlan across the whole batch (rebuilt strings +
            // transient cell slots + bitmap copies, fixed-width COW, and newly
            // materialized validity masks) before allocating any buffer.
            let mut mat = crate::MaterializationPlan::new("cell write bytes", validated.len());
            let mut str_groups: Vec<(usize, Vec<_>)> = Vec::new();
            let mut str_index: crate::SeededHashMap<usize, usize> = Default::default();
            let mut fixed_writes: Vec<(usize, Vec<usize>, Column)> = Vec::new();
            let mut fixed_prep: crate::SeededHashMap<usize, (usize, bool)> = Default::default();
            for (col, rows, values) in validated {
                if self.columns[col].dtype() == DType::Utf8 {
                    if let Some(&pos) = str_index.get(&col) {
                        str_groups[pos].1.push((rows, values));
                    } else {
                        str_index.insert(col, str_groups.len());
                        str_groups.push((col, vec![(rows, values)]));
                    }
                } else {
                    let min_row = rows.iter().copied().min().unwrap();
                    let missing = values.has_missing();
                    fixed_prep
                        .entry(col)
                        .and_modify(|(from, has_missing)| {
                            *from = (*from).min(min_row);
                            *has_missing |= missing;
                        })
                        .or_insert((min_row, missing));
                    fixed_writes.push((col, rows, values));
                }
            }
            let mut str_slots = Vec::with_capacity(str_groups.len());
            for (col, group) in &str_groups {
                let column = &self.columns[*col];
                let len = column.len();
                let pairs: Vec<(&[usize], &Column)> = group.iter().map(|(r, v)| (r.as_slice(), v)).collect();
                let payload_bytes = column.scatter_str_payload_bytes(&pairs, &scope)?;
                let from = pairs.iter().flat_map(|(r, _)| r.iter().copied()).min().unwrap();
                let has_missing = pairs.iter().any(|(_, v)| v.has_missing());
                let val_bytes = column.validity().scatter_growth_bytes_after_clone(len, from, has_missing)?;
                let cells_slot = mat.push(
                    crate::BufferKind::RawWords { count: len, elem_bytes: std::mem::size_of::<&str>() },
                    crate::SharingMode::Owned,
                    crate::Lifetime::Transient { stage: 0 },
                );
                let str_slot = mat.push(
                    crate::BufferKind::StrColumn {
                        rows: len,
                        spare_rows: 0,
                        payload_bytes,
                        spare_bytes: 0,
                        validity: crate::ValiditySpec::None,
                    },
                    crate::SharingMode::Owned,
                    crate::Lifetime::Persistent,
                );
                let val_slot = mat.push(
                    crate::BufferKind::Overhead { bytes: val_bytes },
                    crate::SharingMode::Owned,
                    crate::Lifetime::Persistent,
                );
                str_slots.push((cells_slot, str_slot, val_slot));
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
            let mut admitted = mat.admit(&mut scope)?;

            // Phase 3: rebuild admitted string columns and prepare fixed-width COW +
            // validity masks fallibly so `CellWrites::land` cannot allocate or fail.
            let mut checked: Vec<CheckedWrite> = Vec::with_capacity(str_groups.len() + fixed_writes.len());
            for ((col, group), (cells_slot, str_slot, val_slot)) in str_groups.into_iter().zip(str_slots) {
                let pairs: Vec<(&[usize], &Column)> = group.iter().map(|(r, v)| (r.as_slice(), v)).collect();
                let rebuilt = self.columns[col].scatter_str_admitted(
                    &pairs,
                    &mut admitted,
                    cells_slot,
                    str_slot,
                    val_slot,
                )?;
                let rows: Vec<Vec<usize>> = group.into_iter().map(|(r, _)| r).collect();
                checked.push(CheckedWrite { col, action: WriteAction::Replace { rows, column: rebuilt } });
            }
            for (col, rows, values) in fixed_writes {
                checked.push(CheckedWrite { col, action: WriteAction::InPlace { rows, values } });
            }
            let mut staged_validity = Vec::with_capacity(fixed_slots.len());
            for (col, from, has_missing, slot) in fixed_slots {
                let staged = self.columns[col].stage_scatter_admitted(from, has_missing, &mut admitted, slot)?;
                staged_validity.push((col, staged));
            }
            admitted.finish();
            scope.commit();
        Ok(CellWrites { frame: self, writes: checked, staged_validity })
    }

    /// Admit and execute per-column cell replacements (`fillna`, `where`, `mask`,
    /// `replace`) across the whole frame under one [`crate::MaterializationPlan`].
    #[doc(hidden)]
    pub fn replace_cells<'a, F: Fn(usize) -> bool, E>(
        &'a self,
        plan: impl FnMut(usize, &'a Column) -> Result<std::result::Result<CellReplacement<'a, F>, E>>,
    ) -> Result<std::result::Result<Vec<Column>, E>> {
        self.replace_cells_in_budget(plan, &mut crate::MemoryBudget::host_default())
    }

    /// [`Self::replace_cells`] bounded by `budget`.
    #[doc(hidden)]
    pub fn replace_cells_in_budget<'a, F: Fn(usize) -> bool, E>(
        &'a self,
        mut plan: impl FnMut(usize, &'a Column) -> Result<std::result::Result<CellReplacement<'a, F>, E>>,
        budget: &mut crate::MemoryBudget,
    ) -> Result<std::result::Result<Vec<Column>, E>> {
        let mut plans = Vec::with_capacity(self.width());
        for (pos, col) in self.columns().iter().enumerate() {
            match plan(pos, col)? {
                Ok(planned) => plans.push(planned),
                Err(error) => return Ok(Err(error)),
            }
        }
        let ops: Vec<crate::ColumnOp> = plans.iter().map(CellReplacement::op).collect();
        let mut scope = budget.scope();
        let mut admitted = crate::ColumnOpPlan::for_ops(self.columns(), &ops, "replaced frame bytes")
            .admit(&mut scope)?;
        let mut columns = Vec::with_capacity(plans.len());
        for (pos, planned) in plans.into_iter().enumerate() {
            let input = planned.column;
            let out = planned.execute()?;
            admitted.record_output(pos, input, &out);
            columns.push(out);
        }
        admitted.finish();
        scope.commit();
        Ok(Ok(columns))
    }

    /// Rows `[start, end)` at their labels. O(columns * rows).
    #[doc(hidden)]
    pub fn data_rows(&self, start: usize, end: usize) -> Result<DataFrame> {
        self.slice_rows(start, end, super::SliceMode::ReadOnly)
    }

    /// A frame of the columns at positions `keep` holding `cells`, the rows
    /// `[start, end)` at their labels.
    fn row_frame(
        &self,
        keep: &[usize],
        cells: Vec<Column>,
        start: usize,
        end: usize,
    ) -> Result<DataFrame> {
        let names = keep.iter().map(|&j| self.names[j].clone()).collect();
        DataFrame::new(names, cells, Some(self.index.try_slice(start, end)?))
    }
}

#[cfg(test)]
impl DataFrame {
    /// One checked-then-landed write (the two phases at once).
    pub(crate) fn write_one(&mut self, col: usize, rows: &[usize], values: &Column) -> Result<()> {
        self.check_writes(
            vec![CellWrite { col, rows: rows.to_vec(), values: values.clone() }],
            &mut crate::MemoryBudget::host_default(),
        )?
            .land();
        Ok(())
    }
}
