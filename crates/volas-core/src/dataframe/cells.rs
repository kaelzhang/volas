//! Stage checked writes under an exclusive borrow of the physical frame.

use crate::column::{CellReplacement, Column};
use crate::dtype::DType;
use crate::error::{Result, VolasError};
use crate::materialization::{AdmittedVec, MemoryBudget};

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

struct CheckedWrite {
    col: usize,
    rows: std::ops::Range<usize>,
    values: Column,
}

enum StagedColumn {
    Fixed(Option<Column>, Option<crate::Validity>),
    Text(Column),
}

/// A batch staged against its final target. Dropping it leaves the frame unchanged.
pub struct StagedCellWrites<'a> {
    frame: &'a mut DataFrame,
    writes: AdmittedVec<CheckedWrite>,
    rows: AdmittedVec<usize>,
    columns: AdmittedVec<(usize, StagedColumn)>,
}

impl StagedCellWrites<'_> {
    pub fn frame(&self) -> &DataFrame {
        self.frame
    }

    pub fn land(self) {
        let Self { frame, writes, rows, columns } = self;
        let (columns, _owner) = columns.into_parts();
        for (pos, column) in columns {
            match column {
                StagedColumn::Fixed(values, validity) => frame.columns[pos].install_fixed_scatter((values, validity)),
                StagedColumn::Text(column) => frame.columns[pos] = column,
            }
        }
        for write in writes.as_slice() {
            let target = &mut frame.columns[write.col];
            if target.dtype() != DType::Utf8 {
                target.scatter_fixed(&rows.as_slice()[write.rows.clone()], &write.values);
            }
        }
        for write in writes.as_slice() {
            if frame.columns[write.col].dtype() != DType::Utf8 {
                frame.columns[write.col].finish_growth();
            }
        }
        #[cfg(debug_assertions)]
        frame.debug_check();
    }
}

impl std::fmt::Debug for StagedCellWrites<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StagedCellWrites").field("writes", &self.writes.len()).finish()
    }
}

impl DataFrame {
    pub fn stage_cell_writes<'a>(
        &'a mut self, writes: &[CellWrite], budget: &mut MemoryBudget,
    ) -> Result<StagedCellWrites<'a>> {
        let mut scope = budget.scope();
        let count = writes.iter().filter(|write| !write.rows.is_empty()).count();
        let row_count = writes.iter().try_fold(0usize, |sum, write| sum.checked_add(write.rows.len()))
            .ok_or_else(|| crate::materialization::capacity_overflow("cell write positions"))?;
        let workspace = scope.workspace("staged cell writes");
        let mut checked = workspace.vec(count)?;
        let mut rows = workspace.with_role("cell write positions").vec(row_count)?;
        let mut order = workspace.with_role("cell write grouping").vec(count)?;
        for write in writes.iter().filter(|write| !write.rows.is_empty()) {
            crate::bounds::check_pos(write.col, self.columns.len(), "column position")?;
            let n = write.rows.len();
            if write.values.len() != 1 && write.values.len() != n {
                return Err(VolasError::Shape(format!(
                    "cannot assign {} values to {n} selected rows", write.values.len()
                )));
            }
            crate::bounds::check_positions(write.rows.iter().copied(), self.height, "row position")?;
            let target = &self.columns[write.col];
            target.check_write_dtype(write.values.dtype())?;
            let values = write.values.convert_for_write(target.dtype(), &mut scope)?;
            let start = rows.len();
            rows.try_extend_from_slice(&write.rows, &workspace)?;
            order.try_push((write.col, checked.len()), &workspace)?;
            checked.try_push(CheckedWrite { col: write.col, rows: start..rows.len(), values }, &workspace)?;
        }
        order.as_mut_slice().sort_unstable();
        let groups = order.as_slice().chunk_by(|a, b| a.0 == b.0);
        let mut lower_bytes = 0u128;
        for group in groups.clone() {
            let target = &self.columns[group[0].0];
            if target.dtype() == DType::Utf8 {
                let writes = group.iter().map(|&(_, i)| {
                    let write = &checked.as_slice()[i];
                    (&rows.as_slice()[write.rows.clone()], &write.values)
                });
                lower_bytes = lower_bytes.saturating_add(target.text_staging_bytes(writes));
            } else {
                let from = group
                    .iter()
                    .flat_map(|&(_, i)| {
                        let write = &checked.as_slice()[i];
                        rows.as_slice()[write.rows.clone()].iter().copied()
                    })
                    .min()
                    .expect("nonempty column group");
                let missing = group.iter().any(|&(_, i)| checked.as_slice()[i].values.has_missing());
                let (values, validity) = target.scatter_staging_bytes(from, missing)?;
                lower_bytes = lower_bytes.saturating_add(values).saturating_add(validity);
            }
        }
        if lower_bytes > 0 {
            scope.admit_peak_and_commit(self.height, lower_bytes, 0, "cell write bytes")?;
        }
        let mut columns = workspace.vec(groups.clone().count())?;
        for group in groups {
            let col = group[0].0;
            let target = &self.columns[col];
            let writes = || group.iter().map(|&(_, i)| {
                let write = &checked.as_slice()[i];
                (&rows.as_slice()[write.rows.clone()], &write.values)
            });
            let candidate = if target.dtype() == DType::Utf8 {
                StagedColumn::Text(target.stage_text_cells_in(writes(), &mut scope)?)
            } else {
                let from = writes().flat_map(|(rows, _)| rows.iter().copied()).min().expect("nonempty checked write");
                let missing = writes().any(|(_, values)| values.has_missing());
                let (values, validity) = target.stage_cell_scatter_in(from, missing, &mut scope)?;
                StagedColumn::Fixed(values, validity)
            };
            columns.try_push((col, candidate), &workspace)?;
        }
        scope.commit();
        Ok(StagedCellWrites { frame: self, writes: checked, rows, columns })
    }

    /// Admit and execute per-column replacements on the caller's ledger.
    #[doc(hidden)]
    pub fn replace_cells_in_budget<'a, F: Fn(usize) -> bool, E>(
        &'a self,
        mut plan: impl FnMut(usize, &'a Column) -> Result<std::result::Result<CellReplacement<'a, F>, E>>,
        budget: &mut crate::MemoryBudget,
    ) -> Result<std::result::Result<Vec<Column>, E>> {
        let mut scope = budget.scope();
        let plan_ws = scope.workspace("frame replacement plans");
        let mut plans = plan_ws.vec(self.width())?;
        for (pos, col) in self.columns().iter().enumerate() {
            match plan(pos, col)? {
                Ok(planned) => plans.try_push(planned.prepare(&mut scope)?, &plan_ws)?,
                Err(error) => return Ok(Err(error)),
            }
        }
        let mut persistent = 0u128;
        let mut max_scratch = 0u128;
        for planned in plans.as_slice() {
            let (out, scratch) = planned.output_and_scratch_bytes();
            persistent = persistent.saturating_add(out);
            max_scratch = max_scratch.max(scratch);
        }
        let dir_bytes = (plans.len() as u128).saturating_mul(std::mem::size_of::<Column>() as u128);
        let peak = persistent.saturating_add(max_scratch).saturating_add(dir_bytes);
        if peak > 0 {
            scope.admit_peak_and_commit(self.height(), peak, 0, "replacement values")?;
        }
        let col_ws = scope.workspace("frame replacement columns");
        let mut columns = col_ws.vec(plans.len())?;
        let (plans_vec, _plans_owner) = plans.into_parts();
        for planned in plans_vec {
            columns.try_push(planned.execute(&mut scope)?, &col_ws)?;
        }
        scope.commit();
        Ok(Ok(columns.into_parts().0))
    }
}

#[cfg(test)]
impl DataFrame {
    pub(crate) fn write_one(&mut self, col: usize, rows: &[usize], values: &Column) -> Result<()> {
        self.stage_cell_writes(
            &[CellWrite { col, rows: rows.to_vec(), values: values.clone() }],
            &mut MemoryBudget::host_default(),
        )?.land();
        Ok(())
    }
}
