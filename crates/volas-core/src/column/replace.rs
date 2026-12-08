//! Scalar replacement (pandas `replace`): the rows a predicate selects are
//! counted first, the rewritten column is admitted, and only then are the rows
//! listed and written.

use super::*;
use crate::dataframe::DataFrame;
use crate::materialization::MemoryBudget;

/// A scalar replacement planned for one column: the rows `hit` selects, counted
/// before anything row-sized is allocated, and the one-row cell written there.
pub struct CellReplacement<'a, F> {
    column: &'a Column,
    hit: F,
    matched: usize,
    payload: u128,
    value: Option<Column>,
}

impl Column {
    /// Plan replacing the rows `hit` selects with the one-row `value`, which is
    /// built only when a row matches (an unmatched column never needs it). Scans
    /// the rows, allocating nothing row-sized.
    pub fn plan_replace<F: Fn(usize) -> bool, E>(
        &self,
        hit: F,
        value: impl FnOnce() -> std::result::Result<Column, E>,
    ) -> std::result::Result<CellReplacement<'_, F>, E> {
        let matched = (0..self.len()).filter(|&i| hit(i)).count();
        let value = if matched == 0 { None } else { Some(value()?) };
        let payload = match (&self.data, &value) {
            (ColumnData::Str(v, valid), Some(cell)) => {
                let written = match &cell.data {
                    ColumnData::Str(s, valid) if valid.is_valid(0) => s.get(0).len() as u128,
                    _ => 0,
                };
                (0..self.len()).map(|i| if hit(i) { written } else if valid.is_valid_in_bounds(i) { v.get(i).len() as u128 } else { 0 }).sum()
            }
            _ => 0,
        };
        Ok(CellReplacement { column: self, hit, matched, payload, value })
    }
}

impl<F: Fn(usize) -> bool> CellReplacement<'_, F> {
    /// The planned operation; nothing is stored when no row matches.
    pub fn op(&self) -> ColumnOp {
        let missing = self.value.as_ref().is_some_and(|cell| !cell.is_valid(0));
        ColumnOp::Replace { matched: self.matched, payload: self.payload, missing }
    }

    /// Replace after admitting the rewritten column against `budget`; a refused
    /// plan allocates nothing.
    pub fn run_in_budget(self, budget: &mut MemoryBudget) -> Result<Column> {
        let (column, op) = (self.column, self.op());
        column.admitted(op, budget, |_| self.execute())
    }

    /// [`run_in_budget`](Self::run_in_budget) against the host's physical memory.
    pub fn run(self) -> Result<Column> {
        self.run_in_budget(&mut MemoryBudget::host_default())
    }

    /// The write, inside an admission: the matched rows in one exactly sized
    /// buffer, then one copy-on-write scatter of the cell.
    fn execute(self) -> Result<Column> {
        let Some(cell) = self.value else { return Ok(self.column.clone()) };
        let mut positions = Vec::with_capacity(self.matched);
        positions.extend((0..self.column.len()).filter(|&i| (self.hit)(i)));
        let mut out = self.column.clone();
        out.scatter(&positions, &cell)?;
        Ok(out)
    }
}

impl DataFrame {
    /// Apply one planned scalar replacement per column (pandas `DataFrame.replace`)
    /// after admitting every rewritten column at once against the host, so a frame
    /// whose rewrites together exceed physical memory is refused before any column
    /// is produced. The outer result is the admission; the inner one is `plan`'s.
    pub fn replace_cells<'a, F: Fn(usize) -> bool, E>(
        &'a self,
        mut plan: impl FnMut(usize, &'a Column) -> std::result::Result<CellReplacement<'a, F>, E>,
    ) -> Result<std::result::Result<Vec<Column>, E>> {
        let mut plans = Vec::with_capacity(self.width());
        for (pos, col) in self.columns().iter().enumerate() {
            match plan(pos, col) {
                Ok(planned) => plans.push(planned),
                Err(error) => return Ok(Err(error)),
            }
        }
        let ops: Vec<ColumnOp> = plans.iter().map(CellReplacement::op).collect();
        let mut admitted = ColumnOpPlan::for_ops(self.columns(), &ops, "replaced frame bytes").admit(&mut MemoryBudget::host_default())?;
        let mut columns = Vec::with_capacity(plans.len());
        for (pos, planned) in plans.into_iter().enumerate() {
            let input = planned.column;
            let out = planned.execute()?;
            admitted.record_output(pos, input, &out);
            columns.push(out);
        }
        admitted.finish();
        Ok(Ok(columns))
    }
}
