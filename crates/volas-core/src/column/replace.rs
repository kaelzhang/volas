//! Scalar replacement (pandas `replace`): the rows a predicate selects are
//! counted first, the rewritten column is admitted, and only then are the rows
//! listed and written.

use super::*;
use crate::materialization::MemoryBudget;

/// A scalar replacement planned for one column: the rows `hit` selects, counted
/// before anything row-sized is allocated, and the one-row cell written there.
pub struct CellReplacement<'a, F> {
    pub(crate) column: &'a Column,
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
            (ColumnValues::Str(v), Some(cell)) if cell.len() == 1 => {
                let valid = &self.validity;
                let written = match &cell.data {
                    ColumnValues::Str(s) if cell.validity.is_valid(0) => s.get(0).len() as u128,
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
        let missing = self
            .value
            .as_ref()
            .is_some_and(|cell| cell.len() == 1 && !cell.is_valid(0));
        ColumnOp::Replace { matched: self.matched, payload: self.payload, missing }
    }

    /// Replace after admitting the rewritten column against `budget`; a refused
    /// plan allocates nothing.
    pub fn run_in_budget(self, budget: &mut MemoryBudget) -> Result<Column> {
        if let Some(cell) = &self.value {
            if cell.len() != 1 {
                return Err(VolasError::Shape(format!(
                    "replacement cell must have length 1, got {}",
                    cell.len()
                )));
            }
        }
        let (column, op) = (self.column, self.op());
        column.admitted(op, budget, |_| self.execute())
    }

    /// [`run_in_budget`](Self::run_in_budget) against the host's physical memory.
    pub fn run(self) -> Result<Column> {
        self.run_in_budget(&mut MemoryBudget::host_default())
    }

    /// The write, inside an admission: the matched rows in one exactly sized
    /// buffer, then one copy-on-write scatter of the cell.
    pub(crate) fn execute(self) -> Result<Column> {
        let Some(cell) = self.value else { return Ok(self.column.clone()) };
        if cell.len() != 1 {
            return Err(VolasError::Shape(format!(
                "replacement cell must have length 1, got {}",
                cell.len()
            )));
        }
        let mut positions = crate::reserve_rows(self.matched, "replacement positions")?;
        positions.extend((0..self.column.len()).filter(|&i| (self.hit)(i)));
        let mut out = self.column.clone();
        out.scatter(&positions, &cell)?;
        Ok(out)
    }
}
