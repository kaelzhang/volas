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
    #[doc(hidden)]
    pub fn plan_replace<F: Fn(usize) -> bool, E>(
        &self,
        hit: F,
        value: impl FnOnce() -> std::result::Result<Column, E>,
    ) -> Result<std::result::Result<CellReplacement<'_, F>, E>> {
        let matched = (0..self.len()).filter(|&i| hit(i)).count();
        let value = if matched == 0 {
            None
        } else {
            let cell = match value() {
                Ok(cell) => cell,
                Err(error) => return Ok(Err(error)),
            };
            if cell.len() != 1 {
                return Err(VolasError::Shape(format!(
                    "replacement cell must have length 1, got {}",
                    cell.len()
                )));
            }
            Some(cell)
        };
        let payload = replacement_payload(self, &hit, value.as_ref());
        Ok(Ok(CellReplacement { column: self, hit, matched, payload, value }))
    }
}

fn replacement_payload(
    column: &Column, hit: &impl Fn(usize) -> bool, value: Option<&Column>,
) -> u128 {
    match (&column.data, value) {
            (ColumnValues::Str(v), Some(cell)) => {
                let valid = &column.validity;
                let written = match &cell.data {
                    ColumnValues::Str(s) if cell.validity.is_valid(0) => s.get(0).len() as u128,
                    _ => 0,
                };
                (0..column.len()).map(|i| if hit(i) { written } else if valid.is_valid_in_bounds(i) { v.get(i).len() as u128 } else { 0 }).sum()
            }
            _ => 0,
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
        let mut scope = budget.scope();
        let planned = self.prepare(&mut scope)?;
        scope.mark_transient();
        let input = planned.column;
        let op = planned.op();
        let mut admitted = ColumnOpPlan::for_columns(std::slice::from_ref(input), op, op.role())
            .admit(&mut scope)?;
        let out = planned.execute(admitted.plan_mut())?;
        admitted.record_output(0, input, &out);
        admitted.finish();
        scope.commit();
        Ok(out)
    }

    /// [`run_in_budget`](Self::run_in_budget) against the host's physical memory.
    pub fn run(self) -> Result<Column> {
        self.run_in_budget(&mut MemoryBudget::host_default())
    }

    pub(crate) fn prepare(mut self, budget: &mut MemoryBudget) -> Result<Self> {
        if let Some(cell) = &self.value {
            if cell.dtype() != self.column.dtype() {
                let converted = self.column.assignable(cell, budget)?;
                self.payload = replacement_payload(self.column, &self.hit, Some(&converted));
                self.value = Some(converted);
            }
        }
        Ok(self)
    }

    /// The write, inside an admission: the matched rows in one exactly sized
    /// buffer, then one copy-on-write scatter of the cell.
    pub(crate) fn execute(self, admitted: &crate::materialization::AdmittedPlan) -> Result<Column> {
        let Some(cell) = self.value else { return Ok(self.column.clone()) };
        let layout = super::plan::plan_replace(self.column, self.matched, self.payload, !cell.is_valid(0));
        let mut budget = admitted.derive_budget(layout.persistent_bytes() + layout.transient_bytes());
        let mut scope = budget.scope();
        scope.charge_persistent(self.matched, (self.matched as u128) * size_of::<usize>() as u128, "replacement positions")?;
        let mut positions = crate::reserve_rows(self.matched, "replacement positions")?;
        positions.extend((0..self.column.len()).filter(|&i| (self.hit)(i)));
        let mut out = self.column.clone();
        out.scatter_assignable(&positions, &cell, &mut scope)?;
        Ok(out)
    }
}
