//! Scalar replacement planning (pandas `replace`) backed by AR7 `run_funded`.

use super::*;
use crate::budget::MemoryBudget;

/// A scalar replacement planned for one column: the rows `hit` selects, counted
/// before anything row-sized is allocated, and the one-row cell written there.
pub struct CellReplacement<'a, F> {
    pub(crate) column: &'a Column,
    pub(super) hit: F,
    pub(super) value: Option<Column>,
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
        Ok(Ok(CellReplacement { column: self, hit, value }))
    }
}

impl<F: Fn(usize) -> bool> CellReplacement<'_, F> {
    /// [`run_funded`](Self::run_funded) against the host's physical memory.
    pub fn run(self) -> Result<Column> {
        self.run_funded(&MemoryBudget::tracked())
    }
}
