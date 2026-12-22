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
    /// Replacement equality key for cell `row`: integral floats and integers match
    /// by numeric value, `Bool` keeps its own key domain, and `NA` (`None`) stays
    /// distinct from `NaN`.
    #[doc(hidden)]
    pub fn replacement_key(&self, row: usize) -> Option<CellKey<'_>> {
        let key = self.cell_key(row)?;
        if self.dtype() == DType::Bool {
            return Some(key);
        }
        Some(match key {
            CellKey::Bool(value) => CellKey::Int(i64::from(value)),
            key @ CellKey::Float(bits) => {
                let x = f64::from_bits(bits);
                if x.is_finite()
                    && x.fract() == 0.0
                    && x >= i64::MIN as f64
                    && x < 9223372036854775808.0
                {
                    CellKey::Int(x as i64)
                } else {
                    key
                }
            }
            key => key,
        })
    }

    /// Whether any cell in `self` matches cell `0` of `target` under
    /// [`replacement_key`](Self::replacement_key).
    #[doc(hidden)]
    pub fn has_replacement_match(&self, target: &Column) -> bool {
        if target.is_empty() {
            return false;
        }
        let key = target.replacement_key(0);
        (0..self.len()).any(|i| self.replacement_key(i) == key)
    }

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
    /// Exact output data-buffer byte floor for executing this replacement (`0` when unmatched).
    #[doc(hidden)]
    pub fn output_bytes(&self) -> u128 {
        let Some(written) = &self.value else {
            return 0;
        };
        let n = self.column.len();
        if let ColumnValues::Str(sb) = &self.column.data {
            let cell_valid = written.is_valid(0);
            let cell_len = match &written.data {
                ColumnValues::Str(s) if cell_valid => s.get(0).len() as u128,
                _ => 0,
            };
            let mut payload = 0u128;
            for i in 0..n {
                let len = if (self.hit)(i) {
                    cell_len
                } else if self.column.is_valid_in_bounds(i) {
                    sb.get(i).len() as u128
                } else {
                    0
                };
                payload = payload.saturating_add(len);
            }
            ((n as u128).saturating_add(1))
                .saturating_mul(8)
                .saturating_add(payload)
        } else {
            (n as u128).saturating_mul(super::capacity::fixed_elem_bytes(self.column.dtype()) as u128)
        }
    }

    /// [`run_funded`](Self::run_funded) against the host's physical memory.
    pub fn run(self) -> Result<Column> {
        self.run_funded(&MemoryBudget::tracked())
    }
}
