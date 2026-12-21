//! Cell write descriptors for [`DataFrame::stage_cell_writes_funded`].

use crate::column::Column;

pub use super::funded_ops::StagedCellWritesFunded as StagedCellWrites;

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

#[cfg(test)]
impl super::DataFrame {
    pub(crate) fn write_one(&mut self, col: usize, rows: &[usize], values: &Column) -> crate::Result<()> {
        let budget = crate::MemoryBudget::tracked();
        self.stage_cell_writes_funded(
            &[CellWrite { col, rows: rows.to_vec(), values: values.clone() }],
            &budget,
        )?
        .land();
        Ok(())
    }
}
