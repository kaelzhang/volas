use volas_core::{Column, MemoryBudget, Result};

pub(crate) fn gather_positions(source: &Column, positions: &[Option<usize>]) -> Result<Column> {
    let mut budget = MemoryBudget::host_default();
    source.optional_gather_in(positions.iter().copied(), &mut budget)
}
