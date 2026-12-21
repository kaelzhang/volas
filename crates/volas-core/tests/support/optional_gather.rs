use volas_core::{Column, MemoryBudget, Result};

pub(crate) fn gather_positions(source: &Column, positions: &[Option<usize>]) -> Result<Column> {
    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "optional gather")?;
    source.optional_gather_funded(positions, &mut res)
}
