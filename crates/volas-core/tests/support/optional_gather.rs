use volas_core::{Column, MaterializationPlan, MemoryBudget, Result};

pub(crate) fn gather_positions(source: &Column, positions: &[Option<usize>]) -> Result<Column> {
    let positions = positions.iter().copied();
    let kind = source.optional_gather_kind(positions.clone());
    let (plan, slot) = MaterializationPlan::single("column values", positions.len(), kind);
    let mut budget = MemoryBudget::host_default();
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope)?;
    let output = source.optional_gather_admitted(positions, kind, &mut admitted, slot)?;
    admitted.finish();
    scope.commit();
    Ok(output)
}
