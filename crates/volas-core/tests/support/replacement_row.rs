use volas_core::{DataFrame, Index, IndexKind, Label, MemoryBudget, Result, VolasError};

pub(crate) fn append_replacement(target: &mut DataFrame, source: &DataFrame, row: usize) -> Result<()> {
    let height = target.height();
    let last = height.checked_sub(1)
        .ok_or_else(|| VolasError::Shape("no last row to replace".into()))?;
    volas_core::bounds::check_pos(row, source.height(), "row position")?;
    let mut budget = MemoryBudget::tracked();
    let index = if matches!(target.index().kind(), IndexKind::Range { .. }) {
        let Label::I64(label) = target.index().label_at(last) else { unreachable!() };
        Index::new(None, IndexKind::Int64(vec![label].into()))?
    } else {
        target.index().try_slice_in_budget(last, height, &mut budget)?
    };
    let mut names = Vec::new();
    let mut columns = Vec::new();
    for name in target.names() {
        if let Ok(column) = source.column(name) {
            names.push(name.clone());
            columns.push(if source.height() == 1 {
                column.clone()
            } else {
                column.slice_in_budget(row, row + 1, &mut budget)?
            });
        }
    }
    let rows = DataFrame::new(names, columns, Some(index))?;
    target.append_in_window(&rows, 0, height, &mut budget)
}
