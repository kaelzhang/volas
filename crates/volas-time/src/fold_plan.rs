//! A frame layer over the core column folds. Each column's immutable groups,
//! operation and storage slot are established before the first output allocation.

use volas_core::{
    AdmittedPlan, BufferKind, Column, DataFrame, FoldPlan, Index, IndexKind, Lifetime,
    MaterializationPlan, MemoryBudget, PlanSlot, Result, RowGroups, SharingMode, Tz, VolasError,
};

use crate::AggSpec;

pub(crate) const ROLE: &str = "cumulated frame bytes";

pub(crate) fn words<T>(mat: &mut MaterializationPlan, count: usize) -> PlanSlot {
    mat.push(
        BufferKind::RawWords { count, elem_bytes: std::mem::size_of::<T>() },
        SharingMode::Owned,
        Lifetime::Persistent,
    )
}

pub(crate) struct FrameFold<'g, 's> {
    source: &'s DataFrame,
    folds: Vec<std::result::Result<FoldPlan<'g, 's>, (usize, VolasError)>>,
    columns: PlanSlot,
}

impl<'g, 's> FrameFold<'g, 's> {
    pub(crate) fn new(
        mat: &mut MaterializationPlan,
        source: &'s DataFrame,
        groups: RowGroups<'g>,
        spec: &AggSpec,
        spare: usize,
        open: std::ops::Range<usize>,
    ) -> Result<Self> {
        let columns = words::<Column>(mat, source.width());
        let mut folds = volas_core::reserve_rows(source.width(), "column fold plans")?;
        for (name, col) in source.names().iter().zip(source.columns()) {
            let op = spec.agg_for(name).as_combine_op();
            let bytes = match col.view() {
                volas_core::ColumnView::Str(v, _) if spare != 0 =>
                    open.clone().map(|i| v.get(i).len()).max().unwrap_or(0),
                _ => 0,
            };
            match groups.plan_fold(mat, col, op, spare, bytes) {
                Err((_, error @ VolasError::Memory(_))) => return Err(error),
                fold => folds.push(fold),
            }
        }
        Ok(Self { source, folds, columns })
    }

    pub(crate) fn execute(self, index: Index, admitted: &mut AdmittedPlan) -> Result<DataFrame> {
        let mut columns = admitted.alloc_vec(self.columns, self.folds.len())?;
        let mut error = None;
        for fold in self.folds {
            match fold.and_then(|plan| plan.execute(admitted)) {
                Ok(col) => columns.push(col),
                Err((_, err @ VolasError::Memory(_))) => return Err(err),
                // Preserve earliest period, then earliest column within a period.
                Err((row, err)) if error.as_ref().is_none_or(|(earlier, _)| row < *earlier) =>
                    error = Some((row, err)),
                Err(_) => {}
            }
        }
        if let Some((_, error)) = error { return Err(error); }
        DataFrame::new(self.source.names().to_vec(), columns, Some(index))
    }
}

pub(crate) struct GridLabels<'a> {
    keys: &'a [i64],
    capacity: usize,
    slot: PlanSlot,
}

impl<'a> GridLabels<'a> {
    pub(crate) fn new(mat: &mut MaterializationPlan, keys: &'a [i64], capacity: usize) -> Self {
        Self { keys, capacity, slot: words::<i64>(mat, capacity) }
    }

    pub(crate) fn execute(self, name: Option<&str>, tz: &Tz, admitted: &mut AdmittedPlan) -> Result<Index> {
        let mut keys = admitted.alloc_vec(self.slot, self.capacity)?;
        keys.extend_from_slice(self.keys);
        Index::new(name.map(str::to_owned), IndexKind::Datetime(keys.into(), tz.clone()))
    }
}

pub(crate) fn row_positions(rows: usize, budget: &mut MemoryBudget) -> Result<Vec<usize>> {
    let mut mat = MaterializationPlan::new(ROLE, rows);
    let slot = words::<usize>(&mut mat, rows);
    let mut admitted = mat.admit(budget)?;
    let mut positions = admitted.alloc_vec(slot, rows)?;
    positions.extend(0..rows);
    admitted.finish();
    Ok(positions)
}

/// An open period may hold an unrepresentable sum until it is requested or
/// closes. Capacity failures are transactional and must reach the caller.
pub(crate) fn defer_overflow<T>(value: Result<T>) -> Result<Option<T>> {
    match value {
        Ok(value) => Ok(Some(value)),
        Err(VolasError::Overflow(_)) => Ok(None),
        Err(error) => Err(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Agg;

    #[test]
    fn frame_fold_refuses_an_unrepresentable_string_reservation() {
        let source = DataFrame::new(
            vec!["s".into()], vec![Column::str(vec!["x".into()])], None,
        ).unwrap();
        let groups = RowGroups::single(&[0], 1).unwrap();
        let mut mat = MaterializationPlan::new(ROLE, 1);
        assert!(matches!(
            FrameFold::new(&mut mat, &source, groups, &AggSpec::from_assignments(Agg::Last, []), usize::MAX, 0..1),
            Err(VolasError::Memory(_))
        ));
    }
}
