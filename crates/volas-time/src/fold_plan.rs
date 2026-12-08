//! A frame layer over the core column folds. Each column's immutable groups,
//! operation and storage slot are established before the first output allocation.

use volas_core::{
    AdmittedPlan, BufferKind, Column, DType, DataFrame, FoldPlan, Index, IndexKind, Lifetime,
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

pub(crate) enum FrameFoldError {
    Reduction(VolasError),
    Other(VolasError),
}

impl From<VolasError> for FrameFoldError {
    fn from(error: VolasError) -> Self {
        Self::Other(error)
    }
}

impl From<FrameFoldError> for VolasError {
    fn from(error: FrameFoldError) -> Self {
        match error {
            FrameFoldError::Reduction(error) | FrameFoldError::Other(error) => error,
        }
    }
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
            let bytes = if spare != 0 && op.result_dtype(col.dtype()) == DType::Utf8 && op.supports(col.dtype()) {
                col.selected_string_bytes(op, open.clone(), spec.reduction_options())?
            } else {
                0
            };
            match groups.plan_fold(mat, col, op, spec.reduction_options(), spare, bytes) {
                Err((_, error @ VolasError::Memory(_))) => return Err(error),
                fold => folds.push(fold),
            }
        }
        Ok(Self { source, folds, columns })
    }

    pub(crate) fn check(&self) -> Result<()> {
        // Iteration order breaks ties between columns in the same period.
        if let Some((_, error)) = self.folds.iter().filter_map(|fold| fold.as_ref().err())
            .min_by_key(|(period, _)| *period)
        {
            return Err(error.clone());
        }
        Ok(())
    }

    pub(crate) fn execute(
        self, index: Index, admitted: &mut AdmittedPlan,
    ) -> std::result::Result<DataFrame, FrameFoldError> {
        self.check()?;
        let mut columns = admitted.alloc_vec(self.columns, self.folds.len())?;
        let mut first_error = None;
        for fold in self.folds {
            match fold.and_then(|plan| plan.execute(admitted)) {
                Ok(column) => columns.push(column),
                Err((_, error @ VolasError::Memory(_))) => return Err(error.into()),
                Err((0, error)) => return Err(FrameFoldError::Reduction(error)),
                Err((period, error)) => {
                    if first_error.as_ref().is_none_or(|(earliest, _)| period < *earliest) {
                        first_error = Some((period, error));
                    }
                }
            }
        }
        if let Some((_, error)) = first_error {
            return Err(FrameFoldError::Reduction(error));
        }
        DataFrame::new(self.source.names().to_vec(), columns, Some(index)).map_err(FrameFoldError::from)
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
/// closes. Failures building the result frame must reach the caller immediately.
pub(crate) fn defer_overflow<T>(value: std::result::Result<T, FrameFoldError>) -> Result<Option<T>> {
    match value {
        Ok(value) => Ok(Some(value)),
        Err(FrameFoldError::Reduction(VolasError::Overflow(_))) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Agg;

    #[test]
    fn source_generation_exhaustion_is_reported_immediately() {
        let error = VolasError::Overflow("source generation sequence exhausted".into());
        assert!(matches!(
            defer_overflow::<()>(Err(error.into())),
            Err(VolasError::Overflow(message)) if message == "source generation sequence exhausted"
        ));
    }

    #[test]
    fn open_reduction_overflow_can_be_deferred() {
        let source = DataFrame::new(
            vec!["volume".into()], vec![Column::i64(vec![i64::MAX, 1])], None,
        ).unwrap();
        let groups = RowGroups::single(&[0, 1], 2).unwrap();
        let mut mat = MaterializationPlan::new(ROLE, 1);
        let fold = FrameFold::new(&mut mat, &source, groups, &AggSpec::new(Agg::Sum, []), 0, 0..0).unwrap();
        let mut admitted = mat.admit(&mut MemoryBudget::host_default()).unwrap();
        let index = Index::positional(1).unwrap();

        assert!(matches!(defer_overflow(fold.execute(index, &mut admitted)), Ok(None)));
    }

    #[test]
    fn frame_fold_refuses_an_unrepresentable_string_reservation() {
        let source = DataFrame::new(
            vec!["s".into()], vec![Column::str(vec!["x".into()])], None,
        ).unwrap();
        let groups = RowGroups::single(&[0], 1).unwrap();
        let mut mat = MaterializationPlan::new(ROLE, 1);
        assert!(matches!(
            FrameFold::new(&mut mat, &source, groups, &AggSpec::new(Agg::Last, []), usize::MAX, 0..1),
            Err(VolasError::Memory(_))
        ));
    }
}
