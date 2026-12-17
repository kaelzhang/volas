//! A frame layer over the core column folds. Each column's immutable groups,
//! operation and storage slot are established before the first output allocation.

use volas_core::column::join::ColumnSegment;
use volas_core::materialization::{capacity_overflow, AdmittedVec};
use volas_core::{
    Buffer, Column, DType, DataFrame, FoldPlan, Index, IndexKind, MemoryBudget, Result,
    RowGroups, Tz, VolasError,
};

use crate::AggSpec;

pub(crate) const ROLE: &str = "cumulated frame bytes";

pub(crate) struct FrameFold<'g, 's> {
    source: &'s DataFrame,
    folds: AdmittedVec<std::result::Result<FoldColumn<'g, 's>, (usize, VolasError)>>,
    estimated_bytes: u128,
    group_count: usize,
}

enum FoldColumn<'g, 's> {
    Share,
    Reduce(FoldPlan<'g, 's>),
}

/// Closed output headroom and the open-period row range during cumulation.
pub(crate) struct OpenSpare {
    pub(crate) closed_groups: usize,
    pub(crate) rows: usize,
    pub(crate) open: std::ops::Range<usize>,
}

impl OpenSpare {
    fn preflight(&self, budget: &MemoryBudget) -> Result<()> {
        let total_rows = self.closed_groups.checked_add(self.rows)
            .ok_or_else(|| capacity_overflow(ROLE))?;
        let offset_count = total_rows.checked_add(1)
            .ok_or_else(|| capacity_overflow(ROLE))?;
        let offset_bytes = (offset_count as u128)
            .checked_mul(std::mem::size_of::<i64>() as u128)
            .ok_or_else(|| capacity_overflow(ROLE))?;
        budget.check_transient(total_rows.saturating_add(self.open.len()), offset_bytes, ROLE)
    }
}

pub(crate) fn slice_copy_bytes(source: &DataFrame, range: std::ops::Range<usize>) -> u128 {
    source.columns().iter().fold(0u128, |acc, col| {
        acc.saturating_add(col.slice_bytes(range.start, range.end))
    })
}

pub(crate) fn own_slice(
    source: &DataFrame,
    range: std::ops::Range<usize>,
    timestamps: &[i64],
    name: Option<&str>,
    tz: &Tz,
    budget: &mut MemoryBudget,
) -> Result<DataFrame> {
    let total_bytes = slice_copy_bytes(source, range.clone());
    budget.check_transient(range.len(), total_bytes, ROLE)?;
    let mut scope = budget.scope();
    let idx_ws = scope.workspace(ROLE);
    let mut ts = idx_ws.vec(timestamps.len())?;
    ts.try_extend_from_slice(timestamps, &idx_ws)?;
    let index = Index::new_in_budget(
        name.map(str::to_owned),
        IndexKind::Datetime(Buffer::from_admitted(ts, &idx_ws)?, tz.clone()),
        &mut scope,
    )?;
    let col_ws = scope.workspace(ROLE);
    let mut columns = col_ws.vec(source.width())?;
    for col in source.columns() {
        let segs = [ColumnSegment::Slice(col, range.clone())];
        columns.try_push(Column::join_segments_in(&segs, &mut scope)?, &col_ws)?;
    }
    let name_ws = scope.workspace(ROLE);
    let mut names = name_ws.vec(source.width())?;
    for col_name in source.names() {
        names.try_push(col_name.clone(), &name_ws)?;
    }
    let frame = DataFrame::from_admitted_parts(names, columns, index, &mut scope)?;
    scope.commit();
    Ok(frame)
}

pub(crate) type CheckI64<'a> = dyn FnMut(&str, i64) -> Result<()> + 'a;

pub(crate) fn check_column_i64(name: &str, column: &Column, check: &mut CheckI64<'_>) -> Result<()> {
    if let volas_core::column::fold::FoldValue::Number(volas_core::Scalar::I64(value)) =
        column.fold_value_at(0)
    {
        check(name, value)?;
    }
    Ok(())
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

fn fixed_result_elem_bytes(dtype: DType) -> u128 {
    match dtype {
        DType::Bool => 1,
        DType::F32 | DType::I32 => 4,
        DType::F64 | DType::I64 | DType::Datetime => 8,
        DType::Utf8 => 0,
    }
}

impl<'g, 's> FrameFold<'g, 's> {
    pub(crate) fn new(
        source: &'s DataFrame,
        groups: RowGroups<'g>,
        spec: &AggSpec,
        spare: Option<OpenSpare>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        Self::new_with_offsets(source, groups, None, spec, spare, budget)
    }

    pub(crate) fn new_with_offsets(
        source: &'s DataFrame,
        groups: RowGroups<'g>,
        group_offsets: Option<&[usize]>,
        spec: &AggSpec,
        spare: Option<OpenSpare>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let selects_text = |op: volas_core::CombineOp, dtype| {
            op.supports(dtype) && op.result_dtype(dtype) == DType::Utf8
        };
        if let Some(spare) = &spare {
            if source.names().iter().zip(source.columns()).any(|(name, col)| {
                col.dtype() == DType::Utf8 && selects_text(spec.op_for(name), col.dtype())
            }) {
                spare.preflight(budget)?;
            }
        }
        let spare_rows = spare.as_ref().map_or(0, |spare| spare.rows);
        let workspace = budget.workspace("column fold plans");
        let mut folds = workspace.vec(source.width())?;
        // A first-observation fold over one retained row can borrow its text
        // storage. Mixed reductions keep independently writable output.
        let share_singleton = spare.is_none() && groups.covers_singleton()
            && spec.reduction_options().min_count <= 1
            && source.names().iter().all(|name| spec.op_for(name) == volas_core::CombineOp::Keep);
        let group_count = group_offsets.map_or(1, |o| o.len().saturating_sub(1));
        let mut estimated_bytes = 0u128;
        for (name, col) in source.names().iter().zip(source.columns()) {
            let op = spec.op_for(name);
            if share_singleton && col.dtype() == DType::Utf8 && !col.has_missing() && selects_text(op, col.dtype()) {
                folds.try_push(Ok(FoldColumn::Share), &workspace)?;
                continue;
            }
            let bytes = match &spare {
                Some(spare) if selects_text(op, col.dtype()) => {
                    col.selected_string_bytes(op, spare.open.clone(), spec.reduction_options())?
                }
                _ => 0,
            };
            match groups.plan_fold(col, op, spec.reduction_options(), spare_rows, bytes) {
                Err((_, error @ VolasError::Memory(_))) => return Err(error),
                fold => {
                    if fold.is_ok() {
                        let out_dtype = op.result_dtype(col.dtype());
                        let col_est = if out_dtype == DType::Utf8 {
                            let mut payload = 0u128;
                            if let Some(offsets) = group_offsets {
                                for win in offsets.windows(2) {
                                    payload = payload.saturating_add(
                                        col.selected_string_bytes(
                                            op,
                                            win[0]..win[1],
                                            spec.reduction_options(),
                                        )? as u128,
                                    );
                                }
                            } else if group_count == 1 && !col.is_empty() {
                                payload = col.selected_string_bytes(
                                    op,
                                    0..col.len(),
                                    spec.reduction_options(),
                                )? as u128;
                            }
                            let extra = bytes as u128;
                            let cap = if spare_rows == 0 {
                                payload.saturating_add(extra)
                            } else {
                                payload.saturating_mul(2).max(payload.saturating_add(extra))
                            };
                            let off_bytes = (group_count as u128)
                                .saturating_add(spare_rows as u128)
                                .saturating_add(1)
                                .saturating_mul(8);
                            cap.saturating_add(off_bytes)
                        } else {
                            (group_count as u128)
                                .saturating_add(spare_rows as u128)
                                .saturating_mul(fixed_result_elem_bytes(out_dtype))
                        };
                        estimated_bytes = estimated_bytes.saturating_add(col_est);
                    }
                    folds.try_push(fold.map(FoldColumn::Reduce), &workspace)?;
                }
            }
        }
        Ok(Self { source, folds, estimated_bytes, group_count })
    }

    pub(crate) fn estimated_bytes(&self) -> u128 {
        self.estimated_bytes
    }

    pub(crate) fn check(&self) -> Result<()> {
        // Iteration order breaks ties between columns in the same period.
        if let Some((_, error)) = self.folds.as_slice().iter().filter_map(|fold| fold.as_ref().err())
            .min_by_key(|(period, _)| *period)
        {
            return Err(error.clone());
        }
        Ok(())
    }

    pub(crate) fn execute(
        self, index: Index, budget: &mut MemoryBudget, mut check_i64: Option<&mut CheckI64<'_>>,
    ) -> std::result::Result<DataFrame, FrameFoldError> {
        if check_i64.is_none() {
            self.check()?;
        }
        let mut scope = budget.scope();
        scope.check_transient(self.group_count, self.estimated_bytes, ROLE)?;
        let col_ws = scope.workspace(ROLE);
        let mut columns = col_ws.vec(self.folds.len())?;
        let (folds, _folds_owner) = self.folds.into_parts();
        let mut first_error = None;
        let inputs = self.source.names().iter().zip(self.source.columns());
        for ((name, original), fold) in inputs.zip(folds) {
            match fold.and_then(|plan| match plan {
                FoldColumn::Share => {
                    original.admit_storage_in(&mut scope).map_err(|error| (0, error))?;
                    Ok(original.clone())
                }
                FoldColumn::Reduce(plan) => plan.execute(&mut scope),
            }) {
                Ok(column) => {
                    if let Some(check) = check_i64.as_deref_mut() {
                        check_column_i64(name, &column, check)?;
                    }
                    columns.try_push(column, &col_ws)?;
                }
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
        let name_ws = scope.workspace(ROLE);
        let mut names = name_ws.vec(self.source.width())?;
        for name in self.source.names() {
            names.try_push(name.clone(), &name_ws)?;
        }
        let frame = DataFrame::from_admitted_parts(names, columns, index, &mut scope)?;
        scope.commit();
        Ok(frame)
    }
}

pub(crate) struct GridLabels<'a> {
    keys: &'a [i64],
    capacity: usize,
}

impl<'a> GridLabels<'a> {
    pub(crate) fn new(keys: &'a [i64], capacity: usize) -> Self {
        Self { keys, capacity }
    }

    pub(crate) fn execute(self, name: Option<&str>, tz: &Tz, budget: &mut MemoryBudget) -> Result<Index> {
        let mut scope = budget.scope();
        let workspace = scope.workspace(ROLE);
        let mut keys = workspace.vec(self.capacity)?;
        keys.try_extend_from_slice(self.keys, &workspace)?;
        let index = Index::new_in_budget(
            name.map(str::to_owned),
            IndexKind::Datetime(Buffer::from_admitted(keys, &workspace)?, tz.clone()),
            &mut scope,
        )?;
        scope.commit();
        Ok(index)
    }
}

pub(crate) fn row_positions(
    rows: usize, budget: &mut MemoryBudget,
) -> Result<volas_core::materialization::AdmittedVec<usize>> {
    let workspace = budget.workspace("period row positions");
    let mut positions = workspace.vec(rows)?;
    for row in 0..rows {
        positions.try_push(row, &workspace)?;
    }
    Ok(positions)
}

/// An open period may hold an unrepresentable sum until it is requested or
/// closes. Failures building the result frame must reach the caller immediately.
pub(crate) fn defer_overflow<T>(value: std::result::Result<T, FrameFoldError>) -> Result<Option<T>> {
    match value {
        Ok(value) => Ok(Some(value)),
        Err(FrameFoldError::Reduction(VolasError::Overflow(_) | VolasError::PrecisionLoss(_))) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CombineOp;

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
        let mut budget = MemoryBudget::host_default();
        let fold = FrameFold::new(&source, groups, &AggSpec::new(CombineOp::Sum, []), None, &mut budget).unwrap();
        let index = Index::positional(1).unwrap();

        assert!(matches!(defer_overflow(fold.execute(index, &mut budget, None)), Ok(None)));
        assert_eq!(budget.committed(), 0);
    }

    #[test]
    fn frame_fold_refuses_an_unrepresentable_string_reservation() {
        let source = DataFrame::new(
            vec!["s".into()], vec![Column::str(vec!["x".into()])], None,
        ).unwrap();
        let groups = RowGroups::single(&[0], 1).unwrap();
        let mut budget = MemoryBudget::host_default();
        let spare = OpenSpare { closed_groups: 1, rows: usize::MAX, open: 0..1 };
        assert!(matches!(
            FrameFold::new(&source, groups, &AggSpec::new(CombineOp::Replace, []), Some(spare), &mut budget),
            Err(VolasError::Overflow(_))
        ));
    }

    #[test]
    fn frame_fold_rejects_impossible_offsets_before_reading_the_open_bucket() {
        let source = DataFrame::new(
            vec!["s".into()], vec![Column::str(vec!["x".into()])], None,
        ).unwrap();
        let groups = RowGroups::single(&[0], 1).unwrap();
        // The endpoint reader reports Shape for this range. A capacity
        // refusal must arrive before the planner even inspects the endpoint.
        let mut budget = MemoryBudget::with_cap(Some(1));
        for rows in [usize::MAX, 1] {
            let spare = OpenSpare { closed_groups: 1, rows, open: 1..2 };
            let result = FrameFold::new(
                &source, groups, &AggSpec::new(CombineOp::Replace, []), Some(spare), &mut budget,
            );
            assert!(
                match rows {
                    usize::MAX => matches!(&result, Err(VolasError::Overflow(_))),
                    _ => matches!(&result, Err(VolasError::Memory(_))),
                },
                "expected capacity refusal before endpoint access, got {:?}", result.err(),
            );
        }
        assert_eq!(budget.committed(), 0);
    }
    #[test]
    fn a_wide_fold_respects_the_working_set_cap() {
        let width = 32;
        let frame = DataFrame::new(
            (0..width).map(|i| format!("column{i}")).collect(),
            (0..width).map(|i| Column::i64(vec![i as i64])).collect(),
            None,
        ).unwrap();
        let groups = RowGroups::single(&[0], 1).unwrap();
        let mut budget = MemoryBudget::with_cap(Some(256));
        assert!(matches!(
            FrameFold::new(&frame, groups, &AggSpec::new(CombineOp::Replace, []), None, &mut budget),
            Err(VolasError::Memory(_)),
        ));
        assert_eq!(budget.committed(), 0);
        assert_eq!(frame.columns()[31].as_i64().unwrap(), [31]);
    }
}
