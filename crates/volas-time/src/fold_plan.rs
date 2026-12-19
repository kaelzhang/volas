//! A frame layer over the core column folds. Each column's immutable groups,
//! operation and storage slot are established before the first output allocation.

use volas_core::column::fold::ColumnFold;
use volas_core::column::join::ColumnSegment;
use volas_core::materialization::{
    buffer_bytes, capacity_overflow, hashset_table_bytes, utf8_buffer_bytes, validity_bytes,
    vec_bytes, AdmittedVec, AllocSink, BudgetScope,
};
use volas_core::{
    Column, DType, DataFrame, FoldPlan, Index, IndexKind, MemoryBudget, Result, RowGroups, Tz,
    VolasError,
};

use crate::AggSpec;

pub(crate) const ROLE: &str = "cumulated frame bytes";

pub(crate) struct FrameFold<'g, 's> {
    source: &'s DataFrame,
    folds: AdmittedVec<std::result::Result<FoldColumn<'g, 's>, (usize, VolasError)>>,
}

enum FoldColumn<'g, 's> {
    Share,
    Reduce {
        plan: FoldPlan<'g, 's>,
        overhead_bytes: u128,
    },
}

/// Closed output headroom and the open-period row range during cumulation.
pub(crate) struct OpenSpare {
    pub(crate) closed_groups: usize,
    pub(crate) rows: usize,
    pub(crate) open: std::ops::Range<usize>,
}

impl OpenSpare {
    fn check_overflow(&self) -> Result<()> {
        let total_rows = self.closed_groups.checked_add(self.rows)
            .ok_or_else(|| capacity_overflow(ROLE))?;
        let offset_count = total_rows.checked_add(1)
            .ok_or_else(|| capacity_overflow(ROLE))?;
        let _ = (offset_count as u128)
            .checked_mul(std::mem::size_of::<i64>() as u128)
            .ok_or_else(|| capacity_overflow(ROLE))?;
        Ok(())
    }
}

pub(crate) fn slice_copy_bytes(source: &DataFrame, range: std::ops::Range<usize>) -> u128 {
    source.columns().iter().fold(0u128, |acc, col| {
        let segs = [ColumnSegment::Slice(col, range.clone())];
        let col_bytes = match Column::plan_join_segments(&segs, col.dtype()) {
            Ok(plan) => {
                let payload = match plan.dtype {
                    DType::Utf8 => {
                        let data_len = usize::try_from(plan.str_payload).unwrap_or(usize::MAX);
                        utf8_buffer_bytes(plan.total_len, data_len)
                    }
                    DType::F64 => buffer_bytes::<f64>(plan.total_len),
                    DType::F32 => buffer_bytes::<f32>(plan.total_len),
                    DType::I64 | DType::Datetime => buffer_bytes::<i64>(plan.total_len),
                    DType::I32 => buffer_bytes::<i32>(plan.total_len),
                    DType::Bool => buffer_bytes::<bool>(plan.total_len),
                };
                let validity = if plan.has_nulls {
                    validity_bytes(plan.total_len)
                } else {
                    0
                };
                payload.saturating_add(validity)
            }
            Err(_) => col.slice_bytes(range.start, range.end),
        };
        acc.saturating_add(col_bytes)
    })
}

pub(crate) fn own_slice_bytes(
    source: &DataFrame,
    range: std::ops::Range<usize>,
    timestamps: &[i64],
) -> u128 {
    let width = source.width();
    let copy_bytes = slice_copy_bytes(source, range);
    let monotonic = timestamps.windows(2).all(|w| w[0] < w[1])
        || timestamps.windows(2).all(|w| w[0] > w[1]);
    let index_check = if monotonic {
        0
    } else {
        hashset_table_bytes::<i64>(timestamps.len())
    };
    buffer_bytes::<i64>(timestamps.len())
        .saturating_add(vec_bytes::<Column>(width))
        .saturating_add(vec_bytes::<String>(width))
        .saturating_add(index_check)
        .saturating_add(copy_bytes)
}

pub(crate) fn own_slice_parts_in(
    source: &DataFrame,
    range: std::ops::Range<usize>,
    timestamps: &[i64],
    name: Option<&str>,
    tz: &Tz,
    sink: &mut AllocSink<'_, '_>,
) -> Result<(AdmittedVec<String>, AdmittedVec<Column>, Index)> {
    let width = source.width();
    let mut ts = sink.vec::<i64>(timestamps.len())?;
    ts.try_extend_from_slice(timestamps, sink)?;
    let ts_buf = sink.buffer(ts)?;
    let mut columns = sink.vec::<Column>(width)?;
    let mut names = sink.vec::<String>(width)?;
    let index = Index::new_in(
        name.map(str::to_owned),
        IndexKind::Datetime(ts_buf, tz.clone()),
        sink,
    )?;
    for col in source.columns() {
        let segs = [ColumnSegment::Slice(col, range.clone())];
        let joined = volas_core::column::join::join_segments_in(&segs, sink)?;
        columns.try_push(joined, sink)?;
    }
    for col_name in source.names() {
        names.try_push(col_name.clone(), sink)?;
    }
    Ok((names, columns, index))
}

pub(crate) fn own_slice(
    source: &DataFrame,
    range: std::ops::Range<usize>,
    timestamps: &[i64],
    name: Option<&str>,
    tz: &Tz,
    budget: &mut MemoryBudget,
) -> Result<DataFrame> {
    let width = source.width();
    let total_bytes = own_slice_bytes(source, range.clone(), timestamps);
    let mut scope = budget.scope();
    let (names, columns, index) = {
        let mut sink = scope.pre_reserve(ROLE, width, total_bytes)?;
        own_slice_parts_in(source, range, timestamps, name, tz, &mut sink)?
    };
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

impl<'g, 's> FrameFold<'g, 's> {
    pub(crate) fn new(
        source: &'s DataFrame,
        groups: RowGroups<'g>,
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
                spare.check_overflow()?;
            }
        }
        let spare_rows = spare.as_ref().map_or(0, |spare| spare.rows);
        let mut scope = budget.scope();
        let mut sink = scope.sink("column fold plans");
        let mut folds = sink.vec(source.width())?;
        // A first-observation fold over one retained row can borrow its text
        // storage. Mixed reductions keep independently writable output.
        let share_singleton = spare.is_none() && groups.covers_singleton()
            && spec.reduction_options().min_count <= 1
            && source.names().iter().all(|name| spec.op_for(name) == volas_core::CombineOp::Keep);
        for (name, col) in source.names().iter().zip(source.columns()) {
            let op = spec.op_for(name);
            if share_singleton && col.dtype() == DType::Utf8 && !col.has_missing() && selects_text(op, col.dtype()) {
                folds.try_push(Ok(FoldColumn::Share), &mut sink)?;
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
                    let entry = fold.map(|plan| {
                        let acc = if !groups.is_empty() {
                            ColumnFold::<()>::heap_bytes(col.dtype(), op)
                        } else {
                            0
                        };
                        FoldColumn::Reduce {
                            plan,
                            overhead_bytes: acc,
                        }
                    });
                    folds.try_push(entry, &mut sink)?;
                }
            }
        }
        drop(sink);
        scope.commit();
        Ok(Self { source, folds })
    }

    pub(crate) fn output_bytes(&self) -> u128 {
        self.folds.as_slice().iter().fold(0u128, |acc, fold| match fold {
            Ok(FoldColumn::Reduce { plan, overhead_bytes }) => {
                acc.saturating_add(plan.output_bytes()).saturating_add(*overhead_bytes)
            }
            _ => acc,
        })
    }

    pub(crate) fn execute_bytes(&self) -> u128 {
        vec_bytes::<Column>(self.folds.len())
            .saturating_add(vec_bytes::<String>(self.source.width()))
            .saturating_add(self.output_bytes())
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

    pub(crate) fn admit_shared(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        for (original, fold) in self.source.columns().iter().zip(self.folds.as_slice()) {
            if matches!(fold, Ok(FoldColumn::Share)) {
                original.admit_storage_in(scope)?;
            }
        }
        Ok(())
    }

    pub(crate) fn execute_parts_in(
        self,
        sink: &mut AllocSink<'_, '_>,
        mut check_i64: Option<&mut CheckI64<'_>>,
        share_from: Option<&[Column]>,
    ) -> std::result::Result<(AdmittedVec<String>, AdmittedVec<Column>), FrameFoldError> {
        let mut columns = sink.vec::<Column>(self.folds.len())?;
        let mut names = sink.vec::<String>(self.source.width())?;
        let (folds, _folds_owner) = self.folds.into_parts();
        let mut first_error = None;
        let source_cols = share_from.unwrap_or_else(|| self.source.columns());
        let inputs = self.source.names().iter().zip(source_cols);
        for ((name, original), fold) in inputs.zip(folds) {
            match fold.and_then(|plan| match plan {
                FoldColumn::Share => Ok(original.clone()),
                FoldColumn::Reduce { plan, .. } => plan.execute_in(sink),
            }) {
                Ok(column) => {
                    if let Some(check) = check_i64.as_deref_mut() {
                        check_column_i64(name, &column, check)?;
                    }
                    columns.try_push(column, sink)?;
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
        for name in self.source.names() {
            names.try_push(name.clone(), sink)?;
        }
        Ok((names, columns))
    }

    pub(crate) fn execute(
        self, index: Index, budget: &mut MemoryBudget, check_i64: Option<&mut CheckI64<'_>>,
    ) -> std::result::Result<DataFrame, FrameFoldError> {
        if check_i64.is_none() {
            self.check()?;
        }
        let mut scope = budget.scope();
        self.admit_shared(&mut scope)?;
        let total_bytes = self.execute_bytes();
        let width = self.source.width();
        let (names, columns) = {
            let mut sink = scope.pre_reserve(ROLE, width, total_bytes)?;
            self.execute_parts_in(&mut sink, check_i64, None)?
        };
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

    pub(crate) fn bytes(&self) -> u128 {
        buffer_bytes::<i64>(self.capacity)
    }

    pub(crate) fn execute_in(
        self,
        name: Option<&str>,
        tz: &Tz,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<Index> {
        let mut keys = sink.vec::<i64>(self.capacity)?;
        keys.try_extend_from_slice(self.keys, sink)?;
        let buf = sink.buffer(keys)?;
        Index::new_in(name.map(str::to_owned), IndexKind::Datetime(buf, tz.clone()), sink)
    }

    pub(crate) fn execute(self, name: Option<&str>, tz: &Tz, budget: &mut MemoryBudget) -> Result<Index> {
        let total = self.bytes();
        let mut scope = budget.scope();
        let index = {
            let mut sink = scope.pre_reserve(ROLE, self.capacity, total)?;
            self.execute_in(name, tz, &mut sink)?
        };
        scope.commit();
        Ok(index)
    }
}

pub(crate) fn row_positions(
    rows: usize, budget: &mut MemoryBudget,
) -> Result<volas_core::materialization::AdmittedVec<usize>> {
    let mut scope = budget.scope();
    let mut sink = scope.sink("period row positions");
    let mut positions = sink.vec(rows)?;
    for row in 0..rows {
        positions.try_push(row, &mut sink)?;
    }
    drop(sink);
    scope.commit();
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
        let handle = volas_core::BudgetLedgerHandle::tracked();
        let mut budget = handle.open_budget();
        let fold = FrameFold::new(&source, groups, &AggSpec::new(CombineOp::Sum, []), None, &mut budget).unwrap();
        let index = Index::positional(1).unwrap();

        assert!(matches!(defer_overflow(fold.execute(index, &mut budget, None)), Ok(None)));
        assert_eq!(handle.committed(), 0);
    }

    #[test]
    fn frame_fold_refuses_an_unrepresentable_string_reservation() {
        let source = DataFrame::new(
            vec!["s".into()], vec![Column::str(vec!["x".into()])], None,
        ).unwrap();
        let groups = RowGroups::single(&[0], 1).unwrap();
        let mut budget = MemoryBudget::tracked();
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
        let handle = volas_core::BudgetLedgerHandle::with_cap(1);
        let mut budget = handle.open_budget();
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
        assert_eq!(handle.committed(), 0);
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
        let handle = volas_core::BudgetLedgerHandle::with_cap(256);
        let mut budget = handle.open_budget();
        assert!(matches!(
            FrameFold::new(&frame, groups, &AggSpec::new(CombineOp::Replace, []), None, &mut budget),
            Err(VolasError::Memory(_)),
        ));
        assert_eq!(handle.committed(), 0);
        assert_eq!(frame.columns()[31].as_i64().unwrap(), [31]);
    }
}
