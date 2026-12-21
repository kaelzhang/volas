//! A frame layer over the core column folds. Each column's immutable groups,
//! operation and storage slot are established before the first output allocation.

use volas_core::column::fold::ColumnFold;
use volas_core::column::join::ColumnSegment;
use volas_core::materialization::{
    capacity_overflow, AdmittedVec, AllocLayout, AllocPlan, AllocSink, BudgetScope, BufferLayout,
    HashSetLayout, Utf8BufferLayout, ValidityLayout, VecLayout,
};
use volas_core::{
    Column, DType, DataFrame, FoldPlan, Index, IndexKind, MemoryBudget, Result, RowGroups, Tz,
    VolasError,
};

use crate::AggSpec;

pub(crate) const ROLE: &str = "cumulated frame bytes";

pub(crate) type FoldPartsOutcome =
    std::result::Result<(AdmittedVec<String>, AdmittedVec<Column>), FrameFoldError>;

pub(crate) struct FrameFold<'g, 's> {
    source: &'s DataFrame,
    folds: AdmittedVec<std::result::Result<FoldColumn<'g, 's>, (usize, VolasError)>>,
}

enum FoldColumn<'g, 's> {
    Share,
    Reduce { plan: FoldPlan<'g, 's>, acc_bytes: u128 },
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

pub(crate) fn checked_add_bytes(a: u128, b: u128, role: &'static str) -> Result<u128> {
    a.checked_add(b).ok_or_else(|| capacity_overflow(role))
}

/// Composable layout for owning a row slice of `source` with datetime `timestamps`.
pub(crate) struct OwnSliceLayout<'s> {
    source: &'s DataFrame,
    range: std::ops::Range<usize>,
    timestamps: &'s [i64],
    name: Option<&'s str>,
    tz: &'s Tz,
}

impl<'s> OwnSliceLayout<'s> {
    pub(crate) fn new(
        source: &'s DataFrame,
        range: std::ops::Range<usize>,
        timestamps: &'s [i64],
        name: Option<&'s str>,
        tz: &'s Tz,
    ) -> Self {
        Self { source, range, timestamps, name, tz }
    }
}

impl AllocLayout for OwnSliceLayout<'_> {
    type Output = (AdmittedVec<String>, AdmittedVec<Column>, Index);

    fn exact_bytes(&self) -> Result<u128> {
        let width = self.source.width();
        let strictly_increasing = self.timestamps.windows(2).all(|w| w[0] < w[1]);
        let index_check = if strictly_increasing {
            0
        } else {
            HashSetLayout::<i64>::new(self.timestamps.len()).exact_bytes()?
        };
        let mut total = BufferLayout::<i64>::new(self.timestamps.len()).exact_bytes()?;
        total = checked_add_bytes(total, VecLayout::<Column>::new(width).exact_bytes()?, ROLE)?;
        total = checked_add_bytes(total, VecLayout::<String>::new(width).exact_bytes()?, ROLE)?;
        total = checked_add_bytes(total, index_check, ROLE)?;
        for col in self.source.columns() {
            let segs = [ColumnSegment::Slice(col, self.range.clone())];
            let plan = Column::plan_join_segments(&segs, col.dtype())?;
            let payload = match plan.dtype {
                DType::Utf8 => {
                    let data_len = usize::try_from(plan.str_payload)
                        .map_err(|_| capacity_overflow(ROLE))?;
                    Utf8BufferLayout::new(plan.total_len, data_len).exact_bytes()?
                }
                DType::F64 => BufferLayout::<f64>::new(plan.total_len).exact_bytes()?,
                DType::F32 => BufferLayout::<f32>::new(plan.total_len).exact_bytes()?,
                DType::I64 | DType::Datetime => {
                    BufferLayout::<i64>::new(plan.total_len).exact_bytes()?
                }
                DType::I32 => BufferLayout::<i32>::new(plan.total_len).exact_bytes()?,
                DType::Bool => BufferLayout::<bool>::new(plan.total_len).exact_bytes()?,
            };
            total = checked_add_bytes(total, payload, ROLE)?;
            if plan.has_nulls {
                let validity = ValidityLayout::new(plan.total_len).exact_bytes()?;
                total = checked_add_bytes(total, validity, ROLE)?;
            }
        }
        Ok(total)
    }

    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
        let width = self.source.width();
        let mut ts = BufferLayout::<i64>::new(self.timestamps.len()).allocate(sink)?;
        ts.extend_from_slice(self.timestamps);
        let ts_buf = ts.finish()?;
        let mut columns = VecLayout::<Column>::new(width).allocate(sink)?;
        let mut names = VecLayout::<String>::new(width).allocate(sink)?;
        let index = Index::new_in(
            self.name.map(str::to_owned),
            IndexKind::Datetime(ts_buf, self.tz.clone()),
            sink,
        )?;
        for col in self.source.columns() {
            let segs = [ColumnSegment::Slice(col, self.range.clone())];
            let joined = volas_core::column::join::join_segments_in(&segs, sink)?;
            columns.push_reserved(joined);
        }
        for col_name in self.source.names() {
            names.push_reserved(col_name.clone());
        }
        Ok((names, columns, index))
    }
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
    let mut scope = budget.scope();
    let (names, columns, index) = {
        let mut plan = AllocPlan::empty();
        let slice_tok = plan.output(OwnSliceLayout::new(source, range, timestamps, name, tz))?;
        let funded = plan.fund(&mut scope, ROLE, width)?;
        funded.alloc(slice_tok)?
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
            let acc_bytes = if groups.is_empty() {
                0
            } else {
                ColumnFold::<()>::heap_bytes(col.dtype(), op)
            };
            match groups.plan_fold(col, op, spec.reduction_options(), spare_rows, bytes) {
                Err((_, error @ VolasError::Memory(_))) => return Err(error),
                fold => {
                    let entry = fold.map(|plan| FoldColumn::Reduce { plan, acc_bytes });
                    folds.try_push(entry, &mut sink)?;
                }
            }
        }
        drop(sink);
        scope.commit();
        Ok(Self { source, folds })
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

    pub(crate) fn layout_bytes(&self) -> Result<u128> {
        let mut total = VecLayout::<Column>::new(self.folds.len()).exact_bytes()?;
        total = checked_add_bytes(
            total,
            VecLayout::<String>::new(self.source.width()).exact_bytes()?,
            ROLE,
        )?;
        for fold in self.folds.as_slice() {
            if let Ok(FoldColumn::Reduce { plan, acc_bytes }) = fold {
                total = checked_add_bytes(total, plan.output_bytes(), ROLE)?;
                total = checked_add_bytes(total, *acc_bytes, ROLE)?;
            }
        }
        Ok(total)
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
    ) -> Result<FoldPartsOutcome> {
        let mut columns = VecLayout::<Column>::new(self.folds.len()).allocate(sink)?;
        let mut names = VecLayout::<String>::new(self.source.width()).allocate(sink)?;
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
                        if let Err(err) = check_column_i64(name, &column, check) {
                            return Ok(Err(err.into()));
                        }
                    }
                    columns.push_reserved(column);
                }
                Err((_, error @ (VolasError::Memory(_) | VolasError::PlanExhausted { .. }))) => {
                    return Err(error);
                }
                Err((0, error)) => return Ok(Err(FrameFoldError::Reduction(error))),
                Err((period, error)) => {
                    if first_error.as_ref().is_none_or(|(earliest, _)| period < *earliest) {
                        first_error = Some((period, error));
                    }
                }
            }
        }
        if let Some((_, error)) = first_error {
            return Ok(Err(FrameFoldError::Reduction(error)));
        }
        for name in self.source.names() {
            names.push_reserved(name.clone());
        }
        Ok(Ok((names, columns)))
    }

    pub(crate) fn into_layout<'c, 'd>(
        self,
        check_i64: Option<&'c mut CheckI64<'d>>,
    ) -> FrameFoldLayout<'g, 's, 'c, 'd> {
        FrameFoldLayout { fold: self, check_i64 }
    }

    pub(crate) fn execute(
        self, index: Index, budget: &mut MemoryBudget, check_i64: Option<&mut CheckI64<'_>>,
    ) -> std::result::Result<DataFrame, FrameFoldError> {
        if check_i64.is_none() {
            self.check()?;
        }
        let width = self.source.width();
        let mut scope = budget.scope();
        self.admit_shared(&mut scope)?;
        let (names, columns) = {
            let mut plan = AllocPlan::empty();
            let fold_tok = plan.output(self.into_layout(check_i64))?;
            let funded = plan.fund(&mut scope, ROLE, width)?;
            funded.alloc(fold_tok)??
        };
        let frame = DataFrame::from_admitted_parts(names, columns, index, &mut scope)?;
        scope.commit();
        Ok(frame)
    }
}

/// Composable layout for executing a [`FrameFold`] into admitted names and columns.
pub(crate) struct FrameFoldLayout<'g, 's, 'c, 'd> {
    fold: FrameFold<'g, 's>,
    check_i64: Option<&'c mut CheckI64<'d>>,
}

impl AllocLayout for FrameFoldLayout<'_, '_, '_, '_> {
    type Output = std::result::Result<(AdmittedVec<String>, AdmittedVec<Column>), FrameFoldError>;

    fn exact_bytes(&self) -> Result<u128> {
        self.fold.layout_bytes()
    }

    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
        self.fold.execute_parts_in(sink, self.check_i64, None)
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

    pub(crate) fn into_layout<'b>(self, name: Option<&'b str>, tz: &'b Tz) -> GridLabelsLayout<'a, 'b> {
        GridLabelsLayout { labels: self, name, tz }
    }

    pub(crate) fn execute(self, name: Option<&str>, tz: &Tz, budget: &mut MemoryBudget) -> Result<Index> {
        let cap = self.capacity;
        let mut scope = budget.scope();
        let index = {
            let mut plan = AllocPlan::empty();
            let keys_tok = plan.output(self.into_layout(name, tz))?;
            let funded = plan.fund(&mut scope, ROLE, cap)?;
            funded.alloc(keys_tok)?
        };
        scope.commit();
        Ok(index)
    }
}

/// Composable layout for materializing [`GridLabels`] as a datetime [`Index`].
pub(crate) struct GridLabelsLayout<'a, 'b> {
    labels: GridLabels<'a>,
    name: Option<&'b str>,
    tz: &'b Tz,
}

impl AllocLayout for GridLabelsLayout<'_, '_> {
    type Output = Index;

    fn exact_bytes(&self) -> Result<u128> {
        let mut total = BufferLayout::<i64>::new(self.labels.capacity).exact_bytes()?;
        if !self.labels.keys.windows(2).all(|w| w[0] < w[1]) {
            let check = HashSetLayout::<i64>::new(self.labels.keys.len()).exact_bytes()?;
            total = checked_add_bytes(total, check, ROLE)?;
        }
        Ok(total)
    }

    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Self::Output> {
        let mut keys = BufferLayout::<i64>::new(self.labels.capacity).allocate(sink)?;
        keys.extend_from_slice(self.labels.keys);
        let buf = keys.finish()?;
        Index::new_in(self.name.map(str::to_owned), IndexKind::Datetime(buf, self.tz.clone()), sink)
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
