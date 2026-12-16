//! A frame layer over the core column folds. Each column's immutable groups,
//! operation and storage slot are established before the first output allocation.

use volas_core::materialization::capacity_overflow;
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

/// Reserve the typed planning directory while its output plan is still being built.
pub(crate) fn reserve_fold_directory<T>(
    budget: &mut MemoryBudget, width: usize, role: &'static str,
) -> Result<(Vec<T>, volas_core::MemoryReservation)> {
    let bytes = std::alloc::Layout::array::<T>(width)
        .map_err(|_| capacity_overflow(role))?.size() as u128;
    let credit = if bytes == 0 {
        volas_core::MemoryReservation::default()
    } else {
        volas_core::MemoryReservation::try_reserve(budget, width, bytes, role)?
    };
    Ok((volas_core::reserve_rows(width, role)?, credit))
}

pub(crate) struct FrameFold<'g, 's> {
    source: &'s DataFrame,
    folds: Vec<std::result::Result<FoldColumn<'g, 's>, (usize, VolasError)>>,
    columns: PlanSlot,
    _directory: volas_core::MemoryReservation,
}

enum FoldColumn<'g, 's> {
    Share,
    Reduce(FoldPlan<'g, 's>),
}

/// Closed output headroom and the other output bytes live during cumulation.
pub(crate) struct OpenSpare {
    pub(crate) closed_groups: usize,
    pub(crate) rows: usize,
    pub(crate) open: std::ops::Range<usize>,
    pub(crate) coexisting_bytes: u128,
}

impl OpenSpare {
    fn preflight(
        &self, mat: &MaterializationPlan, source: &DataFrame, groups: RowGroups<'_>, spec: &AggSpec, budget: &MemoryBudget,
    ) -> Result<()> {
        let rows = self.closed_groups.checked_add(self.rows)
            .ok_or_else(|| capacity_overflow(ROLE))?;
        let mut floor = MaterializationPlan::new(ROLE, self.closed_groups);
        // With zero groups there are no values to read. Reserving all output
        // rows as spare uses Core's growing layout, including its UTF-8 offset
        // slot and minimum fixed-width capacity. Any spare payload bytes
        // depend on the lengths of the selected strings.
        let empty = groups.prefix(0);
        for (name, column) in source.names().iter().zip(source.columns()) {
            let op = spec.op_for(name);
            empty.plan_fold(&mut floor, column, op, spec.reduction_options(), rows, 0)
                .map_err(|(_, error)| error)?;
        }
        let peak = mat.peak_bytes().saturating_add(self.coexisting_bytes)
            .saturating_add(floor.peak_bytes());
        budget.check_transient(self.closed_groups.saturating_add(self.open.len()), peak, ROLE)
    }
}

/// Bytes of an output whose payload-dependent storage has not been measured.
pub(crate) fn frame_output_floor(
    source: &DataFrame, rows: usize, dtype: impl Fn(&str, DType) -> DType,
) -> u128 {
    let columns = source.names().iter().zip(source.columns()).map(|(name, col)| {
        let dtype = dtype(name, col.dtype());
        let validity = volas_core::ValiditySpec::None;
        if dtype == DType::Utf8 {
            BufferKind::StrColumn { rows, spare_rows: 0, payload_bytes: 0, spare_bytes: 0, validity }
        } else {
            BufferKind::FixedColumn { dtype, rows, spare: 0, validity }
        }.bytes()
    });
    columns.sum::<u128>() + source.width() as u128 * std::mem::size_of::<Column>() as u128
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
        mat: &mut MaterializationPlan,
        source: &'s DataFrame,
        groups: RowGroups<'g>,
        spec: &AggSpec,
        spare: Option<OpenSpare>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let columns = words::<Column>(mat, source.width());
        let selects_text = |op: volas_core::CombineOp, dtype| {
            op.supports(dtype) && op.result_dtype(dtype) == DType::Utf8
        };
        if let Some(spare) = &spare {
            if source.names().iter().zip(source.columns()).any(|(name, col)| {
                col.dtype() == DType::Utf8 && selects_text(spec.op_for(name), col.dtype())
            }) {
                spare.preflight(mat, source, groups, spec, budget)?;
            }
        }
        let spare_rows = spare.as_ref().map_or(0, |spare| spare.rows);
        let (mut folds, directory) = reserve_fold_directory(budget, source.width(), "column fold plans")?;
        // A first-observation fold over one retained row can borrow its text
        // storage. Mixed reductions keep independently writable output.
        let share_singleton = spare.is_none() && groups.covers_singleton()
            && spec.reduction_options().min_count <= 1
            && source.names().iter().all(|name| spec.op_for(name) == volas_core::CombineOp::Keep);
        for (name, col) in source.names().iter().zip(source.columns()) {
            let op = spec.op_for(name);
            if share_singleton && col.dtype() == DType::Utf8 && !col.has_missing() && selects_text(op, col.dtype()) {
                folds.push(Ok(FoldColumn::Share));
                continue;
            }
            let bytes = match &spare {
                Some(spare) if selects_text(op, col.dtype()) => {
                    col.selected_string_bytes(op, spare.open.clone(), spec.reduction_options())?
                }
                _ => 0,
            };
            match groups.plan_fold(mat, col, op, spec.reduction_options(), spare_rows, bytes) {
                Err((_, error @ VolasError::Memory(_))) => return Err(error),
                fold => folds.push(fold.map(FoldColumn::Reduce)),
            }
        }
        Ok(Self { source, folds, columns, _directory: directory })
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
        self, index: Index, admitted: &mut AdmittedPlan, mut check_i64: Option<&mut CheckI64<'_>>,
    ) -> std::result::Result<DataFrame, FrameFoldError> {
        if check_i64.is_none() {
            self.check()?;
        }
        let mut columns = admitted.alloc_vec(self.columns, self.folds.len())?;
        let mut first_error = None;
        let inputs = self.source.names().iter().zip(self.source.columns());
        for ((name, original), fold) in inputs.zip(self.folds) {
            match fold.and_then(|plan| match plan {
                FoldColumn::Share => Ok(original.clone()),
                FoldColumn::Reduce(plan) => plan.execute(admitted),
            }) {
                Ok(column) => {
                    if let Some(check) = check_i64.as_deref_mut() {
                        check_column_i64(name, &column, check)?;
                    }
                    columns.push(column);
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
    let mut scope = budget.scope();
    let mut admitted = mat.admit(&mut scope)?;
    let mut positions = admitted.alloc_vec(slot, rows)?;
    positions.extend(0..rows);
    admitted.finish();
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
        let mut budget = MemoryBudget::host_default();
        let fold = FrameFold::new(&mut mat, &source, groups, &AggSpec::new(Agg::Sum, []), None, &mut budget).unwrap();
        let mut scope = budget.scope();
        let mut admitted = mat.admit(&mut scope).unwrap();
        let index = Index::positional(1).unwrap();

        assert!(matches!(defer_overflow(fold.execute(index, &mut admitted, None)), Ok(None)));
        drop(admitted);
        drop(scope);
    }

    #[test]
    fn frame_fold_refuses_an_unrepresentable_string_reservation() {
        let source = DataFrame::new(
            vec!["s".into()], vec![Column::str(vec!["x".into()])], None,
        ).unwrap();
        let groups = RowGroups::single(&[0], 1).unwrap();
        let mut mat = MaterializationPlan::new(ROLE, 1);
        let mut budget = MemoryBudget::host_default();
        let spare = OpenSpare { closed_groups: 1, rows: usize::MAX, open: 0..1, coexisting_bytes: 0 };
        assert!(matches!(
            FrameFold::new(&mut mat, &source, groups, &AggSpec::new(Agg::Last, []), Some(spare), &mut budget),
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
            let mut mat = MaterializationPlan::new(ROLE, 1);
            let spare = OpenSpare { closed_groups: 1, rows, open: 1..2, coexisting_bytes: 0 };
            let result = FrameFold::new(
                &mut mat, &source, groups, &AggSpec::new(Agg::Last, []), Some(spare), &mut budget,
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
    fn column_fold_refuses_the_actual_plan_directory_before_building_output() {
        type Entry = std::result::Result<FoldColumn<'static, 'static>, (usize, VolasError)>;
        let width = 7;
        let frame = DataFrame::new(
            (0..width).map(|i| format!("column{i}")).collect(),
            (0..width).map(|i| Column::i64(vec![i as i64])).collect(),
            None,
        ).unwrap();
        let groups = RowGroups::single(&[0], 1).unwrap();
        let mut budget = MemoryBudget::host_default();
        let mut mat = MaterializationPlan::new(ROLE, 1);
        let (result, fired) = crate::agg::allocation::refuse_next_layout(
            width * std::mem::size_of::<Entry>(), std::mem::align_of::<Entry>(),
            || FrameFold::new(&mut mat, &frame, groups, &AggSpec::new(Agg::Last, []), None, &mut budget),
        );
        assert!(fired);
        assert!(matches!(result, Err(VolasError::Memory(message)) if message.contains("column fold plans")));
        assert_eq!(budget.committed(), 0);
        assert_eq!(frame.columns()[width - 1].as_i64().unwrap(), [6]);
    }

}
