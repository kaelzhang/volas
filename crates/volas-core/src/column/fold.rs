//! Typed aggregation over checked column positions.

use super::*;
use crate::column::reduce::{classify, NumericFold, Reduction as NumericReduction, ReductionOptions, Row};
use crate::{
    AdmittedPlan, BufferKind, Lifetime, MaterializationPlan, PlanSlot, SharingMode, ValiditySpec,
};
use super::groups::FoldStorage;

pub(crate) fn same_fold_value(left: FoldValue<'_>, right: FoldValue<'_>) -> bool {
    match (left, right) {
        (FoldValue::Missing, FoldValue::Missing) => true,
        (FoldValue::Number(Scalar::F32(a)), FoldValue::Number(Scalar::F32(b))) => a.to_bits() == b.to_bits(),
        (FoldValue::Number(Scalar::F64(a)), FoldValue::Number(Scalar::F64(b))) => a.to_bits() == b.to_bits(),
        (FoldValue::Number(a), FoldValue::Number(b)) => a == b,
        (FoldValue::Datetime(a), FoldValue::Datetime(b)) => a == b,
        (FoldValue::Text(a), FoldValue::Text(b)) => a == b,
        _ => false,
    }
}

/// The typed operation used by both cell folds and grouped reductions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CombineOp {
    /// Select the first participating value.
    Keep,
    /// Select the last participating value.
    Replace,
    /// Running maximum.
    Max,
    /// Running minimum.
    Min,
    /// Running sum.
    Sum,
    /// Count valid source cells into an I64 result.
    Count,
}

impl CombineOp {
    /// The aggregation support table, owned here once: `first` /
    /// `last` (`Keep` / `Replace`) take any dtype; `max` / `min` the four numeric
    /// dtypes and datetime; `sum` the four numeric dtypes only (a sum of instants is
    /// not an instant). Count accepts every dtype and returns I64.
    #[doc(hidden)]
    pub fn supports(self, dtype: DType) -> bool {
        match self {
            CombineOp::Keep | CombineOp::Replace | CombineOp::Count => true,
            CombineOp::Max | CombineOp::Min => dtype.is_numeric() || dtype == DType::Datetime,
            CombineOp::Sum => dtype.is_numeric(),
        }
    }

    /// The aggregator's name.
    #[doc(hidden)]
    pub fn name(self) -> &'static str {
        match self {
            CombineOp::Keep => "first",
            CombineOp::Replace => "last",
            CombineOp::Max => "max",
            CombineOp::Min => "min",
            CombineOp::Sum => "sum",
            CombineOp::Count => "count",
        }
    }

    /// The output dtype for a supported source dtype.
    #[doc(hidden)]
    pub fn result_dtype(self, source_dtype: DType) -> DType {
        if self == Self::Count { DType::I64 } else { source_dtype }
    }

    pub(super) fn numeric_reduction(self) -> Option<NumericReduction> {
        match self {
            Self::Sum => Some(NumericReduction::Sum),
            Self::Min => Some(NumericReduction::Min),
            Self::Max => Some(NumericReduction::Max),
            _ => None,
        }
    }

    /// The error of an aggregation the support table rejects.
    #[doc(hidden)]
    pub fn unsupported(self, dtype: DType) -> VolasError {
        VolasError::DType(format!("cannot {} a {dtype} column", self.name()))
    }
}

impl Column {
    #[inline]
    pub(crate) fn check_row(&self, row: usize) -> Result<()> {
        if row >= self.len() { return Err(row_error()); }
        Ok(())
    }

    /// Reduce an immutable selection to one cell, including an empty selection.
    #[doc(hidden)]
    pub fn reduce_selection(
        &self,
        op: CombineOp,
        kept: &[usize],
        options: ReductionOptions,
    ) -> Result<Column> {
        let dtype = self.dtype();
        if !op.supports(dtype) {
            return Err(op.unsupported(dtype));
        }
        if kept.iter().any(|&row| row >= self.len()) {
            return Err(VolasError::Value("aggregation row is outside the column".into()));
        }
        let mut budget = MemoryBudget::host_default();
        let value = self.reduce_rows(op, kept, options, &mut budget)?;
        value.materialize(op.result_dtype(dtype), &mut budget)
    }

    pub(super) fn reduce_rows(
        &self,
        op: CombineOp,
        rows: &[usize],
        options: ReductionOptions,
        budget: &mut MemoryBudget,
    ) -> Result<FoldValue<'_>> {
        self.reduce_positions(op, rows.iter().copied(), options, budget)
    }

    pub(crate) fn reduce_positions(
        &self,
        op: CombineOp,
        rows: impl Iterator<Item = usize>,
        options: ReductionOptions,
        budget: &mut MemoryBudget,
    ) -> Result<FoldValue<'_>> {
        if op == CombineOp::Count {
            let count = rows.filter(|&row| self.is_valid_in_bounds(row)).count();
            return i64::try_from(count)
                .map(|count| FoldValue::Number(Scalar::I64(count)))
                .map_err(|_| crate::numeric::overflow(DType::I64, "a time-frame count"));
        }
        let mut rows = rows;
        reduce_cells(self.dtype(), op, options, |_| rows.next().map(|row| Ok(self.fold_value_at(row))), budget)
    }

    /// UTF-8 capacity for the value selected from an admitted row range.
    #[doc(hidden)]
    pub fn selected_string_bytes(
        &self,
        op: CombineOp,
        rows: std::ops::Range<usize>,
        options: ReductionOptions,
    ) -> Result<usize> {
        if self.dtype() != DType::Utf8 || op.result_dtype(self.dtype()) != DType::Utf8 || !op.supports(self.dtype()) {
            return Err(op.unsupported(self.dtype()));
        }
        crate::bounds::check_range(rows.start, rows.end, self.len(), "selected string rows")?;
        Ok(self.string_endpoint_bytes(op, rows, options).unwrap_or(0))
    }

    /// Price the selected string using positions and validity alone before reading its byte length.
    pub(super) fn string_endpoint_bytes(
        &self,
        op: CombineOp,
        mut rows: impl DoubleEndedIterator<Item = usize> + ExactSizeIterator + Clone,
        options: ReductionOptions,
    ) -> Option<usize> {
        debug_assert!(matches!(op, CombineOp::Keep | CombineOp::Replace));
        let required = options.min_count.max(1);
        if rows.len() < required {
            return None;
        }
        let row = if !self.has_missing() || !options.skipna {
            if self.has_missing() && rows.clone().any(|row| !self.is_valid_in_bounds(row)) {
                return None;
            }
            if op == CombineOp::Keep { rows.next()? } else { rows.next_back()? }
        } else {
            let mut valid = rows.filter(|&row| self.is_valid_in_bounds(row));
            let row = if op == CombineOp::Keep { valid.next()? } else { valid.next_back()? };
            if required > 1 {
                valid.nth(required - 2)?;
            }
            row
        };
        self.str_at(row).map(str::len)
    }

    #[doc(hidden)]
    pub fn fold_value_at(&self, row: usize) -> FoldValue<'_> {
        if !self.is_valid_in_bounds(row) {
            return FoldValue::Missing;
        }
        match &self.data {
            ColumnValues::F64(values) => FoldValue::Number(Scalar::F64(values[row])),
            ColumnValues::F32(values) => FoldValue::Number(Scalar::F32(values[row])),
            ColumnValues::I64(values) => FoldValue::Number(Scalar::I64(values[row])),
            ColumnValues::I32(values) => FoldValue::Number(Scalar::I32(values[row])),
            ColumnValues::Bool(values) => FoldValue::Number(Scalar::Bool(values[row])),
            ColumnValues::Datetime(values) => FoldValue::Datetime(values[row]),
            ColumnValues::Str(values) => FoldValue::Text(values.get(row)),
        }
    }

    pub(super) fn reduce_groups_admitted<'a>(
        &self,
        op: CombineOp,
        options: ReductionOptions,
        groups: impl ExactSizeIterator<Item = &'a [usize]>,
        output: FoldOutput<'_>,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Column, (usize, VolasError)> {
        let dtype = self.dtype();
        let values = groups.map(|rows| self.reduce_rows(op, rows, options, budget));
        output.write(op.result_dtype(dtype), values)
    }

    /// Initialize a cell from one observation using the default participation rules.
    #[cfg(test)]
    pub(crate) fn init_at(&mut self, row: usize, op: CombineOp, src: &Column, src_row: usize) -> Result<()> {
        self.reduce_into(row, op, src, [src_row])
    }

    /// Fold an observation into the destination cell using the default participation rules.
    #[inline(never)]
    #[cfg(test)]
    pub(crate) fn combine_at(
        &mut self,
        row: usize,
        op: CombineOp,
        src: &Column,
        src_row: usize,
    ) -> Result<()> {
        let value = self.fold_cell(row, op, false, [(src, src_row)])?;
        let value = match value {
            FoldValue::Text(text) if self.str_at(row) == Some(text) => return Ok(()),
            FoldValue::Text(_) => src.fold_value_at(src_row),
            FoldValue::Number(value) => FoldValue::Number(value),
            FoldValue::Datetime(value) => FoldValue::Datetime(value),
            FoldValue::Missing => FoldValue::Missing,
        };
        if !same_fold_value(self.fold_value_at(row), value) {
            self.write_fold_value(row, value)?;
        }
        Ok(())
    }

    /// Validate positions, conversions and arithmetic before an in-place fold.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Shape`] on out-of-bounds indices, [`VolasError::DType`] /
    /// [`VolasError::PrecisionLoss`] if `src` cannot be folded into `self` under `op`, or
    /// [`VolasError::Overflow`] on integer overflow.
    #[inline(never)]
    pub fn check_fold<'c>(
        &'c self,
        row: usize,
        op: CombineOp,
        restart: bool,
        cells: impl IntoIterator<Item = (&'c Column, usize)>,
    ) -> Result<()> {
        self.fold_cell(row, op, restart, cells)
            .map(|_| ())
    }

    fn check_fold_target(&self, row: usize, op: CombineOp) -> Result<()> {
        self.check_row(row)?;
        let dtype = self.dtype();
        if op == CombineOp::Count && dtype != DType::I64 {
            return Err(VolasError::DType("count requires an int64 destination".into()));
        }
        if !op.supports(dtype) {
            return Err(op.unsupported(dtype));
        }
        if dtype == DType::Utf8 && row + 1 != self.len() {
            return Err(VolasError::Shape(format!("a str cell folds in place only at the last row ({row} of {})", self.len())));
        }
        Ok(())
    }

    // Admitted cell arithmetic treats the destination as an operand. Period
    // continuations use ColumnFold state, including observations hidden by the threshold.
    fn fold_cell<'a>(
        &'a self,
        row: usize,
        op: CombineOp,
        restart: bool,
        cells: impl IntoIterator<Item = (&'a Column, usize)>,
    ) -> Result<FoldValue<'a>> {
        self.check_fold_target(row, op)?;
        let budget = &mut MemoryBudget::host_default();
        let cells = cells.into_iter();
        if op == CombineOp::Count {
            let prefix = if restart || !self.is_valid_in_bounds(row) { 0 } else { self.get_i64(row) };
            let count = count_cells(cells)?;
            return prefix.checked_add(count)
                .map(|value| FoldValue::Number(Scalar::I64(value)))
                .ok_or_else(|| crate::numeric::overflow(DType::I64, "a time-frame count"));
        }
        let mut prefix = (!restart).then(|| Ok(self.fold_value_at(row)));
        let mut cells = cells;
        let dtype = self.dtype();
        reduce_cells(
            dtype, op, ReductionOptions::default(),
            |b| prefix.take().or_else(|| cells.next().map(|(src, row)| input_for(dtype, src, row, b))),
            budget,
        )
    }

    /// Reduce raw source rows once with the default participation rules.
    #[cfg(test)]
    pub(crate) fn reduce_into(
        &mut self,
        row: usize,
        op: CombineOp,
        src: &Column,
        rows: impl IntoIterator<Item = usize>,
    ) -> Result<()> {
        self.check_fold_target(row, op)?;
        let dtype = self.dtype();
        let mut rows = rows.into_iter().peekable();
        if rows.peek().is_none() {
            return Ok(());
        }
        let value = if op == CombineOp::Count {
            FoldValue::Number(Scalar::I64(count_cells(rows.map(|row| (src, row)))?))
        } else {
            reduce_cells(
                dtype,
                op,
                ReductionOptions::default(),
                |b| rows.next().map(|row| input_for(dtype, src, row, b)),
                &mut MemoryBudget::host_default(),
            )?
        };
        self.write_fold_value(row, value)
    }

    pub(crate) fn write_fold_value(&mut self, row: usize, value: FoldValue<'_>) -> Result<()> {
        let len = self.len();
        if let FoldValue::Missing = value {
            if let ColumnValues::Str(values) = &mut self.data {
                values.try_set_last("")?;
            }
            self.validity.set_in_bounds(row, len, false);
            return Ok(());
        }
        match (&mut self.data, value) {
            (ColumnValues::F64(values), FoldValue::Number(Scalar::F64(value))) => values.set(row, value),
            (ColumnValues::F32(values), FoldValue::Number(Scalar::F32(value))) => values.set(row, value),
            (ColumnValues::I64(values), FoldValue::Number(Scalar::I64(value))) => values.put(row, value),
            (ColumnValues::I32(values), FoldValue::Number(Scalar::I32(value))) => values.put(row, value),
            (ColumnValues::Datetime(values), FoldValue::Datetime(value)) => values.put(row, value),
            (ColumnValues::Bool(values), FoldValue::Number(Scalar::Bool(value))) => values.put(row, value),
            (ColumnValues::Str(values), FoldValue::Text(text)) => values.try_set_last(text)?,
            _ => unreachable!("fold output has the target dtype"),
        }
        self.validity.set_in_bounds(row, len, true);
        Ok(())
    }
}

fn input_for<'a>(
    dtype: DType,
    source: &'a Column,
    row: usize,
    budget: &mut MemoryBudget,
) -> Result<FoldValue<'a>> {
    source.check_row(row)?;
    if source.dtype() == dtype {
        return Ok(source.fold_value_at(row));
    }
    let mut scope = budget.scope();
    let converted = source.slice(row, row + 1)?.convert_lossless(dtype, &mut scope)?;
    Ok(match converted.fold_value_at(0) {
        FoldValue::Number(value) => FoldValue::Number(value),
        FoldValue::Missing => FoldValue::Missing,
        _ => unreachable!("lossless conversion only changes into a numeric dtype"),
    })
}

#[doc(hidden)]
pub type FoldValue<'a> = FoldCellValue<&'a str>;

#[doc(hidden)]
#[derive(Clone, Copy)]
pub enum FoldCellValue<T> {
    Missing,
    Number(Scalar),
    Datetime(i64),
    Text(T),
}

impl<T> FoldCellValue<T> {
    #[doc(hidden)]
    pub fn is_valid(&self) -> bool {
        !matches!(self, Self::Missing)
    }

    fn try_map_text<U>(self, convert: impl FnOnce(T) -> Result<U>) -> Result<FoldCellValue<U>> {
        Ok(match self {
            Self::Missing => FoldCellValue::Missing,
            Self::Number(value) => FoldCellValue::Number(value),
            Self::Datetime(value) => FoldCellValue::Datetime(value),
            Self::Text(text) => FoldCellValue::Text(convert(text)?),
        })
    }
}

impl FoldValue<'_> {
    #[doc(hidden)]
    pub fn text_bytes(self) -> usize {
        match self {
            Self::Text(text) => text.len(),
            _ => 0,
        }
    }

    fn plan_output(self, dtype: DType, plan: &mut MaterializationPlan) -> PlanSlot {
        let (validity, payload_bytes) = self.output_layout();
        let kind = if dtype == DType::Utf8 {
            BufferKind::StrColumn { rows: 1, spare_rows: 0, payload_bytes, spare_bytes: 0, validity }
        } else {
            BufferKind::FixedColumn { dtype, rows: 1, spare: 0, validity }
        };
        plan.push(kind, SharingMode::Owned, Lifetime::Persistent)
    }

    fn write_output(self, dtype: DType, admitted: &mut AdmittedPlan, slot: PlanSlot) -> Result<Column> {
        let (validity, payload_bytes) = self.output_layout();
        let capacity = FoldStorage { rows: 1, spare_rows: 0, payload_bytes, spare_bytes: 0, validity };
        FoldOutput { capacity, admitted, slot }
            .write(dtype, std::iter::once(Ok(self)))
            .map_err(|(_, error)| error)
    }

    fn output_layout(self) -> (ValiditySpec, u128) {
        let validity = if self.is_valid() { ValiditySpec::None } else { ValiditySpec::Bitmap { rows: 1 } };
        (validity, self.text_bytes() as u128)
    }

    fn materialize(self, dtype: DType, budget: &mut MemoryBudget) -> Result<Column> {
        let mut plan = MaterializationPlan::new("column values", 1);
        let slot = self.plan_output(dtype, &mut plan);
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        let result = self.write_output(dtype, &mut admitted, slot)?;
        admitted.finish();
        scope.commit();
        Ok(result)
    }
}

fn count_cells<'a>(cells: impl IntoIterator<Item = (&'a Column, usize)>) -> Result<i64> {
    let mut count = 0_i64;
    for (source, row) in cells {
        source.check_row(row)?;
        if source.is_valid_in_bounds(row) {
            count = count.checked_add(1)
                .ok_or_else(|| crate::numeric::overflow(DType::I64, "a time-frame count"))?;
        }
    }
    Ok(count)
}

fn reduce_cells<'a>(
    dtype: DType,
    op: CombineOp,
    options: ReductionOptions,
    mut next_cell: impl FnMut(&mut MemoryBudget) -> Option<Result<FoldValue<'a>>>,
    budget: &mut MemoryBudget,
) -> Result<FoldValue<'a>> {
    if let Some(operation) = op.numeric_reduction().filter(|_| dtype.is_numeric()) {
        use super::reduce::{sum_workspace, FoldAccumulator};
        let mut sum = volas_numeric::exact::SliceSum::default();
        budget.check_transient(1, sum_workspace(dtype, operation), "exact reduction accumulator")?;
        let mut fold = FoldAccumulator::temporary(dtype, operation, options, &mut sum)?;
        while let Some(cell) = next_cell(budget) {
            fold.push(numeric_value(dtype, cell?), budget)?;
        }
        return numeric_result(dtype, fold.finish_in_budget(budget)?);
    }
    let mut scope = budget.scope();
    let mut fold = ColumnFold::new(dtype, op, options, &mut scope)?;
    while let Some(cell) = next_cell(&mut scope) {
        fold.push(cell?, &mut scope, |text, _| Ok(text))?;
    }
    fold.finish_in_budget(&scope)
}

#[doc(hidden)]
pub fn numeric_value<T>(dtype: DType, value: FoldCellValue<T>) -> Scalar {
    match value {
        FoldCellValue::Missing => Scalar::NA(dtype),
        FoldCellValue::Number(value) => value,
        _ => unreachable!("numeric fold admits only numeric dtypes"),
    }
}

#[doc(hidden)]
pub fn numeric_result<T>(dtype: DType, value: Scalar) -> Result<FoldCellValue<T>> {
    Ok(match value {
        Scalar::NA(_) => FoldCellValue::Missing,
        Scalar::I64(value) if dtype == DType::I32 => {
            let value = i32::try_from(value).map_err(|_| crate::numeric::overflow(dtype, "a time-frame fold"))?;
            FoldCellValue::Number(Scalar::I32(value))
        }
        value => FoldCellValue::Number(value),
    })
}

/// Participation and accumulator state before applying the output threshold.
#[doc(hidden)]
pub enum ColumnFold<T> {
    Count(i64),
    Numeric { dtype: DType, fold: NumericFold },
    Selection(Selection<T>),
}

#[doc(hidden)]
pub struct Selection<T> {
    op: CombineOp,
    options: ReductionOptions,
    observed: usize,
    missing: bool,
    nan: Option<Scalar>,
    selected: FoldCellValue<T>,
}

impl<T> ColumnFold<T> {
    #[doc(hidden)]
    pub fn new(dtype: DType, op: CombineOp, options: ReductionOptions, budget: &mut MemoryBudget) -> Result<Self> {
        Ok(if op == CombineOp::Count {
            Self::Count(0)
        } else if let Some(operation) = op.numeric_reduction().filter(|_| dtype.is_numeric()) {
            Self::Numeric { dtype, fold: NumericFold::new(dtype, operation, options, budget)? }
        } else {
            Self::Selection(Selection { op, options, observed: 0, missing: false, nan: None, selected: FoldCellValue::Missing })
        })
    }

    #[doc(hidden)]
    pub fn push<U>(
        &mut self,
        value: FoldCellValue<U>,
        budget: &mut MemoryBudget,
        convert: impl FnOnce(U, &mut MemoryBudget) -> Result<T>,
    ) -> Result<()> {
        match self {
            Self::Count(count) => {
                if value.is_valid() {
                    *count = count.checked_add(1)
                        .ok_or_else(|| crate::numeric::overflow(DType::I64, "a time-frame count"))?;
                }
                Ok(())
            }
            Self::Numeric { dtype, fold } => {
                fold.push(numeric_value(*dtype, value), budget)
            }
            Self::Selection(state) => state.push(value, |text| convert(text, budget)),
        }
    }

    #[doc(hidden)]
    pub fn try_clone_in(&self, budget: &mut MemoryBudget) -> Result<Self>
    where
        T: Clone,
    {
        Ok(match self {
            Self::Count(count) => Self::Count(*count),
            Self::Numeric { dtype, fold } => Self::Numeric { dtype: *dtype, fold: fold.try_clone_payload_in(budget)? },
            Self::Selection(state) => Self::Selection(Selection {
                op: state.op,
                options: state.options,
                observed: state.observed,
                missing: state.missing,
                nan: state.nan,
                selected: state.selected.clone(),
            }),
        })
    }

    #[doc(hidden)]
    pub fn finish_in_budget(&self, budget: &MemoryBudget) -> Result<FoldCellValue<T>>
    where
        T: Clone,
    {
        Ok(match self {
            Self::Count(count) => FoldCellValue::Number(Scalar::I64(*count)),
            Self::Numeric { dtype, fold } => numeric_result(*dtype, fold.finish_in_budget(budget)?)?,
            Self::Selection(state) => {
                if (!state.options.skipna && state.missing) || state.observed < state.options.min_count {
                    FoldCellValue::Missing
                } else if let Some(nan) = state.nan {
                    FoldCellValue::Number(nan)
                } else {
                    state.selected.clone()
                }
            }
        })
    }

    /// Retain the selected text even when the visible value is below threshold.
    #[doc(hidden)]
    pub fn try_map_text<U>(self, convert: impl FnOnce(T) -> Result<U>) -> Result<ColumnFold<U>> {
        Ok(match self {
            Self::Count(count) => ColumnFold::Count(count),
            Self::Numeric { dtype, fold } => ColumnFold::Numeric { dtype, fold },
            Self::Selection(state) => ColumnFold::Selection(Selection {
                op: state.op,
                options: state.options,
                observed: state.observed,
                missing: state.missing,
                nan: state.nan,
                selected: state.selected.try_map_text(convert)?,
            }),
        })
    }
}

impl<T> Selection<T> {
    fn push<U>(&mut self, value: FoldCellValue<U>, convert: impl FnOnce(U) -> Result<T>) -> Result<()> {
        let class = match &value {
            FoldCellValue::Missing => Row::NA,
            FoldCellValue::Number(scalar) => classify(*scalar, self.options.nan_policy)?,
            FoldCellValue::Datetime(_) | FoldCellValue::Text(_) => Row::Value,
        };
        match class {
            Row::NA => {
                self.missing = true;
                return Ok(());
            }
            Row::Omitted => return Ok(()),
            Row::NaN => {
                let FoldCellValue::Number(nan) = value else { unreachable!("NaN is numeric") };
                self.nan.get_or_insert(nan);
                self.observed += 1;
                return Ok(());
            }
            Row::Infinite | Row::Value => {}
        }
        self.observed += 1;
        let select = match (self.op, &self.selected, &value) {
            (_, FoldCellValue::Missing, _) | (CombineOp::Replace, _, _) => true,
            (CombineOp::Max, FoldCellValue::Datetime(a), FoldCellValue::Datetime(b)) => b > a,
            (CombineOp::Min, FoldCellValue::Datetime(a), FoldCellValue::Datetime(b)) => b < a,
            _ => false,
        };
        if select {
            self.selected = value.try_map_text(convert)?;
        }
        Ok(())
    }
}

impl<T: AsRef<str>> FoldCellValue<T> {
    #[doc(hidden)]
    pub fn as_fold_value(&self) -> FoldValue<'_> {
        match self {
            Self::Missing => FoldValue::Missing,
            Self::Number(value) => FoldValue::Number(*value),
            Self::Datetime(value) => FoldValue::Datetime(*value),
            Self::Text(text) => FoldValue::Text(text.as_ref()),
        }
    }
}

pub(super) struct FoldOutput<'a> {
    pub(super) capacity: FoldStorage,
    pub(super) admitted: &'a mut AdmittedPlan,
    pub(super) slot: PlanSlot,
}

impl FoldOutput<'_> {
    fn validity(&mut self, validity: ValiditySpec) -> Result<Validity> {
        if let ValiditySpec::Bitmap { rows } = validity {
            return self.admitted.alloc_validity_all_missing(self.slot, rows);
        }
        Ok(Validity::dense())
    }

    fn fixed<T>(&mut self) -> Result<(Vec<T>, Validity)> {
        let FoldStorage { rows, validity, .. } = self.capacity;
        let values = self.admitted.alloc_vec(self.slot, rows)?;
        Ok((values, self.validity(validity)?))
    }

    fn write<'a>(
        mut self,
        dtype: DType,
        cells: impl ExactSizeIterator<Item = Result<FoldValue<'a>>>,
    ) -> std::result::Result<Column, (usize, VolasError)> {
        macro_rules! fixed {
            ($pattern:pat => $value:expr, $variant:ident) => {{
                let (values, validity) = self.write_fixed(cells, |cell| match cell {
                    $pattern => Some($value),
                    FoldValue::Missing => None,
                    _ => unreachable!("fold result has the planned dtype"),
                })?;
                Column { data: ColumnValues::$variant(Buffer::from_vec(values)), validity }
            }};
        }

        Ok(match dtype {
            DType::F64 => fixed!(FoldValue::Number(Scalar::F64(value)) => value, F64),
            DType::F32 => fixed!(FoldValue::Number(Scalar::F32(value)) => value, F32),
            DType::I64 => fixed!(FoldValue::Number(Scalar::I64(value)) => value, I64),
            DType::I32 => fixed!(FoldValue::Number(Scalar::I32(value)) => value, I32),
            DType::Bool => fixed!(FoldValue::Number(Scalar::Bool(value)) => value, Bool),
            DType::Datetime => fixed!(FoldValue::Datetime(value) => value, Datetime),
            DType::Utf8 => {
                let FoldStorage { rows, spare_rows, payload_bytes, spare_bytes, .. } = self.capacity;
                let capacity_error = |_| (0, crate::materialization::reservation_error(rows, "string bytes"));
                let mut builder = self.admitted.alloc_str_builder(
                    self.slot, rows, spare_rows,
                    usize::try_from(payload_bytes).map_err(capacity_error)?,
                    usize::try_from(spare_bytes).map_err(capacity_error)?,
                ).map_err(|error| (0, error))?;
                let mut validity = self.validity(self.capacity.validity).map_err(|error| (0, error))?;
                for (row, result) in cells.enumerate() {
                    let value = result.map_err(|error| (row, error))?;
                    let text = match value {
                        FoldValue::Text(text) => text,
                        FoldValue::Missing => "",
                        _ => unreachable!("string fold result has the planned dtype"),
                    };
                    builder.push(text);
                    validity.set_in_bounds(row, rows, value.is_valid());
                }
                Column { data: ColumnValues::Str(builder.finish()), validity }
            }
        })
    }

    fn write_fixed<'a, T: Default>(
        &mut self,
        cells: impl ExactSizeIterator<Item = Result<FoldValue<'a>>>,
        project: impl Fn(FoldValue<'a>) -> Option<T>,
    ) -> std::result::Result<(Vec<T>, Validity), (usize, VolasError)> {
        let len = cells.len();
        let (mut values, mut validity) = self.fixed().map_err(|error| (0, error))?;
        for (row, cell) in cells.enumerate() {
            let value = project(cell.map_err(|error| (row, error))?);
            validity.set_in_bounds(row, len, value.is_some());
            values.push(value.unwrap_or_default());
        }
        Ok((values, validity))
    }

}

pub(super) fn reserved_capacity<T>(len: usize, spare: usize) -> usize {
    let capacity = len.saturating_add(spare);
    if spare == 0 { capacity } else { capacity.max(if std::mem::size_of::<T>() == 1 { 8 } else { 4 }) }
}

#[cold]
#[inline(never)]
fn row_error() -> VolasError { VolasError::Shape("column row position out of bounds".into()) }
