//! Typed aggregation over checked column positions.

use super::*;
use crate::column::reduce::{classify, reduction_special, NumericFold, Reduction as NumericReduction, ReductionOptions, Row};
use crate::materialization::AdmittedVec;
use super::groups::FoldStorage;

pub fn same_fold_value(left: FoldValue<'_>, right: FoldValue<'_>) -> bool {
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
    pub fn from_name(name: &str) -> Result<Self> {
        [Self::Keep, Self::Replace, Self::Max, Self::Min, Self::Sum, Self::Count]
            .into_iter()
            .find(|op| op.name() == name)
            .ok_or_else(|| VolasError::Value(format!("unknown aggregation {name:?}")))
    }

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
    pub fn result_dtype(self, source: DType) -> DType {
        if self == Self::Count { DType::I64 } else { source }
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

pub(super) fn add_valid_count(count: i64, valid: usize) -> Result<i64> {
    i64::try_from(valid).ok().and_then(|valid| count.checked_add(valid))
        .ok_or_else(|| crate::numeric::overflow(DType::I64, "a time-frame count"))
}

impl Column {
    #[inline]
    pub(crate) fn check_row(&self, row: usize) -> Result<()> {
        crate::bounds::check_pos(row, self.len(), "column row position")
    }

    /// Reduce an immutable selection to one cell, including an empty selection.
    #[doc(hidden)]
    pub fn reduce_selection_in_budget(
        &self,
        op: CombineOp,
        kept: &[usize],
        options: ReductionOptions,
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        let dtype = self.dtype();
        if !op.supports(dtype) {
            return Err(op.unsupported(dtype));
        }
        crate::bounds::check_positions(kept.iter().copied(), self.len(), "aggregation row")?;
        let mut scope = budget.scope();
        let value = {
            let mut sink = scope.sink("fold output");
            self.reduce_rows_in(op, kept, options, &mut sink)?
        };
        scope.commit();
        value.materialize(op.result_dtype(dtype), budget)
    }

    pub(super) fn reduce_rows_in(
        &self,
        op: CombineOp,
        rows: &[usize],
        options: ReductionOptions,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<FoldValue<'_>> {
        self.reduce_positions_in(op, rows.iter().copied(), options, sink)
    }

    pub(crate) fn reduce_positions_in(
        &self,
        op: CombineOp,
        rows: impl Iterator<Item = usize>,
        options: ReductionOptions,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<FoldValue<'_>> {
        if op == CombineOp::Count {
            let count = rows.filter(|&row| self.is_valid_in_bounds(row)).count();
            return add_valid_count(0, count).map(|count| FoldValue::Number(Scalar::I64(count)));
        }
        let mut rows = rows;
        reduce_cells_in(
            self.dtype(),
            op,
            options,
            |_| rows.next().map(|row| Ok(self.fold_value_at(row))),
            sink,
        )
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
        let available = rows.len();
        let mut present = available;
        let mut has_na = false;
        if available >= required && self.has_missing() {
            if options.skipna {
                present = rows.clone().filter(|&row| self.is_valid_in_bounds(row)).take(required).count();
            } else {
                has_na = rows.clone().any(|row| !self.is_valid_in_bounds(row));
            }
        }
        if reduction_special(DType::Utf8, present, has_na, false, options, 1)
            .expect("string endpoint has no NaN").is_some()
        {
            return None;
        }
        let mut valid = rows.by_ref().filter(|&row| self.is_valid_in_bounds(row));
        let row = if op == CombineOp::Keep { valid.next()? } else { valid.next_back()? };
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

    pub(super) fn reduce_groups_in<'a>(
        &self,
        op: CombineOp,
        options: ReductionOptions,
        mut groups: impl ExactSizeIterator<Item = &'a [usize]>,
        output: FoldOutput,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> std::result::Result<Column, (usize, VolasError)> {
        let dtype = self.dtype();
        let len = groups.len();
        let numeric_op = op.numeric_reduction().filter(|_| dtype.is_numeric());
        let _acc_guard = if len > 0 {
            if let Some(operation) = numeric_op {
                let bytes = super::reduce::sum_workspace(dtype, operation);
                if bytes > 0 {
                    Some(
                        sink.with_role("exact reduction accumulator")
                            .reserve(1, bytes)
                            .map_err(|error| (0, error))?,
                    )
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let mut sum = volas_numeric::exact::SliceSum::default();
        output.write(op.result_dtype(dtype), len, sink, |sink| {
            let rows = groups.next().expect("exact group count");
            if let Some(operation) = numeric_op {
                sum = volas_numeric::exact::SliceSum::default();
                let mut iter = rows.iter().copied();
                reduce_numeric_cells_in(
                    dtype,
                    operation,
                    options,
                    &mut sum,
                    |_| iter.next().map(|row| Ok(self.fold_value_at(row))),
                    sink,
                )
            } else {
                self.reduce_rows_in(op, rows, options, sink)
            }
        })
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

    fn materialize(self, dtype: DType, budget: &mut MemoryBudget) -> Result<Column> {
        let mut scope = budget.scope();
        let capacity = FoldStorage {
            rows: 1,
            spare_rows: 0,
            payload_bytes: self.text_bytes() as u128,
            spare_bytes: 0,
            has_nulls: !self.is_valid(),
        };
        let mut cell = Some(self);
        let result = {
            let mut sink = scope.sink("fold output");
            FoldOutput { capacity }
                .write(dtype, 1, &mut sink, |_| Ok(cell.take().expect("one cell")))
                .map_err(|(_, error)| error)?
        };
        scope.commit();
        Ok(result)
    }
}

fn reduce_numeric_cells_in<'a, 's, 'b>(
    dtype: DType,
    operation: NumericReduction,
    options: ReductionOptions,
    sum: &mut volas_numeric::exact::SliceSum,
    mut next_cell: impl FnMut(&mut crate::AllocSink<'s, 'b>) -> Option<Result<FoldValue<'a>>>,
    sink: &mut crate::AllocSink<'s, 'b>,
) -> Result<FoldValue<'a>> {
    use super::reduce::FoldAccumulator;
    let mut fold = FoldAccumulator::temporary(dtype, operation, options, sum)?;
    while let Some(cell) = next_cell(sink) {
        fold.push_in(numeric_value(dtype, cell?), sink)?;
    }
    numeric_result(dtype, fold.finish_in(sink)?)
}

fn reduce_cells_in<'a, 's, 'b>(
    dtype: DType,
    op: CombineOp,
    options: ReductionOptions,
    mut next_cell: impl FnMut(&mut crate::AllocSink<'s, 'b>) -> Option<Result<FoldValue<'a>>>,
    sink: &mut crate::AllocSink<'s, 'b>,
) -> Result<FoldValue<'a>> {
    if let Some(operation) = op.numeric_reduction().filter(|_| dtype.is_numeric()) {
        use super::reduce::sum_workspace;
        let mut sum = volas_numeric::exact::SliceSum::default();
        let bytes = sum_workspace(dtype, operation);
        let _acc_guard = if bytes > 0 {
            Some(sink.with_role("exact reduction accumulator").reserve(1, bytes)?)
        } else {
            None
        };
        return reduce_numeric_cells_in(dtype, operation, options, &mut sum, next_cell, sink);
    }
    let mut fold = ColumnFold::new_in(dtype, op, options, sink)?;
    while let Some(cell) = next_cell(sink) {
        fold.push_in(cell?, sink, |text, _| Ok(text))?;
    }
    fold.finish_in(sink)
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
#[allow(clippy::large_enum_variant)]
pub enum ColumnFold<T> {
    Count(i64),
    Numeric { dtype: DType, fold: NumericFold },
    Selection(Selection<T>),
}

#[doc(hidden)]
pub struct Selection<T> {
    op: CombineOp,
    options: ReductionOptions,
    dtype: DType,
    observed: usize,
    missing: bool,
    nan: Option<Scalar>,
    selected: FoldCellValue<T>,
}

impl<T> ColumnFold<T> {
    /// Heap bytes committed when constructing a `ColumnFold` for `(dtype, op)`.
    #[doc(hidden)]
    pub fn heap_bytes(dtype: DType, op: CombineOp) -> u128 {
        match op.numeric_reduction().filter(|_| dtype.is_numeric()) {
            Some(operation) => super::reduce::sum_workspace(dtype, operation),
            None => 0,
        }
    }

    #[doc(hidden)]
    pub fn new_in(
        dtype: DType,
        op: CombineOp,
        options: ReductionOptions,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Self> {
        Ok(if op == CombineOp::Count {
            Self::Count(0)
        } else if let Some(operation) = op.numeric_reduction().filter(|_| dtype.is_numeric()) {
            Self::Numeric { dtype, fold: NumericFold::new_in(dtype, operation, options, sink)? }
        } else {
            Self::Selection(Selection { op, options, dtype, observed: 0, missing: false, nan: None, selected: FoldCellValue::Missing })
        })
    }

    #[doc(hidden)]
    pub fn new(dtype: DType, op: CombineOp, options: ReductionOptions, budget: &mut MemoryBudget) -> Result<Self> {
        let mut scope = budget.scope();
        let fold = {
            let mut sink = scope.sink("exact reduction accumulator");
            Self::new_in(dtype, op, options, &mut sink)?
        };
        scope.commit();
        Ok(fold)
    }

    #[doc(hidden)]
    pub fn push_in<U>(
        &mut self,
        value: FoldCellValue<U>,
        sink: &mut crate::AllocSink<'_, '_>,
        convert: impl FnOnce(U, &mut crate::AllocSink<'_, '_>) -> Result<T>,
    ) -> Result<()> {
        match self {
            Self::Count(count) => {
                *count = add_valid_count(*count, usize::from(value.is_valid()))?;
                Ok(())
            }
            Self::Numeric { dtype, fold } => {
                fold.push_in(numeric_value(*dtype, value), sink)
            }
            Self::Selection(state) => state.push(value, |text| convert(text, sink)),
        }
    }

    #[doc(hidden)]
    pub fn push<U>(
        &mut self,
        value: FoldCellValue<U>,
        budget: &mut MemoryBudget,
        convert: impl FnOnce(U, &mut MemoryBudget) -> Result<T>,
    ) -> Result<()> {
        let mut scope = budget.scope();
        {
            let mut sink = scope.sink("reduction values");
            self.push_in(value, &mut sink, |text, sink| convert(text, sink.scope_mut().budget_mut()))?;
        }
        scope.commit();
        Ok(())
    }

    #[doc(hidden)]
    pub fn try_clone_in_sink(&self, sink: &mut crate::AllocSink<'_, '_>) -> Result<Self>
    where
        T: Clone,
    {
        Ok(match self {
            Self::Count(count) => Self::Count(*count),
            Self::Numeric { dtype, fold } => Self::Numeric { dtype: *dtype, fold: fold.try_clone_payload_in_sink(sink)? },
            Self::Selection(state) => Self::Selection(Selection {
                op: state.op,
                options: state.options,
                dtype: state.dtype,
                observed: state.observed,
                missing: state.missing,
                nan: state.nan,
                selected: state.selected.clone(),
            }),
        })
    }

    #[doc(hidden)]
    pub fn try_clone_in(&self, budget: &mut MemoryBudget) -> Result<Self>
    where
        T: Clone,
    {
        let mut scope = budget.scope();
        let copy = {
            let mut sink = scope.sink("reduction state copy");
            self.try_clone_in_sink(&mut sink)?
        };
        scope.commit();
        Ok(copy)
    }

    #[doc(hidden)]
    pub fn finish_in(&self, sink: &mut crate::AllocSink<'_, '_>) -> Result<FoldCellValue<T>>
    where
        T: Clone,
    {
        Ok(match self {
            Self::Count(count) => FoldCellValue::Number(Scalar::I64(*count)),
            Self::Numeric { dtype, fold } => numeric_result(*dtype, fold.finish_in(sink)?)?,
            Self::Selection(state) => {
                match reduction_special(
                    state.dtype, state.observed, state.missing, state.nan.is_some(), state.options, 1,
                )? {
                    Some(Scalar::NA(_)) => FoldCellValue::Missing,
                    Some(nan) => FoldCellValue::Number(state.nan.unwrap_or(nan)),
                    None => state.selected.clone(),
                }
            }
        })
    }

    #[doc(hidden)]
    pub fn finish_in_budget(&self, budget: &mut MemoryBudget) -> Result<FoldCellValue<T>>
    where
        T: Clone,
    {
        let mut scope = budget.scope();
        let result = {
            let mut sink = scope.sink("reduction moment spill");
            self.finish_in(&mut sink)?
        };
        scope.commit();
        Ok(result)
    }

    /// Construct a `ColumnFold` funded on an AR7 [`crate::budget::MemoryBudget`].
    #[doc(hidden)]
    pub fn new_funded(
        dtype: DType,
        op: CombineOp,
        options: ReductionOptions,
        budget: &crate::budget::MemoryBudget,
    ) -> Result<Self> {
        Ok(if op == CombineOp::Count {
            Self::Count(0)
        } else if let Some(operation) = op.numeric_reduction().filter(|_| dtype.is_numeric()) {
            Self::Numeric {
                dtype,
                fold: NumericFold::new_funded(dtype, operation, options, budget)?,
            }
        } else {
            Self::Selection(Selection {
                op,
                options,
                dtype,
                observed: 0,
                missing: false,
                nan: None,
                selected: FoldCellValue::Missing,
            })
        })
    }

    #[doc(hidden)]
    pub fn push_funded<U>(
        &mut self,
        value: FoldCellValue<U>,
        budget: &crate::budget::MemoryBudget,
        convert: impl FnOnce(U, &crate::budget::MemoryBudget) -> Result<T>,
    ) -> Result<()> {
        match self {
            Self::Count(count) => {
                *count = add_valid_count(*count, usize::from(value.is_valid()))?;
                Ok(())
            }
            Self::Numeric { dtype, fold } => fold.push_funded(numeric_value(*dtype, value), budget),
            Self::Selection(state) => state.push(value, |text| convert(text, budget)),
        }
    }

    #[doc(hidden)]
    pub fn try_clone_funded(&self, budget: &crate::budget::MemoryBudget) -> Result<Self>
    where
        T: Clone,
    {
        Ok(match self {
            Self::Count(count) => Self::Count(*count),
            Self::Numeric { dtype, fold } => Self::Numeric {
                dtype: *dtype,
                fold: fold.try_clone_funded(budget)?,
            },
            Self::Selection(state) => Self::Selection(Selection {
                op: state.op,
                options: state.options,
                dtype: state.dtype,
                observed: state.observed,
                missing: state.missing,
                nan: state.nan,
                selected: state.selected.clone(),
            }),
        })
    }

    #[doc(hidden)]
    pub fn finish_funded(&self, budget: &crate::budget::MemoryBudget) -> Result<FoldCellValue<T>>
    where
        T: Clone,
    {
        Ok(match self {
            Self::Count(count) => FoldCellValue::Number(Scalar::I64(*count)),
            Self::Numeric { dtype, fold } => numeric_result(*dtype, fold.finish_funded(budget)?)?,
            Self::Selection(state) => {
                match reduction_special(
                    state.dtype,
                    state.observed,
                    state.missing,
                    state.nan.is_some(),
                    state.options,
                    1,
                )? {
                    Some(Scalar::NA(_)) => FoldCellValue::Missing,
                    Some(nan) => FoldCellValue::Number(state.nan.unwrap_or(nan)),
                    None => state.selected.clone(),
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
                dtype: state.dtype,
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
            FoldCellValue::Number(scalar) => classify(*scalar, self.options.nan_policy),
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

pub(super) struct FoldOutput {
    pub(super) capacity: FoldStorage,
}

impl FoldOutput {
    fn alloc_validity_words(
        &self,
        len: usize,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Option<AdmittedVec<u64>>> {
        if !self.capacity.has_nulls {
            return Ok(None);
        }
        let mut words_sink = sink.with_role("validity words");
        let count = crate::validity::words_for(len);
        let mut words = words_sink.vec(count)?;
        for _ in 0..count {
            words.try_push(0u64, &mut words_sink)?;
        }
        Ok(Some(words))
    }

    fn finish_validity(
        &self,
        words: Option<AdmittedVec<u64>>,
        len: usize,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Validity> {
        match words {
            None => Ok(Validity::dense()),
            Some(words) => {
                let mut words_sink = sink.with_role("validity words");
                Validity::from_admitted_words(words, len, &mut words_sink)
            }
        }
    }

    fn write<'a, 's, 'b>(
        self,
        dtype: DType,
        len: usize,
        sink: &mut crate::AllocSink<'s, 'b>,
        mut next_cell: impl FnMut(&mut crate::AllocSink<'s, 'b>) -> Result<FoldValue<'a>>,
    ) -> std::result::Result<Column, (usize, VolasError)> {
        macro_rules! fixed {
            ($pattern:pat => $value:expr, $variant:ident) => {{
                let (values, validity) = self.write_fixed(len, sink, next_cell, |cell| match cell {
                    $pattern => Some($value),
                    FoldValue::Missing => None,
                    _ => unreachable!("fold result has the planned dtype"),
                })?;
                let mut col_sink = sink.with_role("column values");
                let buffer = col_sink.buffer(values).map_err(|error| (0, error))?;
                Column { data: ColumnValues::$variant(buffer), validity }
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
                let capacity_error = |_| (0, crate::materialization::capacity_overflow("string bytes"));
                let total_rows = rows.checked_add(spare_rows).and_then(|n| n.checked_add(1))
                    .ok_or_else(|| (0, crate::materialization::capacity_overflow("string offsets")))?;
                let total_bytes = payload_bytes.checked_add(spare_bytes)
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| capacity_error(()))?;
                let mut offsets = {
                    let mut off_sink = sink.with_role("string offsets");
                    let mut v = off_sink.vec::<i64>(total_rows).map_err(|error| (0, error))?;
                    v.try_push(0, &mut off_sink).map_err(|error| (0, error))?;
                    v
                };
                let mut data = {
                    let mut data_sink = sink.with_role("string bytes");
                    data_sink.vec::<u8>(total_bytes).map_err(|error| (0, error))?
                };
                let mut words = self.alloc_validity_words(rows, sink).map_err(|error| (0, error))?;
                for row in 0..len {
                    let value = next_cell(sink).map_err(|error| (row, error))?;
                    let text = match value {
                        FoldValue::Text(text) => text,
                        FoldValue::Missing => "",
                        _ => unreachable!("string fold result has the planned dtype"),
                    };
                    {
                        let mut data_sink = sink.with_role("string bytes");
                        data.try_extend_from_slice(text.as_bytes(), &mut data_sink).map_err(|error| (row, error))?;
                    }
                    let offset = i64::try_from(data.len())
                        .map_err(|_| (row, crate::materialization::capacity_overflow("string offsets")))?;
                    {
                        let mut off_sink = sink.with_role("string offsets");
                        offsets.try_push(offset, &mut off_sink).map_err(|error| (row, error))?;
                    }
                    if value.is_valid() {
                        if let Some(words) = words.as_mut() {
                            words.as_mut_slice()[row / 64] |= 1u64 << (row % 64);
                        }
                    }
                }
                let validity = self.finish_validity(words, rows, sink).map_err(|error| (0, error))?;
                let mut col_sink = sink.with_role("column values");
                let strbuf = StrBuffer::from_admitted_parts_in(offsets, data, &mut col_sink)
                    .map_err(|error| (0, error))?;
                Column { data: ColumnValues::Str(strbuf), validity }
            }
        })
    }

    fn write_fixed<'a, 's, 'b, T: Default + crate::Element>(
        &self,
        len: usize,
        sink: &mut crate::AllocSink<'s, 'b>,
        mut next_cell: impl FnMut(&mut crate::AllocSink<'s, 'b>) -> Result<FoldValue<'a>>,
        project: impl Fn(FoldValue<'a>) -> Option<T>,
    ) -> std::result::Result<(AdmittedVec<T>, Validity), (usize, VolasError)> {
        let mut values = {
            let mut col_sink = sink.with_role("column values");
            col_sink.vec::<T>(self.capacity.rows).map_err(|error| (0, error))?
        };
        let mut words = self.alloc_validity_words(len, sink).map_err(|error| (0, error))?;
        for row in 0..len {
            let value = project(next_cell(sink).map_err(|error| (row, error))?);
            if value.is_some() {
                if let Some(words) = words.as_mut() {
                    words.as_mut_slice()[row / 64] |= 1u64 << (row % 64);
                }
            }
            let mut col_sink = sink.with_role("column values");
            values.try_push(value.unwrap_or_default(), &mut col_sink).map_err(|error| (row, error))?;
        }
        let validity = self.finish_validity(words, len, sink).map_err(|error| (0, error))?;
        Ok((values, validity))
    }

}

pub(super) fn reserved_capacity<T>(len: usize, spare: usize) -> usize {
    let capacity = len.saturating_add(spare);
    if spare == 0 { capacity } else { capacity.max(if std::mem::size_of::<T>() == 1 { 8 } else { 4 }) }
}
