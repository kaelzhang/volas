//! Typed aggregation over checked column positions.

use super::*;
use crate::column::reduce::{
    classify, reduction_special, NumericFold, Reduction as NumericReduction, ReductionOptions, Row,
};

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

    /// The aggregation support table, owned here once.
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
    i64::try_from(valid)
        .ok()
        .and_then(|valid| count.checked_add(valid))
        .ok_or_else(|| crate::numeric::overflow(DType::I64, "a time-frame count"))
}

impl Column {
    #[inline]
    pub(crate) fn check_row(&self, row: usize) -> Result<()> {
        crate::bounds::check_pos(row, self.len(), "column row position")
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
            .expect("string endpoint has no NaN")
            .is_some()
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

    #[cfg(test)]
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

pub(super) fn reserved_capacity<T>(len: usize, spare: usize) -> usize {
    let capacity = len.saturating_add(spare);
    if spare == 0 {
        capacity
    } else {
        capacity.max(if std::mem::size_of::<T>() == 1 { 8 } else { 4 })
    }
}
