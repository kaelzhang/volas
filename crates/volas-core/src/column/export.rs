//! Typed export dispatch belongs to Column. Consumers receive only the selected
//! buffer, never a second Column descriptor to match or move.
use super::*;
use std::ops::Range;

/// A consumer of a column's typed storage. Numeric buffers are transferred on
/// consuming export; validity stays read-only.
pub trait ColumnExport {
    /// The consumer's result, including its own boundary errors.
    type Output;
    /// Float64 storage.
    fn f64(self, values: Buffer<f64>, validity: &Validity) -> Self::Output;
    /// Float32 storage.
    fn f32(self, values: Buffer<f32>, validity: &Validity) -> Self::Output;
    /// Integer storage and its checked validity.
    fn i64(self, values: Buffer<i64>, validity: &Validity) -> Self::Output;
    /// Narrow integer storage and its checked validity.
    fn i32(self, values: Buffer<i32>, validity: &Validity) -> Self::Output;
    /// Boolean storage and its checked validity.
    fn bool(self, values: Buffer<bool>, validity: &Validity) -> Self::Output;
    /// String storage and its checked validity.
    fn str(self, values: &StrBuffer, validity: &Validity) -> Self::Output;
    /// Epoch nanosecond storage.
    fn datetime(self, values: Buffer<i64>, validity: &Validity) -> Self::Output;
}

/// Consume a column's float64 projection directly from its native storage.
pub(crate) trait F64Export: Sized {
    /// The consumer's result.
    type Output;
    /// Consume the projected cells in row order.
    fn write(self, values: impl ExactSizeIterator<Item = f64>) -> Self::Output;
    /// Consume an int64 projection, stopping at the first out-of-range value.
    fn try_write(self, values: impl ExactSizeIterator<Item = Result<f64>>) -> Result<Self::Output>;
    /// Consume float32 cells, with the same result as widening them first.
    #[inline]
    fn write_f32(self, values: &[f32]) -> Self::Output {
        self.write(values.iter().map(|&x| f64::from(x)))
    }
}

pub(super) struct CollectF64;

impl F64Export for CollectF64 {
    type Output = Result<Vec<f64>>;

    fn write(self, values: impl ExactSizeIterator<Item = f64>) -> Self::Output {
        let budget = MemoryBudget::tracked();
        let mut res = budget.try_reserve(0, "float64 values")?;
        let mut out = crate::budget::try_alloc_exact_vec::<f64>(values.len(), &mut res, "column values")?;
        for value in values {
            out.push(value);
        }
        drop(res);
        Ok(out)
    }

    fn try_write(self, values: impl ExactSizeIterator<Item = Result<f64>>) -> Result<Self::Output> {
        let budget = MemoryBudget::tracked();
        let mut res = budget.try_reserve(0, "float64 values")?;
        let mut out = crate::budget::try_alloc_exact_vec::<f64>(values.len(), &mut res, "float64 values")?;
        for value in values {
            out.push(value?);
        }
        drop(res);
        Ok(Ok(out))
    }
}

#[inline]
fn export_valid_f64<T: Copy, E: F64Export>(
    values: &[T],
    validity: &Validity,
    range: Range<usize>,
    widen: impl Fn(T) -> f64,
    export: E,
) -> E::Output {
    let start = range.start;
    let values = values[range].iter().copied();
    if validity.has_nulls() {
        export_masked_f64(values, validity, start, widen, export)
    } else {
        export.write(values.map(widen))
    }
}

#[cold]
fn export_masked_f64<T, E: F64Export>(
    values: impl ExactSizeIterator<Item = T>,
    validity: &Validity,
    start: usize,
    widen: impl Fn(T) -> f64,
    export: E,
) -> E::Output {
    export.write(values.enumerate().map(|(i, value)| {
        if validity.is_valid(start + i) { widen(value) } else { f64::NAN }
    }))
}

impl Column {
    /// Export an in-bounds row range as float64. A present int64 or datetime epoch
    /// nanosecond count that float64 cannot hold exactly raises [`VolasError::PrecisionLoss`].
    /// Bool becomes 0/1, and null / NaT or string values become NaN.
    #[inline]
    pub(crate) fn export_f64<E: F64Export>(&self, range: Range<usize>, name: Option<&str>, export: E) -> Result<E::Output> {
        assert!(range.start <= range.end && range.end <= self.len(), "row range {range:?} out of bounds for a column of {} rows", self.len());
        match &self.data {
            ColumnValues::I64(v) | ColumnValues::Datetime(v) => export_i64(v, &self.validity, range, name, export),
            _ => Ok(self.project_f64(range, export)),
        }
    }

    /// Validate float64 exactness before writing to caller-owned storage.
    #[doc(hidden)]
    pub fn check_f64_export(&self, range: Range<usize>, name: Option<&str>) -> Result<()> {
        crate::bounds::check_range(range.start, range.end, self.len(), "f64 export range")?;
        if let ColumnValues::I64(v) | ColumnValues::Datetime(v) = &self.data {
            let start = range.start;
            for (i, &x) in v.as_slice()[range].iter().enumerate() {
                if self.validity.is_valid(start + i) {
                    export_i64_value(x, name)?;
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub(super) fn project_f64<E: F64Export>(&self, range: Range<usize>, export: E) -> E::Output {
        let valid = &self.validity;
        match &self.data {
            ColumnValues::F64(v) => export_valid_f64(v, valid, range, |x| x, export),
            ColumnValues::F32(v) if !valid.has_nulls() => export.write_f32(&v.as_slice()[range]),
            ColumnValues::F32(v) => export_valid_f64(v, valid, range, f64::from, export),
            ColumnValues::Bool(v) => export_valid_f64(v, valid, range, |x| (x as u8) as f64, export),
            ColumnValues::I64(v) => export_valid_f64(v, valid, range, |x| x as f64, export),
            ColumnValues::I32(v) => export_valid_f64(v, valid, range, |x| x as f64, export),
            ColumnValues::Datetime(v) => export_valid_f64(v, valid, range, |x| x as f64, export),
            ColumnValues::Str(v) => export.write(std::iter::repeat_n(f64::NAN, in_bounds(range, v.len()))),
        }
    }
}

#[inline]
fn export_i64<E: F64Export>(
    values: &[i64],
    validity: &Validity,
    range: Range<usize>,
    name: Option<&str>,
    export: E,
) -> Result<E::Output> {
    let start = range.start;
    let values = &values[range];
    if validity.has_nulls() {
        return export_masked_i64(values, validity, start, name, export);
    }
    export.try_write(values.iter().map(|&x| export_i64_value(x, name)))
}

#[cold]
fn export_masked_i64<E: F64Export>(
    values: &[i64],
    validity: &Validity,
    start: usize,
    name: Option<&str>,
    export: E,
) -> Result<E::Output> {
    export.try_write(values.iter().enumerate().map(|(i, &x)| {
        if validity.is_valid(start + i) { export_i64_value(x, name) } else { Ok(f64::NAN) }
    }))
}

#[inline]
fn export_i64_value(value: i64, name: Option<&str>) -> Result<f64> {
    exact_into(ExactValue::Int(i128::from(value)), ExactTarget::F64)
        .map(ExactConverted::as_f64)
        .map_err(|err| err.with_optional_column(name))
}

/// The length of an in-bounds row `range` of a `len`-row column; a range past its end
/// panics as a slice of the column's values would — a string column has no value to
/// slice, but the caller's contract is the same.
#[cold]
#[track_caller]
fn in_bounds(range: Range<usize>, len: usize) -> usize {
    assert!(
        range.start <= range.end && range.end <= len,
        "row range {range:?} out of bounds for a column of {len} rows"
    );
    range.len()
}

impl Column {
    /// Consume the column with one type dispatch. A unique numeric buffer moves
    /// directly to the consumer, without copying its values.
    #[doc(hidden)]
    #[inline]
    pub fn into_export<E: ColumnExport>(self, export: E) -> E::Output {
        if let ColumnValues::F64(v) = self.data { return export.f64(v, &self.validity); }
        self.into_export_other(export)
    }

    #[cold]
    fn into_export_other<E: ColumnExport>(self, export: E) -> E::Output {
        let valid = &self.validity;
        match self.data {
            ColumnValues::F64(_) => unreachable!("float64 exported before the cold dispatch"), // LCOV_EXCL_LINE
            ColumnValues::F32(v) => export.f32(v, valid),
            ColumnValues::I64(v) => export.i64(v, valid),
            ColumnValues::I32(v) => export.i32(v, valid),
            ColumnValues::Bool(v) => export.bool(v, valid),
            ColumnValues::Str(v) => export.str(&v, valid),
            ColumnValues::Datetime(v) => export.datetime(v, valid),
        }
    }
}
