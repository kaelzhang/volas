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

/// A typed consumer borrowing immutable column storage without temporary ownership.
pub trait ColumnBorrowExport {
    /// The consumer's result, including its own boundary errors.
    type Output;
    /// Float64 storage.
    fn f64(self, values: &Buffer<f64>, validity: &Validity) -> Self::Output;
    /// Float32 storage.
    fn f32(self, values: &Buffer<f32>, validity: &Validity) -> Self::Output;
    /// Integer storage and its checked validity.
    fn i64(self, values: &Buffer<i64>, validity: &Validity) -> Self::Output;
    /// Narrow integer storage and its checked validity.
    fn i32(self, values: &Buffer<i32>, validity: &Validity) -> Self::Output;
    /// Boolean storage and its checked validity.
    fn bool(self, values: &Buffer<bool>, validity: &Validity) -> Self::Output;
    /// String storage and its checked validity.
    fn str(self, values: &StrBuffer, validity: &Validity) -> Self::Output;
    /// Epoch nanosecond storage.
    fn datetime(self, values: &Buffer<i64>, validity: &Validity) -> Self::Output;
}

/// Consume a column's float64 projection directly from its native storage.
pub trait F64Export: Sized {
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
    type Output = Vec<f64>;

    fn write(self, values: impl ExactSizeIterator<Item = f64>) -> Self::Output {
        values.collect()
    }

    fn try_write(self, values: impl ExactSizeIterator<Item = Result<f64>>) -> Result<Self::Output> {
        let mut out = Vec::with_capacity(values.len());
        for value in values {
            out.push(value?);
        }
        Ok(out)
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
    /// Export an in-bounds row range as float64. An int64 or datetime epoch
    /// nanosecond count outside the float64 domain raises a dtype error.
    /// Bool becomes 0/1, and null / NaT or string values become NaN.
    #[inline]
    pub fn export_f64<E: F64Export>(&self, range: Range<usize>, name: Option<&str>, export: E) -> Result<E::Output> {
        assert!(range.start <= range.end && range.end <= self.len(), "row range {range:?} out of bounds for a column of {} rows", self.len());
        match &self.data {
            ColumnData::I64(v, valid) => export_i64(v, valid, range, name, export),
            ColumnData::Datetime(v, valid) => export.try_write(range.map(|row| {
                if valid.is_valid_in_bounds(row) { export_datetime_value(v[row], name) } else { Ok(f64::NAN) }
            })),
            _ => Ok(self.project_f64(range, export)),
        }
    }

    /// Convert int64 storage to the default float64 export representation.
    /// The storage and validity must belong to the same column.
    pub fn export_i64_as_f64(values: &[i64], valid: &Validity, name: Option<&str>) -> Result<Vec<f64>> {
        export_i64(values, valid, 0..values.len(), name, CollectF64)
    }

    /// Validate the float64 export domain before writing to caller-owned storage.
    pub fn check_f64_export(&self, range: Range<usize>, name: &str) -> Result<()> {
        match &self.data {
            ColumnData::I64(v, valid) => {
                let start = range.start;
                for (i, &x) in v.as_slice()[range].iter().enumerate() {
                    if valid.is_valid(start + i) && !in_f64_domain(x) {
                        return Err(f64_export_error("int64 value", x, Some(name)));
                    }
                }
            }
            ColumnData::Datetime(v, valid) => {
                for row in range.filter(|&row| valid.is_valid_in_bounds(row)) {
                    export_datetime_value(v[row], Some(name))?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    #[inline]
    pub(super) fn project_f64<E: F64Export>(&self, range: Range<usize>, export: E) -> E::Output {
        match &self.data {
            ColumnData::F64(v, valid) => export_valid_f64(v, valid, range, |x| x, export),
            ColumnData::F32(v, valid) if !valid.has_nulls() => export.write_f32(&v.as_slice()[range]),
            ColumnData::F32(v, valid) => export_valid_f64(v, valid, range, f64::from, export),
            ColumnData::Bool(v, valid) => export_valid_f64(v, valid, range, |x| (x as u8) as f64, export),
            ColumnData::I64(v, valid) => export_valid_f64(v, valid, range, |x| x as f64, export),
            ColumnData::I32(v, valid) => export_valid_f64(v, valid, range, |x| x as f64, export),
            ColumnData::Datetime(v, valid) => export_valid_f64(v, valid, range, |x| x as f64, export),
            ColumnData::Str(v, _) => export.write(std::iter::repeat_n(f64::NAN, in_bounds(range, v.len()))),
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
    if in_f64_domain(value) {
        Ok(value as f64)
    } else {
        Err(f64_export_error("int64 value", value, name))
    }
}

#[inline]
fn export_datetime_value(ns: i64, name: Option<&str>) -> Result<f64> {
    if in_f64_domain(ns) {
        Ok(ns as f64)
    } else {
        Err(f64_export_error("datetime epoch nanoseconds", ns, name))
    }
}

#[cold]
fn f64_export_error(kind: &str, value: i64, name: Option<&str>) -> VolasError {
    let column = name.map_or_else(|| "unnamed column".to_owned(), |name| format!("column {name:?}"));
    VolasError::DType(format!(
        "cannot export {column} as float64: {kind} {value} is outside the float64-exact range |x| <= 2^53. \
         Use dtype='int64' or dtype='object' for exact values"
    ))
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
    #[inline]
    pub fn into_export<E: ColumnExport>(self, export: E) -> E::Output {
        if let ColumnData::F64(v, valid) = self.data { return export.f64(v, &valid); }
        self.into_export_other(export)
    }

    #[cold]
    fn into_export_other<E: ColumnExport>(self, export: E) -> E::Output {
        match self.data {
            ColumnData::F64(_, _) => unreachable!("float64 exported before the cold dispatch"), // LCOV_EXCL_LINE
            ColumnData::F32(v, valid) => export.f32(v, &valid),
            ColumnData::I64(v, valid) => export.i64(v, &valid),
            ColumnData::I32(v, valid) => export.i32(v, &valid),
            ColumnData::Bool(v, valid) => export.bool(v, &valid),
            ColumnData::Str(v, valid) => export.str(&v, &valid),
            ColumnData::Datetime(v, valid) => export.datetime(v, &valid),
        }
    }

    /// Borrow the column with one type dispatch. Numeric buffers share their
    /// immutable allocation; a later write uses copy-on-write as usual.
    #[inline]
    pub fn export<E: ColumnBorrowExport>(&self, export: E) -> E::Output {
        match &self.data {
            ColumnData::F64(v, valid) => export.f64(v, valid),
            ColumnData::F32(v, valid) => export.f32(v, valid),
            ColumnData::I64(v, valid) => export.i64(v, valid),
            ColumnData::I32(v, valid) => export.i32(v, valid),
            ColumnData::Bool(v, valid) => export.bool(v, valid),
            ColumnData::Str(v, valid) => export.str(v, valid),
            ColumnData::Datetime(v, valid) => export.datetime(v, valid),
        }
    }
}
