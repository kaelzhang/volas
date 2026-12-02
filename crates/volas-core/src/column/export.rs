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
    fn f64(self, values: Buffer<f64>) -> Self::Output;
    /// Float32 storage.
    fn f32(self, values: Buffer<f32>) -> Self::Output;
    /// Integer storage and its checked validity.
    fn i64(self, values: Buffer<i64>, validity: &Validity) -> Self::Output;
    /// Narrow integer storage and its checked validity.
    fn i32(self, values: Buffer<i32>, validity: &Validity) -> Self::Output;
    /// Boolean storage and its checked validity.
    fn bool(self, values: Buffer<bool>, validity: &Validity) -> Self::Output;
    /// String storage and its checked validity.
    fn str(self, values: &StrBuffer, validity: &Validity) -> Self::Output;
    /// Epoch nanosecond storage.
    fn datetime(self, values: Buffer<i64>) -> Self::Output;
}

/// A typed consumer borrowing immutable column storage without temporary ownership.
pub trait ColumnBorrowExport {
    /// The consumer's result, including its own boundary errors.
    type Output;
    /// Float64 storage.
    fn f64(self, values: &Buffer<f64>) -> Self::Output;
    /// Float32 storage.
    fn f32(self, values: &Buffer<f32>) -> Self::Output;
    /// Integer storage and its checked validity.
    fn i64(self, values: &Buffer<i64>, validity: &Validity) -> Self::Output;
    /// Narrow integer storage and its checked validity.
    fn i32(self, values: &Buffer<i32>, validity: &Validity) -> Self::Output;
    /// Boolean storage and its checked validity.
    fn bool(self, values: &Buffer<bool>, validity: &Validity) -> Self::Output;
    /// String storage and its checked validity.
    fn str(self, values: &StrBuffer, validity: &Validity) -> Self::Output;
    /// Epoch nanosecond storage.
    fn datetime(self, values: &Buffer<i64>) -> Self::Output;
}

/// Consume a column's float64 projection directly from its native storage.
pub trait F64Export: Sized {
    /// The consumer's result.
    type Output;
    /// Consume the projected cells in row order.
    fn write(self, values: impl ExactSizeIterator<Item = f64>) -> Self::Output;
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
    /// Read an in-bounds row range as float64, without allocating a column.
    /// Bool becomes 0/1, datetime becomes epoch nanoseconds, and null / NaT or
    /// string values become NaN. The consumer may narrow the float64 values.
    #[inline]
    pub fn export_f64<E: F64Export>(&self, range: Range<usize>, export: E) -> E::Output {
        match &self.data {
            ColumnData::F64(v) => export.write(v.as_slice()[range].iter().copied()),
            ColumnData::F32(v) => export.write_f32(&v.as_slice()[range]),
            ColumnData::Bool(v, valid) => export_valid_f64(v, valid, range, |x| (x as u8) as f64, export),
            ColumnData::I64(v, valid) => export_valid_f64(v, valid, range, |x| x as f64, export),
            ColumnData::I32(v, valid) => export_valid_f64(v, valid, range, |x| x as f64, export),
            ColumnData::Datetime(v) => export.write(
                v.as_slice()[range].iter().map(|&x| if x == i64::MIN { f64::NAN } else { x as f64 }),
            ),
            ColumnData::Str(v, _) => export.write(std::iter::repeat_n(f64::NAN, in_bounds(range, v.len()))),
        }
    }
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
        if let ColumnData::F64(v) = self.data { return export.f64(v); }
        self.into_export_other(export)
    }

    #[cold]
    fn into_export_other<E: ColumnExport>(self, export: E) -> E::Output {
        match self.data {
            ColumnData::F64(_) => unreachable!("float64 exported before the cold dispatch"), // LCOV_EXCL_LINE
            ColumnData::F32(v) => export.f32(v),
            ColumnData::I64(v, valid) => export.i64(v, &valid),
            ColumnData::I32(v, valid) => export.i32(v, &valid),
            ColumnData::Bool(v, valid) => export.bool(v, &valid),
            ColumnData::Str(v, valid) => export.str(&v, &valid),
            ColumnData::Datetime(v) => export.datetime(v),
        }
    }

    /// Borrow the column with one type dispatch. Numeric buffers share their
    /// immutable allocation; a later write uses copy-on-write as usual.
    #[inline]
    pub fn export<E: ColumnBorrowExport>(&self, export: E) -> E::Output {
        match &self.data {
            ColumnData::F64(v) => export.f64(v),
            ColumnData::F32(v) => export.f32(v),
            ColumnData::I64(v, valid) => export.i64(v, valid),
            ColumnData::I32(v, valid) => export.i32(v, valid),
            ColumnData::Bool(v, valid) => export.bool(v, valid),
            ColumnData::Str(v, valid) => export.str(v, valid),
            ColumnData::Datetime(v) => export.datetime(v),
        }
    }
}
