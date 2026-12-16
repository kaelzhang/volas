//! Read-only storage access and checked adoption of interop buffers.

use super::*;

/// A borrowed view of a column's typed values and missing-value mask.
/// Views cannot alter a column or construct a new storage pairing.
#[derive(Clone, Copy, Debug)]
pub enum ColumnView<'a> {
    /// Float64 values and their validity.
    F64(&'a Buffer<f64>, &'a Validity),
    /// Float32 values and their validity.
    F32(&'a Buffer<f32>, &'a Validity),
    /// Boolean values and their validity.
    Bool(&'a Buffer<bool>, &'a Validity),
    /// Int64 values and their validity.
    I64(&'a Buffer<i64>, &'a Validity),
    /// Int32 values and their validity.
    I32(&'a Buffer<i32>, &'a Validity),
    /// UTF-8 values and their validity.
    Str(&'a StrBuffer, &'a Validity),
    /// Epoch nanoseconds and their validity.
    Datetime(&'a Buffer<i64>, &'a Validity),
}

impl Column {
    /// Inspect the physical storage without exposing mutable access.
    #[inline]
    pub fn view(&self) -> ColumnView<'_> {
        let valid = &self.validity;
        match &self.data {
            ColumnValues::F64(v) => ColumnView::F64(v, valid),
            ColumnValues::F32(v) => ColumnView::F32(v, valid),
            ColumnValues::Bool(v) => ColumnView::Bool(v, valid),
            ColumnValues::I64(v) => ColumnView::I64(v, valid),
            ColumnValues::I32(v) => ColumnView::I32(v, valid),
            ColumnValues::Str(v) => ColumnView::Str(v, valid),
            ColumnValues::Datetime(v) => ColumnView::Datetime(v, valid),
        }
    }

    /// Adopt a float64 buffer without copying it.
    #[doc(hidden)]
    pub fn from_f64_buffer(values: Buffer<f64>, validity: Validity) -> Result<Self> {
        Self { data: ColumnValues::F64(values), validity }.checked_layout()
    }

    /// Adopt a float32 buffer without copying it.
    #[doc(hidden)]
    pub fn from_f32_buffer(values: Buffer<f32>, validity: Validity) -> Result<Self> {
        Self { data: ColumnValues::F32(values), validity }.checked_layout()
    }

    /// Adopt an int64 buffer and validate its missing-value mask.
    #[doc(hidden)]
    pub fn from_i64_buffer(values: Buffer<i64>, validity: Validity) -> Result<Self> {
        Self { data: ColumnValues::I64(values), validity }.checked_layout()
    }

    /// Adopt an int32 buffer and validate its missing-value mask.
    #[doc(hidden)]
    pub fn from_i32_buffer(values: Buffer<i32>, validity: Validity) -> Result<Self> {
        Self { data: ColumnValues::I32(values), validity }.checked_layout()
    }

    /// Adopt a boolean buffer and validate its missing-value mask.
    #[doc(hidden)]
    pub fn from_bool_buffer(values: Buffer<bool>, validity: Validity) -> Result<Self> {
        Self { data: ColumnValues::Bool(values), validity }.checked_layout()
    }

    /// Adopt a UTF-8 buffer and validate its missing-value mask.
    #[doc(hidden)]
    pub fn from_str_buffer(values: StrBuffer, validity: Validity) -> Result<Self> {
        Self { data: ColumnValues::Str(values), validity }.checked_layout()
    }

    /// Adopt epoch-nanosecond values without copying them.
    #[doc(hidden)]
    pub fn from_datetime_buffer(values: Buffer<i64>, validity: Validity) -> Result<Self> {
        Self { data: ColumnValues::Datetime(values), validity }.checked_layout()
    }
}
