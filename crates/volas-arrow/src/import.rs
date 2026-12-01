//! Arrow imports borrow immutable matching buffers or convert into owned storage.

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int32Type, Int64Type, TimestampNanosecondType};
use arrow_array::{make_array, Array, ArrayRef};
use arrow_buffer::ScalarBuffer;
use arrow_data::ArrayData;
use arrow_schema::{ArrowError, DataType, TimeUnit};
use volas_core::{datetime, Column};

use crate::{borrow_primitive, validity_of};

/// Import immutable Arrow data, borrowing matching buffers by default.
/// The producer and every alias must never write borrowed memory while columns or views survive.
pub fn column_from_arrow(src: &ArrayRef) -> Result<Column, ArrowError> {
    column_from_arrow_with_copy(src, crate::DEFAULT_IMPORT_COPY)
}

/// Import with an explicit ownership policy. With `copy=false`, the producer and
/// every alias must never write borrowed memory again while imported columns or
/// views survive. Layouts needing conversion still copy.
pub fn column_from_arrow_with_copy(src: &ArrayRef, copy: bool) -> Result<Column, ArrowError> {
    if !copy {
        let col = match src.data_type() {
            DataType::Float64 if src.nulls().is_none() => {
                Column::from_f64_buffer(borrow_primitive(src.as_primitive::<Float64Type>().values()))
            }
            DataType::Float32 if src.nulls().is_none() => {
                Column::from_f32_buffer(borrow_primitive(src.as_primitive::<Float32Type>().values()))
            }
            DataType::Int64 => Column::from_i64_buffer(
                borrow_primitive(src.as_primitive::<Int64Type>().values()),
                validity_of(src.nulls(), src.len()),
            ).map_err(|e| ArrowError::InvalidArgumentError(e.to_string()))?,
            DataType::Int32 => Column::from_i32_buffer(
                borrow_primitive(src.as_primitive::<Int32Type>().values()),
                validity_of(src.nulls(), src.len()),
            ).map_err(|e| ArrowError::InvalidArgumentError(e.to_string()))?,
            DataType::Timestamp(TimeUnit::Nanosecond, _) if src.nulls().is_none() => {
                let a = src.as_primitive::<TimestampNanosecondType>();
                if a.values().contains(&datetime::NAT) {
                    // The instant owner rejects a present value colliding with NaT.
                    return crate::chunks::owned_chunks(std::slice::from_ref(src));
                }
                Column::from_datetime_buffer(borrow_primitive(a.values()))
            }
            _ => return crate::chunks::owned_chunks(std::slice::from_ref(src)),
        };
        return Ok(col);
    }
    crate::chunks::owned_chunks(std::slice::from_ref(src))
}

/// Import validated C-Data. Dense floating-point storage needs only its value
/// buffer and coordinates, so construct its final owner without an ArrayRef.
pub(crate) fn column_from_validated_data(data: ArrayData, copy: bool) -> Result<Column, ArrowError> {
    if !copy && data.nulls().is_none() {
        let values = || data.buffers()[0].clone();
        let (offset, len) = (data.offset(), data.len());
        match data.data_type() {
            DataType::Float64 => {
                let values = ScalarBuffer::new(values(), offset, len);
                return Ok(Column::from_f64_buffer(borrow_primitive(&values)));
            }
            DataType::Float32 => {
                let values = ScalarBuffer::new(values(), offset, len);
                return Ok(Column::from_f32_buffer(borrow_primitive(&values)));
            }
            _ => {}
        }
    }
    column_from_arrow_with_copy(&make_array(data), copy)
}
