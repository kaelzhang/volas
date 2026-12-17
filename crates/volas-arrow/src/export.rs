//! Arrow export plans the repacked bitmaps once per shared column. Matching
//! data buffers are published zero-copy.

use std::collections::HashMap;
use std::panic::RefUnwindSafe;
use std::ptr::NonNull;
use std::sync::Arc;

use arrow_array::ffi::{FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::types::{Float32Type, Float64Type, Int32Type, Int64Type, TimestampNanosecondType};
use arrow_array::{Array, BooleanArray, LargeStringArray, PrimitiveArray};
use arrow_buffer::{BooleanBuffer, Buffer as ArrowBuffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_data::ArrayData;
use arrow_schema::{DataType, Field, TimeUnit};
use volas_core::materialization::{AllocationOwner, BudgetScope, hashmap_table_bytes};
use volas_core::{Buffer, Column, ColumnIdentity, ColumnView, DType, MemoryBudget, Result, StrBuffer, Tz, Validity, VolasError};

use crate::{arrow_buffer_of, arrow_error};
use crate::ffi::exports::{funded_array, funded_schema, funded_stream};

pub(crate) fn export_column(
    column: &Column, budget: &mut MemoryBudget,
) -> Result<(FFI_ArrowArray, FFI_ArrowSchema)> {
    let mut scope = budget.scope();
    let scratch = scope.workspace("Arrow column export").reserve(1, COLUMN_DATA_BYTES)?;
    let field = Field::new("", arrow_type(column.dtype()), true);
    let schema = funded_schema(&field, &mut scope)?;
    let data = ColumnExport::new(column, &mut scope).into_data(column)?;
    let array = funded_array(&data, &mut scope)?;
    drop(data);
    drop(scratch);
    scope.commit();
    Ok((array, schema))
}

#[cfg(test)]
pub(crate) fn column_to_arrow(column: &Column) -> Result<arrow_array::ArrayRef> {
    let mut budget = MemoryBudget::host_default();
    let mut scope = budget.scope();
    let data = ColumnExport::new(column, &mut scope).into_data(column)?;
    scope.commit();
    Ok(arrow_array::make_array(data))
}

// Bounds the temporary ArrayData and custom Arrow buffer descriptors for the
// supported flat layouts (up to two value buffers plus validity).
const COLUMN_DATA_BYTES: u128 = 512;

pub(crate) fn export_stream(
    names: &[String],
    columns: &[Column],
    height: usize,
    budget: &mut MemoryBudget,
) -> Result<FFI_ArrowArrayStream> {
    volas_core::admit_rows(height)?;
    if let Some(column) = columns.iter().find(|column| column.len() != height) {
        return Err(VolasError::Shape(format!("Arrow stream column has {} rows, expected {height}", column.len())));
    }
    let mut scope = budget.scope();
    let limit = hashmap_table_bytes::<ColumnIdentity, usize>(columns.len());
    let workspace = scope.workspace("Arrow stream export");
    let identities = workspace.with_role("Arrow export identities").reserve(columns.len(), limit)?;
    let mut seen: HashMap<ColumnIdentity, usize> = HashMap::new();
    volas_core::reserve_row_storage(columns.len(), "Arrow export identities", |n| seen.try_reserve(n))?;
    let (name_bytes, width) = (names.iter().map(|name| name.len() as u128).sum::<u128>(), names.len());
    // Field Arcs, the Fields slice, and per-field Rust Arrow descriptors.
    let scratch = workspace.reserve(width, name_bytes + width as u128 * COLUMN_DATA_BYTES)?;
    let mut fields = workspace.vec::<Field>(width)?;
    let mut data = workspace.vec::<ArrayData>(width)?;
    for (i, (name, column)) in names.iter().zip(columns).enumerate() {
        let array = match seen.get(&column.storage_identity()) {
            Some(&first) => data.as_slice()[first].clone(),
            None => {
                let array = ColumnExport::new(column, &mut scope).into_data(column)?;
                seen.insert(column.storage_identity(), i);
                array
            }
        };
        let mut field_name = String::new();
        volas_core::reserve_row_storage(name.len(), "Arrow field name bytes", |n| field_name.try_reserve_exact(n))?;
        field_name.push_str(name);
        fields.try_push(Field::new(field_name, array.data_type().clone(), true), &workspace)?;
        data.try_push(array, &workspace)?;
    }
    drop(seen);
    drop(identities);
    let (fields, field_directory) = fields.into_parts();
    let (data, data_directory) = data.into_parts();
    let dtype = DataType::Struct(fields.into());
    let batch = ArrayData::builder(dtype.clone()).len(height).child_data(data)
        .build().map_err(arrow_error)?;
    let array = funded_array(&batch, &mut scope)?;
    drop(batch);
    drop(data_directory);
    drop(field_directory);
    let stream = funded_stream(dtype, array, name_bytes, width, &mut scope)?;
    drop(scratch);
    scope.commit();
    Ok(stream)
}

struct ColumnExport<'a, 'b> {
    scope: &'a mut BudgetScope<'b>,
    len: usize,
}

impl<'a, 'b> ColumnExport<'a, 'b> {
    fn new(column: &Column, scope: &'a mut BudgetScope<'b>) -> Self {
        Self { scope, len: column.len() }
    }

    fn into_data(mut self, col: &Column) -> Result<ArrayData> {
        Ok(match col.view() {
            ColumnView::F64(v, val) => {
                PrimitiveArray::<Float64Type>::new(scalar(v), self.validity(val)?).into_data()
            }
            ColumnView::F32(v, val) => {
                PrimitiveArray::<Float32Type>::new(scalar(v), self.validity(val)?).into_data()
            }
            ColumnView::I64(v, val) => {
                PrimitiveArray::<Int64Type>::new(scalar(v), self.validity(val)?).into_data()
            }
            ColumnView::I32(v, val) => {
                PrimitiveArray::<Int32Type>::new(scalar(v), self.validity(val)?).into_data()
            }
            ColumnView::Bool(v, val) => {
                let bits = self.bitmap(|i| val.is_valid(i) && v[i])?;
                BooleanArray::new(bits, self.validity(val)?).into_data()
            }
            ColumnView::Str(v, val) => self.text(v, val)?.into_data(),
            ColumnView::Datetime(v, val) => PrimitiveArray::<TimestampNanosecondType>::new(
                scalar(v),
                self.validity(val)?,
            )
            .with_timezone(Tz::DATETIME_COLUMN.name())
            .into_data(),
        })
    }

    fn text(&mut self, values: &StrBuffer, validity: &Validity) -> Result<LargeStringArray> {
        let (offsets, data) = values.buffers();
        let offsets = ScalarBuffer::new(arrow_buffer_of(offsets), 0, offsets.len());
        let nulls = self.validity(validity)?;
        // SAFETY: StrBuffer owns monotonic, in-bounds offsets and valid UTF-8.
        let offsets = unsafe { OffsetBuffer::new_unchecked(offsets) };
        Ok(unsafe { LargeStringArray::new_unchecked(offsets, arrow_buffer_of(data), nulls) })
    }

    fn validity(&mut self, validity: &Validity) -> Result<Option<NullBuffer>> {
        if !validity.has_nulls() {
            return Ok(None);
        }
        let bits = if let Some(words) = borrowed_validity(validity) {
            BooleanBuffer::new(arrow_buffer_of(words), 0, self.len)
        } else {
            self.bitmap(|i| validity.is_valid(i))?
        };
        // SAFETY: both layouts expose the same validity bits over this column.
        Ok(Some(unsafe { NullBuffer::new_unchecked(bits, validity.null_count()) }))
    }

    fn bitmap(
        &mut self,
        mut bit: impl FnMut(usize) -> bool,
    ) -> Result<BooleanBuffer> {
        let len = self.len;
        let count = len.div_ceil(64);
        let workspace = self.scope.workspace("Arrow export bitmap");
        let descriptor_bytes = size_of::<BitmapBytes>() as u128 + 2 * size_of::<usize>() as u128;
        let descriptor = workspace.reserve(count, descriptor_bytes)?;
        let mut words = workspace.vec(count)?;
        for start in (0..len).step_by(64) {
            let mut packed = 0u64;
            for offset in 0..(len - start).min(64) {
                packed |= u64::from(bit(start + offset)) << offset;
            }
            words.try_push(packed.to_le(), &workspace)?;
        }
        let (words, allocation) = words.into_parts();
        let owner = BitmapBytes {
            _words: words,
            _allocation: allocation,
            _descriptor: descriptor.publish_from_scope(self.scope, descriptor_bytes)?,
        };
        let pointer = NonNull::new(owner._words.as_ptr() as *mut u8).unwrap_or(NonNull::dangling());
        // SAFETY: the allocation keeps these initialized words live and immutable.
        let bytes = unsafe {
            ArrowBuffer::from_custom_allocation(pointer, count * size_of::<u64>(), Arc::new(owner))
        };
        Ok(BooleanBuffer::new(bytes, 0, len))
    }
}

struct BitmapBytes {
    _words: Vec<u64>,
    _allocation: AllocationOwner,
    _descriptor: AllocationOwner,
}
impl RefUnwindSafe for BitmapBytes {}

fn borrowed_validity(validity: &Validity) -> Option<&Buffer<u64>> {
    if cfg!(target_endian = "little") {
        validity.contiguous_words()
    } else {
        None
    }
}

/// The Arrow type a column of `dtype` exports as. The schema-only export reads
/// the dtype without looking at the values.
pub(crate) fn arrow_type(dtype: DType) -> DataType {
    match dtype {
        DType::F64 => DataType::Float64,
        DType::F32 => DataType::Float32,
        DType::Bool => DataType::Boolean,
        DType::I64 => DataType::Int64,
        DType::I32 => DataType::Int32,
        DType::Datetime => DataType::Timestamp(
            TimeUnit::Nanosecond,
            Some(Tz::DATETIME_COLUMN.name().into()),
        ),
        DType::Utf8 => DataType::LargeUtf8,
    }
}

/// A volas numeric buffer as a zero-copy Arrow scalar buffer.
fn scalar<T: arrow_buffer::ArrowNativeType + volas_core::Element>(
    v: &Buffer<T>,
) -> ScalarBuffer<T> {
    ScalarBuffer::new(arrow_buffer_of(v), 0, v.len())
}
