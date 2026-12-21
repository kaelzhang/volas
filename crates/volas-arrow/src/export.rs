//! Arrow export plans the repacked bitmaps once per shared column. Matching
//! data buffers are published zero-copy, and C-Data / C-Stream handles carry
//! their [`AllocationOwner`] through release.

use std::ffi::{c_char, c_int, c_void};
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
use volas_core::materialization::{
    AdmittedHashMap, AllocationOwner, BudgetLedgerHandle, BudgetScope,
};
use volas_core::{
    Buffer, Column, ColumnIdentity, ColumnView, DType, MemoryBudget, Result, StrBuffer, Tz,
    Validity, VolasError,
};

use crate::c_abi::{RawArray, RawSchema};
use crate::{arrow_buffer_of, arrow_error};

// Bounds the temporary ArrayData and custom Arrow buffer descriptors for the
// supported flat layouts (up to two value buffers plus validity).
const COLUMN_DATA_BYTES: u128 = 512;
const ARRAY_NODE_BYTES: u128 = 640;
const SCHEMA_NODE_BYTES: u128 = 256;

pub(crate) fn export_column(
    column: &Column,
    budget: &mut MemoryBudget,
) -> Result<(FFI_ArrowArray, FFI_ArrowSchema)> {
    let mut scope = budget.scope();
    let scratch = scope
        .sink("Arrow column export")
        .reserve(1, COLUMN_DATA_BYTES)?;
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
    let mut budget = MemoryBudget::tracked();
    let mut scope = budget.scope();
    let data = ColumnExport::new(column, &mut scope).into_data(column)?;
    scope.commit();
    Ok(arrow_array::make_array(data))
}

pub(crate) fn export_stream(
    names: &[String],
    columns: &[Column],
    height: usize,
    budget: &mut MemoryBudget,
) -> Result<FFI_ArrowArrayStream> {
    volas_core::admit_rows(height)?;
    if let Some(column) = columns.iter().find(|column| column.len() != height) {
        return Err(VolasError::Shape(format!(
            "Arrow stream column has {} rows, expected {height}",
            column.len()
        )));
    }
    let ledger = budget.ledger();
    let mut scope = budget.scope();
    let mut seen: AdmittedHashMap<ColumnIdentity, usize> = scope
        .sink("Arrow export identities")
        .hash_map(columns.len())?;
    let (name_bytes, width) = (
        names.iter().map(|name| name.len() as u128).sum::<u128>(),
        names.len(),
    );
    // Field Arcs, the Fields slice, and per-field Rust Arrow descriptors.
    let scratch = scope
        .sink("Arrow stream export")
        .reserve(width, width as u128 * COLUMN_DATA_BYTES)?;
    let mut fields = scope.sink("Arrow stream export").vec::<Field>(width)?;
    let mut field_name_owners = scope
        .sink("Arrow field name owners")
        .vec::<AllocationOwner>(width)?;
    let mut data = scope.sink("Arrow stream export").vec::<ArrayData>(width)?;
    for (i, (name, column)) in names.iter().zip(columns).enumerate() {
        let array = match seen.get(&column.storage_identity()) {
            Some(&first) => data.as_slice()[first].clone(),
            None => {
                let array = ColumnExport::new(column, &mut scope).into_data(column)?;
                seen.try_insert(
                    column.storage_identity(),
                    i,
                    &mut scope.sink("Arrow export identities"),
                )?;
                array
            }
        };
        let (field_name, name_owner) = {
            let mut name_sink = scope.sink("Arrow field name bytes");
            let mut field_name = name_sink.string(name.len())?;
            field_name.try_push_str(name, &mut name_sink)?;
            drop(name_sink);
            field_name.into_parts()
        };
        field_name_owners.try_push(name_owner, &mut scope.sink("Arrow field name owners"))?;
        fields.try_push(
            Field::new(field_name, array.data_type().clone(), true),
            &mut scope.sink("Arrow stream export"),
        )?;
        data.try_push(array, &mut scope.sink("Arrow stream export"))?;
    }
    drop(seen);
    let (fields, field_directory) = fields.into_parts();
    let (data, data_directory) = data.into_parts();
    let dtype = DataType::Struct(fields.into());
    let batch = ArrayData::builder(dtype.clone())
        .len(height)
        .child_data(data)
        .build()
        .map_err(arrow_error)?;
    let array = funded_array(&batch, &mut scope)?;
    drop(batch);
    drop(data_directory);
    drop(field_directory);
    let stream = funded_stream(dtype, array, name_bytes, width, ledger, &mut scope)?;
    drop(field_name_owners);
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

    fn bitmap(&mut self, mut bit: impl FnMut(usize) -> bool) -> Result<BooleanBuffer> {
        let len = self.len;
        let count = len.div_ceil(64);
        let descriptor_bytes = size_of::<BitmapBytes>() as u128 + 2 * size_of::<usize>() as u128;
        let (descriptor, words) = {
            let mut sink = self.scope.sink("Arrow export bitmap");
            let descriptor = sink.reserve(count, descriptor_bytes)?;
            let mut words = sink.vec(count)?;
            for start in (0..len).step_by(64) {
                let mut packed = 0u64;
                for offset in 0..(len - start).min(64) {
                    packed |= u64::from(bit(start + offset)) << offset;
                }
                words.try_push(packed.to_le(), &mut sink)?;
            }
            drop(sink);
            (descriptor, words)
        };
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

pub(crate) fn funded_array(data: &ArrayData, scope: &mut BudgetScope<'_>) -> Result<FFI_ArrowArray> {
    let nodes = 1 + data.child_data().len();
    let bytes = nodes as u128 * ARRAY_NODE_BYTES + size_of::<ArrayRelease>() as u128;
    let charge = {
        let mut sink = scope.sink("Arrow C array");
        sink.reserve(nodes, bytes)?
    };
    let owner = charge.publish_from_scope(scope, bytes)?;
    let mut array = FFI_ArrowArray::new(data);
    // SAFETY: RawArray is the same repr(C) struct. Save the original callback
    // and its context before installing the callback that also drops the debit.
    unsafe {
        let raw = &mut *(&mut array as *mut FFI_ArrowArray).cast::<RawArray>();
        raw.private_data = Box::into_raw(Box::new(ArrayRelease {
            release: raw.release,
            private_data: raw.private_data,
            _owner: owner,
        }))
        .cast();
        raw.release = Some(release_array);
    }
    Ok(array)
}

struct ArrayRelease {
    release: Option<unsafe extern "C" fn(*mut RawArray)>,
    private_data: *mut c_void,
    _owner: AllocationOwner,
}

unsafe extern "C" fn release_array(raw: *mut RawArray) {
    let Some(raw) = (unsafe { raw.as_mut() }) else { return };
    if raw.private_data.is_null() {
        raw.release = None;
        return;
    }
    // SAFETY: this callback was installed with a live ArrayRelease context.
    let owner = unsafe { Box::from_raw(raw.private_data.cast::<ArrayRelease>()) };
    raw.private_data = owner.private_data;
    raw.release = owner.release;
    if let Some(release) = owner.release {
        unsafe { release(raw) };
    }
}

struct SchemaRelease {
    release: Option<unsafe extern "C" fn(*mut RawSchema)>,
    private_data: *mut c_void,
    _owner: AllocationOwner,
}

pub(crate) fn funded_schema(field: &Field, scope: &mut BudgetScope<'_>) -> Result<FFI_ArrowSchema> {
    let bytes = SCHEMA_NODE_BYTES + field.name().len() as u128 + size_of::<SchemaRelease>() as u128;
    let reservation = scope.sink("Arrow C schema").reserve(1, bytes)?;
    let schema = FFI_ArrowSchema::try_from(field).map_err(arrow_error)?;
    let owner = reservation.publish_from_scope(scope, bytes)?;
    Ok(attach_schema(schema, owner))
}

fn attach_schema(mut schema: FFI_ArrowSchema, owner: AllocationOwner) -> FFI_ArrowSchema {
    // SAFETY: RawSchema mirrors the FFI schema layout. The wrapper restores both
    // original callback fields before releasing the Arrow schema.
    unsafe {
        let raw = &mut *(&mut schema as *mut FFI_ArrowSchema).cast::<RawSchema>();
        raw.private_data = Box::into_raw(Box::new(SchemaRelease {
            release: raw.release,
            private_data: raw.private_data,
            _owner: owner,
        }))
        .cast();
        raw.release = Some(release_schema);
    }
    schema
}

unsafe extern "C" fn release_schema(raw: *mut RawSchema) {
    let Some(raw) = (unsafe { raw.as_mut() }) else { return };
    if raw.private_data.is_null() {
        raw.release = None;
        return;
    }
    // SAFETY: this callback was installed with a live SchemaRelease context.
    let owner = unsafe { Box::from_raw(raw.private_data.cast::<SchemaRelease>()) };
    raw.private_data = owner.private_data;
    raw.release = owner.release;
    if let Some(release) = owner.release {
        unsafe { release(raw) };
    }
}

struct StreamExport {
    dtype: DataType,
    array: Option<FFI_ArrowArray>,
    ledger: BudgetLedgerHandle,
    first_schema: Option<AllocationOwner>,
    schema_bytes: u128,
    schema_nodes: usize,
    error: Option<&'static std::ffi::CStr>,
    _owner: AllocationOwner,
}

pub(crate) fn funded_stream(
    dtype: DataType,
    array: FFI_ArrowArray,
    name_bytes: u128,
    width: usize,
    ledger: BudgetLedgerHandle,
    scope: &mut BudgetScope<'_>,
) -> Result<FFI_ArrowArrayStream> {
    let bytes = size_of::<StreamExport>() as u128 + name_bytes + width as u128 * 256;
    let charge = {
        let mut sink = scope.sink("Arrow stream export");
        sink.reserve(width, bytes)?
    };
    let owner = charge.publish_from_scope(scope, bytes)?;
    let schema_nodes = width + 1;
    let schema_bytes = schema_nodes as u128 * SCHEMA_NODE_BYTES
        + name_bytes
        + size_of::<SchemaRelease>() as u128;
    // Fund and transfer the first schema's debit directly into `StreamExport`
    // so `get_schema` cannot fail with ENOMEM on a shared ledger (`V-10`).
    let first_schema = {
        let reservation = scope
            .sink("Arrow stream schema")
            .reserve(schema_nodes, schema_bytes)?;
        reservation.publish_from_scope(scope, schema_bytes)?
    };
    let state = StreamExport {
        dtype,
        array: Some(array),
        ledger,
        first_schema: Some(first_schema),
        schema_bytes,
        schema_nodes,
        error: None,
        _owner: owner,
    };
    Ok(FFI_ArrowArrayStream {
        get_schema: Some(get_schema),
        get_next: Some(get_next),
        get_last_error: Some(get_last_error),
        release: Some(release_stream),
        private_data: Box::into_raw(Box::new(state)).cast(),
    })
}

unsafe extern "C" fn get_schema(
    stream: *mut FFI_ArrowArrayStream,
    out: *mut FFI_ArrowSchema,
) -> c_int {
    let Some(stream) = (unsafe { stream.as_mut() }) else { return 22 };
    if stream.private_data.is_null() || out.is_null() {
        return 22; // EINVAL
    }
    let state = unsafe { &mut *stream.private_data.cast::<StreamExport>() };
    if let Some(owner) = state.first_schema.take() {
        let Ok(schema) = FFI_ArrowSchema::try_from(&state.dtype) else {
            state.first_schema = Some(owner);
            state.error = Some(c"Arrow stream schema cannot be exported");
            return 22; // EINVAL
        };
        unsafe { out.write(attach_schema(schema, owner)) };
        state.error = None;
        return 0;
    }
    let mut budget = state.ledger.open_budget();
    let mut scope = budget.scope();
    let mut sink = scope.sink("Arrow stream schema");
    let Ok(reservation) = sink.reserve(state.schema_nodes, state.schema_bytes) else {
        state.error = Some(c"Arrow stream schema exceeds the export budget");
        return 12; // ENOMEM
    };
    let Ok(schema) = FFI_ArrowSchema::try_from(&state.dtype) else {
        state.error = Some(c"Arrow stream schema cannot be exported");
        return 22; // EINVAL
    };
    let Ok(owner) = reservation.into_owner(state.schema_bytes) else {
        state.error = Some(c"Arrow stream schema exceeds the export budget");
        return 12; // ENOMEM
    };
    drop(sink);
    scope.commit();
    unsafe { out.write(attach_schema(schema, owner)) };
    state.error = None;
    0
}

unsafe extern "C" fn get_next(
    stream: *mut FFI_ArrowArrayStream,
    out: *mut FFI_ArrowArray,
) -> c_int {
    let Some(stream) = (unsafe { stream.as_mut() }) else { return 22 };
    if stream.private_data.is_null() || out.is_null() {
        return 22; // EINVAL
    }
    let state = unsafe { &mut *stream.private_data.cast::<StreamExport>() };
    unsafe { out.write(state.array.take().unwrap_or_else(FFI_ArrowArray::empty)) };
    state.error = None;
    0
}

unsafe extern "C" fn get_last_error(stream: *mut FFI_ArrowArrayStream) -> *const c_char {
    let Some(stream) = (unsafe { stream.as_ref() }) else { return std::ptr::null() };
    if stream.private_data.is_null() {
        return std::ptr::null();
    }
    let state = unsafe { &*stream.private_data.cast::<StreamExport>() };
    state.error.map_or(std::ptr::null(), std::ffi::CStr::as_ptr)
}

unsafe extern "C" fn release_stream(stream: *mut FFI_ArrowArrayStream) {
    let Some(stream) = (unsafe { stream.as_mut() }) else { return };
    let context = stream.private_data;
    stream.release = None;
    stream.get_schema = None;
    stream.get_next = None;
    stream.get_last_error = None;
    stream.private_data = std::ptr::null_mut();
    if context.is_null() {
        return;
    }
    drop(unsafe { Box::from_raw(context.cast::<StreamExport>()) });
}

#[cfg(test)]
mod ffi_null_guard_tests {
    use super::*;

    #[test]
    fn release_array_and_schema_ignore_null_private_data() {
        let mut array = FFI_ArrowArray::empty();
        let raw_array = (&mut array as *mut FFI_ArrowArray).cast::<RawArray>();
        unsafe {
            release_array(std::ptr::null_mut());
            release_array(raw_array);
            assert!((*raw_array).release.is_none());
        }

        let mut schema = FFI_ArrowSchema::empty();
        let raw_schema = (&mut schema as *mut FFI_ArrowSchema).cast::<RawSchema>();
        unsafe {
            release_schema(std::ptr::null_mut());
            release_schema(raw_schema);
            assert!((*raw_schema).release.is_none());
        }
    }
}
