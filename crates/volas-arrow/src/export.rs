//! Arrow export plans repacked Boolean and validity bitmaps once per shared
//! column. Matching data buffers are published zero-copy, and C-Data / C-Stream
//! handles carry fallible AR7 [`KeepAlive`] / [`MemoryHold`] owners through
//! consumer release with strict payload-before-refund teardown ordering.

use std::ffi::{c_char, c_int, c_void};
use std::ptr::NonNull;

use arrow_array::ffi::{FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::types::{Float32Type, Float64Type, Int32Type, Int64Type, TimestampNanosecondType};
use arrow_array::{Array, BooleanArray, LargeStringArray, PrimitiveArray};
use arrow_buffer::{BooleanBuffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_data::ArrayData;
use arrow_schema::{DataType, Field, TimeUnit};
use volas_core::budget::{
    try_alloc_exact_string, try_alloc_exact_vec, try_box, try_push_exact_vec, KeepAlive, LeaseBag,
    MemoryBudget, MemoryHold, MemoryReservation, ReservationHashMap,
};
use volas_core::{
    Buffer, Column, ColumnIdentity, ColumnView, DType, Result, StrBuffer, Tz, Validity, VolasError,
};

use crate::arrow_error;
use crate::c_abi::{RawArray, RawSchema};

// Bounds the temporary ArrayData and custom Arrow buffer descriptors for the
// supported flat layouts (up to two value buffers plus validity).
const COLUMN_DATA_BYTES: u128 = 512;
const ARRAY_NODE_BYTES: u128 = 640;
const SCHEMA_NODE_BYTES: u128 = 256;

pub(crate) fn export_column(
    column: &Column,
    budget: &MemoryBudget,
) -> Result<(FFI_ArrowArray, FFI_ArrowSchema)> {
    let mut res = budget.try_reserve(COLUMN_DATA_BYTES, "Arrow column export")?;
    let mut keepalives = try_alloc_exact_vec::<KeepAlive>(3, &mut res, "Arrow export keepalives")?;
    let field = Field::new("", arrow_type(column.dtype()), true);
    let schema = funded_schema(&field, &mut res)?;
    let data = ColumnExport::new(column, &mut res, &mut keepalives).into_data(column)?;
    let array = funded_array(&data, keepalives, &mut res)?;
    drop(data);
    drop(res);
    Ok((array, schema))
}

#[cfg(test)]
pub(crate) fn column_to_arrow(column: &Column) -> Result<arrow_array::ArrayRef> {
    let budget = MemoryBudget::try_tracked()?;
    let (array, schema) = export_column(column, &budget)?;
    // SAFETY: `export_column` just produced a valid, live C-Data pair.
    let data = unsafe { arrow_array::ffi::from_ffi(array, &schema) }.map_err(arrow_error)?;
    Ok(arrow_array::make_array(data))
}

pub(crate) fn export_stream(
    names: &[String],
    columns: &[Column],
    height: usize,
    budget: &MemoryBudget,
) -> Result<FFI_ArrowArrayStream> {
    volas_core::admit_rows(height)?;
    if let Some(column) = columns.iter().find(|column| column.len() != height) {
        return Err(VolasError::Shape(format!(
            "Arrow stream column has {} rows, expected {height}",
            column.len()
        )));
    }
    let width = names.len();
    let name_bytes: u128 = names.iter().map(|name| name.len() as u128).sum();
    let mut seen = if width > 1 {
        Some(ReservationHashMap::<ColumnIdentity, usize>::try_with_capacity(
            width,
            budget,
            "Arrow export identities",
        )?)
    } else {
        None
    };
    let mut res = budget.try_reserve(
        (width as u128).max(1).saturating_mul(COLUMN_DATA_BYTES),
        "Arrow stream export",
    )?;
    let mut fields = try_alloc_exact_vec::<Field>(width, &mut res, "Arrow stream export")?;
    let mut data = try_alloc_exact_vec::<ArrayData>(width, &mut res, "Arrow stream export")?;
    let mut keepalives =
        try_alloc_exact_vec::<KeepAlive>(width.saturating_mul(3), &mut res, "Arrow export keepalives")?;
    for (i, (name, column)) in names.iter().zip(columns).enumerate() {
        let array = match seen
            .as_ref()
            .and_then(|map| map.get(&column.storage_identity()))
            .copied()
        {
            Some(first) => data[first].clone(),
            None => {
                let array = ColumnExport::new(column, &mut res, &mut keepalives).into_data(column)?;
                if let Some(map) = &mut seen {
                    map.try_insert(column.storage_identity(), i)?;
                }
                array
            }
        };
        let mut field_name =
            try_alloc_exact_string(name.len(), &mut res, "Arrow field name bytes")?;
        field_name.push_str(name);
        fields.push(Field::new(field_name, array.data_type().clone(), true));
        data.push(array);
    }
    drop(seen);
    let dtype = DataType::Struct(fields.into());
    let batch = ArrayData::builder(dtype.clone())
        .len(height)
        .child_data(data)
        .build()
        .map_err(arrow_error)?;
    let array = funded_array(&batch, keepalives, &mut res)?;
    drop(batch);
    let stream = funded_stream(dtype, array, name_bytes, width, budget.clone(), &mut res)?;
    drop(res);
    Ok(stream)
}

struct ColumnExport<'a> {
    res: &'a mut MemoryReservation,
    keepalives: &'a mut Vec<KeepAlive>,
    len: usize,
}

impl<'a> ColumnExport<'a> {
    fn new(
        column: &Column,
        res: &'a mut MemoryReservation,
        keepalives: &'a mut Vec<KeepAlive>,
    ) -> Self {
        Self {
            res,
            keepalives,
            len: column.len(),
        }
    }

    fn into_data(mut self, col: &Column) -> Result<ArrayData> {
        Ok(match col.view() {
            ColumnView::F64(v, val) => {
                let values = self.scalar(v)?;
                PrimitiveArray::<Float64Type>::new(values, self.validity(val)?).into_data()
            }
            ColumnView::F32(v, val) => {
                let values = self.scalar(v)?;
                PrimitiveArray::<Float32Type>::new(values, self.validity(val)?).into_data()
            }
            ColumnView::I64(v, val) => {
                let values = self.scalar(v)?;
                PrimitiveArray::<Int64Type>::new(values, self.validity(val)?).into_data()
            }
            ColumnView::I32(v, val) => {
                let values = self.scalar(v)?;
                PrimitiveArray::<Int32Type>::new(values, self.validity(val)?).into_data()
            }
            ColumnView::Bool(v, val) => {
                let bits = self.bitmap(|i| val.is_valid(i) && v[i])?;
                BooleanArray::new(bits, self.validity(val)?).into_data()
            }
            ColumnView::Str(v, val) => self.text(v, val)?.into_data(),
            ColumnView::Datetime(v, val) => {
                let values = self.scalar(v)?;
                PrimitiveArray::<TimestampNanosecondType>::new(values, self.validity(val)?)
                    .with_timezone(Tz::DATETIME_COLUMN.name())
                    .into_data()
            }
        })
    }

    fn push_buffer_keepalive<T: volas_core::Element + Send + Sync + 'static>(
        &mut self,
        buf: &Buffer<T>,
    ) -> Result<()> {
        let ka = buf.try_keepalive()?;
        if !ka.is_empty() {
            try_push_exact_vec(self.keepalives, ka, self.res, "Arrow export keepalives")?;
        }
        Ok(())
    }

    fn scalar<T: arrow_buffer::ArrowNativeType + volas_core::Element + Send + Sync + 'static>(
        &mut self,
        v: &Buffer<T>,
    ) -> Result<ScalarBuffer<T>> {
        self.push_buffer_keepalive(v)?;
        let bytes = std::mem::size_of_val(v.as_slice());
        let ptr = NonNull::new(v.as_ptr() as *mut u8).unwrap_or(NonNull::dangling());
        // SAFETY: `v`'s keepalive (retaining backing owner + leases) is held in
        // `self.keepalives`, which transfers into `ArrayRelease` and outlives the view.
        let buf = unsafe { crate::arrow_buffer_view(ptr, bytes) };
        Ok(ScalarBuffer::new(buf, 0, v.len()))
    }

    fn text(&mut self, values: &StrBuffer, validity: &Validity) -> Result<LargeStringArray> {
        let (offsets, data) = values.buffers();
        let off_buf = self.scalar(offsets)?;
        self.push_buffer_keepalive(data)?;
        let data_bytes = std::mem::size_of_val(data.as_slice());
        let data_ptr = NonNull::new(data.as_ptr() as *mut u8).unwrap_or(NonNull::dangling());
        // SAFETY: `data`'s keepalive is held in `self.keepalives` through C-Data release.
        let data_buf = unsafe { crate::arrow_buffer_view(data_ptr, data_bytes) };
        let nulls = self.validity(validity)?;
        // SAFETY: StrBuffer owns monotonic, in-bounds offsets and valid UTF-8.
        let offsets = unsafe { OffsetBuffer::new_unchecked(off_buf) };
        Ok(unsafe { LargeStringArray::new_unchecked(offsets, data_buf, nulls) })
    }

    fn validity(&mut self, validity: &Validity) -> Result<Option<NullBuffer>> {
        if !validity.has_nulls() {
            return Ok(None);
        }
        let bits = if let Some(words) = borrowed_validity(validity) {
            let ka = validity.try_keepalive()?;
            if !ka.is_empty() {
                try_push_exact_vec(self.keepalives, ka, self.res, "Arrow export keepalives")?;
            }
            let bytes = std::mem::size_of_val(words.as_slice());
            let ptr = NonNull::new(words.as_ptr() as *mut u8).unwrap_or(NonNull::dangling());
            // SAFETY: `validity`'s keepalive retains `words` and its serving leases through release.
            BooleanBuffer::new(unsafe { crate::arrow_buffer_view(ptr, bytes) }, 0, self.len)
        } else {
            self.bitmap(|i| validity.is_valid(i))?
        };
        // SAFETY: both layouts expose the same validity bits over this column.
        Ok(Some(unsafe { NullBuffer::new_unchecked(bits, validity.null_count()) }))
    }

    fn bitmap(&mut self, mut bit: impl FnMut(usize) -> bool) -> Result<BooleanBuffer> {
        let len = self.len;
        let count = len.div_ceil(64);
        let mut words = try_alloc_exact_vec::<u64>(count, self.res, "Arrow export bitmap")?;
        for start in (0..len).step_by(64) {
            let mut packed = 0u64;
            for offset in 0..(len - start).min(64) {
                packed |= u64::from(bit(start + offset)) << offset;
            }
            words.push(packed.to_le());
        }
        let bm_bytes = (words.capacity() as u128)
            .saturating_mul(size_of::<u64>() as u128)
            .min(u64::MAX as u128) as u64;
        let pointer = NonNull::new(words.as_ptr() as *mut u8).unwrap_or(NonNull::dangling());
        if bm_bytes > 0 {
            let bm_res = match self.res.carve_retained(bm_bytes, "Arrow export bitmap") {
                Ok(r) => r,
                Err(err) => {
                    drop(words);
                    self.res.shrink(bm_bytes);
                    return Err(err);
                }
            };
            let ka = KeepAlive::try_from_reservation(
                words,
                bm_res,
                LeaseBag::empty(),
                "Arrow export bitmap",
            )?;
            try_push_exact_vec(self.keepalives, ka, self.res, "Arrow export keepalives")?;
        }
        // SAFETY: `ka` owns `words` inside `self.keepalives` and outlives this view.
        let bytes = unsafe { crate::arrow_buffer_view(pointer, count * size_of::<u64>()) };
        Ok(BooleanBuffer::new(bytes, 0, len))
    }
}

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

pub(crate) fn funded_array(
    data: &ArrayData,
    keepalives: Vec<KeepAlive>,
    res: &mut MemoryReservation,
) -> Result<FFI_ArrowArray> {
    let nodes = 1 + data.child_data().len();
    let node_bytes = (nodes as u128)
        .saturating_mul(ARRAY_NODE_BYTES)
        .saturating_add(size_of::<ArrayRelease>() as u128);
    res.try_grow(node_bytes, "Arrow C array")?;
    let ka_vec_bytes = (keepalives.capacity() as u128)
        .saturating_mul(size_of::<KeepAlive>() as u128);
    let carve_bytes = node_bytes
        .saturating_add(ka_vec_bytes)
        .min(u64::MAX as u128) as u64;
    let array_res = match res.carve_retained(carve_bytes, "Arrow C array") {
        Ok(r) => r,
        Err(err) => {
            drop(keepalives);
            res.shrink(carve_bytes);
            return Err(err);
        }
    };
    let release_ka = KeepAlive::try_from_reservation(
        keepalives,
        array_res,
        LeaseBag::empty(),
        "Arrow C array keepalive",
    )?;
    let mut boxed = try_box(
        ArrayRelease {
            release: None,
            private_data: std::ptr::null_mut(),
            _keepalive: release_ka,
        },
        "Arrow C array release",
    )?;
    let mut array = FFI_ArrowArray::new(data);
    // SAFETY: RawArray is the same repr(C) struct. Save the original callback
    // and its context before installing our wrapper infallibly.
    unsafe {
        let raw = &mut *(&mut array as *mut FFI_ArrowArray).cast::<RawArray>();
        boxed.release = raw.release;
        boxed.private_data = raw.private_data;
        raw.private_data = Box::into_raw(boxed).cast();
        raw.release = Some(release_array);
    }
    Ok(array)
}

struct ArrayRelease {
    release: Option<unsafe extern "C" fn(*mut RawArray)>,
    private_data: *mut c_void,
    _keepalive: KeepAlive,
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
    // Run Arrow's inner release strictly BEFORE dropping `owner._keepalive`
    // (which frees packed bitmaps & backing owners before refunding debits).
    if let Some(release) = owner.release {
        unsafe { release(raw) };
    }
    drop(owner);
}

struct SchemaRelease {
    release: Option<unsafe extern "C" fn(*mut RawSchema)>,
    private_data: *mut c_void,
    _hold: MemoryHold,
}

pub(crate) fn funded_schema(
    field: &Field,
    res: &mut MemoryReservation,
) -> Result<FFI_ArrowSchema> {
    let bytes = SCHEMA_NODE_BYTES + field.name().len() as u128 + size_of::<SchemaRelease>() as u128;
    res.try_grow(bytes, "Arrow C schema")?;
    let hold = res
        .carve_retained(bytes.min(u64::MAX as u128) as u64, "Arrow C schema")?
        .into_hold()?;
    let boxed = try_box(
        SchemaRelease {
            release: None,
            private_data: std::ptr::null_mut(),
            _hold: hold,
        },
        "Arrow C schema release",
    )?;
    let schema = FFI_ArrowSchema::try_from(field).map_err(arrow_error)?;
    Ok(attach_schema_boxed(schema, boxed))
}

fn attach_schema_boxed(
    mut schema: FFI_ArrowSchema,
    mut boxed: Box<SchemaRelease>,
) -> FFI_ArrowSchema {
    // SAFETY: RawSchema mirrors the FFI schema layout. The wrapper restores both
    // original callback fields before releasing the Arrow schema.
    unsafe {
        let raw = &mut *(&mut schema as *mut FFI_ArrowSchema).cast::<RawSchema>();
        boxed.release = raw.release;
        boxed.private_data = raw.private_data;
        raw.private_data = Box::into_raw(boxed).cast();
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
    drop(owner);
}

struct StreamExport {
    // Field order is load-bearing (AR7 §5.2): `array`, `dtype`, and `first_schema`
    // drop and release Arrow allocations strictly BEFORE `_hold` refunds.
    array: Option<FFI_ArrowArray>,
    dtype: DataType,
    first_schema: Option<Box<SchemaRelease>>,
    budget: MemoryBudget,
    schema_bytes: u128,
    error: Option<&'static std::ffi::CStr>,
    _hold: MemoryHold,
}

pub(crate) fn funded_stream(
    dtype: DataType,
    array: FFI_ArrowArray,
    name_bytes: u128,
    width: usize,
    budget: MemoryBudget,
    res: &mut MemoryReservation,
) -> Result<FFI_ArrowArrayStream> {
    let stream_bytes = size_of::<StreamExport>() as u128 + name_bytes + width as u128 * 256;
    res.try_grow(stream_bytes, "Arrow stream export")?;
    let hold = res
        .carve_retained(stream_bytes.min(u64::MAX as u128) as u64, "Arrow stream export")?
        .into_hold()?;
    let schema_nodes = width + 1;
    let schema_bytes = schema_nodes as u128 * SCHEMA_NODE_BYTES
        + name_bytes
        + size_of::<SchemaRelease>() as u128;
    // Pre-fund and pre-box the first schema's release context so `get_schema`
    // cannot fail with ENOMEM on a shared ledger (`V-10`).
    res.try_grow(schema_bytes, "Arrow stream schema")?;
    let first_hold = res
        .carve_retained(schema_bytes.min(u64::MAX as u128) as u64, "Arrow stream schema")?
        .into_hold()?;
    let first_schema = try_box(
        SchemaRelease {
            release: None,
            private_data: std::ptr::null_mut(),
            _hold: first_hold,
        },
        "Arrow stream schema release",
    )?;
    let state = try_box(
        StreamExport {
            array: Some(array),
            dtype,
            first_schema: Some(first_schema),
            budget,
            schema_bytes,
            error: None,
            _hold: hold,
        },
        "Arrow stream export",
    )?;
    Ok(FFI_ArrowArrayStream {
        get_schema: Some(get_schema),
        get_next: Some(get_next),
        get_last_error: Some(get_last_error),
        release: Some(release_stream),
        private_data: Box::into_raw(state).cast(),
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
    if let Some(boxed) = state.first_schema.take() {
        let Ok(schema) = FFI_ArrowSchema::try_from(&state.dtype) else {
            state.first_schema = Some(boxed);
            state.error = Some(c"Arrow stream schema cannot be exported");
            return 22; // EINVAL
        };
        unsafe { out.write(attach_schema_boxed(schema, boxed)) };
        state.error = None;
        return 0;
    }
    let Ok(reservation) = state.budget.try_reserve(state.schema_bytes, "Arrow stream schema") else {
        state.error = Some(c"Arrow stream schema exceeds the export budget");
        return 12; // ENOMEM
    };
    let Ok(hold) = reservation.into_hold() else {
        state.error = Some(c"Arrow stream schema exceeds the export budget");
        return 12; // ENOMEM
    };
    let Ok(boxed) = try_box(
        SchemaRelease {
            release: None,
            private_data: std::ptr::null_mut(),
            _hold: hold,
        },
        "Arrow stream schema release",
    ) else {
        state.error = Some(c"Arrow stream schema exceeds the export budget");
        return 12; // ENOMEM
    };
    let Ok(schema) = FFI_ArrowSchema::try_from(&state.dtype) else {
        state.error = Some(c"Arrow stream schema cannot be exported");
        return 22; // EINVAL
    };
    unsafe { out.write(attach_schema_boxed(schema, boxed)) };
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
