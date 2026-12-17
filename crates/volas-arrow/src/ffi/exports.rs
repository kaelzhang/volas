//! Budgeted ownership of the Arrow C Data and Stream exports.

use std::ffi::{c_char, c_int, c_void};

use arrow_data::ArrayData;
use arrow_schema::{DataType, Field};
use volas_core::materialization::{AdmittedWorkspace, AllocationOwner, BudgetScope};
use volas_core::Result;

use super::{FFI_ArrowArray, FFI_ArrowSchema, RawArray, RawSchema};
use crate::{arrow_error, FFI_ArrowArrayStream};

// These bounds cover Arrow's boxes, pointer directories and format strings
// for the flat Volas dtypes and the stream's single struct envelope. Field name
// bytes are additional. A built array has offset-zero validity, so Arrow's
// C Data constructor does not allocate another bitmap.
const ARRAY_NODE_BYTES: u128 = 640;
const SCHEMA_NODE_BYTES: u128 = 256;

pub(crate) fn funded_array(data: &ArrayData, scope: &mut BudgetScope<'_>) -> Result<FFI_ArrowArray> {
    let nodes = 1 + data.child_data().len();
    let bytes = nodes as u128 * ARRAY_NODE_BYTES + size_of::<ArrayRelease>() as u128;
    let owner = scope.workspace("Arrow C array").reserve(nodes, bytes)?.publish_from_scope(scope, bytes)?;
    let mut array = FFI_ArrowArray::new(data);
    // SAFETY: RawArray is the same repr(C) struct. Save the original callback
    // and its context before installing the callback that also drops the debit.
    unsafe {
        let raw = &mut *(&mut array as *mut FFI_ArrowArray).cast::<RawArray>();
        raw.private_data = Box::into_raw(Box::new(ArrayRelease {
            release: raw.release,
            private_data: raw.private_data,
            _owner: owner,
        })).cast();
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
    let reservation = scope.workspace("Arrow C schema").reserve(1, bytes)?;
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
        })).cast();
        raw.release = Some(release_schema);
    }
    schema
}

unsafe extern "C" fn release_schema(raw: *mut RawSchema) {
    let Some(raw) = (unsafe { raw.as_mut() }) else { return };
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
    workspace: AdmittedWorkspace,
    schema_bytes: u128,
    schema_nodes: usize,
    error: Option<&'static std::ffi::CStr>,
    _owner: AllocationOwner,
}

pub(crate) fn funded_stream(
    dtype: DataType, array: FFI_ArrowArray, name_bytes: u128, width: usize,
    scope: &mut BudgetScope<'_>,
) -> Result<FFI_ArrowArrayStream> {
    let bytes = size_of::<StreamExport>() as u128 + name_bytes + width as u128 * 256;
    let workspace = scope.workspace("Arrow stream export");
    let owner = workspace.reserve(width, bytes)?.publish_from_scope(scope, bytes)?;
    let schema_nodes = width + 1;
    let schema_bytes = schema_nodes as u128 * SCHEMA_NODE_BYTES
        + name_bytes + size_of::<SchemaRelease>() as u128;
    // Ensure at least one schema fits while the array and stream are live.
    // Each callback funds its own returned schema, which the consumer can retain.
    let workspace = workspace.with_role("Arrow stream schema");
    let _first_schema = workspace.reserve(schema_nodes, schema_bytes)?;
    let state = StreamExport {
        dtype, array: Some(array), workspace, schema_bytes, schema_nodes, error: None, _owner: owner,
    };
    Ok(FFI_ArrowArrayStream {
        get_schema: Some(get_schema), get_next: Some(get_next), get_last_error: Some(get_last_error),
        release: Some(release_stream), private_data: Box::into_raw(Box::new(state)).cast(),
    })
}

// The C Stream ABI serializes access to these callbacks and supplies live output
// slots. Schema calls may return independently owned results before or after EOF.
unsafe extern "C" fn get_schema(stream: *mut FFI_ArrowArrayStream, out: *mut FFI_ArrowSchema) -> c_int {
    let state = unsafe { &mut *(*stream).private_data.cast::<StreamExport>() };
    let Ok(reservation) = state.workspace.reserve(state.schema_nodes, state.schema_bytes) else {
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
    unsafe { out.write(attach_schema(schema, owner)) };
    state.error = None;
    0
}

unsafe extern "C" fn get_next(stream: *mut FFI_ArrowArrayStream, out: *mut FFI_ArrowArray) -> c_int {
    let state = unsafe { &mut *(*stream).private_data.cast::<StreamExport>() };
    unsafe { out.write(state.array.take().unwrap_or_else(FFI_ArrowArray::empty)) };
    state.error = None;
    0
}

unsafe extern "C" fn get_last_error(stream: *mut FFI_ArrowArrayStream) -> *const c_char {
    let state = unsafe { &*(*stream).private_data.cast::<StreamExport>() };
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
    drop(unsafe { Box::from_raw(context.cast::<StreamExport>()) });
}
