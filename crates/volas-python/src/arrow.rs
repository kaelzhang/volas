//! The Arrow PyCapsule interface (`__arrow_c_array__` / `__arrow_c_schema__`) and
//! `from_arrow` / `to_arrow`. All conversion lives in `volas-arrow`; this module only
//! moves the C-Data structs in and out of PyCapsules and hands them across.

use std::ffi::{c_void, CStr};

use pyo3::exceptions::PyValueError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyCapsuleMethods, PyTuple};
use volas_arrow::{
    column_from_c_capsules_with_copy, column_to_c_data, column_to_c_schema, frame_from_c_stream_with_copy,
    frame_to_c_stream,
};
use volas_core::Column;

const ARRAY_NAME: &CStr = c"arrow_array";
const SCHEMA_NAME: &CStr = c"arrow_schema";
const STREAM_NAME: &CStr = c"arrow_array_stream";

fn arrow_err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(format!("Arrow C-Data interface error: {e}"))
}

fn capsule<'py, T: Send + 'static>(
    py: Python<'py>,
    value: T,
    name: &CStr,
) -> PyResult<Bound<'py, PyCapsule>> {
    PyCapsule::new(py, value, Some(name.to_owned()))
}

/// `__arrow_c_schema__`: a lone `arrow_schema` capsule describing the column's dtype.
pub(crate) fn column_c_schema<'py>(
    py: Python<'py>,
    col: &Column,
) -> PyResult<Bound<'py, PyCapsule>> {
    capsule(py, column_to_c_schema(col).map_err(arrow_err)?, SCHEMA_NAME)
}

/// `__arrow_c_array__`: the `(schema, array)` capsule pair. Data is shared zero-copy;
/// each capsule's destructor releases its struct if the consumer never takes it.
pub(crate) fn column_c_array<'py>(
    py: Python<'py>,
    col: &Column,
) -> PyResult<Bound<'py, PyTuple>> {
    let (array, schema) = column_to_c_data(col).map_err(arrow_err)?;
    let schema_cap = capsule(py, schema, SCHEMA_NAME)?;
    let array_cap = capsule(py, array, ARRAY_NAME)?;
    PyTuple::new(py, [schema_cap.into_any(), array_cap.into_any()])
}

/// Build a `Column` from any object exposing the `__arrow_c_array__` protocol
/// (a pyarrow `Array`, a polars `Series`, …) — the import half of `from_arrow`.
pub(crate) fn column_from_arrow_obj(obj: &Bound<'_, PyAny>, copy: bool) -> PyResult<Column> {
    let pair = obj.call_method0("__arrow_c_array__")?;
    let (schema_cap, array_cap) = pair.extract::<(Bound<'_, PyCapsule>, Bound<'_, PyCapsule>)>()?;
    let schema_ptr = capsule_pointer(&schema_cap, SCHEMA_NAME)?;
    let array_ptr = capsule_pointer(&array_cap, ARRAY_NAME)?;
    // SAFETY: the capsules are a valid, not-yet-consumed C-Data pair (their names were
    // checked); `schema_cap` / `array_cap` stay alive across the call below.
    let col = unsafe { column_from_c_capsules_with_copy(array_ptr, schema_ptr, copy) }.map_err(arrow_err)?;
    drop((schema_cap, array_cap));
    Ok(col)
}

/// `__arrow_c_stream__`: one `arrow_array_stream` capsule yielding the frame as a
/// single `RecordBatch` (every column shared zero-copy).
pub(crate) fn frame_c_stream<'py>(
    py: Python<'py>,
    names: &[String],
    cols: &[Column],
    height: usize,
) -> PyResult<Bound<'py, PyCapsule>> {
    capsule(py, frame_to_c_stream(names, cols, height).map_err(arrow_err)?, STREAM_NAME)
}

/// `(names, columns, height)` from any object exposing `__arrow_c_stream__` (a pyarrow
/// `Table` / `RecordBatchReader`, a polars `DataFrame`, …) — the import half of the
/// frame `from_arrow`.
pub(crate) fn frame_from_arrow_obj(obj: &Bound<'_, PyAny>, copy: bool) -> PyResult<(Vec<String>, Vec<Column>, usize)> {
    let cap = obj
        .call_method0("__arrow_c_stream__")?
        .extract::<Bound<'_, PyCapsule>>()?;
    let ptr = capsule_pointer(&cap, STREAM_NAME)?;
    // SAFETY: a valid, not-yet-consumed `arrow_array_stream` capsule (name checked);
    // `cap` stays alive across the call.
    let out = unsafe { frame_from_c_stream_with_copy(ptr, copy) }.map_err(arrow_err)?;
    drop(cap);
    Ok(out)
}

/// CPython checks the expected name as it retrieves the payload. Reading the
/// capsule's name separately is needed only to retain the error detail.
fn capsule_pointer(cap: &Bound<'_, PyCapsule>, expected: &CStr) -> PyResult<*mut c_void> {
    // SAFETY: the bound capsule and the static C string stay live across the call.
    let ptr = unsafe { ffi::PyCapsule_GetPointer(cap.as_ptr(), expected.as_ptr()) };
    if !ptr.is_null() {
        return Ok(ptr);
    }
    let error = PyErr::fetch(cap.py());
    let actual = cap.name()?;
    if actual == Some(expected) {
        return Err(error);
    }
    let expected = expected.to_string_lossy();
    Err(PyValueError::new_err(format!("expected an Arrow '{expected}' capsule, got {actual:?}")))
}
