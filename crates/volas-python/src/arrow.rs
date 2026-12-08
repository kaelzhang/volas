//! The Arrow PyCapsule interface (`__arrow_c_array__` / `__arrow_c_schema__`) and
//! `from_arrow` / `to_arrow`. All conversion lives in `volas-arrow`; this module only
//! moves the C-Data structs in and out of PyCapsules and hands them across.

use std::ffi::{c_void, CStr};

use pyo3::exceptions::{PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyCapsuleMethods, PyDict, PyTuple};
use volas_arrow::{
    check_column_request, check_frame_request, column_from_c_capsules_with, column_to_c_data, column_to_c_schema, frame_from_c_stream_with,
    frame_to_c_stream, ArrowError, ArrowInput, ImportOptions,
};
use volas_core::{BufferKind, Column, DType, FloatNaNMode, ValiditySpec};

use crate::frame_input::ColumnBudget;
use crate::materializes::Materializes;

const ARRAY_NAME: &CStr = c"arrow_array";
const SCHEMA_NAME: &CStr = c"arrow_schema";
const STREAM_NAME: &CStr = c"arrow_array_stream";

/// `from_arrow`'s `max_bytes`: a byte count by Python's integer protocol (an `int`, a
/// NumPy integer, any `__index__` object — whose own error propagates), never a bool or
/// a masked NumPy scalar, and at least 0. A count past `u64` is past the host's
/// physical memory as well, so like every count above that memory it lowers nothing.
pub(crate) struct MaxBytes(pub(crate) u64);

impl<'py> FromPyObject<'_, 'py> for MaxBytes {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let integer = crate::convert::integer_argument(&ob, "max_bytes")?;
        match crate::array_like::py_int_range(&integer) {
            crate::array_like::PyIntRange::Exact(v) if v >= 0 => Ok(MaxBytes(v as u64)),
            crate::array_like::PyIntRange::AboveMax => {
                Ok(MaxBytes(integer.extract::<u64>().unwrap_or(u64::MAX)))
            }
            crate::array_like::PyIntRange::BelowMin | crate::array_like::PyIntRange::Exact(_) => {
                Err(PyValueError::new_err(format!("max_bytes must be at least 0, got {integer}")))
            }
        }
    }
}

pub(crate) fn arrow_err(error: ArrowError) -> PyErr {
    match error {
        ArrowError::ExternalError(error) => match error.downcast::<volas_core::VolasError>() {
            Ok(error) => crate::pyerr(*error),
            Err(error) => PyValueError::new_err(format!("Arrow C-Data interface error: {error}")),
        },
        ArrowError::MemoryError(message) => PyMemoryError::new_err(message),
        ArrowError::NotYetImplemented(message) => PyTypeError::new_err(message),
        other => PyValueError::new_err(format!("Arrow C-Data interface error: {other}")),
    }
}

/// `__arrow_c_schema__`: a lone `arrow_schema` capsule describing the column's dtype.
pub(crate) fn column_c_schema<'py>(
    py: Python<'py>,
    col: &Column,
) -> PyResult<Bound<'py, PyCapsule>> {
    PyCapsule::new_with_value(py, column_to_c_schema(col).map_err(arrow_err)?, SCHEMA_NAME)
}

/// `__arrow_c_array__`: the `(schema, array)` capsule pair. Data is shared zero-copy;
/// each capsule's destructor releases its struct if the consumer never takes it. A
/// `requested` schema the column's values are compatible with is served by the native
/// type (best-effort); an incompatible one raises (`volas_arrow::check_column_request`).
pub(crate) fn column_c_array<'py>(
    py: Python<'py>,
    col: &Column,
    requested: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    if let Some(requested) = requested {
        // SAFETY: a named `arrow_schema` capsule's payload, alive across the call;
        // the check only reads it.
        unsafe { check_column_request(requested_schema(requested)?, col.dtype()) }.map_err(arrow_err)?;
    }
    let (array, schema) = column_to_c_data(col).map_err(arrow_err)?;
    let schema_cap = PyCapsule::new_with_value(py, schema, SCHEMA_NAME)?;
    let array_cap = PyCapsule::new_with_value(py, array, ARRAY_NAME)?;
    PyTuple::new(py, [schema_cap.into_any(), array_cap.into_any()])
}

#[pyclass(frozen)]
struct ArrowColumn {
    column: Column,
}

#[pymethods]
impl ArrowColumn {
    #[pyo3(signature = (requested_schema = None))]
    fn __arrow_c_array__<'py>(
        &self, py: Python<'py>, requested_schema: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        column_c_array(py, &self.column, requested_schema)
    }
}

pub(crate) fn column_to_pyarrow<'py>(py: Python<'py>, column: &Column) -> PyResult<Bound<'py, PyAny>> {
    let source = Bound::new(py, ArrowColumn { column: column.clone() })?;
    py.import("pyarrow")?.call_method1("array", (source,))
}

/// Build a `Column` from any object exposing the `__arrow_c_array__` protocol
/// (a pyarrow `Array`, a polars `Series`, …) — the import half of `from_arrow`.
pub(crate) fn column_from_arrow_obj(obj: &Bound<'_, PyAny>, options: ImportOptions) -> PyResult<Column> {
    if let Some(method) = obj.getattr_opt("__arrow_c_array__")? {
        return column_from_arrow_method(&method, options);
    }
    // Supplying a ChunkedArray as a table column only creates metadata.
    // The stream importer budgets and materializes all its batches together.
    if let Some(pa) = chunked_array_module(obj)? {
        let fields = PyDict::new(obj.py());
        fields.set_item("values", obj)?;
        let table = pa.call_method1("table", (fields,))?;
        let (_, mut columns, _) = frame_from_arrow_obj(&table, options)?;
        return columns.pop().ok_or_else(|| PyTypeError::new_err("expected one Arrow column"));
    }
    Err(PyTypeError::new_err("expected an object with __arrow_c_array__ or a pyarrow.ChunkedArray"))
}

pub(crate) fn chunked_array_module<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyModule>>> {
    let Some(pa) = crate::array_like::loaded_module(obj.py(), "pyarrow")? else { return Ok(None); };
    Ok(obj.is_instance(&pa.getattr("ChunkedArray")?)?.then_some(pa))
}

/// Price the owned column and the largest chunk's alignment workspace before
/// the frame starts building. Text payload is priced by the same reader as the
/// import, including repeated dictionary values and sliced offsets.
pub(crate) fn owned_column_budget(obj: &Bound<'_, PyAny>, mode: FloatNaNMode) -> PyResult<ColumnBudget> {
    let rows = obj.len()?;
    let arrow_type = obj.getattr("type")?;
    let materializes = arrow_materializes(&arrow_type)?;
    let options = ImportOptions { copy: true, max_bytes: None, nan_to_na: mode };
    if let Some(method) = obj.getattr_opt("__arrow_c_array__")? {
        let input = arrow_input(&method)?;
        if input.rows() != rows {
            return Err(PyValueError::new_err("Arrow array length differs from its capsule"));
        }
        let (peak, retained) = input.import_bytes(options).map_err(arrow_err)?;
        return Ok(ColumnBudget::owned(rows, peak, retained, materializes));
    }

    let chunks = obj.getattr("num_chunks")?.extract::<usize>()?;
    let dtype = materializes.dtype();
    let dictionary_text = dtype == Some(DType::Utf8) && obj.py().import("pyarrow")?.getattr("types")?
        .call_method1("is_dictionary", (&arrow_type,))?.is_truthy()?;
    let dense_bytes = |dtype, rows| match dtype {
        DType::Utf8 => BufferKind::StrColumn {
            rows, spare_rows: 0, payload_bytes: 0, spare_bytes: 0, validity: ValiditySpec::None,
        }.bytes(),
        dtype => crate::pandas_buffers::fixed_bytes(dtype, rows, false),
    };
    let mut payload = 0_u128;
    let mut scratch = 0;
    let mut nullable = false;
    for i in 0..chunks {
        let chunk = obj.call_method1("chunk", (i,))?;
        if chunk.len()? == 0 {
            continue;
        }
        let input = arrow_input(&chunk.getattr("__arrow_c_array__")?)?;
        let (peak, retained) = input.import_bytes(options).map_err(arrow_err)?;
        scratch = scratch.max(peak.saturating_sub(retained));
        let extra = dtype.map_or(retained, |dtype| retained.saturating_sub(dense_bytes(dtype, input.rows())));
        match dtype {
            Some(DType::Utf8) if !dictionary_text => {
                let has_nulls = chunk.getattr("null_count")?.extract::<usize>()? != 0;
                let chunk_mask = if has_nulls { ValiditySpec::Bitmap { rows: input.rows() }.bytes() } else { 0 };
                payload = payload.saturating_add(extra.saturating_sub(chunk_mask));
                nullable |= has_nulls;
            }
            Some(DType::Utf8) | None => {
                // Dictionary keys can refer to null values even if the key bitmap
                // is dense. Keep any per-chunk validity in the upper bound.
                payload = payload.saturating_add(extra);
                nullable = true;
            }
            Some(_) => nullable |= extra != 0,
        }
    }
    let values = dtype.map_or(0, |dtype| dense_bytes(dtype, rows));
    let mask = if nullable { ValiditySpec::Bitmap { rows }.bytes() } else { 0 };
    let retained = values.saturating_add(payload).saturating_add(mask);
    Ok(ColumnBudget::owned(rows, retained.saturating_add(scratch), retained, materializes))
}

pub(crate) fn arrow_materializes(dtype: &Bound<'_, PyAny>) -> PyResult<Materializes> {
    let mut dtype = dtype.clone();
    let types = dtype.py().import("pyarrow")?.getattr("types")?;
    while types.call_method1("is_dictionary", (&dtype,))?.is_truthy()? {
        dtype = dtype.getattr("value_type")?;
    }
    for (predicate, output) in [
        ("is_timestamp", DType::Datetime), ("is_date", DType::Datetime),
        ("is_boolean", DType::Bool), ("is_int32", DType::I32), ("is_integer", DType::I64),
        ("is_float32", DType::F32), ("is_float64", DType::F64), ("is_decimal", DType::F64),
        ("is_null", DType::F64), ("is_string", DType::Utf8), ("is_large_string", DType::Utf8),
    ] {
        if types.call_method1(predicate, (&dtype,))?.is_truthy()? {
            return Ok(Materializes::To(output));
        }
    }
    if dtype.str()?.to_str()? == "string_view" {
        return Ok(Materializes::To(DType::Utf8));
    }
    Ok(Materializes::Undecided)
}

pub(crate) fn column_from_arrow_method(method: &Bound<'_, PyAny>, options: ImportOptions) -> PyResult<Column> {
    with_capsules(method, |array, schema| {
        // SAFETY: as `with_capsules` passes them.
        unsafe { column_from_c_capsules_with(array, schema, options) }
    })
}

/// The Arrow array the `__arrow_c_array__` method `method` exports, taken out of its
/// capsules and validated, nothing of it materialized yet.
pub(crate) fn arrow_input(method: &Bound<'_, PyAny>) -> PyResult<ArrowInput> {
    with_capsules(method, |array, schema| {
        // SAFETY: as `with_capsules` passes them.
        unsafe { ArrowInput::from_c_capsules(array, schema) }
    })
}

/// `import` of the payload pointers of the `(schema, array)` capsule pair the
/// `__arrow_c_array__` method `method` exports: a valid, not-yet-consumed C-Data pair
/// (their names checked), the capsules alive across the call.
fn with_capsules<T>(
    method: &Bound<'_, PyAny>,
    import: impl FnOnce(*mut c_void, *const c_void) -> Result<T, ArrowError>,
) -> PyResult<T> {
    let pair = method.call0()?;
    let (schema_cap, array_cap) = pair.extract::<(Bound<'_, PyCapsule>, Bound<'_, PyCapsule>)>()?;
    let schema_ptr = capsule_pointer(&schema_cap, SCHEMA_NAME)?;
    let array_ptr = capsule_pointer(&array_cap, ARRAY_NAME)?;
    let imported = import(array_ptr, schema_ptr).map_err(arrow_err)?;
    drop((schema_cap, array_cap));
    Ok(imported)
}

/// `__arrow_c_stream__`: one `arrow_array_stream` capsule yielding the frame as a
/// single `RecordBatch` (every column shared zero-copy). A `requested` schema the
/// columns are compatible with is served by the native types (best-effort); an
/// incompatible one raises (`volas_arrow::check_frame_request`).
pub(crate) fn frame_c_stream<'py>(
    py: Python<'py>,
    names: &[String],
    cols: &[Column],
    height: usize,
    requested: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyCapsule>> {
    if let Some(requested) = requested {
        // SAFETY: a named `arrow_schema` capsule's payload, alive across the call;
        // the check only reads it.
        unsafe { check_frame_request(requested_schema(requested)?, names, cols) }.map_err(arrow_err)?;
    }
    PyCapsule::new_with_value(py, frame_to_c_stream(names, cols, height).map_err(arrow_err)?, STREAM_NAME)
}

/// `(names, columns, height)` from any object exposing `__arrow_c_stream__` (a pyarrow
/// `Table` / `RecordBatchReader`, a polars `DataFrame`, …) — the import half of the
/// frame `from_arrow`.
pub(crate) fn frame_from_arrow_obj(obj: &Bound<'_, PyAny>, options: ImportOptions) -> PyResult<(Vec<String>, Vec<Column>, usize)> {
    let method = obj.getattr_opt("__arrow_c_stream__")?
        .ok_or_else(|| PyTypeError::new_err("expected an object with __arrow_c_stream__"))?;
    let cap = method.call0()?.extract::<Bound<'_, PyCapsule>>()?;
    let ptr = capsule_pointer(&cap, STREAM_NAME)?;
    // SAFETY: a valid, not-yet-consumed `arrow_array_stream` capsule (name checked);
    // `cap` stays alive across the call.
    let out = unsafe { frame_from_c_stream_with(ptr, options) }.map_err(arrow_err)?;
    drop(cap);
    Ok(out)
}

/// The `ArrowSchema` a consumer passes as `requested_schema`: an `arrow_schema`
/// capsule, borrowed for the call.
fn requested_schema(requested: &Bound<'_, PyAny>) -> PyResult<*const volas_arrow::FFI_ArrowSchema> {
    Ok(capsule_pointer(requested.cast::<PyCapsule>()?, SCHEMA_NAME)?.cast_const().cast())
}

/// CPython checks the expected name as it retrieves the payload. Reading the
/// capsule's name separately is needed only to retain the error detail.
fn capsule_pointer(cap: &Bound<'_, PyCapsule>, expected: &CStr) -> PyResult<*mut c_void> {
    let error = match cap.pointer_checked(Some(expected)) {
        Ok(ptr) => return Ok(ptr.as_ptr()),
        Err(error) => error,
    };
    // SAFETY: the capsule lives throughout this check and string formatting. No
    // Python code runs while the name is borrowed, and this module requires the GIL.
    let actual = cap.name()?.map(|name| unsafe { name.as_cstr() });
    if actual == Some(expected) {
        return Err(error);
    }
    let expected = expected.to_string_lossy();
    Err(PyValueError::new_err(format!("expected an Arrow '{expected}' capsule, got {actual:?}")))
}
