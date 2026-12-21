//! The Arrow PyCapsule interface (`__arrow_c_array__` / `__arrow_c_schema__`) and
//! `from_arrow` / `to_arrow`. All conversion lives in `volas-arrow`; this module only
//! moves the C-Data structs in and out of PyCapsules and hands them across.

use std::ffi::{c_void, CStr};

use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyCapsuleMethods, PyTuple};
#[cfg(test)]
use volas_arrow::import_frame_stream_in;
use volas_arrow::{
    check_column_request, check_frame_request, column_to_c_data, column_to_c_data_in,
    column_to_c_schema, frame_to_c_stream_in_budget, import_frame_stream, take_c_stream,
    ArrowColumnImport, ArrowInput, BudgetImportOptions, ColumnSchema, FFI_ArrowArrayStream,
    FFI_ArrowSchema, ImportOptions,
};
use volas_core::budget::MemoryBudget;
use volas_core::{Column, DType};

use crate::array_like::Materializes;
use crate::errors::pyerr;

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
        let count = crate::convert::PyCount::from_py_int(&integer)?;
        Ok(MaxBytes(count.into_u64_clamped("max_bytes", &integer)?))
    }
}

/// `__arrow_c_schema__`: a lone `arrow_schema` capsule describing the column's dtype.
pub(crate) fn column_c_schema<'py>(
    py: Python<'py>,
    col: &Column,
) -> PyResult<Bound<'py, PyCapsule>> {
    PyCapsule::new_with_value(py, column_to_c_schema(col).map_err(pyerr)?, SCHEMA_NAME)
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
        unsafe { check_column_request(requested_schema(requested)?, col.dtype()) }
            .map_err(pyerr)?;
    }
    let (array, schema) = py.detach(|| column_to_c_data(col)).map_err(pyerr)?;
    let (schema_cap, array_cap) = column_c_capsules(py, array, schema)?;
    PyTuple::new(py, [schema_cap.into_any(), array_cap.into_any()])
}

fn column_c_capsules<'py>(
    py: Python<'py>,
    array: volas_arrow::FFI_ArrowArray,
    schema: FFI_ArrowSchema,
) -> PyResult<(Bound<'py, PyCapsule>, Bound<'py, PyCapsule>)> {
    let schema_cap = PyCapsule::new_with_value(py, schema, SCHEMA_NAME)?;
    let array_cap = PyCapsule::new_with_value(py, array, ARRAY_NAME)?;
    Ok((schema_cap, array_cap))
}

pub(crate) fn column_to_pyarrow<'py>(
    py: Python<'py>,
    column: &Column,
    budget: &mut MemoryBudget,
) -> PyResult<Bound<'py, PyAny>> {
    let array = py
        .import(pyo3::intern!(py, "pyarrow"))?
        .getattr(pyo3::intern!(py, "Array"))?;
    let (data, schema) = py.detach(|| column_to_c_data_in(column, budget))
        .map_err(pyerr)?;
    let (schema_cap, array_cap) = column_c_capsules(py, data, schema)?;
    array.call_method1(
        pyo3::intern!(py, "_import_from_c_capsule"),
        (schema_cap, array_cap),
    )
}

/// Import a C-Data array or a pyarrow.ChunkedArray within the caller's budget.
pub(crate) fn column_from_arrow_obj_in_budget(
    obj: &Bound<'_, PyAny>,
    options: BudgetImportOptions,
    budget: &mut MemoryBudget,
) -> PyResult<Column> {
    let (import, empty) = column_import(obj, options, budget)?;
    let column = match empty {
        Some(dtype) => crate::cell_scalar::na_column(dtype, 0)?,
        None => obj
            .py()
            .detach(|| import.finish_funded(budget))
            .map_err(pyerr)?,
    };
    Ok(column)
}

pub(crate) fn column_from_arrow_obj(
    obj: &Bound<'_, PyAny>,
    options: ImportOptions,
) -> PyResult<Column> {
    let budget = match options.max_bytes {
        Some(cap) => MemoryBudget::try_with_cap(cap).map_err(pyerr)?,
        None => MemoryBudget::try_tracked().map_err(pyerr)?,
    };
    if let Some(method) = obj.getattr_opt("__arrow_c_array__")? {
        let input = arrow_input_in(&method, &budget)?;
        return obj.py().detach(|| input.into_column(options)).map_err(pyerr);
    }
    let data_options = BudgetImportOptions { copy: options.copy, nan_to_na: options.nan_to_na };
    let (import, empty) = column_import_with_cap(obj, data_options, &budget, true, true)?;
    let column = match empty {
        Some(dtype) => crate::cell_scalar::na_column(dtype, 0)?,
        None => obj
            .py()
            .detach(|| import.finish_standalone_funded(&budget))
            .map_err(pyerr)?,
    };
    Ok(column)
}

pub(crate) fn chunked_array_module<'py>(
    obj: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyModule>>> {
    let Some(pa) = crate::array_like::loaded_module(obj.py(), "pyarrow")? else {
        return Ok(None);
    };
    Ok(obj.is_instance(&pa.getattr("ChunkedArray")?)?.then_some(pa))
}

/// Extract capsule pairs while their Python producers are live. Arrow owns the
/// accumulated directory and its release callbacks.
pub(crate) fn column_import(
    obj: &Bound<'_, PyAny>, options: BudgetImportOptions, budget: &MemoryBudget,
) -> PyResult<(ArrowColumnImport, Option<DType>)> {
    column_import_with_cap(obj, options, budget, false, true)
}

/// Import a pandas `__arrow_array__()` result: either a C-Data array
/// (`__arrow_c_array__`) or any duck-typed chunked Arrow source (`num_chunks`,
/// `chunk(i)`, `__len__`, `type`).
pub(crate) fn column_import_pandas_arrow(
    obj: &Bound<'_, PyAny>, options: BudgetImportOptions, budget: &MemoryBudget,
) -> PyResult<(ArrowColumnImport, Option<DType>)> {
    column_import_with_cap(obj, options, budget, false, false)
}

fn column_import_with_cap(
    obj: &Bound<'_, PyAny>,
    options: BudgetImportOptions,
    budget: &MemoryBudget,
    standalone: bool,
    require_pyarrow_chunked: bool,
) -> PyResult<(ArrowColumnImport, Option<DType>)> {
    if let Some(method) = obj.getattr_opt("__arrow_c_array__")? {
        let mut import = ArrowColumnImport::new_funded(options, budget);
        let input = arrow_input_in(&method, budget)?;
        if !require_pyarrow_chunked && input.rows() != obj.len()? {
            return Err(crate::errors::val_err("Arrow array length differs from its capsule"));
        }
        if standalone {
            import.push_standalone(input, budget).map_err(pyerr)?;
        } else {
            import.push(input).map_err(pyerr)?;
        }
        return Ok((import, None));
    }
    if require_pyarrow_chunked && chunked_array_module(obj)?.is_none() {
        return Err(crate::errors::type_err(
            "expected an object with __arrow_c_array__ or a pyarrow.ChunkedArray",
        ));
    }
    let count: usize = obj.getattr("num_chunks")?.extract()?;
    let mut import = if standalone {
        ArrowColumnImport::with_capacity_standalone_funded(options, count, budget)
    } else {
        ArrowColumnImport::with_capacity_funded(options, count, budget)
    }
    .map_err(pyerr)?;
    let mut rows = 0usize;
    for i in 0..count {
        let chunk = obj.call_method1("chunk", (i,))?;
        let input = arrow_input_in(&chunk.getattr("__arrow_c_array__")?, budget)?;
        rows = rows.checked_add(input.rows()).ok_or_else(|| {
            pyerr(volas_core::budget::capacity_overflow("Arrow chunk row count"))
        })?;
        if standalone {
            import.push_standalone(input, budget).map_err(pyerr)?;
        } else {
            import.push(input).map_err(pyerr)?;
        }
    }
    let expected = obj.len()?;
    if rows != expected {
        return Err(crate::errors::val_err(format!(
            "Arrow chunked array declared {expected} rows, but its chunks hold {rows}"
        )));
    }
    let empty = if count == 0 {
        Some(arrow_materializes(&obj.getattr("type")?)?.dtype()
            .ok_or_else(|| crate::errors::type_err("expected an Arrow column schema"))?)
    } else {
        None
    };
    Ok((import, empty))
}

pub(crate) fn arrow_probe_schema(dtype: &Bound<'_, PyAny>) -> PyResult<Option<volas_arrow::ColumnSchema>> {
    with_arrow_schema(dtype, |ptr| {
        // SAFETY: with_arrow_schema retains the live named capsule through the call.
        unsafe { ColumnSchema::from_c_schema(ptr) }
            .map_err(pyerr)
    })
}

pub(crate) fn arrow_materializes(dtype: &Bound<'_, PyAny>) -> PyResult<Materializes> {
    Ok(arrow_probe_schema(dtype)?.map_or(Materializes::Undecided, |schema| {
        Materializes::To(schema.dtype())
    }))
}

fn with_arrow_schema<T>(
    dtype: &Bound<'_, PyAny>,
    read: impl FnOnce(*const FFI_ArrowSchema) -> PyResult<T>,
) -> PyResult<Option<T>> {
    let Some(method) = dtype.getattr_opt("__arrow_c_schema__")? else { return Ok(None) };
    let cap = method.call0()?.extract::<Bound<'_, PyCapsule>>()?;
    let ptr = capsule_pointer(&cap, SCHEMA_NAME)?.cast_const().cast::<FFI_ArrowSchema>();
    let result = read(ptr);
    drop(cap);
    result.map(Some)
}

/// The Arrow array the `__arrow_c_array__` method `method` exports, taken out of its
/// capsules and validated under `budget` while holding the GIL, nothing of it
/// materialized yet.
pub(crate) fn arrow_input_in(
    method: &Bound<'_, PyAny>,
    budget: &MemoryBudget,
) -> PyResult<ArrowInput> {
    let pair = method.call0()?;
    let (schema_cap, array_cap) = pair.extract::<(Bound<'_, PyCapsule>, Bound<'_, PyCapsule>)>()?;
    let schema_ptr = capsule_pointer(&schema_cap, SCHEMA_NAME)?;
    let array_ptr = capsule_pointer(&array_cap, ARRAY_NAME)?;
    // SAFETY: `schema_cap` and `array_cap` are valid named C-Data capsules alive
    // across this call while the GIL serializes capsule access; `from_c_capsules_in`
    // moves the array out and marks `array_cap` released before returning.
    let imported = unsafe { ArrowInput::from_c_capsules_in(array_ptr, schema_ptr, budget) }
        .map_err(pyerr)?;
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
    budget: &mut MemoryBudget,
) -> PyResult<Bound<'py, PyCapsule>> {
    if let Some(requested) = requested {
        // SAFETY: a named `arrow_schema` capsule's payload, alive across the call;
        // the check only reads it.
        unsafe { check_frame_request(requested_schema(requested)?, names, cols) }
            .map_err(pyerr)?;
    }
    let stream = py.detach(|| frame_to_c_stream_in_budget(names, cols, height, budget)).map_err(pyerr)?;
    PyCapsule::new_with_value(py, stream, STREAM_NAME)
}

/// A standalone frame import from any object exposing `__arrow_c_stream__`,
/// mapping explicit `max_bytes` refusals to `ValueError`.
pub(crate) fn frame_from_arrow_obj(
    obj: &Bound<'_, PyAny>,
    options: ImportOptions,
) -> PyResult<volas_core::DataFrame> {
    let stream = take_stream(obj)?;
    // SAFETY: take_stream moved the valid stream out of its capsule under the GIL.
    obj.py()
        .detach(move || unsafe { import_frame_stream(stream, options) })
        .map_err(pyerr)
}

/// A frame from any object exposing `__arrow_c_stream__` (a pyarrow
/// `Table` / `RecordBatchReader`, a polars `DataFrame`, …) — the import half of the
/// frame `from_arrow`.
#[cfg(test)]
pub(crate) fn frame_from_arrow_obj_in(
    obj: &Bound<'_, PyAny>,
    options: BudgetImportOptions,
    budget: &mut MemoryBudget,
) -> PyResult<volas_core::DataFrame> {
    let stream = take_stream(obj)?;
    // SAFETY: take_stream moved the valid stream out of its capsule under the GIL.
    obj.py()
        .detach(move || unsafe { import_frame_stream_in(stream, options, budget) })
        .map_err(pyerr)
}

fn take_stream(obj: &Bound<'_, PyAny>) -> PyResult<FFI_ArrowArrayStream> {
    let method = obj
        .getattr_opt("__arrow_c_stream__")?
        .ok_or_else(|| crate::errors::type_err("expected an object with __arrow_c_stream__"))?;
    let cap = method.call0()?.extract::<Bound<'_, PyCapsule>>()?;
    let ptr = capsule_pointer(&cap, STREAM_NAME)?;
    // SAFETY: a valid, named capsule alive under the GIL. take_c_stream moves
    // out the stream and leaves an empty (released) struct in the capsule.
    let stream = unsafe { take_c_stream(ptr) }.map_err(pyerr)?;
    drop(cap);
    Ok(stream)
}

/// The `ArrowSchema` a consumer passes as `requested_schema`: an `arrow_schema`
/// capsule, borrowed for the call.
fn requested_schema(requested: &Bound<'_, PyAny>) -> PyResult<*const volas_arrow::FFI_ArrowSchema> {
    Ok(
        capsule_pointer(requested.cast::<PyCapsule>()?, SCHEMA_NAME)?
            .cast_const()
            .cast(),
    )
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
    Err(pyerr(volas_core::VolasError::Value(format!(
        "expected an Arrow '{expected}' capsule, got {actual:?}"
    ))))
}

#[cfg(test)]
mod tests {
    use std::ffi::{c_int, c_void};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use pyo3::ffi::c_str;
    use pyo3::types::PyModule;
    use volas_arrow::{FFI_ArrowArray, FFI_ArrowArrayStream, FFI_ArrowSchema};

    use super::*;

    fn testing_import_options() -> BudgetImportOptions {
        let options = ImportOptions::default();
        BudgetImportOptions { copy: options.copy, nan_to_na: options.nan_to_na }
    }

    struct StreamSpy {
        inner: FFI_ArrowArrayStream,
        releases: Arc<AtomicUsize>,
    }

    unsafe extern "C" fn spy_get_schema(
        stream: *mut FFI_ArrowArrayStream,
        out: *mut FFI_ArrowSchema,
    ) -> c_int {
        let spy = &mut *(*stream).private_data.cast::<StreamSpy>();
        (spy.inner.get_schema.unwrap())(&mut spy.inner, out)
    }

    unsafe extern "C" fn spy_get_next(
        stream: *mut FFI_ArrowArrayStream,
        out: *mut FFI_ArrowArray,
    ) -> c_int {
        let spy = &mut *(*stream).private_data.cast::<StreamSpy>();
        (spy.inner.get_next.unwrap())(&mut spy.inner, out)
    }

    unsafe extern "C" fn spy_release(stream: *mut FFI_ArrowArrayStream) {
        if !(*stream).private_data.is_null() {
            let spy = Box::from_raw((*stream).private_data.cast::<StreamSpy>());
            spy.releases.fetch_add(1, Ordering::SeqCst);
            drop(spy);
            (*stream).private_data = std::ptr::null_mut();
        }
        (*stream).release = None;
    }

    #[test]
    fn consuming_a_stream_releases_its_producer_once() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let inner =
                volas_arrow::frame_to_c_stream_in_budget(
                    &["x".into()], &[Column::i64(vec![10, 20])], 2, &mut MemoryBudget::tracked(),
                ).unwrap();
            let releases = Arc::new(AtomicUsize::new(0));
            let mut stream = FFI_ArrowArrayStream::empty();
            stream.get_schema = Some(spy_get_schema);
            stream.get_next = Some(spy_get_next);
            stream.release = Some(spy_release);
            stream.private_data = Box::into_raw(Box::new(StreamSpy {
                inner,
                releases: Arc::clone(&releases),
            }))
            .cast::<c_void>();
            let cap = PyCapsule::new_with_value(py, stream, STREAM_NAME).unwrap();
            let module = PyModule::from_code(
                py,
                c_str!(
                    "class OnceStream:\n\
                     \x20   def __init__(self, cap): self._cap = cap\n\
                     \x20   def __arrow_c_stream__(self, requested_schema=None):\n\
                     \x20       cap, self._cap = self._cap, None\n\
                     \x20       return cap\n"
                ),
                c_str!("once_stream.py"),
                c_str!("once_stream"),
            )
            .unwrap();
            let provider = module.getattr("OnceStream").unwrap().call1((cap,)).unwrap();
            let frame = frame_from_arrow_obj_in(&provider, testing_import_options(), &mut MemoryBudget::tracked()).unwrap();
            assert_eq!(frame.names(), ["x"]);
            assert_eq!(frame.height(), 2);
            assert_eq!(frame.columns()[0].as_i64().unwrap(), &[10, 20]);
            drop((frame, provider));
            assert_eq!(releases.load(Ordering::SeqCst), 1);
        });
    }

    #[test]
    fn array_capsule_double_consume_is_rejected_cleanly() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let pair = column_c_array(py, &Column::i64(vec![1, 2, 3]), None).unwrap();
            let module = PyModule::from_code(
                py,
                c_str!(
                    "class SharedArray:\n\
                     \x20   def __init__(self, pair): self._pair = pair\n\
                     \x20   def __arrow_c_array__(self, requested_schema=None): return self._pair\n"
                ),
                c_str!("shared_array.py"),
                c_str!("shared_array"),
            )
            .unwrap();
            let shared = module.getattr("SharedArray").unwrap().call1((pair,)).unwrap();
            let first = column_from_arrow_obj(&shared, ImportOptions::default()).unwrap();
            assert_eq!(first.as_i64().unwrap(), &[1, 2, 3]);
            let err = column_from_arrow_obj(&shared, ImportOptions::default())
                .unwrap_err()
                .to_string();
            assert!(err.contains("already released"), "{err}");
        });
    }

    #[test]
    fn stream_capsule_double_consume_is_rejected_cleanly() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let cap =
                frame_c_stream(py, &["a".into()], &[Column::i64(vec![4, 5])], 2, None, &mut MemoryBudget::tracked()).unwrap();
            let module = PyModule::from_code(
                py,
                c_str!(
                    "class SharedStream:\n\
                     \x20   def __init__(self, cap): self._cap = cap\n\
                     \x20   def __arrow_c_stream__(self, requested_schema=None): return self._cap\n"
                ),
                c_str!("shared_stream.py"),
                c_str!("shared_stream"),
            )
            .unwrap();
            let shared = module.getattr("SharedStream").unwrap().call1((cap,)).unwrap();
            let frame = frame_from_arrow_obj_in(&shared, testing_import_options(), &mut MemoryBudget::tracked()).unwrap();
            assert_eq!(frame.names(), ["a"]);
            assert_eq!(frame.height(), 2);
            assert_eq!(frame.columns()[0].as_i64().unwrap(), &[4, 5]);
            let err = frame_from_arrow_obj_in(&shared, testing_import_options(), &mut MemoryBudget::tracked())
                .unwrap_err()
                .to_string();
            assert!(err.contains("already released"), "{err}");
        });
    }
}
