//! The Arrow PyCapsule interface (`__arrow_c_array__` / `__arrow_c_schema__`) and
//! `from_arrow` / `to_arrow`. All conversion lives in `volas-arrow`; this module only
//! moves the C-Data structs in and out of PyCapsules and hands them across.

use std::ffi::{c_void, CStr};

use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyCapsuleMethods, PyDict, PyTuple};
use volas_arrow::{
    check_column_request, check_frame_request, column_from_c_stream, column_from_c_stream_in_budget,
    column_to_c_data, column_to_c_schema, dataframe_from_c_stream, frame_to_c_stream_in_budget,
    column_import_budget,
    take_c_stream, ArrowInput, ColumnSchema, BudgetImportOptions, FFI_ArrowArrayStream,
    FFI_ArrowSchema, ImportOptions,
};
use volas_core::{Column, FloatNaNMode, MemoryBudget};

use crate::array_like::Materializes;
use crate::errors::pyerr;
use crate::frame_input::ColumnBudget;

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
    build: &mut crate::export_plan::Build,
) -> PyResult<Bound<'py, PyAny>> {
    let array = py
        .import(pyo3::intern!(py, "pyarrow"))?
        .getattr(pyo3::intern!(py, "Array"))?;
    let mut bitmaps = [None, None];
    for (slot, bytes) in bitmaps.iter_mut().zip(volas_arrow::ColumnExportPlan::new(column).bitmap_allocations()) {
        *slot = Some(build.arrow_bitmap(bytes)?);
    }
    let (data, schema) = py.detach(|| volas_arrow::column_to_c_data_with_bitmaps(column, bitmaps))
        .map_err(pyerr)?;
    let (schema_cap, array_cap) = column_c_capsules(py, data, schema)?;
    array.call_method1(
        pyo3::intern!(py, "_import_from_c_capsule"),
        (schema_cap, array_cap),
    )
}

enum ColumnImport<'a> {
    Standalone(ImportOptions),
    Caller(BudgetImportOptions, &'a mut MemoryBudget),
}

/// Import a C-Data array or a pyarrow.ChunkedArray within the caller's budget.
pub(crate) fn column_from_arrow_obj_in_budget(
    obj: &Bound<'_, PyAny>,
    options: BudgetImportOptions,
    budget: &mut MemoryBudget,
) -> PyResult<Column> {
    import_arrow_column(obj, ColumnImport::Caller(options, budget))
}

/// Import a C-Data array or a pyarrow.ChunkedArray using the standalone cap.
pub(crate) fn column_from_arrow_obj(
    obj: &Bound<'_, PyAny>,
    options: ImportOptions,
) -> PyResult<Column> {
    import_arrow_column(obj, ColumnImport::Standalone(options))
}

fn import_arrow_column(obj: &Bound<'_, PyAny>, admission: ColumnImport<'_>) -> PyResult<Column> {
    if let Some(method) = obj.getattr_opt("__arrow_c_array__")? {
        let input = arrow_input(&method)?;
        return obj.py().detach(move || match admission {
            ColumnImport::Standalone(options) => input.into_column(options),
            ColumnImport::Caller(options, budget) => input.into_column_in_budget(options, budget, "Arrow import"),
        }).map_err(pyerr);
    }
    let pa = chunked_array_module(obj)?.ok_or_else(|| crate::errors::type_err(
        "expected an object with __arrow_c_array__ or a pyarrow.ChunkedArray",
    ))?;
    let admission = match admission {
        ColumnImport::Caller(options, budget) => {
            let mut scope = budget.scope();
            let inputs = arrow_chunks(obj, obj.len()?, &mut scope, None)?;
            if !inputs.is_empty() {
                scope.mark_transient();
                let result = obj.py().detach(|| {
                    volas_arrow::column_from_inputs_in_budget(inputs, options, &mut scope, "Arrow import")
                }).map_err(pyerr)?;
                scope.commit();
                return Ok(result);
            }
            drop(scope);
            if let Some(schema) = arrow_probe_schema(&obj.getattr("type")?)? {
                return Column::na_of(schema.dtype(), 0).map_err(pyerr);
            }
            ColumnImport::Caller(options, budget)
        }
        standalone => standalone,
    };
    // Standalone import and empty chunked arrays get their column schema
    // from the single-column stream envelope.
    let fields = PyDict::new(obj.py());
    fields.set_item("values", obj)?;
    let table = pa.call_method1("table", (fields,))?;
    let stream = take_stream(&table)?;
    obj.py().detach(move || {
        // SAFETY: take_stream moved the valid stream out of its capsule under the GIL.
        unsafe {
            match admission {
                ColumnImport::Standalone(options) => column_from_c_stream(stream, options),
                ColumnImport::Caller(options, budget) => {
                    column_from_c_stream_in_budget(stream, options, budget)
                }
            }
        }
    }).map_err(pyerr)
}

pub(crate) fn chunked_array_module<'py>(
    obj: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyModule>>> {
    let Some(pa) = crate::array_like::loaded_module(obj.py(), "pyarrow")? else {
        return Ok(None);
    };
    Ok(obj.is_instance(&pa.getattr("ChunkedArray")?)?.then_some(pa))
}

/// Retain the inspected producer inputs until the owned column is built.
pub(crate) enum OwnedArrowInput {
    Array(ArrowInput),
    Chunks(Vec<ArrowInput>),
    Empty(volas_core::DType),
}

impl OwnedArrowInput {
    pub(crate) fn build(
        self, py: Python<'_>, mode: FloatNaNMode, budget: &mut MemoryBudget, role: &'static str,
    ) -> PyResult<Column> {
        let options = BudgetImportOptions { copy: true, nan_to_na: mode };
        py.detach(|| match self {
            Self::Array(input) => input.into_column_in_budget(options, budget, role),
            Self::Chunks(inputs) => {
                let mut scope = budget.scope();
                scope.charge_persistent(inputs.len(), arrow_directory_bytes(inputs.capacity()), "Arrow chunks")?;
                scope.mark_transient();
                let column = volas_arrow::column_from_inputs_in_budget(inputs, options, &mut scope, role)?;
                scope.commit();
                Ok(column)
            }
            Self::Empty(dtype) => Column::na_of(dtype, 0),
        }).map_err(pyerr)
    }
}

pub(crate) fn inspect_owned_arrow(
    obj: &Bound<'_, PyAny>,
    mode: FloatNaNMode,
    budget: &MemoryBudget,
    previous: Option<(ColumnBudget, &str)>,
) -> PyResult<(OwnedArrowInput, ColumnBudget)> {
    let rows = obj.len()?;
    let options = BudgetImportOptions { copy: true, nan_to_na: mode };
    let mut budget = budget.workspace("Arrow inspection").sub_budget(rows, 0).map_err(pyerr)?;
    let input = if let Some(method) = obj.getattr_opt("__arrow_c_array__")? {
        let input = arrow_input(&method)?;
        if input.rows() != rows {
            return Err(crate::errors::val_err("Arrow array length differs from its capsule"));
        }
        OwnedArrowInput::Array(input)
    } else {
        let inputs = arrow_chunks(obj, rows, &mut budget, previous)?;
        if inputs.is_empty() {
            let dtype = arrow_materializes(&obj.getattr("type")?)?.dtype()
                .ok_or_else(|| crate::errors::type_err("expected an Arrow column schema"))?;
            OwnedArrowInput::Empty(dtype)
        } else {
            OwnedArrowInput::Chunks(inputs)
        }
    };
    let (inputs, directory, dtype) = match &input {
        OwnedArrowInput::Array(input) => (std::slice::from_ref(input), 0, input.schema().dtype()),
        OwnedArrowInput::Chunks(inputs) => (inputs.as_slice(), arrow_directory_bytes(inputs.capacity()), inputs[0].schema().dtype()),
        OwnedArrowInput::Empty(dtype) => (&[][..], 0, *dtype),
    };
    let (peak, retained) = obj.py().detach(|| column_import_budget(inputs, options)).map_err(pyerr)?;
    let peak = peak.saturating_add(directory);
    check_arrow_requote(peak, retained, previous)?;
    // The directory is already held on this ledger while the import is priced.
    budget.check_transient(rows, peak - directory, "Arrow import").map_err(pyerr)?;
    let mut price = ColumnBudget::owned(rows, peak, retained, Materializes::To(dtype));
    price.held = directory;
    Ok((input, price))
}

fn check_arrow_requote(peak: u128, retained: u128, previous: Option<(ColumnBudget, &str)>) -> PyResult<()> {
    if let Some((old, source)) = previous {
        if peak > old.peak || retained > old.retained {
            return Err(crate::errors::val_err(format!(
                "{source} Arrow values changed their memory use after admission"
            )));
        }
    }
    Ok(())
}

pub(crate) fn arrow_directory_bytes(capacity: usize) -> u128 {
    capacity as u128 * size_of::<ArrowInput>() as u128
}

pub(crate) fn arrow_chunks(
    obj: &Bound<'_, PyAny>, rows: usize, budget: &mut MemoryBudget,
    previous: Option<(ColumnBudget, &str)>,
) -> PyResult<Vec<ArrowInput>> {
    let chunks = obj.getattr("num_chunks")?.extract::<usize>()?;
    let directory = arrow_directory_bytes(chunks);
    if let Some(prior) = previous {
        let dtype = arrow_probe_schema(&obj.getattr("type")?)?;
        let retained = dtype.map_or(0, |schema| match schema.dtype() {
            volas_core::DType::Utf8 => crate::sequence::str_column_bytes(rows, 0, false),
            dtype => crate::frame_input::fixed_bytes(dtype, rows, schema.is_untyped_null()),
        });
        check_arrow_requote(directory.saturating_add(retained), retained, Some(prior))?;
    }
    let mut scope = budget.scope();
    let mut inputs = Vec::new();
    let mut chunk_rows = 0usize;
    for i in 0..chunks {
        let chunk = obj.call_method1("chunk", (i,))?;
        let input = arrow_input(&chunk.getattr("__arrow_c_array__")?)?;
        chunk_rows = chunk_rows
            .checked_add(input.rows())
            .ok_or_else(|| pyerr(volas_core::materialization::capacity_overflow("Arrow chunk row count")))?;
        volas_arrow::grow_import_directory(
            &mut inputs, chunks, rows, (0, 0), false, &mut scope, "Arrow chunks",
        ).map_err(pyerr)?;
        inputs.push(input);
    }
    if chunk_rows != rows {
        return Err(crate::errors::val_err(format!(
            "Arrow chunked array declared {rows} rows, but its chunks hold {chunk_rows}"
        )));
    }
    scope.commit();
    Ok(inputs)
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
/// capsules and validated while holding the GIL, nothing of it materialized yet.
pub(crate) fn arrow_input(method: &Bound<'_, PyAny>) -> PyResult<ArrowInput> {
    let pair = method.call0()?;
    let (schema_cap, array_cap) = pair.extract::<(Bound<'_, PyCapsule>, Bound<'_, PyCapsule>)>()?;
    let schema_ptr = capsule_pointer(&schema_cap, SCHEMA_NAME)?;
    let array_ptr = capsule_pointer(&array_cap, ARRAY_NAME)?;
    // SAFETY: `schema_cap` and `array_cap` are valid named C-Data capsules alive
    // across this call while the GIL serializes capsule access; `from_c_capsules`
    // moves the array out and marks `array_cap` released before returning.
    let imported = unsafe { ArrowInput::from_c_capsules(array_ptr, schema_ptr) }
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

/// A frame from any object exposing `__arrow_c_stream__` (a pyarrow
/// `Table` / `RecordBatchReader`, a polars `DataFrame`, …) — the import half of the
/// frame `from_arrow`.
pub(crate) fn frame_from_arrow_obj(
    obj: &Bound<'_, PyAny>,
    options: ImportOptions,
) -> PyResult<volas_core::DataFrame> {
    let stream = take_stream(obj)?;
    // SAFETY: take_stream moved the valid stream out of its capsule under the GIL.
    obj.py()
        .detach(move || unsafe { dataframe_from_c_stream(stream, options) })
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
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    use pyo3::ffi::c_str;
    use pyo3::types::PyModule;
    use volas_arrow::{FFI_ArrowArray, FFI_ArrowArrayStream, FFI_ArrowSchema};

    use super::*;

    #[repr(C)]
    struct ObservedStreamCapsule {
        stream: FFI_ArrowArrayStream,
        capsule_dropped: Arc<AtomicBool>,
        capsule_was_empty: Arc<AtomicBool>,
    }

    impl Drop for ObservedStreamCapsule {
        fn drop(&mut self) {
            self.capsule_was_empty
                .store(self.stream.release.is_none(), Ordering::SeqCst);
            self.capsule_dropped.store(true, Ordering::SeqCst);
        }
    }

    struct StreamSpy {
        inner: FFI_ArrowArrayStream,
        capsule_dropped: Arc<AtomicBool>,
        dropped_before_get_schema: Arc<AtomicBool>,
    }

    unsafe extern "C" fn spy_get_schema(
        stream: *mut FFI_ArrowArrayStream,
        out: *mut FFI_ArrowSchema,
    ) -> c_int {
        let spy = &mut *(*stream).private_data.cast::<StreamSpy>();
        spy.dropped_before_get_schema
            .store(spy.capsule_dropped.load(Ordering::SeqCst), Ordering::SeqCst);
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
            drop(Box::from_raw((*stream).private_data.cast::<StreamSpy>()));
            (*stream).private_data = std::ptr::null_mut();
        }
        (*stream).release = None;
    }

    #[test]
    fn stream_capsule_is_emptied_and_dropped_before_detach_drives_stream() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let inner =
                volas_arrow::frame_to_c_stream_in_budget(
                    &["x".into()], &[Column::i64(vec![10, 20])], 2, &mut MemoryBudget::host_default(),
                ).unwrap();
            let capsule_dropped = Arc::new(AtomicBool::new(false));
            let capsule_was_empty = Arc::new(AtomicBool::new(false));
            let dropped_before_get_schema = Arc::new(AtomicBool::new(false));
            let mut stream = FFI_ArrowArrayStream::empty();
            stream.get_schema = Some(spy_get_schema);
            stream.get_next = Some(spy_get_next);
            stream.release = Some(spy_release);
            stream.private_data = Box::into_raw(Box::new(StreamSpy {
                inner,
                capsule_dropped: Arc::clone(&capsule_dropped),
                dropped_before_get_schema: Arc::clone(&dropped_before_get_schema),
            }))
            .cast::<c_void>();
            let cap = PyCapsule::new_with_value(
                py,
                ObservedStreamCapsule {
                    stream,
                    capsule_dropped: Arc::clone(&capsule_dropped),
                    capsule_was_empty: Arc::clone(&capsule_was_empty),
                },
                STREAM_NAME,
            )
            .unwrap();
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
            let frame = frame_from_arrow_obj(&provider, ImportOptions::default()).unwrap();
            assert_eq!(frame.names(), ["x"]);
            assert_eq!(frame.height(), 2);
            assert_eq!(frame.columns()[0].as_i64().unwrap(), &[10, 20]);
            assert!(
                capsule_was_empty.load(Ordering::SeqCst),
                "stream capsule must be emptied (released) before drop"
            );
            assert!(
                dropped_before_get_schema.load(Ordering::SeqCst),
                "stream capsule must be emptied and dropped under the GIL before py.detach drives the stream"
            );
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
                frame_c_stream(py, &["a".into()], &[Column::i64(vec![4, 5])], 2, None, &mut MemoryBudget::host_default()).unwrap();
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
            let frame = frame_from_arrow_obj(&shared, ImportOptions::default()).unwrap();
            assert_eq!(frame.names(), ["a"]);
            assert_eq!(frame.height(), 2);
            assert_eq!(frame.columns()[0].as_i64().unwrap(), &[4, 5]);
            let err = frame_from_arrow_obj(&shared, ImportOptions::default())
                .unwrap_err()
                .to_string();
            assert!(err.contains("already released"), "{err}");
        });
    }

    #[test]
    fn owned_column_budget_does_not_preallocate_from_untrusted_num_chunks() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let module = PyModule::from_code(
                py,
                c_str!(
                    "class FakeChunked:\n\
                     \x20   num_chunks = 1 << 55\n\
                     \x20   def __init__(self): self.calls = 0\n\
                     \x20   def __len__(self): return 1\n\
                     \x20   def chunk(self, i):\n\
                     \x20       self.calls += 1\n\
                     \x20       raise ValueError(f'chunk {i} reached')\n"
                ),
                c_str!("fake_chunked.py"),
                c_str!("fake_chunked"),
            )
            .unwrap();
            let fake = module.getattr("FakeChunked").unwrap().call0().unwrap();
            let Err(err) = inspect_owned_arrow(&fake, ImportOptions::default().nan_to_na, &MemoryBudget::host_default(), None) else {
                panic!("fake chunked object should fail when reading chunk(0)");
            };
            assert!(err.is_instance_of::<pyo3::exceptions::PyValueError>(py), "{err}");
            assert!(err.to_string().contains("chunk 0 reached"), "{err}");
            assert_eq!(fake.getattr("calls").unwrap().extract::<usize>().unwrap(), 1);
        });
    }
}
