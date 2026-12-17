//! Single owner of the `VolasError` → Python exception class mapping table.
//!
//! Domain exception classes are declared in `volas.errors` (inheriting both
//! `VolasError` and the matching Python built-in exception), imported once on
//! first use, and cached in a `PyOnceLock`.

use pyo3::exceptions::{
    PyAttributeError, PyBufferError, PyIndexError, PyKeyError, PyMemoryError, PyOSError,
    PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyType;
use volas_core::VolasError;
use volas_directive::live::{LiveConflict, ServiceError};
use volas_time::TimeError;

struct ErrorClasses {
    dtype: Py<PyType>,
    unsupported_dtype: Py<PyType>,
    out_of_bounds: Py<PyType>,
    precision_loss: Py<PyType>,
    invalid_cast_value: Py<PyType>,
    directive_syntax: Py<PyType>,
    directive_value: Py<PyType>,
}

static ERROR_CLASSES: PyOnceLock<ErrorClasses> = PyOnceLock::new();

impl ErrorClasses {
    fn get(py: Python<'_>) -> PyResult<&'static Self> {
        ERROR_CLASSES.get_or_try_init(py, || {
            let module = py.import("volas.errors")?;
            let load = |name: &str| -> PyResult<Py<PyType>> {
                Ok(module.getattr(name)?.cast_into::<PyType>()?.unbind())
            };
            Ok(Self {
                dtype: load("DTypeError")?,
                unsupported_dtype: load("UnsupportedDTypeError")?,
                out_of_bounds: load("OutOfBoundsError")?,
                precision_loss: load("PrecisionLossError")?,
                invalid_cast_value: load("InvalidCastValueError")?,
                directive_syntax: load("DirectiveSyntaxError")?,
                directive_value: load("DirectiveValueError")?,
            })
        })
    }
}

fn raise(select: impl FnOnce(&ErrorClasses) -> &Py<PyType>, message: String) -> PyErr {
    Python::attach(|py| match ErrorClasses::get(py) {
        Ok(classes) => PyErr::from_type(select(classes).bind(py).clone(), (message,)),
        Err(import_error) => import_error,
    })
}

/// Map a [`VolasError`] to its Python exception class.
///
/// This table is the single owner of the `VolasError` → Python exception class
/// mapping across `volas-python`.
pub(crate) fn pyerr(error: VolasError) -> PyErr {
    match error {
        VolasError::ColumnNotFound(_) => PyKeyError::new_err(error.to_string()),
        VolasError::Key(m) => PyKeyError::new_err(m),
        VolasError::DType(m) => raise(|c| &c.dtype, m),
        VolasError::UnsupportedDType(m) => raise(|c| &c.unsupported_dtype, m),
        VolasError::Overflow(m) => raise(|c| &c.out_of_bounds, m),
        VolasError::PrecisionLoss(m) => raise(|c| &c.precision_loss, m),
        VolasError::InvalidCastValue(m) => raise(|c| &c.invalid_cast_value, m),
        VolasError::Directive(m) => raise(|c| &c.directive_value, m),
        VolasError::Parse(m) => raise(|c| &c.directive_syntax, m),
        VolasError::Memory(m) => PyMemoryError::new_err(m),
        VolasError::Index(m) => PyIndexError::new_err(m),
        VolasError::Shape(m) => PyValueError::new_err(m),
        VolasError::Value(m) => PyValueError::new_err(m),
        VolasError::DuplicateIndexLabel { .. } => PyValueError::new_err(error.to_string()),
        // `OSError(errno, strerror, filename)`: Python picks the subclass the error
        // number names (`FileNotFoundError`, `PermissionError`, `IsADirectoryError`, …).
        VolasError::Io(failure) => PyOSError::new_err((failure.errno, failure.message, failure.path)),
    }
}

/// Construct a `DirectiveValueError` directly for directive binding/option checks.
pub(crate) fn directive_value_err(message: impl Into<String>) -> PyErr {
    pyerr(VolasError::Directive(message.into()))
}

/// Construct a `VolasError::Value` mapped through [`pyerr`].
pub(crate) fn val_err(message: impl Into<String>) -> PyErr {
    pyerr(VolasError::Value(message.into()))
}

/// Construct a `VolasError::DType` mapped through [`pyerr`].
pub(crate) fn dtype_err(message: impl Into<String>) -> PyErr {
    pyerr(VolasError::DType(message.into()))
}

/// Construct a `VolasError::Overflow` mapped through [`pyerr`].
pub(crate) fn overflow_err(message: impl Into<String>) -> PyErr {
    pyerr(VolasError::Overflow(message.into()))
}

/// Construct a `VolasError::Memory` mapped through [`pyerr`].
pub(crate) fn memory_err(message: impl Into<String>) -> PyErr {
    pyerr(VolasError::Memory(message.into()))
}

/// Explicit Python-protocol `TypeError` for non-domain argument/protocol errors
/// (e.g. `bool(NA)`, `bool(Series)`, wrong Python container/argument type).
pub(crate) fn type_err(message: impl Into<String>) -> PyErr {
    PyTypeError::new_err(message.into())
}

/// Explicit Python-protocol `IndexError` for positional indexing out of bounds.
pub(crate) fn index_err(message: impl Into<String>) -> PyErr {
    PyIndexError::new_err(message.into())
}

/// Explicit Python-protocol `BufferError` for DLPack / buffer protocol refusals.
pub(crate) fn buffer_err(message: impl Into<String>) -> PyErr {
    PyBufferError::new_err(message.into())
}

/// Explicit Python-protocol `AttributeError` for `__getattr__`.
pub(crate) fn attribute_err(message: impl Into<String>) -> PyErr {
    PyAttributeError::new_err(message.into())
}

/// Explicit Python-protocol `RuntimeError` for internal invariant violations.
pub(crate) fn runtime_err(message: impl Into<String>) -> PyErr {
    PyRuntimeError::new_err(message.into())
}

/// Explicit Python-protocol `KeyError` carrying a Python key object.
pub(crate) fn key_err<T: pyo3::PyErrArguments + Send + Sync + 'static>(arg: T) -> PyErr {
    PyKeyError::new_err(arg)
}

fn quoted_list(names: &[String]) -> String {
    names.iter().map(|n| format!("'{n}'")).collect::<Vec<_>>().join(", ")
}

pub(crate) fn service_pyerr(error: ServiceError) -> PyErr {
    match error {
        ServiceError::Core(error) => pyerr(error),
        ServiceError::Time(error) => time_pyerr(error),
        ServiceError::Bound(rejection) => crate::frame_bounded::format_bound_rejection(rejection),
        ServiceError::MissingInput { column } => directive_value_err(format!("column {column:?} not found")),
        ServiceError::Continuation(_) => val_err(format!("invalid volas pickle: {error}")),
        ServiceError::Conflict(ref conflict) => {
            let lead = error.to_string();
            val_err(match conflict {
                LiveConflict::CachedDirectiveUsesBuiltinCommand { cached, .. } => {
                    format!("{lead} — df.drop([{}], axis=1).", quoted_list(cached))
                }
                LiveConflict::AppendIncludesCachedDirectiveColumns { data, .. } if !data.is_empty() => {
                    format!("{lead}, e.g. df.append(other[[{}]]).", quoted_list(data))
                }
                LiveConflict::AppendIncludesCachedDirectiveColumns { .. } => format!("{lead}."),
                LiveConflict::RetainedLabel { .. } => format!("{lead} (max_lookback)"),
            })
        }
    }
}

pub(crate) fn time_pyerr(error: TimeError) -> PyErr {
    match error {
        TimeError::Core(error) => pyerr(error),
        TimeError::MissingOverrideColumn { .. } => val_err(format!("cumulators: {error}")),
        TimeError::LabelOffGrid { interval, .. } => {
            val_err(format!("{error}; use df.cumulate('{}')", interval.label()))
        }
    }
}
