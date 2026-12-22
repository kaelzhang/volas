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
use volas_directive::live::{BoundRejection, LiveConflict, ServiceError};
use volas_directive::DirectiveError;
use volas_io::IoError;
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
            #[cfg(test)]
            crate::ensure_test_volas_rs(py)?;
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
        VolasError::Memory(failure) => PyMemoryError::new_err(failure.message),
        VolasError::Index(m) => PyIndexError::new_err(m),
        VolasError::Shape(m) => PyValueError::new_err(m),
        VolasError::Value(m) => PyValueError::new_err(m),
        VolasError::DuplicateIndexLabel { .. } => PyValueError::new_err(error.detail().into_owned()),
    }
}

/// Map a [`DirectiveError`] to `DirectiveSyntaxError` or `DirectiveValueError`.
pub(crate) fn directive_pyerr(error: DirectiveError) -> PyErr {
    match error {
        DirectiveError::Parse(m) => raise(|c| &c.directive_syntax, m),
        DirectiveError::Directive(m) => raise(|c| &c.directive_value, m),
    }
}

/// Map an [`IoError`] to a core Python error or `OSError(errno, strerror, filename)`.
pub(crate) fn io_pyerr(error: IoError) -> PyErr {
    match error {
        IoError::Core(error) => pyerr(error),
        // `OSError(errno, strerror, filename)`: Python picks the subclass the error
        // number names (`FileNotFoundError`, `PermissionError`, `IsADirectoryError`, …).
        IoError::Io { path, source } => {
            let message = match source.raw_os_error() {
                Some(code) => source.to_string().trim_end_matches(&format!(" (os error {code})")).to_string(),
                None => source.to_string(),
            };
            PyOSError::new_err((
                source.raw_os_error(),
                message,
                path.map(|p| p.display().to_string()).unwrap_or_default(),
            ))
        }
    }
}

/// Construct a `DirectiveValueError` directly for directive binding/option checks.
pub(crate) fn directive_value_err(message: impl Into<String>) -> PyErr {
    raise(|c| &c.directive_value, message.into())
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

/// Construct a Python `MemoryError`.
pub(crate) fn memory_err(message: impl Into<String>) -> PyErr {
    PyMemoryError::new_err(message.into())
}

/// Open a tracked [`volas_core::MemoryBudget`], mapping any ledger-allocation OOM to `MemoryError`.
#[inline]
pub(crate) fn try_tracked() -> PyResult<volas_core::MemoryBudget> {
    volas_core::MemoryBudget::try_tracked().map_err(pyerr)
}

/// Reserve exact capacity on a plain boundary `Vec`, reporting the real element count on failure.
pub(crate) fn reserve_exact_vec<T>(v: &mut Vec<T>, n: usize, role: &str) -> PyResult<()> {
    v.try_reserve_exact(n)
        .map_err(|_| pyerr(volas_core::budget::reservation_error(n, role)))
}

/// Reserve exact byte capacity on a plain boundary `String`, reporting the real byte count on failure.
pub(crate) fn reserve_exact_string(s: &mut String, n: usize, role: &str) -> PyResult<()> {
    s.try_reserve_exact(n)
        .map_err(|_| pyerr(volas_core::budget::reservation_error(n, role)))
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

pub(crate) fn format_bound_rejection(rejection: BoundRejection) -> PyErr {
    let message = rejection.to_string();
    let hint = if rejection.is_declared {
        format!("Use df['{}'].", rejection.canonical)
    } else {
        format!(
            "Use DataFrame(data, window={}, max_lookback=[..., '{}']) and read df['{}'].",
            rejection.window, rejection.text, rejection.canonical
        )
    };
    val_err(format!("{message} {hint}"))
}

pub(crate) fn service_pyerr(error: ServiceError) -> PyErr {
    match error {
        ServiceError::Core(error) => pyerr(error),
        ServiceError::Directive(error) => directive_pyerr(error),
        ServiceError::Time(error) => time_pyerr(error),
        ServiceError::Bound(rejection) => format_bound_rejection(rejection),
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
                LiveConflict::StaleComputed { columns, cause } => format!(
                    "frame has stale computed (directive) columns after {cause}: {columns:?}; \
                     call fulfill() before a bulk or positional read or write, or remove a failing \
                     column with drop(axis=1)"
                ),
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
        TimeError::CoarsenIncompatible { .. } | TimeError::InvalidFormingBar(_) => {
            val_err(error.to_string())
        }
    }
}
