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
use volas_core::{ValueConflict, VolasError};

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
pub(crate) fn pyerr(e: VolasError) -> PyErr {
    match e {
        VolasError::ColumnNotFound(_) => PyKeyError::new_err(e.to_string()),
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
        VolasError::ValueConflict(conflict) => PyValueError::new_err(format_value_conflict(&conflict)),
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

/// Format a structured [`ValueConflict`] by extending the core sentence with
/// Python-specific hints from its domain fields directly (no string parsing).
fn format_value_conflict(conflict: &ValueConflict) -> String {
    let lead = conflict.lead();
    match conflict {
        ValueConflict::CachedDirectiveUsesBuiltinCommand { cached, .. } => {
            format!("{lead} — df.drop([{}], axis=1).", quoted_list(cached))
        }
        ValueConflict::AppendIncludesCachedDirectiveColumns { data, .. } => {
            if data.is_empty() {
                format!("{lead}.")
            } else {
                format!("{lead}, e.g. df.append(other[[{}]]).", quoted_list(data))
            }
        }
        ValueConflict::RetainedInHiddenMargin { .. } => format!("{lead} (max_lookback)"),
        ValueConflict::LabelOffTimeFrameGrid { interval, .. } => {
            format!("{lead}; use df.cumulate('{interval}')")
        }
    }
}

#[cfg(test)]
mod tests {
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use volas_core::{ValueConflict, VolasError};

    use super::pyerr;

    fn pyerr_value_message(err: VolasError) -> String {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let py_err = pyerr(err);
            assert!(py_err.is_instance_of::<PyValueError>(py));
            py_err.value(py).to_string()
        })
    }

    #[test]
    fn composed_io_detail_keeps_os_subclass_and_filename() {
        use pyo3::exceptions::PyFileNotFoundError;
        use volas_core::IoFailure;

        crate::entry_budget::initialize();
        Python::attach(|py| {
            let error = VolasError::Io(Box::new(IoFailure {
                errno: Some(2),
                message: "file missing".into(),
                path: "quotes.csv".into(),
            })).map_message(|message| format!("reading input: {message}"));
            let error = pyerr(error);
            assert!(error.is_instance_of::<PyFileNotFoundError>(py));
            let value = error.value(py);
            assert_eq!(value.getattr("errno").unwrap().extract::<i32>().unwrap(), 2);
            assert_eq!(value.getattr("strerror").unwrap().extract::<String>().unwrap(), "reading input: file missing");
            assert_eq!(value.getattr("filename").unwrap().extract::<String>().unwrap(), "quotes.csv");
        });
    }

    #[test]
    fn structured_conflict_keeps_its_python_hint_after_detail_mapping() {
        let conflict = VolasError::value_conflict(ValueConflict::RetainedInHiddenMargin {
            label: "20".into(),
        });
        let composed = conflict.map_message(|_| "unstructured detail".into());
        let message = pyerr_value_message(composed);
        assert!(message.contains("20"), "{message}");
        assert!(message.ends_with(" (max_lookback)"), "{message}");
    }

    #[test]
    fn formats_single_and_multiple_command_shadow_hints() {
        let single = VolasError::value_conflict(ValueConflict::CachedDirectiveUsesBuiltinCommand {
            column: "change".into(),
            command: "change".into(),
            cached: vec!["close*change".into()],
        });
        assert_eq!(
            pyerr_value_message(single),
            "cannot add column 'change': the cached directive 'close*change' uses the built-in \
             command 'change' under that name. Rename the new column, or drop the cached directive \
             first — df.drop(['close*change'], axis=1)."
        );

        let accbands =
            VolasError::value_conflict(ValueConflict::CachedDirectiveUsesBuiltinCommand {
                column: "accbands".into(),
                command: "accbands".into(),
                cached: vec!["-accbands".into()],
            });
        assert_eq!(
            pyerr_value_message(accbands),
            "cannot add column 'accbands': the cached directive '-accbands' uses the built-in \
             command 'accbands' under that name. Rename the new column, or drop the cached \
             directive first — df.drop(['-accbands'], axis=1)."
        );

        let multi = VolasError::value_conflict(ValueConflict::CachedDirectiveUsesBuiltinCommand {
            column: "change".into(),
            command: "change".into(),
            cached: vec!["a".into(), "b".into()],
        });
        assert_eq!(
            pyerr_value_message(multi),
            "cannot add column 'change': the cached directives 'a', 'b' use the built-in command \
             'change' under that name. Rename the new column, or drop the cached directives first \
             — df.drop(['a', 'b'], axis=1)."
        );
    }

    #[test]
    fn formats_cached_directive_append_hint() {
        let with_data =
            VolasError::value_conflict(ValueConflict::AppendIncludesCachedDirectiveColumns {
                cached: vec!["ema:2".into()],
                data: vec![
                    "open".into(),
                    "high".into(),
                    "low".into(),
                    "close".into(),
                    "volume".into(),
                ],
            });
        assert_eq!(
            pyerr_value_message(with_data),
            "cannot append columns ['ema:2']: they are cached directives that this DataFrame \
             computes itself. Select the data columns first, e.g. \
             df.append(other[['open', 'high', 'low', 'close', 'volume']])."
        );

        let no_data =
            VolasError::value_conflict(ValueConflict::AppendIncludesCachedDirectiveColumns {
                cached: vec!["ema:2".into()],
                data: vec![],
            });
        assert_eq!(
            pyerr_value_message(no_data),
            "cannot append columns ['ema:2']: they are cached directives that this DataFrame \
             computes itself. Select the data columns first."
        );
    }

    #[test]
    fn formats_hidden_margin_label_message_with_max_lookback() {
        let err = VolasError::value_conflict(ValueConflict::RetainedInHiddenMargin {
            label: "20".into(),
        });
        assert_eq!(
            pyerr_value_message(err),
            "cannot append label 20: an earlier row with that label is still retained in the \
             window's hidden margin (max_lookback)"
        );
    }

    #[test]
    fn formats_label_off_time_frame_grid_with_cumulate_hint() {
        let min5 = VolasError::value_conflict(ValueConflict::LabelOffTimeFrameGrid {
            interval: "5m".into(),
            label: "2024-01-01 00:01:00".into(),
        });
        assert_eq!(
            pyerr_value_message(min5),
            "time_frame 5m: label 2024-01-01 00:01:00 is not a period start; use df.cumulate('5m')"
        );

        let hour1 = VolasError::value_conflict(ValueConflict::LabelOffTimeFrameGrid {
            interval: "1h".into(),
            label: "2024-01-01 09:30:00".into(),
        });
        assert_eq!(
            pyerr_value_message(hour1),
            "time_frame 1h: label 2024-01-01 09:30:00 is not a period start; use df.cumulate('1h')"
        );
    }

    #[test]
    fn plain_value_error_passes_through_without_string_parsing() {
        let raw = "cannot append label 20: an earlier row with that label is still retained in \
                   the window's hidden margin";
        assert_eq!(pyerr_value_message(VolasError::Value(raw.into())), raw);
    }
}
