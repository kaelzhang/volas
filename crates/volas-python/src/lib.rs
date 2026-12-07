//! PyO3 bindings: expose the `volas` kernel to Python as `volas_rs.DataFrame` /
//! `volas_rs.Series`, with stock-pandas-style directive indexing and a
//! pandas-compatible indexing surface (`.iloc`, `.index`, `.name`, label lookup).
//!
//! This crate is the only place pyo3 / numpy are used; all logic lives in the
//! `volas-core` / `volas-compute` / `volas-directive` crates.

use volas_core::ColumnView;
use std::sync::Arc;

use pyo3::create_exception;
use pyo3::exceptions::{PyKeyError, PyMemoryError, PyOSError, PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use volas_core::{datetime, Column, Index, Series, VolasError};
use volas_directive::parse;

#[cfg(test)]
#[path = "../tests/entry_budget/mod.rs"]
mod entry_budget;

mod format;
mod readers;
mod reduction;
mod timeframe;
mod timezone;

use format::parse_float_format;
use readers::read_csv;
use timeframe::PyTimeFrame;

// --- helpers ---------------------------------------------------------------

pub(crate) fn pyerr(e: VolasError) -> PyErr {
    match e {
        VolasError::ColumnNotFound(n) => PyKeyError::new_err(format!("column \"{n}\" not found")),
        VolasError::Key(m) => PyKeyError::new_err(m),
        VolasError::DType(m) => PyTypeError::new_err(m),
        VolasError::Overflow(m) => PyOverflowError::new_err(m),
        VolasError::Memory(m) => PyMemoryError::new_err(m),
        VolasError::Shape(m)
        | VolasError::Index(m)
        | VolasError::Value(m)
        | VolasError::Parse(m) => PyValueError::new_err(m),
        // `OSError(errno, strerror, filename)`: Python picks the subclass the error
        // number names (`FileNotFoundError`, `PermissionError`, `IsADirectoryError`, …).
        VolasError::Io(failure) => PyOSError::new_err((failure.errno, failure.message, failure.path)),
    }
}

// Typed directive exceptions (both subclass ValueError, so existing
// `except ValueError` keeps working while callers can catch the specific type).
create_exception!(
    volas_rs,
    DirectiveError,
    PyValueError,
    "Base class for volas directive errors."
);
create_exception!(
    volas_rs,
    DirectiveSyntaxError,
    DirectiveError,
    "A directive string could not be parsed (with line / column)."
);
create_exception!(
    volas_rs,
    DirectiveValueError,
    DirectiveError,
    "A directive has an unknown command / sub-command or an invalid argument."
);

/// Map a `parse` error to its typed exception. `parse` now both tokenizes and
/// binds, so a tokenizer failure (`VolasError::Parse`, annotated with line /
/// column) is a `DirectiveSyntaxError`, while a well-formed directive with an
/// unknown command / sub-command or an invalid argument is a `DirectiveValueError`.
fn directive_err(e: VolasError) -> PyErr {
    match e {
        VolasError::Parse(m) => DirectiveSyntaxError::new_err(m),
        e => value_err(e),
    }
}

/// Map a directive execution error to `DirectiveValueError`.
fn value_err(e: VolasError) -> PyErr {
    match e {
        VolasError::Value(m) => DirectiveValueError::new_err(m),
        VolasError::ColumnNotFound(n) => {
            DirectiveValueError::new_err(format!("column \"{n}\" not found"))
        }
        other => pyerr(other),
    }
}

/// The bound directive a cached column computes (only this binding caches columns, each
/// under its frame-bound [`volas_directive::Ast`]).
fn bound_directive(directive: &volas_core::Directive) -> &volas_directive::Ast {
    directive
        .downcast_ref::<volas_directive::Ast>()
        .expect("a cached column's directive is a bound volas_directive::Ast")
}

mod array_like;
mod arrow;
mod cell_scalar;
mod coerce;
mod convert;
mod dlpack;
mod dlpack_tensor;
mod dt;
mod export_target;
mod frame;
mod frame_access;
mod frame_bounded;
mod frame_construct;
mod frame_derive;
mod frame_index;
mod frame_identity;
mod frame_io;
mod frame_reduce;
mod frame_refresh;
mod frame_repr;
mod frame_reshape;
mod frame_row;
mod frame_tf;
mod frame_transform;
mod frame_window;
mod scalar;
mod sequence;
mod series;
mod series_index;
mod series_construct;
mod series_io;
mod series_ops;
mod series_reduce;
mod series_repr;
mod series_reshape;
mod series_support;
mod series_transform;
mod window;

pub(crate) use cell_scalar::{scalar_to_column, CellScalar};
pub(crate) use coerce::*;
pub(crate) use convert::*;
pub(crate) use export_target::ExportTarget;
pub(crate) use numpy_export::{
    column_into_numpy, column_to_numpy, column_to_numpy_with, columns_to_numpy_with,
};
pub(crate) use frame::*;
pub(crate) use frame_bounded::{LookbackBound, WindowState};
pub(crate) use frame_derive::{uncarried_cached, RowSel, TfDerivation};
pub(crate) use frame_index::*;
pub(crate) use frame_row::*;
pub(crate) use frame_tf::{TfState, TfWrite};
pub(crate) use frame_window::{PyEwmFrame, PyExpandingFrame, PyRollingFrame};
pub(crate) use scalar::*;
pub(crate) use series::*;
pub(crate) use series_index::*;
pub(crate) use series_support::*;
pub(crate) use volas_directive::Replayer;

/// Parse an optional printf-style `float_format` spec (shared by `to_csv` /
/// `to_string`), raising a `ValueError` on an unsupported form.
fn parse_ff(float_format: Option<&str>) -> PyResult<Option<(Option<usize>, char)>> {
    match float_format {
        Some(f) => Ok(Some(parse_float_format(f).ok_or_else(|| {
            PyValueError::new_err(format!(
                "unsupported float_format \"{f}\": expected %[.N]f, %[.N]e or %[.N]g with N <= {}",
                format::MAX_FLOAT_PRECISION
            ))
        })?)),
        None => Ok(None),
    }
}

/// Convert epoch numbers or datetime strings to a datetime `Series`, mirroring
/// `pandas.to_datetime` (numeric epochs in `unit`, parsed strings, or a passthrough
/// datetime input). Accepts a volas `Series`, a 1-D NumPy array, or a list.
#[pyfunction]
#[pyo3(signature = (obj, unit = "ns", format = None))]
fn to_datetime(obj: &Bound<'_, PyAny>, unit: &str, format: Option<&str>) -> PyResult<PySeries> {
    use crate::frame_input::{ColumnPlan, FrameBudget};
    let (col, name, index) = match borrowed::<PySeries>(obj)? {
        Some(s) => (
            s.inner.data().clone(),
            s.inner.name().map(str::to_owned),
            Arc::clone(s.inner.index()),
        ),
        None => {
            let (mut plans, _) = FrameBudget::plan(std::slice::from_ref(obj), None)?;
            let plan = plans.pop().expect("one input, one plan");
            let b = plan.budget();
            if b.peak > u128::from(volas_core::host_memory()) {
                plan.admit_single()?;
            }
            if b.dtype != Some(volas_core::DType::Datetime) {
                let output_bytes = (b.rows as u128).saturating_mul(8);
                let peak = b.peak.max(b.retained.saturating_add(output_bytes));
                volas_core::admit_bytes(b.rows, peak, "datetime values").map_err(pyerr)?;
            }
            let col = plan.build(volas_core::host_memory())?;
            let n = col.len();
            (col, None, Arc::new(Index::new(None, volas_core::IndexKind::Range { start: 0, len: n }).map_err(pyerr)?))
        }
    };
    let converted = match col.view() {
        ColumnView::Datetime(_) => col,
        ColumnView::Str(v, val) => match format {
            // An explicit format parses faster and unambiguously (pandas `format=`).
            // A missing (NA) cell maps to NaT, not parsed from its "" placeholder.
            Some(fmt) => {
                volas_core::admit_bytes(v.len(), (v.len() as u128).saturating_mul(8), "datetime values")
                    .map_err(pyerr)?;
                let parser = datetime::Strptime::new(fmt);
                let ns = v
                    .iter()
                    .enumerate()
                    .map(|(i, s)| {
                        // a missing (NA) or empty/blank cell -> NaT, like the
                        // default path; a non-empty value must match the format.
                        if !val.is_valid(i) || s.trim().is_empty() || datetime::is_nat_text(s) {
                            return Ok(i64::MIN);
                        }
                        parser.parse(s).map_err(pyerr)
                    })
                    .collect::<PyResult<Vec<i64>>>()?;
                Column::datetime(ns)
            }
            None => col.to_datetime().map_err(pyerr)?,
        },
        _ => col.epoch_to_datetime_rounded(unit).map_err(pyerr)?,
    };
    Ok(PySeries {
        inner: Series::new(name, converted, index).map_err(pyerr)?,
    })
}

/// Get the canonical full name of a `directive` — the actual column name volas caches it
/// under. The command name is lowercased, arguments are written as their values, and
/// default arguments / series are dropped: every spelling of a directive has one name.
///
/// Usage::
///
///     volas.directive_stringify('MACD:12,26')   # -> "macd"
#[pyfunction]
fn directive_stringify(directive: &str) -> PyResult<String> {
    // Bound as a form: every supplied argument bound (so the name is the cache column's),
    // an absent required one left absent, so a valid but argument-incomplete form like
    // `donchian.upper` still canonicalizes to its name; an unknown command / sub-command
    // or a bare sub-requiring name is rejected.
    let node = volas_directive::parse_cst(directive).map_err(directive_err)?;
    let form = volas_directive::bind_form(&node).map_err(value_err)?;
    Ok(volas_directive::stringify(&form))
}

/// Get the lookback period of a `directive` — the minimum number of prior rows it needs
/// before it can emit a (non-NaN) value.
///
/// Usage::
///
///     volas.directive_lookback('boll:20')   # -> 19
#[pyfunction]
fn directive_lookback(directive: &str) -> PyResult<usize> {
    // `parse` binds + validates, so a bad directive (e.g. `ma:0`) is rejected here
    // rather than yielding a "plausible" warm-up window that feeds a scheduler /
    // cache before execution fails.
    let node = parse(directive).map_err(directive_err)?;
    // Frame-blind: reject an unknown command / sub-command or a bare sub-requiring name.
    volas_directive::check_bare(&node).map_err(value_err)?;
    Ok(volas_directive::lookback::lookback(&node))
}

/// The structural facts of a command line, as its spec states them (an audit anchor):
/// `history` (`'window'` / `'accumulating'` / `'recursive'` under the directive's
/// arguments), `accumulates` (a running accumulator by kind), `resume` (`'recompute'` /
/// `'rows'` / `'step'`), `position` (a row-position output) and `bare` (usable as a bare
/// name). Without `columns`, `directive` is one command, explicit or bare. With
/// `columns`, it is any expression: returns its bound lookback / history class and
/// whether adding `shadow` would change a command dependency of that binding.
#[pyfunction]
#[pyo3(signature = (directive, columns=None, shadow=None))]
fn _directive_facts<'py>(
    py: Python<'py>,
    directive: &str,
    columns: Option<&Bound<'py, PyAny>>,
    shadow: Option<&str>,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let columns = crate::sequence::optional_argument_strings(columns, "columns", "column labels")?;
    use volas_directive::spec::{History, Resume};
    use volas_directive::types::Node;
    let node = parse(directive).map_err(directive_err)?;
    if let Some(columns) = columns {
        // Harness inventory facts use the same binding owner as execution. A physical
        // directive label is data at every nesting level, with no command warm-up.
        let mut by_identity = volas_core::SeededHashMap::with_capacity_and_hasher(columns.len(), Default::default());
        for col in &columns {
            by_identity.entry(crate::frame_identity::data_identity(col)).or_insert(col.as_str());
        }
        let bound = volas_directive::bind_frame_resolved(&node, &|name| {
            by_identity.get(name).map(|&col| col.to_string())
        }, directive).map_err(directive_err)?;
        let reach = volas_directive::lookback::reach(&bound);
        let class = reach.history.class();
        let facts = pyo3::types::PyDict::new(py);
        facts.set_item("lookback", reach.lookback)?;
        facts.set_item("history_class", class)?;
        facts.set_item("shadows", shadow.is_some_and(|name| {
            volas_directive::uses_command_shadow(&bound, &crate::frame_identity::data_identity(name))
        }))?;
        return Ok(facts);
    }
    let node = match node.node() {
        Node::Name(name) => std::rc::Rc::new(
            volas_directive::bind_command(name, None, &[], &[]).map_err(value_err)?,
        ),
        _ => node,
    };
    let cmd = match node.node() {
        Node::Command(c) => c,
        _ => {
            return Err(DirectiveValueError::new_err(format!(
                "'{directive}' is not a command"
            )))
        }
    };
    let spec = cmd.args.spec();
    let facts = pyo3::types::PyDict::new(py);
    let history = match spec.history(&cmd.args) {
        History::Window => "window",
        History::Accumulating => "accumulating",
        History::Recursive => "recursive",
    };
    let resume = match spec.resume(&cmd.args) {
        Resume::Recompute => "recompute",
        Resume::Rows => "rows",
        Resume::Step => "step",
    };
    facts.set_item("history", history)?;
    facts.set_item("accumulates", spec.accumulates())?;
    facts.set_item("resume", resume)?;
    facts.set_item("position", spec.emits_position())?;
    facts.set_item("bare", volas_directive::is_bare_command(&cmd.name))?;
    Ok(facts)
}

// These types are created by volas factories and accessors. Own the constructor
// error at the binding boundary so it is the same for every direct call.
macro_rules! factory_only {
    ($($class:ty),+ $(,)?) => {$(
        #[pymethods]
        impl $class {
            #[new]
            #[classmethod]
            #[pyo3(signature = (*_args, **_kwargs), text_signature = None)]
            fn reject_new(
                class: &Bound<'_, pyo3::types::PyType>,
                _args: &Bound<'_, pyo3::types::PyTuple>,
                _kwargs: Option<&Bound<'_, pyo3::types::PyDict>>,
            ) -> PyResult<Self> {
                let name = class.name()?;
                Err(PyTypeError::new_err(format!("No constructor defined for {name}")))
            }
        }
    )+};
}

factory_only!(
    PySeries,
    PyRow,
    PyTimeFrame,
    NaType,
    DataFrameILoc,
    DataFrameLoc,
    DataFrameIat,
    DataFrameAt,
    SeriesILoc,
    SeriesLoc,
    SeriesIat,
    SeriesAt,
    window::PyRolling,
    window::PyExpanding,
    window::PyEwm,
    dt::PyDt,
    PyRollingFrame,
    PyExpandingFrame,
    PyEwmFrame,
);

/// The compiled module backing the `volas` package.
#[pymodule(gil_used = true)]
fn volas_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDataFrame>()?;
    m.add_class::<PySeries>()?;
    m.add_class::<PyRow>()?;
    m.py().import("collections.abc")?.getattr("Mapping")?
        .call_method1("register", (m.py().get_type::<PyRow>(),))?;
    m.add_class::<PyTimestamp>()?;
    m.add_class::<dt::PyDt>()?;
    m.add_class::<DataFrameILoc>()?;
    m.add_class::<DataFrameLoc>()?;
    m.add_class::<DataFrameIat>()?;
    m.add_class::<DataFrameAt>()?;
    m.add_class::<SeriesILoc>()?;
    m.add_class::<SeriesLoc>()?;
    m.add_class::<SeriesIat>()?;
    m.add_class::<SeriesAt>()?;
    m.add_class::<window::PyRolling>()?;
    m.add_class::<window::PyExpanding>()?;
    m.add_class::<window::PyEwm>()?;
    m.add_class::<PyRollingFrame>()?;
    m.add_class::<PyExpandingFrame>()?;
    m.add_class::<PyEwmFrame>()?;
    m.add_class::<PyTimeFrame>()?;
    m.add("DirectiveError", m.py().get_type::<DirectiveError>())?;
    m.add(
        "DirectiveSyntaxError",
        m.py().get_type::<DirectiveSyntaxError>(),
    )?;
    m.add(
        "DirectiveValueError",
        m.py().get_type::<DirectiveValueError>(),
    )?;
    m.add_function(wrap_pyfunction!(read_csv, m)?)?;
    m.add_function(wrap_pyfunction!(to_datetime, m)?)?;
    m.add_function(wrap_pyfunction!(timezone::tz_database, m)?)?;
    m.add_function(wrap_pyfunction!(directive_stringify, m)?)?;
    m.add_function(wrap_pyfunction!(directive_lookback, m)?)?;
    m.add_function(wrap_pyfunction!(_directive_facts, m)?)?;
    m.add_function(wrap_pyfunction!(pickle::_unpickle, m)?)?;
    // Pickles name their reader as `volas_rs._unpickle` — the name the classes carry
    // (`module = "volas_rs"`) — whatever file layout the extension is installed in.
    m.getattr("_unpickle")?.setattr("__module__", "volas_rs")?;
    m.add_class::<NaType>()?;
    // Machine-readable vocabularies for the systematic audit's external anchors
    //: the dtype set is generated FROM the Rust enum (a new dtype
    // auto-extends the audit matrix), and the directive command list comes from
    // the spec.rs registry (no hand-written command vocabulary).
    m.add(
        "_dtypes",
        volas_core::DType::ALL
            .iter()
            .map(|d| d.name().to_string())
            .collect::<Vec<_>>(),
    )?;
    m.add(
        "_directive_commands",
        volas_directive::spec::COMMANDS.to_vec(),
    )?;
    // The commands usable as a bare name when no column occupies that name.
    m.add(
        "_directive_bare_commands",
        volas_directive::spec::COMMANDS
            .iter()
            .copied()
            .filter(|c| volas_directive::is_bare_command(c))
            .collect::<Vec<_>>(),
    )?;
    let missing = scalar::NA_SINGLETON.get_or_try_init(m.py(), || {
        Py::new(m.py(), scalar::NaType).map(|v| v.into_any())
    })?;
    m.add("NA", missing)?;
    Ok(())
}

mod frame_input;
mod masked_array;
mod numpy_array;
mod numpy_export;
mod numpy_output;
mod pandas;
mod pickle;
mod pickle_admit;
mod pickle_continuation;
