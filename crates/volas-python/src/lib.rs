//! PyO3 bindings: expose the `volas` kernel to Python as `volas_rs.DataFrame` /
//! `volas_rs.Series`, with stock-pandas-style directive indexing and a
//! pandas-compatible indexing surface (`.iloc`, `.index`, `.name`, label lookup).
//!
//! This crate is the only place pyo3 / numpy are used; all logic lives in the
//! `volas-core` / `volas-compute` / `volas-directive` crates.

use pyo3::prelude::*;

use volas_directive::parse;

#[cfg(test)]
#[path = "../tests/entry_budget/mod.rs"]
mod entry_budget;
#[cfg(test)]
mod adapter_contract_tests;

#[cfg(test)]
pub(crate) fn ensure_test_volas_rs(py: Python<'_>) -> PyResult<()> {
    let modules = py.import("sys")?.getattr("modules")?;
    if !modules.contains("volas_rs")? {
        let module = pyo3::types::PyModule::new(py, "volas_rs")?;
        volas_rs(&module)?;
        modules.set_item("volas_rs", &module)?;
    }
    Ok(())
}

mod array_detect;
mod array_like;
mod arrow;
mod cell_scalar;
mod coerce;
mod convert;
mod dlpack;
mod dlpack_tensor;
mod dt;
mod errors;
mod export_plan;
mod export_target;
mod format;
mod frame;
mod frame_access;
mod frame_bounded;
mod frame_budget;
mod frame_construct;
mod frame_derive;
mod frame_index;
mod frame_input;
mod frame_io;
mod frame_reduce;
mod frame_refresh;
mod frame_repr;
mod frame_reshape;
mod frame_row;
mod frame_transform;
mod frame_window;
mod isin;
mod masked_array;
mod numpy_array;
mod numpy_export;
mod numpy_input;
mod numpy_output;
mod pandas;
mod pandas_export;
mod pickle;
mod pickle_admit;
mod pyheap;
mod readers;
mod reduction;
mod scalar;
mod sequence;
mod series;
mod series_construct;
mod series_index;
mod series_io;
mod series_ops;
mod series_reduce;
mod series_repr;
mod series_reshape;
mod series_support;
mod series_transform;
mod timeframe;
mod timezone;
mod window;

use errors::{directive_pyerr, directive_value_err, pyerr};
use frame::PyDataFrame;
use frame_index::{DataFrameAt, DataFrameILoc, DataFrameIat, DataFrameLoc};
use frame_row::PyRow;
use frame_window::{PyEwmFrame, PyExpandingFrame, PyRollingFrame};
use readers::read_csv;
use scalar::{NaType, PyTimestamp};
use series::PySeries;
use series_index::{SeriesAt, SeriesILoc, SeriesIat, SeriesLoc};
use timeframe::PyTimeFrame;

/// Parse an optional printf-style `float_format` spec (shared by `to_csv` /
/// `to_string`), raising a `ValueError` on an unsupported form.
fn parse_ff(float_format: Option<&str>) -> PyResult<Option<volas_io::FloatFormat>> {
    float_format
        .map(volas_io::FloatFormat::parse)
        .transpose()
        .map_err(pyerr)
}

/// Convert epoch numbers or datetime strings to a datetime `Series`, mirroring
/// `pandas.to_datetime` (numeric epochs in `unit`, parsed strings, or a passthrough
/// datetime input). Accepts a volas `Series`, a 1-D NumPy array, or a list.
/// Use `errors="coerce"` to set values that fail conversion to NA.
/// Use `nan_to_na=True` to treat valid NaNs as NA at ingestion.
#[pyfunction]
#[pyo3(signature = (obj, unit = "ns", format = None, *, errors = "raise", nan_to_na = None))]
fn to_datetime(
    obj: &Bound<'_, PyAny>,
    unit: &str,
    format: Option<&str>,
    errors: &str,
    nan_to_na: Option<bool>,
) -> PyResult<PySeries> {
    crate::dt::convert_to_datetime(obj, unit, format, errors, nan_to_na)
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
    let node = volas_directive::parse_cst(directive).map_err(directive_pyerr)?;
    let form = volas_directive::bind_form(&node).map_err(directive_pyerr)?;
    Ok(volas_directive::stringify(&form))
}

/// Return the directive's lookback in rows for sizing a retained history margin.
/// The default KDJ lines use 27 rows of lookback and can publish from row zero.
///
/// Usage::
///
///     volas.directive_lookback('boll:20')   # -> 19
#[pyfunction]
fn directive_lookback(directive: &str) -> PyResult<usize> {
    // `parse` binds + validates, so a bad directive (e.g. `ma:0`) is rejected here
    // rather than yielding a "plausible" warm-up window that feeds a scheduler /
    // cache before execution fails.
    let node = parse(directive).map_err(directive_pyerr)?;
    // Frame-blind: reject an unknown command / sub-command or a bare sub-requiring name.
    volas_directive::check_bare(&node).map_err(directive_pyerr)?;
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
    let node = parse(directive).map_err(directive_pyerr)?;
    if let Some(columns) = columns {
        // Harness inventory facts use the same binding owner as execution. A physical
        // directive label is data at every nesting level, with no command warm-up.
        let mut by_identity =
            volas_core::SeededHashMap::with_capacity_and_hasher(columns.len(), Default::default());
        for col in &columns {
            by_identity
                .entry(volas_directive::live::namespace::data_identity(col))
                .or_insert(col.as_str());
        }
        let bound = volas_directive::bind_frame_resolved(&node, &|name| {
            by_identity.get(name).map(|&col| col.to_string())
        })
        .map_err(directive_pyerr)?;
        let reach = volas_directive::lookback::reach(&bound);
        let class = reach.history.class();
        let facts = pyo3::types::PyDict::new(py);
        facts.set_item("lookback", reach.lookback)?;
        facts.set_item("history_class", class)?;
        facts.set_item(
            "shadows",
            shadow.is_some_and(|name| {
                volas_directive::uses_command_shadow(
                    &bound,
                    &volas_directive::live::namespace::data_identity(name),
                )
            }),
        )?;
        return Ok(facts);
    }
    let node = match node.node() {
        Node::Name(name) => {
            std::rc::Rc::new(volas_directive::bind_command(name, None, &[], &[]).map_err(directive_pyerr)?)
        }
        _ => node,
    };
    let cmd = match node.node() {
        Node::Command(c) => c,
        _ => {
            return Err(directive_value_err(format!(
                "'{directive}' is not a command"
            )))
        }
    };
    let spec = cmd.args.spec();
    let facts = pyo3::types::PyDict::new(py);
    let history = match spec.history(&cmd.args) {
        History::Window | History::Counted => "window",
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
                Err(crate::errors::type_err(format!("No constructor defined for {name}")))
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
    m.py()
        .import("collections.abc")?
        .getattr("Mapping")?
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
    m.add_function(wrap_pyfunction!(read_csv, m)?)?;
    m.add_function(wrap_pyfunction!(to_datetime, m)?)?;
    m.add_function(wrap_pyfunction!(timezone::tz_database, m)?)?;
    m.add_function(wrap_pyfunction!(timezone::_read_tzpath, m)?)?;
    m.add_function(wrap_pyfunction!(timezone::_canonicalize_tz, m)?)?;
    m.add_function(wrap_pyfunction!(directive_stringify, m)?)?;
    m.add_function(wrap_pyfunction!(directive_lookback, m)?)?;
    m.add_function(wrap_pyfunction!(_directive_facts, m)?)?;
    m.add_function(wrap_pyfunction!(pickle::_unpickle, m)?)?;
    // Pickles name their reader as `volas_rs._unpickle` — the name the classes carry
    // (`module = "volas_rs"`) — whatever file layout the extension is installed in.
    m.getattr("_unpickle")?.setattr("__module__", "volas_rs")?;
    m.add_class::<NaType>()?;
    // Export the dtype enum and directive registry as vocabularies for contract tests.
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
