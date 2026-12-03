//! `pickle` / `copy` support for `DataFrame`, `Series`, `Row` and `Timestamp`, and the
//! one reader of their pickles (`volas_rs._unpickle`). `TimeFrame` and `NA` pickle by
//! reference to the object the module holds (see their classes), so both survive
//! `pickle`, `copy.copy` and `copy.deepcopy` as the very same object.
//!
//! # Wire format (version 1)
//!
//! Every object reduces to `(volas_rs._unpickle, (state,))`, `state` a `dict` of
//! builtins and NumPy arrays that always has:
//!
//! - `"format"`: the wire-format version, an `int` ([`FORMAT`]) — a reader refuses any
//!   other version instead of guessing;
//! - `"type"`: `"DataFrame"`, `"Series"`, `"Row"` or `"Timestamp"`.
//!
//! The parts, shared by the types:
//!
//! - a **column** is `(dtype, values, valid)`: the dtype name; a NumPy array of the
//!   stored values (`datetime64[ns]` as its int64 nanoseconds, `str` as a list); and
//!   `None` or a bool array, `False` where the cell is missing (int / bool / str);
//! - an **index** is `{"kind", "name", ...}`: `"range"` (`start`, `len`),
//!   `"integer_range"` (`start`, `step`, `len`), `"int64"`
//!   (`labels`), `"str"` (`labels`) or `"datetime"` (`labels` int64 nanoseconds, `tz`);
//! - a **zone** is `None` (naive), or its name (`"UTC"`, `"+08:00"`, an IANA key — the
//!   reader resolves the key in its own timezone database).
//!
//! `Timestamp`: `ns`, `tz`. `Series`: `name`, `column`, `index`. `Row`: `names`,
//! `columns`, `index` (its one row). `DataFrame`: `names`, `columns`, `index` (every
//! row it holds, a windowed frame's hidden margin included), then what makes it
//! continue exactly like the frame that was pickled:
//!
//! - `"volas"`: the version that wrote it. The states below are a version's own, so a
//!   frame that carries cached columns is read only by the version that wrote it;
//! - `"origin"`, `"stale_by_write"`, `"lead"` (`[(name, column)]`) and `"computed"` —
//!   per cached directive column its `name` (the canonical directive, bound again on
//!   reading), `valid_rows`, `since`, `first_present`, `state` (`(row, words)`),
//!   `state_before_last`, `checkpoint` (`at`, `state`, `raw`) and `lost`: the core
//!   frame's [`Continuation`];
//! - `"time_frame"`: `None`, or `label`, `default` / `cumulators` (the aggregators),
//!   `open` (the open period's fine bars: `names`, `columns`, `index`) and
//!   `refold_next`;
//! - `"window"`: `None`, or `window`, `max_lookback` and `declared`.

use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use volas_core::{
    Checkpoint, Column, ColumnView, ComputedContinuation, Continuation, DataFrame, Index, IndexKind,
    Series, StateWords, Tz, Validity, VolasError,
};

use crate::coerce::{numpy_bools, numpy_input, parse_dtype, Plain};
use crate::sequence::{sequence_items, sequence_with};
#[allow(unused_imports)]
use crate::*;

/// The wire-format version this build writes and reads (see the module docs).
pub(crate) const FORMAT: u32 = 1;

/// The version of volas that writes a pickle.
const VERSION: &str = env!("CARGO_PKG_VERSION");

/// A pickle that is not what [`FORMAT`] describes.
fn malformed(what: &str) -> PyErr {
    PyValueError::new_err(format!("not a volas pickle of format {FORMAT}: {what}"))
}

/// The entry `key` of a pickled state.
fn entry<'py>(state: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    state.get_item(key)?.ok_or_else(|| malformed(&format!("no {key:?} entry")))
}

/// A new state of `kind` (see the module docs).
fn state_of<'py>(py: Python<'py>, kind: &str) -> PyResult<Bound<'py, PyDict>> {
    let state = PyDict::new(py);
    state.set_item("format", FORMAT)?;
    state.set_item("type", kind)?;
    Ok(state)
}

/// `(volas_rs._unpickle, (state,))`: what every `__reduce__` returns.
fn reduced<'py>(state: Bound<'py, PyDict>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyDict>,))> {
    Ok((state.py().import("volas_rs")?.getattr("_unpickle")?, (state,)))
}

// --- the shared parts --------------------------------------------------------

/// The validity of `n` cells as the wire carries it: `None` when every cell is present.
fn valid_state(validity: &Validity, n: usize) -> Option<Vec<bool>> {
    validity.has_nulls().then(|| (0..n).map(|i| validity.is_valid(i)).collect())
}

fn column_state<'py>(py: Python<'py>, column: &Column) -> PyResult<Bound<'py, PyAny>> {
    let dense = Validity::dense();
    let (values, validity): (Bound<'py, PyAny>, &Validity) = match column.view() {
        ColumnView::F64(v) => (v.to_vec().into_pyarray(py).into_any(), &dense),
        ColumnView::F32(v) => (v.to_vec().into_pyarray(py).into_any(), &dense),
        ColumnView::Datetime(v) => (v.to_vec().into_pyarray(py).into_any(), &dense),
        ColumnView::I64(v, valid) => (v.to_vec().into_pyarray(py).into_any(), valid),
        ColumnView::I32(v, valid) => (v.to_vec().into_pyarray(py).into_any(), valid),
        ColumnView::Bool(v, valid) => (v.to_vec().into_pyarray(py).into_any(), valid),
        ColumnView::Str(v, valid) => {
            (PyList::new(py, (0..v.len()).map(|i| v.get(i)))?.into_any(), valid)
        }
    };
    let valid = valid_state(validity, column.len()).map(|bits| bits.into_pyarray(py));
    Ok((column.dtype().name(), values, valid).into_pyobject(py)?.into_any())
}

/// The values of a pickled array of `what` (named only in the error): a 1-D NumPy
/// array of `T`, admitted into Rust by the one NumPy input rule ([`numpy_input`]) —
/// whatever its layout.
fn words<T: Plain>(array: &Bound<'_, PyAny>, what: impl std::fmt::Display, storage: &str) -> PyResult<Vec<T>> {
    let admitted = numpy_input::<T>(array)?.ok_or_else(|| malformed(&format!("{what} are not a 1-D {storage} array")))?;
    admitted.into_vec()
}

/// `"{dtype} values"`, written only when an error names them.
struct ValuesOf<'a>(&'a str);

impl std::fmt::Display for ValuesOf<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} values", self.0)
    }
}

fn column_from_state(state: &Bound<'_, PyAny>) -> PyResult<Column> {
    let (dtype, values, valid): (String, Bound<'_, PyAny>, Option<Bound<'_, PyAny>>) = state.extract()?;
    use volas_core::DType;
    let kind = parse_dtype(&dtype)?;
    // only int / bool / str cells are ever missing apart from their values
    if valid.is_some() && matches!(kind, DType::F64 | DType::F32 | DType::Datetime) {
        return Err(malformed(&format!("a {dtype} column carries no validity")));
    }
    let validity = |n: usize| -> PyResult<Validity> {
        let Some(bits) = &valid else { return Ok(Validity::dense()) };
        let bits = numpy_bools(bits)?.ok_or_else(|| malformed("the validity is not a 1-D bool array"))?;
        if bits.len() != n {
            return Err(malformed(&format!("a validity of {} cells for {n} values", bits.len())));
        }
        Ok(Validity::from_valid_iter(n, bits))
    };
    let what = ValuesOf(&dtype);
    match kind {
        DType::F64 => Ok(Column::f64(words(&values, &what, "float64")?)),
        DType::F32 => Ok(Column::f32(words(&values, &what, "float32")?)),
        DType::Datetime => Ok(Column::datetime(words(&values, &what, "int64")?)),
        DType::I64 => {
            let v = words::<i64>(&values, &what, "int64")?;
            let valid = validity(v.len())?;
            Column::i64_with(v, valid).map_err(pyerr)
        }
        DType::I32 => {
            let v = words::<i32>(&values, &what, "int32")?;
            let valid = validity(v.len())?;
            Column::i32_with(v, valid).map_err(pyerr)
        }
        DType::Bool => {
            // read by byte value: a Rust `bool` is never formed from another byte
            let v = numpy_bools(&values)?.ok_or_else(|| malformed(&format!("{what} are not a 1-D bool array")))?;
            let valid = validity(v.len())?;
            Column::bool_with(v, valid).map_err(pyerr)
        }
        DType::Utf8 => {
            let cells = sequence_items::<String>(&values, "str values")?;
            let valid = validity(cells.len())?;
            Column::str_with(cells, valid).map_err(pyerr)
        }
    }
}

fn tz_state(tz: &Tz) -> Option<String> {
    tz.is_aware().then(|| tz.name())
}

fn tz_from_state(py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<Tz> {
    match state.extract::<Option<String>>()? {
        Some(name) => crate::timezone::parse(py, &name),
        None => Ok(Tz::Naive),
    }
}

fn index_state<'py>(py: Python<'py>, index: &Index) -> PyResult<Bound<'py, PyDict>> {
    let state = PyDict::new(py);
    state.set_item("name", index.name())?;
    match index.kind() {
        IndexKind::Range { start, len } => {
            state.set_item("kind", "range")?;
            state.set_item("start", start)?;
            state.set_item("len", len)?;
        }
        IndexKind::IntRange(labels) => {
            let (start, step, len) = labels.parts();
            state.set_item("kind", "integer_range")?;
            state.set_item("start", start)?;
            state.set_item("step", step)?;
            state.set_item("len", len)?;
        }
        IndexKind::Int64(labels) => {
            state.set_item("kind", "int64")?;
            state.set_item("labels", labels.to_vec().into_pyarray(py))?;
        }
        IndexKind::Str(labels) => {
            state.set_item("kind", "str")?;
            state.set_item("labels", PyList::new(py, labels.iter())?)?;
        }
        IndexKind::Datetime(labels, tz) => {
            state.set_item("kind", "datetime")?;
            state.set_item("labels", labels.to_vec().into_pyarray(py))?;
            state.set_item("tz", tz_state(tz))?;
        }
    }
    Ok(state)
}

fn index_from_state(state: &Bound<'_, PyAny>) -> PyResult<Index> {
    let state = state.cast::<PyDict>()?;
    let labels = || words::<i64>(&entry(state, "labels")?, "the index labels", "int64");
    let name = entry(state, "name")?.extract()?;
    let kind = match entry(state, "kind")?.extract::<String>()?.as_str() {
        "range" => IndexKind::Range { start: entry(state, "start")?.extract()?, len: entry(state, "len")?.extract()? },
        "integer_range" => return Index::integer_range(name, entry(state, "start")?.extract()?,
            entry(state, "step")?.extract()?, entry(state, "len")?.extract()?).map_err(pyerr),
        "int64" => IndexKind::Int64(labels()?.into()),
        "str" => IndexKind::Str(sequence_items::<String>(&entry(state, "labels")?, "index labels")?.into()),
        "datetime" => IndexKind::Datetime(labels()?.into(), tz_from_state(state.py(), &entry(state, "tz")?)?),
        other => return Err(malformed(&format!("index kind {other:?}"))),
    };
    Index::new(name, kind).map_err(pyerr)
}

/// The columns and index of `frame` into `state`: `names`, `columns`, `index`.
fn frame_state(state: &Bound<'_, PyDict>, frame: &DataFrame) -> PyResult<()> {
    let py = state.py();
    state.set_item("names", PyList::new(py, frame.names())?)?;
    let columns = frame.columns().iter().map(|column| column_state(py, column)).collect::<PyResult<Vec<_>>>()?;
    state.set_item("columns", columns)?;
    state.set_item("index", index_state(py, frame.index())?)
}

/// The frame `names` / `columns` / `index` of `state` describe — as tall as its index.
fn frame_from_state(state: &Bound<'_, PyDict>) -> PyResult<DataFrame> {
    let names = sequence_items::<String>(&entry(state, "names")?, "column labels")?;
    let columns = entry(state, "columns")?.try_iter()?.map(|c| column_from_state(&c?)).collect::<PyResult<Vec<_>>>()?;
    DataFrame::new(names, columns, Some(index_from_state(&entry(state, "index")?)?)).map_err(pyerr)
}

fn named_columns<'py>(py: Python<'py>, columns: &[(String, Column)]) -> PyResult<Vec<(String, Bound<'py, PyAny>)>> {
    columns.iter().map(|(name, column)| Ok((name.clone(), column_state(py, column)?))).collect()
}

/// Each `(name, column)` pair converted as it is read: no Python object is kept per
/// column.
fn named_columns_from_state(state: &Bound<'_, PyAny>) -> PyResult<Vec<(String, Column)>> {
    let read = |pair: Bound<'_, PyAny>| {
        let (name, column) = pair.extract::<(String, Bound<'_, PyAny>)>()?;
        Ok(std::ops::ControlFlow::Continue(Some((name, column_from_state(&column)?))))
    };
    sequence_with(state, "named columns", read).map(Option::unwrap_or_default)
}

/// A column read from a state was admitted where its values were read
/// ([`column_from_state`]): its pair is charged the slot and the name.
impl crate::sequence::Held for Column {}

/// An error a frame keeps (why a history has no checkpoint) as `(kind, message)`.
fn error_state(error: &VolasError) -> (&'static str, String) {
    match error {
        VolasError::ColumnNotFound(m) => ("column", m.clone()),
        VolasError::DType(m) => ("dtype", m.clone()),
        VolasError::Shape(m) => ("shape", m.clone()),
        VolasError::Index(m) => ("index", m.clone()),
        VolasError::Key(m) => ("key", m.clone()),
        VolasError::Overflow(m) => ("overflow", m.clone()),
        VolasError::Memory(m) => ("memory", m.clone()),
        VolasError::Parse(m) => ("parse", m.clone()),
        // no computation raises an I/O error; one would read back as its text
        VolasError::Value(_) | VolasError::Io(_) => ("value", match error {
            VolasError::Value(m) => m.clone(),
            other => other.to_string(),
        }),
    }
}

fn error_from_state((kind, message): (String, String)) -> VolasError {
    match kind.as_str() {
        "column" => VolasError::ColumnNotFound(message),
        "dtype" => VolasError::DType(message),
        "shape" => VolasError::Shape(message),
        "index" => VolasError::Index(message),
        "key" => VolasError::Key(message),
        "overflow" => VolasError::Overflow(message),
        "memory" => VolasError::Memory(message),
        "parse" => VolasError::Parse(message),
        _ => VolasError::Value(message),
    }
}

fn computed_state<'py>(py: Python<'py>, column: &ComputedContinuation) -> PyResult<Bound<'py, PyDict>> {
    let state = PyDict::new(py);
    state.set_item("name", &column.name)?;
    state.set_item("valid_rows", column.valid_rows)?;
    state.set_item("since", column.since)?;
    state.set_item("first_present", column.first_present)?;
    state.set_item("state", column.state.as_ref().map(|(at, words)| (*at, words.clone().into_pyarray(py))))?;
    state.set_item("state_before_last", column.state_before_last.as_ref().map(|words| words.clone().into_pyarray(py)))?;
    let checkpoint = match &column.checkpoint {
        Some(point) => {
            let held = PyDict::new(py);
            held.set_item("at", point.at)?;
            held.set_item("state", point.state.as_ref().map(|words| words.to_vec().into_pyarray(py)))?;
            held.set_item("raw", named_columns(py, &point.raw)?)?;
            Some(held)
        }
        None => None,
    };
    state.set_item("checkpoint", checkpoint)?;
    state.set_item("lost", column.lost.as_ref().map(error_state))?;
    Ok(state)
}

fn computed_from_state(state: &Bound<'_, PyAny>) -> PyResult<ComputedContinuation> {
    let state = state.cast::<PyDict>()?;
    let state_words = |value: Bound<'_, PyAny>| -> PyResult<Option<Vec<f64>>> {
        (!value.is_none()).then(|| words::<f64>(&value, "the state words", "float64")).transpose()
    };
    let carried: Option<(usize, Bound<'_, PyAny>)> = entry(state, "state")?.extract()?;
    let carried = carried.map(|(at, value)| Ok::<_, PyErr>((at, words::<f64>(&value, "the state words", "float64")?))).transpose()?;
    let checkpoint = match entry(state, "checkpoint")? {
        point if point.is_none() => None,
        point => {
            let point = point.cast::<PyDict>()?;
            Some(Checkpoint {
                at: entry(point, "at")?.extract()?,
                state: state_words(entry(point, "state")?)?.map(StateWords::from),
                raw: named_columns_from_state(&entry(point, "raw")?)?,
            })
        }
    };
    Ok(ComputedContinuation {
        name: entry(state, "name")?.extract()?,
        valid_rows: entry(state, "valid_rows")?.extract()?,
        since: entry(state, "since")?.extract()?,
        first_present: entry(state, "first_present")?.extract()?,
        state: carried,
        state_before_last: state_words(entry(state, "state_before_last")?)?,
        checkpoint,
        lost: entry(state, "lost")?.extract::<Option<(String, String)>>()?.map(error_from_state),
    })
}

// --- DataFrame ---------------------------------------------------------------

/// The directive cached column `name` (holding `held` values, when the frame has it)
/// computes, bound against the data columns of `data` — what a refresh of it continues.
/// The name is the canonical spelling of that directive, so it binds to itself, and the
/// column holds the dtype the directive's rows have over those columns (its rows over
/// none of them say which); anything else is not a frame's own.
fn rebind(data: &DataFrame, name: &str, held: Option<volas_core::DType>) -> PyResult<(volas_core::Directive, volas_core::Reach)> {
    let parsed = volas_directive::parse(name).map_err(directive_err)?;
    let bound = PyDataFrame::bind(data, &parsed, name)?;
    if volas_directive::stringify(&bound) != name {
        return Err(malformed(&format!("the cached column {name:?} is not the directive of that name")));
    }
    let computes = volas_directive::exec::execute(&data.slice_data(0, 0), &bound).map_err(value_err)?.dtype();
    if let Some(held) = held.filter(|&held| held != computes) {
        return Err(malformed(&format!("the cached column {name:?} holds {held} values, not the {computes} values its directive computes")));
    }
    let reach = volas_directive::lookback::reach(&bound);
    Ok((std::sync::Arc::new(bound), reach))
}

impl PyDataFrame {
    fn pickle_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let state = state_of(py, "DataFrame")?;
        state.set_item("volas", VERSION)?;
        frame_state(&state, &self.inner)?;
        let Continuation { origin, stale_by_write, lead, computed } = self.inner.continuation();
        state.set_item("origin", origin)?;
        state.set_item("stale_by_write", stale_by_write)?;
        state.set_item("lead", named_columns(py, &lead)?)?;
        state.set_item("computed", computed.iter().map(|c| computed_state(py, c)).collect::<PyResult<Vec<_>>>()?)?;
        let time_frame = match &self.tf {
            Some(tf) => {
                let (frame, cumulators, open, refold_next) = tf.carried();
                let (default, by_name) = cumulators.assignments();
                let held = PyDict::new(py);
                held.set_item("label", frame.label())?;
                held.set_item("default", default.name())?;
                held.set_item("cumulators", by_name.into_iter().map(|(name, agg)| (name, agg.name())).collect::<Vec<_>>())?;
                let bars = match open {
                    Some(bars) => {
                        let open = PyDict::new(py);
                        frame_state(&open, bars)?;
                        Some(open)
                    }
                    None => None,
                };
                held.set_item("open", bars)?;
                held.set_item("refold_next", refold_next)?;
                Some(held)
            }
            None => None,
        };
        state.set_item("time_frame", time_frame)?;
        let window = match &self.window {
            Some(w) => {
                let held = PyDict::new(py);
                held.set_item("window", w.window)?;
                held.set_item("max_lookback", w.lookback)?;
                held.set_item("declared", w.declared())?;
                Some(held)
            }
            None => None,
        };
        state.set_item("window", window)?;
        Ok(state)
    }

    fn from_pickle_state(state: &Bound<'_, PyDict>) -> PyResult<PyDataFrame> {
        let frame = frame_from_state(state)?;
        let computed = entry(state, "computed")?.try_iter()?.map(|c| computed_from_state(&c?)).collect::<PyResult<Vec<_>>>()?;
        let written: String = entry(state, "volas")?.extract()?;
        if !computed.is_empty() && written != VERSION {
            let names = computed.iter().map(|c| format!("'{}'", c.name)).collect::<Vec<_>>().join(", ");
            return Err(PyValueError::new_err(format!(
                "this pickled DataFrame was written by volas {written} and this is volas {VERSION}: \
                 its cached directive columns [{names}] carry state only the writing version reads. \
                 Re-create them here: in volas {written}, pickle the frame without them \
                 (df.drop([{names}], axis=1)), then load it and compute them again."
            )));
        }
        // each cached column bound again, against the data columns only (as it was cached)
        let data: Vec<String> = frame.names().iter().filter(|n| !computed.iter().any(|c| &c.name == *n)).cloned().collect();
        let data = frame.select(&data).map_err(pyerr)?;
        let held = |name: &str| frame.column(name).ok().map(|column| column.dtype());
        let bound = computed.iter().map(|c| Ok((c.name.clone(), rebind(&data, &c.name, held(&c.name))?))).collect::<PyResult<Vec<_>>>()?;
        let continuation = Continuation {
            origin: entry(state, "origin")?.extract()?,
            stale_by_write: entry(state, "stale_by_write")?.extract()?,
            lead: named_columns_from_state(&entry(state, "lead")?)?,
            computed,
        };
        let inner = frame
            .with_continuation(
                continuation,
                |name| {
                    let (_, (directive, reach)) = bound.iter().find(|(n, _)| n == name).expect("every cached column is bound");
                    Ok((directive.clone(), *reach))
                },
                |directive, words| {
                    let node = directive.downcast_ref::<volas_directive::Ast>().expect("bound by rebind");
                    volas_directive::exec::admits_state(node, words)
                },
            )
            .map_err(pyerr)?;
        PyDataFrame::validate_schema(&inner)?;
        let tf = match entry(state, "time_frame")? {
            held if held.is_none() => None,
            held => {
                let held = held.cast::<PyDict>()?;
                let agg = |name: String| volas_time::Agg::from_name(&name).map_err(pyerr);
                let by_name = sequence_items::<(String, String)>(&entry(held, "cumulators")?, "cumulators")?;
                let by_name = by_name.into_iter().map(|(column, name)| Ok((column, agg(name)?))).collect::<PyResult<Vec<_>>>()?;
                let cumulators = volas_time::AggSpec::from_assignments(agg(entry(held, "default")?.extract()?)?, by_name);
                let open = match entry(held, "open")? {
                    bars if bars.is_none() => None,
                    bars => Some(frame_from_state(bars.cast::<PyDict>()?)?),
                };
                let frame = volas_time::TimeFrame::from_label(&entry(held, "label")?.extract::<String>()?).map_err(pyerr)?;
                Some(Box::new(TfState::restored(&inner, frame, cumulators, open, entry(held, "refold_next")?.extract()?)?))
            }
        };
        let window = match entry(state, "window")? {
            held if held.is_none() => None,
            held => {
                let held = held.cast::<PyDict>()?;
                Some(WindowState::restored(
                    entry(held, "window")?.extract()?,
                    entry(held, "max_lookback")?.extract()?,
                    sequence_items(&entry(held, "declared")?, "lookback directives")?,
                )?)
            }
        };
        let frame = PyDataFrame { inner, tf, window };
        frame.admit_restored_window()?;
        Ok(frame)
    }
}

#[pymethods]
impl PyDataFrame {
    /// `copy.copy(df)`: `df.copy()`.
    fn __copy__(&self) -> PyDataFrame {
        self.copy()
    }

    /// `copy.deepcopy(df)`: `df.copy()` — a frame's buffers are copy-on-write, so the
    /// copy is independent without duplicating them.
    fn __deepcopy__(&self, memo: &Bound<'_, PyAny>) -> PyDataFrame {
        let _ = memo; // nothing nested to memoize: the buffers are shared, copy-on-write
        self.copy()
    }

    /// `pickle` support: the frame as [`pickle_state`](Self::pickle_state) describes it
    /// — every row it holds, its cached directive columns with their values and
    /// continuation, its time-frame and window state — read back by `_unpickle` as a
    /// frame that continues exactly like `df.copy()`.
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyDict>,))> {
        // a cached column that would not bind again must fail here, not on reading
        let data = self.inner.select(&self.inner.data_names()).map_err(pyerr)?;
        for name in self.inner.names().iter().filter(|n| self.inner.is_computed(n)) {
            rebind(&data, name, self.inner.column(name).ok().map(|column| column.dtype()))?;
        }
        reduced(self.pickle_state(py)?)
    }
}

// --- Series / Row / Timestamp ------------------------------------------------

#[pymethods]
impl PySeries {
    /// `copy.copy(s)`: `s.copy()`.
    fn __copy__(&self) -> PyResult<PySeries> {
        self.copy()
    }

    /// `copy.deepcopy(s)`: `s.copy()` (the values are copy-on-write).
    fn __deepcopy__(&self, memo: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        let _ = memo;
        self.copy()
    }

    /// `pickle` support: the name, the values in their dtype and the index.
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyDict>,))> {
        let state = state_of(py, "Series")?;
        state.set_item("name", self.inner.name())?;
        state.set_item("column", column_state(py, self.inner.data())?)?;
        state.set_item("index", index_state(py, self.inner.index())?)?;
        reduced(state)
    }
}

#[pymethods]
impl PyRow {
    /// `copy.copy(row)`: the same record (a Row is immutable).
    fn __copy__(&self) -> PyRow {
        PyRow { inner: self.inner.clone() }
    }

    /// `copy.deepcopy(row)`: the same record (a Row is immutable).
    fn __deepcopy__(&self, memo: &Bound<'_, PyAny>) -> PyRow {
        let _ = memo;
        self.__copy__()
    }

    /// `pickle` support: the row's label and its typed cells.
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyDict>,))> {
        let state = state_of(py, "Row")?;
        frame_state(&state, &self.inner)?;
        reduced(state)
    }
}

#[pymethods]
impl PyTimestamp {
    /// `pickle` / `copy` support: the instant and its zone.
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyDict>,))> {
        let state = state_of(py, "Timestamp")?;
        state.set_item("ns", self.ns)?;
        state.set_item("tz", tz_state(&self.tz))?;
        reduced(state)
    }
}

/// Rebuild a pickled volas object from its state (see the module docs): the one
/// reader of every `__reduce__` above. Not for direct use.
#[pyfunction]
pub(crate) fn _unpickle(py: Python<'_>, state: &Bound<'_, PyDict>) -> PyResult<Py<PyAny>> {
    let format: u32 = entry(state, "format")?.extract()?;
    if format != FORMAT {
        return Err(PyValueError::new_err(format!(
            "this volas pickle is of format {format}; volas {VERSION} reads format {FORMAT} only"
        )));
    }
    let kind: String = entry(state, "type")?.extract()?;
    match kind.as_str() {
        "DataFrame" => Ok(Py::new(py, PyDataFrame::from_pickle_state(state)?)?.into_any()),
        "Series" => {
            let index = std::sync::Arc::new(index_from_state(&entry(state, "index")?)?);
            let column = column_from_state(&entry(state, "column")?)?;
            let inner = Series::new(entry(state, "name")?.extract()?, column, index).map_err(pyerr)?;
            Ok(Py::new(py, PySeries { inner })?.into_any())
        }
        "Row" => {
            let inner = frame_from_state(state)?;
            if inner.height() != 1 {
                return Err(malformed("a Row of other than one row"));
            }
            Ok(Py::new(py, PyRow { inner })?.into_any())
        }
        "Timestamp" => {
            let ns: i64 = entry(state, "ns")?.extract()?;
            // the missing-instant sentinel is no Timestamp
            let ns = volas_core::datetime::instant(Some(ns)).map_err(pyerr)?;
            Ok(Py::new(py, PyTimestamp { ns, tz: tz_from_state(py, &entry(state, "tz")?)? })?.into_any())
        }
        other => Err(malformed(&format!("type {other:?}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kept_error_reads_back_as_itself() {
        for error in [
            VolasError::ColumnNotFound("c".into()),
            VolasError::DType("d".into()),
            VolasError::Shape("s".into()),
            VolasError::Index("i".into()),
            VolasError::Key("k".into()),
            VolasError::Value("v".into()),
            VolasError::Overflow("o".into()),
            VolasError::Memory("allocation".into()),
            VolasError::Parse("p".into()),
        ] {
            let (kind, message) = error_state(&error);
            assert_eq!(error_from_state((kind.to_string(), message)), error);
        }
        // an I/O failure is no computation's error: it reads back as its text
        let io = VolasError::io(&std::io::Error::other("closed"), std::path::Path::new("a.csv"));
        let (kind, message) = error_state(&io);
        assert_eq!(error_from_state((kind.to_string(), message)), VolasError::Value(io.to_string()));
    }
}
