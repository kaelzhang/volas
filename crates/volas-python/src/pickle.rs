//! `pickle` / `copy` support for `DataFrame`, `Series`, `Row` and `Timestamp`, and the
//! one reader of their pickles (`volas_rs._unpickle`). `TimeFrame` and `NA` pickle by
//! reference to the object the module holds (see their classes), so both survive
//! `pickle`, `copy.copy` and `copy.deepcopy` as the very same object.
//!
//! # Wire format (version 5)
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
//! - `"origin"`, `"stale_by_write"`, `"lead_rows"`, `"lead"` (`[(name, column)]`) and `"computed"` —
//!   per cached directive column its `name` (the canonical directive, bound again on
//!   reading), `valid_rows`, `since`, `first_present`, `state` (`(row, words)`),
//!   `state_before_last`, `checkpoint` (`at`, `state`, `raw_rows`, `raw`) and `lost`: the core
//!   frame's [`Continuation`];
//! - `"time_frame"`: `None`, or `label`, `default`, `ohlcv_defaults` (a required bool),
//!   `cumulators` (all effective assignments, including each OHLCV name when the
//!   flag is true),
//!   `open` (the open period's fine bars: `names`, `columns`, `index`) and
//!   `refold_next`;
//! - `"window"`: `None`, or `window`, `max_lookback` and `declared`.

use std::collections::{HashMap, HashSet};

use crate::numpy_array::from_vec;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};
use volas_core::{
    Carried, Column, ColumnView, ComputedContinuation, Continuation, DataFrame, Index,
    IndexKind, Series, Tz, Validity, VolasError,
};

use crate::pickle_admit::{
    budgeted_str_items, budgeted_str_pairs, ColumnPlan, FramePlan, IndexPlan, PickleBudget,
};
use crate::pickle_continuation::{admit_origin_range, ComputedPlan, LeadPlan};
use crate::sequence::sequence_iter;
#[allow(unused_imports)]
use crate::*;

/// The wire-format version this build writes and reads (see the module docs).
pub(crate) const FORMAT: u32 = 5;

/// The version of volas that writes a pickle.
const VERSION: &str = env!("CARGO_PKG_VERSION");

/// A pickle that is not what [`FORMAT`] describes.
pub(crate) fn malformed(what: &str) -> PyErr {
    PyValueError::new_err(format!("not a volas pickle of format {FORMAT}: {what}"))
}

/// The entry `key` of a pickled state.
pub(crate) fn entry<'py>(state: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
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
        ColumnView::F64(v) => (from_vec(py, v.to_vec())?.into_any(), &dense),
        ColumnView::F32(v) => (from_vec(py, v.to_vec())?.into_any(), &dense),
        ColumnView::Datetime(v) => (from_vec(py, v.to_vec())?.into_any(), &dense),
        ColumnView::I64(v, valid) => (from_vec(py, v.to_vec())?.into_any(), valid),
        ColumnView::I32(v, valid) => (from_vec(py, v.to_vec())?.into_any(), valid),
        ColumnView::Bool(v, valid) => (from_vec(py, v.to_vec())?.into_any(), valid),
        ColumnView::Str(v, valid) => {
            (PyList::new(py, (0..v.len()).map(|i| v.get(i)))?.into_any(), valid)
        }
    };
    let valid = valid_state(validity, column.len()).map(|bits| from_vec(py, bits)).transpose()?;
    Ok((column.dtype().name(), values, valid).into_pyobject(py)?.into_any())
}

fn tz_state(tz: &Tz) -> Option<String> {
    tz.is_aware().then(|| tz.name())
}

pub(crate) fn tz_from_state(py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<Tz> {
    match state.extract::<Option<Bound<'_, PyString>>>()? {
        Some(name) => crate::timezone::parse(py, name.to_str()?),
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
            state.set_item("labels", from_vec(py, labels.to_vec())?)?;
        }
        IndexKind::Str(labels) => {
            state.set_item("kind", "str")?;
            state.set_item("labels", PyList::new(py, labels.iter())?)?;
        }
        IndexKind::Datetime(labels, tz) => {
            state.set_item("kind", "datetime")?;
            state.set_item("labels", from_vec(py, labels.to_vec())?)?;
            state.set_item("tz", tz_state(tz))?;
        }
    }
    Ok(state)
}

/// The columns and index of `frame` into `state`: `names`, `columns`, `index`.
fn frame_state(state: &Bound<'_, PyDict>, frame: &DataFrame) -> PyResult<()> {
    let py = state.py();
    state.set_item("names", PyList::new(py, frame.names())?)?;
    let columns = frame.columns().iter().map(|column| column_state(py, column)).collect::<PyResult<Vec<_>>>()?;
    state.set_item("columns", columns)?;
    state.set_item("index", index_state(py, frame.index())?)
}

fn named_columns<'py>(py: Python<'py>, columns: &[(String, Column)]) -> PyResult<Vec<(String, Bound<'py, PyAny>)>> {
    columns.iter().map(|(name, column)| Ok((name.clone(), column_state(py, column)?))).collect()
}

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

/// Validated discriminant of a pickled [`VolasError`], parsed in Phase 1 before any
/// error message text is copied into Rust memory.
#[derive(Clone, Copy)]
pub(crate) enum ErrorKind {
    Column,
    DType,
    Shape,
    Index,
    Key,
    Value,
    Overflow,
    Memory,
    Parse,
}

impl ErrorKind {
    pub(crate) fn parse(kind: &str) -> PyResult<Self> {
        match kind {
            "column" => Ok(Self::Column),
            "dtype" => Ok(Self::DType),
            "shape" => Ok(Self::Shape),
            "index" => Ok(Self::Index),
            "key" => Ok(Self::Key),
            "value" => Ok(Self::Value),
            "overflow" => Ok(Self::Overflow),
            "memory" => Ok(Self::Memory),
            "parse" => Ok(Self::Parse),
            other => Err(malformed(&format!("error kind {other:?}"))),
        }
    }

    pub(crate) fn into_error(self, message: String) -> VolasError {
        match self {
            Self::Column => VolasError::ColumnNotFound(message),
            Self::DType => VolasError::DType(message),
            Self::Shape => VolasError::Shape(message),
            Self::Index => VolasError::Index(message),
            Self::Key => VolasError::Key(message),
            Self::Value => VolasError::Value(message),
            Self::Overflow => VolasError::Overflow(message),
            Self::Memory => VolasError::Memory(message),
            Self::Parse => VolasError::Parse(message),
        }
    }
}

#[cfg(test)]
fn error_from_state((kind, message): (String, String)) -> PyResult<VolasError> {
    Ok(ErrorKind::parse(&kind)?.into_error(message))
}

fn computed_state<'py>(
    py: Python<'py>, column: ComputedContinuation, checkpoint_words: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let state = PyDict::new(py);
    state.set_item("name", &column.name)?;
    state.set_item("valid_rows", column.valid_rows)?;
    state.set_item("since", column.since)?;
    state.set_item("first_present", column.first_present)?;
    let state_pair = column.state.map(|(at, words)| Ok::<_, PyErr>((at, from_vec(py, words)?))).transpose()?;
    state.set_item("state", state_pair)?;
    let before_last = column.state_before_last.map(|words| from_vec(py, words)).transpose()?;
    state.set_item("state_before_last", before_last)?;
    let checkpoint = match &column.checkpoint {
        Some(point) => {
            let held = PyDict::new(py);
            held.set_item("at", point.at)?;
            let point_state = checkpoint_words.map(|words| from_vec(py, words)).transpose()?;
            held.set_item("state", point_state)?;
            held.set_item("raw_rows", point.raw_rows)?;
            held.set_item("raw", named_columns(py, &point.raw)?)?;
            Some(held)
        }
        None => None,
    };
    state.set_item("checkpoint", checkpoint)?;
    state.set_item("lost", column.lost.as_ref().map(error_state))?;
    Ok(state)
}

// --- DataFrame ---------------------------------------------------------------

/// The directive cached column `name` (holding `held` values, when the frame has it)
/// computes, bound against the zero-row schema of the data columns (`empty`) — what a
/// refresh of it continues. The name is the canonical spelling of that directive, so it
/// binds to itself, and the column holds the dtype the directive's rows have over those
/// columns (its rows over none of them say which); anything else is not a frame's own.
fn rebind(empty: &DataFrame, name: &str, held: Option<volas_core::DType>) -> PyResult<(volas_core::Directive, volas_core::Reach)> {
    let parsed = volas_directive::parse(name).map_err(directive_err)?;
    let bound = PyDataFrame::bind(empty, &parsed, name)?;
    if matches!(bound.node(), volas_directive::types::Node::Data(_))
        || volas_directive::stringify(&bound) != name
    {
        return Err(malformed(&format!("the cached column {name:?} is not the directive of that name")));
    }
    let computes = volas_directive::exec::execute(empty, &bound).map_err(value_err)?.dtype();
    if let Some(held) = held.filter(|&held| held != computes) {
        return Err(malformed(&format!("the cached column {name:?} holds {held} values, not the {computes} values its directive computes")));
    }
    let reach = volas_directive::lookback::reach(&bound);
    Ok((std::sync::Arc::new(bound), reach))
}

fn pickle_column_bytes(column: &Column) -> u128 {
    let valid = if column.has_missing() { column.len() as u128 } else { 0 };
    column.storage_bytes().saturating_add(valid)
}

fn pickle_index_bytes(index: &Index, height: usize) -> u128 {
    if index.range_parameters().is_some() { 0 } else { index.slice_bytes(0, height) }
}

fn pickle_frame_bytes(frame: &DataFrame) -> u128 {
    let cols = volas_core::sum_column_bytes(frame.columns(), pickle_column_bytes);
    let idx = pickle_index_bytes(frame.index(), frame.height());
    let names: u128 = frame.names().iter().map(|n| n.len() as u128).sum();
    cols.saturating_add(idx).saturating_add(names)
}

fn pickle_checkpoint_words(
    frame: &DataFrame,
    continuation: &Continuation,
    open: Option<&DataFrame>,
) -> PyResult<Vec<Option<Vec<f64>>>> {
    use volas_core::materialization::{MaterializationPlan, MemoryBudget};

    let mut resident = pickle_frame_bytes(frame);
    resident = resident.saturating_add(volas_core::sum_column_bytes(
        continuation.lead.iter().map(|(_, c)| c),
        pickle_column_bytes,
    ));
    let count = continuation.computed.len();
    let mut bytes = count as u128 * size_of::<Option<Vec<f64>>>() as u128;
    for c in &continuation.computed {
        if let Some((_, words)) = &c.state {
            resident = resident.saturating_add(words.capacity() as u128 * 8);
        }
        if let Some(words) = &c.state_before_last {
            resident = resident.saturating_add(words.capacity() as u128 * 8);
        }
        if let Some(cp) = &c.checkpoint {
            if let Some(words) = &cp.state {
                bytes = bytes.saturating_add(std::mem::size_of_val(&**words) as u128);
            }
            resident = resident.saturating_add(volas_core::sum_column_bytes(
                cp.raw.iter().map(|(_, col)| col),
                pickle_column_bytes,
            ));
        }
    }
    if let Some(bars) = open {
        resident = resident.saturating_add(pickle_frame_bytes(bars));
    }
    let mut layout = MaterializationPlan::new("pickle state bytes", frame.height());
    let slot = layout.push_workspace(0, resident.saturating_add(bytes));
    let mut admitted = layout.admit(&mut MemoryBudget::host_default()).map_err(pyerr)?;
    let space = admitted.workspace(slot).map_err(pyerr)?.with_resident(resident);
    let mut copies = space.alloc_vec(count, 0).map_err(pyerr)?;
    let mut live = copies.capacity() as u128 * size_of::<Option<Vec<f64>>>() as u128;
    for column in &continuation.computed {
        let words = column.checkpoint.as_ref().and_then(|cp| cp.state.as_deref());
        let copy = if let Some(words) = words {
            let mut copy = space.alloc_vec(words.len(), live).map_err(pyerr)?;
            copy.extend_from_slice(words);
            live += copy.capacity() as u128 * 8;
            Some(copy)
        } else { None };
        copies.push(copy);
    }
    admitted.finish();
    Ok(copies)
}

impl PyDataFrame {
    fn pickle_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let continuation = self.inner.continuation().map_err(pyerr)?;
        let open_bars = self.tf.as_ref().and_then(|tf| tf.carried().2);
        let checkpoint_words = pickle_checkpoint_words(&self.inner, &continuation, open_bars)?;
        let Continuation { origin, stale_by_write, lead_rows, lead, computed } = continuation;
        let state = state_of(py, "DataFrame")?;
        state.set_item("volas", VERSION)?;
        frame_state(&state, &self.inner)?;
        state.set_item("origin", origin)?;
        state.set_item("stale_by_write", stale_by_write)?;
        state.set_item("lead_rows", lead_rows)?;
        state.set_item("lead", named_columns(py, &lead)?)?;
        state.set_item("computed", computed.into_iter().zip(checkpoint_words).map(|(column, checkpoint)| computed_state(py, column, checkpoint)).collect::<PyResult<Vec<_>>>()?)?;
        let time_frame = match &self.tf {
            Some(tf) => {
                let (frame, cumulators, open, refold_next) = tf.carried();
                let (default, ohlcv_defaults, by_name) = cumulators.assignments();
                let held = PyDict::new(py);
                held.set_item("label", frame.label())?;
                held.set_item("default", default.name())?;
                held.set_item("ohlcv_defaults", ohlcv_defaults)?;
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

    fn from_pickle_state(state: &Bound<'_, PyDict>, budget: &mut PickleBudget) -> PyResult<PyDataFrame> {
        // Phase 1: admit every structure, invariant and cumulative byte budget before
        // copying or allocating any payload buffer.
        let frame_plan = FramePlan::admit(state, None, budget)?;
        let written_py: Bound<'_, PyString> = entry(state, "volas")?.extract()?;
        let written = written_py.to_str()?;
        let mut raw_computed = Vec::new();
        let mut computed_names = HashSet::new();
        for item in sequence_iter(&entry(state, "computed")?)? {
            let dict = item?.cast_into::<PyDict>()?;
            let name_py: Bound<'_, PyString> = entry(&dict, "name")?.extract()?;
            let name_str = name_py.to_str()?;
            if !frame_plan.has_column(name_str) || computed_names.contains(name_str) {
                return Err(PyValueError::new_err(format!(
                    "the frame's continuation is not its own: the cached column \"{name_str}\""
                )));
            }
            let name = name_str.to_owned();
            let entry_bytes =
                std::mem::size_of::<(String, Bound<'_, PyDict>)>() as u128 + name.capacity() as u128;
            budget.charge(1, entry_bytes, "computed columns")?;
            computed_names.insert(name.clone());
            raw_computed.push((name, dict));
        }
        if !raw_computed.is_empty() && written != VERSION {
            let names = raw_computed.iter().map(|(n, _)| format!("'{n}'")).collect::<Vec<_>>().join(", ");
            return Err(PyValueError::new_err(format!(
                "this pickled DataFrame was written by volas {written} and this is volas {VERSION}: \
                 its cached directive columns [{names}] carry state only the writing version reads. \
                 Re-create them here: in volas {written}, pickle the frame without them \
                 (df.drop([{names}], axis=1)), then load it and compute them again."
            )));
        }
        let data_names: Vec<String> = frame_plan
            .names()
            .iter()
            .filter(|n| !computed_names.contains(n.as_str()))
            .cloned()
            .collect();
        PyDataFrame::validate_column_names(frame_plan.names().iter().map(|n| {
            let role = if computed_names.contains(n.as_str()) {
                crate::frame_identity::ColumnRole::Computed
            } else {
                crate::frame_identity::ColumnRole::Data
            };
            (n.as_str(), role)
        }))?;
        let data_dtypes_vec: Vec<volas_core::DType> = data_names
            .iter()
            .map(|n| frame_plan.dtype_of(n).expect("data column exists"))
            .collect();
        let data_dtypes: HashMap<&str, volas_core::DType> = data_names
            .iter()
            .zip(&data_dtypes_vec)
            .map(|(n, &dt)| (n.as_str(), dt))
            .collect();
        let empty = frame_plan.empty_data_frame(&data_names)?;
        let height = frame_plan.height();
        let origin: usize = entry(state, "origin")?.extract()?;
        let stale_by_write: bool = entry(state, "stale_by_write")?.extract()?;
        let lead_rows: usize = entry(state, "lead_rows")?.extract()?;
        let computed_dtypes: Vec<volas_core::DType> = raw_computed
            .iter()
            .map(|(n, _)| frame_plan.dtype_of(n).expect("computed column exists"))
            .collect();
        let mut history_dtypes = data_dtypes;
        let lead_plan = LeadPlan::admit(
            &entry(state, "lead")?,
            origin,
            lead_rows,
            &mut history_dtypes,
            &computed_dtypes,
            budget,
        )?;
        let held_end = admit_origin_range(origin, height, !raw_computed.is_empty())?;
        let mut bound = HashMap::with_capacity(raw_computed.len());
        let mut computed_plans = Vec::with_capacity(raw_computed.len());
        for (name, dict) in raw_computed {
            let (directive, reach) = rebind(&empty, &name, frame_plan.dtype_of(&name))?;
            let node = directive.downcast_ref::<volas_directive::Ast>().expect("bound by rebind");
            let col = ComputedPlan::admit(
                &dict, name.clone(), node, height, origin, held_end, &mut history_dtypes, budget,
            )?;
            bound.insert(name, (directive, reach));
            computed_plans.push(col);
        }
        let tf_plan = match entry(state, "time_frame")? {
            held if held.is_none() => None,
            held => {
                let held = held.cast::<PyDict>()?;
                let agg = |name: &str| volas_time::Agg::from_name(name).map_err(pyerr);
                let raw_pairs = budgeted_str_pairs(&entry(held, "cumulators")?, "cumulators", budget)?;
                let mut seen = HashSet::with_capacity(raw_pairs.len());
                let mut by_name = Vec::with_capacity(raw_pairs.len());
                for (col_py, agg_py) in &raw_pairs {
                    let col_str = col_py.to_str()?;
                    if !seen.insert(col_str) {
                        return Err(PyValueError::new_err(format!(
                            "the time_frame state is not the frame's own: duplicate cumulator for {col_str:?}"
                        )));
                    }
                    crate::timeframe::admit_cumulator_column(col_str, computed_names.contains(col_str))?;
                    by_name.push((col_str.to_owned(), agg(agg_py.to_str()?)?));
                }
                let default_py: Bound<'_, PyString> = entry(held, "default")?.extract()?;
                let ohlcv_defaults = entry(held, "ohlcv_defaults")?.extract()?;
                let cumulators = volas_time::AggSpec::from_assignments((
                    agg(default_py.to_str()?)?, ohlcv_defaults, by_name,
                )).map_err(pyerr)?;
                let label_py: Bound<'_, PyString> = entry(held, "label")?.extract()?;
                let tf_frame = volas_time::TimeFrame::from_label(label_py.to_str()?).map_err(pyerr)?;
                let refold_next: bool = entry(held, "refold_next")?.extract()?;
                let open_obj = entry(held, "open")?;
                let has_open = !open_obj.is_none();
                let (main_tz, main_last_ns) = match frame_plan.index().admit_tf_labels(tf_frame)? {
                    Some((tz, last)) => (Some(tz), last),
                    None => (None, None),
                };
                let forming = TfState::admit_restored_header(
                    height > 0, main_tz, main_last_ns, &empty, tf_frame, &cumulators, has_open,
                )?;
                let open_plan = if has_open {
                    let tz = main_tz.expect("admit_restored_header required a strict DatetimeIndex");
                    Some(FramePlan::admit_open(
                        open_obj.cast::<PyDict>()?,
                        &data_names,
                        &data_dtypes_vec,
                        tz,
                        tf_frame,
                        forming,
                        budget,
                    )?)
                } else {
                    None
                };
                Some((tf_frame, cumulators, open_plan, refold_next))
            }
        };
        let window = match entry(state, "window")? {
            held if held.is_none() => None,
            held => {
                let held = held.cast::<PyDict>()?;
                let declared_py = budgeted_str_items(
                    &entry(held, "declared")?, "lookback directives", budget,
                )?;
                let declared = declared_py
                    .iter()
                    .map(|s| Ok(s.to_str()?.to_owned()))
                    .collect::<PyResult<Vec<String>>>()?;
                let w = WindowState::restored(
                    entry(held, "window")?.extract()?,
                    entry(held, "max_lookback")?.extract()?,
                    declared,
                )?;
                w.admit_restored(
                    height,
                    bound.iter().map(|(n, (d, _))| {
                        (n.as_str(), d.downcast_ref::<volas_directive::Ast>().expect("bound by rebind"))
                    }),
                    |n| computed_names.contains(n),
                )?;
                Some(w)
            }
        };

        // Phase 2: materialize admitted buffers now that every invariant and the full
        // cumulative budget have been verified.
        let frame = frame_plan.materialize()?;
        let lead = lead_plan.materialize()?;
        let computed = computed_plans
            .into_iter()
            .map(ComputedPlan::materialize)
            .collect::<PyResult<Vec<_>>>()?;
        let continuation = Continuation { origin, stale_by_write, lead_rows, lead, computed };
        let inner = frame
            .with_continuation(
                continuation,
                |name| {
                    let (directive, reach) = bound.get(name).expect("every cached column is bound");
                    Ok((directive.clone(), *reach))
                },
                |directive, carried| {
                    let node = directive.downcast_ref::<volas_directive::Ast>().expect("bound by rebind");
                    match carried {
                        Carried::State(words) => volas_directive::exec::admits_state(node, words),
                        Carried::Checkpoint(point) => volas_directive::exec::admits_checkpoint(node, point),
                    }
                },
            )
            .map_err(pyerr)?;
        PyDataFrame::validate_schema(&inner)?;
        let tf = match tf_plan {
            None => None,
            Some((tf_frame, cumulators, open_plan, refold_next)) => {
                let open = open_plan.map(FramePlan::materialize).transpose()?;
                Some(Box::new(TfState::restored(&inner, tf_frame, cumulators, open, refold_next)?))
            }
        };
        Ok(Self::from_parts(inner, tf, window))
    }
}

#[pymethods]
impl PyDataFrame {
    /// `copy.copy(df)`: `df.copy()`.
    fn __copy__(&self) -> PyResult<PyDataFrame> {
        self.copy()
    }

    /// `copy.deepcopy(df)`: `df.copy()` — a frame's buffers are copy-on-write, so the
    /// copy is independent without duplicating them.
    fn __deepcopy__(&self, memo: &Bound<'_, PyAny>) -> PyResult<PyDataFrame> {
        let _ = memo; // nothing nested to memoize: the buffers are shared, copy-on-write
        self.copy()
    }

    /// `pickle` support: the frame as [`pickle_state`](Self::pickle_state) describes it
    /// — every row it holds, its cached directive columns with their values and
    /// continuation, its time-frame and window state — read back by `_unpickle` as a
    /// frame that continues exactly like `df.copy()`.
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyDict>,))> {
        // a cached column that would not bind again must fail here, not on reading
        let empty = self
            .inner
            .derive_data(0, 0, volas_core::Derivation::NewSeries)
            .map_err(pyerr)?;
        for name in self.inner.names().iter().filter(|n| self.inner.is_computed(n)) {
            rebind(&empty, name, self.inner.column(name).ok().map(|column| column.dtype()))?;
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
        let bytes = pickle_column_bytes(self.inner.data())
            .saturating_add(pickle_index_bytes(self.inner.index(), self.inner.len()));
        volas_core::admit_bytes(self.inner.len(), bytes, "pickle state bytes").map_err(pyerr)?;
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
        volas_core::admit_bytes(self.inner.height(), pickle_frame_bytes(&self.inner), "pickle state bytes")
            .map_err(pyerr)?;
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
    let kind_py: Bound<'_, PyString> = entry(state, "type")?.extract()?;
    let mut budget = PickleBudget::new();
    match kind_py.to_str()? {
        "DataFrame" => Ok(Py::new(py, PyDataFrame::from_pickle_state(state, &mut budget)?)?.into_any()),
        "Series" => {
            let name_py: Option<Bound<'_, PyString>> = entry(state, "name")?.extract()?;
            if let Some(n) = &name_py {
                budget.charge(1, crate::sequence::Utf8Counter::default().count(n)? as u128, "series name")?;
            }
            let index_plan = IndexPlan::admit(&entry(state, "index")?, &mut budget)?;
            let col_plan = ColumnPlan::inspect(&entry(state, "column")?, &mut budget)?;
            col_plan.check_height(None, index_plan.len())?;
            let name = name_py.map(|n| n.to_str().map(str::to_owned)).transpose()?;
            let index = std::sync::Arc::new(index_plan.materialize()?);
            let column = col_plan.materialize()?;
            let inner = Series::new(name, column, index).map_err(pyerr)?;
            Ok(Py::new(py, PySeries { inner })?.into_any())
        }
        "Row" => {
            let plan = FramePlan::admit(state, Some(1), &mut budget)?;
            PyDataFrame::validate_data_names(plan.names().iter().map(String::as_str))?;
            let inner = plan.materialize()?;
            Ok(Py::new(py, PyRow::from_frame(inner)?)?.into_any())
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
            assert_eq!(error_from_state((kind.to_string(), message)).unwrap(), error);
        }
        // an I/O failure is no computation's error: it reads back as its text
        let io = VolasError::io(&std::io::Error::other("closed"), std::path::Path::new("a.csv"));
        let (kind, message) = error_state(&io);
        assert_eq!(error_from_state((kind.to_string(), message)).unwrap(), VolasError::Value(io.to_string()));
        assert!(error_from_state(("bogus".into(), "nope".into())).is_err());
    }

    #[test]
    fn rebind_refuses_cached_column_resolving_to_bare_data_node() {
        crate::entry_budget::initialize();
        Python::attach(|_py| {
            let empty = DataFrame::new(
                vec!["close".into(), "MA:02".into()],
                vec![Column::f64(Vec::new()), Column::f64(Vec::new())],
                None,
            )
            .unwrap();
            let err = rebind(&empty, "ma:2", Some(volas_core::DType::F64)).unwrap_err();
            assert!(err.to_string().contains("the cached column \"ma:2\" is not the directive of that name"));
        });
    }
}
