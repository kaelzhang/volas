//! `pickle` / `copy` support for `DataFrame`, `Series`, `Row` and `Timestamp`, and the
//! one reader of their pickles (`volas_rs._unpickle`). `TimeFrame` and `NA` pickle by
//! reference to the object the module holds (see their classes), so both survive
//! `pickle`, `copy.copy` and `copy.deepcopy` as the very same object.
//!
//! Every object reduces to `(volas_rs._unpickle, (state,))`. Its format tag,
//! schema version and object type identify the current record. The column,
//! index and continuation codecs are shared by all nested records.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::numpy_array::from_vec;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};
use volas_core::{Column, ColumnView, Continuation, DataFrame, Index, IndexKind, Series, Tz, VolasError};

use crate::pickle_admit::{
    budgeted_str_items, budgeted_str_pairs, ColumnPlan, FramePlan, IndexPlan, PickleBudget, RawSchemaPlan,
};
use crate::pickle_continuation::{
    admit_origin_range, admit_retained_start, admits_carried, nan_policy_name, read_options,
    read_source_history, write_computed, write_source_history, ComputedPlan, LeadPlan,
};
use crate::sequence::sequence_iter;
#[allow(unused_imports)]
use crate::*;

/// Integrity markers for the current wire schema.
const FORMAT: &str = "volas";
const VERSION: u32 = 7;

pub(crate) fn malformed(what: &str) -> PyErr {
    PyValueError::new_err(format!("invalid volas pickle: {what}"))
}

/// The entry `key` of a pickled state.
pub(crate) fn entry<'py>(state: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    state.get_item(key)?.ok_or_else(|| malformed(&format!("no {key:?} entry")))
}

/// A new state of `kind` (see the module docs).
fn state_of<'py>(py: Python<'py>, kind: &str) -> PyResult<Bound<'py, PyDict>> {
    let state = PyDict::new(py);
    state.set_item("format", FORMAT)?;
    state.set_item("version", VERSION)?;
    state.set_item("type", kind)?;
    Ok(state)
}

/// `(volas_rs._unpickle, (state,))`: what every `__reduce__` returns.
fn reduced<'py>(state: Bound<'py, PyDict>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyDict>,))> {
    Ok((state.py().import("volas_rs")?.getattr("_unpickle")?, (state,)))
}

// --- the shared parts --------------------------------------------------------

/// (dtype, payload, NA bitmap). Dense columns carry None; otherwise the bitmap
/// is a 1-D NumPy bool array with true at each missing position.
fn column_state<'py>(py: Python<'py>, column: &Column) -> PyResult<Bound<'py, PyAny>> {
    use crate::numpy_export::encoded;
    let payload = match column.view() {
        ColumnView::F64(v, valid) => from_vec(py, encoded(v, valid, 0.0))?.into_any(),
        ColumnView::F32(v, valid) => from_vec(py, encoded(v, valid, 0.0))?.into_any(),
        ColumnView::Datetime(v, valid) | ColumnView::I64(v, valid) => from_vec(py, encoded(v, valid, 0))?.into_any(),
        ColumnView::I32(v, valid) => from_vec(py, encoded(v, valid, 0))?.into_any(),
        ColumnView::Bool(v, valid) => from_vec(py, encoded(v, valid, false))?.into_any(),
        ColumnView::Str(v, valid) => {
            PyList::new(py, (0..v.len()).map(|i| if valid.is_valid(i) { v.get(i) } else { "" }))?.into_any()
        }
    };
    let na = column.has_missing().then(|| from_vec(py, column.validity_mask(false))).transpose()?;
    Ok((column.dtype().name(), payload, na).into_pyobject(py)?.into_any())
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

pub(crate) fn named_columns<'py>(py: Python<'py>, columns: &[(String, Column)]) -> PyResult<Vec<(String, Bound<'py, PyAny>)>> {
    columns.iter().map(|(name, column)| Ok((name.clone(), column_state(py, column)?))).collect()
}

/// An error a frame keeps (why a history has no checkpoint) as `(kind, message)`.
pub(crate) fn error_state(error: &VolasError) -> (&'static str, String) {
    match error {
        VolasError::ColumnNotFound(m) => ("column", m.clone()),
        VolasError::DType(m) => ("dtype", m.clone()),
        VolasError::Shape(m) => ("shape", m.clone()),
        VolasError::Index(m) => ("index", m.clone()),
        VolasError::Key(m) => ("key", m.clone()),
        VolasError::Overflow(m) => ("overflow", m.clone()),
        VolasError::Memory(m) => ("memory", m.clone()),
        VolasError::Parse(m) => ("parse", m.clone()),
        VolasError::SafeRescaleNotApplicable => ("safe_rescale_not_applicable", String::new()),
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
    SafeRescaleNotApplicable,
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
            "safe_rescale_not_applicable" => Ok(Self::SafeRescaleNotApplicable),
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
            Self::SafeRescaleNotApplicable => VolasError::SafeRescaleNotApplicable,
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

// --- DataFrame ---------------------------------------------------------------

/// The directive cached column `name` (holding `held` values, when the frame has it)
/// computes, bound against the zero-row schema of the data columns (`empty`) — what a
/// refresh of it continues. The name is the canonical spelling of that directive, so it
/// binds to itself, and the column holds the dtype the directive's rows have over those
/// columns (its rows over none of them say which); anything else is not a frame's own.
fn rebind(
    empty: &DataFrame,
    name: &str,
    held: Option<volas_core::DType>,
    options: volas_core::IndicatorOptions,
) -> PyResult<(volas_core::Directive, volas_core::Reach, Arc<str>)> {
    let parsed = volas_directive::parse(name).map_err(directive_err)?;
    let bound = PyDataFrame::bind(empty, &parsed, name)?;
    if matches!(bound.node(), volas_directive::types::Node::Data(_))
        || volas_directive::stringify(&bound) != name
    {
        return Err(malformed(&format!("the cached column {name:?} is not the directive of that name")));
    }
    let computes = volas_directive::exec::execute(empty, &bound, options).map_err(value_err)?.dtype();
    if let Some(held) = held.filter(|&held| held != computes) {
        return Err(malformed(&format!("the cached column {name:?} holds {held} values, not the {computes} values its directive computes")));
    }
    let reach = volas_directive::lookback::reach(&bound);
    let key = volas_directive::exec::checkpoint_key(&bound, |name| {
        empty.column(name).ok().map(Column::dtype)
    }).map_err(pyerr)?;
    Ok((Arc::new(bound), reach, key))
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
        for state in c.state.iter().chain(&c.state_before_last) {
            resident = resident.saturating_add(state.words.capacity() as u128 * 8);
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
        if !continuation.computed.is_empty() {
            let empty = self.inner.derive_data(0, 0, volas_core::Derivation::NewSeries).map_err(pyerr)?;
            for column in &continuation.computed {
                let name = &column.name;
                let held = self.inner.column(name).map_err(pyerr)?.dtype();
                let (_, _, key) = rebind(&empty, name, Some(held), column.options)?;
                if key != column.binding_key {
                    return Err(malformed(&format!("the cached column {name:?} has a mismatched binding key")));
                }
            }
        }
        let open_bars = self.tf.as_ref().and_then(|tf| tf.carried().2);
        let checkpoint_words = pickle_checkpoint_words(&self.inner, &continuation, open_bars)?;
        let Continuation { origin, stale_by_write, lead_rows, lead, computed, source_history } = continuation;
        let state = state_of(py, "DataFrame")?;
        frame_state(&state, &self.inner)?;
        state.set_item("origin", origin)?;
        state.set_item("stale_by_write", stale_by_write)?;
        state.set_item("lead_rows", lead_rows)?;
        state.set_item("lead", named_columns(py, &lead)?)?;
        state.set_item("source_history", write_source_history(py, &source_history)?)?;
        state.set_item("computed", computed.into_iter().zip(checkpoint_words).map(|(column, checkpoint)| write_computed(py, column, checkpoint)).collect::<PyResult<Vec<_>>>()?)?;
        let time_frame = match &self.tf {
            Some(tf) => {
                let (frame, cumulators, open, refold_next, empty_raw_seed) = tf.carried();
                let volas_time::AggSpecSnapshot { default, ohlcv_defaults, by_name, options } = cumulators.assignments();
                let held = PyDict::new(py);
                held.set_item("label", frame.label())?;
                held.set_item("default", default.name())?;
                held.set_item("ohlcv_defaults", ohlcv_defaults)?;
                held.set_item("by_name", by_name.into_iter().map(|(name, agg)| (name, agg.name())).collect::<Vec<_>>())?;
                held.set_item("skipna", options.skipna)?;
                held.set_item("min_count", options.min_count)?;
                held.set_item("nan_policy", nan_policy_name(options.nan_policy))?;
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
                if self.inner.height() == 0 {
                    let seed = empty_raw_seed.ok_or_else(|| malformed("empty time frame has no raw_schema"))?;
                    let raw_schema = seed.names().iter().zip(seed.columns())
                        .map(|(name, column)| (name.as_str(), column.dtype().name()));
                    held.set_item("raw_schema", PyList::new(py, raw_schema)?)?;
                }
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
        let held_end = admit_origin_range(origin, height, !raw_computed.is_empty())?;
        let retained_start = admit_retained_start(origin, lead_rows)?;
        let source_history = read_source_history(&entry(state, "source_history")?, retained_start..held_end, budget)?;
        let computed_dtypes: Vec<volas_core::DType> = raw_computed
            .iter()
            .map(|(n, _)| frame_plan.dtype_of(n).expect("computed column exists"))
            .collect();
        let mut history_dtypes = data_dtypes;
        let lead_plan = LeadPlan::admit(
            &entry(state, "lead")?,
            lead_rows,
            &history_dtypes,
            &computed_dtypes,
            budget,
        )?;
        let mut bound = HashMap::with_capacity(raw_computed.len());
        let mut computed_plans = Vec::with_capacity(raw_computed.len());
        for (name, dict) in raw_computed {
            let options = read_options(&entry(&dict, "options")?)?;
            let (directive, reach, key) = rebind(&empty, &name, frame_plan.dtype_of(&name), options)?;
            let node = directive.downcast_ref::<volas_directive::Ast>().expect("bound by rebind");
            let col = ComputedPlan::admit(
                &dict, name.clone(), node, &key, options, height, origin, held_end, &source_history,
                &mut history_dtypes, budget,
            )?;
            bound.insert(name, (directive, reach));
            computed_plans.push(col);
        }
        let tf_plan = match entry(state, "time_frame")? {
            held if held.is_none() => None,
            held => {
                let held = held.cast::<PyDict>()?;
                let raw_schema = if height == 0 { Some(entry(held, "raw_schema")?) } else { None };
                let fields = if raw_schema.is_some() { 10 } else { 9 };
                if held.len() != fields {
                    return Err(malformed("invalid time frame record fields"));
                }
                let agg = |name: &str| volas_time::Agg::from_name(name).map_err(pyerr);
                let raw_pairs = budgeted_str_pairs(&entry(held, "by_name")?, "cumulators", budget)?;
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
                let cumulators = volas_time::AggSpec::from_assignments(volas_time::AggSpecSnapshot {
                    default: agg(default_py.to_str()?)?,
                    ohlcv_defaults,
                    by_name,
                    options: volas_core::ReductionOptions {
                        skipna: entry(held, "skipna")?.extract()?,
                        min_count: entry(held, "min_count")?.extract()?,
                        nan_policy: crate::reduction::nan_policy(entry(held, "nan_policy")?.extract::<&str>()?)?,
                    },
                }).map_err(pyerr)?;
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
                    let tf = TfState::from_cumulated(tf_frame, cumulators.clone(), None, None, None);
                    Some(FramePlan::admit_open(
                        open_obj.cast::<PyDict>()?,
                        &tf,
                        &cumulators,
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
                let raw_schema = raw_schema.as_ref()
                    .map(|raw| RawSchemaPlan::admit(raw, &data_names, budget))
                    .transpose()?;
                Some((tf_frame, cumulators, open_plan, refold_next, raw_schema))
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
        let tf_materialized = tf_plan.map(|(time_frame, spec, open, refold_next, raw_schema)| {
            let open = open.map(FramePlan::materialize).transpose()?;
            let raw_seed = raw_schema.map(|raw| raw.materialize(data_names, frame.index())).transpose()?;
            Ok::<_, PyErr>((time_frame, spec, open, refold_next, raw_seed))
        }).transpose()?;
        let continuation = Continuation { origin, stale_by_write, lead_rows, lead, computed, source_history };
        let inner = frame
            .with_continuation(
                continuation,
                |name| {
                    let (directive, reach) = bound.get(name).expect("every cached column is bound");
                    Ok((directive.clone(), *reach))
                },
                |directive, carried| {
                    let node = directive.downcast_ref::<volas_directive::Ast>().expect("bound by rebind");
                    admits_carried(node, carried)
                },
            )
            .map_err(pyerr)?;
        PyDataFrame::validate_schema(&inner)?;
        let tf = match tf_materialized {
            None => None,
            Some((tf_frame, cumulators, open, refold_next, raw_seed)) => {
                Some(Box::new(TfState::restored(&inner, tf_frame, cumulators, open, refold_next, raw_seed)?))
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
    let format = entry(state, "format")?;
    let version = entry(state, "version")?;
    if format.extract::<&str>().ok() != Some(FORMAT) || version.extract::<u32>().ok() != Some(VERSION) {
        return Err(malformed("format or schema version does not match"));
    }
    let kind_py: Bound<'_, PyString> = entry(state, "type")?.extract()?;
    let kind = kind_py.to_str()?;
    let expected = match kind {
        "DataFrame" => 14,
        "Series" | "Row" => 6,
        "Timestamp" => 5,
        other => return Err(malformed(&format!("type {other:?}"))),
    };
    if state.len() != expected {
        return Err(malformed("invalid object record fields"));
    }
    let mut budget = PickleBudget::new();
    match kind {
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
        _ => unreachable!(),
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
            VolasError::SafeRescaleNotApplicable,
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
            let err = rebind(&empty, "ma:2", Some(volas_core::DType::F64), volas_core::IndicatorOptions::default()).unwrap_err();
            assert!(err.to_string().contains("the cached column \"ma:2\" is not the directive of that name"));
        });
    }
}
