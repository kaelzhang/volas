//! `pickle` / `copy` support for `DataFrame`, `Series`, `Row` and `Timestamp`, and the
//! one reader of their pickles (`volas_rs._unpickle`). `TimeFrame` and `NA` pickle by
//! reference to the object the module holds (see their classes), so both survive
//! `pickle`, `copy.copy` and `copy.deepcopy` as the very same object.
//!
//! Every object reduces to `(volas_rs._unpickle, (state,))`. Its format tag,
//! schema version and object type identify the current record. The column,
//! index and continuation codecs are shared by all nested records.

use crate::errors::{pyerr, service_pyerr};
use crate::frame::PyDataFrame;
use crate::frame_row::PyRow;
use crate::numpy_array::from_vec;
use crate::pickle_admit::{decode_frame, field_count, read_name, ColumnPlan, IndexPlan};
use crate::scalar::PyTimestamp;
use crate::series::PySeries;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyInt, PyList, PyString, PyTuple};
use volas_core::index::SharedIndex;
use volas_core::{Column, ColumnView, DataFrame, Index, IndexKind, MemoryBudget, Series, Tz};
use volas_directive::live::LiveFrame;

mod heap;
use heap::PickleHeap;

/// Integrity markers for the current wire schema.
const FORMAT: &str = "volas";
const VERSION: u32 = 9;

pub(crate) fn malformed(what: &str) -> PyErr {
    crate::errors::val_err(format!("invalid volas pickle: {what}"))
}

pub(crate) fn wrong_type(field: &str, ty: &str) -> PyErr {
    crate::errors::type_err(format!("invalid volas pickle: {field} must be {ty}"))
}

/// The entry `key` of a pickled state.
pub(crate) fn entry<'py>(state: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    let key_text = PyString::new(state.py(), key);
    for item in crate::sequence::dict_items(state) {
        let (name, value) = item?;
        let Ok(name) = name.cast_exact::<PyString>() else {
            return Err(malformed("invalid record fields"));
        };
        if name.as_any().eq(&key_text)? {
            return Ok(value);
        }
    }
    Err(malformed(&format!("no {key:?} entry")))
}

pub(crate) fn require_dict<'a, 'py>(
    value: &'a Bound<'py, PyAny>,
    field: &str,
) -> PyResult<&'a Bound<'py, PyDict>> {
    value
        .cast_exact::<PyDict>()
        .map_err(|_| wrong_type(field, "a dict"))
}

pub(crate) fn require_tuple<'a, 'py>(
    value: &'a Bound<'py, PyAny>,
    field: &str,
) -> PyResult<&'a Bound<'py, PyTuple>> {
    value
        .cast_exact::<PyTuple>()
        .map_err(|_| wrong_type(field, "a tuple"))
}

pub(crate) fn require_str<'a, 'py>(
    value: &'a Bound<'py, PyAny>,
    field: &str,
) -> PyResult<&'a Bound<'py, PyString>> {
    value
        .cast_exact::<PyString>()
        .map_err(|_| wrong_type(field, "a string"))
}

pub(crate) fn require_str_owned<'py>(
    value: Bound<'py, PyAny>,
    field: &str,
) -> PyResult<Bound<'py, PyString>> {
    value
        .cast_into_exact::<PyString>()
        .map_err(|_| wrong_type(field, "a string"))
}

pub(crate) fn require_bytes_owned<'py>(
    value: Bound<'py, PyAny>,
    field: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    value
        .cast_into_exact::<PyBytes>()
        .map_err(|_| wrong_type(field, "bytes"))
}

pub(crate) fn require_int<'a, 'py>(
    value: &'a Bound<'py, PyAny>,
    field: &str,
) -> PyResult<&'a Bound<'py, PyInt>> {
    value
        .cast_exact::<PyInt>()
        .map_err(|_| wrong_type(field, "an integer"))
}

pub(crate) fn require_list_owned<'py>(
    value: Bound<'py, PyAny>,
    field: &str,
    role: &'static str,
    item_bytes: usize,
    first_item_ok: impl FnOnce(&Bound<'py, PyAny>) -> bool,
) -> PyResult<Bound<'py, PyList>> {
    if value.is_exact_instance_of::<PyList>() {
        return Ok(value.cast_into_exact::<PyList>().expect("checked exact list"));
    }
    // Preserve the single sequence-admission contract for non-sequences and binary buffers
    // (`str`, `bytes`, `bytearray`, `memoryview`, `dict`, `set`, iterators, non-1D arrays).
    if !crate::sequence::is_sequence(&value)? {
        return Err(crate::errors::type_err(format!(
            "Can't extract `{}` as a sequence",
            value.get_type().name()?
        )));
    }
    // Declared-length admission runs before rejecting non-list sequences so a lying
    // `__len__` raises `MemoryError` (or `TypeError` if its first item has the wrong kind).
    if let Some(declared) = crate::sequence::declared_len(&value)? {
        let bytes = (declared as u128).saturating_mul(item_bytes as u128);
        let mut host = MemoryBudget::tracked();
        if let Err(err) = crate::frame_budget::reserve_in_budget(&mut host, declared, bytes, role) {
            if declared > 0 {
                if let Ok(first) = value.get_item(0) {
                    if !first_item_ok(&first) {
                        return Err(crate::errors::type_err(format!(
                            "{field} item has unexpected type `{}`",
                            first.get_type().name()?
                        )));
                    }
                }
            }
            return Err(err);
        }
    }
    Err(wrong_type(field, "a list"))
}

pub(crate) fn field_str<'py>(state: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyString>> {
    require_str_owned(entry(state, key)?, key)
}

pub(crate) fn field_bytes<'py>(state: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyBytes>> {
    require_bytes_owned(entry(state, key)?, key)
}

pub(crate) fn field_list<'py>(
    state: &Bound<'py, PyDict>,
    key: &str,
    role: &'static str,
    item_bytes: usize,
    first_item_ok: impl FnOnce(&Bound<'py, PyAny>) -> bool,
) -> PyResult<Bound<'py, PyList>> {
    require_list_owned(entry(state, key)?, key, role, item_bytes, first_item_ok)
}

/// Read a non-negative `usize` count from an untrusted pickle value through
/// the single wide-int count owner (`PyCount`), mapping negative or too-large
/// integers to `malformed` instead of leaking PyO3's built-in `OverflowError`.
pub(crate) fn read_count_value(value: &Bound<'_, PyAny>, what: &str) -> PyResult<usize> {
    let int = require_int(value, what)?;
    match crate::convert::PyCount::from_py_int(int)? {
        crate::convert::PyCount::Valid(n) => Ok(n),
        crate::convert::PyCount::Negative | crate::convert::PyCount::TooLarge => {
            Err(malformed(&format!("{what} out of range")))
        }
    }
}

pub(crate) fn read_count(state: &Bound<'_, PyDict>, key: &str) -> PyResult<usize> {
    read_count_value(&entry(state, key)?, key)
}

pub(crate) fn read_i64(state: &Bound<'_, PyDict>, key: &str) -> PyResult<i64> {
    let value = entry(state, key)?;
    let int = require_int(&value, key)?;
    crate::convert::try_py_int_i64(int).ok_or_else(|| malformed(&format!("{key} out of range")))
}

pub(crate) fn read_i128(state: &Bound<'_, PyDict>, key: &str) -> PyResult<i128> {
    let value = entry(state, key)?;
    let int = require_int(&value, key)?;
    int.extract::<i128>()
        .map_err(|_| malformed(&format!("{key} out of range")))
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
    Ok((
        state.py().import("volas_rs")?.getattr("_unpickle")?,
        (state,),
    ))
}

// --- the shared parts --------------------------------------------------------

/// (dtype, payload, NA bitmap). Dense columns carry None; otherwise the bitmap
/// is a 1-D NumPy bool array with true at each missing position.
pub(crate) fn column_state<'py>(py: Python<'py>, column: &Column) -> PyResult<Bound<'py, PyAny>> {
    use crate::numpy_export::encoded;
    let payload = match column.view() {
        ColumnView::F64(v, valid) => from_vec(py, encoded(v, valid, 0.0)?)?.into_any(),
        ColumnView::F32(v, valid) => from_vec(py, encoded(v, valid, 0.0)?)?.into_any(),
        ColumnView::Datetime(v, valid) | ColumnView::I64(v, valid) => {
            from_vec(py, encoded(v, valid, 0)?)?.into_any()
        }
        ColumnView::I32(v, valid) => from_vec(py, encoded(v, valid, 0)?)?.into_any(),
        ColumnView::Bool(v, valid) => from_vec(py, encoded(v, valid, false)?)?.into_any(),
        ColumnView::Str(v, valid) => PyList::new(
            py,
            (0..v.len()).map(|i| if valid.is_valid(i) { v.get(i) } else { "" }),
        )?
        .into_any(),
    };
    let na = if column.has_missing() {
        Some(from_vec(py, column.validity_mask(false).map_err(pyerr)?)?)
    } else {
        None
    };
    Ok((column.dtype().name(), payload, na)
        .into_pyobject(py)?
        .into_any())
}

fn tz_state(tz: &Tz) -> Option<String> {
    tz.is_aware().then(|| tz.name())
}

pub(crate) fn tz_from_state(py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<Tz> {
    if state.is_none() {
        return Ok(Tz::Naive);
    }
    let name = require_str(state, "tz")?;
    crate::timezone::parse(py, name.to_str()?)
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
            let mut copy = Vec::new();
            crate::errors::reserve_exact_vec(&mut copy, labels.len(), "int64 index labels")?;
            copy.extend_from_slice(labels);
            state.set_item("labels", from_vec(py, copy)?)?;
        }
        IndexKind::Str(labels) => {
            state.set_item("kind", "str")?;
            state.set_item("labels", PyList::new(py, labels.iter())?)?;
        }
        IndexKind::Datetime(labels, tz) => {
            state.set_item("kind", "datetime")?;
            let mut copy = Vec::new();
            crate::errors::reserve_exact_vec(&mut copy, labels.len(), "datetime index labels")?;
            copy.extend_from_slice(labels);
            state.set_item("labels", from_vec(py, copy)?)?;
            state.set_item("tz", tz_state(tz))?;
        }
    }
    Ok(state)
}

/// The columns and index of `frame` into `state`: `names`, `columns`, `index`.
fn frame_state(state: &Bound<'_, PyDict>, frame: &DataFrame) -> PyResult<()> {
    let py = state.py();
    state.set_item("names", PyList::new(py, frame.names())?)?;
    let columns = frame
        .columns()
        .iter()
        .map(|column| column_state(py, column))
        .collect::<PyResult<Vec<_>>>()?;
    state.set_item("columns", columns)?;
    state.set_item("index", index_state(py, frame.index())?)
}

fn pickle_column_bytes(column: &Column, layout: &crate::pyheap::Layout) -> u128 {
    let valid = if column.has_missing() {
        column.len() as u128
    } else {
        0
    };
    let payload = match column.view() {
        ColumnView::Str(values, validity) => layout.text_list_bytes(
            values.len(),
            (0..values.len()).filter(|&i| validity.is_valid(i)).map(|i| values.get(i)),
        ),
        _ => column.storage_bytes(),
    };
    payload.saturating_add(valid)
}

fn pickle_index_bytes(index: &Index, height: usize, layout: &crate::pyheap::Layout) -> u128 {
    match index.kind() {
        IndexKind::Range { .. } | IndexKind::IntRange(_) => 0,
        IndexKind::Str(values) => layout.text_list_bytes(values.len(), values.iter()),
        _ => index.slice_bytes(0, height),
    }
}

fn pickle_frame_bytes(frame: &DataFrame, layout: &crate::pyheap::Layout) -> u128 {
    let cols = frame
        .columns()
        .iter()
        .fold(0u128, |acc, column| acc.saturating_add(pickle_column_bytes(column, layout)));
    let idx = pickle_index_bytes(frame.index(), frame.height(), layout);
    let names = layout.text_list_bytes(frame.width(), frame.names().iter().map(String::as_str));
    cols.saturating_add(idx).saturating_add(names)
}

/// O(1) metadata lower bound for `pickle_frame_bytes` before scanning UTF-8 strings (`M16(b)`).
fn pickle_frame_floor_bytes(frame: &DataFrame) -> u128 {
    let slot = std::mem::size_of::<Py<PyAny>>() as u128;
    let cols = frame.columns().iter().fold(0u128, |acc, column| {
        let valid = if column.has_missing() {
            column.len() as u128
        } else {
            0
        };
        let payload = if column.dtype() == volas_core::DType::Utf8 {
            (column.len() as u128).saturating_mul(slot)
        } else {
            column.storage_bytes()
        };
        acc.saturating_add(payload).saturating_add(valid)
    });
    let idx = match frame.index().kind() {
        IndexKind::Range { .. } | IndexKind::IntRange(_) => 0,
        IndexKind::Str(_) => (frame.height() as u128).saturating_mul(slot),
        _ => frame.index().slice_bytes(0, frame.height()),
    };
    let names = (frame.width() as u128).saturating_mul(slot);
    cols.saturating_add(idx).saturating_add(names)
}

impl PyDataFrame {
    pub(crate) fn pickle_state_in<'py>(&self, py: Python<'py>, budget: &mut MemoryBudget) -> PyResult<Bound<'py, PyDict>> {
        let frame = self.inner.frame();
        let heap = PickleHeap::new(py)?;
        let floor_bytes = pickle_frame_floor_bytes(frame);
        let _floor_guard = crate::frame_budget::reserve_in_budget(
            budget,
            frame.height(),
            floor_bytes,
            "pickle state bytes",
        )?;
        let frame_bytes = pickle_frame_bytes(frame, heap.layout());
        let frame_delta = frame_bytes.saturating_sub(floor_bytes);
        let _frame_delta_guard = crate::frame_budget::reserve_in_budget(
            budget,
            frame.height(),
            frame_delta,
            "pickle state bytes",
        )?;
        let record = self.inner.encode_continuation(budget).map_err(service_pyerr)?;
        let heap_bytes = heap.frame(py, frame, record.as_bytes().len())?;
        let _heap_guard = crate::frame_budget::reserve_in_budget(
            budget,
            frame.height(),
            heap_bytes,
            "pickle state bytes",
        )?;
        let state = state_of(py, "DataFrame")?;
        state.set_item("index", index_state(py, frame.index())?)?;
        let columns = PyList::empty(py);
        for (name, column) in frame.names().iter().zip(frame.columns()) {
            columns.append((name.as_str(), column_state(py, column)?))?;
        }
        state.set_item("columns", columns)?;
        state.set_item("continuation", PyBytes::new(py, record.as_bytes()))?;
        Ok(state)
    }

    pub(crate) fn from_pickle_state(state: &Bound<'_, PyDict>, budget: &mut MemoryBudget) -> PyResult<Self> {
        let record = field_bytes(state, "continuation")?;
        let bytes = crate::pyheap::exact_cell_bytes(record.as_any())?;
        let transport = crate::frame_budget::reserve_in_budget(
            budget,
            record.as_bytes().len(),
            bytes,
            "pickle continuation bytes",
        )?;
        let frame = decode_frame(state, Some(record.as_bytes()), budget)?;
        let live = LiveFrame::restore(frame, record.as_bytes(), budget).map_err(service_pyerr)?;
        drop(transport);
        Ok(Self::from_live(live))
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
    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyDict>,))> {
        reduced(self.pickle_state_in(py, &mut MemoryBudget::tracked())?)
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
    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyDict>,))> {
        let heap = PickleHeap::new(py)?;
        let layout = heap.layout();
        let bytes = pickle_column_bytes(self.inner.data(), layout)
            .saturating_add(pickle_index_bytes(self.inner.index(), self.inner.len(), layout))
            .saturating_add(heap.series(&self.inner));
        let mut host = MemoryBudget::tracked();
        let _transport = crate::frame_budget::reserve_in_budget(
            &mut host,
            self.inner.len(),
            bytes,
            "pickle state bytes",
        )?;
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
        PyRow {
            inner: self.inner.clone(),
        }
    }

    /// `copy.deepcopy(row)`: the same record (a Row is immutable).
    fn __deepcopy__(&self, memo: &Bound<'_, PyAny>) -> PyRow {
        let _ = memo;
        self.__copy__()
    }

    /// `pickle` support: the row's label and its typed cells.
    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyDict>,))> {
        let heap = PickleHeap::new(py)?;
        let mut host = MemoryBudget::tracked();
        let _transport = crate::frame_budget::reserve_in_budget(
            &mut host,
            self.inner.height(),
            pickle_frame_bytes(&self.inner, heap.layout()).saturating_add(heap.row(&self.inner)),
            "pickle state bytes",
        )?;
        let state = state_of(py, "Row")?;
        frame_state(&state, &self.inner)?;
        reduced(state)
    }
}

#[pymethods]
impl PyTimestamp {
    /// `pickle` / `copy` support: the instant and its zone.
    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyDict>,))> {
        let heap = PickleHeap::new(py)?;
        let mut host = MemoryBudget::tracked();
        let _transport = crate::frame_budget::reserve_in_budget(
            &mut host,
            1,
            heap.timestamp(self.ns, &self.tz),
            "pickle state bytes",
        )?;
        let state = state_of(py, "Timestamp")?;
        state.set_item("ns", self.ns)?;
        state.set_item("tz", tz_state(&self.tz))?;
        reduced(state)
    }
}

/// Rebuild a volas object from its versioned state. Python executes the outer
/// pickle protocol before this function validates Volas state. Load pickle
/// data only from a trusted source.
#[pyfunction]
pub(crate) fn _unpickle(py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let state = require_dict(state, "state")?;
    let kind = field_str(state, "type")?;
    let expected = match kind.to_str()? {
        "DataFrame" | "Series" | "Row" => 6,
        "Timestamp" => 5,
        other => return Err(malformed(&format!("type {other:?}"))),
    };
    field_count(state, expected)?;
    let format = entry(state, "format")?;
    let version = entry(state, "version")?;
    let format_ok = format
        .cast_exact::<PyString>()
        .ok()
        .and_then(|s| s.to_str().ok())
        == Some(FORMAT);
    let version_ok = version
        .cast_exact::<PyInt>()
        .ok()
        .and_then(|v| v.extract::<u32>().ok())
        == Some(VERSION);
    if !format_ok || !version_ok {
        return Err(malformed("format or schema version does not match"));
    }
    let mut budget = MemoryBudget::tracked();
    match kind.to_str()? {
        "DataFrame" => {
            Ok(Py::new(py, PyDataFrame::from_pickle_state(state, &mut budget)?)?.into_any())
        }
        "Series" => {
            let mut total = 0u128;
            let name = read_name(entry(state, "name")?, "series name", &mut total, &budget)?;
            let mut index_plan = IndexPlan::admit_budget(&entry(state, "index")?, &mut total, &budget)?;
            let col_plan = ColumnPlan::admit_budget(&entry(state, "column")?, &mut total, &budget)?;
            index_plan.validate(&mut total, &mut budget)?;
            col_plan.validate(index_plan.len(), None)?;
            let (index, column) = {
                let mut scope = budget.scope();
                let index = index_plan.materialize(&mut scope)?;
                let column = col_plan.materialize(&mut scope)?;
                scope.commit();
                (index, column)
            };
            let shared = SharedIndex::try_new_in_budget(index, &mut budget).map_err(pyerr)?;
            let inner = Series::new(name, column, shared).map_err(pyerr)?;
            Ok(Py::new(py, PySeries { inner })?.into_any())
        }
        "Row" => {
            let inner = decode_frame(state, None, &mut budget)?;
            volas_directive::live::namespace::validate_data_names(inner.names().iter().map(String::as_str))
                .map_err(pyerr)?;
            Ok(Py::new(py, PyRow::from_frame(inner)?)?.into_any())
        }
        "Timestamp" => {
            let ns = read_i64(state, "ns")?;
            // the missing-instant sentinel is no Timestamp
            let ns = volas_core::datetime::instant(Some(ns)).map_err(pyerr)?;
            Ok(Py::new(
                py,
                PyTimestamp {
                    ns,
                    tz: tz_from_state(py, &entry(state, "tz")?)?,
                },
            )?
            .into_any())
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests;
