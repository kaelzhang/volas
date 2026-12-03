//! Cumulative memory budget and two-phase (plan -> materialize) admission for
//! `_unpickle`. Every channel — frame columns, index labels, carried states, raw
//! checkpoints, lead rows, open time-frame bars and metadata strings — validates its
//! invariants and charges one shared host-memory budget before any payload buffer is
//! copied or allocated, preventing memo-sharing amplification.

use std::collections::HashMap;
use std::ops::ControlFlow;

use numpy::{
    PyArray1, PyArrayDescrMethods, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::conversion::FromPyObjectOwned;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};
use volas_core::{
    datetime::NAT, Column, DType, DataFrame, Index, IndexKind, StrBuffer, StrBufferBuilder, Tz,
    Validity, VolasError,
};

use crate::coerce::{numpy_bools, numpy_input, parse_dtype, Plain};
use crate::pickle::{entry, malformed, tz_from_state};
use crate::sequence::{sequence_iter, sequence_with, Held};
use crate::{pyerr, TfState};

/// Cumulative byte budget for one `_unpickle` call, bounded by the host's physical
/// memory through [`volas_core::admit_bytes`].
pub(crate) struct PickleBudget {
    used: u128,
}

impl PickleBudget {
    pub(crate) fn new() -> Self {
        Self { used: 0 }
    }

    /// Charge `bytes` for `count` items of `storage`, refusing past physical memory
    /// before anything is allocated.
    pub(crate) fn charge(&mut self, count: usize, bytes: u128, storage: &str) -> PyResult<()> {
        let total = self.used.saturating_add(bytes);
        volas_core::admit_bytes(count, total, storage).map_err(pyerr)?;
        self.used = total;
        Ok(())
    }

    /// Check whether a temporary `bytes` allocation fits alongside already committed
    /// bytes without permanently charging it.
    pub(crate) fn check_additional(&self, count: usize, bytes: u128, storage: &str) -> PyResult<()> {
        let total = self.used.saturating_add(bytes);
        volas_core::admit_bytes(count, total, storage).map_err(pyerr)
    }
}

/// Read sequence items through [`sequence_with`], charging every item's slot and heap
/// bytes into `budget` as it is read.
pub(crate) fn budgeted_sequence_items<'py, T: FromPyObjectOwned<'py> + Held>(
    obj: &Bound<'py, PyAny>,
    storage: &'static str,
    budget: &mut PickleBudget,
) -> PyResult<Vec<T>> {
    let slot = std::mem::size_of::<T>() as u128;
    sequence_with(obj, storage, |item| {
        let value = item.extract::<T>().map_err(Into::into)?;
        budget.charge(1, slot + value.heap() as u128, storage)?;
        Ok(ControlFlow::Continue(Some(value)))
    })
    .map(Option::unwrap_or_default)
}

/// The bytes of a packed validity bitmap covering `len` cells plus the bool buffer read.
fn validity_budget_bytes(len: usize) -> u128 {
    (len as u128).div_ceil(64) * 8 + len as u128
}

/// Inspect a 1-D NumPy array of `T` (native or byte-swapped) without copying. Returns
/// `Some((len, regular_borrowed))` where `regular_borrowed` is true when `numpy_input`
/// borrows the array in place without allocating.
pub(crate) fn inspect_plain<T: Plain>(v: &Bound<'_, PyAny>) -> PyResult<Option<(usize, bool)>> {
    if let Ok(array) = v.cast::<PyArray1<T>>() {
        let _reading = array.try_readonly()?;
        let (len, stride) = (array.len(), array.strides()[0]);
        let regular = (array.data() as usize).is_multiple_of(std::mem::align_of::<T>())
            && (len < 2 || stride == std::mem::size_of::<T>() as isize);
        return Ok(Some((len, regular)));
    }
    let Ok(array) = v.cast::<PyUntypedArray>() else {
        return Ok(None);
    };
    let dtype = array.dtype();
    let other_order = if cfg!(target_endian = "little") { b'>' } else { b'<' };
    let swapped = array.ndim() == 1
        && dtype.kind() == T::KIND
        && dtype.itemsize() == std::mem::size_of::<T>()
        && dtype.byteorder() == other_order;
    Ok(swapped.then(|| (array.len(), false)))
}

/// Inspect a 1-D NumPy bool array without copying.
fn inspect_bools(v: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    let Ok(array) = v.cast::<PyArray1<bool>>() else {
        return Ok(None);
    };
    let _reading = array.try_readonly()?;
    Ok(Some(array.len()))
}

fn require_unchanged(actual: usize, expected: usize) -> PyResult<()> {
    if actual != expected {
        return Err(malformed("state mutated while unpickling"));
    }
    Ok(())
}

/// Materialize a 1-D NumPy array of `T`, verifying its length did not change since inspection.
pub(crate) fn materialize_plain<T: Plain>(
    array: &Bound<'_, PyAny>,
    expected_len: usize,
    what: impl std::fmt::Display,
    storage: &str,
) -> PyResult<Vec<T>> {
    let admitted = numpy_input::<T>(array)?
        .ok_or_else(|| malformed(&format!("{what} are not a 1-D {storage} array")))?;
    require_unchanged(admitted.values().len(), expected_len)?;
    admitted.into_vec()
}

/// `"{dtype} values"`, formatted only on error.
struct ValuesOf<'a>(&'a str);

impl std::fmt::Display for ValuesOf<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} values", self.0)
    }
}

fn height_error(name: Option<&str>, got: usize, expected: usize) -> PyErr {
    match name {
        Some(name) => pyerr(VolasError::Shape(format!(
            "column \"{name}\" has length {got} but frame height is {expected}"
        ))),
        None => pyerr(VolasError::Shape(format!(
            "index length {expected} != series length {got}"
        ))),
    }
}

fn check_height(name: Option<&str>, len: usize, expected_height: Option<usize>) -> PyResult<()> {
    if let Some(expected) = expected_height {
        if len != expected {
            return Err(height_error(name, len, expected));
        }
    }
    Ok(())
}

fn inspect_numeric<T: Plain>(
    values: &Bound<'_, PyAny>,
    what: &ValuesOf<'_>,
    storage: &str,
    budget_label: &str,
    name: Option<&str>,
    expected_height: Option<usize>,
    budget: &mut PickleBudget,
) -> PyResult<usize> {
    let (len, _) = inspect_plain::<T>(values)?
        .ok_or_else(|| malformed(&format!("{what} are not a 1-D {storage} array")))?;
    check_height(name, len, expected_height)?;
    budget.charge(len, len as u128 * std::mem::size_of::<T>() as u128, budget_label)?;
    Ok(len)
}

/// Result of zero-copy pass-1 scanning of a Python string sequence.
struct StrScan<'py> {
    seq: Bound<'py, PyAny>,
    len: usize,
    data_bytes: usize,
}

fn scan_str_sequence<'py>(
    obj: Bound<'py, PyAny>,
    name: Option<&str>,
    expected_height: Option<usize>,
    storage: &'static str,
    budget: &mut PickleBudget,
) -> PyResult<StrScan<'py>> {
    let mut iter = sequence_iter(&obj)?;
    budget.charge(1, std::mem::size_of::<i64>() as u128, storage)?;
    let mut len = 0usize;
    let mut data_bytes = 0usize;
    for item in &mut iter {
        if let Some(expected) = expected_height {
            if len == expected {
                return Err(height_error(name, len + 1, expected));
            }
        }
        let item = item?;
        let cell_bytes = item.cast::<PyString>()?.to_str()?.len();
        budget.charge(len + 1, std::mem::size_of::<i64>() as u128 + cell_bytes as u128, storage)?;
        data_bytes += cell_bytes;
        len += 1;
    }
    check_height(name, len, expected_height)?;
    Ok(StrScan { seq: obj, len, data_bytes })
}

fn materialize_str_buffer(scan: StrScan<'_>) -> PyResult<StrBuffer> {
    let mut builder =
        StrBufferBuilder::try_with_capacities(scan.len, scan.data_bytes).map_err(pyerr)?;
    let mut count = 0usize;
    let mut written = 0usize;
    for item in sequence_iter(&scan.seq)? {
        let item = item?;
        let text = item.cast::<PyString>()?.to_str()?;
        if count == scan.len || text.len() > scan.data_bytes - written {
            return Err(malformed("state mutated while unpickling"));
        }
        builder.push(text);
        count += 1;
        written += text.len();
    }
    require_unchanged(count, scan.len)?;
    Ok(builder.finish())
}

// --- Column plan -------------------------------------------------------------

enum ColumnPayload<'py> {
    F64(Bound<'py, PyAny>, usize),
    F32(Bound<'py, PyAny>, usize),
    Datetime(Bound<'py, PyAny>, usize),
    I64(Bound<'py, PyAny>, usize),
    I32(Bound<'py, PyAny>, usize),
    Bool(Bound<'py, PyAny>, usize),
    Str(StrScan<'py>),
}

/// A pickled column whose dtype, length, validity and memory budget are admitted before
/// any buffer is copied.
pub(crate) struct ColumnPlan<'py> {
    dtype_name: String,
    payload: ColumnPayload<'py>,
    valid: Option<Bound<'py, PyAny>>,
}

impl<'py> ColumnPlan<'py> {
    pub(crate) fn inspect(
        state: &Bound<'py, PyAny>,
        name: Option<&str>,
        expected_height: Option<usize>,
        budget: &mut PickleBudget,
    ) -> PyResult<Self> {
        let (dtype_name, values, valid): (String, Bound<'py, PyAny>, Option<Bound<'py, PyAny>>) =
            state.extract()?;
        let dtype = parse_dtype(&dtype_name)?;
        if valid.is_some() && matches!(dtype, DType::F64 | DType::F32 | DType::Datetime) {
            return Err(malformed(&format!("a {dtype_name} column carries no validity")));
        }
        let what = ValuesOf(&dtype_name);
        let (payload, len) = match dtype {
            DType::F64 => {
                let len = inspect_numeric::<f64>(&values, &what, "float64", "pickled float64 values", name, expected_height, budget)?;
                (ColumnPayload::F64(values, len), len)
            }
            DType::F32 => {
                let len = inspect_numeric::<f32>(&values, &what, "float32", "pickled float32 values", name, expected_height, budget)?;
                (ColumnPayload::F32(values, len), len)
            }
            DType::Datetime => {
                let len = inspect_numeric::<i64>(&values, &what, "int64", "pickled datetime values", name, expected_height, budget)?;
                (ColumnPayload::Datetime(values, len), len)
            }
            DType::I64 => {
                let len = inspect_numeric::<i64>(&values, &what, "int64", "pickled int64 values", name, expected_height, budget)?;
                (ColumnPayload::I64(values, len), len)
            }
            DType::I32 => {
                let len = inspect_numeric::<i32>(&values, &what, "int32", "pickled int32 values", name, expected_height, budget)?;
                (ColumnPayload::I32(values, len), len)
            }
            DType::Bool => {
                let len = inspect_bools(&values)?
                    .ok_or_else(|| malformed(&format!("{what} are not a 1-D bool array")))?;
                check_height(name, len, expected_height)?;
                budget.charge(len, len as u128, "pickled bool values")?;
                (ColumnPayload::Bool(values, len), len)
            }
            DType::Utf8 => {
                let scan = scan_str_sequence(values, name, expected_height, "str values", budget)?;
                let len = scan.len;
                (ColumnPayload::Str(scan), len)
            }
        };
        if let Some(bits) = &valid {
            let bits_len = inspect_bools(bits)?
                .ok_or_else(|| malformed("the validity is not a 1-D bool array"))?;
            if bits_len != len {
                return Err(malformed(&format!("a validity of {bits_len} cells for {len} values")));
            }
            budget.charge(len, validity_budget_bytes(len), "pickled validity")?;
        }
        Ok(ColumnPlan { dtype_name, payload, valid })
    }

    pub(crate) fn dtype(&self) -> DType {
        match &self.payload {
            ColumnPayload::F64(..) => DType::F64,
            ColumnPayload::F32(..) => DType::F32,
            ColumnPayload::Datetime(..) => DType::Datetime,
            ColumnPayload::I64(..) => DType::I64,
            ColumnPayload::I32(..) => DType::I32,
            ColumnPayload::Bool(..) => DType::Bool,
            ColumnPayload::Str(..) => DType::Utf8,
        }
    }

    pub(crate) fn len(&self) -> usize {
        match &self.payload {
            ColumnPayload::F64(_, len)
            | ColumnPayload::F32(_, len)
            | ColumnPayload::Datetime(_, len)
            | ColumnPayload::I64(_, len)
            | ColumnPayload::I32(_, len)
            | ColumnPayload::Bool(_, len) => *len,
            ColumnPayload::Str(scan) => scan.len,
        }
    }

    pub(crate) fn materialize(self) -> PyResult<Column> {
        let len = self.len();
        let validity = match self.valid {
            None => Validity::dense(),
            Some(bits) => {
                let bits = numpy_bools(&bits)?
                    .ok_or_else(|| malformed("the validity is not a 1-D bool array"))?;
                require_unchanged(bits.len(), len)?;
                Validity::from_valid_iter(len, bits)
            }
        };
        let what = ValuesOf(&self.dtype_name);
        match self.payload {
            ColumnPayload::F64(values, len) => {
                Ok(Column::f64(materialize_plain(&values, len, &what, "float64")?))
            }
            ColumnPayload::F32(values, len) => {
                Ok(Column::f32(materialize_plain(&values, len, &what, "float32")?))
            }
            ColumnPayload::Datetime(values, len) => {
                Ok(Column::datetime(materialize_plain(&values, len, &what, "int64")?))
            }
            ColumnPayload::I64(values, len) => {
                Column::i64_with(materialize_plain(&values, len, &what, "int64")?, validity).map_err(pyerr)
            }
            ColumnPayload::I32(values, len) => {
                Column::i32_with(materialize_plain(&values, len, &what, "int32")?, validity).map_err(pyerr)
            }
            ColumnPayload::Bool(values, len) => {
                let v = numpy_bools(&values)?
                    .ok_or_else(|| malformed(&format!("{what} are not a 1-D bool array")))?;
                require_unchanged(v.len(), len)?;
                Column::bool_with(v, validity).map_err(pyerr)
            }
            ColumnPayload::Str(scan) => {
                Column::from_str_buffer(materialize_str_buffer(scan)?, validity).map_err(pyerr)
            }
        }
    }
}

// --- Index plan --------------------------------------------------------------

enum IndexPlanKind<'py> {
    Ready(Index),
    Int64 { name: Option<String>, array: Bound<'py, PyAny>, len: usize },
    Str { name: Option<String>, scan: StrScan<'py> },
    Datetime { name: Option<String>, array: Bound<'py, PyAny>, len: usize, tz: Tz, last_ns: Option<i64> },
}

/// A pickled index validated and charged to [`PickleBudget`] before copying its labels.
pub(crate) struct IndexPlan<'py>(IndexPlanKind<'py>);

impl<'py> IndexPlan<'py> {
    pub(crate) fn admit(state: &Bound<'py, PyAny>, budget: &mut PickleBudget) -> PyResult<Self> {
        let state = state.cast::<PyDict>()?;
        let name: Option<String> = entry(state, "name")?.extract()?;
        if let Some(n) = &name {
            budget.charge(1, n.capacity() as u128, "index name")?;
        }
        let kind: String = entry(state, "kind")?.extract()?;
        match kind.as_str() {
            "range" => {
                let idx = Index::new(
                    name,
                    IndexKind::Range {
                        start: entry(state, "start")?.extract()?,
                        len: entry(state, "len")?.extract()?,
                    },
                )
                .map_err(pyerr)?;
                Ok(IndexPlan(IndexPlanKind::Ready(idx)))
            }
            "integer_range" => {
                let idx = Index::integer_range(
                    name,
                    entry(state, "start")?.extract()?,
                    entry(state, "step")?.extract()?,
                    entry(state, "len")?.extract()?,
                )
                .map_err(pyerr)?;
                Ok(IndexPlan(IndexPlanKind::Ready(idx)))
            }
            "int64" => {
                let array = entry(state, "labels")?;
                let (len, _) = inspect_plain::<i64>(&array)?
                    .ok_or_else(|| malformed("the index labels are not a 1-D int64 array"))?;
                volas_core::admit_rows(len).map_err(pyerr)?;
                budget.charge(len, len as u128 * 8, "the index labels")?;
                Ok(IndexPlan(IndexPlanKind::Int64 { name, array, len }))
            }
            "str" => {
                let scan = scan_str_sequence(entry(state, "labels")?, None, None, "index labels", budget)?;
                volas_core::admit_rows(scan.len).map_err(pyerr)?;
                Ok(IndexPlan(IndexPlanKind::Str { name, scan }))
            }
            "datetime" => {
                let tz = tz_from_state(state.py(), &entry(state, "tz")?)?;
                let array = entry(state, "labels")?;
                let (len, regular) = inspect_plain::<i64>(&array)?
                    .ok_or_else(|| malformed("the index labels are not a 1-D int64 array"))?;
                volas_core::admit_rows(len).map_err(pyerr)?;
                budget.charge(len, len as u128 * 8, "the index labels")?;
                if regular {
                    let admitted = numpy_input::<i64>(&array)?
                        .expect("inspected as regular 1-D int64 array");
                    let labels = admitted.values();
                    if let Some(first_bad) = first_invalid_datetime(labels) {
                        Index::new(None, IndexKind::Datetime(first_bad.into(), tz.clone()))
                            .map_err(pyerr)?;
                    }
                    let last_ns = labels.last().copied();
                    Ok(IndexPlan(IndexPlanKind::Datetime { name, array, len, tz, last_ns }))
                } else {
                    let labels = materialize_plain::<i64>(&array, len, "the index labels", "int64")?;
                    let idx = Index::new(name, IndexKind::Datetime(labels.into(), tz)).map_err(pyerr)?;
                    Ok(IndexPlan(IndexPlanKind::Ready(idx)))
                }
            }
            other => Err(malformed(&format!("index kind {other:?}"))),
        }
    }

    pub(crate) fn len(&self) -> usize {
        match &self.0 {
            IndexPlanKind::Ready(idx) => idx.len(),
            IndexPlanKind::Int64 { len, .. } | IndexPlanKind::Datetime { len, .. } => *len,
            IndexPlanKind::Str { scan, .. } => scan.len,
        }
    }

    /// Strict datetime zone and last instant when this index is a `DatetimeIndex`.
    pub(crate) fn datetime_meta(&self) -> Option<(&Tz, Option<i64>)> {
        match &self.0 {
            IndexPlanKind::Datetime { tz, last_ns, .. } => Some((tz, *last_ns)),
            IndexPlanKind::Ready(idx) => match (idx.kind(), idx.is_strict_datetime()) {
                (IndexKind::Datetime(labels, tz), true) => Some((tz, labels.last().copied())),
                _ => None,
            },
            _ => None,
        }
    }

    /// Validate this index as an open time-frame period's timestamps without copying.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn admit_open_timestamps(
        &self,
        data_names: &[String],
        data_dtypes: &[DType],
        main_tz: &Tz,
        time_frame: volas_time::TimeFrame,
        forming: Option<i64>,
        open_names: &[String],
        open_dtypes: &[DType],
    ) -> PyResult<()> {
        let check = |open_tz, open_ts| {
            TfState::admit_restored_open_meta(
                data_names, data_dtypes, main_tz, time_frame, forming,
                open_names, open_dtypes, open_tz, open_ts,
            )
        };
        match &self.0 {
            IndexPlanKind::Datetime { array, len, tz, .. } => {
                let admitted = numpy_input::<i64>(array)?
                    .ok_or_else(|| malformed("the index labels are not a 1-D int64 array"))?;
                require_unchanged(admitted.values().len(), *len)?;
                check(Some(tz), admitted.values())
            }
            IndexPlanKind::Ready(idx) => match (idx.kind(), idx.is_strict_datetime()) {
                (IndexKind::Datetime(ts, zone), true) => check(Some(zone), ts.as_slice()),
                _ => check(None, &[]),
            },
            _ => check(None, &[]),
        }
    }

    pub(crate) fn materialize(self) -> PyResult<Index> {
        match self.0 {
            IndexPlanKind::Ready(idx) => Ok(idx),
            IndexPlanKind::Int64 { name, array, len } => {
                let labels = materialize_plain::<i64>(&array, len, "the index labels", "int64")?;
                Index::new(name, IndexKind::Int64(labels.into())).map_err(pyerr)
            }
            IndexPlanKind::Str { name, scan } => {
                let labels = materialize_str_buffer(scan)?;
                Index::new(name, IndexKind::Str(labels)).map_err(pyerr)
            }
            IndexPlanKind::Datetime { name, array, len, tz, .. } => {
                let labels = materialize_plain::<i64>(&array, len, "the index labels", "int64")?;
                Index::new(name, IndexKind::Datetime(labels.into(), tz)).map_err(pyerr)
            }
        }
    }
}

/// A minimal 1- or 2-element witness when `labels` violates strict datetime order or holds `NaT`.
fn first_invalid_datetime(labels: &[i64]) -> Option<Vec<i64>> {
    if labels.first() == Some(&NAT) {
        return Some(vec![NAT]);
    }
    labels.windows(2).find_map(|w| (w[1] == NAT || w[0] >= w[1]).then(|| vec![w[0], w[1]]))
}

// --- Frame plan --------------------------------------------------------------

/// A pickled frame (`names`, `columns`, `index`) validated and budgeted before any
/// column or label buffer is copied.
pub(crate) struct FramePlan<'py> {
    names: Vec<String>,
    name_to_pos: HashMap<String, usize>,
    columns: Vec<ColumnPlan<'py>>,
    index: IndexPlan<'py>,
}

fn admit_unique_names(
    state: &Bound<'_, PyDict>,
    budget: &mut PickleBudget,
) -> PyResult<(Vec<String>, HashMap<String, usize>)> {
    let names = budgeted_sequence_items::<String>(&entry(state, "names")?, "column labels", budget)?;
    let mut name_to_pos = HashMap::with_capacity(names.len());
    for (pos, name) in names.iter().enumerate() {
        if name_to_pos.insert(name.clone(), pos).is_some() {
            return Err(pyerr(VolasError::Value(format!("duplicate column name \"{name}\""))));
        }
    }
    Ok((names, name_to_pos))
}

fn admit_frame_columns<'py>(
    state: &Bound<'py, PyDict>,
    names: &[String],
    height: usize,
    expected_dtypes: Option<&[DType]>,
    budget: &mut PickleBudget,
) -> PyResult<Vec<ColumnPlan<'py>>> {
    let mut columns = Vec::with_capacity(names.len());
    for column in sequence_iter(&entry(state, "columns")?)? {
        if columns.len() == names.len() {
            return Err(pyerr(VolasError::Shape(format!(
                "column names and columns have different lengths ({} vs more)",
                names.len()
            ))));
        }
        let pos = columns.len();
        let col = ColumnPlan::inspect(&column?, Some(&names[pos]), Some(height), budget)?;
        if let Some(dtypes) = expected_dtypes {
            if col.dtype() != dtypes[pos] {
                return Err(PyValueError::new_err(
                    "the time_frame state is not the frame's own: \"open\" holds other bars than the forming period's of its data columns",
                ));
            }
        }
        columns.push(col);
    }
    if columns.len() != names.len() {
        return Err(pyerr(VolasError::Shape(format!(
            "{} names but {} columns",
            names.len(),
            columns.len()
        ))));
    }
    Ok(columns)
}

impl<'py> FramePlan<'py> {
    pub(crate) fn admit(
        state: &Bound<'py, PyDict>,
        require_height: Option<usize>,
        budget: &mut PickleBudget,
    ) -> PyResult<Self> {
        let (names, name_to_pos) = admit_unique_names(state, budget)?;
        let index = IndexPlan::admit(&entry(state, "index")?, budget)?;
        let height = index.len();
        if let Some(required) = require_height {
            if height != required {
                return Err(malformed("a Row of other than one row"));
            }
        }
        let columns = admit_frame_columns(state, &names, height, None, budget)?;
        Ok(FramePlan { names, name_to_pos, columns, index })
    }

    /// Admit an open time-frame bar frame, checking its column names, index kind/tz/period
    /// and column dtypes against the parent frame before inspecting or charging any large
    /// column buffers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn admit_open(
        state: &Bound<'py, PyDict>,
        data_names: &[String],
        data_dtypes: &[DType],
        main_tz: &Tz,
        time_frame: volas_time::TimeFrame,
        forming: Option<i64>,
        budget: &mut PickleBudget,
    ) -> PyResult<Self> {
        let (names, name_to_pos) = admit_unique_names(state, budget)?;
        let index = IndexPlan::admit(&entry(state, "index")?, budget)?;
        index.admit_open_timestamps(
            data_names, data_dtypes, main_tz, time_frame, forming,
            &names, data_dtypes,
        )?;
        let columns = admit_frame_columns(state, &names, index.len(), Some(data_dtypes), budget)?;
        Ok(FramePlan { names, name_to_pos, columns, index })
    }

    pub(crate) fn names(&self) -> &[String] {
        &self.names
    }

    pub(crate) fn height(&self) -> usize {
        self.index.len()
    }

    pub(crate) fn has_column(&self, name: &str) -> bool {
        self.name_to_pos.contains_key(name)
    }

    pub(crate) fn dtype_of(&self, name: &str) -> Option<DType> {
        self.name_to_pos.get(name).map(|&pos| self.columns[pos].dtype())
    }

    pub(crate) fn index(&self) -> &IndexPlan<'py> {
        &self.index
    }

    /// A zero-row frame carrying only `data_names` and their dtypes: lets directive
    /// rebinding and aggregator checks run before any column buffer is materialized.
    pub(crate) fn empty_data_frame(&self, data_names: &[String]) -> DataFrame {
        let cols: Vec<Column> = data_names
            .iter()
            .map(|n| Column::na_of(self.dtype_of(n).expect("data column exists"), 0))
            .collect();
        DataFrame::new(data_names.to_vec(), cols, None).expect("empty schema frame is valid")
    }

    pub(crate) fn materialize(self) -> PyResult<DataFrame> {
        // Materialize and validate the index before copying column payloads.
        let index = self.index.materialize()?;
        let mut columns = Vec::with_capacity(self.columns.len());
        for col in self.columns {
            columns.push(col.materialize()?);
        }
        DataFrame::new(self.names, columns, Some(index)).map_err(pyerr)
    }
}

