//! Cumulative memory budget and two-phase (plan -> materialize) admission for
//! `_unpickle`. Every channel — frame columns, index labels, carried states, raw
//! checkpoints, lead rows, open time-frame bars and metadata strings — validates its
//! invariants and charges one shared host-memory budget before any payload buffer is
//! copied or allocated, preventing memo-sharing amplification.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};
use volas_core::{
    datetime::NAT, Column, DType, DataFrame, Index, IndexKind, StrBuffer, StrBufferBuilder, Tz,
    Validity, VolasError,
};
use volas_time::AggSpec;

use crate::numpy_input::{numpy_bools, numpy_input, Plain};
use crate::pickle::{entry, malformed, tz_from_state};
use crate::sequence::{declared_len, sequence_iter, Utf8Counter};
use crate::{pyerr, TfState};

/// Cumulative byte budget for one `_unpickle` call, bounded by the host's physical
/// memory through [`volas_core::admit_bytes`].
pub(crate) struct PickleBudget {
    used: u128,
    workspace: u128,
}

impl PickleBudget {
    pub(crate) fn new() -> Self {
        Self { used: 0, workspace: 0 }
    }

    /// Charge `bytes` for `count` items of `storage`, refusing past physical memory
    /// before anything is allocated.
    pub(crate) fn charge(&mut self, count: usize, bytes: u128, storage: &str) -> PyResult<()> {
        let total = self.used.saturating_add(bytes);
        volas_core::admit_bytes(count, total.saturating_add(self.workspace), storage).map_err(pyerr)?;
        self.used = total;
        Ok(())
    }

    /// Check whether a temporary `bytes` allocation fits alongside already committed
    /// bytes without permanently charging it.
    pub(crate) fn check_additional(&self, count: usize, bytes: u128, storage: &str) -> PyResult<()> {
        let total = self.used.saturating_add(bytes);
        volas_core::admit_bytes(count, total, storage).map_err(pyerr)
    }

    /// A backed checkpoint's replay workspace must fit beside the final resident data.
    pub(crate) fn require_workspace(&mut self, count: usize, bytes: u128, storage: &str) -> PyResult<()> {
        self.check_additional(count, bytes, storage)?;
        self.workspace = self.workspace.max(bytes);
        Ok(())
    }
}

/// Read borrowed Python items through [`sequence_iter`], admitting the declared length
/// on the first valid item and charging each item's Rust slot plus heap bytes into
/// `budget` without copying string contents during Phase 1.
fn budgeted_borrowed_items<'py, T>(
    obj: &Bound<'py, PyAny>,
    storage: &'static str,
    slot: u128,
    budget: &mut PickleBudget,
    mut extract: impl FnMut(Bound<'py, PyAny>) -> PyResult<(T, usize)>,
) -> PyResult<Vec<T>> {
    let mut iter = sequence_iter(obj)?;
    let Some(first) = iter.next() else {
        return Ok(Vec::new());
    };
    let (first_val, first_bytes) = extract(first?)?;
    let declared = declared_len(obj)?.unwrap_or(0);
    if declared > 0 {
        let bytes = (declared as u128)
            .saturating_mul(slot)
            .saturating_add(first_bytes as u128);
        budget.check_additional(declared, bytes, storage)?;
    }
    budget.charge(1, slot.saturating_add(first_bytes as u128), storage)?;
    let mut out = Vec::new();
    let initial = declared.clamp(1, 4096);
    volas_core::reserve_row_storage(initial, storage, |n| out.try_reserve(n)).map_err(pyerr)?;
    out.push(first_val);
    for item in iter {
        let (val, item_bytes) = extract(item?)?;
        budget.charge(1, slot.saturating_add(item_bytes as u128), storage)?;
        volas_core::reserve_row_storage(1, storage, |n| out.try_reserve(n)).map_err(pyerr)?;
        out.push(val);
    }
    Ok(out)
}

/// Read Python `str` items into borrowed handles without copying UTF-8 bytes yet: each
/// priced at its UTF-8 bytes from its code points ([`Utf8Counter`]), no UTF-8 copy made
/// (and cached on the string) before it is admitted.
pub(crate) fn budgeted_str_items<'py>(
    obj: &Bound<'py, PyAny>,
    storage: &'static str,
    budget: &mut PickleBudget,
) -> PyResult<Vec<Bound<'py, PyString>>> {
    let mut utf8 = Utf8Counter::default();
    budgeted_borrowed_items(obj, storage, std::mem::size_of::<String>() as u128, budget, |item| {
        let s: Bound<'py, PyString> = item.extract()?;
        let len = utf8.count(&s)?;
        Ok((s, len))
    })
}

/// Read Python `(str, str)` pairs into borrowed handles without copying UTF-8 bytes yet,
/// priced as [`budgeted_str_items`] prices them.
pub(crate) fn budgeted_str_pairs<'py>(
    obj: &Bound<'py, PyAny>,
    storage: &'static str,
    budget: &mut PickleBudget,
) -> PyResult<Vec<(Bound<'py, PyString>, Bound<'py, PyString>)>> {
    let mut utf8 = Utf8Counter::default();
    budgeted_borrowed_items(
        obj,
        storage,
        std::mem::size_of::<(String, String)>() as u128,
        budget,
        |item| {
            let (a, b): (Bound<'py, PyString>, Bound<'py, PyString>) = item.extract()?;
            let len = utf8.count(&a)?.saturating_add(utf8.count(&b)?);
            Ok(((a, b), len))
        },
    )
}

fn dtype_from_name(name: &str) -> Option<DType> {
    DType::ALL.into_iter().find(|dtype| dtype.name() == name)
}

/// The admitted column dtypes of an empty time frame's zero-row raw seed.
pub(crate) struct RawSchemaPlan(Vec<DType>);

impl RawSchemaPlan {
    pub(crate) fn admit(
        state: &Bound<'_, PyAny>,
        data_names: &[String],
        budget: &mut PickleBudget,
    ) -> PyResult<Self> {
        let schema = state.cast_exact::<PyList>()?;
        let wrong_columns = || malformed("raw_schema columns must match the frame's data columns in order");
        if schema.len() != data_names.len() {
            return Err(wrong_columns());
        }
        let pairs = budgeted_str_pairs(state, "raw_schema", budget)?;
        if pairs.len() != data_names.len() {
            return Err(wrong_columns());
        }
        let count = pairs.len();
        let slot = std::mem::size_of::<DType>() + std::mem::size_of::<Column>();
        budget.charge(count, count as u128 * slot as u128, "raw_schema")?;
        let dtypes = pairs.iter().zip(data_names).map(|((name, dtype), expected)| {
            if name.to_str()? != expected.as_str() {
                return Err(wrong_columns());
            }
            dtype_from_name(dtype.to_str()?).ok_or_else(|| malformed("unknown raw_schema dtype"))
        }).collect::<PyResult<Vec<_>>>()?;
        Ok(Self(dtypes))
    }

    pub(crate) fn materialize(self, data_names: Vec<String>, index: &Index) -> PyResult<DataFrame> {
        let columns = self.0.into_iter().map(|dtype| Column::na_of(dtype, 0))
            .collect::<volas_core::Result<Vec<_>>>().map_err(pyerr)?;
        DataFrame::new(data_names, columns, Some(index.clone())).map_err(pyerr)
    }
}

/// The bytes of a packed validity bitmap covering `len` cells plus the bool buffer read.
fn validity_budget_bytes(len: usize) -> u128 {
    (len as u128).div_ceil(64) * 8 + len as u128
}

#[allow(dead_code)] // Fields keep the NumPy borrow / object alive while `data` is read.
enum NumpyHold<'py, T: Plain> {
    Native(PyReadonlyArray1<'py, T>),
    Swapped(Bound<'py, PyUntypedArray>),
}

/// Zero-copy read-only view over a 1-D NumPy array of `T` (native regular,
/// strided, unaligned, or byte-swapped).
///
/// Invariant: while a view is alive, nothing may call an API that can run Python code —
/// a dict lookup (`PyDict_GetItem` runs a colliding key's `__eq__` / `__hash__`),
/// `extract`, `getattr`, a method call. Python code can reallocate the array's buffer
/// (`ndarray.resize(..., refcheck=False)`), which the NumPy borrow does not prevent:
/// read every Python input first, then take the view, read it, and drop it.
pub(crate) struct NumpyView<'py, T: Plain> {
    _hold: NumpyHold<'py, T>,
    data: *const u8,
    len: usize,
    stride: isize,
    swapped: bool,
    regular: bool,
}

impl<'py, T: Plain> NumpyView<'py, T> {
    pub(crate) fn inspect(v: &Bound<'py, PyAny>) -> PyResult<Option<Self>> {
        if let Ok(array) = v.cast::<PyArray1<T>>() {
            let reading = array.try_readonly()?;
            let (data, len, stride) = (
                array.data().cast::<u8>().cast_const(),
                array.len(),
                array.strides()[0],
            );
            let regular = (data as usize).is_multiple_of(std::mem::align_of::<T>())
                && (len < 2 || stride == std::mem::size_of::<T>() as isize);
            return Ok(Some(Self {
                _hold: NumpyHold::Native(reading),
                data,
                len,
                stride,
                swapped: false,
                regular,
            }));
        }
        let Ok(array) = v.cast::<PyUntypedArray>() else {
            return Ok(None);
        };
        if !T::swapped_layout(array) {
            return Ok(None);
        }
        // SAFETY: live NumPy array object; its header holds `data`, `len`, and `stride`.
        let data = unsafe { (*array.as_array_ptr()).fields.data.cast::<u8>().cast_const() };
        Ok(Some(Self {
            _hold: NumpyHold::Swapped(array.clone()),
            data,
            len: array.len(),
            stride: array.strides()[0],
            swapped: true,
            regular: false,
        }))
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn as_slice(&self) -> Option<&[T]> {
        if !self.regular {
            return None;
        }
        if self.len == 0 {
            return Some(&[]);
        }
        // SAFETY: `regular` verified aligned, contiguous native `T` storage borrowed by `_hold`.
        Some(unsafe { std::slice::from_raw_parts(self.data.cast::<T>(), self.len) })
    }

    pub(crate) fn get(&self, index: usize) -> T {
        debug_assert!(index < self.len);
        // SAFETY: `index < self.len` lies within the live NumPy buffer; `T: Plain`
        // accepts any bit pattern and is read unaligned while no Python code runs.
        let value = unsafe { self.data.offset(index as isize * self.stride).cast::<T>().read_unaligned() };
        if self.swapped { value.swapped() } else { value }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = T> + '_ {
        (0..self.len).map(|i| self.get(i))
    }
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

/// Materialize a 1-D NumPy array of `T`, checking its length before any gather or copy.
pub(crate) fn materialize_plain<T: Plain>(
    array: &Bound<'_, PyAny>,
    expected_len: usize,
    what: impl std::fmt::Display,
    storage: &str,
) -> PyResult<Vec<T>> {
    let view = NumpyView::<T>::inspect(array)?
        .ok_or_else(|| malformed(&format!("{what} are not a 1-D {storage} array")))?;
    require_unchanged(view.len(), expected_len)?;
    drop(view);
    let admitted = numpy_input::<T>(array)?
        .expect("inspected as a 1-D NumPy array");
    admitted.into_vec()
}

/// Materialize a 1-D NumPy bool array, checking its length before any gather or copy.
fn materialize_bools(
    array: &Bound<'_, PyAny>,
    expected_len: usize,
    err_msg: impl FnOnce() -> String,
) -> PyResult<Vec<bool>> {
    let len = inspect_bools(array)?.ok_or_else(|| malformed(&err_msg()))?;
    require_unchanged(len, expected_len)?;
    Ok(numpy_bools(array)?.expect("inspected as a 1-D bool array"))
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

fn inspect_numeric<T: Plain>(
    values: &Bound<'_, PyAny>,
    what: &ValuesOf<'_>,
    storage: &str,
    budget: &mut PickleBudget,
) -> PyResult<usize> {
    let view = NumpyView::<T>::inspect(values)?
        .ok_or_else(|| malformed(&format!("{what} are not a 1-D {storage} array")))?;
    let len = view.len();
    budget.charge(len, len as u128 * std::mem::size_of::<T>() as u128, "NumPy values")?;
    Ok(len)
}

/// Ordering fact gathered while scanning labels in Phase 1.
enum LabelScan {
    Monotonic,
    AdjacentDuplicate,
    Unordered,
}

fn scan_order<T: Ord>(mut labels: impl Iterator<Item = T>) -> LabelScan {
    let Some(mut prev) = labels.next() else {
        return LabelScan::Monotonic;
    };
    let (mut inc, mut dec) = (true, true);
    for cur in labels {
        match prev.cmp(&cur) {
            Ordering::Equal => return LabelScan::AdjacentDuplicate,
            Ordering::Less => dec = false,
            Ordering::Greater => inc = false,
        }
        if !inc && !dec {
            return LabelScan::Unordered;
        }
        prev = cur;
    }
    LabelScan::Monotonic
}

/// Result of zero-copy pass-1 scanning of a Python string sequence.
struct StrScan<'py> {
    seq: Bound<'py, PyAny>,
    len: usize,
    data_bytes: usize,
}

fn scan_str_sequence<'py>(
    obj: Bound<'py, PyAny>,
    storage: &'static str,
    track_order: bool,
    budget: &mut PickleBudget,
) -> PyResult<(StrScan<'py>, LabelScan)> {
    let mut iter = sequence_iter(&obj)?;
    let declared = declared_len(&obj)?.unwrap_or(0);
    let sentinel = std::mem::size_of::<i64>() as u128;
    let Some(first) = iter.next() else {
        budget.charge(1, sentinel, storage)?;
        return Ok((StrScan { seq: obj, len: 0, data_bytes: 0 }, LabelScan::Monotonic));
    };
    // each string priced from its code points, compared by them (UTF-8 orders as they
    // do): no UTF-8 copy made before the labels are admitted
    let mut utf8 = Utf8Counter::default();
    let first = first?.cast_into::<PyString>()?;
    let first_bytes = utf8.count(&first)?;
    if declared > 0 {
        let declared_bytes = (declared as u128)
            .saturating_mul(sentinel)
            .saturating_add(sentinel)
            .saturating_add(first_bytes as u128);
        budget.check_additional(declared, declared_bytes, storage)?;
    }
    budget.charge(1, sentinel.saturating_add(sentinel).saturating_add(first_bytes as u128), storage)?;
    let mut len = 1usize;
    let mut data_bytes = first_bytes;
    let mut prev = track_order.then_some(first);
    let (mut inc, mut dec, mut adj_dup) = (true, true, false);
    for item in &mut iter {
        let item = item?.cast_into::<PyString>()?;
        let cell_bytes = utf8.count(&item)?;
        budget.charge(len + 1, sentinel + cell_bytes as u128, storage)?;
        if let Some(p) = &prev {
            if !adj_dup && (inc || dec) {
                match code_point_order(p, &item) {
                    Ordering::Equal => adj_dup = true,
                    Ordering::Less => dec = false,
                    Ordering::Greater => inc = false,
                }
            }
            prev = Some(item);
        }
        data_bytes += cell_bytes;
        len += 1;
    }
    let order = if adj_dup {
        LabelScan::AdjacentDuplicate
    } else if inc || dec {
        LabelScan::Monotonic
    } else {
        LabelScan::Unordered
    };
    Ok((StrScan { seq: obj, len, data_bytes }, order))
}

/// The order of the strings `a` and `b` by their code points — the order of their UTF-8
/// bytes — read in place (`PyUnicode_Compare`: no UTF-8 copy, no `__lt__` of a `str`
/// subclass).
fn code_point_order(a: &Bound<'_, PyString>, b: &Bound<'_, PyString>) -> Ordering {
    // SAFETY: two live `str` objects borrowed for the call; the comparison runs no
    // Python code.
    let order = unsafe { pyo3::ffi::PyUnicode_Compare(a.as_ptr(), b.as_ptr()) };
    order.cmp(&0)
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

fn admit_column_mask(
    payload: &ColumnPayload<'_>, na: Option<&Bound<'_, PyAny>>, len: usize,
) -> PyResult<()> {
    let mask = na.map(|bits| bits.cast::<PyArray1<bool>>()).transpose()?;
    let reading = mask.map(|bits| bits.try_readonly()).transpose()?;
    let missing = |row| {
        let Some(bits) = mask else { return false };
        // SAFETY: the bitmap has the checked column length and the live read
        // borrow above. NumPy bool storage uses one byte per item, potentially
        // strided. Reading the byte avoids interpreting it as a Rust bool.
        unsafe { bits.data().cast::<u8>().offset(row as isize * bits.strides()[0]).read() != 0 }
    };
    if reading.is_some() && !(0..len).any(&missing) {
        return Err(malformed("a dense column must omit its NA bitmap"));
    }
    if let ColumnPayload::Datetime(values, _) = payload {
        let view = NumpyView::<i64>::inspect(values)?.ok_or_else(|| malformed("invalid datetime payload"))?;
        if (0..len).filter(|&row| !missing(row)).any(|row| view.get(row) == NAT) {
            return Err(malformed("a valid datetime slot contains NaT"));
        }
    }
    Ok(())
}

/// A pickled column whose dtype, length, validity and memory budget are admitted before
/// any buffer is copied.
pub(crate) struct ColumnPlan<'py> {
    dtype_name: &'static str,
    payload: ColumnPayload<'py>,
    na: Option<Bound<'py, PyAny>>,
}

impl<'py> ColumnPlan<'py> {
    pub(crate) fn inspect(
        state: &Bound<'py, PyAny>,
        budget: &mut PickleBudget,
    ) -> PyResult<Self> {
        let state = state.cast_exact::<PyTuple>()?;
        let (dtype_py, values, na): (Bound<'py, PyString>, Bound<'py, PyAny>, Option<Bound<'py, PyAny>>) =
            state.as_any().extract()?;
        let dtype = dtype_from_name(dtype_py.to_str()?)
            .ok_or_else(|| malformed("unknown column dtype"))?;
        let dtype_name = dtype.name();
        let what = ValuesOf(dtype_name);
        let (payload, len) = match dtype {
            DType::F64 => {
                let len = inspect_numeric::<f64>(&values, &what, "float64", budget)?;
                (ColumnPayload::F64(values, len), len)
            }
            DType::F32 => {
                let len = inspect_numeric::<f32>(&values, &what, "float32", budget)?;
                (ColumnPayload::F32(values, len), len)
            }
            DType::Datetime => {
                let len = inspect_numeric::<i64>(&values, &what, "int64", budget)?;
                (ColumnPayload::Datetime(values, len), len)
            }
            DType::I64 => {
                let len = inspect_numeric::<i64>(&values, &what, "int64", budget)?;
                (ColumnPayload::I64(values, len), len)
            }
            DType::I32 => {
                let len = inspect_numeric::<i32>(&values, &what, "int32", budget)?;
                (ColumnPayload::I32(values, len), len)
            }
            DType::Bool => {
                let len = inspect_bools(&values)?
                    .ok_or_else(|| malformed(&format!("{what} are not a 1-D bool array")))?;
                budget.charge(len, len as u128, "NumPy values")?;
                (ColumnPayload::Bool(values, len), len)
            }
            DType::Utf8 => {
                values.cast_exact::<PyList>()?;
                let (scan, _) = scan_str_sequence(values, "str values", false, budget)?;
                let len = scan.len;
                (ColumnPayload::Str(scan), len)
            }
        };
        if let Some(bits) = &na {
            let bits_len = inspect_bools(bits)?
                .ok_or_else(|| malformed("the NA bitmap is not a 1-D bool array"))?;
            budget.charge(bits_len, validity_budget_bytes(bits_len), "NumPy values")?;
            if bits_len != len {
                return Err(malformed(&format!("an NA bitmap of {bits_len} cells for {len} values")));
            }
        }
        admit_column_mask(&payload, na.as_ref(), len)?;
        Ok(ColumnPlan { dtype_name, payload, na })
    }

    pub(crate) fn check_height(&self, name: Option<&str>, expected: usize) -> PyResult<()> {
        if self.len() != expected {
            return Err(height_error(name, self.len(), expected));
        }
        Ok(())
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
        let validity = match self.na {
            None => Validity::dense(),
            Some(bits) => {
                let bits = materialize_bools(&bits, len, || "the NA bitmap is not a 1-D bool array".into())?;
                let validity = Validity::from_valid_iter(
                    len, bits.into_iter().map(|missing| !missing),
                ).map_err(pyerr)?;
                if !validity.has_nulls() {
                    return Err(malformed("a dense column must omit its NA bitmap"));
                }
                validity
            }
        };
        let what = ValuesOf(self.dtype_name);
        match self.payload {
            ColumnPayload::F64(values, len) => {
                Column::f64_with(materialize_plain(&values, len, &what, "float64")?, validity).map_err(pyerr)
            }
            ColumnPayload::F32(values, len) => {
                Column::f32_with(materialize_plain(&values, len, &what, "float32")?, validity).map_err(pyerr)
            }
            ColumnPayload::Datetime(values, len) => {
                Column::datetime_with(materialize_plain(&values, len, &what, "int64")?, validity).map_err(pyerr)
            }
            ColumnPayload::I64(values, len) => {
                Column::i64_with(materialize_plain(&values, len, &what, "int64")?, validity).map_err(pyerr)
            }
            ColumnPayload::I32(values, len) => {
                Column::i32_with(materialize_plain(&values, len, &what, "int32")?, validity).map_err(pyerr)
            }
            ColumnPayload::Bool(values, len) => {
                let v = materialize_bools(&values, len, || format!("{what} are not a 1-D bool array"))?;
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
    Int64 { name: Option<Bound<'py, PyString>>, array: Bound<'py, PyAny>, len: usize },
    Str { name: Option<Bound<'py, PyString>>, scan: StrScan<'py> },
    Datetime { name: Option<Bound<'py, PyString>>, array: Bound<'py, PyAny>, len: usize, tz: Tz },
}

fn owned_opt_str(name: Option<Bound<'_, PyString>>) -> PyResult<Option<String>> {
    name.map(|s| Ok(s.to_str()?.to_owned())).transpose()
}

/// A pickled index validated and charged to [`PickleBudget`] before copying its labels.
pub(crate) struct IndexPlan<'py>(IndexPlanKind<'py>);

impl<'py> IndexPlan<'py> {
    pub(crate) fn admit(state: &Bound<'py, PyAny>, budget: &mut PickleBudget) -> PyResult<Self> {
        let state = state.cast::<PyDict>()?;
        let name: Option<Bound<'py, PyString>> = entry(state, "name")?.extract()?;
        if let Some(n) = &name {
            budget.charge(1, Utf8Counter::default().count(n)? as u128, "index name")?;
        }
        let kind_py: Bound<'py, PyString> = entry(state, "kind")?.extract()?;
        match kind_py.to_str()? {
            "range" => {
                let idx = Index::new(
                    owned_opt_str(name)?,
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
                    owned_opt_str(name)?,
                    entry(state, "start")?.extract()?,
                    entry(state, "step")?.extract()?,
                    entry(state, "len")?.extract()?,
                )
                .map_err(pyerr)?;
                Ok(IndexPlan(IndexPlanKind::Ready(idx)))
            }
            "int64" => {
                let array = entry(state, "labels")?;
                let view = NumpyView::<i64>::inspect(&array)?
                    .ok_or_else(|| malformed("the index labels are not a 1-D int64 array"))?;
                let len = view.len();
                budget.charge(len, len as u128 * 8, "NumPy values")?;
                volas_core::admit_rows(len).map_err(pyerr)?;
                let order = match view.as_slice() {
                    Some(labels) => scan_order(labels.iter().copied()),
                    None => scan_order(view.iter()),
                };
                match order {
                    LabelScan::Monotonic => {}
                    LabelScan::AdjacentDuplicate => {
                        Index::new(None, IndexKind::Int64(vec![0, 0].into())).map_err(pyerr)?;
                    }
                    LabelScan::Unordered => {
                        budget.check_additional(
                            len,
                            volas_core::hashset_table_bytes::<&i64>(len),
                            "index label uniqueness table",
                        )?;
                    }
                }
                Ok(IndexPlan(IndexPlanKind::Int64 { name, array, len }))
            }
            "str" => {
                let (scan, order) = scan_str_sequence(entry(state, "labels")?, "index labels", true, budget)?;
                volas_core::admit_rows(scan.len).map_err(pyerr)?;
                match order {
                    LabelScan::Monotonic => {}
                    LabelScan::AdjacentDuplicate => {
                        Index::new(None, IndexKind::Str(["a", "a"].into_iter().collect())).map_err(pyerr)?;
                    }
                    LabelScan::Unordered => {
                        budget.check_additional(
                            scan.len,
                            volas_core::hashset_table_bytes::<&str>(scan.len),
                            "index label uniqueness table",
                        )?;
                    }
                }
                Ok(IndexPlan(IndexPlanKind::Str { name, scan }))
            }
            "datetime" => {
                // A dict lookup can run a colliding key's `__eq__`, and parsing a zone runs
                // Python: both happen while no view of the labels' buffer is alive. The
                // labels are charged before the zone is parsed, then viewed again to scan.
                let array = entry(state, "labels")?;
                let tz_state = entry(state, "tz")?;
                let len = NumpyView::<i64>::inspect(&array)?
                    .ok_or_else(|| malformed("the index labels are not a 1-D int64 array"))?
                    .len();
                budget.charge(len, len as u128 * 8, "NumPy values")?;
                volas_core::admit_rows(len).map_err(pyerr)?;
                let tz = tz_from_state(state.py(), &tz_state)?;
                let view = NumpyView::<i64>::inspect(&array)?
                    .ok_or_else(|| malformed("the index labels are not a 1-D int64 array"))?;
                require_unchanged(view.len(), len)?;
                let bad = match view.as_slice() {
                    Some(labels) => first_invalid_datetime(labels.iter().copied()),
                    None => first_invalid_datetime(view.iter()),
                };
                if let Some(first_bad) = bad {
                    Index::new(None, IndexKind::Datetime(first_bad.into(), tz.clone()))
                        .map_err(pyerr)?;
                }
                Ok(IndexPlan(IndexPlanKind::Datetime { name, array, len, tz }))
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

    /// Validate the main frame's period labels without copying them.
    pub(crate) fn admit_tf_labels(&self, time_frame: volas_time::TimeFrame) -> PyResult<Option<(&Tz, Option<i64>)>> {
        match &self.0 {
            IndexPlanKind::Datetime { array, len, tz, .. } => {
                let view = NumpyView::<i64>::inspect(array)?
                    .ok_or_else(|| malformed("the index labels are not a 1-D int64 array"))?;
                require_unchanged(view.len(), *len)?;
                Ok(Some((tz, TfState::admit_labels(time_frame, tz, view.iter())?)))
            }
            _ => Ok(None),
        }
    }

    /// Validate this index as an open time-frame period's timestamps without copying.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn admit_open_timestamps(
        &self,
        tf: &TfState,
        spec: &AggSpec,
        data_names: &[String],
        data_dtypes: &[DType],
        main_tz: &Tz,
        time_frame: volas_time::TimeFrame,
        forming: Option<i64>,
        open_names: &[String],
        open_dtypes: &[DType],
    ) -> PyResult<()> {
        match &self.0 {
            IndexPlanKind::Datetime { array, len, tz, .. } => {
                let view = NumpyView::<i64>::inspect(array)?
                    .ok_or_else(|| malformed("the index labels are not a 1-D int64 array"))?;
                require_unchanged(view.len(), *len)?;
                tf.admit_restored_open_meta(
                    spec, data_names, data_dtypes, main_tz, time_frame, forming,
                    open_names, open_dtypes, Some(tz), view.iter(),
                )
            }
            _ => tf.admit_restored_open_meta(
                spec, data_names, data_dtypes, main_tz, time_frame, forming,
                open_names, open_dtypes, None, std::iter::empty(),
            ),
        }
    }

    pub(crate) fn materialize(self) -> PyResult<Index> {
        match self.0 {
            IndexPlanKind::Ready(idx) => Ok(idx),
            IndexPlanKind::Int64 { name, array, len } => {
                let labels = materialize_plain::<i64>(&array, len, "the index labels", "int64")?;
                Index::new(owned_opt_str(name)?, IndexKind::Int64(labels.into())).map_err(pyerr)
            }
            IndexPlanKind::Str { name, scan } => {
                let labels = materialize_str_buffer(scan)?;
                Index::new(owned_opt_str(name)?, IndexKind::Str(labels)).map_err(pyerr)
            }
            IndexPlanKind::Datetime { name, array, len, tz, .. } => {
                let labels = materialize_plain::<i64>(&array, len, "the index labels", "int64")?;
                Index::new(owned_opt_str(name)?, IndexKind::Datetime(labels.into(), tz)).map_err(pyerr)
            }
        }
    }
}

/// A minimal 1- or 2-element witness when `labels` violates strict datetime order or holds `NaT`.
fn first_invalid_datetime(mut labels: impl Iterator<Item = i64>) -> Option<Vec<i64>> {
    let mut prev = labels.next()?;
    if prev == NAT {
        return Some(vec![NAT]);
    }
    for cur in labels {
        if cur == NAT || prev >= cur {
            return Some(vec![prev, cur]);
        }
        prev = cur;
    }
    None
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

fn admit_frame_columns<'py>(
    state: &Bound<'py, PyDict>,
    expected_cols: usize,
    budget: &mut PickleBudget,
) -> PyResult<Vec<ColumnPlan<'py>>> {
    let mut columns = Vec::with_capacity(expected_cols);
    for column in sequence_iter(&entry(state, "columns")?)? {
        if columns.len() == expected_cols {
            return Err(pyerr(VolasError::Shape(format!(
                "column names and columns have different lengths ({expected_cols} vs more)"
            ))));
        }
        columns.push(ColumnPlan::inspect(&column?, budget)?);
    }
    if columns.len() != expected_cols {
        return Err(pyerr(VolasError::Shape(format!(
            "{expected_cols} names but {} columns",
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
        let names_py = budgeted_str_items(&entry(state, "names")?, "column labels", budget)?;
        let index = IndexPlan::admit(&entry(state, "index")?, budget)?;
        let columns = admit_frame_columns(state, names_py.len(), budget)?;
        let mut seen = HashSet::with_capacity(names_py.len());
        for name_py in &names_py {
            let s = name_py.to_str()?;
            if !seen.insert(s) {
                return Err(pyerr(VolasError::Value(format!("duplicate column name \"{s}\""))));
            }
        }
        let mut names = Vec::with_capacity(names_py.len());
        let mut name_to_pos = HashMap::with_capacity(names_py.len());
        for (pos, name_py) in names_py.iter().enumerate() {
            let owned = name_py.to_str()?.to_owned();
            name_to_pos.insert(owned.clone(), pos);
            names.push(owned);
        }
        let height = index.len();
        for (name, col) in names.iter().zip(&columns) {
            col.check_height(Some(name), height)?;
        }
        if let Some(required) = require_height {
            if height != required {
                return Err(malformed("a Row of other than one row"));
            }
        }
        Ok(FramePlan { names, name_to_pos, columns, index })
    }

    /// Admit an open time-frame bar frame, budgeting its declared lengths before checking
    /// its column names, index kind/tz/period and column dtypes against the parent frame.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn admit_open(
        state: &Bound<'py, PyDict>,
        tf: &TfState,
        spec: &AggSpec,
        data_names: &[String],
        data_dtypes: &[DType],
        main_tz: &Tz,
        time_frame: volas_time::TimeFrame,
        forming: Option<i64>,
        budget: &mut PickleBudget,
    ) -> PyResult<Self> {
        let plan = FramePlan::admit(state, None, budget)?;
        let open_dtypes: Vec<DType> = plan.columns.iter().map(ColumnPlan::dtype).collect();
        plan.index.admit_open_timestamps(
            tf, spec, data_names, data_dtypes, main_tz, time_frame, forming,
            &plan.names, &open_dtypes,
        )?;
        Ok(plan)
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
    pub(crate) fn empty_data_frame(&self, data_names: &[String]) -> PyResult<DataFrame> {
        let cols: Vec<Column> = data_names
            .iter()
            .map(|n| Column::na_of(self.dtype_of(n).expect("data column exists"), 0).map_err(pyerr))
            .collect::<PyResult<_>>()?;
        DataFrame::new(data_names.to_vec(), cols, None).map_err(pyerr)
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

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::exceptions::PyMemoryError;

    #[test]
    fn unordered_int64_index_checks_hashset_budget_while_monotonic_skips_it() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let make_idx = |vals: Vec<i64>| {
                let d = PyDict::new(py);
                d.set_item("name", py.None()).unwrap();
                d.set_item("kind", "int64").unwrap();
                d.set_item("labels", crate::numpy_array::from_vec(py, vals).unwrap()).unwrap();
                d
            };
            let n = 100usize;
            let data_bytes = (n * 8) as u128;
            let host = u128::from(volas_core::host_memory());
            // Leave room for label storage (800 B) but not for the temporary HashSet (1152 B).
            let mut budget_unord = PickleBudget { used: host - data_bytes - 100, ..PickleBudget::new() };
            let unord_vals: Vec<i64> = (0..n as i64).step_by(2).chain((1..n as i64).step_by(2)).collect();
            let err = IndexPlan::admit(make_idx(unord_vals).as_any(), &mut budget_unord)
                .err()
                .expect("unordered int64 index exceeding hashset budget must fail");
            assert!(err.is_instance_of::<PyMemoryError>(py));

            // Strictly increasing index needs no HashSet, so the same tight budget admits it.
            let mut budget_mono = PickleBudget { used: host - data_bytes - 100, ..PickleBudget::new() };
            let mono_vals: Vec<i64> = (0..n as i64).collect();
            assert!(IndexPlan::admit(make_idx(mono_vals).as_any(), &mut budget_mono).is_ok());
        });
    }
}

