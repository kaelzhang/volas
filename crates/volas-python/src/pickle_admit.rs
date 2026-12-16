//! Cumulative memory budget and two-phase (plan -> materialize) admission for
//! `_unpickle`. Every channel — frame columns, index labels, carried states, raw
//! checkpoints, lead rows, open time-frame bars and metadata strings — validates its
//! invariants and charges one shared host-memory budget before any payload buffer is
//! copied or allocated, preventing memo-sharing amplification.

use std::cmp::Ordering;
use std::collections::HashMap;

use numpy::{PyArray1, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};
use volas_core::{
    datetime::NAT, Column, DType, DataFrame, Index, StrBuffer, StrBufferBuilder, Tz, Validity,
    VolasError,
};
use volas_time::AggSpec;

use crate::errors::pyerr;
use crate::numpy_input::{numpy_bools, Plain};
use crate::pickle::{entry, malformed};
use crate::sequence::{declared_len, sequence_iter, Utf8Counter};

mod index;
pub(crate) use index::IndexPlan;

use volas_core::{MemoryBudget, MemoryReservation};

/// A standalone restore owns its budget. A resident admission borrows the same
/// ledger and receives the reservation it is preparing explicitly.
enum Ledger<'a> {
    Owned(MemoryBudget),
    Borrowed(&'a mut MemoryBudget),
}

impl Ledger<'_> {
    fn get(&self) -> &MemoryBudget {
        match self {
            Self::Owned(budget) => budget,
            Self::Borrowed(budget) => budget,
        }
    }

    fn get_mut(&mut self) -> &mut MemoryBudget {
        match self {
            Self::Owned(budget) => budget,
            Self::Borrowed(budget) => budget,
        }
    }
}

enum Admission<'a> {
    Temporary,
    Resident(&'a mut MemoryReservation),
}

/// Cumulative byte budget for one pickle restore.
pub(crate) struct PickleBudget<'a> {
    ledger: Ledger<'a>,
    admission: Admission<'a>,
    workspace: u128,
    continuation: MemoryReservation,
}

impl PickleBudget<'static> {
    pub(crate) fn new() -> Self {
        Self::with_budget(MemoryBudget::host_default())
    }

    #[cfg(test)]
    pub(crate) fn with_cap(cap: u64) -> Self {
        Self::with_budget(MemoryBudget::with_cap(Some(cap)))
    }

    fn with_budget(budget: MemoryBudget) -> Self {
        Self {
            ledger: Ledger::Owned(budget),
            admission: Admission::Temporary,
            workspace: 0,
            continuation: MemoryReservation::untracked(),
        }
    }
}

impl PickleBudget<'_> {
    #[cfg(test)]
    pub(crate) fn committed(&self) -> u128 {
        self.ledger.get().committed()
    }

    /// Admit one payload on the shared restore ledger.
    pub(crate) fn charge(&mut self, count: usize, bytes: u128, storage: &'static str) -> PyResult<()> {
        let budget = self.ledger.get_mut();
        let peak = bytes.checked_add(self.workspace)
            .ok_or_else(|| pyerr(volas_core::materialization::capacity_overflow(storage)))?;
        budget.check_transient(count, peak, storage).map_err(pyerr)?;
        match &mut self.admission {
            Admission::Temporary => {
                let mut scope = budget.scope();
                scope.charge_persistent(count, bytes, storage).map_err(pyerr)?;
                scope.commit();
                Ok(())
            }
            Admission::Resident(credit) => {
                let total = credit.bytes().checked_add(bytes)
                    .ok_or_else(|| pyerr(volas_core::materialization::capacity_overflow(storage)))?;
                credit.try_resize(budget, count, total, storage).map_err(pyerr)
            }
        }
    }

    /// Charge schema preparation to the restore scope, outside persistent replay credit.
    pub(crate) fn schema(&mut self, count: usize, bytes: u128, role: &'static str) -> PyResult<()> {
        self.check_additional(count, bytes + self.workspace, role)?;
        let mut scope = self.ledger.get_mut().scope();
        scope.charge_persistent(count, bytes, role).map_err(pyerr)?;
        scope.commit();
        Ok(())
    }

    pub(crate) fn schema_vec<T>(&mut self, count: usize, role: &'static str) -> PyResult<Vec<T>> {
        self.schema(count, count as u128 * size_of::<T>() as u128, role)?;
        volas_core::reserve_rows(count, role).map_err(pyerr)
    }

    pub(crate) fn schema_text(&mut self, name: &str, role: &'static str) -> PyResult<String> {
        self.schema(1, name.len() as u128, role)?;
        let mut text = String::new();
        volas_core::reserve_row_storage(name.len(), role, |n| text.try_reserve_exact(n)).map_err(pyerr)?;
        text.push_str(name);
        Ok(text)
    }

    pub(crate) fn admit_transfer<T>(
        &mut self,
        admit: impl FnOnce(&mut PickleBudget<'_>) -> PyResult<T>,
    ) -> PyResult<(T, MemoryReservation)> {
        let mut reservation = MemoryReservation::untracked();
        let plan = self.admit_resident(&mut reservation, admit)?;
        Ok((plan, reservation))
    }

    fn admit_resident<T>(
        &mut self,
        reservation: &mut MemoryReservation,
        admit: impl FnOnce(&mut PickleBudget<'_>) -> PyResult<T>,
    ) -> PyResult<T> {
        let before = reservation.bytes();
        let mut priced = PickleBudget {
            ledger: Ledger::Borrowed(self.ledger.get_mut()),
            admission: Admission::Resident(reservation),
            workspace: self.workspace,
            continuation: MemoryReservation::untracked(),
        };
        let result = admit(&mut priced);
        drop(priced);
        if result.is_err() {
            reservation.shrink_to(before);
        }
        result
    }

    /// Add the preflight charge for buffers that will move into the live frame.
    pub(crate) fn admit_live<T>(
        &mut self,
        admit: impl FnOnce(&mut PickleBudget<'_>) -> PyResult<T>,
    ) -> PyResult<T> {
        let mut reservation = std::mem::take(&mut self.continuation);
        let result = self.admit_resident(&mut reservation, admit);
        self.continuation = reservation;
        result
    }

    /// Keep decode workspace charged for the operation that owns it.
    pub(crate) fn restore<T>(
        &mut self,
        decode: impl FnOnce(&mut PickleBudget<'_>) -> PyResult<T>,
    ) -> PyResult<T> {
        let mut scope = self.ledger.get_mut().scope();
        let mut restore = PickleBudget {
            ledger: Ledger::Borrowed(&mut scope),
            admission: Admission::Temporary,
            workspace: 0,
            continuation: MemoryReservation::untracked(),
        };
        decode(&mut restore)
    }

    pub(crate) fn finish_live<T>(
        &mut self,
        restore: impl FnOnce(volas_core::MemoryReservation, &mut volas_core::MemoryBudget) -> PyResult<T>,
    ) -> PyResult<T> {
        let reservation = std::mem::take(&mut self.continuation);
        // The replay workspace is a preflight ceiling, and restore itself admits
        // the specific state/lead allocations it uses.
        restore(reservation, self.ledger.get_mut())
    }

    pub(crate) fn materialize_live_words<T>(
        &mut self,
        count: usize,
        bytes: u128,
        build: impl FnOnce(&mut volas_core::MemoryBudget) -> PyResult<T>,
    ) -> PyResult<T> {
        let credit = self.continuation.bytes();
        credit.checked_sub(bytes)
            .ok_or_else(|| pyerr(VolasError::Value("missing checkpoint word credit".into())))?;
        let role = "checkpoint state words";
        let budget = self.ledger.get_mut();
        // This stage is same-ledger and fits entirely inside the existing credit.
        let stage = self.continuation.stage_growth(budget, count, credit, role).map_err(pyerr)?;
        let mut workspace = stage.mutation_budget(budget, credit - bytes);
        build(&mut workspace)
    }

    pub(crate) fn materialize<T>(
        &mut self,
        build: impl FnOnce(&mut volas_core::MemoryBudget) -> PyResult<T>,
    ) -> PyResult<T> {
        let workspace = self.workspace;
        self.ledger.get_mut().transient(|scope| {
            scope.charge_persistent(1, workspace, "pickle replay workspace").map_err(pyerr)?;
            build(scope)
        })
    }

    /// Check whether a temporary `bytes` allocation fits alongside already committed
    /// bytes without permanently charging it.
    pub(crate) fn check_additional(
        &self,
        count: usize,
        bytes: u128,
        storage: &'static str,
    ) -> PyResult<()> {
        self.ledger.get()
            .check_transient(count, bytes, storage)
            .map_err(pyerr)
    }

    /// A backed checkpoint's replay workspace must fit beside the final resident data.
    pub(crate) fn require_workspace(
        &mut self,
        count: usize,
        bytes: u128,
        storage: &'static str,
    ) -> PyResult<()> {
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
    budget.schema(1, first_bytes as u128, storage)?;
    let mut out = budget.schema_vec(declared.clamp(1, 4096), storage)?;
    out.push(first_val);
    for item in iter {
        let (val, item_bytes) = extract(item?)?;
        budget.schema(1, item_bytes as u128, storage)?;
        if out.len() == out.capacity() {
            let old = out.capacity();
            let new = volas_core::materialization::growth_capacity(old, old + 1);
            let step = size_of::<T>() as u128;
            budget.check_additional(new, new as u128 * step, storage)?;
            budget.schema(new, (new - old) as u128 * step, storage)?;
            volas_core::reserve_row_storage(new, storage, |_| out.try_reserve_exact(new - old)).map_err(pyerr)?;
        }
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
    budgeted_borrowed_items(
        obj,
        storage,
        std::mem::size_of::<String>() as u128,
        budget,
        |item| {
            let s: Bound<'py, PyString> = item.extract()?;
            let len = utf8.count(&s)?;
            Ok((s, len))
        },
    )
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
        let wrong_columns =
            || malformed("raw_schema columns must match the frame's data columns in order");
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
        let mut dtypes = volas_core::reserve_rows(count, "raw_schema").map_err(pyerr)?;
        for ((name, dtype), expected) in pairs.iter().zip(data_names) {
            if name.to_str()? != expected.as_str() {
                return Err(wrong_columns());
            }
            dtypes.push(dtype_from_name(dtype.to_str()?).ok_or_else(|| malformed("unknown raw_schema dtype"))?);
        }
        budget.schema(count, DataFrame::quote_schema_storage(data_names).map_err(pyerr)?, "pickle raw frame schema")?;
        Ok(Self(dtypes))
    }

    pub(crate) fn materialize(self, data_names: Vec<String>, index: &Index) -> PyResult<DataFrame> {
        let mut columns = volas_core::reserve_rows(self.0.len(), "raw_schema").map_err(pyerr)?;
        for dtype in self.0 {
            columns.push(Column::na_of(dtype, 0).map_err(pyerr)?);
        }
        DataFrame::new(data_names, columns, Some(index.clone())).map_err(pyerr)
    }
}

/// The bytes of a packed validity bitmap covering `len` cells plus the bool buffer read.
fn validity_budget_bytes(len: usize) -> u128 {
    (len as u128).div_ceil(64) * 8 + len as u128
}

pub(crate) use crate::numpy_input::NumpyInput as NumpyView;

/// Inspect a 1-D NumPy bool array without copying, validating its stride range
/// before acquiring any read borrow.
fn inspect_bools(v: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    let Ok(array) = v.cast::<PyArray1<bool>>() else {
        return Ok(None);
    };
    let view = NumpyView::<u8>::from_untyped(array.as_untyped(), "NumPy bool array")?;
    Ok(Some(view.len()))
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
    view.into_vec()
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
    budget.charge(
        len,
        len as u128 * std::mem::size_of::<T>() as u128,
        "NumPy values",
    )?;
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
        return Ok((
            StrScan {
                seq: obj,
                len: 0,
                data_bytes: 0,
            },
            LabelScan::Monotonic,
        ));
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
    budget.charge(
        1,
        sentinel
            .saturating_add(sentinel)
            .saturating_add(first_bytes as u128),
        storage,
    )?;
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
    Ok((
        StrScan {
            seq: obj,
            len,
            data_bytes,
        },
        order,
    ))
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
        let text = crate::sequence::code_point_copy(item.cast::<PyString>()?, "str values")?;
        if count == scan.len || text.len() > scan.data_bytes - written {
            return Err(malformed("state mutated while unpickling"));
        }
        builder.push(&text);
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
    payload: &ColumnPayload<'_>,
    na: Option<&Bound<'_, PyAny>>,
    len: usize,
) -> PyResult<()> {
    let mask = na
        .map(|bits| -> PyResult<NumpyView<'_, u8>> {
            let array = bits.cast::<PyArray1<bool>>()?;
            NumpyView::<u8>::from_untyped(array.as_untyped(), "NumPy bool array")
        })
        .transpose()?;
    if let Some(ref view) = mask {
        require_unchanged(view.len(), len)?;
    }
    let missing = |row| mask.as_ref().is_some_and(|bits| bits.get(row) != 0);
    if mask.is_some() && !(0..len).any(&missing) {
        return Err(malformed("a dense column must omit its NA bitmap"));
    }
    if let ColumnPayload::Datetime(values, _) = payload {
        let view = NumpyView::<i64>::inspect(values)?
            .ok_or_else(|| malformed("invalid datetime payload"))?;
        require_unchanged(view.len(), len)?;
        if (0..len)
            .filter(|&row| !missing(row))
            .any(|row| view.get(row) == NAT)
        {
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
    pub(crate) fn inspect(state: &Bound<'py, PyAny>, budget: &mut PickleBudget) -> PyResult<Self> {
        let state = state.cast_exact::<PyTuple>()?;
        let (dtype_py, values, na): (
            Bound<'py, PyString>,
            Bound<'py, PyAny>,
            Option<Bound<'py, PyAny>>,
        ) = state.as_any().extract()?;
        let dtype =
            dtype_from_name(dtype_py.to_str()?).ok_or_else(|| malformed("unknown column dtype"))?;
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
                return Err(malformed(&format!(
                    "an NA bitmap of {bits_len} cells for {len} values"
                )));
            }
        }
        admit_column_mask(&payload, na.as_ref(), len)?;
        Ok(ColumnPlan {
            dtype_name,
            payload,
            na,
        })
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

    pub(crate) fn inspect_f64_words(
        &self, inspect: impl FnOnce(&NumpyView<'_, f64>) -> bool,
    ) -> PyResult<bool> {
        if self.na.is_some() {
            return Ok(false);
        }
        let ColumnPayload::F64(values, _) = &self.payload else { return Ok(false); };
        Ok(NumpyView::<f64>::inspect(values)?.as_ref().is_some_and(inspect))
    }

    pub(crate) fn materialize(self) -> PyResult<Column> {
        let len = self.len();
        let validity = match self.na {
            None => Validity::dense(),
            Some(bits) => {
                let bits = materialize_bools(&bits, len, || {
                    "the NA bitmap is not a 1-D bool array".into()
                })?;
                let validity =
                    Validity::from_valid_iter(len, bits.into_iter().map(|missing| !missing))
                        .map_err(pyerr)?;
                if !validity.has_nulls() {
                    return Err(malformed("a dense column must omit its NA bitmap"));
                }
                validity
            }
        };
        let what = ValuesOf(self.dtype_name);
        match self.payload {
            ColumnPayload::F64(values, len) => {
                Column::f64_with(materialize_plain(&values, len, &what, "float64")?, validity)
                    .map_err(pyerr)
            }
            ColumnPayload::F32(values, len) => {
                Column::f32_with(materialize_plain(&values, len, &what, "float32")?, validity)
                    .map_err(pyerr)
            }
            ColumnPayload::Datetime(values, len) => {
                Column::datetime_with(materialize_plain(&values, len, &what, "int64")?, validity)
                    .map_err(pyerr)
            }
            ColumnPayload::I64(values, len) => {
                Column::i64_with(materialize_plain(&values, len, &what, "int64")?, validity)
                    .map_err(pyerr)
            }
            ColumnPayload::I32(values, len) => {
                Column::i32_with(materialize_plain(&values, len, &what, "int32")?, validity)
                    .map_err(pyerr)
            }
            ColumnPayload::Bool(values, len) => {
                let v =
                    materialize_bools(&values, len, || format!("{what} are not a 1-D bool array"))?;
                Column::bool_with(v, validity).map_err(pyerr)
            }
            ColumnPayload::Str(scan) => {
                Column::from_str_buffer(materialize_str_buffer(scan)?, validity).map_err(pyerr)
            }
        }
    }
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
    let mut columns = budget.schema_vec(expected_cols, "pickle column plans")?;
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
        let count = names_py.len();
        let mut names = budget.schema_vec(count, "pickle frame names")?;
        let mut name_to_pos = HashMap::<String, usize>::new();
        budget.schema(count, volas_core::materialization::hashmap_table_bytes::<String, usize>(count),
            "pickle frame name positions")?;
        volas_core::reserve_row_storage(count, "pickle frame name positions", |n| name_to_pos.try_reserve(n))
            .map_err(pyerr)?;
        for name_py in &names_py {
            let name = name_py.to_str()?;
            if name_to_pos.contains_key(name) {
                return Err(pyerr(VolasError::Value(format!("duplicate column name \"{name}\""))));
            }
            let key = budget.schema_text(name, "pickle frame name keys")?;
            name_to_pos.insert(key, names.len());
            names.push(budget.schema_text(name, "pickle frame name bytes")?);
        }
        budget.schema(count, count as u128 * size_of::<Column>() as u128
            + DataFrame::quote_schema_storage(&names).map_err(pyerr)?, "pickle materialized frame schema")?;
        let height = index.len();
        for (name, col) in names.iter().zip(&columns) {
            col.check_height(Some(name), height)?;
        }
        index.check_fields()?;
        if let Some(required) = require_height {
            if height != required {
                return Err(malformed("a Row of other than one row"));
            }
        }
        Ok(FramePlan {
            names,
            name_to_pos,
            columns,
            index,
        })
    }

    /// Admit an open time-frame bar frame, budgeting its declared lengths before checking
    /// its column names, index kind/tz/period and column dtypes against the parent frame.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn admit_open(
        state: &Bound<'py, PyDict>,
        spec: &AggSpec,
        data_names: &[String],
        data_dtypes: &[DType],
        main_tz: &Tz,
        time_frame: volas_time::TimeFrame,
        forming: Option<i64>,
        budget: &mut PickleBudget,
    ) -> PyResult<Self> {
        if state.len() != 3 {
            return Err(malformed("invalid open time frame record fields"));
        }
        let plan = FramePlan::admit(state, None, budget)?;
        plan.validate_open(spec, data_names, data_dtypes, main_tz, time_frame, forming, budget)?;
        Ok(plan)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn validate_open(
        &self,
        spec: &AggSpec,
        data_names: &[String],
        data_dtypes: &[DType],
        main_tz: &Tz,
        time_frame: volas_time::TimeFrame,
        forming: Option<i64>,
        budget: &PickleBudget<'_>,
    ) -> PyResult<()> {
        let count = self.columns.len();
        budget.check_additional(count, count as u128 * size_of::<DType>() as u128, "pickle open dtypes")?;
        let mut open_dtypes = volas_core::reserve_rows(count, "pickle open dtypes").map_err(pyerr)?;
        open_dtypes.extend(self.columns.iter().map(ColumnPlan::dtype));
        self.index.admit_open_timestamps(
            spec,
            data_names,
            data_dtypes,
            main_tz,
            time_frame,
            forming,
            &self.names,
            &open_dtypes,
        )
    }

    pub(crate) fn names(&self) -> &[String] {
        &self.names
    }

    pub(crate) fn height(&self) -> usize {
        self.index.len()
    }

    pub(crate) fn position(&self, name: &str) -> Option<usize> {
        self.name_to_pos.get(name).copied()
    }

    pub(crate) fn dtype_of(&self, name: &str) -> Option<DType> {
        self.name_to_pos
            .get(name)
            .map(|&pos| self.columns[pos].dtype())
    }

    pub(crate) fn index(&self) -> &IndexPlan<'py> {
        &self.index
    }

    /// A zero-row frame carrying only `data_names` and their dtypes: lets directive
    /// rebinding and aggregator checks run before any column buffer is materialized.
    pub(crate) fn empty_data_frame(&self, data_names: &[String], budget: &mut PickleBudget) -> PyResult<DataFrame> {
        let mut cols = budget.schema_vec(data_names.len(), "pickle binding columns")?;
        let mut names = budget.schema_vec(data_names.len(), "pickle binding names")?;
        for name in data_names {
            names.push(budget.schema_text(name, "pickle binding name bytes")?);
            cols.push(Column::na_of(self.dtype_of(name).expect("data column exists"), 0).map_err(pyerr)?);
        }
        budget.schema(names.len(), DataFrame::quote_schema_storage(&names).map_err(pyerr)?, "pickle binding schema")?;
        DataFrame::from_columns(names, cols, 0).map_err(pyerr)
    }

    pub(crate) fn materialize(self) -> PyResult<DataFrame> {
        // Materialize and validate the index before copying column payloads.
        let index = self.index.materialize()?;
        let mut columns = volas_core::reserve_rows(self.columns.len(), "pickle materialized columns").map_err(pyerr)?;
        for col in self.columns {
            columns.push(col.materialize()?);
        }
        DataFrame::new(self.names, columns, Some(index)).map_err(pyerr)
    }
}

#[cfg(test)]
mod credit_tests;
