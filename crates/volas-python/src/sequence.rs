//! Python sequences and dicts read into Rust: the one way this crate turns a sequence
//! into a `Vec` (PyO3's own `Vec<T>` extraction is not used — see [`sequence_with_in`]
//! and [`string_items`]), the one place a declared length or aliased string sequence
//! meets host physical memory ([`admit_cells`], [`string_items`],
//! [`numpy_str_column`]), and the one snapshot reader for Python dicts
//! ([`dict_items`]).

use std::ops::ControlFlow;

use pyo3::conversion::FromPyObjectOwned;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::string::PyStringData;
use pyo3::types::{
    PyBool, PyByteArray, PyBytes, PyDict, PyFloat, PyInt, PyList, PySequence, PyString, PyTuple,
};
use pyo3::PyTypeInfo;
use volas_core::budget::{
    try_alloc_exact_vec, try_grow_exact_vec, FundedStrBuilder, MemoryBudget, MemoryReservation,
};
use volas_core::{Column, Validity};

use crate::errors::pyerr;
use crate::frame_input::Planned;

mod cells;
pub(crate) use cells::{declared_column_in, CellLayout};

/// Owned snapshot of a Python sequence's item handles, copied under the GIL before any
/// item-level callback (`__index__`, `__float__`, `__str__`, `__eq__`, `extract`, etc.)
/// runs. Length is validated against the snapshot; any inconsistency is a `ValueError`.
/// Field order is load-bearing (AR7 §5.2): `items` drops strictly before `_reservation`.
pub(crate) struct SequenceSnapshot<'py> {
    items: Vec<Bound<'py, PyAny>>,
    source: Option<(Bound<'py, PyList>, &'static str)>,
    _reservation: MemoryReservation,
}

impl<'py> SequenceSnapshot<'py> {
    /// Snapshot an exact `PyList` under the GIL (no Python callbacks run during copy).
    pub(crate) fn from_list_in(
        list: &Bound<'py, PyList>,
        source: &'static str,
        budget: &MemoryBudget,
    ) -> PyResult<Self> {
        let mut reservation = budget.try_reserve(0, source).map_err(pyerr)?;
        let len = list.len();
        let mut items =
            try_alloc_exact_vec::<Bound<'py, PyAny>>(len, &mut reservation, source)
                .map_err(pyerr)?;
        items.extend(list.iter());
        if items.len() != len {
            let actual = items.len();
            drop(items);
            drop(reservation);
            return Err(crate::errors::val_err(format!(
                "{source} changed from {len} to {actual} rows during snapshot",
            )));
        }
        Ok(Self {
            items,
            source: Some((list.clone(), source)),
            _reservation: reservation,
        })
    }

    /// Snapshot an exact `PyList` carving its exact hold from an active `res`.
    pub(crate) fn from_list_carved(
        list: &Bound<'py, PyList>,
        source: &'static str,
        res: &mut MemoryReservation,
    ) -> PyResult<Self> {
        let len = list.len();
        let mut items =
            try_alloc_exact_vec::<Bound<'py, PyAny>>(len, res, source).map_err(pyerr)?;
        let bytes = (items.capacity() as u128)
            .saturating_mul(std::mem::size_of::<Bound<'py, PyAny>>() as u128);
        items.extend(list.iter());
        if items.len() != len {
            let actual = items.len();
            drop(items);
            res.shrink(bytes.min(u64::MAX as u128) as u64);
            return Err(crate::errors::val_err(format!(
                "{source} changed from {len} to {actual} rows during snapshot",
            )));
        }
        let carved = res
            .carve_retained(bytes.min(u64::MAX as u128) as u64, source)
            .map_err(pyerr)?;
        Ok(Self {
            items,
            source: Some((list.clone(), source)),
            _reservation: carved,
        })
    }

    /// Snapshot an exact `PyTuple` under the GIL.
    pub(crate) fn from_tuple_in(
        tuple: &Bound<'py, PyTuple>,
        budget: &MemoryBudget,
    ) -> PyResult<Self> {
        let mut reservation = budget.try_reserve(0, "sequence snapshot").map_err(pyerr)?;
        let len = tuple.len();
        let mut items =
            try_alloc_exact_vec::<Bound<'py, PyAny>>(len, &mut reservation, "sequence snapshot")
                .map_err(pyerr)?;
        items.extend(tuple.iter());
        if items.len() != len {
            let actual = items.len();
            drop(items);
            drop(reservation);
            return Err(crate::errors::val_err(format!(
                "tuple changed from {len} to {actual} rows during snapshot",
            )));
        }
        Ok(Self {
            items,
            source: None,
            _reservation: reservation,
        })
    }

    /// Snapshot an exact `PyTuple` carving its exact hold from an active `res`.
    pub(crate) fn from_tuple_carved(
        tuple: &Bound<'py, PyTuple>,
        res: &mut MemoryReservation,
    ) -> PyResult<Self> {
        let len = tuple.len();
        let mut items =
            try_alloc_exact_vec::<Bound<'py, PyAny>>(len, res, "sequence snapshot")
                .map_err(pyerr)?;
        let bytes = (items.capacity() as u128)
            .saturating_mul(std::mem::size_of::<Bound<'py, PyAny>>() as u128);
        items.extend(tuple.iter());
        if items.len() != len {
            let actual = items.len();
            drop(items);
            res.shrink(bytes.min(u64::MAX as u128) as u64);
            return Err(crate::errors::val_err(format!(
                "tuple changed from {len} to {actual} rows during snapshot",
            )));
        }
        let carved = res
            .carve_retained(bytes.min(u64::MAX as u128) as u64, "sequence snapshot")
            .map_err(pyerr)?;
        Ok(Self {
            items,
            source: None,
            _reservation: carved,
        })
    }

    /// Snapshot `obj` if it is an exact `PyList` or `PyTuple`.
    pub(crate) fn try_from_container_in(
        obj: &Bound<'py, PyAny>,
        source: &'static str,
        budget: &MemoryBudget,
    ) -> PyResult<Option<Self>> {
        if let Ok(list) = obj.cast_exact::<PyList>() {
            return Self::from_list_in(list, source, budget).map(Some);
        }
        if let Ok(tuple) = obj.cast_exact::<PyTuple>() {
            return Self::from_tuple_in(tuple, budget).map(Some);
        }
        Ok(None)
    }

    pub(crate) fn as_slice(&self) -> &[Bound<'py, PyAny>] {
        &self.items
    }

    pub(crate) fn into_parts(self) -> (Vec<Bound<'py, PyAny>>, MemoryReservation) {
        (self.items, self._reservation)
    }

    /// Verify a snapshotted mutable `PyList` still has the exact snapshot length.
    pub(crate) fn check_source_unchanged(&self) -> PyResult<()> {
        if let Some((list, source)) = &self.source {
            let current = list.len();
            if current != self.items.len() {
                return Err(crate::errors::val_err(format!(
                    "{source} changed from {} to {current} rows after admission",
                    self.items.len()
                )));
            }
        }
        Ok(())
    }
}

/// The most items reserved before any is read past the first. A sequence's length is
/// its own claim — a `range`, a lazy view or a class's `__len__` can declare far more
/// items than any memory holds — so room past this grows with the items actually read.
const INITIAL_ITEMS: usize = 1 << 12;

/// The length `obj` declares, read as `operator.length_hint` reads it: a `len()`
/// raising `TypeError` declares none (`None`); any other error (`range(2**64)`
/// overflowing `Py_ssize_t`) propagates. A claim, never proof of memory.
pub(crate) fn declared_len(obj: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    match obj.len() {
        Ok(declared) => Ok(Some(declared)),
        Err(error) if error.is_instance_of::<PyTypeError>(obj.py()) => Ok(None),
        Err(error) => Err(error),
    }
}

/// The bytes of a Python list's slot: what listing a cell takes past the cell itself.
pub(crate) const LIST_SLOT: usize = std::mem::size_of::<Py<PyAny>>();

/// The cells `v` declares: a NumPy array's own length, another object's `len()`
/// ([`declared_len`]; `None` when it declares none).
pub(crate) fn declared_cells(v: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    match v.cast::<numpy::PyUntypedArray>() {
        Ok(array) => Ok(Some(numpy::PyUntypedArrayMethods::len(array))),
        Err(_) => declared_len(v),
    }
}

/// Admit `count` cells of `size` bytes each (`storage` names them) on `budget` before
/// Python or NumPy expands them — a list, an `astype`, a copy: a declared count is no
/// proof of memory, and what they expand is past any volas admission.
pub(crate) fn admit_cells(
    count: Option<usize>,
    size: usize,
    storage: &'static str,
    budget: &MemoryBudget,
) -> PyResult<MemoryReservation> {
    let count = count.unwrap_or(0);
    budget
        .try_reserve(count as u128 * size as u128, storage)
        .map_err(pyerr)
}

/// A Python `list` paired with its admitted slot reservation.
///
/// Field order is load-bearing (AR7 §5.2): `list` drops strictly before `_admitted` refunds.
pub(crate) struct HeldPyList<'py> {
    list: Bound<'py, PyList>,
    _admitted: MemoryReservation,
}

impl<'py> std::ops::Deref for HeldPyList<'py> {
    type Target = Bound<'py, PyList>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.list
    }
}

/// The cells of the sequence `v` as a Python list, read one item at a time, their count
/// admitted first ([`admit_cells`], a list slot each): the rows `planned` admitted it at,
/// or else the count it declares. Iteration is the sequence's own and may yield more
/// items than its length says: the first item past the admitted count is refused before
/// it is kept ([`bounded_items`]). A sequence declaring no length is admitted item by
/// item as its list grows.
pub(crate) fn listed<'py>(v: &Bound<'py, PyAny>, planned: Planned) -> PyResult<HeldPyList<'py>> {
    match planned {
        Some(planned) => {
            let budget = planned.open_budget()?;
            listed_rows(v, Some(planned.rows()), planned.source(), &budget)
        }
        None => {
            let budget = crate::try_tracked()?;
            listed_rows(v, declared_cells(v)?, "sequence", &budget)
        }
    }
}

/// [`listed`] at most `rows` items (as they are read when `None`), the first past them a
/// `ValueError` naming `source`.
fn listed_rows<'py>(
    v: &Bound<'py, PyAny>,
    rows: Option<usize>,
    source: &str,
    budget: &MemoryBudget,
) -> PyResult<HeldPyList<'py>> {
    let storage = if v.is_instance_of::<numpy::PyUntypedArray>() {
        "NumPy values"
    } else {
        "column values"
    };
    let mut admitted = admit_cells(rows, LIST_SLOT, storage, budget)?;
    let list = PyList::empty(v.py());
    match rows {
        Some(rows) => {
            for item in bounded_items(v, rows, source)? {
                list.append(item?)?;
            }
        }
        None => {
            for item in v.try_iter()? {
                let target = ((list.len() + 1) as u128).saturating_mul(LIST_SLOT as u128);
                crate::frame_budget::grow_reservation_to(&mut admitted, target, storage)?;
                list.append(item?)?;
            }
        }
    }
    Ok(HeldPyList {
        list,
        _admitted: admitted,
    })
}

/// Single-pass sequence intake (AR7 §6.2): reads `rows` items from `v`, normalizes each
/// cell via `held_cell`, grows the caller's single continuous live `envelope`
/// [`MemoryReservation`] in place (zero drop-and-reacquire gap), and classifies cells into
/// `CellLayout` in the same pass so `Inspected::read` does not re-scan the resulting list.
pub(crate) fn held_rows_with_layout<'py>(
    v: &Bound<'py, PyAny>,
    rows: usize,
    source: &str,
    mode: volas_core::FloatNaNMode,
    envelope: &mut MemoryReservation,
    budget: &MemoryBudget,
    mut grow: impl FnMut(&mut MemoryReservation, u128, u128) -> PyResult<()>,
) -> PyResult<(Bound<'py, PyList>, CellLayout<'py>, u128)> {
    let mut held = (rows as u128).saturating_mul(LIST_SLOT as u128);
    let mut min_payload = 0u128;
    grow(envelope, held, min_payload)?;
    let list = PyList::empty(v.py());
    let mut acc = cells::CellLayoutAccumulator::new_in(mode, budget)?;
    for item in bounded_items(v, rows, source)? {
        let cell = crate::cell_scalar::held_cell(item?, |bytes, payload| {
            held = held.saturating_add(bytes);
            min_payload = min_payload.saturating_add(payload);
            grow(envelope, held, min_payload)
        })?;
        acc.push(&cell)?;
        list.append(cell)?;
    }
    if list.len() != rows {
        return Err(crate::errors::val_err(format!(
            "{source} changed from {rows} to {} rows after admission",
            list.len()
        )));
    }
    let layout = acc.finish()?;
    Ok((list, layout, held))
}

/// The items `v` yields, at most the `rows` it was admitted at: the first item past
/// them is a `ValueError` naming `source`, raised before that item is kept.
fn bounded_items<'py, 'a>(
    v: &Bound<'py, PyAny>,
    rows: usize,
    source: &'a str,
) -> PyResult<impl Iterator<Item = PyResult<Bound<'py, PyAny>>> + 'a>
where
    'py: 'a,
{
    let mut items = v.try_iter()?;
    let mut read = 0usize;
    Ok(std::iter::from_fn(move || {
        let item = items.next()?;
        read += 1;
        if read > rows {
            return Some(Err(crate::errors::val_err(format!(
                "{source} changed from {rows} to more than {rows} rows after admission"
            ))));
        }
        Some(item)
    }))
}

/// The items of the Python sequence `obj`, each read as a fixed-size `Copy` value `T`
/// (`storage` names them in a refusal) — [`sequence_with_in`] converting each item by its
/// own extraction. Heap-owning strings never go through single-pass extraction; use
/// [`string_items`] or the `StrBuffer` column builders below so aliased UTF-8 bytes are
/// summed and admitted before any copy.
pub(crate) fn sequence_items<'py, T: FromPyObjectOwned<'py> + Copy>(
    obj: &Bound<'py, PyAny>,
    storage: &'static str,
) -> PyResult<Vec<T>> {
    let read = |item: Bound<'py, PyAny>| {
        Ok(ControlFlow::Continue(Some(
            item.extract::<T>().map_err(Into::into)?,
        )))
    };
    let budget = crate::try_tracked()?;
    sequence_with_in(obj, storage, &budget, read).map(Option::unwrap_or_default)
}

/// Whether `obj` is a binary buffer object (`bytes`, `bytearray`, or `memoryview`).
/// Python's sequence protocol exposes all three as sequences of byte integers, so
/// sequence admission rejects them alongside `str`.
pub(crate) fn is_binary_scalar(obj: &Bound<'_, PyAny>) -> bool {
    obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyByteArray>()
        // SAFETY: `obj` is a live Python object, borrowed for the call; the check
        // runs no Python code and cannot fail.
        || unsafe { pyo3::ffi::PyMemoryView_Check(obj.as_ptr()) != 0 }
}

/// Whether `obj` is an admissible 1-D Python sequence (passes `PySequence_Check`,
/// is not `str`, `bytes`, `bytearray`, or `memoryview`, and has no array-like rank
/// other than 1).
pub(crate) fn is_sequence(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    if obj.is_instance_of::<PyString>() || is_binary_scalar(obj) {
        return Ok(false);
    }
    // SAFETY: `obj` is a live Python object, borrowed for the call; the check
    // runs no Python code and cannot fail.
    if unsafe { pyo3::ffi::PySequence_Check(obj.as_ptr()) } == 0 {
        return Ok(false);
    }
    Ok(crate::array_detect::rank(obj)?.is_none_or(|r| r == 1))
}

/// Check that `obj` is a 1-D Python sequence (not `str`, `bytes`, `bytearray`,
/// `memoryview`, or a non-1-D array-like, passing `PySequence_Check`).
fn sequence_check(obj: &Bound<'_, PyAny>) -> PyResult<()> {
    if obj.is_instance_of::<PyString>() {
        return Err(crate::errors::type_err("Can't extract `str` to `Vec`"));
    }
    if is_binary_scalar(obj) {
        return Err(crate::errors::type_err(format!(
            "Can't extract `{}` as a sequence",
            obj.get_type().name()?
        )));
    }
    if let Some(r) = crate::array_detect::rank(obj)? {
        if r != 1 {
            return Err(crate::errors::type_err(format!(
                "Can't extract {r}-D `{}` as a 1-D sequence",
                obj.get_type().name()?
            )));
        }
    }
    // SAFETY: `obj` is a live Python object, borrowed for the call; the check runs no
    // Python code and cannot fail.
    if unsafe { pyo3::ffi::PySequence_Check(obj.as_ptr()) } == 0 {
        return Err(
            pyo3::CastError::new(obj.as_borrowed(), PySequence::type_object(obj.py()).into_any())
                .into(),
        );
    }
    Ok(())
}

/// Iterate the Python sequence `obj` (refusing `str`, `bytes`, `bytearray`,
/// `memoryview`, and non-sequences, without reserving by declared length).
pub(crate) fn sequence_iter<'py>(
    obj: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, pyo3::types::PyIterator>> {
    sequence_check(obj)?;
    obj.try_iter()
}

/// Read the sequence while admitting its snapshot and output against the caller's
/// remaining budget.
pub(crate) fn sequence_with_in<'py, T: Copy>(
    obj: &Bound<'py, PyAny>,
    storage: &'static str,
    budget: &MemoryBudget,
    read: impl FnMut(Bound<'py, PyAny>) -> PyResult<ControlFlow<(), Option<T>>>,
) -> PyResult<Option<Vec<T>>> {
    let mut res = budget.try_reserve(0, storage).map_err(pyerr)?;
    sequence_with_funded(obj, storage, &mut res, budget, read)
}

/// Read the sequence into an exact-capacity `Vec<T>` funded on `res`, keeping its
/// bytes charged on `res` on success so the caller can carve a retained hold.
pub(crate) fn sequence_with_funded<'py, T: Copy>(
    obj: &Bound<'py, PyAny>,
    storage: &'static str,
    res: &mut MemoryReservation,
    budget: &MemoryBudget,
    read: impl FnMut(Bound<'py, PyAny>) -> PyResult<ControlFlow<(), Option<T>>>,
) -> PyResult<Option<Vec<T>>> {
    sequence_check(obj)?;
    if let Some(snapshot) = SequenceSnapshot::try_from_container_in(obj, "list", budget)? {
        let result = sequence_values_funded(
            snapshot.items.iter().cloned().map(Ok),
            snapshot.items.len(),
            true,
            storage,
            res,
            read,
        )?;
        snapshot.check_source_unchanged()?;
        Ok(result)
    } else {
        let declared = declared_len(obj)?.unwrap_or(0);
        sequence_values_funded(obj.try_iter()?, declared, false, storage, res, read)
    }
}

fn sequence_values_funded<'py, T: Copy>(
    items: impl Iterator<Item = PyResult<Bound<'py, PyAny>>>,
    declared: usize,
    has_snapshot: bool,
    storage: &'static str,
    res: &mut MemoryReservation,
    mut read: impl FnMut(Bound<'py, PyAny>) -> PyResult<ControlFlow<(), Option<T>>>,
) -> PyResult<Option<Vec<T>>> {
    let mut values: Vec<T> = Vec::new();
    let drop_values = |v: Vec<T>, res: &mut MemoryReservation| {
        let bytes = (v.capacity() as u128).saturating_mul(std::mem::size_of::<T>() as u128);
        drop(v);
        res.shrink(bytes.min(u64::MAX as u128) as u64);
    };
    for item in items {
        let item = match item {
            Ok(item) => item,
            Err(err) => {
                drop_values(values, res);
                return Err(err);
            }
        };
        let item = match read(item) {
            Ok(ControlFlow::Continue(item)) => item,
            Ok(ControlFlow::Break(())) => {
                drop_values(values, res);
                return Ok(None);
            }
            Err(err) => {
                drop_values(values, res);
                return Err(err);
            }
        };
        if values.is_empty() && values.capacity() == 0 {
            let initial = if has_snapshot {
                declared
            } else {
                declared.clamp(1, INITIAL_ITEMS)
            };
            let decl_bytes = (declared as u128).saturating_mul(std::mem::size_of::<T>() as u128);
            // Prove declared length fits before allocating `initial`.
            if decl_bytes > 0 {
                res.try_grow(decl_bytes, storage).map_err(pyerr)?;
                res.shrink(decl_bytes.min(u64::MAX as u128) as u64);
            }
            values = try_alloc_exact_vec::<T>(initial, res, storage).map_err(pyerr)?;
        }
        let Some(item) = item else { continue };
        if values.len() == values.capacity() {
            let old = values.capacity();
            let min_capacity = old.saturating_add(1);
            let target_capacity = if has_snapshot {
                declared.max(min_capacity)
            } else {
                old.saturating_mul(2).max(min_capacity)
            };
            if let Err(err) = try_grow_exact_vec(&mut values, target_capacity, res, storage) {
                if !has_snapshot && target_capacity > min_capacity {
                    if let Err(err2) = try_grow_exact_vec(&mut values, min_capacity, res, storage) {
                        drop_values(values, res);
                        return Err(pyerr(err2));
                    }
                } else {
                    drop_values(values, res);
                    return Err(pyerr(err));
                }
            }
        }
        values.push(item);
    }
    Ok(Some(values))
}

/// Try a sequence form, leaving length overflows and other conversion errors intact.
pub(crate) fn probe<T>(result: PyResult<T>) -> PyResult<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error) if Python::attach(|py| error.is_instance_of::<PyTypeError>(py)) => Ok(None),
        Err(error) => Err(error),
    }
}

/// Two-phase string sequence intake into `Vec<String>`: sums total UTF-8 bytes
/// (counting aliased Python `str` objects per occurrence) and admits slots plus text
/// against host physical memory before allocating or copying any string bytes.
pub(crate) fn string_items(obj: &Bound<'_, PyAny>, storage: &'static str) -> PyResult<Vec<String>> {
    if obj.is_instance_of::<PyString>() {
        sequence_check(obj)?;
    }
    let mut budget = crate::try_tracked()?;
    string_items_in_budget(obj, &mut budget, 0, storage, |s| s)
}

/// The strings of `obj` — a list, a tuple, another sequence, or one `str` (a single
/// label) — as `convert` keeps each, within the caller's `budget` beside `spare` more
/// slots the caller fills.
pub(crate) fn string_items_in_budget<'py, T>(
    obj: &Bound<'py, PyAny>,
    budget: &mut MemoryBudget,
    spare: usize,
    role: &'static str,
    convert: impl Fn(String) -> T,
) -> PyResult<Vec<T>> {
    string_items_held(obj, budget, spare, role, convert).map(|(values, _guard)| values)
}

pub(crate) fn string_items_held<'py, T>(
    obj: &Bound<'py, PyAny>,
    budget: &mut MemoryBudget,
    spare: usize,
    role: &'static str,
    convert: impl Fn(String) -> T,
) -> PyResult<(Vec<T>, MemoryReservation)> {
    if let Ok(text) = obj.cast::<PyString>() {
        return budgeted_strings(
            1,
            budget,
            spare,
            role,
            || std::iter::once(text.clone().into_any()),
            convert,
        );
    }
    if let Ok(list) = obj.cast_exact::<PyList>() {
        return budgeted_strings(list.len(), budget, spare, role, || list.iter(), convert);
    }
    if let Ok(tuple) = obj.cast_exact::<PyTuple>() {
        return budgeted_strings(tuple.len(), budget, spare, role, || tuple.iter(), convert);
    }
    let items = sequence_iter(obj)?;
    let declared = declared_len(obj)?.unwrap_or(0);
    let slot = std::mem::size_of::<T>() as u128;
    let mut utf8 = Utf8Counter::default();
    let mut held = 0u128;
    let mut handles: Vec<Bound<'py, PyAny>> = Vec::new();
    let mut handles_res = budget.try_reserve(0, role).map_err(pyerr)?;
    let mut output_res = budget.try_reserve(0, role).map_err(pyerr)?;
    let collect: PyResult<()> = (|| {
        for item in items {
            let item = item?;
            let len = utf8.count(item.cast::<PyString>()?)? as u128;
            held = held.saturating_add(len);
            if handles.is_empty() {
                let repeated = obj.cast::<numpy::PyUntypedArray>().ok().map_or(1, |array| {
                    use numpy::PyUntypedArrayMethods;
                    if array.len() > 1 && array.strides()[0] == 0 {
                        array.len()
                    } else {
                        1
                    }
                });
                let declared_slot = std::mem::size_of::<String>() as u128;
                let decl_bytes = (declared as u128)
                    .saturating_mul(declared_slot)
                    .saturating_add(len.saturating_mul(repeated as u128));
                crate::frame_budget::grow_reservation_to(&mut output_res, decl_bytes, role)?;
            }
            let count = handles.len() + 1;
            let output = ((count + spare) as u128)
                .saturating_mul(slot)
                .saturating_add(held);
            if count > handles.capacity() {
                let capacity = count.max(handles.capacity().saturating_mul(2));
                // Release pre-check output reservation so growth covers old + new handles.
                output_res.try_resize(0, role).map_err(pyerr)?;
                try_grow_exact_vec(&mut handles, capacity, &mut handles_res, role)
                    .map_err(pyerr)?;
            }
            output_res.try_resize(output, role).map_err(pyerr)?;
            handles.push(item);
        }
        Ok(())
    })();
    if let Err(err) = collect {
        drop(handles);
        drop(output_res);
        drop(handles_res);
        return Err(err);
    }
    drop(output_res);
    let result = budgeted_strings(
        handles.len(),
        budget,
        spare,
        role,
        || handles.iter().cloned(),
        convert,
    );
    // Drop `handles` strictly BEFORE refunding `handles_res` (AR7 §5.2).
    drop(handles);
    drop(handles_res);
    result
}

/// Admit `count` strings `items()` yields (a fresh pass each call) and `spare` more slots
/// against `budget`, charge them, then copy each string once from its code points.
fn budgeted_strings<'py, T, I: Iterator<Item = Bound<'py, PyAny>>>(
    count: usize,
    budget: &mut MemoryBudget,
    spare: usize,
    role: &'static str,
    items: impl Fn() -> I,
    convert: impl Fn(String) -> T,
) -> PyResult<(Vec<T>, MemoryReservation)> {
    let capacity = count + spare;
    let mut utf8 = Utf8Counter::default();
    let mut str_bytes = 0u128;
    for item in items() {
        str_bytes = str_bytes.saturating_add(utf8.count(item.cast::<PyString>()?)? as u128);
    }
    let mut guard = budget.try_reserve(str_bytes, role).map_err(pyerr)?;
    let mut out = try_alloc_exact_vec::<T>(capacity, &mut guard, role).map_err(pyerr)?;
    for item in items() {
        match code_point_copy(item.cast::<PyString>()?, role) {
            Ok(s) => out.push(convert(s)),
            Err(err) => {
                drop(out);
                drop(guard);
                return Err(err);
            }
        }
    }
    Ok((out, guard))
}

mod text;
pub(crate) use text::*;
