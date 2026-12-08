//! Python sequences and dicts read into Rust: the one way this crate turns a sequence
//! into a `Vec` (PyO3's own `Vec<T>` extraction is not used — see [`sequence_with`]
//! and [`string_items`]), the one place a declared length or aliased string sequence
//! meets host physical memory ([`admit_cells`], [`string_items`],
//! [`str_column_from_list`]), and the one snapshot reader for Python dicts
//! ([`dict_items`]).

use std::collections::HashMap;
use std::ops::ControlFlow;

use pyo3::conversion::FromPyObjectOwned;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::string::PyStringData;
use pyo3::types::{PyBool, PyByteArray, PyBytes, PyDict, PyFloat, PyInt, PyList, PySequence, PyString, PyTuple};
use pyo3::PyTypeInfo;
use volas_core::{Column, StrBufferBuilder, Validity};

use crate::frame_input::Planned;

mod cells;
pub(crate) use cells::{declared_column, CellLayout};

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

/// Admit `count` cells of `size` bytes each (`storage` names them) before Python or
/// NumPy expands them — a list, an `astype`, a copy: a declared count is no proof of
/// memory, and what they expand is past any volas admission.
pub(crate) fn admit_cells(count: Option<usize>, size: usize, storage: &'static str) -> PyResult<()> {
    let count = count.unwrap_or(0);
    volas_core::admit_bytes(count, count as u128 * size as u128, storage).map_err(crate::pyerr)
}

/// The cells of the sequence `v` as a Python list, read one item at a time, their count
/// admitted first ([`admit_cells`], a list slot each): the rows `planned` admitted it at,
/// or else the count it declares. Iteration is the sequence's own and may yield more
/// items than its length says: the first item past the admitted count is refused before
/// it is kept ([`bounded_items`]). A sequence declaring no length is admitted item by
/// item as its list grows.
pub(crate) fn listed<'py>(v: &Bound<'py, PyAny>, planned: Planned) -> PyResult<Bound<'py, PyList>> {
    match planned {
        Some(planned) => listed_rows(v, Some(planned.rows()), planned.source()),
        None => listed_rows(v, declared_cells(v)?, "sequence"),
    }
}

/// [`listed`] at most `rows` items (as they are read when `None`), the first past them a
/// `ValueError` naming `source`.
fn listed_rows<'py>(v: &Bound<'py, PyAny>, rows: Option<usize>, source: &str) -> PyResult<Bound<'py, PyList>> {
    let storage = if v.is_instance_of::<numpy::PyUntypedArray>() { "NumPy values" } else { "column values" };
    admit_cells(rows, LIST_SLOT, storage)?;
    let list = PyList::empty(v.py());
    match rows {
        Some(rows) => {
            for item in bounded_items(v, rows, source)? {
                list.append(item?)?;
            }
        }
        None => {
            for item in v.try_iter()? {
                admit_cells(Some(list.len() + 1), LIST_SLOT, storage)?;
                list.append(item?)?;
            }
        }
    }
    Ok(list)
}

/// The items of the sequence `v` a plan reads — exactly the `rows` it was priced at: an
/// item past them, or an iteration ending before them, is a `ValueError` naming `source`
/// — into the list of cells the plan holds until its column is built, with the bytes it
/// holds: a slot a row ([`admit_cells`] first, refused as a list of that count is), and
/// each item decided a cell the moment it is read ([`held_cell`]: an item no column
/// holds refused then, any other held as the exact cell its column reads, priced at its
/// own size). The total is passed to `hold` before each cell is kept, which refuses what
/// the frame's budget cannot hold.
///
/// [`held_cell`]: crate::cell_scalar::held_cell
pub(crate) fn held_rows<'py>(
    v: &Bound<'py, PyAny>,
    rows: usize,
    source: &str,
    mut hold: impl FnMut(u128, u128) -> PyResult<()>,
) -> PyResult<(Bound<'py, PyList>, u128)> {
    admit_cells(Some(rows), LIST_SLOT, "column values")?;
    let mut held = (rows as u128).saturating_mul(LIST_SLOT as u128);
    let mut min_payload = 0u128;
    hold(held, min_payload)?;
    let list = PyList::empty(v.py());
    for item in bounded_items(v, rows, source)? {
        // the cell's bytes are charged before it is kept (a `str` subclass's before its
        // text is copied)
        let cell = crate::cell_scalar::held_cell(item?, |bytes, payload| {
            held = held.saturating_add(bytes);
            min_payload = min_payload.saturating_add(payload);
            hold(held, min_payload)
        })?;
        list.append(cell)?;
    }
    if list.len() != rows {
        return Err(PyValueError::new_err(format!(
            "{source} changed from {rows} to {} rows after admission",
            list.len()
        )));
    }
    Ok((list, held))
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
            return Some(Err(PyValueError::new_err(format!(
                "{source} changed from {rows} to more than {rows} rows after admission"
            ))));
        }
        Some(item)
    }))
}

/// The items of the Python sequence `obj`, each read as a fixed-size `Copy` value `T`
/// (`storage` names them in a refusal) — [`sequence_with`] converting each item by its
/// own extraction. Heap-owning strings never go through single-pass extraction; use
/// [`string_items`] or the `StrBuffer` column builders below so aliased UTF-8 bytes are
/// summed and admitted before any copy.
pub(crate) fn sequence_items<'py, T: FromPyObjectOwned<'py> + Copy>(
    obj: &Bound<'py, PyAny>,
    storage: &'static str,
) -> PyResult<Vec<T>> {
    let read = |item: Bound<'py, PyAny>| Ok(ControlFlow::Continue(Some(item.extract::<T>().map_err(Into::into)?)));
    sequence_with(obj, storage, read).map(Option::unwrap_or_default)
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
    Ok(crate::array_like::rank(obj)?.is_none_or(|r| r == 1))
}

/// Check that `obj` is a 1-D Python sequence (not `str`, `bytes`, `bytearray`,
/// `memoryview`, or a non-1-D array-like, passing `PySequence_Check`).
fn sequence_check(obj: &Bound<'_, PyAny>) -> PyResult<()> {
    if obj.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err("Can't extract `str` to `Vec`"));
    }
    if is_binary_scalar(obj) {
        return Err(PyTypeError::new_err(format!(
            "Can't extract `{}` as a sequence",
            obj.get_type().name()?
        )));
    }
    if let Some(r) = crate::array_like::rank(obj)? {
        if r != 1 {
            return Err(PyTypeError::new_err(format!(
                "Can't extract {r}-D `{}` as a 1-D sequence",
                obj.get_type().name()?
            )));
        }
    }
    // SAFETY: `obj` is a live Python object, borrowed for the call; the check runs no
    // Python code and cannot fail.
    if unsafe { pyo3::ffi::PySequence_Check(obj.as_ptr()) } == 0 {
        return Err(pyo3::CastError::new(obj.as_borrowed(), PySequence::type_object(obj.py()).into_any()).into());
    }
    Ok(())
}

/// Iterate the Python sequence `obj` (refusing `str`, `bytes`, `bytearray`,
/// `memoryview`, and non-sequences, without reserving by declared length).
pub(crate) fn sequence_iter<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, pyo3::types::PyIterator>> {
    sequence_check(obj)?;
    obj.try_iter()
}

/// The items of the Python sequence `obj` as `read` converts them into fixed-size `Copy`
/// values, one at a time — no item is kept as a Python object — `storage` naming them in
/// a refusal. `read` keeps an item (`Continue(Some)`), skips it (`Continue(None)`), or
/// finds `obj` no sequence of what is read (`Break`: the result is `None`); its error
/// propagates. Read like PyO3's `Vec<T>` extraction — a `str` is no sequence of
/// characters, an object failing `PySequence_Check` is no sequence — but never trusting
/// the declared length with memory:
/// - the first item is read before anything is reserved, so an object holding other
///   items than `T` is refused as no such sequence whatever length it declares;
/// - a declared length ([`declared_len`]) whose slots would exceed the host's physical
///   memory is refused with `MemoryError` before anything is reserved;
/// - room is reserved fallibly (`MemoryError`), at most [`INITIAL_ITEMS`] up front, and
///   grows only with the items read, re-admitting on every growth.
pub(crate) fn sequence_with<'py, T: Copy>(
    obj: &Bound<'py, PyAny>,
    storage: &'static str,
    mut read: impl FnMut(Bound<'py, PyAny>) -> PyResult<ControlFlow<(), Option<T>>>,
) -> PyResult<Option<Vec<T>>> {
    sequence_check(obj)?;
    let declared = declared_len(obj)?.unwrap_or(0);
    let mut items = obj.try_iter()?;
    let Some(first) = items.next() else { return Ok(Some(Vec::new())) };
    let ControlFlow::Continue(first) = read(first?)? else { return Ok(None) };
    admit::<T>(declared, 0, storage)?;
    let mut values = Vec::new();
    grow(&mut values, declared.clamp(1, INITIAL_ITEMS), storage)?;
    values.extend(first);
    for item in items {
        let ControlFlow::Continue(item) = read(item?)? else { return Ok(None) };
        let Some(item) = item else { continue };
        if values.len() == values.capacity() {
            admit::<T>(values.len() + 1, 0, storage)?;
            grow(&mut values, 1, storage)?;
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
    if let Ok(list) = obj.cast_exact::<PyList>() {
        return two_pass_strings(list.len(), storage, || list.iter());
    }
    if let Ok(tuple) = obj.cast_exact::<PyTuple>() {
        return two_pass_strings(tuple.len(), storage, || tuple.iter());
    }
    sequence_check(obj)?;
    let declared = declared_len(obj)?.unwrap_or(0);
    let mut items = obj.try_iter()?;
    let Some(first) = items.next() else {
        return Ok(Vec::new());
    };
    let first = first?.cast_into::<PyString>()?;
    let mut utf8 = Utf8Counter::default();
    let first_bytes = utf8.count(&first)? as u128;
    admit::<String>(declared, first_bytes, storage)?;
    if let Ok(array) = obj.cast::<numpy::PyUntypedArray>() {
        use numpy::PyUntypedArrayMethods;
        if array.len() > 1 && array.strides()[0] == 0 {
            let total_text = first_bytes.saturating_mul(array.len() as u128);
            admit::<String>(array.len(), total_text, storage)?;
        }
    }
    let mut handles = Vec::new();
    grow(&mut handles, declared.clamp(1, INITIAL_ITEMS), storage)?;
    handles.push(first);
    let mut held = first_bytes;
    let slot_plus_handle = (std::mem::size_of::<String>() + std::mem::size_of::<Bound<'_, PyString>>()) as u128;
    for item in items {
        let s = item?.cast_into::<PyString>()?;
        held = held.saturating_add(utf8.count(&s)? as u128);
        let next = handles.len() + 1;
        let bytes = (next as u128).saturating_mul(slot_plus_handle).saturating_add(held);
        volas_core::admit_bytes(next, bytes, storage).map_err(crate::pyerr)?;
        if handles.len() == handles.capacity() {
            grow(&mut handles, 1, storage)?;
        }
        handles.push(s);
    }
    let mut out = Vec::new();
    volas_core::reserve_row_storage(handles.len(), storage, |n| out.try_reserve_exact(n))
        .map_err(crate::pyerr)?;
    for s in handles {
        out.push(try_owned_str(s.to_str()?, storage)?);
    }
    Ok(out)
}

/// The strings of `obj` — a list, a tuple, another sequence, or one `str` (a single
/// label) — as `convert` keeps each, within the caller's `budget` beside `spare` more
/// slots the caller fills: every string's UTF-8 bytes are counted from its code points
/// (aliased strings per occurrence, no UTF-8 copy cached on any of them), the slots and
/// text admitted against `budget` and charged to it, and only then each string copied,
/// once, from its code points into the admitted Rust buffer. A sequence of no declared
/// container type is read once into admitted handles first, each growth admitted
/// (`role` names the storage in a refusal).
pub(crate) fn string_items_in_budget<'py, T>(
    obj: &Bound<'py, PyAny>,
    budget: &mut volas_core::MemoryBudget,
    spare: usize,
    role: &'static str,
    convert: impl Fn(String) -> T,
) -> PyResult<Vec<T>> {
    if let Ok(text) = obj.cast::<PyString>() {
        return budgeted_strings(1, budget, spare, 0, role, || std::iter::once(text.clone().into_any()), convert);
    }
    if let Ok(list) = obj.cast_exact::<PyList>() {
        return budgeted_strings(list.len(), budget, spare, 0, role, || list.iter(), convert);
    }
    if let Ok(tuple) = obj.cast_exact::<PyTuple>() {
        return budgeted_strings(tuple.len(), budget, spare, 0, role, || tuple.iter(), convert);
    }
    let items = sequence_iter(obj)?;
    let declared = declared_len(obj)?.unwrap_or(0);
    let slot = std::mem::size_of::<T>() as u128;
    let handle = std::mem::size_of::<Bound<'_, PyAny>>() as u128;
    let check = |budget: &volas_core::MemoryBudget, count: usize, bytes: u128| budget.check_transient(count, bytes, role).map_err(crate::pyerr);
    let mut utf8 = Utf8Counter::default();
    let mut held = 0u128;
    let mut handles: Vec<Bound<'py, PyAny>> = Vec::new();
    for item in items {
        let item = item?;
        let len = utf8.count(item.cast::<PyString>()?)? as u128;
        held = held.saturating_add(len);
        if handles.is_empty() {
            let repeated = obj.cast::<numpy::PyUntypedArray>().ok().map_or(1, |array| {
                use numpy::PyUntypedArrayMethods;
                if array.len() > 1 && array.strides()[0] == 0 { array.len() } else { 1 }
            });
            // the declared length is refused at the shared string-slot price; each read
            // item is then charged in full below
            let declared_slot = std::mem::size_of::<String>() as u128;
            check(budget, declared, (declared as u128).saturating_mul(declared_slot).saturating_add(len.saturating_mul(repeated as u128)))?;
        }
        let count = handles.len() + 1;
        let output = ((count + spare) as u128).saturating_mul(slot).saturating_add(held);
        let resident = (handles.capacity() as u128).saturating_mul(handle);
        if count > handles.capacity() {
            let capacity = count.max(handles.capacity().saturating_mul(2));
            check(budget, count, resident.saturating_add((capacity as u128).saturating_mul(handle)))?;
            check(budget, count, output.saturating_add((capacity as u128).saturating_mul(handle)))?;
            volas_core::reserve_row_storage(capacity - handles.len(), role, |n| handles.try_reserve_exact(n))
                .map_err(crate::pyerr)?;
        } else {
            check(budget, count, resident.saturating_add(output))?;
        }
        handles.push(item);
    }
    let temporary = (handles.capacity() as u128).saturating_mul(handle);
    budgeted_strings(handles.len(), budget, spare, temporary, role, || handles.iter().cloned(), convert)
}

/// Admit `count` strings `items()` yields (a fresh pass each call) and `spare` more slots
/// against `budget` beside `temporary` bytes held meanwhile, charge them, then copy each
/// string once from its code points.
fn budgeted_strings<'py, T, I: Iterator<Item = Bound<'py, PyAny>>>(
    count: usize,
    budget: &mut volas_core::MemoryBudget,
    spare: usize,
    temporary: u128,
    role: &'static str,
    items: impl Fn() -> I,
    convert: impl Fn(String) -> T,
) -> PyResult<Vec<T>> {
    let capacity = count + spare;
    let mut utf8 = Utf8Counter::default();
    let mut bytes = (capacity as u128).saturating_mul(std::mem::size_of::<T>() as u128);
    for item in items() {
        bytes = bytes.saturating_add(utf8.count(item.cast::<PyString>()?)? as u128);
    }
    budget.check_transient(capacity, bytes.saturating_add(temporary), role).map_err(crate::pyerr)?;
    budget.charge_persistent(capacity, bytes, role).map_err(crate::pyerr)?;
    let mut out = Vec::new();
    volas_core::reserve_row_storage(capacity, role, |n| out.try_reserve_exact(n)).map_err(crate::pyerr)?;
    for item in items() {
        out.push(convert(code_point_copy(item.cast::<PyString>()?, role)?));
    }
    Ok(out)
}

/// The UTF-8 text of `s`, encoded from its code points straight into one exactly sized,
/// fallibly reserved `String`: no UTF-8 copy is made or cached on the Python string. A
/// lone surrogate, which no UTF-8 holds, raises the error encoding it raises.
fn code_point_copy(s: &Bound<'_, PyString>, role: &'static str) -> PyResult<String> {
    // SAFETY: `s` is a live `str`, borrowed for the call; its code points are read in
    // place and nothing runs Python (or changes the immutable string) meanwhile.
    let data = unsafe { s.data() }?;
    let mut out = String::new();
    volas_core::reserve_row_storage(utf8_bytes(data), role, |n| out.try_reserve_exact(n)).map_err(crate::pyerr)?;
    let mut push = |unit: u32| char::from_u32(unit).map(|c| out.push(c));
    let encoded = match data {
        PyStringData::Ucs1(units) => units.iter().all(|&unit| push(u32::from(unit)).is_some()),
        PyStringData::Ucs2(units) => units.iter().all(|&unit| push(u32::from(unit)).is_some()),
        PyStringData::Ucs4(units) => units.iter().all(|&unit| push(unit).is_some()),
    };
    if encoded {
        Ok(out)
    } else {
        s.to_str().map(str::to_owned)
    }
}

/// Zero-handle two-pass string extraction over an exact `PyList` or `PyTuple`.
fn two_pass_strings<'py, I: Iterator<Item = Bound<'py, PyAny>>>(
    len: usize,
    storage: &'static str,
    iter: impl Fn() -> I,
) -> PyResult<Vec<String>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let mut held = 0u128;
    let mut utf8 = Utf8Counter::default();
    for item in iter() {
        held = held.saturating_add(utf8.count(item.cast::<PyString>()?)? as u128);
    }
    admit::<String>(len, held, storage)?;
    let mut out = Vec::new();
    volas_core::reserve_row_storage(len, storage, |n| out.try_reserve_exact(n))
        .map_err(crate::pyerr)?;
    for item in iter() {
        out.push(try_owned_str(item.cast::<PyString>()?.to_str()?, storage)?);
    }
    Ok(out)
}

/// Allocate an owned `String` fallibly for `text`.
fn try_owned_str(text: &str, storage: &'static str) -> PyResult<String> {
    let mut out = String::new();
    volas_core::reserve_row_storage(text.len(), storage, |n| out.try_reserve_exact(n))
        .map_err(crate::pyerr)?;
    out.push_str(text);
    Ok(out)
}

/// Exact physical byte footprint of a `len`-cell string column holding `data_bytes`
/// of UTF-8 text and an optional validity bitmap.
pub(crate) fn str_column_bytes(len: usize, data_bytes: u128, has_nulls: bool) -> u128 {
    let offsets = ((len as u128) + 1) * std::mem::size_of::<i64>() as u128;
    let validity = if has_nulls { (len as u128).div_ceil(64) * 8 } else { 0 };
    offsets.saturating_add(data_bytes).saturating_add(validity)
}

/// Counts the UTF-8 bytes of Python strings from their code points: exact for any string
/// `str.encode()` accepts (a lone surrogate, which no column holds, counts the 3 bytes
/// of its code point). Unlike [`PyStringMethods::to_str`], it makes no UTF-8 copy —
/// which CPython would keep on the string as long as it lives — so a price read before
/// admission holds no memory past the strings themselves; a build copies the text once
/// it was admitted.
///
/// A count costs no more than the text priced: a short string's code points are read;
/// a long ASCII one's count is its length (`str.isascii`); a long other one is read
/// once, and counted again from that read wherever it recurs among the strings counted
/// (a sequence may hold one string any number of times).
#[derive(Default)]
pub(crate) struct Utf8Counter<'py> {
    long: HashMap<usize, (Bound<'py, PyString>, usize)>,
}

/// The code points past which a string is not read once more for every occurrence.
const SHORT: usize = 256;

impl<'py> Utf8Counter<'py> {
    /// The UTF-8 bytes of `s`.
    pub(crate) fn count(&mut self, s: &Bound<'py, PyString>) -> PyResult<usize> {
        // SAFETY: `s` is a live `str`, borrowed for the call; its code points are read
        // in place, and nothing runs Python (or can change the immutable string) while
        // the borrowed `data` is read.
        let data = unsafe { s.data() }?;
        let units = match data {
            PyStringData::Ucs1(units) => units.len(),
            PyStringData::Ucs2(units) => units.len(),
            PyStringData::Ucs4(units) => units.len(),
        };
        if units <= SHORT {
            return Ok(utf8_bytes(data));
        }
        if matches!(data, PyStringData::Ucs1(_)) && is_ascii(s)? {
            return Ok(units);
        }
        let key = s.as_ptr() as usize;
        if let Some((_, bytes)) = self.long.get(&key) {
            return Ok(*bytes);
        }
        // SAFETY: as above; `is_ascii` ran no Python code of the string's own.
        let bytes = utf8_bytes(unsafe { s.data() }?);
        // the string is kept with its count: no other string takes its address meanwhile
        self.long.insert(key, (s.clone(), bytes));
        Ok(bytes)
    }
}

/// The UTF-8 bytes of the code points `data`.
fn utf8_bytes(data: PyStringData<'_>) -> usize {
    match data {
        PyStringData::Ucs1(units) => units.len() + units.iter().filter(|&&unit| unit >= 0x80).count(),
        PyStringData::Ucs2(units) => units.iter().map(|&unit| utf8_width(u32::from(unit))).sum(),
        PyStringData::Ucs4(units) => units.iter().map(|&unit| utf8_width(unit)).sum(),
    }
}

/// Whether `s` holds only ASCII: CPython's own flag, read by `str.isascii` (the base
/// class's method: a `str` subclass's override never runs).
fn is_ascii(s: &Bound<'_, PyString>) -> PyResult<bool> {
    static ISASCII: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let py = s.py();
    let isascii = ISASCII.get_or_try_init(py, || PyString::type_object(py).getattr("isascii").map(Bound::unbind))?;
    isascii.bind(py).call1((s,))?.extract()
}

/// The UTF-8 bytes of the code point `c`.
fn utf8_width(c: u32) -> usize {
    match c {
        0..0x80 => 1,
        0x80..0x800 => 2,
        0x800..0x1_0000 => 3,
        _ => 4,
    }
}

/// The text of cells a column is built from, read from the cells themselves: what a
/// string column built from them holds. Aliased `str` objects count per occurrence.
#[derive(Clone, Copy)]
pub(crate) struct TextCells {
    /// UTF-8 bytes of the `str` cells (at most, for a 0-d NumPy text array).
    data: u128,
    /// Whether a cell is not `str` (missing in a string column built from them).
    nulls: bool,
    /// Whether every cell's text was read (a 0-d NumPy `StringDType` array's is not).
    read: bool,
}

impl TextCells {
    /// Read `cells` as [`list_to_column`](crate::coerce::list_to_column) reads them,
    /// running no Python code: `None` when no cell is `str`, or when one is a number
    /// (`int`, `bool` or a `float` other than NaN), which no string column holds. Any
    /// other cell (`None`, NaN, `NaT`, `pandas.NA`, an object volas may refuse) is
    /// counted missing. A 0-d NumPy array (which a build reads as its scalar, or as
    /// missing when masked) is counted missing too, with the text it may hold: a `<U`
    /// array's item size, an `object` array's `str`.
    pub(crate) fn read<'py>(cells: impl Iterator<Item = PyResult<Bound<'py, PyAny>>>) -> PyResult<Option<Self>> {
        let mut text = Self { data: 0, nulls: false, read: true };
        let mut utf8 = Utf8Counter::default();
        let mut saw_str = false;
        for cell in cells {
            let cell = cell?;
            if let Ok(array) = cell.cast::<numpy::PyUntypedArray>() {
                saw_str |= text.array_cell(array, &mut utf8)?;
                continue;
            }
            if let Ok(s) = cell.cast::<PyString>() {
                saw_str = true;
                text.data = text.data.saturating_add(utf8.count(s)? as u128);
                continue;
            }
            let number = cell.is_exact_instance_of::<PyInt>()
                || cell.is_exact_instance_of::<PyBool>()
                || cell.cast::<PyFloat>().is_ok_and(|x| !x.value().is_nan());
            if number {
                return Ok(None);
            }
            text.nulls = true;
        }
        Ok(saw_str.then_some(text))
    }

    /// Count the NumPy array cell `array` (a 0-d one is a scalar), missing, with the
    /// text it may hold; whether it may hold text.
    fn array_cell<'py>(
        &mut self,
        array: &Bound<'py, numpy::PyUntypedArray>,
        utf8: &mut Utf8Counter<'py>,
    ) -> PyResult<bool> {
        use numpy::{PyArrayDescrMethods, PyArrayMethods, PyUntypedArrayMethods};
        use crate::array_like::NumpyKind;
        self.nulls = true;
        let dtype = array.dtype();
        match NumpyKind::of_dtype(&dtype) {
            NumpyKind::FixedText => self.data = self.data.saturating_add(dtype.itemsize() as u128),
            NumpyKind::VarText => self.read = false,
            NumpyKind::Object if array.ndim() == 0 => {
                let cell = array.cast::<numpy::PyArray0<Py<PyAny>>>()?.get_owned([]);
                match cell.as_ref().map(|cell| cell.bind(array.py()).cast::<PyString>()) {
                    Some(Ok(s)) => self.data = self.data.saturating_add(utf8.count(s)? as u128),
                    Some(Err(_)) | None => return Ok(false),
                }
            }
            NumpyKind::Object
            | NumpyKind::Bool
            | NumpyKind::Signed
            | NumpyKind::Unsigned
            | NumpyKind::Float
            | NumpyKind::Complex
            | NumpyKind::Instant
            | NumpyKind::Duration
            | NumpyKind::Bytes
            | NumpyKind::Void
            | NumpyKind::Other => return Ok(false),
        }
        Ok(true)
    }

    /// Whether every cell's text was read: the cells priced the column built from them.
    pub(crate) fn priced(self) -> bool {
        self.read
    }

    /// The cells read `count` times over (a zero-stride array's one cell).
    pub(crate) fn repeated(self, count: usize) -> Self {
        Self { data: self.data.saturating_mul(count as u128), ..self }
    }

    /// The bytes a `rows`-row string column of these cells holds ([`str_column_bytes`]).
    pub(crate) fn column_bytes(self, rows: usize) -> u128 {
        str_column_bytes(rows, self.data, self.nulls)
    }
}

/// Admit a string column's total offset, UTF-8 payload and optional validity bytes —
/// against what the `planned` source was admitted at ([`PlannedSource::admit_text`]),
/// and against host physical memory — then reserve its [`StrBufferBuilder`] fallibly so
/// the column's text is copied once.
///
/// [`PlannedSource::admit_text`]: crate::frame_input::PlannedSource::admit_text
fn admit_str_column_builder(
    len: usize,
    data_bytes: u128,
    has_nulls: bool,
    planned: Planned,
) -> PyResult<StrBufferBuilder> {
    let total = str_column_bytes(len, data_bytes, has_nulls);
    if let Some(planned) = planned {
        planned.admit_text(len, total)?;
    }
    volas_core::admit_bytes(len, total, "str values").map_err(crate::pyerr)?;
    StrBufferBuilder::try_with_total(len, data_bytes).map_err(crate::pyerr)
}

/// Build a dense UTF-8 [`Column`] from an exact `PyList` of `str` in one fallible
/// `StrBuffer` copy after summing and admitting total UTF-8 bytes (against what the
/// `planned` source was admitted at, too); returns `None` if any element is not a `str`.
pub(crate) fn str_column_from_list(list: &Bound<'_, PyList>, planned: Planned) -> PyResult<Option<Column>> {
    let mut data_bytes = 0u128;
    let mut utf8 = Utf8Counter::default();
    for item in list.iter() {
        let Ok(s) = item.cast::<PyString>() else {
            return Ok(None);
        };
        data_bytes = data_bytes.saturating_add(utf8.count(s)? as u128);
    }
    let mut builder = admit_str_column_builder(list.len(), data_bytes, false, planned)?;
    for item in list.iter() {
        builder.push(item.cast::<PyString>()?.to_str()?);
    }
    Column::from_str_buffer(builder.finish(), Validity::dense())
        .map(Some)
        .map_err(crate::pyerr)
}

/// Build a UTF-8 [`Column`] from a `PyList` and an equal-length missing mask (`masked[i]`
/// true means missing), summing only unmasked UTF-8 bytes, admitted as
/// [`str_column_from_list`] admits them, and building `StrBuffer` once.
pub(crate) fn masked_str_column_from_list(
    list: &Bound<'_, PyList>,
    masked: &[bool],
    planned: Planned,
) -> PyResult<Column> {
    let mut data_bytes = 0u128;
    let mut has_nulls = false;
    let mut utf8 = Utf8Counter::default();
    for (cell, &m) in list.iter().zip(masked) {
        if m {
            has_nulls = true;
        } else {
            data_bytes = data_bytes.saturating_add(utf8.count(cell.cast::<PyString>()?)? as u128);
        }
    }
    let len = list.len();
    let mut builder = admit_str_column_builder(len, data_bytes, has_nulls, planned)?;
    for (cell, &m) in list.iter().zip(masked) {
        if m {
            builder.push("");
        } else {
            builder.push(cell.cast::<PyString>()?.to_str()?);
        }
    }
    let validity = if has_nulls {
        Validity::from_valid_iter(len, masked.iter().map(|&m| !m)).map_err(crate::pyerr)?
    } else {
        Validity::dense()
    };
    Column::from_str_buffer(builder.finish(), validity).map_err(crate::pyerr)
}

/// Read NumPy Unicode storage, keeping a declared StringDType missing sentinel.
pub(crate) fn numpy_str_column(array: &Bound<'_, numpy::PyUntypedArray>, planned: Planned) -> PyResult<Column> {
    use numpy::PyUntypedArrayMethods;
    use crate::coerce::{column_value_error, expect_list, ndarray_method};

    admit_cells(Some(array.len()), LIST_SLOT, "NumPy values")?;
    let raw = ndarray_method(array.as_any(), "tolist", &[], None)?;
    let list = expect_list(&raw, "tolist()")?;
    if let Some(na) = array.dtype().getattr_opt("na_object")? {
        let missing: Vec<bool> = list.iter().map(|cell| cell.is(&na)).collect();
        masked_str_column_from_list(list, &missing, planned)
    } else {
        str_column_from_list(list, planned)?.ok_or_else(column_value_error)
    }
}

/// Build a dense `count`-row UTF-8 [`Column`] repeating `s`, admitting total offset +
/// UTF-8 bytes (as [`str_column_from_list`] admits them) before copying once into a
/// fallibly reserved `StrBuffer`.
pub(crate) fn repeated_str_column(s: &Bound<'_, PyString>, count: usize, planned: Planned) -> PyResult<Column> {
    let data_bytes = (Utf8Counter::default().count(s)? as u128).saturating_mul(count as u128);
    let mut builder = admit_str_column_builder(count, data_bytes, false, planned)?;
    let text = s.to_str()?;
    for _ in 0..count {
        builder.push(text);
    }
    Column::from_str_buffer(builder.finish(), Validity::dense()).map_err(crate::pyerr)
}

/// Admit `count` slots of `T` and the `held` bytes the items read hold past them.
fn admit<T>(count: usize, held: u128, storage: &'static str) -> PyResult<()> {
    let bytes = count as u128 * std::mem::size_of::<T>() as u128 + held;
    volas_core::admit_bytes(count, bytes, storage).map_err(crate::pyerr)
}

/// Reserve room for `additional` more values (amortized), `MemoryError` when refused.
fn grow<T>(values: &mut Vec<T>, additional: usize, storage: &'static str) -> PyResult<()> {
    volas_core::reserve_row_storage(additional, storage, |n| values.try_reserve(n)).map_err(crate::pyerr)
}

/// [`string_items`] of the method argument `argument`, its error noted the way PyO3
/// notes an argument it could not extract (`while processing 'columns'`).
pub(crate) fn argument_strings(obj: &Bound<'_, PyAny>, argument: &str, storage: &'static str) -> PyResult<Vec<String>> {
    noted(string_items(obj, storage), obj, argument)
}

/// [`sequence_with`] of the method argument `argument`, noted as [`argument_strings`]
/// notes it; `read` keeps or skips each item (it never finds the argument no such sequence).
pub(crate) fn argument_with<'py, T: Copy>(
    obj: &Bound<'py, PyAny>,
    argument: &str,
    storage: &'static str,
    read: impl FnMut(Bound<'py, PyAny>) -> PyResult<ControlFlow<(), Option<T>>>,
) -> PyResult<Vec<T>> {
    noted(sequence_with(obj, storage, read).map(Option::unwrap_or_default), obj, argument)
}

fn noted<T>(read: PyResult<T>, obj: &Bound<'_, PyAny>, argument: &str) -> PyResult<T> {
    read.inspect_err(|error| {
        let _ = error.value(obj.py()).call_method1("add_note", (format!("while processing '{argument}'"),));
    })
}

/// [`argument_strings`] of an optional argument: `None` stays `None`.
pub(crate) fn optional_argument_strings(
    obj: Option<&Bound<'_, PyAny>>,
    argument: &str,
    storage: &'static str,
) -> PyResult<Option<Vec<String>>> {
    obj.map(|obj| argument_strings(obj, argument, storage)).transpose()
}

/// Iterate a single-instant snapshot of a Python `dict` as `(key, value)` pairs.
///
/// PyO3's `PyDict::iter()` panics (`PanicException`) if Python code or another thread
/// mutates the dict mid-iteration. `PyDict_Items` (`dict.items()`) copies the entries
/// in C under the GIL without running Python code, producing a private list nothing
/// outside this call can mutate.
pub(crate) fn dict_items<'py>(
    dict: &Bound<'py, PyDict>,
) -> impl ExactSizeIterator<Item = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> + 'py {
    dict.items().into_iter().map(|entry| entry.extract())
}
