//! Python sequences and dicts read into Rust: the one way this crate turns a sequence
//! into a `Vec` (PyO3's own `Vec<T>` extraction is not used — see [`sequence_with`]),
//! the one place a declared length meets memory ([`admit_cells`]), and the one snapshot
//! reader for Python dicts ([`dict_items`]).

use std::ops::ControlFlow;

use pyo3::conversion::FromPyObjectOwned;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PySequence, PyString};
use pyo3::PyTypeInfo;

/// The most items reserved before any is read past the first. A sequence's length is
/// its own claim — a `range`, a lazy view or a class's `__len__` can declare far more
/// items than any memory holds — so room past this grows with the items actually read.
const INITIAL_ITEMS: usize = 1 << 12;

/// What an item read out of a sequence holds past its slot in the vector: the text of
/// a `String`, nothing for a number or a flag. Admission charges it with the slot, so
/// the bytes admitted are the bytes held. A Python object is no such item: a sequence's
/// items are converted as they are read, never kept as objects ([`sequence_with`]).
pub(crate) trait Held {
    /// The bytes held past the slot.
    fn heap(&self) -> usize {
        0
    }
}

impl Held for bool {}
impl Held for i64 {}
impl Held for i32 {}
impl Held for f64 {}
impl Held for isize {}
impl Held for usize {}

impl Held for String {
    fn heap(&self) -> usize {
        self.capacity()
    }
}

impl<T: Held> Held for Option<T> {
    fn heap(&self) -> usize {
        self.as_ref().map_or(0, Held::heap)
    }
}

impl<A: Held, B: Held> Held for (A, B) {
    fn heap(&self) -> usize {
        self.0.heap() + self.1.heap()
    }
}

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

/// The cells of the sequence `v` as a Python list, their declared count admitted first
/// ([`admit_cells`], a list slot each).
pub(crate) fn listed<'py>(v: &Bound<'py, PyAny>) -> PyResult<Bound<'py, pyo3::types::PyList>> {
    let storage = if v.is_instance_of::<numpy::PyUntypedArray>() { "NumPy values" } else { "column values" };
    admit_cells(declared_cells(v)?, LIST_SLOT, storage)?;
    Ok(v.py().get_type::<pyo3::types::PyList>().call1((v,))?.cast_into()?)
}

/// The items of the Python sequence `obj`, each read as a `T` (`storage` names them in
/// a refusal) — [`sequence_with`] converting each item by its own extraction.
pub(crate) fn sequence_items<'py, T: FromPyObjectOwned<'py> + Held>(obj: &Bound<'py, PyAny>, storage: &'static str) -> PyResult<Vec<T>> {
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

/// The items of the Python sequence `obj` as `read` converts them, one at a time — no
/// item is kept as a Python object — `storage` naming them in a refusal. `read` keeps
/// an item (`Continue(Some)`), skips it (`Continue(None)`), or finds `obj` no sequence
/// of what is read (`Break`: the result is `None`); its error propagates. Read like
/// PyO3's `Vec<T>` extraction — a `str` is no sequence of characters, an object failing
/// `PySequence_Check` is no sequence — but never trusting the declared length with
/// memory:
/// - the first item is read before anything is reserved, so an object holding other
///   items than `T` is refused as no such sequence whatever length it declares;
/// - a declared length ([`declared_len`]) whose items would exceed the host's physical
///   memory — their slots, and what the first item holds ([`Held`]) — is refused with
///   `MemoryError` before anything is reserved ([`volas_core::admit_bytes`]);
/// - room is reserved fallibly (`MemoryError`), at most [`INITIAL_ITEMS`] up front, and
///   grows only with the items read; each growth, and each item holding memory, is
///   admitted against the host again with everything the items read hold.
pub(crate) fn sequence_with<'py, T: Held>(
    obj: &Bound<'py, PyAny>,
    storage: &'static str,
    mut read: impl FnMut(Bound<'py, PyAny>) -> PyResult<ControlFlow<(), Option<T>>>,
) -> PyResult<Option<Vec<T>>> {
    sequence_check(obj)?;
    let declared = declared_len(obj)?.unwrap_or(0);
    let mut items = obj.try_iter()?;
    let Some(first) = items.next() else { return Ok(Some(Vec::new())) };
    let ControlFlow::Continue(first) = read(first?)? else { return Ok(None) };
    let mut held = first.as_ref().map_or(0, Held::heap) as u128;
    admit::<T>(declared, held, storage)?;
    let mut values = Vec::new();
    grow(&mut values, declared.clamp(1, INITIAL_ITEMS), storage)?;
    values.extend(first);
    for item in items {
        let ControlFlow::Continue(item) = read(item?)? else { return Ok(None) };
        let Some(item) = item else { continue };
        let heap = item.heap();
        held += heap as u128;
        let full = values.len() == values.capacity();
        if full || heap != 0 {
            admit::<T>(values.len() + 1, held, storage)?;
        }
        if full {
            grow(&mut values, 1, storage)?;
        }
        values.push(item);
    }
    Ok(Some(values))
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

/// [`sequence_items`] of the method argument `argument`, its error noted the way PyO3
/// notes an argument it could not extract (`while processing 'columns'`).
pub(crate) fn argument_items<'py, T: FromPyObjectOwned<'py> + Held>(obj: &Bound<'py, PyAny>, argument: &str, storage: &'static str) -> PyResult<Vec<T>> {
    noted(sequence_items(obj, storage), obj, argument)
}

/// [`sequence_with`] of the method argument `argument`, noted as [`argument_items`] notes
/// it; `read` keeps or skips each item (it never finds the argument no such sequence).
pub(crate) fn argument_with<'py, T: Held>(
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

/// [`argument_items`] of an optional argument: `None` stays `None`.
pub(crate) fn optional_argument_items<'py, T: FromPyObjectOwned<'py> + Held>(obj: Option<&Bound<'py, PyAny>>, argument: &str, storage: &'static str) -> PyResult<Option<Vec<T>>> {
    obj.map(|obj| argument_items(obj, argument, storage)).transpose()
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
