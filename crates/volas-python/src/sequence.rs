//! Python sequences read into Rust vectors: the one way this crate turns a sequence
//! into a `Vec` (PyO3's own `Vec<T>` extraction is not used — see [`sequence_items`]).

use pyo3::conversion::FromPyObjectOwned;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PySequence, PyString};
use pyo3::PyTypeInfo;

/// The most items reserved before any is read past the first. A sequence's length is
/// its own claim — a `range`, a lazy view or a class's `__len__` can declare far more
/// items than any memory holds — so room past this grows with the items actually read.
const INITIAL_ITEMS: usize = 1 << 12;

/// The items of the Python sequence `obj`, each read as a `T` (`storage` names them in
/// a refusal). Read like PyO3's `Vec<T>` extraction — a `str` is no sequence of
/// characters, an object failing `PySequence_Check` is no sequence, an item's own error
/// propagates — but never trusting the declared length with memory:
/// - the first item is read before anything is reserved, so an object holding other
///   items than `T` is refused as no such sequence whatever length it declares;
/// - a declared length whose items would exceed the host's physical memory is refused
///   with `MemoryError` before anything is reserved ([`volas_core::admit_storage`]);
/// - room is reserved fallibly (`MemoryError`), at most [`INITIAL_ITEMS`] up front, and
///   grows only with the items read, each growth admitted against the host again.
///
/// The declared length is read as `operator.length_hint` reads it: a `len()` raising
/// `TypeError` declares nothing; any other error (`range(2**64)` overflowing
/// `Py_ssize_t`) propagates.
pub(crate) fn sequence_items<'py, T: FromPyObjectOwned<'py>>(obj: &Bound<'py, PyAny>, storage: &'static str) -> PyResult<Vec<T>> {
    if obj.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err("Can't extract `str` to `Vec`"));
    }
    // SAFETY: `obj` is a live Python object, borrowed for the call; the check runs no
    // Python code and cannot fail.
    if unsafe { pyo3::ffi::PySequence_Check(obj.as_ptr()) } == 0 {
        return Err(pyo3::CastError::new(obj.as_borrowed(), PySequence::type_object(obj.py()).into_any()).into());
    }
    let declared = match obj.len() {
        Ok(declared) => declared,
        Err(error) if error.is_instance_of::<PyTypeError>(obj.py()) => 0,
        Err(error) => return Err(error),
    };
    let mut items = obj.try_iter()?;
    let Some(first) = items.next() else { return Ok(Vec::new()) };
    let first = first?.extract::<T>().map_err(Into::into)?;
    volas_core::admit_storage::<T>(declared, storage).map_err(crate::pyerr)?;
    let mut values = Vec::new();
    grow(&mut values, declared.clamp(1, INITIAL_ITEMS), storage)?;
    values.push(first);
    for item in items {
        let item = item?.extract::<T>().map_err(Into::into)?;
        if values.len() == values.capacity() {
            volas_core::admit_storage::<T>(values.len() + 1, storage).map_err(crate::pyerr)?;
            grow(&mut values, 1, storage)?;
        }
        values.push(item);
    }
    Ok(values)
}

/// Reserve room for `additional` more values (amortized), `MemoryError` when refused.
fn grow<T>(values: &mut Vec<T>, additional: usize, storage: &'static str) -> PyResult<()> {
    volas_core::reserve_row_storage(additional, storage, |n| values.try_reserve(n)).map_err(crate::pyerr)
}

/// [`sequence_items`] of the method argument `argument`, its error noted the way PyO3
/// notes an argument it could not extract (`while processing 'columns'`).
pub(crate) fn argument_items<'py, T: FromPyObjectOwned<'py>>(obj: &Bound<'py, PyAny>, argument: &str, storage: &'static str) -> PyResult<Vec<T>> {
    sequence_items(obj, storage).inspect_err(|error| {
        let _ = error.value(obj.py()).call_method1("add_note", (format!("while processing '{argument}'"),));
    })
}

/// [`argument_items`] of an optional argument: `None` stays `None`.
pub(crate) fn optional_argument_items<'py, T: FromPyObjectOwned<'py>>(obj: Option<&Bound<'py, PyAny>>, argument: &str, storage: &'static str) -> PyResult<Option<Vec<T>>> {
    obj.map(|obj| argument_items(obj, argument, storage)).transpose()
}
