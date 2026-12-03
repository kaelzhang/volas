//! What a Python value is as an array — whether it is one, its rank, its dtype kind —
//! the one classification every assignment, fill, comparison and column read shares.
//! A NumPy array or NumPy scalar is read as NumPy holds it (its own type, rank and
//! descriptor), never through an attribute a subclass can override: an `ndarray`
//! subclass whose `ndim` says 0 is still the array it is. Another array-like (a pandas
//! object) is read through its `ndim` / `dtype` attributes: a missing attribute means
//! it has none; any other error is the value's own and propagates.

use numpy::npyffi::{get_type_object, NpyTypes, PY_ARRAY_API};
use numpy::{PyArrayDescr, PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyInt, PyList, PyString, PyTuple};

use crate::PySeries;

/// Whether `v` is an array of values rather than one value: a list, a tuple, a
/// `Series`, or anything of one or more dimensions ([`rank`]: an `ndarray`, a pandas
/// object); a Python / NumPy scalar and a 0-d array are one value. Never decided by
/// whether the value converts to a number (NumPy converts a one-element array).
pub(crate) fn is_array(v: &Bound<'_, PyAny>) -> PyResult<bool> {
    if v.is_exact_instance_of::<PyFloat>()
        || v.is_exact_instance_of::<PyInt>()
        || v.is_exact_instance_of::<PyBool>()
        || v.is_instance_of::<PyString>()
        || v.is_none()
    {
        return Ok(false); // the live bar cells: no attribute lookup
    }
    if v.is_instance_of::<PyList>() || v.is_instance_of::<PyTuple>() || v.is_instance_of::<PySeries>() {
        return Ok(true);
    }
    if crate::sequence::is_binary_scalar(v) {
        return Ok(false);
    }
    Ok(rank(v)?.is_some_and(|n| n >= 1))
}

/// The number of dimensions of `v`: a NumPy array's own, 0 for a NumPy scalar, another
/// object's `ndim` attribute; `None` for an object without one.
pub(crate) fn rank(v: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    if let Ok(array) = v.cast::<PyUntypedArray>() {
        return Ok(Some(array.ndim()));
    }
    if is_numpy_scalar(v) {
        return Ok(Some(0));
    }
    v.getattr_opt("ndim")?.map(|n| n.extract::<usize>()).transpose()
}

/// The dtype NumPy holds for `v`: a NumPy array's own descriptor, a NumPy scalar's;
/// `None` for any other value (whatever `dtype` attribute it has).
pub(crate) fn numpy_dtype<'py>(v: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyArrayDescr>>> {
    if let Ok(array) = v.cast::<PyUntypedArray>() {
        return Ok(Some(array.dtype()));
    }
    if !is_numpy_scalar(v) {
        return Ok(None);
    }
    let py = v.py();
    // SAFETY: `v` is a live NumPy scalar; the call returns a new reference to its
    // descriptor, or NULL with the error set.
    let descr = unsafe { Bound::from_owned_ptr_or_err(py, PY_ARRAY_API.PyArray_DescrFromScalar(py, v.as_ptr()).cast())? };
    // SAFETY: what `PyArray_DescrFromScalar` returns is a NumPy descriptor.
    Ok(Some(unsafe { descr.cast_into_unchecked() }))
}

/// The dtype kind of `v` (`b'f'`, `b'M'` …): NumPy's own for a NumPy array or scalar
/// ([`numpy_dtype`]); another object's `dtype.kind` attribute; `None` for an object
/// without a `dtype`, or whose dtype names no one-character kind.
pub(crate) fn dtype_kind(v: &Bound<'_, PyAny>) -> PyResult<Option<u8>> {
    if let Some(dtype) = numpy_dtype(v)? {
        return Ok(Some(dtype.kind()));
    }
    let Some(dtype) = v.getattr_opt("dtype")? else { return Ok(None) };
    let Some(kind) = dtype.getattr_opt("kind")? else { return Ok(None) };
    Ok(match kind.cast::<PyString>().ok().map(|kind| kind.to_str().map(str::as_bytes)).transpose()? {
        Some(&[kind]) => Some(kind),
        _ => None,
    })
}

/// Whether `v` is a NumPy scalar (`numpy.generic`), checked against NumPy's own type —
/// never through `__class__`.
fn is_numpy_scalar(v: &Bound<'_, PyAny>) -> bool {
    let py = v.py();
    // SAFETY: NumPy's `generic` type object, checked against a live object's type; the
    // check runs no Python code.
    unsafe {
        let generic = get_type_object(py, NpyTypes::PyGenericArrType_Type);
        pyo3::ffi::PyObject_TypeCheck(v.as_ptr(), generic) != 0
    }
}

/// An exact integer label value matched by value equality, never through `__index__`:
/// Python `int` (excluding `bool`), NumPy signed or unsigned integer scalars, and
/// unmasked zero-dimensional signed or unsigned integer NumPy arrays. Callers reject
/// masked scalars before calling this helper.
pub(crate) fn label_integer<'py>(key: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyInt>>> {
    if crate::convert::is_bool_scalar(key) {
        return Ok(None);
    }
    if let Ok(integer) = key.cast::<PyInt>() {
        return Ok(Some(integer.clone()));
    }
    let Some(dtype) = numpy_dtype(key)? else {
        return Ok(None);
    };
    if !matches!(dtype.kind(), b'i' | b'u') {
        return Ok(None);
    }
    let item = if let Ok(array) = key.cast::<PyUntypedArray>() {
        if array.ndim() != 0 {
            return Ok(None);
        }
        crate::coerce::ndarray_method(key, "item", &[], None)?
    } else {
        key.py().import("numpy")?.getattr("generic")?.call_method1("item", (key,))?
    };
    Ok(Some(item.cast_into()?))
}

/// A Python value admitted as a numeric key or slice bound against an integer index,
/// matched by value equality without calling `__index__` or `__float__`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NumericLabel {
    /// A finite or infinite real number placed exactly on the `i64` lattice.
    Ordered(volas_core::IntBound),
    /// IEEE-754 NaN: a float value, equal to no integer label and unorderable.
    Nan,
}

impl NumericLabel {
    /// Exact `i64` label when this value equals an `i64` integer; `None` otherwise.
    #[inline]
    pub(crate) const fn exact_i64(self) -> Option<i64> {
        match self {
            Self::Ordered(bound) => bound.exact_i64(),
            Self::Nan => None,
        }
    }
}

/// Classify `key` for integer-index label equality and numeric slice bounds, without
/// calling `__index__` or `__float__`:
/// - Python `int` (excluding `bool`), NumPy signed or unsigned integer scalars, and
///   unmasked zero-dimensional integer NumPy arrays;
/// - Python `float`, NumPy floating-point scalars, and unmasked zero-dimensional
///   floating-point NumPy arrays.
///
/// Every other value (`bool`, `str`, `Decimal`, `Fraction`, `complex`, objects with
/// `__index__` or `__float__`, non-0-d arrays, …) returns `Ok(None)`. Callers reject
/// masked NumPy scalars before calling this helper.
pub(crate) fn integer_index_label(key: &Bound<'_, PyAny>) -> PyResult<Option<NumericLabel>> {
    if let Ok(value) = key.cast::<PyFloat>() {
        return Ok(Some(match volas_core::IntBound::from_f64(value.value()) {
            Some(bound) => NumericLabel::Ordered(bound),
            None => NumericLabel::Nan,
        }));
    }
    if let Some(integer) = label_integer(key)? {
        let bound = match integer.extract::<i64>() {
            Ok(v) => volas_core::IntBound::Exact(v),
            Err(_) if integer.lt(0)? => volas_core::IntBound::BelowMin,
            Err(_) => volas_core::IntBound::AboveMax,
        };
        return Ok(Some(NumericLabel::Ordered(bound)));
    }
    let Some(dtype) = numpy_dtype(key)? else {
        return Ok(None);
    };
    if dtype.kind() != b'f' {
        return Ok(None);
    }
    let item = if let Ok(array) = key.cast::<PyUntypedArray>() {
        if array.ndim() != 0 {
            return Ok(None);
        }
        crate::coerce::ndarray_method(key, "item", &[], None)?
    } else {
        key.py().import("numpy")?.getattr("generic")?.call_method1("item", (key,))?
    };
    let float = item.extract::<f64>()?;
    Ok(Some(match volas_core::IntBound::from_f64(float) {
        Some(bound) => NumericLabel::Ordered(bound),
        None => NumericLabel::Nan,
    }))
}
