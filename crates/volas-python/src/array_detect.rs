//! High-level array-like detection (`is_array`, `rank`) that recognizes volas
//! `DataFrame`/`Series` alongside NumPy arrays and generic Python array protocols.
//!
//! Kept separate from the leaf module [`crate::array_like`] so `array_like` has no
//! reverse dependency on `frame`, `series`, `sequence`, or `arrow`.

use numpy::{PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyInt, PyList, PyString, PyTuple};

use crate::array_like::{is_numpy_scalar, protocol_rank};
use crate::frame::PyDataFrame;
use crate::series::PySeries;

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

/// The number of dimensions of `v`: a NumPy array's own rank, 0 for a NumPy scalar,
/// 2 for `volas.DataFrame`, 1 for `volas.Series`, or another array-like's `ndim`,
/// tuple `shape`, or `__array__()` result; `None` for plain Python scalars, built-in
/// sequences, binary buffers, and objects exposing none of those.
pub(crate) fn rank(v: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    if v.is_exact_instance_of::<PyList>()
        || v.is_exact_instance_of::<PyTuple>()
        || v.is_exact_instance_of::<pyo3::types::PyRange>()
        || v.is_exact_instance_of::<PyFloat>()
        || v.is_exact_instance_of::<PyInt>()
        || v.is_exact_instance_of::<PyBool>()
        || v.is_instance_of::<PyString>()
        || v.is_none()
        || crate::sequence::is_binary_scalar(v)
    {
        return Ok(None);
    }
    if let Ok(array) = v.cast::<PyUntypedArray>() {
        return Ok(Some(array.ndim()));
    }
    if is_numpy_scalar(v) {
        return Ok(Some(0));
    }
    if v.is_instance_of::<PyDataFrame>() {
        return Ok(Some(2));
    }
    if v.is_instance_of::<PySeries>() {
        return Ok(Some(1));
    }
    if let Some(r) = protocol_rank(v)? {
        return Ok(Some(r));
    }
    if let Some(array_fn) = v.getattr_opt("__array__")? {
        if !array_fn.is_none() && array_fn.is_callable() {
            let budget = crate::try_tracked()?;
            let _admitted = crate::sequence::admit_cells(
                crate::sequence::declared_cells(v)?,
                8,
                "NumPy values",
                &budget,
            )?;
            let arr = array_fn.call0()?;
            if let Ok(array) = arr.cast::<PyUntypedArray>() {
                return Ok(Some(array.ndim()));
            }
            return Err(crate::errors::type_err(format!(
                "__array__() must return a numpy.ndarray, got {}",
                arr.get_type().name()?
            )));
        }
    }
    Ok(None)
}
