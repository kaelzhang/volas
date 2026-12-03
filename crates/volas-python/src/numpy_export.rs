//! Consuming NumPy export receives typed storage from the Column owner once.
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use volas_core::{Buffer, Column, ColumnExport, StrBuffer, Validity};

/// Resolve a NumPy array protocol request for an export that allocates: the element
/// dtype of the requested descriptor. For a subarray dtype (`'(2,)f8'`) NumPy itself
/// appends the subarray axes to what `__array__` returns, so the export is of its base
/// (`f8`) — what `to_numpy(dtype='(2,)f8')` returns once NumPy has expanded it.
/// The descriptor's dtype string describes a 16-byte void element and loses the subarray shape.
pub(crate) fn array_dtype<'py>(py: Python<'py>, dtype: Option<Py<PyAny>>, copy: Option<bool>) -> PyResult<Option<Bound<'py, PyAny>>> {
    if copy == Some(false) {
        return Err(PyValueError::new_err(
            "volas cannot return a zero-copy NumPy array (to_numpy copies); pass \
             copy=True/None, or use __dlpack__ / to_arrow for a borrowed view",
        ));
    }
    dtype.map(|dt| py.import("numpy")?.call_method1("dtype", (dt,))?.getattr("base")).transpose()
}

/// NumPy makes an array only when the bytes of its non-empty dimensions fit an
/// `npy_intp`, and rust-numpy does not check the array NumPy hands back: a shape past
/// that bound is refused here, before any array is made. Only a dimension no memory
/// backs reaches it — the rows of a zero-column frame, at most [`volas_core::MAX_ROWS`].
pub(crate) fn admit_shape(shape: &[usize], itemsize: usize) -> PyResult<()> {
    let bytes = shape.iter().filter(|&&d| d != 0).try_fold(itemsize, |bytes, &d| bytes.checked_mul(d));
    if bytes.is_some_and(|bytes| bytes <= isize::MAX as usize) {
        return Ok(());
    }
    Err(PyValueError::new_err(format!("a {shape:?} array of {itemsize}-byte cells is more than NumPy can hold")))
}

pub(crate) struct NumpyExport<'py, 'a>(pub(crate) Python<'py>, pub(crate) &'a str);
impl<'py> ColumnExport for NumpyExport<'py, '_> {
    type Output = PyResult<Bound<'py, PyAny>>;
    fn f64(self, v: Buffer<f64>) -> Self::Output { Ok(v.into_vec().into_pyarray(self.0).into_any()) }
    fn f32(self, v: Buffer<f32>) -> Self::Output { Ok(v.into_vec().into_pyarray(self.0).into_any()) }
    fn i64(self, v: Buffer<i64>, valid: &Validity) -> Self::Output {
        Ok(if valid.has_nulls() {
            Column::export_i64_as_f64(&v, valid, Some(self.1)).map_err(crate::pyerr)?.into_pyarray(self.0).into_any()
        } else { v.into_vec().into_pyarray(self.0).into_any() })
    }
    fn i32(self, v: Buffer<i32>, valid: &Validity) -> Self::Output {
        Ok(if valid.has_nulls() {
            v.iter().enumerate().map(|(i, &x)| if valid.is_valid(i) { x as f64 } else { f64::NAN }).collect::<Vec<_>>().into_pyarray(self.0).into_any()
        } else { v.into_vec().into_pyarray(self.0).into_any() })
    }
    fn bool(self, v: Buffer<bool>, valid: &Validity) -> Self::Output {
        if valid.has_nulls() { return Err(crate::convert::bool_na_err()); }
        Ok(v.into_vec().into_pyarray(self.0).into_any())
    }
    fn str(self, v: &StrBuffer, valid: &Validity) -> Self::Output { string_array(self.0, v, valid) }
    fn datetime(self, v: Buffer<i64>) -> Self::Output {
        v.into_vec().into_pyarray(self.0).call_method1("astype", ("datetime64[ns]",))
    }
}

pub(crate) fn string_array<'py>(py: Python<'py>, v: &StrBuffer, valid: &Validity) -> PyResult<Bound<'py, PyAny>> {
    let items: Vec<Bound<'_, PyAny>> = (0..v.len()).map(|i| {
        if valid.is_valid(i) { v.get(i).into_pyobject(py).unwrap().into_any() }
        else { py.None().into_bound(py) }
    }).collect();
    let list = PyList::new(py, items)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", "object")?;
    py.import("numpy")?.call_method("array", (list,), Some(&kwargs))
}

#[cfg(test)]
mod tests {
    use super::admit_shape;
    use volas_core::MAX_ROWS;

    #[test]
    fn a_shape_is_admitted_while_its_bytes_fit_numpy() {
        for (shape, itemsize) in [(&[MAX_ROWS, 0][..], 8), (&[0, MAX_ROWS][..], 8), (&[0, 0][..], 16), (&[MAX_ROWS][..], 8)] {
            assert!(admit_shape(shape, itemsize).is_ok(), "{shape:?}");
        }
        for (shape, itemsize) in [(&[MAX_ROWS + 1, 0][..], 8), (&[MAX_ROWS, 0][..], 16), (&[1 << 62, 4][..], 8), (&[0, usize::MAX][..], 1)] {
            assert!(admit_shape(shape, itemsize).is_err(), "{shape:?}");
        }
    }
}
