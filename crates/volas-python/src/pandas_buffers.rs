//! The private backing of a pandas array, read only while its column is built: the
//! checked build adapter of a planned pandas input. A plan prices a pandas object from
//! its public dtype and length alone; only once the frame is admitted does the build
//! look at what pandas keeps privately — a masked array's `_data` / `_mask` pair, a
//! `string[python]` array's `_ndarray` cells — and it reads them only after checking
//! their rank, dtype, strides, mask and rows against the plan, paying for the copy it
//! makes from them out of what the frame's budget leaves the column. Anything else is
//! read through pandas' public conversions.

use numpy::{PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use volas_core::DType;

use crate::array_like::NumpyKind;
use crate::masked_array::{MaskedPair, PANDAS_MASKED};

/// pandas' masked array base class (`BaseMaskedArray`), looked up once, only by a build.
fn base_masked_class(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    static CLASS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    CLASS
        .get_or_try_init(py, || {
            py.import("pandas")?
                .getattr("core")?
                .getattr("arrays")?
                .getattr("masked")?
                .getattr("BaseMaskedArray")
                .map(Bound::unbind)
        })
        .map(|class| class.bind(py))
}

/// The `(values, mask)` pair a pandas masked array `arr` keeps privately, admitted for a
/// direct read at the planned `dtype` — its values 1-D
/// and of a fixed-width layout of that dtype, its mask 1-D bools of that length (a
/// `TypeError` or `ValueError` otherwise). The caller checks the pair's rows against its
/// source contract. Returns `None` for an array that is no pandas
/// masked array.
pub(crate) fn masked_pair<'py>(arr: &Bound<'py, PyAny>, dtype: DType) -> PyResult<Option<MaskedPair<'py>>> {
    if !arr.is_instance(base_masked_class(arr.py())?)? {
        return Ok(None);
    }
    let data = arr.getattr("_data")?.cast_into::<PyUntypedArray>()?;
    let mask = arr.getattr("_mask")?.cast_into::<PyUntypedArray>()?;
    let pair = MaskedPair::admit_declared(PANDAS_MASKED, data, mask, None)?;
    if pair.output_dtype() != dtype {
        return Err(PyValueError::new_err(format!("{PANDAS_MASKED} values changed dtype after admission")));
    }
    Ok(Some(pair))
}

/// The cells a pandas `string[python]` array `arr` keeps privately — its 1-D `object`
/// NumPy values of the `rows` it was planned at — or `None` for another string array,
/// whose text exists only through its public conversion.
pub(crate) fn string_cells<'py>(arr: &Bound<'py, PyAny>, rows: usize) -> PyResult<Option<Bound<'py, PyUntypedArray>>> {
    Ok(arr
        .getattr_opt("_ndarray")?
        .and_then(|cells| cells.cast_into::<PyUntypedArray>().ok())
        .filter(|cells| {
            cells.ndim() == 1 && NumpyKind::of_dtype(&cells.dtype()) == NumpyKind::Object && cells.len() == rows
        }))
}
