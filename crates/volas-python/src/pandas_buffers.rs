//! The private backing of a pandas array, read only while its column is built: the
//! checked build adapter of a planned pandas input. A plan prices a pandas object from
//! its public dtype and length alone; only once the frame is admitted does the build
//! look at what pandas keeps privately. It checks the selected backing and pays for
//! the copy out of what the frame's budget leaves the column.

use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use volas_core::{BufferKind, Column, DType, ValiditySpec};

use crate::array_like::NumpyKind;
use crate::frame_input::PlannedSource;
use crate::masked_array::{MaskedPair, PANDAS_MASKED};
use crate::sequence::declared_cells;

/// Value bytes plus the word-aligned validity bound for a nullable fixed-width
/// output.
pub(crate) fn fixed_bytes(dtype: DType, rows: usize, nullable: bool) -> u128 {
    let validity = if nullable {
        ValiditySpec::Bitmap { rows }
    } else {
        ValiditySpec::None
    };
    BufferKind::FixedColumn { dtype, rows, spare: 0, validity }.bytes()
}

/// Copy the checked backing of a native nullable array. Missing attributes allow
/// the caller to admit a public fallback. Present buffers must match the plan.
pub(crate) fn read_masked(
    arr: &Bound<'_, PyAny>, obj: &Bound<'_, PyAny>, contract: &PlannedSource<'_>,
    dtype: DType, layout: (NumpyKind, usize), max_bytes: u64,
) -> PyResult<Option<Column>> {
    let Some(data) = arr.getattr_opt("_data")? else { return Ok(None) };
    let data = data.cast_into::<PyUntypedArray>()?;
    let Some(mask) = arr.getattr_opt("_mask")? else { return Ok(None) };
    let mask = mask.cast_into::<PyUntypedArray>()?;
    let pair = MaskedPair::admit_declared(PANDAS_MASKED, data.clone(), mask.clone(), None)?;
    let descr = data.dtype();
    if pair.output_dtype() != dtype || (NumpyKind::of_dtype(&descr), descr.itemsize()) != layout {
        return Err(PyValueError::new_err(format!("{PANDAS_MASKED} values changed dtype after admission")));
    }
    let rows = contract.rows();
    contract.check_rows(declared_cells(obj)?.unwrap_or(0))?;
    pair.check_declared_rows(rows)?;
    pair.check()?;
    pair.read(contract.mode(), max_bytes).map(Some)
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
