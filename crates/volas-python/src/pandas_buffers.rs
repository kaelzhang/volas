//! The private backing of a pandas array, read only while its column is built: the
//! checked build adapter of a planned pandas input. A plan prices a pandas object from
//! its public dtype and length alone; only once the frame is admitted does the build
//! look at what pandas keeps privately. It checks the selected backing and pays for
//! the copy out of what the frame's budget leaves the column.

use numpy::{PyArray1, PyArrayDescrMethods, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use volas_core::{BufferKind, Column, DType, MemoryBudget, ValiditySpec};

use crate::array_like::NumpyKind;
use crate::frame_input::PlannedSource;
use crate::masked_array::{MaskedPair, PANDAS_MASKED};
use crate::pyerr;
use crate::sequence::declared_cells;

/// Value bytes plus the word-aligned validity bound for a nullable fixed-width
/// output. Floating-point columns carry missing values in-band.
pub(crate) fn fixed_bytes(dtype: DType, rows: usize, nullable: bool) -> u128 {
    let validity = if nullable && matches!(dtype, DType::I32 | DType::I64 | DType::Bool) {
        ValiditySpec::Bitmap { rows }
    } else {
        ValiditySpec::None
    };
    BufferKind::FixedColumn { dtype, rows, spare: 0, validity }.bytes()
}

/// Copy the checked backing of a native nullable array. Its buffers must exist
/// and match the plan.
pub(crate) fn read_masked(
    arr: &Bound<'_, PyAny>, obj: &Bound<'_, PyAny>, contract: &PlannedSource<'_>,
    dtype: DType, layout: (NumpyKind, usize), max_bytes: u64,
) -> PyResult<Column> {
    let backing = |name: &str| -> PyResult<Bound<'_, PyUntypedArray>> {
        Ok(arr.getattr_opt(name)?
            .ok_or_else(|| PyValueError::new_err(format!("{PANDAS_MASKED} is missing its {name} buffer")))?
            .cast_into::<PyUntypedArray>()?)
    };
    let data = backing("_data")?;
    let mask = backing("_mask")?;
    let pair = MaskedPair::admit_declared(PANDAS_MASKED, data.clone(), mask.clone(), None)?;
    let descr = data.dtype();
    if pair.output_dtype() != dtype || (NumpyKind::of_dtype(&descr), descr.itemsize()) != layout {
        return Err(PyValueError::new_err(format!("{PANDAS_MASKED} values changed dtype after admission")));
    }
    let rows = contract.rows();
    contract.check_rows(declared_cells(obj)?.unwrap_or(0))?;
    pair.check_declared_rows(rows)?;
    pair.check()?;
    check_stride(&data)?;
    check_stride(&mask)?;

    let budget = MemoryBudget::with_cap(Some(max_bytes));
    budget.check_transient(rows, fixed_bytes(dtype, rows, false), "column values").map_err(pyerr)?;
    let with_bitmap = fixed_bytes(dtype, rows, true);
    // When even the bitmap fits, the shared reader discovers missing rows as
    // usual. With less headroom, only the first missing row requires a charge.
    if with_bitmap > budget.limit() && has_missing(&mask)? {
        budget.check_transient(rows, with_bitmap, "column values").map_err(pyerr)?;
    }
    pair.read()
}

fn check_stride(array: &Bound<'_, PyUntypedArray>) -> PyResult<()> {
    let last = isize::try_from(array.len().saturating_sub(1)).ok();
    if last.and_then(|last| last.checked_mul(array.strides()[0])).is_none() {
        return Err(PyValueError::new_err(format!("{PANDAS_MASKED} stride exceeds the addressable range")));
    }
    Ok(())
}

fn has_missing(mask: &Bound<'_, PyUntypedArray>) -> PyResult<bool> {
    let mask = mask.cast::<PyArray1<bool>>()?;
    let _reading = mask.try_readonly()?;
    let data = mask.data().cast::<u8>();
    let stride = mask.strides()[0];
    // SAFETY: the live 1-D bool ndarray was checked with its byte stride, and no
    // Python callback runs while we read the flags as raw bytes.
    Ok((0..mask.len()).any(|i| unsafe { *data.offset(i as isize * stride) != 0 }))
}

/// The checked cells of a pandas `string[python]` array: a 1-D object array of
/// the planned length.
pub(crate) fn string_cells<'py>(arr: &Bound<'py, PyAny>, rows: usize) -> PyResult<Bound<'py, PyUntypedArray>> {
    let cells = arr
        .getattr_opt("_ndarray")?
        .ok_or_else(|| PyValueError::new_err("pandas StringArray is missing its _ndarray buffer"))?;
    let invalid = || PyValueError::new_err("pandas StringArray backing must be a 1-D object array of the admitted length");
    let cells = cells.cast_into::<PyUntypedArray>().map_err(|_| invalid())?;
    if cells.ndim() != 1 || NumpyKind::of_dtype(&cells.dtype()) != NumpyKind::Object || cells.len() != rows {
        return Err(invalid());
    }
    Ok(cells)
}
