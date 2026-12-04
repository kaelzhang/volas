//! Cumulative host-memory admission for multi-column Python and pandas frame inputs.
//!
//! Frame construction from Python mappings (`DataFrame(dict)`) and pandas frames
//! (`DataFrame.from_pandas`) inspects every column and optional index before allocating
//! column buffers, then charges exact materialized bytes as each non-borrowed column is
//! built. Already-materialized `volas.Series` columns share their backing `Arc` buffers
//! and contribute zero incremental bytes.

use numpy::{PyArrayDescr, PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyList, PyRange, PyString, PyTuple};
use volas_core::Column;

use crate::coerce::{ndarray_method, numpy_ma};
use crate::sequence::{declared_cells, declared_len, is_sequence};
use crate::{borrowed, pyerr, PySeries};

/// Lower-bound materialized bytes of a typed 1-D array with NumPy dtype `(kind, itemsize)`.
fn kind_bytes(kind: u8, itemsize: usize, len: usize) -> u128 {
    let n = len as u128;
    match kind {
        b'c' | b'm' => 0,
        b'f' | b'i' => n.saturating_mul(if itemsize == 4 { 4 } else { 8 }),
        b'u' | b'M' => n.saturating_mul(8),
        b'U' | b'S' => n.saturating_add(1).saturating_mul(8),
        _ => n,
    }
}

/// Guaranteed lower-bound column bytes for a sequence of `len` Python objects given its
/// first element (never multiplies a variable string length across `len`).
fn sequence_min_bytes(len: usize, first: Option<&Bound<'_, PyAny>>) -> u128 {
    if len == 0 {
        return 0;
    }
    let n = len as u128;
    match first {
        Some(x) if x.is_exact_instance_of::<PyFloat>() || x.is_exact_instance_of::<PyInt>() => {
            n.saturating_mul(8)
        }
        Some(x) if x.is_exact_instance_of::<PyString>() => n.saturating_add(1).saturating_mul(8),
        _ => n,
    }
}

/// Inspect an exact 1-D NumPy object array's first element via NumPy's own C `ndarray.item`.
fn object_array_min_bytes(array: &Bound<'_, PyUntypedArray>, len: usize) -> PyResult<u128> {
    if len == 0 || !array.as_any().is_exact_instance_of::<PyUntypedArray>() {
        return Ok(len as u128);
    }
    let idx = 0usize.into_pyobject(array.py())?.into_any();
    let first = ndarray_method(array.as_any(), "item", &[idx], None)?;
    Ok(sequence_min_bytes(len, Some(&first)))
}

/// Zero-allocation inspection of one Python column or index input: returns
/// `(row_count_hint, lower_bound_bytes, is_borrowed_series)`.
pub(crate) fn inspect_pyany_column(v: &Bound<'_, PyAny>) -> PyResult<(usize, u128, bool)> {
    if let Some(s) = borrowed::<PySeries>(v)? {
        return Ok((s.inner.len(), 0, true));
    }
    if let Ok(array) = v.cast::<PyUntypedArray>() {
        if array.ndim() != 1 {
            return Ok((0, 0, false));
        }
        let len = array.len();
        let dtype = array.dtype();
        let masked = !v.is_exact_instance_of::<PyUntypedArray>() && numpy_ma(v)?.is_some();
        let base = if dtype.kind() == b'O' {
            object_array_min_bytes(array, len)?
        } else {
            kind_bytes(dtype.kind(), dtype.itemsize(), len)
        };
        let mask_bytes = if masked { len as u128 } else { 0 };
        return Ok((len, base.saturating_add(mask_bytes), false));
    }
    if let Ok(list) = v.cast_exact::<PyList>() {
        let len = list.len();
        let first = list.get_item(0).ok();
        return Ok((len, sequence_min_bytes(len, first.as_ref()), false));
    }
    if let Ok(tuple) = v.cast_exact::<PyTuple>() {
        let len = tuple.len();
        let first = tuple.get_item(0).ok();
        return Ok((len, sequence_min_bytes(len, first.as_ref()), false));
    }
    if v.is_instance_of::<PyRange>() {
        let len = declared_len(v)?.unwrap_or(0);
        return Ok((len, (len as u128).saturating_mul(8), false));
    }
    if let Some(len) = declared_cells(v)? {
        if let Some(kind) = crate::array_like::dtype_kind(v)? {
            let itemsize = v
                .getattr("dtype")?
                .getattr_opt("itemsize")?
                .and_then(|s| s.extract::<usize>().ok())
                .unwrap_or(8);
            return Ok((len, kind_bytes(kind, itemsize, len), false));
        }
        if is_sequence(v)? {
            return Ok((len, len as u128, false));
        }
    }
    Ok((0, 0, false))
}

/// Zero-allocation inspection of one `pandas.Series` column.
pub(crate) fn inspect_pandas_series(
    types: &Bound<'_, PyAny>,
    s: &Bound<'_, PyAny>,
) -> PyResult<(usize, u128, bool)> {
    let len = declared_cells(s)?.unwrap_or(0);
    let dtype = s.getattr("dtype")?;
    if let Ok(descr) = dtype.cast::<PyArrayDescr>() {
        let bytes = if descr.kind() == b'O' && len > 0 {
            match s.getattr_opt("values")?.and_then(|v| v.cast_into::<PyUntypedArray>().ok()) {
                Some(array) => object_array_min_bytes(&array, len)?,
                None => len as u128,
            }
        } else {
            kind_bytes(descr.kind(), descr.itemsize(), len)
        };
        return Ok((len, bytes, false));
    }
    let n = len as u128;
    if types.call_method1("is_datetime64_any_dtype", (&dtype,))?.extract::<bool>()? {
        return Ok((len, n.saturating_mul(8), false));
    }
    if types.call_method1("is_integer_dtype", (&dtype,))?.extract::<bool>()? {
        let itemsize = dtype.getattr("numpy_dtype")?.getattr("itemsize")?.extract::<usize>()?;
        return Ok((len, n.saturating_mul(if itemsize == 4 { 4 } else { 8 }), false));
    }
    if types.call_method1("is_string_dtype", (&dtype,))?.extract::<bool>()? {
        return Ok((len, n.saturating_add(1).saturating_mul(8), false));
    }
    Ok((len, n, false))
}

/// Two-phase cumulative admission and materialization across all columns of an incoming
/// frame (and optional index): Phase 1 sums zero-allocation lower bounds across every
/// column and admits the total before converting column 0; Phase 2 converts each column
/// while charging its exact `storage_bytes()` alongside the remaining planned columns.
pub(crate) fn materialize_columns<T>(
    items: &[T],
    extra_rows: usize,
    extra_bytes: u128,
    mut inspect: impl FnMut(&T) -> PyResult<(usize, u128, bool)>,
    mut build: impl FnMut(&T) -> PyResult<Column>,
) -> PyResult<Vec<Column>> {
    let mut planned = Vec::with_capacity(items.len());
    let mut remaining = 0u128;
    let mut max_rows = extra_rows;
    for item in items {
        let (rows, bytes, borrowed) = inspect(item)?;
        max_rows = max_rows.max(rows);
        remaining = remaining.saturating_add(bytes);
        planned.push((bytes, borrowed));
    }
    volas_core::admit_bytes(max_rows, extra_bytes.saturating_add(remaining), "frame input bytes")
        .map_err(pyerr)?;

    let mut used = extra_bytes;
    let mut cols = Vec::with_capacity(items.len());
    for (item, (plan_bytes, borrowed)) in items.iter().zip(planned) {
        remaining = remaining.saturating_sub(plan_bytes);
        let col = build(item)?;
        if !borrowed {
            used = used.saturating_add(col.storage_bytes());
            volas_core::admit_bytes(col.len(), used.saturating_add(remaining), "frame input bytes")
                .map_err(pyerr)?;
        }
        cols.push(col);
    }
    Ok(cols)
}
