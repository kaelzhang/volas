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

use crate::coerce::{ndarray_method, normalize_list_cell, numpy_ma};
use crate::sequence::{declared_cells, declared_len, inspect_str_iter_bytes, is_sequence, str_column_bytes};
use crate::{borrowed, pyerr, PySeries};

/// Inspected input footprint before allocating column buffers.
#[derive(Clone, Copy)]
pub(crate) struct InputFootprint {
    rows: usize,
    /// Lower-bound materialized bytes charged toward the cumulative frame budget.
    bytes: u128,
    /// Bytes checked upfront with zero allocation by the input's single-column owner.
    single_owner_bytes: u128,
    borrowed: bool,
}

impl InputFootprint {
    const ZERO: Self = Self { rows: 0, bytes: 0, single_owner_bytes: 0, borrowed: false };

    fn owned(rows: usize, bytes: u128) -> Self {
        Self { rows, bytes, single_owner_bytes: bytes, borrowed: false }
    }
}

/// Lower-bound materialized bytes of a typed 1-D array with NumPy dtype `(kind, itemsize)`.
fn kind_bytes(kind: u8, itemsize: usize, len: usize) -> u128 {
    let n = len as u128;
    match kind {
        b'c' | b'm' => 0,
        b'f' | b'i' => n.saturating_mul(if itemsize == 4 { 4 } else { 8 }),
        b'u' | b'M' | b'U' | b'S' => n.saturating_mul(8),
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
        Some(x)
            if x.is_exact_instance_of::<PyFloat>()
                || x.is_exact_instance_of::<PyInt>()
                || x.is_exact_instance_of::<PyString>() =>
        {
            n.saturating_mul(8)
        }
        _ => n,
    }
}

/// Exact footprint for a `PyList` / `PyTuple`, summing aliased string bytes when the
/// elements are `str` / `None` and falling back to [`sequence_min_bytes`] otherwise.
fn sequence_footprint<'py>(
    len: usize,
    first: Option<Bound<'py, PyAny>>,
    items: impl Iterator<Item = Bound<'py, PyAny>>,
) -> PyResult<InputFootprint> {
    let bytes = if first.as_ref().is_some_and(|x| x.is_none() || x.is_instance_of::<PyString>()) {
        inspect_str_iter_bytes(len, items)?.unwrap_or_else(|| sequence_min_bytes(len, first.as_ref()))
    } else {
        sequence_min_bytes(len, first.as_ref())
    };
    Ok(InputFootprint::owned(len, bytes))
}

/// Inspect an exact 1-D NumPy object array's first element via NumPy's own C `ndarray.item`.
fn object_array_min_bytes(array: &Bound<'_, PyUntypedArray>, len: usize) -> PyResult<u128> {
    if len == 0 || !array.as_any().is_exact_instance_of::<PyUntypedArray>() {
        return Ok(len as u128);
    }
    let idx = 0usize.into_pyobject(array.py())?.into_any();
    let first = ndarray_method(array.as_any(), "item", &[idx], None)?;
    if len > 1 && array.strides()[0] == 0 {
        let cell = normalize_list_cell(&first)?.unwrap_or(first);
        if let Ok(s) = cell.cast::<PyString>() {
            let data_bytes = (s.to_str()?.len() as u128).saturating_mul(len as u128);
            return Ok(str_column_bytes(len, data_bytes, false));
        }
        return Ok(sequence_min_bytes(len, Some(&cell)));
    }
    Ok(sequence_min_bytes(len, Some(&first)))
}

/// Zero-allocation inspection of one Python column or index input.
pub(crate) fn inspect_pyany_column(v: &Bound<'_, PyAny>) -> PyResult<InputFootprint> {
    if let Some(s) = borrowed::<PySeries>(v)? {
        return Ok(InputFootprint { rows: s.inner.len(), bytes: 0, single_owner_bytes: 0, borrowed: true });
    }
    if let Ok(array) = v.cast::<PyUntypedArray>() {
        if array.ndim() != 1 {
            return Ok(InputFootprint::ZERO);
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
        let single_owner_bytes = if masked {
            (len as u128).saturating_mul((dtype.itemsize() as u128).saturating_add(1))
        } else {
            base
        };
        return Ok(InputFootprint {
            rows: len,
            bytes: base.saturating_add(mask_bytes),
            single_owner_bytes,
            borrowed: false,
        });
    }
    if let Ok(list) = v.cast_exact::<PyList>() {
        return sequence_footprint(list.len(), list.get_item(0).ok(), list.iter());
    }
    if let Ok(tuple) = v.cast_exact::<PyTuple>() {
        return sequence_footprint(tuple.len(), tuple.get_item(0).ok(), tuple.iter());
    }
    if v.is_instance_of::<PyRange>() {
        let len = declared_len(v)?.unwrap_or(0);
        return Ok(InputFootprint::owned(len, (len as u128).saturating_mul(8)));
    }
    if let Some(len) = declared_cells(v)? {
        if let Some(kind) = crate::array_like::dtype_kind(v)? {
            let itemsize = v
                .getattr("dtype")?
                .getattr_opt("itemsize")?
                .and_then(|s| s.extract::<usize>().ok())
                .unwrap_or(8);
            return Ok(InputFootprint::owned(len, kind_bytes(kind, itemsize, len)));
        }
        if is_sequence(v)? {
            return Ok(InputFootprint::owned(len, len as u128));
        }
    }
    Ok(InputFootprint::ZERO)
}

/// Zero-allocation inspection of one `pandas.Series` column.
pub(crate) fn inspect_pandas_series(
    types: &Bound<'_, PyAny>,
    s: &Bound<'_, PyAny>,
) -> PyResult<InputFootprint> {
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
        return Ok(InputFootprint::owned(len, bytes));
    }
    let n = len as u128;
    if types.call_method1("is_datetime64_any_dtype", (&dtype,))?.extract::<bool>()? {
        return Ok(InputFootprint::owned(len, n.saturating_mul(8)));
    }
    if types.call_method1("is_integer_dtype", (&dtype,))?.extract::<bool>()? {
        let itemsize = dtype.getattr("numpy_dtype")?.getattr("itemsize")?.extract::<usize>()?;
        return Ok(InputFootprint::owned(len, n.saturating_mul(if itemsize == 4 { 4 } else { 8 })));
    }
    if types.call_method1("is_string_dtype", (&dtype,))?.extract::<bool>()? {
        return Ok(InputFootprint::owned(len, n.saturating_mul(8)));
    }
    Ok(InputFootprint::owned(len, n))
}

/// Two-phase cumulative admission and materialization across all columns of an incoming
/// frame (and optional index): Phase 1 delegates any single input that already exceeds
/// host memory to its single-column owner so single-input error wording and counts are
/// preserved, then admits the cumulative lower bound across all inputs before converting
/// column 0; Phase 2 converts each column while charging its exact `storage_bytes()`
/// alongside the remaining planned columns.
pub(crate) fn materialize_columns<T>(
    items: &[T],
    extra: Option<&T>,
    mut inspect: impl FnMut(&T) -> PyResult<InputFootprint>,
    mut build: impl FnMut(&T) -> PyResult<Column>,
) -> PyResult<Vec<Column>> {
    let host = u128::from(volas_core::host_memory());
    let mut planned = Vec::with_capacity(items.len());
    let mut remaining = 0u128;
    let mut max_rows = 0usize;
    for item in items {
        let plan = inspect(item)?;
        if plan.single_owner_bytes > host {
            let _ = build(item)?;
        }
        max_rows = max_rows.max(plan.rows);
        remaining = remaining.saturating_add(plan.bytes);
        planned.push((plan.bytes, plan.borrowed));
    }
    let extra_bytes = if let Some(item) = extra {
        let plan = inspect(item)?;
        if plan.single_owner_bytes > host {
            let _ = build(item)?;
        }
        max_rows = max_rows.max(plan.rows);
        plan.bytes
    } else {
        0
    };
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
