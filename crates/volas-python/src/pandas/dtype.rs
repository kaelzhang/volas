//! Declared pandas input dtypes and the layouts of their NumPy conversions.

use numpy::{PyArrayDescr, PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::array_like::{Materializes, NumpyKind};
use crate::arrow::arrow_materializes;
use crate::frame_input::mask_bytes;

/// Cached pandas type-inspection handles, borrowed across all columns of one
/// `from_pandas` call.
pub(super) struct PandasInspectCtx<'py> {
    pub(super) types: Bound<'py, PyAny>,
    pub(super) sparse_dtype_cls: Bound<'py, PyAny>,
    pub(super) categorical_dtype_cls: Bound<'py, PyAny>,
    pub(super) arrow_dtype_cls: Bound<'py, PyAny>,
    pub(super) numpy_array_cls: Bound<'py, PyAny>,
    pub(super) series_cls: Bound<'py, PyAny>,
    pub(super) index_cls: Bound<'py, PyAny>,
    pub(super) pd: Bound<'py, PyModule>,
}

impl<'py> PandasInspectCtx<'py> {
    pub(super) fn new(pd: &Bound<'py, PyModule>) -> PyResult<Self> {
        let api = pd.getattr("api")?;
        Ok(Self {
            types: api.getattr("types")?,
            sparse_dtype_cls: pd.getattr("SparseDtype")?,
            categorical_dtype_cls: pd.getattr("CategoricalDtype")?,
            arrow_dtype_cls: pd.getattr("ArrowDtype")?,
            numpy_array_cls: pd.getattr("arrays")?.getattr("NumpyExtensionArray")?,
            series_cls: pd.getattr("Series")?,
            index_cls: pd.getattr("Index")?,
            pd: pd.clone(),
        })
    }
}

/// Resolve the underlying NumPy `dtype` descriptor of an extension pandas dtype
/// including the subtype of a sparse dtype.
pub(crate) fn resolve_numpy_descr<'py>(dtype: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyArrayDescr>>> {
    for attr in ["numpy_dtype", "subtype"] {
        if let Some(d) = dtype.getattr_opt(attr)?.and_then(|d| d.cast_into::<PyArrayDescr>().ok()) {
            return Ok(Some(d));
        }
    }
    Ok(None)
}

/// The NumPy layouts pandas' `to_numpy()` hands back for values of the extension dtype
/// `dtype`, asked of pandas itself through its public constructors: without a filled or
/// missing cell (an empty array of the dtype), and with one (a sparse array of its fill
/// value or another array of its missing value).
pub(super) fn to_numpy_layouts(ctx: &PandasInspectCtx<'_>, dtype: &Bound<'_, PyAny>) -> PyResult<((NumpyKind, usize), (NumpyKind, usize))> {
    let py = dtype.py();
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", dtype)?;
    let array = ctx.pd.getattr("array")?;
    let empty = array.call((PyList::empty(py),), Some(&kwargs))?;
    let filled = if dtype.is_instance(&ctx.sparse_dtype_cls)? {
        let cells = PyList::new(py, [dtype.getattr("fill_value")?])?;
        ctx.pd.getattr("arrays")?.getattr("SparseArray")?.call((cells,), Some(&kwargs))?
    } else {
        array.call((PyList::new(py, [py.None()])?,), Some(&kwargs))?
    };
    let layout = |array: Bound<'_, PyAny>| -> PyResult<(NumpyKind, usize)> {
        let values = array.call_method0("to_numpy")?.cast_into::<PyUntypedArray>()?;
        let dtype = values.dtype();
        Ok((NumpyKind::of_dtype(&dtype), dtype.itemsize()))
    };
    Ok((layout(empty)?, layout(filled)?))
}

/// The bytes a column built from `len` values of NumPy layout `(kind, itemsize)` retains:
/// for `object` values, a string column's offsets and validity (its text admitted when
/// it is copied), more than any other column of their cells holds.
pub(super) fn converted_bytes((kind, itemsize): (NumpyKind, usize), len: usize) -> u128 {
    match kind {
        NumpyKind::Object => crate::sequence::str_column_bytes(len, 0, true),
        NumpyKind::Bool | NumpyKind::Signed | NumpyKind::Unsigned | NumpyKind::Float
        | NumpyKind::Complex | NumpyKind::Instant | NumpyKind::Duration | NumpyKind::FixedText
        | NumpyKind::VarText | NumpyKind::Bytes | NumpyKind::Void | NumpyKind::Other =>
            Materializes::numpy(kind, itemsize).retained_bytes((kind, itemsize), len) + mask_bytes(len),
    }
}

/// Whether the pandas `dtype` holds Arrow or pandas intervals, which have no volas dtype:
/// recognized from the dtype's public type alone, before any pandas predicate or
/// conversion runs on it.
pub(crate) fn interval_dtype(pd: &Bound<'_, PyModule>, dtype: &Bound<'_, PyAny>) -> PyResult<bool> {
    if dtype.is_instance(&pd.getattr("IntervalDtype")?)? {
        return Ok(true);
    }
    if !dtype.is_instance(&pd.getattr("ArrowDtype")?)? {
        return Ok(false);
    }
    let arrow_type = dtype.getattr("pyarrow_dtype")?;
    dtype.py().import("pyarrow")?.getattr("types")?.call_method1("is_interval", (arrow_type,))?.is_truthy()
}

/// What the pandas input `v` declares it materializes to, from its public type and dtype
/// alone — no value, no length, no conversion: a NumPy dtype its own
/// ([`Materializes::numpy`]), an extension dtype nothing yet (its plan decides); an
/// interval dtype refused here. `None` for an object that is no pandas `Series`, `Index`
/// or extension array (or with pandas not loaded).
pub(crate) fn declared(v: &Bound<'_, PyAny>) -> PyResult<Option<Materializes>> {
    let Some(pd) = crate::array_like::loaded_module(v.py(), "pandas")? else { return Ok(None) };
    if !is_pandas_input(&pd, v)? {
        return Ok(None);
    }
    declared_dtype(&PandasInspectCtx::new(&pd)?, &v.getattr("dtype")?).map(Some)
}

pub(super) fn declared_dtype(ctx: &PandasInspectCtx<'_>, dtype: &Bound<'_, PyAny>) -> PyResult<Materializes> {
    if interval_dtype(&ctx.pd, dtype)? {
        return Err(crate::coerce::column_value_error());
    }
    if dtype.is_instance(&ctx.arrow_dtype_cls)? {
        return arrow_materializes(&dtype.getattr("pyarrow_dtype")?);
    }
    Ok(match dtype.cast::<PyArrayDescr>() {
        Ok(descr) => Materializes::numpy(NumpyKind::of_dtype(descr), descr.itemsize()),
        Err(_) => Materializes::Undecided,
    })
}

/// Whether `v` is a pandas `Index`, `Series` or extension array.
pub(crate) fn is_pandas_input(pd: &Bound<'_, PyModule>, v: &Bound<'_, PyAny>) -> PyResult<bool> {
    let extension_array = pd.getattr("api")?.getattr("extensions")?.getattr("ExtensionArray")?;
    Ok(v.is_instance(&pd.getattr("Index")?)? || v.is_instance(&pd.getattr("Series")?)? || v.is_instance(&extension_array)?)
}
