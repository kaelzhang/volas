//! pandas interop: a column, an index and a frame as their pandas forms
//! (`to_pandas`), and a `pandas.DataFrame` as a volas frame (`from_pandas`). pandas is
//! imported lazily by the callers, so volas stays pandas-free at import.

use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use volas_core::{Column, ColumnView, DataFrame, Index, Tz, Validity};

#[allow(unused_imports)]
use crate::*;

/// A column as a pandas array for `to_pandas`. With `nullable`, an int/bool
/// column becomes a pandas masked `Int64` / `Int32` / `boolean` (a faithful,
/// lossless NA round-trip); otherwise integers use the NumPy export (NA becomes
/// NaN) while bool with NA remains masked `boolean` with `pd.NA`.
pub(crate) fn column_to_pandas<'py>(
    py: Python<'py>,
    pd: &Bound<'py, PyModule>,
    col: &Column,
    name: Option<&str>,
    nullable: bool,
) -> PyResult<Bound<'py, PyAny>> {
    // A datetime column holds UTC instants: pandas gets `datetime64[ns, UTC]` (the
    // NumPy export has no zone slot), under either backend.
    if let ColumnView::Datetime(_) = col.view() {
        return pd
            .call_method1("array", (column_to_numpy(py, col, name)?,))?
            .call_method1("tz_localize", (Tz::DATETIME_COLUMN.name(),));
    }
    // A bool column holding a missing cell has no NumPy form (see
    // `column_to_numpy`), so it is pandas' masked `boolean` under either backend —
    // `pd.NA`, never a truthy `nan`.
    let bool_na = matches!(col.view(), ColumnView::Bool(_, val) if val.has_nulls());
    if !nullable && !bool_na {
        return column_to_numpy(py, col, name);
    }
    let arrays = pd.getattr("arrays")?;
    let mask = |val: &Validity, n: usize| {
        (0..n).map(|i| !val.is_valid(i)).collect::<Vec<bool>>().into_pyarray(py)
    };
    match col.view() {
        ColumnView::I64(v, val) => {
            arrays.call_method1("IntegerArray", (v.to_vec().into_pyarray(py), mask(val, v.len())))
        }
        ColumnView::I32(v, val) => {
            arrays.call_method1("IntegerArray", (v.to_vec().into_pyarray(py), mask(val, v.len())))
        }
        ColumnView::Bool(v, val) => {
            arrays.call_method1("BooleanArray", (v.to_vec().into_pyarray(py), mask(val, v.len())))
        }
        // A str column exports as the pandas string dtype under the
        // nullable backend, so its declared dtype survives a round-trip even
        // when all-NA / empty (an object array of None carries no dtype).
        ColumnView::Str(v, val) => {
            let items: Vec<Bound<'_, PyAny>> = (0..v.len())
                .map(|i| {
                    if val.is_valid(i) {
                        v.get(i).into_pyobject(py).unwrap().into_any()
                    } else {
                        py.None().into_bound(py)
                    }
                })
                .collect();
            let list = PyList::new(py, items)?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("dtype", "string")?;
            pd.call_method("array", (list,), Some(&kwargs))
        }
        // float (NaN in-band) has no nullable masked form here.
        _ => column_to_numpy(py, col, name),
    }
}

/// Whether a `to_pandas` `dtype_backend` asks for pandas' nullable arrays: `'numpy'`
/// (an int column with NA exports as float64 + NaN; a bool one with NA stays masked
/// `boolean` + `pd.NA`) or `'numpy_nullable'` (a faithful, lossless masked `Int64` /
/// `boolean` / `string`). Mirrors pandas' own `dtype_backend`.
pub(crate) fn nullable_backend(dtype_backend: &str) -> PyResult<bool> {
    match dtype_backend {
        "numpy" => Ok(false),
        "numpy_nullable" => Ok(true),
        other => Err(PyValueError::new_err(format!(
            "dtype_backend must be 'numpy' or 'numpy_nullable', got {other:?}"
        ))),
    }
}

/// A row index as a `pandas.Index` for `to_pandas`: its labels ([`index_values`]), an
/// aware DatetimeIndex restored to its display zone (the NumPy labels are UTC-naive) —
/// a faithful round-trip with `from_pandas` — and its name carried.
pub(crate) fn index_to_pandas<'py>(
    py: Python<'py>,
    pd: &Bound<'py, PyModule>,
    index: &Index,
) -> PyResult<Bound<'py, PyAny>> {
    let mut labels = if let Some((first, step, len)) = index.range_parameters() {
        let stop = first as i128 + step as i128 * len as i128;
        pd.call_method1("RangeIndex", (first, stop, step))?
    } else {
        pd.call_method1("Index", (index_values(py, index)?,))?
    };
    if let Some(tz) = crate::timezone::to_python(py, &index.tz())? {
        labels = labels.call_method1("tz_localize", ("UTC",))?.call_method1("tz_convert", (&tz,))?;
    }
    if let Some(name) = index.name() {
        labels = labels.call_method1("rename", (name,))?;
    }
    Ok(labels)
}

/// `DataFrame.from_pandas`: build a volas frame from a `pandas.DataFrame` — the faithful
/// inverse of [`column_to_pandas`] / `to_pandas`. Each column is lowered to a value the
/// frame constructor already ingests (a numpy array, a list, or the typed masked
/// `(values, mask, dtype)` channel), then the index is carried natively. pandas is
/// imported lazily here, so volas stays pandas-free at import.
pub(crate) fn frame_from_pandas(py: Python<'_>, pdf: &Bound<'_, PyAny>) -> PyResult<PyDataFrame> {
    let pd = py.import("pandas")?;
    let types = pd.getattr("api")?.getattr("types")?;

    // Each column -> a constructor-ingestible value, keyed by its (stringified) name.
    let data = PyDict::new(py);
    let mut names = std::collections::HashSet::new();
    let mut labels = Vec::new();
    for c in pdf.getattr("columns")?.try_iter()? {
        let c = c?;
        let name = c.str()?.to_string();
        if !names.insert(name.clone()) {
            return Err(PyValueError::new_err(format!(
                "duplicate column name {name:?} after stringification"
            )));
        }
        labels.push((c, name));
    }
    for (c, name) in labels {
        let series = pdf.get_item(&c)?;
        data.set_item(name, pandas_series_to_values(py, &types, &series)?)?;
    }

    let idx = pdf.getattr("index")?;

    // The index is built as an index directly — never routed through the column
    // namespace, where it would collide with (and replace) a same-named column. An
    // unnamed pandas index stays unnamed.
    let idx_name = {
        let n = idx.getattr("name")?;
        if n.is_none() { None } else { Some(n.str()?.to_string()) }
    };
    let datetime_index = types
        .call_method1("is_datetime64_any_dtype", (idx.getattr("dtype")?,))?
        .extract::<bool>()?;
    let index = if idx.is_instance(&pd.getattr("RangeIndex")?)? {
        let len = idx.len()?;
        let first = idx.getattr("start")?.extract::<i64>()?;
        let step = idx.getattr("step")?.extract::<i128>()?;
        if (first, step) == (0, 1) {
            Index::positional(len).map_err(pyerr)?.with_name(idx_name)
        } else {
            Index::integer_range(idx_name, first, step, len).map_err(pyerr)?
        }
    } else {
        let instants = if datetime_index {
            // Read UTC instants in their native unit; coercion scales to ns, checked.
            idx.getattr("values")?
        } else {
            idx.call_method0("to_numpy")?
        };
        Index::from_column(&pyany_to_column(&instants)?).map_err(pyerr)?.with_name(idx_name)
    };
    let cols = PyDataFrame::new(data.as_any(), None, None, None, None, None, None, None)?.inner;
    // Index construction validates labels; keep the named default RangeIndex too.
    let df = PyDataFrame::plain(
        DataFrame::new(cols.names().to_vec(), cols.columns().to_vec(), Some(index))
            .map_err(pyerr)?,
    );

    // The imported instants are already true UTC; re-attach a tz-aware index's display
    // zone directly (tz_convert would hit the naive-axis guard; localize would shift).
    if datetime_index {
        if let Some(tz) = idx.getattr("tz").ok().filter(|t| !t.is_none()) {
            let zone = crate::scalar::tz_from_py(&tz)?;
            return Ok(PyDataFrame::plain(df.inner.set_index_tz(zone).map_err(pyerr)?));
        }
    }
    Ok(df)
}

/// One pandas column -> a value the volas frame constructor ingests: a `datetime64[ns]`
/// numpy array for datetimes; the typed masked `(values, mask, dtype)` tuple for a
/// nullable `Int64` / `Int32` / `boolean` / `string` column (keeping its declared dtype
/// plus `volas.NA`, even all-NA / empty); a plain list for an `object` column; otherwise
/// the numpy array.
fn pandas_series_to_values<'py>(
    py: Python<'py>,
    types: &Bound<'py, PyAny>,
    s: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let dtype = s.getattr("dtype")?;
    // datetime (naive or tz-aware) -> its UTC instants as a NumPy datetime64 array in
    // the native unit; the column coercion scales them to ns, checked (NumPy's own
    // `datetime64[ns]` cast would wrap an out-of-range coarse value).
    if types.call_method1("is_datetime64_any_dtype", (&dtype,))?.extract::<bool>()? {
        return s.getattr("values");
    }
    // A nullable masked int / boolean / string column -> the typed masked channel, so
    // volas keeps the DECLARED dtype + volas.NA (an Int32 stays int32; an all-NA / empty
    // column keeps its dtype). The inverse of `to_pandas(dtype_backend='numpy_nullable')`.
    if types.call_method1("is_extension_array_dtype", (&dtype,))?.extract::<bool>()? {
        let is_int = types.call_method1("is_integer_dtype", (&dtype,))?.extract::<bool>()?;
        let is_bool = types.call_method1("is_bool_dtype", (&dtype,))?.extract::<bool>()?;
        let is_str = types.call_method1("is_string_dtype", (&dtype,))?.extract::<bool>()?;
        if is_int || is_bool || is_str {
            let mask = s.call_method0("isna")?.call_method0("tolist")?;
            let masked = crate::sequence::sequence_items::<bool>(&mask, "missing-value flags")?;
            let (volas_dtype, filler): (&str, Bound<'py, PyAny>) = if is_int {
                let numpy_dtype = dtype.getattr("numpy_dtype")?;
                let dt = if numpy_dtype.getattr("kind")?.extract::<String>()? == "i"
                    && numpy_dtype.getattr("itemsize")?.extract::<usize>()? == 4
                { "int32" } else { "int64" };
                (dt, 0i64.into_pyobject(py)?.into_any())
            } else if is_bool {
                ("bool", false.into_pyobject(py)?.to_owned().into_any())
            } else {
                ("str", "".into_pyobject(py)?.into_any())
            };
            // values: present cells verbatim, missing cells the dtype's filler — so the
            // tuple's value list extracts cleanly as a typed `Vec<dtype>`.
            let values = PyList::empty(py);
            for (cell, &m) in s.call_method0("tolist")?.try_iter()?.zip(masked.iter()) {
                if m {
                    values.append(&filler)?;
                } else {
                    values.append(cell?)?;
                }
            }
            let tuple = PyTuple::new(py, [values.into_any(), mask, volas_dtype.into_pyobject(py)?.into_any()])?;
            return Ok(tuple.into_any());
        }
    }
    // A pandas `object` column of plain strings -> a `str` column (the constructor rejects
    // an object column mixing strings with other values; volas has no `object` dtype).
    if dtype.getattr("kind")?.extract::<String>()? == "O" {
        return s.call_method0("tolist");
    }
    // numeric / bool / other native -> a numpy array.
    s.call_method0("to_numpy")
}
