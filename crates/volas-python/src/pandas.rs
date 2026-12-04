//! pandas interop: a column, an index and a frame as their pandas forms
//! (`to_pandas`), and a `pandas.DataFrame` as a volas frame (`from_pandas`). pandas is
//! imported lazily by the callers, so volas stays pandas-free at import.

use pyo3::conversion::FromPyObjectOwned;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use volas_core::{Column, ColumnView, DataFrame, Index, Tz, Validity};

use crate::coerce::{expect_list, list_to_column, missing_flags};
use crate::sequence::{admit_cells, declared_cells, Held, LIST_SLOT};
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
        crate::numpy_array::from_vec(py, (0..n).map(|i| !val.is_valid(i)).collect::<Vec<bool>>())
    };
    match col.view() {
        ColumnView::I64(v, val) => {
            arrays.call_method1("IntegerArray", (crate::numpy_array::from_vec(py, v.to_vec())?, mask(val, v.len())?))
        }
        ColumnView::I32(v, val) => {
            arrays.call_method1("IntegerArray", (crate::numpy_array::from_vec(py, v.to_vec())?, mask(val, v.len())?))
        }
        ColumnView::Bool(v, val) => {
            arrays.call_method1("BooleanArray", (crate::numpy_array::from_vec(py, v.to_vec())?, mask(val, v.len())?))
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

/// Materialized byte footprint of exporting one column to pandas.
fn pandas_export_column_bytes(col: &Column, nullable: bool) -> u128 {
    let h = col.len();
    match col.view() {
        ColumnView::F64(_) | ColumnView::F32(_) | ColumnView::Datetime(_) => {
            volas_core::dtype_storage_bytes(col.dtype(), h)
        }
        ColumnView::I64(_, val) | ColumnView::I32(_, val) => {
            if nullable {
                volas_core::dtype_storage_bytes(col.dtype(), h).saturating_add(h as u128)
            } else if val.has_nulls() {
                volas_core::dtype_storage_bytes(volas_core::DType::F64, h)
            } else {
                volas_core::dtype_storage_bytes(col.dtype(), h)
            }
        }
        ColumnView::Bool(_, val) => {
            let mask = if nullable || val.has_nulls() { h as u128 } else { 0 };
            (h as u128).saturating_add(mask)
        }
        ColumnView::Str(_, _) => col.storage_bytes().max((h as u128).saturating_mul(LIST_SLOT as u128)),
    }
}

/// Admit cumulative bytes of exporting every column and index of `df` to pandas.
pub(crate) fn admit_to_pandas(df: &DataFrame, nullable: bool) -> PyResult<()> {
    let h = df.height();
    let col_bytes = volas_core::sum_column_bytes(df.columns(), |c| pandas_export_column_bytes(c, nullable));
    let idx_bytes = if df.index().range_parameters().is_some() { 0 } else { df.index().slice_bytes(0, h) };
    volas_core::admit_bytes(h, col_bytes.saturating_add(idx_bytes), "pandas export bytes").map_err(pyerr)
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
/// inverse of [`column_to_pandas`] / `to_pandas`. Each column is built directly into a
/// [`Column`] (including nullable `Int64` / `Int32` / `boolean` / `string` columns via
/// the internal [`masked_pandas_column`] helper), then the index is carried natively.
/// pandas is imported lazily here, so volas stays pandas-free at import.
pub(crate) fn frame_from_pandas(py: Python<'_>, pdf: &Bound<'_, PyAny>) -> PyResult<PyDataFrame> {
    let pd = py.import("pandas")?;
    let types = pd.getattr("api")?.getattr("types")?;

    let mut seen = std::collections::HashSet::new();
    let mut labels = Vec::new();
    for c in crate::sequence::sequence_iter(&pdf.getattr("columns")?)? {
        let c = c?;
        let name = c.str()?.to_string();
        if !seen.insert(name.clone()) {
            return Err(PyValueError::new_err(format!(
                "duplicate column name {name:?} after stringification"
            )));
        }
        labels.push((c, name));
    }
    let idx = pdf.getattr("index")?;
    let is_range = idx.is_instance(&pd.getattr("RangeIndex")?)?;
    let (idx_rows, idx_bytes) = if is_range {
        (0, 0)
    } else {
        let (rows, bytes, _) = crate::frame_input::inspect_pandas_series(&types, &idx)?;
        (rows, bytes)
    };
    let mut names = Vec::with_capacity(labels.len());
    let mut series_list = Vec::with_capacity(labels.len());
    for (c, name) in labels {
        series_list.push(pdf.get_item(&c)?);
        names.push(name);
    }
    let cols = crate::frame_input::materialize_columns(
        &series_list,
        idx_rows,
        idx_bytes,
        |s| crate::frame_input::inspect_pandas_series(&types, s),
        |s| pandas_series_to_column(&types, s),
    )?;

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
    let index = if is_range {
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
    // Index construction validates labels; keep the named default RangeIndex too.
    let mut inner = DataFrame::new(names, cols, Some(index)).map_err(pyerr)?;

    // The imported instants are already true UTC; re-attach a tz-aware index's display
    // zone directly (tz_convert would hit the naive-axis guard; localize would shift).
    if datetime_index {
        if let Some(tz) = idx.getattr("tz").ok().filter(|t| !t.is_none()) {
            let zone = crate::scalar::tz_from_py(&tz)?;
            inner = inner.set_index_tz(zone).map_err(pyerr)?;
        }
    }
    PyDataFrame::plain(inner)
}

/// Extract present items from a pandas `tolist()` `PyList`, writing `filler` at masked
/// positions so missing cells are never converted, admitting storage against host memory.
fn masked_list_items<'py, T: FromPyObjectOwned<'py> + Held>(
    list: &Bound<'py, PyList>,
    masked: &[bool],
    filler: impl Fn() -> T,
    storage: &'static str,
) -> PyResult<Vec<T>> {
    let mut out = volas_core::reserve_rows::<T>(list.len(), storage).map_err(pyerr)?;
    let mut held = 0u128;
    for (cell, &m) in list.iter().zip(masked) {
        let value = if m { filler() } else { cell.extract::<T>().map_err(Into::into)? };
        let heap = value.heap();
        if heap != 0 {
            held += heap as u128;
            let bytes = list.len() as u128 * std::mem::size_of::<T>() as u128 + held;
            volas_core::admit_bytes(list.len(), bytes, storage).map_err(pyerr)?;
        }
        out.push(value);
    }
    Ok(out)
}

/// Internal helper for `from_pandas` nullable `Int64` / `Int32` / `boolean` / `string`
/// columns: builds the typed [`Column`] with its validity bitmap directly, keeping the
/// declared dtype + `volas.NA` (even when all-NA or empty) without any public tuple channel.
fn masked_pandas_column(
    s: &Bound<'_, PyAny>,
    dtype: &Bound<'_, PyAny>,
    is_int: bool,
    is_bool: bool,
) -> PyResult<Column> {
    let mask = s.call_method0("isna")?.call_method0("to_numpy")?;
    let masked = missing_flags(&mask)?;
    admit_cells(declared_cells(s)?, LIST_SLOT, "column values")?;
    let raw = s.call_method0("tolist")?;
    let list = expect_list(&raw, "pandas column tolist()")?;
    Column::check_missing_mask(list.len(), &masked).map_err(pyerr)?;
    let dense = if is_int {
        let numpy_dtype = dtype.getattr("numpy_dtype")?;
        let is_i32 = numpy_dtype.getattr("kind")?.extract::<String>()? == "i"
            && numpy_dtype.getattr("itemsize")?.extract::<usize>()? == 4;
        if is_i32 {
            Column::i32(masked_list_items(list, &masked, || 0i32, "int32 values")?)
        } else {
            Column::i64(masked_list_items(list, &masked, || 0i64, "int64 values")?)
        }
    } else if is_bool {
        Column::bool(masked_list_items(list, &masked, || false, "bool values")?)
    } else {
        Column::str(masked_list_items(list, &masked, String::new, "str values")?)
    };
    dense.with_missing_mask(&masked).map_err(pyerr)
}

/// One pandas column -> a volas [`Column`]: UTC instants for datetimes; direct typed
/// masked construction for nullable `Int64` / `Int32` / `boolean` / `string` columns;
/// exact list lowering for `object` columns; otherwise NumPy array coercion.
fn pandas_series_to_column(
    types: &Bound<'_, PyAny>,
    s: &Bound<'_, PyAny>,
) -> PyResult<Column> {
    let dtype = s.getattr("dtype")?;
    // datetime (naive or tz-aware) -> its UTC instants as a NumPy datetime64 array in
    // the native unit; column coercion scales them to ns, checked (NumPy's own
    // `datetime64[ns]` cast would wrap an out-of-range coarse value).
    if types.call_method1("is_datetime64_any_dtype", (&dtype,))?.extract::<bool>()? {
        return pyany_to_column(&s.getattr("values")?);
    }
    // A nullable masked int / boolean / string column -> direct typed masked Column,
    // inverse of `to_pandas(dtype_backend='numpy_nullable')`.
    if types.call_method1("is_extension_array_dtype", (&dtype,))?.extract::<bool>()? {
        let is_int = types.call_method1("is_integer_dtype", (&dtype,))?.extract::<bool>()?;
        let is_bool = types.call_method1("is_bool_dtype", (&dtype,))?.extract::<bool>()?;
        let is_str = types.call_method1("is_string_dtype", (&dtype,))?.extract::<bool>()?;
        if is_int || is_bool || is_str {
            return masked_pandas_column(s, &dtype, is_int, is_bool);
        }
    }
    // A pandas `object` column of plain strings -> a `str` column (list inference rejects
    // an object column mixing strings with other values; volas has no `object` dtype).
    if dtype.getattr("kind")?.extract::<String>()? == "O" {
        admit_cells(declared_cells(s)?, LIST_SLOT, "column values")?;
        let raw = s.call_method0("tolist")?;
        let list = expect_list(&raw, "pandas object column tolist()")?;
        return list_to_column(list);
    }
    // numeric / bool / other native -> a numpy array.
    pyany_to_column(&s.call_method0("to_numpy")?)
}
