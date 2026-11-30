//! Boundary marshalling between volas columns and NumPy / pandas (export,
//! scalar boxing, the numpy-type cache, and index/label rendering).


use volas_core::ColumnView;
use std::cell::LazyCell;

use numpy::IntoPyArray;
use pyo3::exceptions::{PyIndexError, PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::GILOnceCell;
use pyo3::types::{PyDict, PyList, PySlice, PyTuple};
use volas_core::{
    datetime, Column, DataFrame, DType, Index,
    IndexKind, Scalar, Tz, Validity,
};

#[allow(unused_imports)]
use crate::*;

/// Like [`column_to_numpy`] but **consumes** the column, moving its backing buffer
/// straight into the NumPy array with no copy when the column is uniquely owned —
/// the fresh-result path (`df.exec(directive)`). A bool / int column holding a
/// missing cell, and the rarer `Str` / `Datetime` columns, take the borrowing export
/// instead, so a missing cell is exported as missing — never as its payload.
pub(crate) fn column_into_numpy<'py>(py: Python<'py>, col: Column) -> PyResult<Bound<'py, PyAny>> {
    col.into_export(crate::numpy_export::NumpyExport(py))
}

/// A column as a pandas array for `to_pandas`. With `nullable`, an int/bool
/// column becomes a pandas masked `Int64` / `Int32` / `boolean` (a faithful,
/// lossless NA round-trip); otherwise integers use the NumPy export (NA becomes
/// NaN) while bool with NA remains masked `boolean` with `pd.NA`.
pub(crate) fn column_to_pandas<'py>(
    py: Python<'py>,
    pd: &Bound<'py, PyModule>,
    col: &Column,
    nullable: bool,
) -> PyResult<Bound<'py, PyAny>> {
    // A datetime column holds UTC instants: pandas gets `datetime64[ns, UTC]` (the
    // NumPy export has no zone slot), under either backend.
    if let ColumnView::Datetime(_) = col.view() {
        return pd
            .call_method1("array", (column_to_numpy(py, col)?,))?
            .call_method1("tz_localize", (Tz::DATETIME_COLUMN.name(),));
    }
    // A bool column holding a missing cell has no NumPy form (see
    // `column_to_numpy`), so it is pandas' masked `boolean` under either backend —
    // `pd.NA`, never a truthy `nan`.
    let bool_na = matches!(col.view(), ColumnView::Bool(_, val) if val.has_nulls());
    if !nullable && !bool_na {
        return column_to_numpy(py, col);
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
        // F9b: a str column exports as the pandas string dtype under the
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
        _ => column_to_numpy(py, col),
    }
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
    let index = if idx.is_instance(&pd.getattr("RangeIndex")?)?
        && idx.getattr("start")?.extract::<i64>()? == 0
        && idx.getattr("step")?.extract::<i64>()? == 1
    {
        Index::new(None, volas_core::IndexKind::Range { start: 0, len: idx.len()? }).map_err(pyerr)?.with_name(idx_name)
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
            let masked = mask.extract::<Vec<bool>>()?;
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

pub(crate) fn column_to_numpy<'py>(py: Python<'py>, col: &Column) -> PyResult<Bound<'py, PyAny>> {
    Ok(match col.view() {
        ColumnView::F64(v) => v.to_vec().into_pyarray(py).into_any(),
        ColumnView::F32(v) => v.to_vec().into_pyarray(py).into_any(),
        // numpy int/bool cannot hold a missing value, so an int column with any NA
        // exports as float64 with NaN (pandas `Int64.to_numpy()` semantics); a
        // dense column keeps its native dtype.
        ColumnView::Bool(v, val) if !val.has_nulls() => v.to_vec().into_pyarray(py).into_any(),
        ColumnView::I64(v, val) if !val.has_nulls() => v.to_vec().into_pyarray(py).into_any(),
        ColumnView::I32(v, val) if !val.has_nulls() => v.to_vec().into_pyarray(py).into_any(),
        // A bool column with a missing cell has no NumPy form: any placeholder would
        // be read as a truth value (a `nan` is truthy, `None` falsy) — an unknown
        // signal must not act like a decided one (the rule that rejects NA masks).
        // The caller states what a missing cell means instead.
        ColumnView::Bool(..) => return Err(bool_na_err()),
        // numpy int cannot hold a missing value -> float64 with NaN (pandas
        // Int64.to_numpy() semantics); a dense column keeps its native dtype.
        ColumnView::I64(..) | ColumnView::I32(..) => {
            col.to_f64_vec().into_pyarray(py).into_any()
        }
        // String columns become NumPy object arrays (pandas `object` dtype).
        ColumnView::Str(v, val) => crate::numpy_export::string_array(py, v, val)?,
        // Datetime columns become NumPy datetime64[ns] arrays.
        ColumnView::Datetime(v) => v.to_vec().into_pyarray(py).call_method1("astype", ("datetime64[ns]",))?,
    })
}

/// The error of exporting a bool column holding a missing value without saying what
/// that cell means.
pub(crate) fn bool_na_err() -> PyErr {
    PyValueError::new_err(
        "cannot export a bool column with missing values to NumPy: NumPy has no missing \
         bool, and any placeholder would be read as True or False — pass na_value= \
         (e.g. na_value=False), dtype='float64' (missing -> NaN), or dtype='object' \
         (missing -> volas.NA)",
    )
}

/// A bool column's cells as an object array, `fill` at each missing cell.
fn bool_cells<'py>(py: Python<'py>, v: &[bool], val: &Validity, fill: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let items = (0..v.len()).map(|i| {
        if val.is_valid(i) {
            pyo3::types::PyBool::new(py, v[i]).to_owned().into_any()
        } else {
            fill.clone()
        }
    });
    let list = PyList::new(py, items)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", "object")?;
    py.import("numpy")?.call_method("array", (list,), Some(&kwargs))
}

/// Let PyList consume fallible cells directly, without an intermediate Vec of
/// Python objects. PyO3 propagates a cell error while releasing the partial list.
struct ExportCell(PyResult<Py<PyAny>>);

impl<'py> IntoPyObject<'py> for ExportCell {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        self.0.map(|cell| cell.into_bound(py))
    }
}

/// A column as a NumPy array, honoring an optional export `dtype` and `na_value`
/// (pandas `Series.to_numpy` semantics):
/// - without `na_value`, an integer `dtype` over missing values **raises** (an NA has
///   no integer representation) — otherwise the NA-model default applies (`NaN` / `NaT`);
/// - every explicit `dtype` casts valid **native** values directly, independently
///   of the default missing representation (so a large int stays exact);
/// - with `na_value`, missing cells are filled with it, and the fill
///   lands in the target representation; for the default dtype the fill lands in the NA-model array, keeping its
///   dtype (so `na_value=-1` on an int column with NA stays `float64`, like pandas).
pub(crate) fn column_to_numpy_with<'py>(
    py: Python<'py>,
    col: &Column,
    dtype: Option<&str>,
    na_value: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Some(dt) = dtype {
        return columns_to_numpy_with(py, std::slice::from_ref(col), col.len(), dt, na_value, false);
    }
    let Some(nv) = na_value.filter(|_| col.has_missing()) else {
        return column_to_numpy(py, col);
    };
    // The default NA model is independent of explicit target conversion.
    if let ColumnView::Bool(v, val) = col.view() {
        let cells = bool_cells(py, v, val, nv)?;
        return if nv.is_instance_of::<pyo3::types::PyBool>() || type_is_numpy_bool(nv) {
            cells.call_method1("astype", ("bool",))
        } else {
            Ok(cells)
        };
    }
    let base = column_to_numpy(py, col)?;
    base.set_item(na_mask(py, col), nv)?;
    Ok(base)
}

/// A prepared column retains its source representation until the common target
/// descriptor is known. A fill selects valid slots before any value conversion.
struct ExportColumn<'py> {
    values: Bound<'py, PyAny>,
    missing: Option<Bound<'py, PyAny>>,
    converted: Option<Bound<'py, PyAny>>,
    default_missing: Option<Bound<'py, PyAny>>,
}

impl<'py> ExportColumn<'py> {
    /// The kept values in the resolved target.
    fn cast(&mut self, resolved: &Bound<'py, PyAny>, kwargs: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyAny>> {
        match self.converted.take() {
            Some(converted) => Ok(converted),
            None => self.values.call_method("astype", (resolved,), Some(kwargs)),
        }
    }
}

/// Refuse a missing cell the target cannot represent when no fill replaces it.
fn admit_missing(col: &Column, target: ExportTarget, frame: bool, filled: bool, dtype: &str, missing: &dyn Fn() -> bool) -> PyResult<()> {
    if filled {
        return Ok(());
    }
    if target.has_no_na() && !(frame && matches!(col.view(), ColumnView::Datetime(_))) && missing() {
        return Err(no_na_target_err(if frame { "a frame" } else { "a column" }, dtype));
    }
    if matches!(col.view(), ColumnView::Bool(..)) && !matches!(target, ExportTarget::Float | ExportTarget::Object) && missing() {
        return Err(bool_na_err());
    }
    Ok(())
}

/// The explicit-dtype conversion owner for Frame, Series and exec. Resolve one
/// common NumPy target (including units and flexible itemsize), cast each column
/// from its own source, then fill and assemble directly into the final array.
/// Never promote source columns to a bare numeric or object matrix first.
/// A native `float64` / `datetime64[ns]` target is written by one typed pass per
/// column ([`crate::export_target`]); every other target converts through NumPy
/// under the same missing rule: `NaT` is `NaN` as a float, and a float that names
/// no instant is `NaT`.
pub(crate) fn columns_to_numpy_with<'py>(
    py: Python<'py>,
    cols: &[Column],
    height: usize,
    dtype: &str,
    na_value: Option<&Bound<'py, PyAny>>,
    frame: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let requested = np.call_method1("dtype", (dtype,))?;
    let target = ExportTarget::of(&requested)?;
    if frame && matches!(target, ExportTarget::Float | ExportTarget::Integer | ExportTarget::Bool | ExportTarget::Temporal)
        && cols.iter().any(|c| matches!(c.view(), ColumnView::Str(..)))
    {
        return Err(PyValueError::new_err(format!(
            "cannot convert a string column to {dtype}; use dtype='object' to keep strings"
        )));
    }
    let native = crate::export_target::NativeTarget::of(requested.downcast()?)
        .filter(|_| cols.iter().all(crate::export_target::reads));
    if let Some(native) = native {
        for col in cols {
            admit_missing(col, target, frame, na_value.is_some(), dtype, &|| col.has_missing())?;
        }
        let output = crate::export_target::export(py, native, cols, height, frame)?;
        if let Some(fill) = na_value {
            for (j, col) in cols.iter().enumerate().filter(|(_, col)| col.has_missing()) {
                let destination = if frame { output.get_item((PySlice::full(py), j))? } else { output.clone() };
                destination.set_item(na_mask(py, col), fill)?;
            }
        }
        return Ok(output);
    }
    let mut prepared = Vec::with_capacity(cols.len());
    for col in cols {
        let missing = LazyCell::new(|| col.has_missing());
        admit_missing(col, target, frame, na_value.is_some(), dtype, &|| *missing)?;
        // Native floats and datetimes already carry their default NA in-band.
        // Mask only when a fill or a different missing representation needs it.
        let separate_missing = na_value.is_some()
            || (target != ExportTarget::Object && (matches!(col.view(), ColumnView::I64(..) | ColumnView::I32(..) | ColumnView::Bool(..) | ColumnView::Str(..))
                || (target == ExportTarget::Float && matches!(col.view(), ColumnView::Datetime(_)))));
        let mask = (separate_missing && *missing).then(|| na_mask(py, col));
        // Object cells are Python objects: build only the slots that survive. A
        // masked slot receives the fill, so its cell is never created.
        let selected = target == ExportTarget::Object && mask.is_some();
        let values = if target == ExportTarget::Object {
            let cell = |i| ExportCell(scalar_to_py(py, col, i));
            let cells = if selected {
                let kept: Vec<usize> = (0..col.len()).filter(|&i| col.is_valid(i)).collect();
                PyList::new(py, kept.into_iter().map(cell))?
            } else {
                PyList::new(py, (0..col.len()).map(cell))?
            };
            let kwargs = PyDict::new(py);
            kwargs.set_item("dtype", &requested)?;
            np.call_method("array", (cells,), Some(&kwargs))?
        } else {
            let values = column_values_native(py, col)?;
            // A float that names no instant reaches NumPy as NaN, which it casts
            // to NaT: an infinity is never held at a range bound. The cells are
            // read, not the missing fact: a conversion teaches the buffer nothing.
            let unbounded = target == ExportTarget::Temporal && match col.view() {
                ColumnView::F64(v) => v.known_has_nonfinite() != Some(false) && v.iter().any(|x| x.is_infinite()),
                ColumnView::F32(v) => v.known_has_nonfinite() != Some(false) && v.iter().any(|x| x.is_infinite()),
                _ => false,
            };
            if unbounded {
                values.set_item(np.call_method1("isinf", (&values,))?, f64::NAN)?;
            }
            values
        };
        let default_missing = if na_value.is_none() && mask.is_some() {
            // Convert only the chosen missing representation, never valid values
            // through the default whole-column export (not even for text/time).
            Some(if matches!(col.view(), ColumnView::Str(..)) {
                let kwargs = PyDict::new(py);
                kwargs.set_item("dtype", "object")?;
                np.call_method("array", (PyList::new(py, [py.None()])?,), Some(&kwargs))?
            } else {
                vec![f64::NAN].into_pyarray(py).into_any()
            })
        } else {
            None
        };
        let values = match &mask {
            Some(mask) if !selected => values.get_item(mask.call_method0("__invert__")?)?,
            _ => values,
        };
        prepared.push(ExportColumn { values, missing: mask, converted: None, default_missing });
    }
    // A fully specified descriptor already is the common target. Promotion
    // would normalize explicit byte order (notably unit datetime / timedelta).
    let infer = requested.getattr("itemsize")?.extract::<usize>()? == 0
        || (target == ExportTarget::Temporal
            && np.call_method1("datetime_data", (&requested,))?.get_item(0)?.extract::<String>()? == "generic");
    let resolved = if infer && !prepared.is_empty() {
        let descriptors = PyList::empty(py);
        for column in &mut prepared {
            // Empty native arrays resolve units / itemsize without converting
            // data twice. Object -> unsized text or generic time needs valid values
            // to resolve width / units; retain that conversion for the final write.
            let value_dependent = matches!(target, ExportTarget::UnsizedText | ExportTarget::Temporal)
                && column.values.getattr("dtype")?.getattr("kind")?.extract::<String>()? == "O";
            let probe = if value_dependent {
                column.values.clone()
            } else {
                column.values.get_item(PySlice::new(py, 0, 0, 1))?
            };
            let converted = probe.call_method1("astype", (&requested,))?;
            descriptors.append(converted.getattr("dtype")?)?;
            if value_dependent {
                column.converted = Some(converted);
            }
        }
        if target == ExportTarget::UnsizedText && prepared.iter().any(|c| c.missing.is_some()) {
            if let Some(nv) = na_value {
                let kwargs = PyDict::new(py);
                kwargs.set_item("dtype", &requested)?;
                descriptors.append(np.call_method("asarray", (nv,), Some(&kwargs))?.getattr("dtype")?)?;
            } else {
                for column in &prepared {
                    if let Some(holes) = &column.default_missing {
                        descriptors.append(holes.call_method1("astype", (&requested,))?.getattr("dtype")?)?;
                    }
                }
            }
        }
        np.call_method1("result_type", PyTuple::new(py, descriptors.iter())?)?
    } else {
        requested
    };
    let cast_kwargs = PyDict::new(py);
    cast_kwargs.set_item("copy", false)?;
    if !frame && prepared[0].missing.is_none() {
        // A complete 1-D result already is the output; avoid allocating and
        // copying it again merely to assemble a single column.
        return prepared.remove(0).cast(&resolved, &cast_kwargs);
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", &resolved)?;
    let shape = if frame { vec![height, cols.len()] } else { vec![height] };
    // NumPy expands subarray target dimensions itself; retain that descriptor.
    let output = np.call_method("empty", (PyTuple::new(py, shape)?,), Some(&kwargs))?;
    for (j, mut column) in prepared.into_iter().enumerate() {
        let destination = if frame {
            output.get_item((PySlice::new(py, 0, height as isize, 1), j))?
        } else {
            output.clone()
        };
        let converted = column.cast(&resolved, &cast_kwargs)?;
        if let Some(mask) = column.missing {
            destination.set_item(mask.call_method0("__invert__")?, converted)?;
            let fill = match na_value {
                Some(nv) => nv.clone(),
                None => column.default_missing.unwrap().call_method1("astype", (&resolved,))?,
            };
            destination.set_item(mask, fill)?;
        } else {
            destination.set_item(PySlice::new(py, 0, height as isize, 1), converted)?;
        }
    }
    Ok(output)
}

/// Whether `v` is a NumPy bool scalar (`numpy.bool_`).
fn type_is_numpy_bool(v: &Bound<'_, PyAny>) -> bool {
    v.get_type().name().is_ok_and(|n| n.to_str().is_ok_and(|n| n == "bool" || n == "bool_"))
}

/// The boolean NA mask of a column (`True` exactly at the missing cells).
pub(crate) fn na_mask<'py>(py: Python<'py>, col: &Column) -> Bound<'py, PyAny> {
    (0..col.len()).map(|i| !col.is_valid(i)).collect::<Vec<bool>>().into_pyarray(py).into_any()
}

/// The column values as a **native-dtype** NumPy array with no NA collapse (int stays
/// int, datetime stays `datetime64`) — the base for every explicit cast. Missing
/// payloads are unspecified; the owner separates them when representation changes.
fn column_values_native<'py>(py: Python<'py>, col: &Column) -> PyResult<Bound<'py, PyAny>> {
    Ok(match col.view() {
        ColumnView::F64(v) => v.to_vec().into_pyarray(py).into_any(),
        ColumnView::F32(v) => v.to_vec().into_pyarray(py).into_any(),
        ColumnView::I64(v, _) => v.to_vec().into_pyarray(py).into_any(),
        ColumnView::I32(v, _) => v.to_vec().into_pyarray(py).into_any(),
        ColumnView::Bool(v, _) => v.to_vec().into_pyarray(py).into_any(),
        // Variable-width string storage has an object representation; validity
        // is kept separately, so missing payloads never influence a conversion.
        ColumnView::Str(v, _) => {
            let kwargs = PyDict::new(py);
            kwargs.set_item("dtype", "object")?;
            let values = PyList::new(py, (0..v.len()).map(|i| v.get(i)))?;
            py.import("numpy")?.call_method("array", (values,), Some(&kwargs))?
        }
        ColumnView::Datetime(v) => {
            v.to_vec().into_pyarray(py).call_method1("astype", ("datetime64[ns]",))?
        }
    })
}

/// The error for an NA-holding export into a dtype that cannot represent NA.
pub(crate) fn no_na_target_err(what: &str, dtype: &str) -> PyErr {
    PyValueError::new_err(format!(
        "cannot convert {what} with missing values to NumPy dtype '{dtype}' (an NA has \
         no integer or boolean representation) — pass na_value=, or use a float dtype"
    ))
}

/// The i-th element of a column as a Python scalar.
pub(crate) fn scalar_to_py(py: Python<'_>, col: &Column, i: usize) -> PyResult<Py<PyAny>> {
    Ok(match col.view() {
        ColumnView::F64(v) => v[i].into_pyobject(py).unwrap().into_any().unbind(),
        ColumnView::F32(v) => (v[i] as f64).into_pyobject(py).unwrap().into_any().unbind(),
        // an int/bool missing cell is the volas.NA symbol (pandas tolist semantics)
        ColumnView::I64(v, val) if val.is_valid(i) => v[i].into_pyobject(py).unwrap().into_any().unbind(),
        ColumnView::I32(v, val) if val.is_valid(i) => (v[i] as i64).into_pyobject(py).unwrap().into_any().unbind(),
        ColumnView::Bool(v, val) if val.is_valid(i) => {
            v[i].into_pyobject(py).unwrap().to_owned().into_any().unbind()
        }
        ColumnView::Str(v, val) if val.is_valid(i) => v.get(i).into_pyobject(py).unwrap().into_any().unbind(),
        ColumnView::I64(..) | ColumnView::I32(..) | ColumnView::Bool(..) | ColumnView::Str(..) => na(py),
        // O1 (-> B): a datetime cell is a volas.Timestamp (matching the index-label
        // scalar type and pandas); a NaT cell is volas.NA (the unified missing
        // singleton). A column holds UTC instants, so the cell is UTC-aware.
        ColumnView::Datetime(v) if v[i] == i64::MIN => na(py),
        ColumnView::Datetime(v) => return Py::new(py, PyTimestamp { ns: v[i], tz: Tz::DATETIME_COLUMN })
            .map(|v| v.into_any()),
    })
}

/// Cached numpy scalar **type** objects (`np.float64` etc.), so a boundary box is
/// a single call rather than a re-import + attribute lookup per value. Holds only
/// the numeric types that need boxing; `bool` / `str` / `datetime` are handled
/// directly. Indexed by [`DType`] for `O(1)` lookup.
pub(crate) struct NumpyTypes {
    float64: Py<PyAny>,
    float32: Py<PyAny>,
    int64: Py<PyAny>,
    int32: Py<PyAny>,
    bool_: Py<PyAny>,
}
pub(crate) static NUMPY_TYPES: GILOnceCell<NumpyTypes> = GILOnceCell::new();
pub(crate) fn numpy_types(py: Python<'_>) -> PyResult<&'static NumpyTypes> {
    NUMPY_TYPES.get_or_try_init(py, || {
        let np = py.import("numpy")?;
        let ty = |n: &str| np.getattr(n).map(Bound::unbind);
        Ok(NumpyTypes {
            float64: ty("float64")?,
            float32: ty("float32")?,
            int64: ty("int64")?,
            int32: ty("int32")?,
            bool_: ty("bool_")?,
        })
    })
}

/// Box `value` as the numpy scalar `dtype` (the external-boundary representation,
/// e.g. `np.float64(0.0)`); the call narrows it to the target type. Non-numeric
/// dtypes never reach here.
pub(crate) fn numpy_scalar(py: Python<'_>, dtype: DType, value: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let t = numpy_types(py)?;
    let ty = match dtype {
        DType::F64 => &t.float64,
        DType::F32 => &t.float32,
        DType::I64 => &t.int64,
        DType::I32 => &t.int32,
        DType::Bool => &t.bool_,
        _ => return Ok(value.clone().unbind()), // not a numpy-numeric dtype
    };
    ty.bind(py).call1((value,)).map(Bound::unbind)
}

/// A boxed scalar as its numpy type (`np.float64` / `np.float32` / `np.int64` /
/// `np.int32` / `np.bool_`).
pub(crate) fn np_f64(py: Python<'_>, x: f64) -> PyResult<Py<PyAny>> {
    numpy_scalar(py, DType::F64, &x.into_pyobject(py).unwrap())
}
pub(crate) fn np_f32(py: Python<'_>, x: f32) -> PyResult<Py<PyAny>> {
    numpy_scalar(py, DType::F32, &x.into_pyobject(py).unwrap())
}
pub(crate) fn np_i64(py: Python<'_>, x: i64) -> PyResult<Py<PyAny>> {
    numpy_scalar(py, DType::I64, &x.into_pyobject(py).unwrap())
}
pub(crate) fn np_i32(py: Python<'_>, x: i32) -> PyResult<Py<PyAny>> {
    numpy_scalar(py, DType::I32, &x.into_pyobject(py).unwrap())
}
pub(crate) fn np_bool(py: Python<'_>, b: bool) -> PyResult<Py<PyAny>> {
    numpy_scalar(py, DType::Bool, &b.into_pyobject(py).unwrap().to_owned())
}

/// Element `i` as a **numpy** scalar (pandas' direct `s[i]` / `iloc` / `at`
/// semantics), matching the column dtype. Bulk paths (`to_list`, iteration) use
/// [`scalar_to_py`] instead, which yields native Python scalars like pandas.
pub(crate) fn np_scalar_to_py(py: Python<'_>, col: &Column, i: usize) -> PyResult<Py<PyAny>> {
    match col.view() {
        // a float carries missing in-band as NaN -> np.float64(nan), like pandas.
        ColumnView::F64(v) => np_f64(py, v[i]),
        ColumnView::F32(v) => np_f32(py, v[i]),
        // an int/bool missing cell surfaces as the volas.NA symbol.
        ColumnView::I64(v, val) => if val.is_valid(i) { np_i64(py, v[i]) } else { Ok(na(py)) },
        ColumnView::I32(v, val) => if val.is_valid(i) { np_i32(py, v[i]) } else { Ok(na(py)) },
        ColumnView::Bool(v, val) => if val.is_valid(i) { np_bool(py, v[i]) } else { Ok(na(py)) },
        // str -> Python str; datetime -> np.datetime64 (already numpy) — as scalar_to_py.
        ColumnView::Str(_, _) | ColumnView::Datetime(_) => scalar_to_py(py, col, i),
    }
}

/// Box a [`Scalar`] reduction result as its matching numpy scalar (the external
/// representation of `sum` / `min` / … — pandas returns `np.int64` / `np.float64`
/// / `np.bool_`).
pub(crate) fn scalar_to_numpy(py: Python<'_>, s: Scalar) -> PyResult<Py<PyAny>> {
    match s {
        Scalar::F64(x) => np_f64(py, x),
        Scalar::F32(x) => np_f32(py, x),
        Scalar::I64(x) => np_i64(py, x),
        Scalar::I32(x) => np_i32(py, x),
        Scalar::Bool(b) => np_bool(py, b),
    }
}

/// The min/max **value** at `want_max`, typed by dtype: numeric/bool reduce to a
/// numpy scalar (native and exact — an i64 extreme survives past 2^53), `str` to
/// a Python `str`, `datetime` to `np.datetime64`. Order-based selection, so it
/// never routes str/datetime through the f64 funnel (which would collapse them).
/// An all-NA str/datetime column yields `volas.NA`; numeric yields `np.float64`
/// NaN (the existing [`Column::extreme`] behaviour). Backs `Series.min`/`max`.
pub(crate) fn extreme_value(py: Python<'_>, col: &Column, want_max: bool) -> PyResult<Py<PyAny>> {
    match col.view() {
        ColumnView::Str(..) | ColumnView::Datetime(..) => match col.arg_extreme(want_max) {
            Some(i) => scalar_to_py(py, col, i),
            None => Ok(na(py)),
        },
        _ => scalar_to_numpy(py, col.extreme(want_max)),
    }
}

/// Render an index label at position `i` as a **typed** Python object: a
/// [`Timestamp`](PyTimestamp) for a DatetimeIndex (carrying the frame tz, so
/// `df.loc[row.name]` round-trips on the absolute instant), else the int / str
/// label. Display layers render the readable string form separately.
pub(crate) fn label_to_py(py: Python<'_>, index: &Index, i: usize) -> PyResult<Py<PyAny>> {
    Ok(match index.kind() {
        IndexKind::Datetime(v, tz) => return Py::new(py, PyTimestamp { ns: v[i], tz: tz.clone() })
            .map(|v| v.into_any()),
        IndexKind::Int64(v) => v[i].into_pyobject(py).unwrap().into_any().unbind(),
        IndexKind::Range { start, .. } => (start + i as i64).into_pyobject(py).unwrap().into_any().unbind(),
        IndexKind::Str(v) => v.get(i).into_pyobject(py).unwrap().into_any().unbind(),
    })
}

/// The zone a Python timestamp is written in.
pub(crate) enum Zone {
    /// An instant: an aware `Timestamp` / `datetime`, an offset-carrying string.
    Aware(Tz),
    /// A wall clock with no zone: a naive `Timestamp` / `datetime` / string.
    Naive,
    /// No zone either way — a raw epoch-ns count: an integer or a NumPy `datetime64`
    /// (the form a frame exports its instants in), read in the frame's own zone.
    Unzoned,
}

/// The zone `key` (a timestamp as `parse_ts_in_tz` accepts it) is written in.
pub(crate) fn timestamp_zone(key: &Bound<'_, PyAny>) -> PyResult<Zone> {
    if let Ok(ts) = key.extract::<PyRef<PyTimestamp>>() {
        return Ok(if ts.tz.is_aware() { Zone::Aware(ts.tz.clone()) } else { Zone::Naive });
    }
    if let Ok(s) = key.extract::<String>() {
        return match datetime::offset_suffix_secs(&s) {
            Some(offset) => Ok(Zone::Aware(Tz::fixed(offset).map_err(pyerr)?)),
            None => Ok(Zone::Naive),
        };
    }
    if key.is_instance_of::<pyo3::types::PyDateTime>() {
        let off = key.call_method0("utcoffset")?;
        if !off.is_none() {
            return Ok(Zone::Aware(crate::scalar::zone_of(key)?));
        }
        return Ok(Zone::Naive);
    }
    if key.extract::<i64>().is_ok() || crate::coerce::numpy_time_value(key, "M").is_some() {
        return Ok(Zone::Unzoned);
    }
    Ok(Zone::Naive)
}

/// The zone row labels given as `index=` are written in: the zone of a pandas
/// `DatetimeIndex`, or the one zone every aware `Timestamp` / `datetime` among them
/// carries (a frame's own aware `.index`); `None` for wall clocks and raw values.
/// Aware and naive timestamps, or two zones, in one index raise.
pub(crate) fn labels_zone(labels: &Bound<'_, PyAny>) -> PyResult<Option<Tz>> {
    if let Ok(tz) = labels.getattr("tz") {
        if !tz.is_none() {
            return Ok(Some(crate::scalar::tz_from_py(&tz)?));
        }
        return Ok(None);
    }
    let raw = labels.getattr("dtype").and_then(|d| d.getattr("kind")).is_ok_and(|k| !k.eq("O").unwrap_or(false));
    let Ok(items) = labels.try_iter() else { return Ok(None) };
    if raw || labels.is_instance_of::<pyo3::types::PyString>() {
        return Ok(None);
    }
    let mut seen: Option<Option<Tz>> = None;
    for item in items {
        let item = item?;
        let timestamp = item.extract::<PyRef<PyTimestamp>>().is_ok() || item.is_instance_of::<pyo3::types::PyDateTime>();
        if !timestamp {
            continue;
        }
        let zone = match timestamp_zone(&item)? {
            Zone::Aware(tz) => Some(tz),
            _ => None,
        };
        match &seen {
            None => seen = Some(zone),
            Some(first) if *first == zone => {}
            Some(first) => {
                return Err(PyValueError::new_err(match (first, zone) {
                    (Some(a), Some(b)) => format!(
                        "cannot use timestamps in two zones ({} and {}) as one index — \
                         tz_convert them to one zone first",
                        a.name(),
                        b.name()
                    ),
                    _ => "cannot use tz-aware and tz-naive timestamps as one index — \
                          tz_localize the naive ones first"
                        .to_string(),
                }))
            }
        }
    }
    Ok(seen.flatten())
}

/// Parse a Python timestamp to UTC epoch-ns, interpreting a **naive** string in
/// `tz`. A [`PyTimestamp`] carries its own tz and resolves to an absolute instant
/// (so it matches across zones); an offset-aware string is already absolute; an
/// integer is epoch-ns.
pub(crate) fn parse_ts_in_tz(key: &Bound<'_, PyAny>, tz: &Tz) -> PyResult<i64> {
    // None is not a constructable instant: volas has no NaT scalar — a missing
    // instant is volas.NA (decision 2 / D2). A clean ValueError, never a label
    // KeyError (F16).
    if key.is_none() {
        return Err(PyValueError::new_err(
            "None is not a valid timestamp; a missing instant is volas.NA",
        ));
    }
    if let Ok(ts) = key.extract::<PyRef<PyTimestamp>>() {
        return Ok(ts.ns);
    }
    if let Ok(s) = key.extract::<String>() {
        // Text names no instant when it is not a datetime or names a wall clock `tz`
        // skips (a DST gap) or repeats (a fold): a ValueError saying which, with the
        // zone (pandas' NonExistentTimeError / AmbiguousTimeError are ValueErrors); an
        // instant outside the datetime64[ns] range is an OverflowError. A row-label
        // lookup turns the first into a missing label ([`parse_label_in_tz`]).
        return datetime::parse_ns_in_tz(&s, tz).map_err(pyerr);
    }
    // A stdlib `datetime.datetime` / `datetime.date` — and their subclasses,
    // notably `pd.Timestamp` and `pd.NaT` (F15/F23): read from its components
    // (exact to the nanosecond, any second-precision offset) — an aware value at
    // its own offset, a naive one as a wall clock in `tz`. `pd.NaT` has no
    // components -> a clean ValueError (decision 2), not a label KeyError.
    if key.is_instance_of::<pyo3::types::PyDate>() {
        return crate::scalar::datetime_instant(key, tz);
    }
    if let Ok(i) = key.extract::<i64>() {
        // i64::MIN is the NaT sentinel (D2): a missing instant is volas.NA, not a
        // constructable timestamp. Reject it here — the single chokepoint for
        // Timestamp(...), datetime cell writes and datetime label lookups — so a
        // raw NaT can never become a civil timestamp (which would render "NaT"
        // yet expose a real 1677 .year, an internal inconsistency).
        if i == datetime::NAT {
            return Err(PyValueError::new_err(
                "NaT (i64::MIN) is not a valid timestamp; a missing instant is volas.NA",
            ));
        }
        return Ok(i);
    }
    // A numpy datetime64 scalar (any unit): its native-unit value scaled by the core
    // unit owner (checked; NumPy's own ns cast would wrap). This lets a Timestamp cell
    // compare against `np.datetime64(...)` and lets `df.loc[np.datetime64(...)]`
    // resolve — the same instant, just spelled in numpy's vocabulary. Non-datetime
    // numpy scalars fall through to the error.
    if let Some(value) = crate::coerce::numpy_time_value(key, "M") {
        let (unit, count, raw) = value?;
        if raw == datetime::NAT {
            return Err(PyValueError::new_err(
                "NaT (i64::MIN) is not a valid timestamp; a missing instant is volas.NA",
            ));
        }
        return datetime::datetime64_to_ns(raw, &unit, count).map_err(pyerr);
    }
    Err(PyTypeError::new_err(format!(
        "cannot convert {} to a timestamp: expected a datetime string, a datetime, an \
         integer (epoch ns) or a numpy datetime64",
        key.get_type().name()?
    )))
}

/// A row label of a datetime index in `tz` (an integer index reads `Tz::Naive`): the
/// instant [`parse_ts_in_tz`] builds, except that a key which names no instant — text
/// that is not a datetime or names a DST gap / fold wall clock, or a value of no
/// timestamp type — is a missing label: a KeyError carrying the reason, as pandas'
/// `.loc` raises KeyError for it. `None`, NaT and an out-of-range instant keep their
/// ValueError / OverflowError.
pub(crate) fn parse_label_in_tz(key: &Bound<'_, PyAny>, tz: &Tz) -> PyResult<i64> {
    parse_ts_in_tz(key, tz).map_err(|e| {
        let py = key.py();
        let text = key.is_instance_of::<pyo3::types::PyString>();
        if (text && e.is_instance_of::<PyValueError>(py)) || e.is_instance_of::<PyTypeError>(py) {
            let label = key.repr().map_or_else(|_| "?".to_string(), |r| r.to_string());
            PyKeyError::new_err(format!("invalid datetime label {label}: {}", e.value(py)))
        } else {
            e
        }
    })
}

/// The `.index` row labels as a NumPy array. A DatetimeIndex exports its **UTC**
/// instants as `datetime64[ns]` (NumPy has no zone slot, the rule for datetime data
/// at the NumPy boundary; such a label read back is the same instant, see
/// [`Zone::Unzoned`]); a string index becomes an object array.
pub(crate) fn index_values<'py>(py: Python<'py>, index: &Index) -> PyResult<Bound<'py, PyAny>> {
    match index.kind() {
        IndexKind::Datetime(v, _) => {
            let arr = v.clone().into_pyarray(py);
            Ok(arr.call_method1("astype", ("datetime64[ns]",))?)
        }
        IndexKind::Int64(v) => Ok(v.clone().into_pyarray(py).into_any()),
        IndexKind::Range { start, len } => Ok((0..*len)
            .map(|i| *start + i as i64)
            .collect::<Vec<_>>()
            .into_pyarray(py)
            .into_any()),
        IndexKind::Str(v) => {
            let list = PyList::new(py, v.as_slice())?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("dtype", "object")?;
            Ok(py
                .import("numpy")?
                .call_method("array", (list,), Some(&kwargs))?)
        }
    }
}

/// The `[start, end)` row window of pandas `head` / `tail` over `len` rows.
/// `n` follows Python slicing (pandas-identical): `head(n)` is `iloc[:n]` — a
/// negative `n` drops the last `-n` rows — and `tail(n)` is `iloc[-n:]` — a
/// negative `n` drops the first `-n` rows. So `head(-1)` is "all but the last
/// row" and `tail(-1)` is "all but the first"; past-the-length values clamp.
pub(crate) fn head_tail_window(n: isize, len: usize, is_head: bool) -> (usize, usize) {
    let l = len as isize;
    if is_head {
        let end = if n >= 0 { n.min(l) } else { (l + n).max(0) };
        (0, end as usize)
    } else {
        let start = if n >= 0 { (l - n).max(0) } else { (-n).min(l) };
        (start as usize, len)
    }
}

/// Resolve a possibly-negative index to `[0, len)`.
pub(crate) fn norm_idx(i: isize, len: usize) -> PyResult<usize> {
    let n = len as isize;
    let i = if i < 0 { i + n } else { i };
    if i < 0 || i >= n {
        Err(PyIndexError::new_err("index out of range"))
    } else {
        Ok(i as usize)
    }
}

/// A `round` place count: any Python `int`, as Python's `round` takes one. Past ±400
/// places every float result has saturated (the value itself, or a signed 0), so a count
/// beyond `i32` is clamped to it; a non-integer is a `TypeError`.
#[derive(Clone, Copy)]
pub(crate) struct DecimalPlaces(pub(crate) i32);

impl<'py> FromPyObject<'py> for DecimalPlaces {
    fn extract_bound(ob: &Bound<'py, PyAny>) -> PyResult<Self> {
        if !ob.is_instance_of::<pyo3::types::PyInt>() {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "decimals must be an integer, got {}",
                ob.get_type().name()?
            )));
        }
        Ok(DecimalPlaces(match ob.extract::<i64>() {
            Ok(k) => k.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            Err(_) if ob.gt(0)? => i32::MAX,
            Err(_) => i32::MIN,
        }))
    }
}
