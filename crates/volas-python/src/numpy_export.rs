//! Column-to-NumPy export: consuming and borrowing export, explicit dtype /
//! `na_value` conversion, and NumPy array protocol helpers.

use std::cell::LazyCell;

use numpy::datetime::{units::Nanoseconds, Datetime};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySlice, PyTuple};
use volas_core::{Buffer, Column, ColumnExport, ColumnView, StrBuffer, Validity};

use crate::export_target::flexible::{self, Route};
use crate::numpy_array::{from_vec, object_1d};
use crate::{is_bool_scalar, pyerr, scalar_to_py, ExportTarget};

type Instant = Datetime<Nanoseconds>;

/// Like [`column_to_numpy`] but **consumes** the column, moving its backing buffer
/// straight into the NumPy array with no copy when the column is uniquely owned —
/// the fresh-result path (`df.exec(directive)`). A bool / int column holding a
/// missing cell, and the rarer `Str` / `Datetime` columns, take the borrowing export
/// instead, so a missing cell is exported as missing — never as its payload.
pub(crate) fn column_into_numpy<'py>(py: Python<'py>, col: Column, name: &str) -> PyResult<Bound<'py, PyAny>> {
    col.into_export(NumpyExport(py, name))
}

pub(crate) fn column_to_numpy<'py>(py: Python<'py>, col: &Column, name: Option<&str>) -> PyResult<Bound<'py, PyAny>> {
    Ok(match col.view() {
        ColumnView::F64(v) => from_vec(py, v.to_vec())?.into_any(),
        ColumnView::F32(v) => from_vec(py, v.to_vec())?.into_any(),
        // numpy int/bool cannot hold a missing value, so an int column with any NA
        // exports as float64 with NaN (pandas `Int64.to_numpy()` semantics); a
        // dense column keeps its native dtype.
        ColumnView::Bool(v, val) if !val.has_nulls() => from_vec(py, v.to_vec())?.into_any(),
        ColumnView::I64(v, val) if !val.has_nulls() => from_vec(py, v.to_vec())?.into_any(),
        ColumnView::I32(v, val) if !val.has_nulls() => from_vec(py, v.to_vec())?.into_any(),
        // A bool column with a missing cell has no NumPy form: any placeholder would
        // be read as a truth value (a `nan` is truthy, `None` falsy) — an unknown
        // signal must not act like a decided one (the rule that rejects NA masks).
        // The caller states what a missing cell means instead.
        ColumnView::Bool(..) => return Err(bool_na_err()),
        // numpy int cannot hold a missing value -> float64 with NaN (pandas
        // Int64.to_numpy() semantics); a dense column keeps its native dtype.
        ColumnView::I64(v, val) => {
            from_vec(py, Column::export_i64_as_f64(v, val, name).map_err(pyerr)?)?.into_any()
        }
        ColumnView::I32(..) => {
            from_vec(py, col.to_f64_vec().map_err(pyerr)?)?.into_any()
        }
        // String columns become NumPy object arrays (pandas `object` dtype).
        ColumnView::Str(v, val) => string_array(py, v, val)?,
        // Datetime columns become NumPy datetime64[ns] arrays.
        ColumnView::Datetime(v) => from_vec(py, v.to_vec())?.call_method1("astype", ("datetime64[ns]",))?,
    })
}

/// The error of exporting a bool column holding a missing value without saying what
/// that cell means.
fn bool_na_err() -> PyErr {
    PyValueError::new_err(
        "cannot export a bool column with missing values to NumPy: NumPy has no missing \
         bool, and any placeholder would be read as True or False — pass na_value= \
         (e.g. na_value=False), dtype='float64' (missing -> NaN), or dtype='object' \
         (missing -> volas.NA)",
    )
}

/// The boolean NA mask of a column (`True` exactly at the missing cells).
fn na_mask<'py>(py: Python<'py>, col: &Column) -> PyResult<Bound<'py, PyAny>> {
    Ok(from_vec(py, col.validity_mask(false))?.into_any())
}

/// The error for an NA-holding export into a dtype that cannot represent NA.
fn no_na_target_err(what: &str, dtype: &str) -> PyErr {
    PyValueError::new_err(format!(
        "cannot convert {what} with missing values to NumPy dtype '{dtype}' (an NA has \
         no integer or boolean representation) — pass na_value=, or use a float dtype"
    ))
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

/// Box the chosen cells directly into a NumPy-owned object array.
fn object_cells<'py>(
    py: Python<'py>,
    col: &Column,
    mut rows: impl ExactSizeIterator<Item = usize>,
) -> PyResult<Bound<'py, PyAny>> {
    let len = rows.len();
    let array = object_1d(py, len, |_| {
        let row = rows.next().expect("object export row count");
        scalar_to_py(py, col, row)
    })?;
    Ok(array.into_any())
}

/// Fill NumPy holes, preserving a Timestamp's UTC nanoseconds for datetime64.
pub(crate) fn set_numpy_missing<'py>(
    destination: &Bound<'py, PyAny>,
    mask: &Bound<'py, PyAny>,
    value: &Bound<'py, PyAny>,
) -> PyResult<()> {
    if let Some(stamp) = crate::borrowed::<crate::PyTimestamp>(value)? {
        if crate::array_like::dtype_kind(destination)? == Some(crate::array_like::NumpyKind::Instant) {
            let py = destination.py();
            let scalar = py.import("numpy")?.call_method1("datetime64", (stamp.ns, "ns"))?;
            return destination.set_item(mask, scalar);
        }
    }
    destination.set_item(mask, value)
}

/// The rows a route converts: every row, or only the present rows of a masked
/// column, counted before any cell is read.
struct KeptRows<'a> {
    col: &'a Column,
    masked: bool,
    next: usize,
    left: usize,
}

impl<'a> KeptRows<'a> {
    fn new(col: &'a Column, route: Route) -> Self {
        Self { col, masked: route.masked, next: 0, left: route.kept }
    }
}

impl Iterator for KeptRows<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.left == 0 {
            return None;
        }
        while self.masked && !self.col.is_valid(self.next) {
            self.next += 1;
        }
        let row = self.next;
        self.next += 1;
        self.left -= 1;
        Some(row)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }
}

impl ExactSizeIterator for KeptRows<'_> {}

/// The cells of `rows`, each mapped by `cell`, in one exactly sized vector.
fn kept<T: Copy, U>(values: &[T], rows: KeptRows<'_>, cell: impl Fn(T) -> U) -> Vec<U> {
    let mut out = Vec::with_capacity(rows.len());
    out.extend(rows.map(|row| cell(values[row])));
    out
}

/// The cells a route converts, built directly in the source representation
/// the resolution read ([`flexible::source_dtype`]) with no NA collapse (int
/// stays int, datetime stays `datetime64[ns]`): the base for every explicit
/// cast. A masked column keeps only its present cells, so missing payloads
/// never reach a conversion.
fn column_values<'py>(py: Python<'py>, col: &Column, route: Route, target: ExportTarget) -> PyResult<Bound<'py, PyAny>> {
    let rows = KeptRows::new(col, route);
    // Object cells are Python objects: build only the slots that survive. A
    // masked slot receives the fill, so its cell is never created.
    if target == ExportTarget::Object {
        return object_cells(py, col, rows);
    }
    let values = match col.view() {
        ColumnView::F64(v) => from_vec(py, kept(v, rows, |x| x))?.into_any(),
        ColumnView::F32(v) => from_vec(py, kept(v, rows, |x| x))?.into_any(),
        ColumnView::I64(v, _) => from_vec(py, kept(v, rows, |x| x))?.into_any(),
        ColumnView::I32(v, _) => from_vec(py, kept(v, rows, |x| x))?.into_any(),
        ColumnView::Bool(v, _) => from_vec(py, kept(v, rows, |x| x))?.into_any(),
        // Variable-width text converts from its Python objects.
        ColumnView::Str(..) => object_cells(py, col, rows)?,
        ColumnView::Datetime(v) => from_vec(py, kept(v, rows, Instant::from))?.into_any(),
    };
    if route.unbounded {
        // A float that names no instant reaches NumPy as NaN, which it casts
        // to NaT: an infinity is never held at a range bound.
        let infinite = py.import("numpy")?.call_method1("isinf", (&values,))?;
        values.set_item(infinite, f64::NAN)?;
    }
    Ok(values)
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
    name: Option<&str>,
    dtype: Option<&Bound<'py, PyAny>>,
    na_value: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Some(dt) = dtype {
        return columns_to_numpy_with(py, std::slice::from_ref(col), col.len(), dt, na_value, false);
    }
    let Some(nv) = na_value.filter(|_| col.has_missing()) else {
        return column_to_numpy(py, col, name);
    };
    // The default NA model is independent of explicit target conversion.
    if let ColumnView::Bool(v, val) = col.view() {
        let cells = bool_cells(py, v, val, nv)?;
        return if is_bool_scalar(nv) {
            cells.call_method1("astype", ("bool",))
        } else {
            Ok(cells)
        };
    }
    let base = column_to_numpy(py, col, name)?;
    set_numpy_missing(&base, &na_mask(py, col)?.into_any(), nv)?;
    Ok(base)
}

/// Refuse a missing cell the target cannot represent when no fill replaces it.
fn admit_missing(col: &Column, target: ExportTarget, frame: bool, filled: bool, dtype: &Bound<'_, PyAny>, missing: &dyn Fn() -> bool) -> PyResult<()> {
    if filled {
        return Ok(());
    }
    if target.has_no_na() && !(frame && matches!(col.view(), ColumnView::Datetime(_))) && missing() {
        return Err(no_na_target_err(if frame { "a frame" } else { "a column" }, &dtype.to_string()));
    }
    if matches!(col.view(), ColumnView::Bool(..)) && !matches!(target, ExportTarget::Float | ExportTarget::Object) && missing() {
        return Err(bool_na_err());
    }
    Ok(())
}

/// The explicit-dtype conversion owner for Frame, Series and exec. Resolve one
/// common NumPy target (including units and flexible itemsize) from the kept
/// cells and admit the destination with the largest per-column working set
/// ([`flexible`]) before preparing any row-sized array. Then cast each column
/// from its own source, fill and write it into the final array, and release its
/// temporaries before the next column.
/// Never promote source columns to a bare numeric or object matrix first.
/// A native `float64` / `datetime64[ns]` target is written by one typed pass per
/// column ([`crate::export_target`]); every other target converts through NumPy
/// under the same missing rule: `NaT` is `NaN` as a float, and a float that names
/// no instant is `NaT`.
pub(crate) fn columns_to_numpy_with<'py>(
    py: Python<'py>,
    cols: &[Column],
    height: usize,
    dtype: &Bound<'py, PyAny>,
    na_value: Option<&Bound<'py, PyAny>>,
    frame: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let requested = np.call_method1("dtype", (dtype,))?;
    let target = ExportTarget::of(requested.cast()?);
    if frame && matches!(target, ExportTarget::Float | ExportTarget::Integer | ExportTarget::Bool | ExportTarget::Temporal)
        && cols.iter().any(|c| matches!(c.view(), ColumnView::Str(..)))
    {
        return Err(PyValueError::new_err(format!(
            "cannot convert a string column to {dtype}; use dtype='object' to keep strings"
        )));
    }
    let native = crate::export_target::NativeTarget::of(requested.cast()?)
        .filter(|_| cols.iter().all(crate::export_target::reads));
    if let Some(native) = native {
        for col in cols {
            admit_missing(col, target, frame, na_value.is_some(), dtype, &|| col.has_missing())?;
        }
        let output = crate::export_target::export(py, native, cols, height, frame)?;
        if let Some(fill) = na_value {
            for (j, col) in cols.iter().enumerate().filter(|(_, col)| col.has_missing()) {
                let destination = if frame { output.get_item((PySlice::full(py), j))? } else { output.clone() };
                set_numpy_missing(&destination, &na_mask(py, col)?.into_any(), fill)?;
            }
        }
        return Ok(output);
    }
    let shape_2d = [height, cols.len()];
    let shape = if frame { &shape_2d[..] } else { &shape_2d[..1] };
    let mut routes = Vec::with_capacity(cols.len());
    for col in cols {
        let missing = LazyCell::new(|| col.has_missing());
        admit_missing(col, target, frame, na_value.is_some(), dtype, &|| *missing)?;
        routes.push(Route::of(col, target, na_value.is_some(), &|| *missing));
    }
    // Resolve and admit the written descriptor before any row-sized array.
    let resolved = flexible::resolve(requested.cast()?, target, cols, &routes, na_value)?;
    // A complete 1-D result already is the output; avoid allocating and
    // copying it again merely to assemble a single column.
    let direct = !frame && !routes[0].masked;
    flexible::admit(shape, &resolved, cols, &routes, target, direct)?;
    let cast_kwargs = PyDict::new(py);
    cast_kwargs.set_item("copy", false)?;
    if direct {
        return column_values(py, &cols[0], routes[0], target)?.call_method("astype", (&resolved,), Some(&cast_kwargs));
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", &resolved)?;
    // NumPy expands subarray target dimensions itself; retain that descriptor.
    let output = np.call_method("empty", (PyTuple::new(py, shape.iter().copied())?,), Some(&kwargs))?;
    for (j, (col, &route)) in cols.iter().zip(&routes).enumerate() {
        let destination = if frame {
            output.get_item((PySlice::new(py, 0, height as isize, 1), j))?
        } else {
            output.clone()
        };
        // Each column releases its mask, source and converted cells before the
        // next one begins: the working set admitted above.
        let mask = route.masked.then(|| na_mask(py, col)).transpose()?;
        let converted = column_values(py, col, route, target)?.call_method("astype", (&resolved,), Some(&cast_kwargs))?;
        let Some(mask) = mask else {
            destination.set_item(PySlice::new(py, 0, height as isize, 1), converted)?;
            continue;
        };
        destination.set_item(mask.call_method0("__invert__")?, converted)?;
        let fill = match na_value {
            Some(nv) => nv.clone(),
            None => flexible::default_missing(py, col)?.call_method1("astype", (&resolved,))?,
        };
        set_numpy_missing(&destination, &mask, &fill)?;
    }
    Ok(output)
}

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

pub(crate) struct NumpyExport<'py, 'a>(pub(crate) Python<'py>, pub(crate) &'a str);
impl<'py> ColumnExport for NumpyExport<'py, '_> {
    type Output = PyResult<Bound<'py, PyAny>>;
    fn f64(self, v: Buffer<f64>) -> Self::Output { Ok(from_vec(self.0, v.into_vec())?.into_any()) }
    fn f32(self, v: Buffer<f32>) -> Self::Output { Ok(from_vec(self.0, v.into_vec())?.into_any()) }
    fn i64(self, v: Buffer<i64>, valid: &Validity) -> Self::Output {
        Ok(if valid.has_nulls() {
            from_vec(self.0, Column::export_i64_as_f64(&v, valid, Some(self.1)).map_err(crate::pyerr)?)?.into_any()
        } else { from_vec(self.0, v.into_vec())?.into_any() })
    }
    fn i32(self, v: Buffer<i32>, valid: &Validity) -> Self::Output {
        Ok(if valid.has_nulls() {
            let values: Vec<f64> = v.iter().enumerate().map(|(i, &x)| if valid.is_valid(i) { x as f64 } else { f64::NAN }).collect();
            from_vec(self.0, values)?.into_any()
        } else { from_vec(self.0, v.into_vec())?.into_any() })
    }
    fn bool(self, v: Buffer<bool>, valid: &Validity) -> Self::Output {
        if valid.has_nulls() { return Err(bool_na_err()); }
        Ok(from_vec(self.0, v.into_vec())?.into_any())
    }
    fn str(self, v: &StrBuffer, valid: &Validity) -> Self::Output { string_array(self.0, v, valid) }
    fn datetime(self, v: Buffer<i64>) -> Self::Output {
        from_vec(self.0, v.into_vec())?.call_method1("astype", ("datetime64[ns]",))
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
