//! Boundary marshalling between volas columns and NumPy / pandas (export,
//! scalar boxing, the numpy-type cache, and index/label rendering).


use volas_core::ColumnView;
use std::cell::LazyCell;

use numpy::{IntoPyArray, PyArray1, PyArrayDescrMethods, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIndexError, PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyInt, PyList, PySlice, PyTuple};
use volas_core::{
    datetime, Column, DType, Index,
    IndexKind, Scalar, Tz, Validity,
};

#[allow(unused_imports)]
use crate::*;

/// Like [`column_to_numpy`] but **consumes** the column, moving its backing buffer
/// straight into the NumPy array with no copy when the column is uniquely owned —
/// the fresh-result path (`df.exec(directive)`). A bool / int column holding a
/// missing cell, and the rarer `Str` / `Datetime` columns, take the borrowing export
/// instead, so a missing cell is exported as missing — never as its payload.
pub(crate) fn column_into_numpy<'py>(py: Python<'py>, col: Column, name: &str) -> PyResult<Bound<'py, PyAny>> {
    col.into_export(crate::numpy_export::NumpyExport(py, name))
}

pub(crate) fn column_to_numpy<'py>(py: Python<'py>, col: &Column, name: Option<&str>) -> PyResult<Bound<'py, PyAny>> {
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
        ColumnView::I64(v, val) => {
            Column::export_i64_as_f64(v, val, name).map_err(pyerr)?.into_pyarray(py).into_any()
        }
        ColumnView::I32(..) => {
            col.to_f64_vec().map_err(pyerr)?.into_pyarray(py).into_any()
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

/// Box the chosen cells directly into a NumPy-owned object array.
fn object_cells<'py>(
    py: Python<'py>,
    col: &Column,
    mut rows: impl ExactSizeIterator<Item = usize>,
) -> PyResult<Bound<'py, PyAny>> {
    let len = rows.len();
    // SAFETY: NumPy initializes object slots to null, so it can drop a partial
    // array on error. We don't expose the array before every slot is initialized.
    let array = unsafe { PyArray1::<Py<PyAny>>::new(py, [len], false) };
    let data = array.data();
    for slot in 0..len {
        let row = rows.next().expect("object export row count");
        let cell = scalar_to_py(py, col, row)?;
        // SAFETY: this is a distinct in-bounds, uninitialized slot. Writing
        // transfers the owned reference to NumPy for eventual release.
        unsafe { data.add(slot).write(cell) };
    }
    Ok(array.into_any())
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
        return if nv.is_instance_of::<pyo3::types::PyBool>() || type_is_numpy_bool(nv) {
            cells.call_method1("astype", ("bool",))
        } else {
            Ok(cells)
        };
    }
    let base = column_to_numpy(py, col, name)?;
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
    dtype: &Bound<'py, PyAny>,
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
            if selected {
                let kept: Vec<usize> = (0..col.len()).filter(|&i| col.is_valid(i)).collect();
                object_cells(py, col, kept.into_iter())?
            } else {
                object_cells(py, col, 0..col.len())?
            }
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
    let ty = v.get_type();
    ty.name().is_ok_and(|n| n.to_str().is_ok_and(|n| matches!(n, "bool" | "bool_")))
        && numpy_types(v.py()).is_ok_and(|types| ty.is(types.bool_.bind(v.py())))
}

/// Whether `v` is a bool scalar — a Python `bool` or a NumPy `bool_`. Python's
/// `bool` is an `int` (and NumPy's converts to one), so every place that reads an
/// integer meaning something else — a row position, an epoch, a nanosecond count —
/// asks this first: `True` is never "1".
pub(crate) fn is_bool_scalar(v: &Bound<'_, PyAny>) -> bool {
    v.is_instance_of::<pyo3::types::PyBool>() || type_is_numpy_bool(v)
}

/// The Python integer protocol for a scalar. NumPy exposes it on all arrays,
/// but only a zero-dimensional signed or unsigned integer array implements it
/// for its value. A bool or a masked scalar supplies no integer.
pub(crate) fn index_integer<'py>(key: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyInt>>> {
    if let Ok(integer) = key.cast_exact::<PyInt>() {
        return Ok(Some(integer.clone()));
    }
    if is_bool_scalar(key)
        || key.cast::<PyUntypedArray>().is_ok_and(|array| array.ndim() != 0)
        || crate::array_like::numpy_dtype(key)?.is_some_and(|dtype| !matches!(dtype.kind(), b'i' | b'u'))
        || crate::coerce::is_masked_numpy_scalar(key)?
        || !key.get_type().hasattr("__index__")?
    {
        return Ok(None);
    }
    // SAFETY: `key` is a live object; `PyNumber_Index` (what `operator.index` runs)
    // returns a new reference, or NULL with the Python error set.
    let integer = unsafe { Bound::from_owned_ptr_or_err(key.py(), pyo3::ffi::PyNumber_Index(key.as_ptr())) }?;
    Ok(Some(integer.cast_into()?))
}

/// Require an integer argument before applying the caller's range or unit rules.
pub(crate) fn integer_argument<'py>(key: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyInt>> {
    index_integer(key)?.ok_or_else(|| PyTypeError::new_err(format!("{name} must be an integer")))
}

/// PyO3 argument readers keep the method's native Rust type and its default.
pub(crate) fn extract_integer<T>(key: &Bound<'_, PyAny>) -> PyResult<T>
where
    T: for<'a, 'py> FromPyObject<'a, 'py, Error = PyErr>,
{
    integer_argument(key, "argument")?.extract()
}

pub(crate) fn extract_optional_integer<T>(key: &Bound<'_, PyAny>) -> PyResult<Option<T>>
where
    T: for<'a, 'py> FromPyObject<'a, 'py, Error = PyErr>,
{
    if key.is_none() { Ok(None) } else { extract_integer(key).map(Some) }
}

/// A key as an integer row position: `None` when it is not an integer (a slice, a
/// label, a mask — the caller's other forms), a `TypeError` for a bool
/// ([`is_bool_scalar`]): `s[True]` is not "row 1" — and for a masked NumPy scalar,
/// which names no position (NumPy hands its hidden value to `__index__`). The one
/// reading of a position: every positional key, alone, in a list or as a slice bound.
pub(crate) fn position_key(key: &Bound<'_, PyAny>) -> PyResult<Option<isize>> {
    // a plain `int` — every position a loop reads — is settled by its exact type
    if key.is_exact_instance_of::<pyo3::types::PyInt>() {
        return saturated_integer(key);
    }
    if is_bool_scalar(key) {
        return Err(PyTypeError::new_err(
            "a boolean is not a row position; select rows with an integer or a boolean mask \
             (a list, array or Series of bools)",
        ));
    }
    if crate::coerce::is_masked_numpy_scalar(key)? {
        return Err(masked_position());
    }
    saturated_integer(key)
}

/// An integer as an `isize`, saturated past its range — a position (or a slice step)
/// past `isize` is past every length all the same, as Python's own slice resolution
/// clamps it; `None` for a value that is not an integer.
pub(crate) fn saturated_integer(key: &Bound<'_, PyAny>) -> PyResult<Option<isize>> {
    let Some(integer) = index_integer(key)? else { return Ok(None) };
    Ok(Some(match crate::array_like::py_int_range(&integer) {
        crate::array_like::PyIntRange::BelowMin => isize::MIN,
        crate::array_like::PyIntRange::AboveMax => isize::MAX,
        crate::array_like::PyIntRange::Exact(v) => v.clamp(isize::MIN as i64, isize::MAX as i64) as isize,
    }))
}

/// `v` read as a `T` when it is one, `None` when it is of another type. A `T` that is
/// being written (borrowed mutably while Python code runs) is that borrow's error, never
/// "not a `T`" — the value is still one, and treating it as another kind would misread it.
pub(crate) fn borrowed<'py, T: pyo3::PyClass>(v: &Bound<'py, PyAny>) -> PyResult<Option<PyRef<'py, T>>> {
    match v.cast::<T>() {
        Ok(cell) => Ok(Some(cell.try_borrow()?)),
        Err(_) => Ok(None),
    }
}

/// The error for a masked NumPy scalar used as a position.
fn masked_position() -> PyErr {
    PyTypeError::new_err("a masked value is not a position; a missing value names no row")
}

/// A list of integer positions ([`position_key`], element by element), `None` when
/// `key` is no sequence of integers. A plain int64 NumPy array is read by its own
/// layout, without a Python object per element.
pub(crate) fn position_list(key: &Bound<'_, PyAny>) -> PyResult<Option<Vec<isize>>> {
    if key.is_exact_instance_of::<numpy::PyUntypedArray>() {
        if let Some(a) = crate::coerce::numpy_input::<i64>(key)? {
            // a position past `isize` saturates: it is out of range, as `norm_idx` says
            let saturate = |i: i64| isize::try_from(i).unwrap_or(if i < 0 { isize::MIN } else { isize::MAX });
            let mut positions = volas_core::reserve_rows(a.values().len(), "row positions").map_err(crate::pyerr)?;
            positions.extend(a.values().iter().map(|&i| saturate(i)));
            return Ok(Some(positions));
        }
    }
    // Each item is converted as it is read: no Python object is kept per position. An
    // item's own error (a bool, a masked scalar) is the caller's, never "no positions".
    let mut refused = None;
    let read = |item: Bound<'_, PyAny>| {
        Ok(match position_key(&item) {
            Ok(Some(i)) => std::ops::ControlFlow::Continue(Some(i)),
            Ok(None) => std::ops::ControlFlow::Break(()),
            Err(error) => {
                refused = Some(error);
                std::ops::ControlFlow::Break(())
            }
        })
    };
    let positions = applies(crate::sequence::sequence_with(key, "row positions", read))?.flatten();
    refused.map_or(Ok(positions), Err)
}

/// A positional slice resolved over `len` items, its bounds read as positions: a
/// masked NumPy scalar bound raises ([`position_key`]) before Python's own slice
/// resolution could read its hidden value.
pub(crate) fn slice_indices(slice: &Bound<'_, PySlice>, len: usize) -> PyResult<pyo3::types::slice::PySliceIndices> {
    for (part, what) in [("start", "bound"), ("stop", "bound"), ("step", "step")] {
        slice_part(&slice.getattr(part)?, what)?;
    }
    slice.indices(len as isize)
}

/// Refuse a slice `what` (its "bound" or "step") that names no position before Python
/// resolves it: a bool ([`is_bool_scalar`] — `True` is never "1") and a masked NumPy
/// scalar (Python would read its hidden value).
pub(crate) fn slice_part(part: &Bound<'_, PyAny>, what: &str) -> PyResult<()> {
    if is_bool_scalar(part) {
        return Err(PyTypeError::new_err(format!("slice {what} must be an integer, not a boolean")));
    }
    if crate::coerce::is_masked_numpy_scalar(part)? {
        return Err(masked_position());
    }
    Ok(())
}

/// One position of a scalar accessor (`df.iat[i, j]`): an integer, never a bool.
pub(crate) struct Position(pub(crate) isize);

impl<'py> FromPyObject<'_, 'py> for Position {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        match position_key(&ob)? {
            Some(i) => Ok(Position(i)),
            None => Err(PyTypeError::new_err(format!(
                "a position must be an integer, got {}",
                ob.get_type().name()?
            ))),
        }
    }
}

/// The boolean NA mask of a column (`True` exactly at the missing cells).
pub(crate) fn na_mask<'py>(py: Python<'py>, col: &Column) -> Bound<'py, PyAny> {
    col.validity_mask(false).into_pyarray(py).into_any()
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
        // a datetime cell is a volas.Timestamp (matching the index-label
        // scalar type and pandas); a NaT cell is volas.NA (the unified missing
        // singleton). A column holds UTC instants, so the cell is UTC-aware.
        ColumnView::Datetime(v) if v[i] == i64::MIN => na(py),
        ColumnView::Datetime(v) => return Py::new(py, PyTimestamp { ns: v[i], tz: Tz::DATETIME_COLUMN })
            .map(|v| v.into_any()),
    })
}

/// Cached numpy scalar **type** objects (`np.float64` etc.), so a boundary box is
/// a single call rather than a re-import + attribute lookup per value. The time
/// types also distinguish time scalars from containers with the same dtype.
pub(crate) struct NumpyTypes {
    float64: Py<PyAny>,
    float32: Py<PyAny>,
    int64: Py<PyAny>,
    int32: Py<PyAny>,
    bool_: Py<PyAny>,
    pub(crate) datetime64: Py<PyAny>,
    pub(crate) timedelta64: Py<PyAny>,
}
pub(crate) static NUMPY_TYPES: PyOnceLock<NumpyTypes> = PyOnceLock::new();
pub(crate) fn numpy_types(py: Python<'_>) -> PyResult<&'static NumpyTypes> {
    if let Some(types) = NUMPY_TYPES.get(py) {
        return Ok(types);
    }
    // Import hooks can execute Python. Resolve the types before locking the cache.
    let np = py.import("numpy")?;
    let ty = |n: &str| np.getattr(n).map(Bound::unbind);
    let types = NumpyTypes {
        float64: ty("float64")?,
        float32: ty("float32")?,
        int64: ty("int64")?,
        int32: ty("int32")?,
        bool_: ty("bool_")?,
        datetime64: ty("datetime64")?,
        timedelta64: ty("timedelta64")?,
    };
    Ok(NUMPY_TYPES.get_or_init(py, || types))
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
        IndexKind::IntRange(_) => index.label_at(i).as_i64().unwrap().into_pyobject(py).unwrap().into_any().unbind(),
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
    if index_integer(key)?.is_some() || crate::coerce::numpy_time_value(key, "M").is_some() {
        return Ok(Zone::Unzoned);
    }
    Ok(Zone::Naive)
}

/// The zone of the row labels supplied as `index=`: pandas index or dtype metadata,
/// or the one zone every aware `Timestamp` / `datetime` among the labels carries.
/// Raw NumPy values and naive wall clocks have no zone.
/// Aware and naive timestamps, or two zones, in one index raise.
pub(crate) fn labels_zone(labels: &Bound<'_, PyAny>) -> PyResult<Option<Tz>> {
    // Series.tz belongs to its own row index. Here the column supplies the labels,
    // the same operation as DataFrame.set_index.
    if labels.is_instance_of::<PySeries>() {
        return Ok(None);
    }
    // A NumPy array (by its own dtype) can carry zones only in its object elements.
    if labels.cast::<PyUntypedArray>().is_ok_and(|array| array.dtype().kind() != b'O') {
        return Ok(None);
    }
    if let Ok(tz) = labels.getattr("tz") {
        if !tz.is_none() {
            return Ok(Some(crate::scalar::tz_from_py(&tz)?));
        }
        return Ok(None);
    }
    let dtype = labels.getattr_opt("dtype")?;
    if let Some(tz) = dtype.as_ref().map(|d| d.getattr_opt("tz")).transpose()?.flatten() {
        if !tz.is_none() {
            return Ok(Some(crate::scalar::tz_from_py(&tz)?));
        }
    }
    let raw = crate::array_like::dtype_kind(labels)?.is_some_and(|kind| kind != b'O');
    if raw || labels.is_instance_of::<pyo3::types::PyString>() {
        return Ok(None);
    }
    let Ok(items) = labels.try_iter() else { return Ok(None) };
    let mut seen: Option<Option<Tz>> = None;
    for item in items {
        let item = item?;
        let scalar = CellScalar::of(&item)?;
        if !scalar.is_instant() {
            continue;
        }
        // a plain `date` is a day's wall clock: naive, as a naive `datetime` is;
        // raw NumPy datetime64 values carry no zone.
        let zone = match timestamp_zone(scalar.value())? {
            Zone::Aware(tz) => Some(tz),
            Zone::Naive => None,
            Zone::Unzoned => continue,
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
    parse_ts_with(key, tz, index_integer)
}

/// The one error for a masked NumPy scalar used as a timestamp or index label.
pub(crate) fn masked_label_error() -> PyErr {
    PyValueError::new_err(
        "a masked value is not a valid timestamp; a missing instant is volas.NA",
    )
}

/// Parse a datetime index label in `tz` without invoking `__index__`: integer
/// epoch-ns labels match exact Python/NumPy integer values only.
pub(crate) fn parse_ts_for_label(key: &Bound<'_, PyAny>, tz: &Tz) -> PyResult<i64> {
    parse_ts_with(key, tz, crate::array_like::label_integer)
}

fn parse_ts_with(
    key: &Bound<'_, PyAny>,
    tz: &Tz,
    read_int: impl for<'py> Fn(&Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyInt>>>,
) -> PyResult<i64> {
    // None is not a constructable instant: volas has no NaT scalar — a missing
    // instant is volas.NA. A clean ValueError, never a label
    // KeyError.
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
    // notably `pd.Timestamp` and `pd.NaT`: read from its components
    // (exact to the nanosecond, any second-precision offset) — an aware value at
    // its own offset, a naive one as a wall clock in `tz`. `pd.NaT` has no
    // components -> a clean ValueError, not a label KeyError.
    if key.is_instance_of::<pyo3::types::PyDate>() {
        return crate::scalar::datetime_instant(key, tz);
    }
    // a masked NumPy scalar names no instant: its hidden value is never read as one
    if !key.is_exact_instance_of::<pyo3::types::PyInt>() && crate::coerce::is_masked_numpy_scalar(key)? {
        return Err(masked_label_error());
    }
    if let Some(integer) = read_int(key)? {
        // Reject the NaT sentinel and integers outside the representable epoch range.
        let i = integer.extract::<i64>().map_err(|_| PyOverflowError::new_err(format!(
            "epoch {integer} ns is outside the datetime64[ns] range",
        )))?;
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
    Err(not_a_timestamp(key)?)
}

/// The error for a value of no timestamp type.
fn not_a_timestamp(key: &Bound<'_, PyAny>) -> PyResult<PyErr> {
    Ok(PyTypeError::new_err(format!(
        "cannot convert {} to a timestamp: expected a datetime string, a datetime, an \
         integer (epoch ns) or a numpy datetime64",
        key.get_type().name()?
    )))
}

/// A row label of a datetime index in `tz`: the instant [`parse_ts_for_label`] builds,
/// except that a key which names no instant — text that is not a datetime or names a
/// DST gap / fold wall clock, or a value of no timestamp type — is a missing label: a
/// KeyError carrying the reason, as pandas' `.loc` raises KeyError for it. `None`, NaT
/// and an out-of-range instant keep their ValueError / OverflowError.
pub(crate) fn parse_label_in_tz<'py>(key: &Bound<'py, PyAny>, tz: &Tz) -> Result<i64, LabelError<'py>> {
    parse_ts_for_label(key, tz).map_err(|e| {
        let py = key.py();
        let text = key.is_instance_of::<pyo3::types::PyString>();
        if (text && e.is_instance_of::<PyValueError>(py)) || e.is_instance_of::<PyTypeError>(py) {
            LabelError::Missing(crate::array_like::DeferredError::InvalidDatetimeLabel { key: key.clone(), cause: e })
        } else {
            LabelError::Conversion(e)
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
            let arr = v.to_vec().into_pyarray(py);
            Ok(arr.call_method1("astype", ("datetime64[ns]",))?)
        }
        IndexKind::Int64(_) | IndexKind::Range { .. } | IndexKind::IntRange(_) =>
            Ok(index.to_i64_labels().map_err(pyerr)?.into_pyarray(py).into_any()),
        IndexKind::Str(v) => {
            let list = PyList::new(py, v.iter())?;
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
        let start = if n >= 0 { len.saturating_sub(n.unsigned_abs()) } else { n.unsigned_abs().min(len) };
        (start, len)
    }
}

/// A count argument (`ddof`, `n`, `window`, `max_rows`, …) as a `usize`: a negative one
/// is a `ValueError` naming the argument — never the `OverflowError` of an unsigned
/// conversion; one past `usize` is that `OverflowError`. The one check of every
/// non-negative count a caller passes.
pub(crate) fn non_negative(name: &str, value: impl Into<i128>) -> PyResult<usize> {
    let value = value.into();
    if value < 0 {
        return Err(PyValueError::new_err(format!("{name} must be >= 0")));
    }
    usize::try_from(value).map_err(|_| PyOverflowError::new_err(format!("{name} is too large")))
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

/// A `round` place count follows Python's integer protocol and excludes bools.
/// Past ±400 places every float result has saturated (the value itself, or a
/// signed 0), so a count beyond `i32` is clamped to it.
#[derive(Clone, Copy)]
pub(crate) struct DecimalPlaces(pub(crate) i32);

impl<'py> FromPyObject<'_, 'py> for DecimalPlaces {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let integer = integer_argument(&ob, "decimals")?;
        Ok(DecimalPlaces(match crate::array_like::py_int_range(&integer) {
            crate::array_like::PyIntRange::Exact(k) => k.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            crate::array_like::PyIntRange::AboveMax => i32::MAX,
            crate::array_like::PyIntRange::BelowMin => i32::MIN,
        }))
    }
}
