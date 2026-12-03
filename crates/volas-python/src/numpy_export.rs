//! Column-to-NumPy export: consuming and borrowing export, explicit dtype /
//! `na_value` conversion, and NumPy array protocol helpers.

use std::cell::LazyCell;

use numpy::{IntoPyArray, PyArray1, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySlice, PyTuple};
use volas_core::{Buffer, Column, ColumnExport, ColumnView, StrBuffer, Validity};

use crate::{is_bool_scalar, pyerr, scalar_to_py, ExportTarget};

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
        ColumnView::Str(v, val) => string_array(py, v, val)?,
        // Datetime columns become NumPy datetime64[ns] arrays.
        ColumnView::Datetime(v) => v.to_vec().into_pyarray(py).call_method1("astype", ("datetime64[ns]",))?,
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
fn na_mask<'py>(py: Python<'py>, col: &Column) -> Bound<'py, PyAny> {
    col.validity_mask(false).into_pyarray(py).into_any()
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

/// NumPy makes an array only when the bytes of its non-empty dimensions fit an
/// `npy_intp`, and rust-numpy does not check the array NumPy hands back: a shape past
/// that bound is refused here, before any array is made. Only a dimension no memory
/// backs reaches it — the rows of a zero-column frame, at most [`volas_core::MAX_ROWS`].
pub(crate) fn admit_shape(shape: &[usize], itemsize: usize) -> PyResult<()> {
    let bytes = shape.iter().filter(|&&d| d != 0).try_fold(itemsize, |bytes, &d| bytes.checked_mul(d));
    if bytes.is_some_and(|bytes| bytes <= isize::MAX as usize) {
        return Ok(());
    }
    Err(PyValueError::new_err(format!("a {shape:?} array of {itemsize}-byte cells is more than NumPy can hold")))
}

pub(crate) struct NumpyExport<'py, 'a>(pub(crate) Python<'py>, pub(crate) &'a str);
impl<'py> ColumnExport for NumpyExport<'py, '_> {
    type Output = PyResult<Bound<'py, PyAny>>;
    fn f64(self, v: Buffer<f64>) -> Self::Output { Ok(v.into_vec().into_pyarray(self.0).into_any()) }
    fn f32(self, v: Buffer<f32>) -> Self::Output { Ok(v.into_vec().into_pyarray(self.0).into_any()) }
    fn i64(self, v: Buffer<i64>, valid: &Validity) -> Self::Output {
        Ok(if valid.has_nulls() {
            Column::export_i64_as_f64(&v, valid, Some(self.1)).map_err(crate::pyerr)?.into_pyarray(self.0).into_any()
        } else { v.into_vec().into_pyarray(self.0).into_any() })
    }
    fn i32(self, v: Buffer<i32>, valid: &Validity) -> Self::Output {
        Ok(if valid.has_nulls() {
            v.iter().enumerate().map(|(i, &x)| if valid.is_valid(i) { x as f64 } else { f64::NAN }).collect::<Vec<_>>().into_pyarray(self.0).into_any()
        } else { v.into_vec().into_pyarray(self.0).into_any() })
    }
    fn bool(self, v: Buffer<bool>, valid: &Validity) -> Self::Output {
        if valid.has_nulls() { return Err(bool_na_err()); }
        Ok(v.into_vec().into_pyarray(self.0).into_any())
    }
    fn str(self, v: &StrBuffer, valid: &Validity) -> Self::Output { string_array(self.0, v, valid) }
    fn datetime(self, v: Buffer<i64>) -> Self::Output {
        v.into_vec().into_pyarray(self.0).call_method1("astype", ("datetime64[ns]",))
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

#[cfg(test)]
mod tests {
    use super::admit_shape;
    use volas_core::MAX_ROWS;

    #[test]
    fn a_shape_is_admitted_while_its_bytes_fit_numpy() {
        for (shape, itemsize) in [(&[MAX_ROWS, 0][..], 8), (&[0, MAX_ROWS][..], 8), (&[0, 0][..], 16), (&[MAX_ROWS][..], 8)] {
            assert!(admit_shape(shape, itemsize).is_ok(), "{shape:?}");
        }
        for (shape, itemsize) in [(&[MAX_ROWS + 1, 0][..], 8), (&[MAX_ROWS, 0][..], 16), (&[1 << 62, 4][..], 8), (&[0, usize::MAX][..], 1)] {
            assert!(admit_shape(shape, itemsize).is_err(), "{shape:?}");
        }
    }
}
