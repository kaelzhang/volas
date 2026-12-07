//! Column-to-NumPy export: consuming and borrowing export, explicit dtype /
//! `na_value` conversion, and NumPy array protocol helpers.

use std::cell::LazyCell;

use numpy::PyArrayDescrMethods;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySlice, PyTuple};
use volas_core::{Buffer as ColumnBuffer, Column, ColumnExport, ColumnView, StrBuffer, Validity};

use crate::export_plan::{Buffer, Build, ExportPlan};
use crate::numpy_array::{admit_allocation, admit_shape, datetime_from_slice, from_slice, from_vec};
use crate::{is_bool_scalar, pyerr, scalar_to_py, ExportTarget};

/// Like [`column_to_numpy`] but **consumes** the column, moving its backing buffer
/// straight into the NumPy array with no copy when the column is uniquely owned —
/// the fresh-result path (`df.exec(directive)`). A bool / int column holding a
/// missing cell, and the rarer `Str` / `Datetime` columns, take the borrowing export
/// instead, so a missing cell is exported as missing — never as its payload. It
/// builds by [`default_plan`], whose output is priced as a copy.
pub(crate) fn column_into_numpy<'py>(py: Python<'py>, col: Column, name: &str) -> PyResult<Bound<'py, PyAny>> {
    let mut build = default_plan(py, &col, None)?.admit("NumPy array cells")?;
    let out = col.into_export(NumpyExport(py, name, &mut build))?;
    build.finish()?;
    Ok(out)
}

/// A column's default NumPy export (no dtype, no fill).
pub(crate) fn column_to_numpy<'py>(py: Python<'py>, col: &Column, name: Option<&str>) -> PyResult<Bound<'py, PyAny>> {
    column_default(py, col, name, None)
}

/// [`column_default`]'s buffers: the array, a typed copy of the column (an int
/// one holding a missing cell as `float64` with NaN), or each present text boxed
/// into an object array; and, when a fill replaces a missing cell, the mask it is
/// written through. A bool column holding a missing cell has no NumPy form
/// without a fill; with one, its cells are boxed into an object array (bools and
/// the fill are shared objects), cast back to bool for a bool fill.
pub(crate) fn default_plan(py: Python<'_>, col: &Column, fill: Option<&Bound<'_, PyAny>>) -> PyResult<ExportPlan> {
    let n = col.len();
    let fill = fill.filter(|_| col.has_missing());
    let mut plan = ExportPlan::new(n);
    let values = |itemsize| Buffer::Values { cells: n, itemsize };
    match col.view() {
        ColumnView::Bool(_, val) if val.has_nulls() => {
            let fill = fill.ok_or_else(bool_na_err)?;
            plan.object_array(n, crate::pyheap::cell_objects(py, col, false)?);
            if is_bool_scalar(fill) {
                plan.hold(values(1));
            }
            return Ok(plan);
        }
        ColumnView::F32(_) => plan.hold(values(4)),
        ColumnView::Bool(..) => plan.hold(values(1)),
        ColumnView::I32(_, val) if !val.has_nulls() => plan.hold(values(4)),
        ColumnView::F64(_) | ColumnView::I64(..) | ColumnView::I32(..) | ColumnView::Datetime(_) => plan.hold(values(8)),
        ColumnView::Str(v, valid) => plan.object_array(n, crate::pyheap::text_objects(py, v, valid)?),
    };
    if fill.is_some() {
        plan.hold(Buffer::Mask(n));
    }
    Ok(plan)
}

/// A column's default NumPy export, `fill` at each missing cell, built by
/// [`default_plan`].
fn column_default<'py>(py: Python<'py>, col: &Column, name: Option<&str>, fill: Option<&Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
    let mut build = default_plan(py, col, fill)?.admit("NumPy array cells")?;
    let fill = fill.filter(|_| col.has_missing());
    let n = col.len();
    let out = match col.view() {
        ColumnView::F64(v) => build.values(py, || Ok(v.to_vec()), n)?,
        ColumnView::F32(v) => build.values(py, || Ok(v.to_vec()), n)?,
        // numpy int/bool cannot hold a missing value, so an int column with any NA
        // exports as float64 with NaN (pandas `Int64.to_numpy()` semantics); a
        // dense column keeps its native dtype.
        ColumnView::Bool(v, val) if !val.has_nulls() => build.values(py, || Ok(v.to_vec()), n)?,
        ColumnView::I64(v, val) if !val.has_nulls() => build.values(py, || Ok(v.to_vec()), n)?,
        ColumnView::I32(v, val) if !val.has_nulls() => build.values(py, || Ok(v.to_vec()), n)?,
        // A bool column with a missing cell has no NumPy form: any placeholder would
        // be read as a truth value (a `nan` is truthy, `None` falsy) — an unknown
        // signal must not act like a decided one (the rule that rejects NA masks).
        // The caller states what a missing cell means (the plan refused none).
        ColumnView::Bool(v, val) => {
            let fill = fill.ok_or_else(bool_na_err)?;
            let cells = bool_cells(py, &mut build, v, val, fill)?;
            let out = if is_bool_scalar(fill) {
                build.take(Buffer::Values { cells: n, itemsize: 1 })?;
                cells.call_method1("astype", ("bool",))?
            } else {
                cells
            };
            build.finish()?;
            return Ok(out);
        }
        ColumnView::I64(v, val) => build.values(py, || Column::export_i64_as_f64(v, val, name).map_err(pyerr), n)?,
        ColumnView::I32(..) => build.values(py, || col.to_f64_vec().map_err(pyerr), n)?,
        // String columns become NumPy object arrays (pandas `object` dtype).
        ColumnView::Str(v, val) => string_array(py, &mut build, v, val)?,
        // Datetime columns become NumPy datetime64[ns] arrays.
        ColumnView::Datetime(v) => build.values(py, || Ok(v.to_vec()), n)?.call_method1("view", ("datetime64[ns]",))?,
    };
    if let Some(fill) = fill {
        let mask = build.mask(py, col)?;
        set_numpy_missing(&out, &mask, fill)?;
    }
    build.finish()?;
    Ok(out)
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
    admit_allocation(&[col.len()], size_of::<bool>())?;
    Ok(from_vec(py, col.validity_mask(false))?.into_any())
}

/// The error for an NA-holding export into a dtype that cannot represent NA.
fn no_na_target_err(what: &str, dtype: &str) -> PyErr {
    PyValueError::new_err(format!(
        "cannot convert {what} with missing values to NumPy dtype '{dtype}' (an NA has \
         no integer or boolean representation) — pass na_value=, or use a float dtype"
    ))
}

/// A bool column's cells as an object array, `fill` at each missing cell: bools
/// and the fill are shared objects, so only the array's pointers are built.
fn bool_cells<'py>(py: Python<'py>, build: &mut Build, v: &[bool], val: &Validity, fill: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    build.object_array(py, v.len(), |i| {
        Ok(if val.is_valid(i) { pyo3::types::PyBool::new(py, v[i]).to_owned().into_any().unbind() } else { fill.clone().unbind() })
    })
}

/// The buffers an object export of `cols` ([`columns_to_numpy_with`] to an
/// object dtype) builds, in order. For each column: when a fill (`filled`)
/// replaces its missing cells, its missing mask; then the object array of the
/// boxed objects of the rows it keeps (its present rows, visited in place:
/// [`PresentRows`] keeps no table of them). Then a frame's matrix, or a filled
/// column's array, that they are assembled into, through the inverse of each
/// column's mask (released once its values are placed).
pub(crate) fn object_export_plan(py: Python<'_>, cols: &[Column], height: usize, frame: bool, filled: bool) -> PyResult<ExportPlan> {
    let cells = height.saturating_mul(cols.len());
    let mut plan = ExportPlan::new(cells);
    let mut masked = Vec::with_capacity(cols.len());
    for col in cols {
        let fills = filled && col.has_missing();
        if fills {
            plan.hold(Buffer::Mask(col.len()));
            plan.object_array(col.len() - col.null_count(), crate::pyheap::cell_objects(py, col, true)?);
        } else {
            plan.object_array(col.len(), crate::pyheap::cell_objects(py, col, false)?);
        }
        masked.push(fills);
    }
    if frame || masked.contains(&true) {
        plan.hold(Buffer::Pointers(cells));
        for _ in masked.iter().filter(|&&fills| fills) {
            let inverse = plan.hold(Buffer::Mask(height));
            plan.release(inverse);
        }
    }
    Ok(plan)
}

/// An object export of `cols` (`requested`, an object dtype), `na_value` at each
/// missing cell, built by [`object_export_plan`]: each column's kept cells boxed
/// straight into an object array, so a masked slot, which receives the fill,
/// never has a cell created; a frame's columns (or a filled column) then
/// assembled into the output.
fn objects_to_numpy<'py>(
    py: Python<'py>,
    cols: &[Column],
    height: usize,
    requested: &Bound<'py, PyAny>,
    na_value: Option<&Bound<'py, PyAny>>,
    frame: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let shape_2d = [height, cols.len()];
    let shape = if frame { &shape_2d[..] } else { &shape_2d[..1] };
    admit_shape(shape, size_of::<usize>())?;
    let mut build = object_export_plan(py, cols, height, frame, na_value.is_some())?.admit("NumPy object array cells")?;
    let mut prepared = Vec::with_capacity(cols.len());
    for col in cols {
        let mask = na_value.filter(|_| col.has_missing()).map(|_| build.mask(py, col)).transpose()?;
        let values = if mask.is_some() {
            object_cells(py, &mut build, col, PresentRows { col, next: 0, left: col.len() - col.null_count() })?
        } else {
            object_cells(py, &mut build, col, 0..col.len())?
        };
        prepared.push((values, mask));
    }
    if !frame && prepared[0].1.is_none() {
        // A complete 1-D result already is the output.
        build.finish()?;
        return Ok(prepared.remove(0).0);
    }
    build.take(Buffer::Pointers(height * cols.len()))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", requested)?;
    let output = py.import("numpy")?.call_method("empty", (PyTuple::new(py, shape.iter().copied())?,), Some(&kwargs))?;
    let rows = PySlice::new(py, 0, height as isize, 1);
    for (j, (values, mask)) in prepared.into_iter().enumerate() {
        let destination = if frame { output.get_item((&rows, j))? } else { output.clone() };
        match (mask, na_value) {
            (Some(mask), Some(fill)) => {
                destination.set_item(build.invert(&mask, height)?, values)?;
                set_numpy_missing(&destination, &mask, fill)?;
            }
            _ => destination.set_item(&rows, values)?,
        }
    }
    build.finish()?;
    Ok(output)
}

/// The present rows of a column, in order, found as they are visited.
struct PresentRows<'a> {
    col: &'a Column,
    next: usize,
    left: usize,
}

impl Iterator for PresentRows<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        self.left = self.left.checked_sub(1)?;
        while !self.col.is_valid(self.next) {
            self.next += 1;
        }
        self.next += 1;
        Some(self.next - 1)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }
}

impl ExactSizeIterator for PresentRows<'_> {}

/// Box the chosen cells directly into a NumPy-owned object array.
fn object_cells<'py>(
    py: Python<'py>,
    build: &mut Build,
    col: &Column,
    mut rows: impl ExactSizeIterator<Item = usize>,
) -> PyResult<Bound<'py, PyAny>> {
    build.object_array(py, rows.len(), |_| {
        let row = rows.next().expect("object export row count");
        scalar_to_py(py, col, row)
    })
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

/// The column values as a **native-dtype** NumPy array with no NA collapse (int stays
/// int, datetime stays `datetime64`) — the base for every explicit cast. Missing
/// payloads are unspecified; the owner separates them when representation changes.
fn column_values_native<'py>(py: Python<'py>, col: &Column) -> PyResult<Bound<'py, PyAny>> {
    Ok(match col.view() {
        ColumnView::F64(v) => from_slice(py, v)?.into_any(),
        ColumnView::F32(v) => from_slice(py, v)?.into_any(),
        ColumnView::I64(v, _) => from_slice(py, v)?.into_any(),
        ColumnView::I32(v, _) => from_slice(py, v)?.into_any(),
        ColumnView::Bool(v, _) => from_slice(py, v)?.into_any(),
        // Variable-width string storage has an object representation; validity
        // is kept separately, so missing payloads never influence a conversion.
        ColumnView::Str(v, _) => {
            crate::admit_cell_objects(py, col, 2, "NumPy object cells")?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("dtype", "object")?;
            let values = PyList::new(py, (0..v.len()).map(|i| crate::pyheap::text_object(py, v.get(i))).collect::<PyResult<Vec<_>>>()?)?;
            py.import("numpy")?.call_method("array", (values,), Some(&kwargs))?
        }
        ColumnView::Datetime(v) => datetime_from_slice(py, v)?,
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
    // The default NA model is independent of explicit target conversion.
    column_default(py, col, name, na_value)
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
    let target = ExportTarget::of(requested.cast()?);
    if frame && matches!(target, ExportTarget::Float | ExportTarget::Integer | ExportTarget::Bool | ExportTarget::Temporal)
        && cols.iter().any(|c| matches!(c.view(), ColumnView::Str(..)))
    {
        return Err(PyValueError::new_err(format!(
            "cannot convert a string column to {dtype}; use dtype='object' to keep strings"
        )));
    }
    if target == ExportTarget::Object {
        return objects_to_numpy(py, cols, height, &requested, na_value, frame);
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
    let itemsize = requested.cast::<numpy::PyArrayDescr>()?.itemsize();
    // Zero-cell outputs need no storage. NumPy still validates their shape.
    let has_cells = !shape.contains(&0);
    if has_cells {
        admit_allocation(shape, itemsize)?;
    }
    let mut prepared = Vec::with_capacity(cols.len());
    for col in cols {
        let missing = LazyCell::new(|| col.has_missing());
        admit_missing(col, target, frame, na_value.is_some(), dtype, &|| *missing)?;
        // Native floats and datetimes already carry their default NA in-band.
        // Mask only when a fill or a different missing representation needs it.
        let separate_missing = na_value.is_some()
            || matches!(col.view(), ColumnView::I64(..) | ColumnView::I32(..) | ColumnView::Bool(..) | ColumnView::Str(..))
                || (target == ExportTarget::Float && matches!(col.view(), ColumnView::Datetime(_)));
        let mask = (separate_missing && *missing).then(|| na_mask(py, col)).transpose()?;
        let values = {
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
                from_vec(py, vec![f64::NAN])?.into_any()
            })
        } else {
            None
        };
        let values = match &mask {
            Some(mask) => values.get_item(mask.call_method0("__invert__")?)?,
            None => values,
        };
        prepared.push(ExportColumn { values, missing: mask, converted: None, default_missing });
    }
    // A fully specified descriptor already is the common target. Promotion
    // would normalize explicit byte order (notably unit datetime / timedelta).
    let infer = itemsize == 0
        || (target == ExportTarget::Temporal
            && np.call_method1("datetime_data", (&requested,))?.get_item(0)?.extract::<String>()? == "generic");
    let resolved = if infer && !prepared.is_empty() {
        let descriptors = PyList::empty(py);
        for column in &mut prepared {
            // Empty native arrays resolve units / itemsize without converting
            // data twice. Object -> unsized text or generic time needs valid values
            // to resolve width / units; retain that conversion for the final write.
            let value_dependent = matches!(target, ExportTarget::UnsizedText | ExportTarget::Temporal)
                && crate::array_like::dtype_kind(&column.values)? == Some(crate::array_like::NumpyKind::Object);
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
    if infer && has_cells {
        admit_allocation(shape, resolved.cast::<numpy::PyArrayDescr>()?.itemsize())?;
    }
    let cast_kwargs = PyDict::new(py);
    cast_kwargs.set_item("copy", false)?;
    if !frame && prepared[0].missing.is_none() {
        // A complete 1-D result already is the output; avoid allocating and
        // copying it again merely to assemble a single column.
        return prepared.remove(0).cast(&resolved, &cast_kwargs);
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", &resolved)?;
    // NumPy expands subarray target dimensions itself; retain that descriptor.
    let output = np.call_method("empty", (PyTuple::new(py, shape.iter().copied())?,), Some(&kwargs))?;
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
            set_numpy_missing(&destination, &mask.into_any(), &fill)?;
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

/// The consuming default export, building by its [`default_plan`] (whose bool
/// refusal comes first, so a bool column here holds no missing cell).
pub(crate) struct NumpyExport<'py, 'a>(pub(crate) Python<'py>, pub(crate) &'a str, pub(crate) &'a mut Build);
impl<'py> ColumnExport for NumpyExport<'py, '_> {
    type Output = PyResult<Bound<'py, PyAny>>;
    fn f64(self, v: ColumnBuffer<f64>) -> Self::Output { let n = v.len(); self.2.values(self.0, || Ok(v.into_vec()), n) }
    fn f32(self, v: ColumnBuffer<f32>) -> Self::Output { let n = v.len(); self.2.values(self.0, || Ok(v.into_vec()), n) }
    fn i64(self, v: ColumnBuffer<i64>, valid: &Validity) -> Self::Output {
        let n = v.len();
        if valid.has_nulls() {
            self.2.values(self.0, || Column::export_i64_as_f64(&v, valid, Some(self.1)).map_err(crate::pyerr), n)
        } else {
            self.2.values(self.0, || Ok(v.into_vec()), n)
        }
    }
    fn i32(self, v: ColumnBuffer<i32>, valid: &Validity) -> Self::Output {
        let n = v.len();
        if valid.has_nulls() {
            self.2.values(self.0, || Ok(v.iter().enumerate().map(|(i, &x)| if valid.is_valid(i) { x as f64 } else { f64::NAN }).collect::<Vec<f64>>()), n)
        } else {
            self.2.values(self.0, || Ok(v.into_vec()), n)
        }
    }
    fn bool(self, v: ColumnBuffer<bool>, _: &Validity) -> Self::Output { let n = v.len(); self.2.values(self.0, || Ok(v.into_vec()), n) }
    fn str(self, v: &StrBuffer, valid: &Validity) -> Self::Output { string_array(self.0, self.2, v, valid) }
    fn datetime(self, v: ColumnBuffer<i64>) -> Self::Output {
        let n = v.len();
        self.2.values(self.0, || Ok(v.into_vec()), n)?.call_method1("view", ("datetime64[ns]",))
    }
}

/// A text column as an object array: each present cell boxed, `None` at a
/// missing one ([`default_plan`]).
pub(crate) fn string_array<'py>(py: Python<'py>, build: &mut Build, v: &StrBuffer, valid: &Validity) -> PyResult<Bound<'py, PyAny>> {
    build.object_array(py, v.len(), |i| {
        Ok(if valid.is_valid(i) { crate::pyheap::text_object(py, v.get(i))?.unbind() } else { py.None() })
    })
}
