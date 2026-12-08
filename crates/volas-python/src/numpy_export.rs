//! Column-to-NumPy export: consuming and borrowing export, explicit dtype /
//! `na_value` conversion, and NumPy array protocol helpers. Every export here
//! builds from the plan it admits ([`crate::export_plan`]).

use std::cell::LazyCell;

use numpy::datetime::{units::Nanoseconds, Datetime};
use numpy::{PyArray1, PyArrayDescr, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PySlice;
use volas_core::{Buffer as ColumnBuffer, Column, ColumnExport, ColumnView, StrBuffer, Validity};

use crate::export_plan::{Buffer, Build, ExportPlan};
use crate::export_target::flexible::{self, Route};
use crate::export_target::{NativeTarget, TextCells};
use crate::numpy_array::admit_shape;
use crate::{is_bool_scalar, pyerr, scalar_to_py, ExportTarget};

type Instant = Datetime<Nanoseconds>;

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

/// A column's default NumPy export (no dtype), `fill` at each missing cell,
/// built by [`default_plan`].
pub(crate) fn column_to_numpy<'py>(py: Python<'py>, col: &Column, name: Option<&str>, fill: Option<&Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
    let mut build = default_plan(py, col, fill)?.admit("NumPy array cells")?;
    let out = build_default(py, &mut build, col, name, fill)?;
    build.finish()?;
    Ok(out)
}

/// [`build_default`]'s buffers, a plan of their own.
pub(crate) fn default_plan(py: Python<'_>, col: &Column, fill: Option<&Bound<'_, PyAny>>) -> PyResult<ExportPlan> {
    let mut plan = ExportPlan::new(col.len());
    list_default(&mut plan, py, col, fill)?;
    Ok(plan)
}

/// List [`build_default`]'s buffers in `plan`: the array, a typed copy of the
/// column (an int one holding a missing cell as `float64` with NaN), or each
/// present text boxed into an object array; and, when a fill replaces a missing
/// cell, the mask it is written through. A bool column holding a missing cell
/// has no NumPy form without a fill; with one, its cells are boxed into an
/// object array (bools and the fill are shared objects), cast back to bool for
/// a bool fill.
pub(crate) fn list_default(plan: &mut ExportPlan, py: Python<'_>, col: &Column, fill: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    let n = col.len();
    let fill = fill.filter(|_| col.has_missing());
    let values = |itemsize| Buffer::Values { cells: n, itemsize };
    match col.view() {
        ColumnView::Bool(_, val) if val.has_nulls() => {
            let fill = fill.ok_or_else(bool_na_err)?;
            plan.object_array(n, crate::pyheap::cell_objects(py, col, false)?);
            if is_bool_scalar(fill) {
                plan.hold(values(1));
            }
            return Ok(());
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
    Ok(())
}

/// A column's default NumPy export, `fill` at each missing cell, built by
/// `build` from the buffers [`list_default`] listed.
pub(crate) fn build_default<'py>(
    py: Python<'py>,
    build: &mut Build,
    col: &Column,
    name: Option<&str>,
    fill: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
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
            let cells = bool_cells(py, build, v, val, fill)?;
            return if is_bool_scalar(fill) { build.cast(&cells, &numpy::dtype::<bool>(py)) } else { Ok(cells) };
        }
        ColumnView::I64(v, val) => build.values(py, || Column::export_i64_as_f64(v, val, name).map_err(pyerr), n)?,
        ColumnView::I32(..) => build.values(py, || col.to_f64_vec().map_err(pyerr), n)?,
        // String columns become NumPy object arrays (pandas `object` dtype).
        ColumnView::Str(v, val) => string_array(py, build, v, val)?,
        // Datetime columns become NumPy datetime64[ns] arrays.
        ColumnView::Datetime(v) => build.values(py, || Ok(v.to_vec()), n)?.call_method1("view", ("datetime64[ns]",))?,
    };
    if let Some(fill) = fill {
        let mask = build.mask(py, col)?;
        set_numpy_missing(&out, &mask, fill)?;
    }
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
fn object_export_plan(py: Python<'_>, cols: &[Column], height: usize, frame: bool, filled: bool) -> PyResult<ExportPlan> {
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
    build: &mut Build,
    cols: &[Column],
    shape: &[usize],
    requested: &Bound<'py, PyArrayDescr>,
    na_value: Option<&Bound<'py, PyAny>>,
    frame: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let height = shape[0];
    let mut prepared = Vec::with_capacity(cols.len());
    for col in cols {
        let mask = na_value.filter(|_| col.has_missing()).map(|_| build.mask(py, col)).transpose()?;
        let values = if mask.is_some() {
            object_cells(py, build, col, PresentRows { col, next: 0, left: col.len() - col.null_count() })?
        } else {
            object_cells(py, build, col, 0..col.len())?
        };
        prepared.push((values, mask));
    }
    if !frame && prepared[0].1.is_none() {
        // A complete 1-D result already is the output.
        return Ok(prepared.remove(0).0);
    }
    let output = build.matrix(py, requested, shape)?;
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
/// stays int, datetime stays `datetime64[ns]`), as the source buffer `build`
/// lists: the base for every converted explicit cast (an object target is
/// built by [`objects_to_numpy`]). A masked column keeps only its present
/// cells, so missing payloads never reach a conversion. A float that names no
/// instant (an infinity, on an `unbounded` route) is written as `NaN`, which
/// NumPy casts to `NaT`: an infinity is never held at a range bound.
fn column_values<'py>(py: Python<'py>, build: &mut Build, col: &Column, route: Route) -> PyResult<Bound<'py, PyAny>> {
    let mut rows = KeptRows::new(col, route);
    let n = route.kept;
    let unbounded = route.unbounded;
    match col.view() {
        ColumnView::F64(v) => build.values(py, || Ok(kept(v, rows, |x: f64| if unbounded && x.is_infinite() { f64::NAN } else { x })), n),
        ColumnView::F32(v) => build.values(py, || Ok(kept(v, rows, |x: f32| if unbounded && x.is_infinite() { f32::NAN } else { x })), n),
        ColumnView::I64(v, _) => build.values(py, || Ok(kept(v, rows, |x| x)), n),
        ColumnView::I32(v, _) => build.values(py, || Ok(kept(v, rows, |x| x)), n),
        ColumnView::Bool(v, _) => build.values(py, || Ok(kept(v, rows, |x| x)), n),
        // Text converts from its Python objects, each kept cell boxed
        // straight into a NumPy-owned object array.
        ColumnView::Str(..) => build.object_array(py, n, move |_| {
            let row = rows.next().expect("text export row count");
            scalar_to_py(py, col, row)
        }),
        ColumnView::Datetime(v) => build.values(py, || Ok(kept(v, rows, Instant::from)), n),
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
    name: Option<&str>,
    dtype: Option<&Bound<'py, PyAny>>,
    na_value: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Some(dt) = dtype {
        return columns_to_numpy_with(py, std::slice::from_ref(col), col.len(), dt, na_value, false);
    }
    // The default NA model is independent of explicit target conversion.
    column_to_numpy(py, col, name, na_value)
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

/// How an explicit-dtype export builds its output, decided before its plan.
enum Explicit<'py> {
    /// An object target: each column's cells boxed ([`objects_to_numpy`]).
    Objects,
    /// A native target written by one typed pass per column
    /// ([`crate::export_target`]).
    Native(NativeTarget),
    /// Any other target, `resolved` from the kept cells: a text column written
    /// directly ([`TextCells`]), every other one converted by NumPy from its
    /// source cells. A `direct` export is a single complete column whose
    /// conversion is the output.
    Converted { resolved: Bound<'py, PyArrayDescr>, routes: Vec<Route>, writes: Vec<Option<TextCells>>, direct: bool },
}

/// An explicit-dtype export of some columns, its target decided and its
/// buffers planned before any row-sized array exists.
pub(crate) struct ExplicitExport<'py> {
    requested: Bound<'py, PyArrayDescr>,
    explicit: Explicit<'py>,
    shape: Vec<usize>,
    frame: bool,
    plan: ExportPlan,
}

/// The explicit-dtype conversion owner for Frame, Series and exec: the target
/// `dtype` names, resolved (units and flexible itemsize included) from the kept
/// cells, and the plan of every buffer the export builds, in order, before
/// preparing any row-sized array ([`ExplicitExport::build`] builds by it).
/// Missing cells a target cannot represent without a fill are refused first.
/// A native `float64` / `datetime64[ns]` target is written by one typed pass per
/// column ([`crate::export_target`]); a fill there goes through one mask, reused
/// by every column. Every other target converts each column from its own source
/// and writes it into the final array, releasing its temporaries before the next
/// column, under the same missing rule: `NaT` is `NaN` as a float, and a float
/// that names no instant is `NaT`. Source columns are never promoted to a bare
/// numeric or object matrix first.
pub(crate) fn explicit_export<'py>(
    py: Python<'py>,
    cols: &[Column],
    height: usize,
    dtype: &Bound<'py, PyAny>,
    na_value: Option<&Bound<'py, PyAny>>,
    frame: bool,
) -> PyResult<ExplicitExport<'py>> {
    let requested = py.import("numpy")?.call_method1("dtype", (dtype,))?.cast_into::<PyArrayDescr>()?;
    let target = ExportTarget::of(&requested)?;
    if frame && matches!(target, ExportTarget::Float | ExportTarget::Integer | ExportTarget::Bool | ExportTarget::Temporal)
        && cols.iter().any(|c| matches!(c.view(), ColumnView::Str(..)))
    {
        return Err(PyValueError::new_err(format!(
            "cannot convert a string column to {dtype}; use dtype='object' to keep strings"
        )));
    }
    let shape = if frame { vec![height, cols.len()] } else { vec![height] };
    let export = |explicit, plan| ExplicitExport { requested: requested.clone(), explicit, shape: shape.clone(), frame, plan };
    if target == ExportTarget::Object {
        admit_shape(&shape, size_of::<usize>())?;
        return Ok(export(Explicit::Objects, object_export_plan(py, cols, height, frame, na_value.is_some())?));
    }
    if let Some(native) = NativeTarget::of(&requested).filter(|_| cols.iter().all(crate::export_target::reads)) {
        for col in cols {
            admit_missing(col, target, frame, na_value.is_some(), dtype, &|| col.has_missing())?;
        }
        let cells = admit_shape(&shape, 8)?;
        let mut plan = ExportPlan::new(cells);
        plan.hold(Buffer::Values { cells, itemsize: 8 });
        if na_value.is_some() && cols.iter().any(Column::has_missing) {
            // One mask, rewritten for each column that holds a missing cell.
            plan.hold(Buffer::Mask(height));
        }
        return Ok(export(Explicit::Native(native), plan));
    }
    let mut routes = Vec::with_capacity(cols.len());
    for col in cols {
        let missing = LazyCell::new(|| col.has_missing());
        admit_missing(col, target, frame, na_value.is_some(), dtype, &|| *missing)?;
        routes.push(Route::of(col, target, na_value.is_some(), &|| *missing));
    }
    // Resolve the written descriptor before any row-sized array.
    let resolved = flexible::resolve(&requested, target, cols, &routes, na_value)?;
    // NumPy's boolean assignment supports a fill on an unspecified time unit
    // even where its slice assignment rejects that unit.
    if !flexible::generic_time_unit(&resolved)? {
        for route in &mut routes {
            route.fill_entirely = route.masked && route.kept == 0;
        }
    }
    let writes: Vec<Option<TextCells>> = cols.iter().zip(&routes).map(|(col, route)| TextCells::of(col, route.masked, &resolved)).collect();
    // A complete 1-D conversion already is the output; avoid allocating and
    // copying it again merely to assemble a single column.
    let direct = !frame && !routes[0].masked && writes[0].is_none();
    let plan = flexible::plan(py, &shape, &resolved, cols, &routes, &writes, direct)?;
    Ok(export(Explicit::Converted { resolved, routes, writes, direct }, plan))
}

impl<'py> ExplicitExport<'py> {
    /// The most bytes the export holds at once.
    pub(crate) fn peak(&self) -> u128 {
        self.plan.peak()
    }

    /// Admit the plan, then build the export of `cols` by it, `na_value` at
    /// each missing cell.
    pub(crate) fn build(self, py: Python<'py>, cols: &[Column], na_value: Option<&Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
        let role = match self.explicit {
            Explicit::Objects => "NumPy object array cells",
            Explicit::Native(_) => "NumPy array cells",
            Explicit::Converted { .. } => "NumPy array cells and conversion workspace",
        };
        let mut build = self.plan.admit(role)?;
        let out = match &self.explicit {
            Explicit::Objects => objects_to_numpy(py, &mut build, cols, &self.shape, &self.requested, na_value, self.frame)?,
            Explicit::Native(native) => native_to_numpy(py, &mut build, *native, cols, &self.shape, na_value, self.frame)?,
            Explicit::Converted { resolved, routes, writes, direct } => {
                converted_to_numpy(py, &mut build, cols, &self.shape, resolved, routes, writes, *direct, na_value, self.frame)?
            }
        };
        build.finish()?;
        Ok(out)
    }
}

/// The explicit export of `cols` (a frame's, or a Series' single column) as
/// `dtype`, `na_value` at each missing cell ([`explicit_export`]).
pub(crate) fn columns_to_numpy_with<'py>(
    py: Python<'py>,
    cols: &[Column],
    height: usize,
    dtype: &Bound<'py, PyAny>,
    na_value: Option<&Bound<'py, PyAny>>,
    frame: bool,
) -> PyResult<Bound<'py, PyAny>> {
    explicit_export(py, cols, height, dtype, na_value, frame)?.build(py, cols, na_value)
}

/// A native-target export: the typed pass, then a fill written through one
/// mask, rewritten for each column holding a missing cell.
fn native_to_numpy<'py>(
    py: Python<'py>,
    build: &mut Build,
    native: NativeTarget,
    cols: &[Column],
    shape: &[usize],
    na_value: Option<&Bound<'py, PyAny>>,
    frame: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let output = crate::export_target::export(py, build, native, cols, shape)?;
    let Some(fill) = na_value.filter(|_| cols.iter().any(Column::has_missing)) else { return Ok(output) };
    let mask = build.matrix(py, &numpy::dtype::<bool>(py), &shape[..1])?;
    for (j, col) in cols.iter().enumerate().filter(|(_, col)| col.has_missing()) {
        write_mask(&mask, col)?;
        let destination = if frame { output.get_item((PySlice::full(py), j))? } else { output.clone() };
        set_numpy_missing(&destination, &mask, fill)?;
    }
    Ok(output)
}

/// Write the missing mask of `col` into `mask` (`True` exactly at its missing
/// cells).
fn write_mask(mask: &Bound<'_, PyAny>, col: &Column) -> PyResult<()> {
    let mask = mask.cast::<PyArray1<bool>>()?;
    let mut cells = mask.readwrite();
    for (row, slot) in cells.as_slice_mut()?.iter_mut().enumerate() {
        *slot = !col.is_valid(row);
    }
    Ok(())
}

/// A converted export ([`Explicit::Converted`]): each column's text written
/// directly, or its source cells converted and written through its mask's
/// in-place inverse after filling the missing cells.
#[allow(clippy::too_many_arguments)]
fn converted_to_numpy<'py>(
    py: Python<'py>,
    build: &mut Build,
    cols: &[Column],
    shape: &[usize],
    resolved: &Bound<'py, PyArrayDescr>,
    routes: &[Route],
    writes: &[Option<TextCells>],
    direct: bool,
    na_value: Option<&Bound<'py, PyAny>>,
    frame: bool,
) -> PyResult<Bound<'py, PyAny>> {
    if direct {
        let source = column_values(py, build, &cols[0], routes[0])?;
        return build.cast(&source, resolved);
    }
    let height = shape[0];
    let output = build.matrix(py, resolved, shape)?;
    let rows = PySlice::new(py, 0, height as isize, 1);
    for (j, ((col, &route), write)) in cols.iter().zip(routes).zip(writes).enumerate() {
        let text_written = if let (Some(text), ColumnView::Str(cells, valid)) = (write, col.view()) {
            text.write(&output, cells, valid, j, cols.len())?;
            if !route.masked {
                continue;
            }
            true
        } else {
            false
        };
        let destination = if frame { output.get_item((&rows, j))? } else { output.clone() };
        let missing = || match na_value {
            Some(value) => Ok(value.clone()),
            None => flexible::default_missing(py, col)?.call_method1("astype", (resolved,)),
        };
        if route.fill_entirely {
            set_numpy_missing(&destination, rows.as_any(), &missing()?)?;
            continue;
        }
        // Each column releases its mask, source and converted cells before the
        // next one begins: the working set its plan lists.
        let mask = route.masked.then(|| build.mask(py, col)).transpose()?;
        if text_written {
            if let Some(mask) = mask {
                set_numpy_missing(&destination, &mask, &missing()?)?;
            }
            continue;
        }
        let converted = {
            let source = column_values(py, build, col, route)?;
            build.cast(&source, resolved)?
        };
        match mask {
            Some(mask) => {
                set_numpy_missing(&destination, &mask, &missing()?)?;
                for bit in mask.cast::<PyArray1<bool>>()?.readwrite().as_slice_mut()? {
                    *bit = !*bit;
                }
                destination.set_item(mask, converted)?;
            }
            None => destination.set_item(&rows, converted)?,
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
