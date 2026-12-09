//! Column-to-NumPy export: consuming and borrowing export, explicit dtype /
//! `na_value` conversion, and NumPy array protocol helpers. Every export here
//! builds from the plan it admits ([`crate::export_plan`]).

use numpy::datetime::{units::Nanoseconds, Datetime};
use numpy::{PyArray1, PyArrayDescr, PyArrayDescrMethods, PyArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PySlice;
use volas_core::{Buffer as ColumnBuffer, Column, ColumnExport, ColumnView, DType, StrBuffer, Validity};

use crate::export_plan::{Buffer, Build, ExportPlan};
use crate::export_target::flexible::{self, Route};
use crate::export_target::{NativeTarget, TextCells};
use crate::numpy_array::admit_shape;
use volas_core::datetime::NAT;

use crate::{scalar_to_py, ExportTarget};

type Instant = Datetime<Nanoseconds>;

/// Move a fresh result into NumPy, encoding missing float cells in its owned buffer.
pub(crate) fn column_into_numpy<'py>(py: Python<'py>, col: Column, name: &str) -> PyResult<Bound<'py, PyAny>> {
    if col.has_missing() && !col.dtype().is_float() {
        return column_to_numpy(py, &col, Some(name), None);
    }
    let mut build = default_plan(py, &col, None)?.admit("NumPy array cells")?;
    let out = col.into_export(NumpyExport(py, &mut build))?;
    build.finish()?;
    Ok(out)
}

pub(crate) fn column_to_numpy<'py>(py: Python<'py>, col: &Column, name: Option<&str>, fill: Option<&Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
    let fill = default_fill(col, fill)?;
    let mut plan = ExportPlan::new(col.len());
    list_default(&mut plan, py, col, fill.as_ref())?;
    let mut build = plan.admit("NumPy array cells")?;
    let out = build_default(py, &mut build, col, name, fill.as_ref())?;
    build.finish()?;
    Ok(out)
}

pub(crate) fn default_plan(py: Python<'_>, col: &Column, fill: Option<&Bound<'_, PyAny>>) -> PyResult<ExportPlan> {
    let fill = default_fill(col, fill)?;
    let mut plan = ExportPlan::new(col.len());
    list_default(&mut plan, py, col, fill.as_ref())?;
    Ok(plan)
}

pub(crate) fn admit_bare(col: &Column, filled: bool) -> PyResult<()> {
    if !filled && matches!(col.dtype(), DType::I64 | DType::I32 | DType::Bool) && col.has_missing() {
        return Err(PyTypeError::new_err(format!(
            "cannot export a {} column with missing values to NumPy without dtype or na_value",
            col.dtype()
        )));
    }
    Ok(())
}

pub(crate) fn default_fill<'py>(col: &Column, fill: Option<&Bound<'py, PyAny>>) -> PyResult<Option<Bound<'py, PyAny>>> {
    admit_bare(col, fill.is_some())?;
    let Some(fill) = fill.filter(|_| col.has_missing()) else { return Ok(None) };
    match col.dtype() {
        DType::Utf8 => return Ok(Some(fill.clone())),
        DType::F32 => return flexible::admit_fill(fill, &numpy::dtype::<f32>(fill.py())).map(Some),
        DType::F64 => return flexible::admit_fill(fill, &numpy::dtype::<f64>(fill.py())).map(Some),
        _ => {}
    }
    let typed = crate::cell_scalar::scalar_to_column(fill, col.dtype())?;
    if !typed.is_valid(0) {
        return Err(PyTypeError::new_err("na_value must be a valid value of the target dtype"));
    }
    Ok(Some(scalar_to_py(fill.py(), &typed, 0)?.into_bound(fill.py())))
}

pub(crate) fn list_default(plan: &mut ExportPlan, py: Python<'_>, col: &Column, fill: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    admit_bare(col, fill.is_some())?;
    let n = col.len();
    if col.dtype() == DType::Utf8 {
        plan.object_array(n, crate::pyheap::cell_objects(py, col)?);
    } else {
        plan.hold(Buffer::Values { cells: n, itemsize: source_dtype_size(col.dtype()) });
    }
    Ok(())
}

pub(crate) fn source_dtype_size(dtype: DType) -> usize {
    match dtype {
        DType::F64 | DType::I64 | DType::Datetime => 8,
        DType::F32 | DType::I32 => 4,
        DType::Bool => 1,
        DType::Utf8 => size_of::<usize>(),
    }
}

pub(crate) fn encoded<T: Copy>(values: &[T], valid: &Validity, missing: T) -> Vec<T> {
    if valid.has_nulls() {
        (0..values.len()).map(|row| if valid.is_valid(row) { values[row] } else { missing }).collect()
    } else {
        values.to_vec()
    }
}

pub(crate) fn build_default<'py>(
    py: Python<'py>,
    build: &mut Build,
    col: &Column,
    _name: Option<&str>,
    fill: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let n = col.len();
    let fill = fill.filter(|_| col.has_missing());
    let out = match col.view() {
        ColumnView::F64(v, valid) => build.values(py, || Ok(encoded(v, valid, extract_fill(fill, f64::NAN)?)), n)?,
        ColumnView::F32(v, valid) => build.values(py, || Ok(encoded(v, valid, extract_fill(fill, f32::NAN)?)), n)?,
        ColumnView::I64(v, valid) => build.values(py, || Ok(encoded(v, valid, extract_fill(fill, 0_i64)?)), n)?,
        ColumnView::I32(v, valid) => build.values(py, || Ok(encoded(v, valid, extract_fill(fill, 0_i32)?)), n)?,
        ColumnView::Bool(v, valid) => build.values(py, || Ok(encoded(v, valid, extract_fill(fill, false)?)), n)?,
        ColumnView::Datetime(v, valid) => {
            let ns = fill.map(|value| value.extract::<PyRef<'_, crate::PyTimestamp>>().map(|ts| ts.ns)).transpose()?;
            build.values(py, || Ok(encoded(v, valid, ns.unwrap_or(NAT))), n)?.call_method1("view", ("datetime64[ns]",))?
        }
        ColumnView::Str(..) => object_array(py, build, std::slice::from_ref(col), n, false, fill)?,
    };
    Ok(out)
}

fn extract_fill<'py, T>(fill: Option<&Bound<'py, PyAny>>, default: T) -> PyResult<T>
where
    T: for<'a> FromPyObject<'a, 'py, Error = PyErr>,
{
    fill.map(|value| value.extract::<T>()).transpose().map(|value| value.unwrap_or(default))
}

/// The default target of a frame or row after bare-export admission.
struct MatrixPlan<'py> {
    dtype: Option<DType>,
    fill: Option<Bound<'py, PyAny>>,
    buffers: ExportPlan,
}

impl<'py> MatrixPlan<'py> {
    fn new(
        py: Python<'py>,
        cols: &[Column],
        height: usize,
        fill: Option<&Bound<'py, PyAny>>,
        masked: bool,
    ) -> PyResult<Self> {
        if !masked {
            for col in cols {
                admit_bare(col, fill.is_some())?;
            }
        }
        let first = cols.first().map_or(DType::F64, Column::dtype);
        let dtype = (first != DType::Utf8 && cols.iter().all(|col| col.dtype() == first)).then_some(first);
        let itemsize = dtype.map_or(size_of::<usize>(), source_dtype_size);
        let cells = admit_shape(&[height, cols.len()], itemsize)?;
        let mut buffers = ExportPlan::new(cells);
        let fill = match dtype {
            Some(_) => {
                buffers.hold(Buffer::Values { cells, itemsize });
                match cols.iter().find(|col| col.has_missing()) {
                    Some(col) if fill.is_some() => default_fill(col, fill)?,
                    _ => None,
                }
            }
            None => {
                list_objects(py, &mut buffers, cols, cells)?;
                fill.cloned()
            }
        };
        if masked {
            buffers.hold(Buffer::Mask(cells));
        }
        Ok(Self { dtype, fill, buffers })
    }

    fn output(
        dtype: Option<DType>, fill: Option<&Bound<'py, PyAny>>,
        py: Python<'py>, build: &mut Build, cols: &[Column], height: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let width = cols.len();
        macro_rules! matrix {
            ($view:ident, $missing:expr) => {{
                let missing = $missing;
                build.values_matrix(py, || Ok(matrix_cells(cols, height, |col, row| {
                    let ColumnView::$view(values, valid) = col.view() else { unreachable!() };
                    if valid.is_valid(row) { values[row] } else { missing }
                })), height, width)
            }};
        }
        match dtype {
            Some(DType::F64) => matrix!(F64, extract_fill(fill, f64::NAN)?),
            Some(DType::F32) => matrix!(F32, extract_fill(fill, f32::NAN)?),
            Some(DType::I64) => matrix!(I64, extract_fill(fill, 0_i64)?),
            Some(DType::I32) => matrix!(I32, extract_fill(fill, 0_i32)?),
            Some(DType::Bool) => matrix!(Bool, extract_fill(fill, false)?),
            Some(DType::Datetime) => {
                let ns = fill.map(|value| value.extract::<PyRef<'_, crate::PyTimestamp>>().map(|ts| ts.ns)).transpose()?;
                matrix!(Datetime, ns.unwrap_or(NAT))?.call_method1("view", ("datetime64[ns]",))
            }
            None | Some(DType::Utf8) => object_array(py, build, cols, height, true, fill),
        }
    }
}

fn matrix_cells<T>(cols: &[Column], height: usize, mut value: impl FnMut(&Column, usize) -> T) -> Vec<T> {
    let mut out = Vec::with_capacity(height * cols.len());
    for row in 0..height {
        out.extend(cols.iter().map(|col| value(col, row)));
    }
    out
}

pub(crate) fn matrix_plan<'py>(
    py: Python<'py>, cols: &[Column], height: usize, fill: Option<&Bound<'py, PyAny>>,
) -> PyResult<ExportPlan> {
    Ok(MatrixPlan::new(py, cols, height, fill, false)?.buffers)
}

pub(crate) fn matrix_to_numpy<'py>(
    py: Python<'py>, cols: &[Column], height: usize, fill: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let MatrixPlan { dtype, fill, buffers } = MatrixPlan::new(py, cols, height, fill, false)?;
    let mut build = buffers.admit("NumPy matrix cells")?;
    let out = MatrixPlan::output(dtype, fill.as_ref(), py, &mut build, cols, height)?;
    build.finish()?;
    Ok(out)
}

pub(crate) fn masked_plan(
    py: Python<'_>, cols: &[Column], height: usize, frame: bool,
) -> PyResult<ExportPlan> {
    if frame {
        return Ok(MatrixPlan::new(py, cols, height, None, true)?.buffers);
    }
    let col = &cols[0];
    let mut plan = ExportPlan::new(height);
    if col.dtype() == DType::Utf8 {
        plan.object_array(height, crate::pyheap::cell_objects(py, col)?);
    } else {
        plan.hold(Buffer::Values { cells: height, itemsize: source_dtype_size(col.dtype()) });
    }
    plan.hold(Buffer::Mask(height));
    Ok(plan)
}

pub(crate) fn to_masked<'py>(
    py: Python<'py>, cols: &[Column], height: usize, frame: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let (data, mask) = if frame {
        let MatrixPlan { dtype, fill, buffers } = MatrixPlan::new(py, cols, height, None, true)?;
        let mut build = buffers.admit("masked array cells")?;
        let data = MatrixPlan::output(dtype, fill.as_ref(), py, &mut build, cols, height)?;
        let mask = build.values_matrix(py, || Ok(matrix_cells(cols, height, |col, row| !col.is_valid(row))), height, cols.len())?;
        build.finish()?;
        (data, mask)
    } else {
        let col = &cols[0];
        let mut build = masked_plan(py, cols, height, false)?.admit("masked array cells")?;
        let data = build_default(py, &mut build, col, None, None)?;
        let mask = build.mask(py, col)?;
        build.finish()?;
        (data, mask)
    };
    let kwargs = pyo3::types::PyDict::new(py);
    kwargs.set_item("mask", mask)?;
    kwargs.set_item("copy", false)?;
    kwargs.set_item("shrink", false)?;
    py.import("numpy.ma")?.getattr("MaskedArray")?.call((data,), Some(&kwargs))
}

fn object_export_plan(py: Python<'_>, cols: &[Column], height: usize) -> PyResult<ExportPlan> {
    let cells = admit_shape(&[height, cols.len()], size_of::<usize>())?;
    let mut plan = ExportPlan::new(cells);
    list_objects(py, &mut plan, cols, cells)?;
    Ok(plan)
}

fn list_objects(py: Python<'_>, plan: &mut ExportPlan, cols: &[Column], cells: usize) -> PyResult<()> {
    let objects = cols.iter().map(|col| crate::pyheap::cell_objects(py, col)).sum::<PyResult<u128>>()?;
    plan.object_array(cells, objects);
    Ok(())
}

fn object_array<'py>(
    py: Python<'py>, build: &mut Build, cols: &[Column], height: usize, frame: bool,
    fill: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let width = cols.len();
    let array = build.object_array(py, height * width, |i| {
        let (col, row) = (&cols[i % width], i / width);
        if let Some(fill) = fill.filter(|_| !col.is_valid(row)) {
            return Ok(fill.clone().unbind());
        }
        scalar_to_py(py, col, row)
    })?;
    if frame { array.call_method1("reshape", ((height, width),)) } else { Ok(array) }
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
/// built by [`object_array`]). A masked column keeps only its present
/// cells, so missing payloads never reach a conversion.
fn column_values<'py>(py: Python<'py>, build: &mut Build, col: &Column, route: Route) -> PyResult<Bound<'py, PyAny>> {
    let mut rows = KeptRows::new(col, route);
    let n = route.kept;
    match col.view() {
        ColumnView::F64(v, _) => build.values(py, || Ok(kept(v, rows, |x| x)), n),
        ColumnView::F32(v, _) => build.values(py, || Ok(kept(v, rows, |x| x)), n),
        ColumnView::I64(v, _) => build.values(py, || Ok(kept(v, rows, |x| x)), n),
        ColumnView::I32(v, _) => build.values(py, || Ok(kept(v, rows, |x| x)), n),
        ColumnView::Bool(v, _) => build.values(py, || Ok(kept(v, rows, |x| x)), n),
        // Text converts from its Python objects, each kept cell boxed
        // straight into a NumPy-owned object array.
        ColumnView::Str(..) => build.object_array(py, n, move |_| {
            let row = rows.next().expect("text export row count");
            scalar_to_py(py, col, row)
        }),
        ColumnView::Datetime(v, _) => build.values(py, || Ok(kept(v, rows, Instant::from)), n),
    }
}

/// Export one column using the requested dtype or its admitted default.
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
fn admit_missing(target: ExportTarget, filled: bool, dtype: &Bound<'_, PyAny>, missing: bool) -> PyResult<()> {
    if !filled && target.has_no_na() && missing {
        return Err(PyTypeError::new_err(format!(
            "cannot export missing values as NumPy dtype {dtype} without na_value"
        )));
    }
    Ok(())
}

/// How an explicit-dtype export builds its output, decided before its plan.
enum Explicit<'py> {
    /// An object target: each column's cells boxed ([`object_array`]).
    Objects,
    /// A native target written by one typed pass per column
    /// ([`crate::export_target`]).
    Native(NativeTarget),
    /// Any other target, `resolved` from the kept cells: a text column written
    /// directly ([`TextCells`]), every other one converted by NumPy from its
    /// source cells. A `direct` export is a single complete column whose
    /// conversion is the output.
    Converted {
        resolved: Bound<'py, PyArrayDescr>, routes: Vec<Route>, writes: Vec<Option<TextCells>>, direct: bool,
        checked_before_resolution: bool,
    },
}

/// An explicit-dtype export of some columns, its target decided and its
/// buffers planned before any row-sized array exists.
pub(crate) struct ExplicitExport<'py> {
    explicit: Explicit<'py>,
    requested: Bound<'py, PyArrayDescr>,
    fill: Option<Bound<'py, PyAny>>,
    shape: Vec<usize>,
    frame: bool,
    plan: ExportPlan,
}

/// Resolve and price an explicit target before creating row-sized output.
pub(crate) fn explicit_export<'py>(
    py: Python<'py>,
    cols: &[Column],
    height: usize,
    dtype: &Bound<'py, PyAny>,
    na_value: Option<&Bound<'py, PyAny>>,
    frame: bool,
) -> PyResult<ExplicitExport<'py>> {
    let requested = py.import("numpy")?.call_method1("dtype", (dtype,))?.cast_into::<PyArrayDescr>()?;
    let target = ExportTarget::of(&requested);
    if frame && matches!(target, ExportTarget::Float | ExportTarget::Integer | ExportTarget::Bool | ExportTarget::Temporal)
        && cols.iter().any(|c| matches!(c.view(), ColumnView::Str(..)))
    {
        return Err(PyTypeError::new_err(format!(
            "cannot convert a string column to {dtype}; use dtype='object' to keep strings"
        )));
    }
    let shape = if frame { vec![height, cols.len()] } else { vec![height] };
    let export = |explicit, fill, plan| ExplicitExport { explicit, requested: requested.clone(), fill, shape: shape.clone(), frame, plan };
    if target == ExportTarget::Object {
        admit_shape(&shape, size_of::<usize>())?;
        return Ok(export(Explicit::Objects, na_value.cloned(), object_export_plan(py, cols, height)?));
    }
    if let Some(native) = NativeTarget::of(&requested).filter(|_| cols.iter().all(crate::export_target::reads)) {
        let cells = admit_shape(&shape, 8)?;
        let mut plan = ExportPlan::new(cells);
        plan.hold(Buffer::Values { cells, itemsize: 8 });
        let fill = na_value.filter(|_| cols.iter().any(Column::has_missing))
            .map(|value| flexible::admit_fill(value, &requested)).transpose()?;
        if fill.is_some() {
            // One mask is reused by the columns with missing cells.
            plan.hold(Buffer::Mask(height));
        }
        return Ok(export(Explicit::Native(native), fill, plan));
    }
    let mut routes = Vec::with_capacity(cols.len());
    for col in cols {
        routes.push(Route::of(col));
    }
    // A value-dependent descriptor must reject incompatible cells before it can read them to infer its layout.
    let infer = requested.itemsize() == 0 || flexible::generic_time_unit(&requested)?;
    if infer {
        ExplicitExport::validate_requested(&requested, na_value.is_some(), cols)?;
    }
    let resolved = flexible::resolve(&requested, target, cols, &routes, na_value, infer)?;
    let fill = na_value.filter(|_| routes.iter().any(|route| route.masked))
        .map(|value| flexible::admit_fill(value, &resolved)).transpose()?;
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
    Ok(export(Explicit::Converted { resolved, routes, writes, direct, checked_before_resolution: infer }, fill, plan))
}

impl<'py> ExplicitExport<'py> {
    /// The most bytes the export holds at once, if the values fit its target.
    pub(crate) fn peak(&self, cols: &[Column]) -> PyResult<u128> {
        Self::validate_values(&self.explicit, &self.requested, self.fill.is_some(), cols)?;
        Ok(self.plan.peak())
    }

    fn validate_requested(requested: &Bound<'_, PyArrayDescr>, filled: bool, cols: &[Column]) -> PyResult<()> {
        let target = ExportTarget::of(requested);
        for col in cols {
            admit_missing(target, filled, requested.as_any(), col.has_missing())?;
            crate::export_target::admit_values(col, requested)?;
        }
        Ok(())
    }

    fn validate_values(
        explicit: &Explicit<'_>, requested: &Bound<'_, PyArrayDescr>, filled: bool, cols: &[Column],
    ) -> PyResult<()> {
        if !matches!(explicit, Explicit::Objects | Explicit::Converted { checked_before_resolution: true, .. }) {
            Self::validate_requested(requested, filled, cols)?;
        }
        if let Explicit::Converted { resolved, .. } = explicit {
            for col in cols {
                flexible::admit_resolved(col, resolved)?;
            }
        }
        Ok(())
    }

    /// Admit the plan, then build the export of `cols` by it, `na_value` at
    /// each missing cell.
    pub(crate) fn build(self, py: Python<'py>, cols: &[Column]) -> PyResult<Bound<'py, PyAny>> {
        let na_value = self.fill.as_ref();
        let role = match self.explicit {
            Explicit::Objects => "NumPy object array cells",
            Explicit::Native(_) => "NumPy array cells",
            Explicit::Converted { .. } => "NumPy array cells and conversion workspace",
        };
        let mut build = self.plan.admit(role)?;
        Self::validate_values(&self.explicit, &self.requested, na_value.is_some(), cols)?;
        let out = match &self.explicit {
            Explicit::Objects => object_array(py, &mut build, cols, self.shape[0], self.frame, na_value)?,
            Explicit::Native(native) => native_to_numpy(py, &mut build, *native, cols, &self.shape, na_value, self.frame)?,
            Explicit::Converted { resolved, routes, writes, direct, .. } => {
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
    explicit_export(py, cols, height, dtype, na_value, frame)?.build(py, cols)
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
            None => flexible::default_missing(py, resolved),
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

/// Transfer owned storage to the admitted NumPy array.
struct NumpyExport<'py, 'a>(Python<'py>, &'a mut Build);

impl<'py> ColumnExport for NumpyExport<'py, '_> {
    type Output = PyResult<Bound<'py, PyAny>>;

    fn f64(self, v: ColumnBuffer<f64>, valid: &Validity) -> Self::Output { self.float_values(v, valid, f64::NAN) }
    fn f32(self, v: ColumnBuffer<f32>, valid: &Validity) -> Self::Output { self.float_values(v, valid, f32::NAN) }
    fn i64(self, v: ColumnBuffer<i64>, _: &Validity) -> Self::Output { self.values(v) }
    fn i32(self, v: ColumnBuffer<i32>, _: &Validity) -> Self::Output { self.values(v) }
    fn bool(self, v: ColumnBuffer<bool>, _: &Validity) -> Self::Output { self.values(v) }
    fn str(self, v: &StrBuffer, valid: &Validity) -> Self::Output { string_array(self.0, self.1, v, valid) }
    fn datetime(self, v: ColumnBuffer<i64>, _: &Validity) -> Self::Output {
        self.values(v)?.call_method1("view", ("datetime64[ns]",))
    }
}

impl<'py> NumpyExport<'py, '_> {
    fn float_values<T: numpy::Element + volas_core::Element + Copy + Send + Sync>(
        self, v: ColumnBuffer<T>, valid: &Validity, nan: T,
    ) -> PyResult<Bound<'py, PyAny>> {
        let n = v.len();
        self.1.values(self.0, || {
            let mut values = v.into_vec();
            valid.fill_missing(&mut values, nan);
            Ok(values)
        }, n)
    }

    fn values<T: numpy::Element + volas_core::Element + Send + Sync>(self, v: ColumnBuffer<T>) -> PyResult<Bound<'py, PyAny>> {
        let n = v.len();
        self.1.values(self.0, || Ok(v.into_vec()), n)
    }
}

/// A text column as an object array with the NA singleton in its missing slots.
fn string_array<'py>(py: Python<'py>, build: &mut Build, v: &StrBuffer, valid: &Validity) -> PyResult<Bound<'py, PyAny>> {
    build.object_array(py, v.len(), |i| {
        Ok(if valid.is_valid(i) { crate::pyheap::text_object(py, v.get(i))?.unbind() } else { crate::na(py) })
    })
}
