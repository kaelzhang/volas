//! Column-to-NumPy export: consuming and borrowing export, explicit dtype /
//! `na_value` conversion, and NumPy array protocol helpers. Every export here
//! builds from the plan it admits ([`crate::export_plan`]).

use numpy::datetime::{units::Nanoseconds, Datetime};
use numpy::{PyArrayDescr, PyArrayDescrMethods};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt};
use volas_core::{
    Buffer as ColumnBuffer, Column, ColumnExport, ColumnView, DType, Scalar, StrBuffer, Validity,
};

use crate::convert::scalar_to_py;
use crate::errors::pyerr;
use crate::export_plan::{Buffer, Build, ExportPlan};
use crate::numpy_array::admit_shape;
use crate::scalar::na;
use volas_core::datetime::NAT;

mod explicit;
pub(crate) use explicit::{
    array_dtype, column_to_numpy_with, columns_to_numpy_with, explicit_export, ColumnNames, ExplicitTarget,
};

pub(super) type Instant = Datetime<Nanoseconds>;

/// Move a fresh result into NumPy, encoding missing float cells in its owned buffer.
pub(crate) fn column_into_numpy<'py>(
    py: Python<'py>, col: Column, budget: &volas_core::MemoryBudget,
) -> PyResult<Bound<'py, PyAny>> {
    let dtype = col.dtype();
    if !consumes_native(&col) {
        return column_to_numpy_in(py, &col, None, budget);
    }
    let cells = col.len();
    let mut plan = ExportPlan::new(cells);
    // Moving a sole allocation needs no second buffer. The buffer owner checks
    // the caller's remaining budget if another view makes the move a copy.
    plan.priced(Buffer::Values { cells, itemsize: source_dtype_size(dtype) }, 0);
    let mut build = plan.admit_in("NumPy array cells", budget)?;
    let out = col.into_export(NumpyExport(py, &mut build, budget))?;
    build.finish()?;
    Ok(out)
}

pub(crate) fn column_to_numpy<'py>(
    py: Python<'py>,
    col: &Column,
    fill: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    column_to_numpy_in(py, col, fill, &volas_core::MemoryBudget::host_default())
}

pub(crate) fn column_to_numpy_in<'py>(
    py: Python<'py>,
    col: &Column,
    fill: Option<&Bound<'py, PyAny>>,
    budget: &volas_core::MemoryBudget,
) -> PyResult<Bound<'py, PyAny>> {
    let cols = std::slice::from_ref(col);
    let target = DefaultTarget::resolve(cols, fill, BareAdmission::Check)?;
    let mut plan = ExportPlan::new(col.len());
    target.plan(&mut plan, py, cols, col.len())?;
    let mut build = plan.admit_in("NumPy array cells", budget)?;
    let out = target.build_column(py, &mut build, col)?;
    build.finish()?;
    Ok(out)
}

pub(crate) fn default_plan(
    py: Python<'_>,
    col: &Column,
    fill: Option<&Bound<'_, PyAny>>,
) -> PyResult<ExportPlan> {
    let cols = std::slice::from_ref(col);
    let target = DefaultTarget::resolve(cols, fill, BareAdmission::Check)?;
    let mut plan = ExportPlan::new(col.len());
    target.plan(&mut plan, py, cols, col.len())?;
    Ok(plan)
}

/// Additional presentation capacity for the consuming exec export.
pub(crate) fn exec_default_peak(
    py: Python<'_>, col: Column, fill: Option<&Bound<'_, PyAny>>, budget: &volas_core::MemoryBudget,
) -> PyResult<u128> {
    if fill.is_some() || !consumes_native(&col) {
        let plan = default_plan(py, &col, fill)?;
        plan.check_in("NumPy array cells", budget)?;
        return Ok(plan.peak());
    }
    col.into_export(NativeMovePeak(budget))
}

fn consumes_native(col: &Column) -> bool {
    col.dtype() != DType::Utf8 && (!col.has_missing() || col.dtype().is_float())
}

struct NativeMovePeak<'a>(&'a volas_core::MemoryBudget);

impl NativeMovePeak<'_> {
    fn values<T: volas_core::Element + Copy>(self, values: ColumnBuffer<T>) -> PyResult<u128> {
        let len = values.len();
        // The Core move-or-copy owner can only transfer with zero allocation credit.
        let transfer = values.into_vec_in_budget(
            &volas_core::MemoryBudget::with_cap(Some(0)), "NumPy array cells",
        );
        let bytes = if transfer.is_ok() { 0 } else { len as u128 * size_of::<T>() as u128 };
        self.0.check_transient(len, bytes, "NumPy array cells").map_err(pyerr)?;
        Ok(bytes)
    }
}

impl ColumnExport for NativeMovePeak<'_> {
    type Output = PyResult<u128>;

    fn f64(self, v: ColumnBuffer<f64>, _: &Validity) -> Self::Output { self.values(v) }
    fn f32(self, v: ColumnBuffer<f32>, _: &Validity) -> Self::Output { self.values(v) }
    fn i64(self, v: ColumnBuffer<i64>, _: &Validity) -> Self::Output { self.values(v) }
    fn i32(self, v: ColumnBuffer<i32>, _: &Validity) -> Self::Output { self.values(v) }
    fn bool(self, v: ColumnBuffer<bool>, _: &Validity) -> Self::Output { self.values(v) }
    fn datetime(self, v: ColumnBuffer<i64>, _: &Validity) -> Self::Output { self.values(v) }
    fn str(self, _: &StrBuffer, _: &Validity) -> Self::Output { unreachable!() }
}

pub(crate) fn admit_bare(col: &Column, filled: bool) -> PyResult<()> {
    if !filled && matches!(col.dtype(), DType::I64 | DType::I32 | DType::Bool) && col.has_missing()
    {
        return Err(crate::pyerr(volas_core::VolasError::DType(format!(
            "cannot export a {} column with missing values to NumPy without dtype or na_value",
            col.dtype()
        ))));
    }
    Ok(())
}

/// The resolved target dtype and typed fill value for a default NumPy export
/// (no explicit `dtype=`). Single owner of bare-export admission and
/// exact target selection when `na_value=` is supplied without `dtype=`.
enum DefaultTarget<'py> {
    F64(f64),
    F32(f32),
    I64(i64),
    I32(i32),
    Bool(bool),
    Datetime(i64),
    Object(Option<Bound<'py, PyAny>>),
}

/// Skip bare admission after planning or when exporting an out-of-band mask.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BareAdmission {
    Check,
    Skip,
}

impl<'py> DefaultTarget<'py> {
    fn resolve(
        cols: &[Column],
        fill: Option<&Bound<'py, PyAny>>,
        bare: BareAdmission,
    ) -> PyResult<Self> {
        if bare == BareAdmission::Check {
            for col in cols {
                admit_bare(col, fill.is_some())?;
            }
        }
        let first = cols.first().map_or(DType::F64, Column::dtype);
        let common =
            (first != DType::Utf8 && cols.iter().all(|col| col.dtype() == first)).then_some(first);
        let Some(dtype) = common else {
            return Ok(Self::Object(fill.cloned()));
        };
        let inferred = match dtype {
            DType::F64 => Self::F64(f64::NAN),
            DType::F32 => Self::F32(f32::NAN),
            DType::I64 => Self::I64(0),
            DType::I32 => Self::I32(0),
            DType::Bool => Self::Bool(false),
            DType::Datetime => Self::Datetime(NAT),
            DType::Utf8 => unreachable!(),
        };
        let Some(fill) = fill else { return Ok(inferred) };
        let converted = match dtype {
            DType::Bool => {
                if crate::convert::is_bool_scalar(fill) {
                    Self::Bool(fill.extract::<bool>()?)
                } else {
                    Self::Object(Some(fill.clone()))
                }
            }
            DType::I32 => {
                if let Some(int) = crate::convert::index_integer(fill)? {
                    match crate::convert::try_py_int_i64(&int) {
                        Some(v) if Scalar::I64(v).fits_dtype(DType::I32) => Self::I32(v as i32),
                        Some(v) => Self::I64(v),
                        None => Self::Object(Some(fill.clone())),
                    }
                } else if let Some(v) = float_scalar(fill)? {
                    Self::F64(v)
                } else {
                    Self::Object(Some(fill.clone()))
                }
            }
            DType::I64 => {
                if let Some(int) = crate::convert::index_integer(fill)? {
                    match crate::convert::try_py_int_i64(&int) {
                        Some(v) => Self::I64(v),
                        None => Self::Object(Some(fill.clone())),
                    }
                } else if let Some(v) = float_scalar(fill)? {
                    if all_i64_fit_f64(cols) {
                        Self::F64(v)
                    } else {
                        Self::Object(Some(fill.clone()))
                    }
                } else {
                    Self::Object(Some(fill.clone()))
                }
            }
            DType::F32 => {
                if let Some(int) = crate::convert::index_integer(fill)? {
                    if let Some(v) = integer_fits_f32(&int)? {
                        Self::F32(v)
                    } else if let Some(v) = integer_fits_f64(&int)? {
                        Self::F64(v)
                    } else {
                        Self::Object(Some(fill.clone()))
                    }
                } else if let Some(v) = float_scalar(fill)? {
                    if Scalar::F64(v).fits_dtype(DType::F32) {
                        Self::F32(v as f32)
                    } else {
                        Self::F64(v)
                    }
                } else {
                    Self::Object(Some(fill.clone()))
                }
            }
            DType::F64 => {
                if let Some(int) = crate::convert::index_integer(fill)? {
                    match integer_fits_f64(&int)? {
                        Some(v) => Self::F64(v),
                        None => Self::Object(Some(fill.clone())),
                    }
                } else if let Some(v) = float_scalar(fill)? {
                    Self::F64(v)
                } else {
                    Self::Object(Some(fill.clone()))
                }
            }
            DType::Datetime => match crate::scalar::datetime_fill(fill)? {
                crate::scalar::DatetimeFill::Native(ns) => Self::Datetime(ns),
                crate::scalar::DatetimeFill::Object => Self::Object(Some(fill.clone())),
            },
            DType::Utf8 => unreachable!(),
        };
        Ok(if cols.iter().any(Column::has_missing) { converted } else { inferred })
    }

    fn dtype(&self) -> Option<DType> {
        match self {
            Self::F64(_) => Some(DType::F64),
            Self::F32(_) => Some(DType::F32),
            Self::I64(_) => Some(DType::I64),
            Self::I32(_) => Some(DType::I32),
            Self::Bool(_) => Some(DType::Bool),
            Self::Datetime(_) => Some(DType::Datetime),
            Self::Object(_) => None,
        }
    }

    fn plan(
        &self,
        plan: &mut ExportPlan,
        py: Python<'_>,
        cols: &[Column],
        cells: usize,
    ) -> PyResult<()> {
        match self.dtype() {
            Some(dtype) => {
                plan.hold(Buffer::Values {
                    cells,
                    itemsize: source_dtype_size(dtype),
                });
                Ok(())
            }
            None => list_objects(py, plan, cols, cells),
        }
    }

    fn build_column(
        self,
        py: Python<'py>,
        build: &mut Build,
        col: &Column,
    ) -> PyResult<Bound<'py, PyAny>> {
        let n = col.len();
        match self {
            Self::F64(missing) => build.values(py, || encoded_f64(col, missing), n),
            Self::F32(missing) => {
                let ColumnView::F32(v, valid) = col.view() else {
                    unreachable!()
                };
                build.values(py, || encoded(v, valid, missing), n)
            }
            Self::I64(missing) => build.values(py, || encoded_i64(col, missing), n),
            Self::I32(missing) => {
                let ColumnView::I32(v, valid) = col.view() else {
                    unreachable!()
                };
                build.values(py, || encoded(v, valid, missing), n)
            }
            Self::Bool(missing) => {
                let ColumnView::Bool(v, valid) = col.view() else {
                    unreachable!()
                };
                build.values(py, || encoded(v, valid, missing), n)
            }
            Self::Datetime(missing) => {
                let ColumnView::Datetime(v, valid) = col.view() else {
                    unreachable!()
                };
                build
                    .values(py, || encoded(v, valid, missing), n)?
                    .call_method1("view", ("datetime64[ns]",))
            }
            Self::Object(fill) => object_array(
                py,
                build,
                std::slice::from_ref(col),
                n,
                false,
                fill.as_ref(),
            ),
        }
    }

    fn build_matrix(
        self,
        py: Python<'py>,
        build: &mut Build,
        cols: &[Column],
        height: usize,
        cells: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let width = cols.len();
        macro_rules! matrix {
            ($view:ident, $missing:expr) => {{
                let missing = $missing;
                build.values_matrix(
                    py,
                    || {
                        matrix_cells(cols, height, cells, |col, row| {
                            let ColumnView::$view(values, valid) = col.view() else {
                                unreachable!()
                            };
                            if valid.is_valid(row) {
                                values[row]
                            } else {
                                missing
                            }
                        })
                    },
                    height,
                    width,
                )
            }};
        }
        match self {
            Self::F64(missing) => build.values_matrix(
                py,
                || matrix_cells(cols, height, cells, |col, row| cell_f64(col, row, missing)),
                height,
                width,
            ),
            Self::F32(missing) => matrix!(F32, missing),
            Self::I64(missing) => build.values_matrix(
                py,
                || matrix_cells(cols, height, cells, |col, row| cell_i64(col, row, missing)),
                height,
                width,
            ),
            Self::I32(missing) => matrix!(I32, missing),
            Self::Bool(missing) => matrix!(Bool, missing),
            Self::Datetime(missing) => {
                matrix!(Datetime, missing)?.call_method1("view", ("datetime64[ns]",))
            }
            Self::Object(fill) => object_array(py, build, cols, height, true, fill.as_ref()),
        }
    }
}

fn float_scalar(fill: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    if fill.is_instance_of::<PyFloat>() {
        return fill.extract::<f64>().map(Some);
    }
    if crate::array_like::is_numpy_scalar(fill) {
        if let Some(dtype) = crate::array_like::numpy_dtype(fill)? {
            if crate::array_like::NumpyKind::of_dtype(&dtype) == crate::array_like::NumpyKind::Float
                && dtype.itemsize() <= 8
            {
                return fill.extract::<f64>().map(Some);
            }
        }
    }
    Ok(None)
}

fn integer_fits_f64(int: &Bound<'_, PyInt>) -> PyResult<Option<f64>> {
    Ok(crate::cell_scalar::py_int_to_float_core(int, volas_core::numeric::ExactTarget::F64)?.ok())
}

fn integer_fits_f32(int: &Bound<'_, PyInt>) -> PyResult<Option<f32>> {
    Ok(
        crate::cell_scalar::py_int_to_float_core(int, volas_core::numeric::ExactTarget::F32)?
            .ok()
            .map(|f| f as f32),
    )
}

fn all_i64_fit_f64(cols: &[Column]) -> bool {
    cols.iter().all(|col| match col.view() {
        ColumnView::I64(values, valid) => (0..values.len())
            .all(|row| !valid.is_valid(row) || Scalar::I64(values[row]).fits_dtype(DType::F64)),
        _ => true,
    })
}

fn cell_f64(col: &Column, row: usize, missing: f64) -> f64 {
    match col.view() {
        ColumnView::F64(v, valid) => {
            if valid.is_valid(row) {
                v[row]
            } else {
                missing
            }
        }
        ColumnView::F32(v, valid) => {
            if valid.is_valid(row) {
                f64::from(v[row])
            } else {
                missing
            }
        }
        ColumnView::I32(v, valid) => {
            if valid.is_valid(row) {
                f64::from(v[row])
            } else {
                missing
            }
        }
        ColumnView::I64(v, valid) => {
            if valid.is_valid(row) {
                v[row] as f64
            } else {
                missing
            }
        }
        _ => unreachable!(),
    }
}

fn encoded_f64(col: &Column, missing: f64) -> PyResult<Vec<f64>> {
    match col.view() {
        ColumnView::F64(v, valid) => encoded(v, valid, missing),
        _ => {
            let mut out = volas_core::reserve_rows(col.len(), "export column cells").map_err(pyerr)?;
            out.extend((0..col.len()).map(|row| cell_f64(col, row, missing)));
            Ok(out)
        }
    }
}

fn cell_i64(col: &Column, row: usize, missing: i64) -> i64 {
    match col.view() {
        ColumnView::I64(v, valid) => {
            if valid.is_valid(row) {
                v[row]
            } else {
                missing
            }
        }
        ColumnView::I32(v, valid) => {
            if valid.is_valid(row) {
                i64::from(v[row])
            } else {
                missing
            }
        }
        _ => unreachable!(),
    }
}

fn encoded_i64(col: &Column, missing: i64) -> PyResult<Vec<i64>> {
    match col.view() {
        ColumnView::I64(v, valid) => encoded(v, valid, missing),
        _ => {
            let mut out = volas_core::reserve_rows(col.len(), "export column cells").map_err(pyerr)?;
            out.extend((0..col.len()).map(|row| cell_i64(col, row, missing)));
            Ok(out)
        }
    }
}

pub(crate) fn list_default(
    plan: &mut ExportPlan,
    py: Python<'_>,
    col: &Column,
    fill: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let cols = std::slice::from_ref(col);
    let target = DefaultTarget::resolve(cols, fill, BareAdmission::Check)?;
    target.plan(plan, py, cols, col.len())
}

pub(crate) fn source_dtype_size(dtype: DType) -> usize {
    match dtype {
        DType::F64 | DType::I64 | DType::Datetime => 8,
        DType::F32 | DType::I32 => 4,
        DType::Bool => 1,
        DType::Utf8 => size_of::<usize>(),
    }
}

pub(crate) fn encoded<T: Copy>(values: &[T], valid: &Validity, missing: T) -> PyResult<Vec<T>> {
    let mut out = volas_core::reserve_rows(values.len(), "export column cells").map_err(pyerr)?;
    if valid.has_nulls() {
        out.extend((0..values.len()).map(|row| {
            if valid.is_valid(row) {
                values[row]
            } else {
                missing
            }
        }));
    } else {
        out.extend_from_slice(values);
    }
    Ok(out)
}

pub(crate) fn build_default<'py>(
    py: Python<'py>,
    build: &mut Build,
    col: &Column,
    fill: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    // Callers either admitted during planning (`list_default`) or export a masked array.
    DefaultTarget::resolve(std::slice::from_ref(col), fill, BareAdmission::Skip)?
        .build_column(py, build, col)
}

/// The default target of a frame or row after bare-export admission.
struct MatrixPlan<'py> {
    target: DefaultTarget<'py>,
    cells: usize,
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
        let bare = if masked {
            BareAdmission::Skip
        } else {
            BareAdmission::Check
        };
        let target = DefaultTarget::resolve(cols, fill, bare)?;
        let itemsize = target.dtype().map_or(size_of::<usize>(), source_dtype_size);
        let cells = admit_shape(&[height, cols.len()], itemsize)?;
        let mut buffers = ExportPlan::new(cells);
        target.plan(&mut buffers, py, cols, cells)?;
        if masked {
            buffers.hold(Buffer::Mask(cells));
        }
        Ok(Self { target, cells, buffers })
    }
}

fn matrix_cells<T>(
    cols: &[Column],
    height: usize,
    cells: usize,
    mut value: impl FnMut(&Column, usize) -> T,
) -> PyResult<Vec<T>> {
    if cols.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = volas_core::reserve_rows(cells, "NumPy matrix cells").map_err(pyerr)?;
    for row in 0..height {
        out.extend(cols.iter().map(|col| value(col, row)));
    }
    Ok(out)
}

pub(crate) fn matrix_plan<'py>(
    py: Python<'py>,
    cols: &[Column],
    height: usize,
    fill: Option<&Bound<'py, PyAny>>,
) -> PyResult<ExportPlan> {
    Ok(MatrixPlan::new(py, cols, height, fill, false)?.buffers)
}

pub(crate) fn matrix_to_numpy<'py>(
    py: Python<'py>,
    cols: &[Column],
    height: usize,
    fill: Option<&Bound<'py, PyAny>>,
    budget: &volas_core::MemoryBudget,
) -> PyResult<Bound<'py, PyAny>> {
    let MatrixPlan { target, cells, buffers } = MatrixPlan::new(py, cols, height, fill, false)?;
    let mut build = buffers.admit_in("NumPy matrix cells", budget)?;
    let out = target.build_matrix(py, &mut build, cols, height, cells)?;
    build.finish()?;
    Ok(out)
}

pub(crate) fn masked_plan(
    py: Python<'_>,
    cols: &[Column],
    height: usize,
    frame: bool,
) -> PyResult<ExportPlan> {
    if frame {
        return Ok(MatrixPlan::new(py, cols, height, None, true)?.buffers);
    }
    let col = &cols[0];
    let mut plan = ExportPlan::new(height);
    if col.dtype() == DType::Utf8 {
        plan.object_array(height, crate::pyheap::cell_objects(py, col)?);
    } else {
        plan.hold(Buffer::Values {
            cells: height,
            itemsize: source_dtype_size(col.dtype()),
        });
    }
    plan.hold(Buffer::Mask(height));
    Ok(plan)
}

pub(crate) fn to_masked<'py>(
    py: Python<'py>,
    cols: &[Column],
    height: usize,
    frame: bool,
) -> PyResult<Bound<'py, PyAny>> {
    to_masked_in(py, cols, height, frame, &volas_core::MemoryBudget::host_default())
}

pub(crate) fn to_masked_in<'py>(
    py: Python<'py>,
    cols: &[Column],
    height: usize,
    frame: bool,
    budget: &volas_core::MemoryBudget,
) -> PyResult<Bound<'py, PyAny>> {
    let (data, mask) = if frame {
        let MatrixPlan { target, cells, buffers } = MatrixPlan::new(py, cols, height, None, true)?;
        let mut build = buffers.admit_in("masked array cells", budget)?;
        let data = target.build_matrix(py, &mut build, cols, height, cells)?;
        let mask = build.values_matrix(
            py,
            || matrix_cells(cols, height, cells, |col, row| !col.is_valid(row)),
            height,
            cols.len(),
        )?;
        build.finish()?;
        (data, mask)
    } else {
        let col = &cols[0];
        let plan = masked_plan(py, cols, height, false)?;
        let mut build = plan.admit_in("masked array cells", budget)?;
        let data = build_default(py, &mut build, col, None)?;
        let mask = build.mask(py, col)?;
        build.finish()?;
        (data, mask)
    };
    let kwargs = pyo3::types::PyDict::new(py);
    kwargs.set_item("mask", mask)?;
    kwargs.set_item("copy", false)?;
    kwargs.set_item("shrink", false)?;
    py.import("numpy.ma")?
        .getattr("MaskedArray")?
        .call((data,), Some(&kwargs))
}

pub(super) fn object_export_plan(
    py: Python<'_>,
    cols: &[Column],
    height: usize,
) -> PyResult<ExportPlan> {
    let cells = admit_shape(&[height, cols.len()], size_of::<usize>())?;
    let mut plan = ExportPlan::new(cells);
    list_objects(py, &mut plan, cols, cells)?;
    Ok(plan)
}

fn list_objects(
    py: Python<'_>,
    plan: &mut ExportPlan,
    cols: &[Column],
    cells: usize,
) -> PyResult<()> {
    let objects = cols
        .iter()
        .map(|col| crate::pyheap::cell_objects(py, col))
        .sum::<PyResult<u128>>()?;
    plan.object_array(cells, objects);
    Ok(())
}

pub(super) fn object_array<'py>(
    py: Python<'py>,
    build: &mut Build,
    cols: &[Column],
    height: usize,
    frame: bool,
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
    if frame {
        array.call_method1("reshape", ((height, width),))
    } else {
        Ok(array)
    }
}

/// Fill NumPy holes, preserving a Timestamp's UTC nanoseconds for datetime64.
pub(crate) fn set_numpy_missing<'py>(
    destination: &Bound<'py, PyAny>,
    mask: &Bound<'py, PyAny>,
    value: &Bound<'py, PyAny>,
) -> PyResult<()> {
    if let Some(stamp) = crate::convert::borrowed::<crate::scalar::PyTimestamp>(value)? {
        if crate::array_like::dtype_kind(destination)?
            == Some(crate::array_like::NumpyKind::Instant)
        {
            let py = destination.py();
            let scalar = crate::scalar::numpy_module(py)?
                .call_method1("datetime64", (stamp.ns, "ns"))?;
            return destination.set_item(mask, scalar);
        }
    }
    destination.set_item(mask, value)
}

pub(crate) fn requested_descr<'py>(
    py: Python<'py>,
    spec: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArrayDescr>> {
    use pyo3::exceptions::{PyTypeError, PyValueError};
    let supplied = explicit::dtype_attribute(spec)?;
    let dtype = supplied.as_ref().unwrap_or(spec);
    let parsed = crate::scalar::numpy_module(py)?.call_method1("dtype", (dtype,)).or_else(|err| {
        if err.traceback(py).is_none() && (err.is_instance_of::<PyTypeError>(py) || err.is_instance_of::<PyValueError>(py)) {
            let repr = spec.repr()?;
            return Err(pyerr(volas_core::VolasError::UnsupportedDType(format!("unknown dtype {repr}"))));
        }
        Err(err)
    })?;
    let descr = parsed.cast_into::<PyArrayDescr>()?;
    crate::export_target::reject_void_dtype(&descr)?;
    Ok(descr)
}

struct NumpyExport<'py, 'a>(Python<'py>, &'a mut Build, &'a volas_core::MemoryBudget);

impl<'py> ColumnExport for NumpyExport<'py, '_> {
    type Output = PyResult<Bound<'py, PyAny>>;

    fn f64(self, v: ColumnBuffer<f64>, valid: &Validity) -> Self::Output {
        self.float_values(v, valid, f64::NAN)
    }
    fn f32(self, v: ColumnBuffer<f32>, valid: &Validity) -> Self::Output {
        self.float_values(v, valid, f32::NAN)
    }
    fn i64(self, v: ColumnBuffer<i64>, _: &Validity) -> Self::Output {
        self.values(v)
    }
    fn i32(self, v: ColumnBuffer<i32>, _: &Validity) -> Self::Output {
        self.values(v)
    }
    fn bool(self, v: ColumnBuffer<bool>, _: &Validity) -> Self::Output {
        self.values(v)
    }
    fn str(self, v: &StrBuffer, valid: &Validity) -> Self::Output {
        string_array(self.0, self.1, v, valid)
    }
    fn datetime(self, v: ColumnBuffer<i64>, _: &Validity) -> Self::Output {
        self.values(v)?.call_method1("view", ("datetime64[ns]",))
    }
}

impl<'py> NumpyExport<'py, '_> {
    fn float_values<T: numpy::Element + volas_core::Element + Copy + Send + Sync>(
        self,
        v: ColumnBuffer<T>,
        valid: &Validity,
        nan: T,
    ) -> PyResult<Bound<'py, PyAny>> {
        let n = v.len();
        self.1.values(
            self.0,
            || {
                let mut values = v.into_vec_in_budget(self.2, "NumPy array cells").map_err(pyerr)?;
                valid.fill_missing(&mut values, nan);
                Ok(values)
            },
            n,
        )
    }

    fn values<T: numpy::Element + volas_core::Element + Send + Sync>(
        self,
        v: ColumnBuffer<T>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let n = v.len();
        self.1.values(self.0, || v.into_vec_in_budget(self.2, "NumPy array cells").map_err(pyerr), n)
    }
}

/// A text column as an object array with the NA singleton in its missing slots.
fn string_array<'py>(
    py: Python<'py>,
    build: &mut Build,
    v: &StrBuffer,
    valid: &Validity,
) -> PyResult<Bound<'py, PyAny>> {
    build.object_array(py, v.len(), |i| {
        Ok(if valid.is_valid(i) {
            crate::pyheap::text_object(py, v.get(i))?.unbind()
        } else {
            na(py)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::exceptions::PyMemoryError;
    use pyo3::types::PyString;
    use volas_core::{Index, IndexKind, Tz};

    #[test]
    fn matrix_export_uses_one_row_major_destination() {
        use numpy::{PyArrayMethods, PyUntypedArrayMethods};

        crate::entry_budget::initialize();
        Python::attach(|py| {
            let n = 30_000;
            let cols = vec![Column::f64(vec![1.0; n]), Column::f64(vec![-0.0; n])];
            let source = volas_core::DataFrame::new(vec!["high".into(), "low".into()], cols, None).unwrap();
            let frame = crate::frame::PyDataFrame::plain(source).unwrap();
            let export = || frame.to_numpy(py, None, None).unwrap();
            let _ = export();
            let (array, calls, bytes) = crate::entry_budget::measure_layout(
                n * 2 * size_of::<f64>(), align_of::<f64>(),
                export,
            );
            assert_eq!((calls, bytes), (1, 480_000));
            let array = array.cast::<numpy::PyArray2<f64>>().unwrap();
            assert_eq!(array.shape(), &[n, 2]);
            assert!(array.is_c_contiguous());
            let handle = array.readonly();
            let values = handle.as_slice().unwrap();
            assert_eq!(values[1].to_bits(), (-0.0f64).to_bits());
            assert_eq!(size_of_val(values), 480_000);
            assert!(values.chunks_exact(2).all(|row| row[0] == 1.0 && row[1].to_bits() == (-0.0f64).to_bits()));

            let (_, allocations) = crate::entry_budget::measure_native_matrix(export);
            let metadata = crate::export_plan::one_buffer_plan_metadata();
            assert_eq!(allocations.0, 1 + metadata.0);
            assert_eq!(allocations.1, 480_000 + metadata.1);
        });
    }

    #[test]
    fn mixed_row_major_export_preserves_float_words_and_ignores_missing_integer_payload() {
        use numpy::{PyArrayMethods, PyUntypedArrayMethods};

        crate::entry_budget::initialize();
        Python::attach(|py| {
            let dtype = PyString::new(py, "float64").into_any();
            let valid = Validity::from_valid_iter(2, [false, true]).unwrap();
            let integers = Column::from_i64_buffer(vec![i64::MAX, 1 << 53].into(), valid).unwrap();
            let columns = [integers, Column::f64(vec![-0.0, 1.5])];
            let matrix = columns_to_numpy_with(
                py, &columns, ColumnNames::Single(None), 2, &dtype, None, true,
            ).unwrap();
            let matrix = matrix.cast::<numpy::PyArray2<f64>>().unwrap();
            assert_eq!(matrix.shape(), &[2, 2]);
            let matrix = matrix.readonly();
            let values = matrix.as_slice().unwrap();
            assert!(values[0].is_nan());
            assert_eq!(values[1].to_bits(), (-0.0f64).to_bits());
            assert_eq!(values[2], (1_u64 << 53) as f64);
            assert_eq!(values[3], 1.5);

            let nan = f64::from_bits(0xfff8_0000_0000_0024);
            let columns = [
                Column::f64(vec![-0.0, nan, 1.0]),
                Column::f32(vec![-0.0, f32::NAN, f32::from_bits(1)]),
                Column::i64_from_options([Some(1 << 53), None, Some(-2)]),
                Column::bool_from_options([None, Some(false), Some(true)]),
            ];
            let matrix = columns_to_numpy_with(
                py, &columns, ColumnNames::Single(None), 3, &dtype, None, true,
            ).unwrap();
            let matrix = matrix.cast::<numpy::PyArray2<f64>>().unwrap();
            assert_eq!(matrix.shape(), &[3, 4]);
            let expected = [
                -0.0, -0.0, (1_u64 << 53) as f64, f64::NAN,
                nan, f64::NAN, f64::NAN, 0.0,
                1.0, 2.0f64.powi(-149), -2.0, 1.0,
            ];
            assert!(matrix.readonly().as_slice().unwrap().iter().map(|value| value.to_bits())
                .eq(expected.map(f64::to_bits)));
        });
    }

    #[test]
    fn export_allocations_return_memory_error_when_allocator_refuses() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let n = 1024;
            let cols = [Column::f64(vec![1.0; n]), Column::f64(vec![2.0; n])];
            let (res, fired) = crate::entry_budget::refuse_next_layout(
                2 * n * size_of::<f64>(),
                align_of::<f64>(),
                || matrix_to_numpy(py, &cols, n, None, &volas_core::MemoryBudget::host_default()),
            );
            assert!(fired, "expected matrix_cells allocation to hit refusal");
            assert!(res.unwrap_err().is_instance_of::<PyMemoryError>(py));

            let col = Column::f64(vec![1.0; n]);
            let mut build = masked_plan(py, std::slice::from_ref(&col), n, false)
                .unwrap()
                .admit("test masked")
                .unwrap();
            let (res, fired) = crate::entry_budget::refuse_next_layout(
                n * size_of::<f64>(),
                align_of::<f64>(),
                || build_default(py, &mut build, &col, None),
            );
            assert!(fired, "expected encoded allocation to hit refusal");
            assert!(res.unwrap_err().is_instance_of::<PyMemoryError>(py));

            let dt_index = Index::new(
                None,
                IndexKind::Datetime((0..n as i64).collect::<Vec<_>>().into(), Tz::Naive),
            )
            .unwrap();
            let (res, fired) = crate::entry_budget::refuse_next_layout(
                n * size_of::<i64>(),
                align_of::<i64>(),
                || crate::convert::index_values(py, &dt_index),
            );
            assert!(fired, "expected datetime index copy to hit refusal");
            assert!(res.unwrap_err().is_instance_of::<PyMemoryError>(py));

            let i32_col = Column::i32(vec![1; n]);
            let (res, fired) = crate::entry_budget::refuse_next_layout(
                n * size_of::<f64>(),
                align_of::<f64>(),
                || encoded_f64(&i32_col, f64::NAN),
            );
            assert!(fired, "expected encoded_f64 allocation to hit refusal");
            assert!(res.unwrap_err().is_instance_of::<PyMemoryError>(py));

            let (res, fired) = crate::entry_budget::refuse_next_layout(
                n * size_of::<i64>(),
                align_of::<i64>(),
                || encoded_i64(&i32_col, 0),
            );
            assert!(fired, "expected encoded_i64 allocation to hit refusal");
            assert!(res.unwrap_err().is_instance_of::<PyMemoryError>(py));

            let (res, fired) = crate::entry_budget::refuse_next_layout(
                n * size_of::<bool>(),
                align_of::<bool>(),
                || i32_col.validity_mask(false).map_err(pyerr),
            );
            assert!(fired, "expected validity_mask(false) allocation to hit refusal");
            assert!(res.unwrap_err().is_instance_of::<PyMemoryError>(py));
        });
    }
}
