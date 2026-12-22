//! Column-to-NumPy export: consuming and borrowing export, explicit dtype /
//! `na_value` conversion, and NumPy array protocol helpers. Every export here
//! builds from the plan it admits ([`crate::export_plan`]).

use std::mem::MaybeUninit;

use numpy::datetime::{units::Nanoseconds, Datetime};
use numpy::{PyArrayDescr, PyArrayDescrMethods};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt};
use volas_core::budget::MemoryBudget;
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
    array_dtype, column_to_numpy_with, columns_to_numpy_with, ColumnNames, ExplicitTarget,
};

pub(super) type Instant = Datetime<Nanoseconds>;

/// Move a fresh result into NumPy, encoding missing float cells in its owned buffer.
pub(crate) fn column_into_numpy<'py>(
    py: Python<'py>, col: Column, budget: &MemoryBudget,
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

pub(crate) fn column_to_numpy_in<'py>(
    py: Python<'py>,
    col: &Column,
    fill: Option<&Bound<'py, PyAny>>,
    budget: &MemoryBudget,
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

fn consumes_native(col: &Column) -> bool {
    col.dtype() != DType::Utf8 && (!col.has_missing() || col.dtype().is_float())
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
        macro_rules! typed_matrix {
            ($view:ident, $missing:expr) => {{
                let missing = $missing;
                build.values_matrix(
                    py,
                    || {
                        homogeneous_matrix(cols, height, cells, missing, |col| {
                            let ColumnView::$view(values, valid) = col.view() else {
                                unreachable!()
                            };
                            (values, valid)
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
                || matrix_f64(cols, height, cells, missing),
                height,
                width,
            ),
            Self::F32(missing) => typed_matrix!(F32, missing),
            Self::I64(missing) => build.values_matrix(
                py,
                || matrix_i64(cols, height, cells, missing),
                height,
                width,
            ),
            Self::I32(missing) => typed_matrix!(I32, missing),
            Self::Bool(missing) => typed_matrix!(Bool, missing),
            Self::Datetime(missing) => {
                typed_matrix!(Datetime, missing)?.call_method1("view", ("datetime64[ns]",))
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

fn encoded_map<S: Copy, T: Copy>(
    values: &[S],
    valid: &Validity,
    missing: T,
    mut map: impl FnMut(S) -> T,
) -> PyResult<Vec<T>> {
    let mut out = Vec::new();
    crate::errors::reserve_exact_vec(&mut out, values.len(), "export column cells")?;
    if valid.has_nulls() {
        out.extend(values.iter().enumerate().map(|(row, &val)| {
            if valid.is_valid(row) {
                map(val)
            } else {
                missing
            }
        }));
    } else {
        out.extend(values.iter().map(|&val| map(val)));
    }
    Ok(out)
}

fn encoded_f64(col: &Column, missing: f64) -> PyResult<Vec<f64>> {
    match col.view() {
        ColumnView::F64(v, valid) => encoded(v, valid, missing),
        ColumnView::F32(v, valid) => encoded_map(v, valid, missing, f64::from),
        ColumnView::I32(v, valid) => encoded_map(v, valid, missing, f64::from),
        ColumnView::I64(v, valid) => encoded_map(v, valid, missing, |x| x as f64),
        _ => unreachable!(),
    }
}

fn encoded_i64(col: &Column, missing: i64) -> PyResult<Vec<i64>> {
    match col.view() {
        ColumnView::I64(v, valid) => encoded(v, valid, missing),
        ColumnView::I32(v, valid) => encoded_map(v, valid, missing, i64::from),
        _ => unreachable!(),
    }
}

const MATRIX_ROW_BLOCK: usize = 64;

#[inline]
fn fill_dense_fixed<T: Copy, const W: usize>(
    slices: &[&[T]],
    height: usize,
    dst: &mut [MaybeUninit<T>],
) {
    assert_eq!(slices.len(), W);
    assert_eq!(dst.len(), height * W);
    let cols: [&[T]; W] = std::array::from_fn(|c| &slices[c][..height]);
    let mut out = dst.as_mut_ptr();
    for row in 0..height {
        // SAFETY: `cols[c].len() == height > row` and `dst.len() == height * W`, so
        // `out.add(c)` for `c < W` is strictly in bounds and the final `out.add(W)`
        // reaches one-past-the-end.
        unsafe {
            for (c, col) in cols.iter().enumerate() {
                (*out.add(c)).write(*col.get_unchecked(row));
            }
            out = out.add(W);
        }
    }
}

#[inline]
fn write_strided_copy<T: Copy>(
    tile: &mut [MaybeUninit<T>],
    width: usize,
    col: usize,
    src: &[T],
) {
    assert!(col < width);
    assert_eq!(tile.len(), src.len() * width);
    let ptr = tile.as_mut_ptr();
    // SAFETY: `col < width` and `tile.len() == src.len() * width`, so every
    // `i * width + col` is strictly `< tile.len()`.
    unsafe {
        for (i, &val) in src.iter().enumerate() {
            (*ptr.add(i * width + col)).write(val);
        }
    }
}

#[inline]
fn write_strided_map<S: Copy, T>(
    tile: &mut [MaybeUninit<T>],
    width: usize,
    col: usize,
    src: &[S],
    mut map: impl FnMut(S) -> T,
) {
    assert!(col < width);
    assert_eq!(tile.len(), src.len() * width);
    let ptr = tile.as_mut_ptr();
    // SAFETY: `col < width` and `tile.len() == src.len() * width`, so every
    // `i * width + col` is strictly `< tile.len()`.
    unsafe {
        for (i, &val) in src.iter().enumerate() {
            (*ptr.add(i * width + col)).write(map(val));
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn write_strided_nullable<S: Copy, T: Copy>(
    tile: &mut [MaybeUninit<T>],
    width: usize,
    col: usize,
    src: &[S],
    valid: &Validity,
    row_offset: usize,
    missing: T,
    mut map: impl FnMut(S) -> T,
) {
    assert!(col < width);
    assert_eq!(tile.len(), src.len() * width);
    let ptr = tile.as_mut_ptr();
    // SAFETY: `col < width` and `tile.len() == src.len() * width`, so every
    // `i * width + col` is strictly `< tile.len()`.
    unsafe {
        for (i, &val) in src.iter().enumerate() {
            let cell = if valid.is_valid(row_offset + i) {
                map(val)
            } else {
                missing
            };
            (*ptr.add(i * width + col)).write(cell);
        }
    }
}

fn fill_dense_blocked<T: Copy>(
    slices: &[&[T]],
    height: usize,
    width: usize,
    dst: &mut [MaybeUninit<T>],
) {
    assert_eq!(slices.len(), width);
    assert_eq!(dst.len(), height * width);
    for r0 in (0..height).step_by(MATRIX_ROW_BLOCK) {
        let block = (height - r0).min(MATRIX_ROW_BLOCK);
        let tile = &mut dst[r0 * width..(r0 + block) * width];
        for (c, &src) in slices.iter().enumerate() {
            write_strided_copy(tile, width, c, &src[r0..r0 + block]);
        }
    }
}

fn dense_matrix<T: Copy>(slices: &[&[T]], height: usize, cells: usize) -> PyResult<Vec<T>> {
    let width = slices.len();
    if cells == 0 || width == 0 || height == 0 {
        return Ok(Vec::new());
    }
    assert_eq!(cells, height * width);
    let mut out = Vec::new();
    crate::errors::reserve_exact_vec(&mut out, cells, "NumPy matrix cells")?;
    if width == 1 {
        out.extend_from_slice(&slices[0][..height]);
        return Ok(out);
    }
    let dst = &mut out.spare_capacity_mut()[..cells];
    match width {
        2 => fill_dense_fixed::<T, 2>(slices, height, dst),
        3 => fill_dense_fixed::<T, 3>(slices, height, dst),
        4 => fill_dense_fixed::<T, 4>(slices, height, dst),
        5 => fill_dense_fixed::<T, 5>(slices, height, dst),
        6 => fill_dense_fixed::<T, 6>(slices, height, dst),
        7 => fill_dense_fixed::<T, 7>(slices, height, dst),
        8 => fill_dense_fixed::<T, 8>(slices, height, dst),
        _ => fill_dense_blocked(slices, height, width, dst),
    }
    // SAFETY: Every slot in `dst` (`0..cells`, with `cells == height * width`)
    // was initialized above.
    unsafe { out.set_len(cells) };
    Ok(out)
}

fn dense_matrix_from<'a, T: Copy + 'a>(
    cols: &'a [Column],
    height: usize,
    cells: usize,
    mut slice_of: impl FnMut(&'a Column) -> &'a [T],
) -> PyResult<Vec<T>> {
    let width = cols.len();
    if width <= 8 {
        let mut stack: [&[T]; 8] = [&[]; 8];
        for (slot, col) in stack.iter_mut().zip(cols) {
            *slot = slice_of(col);
        }
        dense_matrix(&stack[..width], height, cells)
    } else {
        let mut slices = Vec::with_capacity(width);
        for col in cols {
            slices.push(slice_of(col));
        }
        dense_matrix(&slices, height, cells)
    }
}

fn homogeneous_matrix<'a, T: Copy + 'a>(
    cols: &'a [Column],
    height: usize,
    cells: usize,
    missing: T,
    mut unpack: impl FnMut(&'a Column) -> (&'a [T], &'a Validity),
) -> PyResult<Vec<T>> {
    let width = cols.len();
    if cells == 0 || width == 0 || height == 0 {
        return Ok(Vec::new());
    }
    if cols.iter().all(|col| !col.has_missing()) {
        return dense_matrix_from(cols, height, cells, |col| unpack(col).0);
    }
    assert_eq!(cells, height * width);
    let mut sources = Vec::with_capacity(width);
    for col in cols {
        let (values, valid) = unpack(col);
        sources.push((values, valid.has_nulls().then_some(valid)));
    }
    let mut out = Vec::new();
    crate::errors::reserve_exact_vec(&mut out, cells, "NumPy matrix cells")?;
    let dst = &mut out.spare_capacity_mut()[..cells];
    for r0 in (0..height).step_by(MATRIX_ROW_BLOCK) {
        let block = (height - r0).min(MATRIX_ROW_BLOCK);
        let tile = &mut dst[r0 * width..(r0 + block) * width];
        for (c, &(values, valid)) in sources.iter().enumerate() {
            let src = &values[r0..r0 + block];
            match valid {
                None => write_strided_copy(tile, width, c, src),
                Some(valid) => {
                    write_strided_nullable(tile, width, c, src, valid, r0, missing, |x| x)
                }
            }
        }
    }
    // SAFETY: Every `(r0 + dr, c)` slot in `dst` (`0..cells`) was initialized above.
    unsafe { out.set_len(cells) };
    Ok(out)
}

enum F64Col<'a> {
    F64(&'a [f64], Option<&'a Validity>),
    F32(&'a [f32], Option<&'a Validity>),
    I32(&'a [i32], Option<&'a Validity>),
    I64(&'a [i64], Option<&'a Validity>),
}

fn matrix_f64(
    cols: &[Column],
    height: usize,
    cells: usize,
    missing: f64,
) -> PyResult<Vec<f64>> {
    let width = cols.len();
    if cells == 0 || width == 0 || height == 0 {
        return Ok(Vec::new());
    }
    if cols
        .iter()
        .all(|col| col.dtype() == DType::F64 && !col.has_missing())
    {
        return dense_matrix_from(cols, height, cells, |col| {
            let ColumnView::F64(values, _) = col.view() else {
                unreachable!()
            };
            values
        });
    }
    assert_eq!(cells, height * width);
    let mut sources = Vec::with_capacity(width);
    for col in cols {
        let src = match col.view() {
            ColumnView::F64(v, valid) => F64Col::F64(v, valid.has_nulls().then_some(valid)),
            ColumnView::F32(v, valid) => F64Col::F32(v, valid.has_nulls().then_some(valid)),
            ColumnView::I32(v, valid) => F64Col::I32(v, valid.has_nulls().then_some(valid)),
            ColumnView::I64(v, valid) => F64Col::I64(v, valid.has_nulls().then_some(valid)),
            _ => unreachable!(),
        };
        sources.push(src);
    }
    let mut out = Vec::new();
    crate::errors::reserve_exact_vec(&mut out, cells, "NumPy matrix cells")?;
    let dst = &mut out.spare_capacity_mut()[..cells];
    for r0 in (0..height).step_by(MATRIX_ROW_BLOCK) {
        let block = (height - r0).min(MATRIX_ROW_BLOCK);
        let tile = &mut dst[r0 * width..(r0 + block) * width];
        for (c, src) in sources.iter().enumerate() {
            match *src {
                F64Col::F64(v, None) => write_strided_copy(tile, width, c, &v[r0..r0 + block]),
                F64Col::F64(v, Some(valid)) => write_strided_nullable(
                    tile, width, c, &v[r0..r0 + block], valid, r0, missing, |x| x,
                ),
                F64Col::F32(v, None) => {
                    write_strided_map(tile, width, c, &v[r0..r0 + block], f64::from)
                }
                F64Col::F32(v, Some(valid)) => write_strided_nullable(
                    tile, width, c, &v[r0..r0 + block], valid, r0, missing, f64::from,
                ),
                F64Col::I32(v, None) => {
                    write_strided_map(tile, width, c, &v[r0..r0 + block], f64::from)
                }
                F64Col::I32(v, Some(valid)) => write_strided_nullable(
                    tile, width, c, &v[r0..r0 + block], valid, r0, missing, f64::from,
                ),
                F64Col::I64(v, None) => {
                    write_strided_map(tile, width, c, &v[r0..r0 + block], |x| x as f64)
                }
                F64Col::I64(v, Some(valid)) => write_strided_nullable(
                    tile, width, c, &v[r0..r0 + block], valid, r0, missing, |x| x as f64,
                ),
            }
        }
    }
    // SAFETY: Every `(r0 + dr, c)` slot in `dst` (`0..cells`) was initialized above.
    unsafe { out.set_len(cells) };
    Ok(out)
}

enum I64Col<'a> {
    I64(&'a [i64], Option<&'a Validity>),
    I32(&'a [i32], Option<&'a Validity>),
}

fn matrix_i64(
    cols: &[Column],
    height: usize,
    cells: usize,
    missing: i64,
) -> PyResult<Vec<i64>> {
    let width = cols.len();
    if cells == 0 || width == 0 || height == 0 {
        return Ok(Vec::new());
    }
    if cols
        .iter()
        .all(|col| col.dtype() == DType::I64 && !col.has_missing())
    {
        return dense_matrix_from(cols, height, cells, |col| {
            let ColumnView::I64(values, _) = col.view() else {
                unreachable!()
            };
            values
        });
    }
    assert_eq!(cells, height * width);
    let mut sources = Vec::with_capacity(width);
    for col in cols {
        let src = match col.view() {
            ColumnView::I64(v, valid) => I64Col::I64(v, valid.has_nulls().then_some(valid)),
            ColumnView::I32(v, valid) => I64Col::I32(v, valid.has_nulls().then_some(valid)),
            _ => unreachable!(),
        };
        sources.push(src);
    }
    let mut out = Vec::new();
    crate::errors::reserve_exact_vec(&mut out, cells, "NumPy matrix cells")?;
    let dst = &mut out.spare_capacity_mut()[..cells];
    for r0 in (0..height).step_by(MATRIX_ROW_BLOCK) {
        let block = (height - r0).min(MATRIX_ROW_BLOCK);
        let tile = &mut dst[r0 * width..(r0 + block) * width];
        for (c, src) in sources.iter().enumerate() {
            match *src {
                I64Col::I64(v, None) => write_strided_copy(tile, width, c, &v[r0..r0 + block]),
                I64Col::I64(v, Some(valid)) => write_strided_nullable(
                    tile, width, c, &v[r0..r0 + block], valid, r0, missing, |x| x,
                ),
                I64Col::I32(v, None) => {
                    write_strided_map(tile, width, c, &v[r0..r0 + block], i64::from)
                }
                I64Col::I32(v, Some(valid)) => write_strided_nullable(
                    tile, width, c, &v[r0..r0 + block], valid, r0, missing, i64::from,
                ),
            }
        }
    }
    // SAFETY: Every `(r0 + dr, c)` slot in `dst` (`0..cells`) was initialized above.
    unsafe { out.set_len(cells) };
    Ok(out)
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
    let mut out = Vec::new();
    crate::errors::reserve_exact_vec(&mut out, values.len(), "export column cells")?;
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
    let mut out = Vec::new();
    crate::errors::reserve_exact_vec(&mut out, cells, "NumPy matrix cells")?;
    for row in 0..height {
        out.extend(cols.iter().map(|col| value(col, row)));
    }
    Ok(out)
}

pub(crate) fn matrix_to_numpy<'py>(
    py: Python<'py>,
    cols: &[Column],
    height: usize,
    fill: Option<&Bound<'py, PyAny>>,
    budget: &MemoryBudget,
) -> PyResult<Bound<'py, PyAny>> {
    let MatrixPlan { target, cells, buffers } = MatrixPlan::new(py, cols, height, fill, false)?;
    let mut build = buffers.admit_in("NumPy matrix cells", budget)?;
    let out = target.build_matrix(py, &mut build, cols, height, cells)?;
    build.finish()?;
    Ok(out)
}

mod masked;
pub(crate) use masked::*;

struct NumpyExport<'py, 'a>(Python<'py>, &'a mut Build, &'a MemoryBudget);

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
        let mut res = self.2.try_reserve(0, "NumPy array cells").map_err(pyerr)?;
        let (_hold, mut values) = {
            let (values, hold) = v
                .try_into_vec_funded(&mut res, "NumPy array cells")
                .map_err(pyerr)?;
            (hold, values)
        };
        valid.fill_missing(values.as_mut_slice(), nan);
        self.1.values(self.0, || Ok(values), n)
    }

    fn values<T: numpy::Element + volas_core::Element + Send + Sync>(
        self,
        v: ColumnBuffer<T>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let n = v.len();
        let mut res = self.2.try_reserve(0, "NumPy array cells").map_err(pyerr)?;
        let (_hold, values) = {
            let (values, hold) = v
                .try_into_vec_funded(&mut res, "NumPy array cells")
                .map_err(pyerr)?;
            (hold, values)
        };
        self.1.values(self.0, || Ok(values), n)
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
mod tests;
