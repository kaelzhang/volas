//! Flexible export targets: the descriptor an unsized text / byte-string or a
//! generic-unit datetime request resolves to, and the plan of the conversion
//! that writes it.
//!
//! The explicit-dtype export owner (`numpy_export::columns_to_numpy_with`)
//! routes every column, resolves the descriptor and plans the whole working
//! set here ([`plan`]), which it admits before it prepares any row-sized array. Width and units come from
//! the cells the conversion keeps. Borrowed text is measured in place. Only a
//! cell whose NumPy spelling decides the result (a non-ASCII byte string, a
//! datetime unit) takes a one-cell conversion. A typed source column resolves
//! from an empty array of its own dtype, because NumPy sizes those casts by
//! dtype alone.
use numpy::datetime::{units::Nanoseconds, Datetime};
use numpy::{PyArrayDescr, PyArrayDescrMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyString, PyTuple};
use volas_core::{Column, ColumnView};

use super::{ExportTarget, TextCells};
use crate::array_like::NumpyKind;
use crate::export_plan::{Buffer, ExportPlan};
use crate::numpy_array::{admit_shape, from_vec, object_1d};

/// How one column reaches a converted target, decided before any of its cells
/// are prepared.
#[derive(Clone, Copy)]
pub(crate) struct Route {
    /// Missing cells are separated by a mask and never converted.
    pub(crate) masked: bool,
    /// Cells converted: the present cells of a masked column, else every cell.
    pub(crate) kept: usize,
    /// A float cell names no instant (an infinity). It reaches NumPy as `NaN`,
    /// which it casts to `NaT`, never to a range bound.
    pub(crate) unbounded: bool,
    /// A wholly missing column can be filled through a slice without a mask.
    pub(crate) fill_entirely: bool,
}

impl Route {
    pub(crate) fn of(col: &Column, target: ExportTarget, filled: bool, missing: &dyn Fn() -> bool) -> Self {
        // Native floats and datetimes already carry their default NA in-band.
        // Mask only when a fill or a different missing representation needs it.
        let separate = filled
            || matches!(col.view(), ColumnView::I64(..) | ColumnView::I32(..) | ColumnView::Bool(..) | ColumnView::Str(..))
            || (target == ExportTarget::Float && matches!(col.view(), ColumnView::Datetime(_)));
        let masked = separate && missing();
        let kept = if masked { col.len() - col.null_count() } else { col.len() };
        // The cells are read, not the missing fact: a conversion teaches the
        // buffer nothing.
        let unbounded = target == ExportTarget::Temporal
            && match col.view() {
                ColumnView::F64(v) => v.known_has_nonfinite() != Some(false) && v.iter().any(|x| x.is_infinite()),
                ColumnView::F32(v) => v.known_has_nonfinite() != Some(false) && v.iter().any(|x| x.is_infinite()),
                _ => false,
            };
        Self { masked, kept, unbounded, fill_entirely: false }
    }
}

/// The NumPy dtype of the cells a column converts from: its typed cells, or
/// Python objects for text. The export owner builds its source arrays in
/// exactly this representation.
pub(crate) fn source_dtype<'py>(py: Python<'py>, col: &Column) -> Bound<'py, PyArrayDescr> {
    match col.view() {
        ColumnView::F64(_) => numpy::dtype::<f64>(py),
        ColumnView::F32(_) => numpy::dtype::<f32>(py),
        ColumnView::I64(..) => numpy::dtype::<i64>(py),
        ColumnView::I32(..) => numpy::dtype::<i32>(py),
        ColumnView::Bool(..) => numpy::dtype::<bool>(py),
        ColumnView::Str(..) => numpy::dtype::<Py<PyAny>>(py),
        ColumnView::Datetime(_) => numpy::dtype::<Datetime<Nanoseconds>>(py),
    }
}

/// The default missing cell of a masked column before conversion: `None` for
/// text, `NaN` otherwise.
pub(crate) fn default_missing<'py>(py: Python<'py>, col: &Column) -> PyResult<Bound<'py, PyAny>> {
    Ok(if matches!(col.view(), ColumnView::Str(..)) {
        object_1d(py, 1, |_| Ok(py.None()))?.into_any()
    } else {
        from_vec(py, vec![f64::NAN])?.into_any()
    })
}

// The reusable object slot, empty array, scalar result array, and descriptors
// can coexist. A text probe also holds one boxed cell and its encoded result.
const PROBE_OVERHEAD: u128 = 128 * size_of::<usize>() as u128;

fn probe<T>(payload: usize, operation: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
    let slot = Buffer::Objects(1);
    let mut plan = ExportPlan::new(1);
    plan.priced(slot, PROBE_OVERHEAD + 8 * payload as u128);
    let mut build = plan.admit("NumPy dtype probe")?;
    let result = build.constructed(&[slot], operation)?;
    build.finish()?;
    Ok(result)
}

fn converted_text<'py>(
    cell: &Bound<'py, PyAny>, value: &str, requested: &Bound<'py, PyArrayDescr>,
) -> PyResult<Bound<'py, PyArrayDescr>> {
    probe(value.len(), || {
        cell.set_item(0, value)?;
        let result = converted(cell, requested);
        let cleared = cell.set_item(0, cell.py().None());
        let dtype = result?;
        cleared?;
        Ok(dtype)
    })
}

/// The dtype NumPy gives `cells` converted to `requested`.
fn converted<'py>(cells: &Bound<'py, PyAny>, requested: &Bound<'py, PyArrayDescr>) -> PyResult<Bound<'py, PyArrayDescr>> {
    Ok(cells.call_method1("astype", (requested,))?.getattr("dtype")?.cast_into::<PyArrayDescr>()?)
}

pub(crate) fn generic_time_unit(dtype: &Bound<'_, PyArrayDescr>) -> PyResult<bool> {
    if ExportTarget::of(dtype)? != ExportTarget::Temporal {
        return Ok(false);
    }
    let unit = dtype.py().import("numpy")?.call_method1("datetime_data", (dtype,))?.get_item(0)?;
    Ok(unit.extract::<String>()? == "generic")
}

fn fixed_text_width<'py, 'a>(
    requested: &Bound<'py, PyArrayDescr>, cell: &Bound<'py, PyAny>, mut kept: impl Iterator<Item = &'a str>,
) -> PyResult<usize> {
    match NumpyKind::of_dtype(requested) {
        // NumPy sizes Unicode in code points, Python's `len`.
        NumpyKind::FixedText => Ok(kept.map(|s| s.chars().count()).max().unwrap_or(0)),
        NumpyKind::Bytes => kept.try_fold(0usize, |width, s| {
            // NumPy decides how non-ASCII text encodes as bytes.
            let size = if s.is_ascii() { s.len() } else { converted_text(cell, s, requested)?.itemsize() };
            Ok(width.max(size))
        }),
        NumpyKind::Bool | NumpyKind::Signed | NumpyKind::Unsigned | NumpyKind::Float | NumpyKind::Complex
        | NumpyKind::Instant | NumpyKind::Duration | NumpyKind::VarText | NumpyKind::Void | NumpyKind::Object
        | NumpyKind::Other => Err(PyTypeError::new_err(format!("expected a fixed-width NumPy text dtype, got {requested}"))),
    }
}

/// The descriptors whose NumPy result is the written target, each kept once.
struct Descriptors<'py>(Vec<Bound<'py, PyArrayDescr>>);

impl<'py> Descriptors<'py> {
    fn add(&mut self, descr: Bound<'py, PyArrayDescr>) {
        if !self.0.iter().any(|seen| seen.is_equiv_to(&descr)) {
            self.0.push(descr);
        }
    }
}

/// The descriptor written: `requested` itself when it is fully specified, else
/// NumPy's common result of every column's converted cells and, for text, of
/// the cell that replaces a masked missing one. Prepares no row-sized array.
pub(crate) fn resolve<'py>(
    requested: &Bound<'py, PyArrayDescr>,
    target: ExportTarget,
    cols: &[Column],
    routes: &[Route],
    na_value: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArrayDescr>> {
    let py = requested.py();
    let np = py.import("numpy")?;
    // A fully specified descriptor already is the common target. Promotion
    // would normalize explicit byte order (notably unit datetime / timedelta).
    let infer = requested.itemsize() == 0 || generic_time_unit(requested)?;
    if !infer || cols.is_empty() {
        return Ok(requested.clone());
    }
    // One reusable object cell: the bounded conversion of a value-dependent cell.
    let cell = probe(0, || object_1d(py, 1, |_| Ok(py.None())))?.into_any();
    let mut descriptors = Descriptors(Vec::new());
    for (col, route) in cols.iter().zip(routes) {
        // An empty array of the source dtype carries NumPy's own minimum.
        descriptors.add(probe(0, || {
            let empty = np.call_method1("empty", (0, source_dtype(py, col)))?;
            converted(&empty, requested)
        })?);
        let ColumnView::Str(text, valid) = col.view() else { continue };
        // A masked column converts only its present cells; an unmasked one
        // has no missing cell.
        let kept = text.iter().enumerate().filter(|&(i, _)| !route.masked || valid.is_valid(i)).map(|(_, s)| s);
        match target {
            ExportTarget::UnsizedText => {
                let width = fixed_text_width(requested, &cell, kept)?;
                if width > 0 {
                    descriptors.add(probe(0, || Ok(np.call_method1("dtype", ((requested, width),))?.cast_into::<PyArrayDescr>()?))?);
                }
            }
            ExportTarget::Temporal => {
                // NumPy reads the unit each spelling names.
                for s in kept {
                    descriptors.add(converted_text(&cell, s, requested)?);
                }
            }
            _ => {}
        }
    }
    if target == ExportTarget::UnsizedText && routes.iter().any(|route| route.masked) {
        if let Some(nv) = na_value {
            let payload = if let Ok(text) = nv.cast::<PyString>() {
                text.len()?.saturating_mul(4)
            } else {
                nv.cast::<PyBytes>().map_or(0, |bytes| bytes.as_bytes().len())
            };
            descriptors.add(probe(payload, || {
                cell.set_item(0, nv)?;
                converted(&cell, requested)
            })?);
        } else {
            for (col, _) in cols.iter().zip(routes).filter(|(_, route)| route.masked) {
                descriptors.add(probe(0, || converted(&default_missing(py, col)?, requested))?);
            }
        }
    }
    let descriptor_slots = descriptors.0.len().saturating_mul(size_of::<usize>());
    probe(descriptor_slots, || Ok(np.call_method1("result_type", PyTuple::new(py, descriptors.0)?)?.cast_into::<PyArrayDescr>()?))
}

/// The plan of a converted export ([`crate::export_plan`]), every buffer in the
/// order the owner builds it: the destination first (unless the export is
/// `direct`, whose only column's conversion is the output), then each column's
/// working set, released before the next column begins. A column holds its
/// missing mask throughout. A column written directly ([`TextCells`]) holds
/// nothing else. Any other column's source cells are a typed copy of its kept
/// cells, or, for text, its kept cells boxed as str objects
/// ([`crate::pyheap::text_objects`]) in an object array; they are released once
/// converted (a source already of the target dtype is its own conversion).
/// The converted cells are then written through the in-place inverse of the
/// mask. A wholly missing column is filled without a mask or converted cells.
pub(crate) fn plan(
    py: Python<'_>,
    shape: &[usize],
    resolved: &Bound<'_, PyArrayDescr>,
    cols: &[Column],
    routes: &[Route],
    writes: &[Option<TextCells>],
    direct: bool,
) -> PyResult<ExportPlan> {
    let itemsize = resolved.itemsize();
    // A zero-cell output holds nothing, whatever its item; NumPy still
    // validates its shape.
    let cells = if shape.contains(&0) { 0 } else { admit_shape(shape, itemsize)? };
    let height = shape[0];
    let mut plan = ExportPlan::new(cells);
    if !direct {
        plan.hold(Buffer::Values { cells, itemsize });
    }
    for ((col, route), write) in cols.iter().zip(routes).zip(writes) {
        if route.fill_entirely {
            continue;
        }
        let mask = route.masked.then(|| plan.hold(Buffer::Mask(height)));
        if write.is_none() {
            let source = match col.view() {
                ColumnView::Str(text, valid) => plan.boxed_array(route.kept, crate::pyheap::text_objects(py, text, valid)?).to_vec(),
                _ => vec![plan.hold(Buffer::Values { cells: route.kept, itemsize: source_dtype(py, col).itemsize() })],
            };
            let held = if source_dtype(py, col).is_equiv_to(resolved) {
                source
            } else {
                let converted = plan.hold(Buffer::Values { cells: route.kept, itemsize });
                source.into_iter().for_each(|listed| plan.release(listed));
                vec![converted]
            };
            if direct {
                // The conversion is the output, held past the export.
                return Ok(plan);
            }
            held.into_iter().for_each(|listed| plan.release(listed));
        }
        if let Some(mask) = mask {
            plan.release(mask);
        }
    }
    Ok(plan)
}
