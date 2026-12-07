//! Flexible export targets: the descriptor an unsized text / byte-string or a
//! generic-unit datetime request resolves to, and the first admission of the
//! conversion that writes it.
//!
//! The explicit-dtype export owner (`numpy_export::columns_to_numpy_with`)
//! routes every column, resolves the descriptor and admits the whole working
//! set here before it prepares any row-sized array. Width and units come from
//! the cells the conversion keeps. Borrowed text is measured in place. Only a
//! cell whose NumPy spelling decides the result (a non-ASCII byte string, a
//! datetime unit) takes a one-cell conversion. A typed source column resolves
//! from an empty array of its own dtype, because NumPy sizes those casts by
//! dtype alone.
use numpy::datetime::{units::Nanoseconds, Datetime};
use numpy::{PyArrayDescr, PyArrayDescrMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use volas_core::{Column, ColumnView};

use super::ExportTarget;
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
}

impl Route {
    pub(crate) fn of(col: &Column, target: ExportTarget, filled: bool, missing: &dyn Fn() -> bool) -> Self {
        // Native floats and datetimes already carry their default NA in-band.
        // Mask only when a fill or a different missing representation needs it.
        let separate = filled
            || (target != ExportTarget::Object
                && (matches!(col.view(), ColumnView::I64(..) | ColumnView::I32(..) | ColumnView::Bool(..) | ColumnView::Str(..))
                    || (target == ExportTarget::Float && matches!(col.view(), ColumnView::Datetime(_)))));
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
        Self { masked, kept, unbounded }
    }
}

/// The NumPy dtype of the cells a column converts from: its typed cells, or
/// Python objects for text and for an object target. The export owner builds
/// its source arrays in exactly this representation.
pub(crate) fn source_dtype<'py>(py: Python<'py>, col: &Column, target: ExportTarget) -> Bound<'py, PyArrayDescr> {
    if target == ExportTarget::Object {
        return numpy::dtype::<Py<PyAny>>(py);
    }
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

/// The dtype NumPy gives `cells` converted to `requested`.
fn converted<'py>(cells: &Bound<'py, PyAny>, requested: &Bound<'py, PyArrayDescr>) -> PyResult<Bound<'py, PyArrayDescr>> {
    Ok(cells.call_method1("astype", (requested,))?.getattr("dtype")?.cast_into::<PyArrayDescr>()?)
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
    let infer = requested.itemsize() == 0
        || (target == ExportTarget::Temporal
            && np.call_method1("datetime_data", (requested,))?.get_item(0)?.extract::<String>()? == "generic");
    if !infer || cols.is_empty() {
        return Ok(requested.clone());
    }
    // One reusable object cell: the bounded conversion of a value-dependent cell.
    let cell = object_1d(py, 1, |_| Ok(py.None()))?.into_any();
    let mut descriptors = Descriptors(Vec::new());
    for (col, route) in cols.iter().zip(routes) {
        // An empty array of the source dtype carries NumPy's own minimum.
        let empty = np.call_method1("empty", (0, source_dtype(py, col, target)))?;
        descriptors.add(converted(&empty, requested)?);
        let ColumnView::Str(text, valid) = col.view() else { continue };
        // A masked column converts only its present cells; an unmasked one
        // has no missing cell.
        let kept = text.iter().enumerate().filter(|&(i, _)| !route.masked || valid.is_valid(i)).map(|(_, s)| s);
        match target {
            ExportTarget::UnsizedText => {
                let unicode = requested.kind() == b'U';
                let mut width = 0usize;
                for s in kept {
                    width = width.max(if unicode {
                        // NumPy sizes Unicode in code points, Python's `len`.
                        s.chars().count()
                    } else if s.is_ascii() {
                        s.len()
                    } else {
                        // NumPy decides how a non-ASCII text encodes as bytes.
                        cell.set_item(0, s)?;
                        converted(&cell, requested)?.itemsize()
                    });
                }
                if width > 0 {
                    descriptors.add(np.call_method1("dtype", ((requested, width),))?.cast_into::<PyArrayDescr>()?);
                }
            }
            ExportTarget::Temporal => {
                // NumPy reads the unit each spelling names.
                for s in kept {
                    cell.set_item(0, s)?;
                    descriptors.add(converted(&cell, requested)?);
                }
            }
            _ => {}
        }
    }
    if target == ExportTarget::UnsizedText && routes.iter().any(|route| route.masked) {
        if let Some(nv) = na_value {
            let kwargs = PyDict::new(py);
            kwargs.set_item("dtype", requested)?;
            descriptors.add(np.call_method("asarray", (nv,), Some(&kwargs))?.getattr("dtype")?.cast_into::<PyArrayDescr>()?);
        } else {
            for (col, _) in cols.iter().zip(routes).filter(|(_, route)| route.masked) {
                descriptors.add(converted(&default_missing(py, col)?, requested)?);
            }
        }
    }
    Ok(np.call_method1("result_type", PyTuple::new(py, descriptors.0)?)?.cast_into::<PyArrayDescr>()?)
}

/// The checked total of byte counts, `None` once any part or the sum overflows.
fn sum(parts: &[Option<u128>]) -> Option<u128> {
    parts.iter().try_fold(0u128, |total, &part| total.checked_add(part?))
}

/// Admit the export before its first row-sized array: the destination plus the
/// largest set of temporaries one column holds while it is converted and
/// written. A column holds its missing mask throughout, its source cells and
/// NumPy's infinity mask or converted cells while it converts, and the
/// converted cells and the inverted mask while it writes. It releases them
/// before the next column begins. A `direct` export returns the conversion of
/// its only column, which then is the destination.
pub(crate) fn admit(
    shape: &[usize],
    resolved: &Bound<'_, PyArrayDescr>,
    cols: &[Column],
    routes: &[Route],
    target: ExportTarget,
    direct: bool,
) -> PyResult<()> {
    let itemsize = resolved.itemsize();
    // Zero-cell outputs need no storage. NumPy still validates their shape.
    if shape.contains(&0) {
        return Ok(());
    }
    let cells = admit_shape(shape, itemsize)?;
    let py = resolved.py();
    let bytes = |count: usize, size: usize| (count as u128).checked_mul(size as u128);
    let mut workspace = Some(0u128);
    for (col, route) in cols.iter().zip(routes) {
        let mask = (if route.masked { col.len() } else { 0 }) as u128;
        let source = bytes(route.kept, source_dtype(py, col, target).itemsize());
        let infinities = (if route.unbounded { route.kept } else { 0 }) as u128;
        // An object target keeps the boxed source cells as its conversion.
        let conversion = if target == ExportTarget::Object { Some(0) } else { bytes(route.kept, itemsize) };
        let written = if target == ExportTarget::Object { source } else { conversion };
        let inverted = mask;
        let peak = [
            sum(&[source, Some(infinities)]),
            sum(&[source, conversion]),
            sum(&[written, Some(inverted)]),
        ]
        .into_iter()
        .try_fold(0u128, |peak, phase| Some(peak.max(phase?)));
        workspace = workspace.zip(sum(&[Some(mask), peak])).map(|(most, column)| most.max(column));
    }
    let destination = if direct { Some(0) } else { bytes(cells, itemsize) };
    let Some(total) = sum(&[destination, workspace]) else {
        return Err(PyValueError::new_err(format!(
            "a {shape:?} export of {itemsize}-byte cells is more than NumPy can hold"
        )));
    };
    volas_core::admit_bytes(cells, total, "NumPy array cells and conversion workspace").map_err(crate::pyerr)
}
