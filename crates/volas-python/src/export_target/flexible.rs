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
use pyo3::exceptions::{PyOverflowError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyComplex, PyString, PyTuple};
use volas_core::{Column, ColumnView};

use super::{ExportTarget, TextCells};
use crate::array_like::NumpyKind;
use crate::export_plan::{Buffer, ExportPlan};
use crate::numpy_array::{admit_shape, object_1d};

/// How one column reaches a converted target, decided before any of its cells
/// are prepared.
#[derive(Clone, Copy)]
pub(crate) struct Route {
    /// Missing cells are separated by a mask and never converted.
    pub(crate) masked: bool,
    /// Cells converted: the present cells of a masked column, else every cell.
    pub(crate) kept: usize,
    /// A wholly missing column can be filled through a slice without a mask.
    pub(crate) fill_entirely: bool,
}

impl Route {
    pub(crate) fn of(col: &Column) -> Self {
        let masked = col.has_missing();
        let kept = if masked { col.len() - col.null_count() } else { col.len() };
        Self { masked, kept, fill_entirely: false }
    }
}

/// The NumPy dtype of the cells a column converts from: its typed cells, or
/// Python objects for text. The export owner builds its source arrays in
/// exactly this representation.
pub(crate) fn source_dtype<'py>(py: Python<'py>, col: &Column) -> Bound<'py, PyArrayDescr> {
    match col.view() {
        ColumnView::F64(..) => numpy::dtype::<f64>(py),
        ColumnView::F32(..) => numpy::dtype::<f32>(py),
        ColumnView::I64(..) => numpy::dtype::<i64>(py),
        ColumnView::I32(..) => numpy::dtype::<i32>(py),
        ColumnView::Bool(..) => numpy::dtype::<bool>(py),
        ColumnView::Str(..) => numpy::dtype::<Py<PyAny>>(py),
        ColumnView::Datetime(..) => numpy::dtype::<Datetime<Nanoseconds>>(py),
    }
}

/// The out-of-band mask is merged into the target's natural empty slot.
pub(crate) fn default_missing<'py>(py: Python<'py>, dtype: &Bound<'py, PyArrayDescr>) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    match NumpyKind::of_dtype(dtype) {
        NumpyKind::Instant => np.call_method1("datetime64", ("NaT",)),
        NumpyKind::Duration => np.call_method1("timedelta64", ("NaT",)),
        NumpyKind::Object | NumpyKind::Float | NumpyKind::Complex | NumpyKind::Bool
        | NumpyKind::Signed | NumpyKind::Unsigned | NumpyKind::FixedText | NumpyKind::VarText
        | NumpyKind::Bytes | NumpyKind::Void | NumpyKind::Other => Ok(f64::NAN.into_pyobject(py)?.into_any()),
    }
}

pub(crate) fn admit_fill<'py>(fill: &Bound<'py, PyAny>, dtype: &Bound<'py, PyArrayDescr>) -> PyResult<Bound<'py, PyAny>> {
    let py = fill.py();
    let kind = NumpyKind::of_dtype(dtype);
    let payload = if let Ok(text) = fill.cast::<PyString>() {
        text.len()?.saturating_mul(4)
    } else {
        fill.cast::<PyBytes>().map_or(0, |bytes| bytes.as_bytes().len())
    };
    probe(payload.saturating_add(dtype.itemsize()), || {
        let np = py.import("numpy")?;
        let complex = kind == NumpyKind::Complex && (fill.is_instance_of::<PyComplex>()
            || (crate::array_like::is_numpy_scalar(fill)
                && crate::array_like::dtype_kind(fill)? == Some(NumpyKind::Complex)));
        let (expected, compare) = match kind {
            NumpyKind::Bool => {
                let scalar = crate::cell_scalar::CellScalar::of(fill)?;
                let value = scalar.bool_value().ok_or_else(|| PyTypeError::new_err("na_value must be a bool"))?;
                (value.into_pyobject(py)?.to_owned().into_any(), true)
            }
            NumpyKind::Complex if complex => (fill.clone(), true),
            NumpyKind::Signed | NumpyKind::Unsigned | NumpyKind::Float | NumpyKind::Complex => {
                if let Some(value) = crate::convert::index_integer(fill)? {
                    (value.into_any(), true)
                } else if crate::convert::is_bool_scalar(fill) {
                    (fill.clone(), true)
                } else {
                    (crate::convert::extract_real(fill)?.into_pyobject(py)?.into_any(), true)
                }
            }
            NumpyKind::FixedText | NumpyKind::VarText | NumpyKind::Bytes => (fill.clone(), true),
            NumpyKind::Instant => {
                if let Some(stamp) = crate::borrowed::<crate::PyTimestamp>(fill)? {
                    (np.call_method1("datetime64", (stamp.ns, "ns"))?, true)
                } else {
                    (fill.clone(), false)
                }
            }
            NumpyKind::Duration | NumpyKind::Void | NumpyKind::Object | NumpyKind::Other => (fill.clone(), false),
        };
        let array = np.call_method1("empty", (1, dtype))?;
        array.set_item(0, &expected)?;
        if compare {
            let stored = if kind == NumpyKind::Instant {
                array.get_item(0)?
            } else {
                array.call_method1("item", (0,))?
            };
            let equal = if complex {
                equal_fill(&expected.getattr("real")?, &stored.getattr("real")?)?
                    && equal_fill(&expected.getattr("imag")?, &stored.getattr("imag")?)?
            } else {
                equal_fill(&expected, &stored)?
            };
            if !equal {
                return Err(PyOverflowError::new_err(format!("na_value is not exactly representable as {dtype}")));
            }
        }
        array.get_item(0)
    })
}

fn equal_fill(expected: &Bound<'_, PyAny>, stored: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok((expected.extract::<f64>().is_ok_and(f64::is_nan) && stored.extract::<f64>().is_ok_and(f64::is_nan))
        || expected.eq(stored)?)
}

// The reusable object slot, empty array, scalar result array, and descriptors
// can coexist. A text probe also holds one boxed cell and its encoded result.
const PROBE_OVERHEAD: u128 = 128 * size_of::<usize>() as u128;

fn probe<T>(payload: usize, operation: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
    let slot = Buffer::Objects(1);
    let mut plan = ExportPlan::new(1);
    plan.priced(slot, PROBE_OVERHEAD + 8 * payload as u128);
    let mut build = plan.admit("NumPy dtype probe")?;
    let result = build.constructed([slot], operation)?;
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
    if ExportTarget::of(dtype) != ExportTarget::Temporal {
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
    infer: bool,
) -> PyResult<Bound<'py, PyArrayDescr>> {
    let py = requested.py();
    let np = py.import("numpy")?;
    // A fully specified descriptor already is the common target. Promotion
    // would normalize explicit byte order (notably unit datetime / timedelta).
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
        }
    }
    let descriptor_slots = descriptors.0.len().saturating_mul(size_of::<usize>());
    probe(descriptor_slots, || Ok(np.call_method1("result_type", PyTuple::new(py, descriptors.0)?)?.cast_into::<PyArrayDescr>()?))
}

/// Check target-dependent width and units with at most one cell of scratch.
pub(crate) fn admit_resolved(col: &Column, dtype: &Bound<'_, PyArrayDescr>) -> PyResult<()> {
    let kind = NumpyKind::of_dtype(dtype);
    if matches!(kind, NumpyKind::FixedText | NumpyKind::Bytes) {
        let units = if kind == NumpyKind::Bytes { 1 } else { 4 };
        let width = dtype.itemsize() / units;
        let overflow = || PyOverflowError::new_err(format!("a value does not fit in {dtype}"));
        if let ColumnView::Str(text, valid) = col.view() {
            if (0..text.len()).filter(|&row| valid.is_valid(row)).any(|row| {
                let cell = text.get(row);
                if kind == NumpyKind::Bytes { cell.len() > width } else { cell.chars().count() > width }
            }) {
                return Err(overflow());
            }
        } else {
            check_native_text_width(col, dtype, kind, width, overflow)?;
        }
        return Ok(());
    }
    let ColumnView::Datetime(values, valid) = col.view() else { return Ok(()) };
    if kind != NumpyKind::Instant || generic_time_unit(dtype)? {
        return Ok(());
    }
    let py = dtype.py();
    let instant = numpy::dtype::<Datetime<Nanoseconds>>(py);
    if instant.is_equiv_to(dtype) {
        return Ok(());
    }
    let np = py.import("numpy")?;
    let (unit, step): (String, i64) = np.call_method1("datetime_data", (dtype,))?.extract()?;
    let nanos_per_unit = match unit.as_str() {
        "W" => Some(604_800_000_000_000_i64),
        "D" => Some(86_400_000_000_000),
        "h" => Some(3_600_000_000_000),
        "m" => Some(60_000_000_000),
        "s" => Some(1_000_000_000),
        "ms" => Some(1_000_000),
        "us" => Some(1_000),
        "ns" => Some(1),
        _ => None,
    };
    if let Some(unit) = nanos_per_unit {
        let stride = i128::from(unit) * i128::from(step);
        if (0..values.len()).filter(|&row| valid.is_valid(row)).any(|row| i128::from(values[row]) % stride != 0) {
            return Err(PyTypeError::new_err(format!("a datetime value does not fit exactly in {dtype}")));
        }
        return Ok(());
    }
    probe(dtype.itemsize(), || {
        for row in (0..values.len()).filter(|&row| valid.is_valid(row)) {
            let value = np.call_method1("datetime64", (values[row], "ns"))?;
            let packed = value.call_method1("astype", (dtype,))?;
            let back = packed.call_method1("astype", (&instant,))?;
            if !back.eq(&value)? {
                return Err(PyTypeError::new_err(format!("a datetime value does not fit exactly in {dtype}")));
            }
        }
        Ok(())
    })
}

fn check_native_text_width(
    col: &Column, dtype: &Bound<'_, PyArrayDescr>, kind: NumpyKind, width: usize, overflow: impl Fn() -> PyErr,
) -> PyResult<()> {
    let py = dtype.py();
    let np = py.import("numpy")?;
    let source = source_dtype(py, col);
    let text = if kind == NumpyKind::Bytes { "S" } else { "U" };
    let text = np.call_method1("dtype", (text,))?.cast_into::<PyArrayDescr>()?;
    probe(source.itemsize(), || {
        let empty = np.call_method1("empty", (0, &source))?;
        let full = converted(&empty, &text)?;
        if dtype.itemsize() >= full.itemsize() {
            return Ok(());
        }
        probe(source.itemsize() + full.itemsize(), || {
            let cell = np.call_method1("empty", (1, &source))?;
            for row in (0..col.len()).filter(|&row| col.is_valid(row)) {
                let value = if let ColumnView::Datetime(values, _) = col.view() {
                    np.call_method1("datetime64", (values[row], "ns"))?
                } else {
                    crate::scalar_to_py(py, col, row)?.into_bound(py)
                };
                cell.set_item(0, value)?;
                let rendered = cell.call_method1("astype", (&full,))?.call_method1("item", (0,))?;
                if rendered.len()? > width {
                    return Err(overflow());
                }
            }
            Ok(())
        })
    })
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
