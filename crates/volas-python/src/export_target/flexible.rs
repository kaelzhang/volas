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
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyComplex, PyString, PyTuple};
use volas_core::budget::{try_push_exact_vec, MemoryBudget, MemoryReservation};
use volas_core::datetime::{rescale_exact, TimeUnit};
use volas_core::numeric::{exact_into, ExactValue};
use volas_core::{Column, ColumnView, VolasError};

use super::ExportTarget;
use crate::array_like::NumpyKind;
use crate::numpy_array::object_1d;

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
        let kept = if masked {
            col.len() - col.null_count()
        } else {
            col.len()
        };
        Self {
            masked,
            kept,
            fill_entirely: false,
        }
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
pub(crate) fn default_missing<'py>(
    py: Python<'py>,
    dtype: &Bound<'py, PyArrayDescr>,
) -> PyResult<Bound<'py, PyAny>> {
    let elem = super::element_dtype(dtype)?;
    let np = crate::scalar::numpy_module(py)?;
    match NumpyKind::of_dtype(&elem) {
        NumpyKind::Instant => np.call_method1("datetime64", ("NaT",)),
        NumpyKind::Duration => np.call_method1("timedelta64", ("NaT",)),
        NumpyKind::Object => Ok(crate::scalar::na(py).into_bound(py)),
        NumpyKind::Float
        | NumpyKind::Complex
        | NumpyKind::Bool
        | NumpyKind::Signed
        | NumpyKind::Unsigned
        | NumpyKind::FixedText
        | NumpyKind::VarText
        | NumpyKind::Bytes
        | NumpyKind::Void
        | NumpyKind::Other => Ok(f64::NAN.into_pyobject(py)?.into_any()),
    }
}

fn fill_payload_bytes(fill: &Bound<'_, PyAny>) -> PyResult<usize> {
    if let Ok(text) = fill.cast::<PyString>() {
        Ok(text.len()?.saturating_mul(4))
    } else {
        Ok(fill.cast::<PyBytes>().map_or(0, |bytes| bytes.as_bytes().len()))
    }
}

fn admit_numeric_fill<'py>(
    py: Python<'py>,
    fill: &Bound<'py, PyAny>,
    dtype: &Bound<'py, PyArrayDescr>,
    integer: bool,
) -> PyResult<Bound<'py, PyAny>> {
    if fill.is_instance_of::<PyString>() {
        return Err(crate::pyerr(VolasError::DType(format!(
            "na_value cannot be a str for {dtype}"
        ))));
    }
    let target = super::exact_target(dtype)?.expect("numeric target has an ExactTarget");
    if let Some(value) = crate::convert::index_integer(fill)? {
        if integer {
            crate::cell_scalar::py_int_to_int(&value, target)?;
        } else {
            crate::cell_scalar::py_int_admit_float(&value, target)?;
        }
        return Ok(value.into_any());
    }
    if crate::convert::is_bool_scalar(fill) {
        return Ok(fill.clone());
    }
    let Some(v) = crate::convert::try_extract_real(fill)? else {
        return Err(crate::pyerr(VolasError::DType(format!(
            "na_value for {dtype} must be a real scalar without a mask or boolean dtype"
        ))));
    };
    let checked = exact_into(ExactValue::Float(v), target).map_err(crate::pyerr)?;
    if integer {
        Ok(checked.as_i128().into_pyobject(py)?.into_any())
    } else {
        Ok(v.into_pyobject(py)?.into_any())
    }
}

fn ascii_bytes_fill<'py>(
    py: Python<'py>,
    fill: &Bound<'py, PyAny>,
    dtype: &Bound<'_, PyArrayDescr>,
) -> PyResult<Bound<'py, PyAny>> {
    if fill.is_instance_of::<PyBytes>() {
        return Ok(fill.clone());
    }
    let text = fill.cast::<PyString>()?.to_str()?;
    super::check_ascii_bytes(text, None, dtype, None)?;
    Ok(PyBytes::new(py, text.as_bytes()).into_any())
}

/// Validate fill types that an inferred text width or temporal unit cannot change.
pub(crate) fn admit_static_fill(
    fill: &Bound<'_, PyAny>,
    dtype: &Bound<'_, PyArrayDescr>,
) -> PyResult<()> {
    let elem = super::element_dtype(dtype)?;
    match NumpyKind::of_dtype(&elem) {
        NumpyKind::FixedText if !fill.is_instance_of::<PyString>() => {
            return Err(crate::pyerr(VolasError::DType(format!("na_value for {elem} must be a str"))));
        }
        NumpyKind::Bytes if !fill.is_instance_of::<PyBytes>() && !fill.is_instance_of::<PyString>() => {
            return Err(crate::pyerr(VolasError::DType(format!(
                "na_value for {elem} must be bytes or an ASCII str"
            ))));
        }
        NumpyKind::Bytes if fill.is_instance_of::<PyString>() => {
            super::check_ascii_bytes(fill.cast::<PyString>()?.to_str()?, None, &elem, None)?;
        }
        kind @ (NumpyKind::Instant | NumpyKind::Duration) => {
            let duration = kind == NumpyKind::Duration;
            let python_scalar = if duration {
                crate::scalar::is_python_timedelta(fill)
            } else {
                fill.is_instance_of::<crate::scalar::PyTimestamp>()
                    || crate::scalar::is_python_date(fill)?
            };
            if !python_scalar && !crate::coerce::is_numpy_time_scalar(fill, if duration { "m" } else { "M" })? {
                return Err(time_fill_type_error(&elem, duration));
            }
        }
        _ => {}
    }
    Ok(())
}

pub(crate) fn admit_fill<'py>(
    fill: &Bound<'py, PyAny>,
    dtype: &Bound<'py, PyArrayDescr>,
    budget: &MemoryBudget,
) -> PyResult<Bound<'py, PyAny>> {
    admit_static_fill(fill, dtype)?;
    let py = fill.py();
    let elem = super::element_dtype(dtype)?;
    let kind = NumpyKind::of_dtype(&elem);
    let payload = fill_payload_bytes(fill)?;
    probe(budget, payload.saturating_add(dtype.itemsize()), || {
        let np = crate::scalar::numpy_module(py)?;
        let complex = kind == NumpyKind::Complex
            && (fill.is_instance_of::<PyComplex>()
                || (crate::array_like::is_numpy_scalar(fill)
                    && crate::array_like::dtype_kind(fill)? == Some(NumpyKind::Complex)));
        let expected = match kind {
            NumpyKind::Bool => {
                let value = super::bool_na_value(fill)?;
                value.into_pyobject(py)?.to_owned().into_any()
            }
            NumpyKind::Complex if complex => {
                let target = super::exact_target(&elem)?.expect("complex target has an ExactTarget");
                let real: f64 = fill.getattr("real")?.extract()?;
                let imag: f64 = fill.getattr("imag")?.extract()?;
                exact_into(ExactValue::Float(real), target).map_err(crate::pyerr)?;
                exact_into(ExactValue::Float(imag), target).map_err(crate::pyerr)?;
                fill.clone()
            }
            NumpyKind::Signed | NumpyKind::Unsigned => admit_numeric_fill(py, fill, &elem, true)?,
            NumpyKind::Float | NumpyKind::Complex => admit_numeric_fill(py, fill, &elem, false)?,
            NumpyKind::FixedText => fill.clone(),
            NumpyKind::Bytes => ascii_bytes_fill(py, fill, &elem)?,
            NumpyKind::VarText => {
                admit_var_text_fill(fill, &elem)?;
                fill.clone()
            }
            NumpyKind::Instant => admit_time_fill(&np, fill, &elem, false)?,
            NumpyKind::Duration => admit_time_fill(&np, fill, &elem, true)?,
            NumpyKind::Void | NumpyKind::Object | NumpyKind::Other => fill.clone(),
        };
        let array = np.call_method1("empty", (1, dtype))?;
        array.set_item(0, &expected)?;
        array.get_item(0)
    })
}

fn admit_var_text_fill(fill: &Bound<'_, PyAny>, dtype: &Bound<'_, PyArrayDescr>) -> PyResult<()> {
    if fill.is_instance_of::<PyString>() {
        return Ok(());
    }
    if let Some(na_obj) = dtype.getattr_opt("na_object")? {
        if fill.is(&na_obj)
            || (crate::array_like::is_float_nan(&na_obj) && crate::array_like::is_float_nan(fill))
            || (fill.get_type().is(na_obj.get_type()) && fill.eq(&na_obj).unwrap_or(false))
        {
            return Ok(());
        }
    }
    Err(crate::pyerr(VolasError::DType(format!(
        "na_value for {dtype} must be a str or the dtype's na_object"
    ))))
}

// The reusable object slot, empty array, scalar result array, and descriptors
// can coexist. A text probe also holds one boxed cell and its encoded result.
const PROBE_OVERHEAD: u128 = 128 * size_of::<usize>() as u128;

fn probe<T>(
    budget: &MemoryBudget, payload: usize, operation: impl FnOnce() -> PyResult<T>,
) -> PyResult<T> {
    let _probe = crate::frame_budget::reserve_shared(
        budget, 1, PROBE_OVERHEAD + 8 * payload as u128, "NumPy dtype probe",
    )?;
    operation()
}

fn probe_in<T>(
    res: &mut MemoryReservation, payload: u128, operation: impl FnOnce() -> PyResult<T>,
) -> PyResult<T> {
    let extra = PROBE_OVERHEAD.saturating_add(8u128.saturating_mul(payload));
    res.try_grow(extra, "NumPy dtype probe").map_err(crate::pyerr)?;
    let out = operation();
    res.shrink(extra.min(u64::MAX as u128) as u64);
    out
}

fn converted_text<'py>(
    cell: &Bound<'py, PyAny>,
    value: &str,
    requested: &Bound<'py, PyArrayDescr>,
    res: &mut MemoryReservation,
) -> PyResult<Bound<'py, PyArrayDescr>> {
    probe_in(res, value.len() as u128, || {
        cell.set_item(0, value)?;
        let result = converted(cell, requested);
        let cleared = cell.set_item(0, cell.py().None());
        let dtype = result?;
        cleared?;
        Ok(dtype)
    })
}

/// The dtype NumPy gives `cells` converted to `requested`.
fn converted<'py>(
    cells: &Bound<'py, PyAny>,
    requested: &Bound<'py, PyArrayDescr>,
) -> PyResult<Bound<'py, PyArrayDescr>> {
    Ok(cells
        .call_method1("astype", (requested,))?
        .getattr("dtype")?
        .cast_into::<PyArrayDescr>()?)
}

pub(crate) fn generic_time_unit(dtype: &Bound<'_, PyArrayDescr>) -> PyResult<bool> {
    if ExportTarget::of(dtype)? != ExportTarget::Temporal {
        return Ok(false);
    }
    let elem = super::element_dtype(dtype)?;
    Ok(crate::coerce::numpy_time_dtype(elem.as_any())?.0 == "generic")
}

fn fixed_text_width<'py, 'a>(
    requested: &Bound<'py, PyArrayDescr>,
    kept: impl Iterator<Item = &'a str>,
) -> PyResult<usize> {
    let elem = super::element_dtype(requested)?;
    match NumpyKind::of_dtype(&elem) {
        // NumPy sizes Unicode in code points, Python's `len`.
        NumpyKind::FixedText => Ok(kept.map(|s| s.chars().count()).max().unwrap_or(0)),
        // ASCII validity for present column cells is already enforced by `admit_values`.
        NumpyKind::Bytes => Ok(kept.map(str::len).max().unwrap_or(0)),
        NumpyKind::Bool
        | NumpyKind::Signed
        | NumpyKind::Unsigned
        | NumpyKind::Float
        | NumpyKind::Complex
        | NumpyKind::Instant
        | NumpyKind::Duration
        | NumpyKind::VarText
        | NumpyKind::Void
        | NumpyKind::Object
        | NumpyKind::Other => Err(crate::pyerr(VolasError::DType(format!(
            "expected a fixed-width NumPy text dtype, got {requested}"
        )))),
    }
}

/// Retain distinct descriptors up to the final NumPy promotion call.
fn add_descriptor<'py>(
    descriptors: &mut Vec<Bound<'py, PyArrayDescr>>,
    descr: Bound<'py, PyArrayDescr>,
    res: &mut MemoryReservation,
) -> PyResult<()> {
    if !descriptors.iter().any(|seen| seen.is_equiv_to(&descr)) {
        try_push_exact_vec(descriptors, descr, res, "NumPy dtype descriptors")
            .map_err(crate::pyerr)?;
    }
    Ok(())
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
    budget: &MemoryBudget,
) -> PyResult<Bound<'py, PyArrayDescr>> {
    let py = requested.py();
    let np = crate::scalar::numpy_module(py)?;
    // A fully specified descriptor already is the common target. Promotion
    // would normalize explicit byte order (notably unit datetime / timedelta).
    if !infer || cols.is_empty() {
        return Ok(requested.clone());
    }
    // Single live reservation covering fill probe, reusable object slot,
    // distinct descriptors, and per-probe overhead (drop order: descriptors
    // drop strictly before `res`).
    let mut res = budget
        .try_reserve(0, "NumPy dtype descriptors")
        .map_err(crate::pyerr)?;
    // Check a fill-derived lower bound before invoking any NumPy allocation
    // callbacks for descriptor inference.
    if target == ExportTarget::UnsizedText && routes.iter().any(|route| route.masked) {
        if let Some(fill) = na_value {
            let payload = fill_payload_bytes(fill)?;
            let elem = super::element_dtype(requested)?;
            let itemsize = if NumpyKind::of_dtype(&elem) == NumpyKind::Bytes
                && fill.is_instance_of::<PyString>()
            {
                payload / 4
            } else {
                payload
            };
            let fill_bytes = PROBE_OVERHEAD
                .saturating_add(8u128.saturating_mul(payload as u128 + itemsize as u128));
            res.try_grow(fill_bytes, "NumPy dtype probe")
                .map_err(crate::pyerr)?;
        }
    }
    res.try_grow(size_of::<usize>() as u128, "NumPy dtype descriptors")
        .map_err(crate::pyerr)?;
    let cell = probe_in(&mut res, 0, || object_1d(py, 1, |_| Ok(py.None())))?.into_any();
    let mut descriptors: Vec<Bound<'py, PyArrayDescr>> = Vec::new();
    for (col, route) in cols.iter().zip(routes) {
        // An empty array of the source dtype carries NumPy's own minimum.
        let base_descr = probe_in(&mut res, 0, || {
            let empty = np.call_method1("empty", (0, source_dtype(py, col)))?;
            converted(&empty, requested)
        })?;
        add_descriptor(&mut descriptors, base_descr, &mut res)?;
        let ColumnView::Str(text, valid) = col.view() else {
            continue;
        };
        // A masked column converts only its present cells; an unmasked one
        // has no missing cell.
        let kept = text
            .iter()
            .enumerate()
            .filter(|&(i, _)| !route.masked || valid.is_valid(i))
            .map(|(_, s)| s);
        match target {
            ExportTarget::UnsizedText => {
                let width = fixed_text_width(requested, kept)?;
                if width > 0 {
                    let text_descr = probe_in(&mut res, 0, || {
                        Ok(np
                            .call_method1("dtype", ((requested, width),))?
                            .cast_into::<PyArrayDescr>()?)
                    })?;
                    add_descriptor(&mut descriptors, text_descr, &mut res)?;
                }
            }
            ExportTarget::Temporal => {
                // NumPy reads the unit each spelling names.
                for s in kept {
                    let descr = converted_text(&cell, s, requested, &mut res)?;
                    add_descriptor(&mut descriptors, descr, &mut res)?;
                }
            }
            ExportTarget::Float | ExportTarget::Object | ExportTarget::Fixed => {}
        }
    }
    if target == ExportTarget::UnsizedText && routes.iter().any(|route| route.masked) {
        if let Some(nv) = na_value {
            let payload = fill_payload_bytes(nv)? as u128;
            let fill_descr = probe_in(&mut res, payload, || {
                let elem = super::element_dtype(requested)?;
                let value = if NumpyKind::of_dtype(&elem) == NumpyKind::Bytes {
                    ascii_bytes_fill(py, nv, &elem)?
                } else {
                    nv.clone()
                };
                cell.set_item(0, value)?;
                let result = converted(&cell, requested);
                let cleared = cell.set_item(0, cell.py().None());
                let dtype = result?;
                cleared?;
                Ok(dtype)
            })?;
            add_descriptor(&mut descriptors, fill_descr, &mut res)?;
        }
    }
    let descriptor_slots = descriptors.len().saturating_mul(size_of::<usize>()) as u128;
    let promoted = probe_in(&mut res, descriptor_slots, || {
        Ok(np
            .call_method1("result_type", PyTuple::new(py, descriptors.iter())?)?
            .cast_into::<PyArrayDescr>()?)
    })?;
    drop(descriptors);
    drop(res);
    Ok(promoted)
}

fn dtype_time_meta(dtype: &Bound<'_, PyArrayDescr>) -> PyResult<Option<(TimeUnit, u128)>> {
    let (unit_name, step) = crate::coerce::numpy_time_dtype(dtype.as_any())?;
    let Some(unit) = TimeUnit::parse(&unit_name) else {
        return Ok(None);
    };
    let Some(step) = u128::try_from(step).ok().filter(|&s| s > 0) else {
        return Err(crate::pyerr(VolasError::DType(format!(
            "invalid time step in {dtype}"
        ))));
    };
    Ok(Some((unit, step)))
}

fn scalar_from_time_count<'py>(
    np: &Bound<'py, PyModule>,
    count: i64,
    dtype: &Bound<'py, PyArrayDescr>,
    is_duration: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let meta = crate::coerce::numpy_time_dtype(dtype.as_any())?;
    let ctor = if is_duration {
        "timedelta64"
    } else {
        "datetime64"
    };
    np.call_method1(ctor, (count, meta))
}

fn generic_ns_scalar<'py>(
    np: &Bound<'py, PyModule>,
    total_ns: i128,
    dtype: &Bound<'py, PyArrayDescr>,
    is_duration: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let ctor = if is_duration {
        "timedelta64"
    } else {
        "datetime64"
    };
    if let Some((count, unit)) = TimeUnit::choose_generic_ns_unit(total_ns) {
        return np.call_method1(ctor, (count, unit));
    }
    Err(crate::pyerr(VolasError::Overflow(format!(
        "na_value is not exactly representable as {dtype}"
    ))))
}

fn admit_time_fill<'py>(
    np: &Bound<'py, PyModule>,
    fill: &Bound<'py, PyAny>,
    dtype: &Bound<'py, PyArrayDescr>,
    duration: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let msg = || format!("na_value is not exactly representable as {dtype}");
    let dst = dtype_time_meta(dtype)?;
    if !duration {
        if let Some(stamp) = crate::convert::borrowed::<crate::scalar::PyTimestamp>(fill)? {
            if let Some((dst_unit, dst_step)) = dst {
                let count = rescale_exact(
                    i128::from(stamp.ns),
                    TimeUnit::NANOSECOND,
                    1,
                    dst_unit,
                    dst_step,
                    false,
                    msg,
                )
                .map_err(crate::pyerr)?;
                return scalar_from_time_count(np, count, dtype, false);
            }
            return np.call_method1("datetime64", (stamp.ns, "ns"));
        }
    }
    let (kind_char, ctor) = if duration { ("m", "timedelta64") } else { ("M", "datetime64") };
    if let Some(value) = crate::coerce::numpy_time_value(fill, kind_char) {
        let (unit_name, step, raw) = value?;
        let src_unit = TimeUnit::parse(&unit_name);
        let src_step = u128::try_from(step).ok().filter(|&s| s > 0);
        if raw == volas_core::datetime::NAT {
            if duration {
                if let (Some(su), Some((du, _))) = (src_unit, dst) {
                    if su.is_calendar() != du.is_calendar() {
                        return Err(crate::pyerr(VolasError::DType(format!(
                            "cannot convert between calendar and fixed timedelta units: {}",
                            msg()
                        ))));
                    }
                }
            }
            return if dst.is_some() {
                let meta = crate::coerce::numpy_time_dtype(dtype.as_any())?;
                np.call_method1(ctor, ("NaT", meta))
            } else {
                Ok(fill.clone())
            };
        }
        let Some((dst_unit, dst_step)) = dst else {
            return Ok(fill.clone());
        };
        let Some(src_unit) = src_unit else {
            return Err(crate::pyerr(VolasError::DType(format!(
                "na_value for {dtype} must carry a concrete time unit"
            ))));
        };
        let Some(src_step) = src_step else {
            return Err(crate::pyerr(VolasError::DType(format!(
                "invalid time step in {dtype}"
            ))));
        };
        let count = rescale_exact(
            i128::from(raw),
            src_unit,
            src_step,
            dst_unit,
            dst_step,
            duration,
            msg,
        )
        .map_err(crate::pyerr)?;
        return scalar_from_time_count(np, count, dtype, duration);
    }
    let py_ns = if duration {
        crate::scalar::py_delta_parts_ns(fill)?
    } else {
        crate::scalar::py_date_utc_ns(fill)?
    };
    if let Some(ns) = py_ns {
        if let Some((dst_unit, dst_step)) = dst {
            let count = rescale_exact(
                ns,
                TimeUnit::NANOSECOND,
                1,
                dst_unit,
                dst_step,
                duration,
                msg,
            )
            .map_err(crate::pyerr)?;
            return scalar_from_time_count(np, count, dtype, duration);
        }
        return generic_ns_scalar(np, ns, dtype, duration);
    }
    Err(time_fill_type_error(dtype, duration))
}

fn time_fill_type_error(dtype: &Bound<'_, PyArrayDescr>, duration: bool) -> PyErr {
    let expected = if duration {
        "a timedelta64 or timedelta"
    } else {
        "a Timestamp, datetime64, datetime, or date"
    };
    crate::pyerr(VolasError::DType(format!("na_value for {dtype} must be {expected}")))
}

/// Check target-dependent units using the single time-unit exactness owner.
pub(crate) fn admit_resolved(
    col: &Column,
    dtype: &Bound<'_, PyArrayDescr>,
    column_name: Option<&str>,
) -> PyResult<()> {
    let elem = super::element_dtype(dtype)?;
    let kind = NumpyKind::of_dtype(&elem);
    let ColumnView::Datetime(values, valid) = col.view() else {
        return Ok(());
    };
    if kind != NumpyKind::Instant {
        return Ok(());
    }
    let py = dtype.py();
    let instant = numpy::dtype::<Datetime<Nanoseconds>>(py);
    if instant.is_equiv_to(&elem) {
        return Ok(());
    }
    let Some((dst_unit, dst_step)) = dtype_time_meta(&elem)? else {
        return Ok(());
    };
    for row in (0..values.len()).filter(|&row| valid.is_valid(row)) {
        rescale_exact(
            i128::from(values[row]),
            TimeUnit::NANOSECOND,
            1,
            dst_unit,
            dst_step,
            false,
            || format!("a datetime value does not fit exactly in {dtype}"),
        )
        .map_err(|err| crate::pyerr(err.with_optional_column(column_name)))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::types::PyInt;
    use volas_core::numeric::ExactTarget;

    #[test]
    fn float_wide_integer_na_value_does_not_panic() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let zero = 0i64.into_pyobject(py).unwrap().cast_into::<PyInt>().unwrap();
            let big_exact = (1i128 << 63).into_pyobject(py).unwrap().cast_into::<PyInt>().unwrap();
            let inexact = ((1i128 << 64) + 1).into_pyobject(py).unwrap().cast_into::<PyInt>().unwrap();
            let huge = py.eval(pyo3::ffi::c_str!("(1 << 200) + 1"), None, None).unwrap().cast_into::<PyInt>().unwrap();
            assert!(crate::cell_scalar::py_int_admit_float(&zero, ExactTarget::FloatWide).is_ok());
            assert!(crate::cell_scalar::py_int_admit_float(&big_exact, ExactTarget::FloatWide).is_ok());
            assert!(crate::cell_scalar::py_int_admit_float(&inexact, ExactTarget::FloatWide).is_err());
            assert!(crate::cell_scalar::py_int_admit_float(&huge, ExactTarget::FloatWide).is_err());
        });
    }
}
