//! Boundary marshalling between volas scalars, positions, timestamps, and
//! index labels at the Python / NumPy boundary.

use std::borrow::Cow;

use numpy::{PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyFloat, PyInt, PySlice};
use volas_core::budget::MemoryBudget;
use volas_core::{
    datetime, Column, ColumnView, DType, Index,
    IndexKind, Scalar, Tz,
};

use crate::array_like::NumpyKind;
use crate::cell_scalar::{try_real_parameter, CellScalar, RealParameter};
use crate::errors::pyerr;
use crate::scalar::{na, LabelError, PyTimestamp};
use crate::series::PySeries;

/// Whether `v` is a NumPy bool scalar (`numpy.bool_`).
fn type_is_numpy_bool(v: &Bound<'_, PyAny>) -> bool {
    let ty = v.get_type();
    ty.name().is_ok_and(|n| n.to_str().is_ok_and(|n| matches!(n, "bool" | "bool_")))
        && numpy_types(v.py()).is_ok_and(|types| ty.is(types.bool_.bind(v.py())))
}

/// Whether `v` is a bool scalar — a Python `bool` or a NumPy `bool_`. Python's
/// `bool` is an `int` (and NumPy's converts to one), so every place that reads an
/// integer meaning something else — a row position, an epoch, a nanosecond count —
/// asks this first: `True` is never "1".
pub(crate) fn is_bool_scalar(v: &Bound<'_, PyAny>) -> bool {
    v.is_instance_of::<pyo3::types::PyBool>() || type_is_numpy_bool(v)
}

/// The Python integer protocol for a scalar. NumPy exposes it on all arrays,
/// but only a zero-dimensional signed or unsigned integer array implements it
/// for its value. A bool or a masked scalar supplies no integer.
pub(crate) fn index_integer<'py>(key: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyInt>>> {
    if let Ok(integer) = key.cast_exact::<PyInt>() {
        return Ok(Some(integer.clone()));
    }
    if is_bool_scalar(key)
        || crate::array_like::numpy_dtype(key)?.is_some_and(|dtype| !NumpyKind::of_dtype(&dtype).is_integer())
        || crate::coerce::is_masked_numpy_scalar(key)?
    {
        return Ok(None);
    }
    let target = if let Ok(array) = key.cast::<PyUntypedArray>() {
        if array.ndim() != 0 {
            return Ok(None);
        }
        Cow::Owned(crate::cell_scalar::normalize_numpy_scalar(array)?)
    } else if !key.get_type().hasattr("__index__")? {
        return Ok(None);
    } else {
        Cow::Borrowed(key)
    };
    read_index(&target).map(Some)
}

fn read_index<'py>(target: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyInt>> {
    // SAFETY: `target` is a live object; `PyNumber_Index` (what `operator.index` runs)
    // returns a new reference, or NULL with the Python error set.
    let integer = unsafe {
        Bound::from_owned_ptr_or_err(target.py(), pyo3::ffi::PyNumber_Index(target.as_ptr()))
    }?;
    Ok(integer.cast_into()?)
}

/// Require an integer argument before applying the caller's range or unit rules.
pub(crate) fn integer_argument<'py>(key: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyInt>> {
    index_integer(key)?.ok_or_else(|| crate::errors::type_err(format!("{name} must be an integer")))
}

/// Fixed-width integer arguments mapped through the single wide-int overflow owner.
pub(crate) trait IntegerArgument: Sized {
    fn from_py_int(int: &Bound<'_, PyInt>) -> PyResult<Self>;
}

impl IntegerArgument for i32 {
    fn from_py_int(int: &Bound<'_, PyInt>) -> PyResult<Self> {
        Ok(crate::cell_scalar::py_int_to_int(int, volas_core::numeric::ExactTarget::I32)? as i32)
    }
}

impl IntegerArgument for i64 {
    fn from_py_int(int: &Bound<'_, PyInt>) -> PyResult<Self> {
        Ok(crate::cell_scalar::py_int_to_int(int, volas_core::numeric::ExactTarget::I64)? as i64)
    }
}

impl IntegerArgument for isize {
    fn from_py_int(int: &Bound<'_, PyInt>) -> PyResult<Self> {
        let target = volas_core::numeric::ExactTarget::Signed { bits: isize::BITS as u16 };
        Ok(crate::cell_scalar::py_int_to_int(int, target)? as isize)
    }
}

/// A Python integer count whose range is checked by the caller's argument-order
/// rules without exposing internal integer widths (`i128`).
#[derive(Clone, Copy)]
pub(crate) enum PyCount {
    Negative,
    TooLarge,
    Valid(usize),
}

impl PyCount {
    pub(crate) fn from_py_int(int: &Bound<'_, PyInt>) -> PyResult<Self> {
        if int.lt(0)? {
            Ok(Self::Negative)
        } else {
            Ok(int.extract::<usize>().map_or(Self::TooLarge, Self::Valid))
        }
    }

    pub(crate) fn into_non_negative(self, name: &str) -> PyResult<usize> {
        match self {
            Self::Negative => Err(crate::errors::val_err(format!("{name} must be >= 0"))),
            Self::TooLarge => Err(crate::errors::overflow_err(format!("{name} is too large"))),
            Self::Valid(n) => Ok(n),
        }
    }

    pub(crate) fn into_positive(self, name: &str) -> PyResult<usize> {
        match self {
            Self::Negative | Self::Valid(0) => Err(crate::errors::val_err(format!("{name} must be a positive integer"))),
            Self::TooLarge => Err(crate::errors::overflow_err(format!("{name} is too large"))),
            Self::Valid(n) => Ok(n),
        }
    }

    /// Non-negative byte-limit count that saturates counts past `u64::MAX` (above
    /// physical memory) to `u64::MAX` while rejecting negative values with `ValueError`.
    pub(crate) fn into_u64_clamped(self, name: &str, raw: &Bound<'_, PyInt>) -> PyResult<u64> {
        match self {
            Self::Negative => Err(crate::errors::val_err(format!("{name} must be at least 0, got {raw}"))),
            Self::TooLarge => Ok(u64::MAX),
            Self::Valid(n) => Ok(n as u64),
        }
    }
}

/// Extract a named fixed-width integer argument through the single wide-int overflow owner.
pub(crate) fn extract_exact_int<T: IntegerArgument>(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<T> {
    let int = integer_argument(obj, name)?;
    T::from_py_int(&int)
}

pub(crate) fn integer_epoch_ns(integer: &Bound<'_, PyInt>) -> PyResult<i64> {
    let ns = try_py_int_i64(integer).ok_or_else(|| {
        pyerr(volas_core::VolasError::Overflow(format!(
            "epoch {integer} ns is outside the datetime64[ns] range",
        )))
    })?;
    datetime::instant(Some(ns)).map_err(pyerr)
}

/// Read a `PyInt` as `i64` without raising or allocating a Python `OverflowError`.
pub(crate) fn try_py_int_i64(int: &Bound<'_, PyInt>) -> Option<i64> {
    match crate::array_like::py_int_range(int) {
        crate::array_like::PyIntRange::Exact(v) => Some(v),
        crate::array_like::PyIntRange::BelowMin | crate::array_like::PyIntRange::AboveMax => None,
    }
}

/// PyO3 argument readers keep the method's native Rust type and its default.
pub(crate) fn extract_integer<T: IntegerArgument>(key: &Bound<'_, PyAny>) -> PyResult<T> {
    extract_exact_int(key, "argument")
}

pub(crate) fn extract_optional_integer<T: IntegerArgument>(key: &Bound<'_, PyAny>) -> PyResult<Option<T>> {
    if key.is_none() { Ok(None) } else { extract_integer(key).map(Some) }
}

pub(crate) fn extract_count(key: &Bound<'_, PyAny>) -> PyResult<PyCount> {
    let int = integer_argument(key, "argument")?;
    PyCount::from_py_int(&int)
}

pub(crate) fn extract_optional_count(key: &Bound<'_, PyAny>) -> PyResult<Option<PyCount>> {
    if key.is_none() {
        Ok(None)
    } else {
        extract_count(key).map(Some)
    }
}

/// Classify the stored scalar before invoking any numeric conversion protocol.
fn real_parameter<'a, 'py>(
    key: &'a Bound<'py, PyAny>,
    invalid: fn() -> PyErr,
) -> PyResult<RealParameter<'a, 'py>> {
    try_real_parameter(key)?.ok_or_else(invalid)
}

fn expected_real_scalar() -> PyErr {
    crate::errors::type_err("expected a real scalar without a mask or boolean dtype")
}

/// Try to extract a real scalar argument with Python's numeric conversion protocol.
/// Returns `Ok(None)` when `key` is not a real scalar (including booleans); errors
/// raised by the object's own `__float__` / `__index__` propagate unchanged.
pub(crate) fn try_extract_real(key: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    if let Ok(float) = key.cast_exact::<PyFloat>() {
        return Ok(Some(float.value()));
    }
    match try_real_parameter(key)? {
        None | Some(RealParameter::Bool(_)) => Ok(None),
        Some(RealParameter::Integer(value) | RealParameter::Float(value)) => {
            value.extract().map(Some)
        }
    }
}

/// A real scalar argument with Python's numeric conversion protocol.
pub(crate) fn extract_real(key: &Bound<'_, PyAny>) -> PyResult<f64> {
    try_extract_real(key)?.ok_or_else(expected_real_scalar)
}

pub(crate) fn extract_optional_real(key: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    if key.is_none() { Ok(None) } else { extract_real(key).map(Some) }
}

/// Boolean clip bounds name values in a boolean column.
pub(crate) enum ClipBound {
    Bool(bool),
    Real(volas_core::ClipBound),
}

impl<'py> FromPyObject<'_, 'py> for ClipBound {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        use volas_core::ClipBound as BoundValue;
        let value = match real_parameter(&ob, || {
            crate::errors::type_err("clip bound must be a numeric scalar or None")
        })? {
            RealParameter::Bool(flag) => return Ok(Self::Bool(flag)),
            RealParameter::Integer(value) => {
                let integer = read_index(&value)?;
                match try_py_int_i64(&integer) {
                    Some(value) => BoundValue::Integer(value),
                    None => BoundValue::WideInteger(crate::cell_scalar::wide_integer_as_float(
                        &integer, DType::F64,
                    )?),
                }
            }
            RealParameter::Float(value) => BoundValue::Float(value.extract()?),
        };
        Ok(Self::Real(value))
    }
}

pub(crate) fn clip_limits(
    lower: Option<ClipBound>, upper: Option<ClipBound>, allow_bool: impl FnOnce() -> bool,
) -> PyResult<(Option<volas_core::ClipBound>, Option<volas_core::ClipBound>)> {
    if (matches!(lower, Some(ClipBound::Bool(_))) || matches!(upper, Some(ClipBound::Bool(_))))
        && !allow_bool()
    {
        return Err(crate::errors::dtype_err("boolean clip bounds require boolean columns"));
    }
    let value = |bound| match bound {
        ClipBound::Bool(value) => volas_core::ClipBound::Integer(i64::from(value)),
        ClipBound::Real(value) => value,
    };
    Ok((lower.map(value), upper.map(value)))
}

pub(crate) fn extract_optional_i32_pair(key: &Bound<'_, PyAny>) -> PyResult<Option<(i32, i32)>> {
    if key.is_none() {
        return Ok(None);
    }
    let (first, second) = key.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()?;
    Ok(Some((extract_integer(&first)?, extract_integer(&second)?)))
}

/// A key as an integer row position: `None` when it is not an integer (a slice, a
/// label, a mask — the caller's other forms), a `TypeError` for a bool
/// ([`is_bool_scalar`]): `s[True]` is not "row 1" — and for a masked NumPy scalar,
/// which names no position (NumPy hands its hidden value to `__index__`). The one
/// reading of a position: every positional key, alone, in a list or as a slice bound.
pub(crate) fn position_key(key: &Bound<'_, PyAny>) -> PyResult<Option<isize>> {
    // a plain `int` — every position a loop reads — is settled by its exact type
    if key.is_exact_instance_of::<pyo3::types::PyInt>() {
        return saturated_integer(key);
    }
    if is_bool_scalar(key) {
        return Err(boolean_position_error("row"));
    }
    if crate::coerce::is_masked_numpy_scalar(key)? {
        return Err(masked_position());
    }
    saturated_integer(key)
}

/// An integer as an `isize`, saturated past its range — a position (or a slice step)
/// past `isize` is past every length all the same, as Python's own slice resolution
/// clamps it; `None` for a value that is not an integer.
pub(crate) fn saturated_integer(key: &Bound<'_, PyAny>) -> PyResult<Option<isize>> {
    let Some(integer) = index_integer(key)? else { return Ok(None);
    };
    Ok(Some(match crate::array_like::py_int_range(&integer) {
        crate::array_like::PyIntRange::BelowMin => isize::MIN,
        crate::array_like::PyIntRange::AboveMax => isize::MAX,
        crate::array_like::PyIntRange::Exact(v) => {
            v.clamp(isize::MIN as i64, isize::MAX as i64) as isize
        }
    }))
}

/// `v` read as a `T` when it is one, `None` when it is of another type. A `T` that is
/// being written (borrowed mutably while Python code runs) is that borrow's error, never
/// "not a `T`" — the value is still one, and treating it as another kind would misread it.
pub(crate) fn borrowed<'py, T: pyo3::PyClass>(v: &Bound<'py, PyAny>) -> PyResult<Option<PyRef<'py, T>>> {
    match v.cast::<T>() {
        Ok(cell) => Ok(Some(cell.try_borrow()?)),
        Err(_) => Ok(None),
    }
}

/// The error for a masked NumPy scalar used as a position.
fn masked_position() -> PyErr {
    crate::errors::type_err("a masked value is not a position; a missing value names no row")
}

/// A positional slice resolved over `len` items, its bounds read through
/// [`slice_part`] (which shares [`index_integer`] / zero-dimensional NumPy
/// normalization): an `ndarray` subclass's `__index__` never overrides its
/// stored element, and bool / masked / non-integer bounds raise before resolving.
pub(crate) fn slice_indices(
    slice: &Bound<'_, PySlice>,
    len: usize,
) -> PyResult<pyo3::types::slice::PySliceIndices> {
    let start = slice_part(&slice.getattr("start")?, "bound")?;
    let stop = slice_part(&slice.getattr("stop")?, "bound")?;
    let step = match slice_part(&slice.getattr("step")?, "step")? {
        None => 1,
        Some(0) => return Err(crate::errors::val_err("slice step cannot be zero")),
        Some(step) => step.max(-isize::MAX),
    };
    let length = len as isize;
    let adjust = |bound: Option<isize>, default: isize| match bound {
        None => default,
        Some(mut i) => {
            if i < 0 {
                i += length;
                if i < 0 {
                    i = if step < 0 { -1 } else { 0 };
                }
            } else if i >= length {
                i = if step < 0 { length - 1 } else { length };
            }
            i
        }
    };
    let start = adjust(start, if step < 0 { length - 1 } else { 0 });
    let stop = adjust(stop, if step < 0 { -1 } else { length });
    let slicelength = if step < 0 {
        if stop < start { ((start - stop - 1) / (-step) + 1) as usize } else { 0 }
    } else if start < stop {
        ((stop - start - 1) / step + 1) as usize
    } else {
        0
    };
    Ok(pyo3::types::slice::PySliceIndices {
        start,
        stop,
        step,
        slicelength,
    })
}

/// Read one slice `what` ("bound" or "step") through the shared integer admission
/// owner ([`saturated_integer`] / [`index_integer`]), returning `None` when omitted.
/// Refuses booleans ([`is_bool_scalar`] — `True` is never "1") and masked NumPy
/// scalars before resolving.
pub(crate) fn slice_part(part: &Bound<'_, PyAny>, what: &str) -> PyResult<Option<isize>> {
    if part.is_none() {
        return Ok(None);
    }
    if is_bool_scalar(part) {
        return Err(crate::errors::type_err(format!("slice {what} must be an integer, not a boolean")));
    }
    if crate::coerce::is_masked_numpy_scalar(part)? {
        return Err(masked_position());
    }
    let integer = saturated_integer(part)?
        .ok_or_else(|| crate::errors::type_err(format!("slice {what} must be an integer")))?;
    Ok(Some(integer))
}

/// One position of a scalar accessor (`df.iat[i, j]`): an integer, never a bool.
pub(crate) struct Position(pub(crate) isize);

impl<'py> FromPyObject<'_, 'py> for Position {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        match position_key(&ob)? {
            Some(i) => Ok(Position(i)),
            None => Err(crate::errors::type_err(format!(
                "a position must be an integer, got {}",
                ob.get_type().name()?
            ))),
        }
    }
}

pub(crate) fn boolean_position_error(axis: &str) -> PyErr {
    crate::errors::type_err(format!(
        "a boolean is not a {axis} position; use an integer or a boolean mask (a list, array or Series of bools)"
    ))
}

pub(crate) struct ColumnPosition(pub(crate) isize);

impl<'py> FromPyObject<'_, 'py> for ColumnPosition {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if is_bool_scalar(&ob) {
            return Err(boolean_position_error("column"));
        }
        Position::extract(ob).map(|p| Self(p.0))
    }
}

/// The i-th element of a column as a Python scalar.
pub(crate) fn scalar_to_py(py: Python<'_>, col: &Column, row: usize) -> PyResult<Py<PyAny>> {
    box_cell(py, col, row, false)
}

/// Cached numpy scalar **type** objects (`np.float64` etc.), so a boundary box is
/// a single call rather than a re-import + attribute lookup per value. The time
/// types also distinguish time scalars from containers with the same dtype.
pub(crate) struct NumpyTypes {
    float64: Py<PyAny>,
    float32: Py<PyAny>,
    int64: Py<PyAny>,
    int32: Py<PyAny>,
    bool_: Py<PyAny>,
    pub(crate) datetime64: Py<PyAny>,
    pub(crate) timedelta64: Py<PyAny>,
}
pub(crate) static NUMPY_TYPES: PyOnceLock<NumpyTypes> = PyOnceLock::new();
pub(crate) fn numpy_types(py: Python<'_>) -> PyResult<&'static NumpyTypes> {
    if let Some(types) = NUMPY_TYPES.get(py) {
        return Ok(types);
    }
    // Import hooks can execute Python. Resolve the types before locking the cache.
    let np = py.import("numpy")?;
    let ty = |n: &str| np.getattr(n).map(Bound::unbind);
    let types = NumpyTypes {
        float64: ty("float64")?,
        float32: ty("float32")?,
        int64: ty("int64")?,
        int32: ty("int32")?,
        bool_: ty("bool_")?,
        datetime64: ty("datetime64")?,
        timedelta64: ty("timedelta64")?,
    };
    Ok(NUMPY_TYPES.get_or_init(py, || types))
}

/// Box `value` as the numpy scalar `dtype` (the external-boundary representation,
/// e.g. `np.float64(0.0)`); the call narrows it to the target type. Non-numeric
/// dtypes never reach here.
pub(crate) fn numpy_scalar(py: Python<'_>, dtype: DType, value: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let t = numpy_types(py)?;
    let ty = match dtype {
        DType::F64 => &t.float64,
        DType::F32 => &t.float32,
        DType::I64 => &t.int64,
        DType::I32 => &t.int32,
        DType::Bool => &t.bool_,
        _ => return Ok(value.clone().unbind()), // not a numpy-numeric dtype
    };
    ty.bind(py).call1((value,)).map(Bound::unbind)
}

/// A boxed scalar as its numpy type (`np.float64` / `np.float32` / `np.int64` /
/// `np.int32` / `np.bool_`).
pub(crate) fn np_f64(py: Python<'_>, x: f64) -> PyResult<Py<PyAny>> {
    numpy_scalar(py, DType::F64, &x.into_pyobject(py).unwrap())
}
pub(crate) fn np_f32(py: Python<'_>, x: f32) -> PyResult<Py<PyAny>> {
    numpy_scalar(py, DType::F32, &x.into_pyobject(py).unwrap())
}
pub(crate) fn np_i64(py: Python<'_>, x: i64) -> PyResult<Py<PyAny>> {
    numpy_scalar(py, DType::I64, &x.into_pyobject(py).unwrap())
}
pub(crate) fn np_i32(py: Python<'_>, x: i32) -> PyResult<Py<PyAny>> {
    numpy_scalar(py, DType::I32, &x.into_pyobject(py).unwrap())
}
pub(crate) fn np_bool(py: Python<'_>, b: bool) -> PyResult<Py<PyAny>> {
    numpy_scalar(py, DType::Bool, &b.into_pyobject(py).unwrap().to_owned())
}

/// Element `i` as a **numpy** scalar (pandas' direct `s[i]` / `iloc` / `at`
/// semantics), matching the column dtype. Bulk paths (`to_list`, iteration) use
/// [`scalar_to_py`] instead, which yields native Python scalars like pandas.
pub(crate) fn np_scalar_to_py(py: Python<'_>, col: &Column, row: usize) -> PyResult<Py<PyAny>> {
    box_cell(py, col, row, true)
}

/// Box a [`Scalar`] reduction result as its matching numpy scalar (the external
/// representation of `sum` / `min` / … — pandas returns `np.int64` / `np.float64`
/// / `np.bool_`).
pub(crate) fn scalar_to_numpy(py: Python<'_>, value: Scalar) -> PyResult<Py<PyAny>> {
    box_number(py, value, true)
}

fn box_cell(py: Python<'_>, col: &Column, row: usize, numpy: bool) -> PyResult<Py<PyAny>> {
    if !col.is_valid(row) {
        return Ok(na(py));
    }
    match col.view() {
        ColumnView::Str(values, _) => Ok(crate::pyheap::text_object(py, values.get(row))?.unbind()),
        ColumnView::Datetime(values, _) => Py::new(py, PyTimestamp { ns: values[row], tz: Tz::DATETIME_COLUMN }).map(Py::into_any),
        _ => box_number(py, col.numeric_scalar_at(row).map_err(pyerr)?, numpy),
    }
}

fn box_number(py: Python<'_>, value: Scalar, numpy: bool) -> PyResult<Py<PyAny>> {
    if numpy {
        match value {
            Scalar::F64(x) if !x.is_nan() => return np_f64(py, x),
            Scalar::F32(x) if !x.is_nan() => return np_f32(py, x),
            Scalar::I64(x) => return np_i64(py, x),
            Scalar::I32(x) => return np_i32(py, x),
            Scalar::Bool(x) => return np_bool(py, x),
            _ => {}
        }
    }
    Ok(match value {
        Scalar::NA(_) => na(py),
        Scalar::F64(x) => x.into_pyobject(py).unwrap().into_any().unbind(),
        Scalar::F32(x) => f64::from(x).into_pyobject(py).unwrap().into_any().unbind(),
        Scalar::I64(x) => x.into_pyobject(py).unwrap().into_any().unbind(),
        Scalar::I32(x) => x.into_pyobject(py).unwrap().into_any().unbind(),
        Scalar::Bool(x) => x.into_pyobject(py).unwrap().to_owned().into_any().unbind(),
    })
}

mod labels;
pub(crate) use labels::*;
