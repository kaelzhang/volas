//! Boundary marshalling between volas scalars, positions, timestamps, and
//! index labels at the Python / NumPy boundary.

use std::borrow::Cow;

use numpy::{PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyFloat, PyInt, PySlice};
use volas_core::{
    datetime, Column, ColumnView, DType, Index,
    IndexKind, Scalar, Tz,
};

use crate::array_like::NumpyKind;
use crate::cell_scalar::{try_real_parameter, CellScalar, RealParameter};
use crate::coerce::applies;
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

/// A list of integer positions ([`position_key`], element by element), `None` when
/// `key` is no sequence of integers. A plain int64 NumPy array is read by its own
/// layout, without a Python object per element.
pub(crate) fn position_list(key: &Bound<'_, PyAny>) -> PyResult<Option<Vec<isize>>> {
    if key.is_exact_instance_of::<numpy::PyUntypedArray>() {
        if let Some(a) = crate::numpy_input::numpy_input::<i64>(key)? {
            // a position past `isize` saturates: it is out of range, as `norm_idx` says
            let saturate = |i: i64| isize::try_from(i).unwrap_or(if i < 0 { isize::MIN } else { isize::MAX });
            return a.map("row positions", saturate).map(Some);
        }
    }
    // Each item is converted as it is read: no Python object is kept per position. An
    // item's own error (a bool, a masked scalar) is the caller's, never "no positions".
    let mut refused = None;
    let read = |item: Bound<'_, PyAny>| {
        Ok(match position_key(&item) {
            Ok(Some(i)) => std::ops::ControlFlow::Continue(Some(i)),
            Ok(None) => std::ops::ControlFlow::Break(()),
            Err(error) => {
                refused = Some(error);
                std::ops::ControlFlow::Break(())
            }
        })
    };
    let positions = applies(crate::sequence::sequence_with(key, "row positions", read))?.flatten();
    refused.map_or(Ok(positions), Err)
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

/// Render an index label at position `i` as a **typed** Python object: a
/// [`Timestamp`](PyTimestamp) for a DatetimeIndex (carrying the frame tz, so
/// `df.loc[row.name]` round-trips on the absolute instant), else the int / str
/// label. Display layers render the readable string form separately.
pub(crate) fn label_to_py(py: Python<'_>, index: &Index, i: usize) -> PyResult<Py<PyAny>> {
    Ok(match index.kind() {
        IndexKind::Datetime(v, tz) => {
            return Py::new(py, PyTimestamp { ns: v[i], tz: tz.clone() })
            .map(|v| v.into_any())
        }
        IndexKind::Int64(v) => v[i].into_pyobject(py).unwrap().into_any().unbind(),
        IndexKind::Range { start, .. } => (start + i as i64).into_pyobject(py).unwrap().into_any().unbind(),
        IndexKind::IntRange(_) => index.label_at(i).as_i64().unwrap().into_pyobject(py).unwrap().into_any().unbind(),
        IndexKind::Str(v) => crate::pyheap::text_object(py, v.get(i))?.unbind(),
    })
}

/// The zone a Python timestamp is written in.
pub(crate) enum Zone {
    /// An instant: an aware `Timestamp` / `datetime`, an offset-carrying string.
    Aware(Tz),
    /// A wall clock with no zone: a naive `Timestamp` / `datetime` / string.
    Naive,
    /// No zone either way — a raw epoch-ns count: an integer or a NumPy `datetime64`
    /// (the form a frame exports its instants in), read in the frame's own zone.
    Unzoned,
}

/// The zone `key` (a timestamp as `parse_ts_in_tz` accepts it) is written in.
pub(crate) fn timestamp_zone(key: &Bound<'_, PyAny>) -> PyResult<Zone> {
    if let Ok(ts) = key.extract::<PyRef<PyTimestamp>>() {
        return Ok(if ts.tz.is_aware() { Zone::Aware(ts.tz.clone()) } else { Zone::Naive });
    }
    if let Ok(s) = key.extract::<String>() {
        return match datetime::offset_suffix_secs(&s) {
            Some(offset) => Ok(Zone::Aware(Tz::fixed(offset).map_err(pyerr)?)),
            None => Ok(Zone::Naive),
        };
    }
    if key.is_instance_of::<pyo3::types::PyDateTime>() {
        let off = key.call_method0("utcoffset")?;
        if !off.is_none() {
            return Ok(Zone::Aware(crate::scalar::zone_of(key)?));
        }
        return Ok(Zone::Naive);
    }
    if index_integer(key)?.is_some() || crate::coerce::numpy_time_value(key, "M").is_some() {
        return Ok(Zone::Unzoned);
    }
    Ok(Zone::Naive)
}

/// The zone of the row labels supplied as `index=`: pandas index or dtype metadata,
/// or the one zone every aware `Timestamp` / `datetime` among the labels carries.
/// Raw NumPy values and naive wall clocks have no zone.
/// Aware and naive timestamps, or two zones, in one index raise.
pub(crate) fn labels_zone(labels: &Bound<'_, PyAny>) -> PyResult<Option<Tz>> {
    // Series.tz belongs to its own row index. Here the column supplies the labels,
    // the same operation as DataFrame.set_index.
    if labels.is_instance_of::<PySeries>() {
        return Ok(None);
    }
    // A NumPy array (by its own dtype) can carry zones only in its object elements.
    if labels.cast::<PyUntypedArray>().is_ok_and(|array| NumpyKind::of_dtype(&array.dtype()) != NumpyKind::Object) {
        return Ok(None);
    }
    if let Some(tz) = labels.getattr_opt("tz")? {
        if !tz.is_none() {
            return Ok(Some(crate::scalar::tz_from_py(&tz)?));
        }
        return Ok(None);
    }
    if let Some(dtype) = labels.getattr_opt("dtype")? {
        let tz = match dtype.getattr_opt("pyarrow_dtype")? {
            Some(arrow) => arrow.getattr_opt("tz")?,
            None => dtype.getattr_opt("tz")?,
        };
        if let Some(tz) = tz.filter(|tz| !tz.is_none()) {
            return Ok(Some(crate::scalar::tz_from_py(&tz)?));
        }
    }
    let raw = crate::array_like::dtype_kind(labels)?.is_some_and(|kind| kind != NumpyKind::Object);
    if raw {
        return Ok(None);
    }
    let mut seen: Option<Option<Tz>> = None;
    let mut inspect = |item: &Bound<'_, PyAny>| -> PyResult<()> {
        let scalar = CellScalar::of(item)?;
        if !scalar.is_instant() {
            return Ok(());
        }
        // a plain `date` is a day's wall clock: naive, as a naive `datetime` is;
        // raw NumPy datetime64 values carry no zone.
        let zone = match timestamp_zone(scalar.value())? {
            Zone::Aware(tz) => Some(tz),
            Zone::Naive => None,
            Zone::Unzoned => return Ok(()),
        };
        match &seen {
            None => seen = Some(zone),
            Some(first) if *first == zone => {}
            Some(first) => {
                return Err(crate::errors::val_err(match (first, zone) {
                    (Some(a), Some(b)) => format!(
                        "cannot use timestamps in two zones ({} and {}) as one index — \
                         tz_convert them to one zone first",
                        a.name(),
                        b.name()
                    ),
                    _ => "cannot use tz-aware and tz-naive timestamps as one index — \
                          tz_localize the naive ones first"
                        .to_string(),
                }))
            }
        }
        Ok(())
    };
    if let Some(snap) = crate::sequence::SequenceSnapshot::try_from_container(labels, "list")? {
        for item in snap.as_slice() {
            inspect(item)?;
        }
        snap.check_source_unchanged()?;
        return Ok(seen.flatten());
    }
    let Ok(items) = crate::sequence::sequence_iter(labels) else {
        return Ok(None);
    };
    for item in items {
        inspect(&item?)?;
    }
    Ok(seen.flatten())
}

/// The one error for a masked NumPy scalar used as a timestamp or index label.
pub(crate) fn masked_label_error() -> PyErr {
    crate::errors::val_err(
        "a masked value is not a valid timestamp; a missing instant is volas.NA",
    )
}

/// Structured error for datetime slice bounds, distinguishing a non-timestamp
/// type from domain or Python errors without inspecting `PyErr` classes.
pub(crate) enum LabelBoundTsError {
    BadType,
    Other(PyErr),
}

pub(crate) fn parse_ts_for_slice_bound(
    key: &Bound<'_, PyAny>,
    tz: &Tz,
) -> Result<i64, LabelBoundTsError> {
    parse_ts_with(key, tz, crate::array_like::label_integer).map_err(|error| {
        if error.bad_type {
            LabelBoundTsError::BadType
        } else {
            LabelBoundTsError::Other(error.cause)
        }
    })
}

struct TimestampError {
    cause: PyErr,
    invalid_wall: bool,
    bad_type: bool,
}

impl TimestampError {
    /// A text or civil clock can name no local instant. Keep that distinct
    /// from errors raised while extracting a key's Python fields.
    fn wall(error: volas_core::VolasError) -> Self {
        Self {
            invalid_wall: matches!(error, volas_core::VolasError::Value(_)),
            bad_type: false,
            cause: pyerr(error),
        }
    }

    fn bad_type(cause: PyErr) -> Self {
        Self { invalid_wall: false, bad_type: true, cause }
    }
}

impl From<PyErr> for TimestampError {
    fn from(cause: PyErr) -> Self {
        Self { cause, invalid_wall: false, bad_type: false }
    }
}

fn parse_ts_with(
    key: &Bound<'_, PyAny>,
    tz: &Tz,
    read_int: impl for<'py> Fn(&Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyInt>>>,
) -> Result<i64, TimestampError> {
    // None is not a constructable instant: volas has no NaT scalar — a missing
    // instant is volas.NA. A clean ValueError, never a label
    // KeyError.
    if key.is_none() {
        return Err(crate::errors::val_err(
            "None is not a valid timestamp; a missing instant is volas.NA",
        ).into());
    }
    if let Ok(ts) = key.extract::<PyRef<PyTimestamp>>() {
        return if ts.tz.is_aware() || !tz.is_aware() {
            Ok(ts.ns)
        } else {
            tz.localize_from(ts.ns, &ts.tz).map_err(TimestampError::wall)
        };
    }
    if let Ok(s) = key.extract::<String>() {
        // Text names no instant when it is not a datetime, lies between nanosecond grid
        // points, or names a wall clock `tz` skips (a DST gap) or repeats (a fold). A
        // row-label lookup turns these into a missing label ([`parse_label_in_tz`]).
        return match datetime::locate_ns_in_tz(&s, tz) {
            Ok(instant) => instant.exact().ok_or_else(|| TimestampError {
                invalid_wall: true,
                bad_type: false,
                cause: pyerr(volas_core::VolasError::PrecisionLoss(
                    "fractional seconds beyond nanosecond precision cannot match an exact datetime64[ns] label".into(),
                )),
            }),
            Err(err) => Err(TimestampError::wall(err)),
        };
    }
    // A stdlib `datetime.datetime` / `datetime.date` — and their subclasses,
    // notably `pd.Timestamp` and `pd.NaT`: read from its components
    // (exact to the nanosecond, any second-precision offset) — an aware value at
    // its own offset, a naive one as a wall clock in `tz`. `pd.NaT` has no
    // components -> a clean ValueError, not a label KeyError.
    if key.is_instance_of::<pyo3::types::PyDate>() {
        let (wall, offset) = crate::scalar::datetime_wall_and_offset(key)?;
        return if let Some(offset) = offset {
            datetime::offset_wall_instant(&wall, offset).map_err(|err| pyerr(err).into())
        } else {
            tz.localize(wall).map_err(TimestampError::wall)
        };
    }
    // a masked NumPy scalar names no instant: its hidden value is never read as one
    if !key.is_exact_instance_of::<pyo3::types::PyInt>() && crate::coerce::is_masked_numpy_scalar(key)? {
        return Err(masked_label_error().into());
    }
    if let Some(integer) = read_int(key)? {
        // Reject the NaT sentinel and integers outside the representable epoch range.
        let i = try_py_int_i64(&integer).ok_or_else(|| {
            crate::pyerr(volas_core::VolasError::Overflow(format!(
                "epoch {integer} ns is outside the datetime64[ns] range",
            )))
        })?;
        return datetime::instant(Some(i)).map_err(|err| pyerr(err).into());
    }
    // A numpy datetime64 scalar (any unit): its native-unit value scaled by the core
    // unit owner (checked; NumPy's own ns cast would wrap). This lets a Timestamp cell
    // compare against `np.datetime64(...)` and lets `df.loc[np.datetime64(...)]`
    // resolve — the same instant, just spelled in numpy's vocabulary. Non-datetime
    // numpy scalars fall through to the error.
    if let Some(value) = crate::coerce::numpy_time_value(key, "M") {
        let (unit, count, raw) = value?;
        if raw == datetime::NAT {
            return Err(crate::errors::val_err(
                "NaT (i64::MIN) is not a valid timestamp; a missing instant is volas.NA",
            ).into());
        }
        return datetime::datetime64_to_ns(raw, &unit, count).map_err(|err| pyerr(err).into());
    }
    Err(TimestampError::bad_type(not_a_timestamp(key)?))
}

/// The error for a value of no timestamp type.
fn not_a_timestamp(key: &Bound<'_, PyAny>) -> PyResult<PyErr> {
    Ok(crate::errors::type_err(format!(
        "cannot convert {} to a timestamp: expected a datetime string, a datetime, an \
         integer (epoch ns) or a numpy datetime64",
        key.get_type().name()?
    )))
}

/// A row label of a datetime index in `tz`: the instant [`parse_ts_with`] builds,
/// except that a key which names no instant — unparseable text, a wall
/// clock in a DST gap / fold, or a value of no timestamp type — is a missing label: a
/// KeyError carrying the reason, as pandas' `.loc` raises KeyError for it. `None`, NaT
/// and an out-of-range instant keep their ValueError / OverflowError.
pub(crate) fn parse_label_in_tz<'py>(key: &Bound<'py, PyAny>, tz: &Tz) -> Result<i64, LabelError<'py>> {
    parse_ts_with(key, tz, crate::array_like::label_integer).map_err(|error| {
        let TimestampError { cause, invalid_wall, bad_type } = error;
        if invalid_wall || bad_type || cause.is_instance_of::<PyTypeError>(key.py()) {
            LabelError::Missing(crate::array_like::DeferredError::InvalidDatetimeLabel { key: key.clone(), cause })
        } else {
            LabelError::Conversion(cause)
        }
    })
}

/// The `.index` row labels as a NumPy array. A DatetimeIndex exports its **UTC**
/// instants as `datetime64[ns]` (NumPy has no zone slot, the rule for datetime data
/// at the NumPy boundary; such a label read back is the same instant, see
/// [`Zone::Unzoned`]); a string index becomes an object array. Built by
/// [`index_plan`].
pub(crate) fn index_values<'py>(py: Python<'py>, index: &Index) -> PyResult<Bound<'py, PyAny>> {
    let role = match index.kind() {
        IndexKind::Datetime(..) => "datetime index labels",
        IndexKind::Str(_) => "string index labels",
        _ => "integer index labels",
    };
    let mut build = index_plan(py, index)?.admit(role)?;
    let out = build_index(py, &mut build, index)?;
    build.finish()?;
    Ok(out)
}

/// The labels of `index` as a NumPy array, built by `build` from the buffers
/// [`index_plan`] lists.
pub(crate) fn build_index<'py>(py: Python<'py>, build: &mut crate::export_plan::Build, index: &Index) -> PyResult<Bound<'py, PyAny>> {
    let n = index.len();
    Ok(match index.kind() {
        IndexKind::Datetime(v, _) => build
            .values(
                py,
                || {
                    let mut out = volas_core::reserve_rows(v.len(), "datetime index labels").map_err(pyerr)?;
                    out.extend_from_slice(v);
                    Ok(out)
                },
                n,
            )?
            .call_method1("view", ("datetime64[ns]",))?,
        IndexKind::Int64(_) | IndexKind::Range { .. } | IndexKind::IntRange(_) => {
            build.values(py, || index.to_i64_labels().map_err(pyerr), n)?
        }
        IndexKind::Str(v) => build.object_array(py, n, |i| {
            Ok(crate::pyheap::text_object(py, v.get(i))?.unbind())
        })?,
    })
}

/// [`index_values`]'s buffers: the labels as an `int64` / `datetime64[ns]`
/// array, or a string index's labels boxed into an object array.
pub(crate) fn index_plan(py: Python<'_>, index: &Index) -> PyResult<crate::export_plan::ExportPlan> {
    let n = index.len();
    let mut plan = crate::export_plan::ExportPlan::new(n);
    match index.kind() {
        IndexKind::Str(_) => {
            plan.object_array(n, crate::pyheap::label_objects(py, index)?);
        }
        _ => {
            plan.hold(crate::export_plan::Buffer::Values { cells: n, itemsize: 8 });
        }
    }
    Ok(plan)
}

/// The `[start, end)` row window of pandas `head` / `tail` over `len` rows.
/// `n` follows Python slicing (pandas-identical): `head(n)` is `iloc[:n]` — a
/// negative `n` drops the last `-n` rows — and `tail(n)` is `iloc[-n:]` — a
/// negative `n` drops the first `-n` rows. So `head(-1)` is "all but the last
/// row" and `tail(-1)` is "all but the first"; past-the-length values clamp.
pub(crate) fn head_tail_window(n: isize, len: usize, is_head: bool) -> (usize, usize) {
    let l = len as isize;
    if is_head {
        let end = if n >= 0 { n.min(l) } else { (l + n).max(0) };
        (0, end as usize)
    } else {
        let start = if n >= 0 { len.saturating_sub(n.unsigned_abs()) } else { n.unsigned_abs().min(len) };
        (start, len)
    }
}

/// Parse the `keep` option (`"first"` or `"last"`) shared by `duplicated` and `drop_duplicates`.
pub(crate) fn parse_duplicate_keep(keep: &str) -> PyResult<volas_core::DuplicateKeep> {
    match keep {
        "first" => Ok(volas_core::DuplicateKeep::First),
        "last" => Ok(volas_core::DuplicateKeep::Last),
        other => Err(crate::errors::val_err(format!("keep must be 'first' or 'last', got {other:?}"))),
    }
}

/// Resolve a possibly-negative index to `[0, len)`.
pub(crate) fn norm_idx(i: isize, len: usize) -> PyResult<usize> {
    let n = len as isize;
    let i = if i < 0 { i + n } else { i };
    if i < 0 || i >= n { Err(crate::errors::index_err("index out of range")) } else { Ok(i as usize) }
}

/// A `round` place count follows Python's integer protocol and excludes bools.
/// Past ±400 places every float result has saturated (the value itself, or a
/// signed 0), so a count beyond `i32` is clamped to it.
#[derive(Clone, Copy)]
pub(crate) struct DecimalPlaces(pub(crate) i32);

impl<'py> FromPyObject<'_, 'py> for DecimalPlaces {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let integer = integer_argument(&ob, "decimals")?;
        Ok(DecimalPlaces(match crate::array_like::py_int_range(&integer) {
            crate::array_like::PyIntRange::Exact(k) => {
                    k.clamp(i32::MIN as i64, i32::MAX as i64) as i32
                }
                crate::array_like::PyIntRange::AboveMax => i32::MAX,
            crate::array_like::PyIntRange::BelowMin => i32::MIN,
        }))
    }
}
