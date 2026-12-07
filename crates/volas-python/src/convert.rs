//! Boundary marshalling between volas scalars, positions, timestamps, and
//! index labels at the Python / NumPy boundary.

use std::borrow::Cow;

use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIndexError, PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyComplex, PyDict, PyFloat, PyInt, PyList, PySlice, PyTime};
use volas_core::{
    datetime, Column, ColumnView, DType, Index,
    IndexKind, Scalar, Tz,
};

#[allow(unused_imports)]
use crate::*;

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
        || crate::array_like::numpy_dtype(key)?.is_some_and(|dtype| !matches!(dtype.kind(), b'i' | b'u'))
        || crate::coerce::is_masked_numpy_scalar(key)?
    {
        return Ok(None);
    }
    let target = if let Ok(array) = key.cast::<PyUntypedArray>() {
        if array.ndim() != 0 || !matches!(array.dtype().kind(), b'i' | b'u') {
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
    index_integer(key)?.ok_or_else(|| PyTypeError::new_err(format!("{name} must be an integer")))
}

/// PyO3 argument readers keep the method's native Rust type and its default.
pub(crate) fn extract_integer<T>(key: &Bound<'_, PyAny>) -> PyResult<T>
where
    T: for<'a, 'py> FromPyObject<'a, 'py, Error = PyErr>,
{
    integer_argument(key, "argument")?.extract()
}

pub(crate) fn extract_optional_integer<T>(key: &Bound<'_, PyAny>) -> PyResult<Option<T>>
where
    T: for<'a, 'py> FromPyObject<'a, 'py, Error = PyErr>,
{
    if key.is_none() { Ok(None) } else { extract_integer(key).map(Some) }
}

enum RealParameter<'a, 'py> {
    Bool(bool),
    Integer(Cow<'a, Bound<'py, PyAny>>),
    Float(Cow<'a, Bound<'py, PyAny>>),
}

/// Classify the stored scalar before invoking any numeric conversion protocol.
fn real_parameter<'a, 'py>(
    key: &'a Bound<'py, PyAny>,
    invalid: fn() -> PyErr,
) -> PyResult<RealParameter<'a, 'py>> {
    use RealParameter::{Bool, Float, Integer};
    let value = match key.cast::<PyUntypedArray>() {
        // Reject from metadata before unboxing can copy a variable-width value.
        Ok(array) if array.ndim() == 0 && matches!(array.dtype().kind(), b'b' | b'i' | b'u' | b'f' | b'O') => {
            Cow::Owned(crate::cell_scalar::normalize_numpy_scalar(array)?)
        }
        Ok(_) => return Err(invalid()),
        Err(_) => Cow::Borrowed(key),
    };
    if let Ok(flag) = value.cast_exact::<PyBool>() {
        return Ok(Bool(flag.is_true()));
    }
    if value.is_exact_instance_of::<PyInt>() {
        return Ok(Integer(value));
    }
    if value.is_exact_instance_of::<PyFloat>() {
        return Ok(Float(value));
    }
    if let Some(dtype) = crate::array_like::numpy_dtype(&value)? {
        // The dtype must be checked before unboxing: datetime64[ns], for example,
        // unboxes to a Python int. Base generic.item bypasses scalar subclass hooks.
        return match dtype.kind() {
            b'b' => crate::array_like::numpy_scalar_item(&value)?.extract().map(Bool),
            b'i' | b'u' => Ok(Integer(Cow::Owned(crate::array_like::numpy_scalar_item(&value)?))),
            b'f' => Ok(Float(Cow::Owned(crate::array_like::numpy_scalar_item(&value)?))),
            _ => Err(invalid()),
        };
    }
    if value.is_instance_of::<PyComplex>() || value.is_instance_of::<PyTime>() {
        return Err(invalid());
    }
    // The normalized value still has to satisfy the cell scalar's type rules.
    // A numeric protocol on a temporal, Decimal or missing scalar cannot change its type.
    let scalar = crate::CellScalar::of(&value)?;
    scalar.numeric_operand()?;
    if scalar.is_text() || scalar.is_missing_symbol()
        || crate::array_like::is_array(&value)?
    {
        return Err(invalid());
    }
    let ty = value.get_type();
    if ty.hasattr("__index__")? {
        Ok(Integer(value))
    } else if ty.hasattr("__float__")? {
        Ok(Float(value))
    } else {
        Err(invalid())
    }
}

fn expected_real_scalar() -> PyErr {
    PyTypeError::new_err("expected a real scalar without a mask or boolean dtype")
}

/// A real scalar argument with Python's numeric conversion protocol.
pub(crate) fn extract_real(key: &Bound<'_, PyAny>) -> PyResult<f64> {
    if let Ok(float) = key.cast_exact::<PyFloat>() {
        return Ok(float.value());
    }
    match real_parameter(key, expected_real_scalar)? {
        RealParameter::Bool(_) => Err(expected_real_scalar()),
        RealParameter::Integer(value) | RealParameter::Float(value) => value.extract(),
    }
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
            PyTypeError::new_err("clip bound must be a numeric scalar or None")
        })? {
            RealParameter::Bool(flag) => return Ok(Self::Bool(flag)),
            RealParameter::Integer(value) => {
                let integer = read_index(&value)?;
                match integer.extract::<i64>() {
                    Ok(value) => BoundValue::Integer(value),
                    Err(_) => BoundValue::WideInteger(crate::cell_scalar::wide_integer_as_float(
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
        return Err(PyTypeError::new_err("boolean clip bounds require boolean columns"));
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
    let Some(integer) = index_integer(key)? else { return Ok(None) };
    Ok(Some(match crate::array_like::py_int_range(&integer) {
        crate::array_like::PyIntRange::BelowMin => isize::MIN,
        crate::array_like::PyIntRange::AboveMax => isize::MAX,
        crate::array_like::PyIntRange::Exact(v) => v.clamp(isize::MIN as i64, isize::MAX as i64) as isize,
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
    PyTypeError::new_err("a masked value is not a position; a missing value names no row")
}

/// A list of integer positions ([`position_key`], element by element), `None` when
/// `key` is no sequence of integers. A plain int64 NumPy array is read by its own
/// layout, without a Python object per element.
pub(crate) fn position_list(key: &Bound<'_, PyAny>) -> PyResult<Option<Vec<isize>>> {
    if key.is_exact_instance_of::<numpy::PyUntypedArray>() {
        if let Some(a) = crate::coerce::numpy_input::<i64>(key)? {
            // a position past `isize` saturates: it is out of range, as `norm_idx` says
            let saturate = |i: i64| isize::try_from(i).unwrap_or(if i < 0 { isize::MIN } else { isize::MAX });
            let mut positions = volas_core::reserve_rows(a.values().len(), "row positions").map_err(crate::pyerr)?;
            positions.extend(a.values().iter().map(|&i| saturate(i)));
            return Ok(Some(positions));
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
        Some(0) => return Err(PyValueError::new_err("slice step cannot be zero")),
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
        return Err(PyTypeError::new_err(format!("slice {what} must be an integer, not a boolean")));
    }
    if crate::coerce::is_masked_numpy_scalar(part)? {
        return Err(masked_position());
    }
    let integer = saturated_integer(part)?
        .ok_or_else(|| PyTypeError::new_err(format!("slice {what} must be an integer")))?;
    Ok(Some(integer))
}

/// One position of a scalar accessor (`df.iat[i, j]`): an integer, never a bool.
pub(crate) struct Position(pub(crate) isize);

impl<'py> FromPyObject<'_, 'py> for Position {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        match position_key(&ob)? {
            Some(i) => Ok(Position(i)),
            None => Err(PyTypeError::new_err(format!(
                "a position must be an integer, got {}",
                ob.get_type().name()?
            ))),
        }
    }
}

pub(crate) fn boolean_position_error(axis: &str) -> PyErr {
    PyTypeError::new_err(format!(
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
pub(crate) fn scalar_to_py(py: Python<'_>, col: &Column, i: usize) -> PyResult<Py<PyAny>> {
    Ok(match col.view() {
        ColumnView::F64(v) => v[i].into_pyobject(py).unwrap().into_any().unbind(),
        ColumnView::F32(v) => (v[i] as f64).into_pyobject(py).unwrap().into_any().unbind(),
        // an int/bool missing cell is the volas.NA symbol (pandas tolist semantics)
        ColumnView::I64(v, val) if val.is_valid(i) => v[i].into_pyobject(py).unwrap().into_any().unbind(),
        ColumnView::I32(v, val) if val.is_valid(i) => (v[i] as i64).into_pyobject(py).unwrap().into_any().unbind(),
        ColumnView::Bool(v, val) if val.is_valid(i) => {
            v[i].into_pyobject(py).unwrap().to_owned().into_any().unbind()
        }
        ColumnView::Str(v, val) if val.is_valid(i) => v.get(i).into_pyobject(py).unwrap().into_any().unbind(),
        ColumnView::I64(..) | ColumnView::I32(..) | ColumnView::Bool(..) | ColumnView::Str(..) => na(py),
        // a datetime cell is a volas.Timestamp (matching the index-label
        // scalar type and pandas); a NaT cell is volas.NA (the unified missing
        // singleton). A column holds UTC instants, so the cell is UTC-aware.
        ColumnView::Datetime(v) if v[i] == i64::MIN => na(py),
        ColumnView::Datetime(v) => return Py::new(py, PyTimestamp { ns: v[i], tz: Tz::DATETIME_COLUMN })
            .map(|v| v.into_any()),
    })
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
pub(crate) fn np_scalar_to_py(py: Python<'_>, col: &Column, i: usize) -> PyResult<Py<PyAny>> {
    match col.view() {
        // a float carries missing in-band as NaN -> np.float64(nan), like pandas.
        ColumnView::F64(v) => np_f64(py, v[i]),
        ColumnView::F32(v) => np_f32(py, v[i]),
        // an int/bool missing cell surfaces as the volas.NA symbol.
        ColumnView::I64(v, val) => if val.is_valid(i) { np_i64(py, v[i]) } else { Ok(na(py)) },
        ColumnView::I32(v, val) => if val.is_valid(i) { np_i32(py, v[i]) } else { Ok(na(py)) },
        ColumnView::Bool(v, val) => if val.is_valid(i) { np_bool(py, v[i]) } else { Ok(na(py)) },
        // str -> Python str; datetime -> np.datetime64 (already numpy) — as scalar_to_py.
        ColumnView::Str(_, _) | ColumnView::Datetime(_) => scalar_to_py(py, col, i),
    }
}

/// Box a [`Scalar`] reduction result as its matching numpy scalar (the external
/// representation of `sum` / `min` / … — pandas returns `np.int64` / `np.float64`
/// / `np.bool_`).
pub(crate) fn scalar_to_numpy(py: Python<'_>, s: Scalar) -> PyResult<Py<PyAny>> {
    match s {
        Scalar::F64(x) => np_f64(py, x),
        Scalar::F32(x) => np_f32(py, x),
        Scalar::I64(x) => np_i64(py, x),
        Scalar::I32(x) => np_i32(py, x),
        Scalar::Bool(b) => np_bool(py, b),
    }
}

/// The min/max **value** at `want_max`, typed by dtype: numeric/bool reduce to a
/// numpy scalar (native and exact — an i64 extreme survives past 2^53), `str` to
/// a Python `str`, `datetime` to `np.datetime64`. Order-based selection, so it
/// never routes str/datetime through the f64 funnel (which would collapse them).
/// An all-NA str/datetime column yields `volas.NA`; numeric yields `np.float64`
/// NaN (the existing [`Column::extreme`] behaviour). Backs `Series.min`/`max`.
pub(crate) fn extreme_value(py: Python<'_>, col: &Column, want_max: bool) -> PyResult<Py<PyAny>> {
    match col.view() {
        ColumnView::Str(..) | ColumnView::Datetime(..) => match col.arg_extreme(want_max) {
            Some(i) => scalar_to_py(py, col, i),
            None => Ok(na(py)),
        },
        _ => scalar_to_numpy(py, col.extreme(want_max)),
    }
}

/// Render an index label at position `i` as a **typed** Python object: a
/// [`Timestamp`](PyTimestamp) for a DatetimeIndex (carrying the frame tz, so
/// `df.loc[row.name]` round-trips on the absolute instant), else the int / str
/// label. Display layers render the readable string form separately.
pub(crate) fn label_to_py(py: Python<'_>, index: &Index, i: usize) -> PyResult<Py<PyAny>> {
    Ok(match index.kind() {
        IndexKind::Datetime(v, tz) => return Py::new(py, PyTimestamp { ns: v[i], tz: tz.clone() })
            .map(|v| v.into_any()),
        IndexKind::Int64(v) => v[i].into_pyobject(py).unwrap().into_any().unbind(),
        IndexKind::Range { start, .. } => (start + i as i64).into_pyobject(py).unwrap().into_any().unbind(),
        IndexKind::IntRange(_) => index.label_at(i).as_i64().unwrap().into_pyobject(py).unwrap().into_any().unbind(),
        IndexKind::Str(v) => v.get(i).into_pyobject(py).unwrap().into_any().unbind(),
    })
}

// The CPython heap one boxed value takes ([`scalar_to_py`] / [`label_to_py`]):
// a float object, an int object of one or two digits (8-byte aligned), a compact
// str object's header and terminator before its characters, and a
// `volas.Timestamp` instance. A bool or missing cell is a shared singleton.
const FLOAT_OBJECT: u16 = 24;
const INT_OBJECT: u16 = 32;
const STR_OBJECT: u16 = 80;
const TIMESTAMP_OBJECT: u16 = 32 + std::mem::size_of::<PyTimestamp>() as u16;

/// Admit boxing every cell of `col` into Python objects held by `slot_copies`
/// pointer arrays (a `Vec`, a `list`, an object array), before any is created.
pub(crate) fn admit_cell_objects(col: &Column, slot_copies: u8, role: &str) -> PyResult<()> {
    let n = col.len();
    volas_core::admit_bytes(n, cell_object_bytes(col, slot_copies), role).map_err(pyerr)
}

/// [`admit_cell_objects`] beside `extra` bytes of the export's own containers.
pub(crate) fn admit_cell_objects_with(col: &Column, extra: u128, role: &str) -> PyResult<()> {
    let n = col.len();
    volas_core::admit_bytes(n, cell_object_bytes(col, 0).saturating_add(extra), role).map_err(pyerr)
}

/// [`admit_cell_objects`] for the cells of a string buffer.
pub(crate) fn admit_str_objects(v: &volas_core::StrBuffer, valid: &volas_core::Validity, slot_copies: u8, role: &str) -> PyResult<()> {
    volas_core::admit_bytes(v.len(), str_object_bytes(v, valid, slot_copies), role).map_err(pyerr)
}

fn cell_object_bytes(col: &Column, slot_copies: u8) -> u128 {
    let n = col.len();
    let header = match col.view() {
        ColumnView::Str(v, valid) => return str_object_bytes(v, valid, slot_copies),
        ColumnView::F64(_) | ColumnView::F32(_) => FLOAT_OBJECT,
        ColumnView::I64(..) | ColumnView::I32(..) => INT_OBJECT,
        ColumnView::Bool(..) => 0,
        ColumnView::Datetime(_) => TIMESTAMP_OBJECT,
    };
    footprint(n, n, header, 0, slot_copies)
}

/// Every present string cell's header and UTF-8 bytes (an upper bound of its
/// stored characters); a missing cell is the shared missing singleton.
fn str_object_bytes(v: &volas_core::StrBuffer, valid: &volas_core::Validity, slot_copies: u8) -> u128 {
    let present = v.len() - valid.null_count();
    footprint(v.len(), present, STR_OBJECT, v.buffers().1.len() as u128, slot_copies)
}

/// The bytes of boxing every label of `index` ([`label_to_py`]).
pub(crate) fn label_object_bytes(index: &Index) -> u128 {
    let n = index.len();
    let (header, payload) = match index.kind() {
        IndexKind::Datetime(..) => (TIMESTAMP_OBJECT, 0),
        IndexKind::Int64(_) | IndexKind::Range { .. } | IndexKind::IntRange(_) => (INT_OBJECT, 0),
        IndexKind::Str(v) => (STR_OBJECT, v.buffers().1.len() as u128),
    };
    footprint(n, n, header, payload, 0)
}

fn footprint(n: usize, objects: usize, header: u16, payload: u128, slot_copies: u8) -> u128 {
    volas_core::PyObjectFootprint {
        per_object_header: header,
        object_count: if header == 0 { 0 } else { objects },
        payload_bytes: payload,
        pointer_slots: n,
        slot_copies,
    }
    .bytes()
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
    if labels.cast::<PyUntypedArray>().is_ok_and(|array| array.dtype().kind() != b'O') {
        return Ok(None);
    }
    if let Ok(tz) = labels.getattr("tz") {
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
    let raw = crate::array_like::dtype_kind(labels)?.is_some_and(|kind| kind != b'O');
    if raw {
        return Ok(None);
    }
    let Ok(items) = crate::sequence::sequence_iter(labels) else { return Ok(None) };
    let mut seen: Option<Option<Tz>> = None;
    for item in items {
        let item = item?;
        let scalar = CellScalar::of(&item)?;
        if !scalar.is_instant() {
            continue;
        }
        // a plain `date` is a day's wall clock: naive, as a naive `datetime` is;
        // raw NumPy datetime64 values carry no zone.
        let zone = match timestamp_zone(scalar.value())? {
            Zone::Aware(tz) => Some(tz),
            Zone::Naive => None,
            Zone::Unzoned => continue,
        };
        match &seen {
            None => seen = Some(zone),
            Some(first) if *first == zone => {}
            Some(first) => {
                return Err(PyValueError::new_err(match (first, zone) {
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
    }
    Ok(seen.flatten())
}

/// Parse a Python timestamp to epoch-ns. Naive wall clocks use `tz`; aware
/// timestamps and integer epoch-ns values already name an instant.
pub(crate) fn parse_ts_in_tz(key: &Bound<'_, PyAny>, tz: &Tz) -> PyResult<i64> {
    parse_ts_with(key, tz, index_integer).map_err(|error| error.cause)
}

/// The one error for a masked NumPy scalar used as a timestamp or index label.
pub(crate) fn masked_label_error() -> PyErr {
    PyValueError::new_err(
        "a masked value is not a valid timestamp; a missing instant is volas.NA",
    )
}

/// Parse a datetime index label in `tz` without invoking `__index__`: integer
/// epoch-ns labels match exact Python/NumPy integer values only.
pub(crate) fn parse_ts_for_label(key: &Bound<'_, PyAny>, tz: &Tz) -> PyResult<i64> {
    parse_ts_with(key, tz, crate::array_like::label_integer).map_err(|error| error.cause)
}

struct TimestampError {
    cause: PyErr,
    invalid_wall: bool,
}

impl TimestampError {
    /// A text or civil clock can name no local instant. Keep that distinct
    /// from errors raised while extracting a key's Python fields.
    fn wall(error: volas_core::VolasError) -> Self {
        Self { invalid_wall: matches!(error, volas_core::VolasError::Value(_)), cause: pyerr(error) }
    }
}

impl From<PyErr> for TimestampError {
    fn from(cause: PyErr) -> Self {
        Self { cause, invalid_wall: false }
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
        return Err(PyValueError::new_err(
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
        // Text names no instant when it is not a datetime or names a wall clock `tz`
        // skips (a DST gap) or repeats (a fold): a ValueError saying which, with the
        // zone (pandas' NonExistentTimeError / AmbiguousTimeError are ValueErrors); an
        // instant outside the datetime64[ns] range is an OverflowError. A row-label
        // lookup turns the first into a missing label ([`parse_label_in_tz`]).
        return datetime::parse_ns_in_tz(&s, tz).map_err(TimestampError::wall);
    }
    // A stdlib `datetime.datetime` / `datetime.date` — and their subclasses,
    // notably `pd.Timestamp` and `pd.NaT`: read from its components
    // (exact to the nanosecond, any second-precision offset) — an aware value at
    // its own offset, a naive one as a wall clock in `tz`. `pd.NaT` has no
    // components -> a clean ValueError, not a label KeyError.
    if key.is_instance_of::<pyo3::types::PyDate>() {
        let (wall, offset) = crate::scalar::datetime_wall_and_offset(key)?;
        return if let Some(offset) = offset {
            let offset = i128::from(offset) * 1_000_000_000;
            datetime::instant_wide(wall.epoch_nanoseconds() - offset).map_err(|err| pyerr(err).into())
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
        let i = integer.extract::<i64>().map_err(|_| PyOverflowError::new_err(format!(
            "epoch {integer} ns is outside the datetime64[ns] range",
        )))?;
        if i == datetime::NAT {
            return Err(PyValueError::new_err(
                "NaT (i64::MIN) is not a valid timestamp; a missing instant is volas.NA",
            ).into());
        }
        return Ok(i);
    }
    // A numpy datetime64 scalar (any unit): its native-unit value scaled by the core
    // unit owner (checked; NumPy's own ns cast would wrap). This lets a Timestamp cell
    // compare against `np.datetime64(...)` and lets `df.loc[np.datetime64(...)]`
    // resolve — the same instant, just spelled in numpy's vocabulary. Non-datetime
    // numpy scalars fall through to the error.
    if let Some(value) = crate::coerce::numpy_time_value(key, "M") {
        let (unit, count, raw) = value?;
        if raw == datetime::NAT {
            return Err(PyValueError::new_err(
                "NaT (i64::MIN) is not a valid timestamp; a missing instant is volas.NA",
            ).into());
        }
        return datetime::datetime64_to_ns(raw, &unit, count).map_err(|err| pyerr(err).into());
    }
    Err(not_a_timestamp(key)?.into())
}

/// The error for a value of no timestamp type.
fn not_a_timestamp(key: &Bound<'_, PyAny>) -> PyResult<PyErr> {
    Ok(PyTypeError::new_err(format!(
        "cannot convert {} to a timestamp: expected a datetime string, a datetime, an \
         integer (epoch ns) or a numpy datetime64",
        key.get_type().name()?
    )))
}

/// A row label of a datetime index in `tz`: the instant [`parse_ts_for_label`] builds,
/// except that a key which names no instant — unparseable text, a wall
/// clock in a DST gap / fold, or a value of no timestamp type — is a missing label: a
/// KeyError carrying the reason, as pandas' `.loc` raises KeyError for it. `None`, NaT
/// and an out-of-range instant keep their ValueError / OverflowError.
pub(crate) fn parse_label_in_tz<'py>(key: &Bound<'py, PyAny>, tz: &Tz) -> Result<i64, LabelError<'py>> {
    parse_ts_with(key, tz, crate::array_like::label_integer).map_err(|error| {
        let TimestampError { cause, invalid_wall } = error;
        if invalid_wall || cause.is_instance_of::<PyTypeError>(key.py()) {
            LabelError::Missing(crate::array_like::DeferredError::InvalidDatetimeLabel { key: key.clone(), cause })
        } else {
            LabelError::Conversion(cause)
        }
    })
}

/// The `.index` row labels as a NumPy array. A DatetimeIndex exports its **UTC**
/// instants as `datetime64[ns]` (NumPy has no zone slot, the rule for datetime data
/// at the NumPy boundary; such a label read back is the same instant, see
/// [`Zone::Unzoned`]); a string index becomes an object array.
pub(crate) fn index_values<'py>(py: Python<'py>, index: &Index) -> PyResult<Bound<'py, PyAny>> {
    match index.kind() {
        IndexKind::Datetime(v, _) => {
            let arr = crate::numpy_array::from_vec(py, v.to_vec())?;
            Ok(arr.call_method1("astype", ("datetime64[ns]",))?)
        }
        IndexKind::Int64(_) | IndexKind::Range { .. } | IndexKind::IntRange(_) => {
            Ok(crate::numpy_array::from_vec(py, index.to_i64_labels().map_err(pyerr)?)?.into_any())
        }
        IndexKind::Str(v) => {
            let list = PyList::new(py, v.iter())?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("dtype", "object")?;
            Ok(py
                .import("numpy")?
                .call_method("array", (list,), Some(&kwargs))?)
        }
    }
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

/// A count argument (`ddof`, `n`, `window`, `max_rows`, …) as a `usize`: a negative one
/// is a `ValueError` naming the argument — never the `OverflowError` of an unsigned
/// conversion; one past `usize` is that `OverflowError`. The one check of every
/// non-negative count a caller passes.
pub(crate) fn non_negative(name: &str, value: impl Into<i128>) -> PyResult<usize> {
    let value = value.into();
    if value < 0 {
        return Err(PyValueError::new_err(format!("{name} must be >= 0")));
    }
    usize::try_from(value).map_err(|_| PyOverflowError::new_err(format!("{name} is too large")))
}

/// Resolve a possibly-negative index to `[0, len)`.
pub(crate) fn norm_idx(i: isize, len: usize) -> PyResult<usize> {
    let n = len as isize;
    let i = if i < 0 { i + n } else { i };
    if i < 0 || i >= n {
        Err(PyIndexError::new_err("index out of range"))
    } else {
        Ok(i as usize)
    }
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
            crate::array_like::PyIntRange::Exact(k) => k.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            crate::array_like::PyIntRange::AboveMax => i32::MAX,
            crate::array_like::PyIntRange::BelowMin => i32::MIN,
        }))
    }
}
