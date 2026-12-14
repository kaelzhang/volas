//! What a Python value is as an array — whether it is one, its rank, its dtype kind —
//! the one classification every assignment, fill, comparison and column read shares.
//! A NumPy array or NumPy scalar is read as NumPy holds it (its own type, rank and
//! descriptor), never through an attribute a subclass can override: an `ndarray`
//! subclass whose `ndim` says 0 is still the array it is. Another array-like (a pandas
//! object) is read through its `ndim` / `dtype` attributes: a missing attribute means
//! it has none; any other error is the value's own and propagates.

use numpy::npyffi::{get_type_object, NpyTypes, PY_ARRAY_API};
use numpy::{PyArrayDescr, PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyFloat, PyInt, PyList, PyString, PyTuple};

use crate::series::PySeries;

/// `2^63` as `f64` — exact power of two in every binary floating-point format
/// (binary64, 80-bit extended, IEEE binary128, double-double).
const TWO_POW_63: f64 = 9_223_372_036_854_775_808.0;

/// Cached NumPy callables for reading base scalars and classifying wide floating-point
/// values (`np.longdouble`) without narrowing to `f64` or calling subclass hooks.
struct NumpyScalarOps {
    generic_item: Py<PyAny>,
    generic_astype: Py<PyAny>,
    int64_type: Py<PyAny>,
    isnan: Py<PyAny>,
    less: Py<PyAny>,
    greater_equal: Py<PyAny>,
    floor: Py<PyAny>,
    equal: Py<PyAny>,
}

fn numpy_scalar_ops(py: Python<'_>) -> PyResult<&'static NumpyScalarOps> {
    static OPS: PyOnceLock<NumpyScalarOps> = PyOnceLock::new();
    OPS.get_or_try_init(py, || {
        let np = py.import("numpy")?;
        let generic = np.getattr("generic")?;
        Ok(NumpyScalarOps {
            generic_item: generic.getattr("item")?.unbind(),
            generic_astype: generic.getattr("astype")?.unbind(),
            int64_type: np.getattr("int64")?.unbind(),
            isnan: np.getattr("isnan")?.unbind(),
            less: np.getattr("less")?.unbind(),
            greater_equal: np.getattr("greater_equal")?.unbind(),
            floor: np.getattr("floor")?.unbind(),
            equal: np.getattr("equal")?.unbind(),
        })
    })
}

/// Placement of a Python `int` (exact or subclass) relative to `i64`, read directly
/// from the C `PyLongObject` payload without invoking any Python comparison or
/// conversion dunder (`__lt__`, `__gt__`, `__index__`, ...).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PyIntRange {
    BelowMin,
    Exact(i64),
    AboveMax,
}

impl PyIntRange {
    #[inline]
    pub(crate) const fn into_bound(self) -> volas_core::IntBound {
        match self {
            Self::BelowMin => volas_core::IntBound::BelowMin,
            Self::Exact(v) => volas_core::IntBound::Exact(v),
            Self::AboveMax => volas_core::IntBound::AboveMax,
        }
    }
}

/// Classify a Python `int` (including subclasses) against `i64` directly through
/// `PyLong_AsLongLongAndOverflow`, never invoking user comparison dunders.
#[inline]
pub(crate) fn py_int_range(integer: &Bound<'_, PyInt>) -> PyIntRange {
    const _: () = assert!(std::mem::size_of::<std::ffi::c_longlong>() == std::mem::size_of::<i64>());
    let mut overflow: std::ffi::c_int = 0;
    // SAFETY: `integer` is a live `PyInt` (`PyLong_Check` holds), so
    // `PyLong_AsLongLongAndOverflow` reads the `PyLongObject` payload directly without
    // calling Python dunders, cannot set a Python exception, and writes the overflow
    // direction (`-1`, `0`, or `+1`) to `overflow`.
    let raw = unsafe { pyo3::ffi::PyLong_AsLongLongAndOverflow(integer.as_ptr(), &mut overflow) };
    match overflow.cmp(&0) {
        std::cmp::Ordering::Less => PyIntRange::BelowMin,
        std::cmp::Ordering::Equal => PyIntRange::Exact(raw),
        std::cmp::Ordering::Greater => PyIntRange::AboveMax,
    }
}

/// True when `obj` is a Python `float` or NumPy floating scalar whose value is NaN.
/// Never invokes `__float__` on arbitrary user types.
pub(crate) fn is_float_nan(obj: &Bound<'_, PyAny>) -> bool {
    if let Ok(f) = obj.cast::<pyo3::types::PyFloat>() {
        return f.value().is_nan();
    }
    is_numpy_scalar(obj)
        && dtype_kind(obj).ok().flatten() == Some(NumpyKind::Float)
        && obj.extract::<f64>().is_ok_and(f64::is_nan)
}

/// An optional Python NA sentinel paired with whether it is a floating-point NaN.
pub(crate) struct NaSentinel<'py> {
    object: Option<Bound<'py, PyAny>>,
    is_nan: bool,
}

impl<'py> NaSentinel<'py> {
    pub(crate) fn new(object: Option<Bound<'py, PyAny>>) -> Self {
        let is_nan = object.as_ref().is_some_and(is_float_nan);
        Self { object, is_nan }
    }

    pub(crate) fn from_attr(owner: &Bound<'py, PyAny>, attr: &str) -> PyResult<Self> {
        Ok(Self::new(owner.getattr_opt(attr)?))
    }

    pub(crate) fn matches(&self, cell: &Bound<'_, PyAny>) -> bool {
        self.object
            .as_ref()
            .is_some_and(|na| cell.is(na) || (self.is_nan && is_float_nan(cell)))
    }
}

/// Compare a Python `int` (exact or subclass) against a finite integral `f64` using
/// the base `int.__eq__` slot, never calling a subclass's `__eq__`.
pub(crate) fn py_int_equals_f64(integer: &Bound<'_, PyInt>, value: f64) -> PyResult<bool> {
    let py = integer.py();
    // SAFETY: `value` is finite and integral (`|value| >= 2^63`); `PyLong_FromDouble`
    // returns a new exact `int` reference or NULL with the error set.
    let other = unsafe { Bound::from_owned_ptr_or_err(py, pyo3::ffi::PyLong_FromDouble(value)) }?;
    py.get_type::<PyInt>().call_method1("__eq__", (integer, other))?.is_truthy()
}

/// A label / slice error whose user-facing text requires calling `__str__` or `__repr__`
/// on an untrusted Python key. Held as a value until every `PyDataFrame` / `PySeries`
/// borrow has been dropped, then materialized by [`DeferredError::into_pyerr`], where any
/// exception raised by `__str__` / `__repr__` (including `KeyboardInterrupt` / `SystemExit`)
/// propagates instead of being swallowed.
pub(crate) enum DeferredError<'py> {
    Ready(PyErr),
    MissingLabel(Bound<'py, PyAny>),
    InvalidDatetimeLabel { key: Bound<'py, PyAny>, cause: PyErr },
    MissingSliceBound { obj: Bound<'py, PyAny>, right: bool },
    BadSliceBound { kind: &'static str, obj: Bound<'py, PyAny> },
    InvalidDatetimeSliceBound { obj: Bound<'py, PyAny>, cause: PyErr },
}

impl From<PyErr> for DeferredError<'_> {
    fn from(err: PyErr) -> Self {
        Self::Ready(err)
    }
}

impl DeferredError<'_> {
    /// Format the deferred exception outside any frame/series borrow. Any error raised
    /// while formatting (`KeyboardInterrupt`, `SystemExit`, `RuntimeError`, ...) wins
    /// and propagates verbatim.
    pub(crate) fn into_pyerr(self, py: Python<'_>) -> PyErr {
        let formatted = || -> PyResult<PyErr> {
            match self {
                Self::Ready(err) => Ok(err),
                Self::MissingLabel(key) => {
                    Ok(crate::errors::key_err(format!("label {} not found", key.repr()?)))
                }
                Self::InvalidDatetimeLabel { key, cause } => Ok(crate::errors::key_err(format!(
                    "invalid datetime label {}: {}",
                    key.repr()?,
                    cause.value(py)
                ))),
                Self::MissingSliceBound { obj, right } => {
                    let side = if right { "right" } else { "left" };
                    Ok(crate::errors::key_err(format!(
                        "Cannot get {side} slice bound for non-monotonic index with a \
                         missing label {}. Either sort the index or specify an existing label.",
                        obj.str()?
                    )))
                }
                Self::BadSliceBound { kind, obj } => Ok(crate::errors::type_err(format!(
                    "cannot do slice indexing on {kind} index with these indexers [{}] of type {}",
                    obj.str()?,
                    obj.get_type().name()?
                ))),
                Self::InvalidDatetimeSliceBound { obj, cause } => Ok(crate::errors::type_err(format!(
                    "cannot slice a DatetimeIndex with {}: {}",
                    obj.repr()?,
                    cause.value(py)
                ))),
            }
        };
        match formatted() {
            Ok(err) | Err(err) => err,
        }
    }
}

/// Whether `v` is an array of values rather than one value: a list, a tuple, a
/// `Series`, or anything of one or more dimensions ([`rank`]: an `ndarray`, a pandas
/// object); a Python / NumPy scalar and a 0-d array are one value. Never decided by
/// whether the value converts to a number (NumPy converts a one-element array).
pub(crate) fn is_array(v: &Bound<'_, PyAny>) -> PyResult<bool> {
    if v.is_exact_instance_of::<PyFloat>()
        || v.is_exact_instance_of::<PyInt>()
        || v.is_exact_instance_of::<PyBool>()
        || v.is_instance_of::<PyString>()
        || v.is_none()
    {
        return Ok(false); // the live bar cells: no attribute lookup
    }
    if v.is_instance_of::<PyList>() || v.is_instance_of::<PyTuple>() || v.is_instance_of::<PySeries>() {
        return Ok(true);
    }
    if crate::sequence::is_binary_scalar(v) {
        return Ok(false);
    }
    Ok(rank(v)?.is_some_and(|n| n >= 1))
}

/// Resolve an optional interop dependency only if the caller has loaded it.
pub(crate) fn loaded_module<'py>(py: Python<'py>, name: &str) -> PyResult<Option<Bound<'py, PyModule>>> {
    let modules = py.import("sys")?.getattr("modules")?;
    let loaded = modules.call_method1("get", (name,))?;
    if loaded.is_none() { Ok(None) } else { Ok(Some(loaded.cast_into()?)) }
}

/// The number of dimensions of `v`: a NumPy array's own rank, 0 for a NumPy scalar,
/// 2 for `volas.DataFrame`, 1 for `volas.Series`, or another array-like's `ndim`,
/// tuple `shape`, or `__array__()` result; `None` for plain Python scalars, built-in
/// sequences, binary buffers, and objects exposing none of those.
pub(crate) fn rank(v: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    if v.is_exact_instance_of::<PyList>()
        || v.is_exact_instance_of::<PyTuple>()
        || v.is_exact_instance_of::<pyo3::types::PyRange>()
        || v.is_exact_instance_of::<PyFloat>()
        || v.is_exact_instance_of::<PyInt>()
        || v.is_exact_instance_of::<PyBool>()
        || v.is_instance_of::<PyString>()
        || v.is_none()
        || crate::sequence::is_binary_scalar(v)
    {
        return Ok(None);
    }
    if let Ok(array) = v.cast::<PyUntypedArray>() {
        return Ok(Some(array.ndim()));
    }
    if is_numpy_scalar(v) {
        return Ok(Some(0));
    }
    if v.is_instance_of::<crate::frame::PyDataFrame>() {
        return Ok(Some(2));
    }
    if v.is_instance_of::<PySeries>() {
        return Ok(Some(1));
    }
    if let Some(ndim) = v.getattr_opt("ndim")? {
        if ndim.is_instance_of::<PyBool>() {
            return Err(crate::errors::type_err("ndim must be a non-negative integer"));
        }
        return ndim.extract::<usize>().map(Some);
    }
    if let Some(shape) = v.getattr_opt("shape")? {
        if let Ok(dims) = shape.cast::<PyTuple>() {
            if dims
                .iter()
                .all(|d| d.is_instance_of::<PyInt>() && !d.is_instance_of::<PyBool>())
            {
                return Ok(Some(dims.len()));
            }
        }
    }
    if let Some(array_fn) = v.getattr_opt("__array__")? {
        if !array_fn.is_none() && array_fn.is_callable() {
            crate::sequence::admit_cells(crate::sequence::declared_cells(v)?, 8, "NumPy values")?;
            let arr = array_fn.call0()?;
            if let Ok(array) = arr.cast::<PyUntypedArray>() {
                return Ok(Some(array.ndim()));
            }
            return Err(crate::errors::type_err(format!(
                "__array__() must return a numpy.ndarray, got {}",
                arr.get_type().name()?
            )));
        }
    }
    Ok(None)
}

/// What a NumPy dtype kind stores, read from the dtype alone and never from the value:
/// the one classification of a dtype kind, shared by every cell, list, parameter,
/// column, masked-array and input-budget reader, and by NumPy export. No consumer
/// looks at a kind character itself: what each input kind materializes to — a volas
/// dtype, a dtype its values decide, or a refusal — is [`Materializes::numpy`]'s.
///
/// [`Materializes::numpy`]: Materializes::numpy
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NumpyKind {
    Bool,
    Signed,
    Unsigned,
    Float,
    Complex,
    Instant,
    Duration,
    /// Fixed-width Unicode (`U`): at most its item size of UTF-8 a cell.
    FixedText,
    /// Variable-width `StringDType` (`T`): its item size bounds no cell's text.
    VarText,
    /// Fixed-width byte strings (`S`).
    Bytes,
    /// Void values (`V`), including records and subarrays.
    Void,
    /// Python objects (`O`): the unboxed scalar decides.
    Object,
    /// A kind character volas does not know (another library's dtype): read like an
    /// object, through its unboxed values.
    Other,
}

impl NumpyKind {
    fn of(kind: u8) -> Self {
        match kind {
            b'b' => Self::Bool,
            b'i' => Self::Signed,
            b'u' => Self::Unsigned,
            b'f' => Self::Float,
            b'c' => Self::Complex,
            b'M' => Self::Instant,
            b'm' => Self::Duration,
            b'U' => Self::FixedText,
            b'T' => Self::VarText,
            b'S' => Self::Bytes,
            b'V' => Self::Void,
            b'O' => Self::Object,
            _ => Self::Other,
        }
    }

    /// The kind of a NumPy descriptor.
    pub(crate) fn of_dtype(dtype: &Bound<'_, PyArrayDescr>) -> Self {
        Self::of(dtype.kind())
    }

    pub(crate) fn is_integer(self) -> bool {
        matches!(self, Self::Signed | Self::Unsigned)
    }

    /// Whether values of this kind are text: fixed-width Unicode or `StringDType`.
    pub(crate) fn is_text(self) -> bool {
        matches!(self, Self::FixedText | Self::VarText)
    }

    /// Whether a 0-d array of this kind may hold a real parameter: a bool or a number,
    /// or an object whose unboxed scalar decides.
    pub(crate) fn is_real_candidate(self) -> bool {
        matches!(self, Self::Bool | Self::Signed | Self::Unsigned | Self::Float | Self::Object | Self::Other)
    }

    /// The refusal of a kind no volas dtype holds (complex, timedelta, bytes), `None`
    /// for every other kind — [`Materializes::numpy`]'s refusal, decided by the kind
    /// alone: every reader refuses such a value before it reads the value or its mask,
    /// so a masked one is refused exactly as an unmasked one is, never read as a
    /// missing cell.
    ///
    /// [`Materializes::numpy`]: Materializes::numpy
    pub(crate) fn no_dtype(self) -> Option<NoDType> {
        Materializes::refusal(self)
    }
}

/// A NumPy dtype kind no volas dtype holds ([`NumpyKind::no_dtype`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NoDType {
    Complex,
    Timedelta,
    /// Byte strings and void records, masked or not.
    Binary,
}

impl NoDType {
    /// The kind's one refusal.
    pub(crate) fn error(self) -> PyErr {
        match self {
            Self::Complex => no_complex_dtype(),
            Self::Timedelta => no_timedelta_dtype(),
            Self::Binary => binary_numpy_dtype_error(),
        }
    }
}

/// The refusal of a NumPy byte-string or void value, array or scalar, masked or not,
/// alike; it names the kind only, never the stored bytes.
pub(crate) fn binary_numpy_dtype_error() -> PyErr {
    crate::pyerr(volas_core::VolasError::UnsupportedDType(
        "NumPy byte-string and void values hold bytes, and bytes have no volas dtype".into(),
    ))
}

pub(crate) fn no_complex_dtype() -> PyErr {
    crate::pyerr(volas_core::VolasError::UnsupportedDType(
        "complex values have no volas dtype; take .real / .imag / abs() explicitly".into(),
    ))
}

/// The error for a duration (`np.timedelta64`, `datetime.timedelta`) given as a
/// column value: volas has no timedelta dtype, and a duration is never read as a
/// bare number of its unit.
pub(crate) fn no_timedelta_dtype() -> PyErr {
    crate::pyerr(volas_core::VolasError::UnsupportedDType(
        "timedelta values have no volas dtype; convert them explicitly, e.g. \
         arr / np.timedelta64(1, 's') for float seconds or arr.astype('int64') for \
         integer counts of the array's unit"
            .into(),
    ))
}

/// A NumPy method called as NumPy's own (`numpy.ndarray.<name>(array, *args)`): what
/// the array is, never what a subclass's override of `name` makes of it.
pub(crate) fn ndarray_method<'py>(
    array: &Bound<'py, PyAny>,
    name: &str,
    args: &[Bound<'py, PyAny>],
    kwargs: Option<&Bound<'py, pyo3::types::PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = array.py();
    let call: Vec<Bound<'py, PyAny>> = std::iter::once(array.clone()).chain(args.iter().cloned()).collect();
    py.get_type::<PyUntypedArray>().getattr(name)?.call(pyo3::types::PyTuple::new(py, call)?, kwargs)
}

/// The dtype NumPy holds for `v`: a NumPy array's own descriptor, a NumPy scalar's;
/// `None` for any other value (whatever `dtype` attribute it has).
pub(crate) fn numpy_dtype<'py>(v: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyArrayDescr>>> {
    if let Ok(array) = v.cast::<PyUntypedArray>() {
        return Ok(Some(array.dtype()));
    }
    if !is_numpy_scalar(v) {
        return Ok(None);
    }
    let py = v.py();
    // SAFETY: `v` is a live NumPy scalar; the call returns a new reference to its
    // descriptor, or NULL with the error set.
    let descr = unsafe { Bound::from_owned_ptr_or_err(py, PY_ARRAY_API.PyArray_DescrFromScalar(py, v.as_ptr()).cast())? };
    // SAFETY: what `PyArray_DescrFromScalar` returns is a NumPy descriptor.
    Ok(Some(unsafe { descr.cast_into_unchecked() }))
}

/// The dtype kind of `v`: NumPy's own for a NumPy array or scalar ([`numpy_dtype`]);
/// another object's `dtype.kind` attribute; `None` for an object without a `dtype`, or
/// whose dtype names no one-character kind.
pub(crate) fn dtype_kind(v: &Bound<'_, PyAny>) -> PyResult<Option<NumpyKind>> {
    if let Some(dtype) = numpy_dtype(v)? {
        return Ok(Some(NumpyKind::of_dtype(&dtype)));
    }
    let Some(dtype) = v.getattr_opt("dtype")? else { return Ok(None) };
    let Some(kind) = dtype.getattr_opt("kind")? else { return Ok(None) };
    Ok(match kind.cast::<PyString>().ok().map(|kind| kind.to_str().map(str::as_bytes)).transpose()? {
        Some(&[kind]) => Some(NumpyKind::of(kind)),
        _ => None,
    })
}

/// Whether a PyArrow type `pa_dt` is `uint64`, unwrapping `dictionary<..., values=uint64>`
/// recursively.
pub(crate) fn is_arrow_uint64(
    pa: &Bound<'_, PyModule>,
    pa_dt: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let types = pa.getattr("types")?;
    let mut current = pa_dt.clone();
    while types
        .call_method1("is_dictionary", (&current,))?
        .is_truthy()?
    {
        current = current.getattr("value_type")?;
    }
    types.call_method1("is_uint64", (&current,))?.is_truthy()
}

/// Whether `v`'s `dtype` is an unsigned 64-bit integer dtype (NumPy `uint64`, pandas
/// `UInt64Dtype`, or PyArrow `uint64` / `dictionary<..., uint64>`).
pub(crate) fn is_uint64_dtype(v: &Bound<'_, PyAny>) -> PyResult<bool> {
    if let Some(dtype) = numpy_dtype(v)? {
        return Ok(NumpyKind::of_dtype(&dtype) == NumpyKind::Unsigned && dtype.itemsize() == 8);
    }
    let Some(dtype) = v.getattr_opt("dtype")? else {
        return Ok(false);
    };
    if dtype_kind(v)? == Some(NumpyKind::Unsigned) {
        if let Some(itemsize) = dtype.getattr_opt("itemsize")? {
            if let Ok(int_obj) = itemsize.cast::<PyInt>() {
                if matches!(py_int_range(int_obj), PyIntRange::Exact(8)) {
                    return Ok(true);
                }
            }
        }
    }
    if let Some(pa_dt) = dtype.getattr_opt("pyarrow_dtype")? {
        if let Some(pa) = loaded_module(v.py(), "pyarrow")? {
            return is_arrow_uint64(&pa, &pa_dt);
        }
    }
    Ok(false)
}

/// Whether `v` is a NumPy scalar (`numpy.generic`), checked against NumPy's own type —
/// never through `__class__`.
pub(crate) fn is_numpy_scalar(v: &Bound<'_, PyAny>) -> bool {
    let py = v.py();
    // SAFETY: NumPy's `generic` type object, checked against a live object's type; the
    // check runs no Python code.
    unsafe {
        let generic = get_type_object(py, NpyTypes::PyGenericArrType_Type);
        pyo3::ffi::PyObject_TypeCheck(v.as_ptr(), generic) != 0
    }
}

/// Read a NumPy scalar's stored value through the base scalar implementation.
pub(crate) fn numpy_scalar_item<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    numpy_scalar_ops(value.py())?.generic_item.bind(value.py()).call1((value,))
}

/// An exact integer label value matched by value equality, never through `__index__`:
/// Python `int` (excluding `bool`), NumPy signed or unsigned integer scalars, and
/// unmasked zero-dimensional signed or unsigned integer NumPy arrays. Callers reject
/// masked scalars before calling this helper.
pub(crate) fn label_integer<'py>(key: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyInt>>> {
    if crate::convert::is_bool_scalar(key) {
        return Ok(None);
    }
    if let Ok(integer) = key.cast::<PyInt>() {
        return Ok(Some(integer.clone()));
    }
    let Some(dtype) = numpy_dtype(key)? else {
        return Ok(None);
    };
    if !NumpyKind::of_dtype(&dtype).is_integer() {
        return Ok(None);
    }
    let item = if let Ok(array) = key.cast::<PyUntypedArray>() {
        if array.ndim() != 0 {
            return Ok(None);
        }
        ndarray_method(key, "item", &[], None)?
    } else {
        numpy_scalar_item(key)?
    };
    Ok(Some(item.cast_into()?))
}

/// A Python value admitted as a numeric key or slice bound against an integer index,
/// matched by value equality without calling `__index__` or `__float__`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NumericLabel {
    /// A finite or infinite real number placed exactly on the `i64` lattice.
    Ordered(volas_core::IntBound),
    /// IEEE-754 NaN: a float value, equal to no integer label and unorderable.
    Nan,
}

impl NumericLabel {
    /// Exact `i64` label when this value equals an `i64` integer; `None` otherwise.
    #[inline]
    pub(crate) const fn exact_i64(self) -> Option<i64> {
        match self {
            Self::Ordered(bound) => bound.exact_i64(),
            Self::Nan => None,
        }
    }
}

/// Classify a concrete wide NumPy floating-point scalar (e.g. `np.longdouble`, already
/// unwrapped via base `ndarray.item` / `generic.item`) directly in its native precision,
/// without ever narrowing to `f64` or calling user conversion hooks.
fn wide_numpy_float_label(item: &Bound<'_, PyAny>) -> PyResult<NumericLabel> {
    let py = item.py();
    let ops = numpy_scalar_ops(py)?;
    if ops.isnan.bind(py).call1((item,))?.is_truthy()? {
        return Ok(NumericLabel::Nan);
    }
    if ops.less.bind(py).call1((item, -TWO_POW_63))?.is_truthy()? {
        return Ok(NumericLabel::Ordered(volas_core::IntBound::BelowMin));
    }
    if ops.greater_equal.bind(py).call1((item, TWO_POW_63))?.is_truthy()? {
        return Ok(NumericLabel::Ordered(volas_core::IntBound::AboveMax));
    }
    // `item` is finite and `-2^63 <= item < 2^63`, so `floor(item)` is an exact integer
    // in `[i64::MIN, i64::MAX]` and casting `floored` to `np.int64` in native precision
    // is exact on every floating-point format (binary64, 80-bit, binary128, double-double).
    let floored = ops.floor.bind(py).call1((item,))?;
    let exact = ops.equal.bind(py).call1((&floored, item))?.is_truthy()?;
    let int64_scalar = ops.generic_astype.bind(py).call1((&floored, ops.int64_type.bind(py)))?;
    let floor: i64 = ops.generic_item.bind(py).call1((int64_scalar,))?.extract()?;
    Ok(NumericLabel::Ordered(volas_core::IntBound::from_i64_floor(floor, exact)))
}

/// Classify `key` for integer-index label equality and numeric slice bounds, without
/// calling `__index__`, `__float__`, or comparison dunders:
/// - Python `int` (excluding `bool`), NumPy signed or unsigned integer scalars, and
///   unmasked zero-dimensional integer NumPy arrays;
/// - Python `float`, NumPy floating-point scalars, and unmasked zero-dimensional
///   floating-point NumPy arrays.
///
/// Every other value (`bool`, `str`, `Decimal`, `Fraction`, `complex`, objects with
/// `__index__` or `__float__`, non-0-d arrays, …) returns `Ok(None)`. Callers reject
/// masked NumPy scalars before calling this helper.
pub(crate) fn integer_index_label(key: &Bound<'_, PyAny>) -> PyResult<Option<NumericLabel>> {
    if let Ok(value) = key.cast::<PyFloat>() {
        return Ok(Some(match volas_core::IntBound::from_f64(value.value()) {
            Some(bound) => NumericLabel::Ordered(bound),
            None => NumericLabel::Nan,
        }));
    }
    if let Some(integer) = label_integer(key)? {
        return Ok(Some(NumericLabel::Ordered(py_int_range(&integer).into_bound())));
    }
    let Some(dtype) = numpy_dtype(key)? else {
        return Ok(None);
    };
    if NumpyKind::of_dtype(&dtype) != NumpyKind::Float {
        return Ok(None);
    }
    let item = if let Ok(array) = key.cast::<PyUntypedArray>() {
        if array.ndim() != 0 {
            return Ok(None);
        }
        ndarray_method(key, "item", &[], None)?
    } else {
        numpy_scalar_item(key)?
    };
    if let Ok(value) = item.cast_exact::<PyFloat>() {
        return Ok(Some(match volas_core::IntBound::from_f64(value.value()) {
            Some(bound) => NumericLabel::Ordered(bound),
            None => NumericLabel::Nan,
        }));
    }
    wide_numpy_float_label(&item).map(Some)
}

/// What a 1-D column input materializes to, decided from what it declares before any
/// value is read — the one owner of "which volas dtype will this input be".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Materializes {
    /// A column of this dtype.
    To(volas_core::DType),
    /// A column whose dtype is decided while it is read: by its values (an `object`
    /// array, a list), or by the format an import reads.
    Undecided,
    /// No column: what the input holds has no volas dtype.
    Refused(NoDType),
}

impl Materializes {
    pub(crate) fn numpy(kind: NumpyKind, itemsize: usize) -> Self {
        use volas_core::DType;
        match kind {
            NumpyKind::Float if itemsize == 4 => Self::To(DType::F32),
            NumpyKind::Float => Self::To(DType::F64),
            NumpyKind::Signed if itemsize == 4 => Self::To(DType::I32),
            NumpyKind::Signed | NumpyKind::Unsigned => Self::To(DType::I64),
            NumpyKind::Bool => Self::To(DType::Bool),
            NumpyKind::Instant => Self::To(DType::Datetime),
            NumpyKind::FixedText | NumpyKind::VarText => Self::To(DType::Utf8),
            NumpyKind::Object | NumpyKind::Other => Self::Undecided,
            NumpyKind::Complex => Self::Refused(NoDType::Complex),
            NumpyKind::Duration => Self::Refused(NoDType::Timedelta),
            NumpyKind::Bytes | NumpyKind::Void => Self::Refused(NoDType::Binary),
        }
    }

    pub(crate) fn refusal(kind: NumpyKind) -> Option<NoDType> {
        match Self::numpy(kind, 0) {
            Self::Refused(no) => Some(no),
            Self::To(_) | Self::Undecided => None,
        }
    }

    pub(crate) fn array_like(v: &Bound<'_, PyAny>) -> PyResult<Option<Self>> {
        use volas_core::DType;
        if rank(v)?.is_some_and(|rank| rank != 1) {
            return Ok(None);
        }
        let Some(kind) = dtype_kind(v)? else { return Ok(None) };
        if kind == NumpyKind::Instant {
            return Ok(Some(Self::To(DType::Datetime)));
        }
        if v.getattr("dtype")?.getattr_opt("itemsize")?.is_none() {
            return Ok(None);
        }
        let by_items = |dtype: DType| -> PyResult<Option<Self>> { Ok(Some(Self::To(dtype))) };
        match kind {
            NumpyKind::Complex | NumpyKind::Duration | NumpyKind::Bytes | NumpyKind::Void => {
                Ok(Some(Self::numpy(kind, 0)))
            }
            NumpyKind::Instant => Ok(Some(Self::To(DType::Datetime))),
            NumpyKind::Unsigned => Ok(Some(Self::To(DType::I64))),
            NumpyKind::Object => Ok(Some(Self::Undecided)),
            NumpyKind::Signed => by_items(DType::I64),
            NumpyKind::Float => by_items(DType::F64),
            NumpyKind::Bool => by_items(DType::Bool),
            NumpyKind::FixedText | NumpyKind::VarText => by_items(DType::Utf8),
            NumpyKind::Other => Ok(None),
        }
    }

    pub(crate) fn range(len: usize) -> Self {
        Self::To(if len == 0 { volas_core::DType::F64 } else { volas_core::DType::I64 })
    }

    pub(crate) fn dtype(self) -> Option<volas_core::DType> {
        match self {
            Self::To(dtype) => Some(dtype),
            Self::Undecided | Self::Refused(_) => None,
        }
    }

    pub(crate) fn refuse(self) -> PyResult<()> {
        match self {
            Self::Refused(no) => Err(no.error()),
            Self::To(_) | Self::Undecided => Ok(()),
        }
    }

    pub(crate) fn retained_bytes(self, (kind, itemsize): (NumpyKind, usize), len: usize) -> u128 {
        use volas_core::DType;
        let n = len as u128;
        match self {
            Self::To(DType::F32 | DType::I32) => n.saturating_mul(4),
            Self::To(DType::F64 | DType::I64 | DType::Datetime) => n.saturating_mul(8),
            Self::To(DType::Utf8) => {
                let text = match kind {
                    NumpyKind::FixedText => n.saturating_mul(itemsize as u128),
                    NumpyKind::VarText
                    | NumpyKind::Bool
                    | NumpyKind::Signed
                    | NumpyKind::Unsigned
                    | NumpyKind::Float
                    | NumpyKind::Complex
                    | NumpyKind::Instant
                    | NumpyKind::Duration
                    | NumpyKind::Bytes
                    | NumpyKind::Void
                    | NumpyKind::Object
                    | NumpyKind::Other => 0,
                };
                n.saturating_add(1).saturating_mul(8).saturating_add(text)
            }
            Self::To(DType::Bool) | Self::Undecided => n,
            Self::Refused(_) => 0,
        }
    }
}
