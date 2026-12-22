use super::*;

/// The cell a sequence's `item` is, decided the moment the item is read — before anything
/// holds it — its bytes charged by `hold` before the cell is kept. A plan holds the cells
/// its sequence was read into until its column is built from them
/// ([`list_to_column`](crate::coerce::list_to_column)):
/// - an exact `float`, `str`, `int` (of int64), `bool` or `None`, or a NumPy `datetime64`,
///   as it is;
/// - a `str` subclass as its exact text, checking the copy and the space its
///   code points require in the column before making the copy;
/// - any other item as the value its column reads of it ([`exact_cell`]);
/// - an item no column holds refused as its column's build refuses it: an element kind
///   volas has no dtype for, a `Decimal`, an integer past int64, a container or any
///   other object that is no number, text, instant or missing value.
///
/// The bytes are the cell's own, as `sys.getsizeof` counts them ([`exact_bytes`]).
#[inline]
pub(crate) fn held_cell<'py>(
    item: Bound<'py, PyAny>,
    hold: impl FnOnce(u128, u128) -> PyResult<()>,
) -> PyResult<Bound<'py, PyAny>> {
    let exact = item.is_exact_instance_of::<PyFloat>()
        || item.is_exact_instance_of::<PyString>()
        || item.is_exact_instance_of::<PyInt>()
        || item.is_none()
        || item.is_exact_instance_of::<PyBool>();
    if exact {
        hold(exact_cell_bytes(&item)?, 0)?;
        return Ok(item);
    }
    if let Ok(text) = item.cast::<PyString>() {
        let (bytes, payload) = compact_str_storage(text)?;
        hold(bytes, payload)?;
        // SAFETY: This is a live PyUnicode subclass instance. CPython returns a
        // new reference to an exact str copy or NULL with an exception set.
        return unsafe {
            Bound::from_owned_ptr_or_err(item.py(), pyo3::ffi::PyUnicode_FromObject(item.as_ptr()))
        };
    }
    let cell = exact_cell(item)?;
    hold(exact_cell_bytes(&cell)?, 0)?;
    Ok(cell)
}

/// A real-valued scalar parameter classified before invoking any numeric
/// conversion protocol.
pub(crate) enum RealParameter<'a, 'py> {
    Bool(bool),
    Integer(Cow<'a, Bound<'py, PyAny>>),
    Float(Cow<'a, Bound<'py, PyAny>>),
}

/// Classify `key` as a real scalar parameter (bool, integer, or float) before
/// invoking any numeric conversion protocol. Returns `Ok(None)` when `key` is
/// not a real scalar candidate.
pub(crate) fn try_real_parameter<'a, 'py>(
    key: &'a Bound<'py, PyAny>,
) -> PyResult<Option<RealParameter<'a, 'py>>> {
    use RealParameter::{Bool, Float, Integer};
    let value = match key.cast::<PyUntypedArray>() {
        // Reject from metadata before unboxing can copy a variable-width value.
        Ok(array)
            if array.ndim() == 0 && NumpyKind::of_dtype(&array.dtype()).is_real_candidate() =>
        {
            Cow::Owned(normalize_numpy_scalar(array)?)
        }
        Ok(_) => return Ok(None),
        Err(_) => Cow::Borrowed(key),
    };
    if let Ok(flag) = value.cast_exact::<PyBool>() {
        return Ok(Some(Bool(flag.is_true())));
    }
    if value.is_exact_instance_of::<PyInt>() {
        return Ok(Some(Integer(value)));
    }
    if value.is_exact_instance_of::<PyFloat>() {
        return Ok(Some(Float(value)));
    }
    if let Some(dtype) = crate::array_like::numpy_dtype(&value)? {
        // The dtype must be checked before unboxing: datetime64[ns], for example,
        // unboxes to a Python int. Base generic.item bypasses scalar subclass hooks.
        return match NumpyKind::of_dtype(&dtype) {
            NumpyKind::Bool => crate::array_like::numpy_scalar_item(&value)?.extract().map(|b| Some(Bool(b))),
            NumpyKind::Signed | NumpyKind::Unsigned => Ok(Some(Integer(Cow::Owned(crate::array_like::numpy_scalar_item(&value)?)))),
            NumpyKind::Float => Ok(Some(Float(Cow::Owned(crate::array_like::numpy_scalar_item(&value)?)))),
            NumpyKind::Complex | NumpyKind::Instant | NumpyKind::Duration | NumpyKind::FixedText
            | NumpyKind::VarText | NumpyKind::Bytes | NumpyKind::Void | NumpyKind::Object | NumpyKind::Other => Ok(None),
        };
    }
    if value.is_instance_of::<PyComplex>() || value.is_instance_of::<PyTime>() {
        return Ok(None);
    }
    // The normalized value still has to satisfy the cell scalar's type rules.
    // A numeric protocol on a temporal, Decimal or missing scalar cannot change its type.
    let scalar = CellScalar::of(&value)?;
    match scalar.source {
        Source::Bool(flag) => Ok(Some(Bool(flag))),
        Source::Float(_) => Ok(Some(Float(value))),
        Source::Instant => {
            scalar.numeric_operand()?;
            Ok(None)
        }
        Source::Text | Source::Missing | Source::MissingInstant => Ok(None),
        Source::Other => {
            if crate::array_detect::is_array(&value)? {
                return Ok(None);
            }
            let ty = value.get_type();
            if ty.hasattr("__index__")? {
                Ok(Some(Integer(value)))
            } else if ty.hasattr("__float__")? {
                Ok(Some(Float(value)))
            } else {
                Ok(None)
            }
        }
    }
}

/// A cell normalized once through [`CellScalar`]'s protocol rules:
/// 0-d NumPy array unboxing, missing/NaT detection, bool/text/instant
/// classification, and numeric (`float` subclass, `__index__`, `__float__`)
/// extraction.
pub(crate) enum NormalizedCell<'py> {
    Missing,
    MissingInstant(Bound<'py, PyAny>),
    Bool(bool),
    Int(Bound<'py, PyInt>),
    Float(f64),
    Text(Bound<'py, PyString>),
    Instant(Bound<'py, PyAny>),
}

/// Normalize a non-builtin cell once through [`CellScalar`]'s protocol rules:
/// a 0-d NumPy array as its scalar (a masked one missing), then by its
/// [`CellScalar`] source — text, a bool, a missing value or instant, or a
/// number (`float` subclass, `__index__`, or `__float__`).
pub(crate) fn normalize_cell<'py>(item: &Bound<'py, PyAny>) -> PyResult<NormalizedCell<'py>> {
    let normalized = crate::coerce::normalize_list_cell(item)?;
    let value = normalized.as_ref().unwrap_or(item);
    let cell = CellScalar::of(value)?;
    match cell.source {
        Source::Float(x) => Ok(NormalizedCell::Float(x)),
        Source::Bool(flag) => Ok(NormalizedCell::Bool(flag)),
        Source::Missing => Ok(NormalizedCell::Missing),
        Source::MissingInstant => Ok(NormalizedCell::MissingInstant(cell.value().clone())),
        Source::Text => Ok(NormalizedCell::Text(
            cell.text()?.expect("a text source has text").clone(),
        )),
        Source::Instant => Ok(NormalizedCell::Instant(cell.value().clone())),
        Source::Other => {
            // a `float` (a subclass, NumPy's float64) is its value; any other number its
            // integer protocol when it has one, else its float protocol — one call each
            if let Ok(x) = value.cast::<PyFloat>() {
                return Ok(NormalizedCell::Float(x.value()));
            }
            if let Some(integer) = crate::convert::index_integer(value)? {
                return Ok(NormalizedCell::Int(integer));
            }
            match float_operand(value)? {
                Some(x) => Ok(NormalizedCell::Float(x)),
                None => Err(crate::coerce::column_value_error()),
            }
        }
    }
}

/// The exact value a column reads of `item`, an item no exact cell type holds: a 0-d
/// NumPy array as its scalar (a masked one missing), then by its [`CellScalar`] source —
/// a `str` subclass as a `str` copy of its text, a bool (`numpy.bool_`) as `True` or
/// `False`, a missing value as `None` and a missing instant as NumPy's `NaT` (one shared
/// cell), a NumPy `datetime64` as it is, any other instant as a volas `Timestamp` of its
/// UTC nanoseconds,
/// a number as the `int` its integer protocol gives, or else the `float` its float
/// protocol gives — or the refusal its column's build makes of it.
#[cold]
#[inline(never)]
pub(crate) fn exact_cell(item: Bound<'_, PyAny>) -> PyResult<Bound<'_, PyAny>> {
    let py = item.py();
    let is_datetime64 = |v: &Bound<'_, PyAny>| -> PyResult<bool> {
        Ok(crate::array_like::numpy_dtype(v)?
            .is_some_and(|dtype| NumpyKind::of_dtype(&dtype) == NumpyKind::Instant))
    };
    match normalize_cell(&item)? {
        NormalizedCell::Float(x) => Ok(PyFloat::new(py, x).into_any()),
        NormalizedCell::Bool(flag) => Ok(PyBool::new(py, flag).to_owned().into_any()),
        NormalizedCell::Missing => Ok(py.None().into_bound(py)),
        NormalizedCell::Text(s) => {
            if s.is_exact_instance_of::<PyString>() { return Ok(s.into_any()); }
            // SAFETY: `s` is a live `str` subclass instance; `PyUnicode_FromObject` returns
            // a new reference to an exact `str` copy of its text, or NULL with the error set.
            unsafe { Bound::from_owned_ptr_or_err(py, pyo3::ffi::PyUnicode_FromObject(s.as_ptr())) }
        }
        // NumPy makes no instance of a subclass of its scalar types: a `datetime64` is one
        NormalizedCell::MissingInstant(v) => if is_datetime64(&v)? { Ok(v) } else { numpy_nat(py).cloned() },
        NormalizedCell::Instant(v) => if is_datetime64(&v)? {
            Ok(v)
        } else {
            Ok(Bound::new(py, PyTimestamp { ns: parse_ts(&v)?, tz: volas_core::Tz::Naive })?.into_any())
        },
        NormalizedCell::Int(integer) => Ok(integer.into_any()),
    }
}

/// NumPy's missing instant, `numpy.datetime64("NaT")`.
pub(super) fn numpy_nat(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    static NAT_CELL: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    NAT_CELL
        .get_or_try_init(py, || {
            py.import("numpy")?
                .getattr("datetime64")?
                .call1(("NaT",))
                .map(Bound::unbind)
        })
        .map(|nat| nat.bind(py))
}

/// The shared length-one conversion for cell writes and dict append values.
#[inline]
pub(crate) fn scalar_to_column(v: &Bound<'_, PyAny>, target: DType) -> PyResult<Column> {
    let mut budget = crate::try_tracked()?;
    CellScalar::of(v)?.write_in_budget(target, &mut budget)
}

/// A Python number as its natural 1-cell column, before any conversion: an integer
/// (a Python `int` or a NumPy integer, via the integer protocol `operator.index`)
/// -> `I64`, a float -> `F64`. Booleans are already classified as [`Source::Bool`].
pub(super) fn number_column(v: &Bound<'_, PyAny>, target: DType) -> PyResult<Column> {
    if let Ok(integer) = v.cast_exact::<PyInt>() {
        if let Some(i) = crate::convert::try_py_int_i64(integer) {
            return Ok(Column::i64(vec![i]));
        }
    }
    // an integer-like value: Python's integer protocol, looked up on the type, whose
    // result is always an `int`; an error its `__index__` raises is the caller's
    if let Some(idx) = crate::convert::index_integer(v)? {
        if let Some(i) = crate::convert::try_py_int_i64(&idx) {
            return Ok(Column::i64(vec![i]));
        }
        return Ok(Column::f64(vec![wide_integer_as_float(&idx, target)?]));
    }
    match float_operand(v)? {
        Some(x) => Ok(Column::f64(vec![x])),
        None => Err(pyerr(VolasError::DType("expected a number".into()))),
    }
}

/// Read a float-like operand after integer admission, propagating its conversion errors.
pub(crate) fn float_operand(value: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    match value.extract() {
        Ok(number) => Ok(Some(number)),
        Err(error)
            if error.is_instance_of::<PyTypeError>(value.py())
                && !value.get_type().hasattr("__float__")? =>
        {
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

/// Admit a Python integer into a floating [`ExactTarget`] through core's exactness owner.
pub(crate) fn py_int_to_float_core(idx: &Bound<'_, PyInt>, target: ExactTarget) -> PyResult<volas_core::Result<f64>> {
    if let Ok(n) = idx.extract::<i128>() {
        return Ok(exact_into(ExactValue::Int(n), target).map(|c| c.as_f64()));
    }
    let as_f64 = idx.extract::<f64>().ok();
    let roundtrip = match as_f64 {
        Some(f) if f.is_finite() => crate::array_like::py_int_equals_f64(idx, f)?,
        _ => false,
    };
    Ok(exact_wide_int_to_float(as_f64, roundtrip, target, idx))
}

/// Validate a Python integer against any floating [`ExactTarget`] (including `FloatWide`)
/// without narrowing the admitted result through `as_f64`.
pub(crate) fn py_int_admit_float(idx: &Bound<'_, PyInt>, target: ExactTarget) -> PyResult<()> {
    if let Ok(n) = idx.extract::<i128>() {
        exact_into(ExactValue::Int(n), target).map_err(pyerr)?;
        return Ok(());
    }
    py_int_to_float(idx, target).map(|_| ())
}

pub(crate) fn py_int_to_float(idx: &Bound<'_, PyInt>, target: ExactTarget) -> PyResult<f64> {
    py_int_to_float_core(idx, target)?.map_err(pyerr)
}

pub(crate) fn py_int_to_int(idx: &Bound<'_, PyInt>, target: ExactTarget) -> PyResult<i128> {
    match idx.extract::<i128>() {
        Ok(n) => exact_into(ExactValue::Int(n), target).map(ExactConverted::as_i128).map_err(pyerr),
        Err(_) => Err(pyerr(exact_wide_int_overflow(target, idx))),
    }
}

pub(crate) fn wide_integer_as_float(idx: &Bound<'_, PyInt>, target: DType) -> PyResult<f64> {
    let exact = ExactTarget::from_dtype(target)
        .ok_or_else(|| pyerr(VolasError::DType(format!("cannot convert integer to {target}"))))?;
    if !target.is_float() {
        return Err(pyerr(exact_wide_int_overflow(exact, idx)));
    }
    py_int_to_float(idx, exact)
}
