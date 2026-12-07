//! The Python cell scalar boundary, before missing-value or numeric coercion.

use std::borrow::Cow;

use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyOverflowError, PyTypeError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::PyTypeInfo;
use pyo3::types::{PyBool, PyComplex, PyDate, PyDelta, PyFloat, PyInt, PyString};
use volas_core::{datetime::NAT, CmpOp, Column, DType};

use crate::{applies, broadcast, na, parse_ts, pyerr, scalar::is_pandas_nat, PyTimestamp};

fn missing_comparison() -> PyErr {
    PyTypeError::new_err(
        "cannot compare with a missing value (None, volas.NA or a masked scalar); test cells with isna()",
    )
}

#[derive(PartialEq)]
enum Source {
    Float(f64),
    Bool(bool),
    Other,
    Text,
    Instant,
    Missing,
    /// NaT, as pandas and NumPy spell it: a missing cell whose kind is datetime.
    MissingInstant,
}

/// A cell operand whose source type has been checked before reading its value.
pub(crate) struct CellScalar<'a, 'py> {
    value: Cow<'a, Bound<'py, PyAny>>,
    source: Source,
}

impl<'a, 'py> CellScalar<'a, 'py> {
    #[inline]
    pub(crate) fn of(value: &'a Bound<'py, PyAny>) -> PyResult<Self> {
        // Built-in scalars dominate live dict appends. Their type is already known.
        let source = if let Ok(float) = value.cast_exact::<PyFloat>() {
            Source::Float(float.value())
        } else if value.is_exact_instance_of::<PyInt>() {
            Source::Other
        } else if let Ok(flag) = value.cast_exact::<PyBool>() {
            Source::Bool(flag.is_true())
        } else if value.is_instance_of::<PyString>() {
            Source::Text
        } else {
            return Self::of_other(value);
        };
        Ok(Self {
            value: Cow::Borrowed(value),
            source,
        })
    }

    #[cold]
    #[inline(never)]
    fn of_other(value: &'a Bound<'py, PyAny>) -> PyResult<Self> {
        if let Ok(array) = value.cast::<PyUntypedArray>() {
            if array.ndim() == 0 {
                let item = normalize_numpy_scalar(array)?;
                // `normalize_numpy_scalar` already refused nested arrays; classify directly
                // without re-entering `CellScalar::of`.
                let source = classify_scalar(&item)?;
                return Ok(Self {
                    value: Cow::Owned(item),
                    source,
                });
            }
        }
        Ok(Self {
            value: Cow::Borrowed(value),
            source: source_type(value)?,
        })
    }

    pub(crate) fn require_supported(&self) -> PyResult<()> {
        let value = self.value();
        if matches!(self.source, Source::Other)
            && (crate::array_like::is_array(value)?
                || !(value.get_type().hasattr("__index__")? || value.get_type().hasattr("__float__")?))
        {
            return Err(PyTypeError::new_err("expected a numeric, text, datetime or missing scalar"));
        }
        Ok(())
    }

    pub(crate) fn value(&self) -> &Bound<'py, PyAny> {
        &self.value
    }

    pub(crate) fn bool_value(&self) -> Option<bool> {
        match self.source {
            Source::Bool(b) => Some(b),
            _ => None,
        }
    }

    pub(crate) fn is_instant(&self) -> bool {
        self.source == Source::Instant
    }

    pub(crate) fn is_text(&self) -> bool {
        self.source == Source::Text
    }

    pub(crate) fn is_missing_symbol(&self) -> bool {
        matches!(self.source, Source::Missing | Source::MissingInstant)
    }

    /// A NaT: missing, and of the datetime kind when a list infers its dtype.
    pub(crate) fn is_missing_instant(&self) -> bool {
        self.source == Source::MissingInstant
    }

    pub(crate) fn require_missing_operand_dtype(&self, dtype: DType) -> PyResult<()> {
        if self.is_missing_instant() && dtype != DType::Datetime {
            return Err(PyTypeError::new_err("a datetime scalar requires a datetime column"));
        }
        Ok(())
    }

    /// A floating NaN carries no dtype evidence when inferring a datetime list.
    pub(crate) fn is_float_nan(&self) -> PyResult<bool> {
        if let Source::Float(x) = self.source {
            return Ok(x.is_nan());
        }
        let value = self.value();
        Ok(self.source == Source::Other
            && (value.is_instance_of::<PyFloat>() || crate::array_like::dtype_kind(value)? == Some(b'f'))
            && value.extract::<f64>()?.is_nan())
    }

    /// NaN belongs to the numeric domain. In particular, never run a time
    /// scalar through a numeric protocol while checking for a missing cell.
    #[inline]
    pub(crate) fn is_na(&self) -> PyResult<bool> {
        let v = self.value();
        match self.source {
            Source::Float(number) => Ok(number.is_nan()),
            Source::Missing | Source::MissingInstant => Ok(true),
            Source::Other => Ok(!v.is_exact_instance_of::<PyInt>()
                && !crate::array_like::is_array(v)?
                && applies(v.extract::<f64>())?.is_some_and(f64::is_nan)),
            Source::Bool(_) | Source::Text | Source::Instant => Ok(false),
        }
    }

    /// Source admission for datetime columns. A constructor or index label can
    /// opt into parsing bare epoch numbers through the separate label protocol.
    pub(crate) fn datetime_candidate(&self) -> Option<PyResult<i64>> {
        if self.is_text() {
            return Some(self.value.cast::<PyString>().expect("text source").to_cow().and_then(|text| {
                volas_core::datetime::parse_cell_ns_in_tz(&text, &volas_core::tz::Tz::Naive).map_err(pyerr)
            }));
        }
        self.is_instant().then(|| parse_ts(self.value()))
    }

    fn datetime(&self) -> PyResult<i64> {
        if let Some(instant) = self.datetime_candidate() {
            return instant;
        }
        Err(PyTypeError::new_err(format!(
            "cannot convert {} to a datetime cell: expected a Timestamp, a datetime or a datetime string",
            self.value.get_type().name()?
        )))
    }

    pub(crate) fn numeric_operand(&self) -> PyResult<&Bound<'py, PyAny>> {
        if self.is_instant() {
            return Err(PyTypeError::new_err(
                "a datetime scalar requires a datetime column",
            ));
        }
        Ok(self.value())
    }

    /// Assignment/append conversion with a fixed target dtype.
    #[inline]
    pub(crate) fn write(&self, target: DType) -> PyResult<Column> {
        if self.is_na()? {
            return Column::na_of(target, 1).map_err(pyerr);
        }
        let v = self.value();
        if self.source == Source::Other && crate::array_like::is_array(v)? {
            return Err(PyTypeError::new_err(format!(
                "a cell takes one value, not an array ({}) — pass the element itself",
                v.get_type().name()?
            )));
        }
        match target {
            DType::F64 | DType::F32 | DType::I64 | DType::I32 => {
                let source = match self.source {
                    Source::Float(number) => Column::f64(vec![number]),
                    Source::Bool(b) => Column::bool(vec![b]),
                    _ => number_column(self.numeric_operand()?, target)?,
                };
                source.convert_lossless(target).map_err(pyerr)
            }
            DType::Bool => match self.source {
                Source::Bool(b) => Ok(Column::bool(vec![b])),
                _ => {
                    self.numeric_operand()?;
                    Err(PyTypeError::new_err("expected a bool"))
                }
            },
            DType::Utf8 => {
                let s = v
                    .cast::<PyString>()
                    .map_err(|_| PyTypeError::new_err("expected a string"))?;
                crate::sequence::repeated_str_column(s, 1, None)
            }
            DType::Datetime => Ok(Column::datetime(vec![self.datetime()?])),
        }
    }

    /// Compare a column against this scalar. String columns compare directly
    /// against the borrowed `&str` with O(1) extra memory instead of broadcasting
    /// the scalar across every row.
    pub(crate) fn compare_column(&self, col: &Column, op: CmpOp) -> PyResult<Column> {
        if col.dtype() == DType::Utf8 && self.is_text() {
            let text = self.value.cast::<PyString>()?.to_cow()?;
            return col.compare_str_scalar(&text, op).map_err(pyerr);
        }
        col.compare(&self.comparison(col.dtype(), col.len())?, op).map_err(pyerr)
    }

    /// Broadcast a comparison operand by its own numeric dtype, or parse a
    /// string/instant for the corresponding column type.
    pub(crate) fn comparison(&self, dtype: DType, n: usize) -> PyResult<Column> {
        if self.is_missing_symbol() {
            return Err(missing_comparison());
        }
        match dtype {
            DType::Utf8 => {
                if !self.is_text() {
                    return Err(PyTypeError::new_err(
                        "cannot compare a str column with a non-string scalar",
                    ));
                }
                crate::sequence::repeated_str_column(self.value.cast::<PyString>()?, n, None)
            }
            DType::Datetime => {
                let instant = self.datetime()?;
                if instant == NAT {
                    return Err(missing_comparison());
                }
                Ok(Column::datetime(vec![instant; n]))
            }
            _ => {
                if let Some(b) = self.bool_value() {
                    return Ok(Column::bool(vec![b; n]));
                }
                self.numeric_broadcast(n, "unsupported operand for a comparison")
            }
        }
    }

    /// Broadcast a scalar operand for Series arithmetic (`+ - * / //`), preserving
    /// NumPy `int32` / `float32` width and rejecting inexact integers past `i64`.
    pub(crate) fn arithmetic_operand(&self, series_dtype: DType, n: usize) -> PyResult<Column> {
        if self.is_missing_symbol() {
            self.require_missing_operand_dtype(series_dtype)?;
            // A missing operand propagates with the Series' dtype.
            return Column::na_of(series_dtype, n).map_err(pyerr);
        }
        if let Some(b) = self.bool_value() {
            return Ok(Column::bool(vec![b; n]));
        }
        self.numeric_broadcast(n, "unsupported operand for a Series operation")
    }

    /// Broadcast a non-missing, non-bool numeric scalar to `n` rows, preserving
    /// NumPy `int32` / `float32` width and rejecting inexact integers past `i64`.
    /// Shared by Series arithmetic and numeric comparisons.
    fn numeric_broadcast(&self, n: usize, unsupported: &'static str) -> PyResult<Column> {
        if let Source::Float(x) = self.source {
            return Ok(Column::f64(vec![x; n]));
        }
        let v = self.numeric_operand()?;
        if v.is_exact_instance_of::<PyInt>() {
            return match v.extract::<i64>() {
                Ok(i) => Ok(Column::i64(vec![i; n])),
                Err(_) => broadcast(&self.write(DType::F64)?, n),
            };
        }
        if let Some(dtype) = crate::array_like::numpy_dtype(v)? {
            return numpy_numeric_column(self, &dtype, n, true)?
                .ok_or_else(|| PyTypeError::new_err(unsupported));
        }
        if let Some(integer) = crate::convert::index_integer(v)? {
            return match integer.extract::<i64>() {
                Ok(i) => Ok(Column::i64(vec![i; n])),
                Err(_) => broadcast(&number_column(integer.as_any(), DType::F64)?, n),
            };
        }
        match float_operand(v)? {
            Some(x) => Ok(Column::f64(vec![x; n])),
            None => Err(PyTypeError::new_err(unsupported)),
        }
    }

    /// A single-cell column for whole-column broadcast (`df[name] = scalar`),
    /// or `None` when `value` is a sequence / array of values rather than a scalar.
    /// Shares [`CellScalar`] classification with cell writes, list inference and
    /// index-zone detection; preserves NumPy scalar width (`int32`, `float32`) and
    /// a masked 0-d `MaskedArray`'s own dtype and mask.
    pub(crate) fn broadcast_cell(value: &Bound<'_, PyAny>) -> PyResult<Option<Column>> {
        if crate::array_like::is_array(value)? {
            return Ok(None);
        }
        // A masked 0-d MaskedArray keeps its own dtype and mask without inspecting
        // the hidden payload (e.g. `np.ma.array(np.int32(99), mask=True)` -> int32 NA).
        if crate::coerce::is_masked_numpy_scalar(value)? {
            let ma = value.py().import("numpy.ma")?;
            let one = ma.getattr("MaskedArray")?.call_method1("reshape", (value, 1))?;
            return crate::coerce::pyany_to_column(&one).map(Some);
        }
        let scalar = CellScalar::of(value)?;
        let v = scalar.value();
        match scalar.source {
            Source::Float(x) => Ok(Some(Column::f64(vec![x]))),
            Source::Bool(b) => Ok(Some(Column::bool(vec![b]))),
            Source::Text => crate::sequence::repeated_str_column(v.cast::<PyString>()?, 1, None).map(Some),
            Source::Instant => Ok(Some(Column::datetime(vec![parse_ts(v)?]))),
            Source::MissingInstant => Ok(Some(Column::datetime(vec![NAT]))),
            Source::Missing => Ok(Some(Column::f64(vec![f64::NAN]))),
            Source::Other => {
                if v.is_instance_of::<PyInt>() {
                    let i = v.extract::<i64>().map_err(|_| crate::coerce::int64_overflow())?;
                    return Ok(Some(Column::i64(vec![i])));
                }
                if v.is_instance_of::<PyFloat>() {
                    return Ok(Some(Column::f64(vec![v.extract::<f64>()?])));
                }
                if crate::sequence::is_binary_scalar(v) {
                    return Err(PyTypeError::new_err(
                        "bytes have no volas dtype; decode them to str, or pass a list of integers",
                    ));
                }
                if let Some(dtype) = crate::array_like::numpy_dtype(v)? {
                    return numpy_numeric_column(&scalar, &dtype, 1, false)?
                        .ok_or_else(crate::coerce::column_value_error)
                        .map(Some);
                }
                if matches!(scalar.value, Cow::Owned(_)) {
                    return Err(crate::coerce::column_value_error());
                }
                Ok(None)
            }
        }
    }
}

/// Unwrap a 0-d NumPy array into its scalar once through NumPy's base class so
/// every path (list inference, scalar read/write/arithmetic, index-zone detection
/// and whole-column broadcast) classifies the same underlying value without
/// calling any `ndarray` subclass overrides.
pub(crate) fn normalize_numpy_scalar<'py>(
    array: &Bound<'py, PyUntypedArray>,
) -> PyResult<Bound<'py, PyAny>> {
    if crate::coerce::is_masked_numpy_scalar(array.as_any())? {
        return Ok(array.py().None().into_bound(array.py()));
    }
    match array.dtype().kind() {
        b'O' => {
            let item = crate::coerce::ndarray_method(array.as_any(), "item", &[], None)?;
            if crate::array_like::is_array(&item)? || item.is_instance_of::<PyUntypedArray>() {
                return Err(PyTypeError::new_err(
                    "a cell takes one value, not a nested array",
                ));
            }
            Ok(item)
        }
        b'b' | b'U' | b'S' => {
            crate::coerce::ndarray_method(array.as_any(), "item", &[], None)
        }
        _ => {
            // Read via base `ndarray.__getitem__(())` so numeric, temporal and void
            // dtypes produce a plain NumPy scalar keeping width (`int32`, `float32`),
            // datetime unit, NaT sentinel and native byte order, bypassing subclass
            // `__index__` / `__float__` overrides.
            let empty = pyo3::types::PyTuple::empty(array.py()).into_any();
            crate::coerce::ndarray_method(array.as_any(), "__getitem__", &[empty], None)
        }
    }
}

fn classify_scalar(item: &Bound<'_, PyAny>) -> PyResult<Source> {
    if let Ok(float) = item.cast_exact::<PyFloat>() {
        Ok(Source::Float(float.value()))
    } else if item.is_exact_instance_of::<PyInt>() {
        Ok(Source::Other)
    } else if let Ok(flag) = item.cast_exact::<PyBool>() {
        Ok(Source::Bool(flag.is_true()))
    } else if item.is_instance_of::<PyString>() {
        Ok(Source::Text)
    } else {
        source_type(item)
    }
}

fn source_type(item: &Bound<'_, PyAny>) -> PyResult<Source> {
    let py = item.py();
    if item.is_none() || item.is(na(py).bind(py)) {
        return Ok(Source::Missing);
    }
    if crate::convert::is_bool_scalar(item) {
        return Ok(Source::Bool(item.extract::<bool>()?));
    }
    // a Python complex or duration is of the NumPy kind its NumPy scalar is: one
    // refusal for every element kind volas has no dtype for, wherever a cell is read (a
    // NumPy byte string is a `bytes`, refused as bytes are)
    let kind = if item.is_instance_of::<PyComplex>() {
        Some(b'c')
    } else if item.is_instance_of::<PyDelta>() {
        Some(b'm')
    } else {
        crate::array_like::dtype_kind(item)?
    };
    if let Some(refused) = kind.filter(|&kind| kind != b'S').and_then(|kind| crate::coerce::unsupported_kind_error(kind, "")) {
        return Err(refused);
    }
    static DECIMAL: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let decimal = DECIMAL.get_or_try_init(py, || {
        py.import("decimal")?.getattr("Decimal").map(Bound::unbind)
    })?;
    if item.is_instance(decimal.bind(py))? {
        return Err(PyTypeError::new_err(
            "Decimal has no exact volas dtype (no object dtype); convert explicitly \
             (e.g. float(x) for a float64 column) if lossy float is acceptable",
        ));
    }
    // NaT is how pandas and NumPy spell a missing instant: a missing cell, never an instant.
    if kind == Some(b'M') {
        if let Some(value) = crate::coerce::numpy_time_value(item, "M") {
            return Ok(if value?.2 == NAT { Source::MissingInstant } else { Source::Instant });
        }
    }
    if item.is_instance_of::<PyDate>() {
        return Ok(if is_pandas_nat(item)? { Source::MissingInstant } else { Source::Instant });
    }
    if item.is_instance_of::<PyTimestamp>() {
        return Ok(Source::Instant);
    }
    // pandas.NA shares the missing-symbol protocol without a pandas dependency.
    if item.get_type().name().is_ok_and(|name| name == "NAType") {
        return Ok(Source::Missing);
    }
    Ok(Source::Other)
}

fn numpy_numeric_column(
    scalar: &CellScalar<'_, '_>,
    dtype: &Bound<'_, numpy::PyArrayDescr>,
    n: usize,
    exact_f64_fallback: bool,
) -> PyResult<Option<Column>> {
    let item = scalar.value();
    match (dtype.kind(), dtype.itemsize()) {
        (b'i', 4) => Ok(Some(Column::i32(vec![item.extract::<i32>()?; n]))),
        (b'i', _) => Ok(Some(Column::i64(vec![item.extract::<i64>()?; n]))),
        (b'u', _) => match item.extract::<i64>() {
            Ok(i) => Ok(Some(Column::i64(vec![i; n]))),
            Err(_) if exact_f64_fallback => broadcast(&scalar.write(DType::F64)?, n).map(Some),
            Err(_) => Err(crate::coerce::int64_overflow()),
        },
        (b'f', 4) => Ok(Some(Column::f32(vec![item.extract::<f32>()?; n]))),
        (b'f', _) => Ok(Some(Column::f64(vec![item.extract::<f64>()?; n]))),
        _ => Ok(None),
    }
}

/// An integer element read during list-column inference: classifies Python `bool`
/// and `np.bool_` as booleans before integer extraction so NumPy 2.x never emits
/// a `DeprecationWarning` from `np.bool_.__index__`.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct ListInt(pub(crate) i64);

impl<'py> FromPyObject<'_, 'py> for ListInt {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(integer) = ob.cast_exact::<PyInt>() {
            return integer.extract::<i64>().map(Self);
        }
        if crate::convert::is_bool_scalar(&ob) {
            return Ok(Self(i64::from(ob.extract::<bool>()?)));
        }
        ob.extract::<i64>().map(Self)
    }
}

/// The cell a sequence's `item` is, decided the moment the item is read — before anything
/// holds it — and the bytes holding that cell takes. A plan holds the cells its sequence
/// was read into until its column is built from them
/// ([`list_to_column`](crate::coerce::list_to_column)), and only exact cell values, none
/// referring to another object:
/// - an exact `float`, `str`, `int` (of int64), `bool` or `None`, or a NumPy `datetime64`,
///   as it is;
/// - any other item as the value its column reads of it ([`exact_cell`]);
/// - an item no column holds refused as its column's build refuses it: an element kind
///   volas has no dtype for, a `Decimal`, an integer past int64, a container or any
///   other object that is no number, text, instant or missing value.
///
/// The bytes are the cell's own, as `sys.getsizeof` counts them ([`exact_bytes`]).
#[inline]
pub(crate) fn held_cell(item: Bound<'_, PyAny>) -> PyResult<(Bound<'_, PyAny>, u128)> {
    let exact = item.is_exact_instance_of::<PyFloat>()
        || item.is_exact_instance_of::<PyString>()
        || item.is_exact_instance_of::<PyInt>()
        || item.is_none()
        || item.is_exact_instance_of::<PyBool>();
    let cell = if exact { item } else { exact_cell(item)? };
    let bytes = exact_bytes(&cell)?;
    Ok((cell, bytes))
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
fn exact_cell(item: Bound<'_, PyAny>) -> PyResult<Bound<'_, PyAny>> {
    let py = item.py();
    let item = crate::coerce::normalize_list_cell(&item)?.unwrap_or(item);
    let source = CellScalar::of(&item)?.source;
    let datetime64 = crate::array_like::numpy_dtype(&item)?.is_some_and(|dtype| dtype.kind() == b'M');
    match source {
        // only an exact `float` is of this source
        Source::Float(_) => Ok(item),
        Source::Bool(flag) => Ok(PyBool::new(py, flag).to_owned().into_any()),
        Source::Missing => Ok(py.None().into_bound(py)),
        Source::Text => {
            // SAFETY: `item` is a live `str` (a subclass instance); `PyUnicode_FromObject`
            // returns a new reference to an exact `str` copy of its text, or NULL with the
            // error set.
            unsafe { Bound::from_owned_ptr_or_err(py, pyo3::ffi::PyUnicode_FromObject(item.as_ptr())) }
        }
        // NumPy makes no instance of a subclass of its scalar types: a `datetime64` is one
        Source::Instant | Source::MissingInstant if datetime64 => Ok(item),
        Source::MissingInstant => numpy_nat(py).cloned(),
        Source::Instant => Ok(Bound::new(py, PyTimestamp { ns: parse_ts(&item)?, tz: volas_core::Tz::Naive })?.into_any()),
        Source::Other => {
            if let Some(integer) = crate::convert::index_integer(&item)? {
                return Ok(integer.into_any());
            }
            match float_operand(&item)? {
                Some(x) => Ok(PyFloat::new(py, x).into_any()),
                None => Err(crate::coerce::column_value_error()),
            }
        }
    }
}

/// NumPy's missing instant, `numpy.datetime64("NaT")`.
fn numpy_nat(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    static NAT_CELL: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    NAT_CELL
        .get_or_try_init(py, || py.import("numpy")?.getattr("datetime64")?.call1(("NaT",)).map(Bound::unbind))
        .map(|nat| nat.bind(py))
}

/// The bytes the exact cell `cell` ([`held_cell`]) takes, as `sys.getsizeof` counts them:
/// an `int` its header and 30-bit digits (refused past int64, which no column holds), a
/// `str` its own count ([`str_bytes`]), any other its type's fixed size and, for a type
/// the garbage collector tracks, the collector's header.
fn exact_bytes(cell: &Bound<'_, PyAny>) -> PyResult<u128> {
    use pyo3::ffi;
    if cell.is_exact_instance_of::<PyFloat>() {
        return Ok(std::mem::size_of::<ffi::PyFloatObject>() as u128);
    }
    if let Ok(text) = cell.cast_exact::<PyString>() {
        return str_bytes(text);
    }
    if let Ok(integer) = cell.cast_exact::<PyInt>() {
        return integer.extract::<i64>().map(int_bytes).map_err(|_| crate::coerce::int64_overflow());
    }
    if let Ok(flag) = cell.cast_exact::<PyBool>() {
        return Ok(int_bytes(i64::from(flag.is_true())));
    }
    // SAFETY: `cell` is a live object, borrowed for the call; its type's size and flags
    // are read in place, running no Python code.
    let (size, flags) = unsafe {
        let ty = ffi::Py_TYPE(cell.as_ptr());
        ((*ty).tp_basicsize as u128, ffi::PyType_GetFlags(ty))
    };
    let collected = if flags & ffi::Py_TPFLAGS_HAVE_GC != 0 { 2 * std::mem::size_of::<usize>() as u128 } else { 0 };
    Ok(size + collected)
}

/// The bytes of an `int` of value `value`: its header (an object's and its size field),
/// then the 30-bit digits of its magnitude, one at least.
fn int_bytes(value: i64) -> u128 {
    let digits = (u64::BITS - value.unsigned_abs().leading_zeros()).div_ceil(30).max(1);
    (std::mem::size_of::<pyo3::ffi::PyObject>() + std::mem::size_of::<usize>()) as u128 + 4 * u128::from(digits)
}

/// The bytes of the `str` `text`, as `str.__sizeof__` counts them — its header, its code
/// points at its kind's width, and the UTF-8 copy it may cache — asked of the exact `str`
/// type's own method (an interpreter's string layout is its own).
fn str_bytes(text: &Bound<'_, PyString>) -> PyResult<u128> {
    static SIZEOF: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let py = text.py();
    let sizeof = SIZEOF.get_or_try_init(py, || PyString::type_object(py).getattr("__sizeof__").map(Bound::unbind))?;
    // SAFETY: `sizeof` (`str.__sizeof__`) and `text` are live; the call returns a new
    // reference, or NULL with the error set.
    let bytes = unsafe { Bound::from_owned_ptr_or_err(py, pyo3::ffi::PyObject_CallOneArg(sizeof.as_ptr(), text.as_ptr())) }?;
    Ok(bytes.extract::<usize>()? as u128)
}

/// The shared length-one conversion for cell writes and dict append values.
#[inline]
pub(crate) fn scalar_to_column(v: &Bound<'_, PyAny>, target: DType) -> PyResult<Column> {
    CellScalar::of(v)?.write(target)
}

/// Read a clip bound without rounding an integer to float64.
pub(crate) fn clip_bound(value: &Bound<'_, PyAny>) -> PyResult<volas_core::ClipBound> {
    use volas_core::ClipBound;
    let scalar = CellScalar::of(value)?;
    if let Some(b) = scalar.bool_value() {
        return Ok(ClipBound::Integer(i64::from(b)));
    }
    let value = scalar.numeric_operand()?;
    if crate::array_like::is_array(value)? || scalar.is_missing_symbol() || scalar.is_text() {
        return Err(PyTypeError::new_err("clip bound must be a numeric scalar or None"));
    }
    if let Some(integer) = crate::convert::index_integer(value)? {
        if let Ok(i) = integer.extract::<i64>() {
            return Ok(ClipBound::Integer(i));
        }
        return Ok(ClipBound::WideInteger(wide_integer_as_float(&integer, DType::F64)?));
    }
    Ok(ClipBound::Float(value.extract::<f64>()?))
}

/// A Python number as its natural 1-cell column, before any conversion: an integer
/// (a Python `int` or a NumPy integer, via the integer protocol `operator.index`)
/// -> `I64`, a float -> `F64`. Booleans are already classified as [`Source::Bool`].
fn number_column(v: &Bound<'_, PyAny>, target: DType) -> PyResult<Column> {
    if v.is_exact_instance_of::<pyo3::types::PyInt>() {
        if let Ok(i) = v.extract::<i64>() {
            return Ok(Column::i64(vec![i]));
        }
    }
    // an integer-like value: Python's integer protocol, looked up on the type, whose
    // result is always an `int`; an error its `__index__` raises is the caller's
    if let Some(idx) = crate::convert::index_integer(v)? {
        if let Ok(i) = idx.extract::<i64>() {
            return Ok(Column::i64(vec![i]));
        }
        return Ok(Column::f64(vec![wide_integer_as_float(&idx, target)?]));
    }
    match float_operand(v)? {
        Some(x) => Ok(Column::f64(vec![x])),
        None => Err(PyTypeError::new_err("expected a number")),
    }
}

/// Read a float-like operand after integer admission, propagating its conversion errors.
pub(crate) fn float_operand(value: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    match value.extract() {
        Ok(number) => Ok(Some(number)),
        Err(error) if error.is_instance_of::<PyTypeError>(value.py())
            && !value.get_type().hasattr("__float__")? => Ok(None),
        Err(error) => Err(error),
    }
}

/// An integer past int64 has no column of its own: it may still land in a float
/// `target` when float64 holds it exactly (and float32 too, for a float32 target),
/// checked by Python's exact int / float comparison; otherwise it raises — never a
/// rounded or saturated value.
pub(crate) fn wide_integer_as_float(idx: &Bound<'_, PyInt>, target: DType) -> PyResult<f64> {
    if !target.is_float() {
        return Err(PyOverflowError::new_err(format!("{idx} is out of the {target} range")));
    }
    let f = idx
        .extract::<f64>()
        .map_err(|_| PyOverflowError::new_err(format!("{idx} is out of the {target} range")))?;
    let narrow_ok = target == DType::F64 || (f as f32) as f64 == f;
    if !(narrow_ok && crate::array_like::py_int_equals_f64(idx, f)?) {
        return Err(PyTypeError::new_err(format!("{idx} is not exactly representable as {target}")));
    }
    Ok(f)
}
