//! The Python cell scalar boundary, before missing-value or numeric coercion.

use std::borrow::Cow;
use std::cell::OnceCell;

use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyOverflowError, PyTypeError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::PyTypeInfo;
use pyo3::types::{PyBool, PyComplex, PyDate, PyDelta, PyFloat, PyInt, PyString};
use volas_core::{datetime::NAT, CmpOp, Column, DType, Operand};

use crate::array_like::NumpyKind;
use crate::{applies, na, parse_ts, pyerr, scalar::is_pandas_nat, PyTimestamp};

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
    /// A 0-d NumPy text array's text, unboxed by the first target that reads it.
    text: OnceCell<Bound<'py, PyString>>,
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
            text: OnceCell::new(),
        })
    }

    #[cold]
    #[inline(never)]
    fn of_other(value: &'a Bound<'py, PyAny>) -> PyResult<Self> {
        if let Ok(array) = value.cast::<PyUntypedArray>() {
            if array.ndim() == 0 {
                return Self::of_zero_dim(array);
            }
        }
        Ok(Self {
            value: Cow::Borrowed(value),
            source: source_type(value)?,
            text: OnceCell::new(),
        })
    }

    /// A 0-d array is classified by its stored dtype before its value is read: bytes
    /// are refused unread, and text stays boxed until a text target reads it, so a
    /// refusal never copies the payload.
    fn of_zero_dim(array: &'a Bound<'py, PyUntypedArray>) -> PyResult<Self> {
        let dtype = array.dtype();
        if NumpyKind::of_dtype(&dtype).is_text()
            && dtype.getattr_opt("na_object")?.is_none()
            && !crate::coerce::is_masked_numpy_scalar(array.as_any())?
        {
            return Ok(Self {
                value: Cow::Borrowed(array.as_any()),
                source: Source::Text,
                text: OnceCell::new(),
            });
        }
        let item = normalize_numpy_scalar(array)?;
        // `normalize_numpy_scalar` already refused nested arrays; classify directly
        // without re-entering `CellScalar::of`.
        let source = classify_scalar(&item)?;
        Ok(Self {
            value: Cow::Owned(item),
            source,
            text: OnceCell::new(),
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

    /// The text of a text scalar; `None` for any other source. A 0-d NumPy text array
    /// is unboxed here, once, by the first target that reads its text; every later
    /// reader (each column of a frame operation) shares that text.
    pub(crate) fn text(&self) -> PyResult<Option<&Bound<'py, PyString>>> {
        if !self.is_text() {
            return Ok(None);
        }
        let value = self.value();
        if let Ok(text) = value.cast::<PyString>() {
            return Ok(Some(text));
        }
        if let Some(text) = self.text.get() {
            return Ok(Some(text));
        }
        let text = crate::coerce::ndarray_method(value, "item", &[], None)?.cast_into::<PyString>()?;
        Ok(Some(self.text.get_or_init(|| text)))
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
            return Some(self.text().and_then(|text| {
                let text = text.expect("a text source has text");
                volas_core::datetime::parse_cell_ns_in_tz(&text.to_cow()?, &volas_core::tz::Tz::Naive).map_err(pyerr)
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

    /// The value a numeric protocol may read: `None` for text, which is never read as a
    /// number; an instant is refused.
    pub(crate) fn numeric_operand(&self) -> PyResult<Option<&Bound<'py, PyAny>>> {
        if self.is_instant() {
            return Err(PyTypeError::new_err(
                "a datetime scalar requires a datetime column",
            ));
        }
        Ok((!self.is_text()).then(|| self.value()))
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
                    _ => match self.numeric_operand()? {
                        Some(number) => number_column(number, target)?,
                        None => return Err(PyTypeError::new_err("expected a number")),
                    },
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
                let s = self.text()?.ok_or_else(|| PyTypeError::new_err("expected a string"))?;
                crate::sequence::repeated_str_column(s, 1, None)
            }
            DType::Datetime => Ok(Column::datetime(vec![self.datetime()?])),
        }
    }

    /// Compare a column against this scalar. String columns compare directly
    /// against the borrowed `&str`; every other column reads the one typed cell
    /// in place, so the scalar is never repeated across the rows.
    pub(crate) fn compare_column(&self, col: &Column, op: CmpOp) -> PyResult<Column> {
        if col.dtype() == DType::Utf8 {
            if let Some(text) = self.text()? {
                return col.compare_str_scalar(&text.to_cow()?, op).map_err(pyerr);
            }
        }
        let cell = self.comparison(col.dtype())?;
        col.compare(Operand::Cell { cell: &cell, reflected: false }, op).map_err(pyerr)
    }

    /// The one-row comparison operand: a number by its own numeric dtype, or a
    /// parsed string / instant for the corresponding column type.
    pub(crate) fn comparison(&self, dtype: DType) -> PyResult<Column> {
        if self.is_missing_symbol() {
            return Err(missing_comparison());
        }
        match dtype {
            DType::Utf8 => {
                let text = self.text()?.ok_or_else(|| {
                    PyTypeError::new_err("cannot compare a str column with a non-string scalar")
                })?;
                crate::sequence::repeated_str_column(text, 1, None)
            }
            DType::Datetime => {
                let instant = self.datetime()?;
                if instant == NAT {
                    return Err(missing_comparison());
                }
                Ok(Column::datetime(vec![instant]))
            }
            _ => {
                if let Some(b) = self.bool_value() {
                    return Ok(Column::bool(vec![b]));
                }
                self.numeric_cell("unsupported operand for a comparison")
            }
        }
    }

    /// The one-row operand of Series arithmetic (`+ - * / //`), preserving
    /// NumPy `int32` / `float32` width and rejecting inexact integers past `i64`.
    pub(crate) fn arithmetic_operand(&self, series_dtype: DType) -> PyResult<Column> {
        if self.is_missing_symbol() {
            self.require_missing_operand_dtype(series_dtype)?;
            // A missing operand propagates with the Series' dtype.
            return Column::na_of(series_dtype, 1).map_err(pyerr);
        }
        if let Some(b) = self.bool_value() {
            return Ok(Column::bool(vec![b]));
        }
        self.numeric_cell("unsupported operand for a Series operation")
    }

    /// The one-row operand of Series bitwise operations. A Python int is weak
    /// against int32, and a NumPy integer carries its usual column width.
    pub(crate) fn bitwise_operand(value: &'a Bound<'py, PyAny>, series_dtype: DType) -> PyResult<Column> {
        series_dtype.bitwise_output(None).map_err(pyerr)?;
        let scalar = Self::of(value)?;
        let dtype_error = || PyTypeError::new_err("bitwise operands require boolean or integer dtype");
        if scalar.is_text() || scalar.is_instant() {
            return Err(dtype_error());
        }
        if let Some(flag) = scalar.bool_value() {
            return Ok(Column::bool(vec![flag]));
        }
        let item = scalar.value();
        if let Some(integer) = crate::convert::index_integer(item)? {
            let dtype = if series_dtype == DType::I32 && value.is_instance_of::<PyInt>() {
                DType::I32
            } else {
                numpy_bitwise_dtype(item)?.unwrap_or(DType::I64)
            };
            // Refuse a mixed pair before range checking the integer payload.
            series_dtype.bitwise_output(Some(dtype)).map_err(pyerr)?;
            return if dtype == DType::I32 {
                Ok(Column::i32(vec![integer.extract::<i32>()?]))
            } else {
                Ok(Column::i64(vec![integer.extract::<i64>()?]))
            };
        }
        if scalar.is_na()? {
            scalar.require_missing_operand_dtype(series_dtype)?;
            // A masked bool or integer array still has its stored dtype. The
            // core recognizes a missing float cell as untyped.
            return match numpy_bitwise_dtype(value)? {
                Some(dtype) => Column::na_of(dtype, 1).map_err(pyerr),
                None => Ok(Column::f64(vec![f64::NAN])),
            };
        }
        if item.get_type().hasattr("__float__")? {
            return Err(dtype_error());
        }
        Err(PyTypeError::new_err("unsupported operand for a Series logical op"))
    }

    /// A non-missing, non-bool numeric scalar as one cell, preserving NumPy
    /// `int32` / `float32` width and rejecting inexact integers past `i64`.
    /// Shared by Series arithmetic and numeric comparisons.
    fn numeric_cell(&self, unsupported: &'static str) -> PyResult<Column> {
        if let Source::Float(x) = self.source {
            return Ok(Column::f64(vec![x]));
        }
        let v = self.numeric_operand()?.ok_or_else(|| PyTypeError::new_err(unsupported))?;
        if v.is_exact_instance_of::<PyInt>() {
            return match v.extract::<i64>() {
                Ok(i) => Ok(Column::i64(vec![i])),
                Err(_) => self.write(DType::F64),
            };
        }
        if let Some(dtype) = crate::array_like::numpy_dtype(v)? {
            return numpy_numeric_column(self, &dtype, true)?
                .ok_or_else(|| PyTypeError::new_err(unsupported));
        }
        if let Some(integer) = crate::convert::index_integer(v)? {
            return match integer.extract::<i64>() {
                Ok(i) => Ok(Column::i64(vec![i])),
                Err(_) => number_column(integer.as_any(), DType::F64),
            };
        }
        match float_operand(v)? {
            Some(x) => Ok(Column::f64(vec![x])),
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
        // A kind no volas dtype holds is refused as the cell it is, masked or not,
        // before that.
        if crate::coerce::is_masked_numpy_scalar(value)? {
            if let Some(no) = crate::array_like::dtype_kind(value)?.and_then(NumpyKind::no_dtype) {
                return Err(no.error());
            }
            let ma = value.py().import("numpy.ma")?;
            let one = ma.getattr("MaskedArray")?.call_method1("reshape", (value, 1))?;
            return crate::coerce::pyany_to_column(&one).map(Some);
        }
        let scalar = CellScalar::of(value)?;
        let v = scalar.value();
        match scalar.source {
            Source::Float(x) => Ok(Some(Column::f64(vec![x]))),
            Source::Bool(b) => Ok(Some(Column::bool(vec![b]))),
            Source::Text => {
                crate::sequence::repeated_str_column(scalar.text()?.expect("a text source has text"), 1, None).map(Some)
            }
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
                    return numpy_numeric_column(&scalar, &dtype, false)?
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
/// calling any `ndarray` subclass overrides. A kind no volas dtype holds (complex,
/// timedelta, bytes) is refused from the dtype alone, masked or not, before its mask
/// or any value is read.
pub(crate) fn normalize_numpy_scalar<'py>(
    array: &Bound<'py, PyUntypedArray>,
) -> PyResult<Bound<'py, PyAny>> {
    let kind = NumpyKind::of_dtype(&array.dtype());
    if let Some(no) = kind.no_dtype() {
        return Err(no.error());
    }
    if crate::coerce::is_masked_numpy_scalar(array.as_any())? {
        return Ok(array.py().None().into_bound(array.py()));
    }
    match kind {
        NumpyKind::Object | NumpyKind::Other => {
            let item = crate::coerce::ndarray_method(array.as_any(), "item", &[], None)?;
            if crate::array_like::is_array(&item)? || item.is_instance_of::<PyUntypedArray>() {
                return Err(PyTypeError::new_err(
                    "a cell takes one value, not a nested array",
                ));
            }
            Ok(item)
        }
        NumpyKind::Bool | NumpyKind::FixedText | NumpyKind::VarText => {
            crate::coerce::ndarray_method(array.as_any(), "item", &[], None)
        }
        // refused above, before the mask was read
        NumpyKind::Complex | NumpyKind::Duration | NumpyKind::Bytes | NumpyKind::Void => {
            Err(kind.no_dtype().map_or_else(crate::coerce::column_value_error, |no| no.error()))
        }
        NumpyKind::Signed | NumpyKind::Unsigned | NumpyKind::Float | NumpyKind::Instant => {
            // Read via base `ndarray.__getitem__(())` so numeric and temporal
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
    let kind = crate::array_like::dtype_kind(item)?;
    if let Some(no) = kind.and_then(NumpyKind::no_dtype) {
        return Err(no.error());
    }
    if item.is_instance_of::<PyComplex>() {
        return Err(crate::coerce::no_complex_dtype());
    }
    if item.is_instance_of::<PyDelta>() {
        return Err(crate::coerce::no_timedelta_dtype());
    }
    reject_decimal(item)?;
    // NaT is how pandas and NumPy spell a missing instant: a missing cell, never an instant.
    if kind == Some(NumpyKind::Instant) {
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

fn reject_decimal(item: &Bound<'_, PyAny>) -> PyResult<()> {
    static DECIMAL: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let py = item.py();
    let decimal = DECIMAL.get_or_try_init(py, || {
        py.import("decimal")?.getattr("Decimal").map(Bound::unbind)
    })?;
    if item.is_instance(decimal.bind(py))? {
        return Err(PyTypeError::new_err(
            "Decimal has no exact volas dtype (no object dtype); convert explicitly \
             (e.g. float(x) for a float64 column) if lossy float is acceptable",
        ));
    }
    Ok(())
}

fn numpy_bitwise_dtype(value: &Bound<'_, PyAny>) -> PyResult<Option<DType>> {
    let dtype = crate::array_like::numpy_dtype(value)?.and_then(|dtype| {
        crate::materializes::Materializes::numpy(NumpyKind::of_dtype(&dtype), dtype.itemsize()).dtype()
    });
    Ok(dtype.filter(|dtype| matches!(dtype, DType::Bool | DType::I32 | DType::I64)))
}

fn numpy_numeric_column(
    scalar: &CellScalar<'_, '_>,
    dtype: &Bound<'_, numpy::PyArrayDescr>,
    exact_f64_fallback: bool,
) -> PyResult<Option<Column>> {
    let item = scalar.value();
    let kind = NumpyKind::of_dtype(dtype);
    if kind == NumpyKind::Unsigned {
        return match item.extract::<i64>() {
            Ok(i) => Ok(Some(Column::i64(vec![i]))),
            Err(_) if exact_f64_fallback => scalar.write(DType::F64).map(Some),
            Err(_) => Err(crate::coerce::int64_overflow()),
        };
    }
    if !matches!(kind, NumpyKind::Signed | NumpyKind::Float) {
        return Ok(None);
    }
    // the width the one dtype classification keeps
    match crate::materializes::Materializes::numpy(kind, dtype.itemsize()).dtype() {
        Some(DType::I32) => Ok(Some(Column::i32(vec![item.extract::<i32>()?]))),
        Some(DType::I64) => Ok(Some(Column::i64(vec![item.extract::<i64>()?]))),
        Some(DType::F32) => Ok(Some(Column::f32(vec![item.extract::<f32>()?]))),
        Some(DType::F64) => Ok(Some(Column::f64(vec![item.extract::<f64>()?]))),
        Some(DType::Bool | DType::Utf8 | DType::Datetime) | None => Ok(None),
    }
}

/// One value per column dtype, built the first time a column of that dtype asks for
/// it: a cell converted from one Python value is the same cell for every column of a
/// dtype, so a multi-column operation builds it at most once per distinct dtype.
pub(crate) struct PerDType<T>([Option<T>; DType::ALL.len()]);

impl<T> PerDType<T> {
    pub(crate) fn new() -> Self {
        Self(std::array::from_fn(|_| None))
    }

    /// The value for `dtype`, built by `build` on first use; a failed build is
    /// returned and nothing is kept.
    pub(crate) fn get_or_try_init(&mut self, dtype: DType, build: impl FnOnce() -> PyResult<T>) -> PyResult<&T> {
        let slot = &mut self.0[dtype as usize];
        if slot.is_none() {
            *slot = Some(build()?);
        }
        Ok(slot.as_ref().expect("the slot was filled above"))
    }
}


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
pub(crate) fn held_cell<'py>(item: Bound<'py, PyAny>, hold: impl FnOnce(u128, u128) -> PyResult<()>) -> PyResult<Bound<'py, PyAny>> {
    let exact = item.is_exact_instance_of::<PyFloat>()
        || item.is_exact_instance_of::<PyString>()
        || item.is_exact_instance_of::<PyInt>()
        || item.is_none()
        || item.is_exact_instance_of::<PyBool>();
    if exact {
        hold(exact_bytes(&item)?, 0)?;
        return Ok(item);
    }
    if let Ok(text) = item.cast::<PyString>() {
        let (bytes, payload) = compact_str_storage(text)?;
        hold(bytes, payload)?;
        // SAFETY: This is a live PyUnicode subclass instance. CPython returns a
        // new reference to an exact str copy or NULL with an exception set.
        return unsafe { Bound::from_owned_ptr_or_err(item.py(), pyo3::ffi::PyUnicode_FromObject(item.as_ptr())) };
    }
    let cell = exact_cell(item)?;
    hold(exact_bytes(&cell)?, 0)?;
    Ok(cell)
}

/// The compact copy's allocation and the minimum UTF-8 extent of its text.
fn compact_str_storage(text: &Bound<'_, PyString>) -> PyResult<(u128, u128)> {
    use pyo3::types::string::PyStringData;
    // SAFETY: The string is live and immutable throughout the read.
    let (units, width, ascii) = match unsafe { text.data() }? {
        PyStringData::Ucs1(units) => (units.len(), 1u128, units.iter().all(u8::is_ascii)),
        PyStringData::Ucs2(units) => (units.len(), 2, false),
        PyStringData::Ucs4(units) => (units.len(), 4, false),
    };
    let header = if ascii { size_of::<pyo3::ffi::PyASCIIObject>() } else { size_of::<pyo3::ffi::PyCompactUnicodeObject>() };
    Ok((header as u128 + (units as u128 + 1) * width, units as u128))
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
    let datetime64 = crate::array_like::numpy_dtype(&item)?.is_some_and(|dtype| NumpyKind::of_dtype(&dtype) == NumpyKind::Instant);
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
            // a `float` (a subclass, NumPy's float64) is its value; any other number its
            // integer protocol when it has one, else its float protocol — one call each
            if let Ok(x) = item.cast::<PyFloat>() {
                return Ok(PyFloat::new(py, x.value()).into_any());
            }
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
