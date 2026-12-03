//! The Python cell scalar boundary, before missing-value or numeric coercion.

use std::borrow::Cow;

use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyOverflowError, PyTypeError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyComplex, PyDate, PyDelta, PyFloat, PyInt, PyString};
use volas_core::{datetime::NAT, Column, DType};

use crate::{applies, broadcast, na, parse_ts, pyerr, scalar::is_pandas_nat, PyTimestamp};

#[derive(PartialEq)]
enum Source {
    Float(f64),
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
        // Built-in numbers dominate live dict appends. Their type is already known.
        let source = if let Ok(float) = value.cast_exact::<PyFloat>() {
            Source::Float(float.value())
        } else if value.is_exact_instance_of::<PyInt>() || value.is_exact_instance_of::<PyBool>() {
            Source::Other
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
        let item = value
            .cast::<PyUntypedArray>()
            .ok()
            .filter(|a| a.ndim() == 0)
            .map(normalize_numpy_scalar)
            .transpose()?
            .flatten();
        if let Some(item) = item {
            // `normalize_numpy_scalar` already refused nested arrays; classify directly
            // without re-entering `CellScalar::of`.
            let source = classify_scalar(&item)?;
            return Ok(Self {
                value: Cow::Owned(item),
                source,
            });
        }
        Ok(Self {
            value: Cow::Borrowed(value),
            source: source_type(value)?,
        })
    }

    pub(crate) fn value(&self) -> &Bound<'py, PyAny> {
        &self.value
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

    /// NaN belongs to the numeric domain. In particular, never run a time
    /// scalar through a numeric protocol while checking for a missing cell.
    #[inline]
    pub(crate) fn is_na(&self) -> PyResult<bool> {
        let v = self.value();
        if let Source::Float(number) = self.source {
            return Ok(number.is_nan());
        }
        Ok(self.is_missing_symbol()
            || (self.source == Source::Other
                && !v.is_exact_instance_of::<PyInt>()
                && !v.is_exact_instance_of::<PyBool>()
                && !crate::array_like::is_array(v)?
                && applies(v.extract::<f64>())?.is_some_and(f64::is_nan)))
    }

    /// Source admission for datetime columns. A constructor or index label can
    /// opt into parsing bare epoch numbers through the separate label protocol.
    pub(crate) fn datetime_candidate(&self) -> Option<PyResult<i64>> {
        (self.is_instant() || self.is_text()).then(|| parse_ts(self.value()))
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
            return Ok(Column::na_of(target, 1));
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
                    _ => number_column(self.numeric_operand()?, target)?,
                };
                source.convert_lossless(target).map_err(pyerr)
            }
            DType::Bool => {
                let b = self
                    .numeric_operand()?
                    .extract::<bool>()
                    .map_err(|_| PyTypeError::new_err("expected a bool"))?;
                Ok(Column::bool(vec![b]))
            }
            DType::Utf8 => {
                let s = v
                    .extract::<String>()
                    .map_err(|_| PyTypeError::new_err("expected a string"))?;
                Ok(Column::str(vec![s]))
            }
            DType::Datetime => Ok(Column::datetime(vec![self.datetime()?])),
        }
    }

    /// Broadcast a comparison operand by its own numeric dtype, or parse a
    /// string/instant for the corresponding column type.
    pub(crate) fn comparison(&self, dtype: DType, n: usize) -> PyResult<Column> {
        if self.is_missing_symbol() {
            return Err(PyTypeError::new_err(
                "cannot compare with a missing value (None, volas.NA or a masked scalar); test cells with isna()",
            ));
        }
        match dtype {
            DType::Utf8 => {
                let s = self.value.extract::<String>().map_err(|_| {
                    PyTypeError::new_err("cannot compare a str column with a non-string scalar")
                })?;
                Ok(Column::str(vec![s; n]))
            }
            DType::Datetime => Ok(Column::datetime(vec![self.datetime()?; n])),
            _ => {
                let v = self.numeric_operand()?;
                if let Some(b) = applies(v.extract::<bool>())? {
                    Ok(Column::bool(vec![b; n]))
                } else if let Some(i) = applies(v.extract::<i64>())? {
                    Ok(Column::i64(vec![i; n]))
                } else if applies(v.extract::<f64>())?.is_some() {
                    Ok(broadcast(&self.write(DType::F64)?, n))
                } else {
                    Err(PyTypeError::new_err("unsupported operand for a comparison"))
                }
            }
        }
    }
}

/// A zero-dimensional array may hold a masked cell or wrap a Python scalar.
/// Read that scalar itself so coercing the wrapper cannot round an integer or
/// hide an unsupported type.
pub(crate) fn normalize_numpy_scalar<'py>(
    array: &Bound<'py, PyUntypedArray>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if crate::coerce::is_masked_numpy_scalar(array.as_any())? {
        return Ok(Some(array.py().None().into_bound(array.py())));
    }
    if array.dtype().kind() != b'O' {
        return Ok(None);
    }
    let item = crate::coerce::ndarray_method(array.as_any(), "item", &[], None)?;
    if crate::array_like::is_array(&item)? || item.is_instance_of::<PyUntypedArray>() {
        return Err(PyTypeError::new_err(
            "a cell takes one value, not a nested array",
        ));
    }
    Ok(Some(item))
}

fn classify_scalar(item: &Bound<'_, PyAny>) -> PyResult<Source> {
    if let Ok(float) = item.cast_exact::<PyFloat>() {
        Ok(Source::Float(float.value()))
    } else if item.is_exact_instance_of::<PyInt>() || item.is_exact_instance_of::<PyBool>() {
        Ok(Source::Other)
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
    let kind = crate::array_like::dtype_kind(item)?;
    if kind == Some(b'c') || item.is_instance_of::<PyComplex>() {
        return Err(crate::coerce::no_complex_dtype());
    }
    if kind == Some(b'm') || item.is_instance_of::<PyDelta>() {
        return Err(crate::coerce::no_timedelta_dtype());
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
    if kind == Some(b'M') && item.is_instance_of::<PyUntypedArray>() {
        return Err(PyTypeError::new_err(
            "a datetime cell takes a scalar; pass the datetime array element itself",
        ));
    }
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

/// The shared length-one conversion for cell writes and dict append values.
#[inline]
pub(crate) fn scalar_to_column(v: &Bound<'_, PyAny>, target: DType) -> PyResult<Column> {
    CellScalar::of(v)?.write(target)
}

/// A Python number as its natural 1-cell column, before any conversion: a bool
/// -> `Bool`, an integer (a Python `int` or a NumPy integer, via the integer
/// protocol `operator.index`) ->
/// `I64`, a float -> `F64`. An integer past int64 has no column of its own: it
/// may still land in a float `target` when float64 holds it exactly (and float32
/// too, for a float32 target), checked by Python's exact int / float comparison;
/// otherwise it raises — never a rounded or saturated value.
fn number_column(v: &Bound<'_, PyAny>, target: DType) -> PyResult<Column> {
    if v.is_exact_instance_of::<pyo3::types::PyInt>() {
        if let Ok(i) = v.extract::<i64>() {
            return Ok(Column::i64(vec![i]));
        }
    }
    if let Ok(b) = v.extract::<bool>() {
        return Ok(Column::bool(vec![b])); // a Python or NumPy bool
    }
    // an integer-like value: Python's integer protocol, looked up on the type, whose
    // result is always an `int`; an error its `__index__` raises is the caller's
    if let Some(idx) = crate::convert::index_integer(v)? {
        if let Ok(i) = idx.extract::<i64>() {
            return Ok(Column::i64(vec![i]));
        }
        if !target.is_float() {
            return Err(PyOverflowError::new_err(format!(
                "{idx} is out of the {target} range"
            )));
        }
        let f = idx
            .extract::<f64>()
            .map_err(|_| PyOverflowError::new_err(format!("{idx} is out of the {target} range")))?;
        let narrow_ok = target == DType::F64 || (f as f32) as f64 == f;
        if !(narrow_ok && idx.as_any().eq(f)?) {
            return Err(PyTypeError::new_err(format!(
                "{idx} is not exactly representable as {target}"
            )));
        }
        return Ok(Column::f64(vec![f]));
    }
    // a float-like value: an error its own `__float__` raises is the caller's, not "no number"
    match crate::coerce::applies(v.extract::<f64>())? {
        Some(x) => Ok(Column::f64(vec![x])),
        None => Err(PyTypeError::new_err("expected a number")),
    }
}
