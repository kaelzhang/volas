//! The Python cell scalar boundary, before missing-value or numeric coercion.

use std::borrow::Cow;
use std::cell::OnceCell;

use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyComplex, PyDate, PyDelta, PyFloat, PyInt, PyString, PyTime};
use volas_core::numeric::{
    exact_into, exact_wide_int_overflow, exact_wide_int_to_float, ExactConverted, ExactTarget,
    ExactValue,
};
use volas_core::{datetime::NAT, CmpOp, Column, DType, Operand, VolasError};

use crate::array_like::{Materializes, NumpyKind};
use crate::errors::pyerr;
use crate::pyheap::{compact_str_storage, exact_cell_bytes};
use crate::scalar::{is_pandas_nat, na, parse_ts, PyTimestamp};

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
            && (crate::array_detect::is_array(value)?
                || !(value.get_type().hasattr("__index__")?
                    || value.get_type().hasattr("__float__")?))
        {
            return Err(pyerr(VolasError::DType(
                "expected a numeric, text, datetime or missing scalar".into(),
            )));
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
        let text =
            crate::array_like::ndarray_method(value, "item", &[], None)?.cast_into::<PyString>()?;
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
            return Err(pyerr(VolasError::DType(
                "a datetime scalar requires a datetime column".into(),
            )));
        }
        Ok(())
    }

    /// Source admission for datetime columns. A constructor or index label can
    /// opt into parsing bare epoch numbers through the separate label protocol.
    pub(crate) fn datetime_candidate(&self) -> Option<PyResult<i64>> {
        if self.is_text() {
            return Some(self.text().and_then(|text| {
                let text = text.expect("a text source has text");
                volas_core::datetime::parse_cell_ns_in_tz(
                    &text.to_cow()?,
                    &volas_core::tz::Tz::Naive,
                )
                .map_err(pyerr)
            }));
        }
        self.is_instant().then(|| parse_ts(self.value()))
    }

    fn datetime(&self) -> PyResult<i64> {
        if let Some(instant) = self.datetime_candidate() {
            return instant;
        }
        Err(pyerr(VolasError::DType(format!(
            "cannot convert {} to a datetime cell: expected a Timestamp, a datetime or a datetime string",
            self.value.get_type().name()?
        ))))
    }

    pub(crate) fn datetime_cell(instant: i64) -> PyResult<Column> {
        if instant == NAT {
            Column::na_of(DType::Datetime, 1).map_err(pyerr)
        } else {
            Column::datetime(vec![instant]).map_err(pyerr)
        }
    }

    /// The value a numeric protocol may read: `None` for text, which is never read as a
    /// number; an instant is refused.
    pub(crate) fn numeric_operand(&self) -> PyResult<Option<&Bound<'py, PyAny>>> {
        if self.is_instant() {
            return Err(pyerr(VolasError::DType(
                "a datetime scalar requires a datetime column".into(),
            )));
        }
        Ok((!self.is_text()).then(|| self.value()))
    }

    /// Admit a scalar for a bool column: only a bool scalar is accepted; every
    /// other type (including integer 0/1 and float 0.0/1.0) raises `DTypeError`.
    pub(crate) fn bool_cell(&self) -> PyResult<Column> {
        match self.source {
            Source::Bool(b) => Ok(Column::bool(vec![b])),
            _ => {
                self.numeric_operand()?;
                Err(pyerr(VolasError::DType("expected a bool".into())))
            }
        }
    }

    /// Assignment/append conversion with a fixed target dtype.
    #[inline]
    pub(crate) fn write(&self, target: DType) -> PyResult<Column> {
        self.write_in_budget(target, &mut volas_core::MemoryBudget::host_default())
    }

    pub(crate) fn write_in_budget(
        &self, target: DType, budget: &mut volas_core::MemoryBudget,
    ) -> PyResult<Column> {
        if self.is_missing_symbol() {
            self.require_missing_operand_dtype(target)?;
            return Column::na_of(target, 1).map_err(pyerr);
        }
        let v = self.value();
        if self.source == Source::Other && crate::array_detect::is_array(v)? {
            return Err(pyerr(VolasError::DType(format!(
                "a cell takes one value, not an array ({}) — pass the element itself",
                v.get_type().name()?
            ))));
        }
        match target {
            DType::F64 | DType::F32 | DType::I64 | DType::I32 => {
                let source = match self.source {
                    Source::Float(number) => Column::f64(vec![number]),
                    Source::Bool(b) => Column::bool(vec![b]),
                    _ => match self.numeric_operand()? {
                        Some(number) => number_column(number, target)?,
                        None => return Err(pyerr(VolasError::DType("expected a number".into()))),
                    },
                };
                if source.dtype() == target {
                    return Ok(source);
                }
                let mut scope = budget.scope();
                scope.charge_persistent(1, source.allocated_bytes(), "assignment scalar source")
                    .map_err(pyerr)?;
                source.convert_lossless(target, &mut scope).map_err(pyerr)
            }
            DType::Bool => self.bool_cell(),
            DType::Utf8 => {
                let s = self
                    .text()?
                    .ok_or_else(|| pyerr(VolasError::DType("expected a string".into())))?;
                crate::sequence::repeated_str_column_in(s, 1, None, budget)
            }
            DType::Datetime => Self::datetime_cell(self.datetime()?),
        }
    }

    /// Compare a column against this scalar. String columns compare directly
    /// against the borrowed `&str`; every other column reads the one typed cell
    /// in place, so the scalar is never repeated across the rows.
    pub(crate) fn compare_column(&self, col: &Column, op: CmpOp) -> PyResult<Column> {
        match self.prepare_compare(col.dtype())? {
            PreparedCompare::Str(text) => col.compare_str_scalar(&text, op).map_err(pyerr),
            PreparedCompare::DatetimeText(text) => crate::series_support::compare_datetime_text(col, &text, op, &mut volas_core::MemoryBudget::host_default()),
            PreparedCompare::Cell(cell) => col.compare(Operand::Cell { cell: &cell, reflected: false }, op).map_err(pyerr),
        }
    }

    pub(crate) fn compare_column_detached_in(
        &self, py: Python<'_>, col: &Column, op: CmpOp, budget: &mut volas_core::BudgetScope<'_>,
    ) -> PyResult<Column> {
        if col.dtype() == DType::Datetime {
            if let Some(text) = self.text()? {
                let text = text.to_cow()?;
                return py.detach(|| crate::series_support::compare_datetime_text(col, &text, op, budget));
            }
        }
        let text = if col.dtype() == DType::Utf8 { self.text()? } else { None };
        let cell = if let Some(text) = text {
            crate::sequence::repeated_str_column_in(text, 1, None, budget)?
        } else {
            self.comparison(col.dtype())?
        };
        budget.charge_persistent(1, cell.allocated_bytes(), "comparison scalar").map_err(pyerr)?;
        py.detach(|| col.compare_in_budget(Operand::Cell { cell: &cell, reflected: false }, op, budget))
            .map_err(pyerr)
    }

    fn prepare_compare(&self, dtype: DType) -> PyResult<PreparedCompare<'_>> {
        if dtype == DType::Utf8 {
            if let Some(text) = self.text()? { return Ok(PreparedCompare::Str(text.to_cow()?)); }
        }
        if dtype == DType::Datetime {
            if let Some(text) = self.text()? { return Ok(PreparedCompare::DatetimeText(text.to_cow()?)); }
        }
        Ok(PreparedCompare::Cell(self.comparison(dtype)?))
    }

    /// The one-row comparison operand: a number by its own numeric dtype, or a
    /// parsed string / instant for the corresponding column type.
    pub(crate) fn comparison(&self, dtype: DType) -> PyResult<Column> {
        if self.is_missing_symbol() {
            self.require_missing_operand_dtype(dtype)?;
            return Column::na_of(dtype, 1).map_err(pyerr);
        }
        match dtype {
            DType::Utf8 => {
                let text = self.text()?.ok_or_else(|| {
                    pyerr(VolasError::DType(
                        "cannot compare a str column with a non-string scalar".into(),
                    ))
                })?;
                crate::sequence::repeated_str_column(text, 1, None)
            }
            DType::Datetime => Self::datetime_cell(self.datetime()?),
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
    pub(crate) fn bitwise_operand(
        value: &'a Bound<'py, PyAny>,
        series_dtype: DType,
    ) -> PyResult<Column> {
        series_dtype.bitwise_output(None).map_err(pyerr)?;
        let scalar = Self::of(value)?;
        if scalar.is_text() || scalar.is_instant() {
            return Err(pyerr(volas_core::bitwise_dtype_error()));
        }
        if let Some(flag) = scalar.bool_value() {
            return Ok(Column::bool(vec![flag]));
        }
        let item = scalar.value();
        if let Some(integer) = crate::convert::index_integer(item)? {
            let dtype = if series_dtype == DType::I32 && item.is_instance_of::<PyInt>() {
                DType::I32
            } else {
                numpy_bitwise_dtype(item)?.unwrap_or(DType::I64)
            };
            // Refuse a mixed pair before range checking the integer payload.
            series_dtype.bitwise_output(Some(dtype)).map_err(pyerr)?;
            return if dtype == DType::I32 {
                let v = py_int_to_int(&integer, ExactTarget::I32)? as i32;
                Ok(Column::i32(vec![v]))
            } else {
                let v = py_int_to_int(&integer, ExactTarget::I64)? as i64;
                Ok(Column::i64(vec![v]))
            };
        }
        if scalar.is_missing_symbol() {
            scalar.require_missing_operand_dtype(series_dtype)?;
            let dtype = crate::coerce::missing_bitwise_dtype(value, series_dtype)?;
            return Column::na_of(dtype, 1).map_err(pyerr);
        }
        if item.get_type().hasattr("__float__")? {
            return Err(pyerr(volas_core::bitwise_dtype_error()));
        }
        Err(pyerr(VolasError::DType(
            "unsupported operand for a Series logical op".into(),
        )))
    }

    /// A non-missing, non-bool numeric scalar as one cell, preserving NumPy
    /// `int32` / `float32` width and rejecting inexact integers past `i64`.
    /// Shared by Series arithmetic and numeric comparisons.
    fn numeric_cell(&self, unsupported: &'static str) -> PyResult<Column> {
        if let Source::Float(x) = self.source {
            return Ok(Column::f64(vec![x]));
        }
        let v = self
            .numeric_operand()?
            .ok_or_else(|| pyerr(VolasError::DType(unsupported.into())))?;
        if let Ok(integer) = v.cast_exact::<PyInt>() {
            return match crate::convert::try_py_int_i64(integer) {
                Some(i) => Ok(Column::i64(vec![i])),
                None => self.write(DType::F64),
            };
        }
        if let Some(dtype) = crate::array_like::numpy_dtype(v)? {
            return numpy_numeric_column(self, &dtype, true)?
                .ok_or_else(|| pyerr(VolasError::DType(unsupported.into())));
        }
        if let Some(integer) = crate::convert::index_integer(v)? {
            return match crate::convert::try_py_int_i64(&integer) {
                Some(i) => Ok(Column::i64(vec![i])),
                None => number_column(integer.as_any(), DType::F64),
            };
        }
        match float_operand(v)? {
            Some(x) => Ok(Column::f64(vec![x])),
            None => Err(pyerr(VolasError::DType(unsupported.into()))),
        }
    }

    /// A scalar column for whole-column broadcast (`df[name] = scalar`),
    /// or `None` when `value` is a sequence / array of values rather than a scalar.
    /// Shares [`CellScalar`] classification with cell writes, list inference and
    /// index-zone detection; preserves NumPy scalar width (`int32`, `float32`) and
    /// a masked 0-d `MaskedArray`'s own dtype and mask.
    pub(crate) fn broadcast_column_in(
        value: &Bound<'_, PyAny>, rows: usize, existing: Option<DType>,
        budget: &mut volas_core::MemoryBudget,
    ) -> PyResult<Option<Column>> {
        if crate::array_detect::is_array(value)? { return Ok(None); }
        // A masked 0-d MaskedArray keeps its own dtype and mask without inspecting
        // the hidden payload (e.g. `np.ma.array(np.int32(99), mask=True)` -> int32 NA).
        // A kind no volas dtype holds is refused as the cell it is, masked or not, before that.
        let one = if crate::coerce::is_masked_numpy_scalar(value)? {
            if let Some(no) = crate::array_like::dtype_kind(value)?.and_then(NumpyKind::no_dtype) {
                return Err(no.error());
            }
            let one = value.py().import("numpy.ma")?.getattr("MaskedArray")?.call_method1("reshape", (value, 1))?;
            crate::coerce::pyany_to_column_named_in(&one, None, None, budget)?
        } else {
            let scalar = CellScalar::of(value)?;
            let v = scalar.value();
            if matches!(scalar.source, Source::Text) {
                let text = scalar.text()?.expect("a text source has text");
                return crate::sequence::repeated_str_column_in(text, rows, None, budget).map(Some);
            }
            let cell = match scalar.source {
                Source::Float(x) => Column::f64(vec![x]),
                Source::Bool(b) => Column::bool(vec![b]),
                Source::Text => unreachable!("text was broadcast directly"),
                Source::Instant => Column::datetime(vec![parse_ts(v)?]).map_err(pyerr)?,
                Source::MissingInstant => Column::na_of(DType::Datetime, 1).map_err(pyerr)?,
                Source::Missing => Column::na_of(
                    if value.is_instance_of::<PyUntypedArray>() { DType::F64 } else { existing.unwrap_or(DType::F64) },
                    1,
                ).map_err(pyerr)?,
                Source::Other => {
                    if let Ok(integer) = v.cast::<PyInt>() {
                        let i = crate::convert::try_py_int_i64(integer).ok_or_else(crate::coerce::int64_overflow)?;
                        Column::i64(vec![i])
                    } else if v.is_instance_of::<PyFloat>() {
                        Column::f64(vec![v.extract::<f64>()?])
                    } else if crate::sequence::is_binary_scalar(v) {
                        return Err(crate::coerce::binary_column_error());
                    } else if let Some(dtype) = crate::array_like::numpy_dtype(v)? {
                        numpy_numeric_column(&scalar, &dtype, false)?.ok_or_else(crate::coerce::column_value_error)?
                    } else if matches!(scalar.value, Cow::Owned(_)) {
                        return Err(crate::coerce::column_value_error());
                    } else {
                        return Ok(None);
                    }
                }
            };
            cell
        };
        crate::sequence::repeat_column_cell_in(&one, rows, budget).map(Some)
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
            let item = crate::array_like::ndarray_method(array.as_any(), "item", &[], None)?;
            if crate::array_detect::is_array(&item)? || item.is_instance_of::<PyUntypedArray>() {
                return Err(pyerr(VolasError::DType(
                    "a cell takes one value, not a nested array".into(),
                )));
            }
            Ok(item)
        }
        NumpyKind::VarText => {
            let sentinel = crate::array_like::NaSentinel::from_attr(array.dtype().as_any(), "na_object")?;
            let value = crate::array_like::ndarray_method(array.as_any(), "item", &[], None)?;
            if sentinel.matches(&value) {
                return Ok(array.py().None().into_bound(array.py()));
            }
            Ok(value)
        }
        NumpyKind::Bool | NumpyKind::FixedText => {
            crate::array_like::ndarray_method(array.as_any(), "item", &[], None)
        }
        // refused above, before the mask was read
        NumpyKind::Complex | NumpyKind::Duration | NumpyKind::Bytes | NumpyKind::Void => Err(kind
            .no_dtype()
            .map_or_else(crate::coerce::column_value_error, |no| no.error())),
        NumpyKind::Signed | NumpyKind::Unsigned | NumpyKind::Float | NumpyKind::Instant => {
            // Read via base `ndarray.__getitem__(())` so numeric and temporal
            // dtypes produce a plain NumPy scalar keeping width (`int32`, `float32`),
            // datetime unit, NaT sentinel and native byte order, bypassing subclass
            // `__index__` / `__float__` overrides.
            let empty = pyo3::types::PyTuple::empty(array.py()).into_any();
            crate::array_like::ndarray_method(array.as_any(), "__getitem__", &[empty], None)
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

pub(crate) fn is_pandas_na(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    let Some(pd) = crate::array_like::loaded_module(value.py(), "pandas")? else {
        return Ok(false);
    };
    Ok(pd.getattr_opt("NA")?.is_some_and(|na| value.is(&na)))
}

fn source_type(item: &Bound<'_, PyAny>) -> PyResult<Source> {
    let py = item.py();
    if item.is_none() || item.is(na(py).bind(py)) || is_pandas_na(item)? { return Ok(Source::Missing); }
    if crate::convert::is_bool_scalar(item) { return Ok(Source::Bool(item.extract::<bool>()?)); }
    let kind = crate::array_like::dtype_kind(item)?;
    if let Some(no) = kind.and_then(NumpyKind::no_dtype) { return Err(no.error()); }
    if item.is_instance_of::<PyComplex>() { return Err(crate::array_like::no_complex_dtype()); }
    if item.is_instance_of::<PyDelta>() { return Err(crate::array_like::no_timedelta_dtype()); }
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
    if item.is_instance_of::<PyTimestamp>() { return Ok(Source::Instant); }
    Ok(Source::Other)
}

fn reject_decimal(item: &Bound<'_, PyAny>) -> PyResult<()> {
    static DECIMAL: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let py = item.py();
    let decimal = DECIMAL.get_or_try_init(py, || {
        py.import("decimal")?.getattr("Decimal").map(Bound::unbind)
    })?;
    if item.is_instance(decimal.bind(py))? {
        return Err(pyerr(VolasError::UnsupportedDType(
            "Decimal has no exact volas dtype (no object dtype); convert explicitly \
             (e.g. float(x) for a float64 column) if lossy float is acceptable"
                .into(),
        )));
    }
    Ok(())
}

fn numpy_bitwise_dtype(value: &Bound<'_, PyAny>) -> PyResult<Option<DType>> {
    let dtype = crate::array_like::numpy_dtype(value)?.and_then(|dtype| {
        Materializes::numpy(NumpyKind::of_dtype(&dtype), dtype.itemsize()).dtype()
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
        if let Some(integer) = crate::convert::index_integer(item)? {
            return match crate::convert::try_py_int_i64(&integer) {
                Some(i) => Ok(Some(Column::i64(vec![i]))),
                None if exact_f64_fallback => scalar.write(DType::F64).map(Some),
                None => Err(crate::coerce::int64_overflow()),
            };
        }
    }
    if !matches!(kind, NumpyKind::Signed | NumpyKind::Float) {
        return Ok(None);
    }
    // the width the one dtype classification keeps
    match Materializes::numpy(kind, dtype.itemsize()).dtype() {
        Some(DType::I32) => Ok(Some(Column::i32(vec![item.extract::<i32>()?]))),
        Some(DType::I64) => Ok(Some(Column::i64(vec![item.extract::<i64>()?]))),
        Some(DType::F32) => Ok(Some(Column::f32(vec![item.extract::<f32>()?]))),
        Some(DType::F64) => Ok(Some(Column::f64(vec![item.extract::<f64>()?]))),
        Some(DType::Bool | DType::Utf8 | DType::Datetime) | None => Ok(None),
    }
}

enum PreparedCompare<'a> {
    Str(Cow<'a, str>),
    DatetimeText(Cow<'a, str>),
    Cell(Column),
}

/// Outcome of parsing a datetime text literal as an equality operand (`==`, `isin`, `replace`).
pub(crate) enum DatetimeTextEq {
    Missing,
    Exact(i64),
    Inexact,
}

/// Locate a datetime cell operand, including the text spelling of missingness.
pub(crate) fn locate_datetime_operand(text: &str) -> PyResult<Option<volas_core::datetime::TextInstant>> {
    use volas_core::datetime::{is_nat_text, locate_ns_in_tz};
    if is_nat_text(text) {
        Ok(None)
    } else {
        locate_ns_in_tz(text, &volas_core::Tz::Naive).map(Some).map_err(pyerr)
    }
}

pub(crate) fn parse_datetime_text_eq(text: &str) -> PyResult<DatetimeTextEq> {
    Ok(match locate_datetime_operand(text)? {
        None => DatetimeTextEq::Missing,
        Some(instant) => instant.exact().map_or(DatetimeTextEq::Inexact, DatetimeTextEq::Exact),
    })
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
    pub(crate) fn get_or_try_init(
        &mut self,
        dtype: DType,
        build: impl FnOnce() -> PyResult<T>,
    ) -> PyResult<&T> {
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
fn numpy_nat(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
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
    CellScalar::of(v)?.write(target)
}

/// A Python number as its natural 1-cell column, before any conversion: an integer
/// (a Python `int` or a NumPy integer, via the integer protocol `operator.index`)
/// -> `I64`, a float -> `F64`. Booleans are already classified as [`Source::Bool`].
fn number_column(v: &Bound<'_, PyAny>, target: DType) -> PyResult<Column> {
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
