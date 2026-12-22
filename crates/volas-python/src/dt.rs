//! Datetime components and rounding for `Series.dt`.
//!
//! Component reads and rounding preserve the input validity.
//!
//! pandas members deliberately NOT exposed (contract waivers):
//! ``date`` / ``time`` / ``timetz`` / ``to_pydatetime`` (return Python objects),
//! ``to_period`` / ``freq`` (period dtype out-of-scope), and
//! ``tz_localize`` / ``tz_convert`` (a tz lives on the index or a scalar,
//! never on a value column).

use volas_core::index::SharedIndex;

use pyo3::prelude::*;

use volas_core::budget::MemoryBudget;
use volas_core::datetime::{self, Rounding};
use volas_core::{
    Column, DatetimeField, DatetimeName, DatetimePredicate, Series, Tz,
};

use crate::errors::pyerr;
use crate::frame::PyDataFrame;
use crate::series::PySeries;

/// The object returned by ``Series.dt``; the getter guarantees the column is
/// ``datetime64[ns]``.
#[pyclass(name = "DatetimeAccessor", module = "volas_rs")]
pub struct PyDt {
    pub(crate) parent: Py<PySeries>,
}

impl PyDt {
    fn column<'py>(&'py self, py: Python<'py>) -> PyResult<pyo3::PyRef<'py, PySeries>> {
        Ok(self.parent.try_borrow(py)?)
    }

    fn map(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&Column, &MemoryBudget) -> volas_core::Result<Column> + Send,
    ) -> PyResult<PySeries> {
        let series = self.column(py)?;
        let inner = &series.inner;
        let budget = crate::try_tracked()?;
        let data = py.detach(|| f(inner.data(), &budget)).map_err(pyerr)?;
        Ok(PySeries {
            inner: Series::new(inner.name().map(str::to_owned), data, inner.index().clone()).map_err(pyerr)?,
        })
    }
}

#[pymethods]
impl PyDt {
    /// Calendar year per element (pandas ``.dt.year``); int64, preserves NA.
    #[getter]
    fn year(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_field_funded(DatetimeField::Year, &Tz::DATETIME_COLUMN, b))
    }
    /// Calendar month, 1..=12 (pandas ``.dt.month``).
    #[getter]
    fn month(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_field_funded(DatetimeField::Month, &Tz::DATETIME_COLUMN, b))
    }
    /// Day of month, 1..=31 (pandas ``.dt.day``).
    #[getter]
    fn day(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_field_funded(DatetimeField::Day, &Tz::DATETIME_COLUMN, b))
    }
    /// Hour, 0..=23 (pandas ``.dt.hour``).
    #[getter]
    fn hour(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_field_funded(DatetimeField::Hour, &Tz::DATETIME_COLUMN, b))
    }
    /// Minute, 0..=59 (pandas ``.dt.minute``).
    #[getter]
    fn minute(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_field_funded(DatetimeField::Minute, &Tz::DATETIME_COLUMN, b))
    }
    /// Second, 0..=59 (pandas ``.dt.second``).
    #[getter]
    fn second(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_field_funded(DatetimeField::Second, &Tz::DATETIME_COLUMN, b))
    }
    /// Microsecond component, 0..=999_999 (pandas ``.dt.microsecond``).
    #[getter]
    fn microsecond(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_field_funded(DatetimeField::Microsecond, &Tz::DATETIME_COLUMN, b))
    }
    /// Nanosecond component, 0..=999 (pandas ``.dt.nanosecond``).
    #[getter]
    fn nanosecond(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_field_funded(DatetimeField::Nanosecond, &Tz::DATETIME_COLUMN, b))
    }
    /// Day of week, Monday=0 .. Sunday=6 (pandas ``.dt.dayofweek``).
    #[getter]
    fn dayofweek(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_field_funded(DatetimeField::Weekday, &Tz::DATETIME_COLUMN, b))
    }
    /// Alias of ``dayofweek`` (pandas keeps both spellings).
    #[getter]
    fn day_of_week(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_field_funded(DatetimeField::Weekday, &Tz::DATETIME_COLUMN, b))
    }
    /// Alias of ``dayofweek`` (a property here, like pandas ``.dt.weekday``).
    #[getter]
    fn weekday(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_field_funded(DatetimeField::Weekday, &Tz::DATETIME_COLUMN, b))
    }
    /// Ordinal day of the year, 1..=366 (pandas ``.dt.dayofyear``).
    #[getter]
    fn dayofyear(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_field_funded(DatetimeField::DayOfYear, &Tz::DATETIME_COLUMN, b))
    }
    /// Alias of ``dayofyear``.
    #[getter]
    fn day_of_year(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_field_funded(DatetimeField::DayOfYear, &Tz::DATETIME_COLUMN, b))
    }
    /// Quarter of the year, 1..=4 (pandas ``.dt.quarter``).
    #[getter]
    fn quarter(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_field_funded(DatetimeField::Quarter, &Tz::DATETIME_COLUMN, b))
    }
    /// Days in the element's month, 28..=31 (pandas ``.dt.days_in_month``).
    #[getter]
    fn days_in_month(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_field_funded(DatetimeField::DaysInMonth, &Tz::DATETIME_COLUMN, b))
    }
    /// Alias of ``days_in_month``.
    #[getter]
    fn daysinmonth(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_field_funded(DatetimeField::DaysInMonth, &Tz::DATETIME_COLUMN, b))
    }

    /// Whether the element is the first day of its month (pandas
    /// ``.dt.is_month_start``); bool, preserves NA.
    #[getter]
    fn is_month_start(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_predicate_funded(DatetimePredicate::IsMonthStart, &Tz::DATETIME_COLUMN, b))
    }
    /// Whether the element is the last day of its month.
    #[getter]
    fn is_month_end(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_predicate_funded(DatetimePredicate::IsMonthEnd, &Tz::DATETIME_COLUMN, b))
    }
    /// Whether the element is the first day of its quarter.
    #[getter]
    fn is_quarter_start(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_predicate_funded(DatetimePredicate::IsQuarterStart, &Tz::DATETIME_COLUMN, b))
    }
    /// Whether the element is the last day of its quarter.
    #[getter]
    fn is_quarter_end(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_predicate_funded(DatetimePredicate::IsQuarterEnd, &Tz::DATETIME_COLUMN, b))
    }
    /// Whether the element is January 1st.
    #[getter]
    fn is_year_start(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_predicate_funded(DatetimePredicate::IsYearStart, &Tz::DATETIME_COLUMN, b))
    }
    /// Whether the element is December 31st.
    #[getter]
    fn is_year_end(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_predicate_funded(DatetimePredicate::IsYearEnd, &Tz::DATETIME_COLUMN, b))
    }
    /// Whether the element's year is a leap year.
    #[getter]
    fn is_leap_year(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_predicate_funded(DatetimePredicate::IsLeapYear, &Tz::DATETIME_COLUMN, b))
    }

    /// The English day name per element, e.g. ``"Monday"`` (pandas
    /// ``.dt.day_name()``); str, preserves NA.
    fn day_name(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_name_funded(DatetimeName::Day, &Tz::DATETIME_COLUMN, b))
    }
    /// The English month name per element, e.g. ``"June"``.
    fn month_name(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_name_funded(DatetimeName::Month, &Tz::DATETIME_COLUMN, b))
    }
    /// Format each element with a ``strftime`` pattern (pandas
    /// ``.dt.strftime``); str, preserves NA.
    fn strftime(&self, py: Python<'_>, fmt: &str) -> PyResult<PySeries> {
        self.map(py, |c, b| c.dt_strftime_funded(fmt, &Tz::DATETIME_COLUMN, b))
    }

    /// Midnight of each element's day (pandas ``.dt.normalize()``); datetime,
    /// NA stays NA.
    fn normalize(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map(py, |c, b| {
            c.dt_round_funded(Rounding::Floor, datetime::NS_PER_DAY, &Tz::DATETIME_COLUMN, b)
        })
    }
    /// Floor each element to a frequency boundary (``'D' 'h' '15min' …``,
    /// pandas ``.dt.floor``).
    fn floor(&self, py: Python<'_>, freq: &str) -> PyResult<PySeries> {
        let step_ns = datetime::parse_freq_ns(freq).map_err(pyerr)?;
        self.map(py, |c, b| c.dt_round_funded(Rounding::Floor, step_ns, &Tz::DATETIME_COLUMN, b))
    }
    /// Ceil each element to a frequency boundary (see ``floor``).
    fn ceil(&self, py: Python<'_>, freq: &str) -> PyResult<PySeries> {
        let step_ns = datetime::parse_freq_ns(freq).map_err(pyerr)?;
        self.map(py, |c, b| c.dt_round_funded(Rounding::Ceil, step_ns, &Tz::DATETIME_COLUMN, b))
    }
    /// Round each element to the nearest frequency boundary, ties to even
    /// (pandas ``.dt.round``).
    fn round(&self, py: Python<'_>, freq: &str) -> PyResult<PySeries> {
        let step_ns = datetime::parse_freq_ns(freq).map_err(pyerr)?;
        self.map(py, |c, b| c.dt_round_funded(Rounding::HalfEven, step_ns, &Tz::DATETIME_COLUMN, b))
    }

    /// The ISO calendar as a DataFrame with ``year`` / ``week`` / ``day``
    /// columns (pandas ``.dt.isocalendar()``); int64 columns, an NA row is NA
    /// across all three.
    fn isocalendar(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
        let series = self.column(py)?;
        let inner = &series.inner;
        let budget = crate::try_tracked()?;
        let df = py.detach(|| inner.dt_isocalendar_funded(&budget)).map_err(pyerr)?;
        PyDataFrame::plain_in(df, &budget)
    }

    /// The column-level timezone — always ``'UTC'``: a datetime column holds UTC
    /// instants and stores no zone of its own (a display zone lives on the index).
    #[getter]
    fn tz(&self) -> String {
        Tz::DATETIME_COLUMN.name()
    }
    /// The storage unit — always ``'ns'`` (like pandas ``.dt.unit``).
    #[getter]
    fn unit(&self) -> &'static str {
        "ns"
    }
}

/// Ingest a datetime column while retaining the validity of the source cells.
pub(crate) fn convert_to_datetime(
    obj: &Bound<'_, PyAny>,
    unit: &str,
    format: Option<&str>,
    errors: &str,
    nan_to_na: Option<bool>,
) -> PyResult<PySeries> {
    use crate::frame_budget::{materialize_plans_in, FrameBudget};
    use volas_core::{CastTarget, DatetimeParseErrors, FloatNaNMode, Index, IndexKind};

    let errors = match errors {
        "raise" => DatetimeParseErrors::Raise,
        "coerce" => DatetimeParseErrors::Coerce,
        _ => return Err(crate::errors::val_err(format!(
            "errors must be 'raise' or 'coerce', got {errors:?}"
        ))),
    };
    let unit = datetime::EpochUnit::parse(unit).map_err(pyerr)?;
    let mode = crate::reduction::nan_mode(nan_to_na);
    let target = CastTarget::Ingest {
        unit,
        format,
        tz: &Tz::DATETIME_COLUMN,
        errors,
        nan_to_na: mode.unwrap_or(FloatNaNMode::Preserve),
    };
    let mut budget = crate::try_tracked()?;
    let (input, name, index) = if let Some(source) = crate::convert::borrowed::<PySeries>(obj)? {
        (
            source.inner.data().clone(),
            source.inner.name().map(str::to_owned),
            source.inner.index().clone(),
        )
    } else {
        let (plans, labels) =
            FrameBudget::plan_in(std::slice::from_ref(obj), None, Some(target), &[], mode, &mut budget)?;
        let (columns, _) = materialize_plans_in(plans, labels, Some(target), &[], &mut budget)?;
        let (mut cols, cols_hold) = columns.into_parts();
        let input = cols.pop().expect("one datetime input");
        drop(cols);
        drop(cols_hold);
        let rows = input.len();
        let index = Index::new(None, IndexKind::Range { start: 0, len: rows }).map_err(pyerr)?;
        (input, None, SharedIndex::try_new_funded(index).map_err(pyerr)?)
    };
    let output = obj.py().detach(|| input.astype_funded(target, &budget)).map_err(pyerr)?;
    Ok(PySeries { inner: Series::new(name, output, index).map_err(pyerr)? })
}
