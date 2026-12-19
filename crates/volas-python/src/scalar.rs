//! Scalar Python types: `volas.Timestamp`, the `volas.NA` singleton, and its type.


use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyDict;
use volas_core::datetime::{Civil, Rounding};
use volas_core::{
    datetime, Index,
    IndexKind, Label, Tz,
};

use crate::coerce::numpy_time_value;
use crate::errors::pyerr;

mod compare;

/// `volas.NA` is the singleton returned for missing cells of every dtype.
#[pyclass(frozen, name = "NAType", module = "volas_rs")]
pub(crate) struct NaType;

#[pymethods]
impl NaType {
    fn __repr__(&self) -> &'static str {
        "<NA>"
    }
    /// `pickle` / `copy` support: `NA` is the one object `volas_rs.NA` names, so it
    /// reduces to that name — and `pickle`, `copy.copy` and `copy.deepcopy` all give
    /// back the singleton itself (a container holding it stays copyable).
    fn __reduce__(&self) -> &'static str {
        "NA"
    }
    // pandas' NA raises on truthiness; mirror it so `if s[i]:` can't silently
    // treat a missing value as False.
    fn __bool__(&self) -> PyResult<bool> {
        Err(crate::errors::type_err(
            "boolean value of volas.NA is ambiguous",
        ))
    }
}

pub(crate) static NA_SINGLETON: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static NUMPY_MODULE: PyOnceLock<Py<PyModule>> = PyOnceLock::new();
static DATETIME_MODULE: PyOnceLock<Py<PyModule>> = PyOnceLock::new();

pub(crate) fn numpy_module<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyModule>> {
    let module = NUMPY_MODULE.get_or_try_init(py, || Ok::<_, PyErr>(py.import("numpy")?.unbind()))?;
    Ok(module.bind(py).clone())
}

pub(crate) fn datetime_module<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyModule>> {
    let module = DATETIME_MODULE.get_or_try_init(py, || Ok::<_, PyErr>(py.import("datetime")?.unbind()))?;
    Ok(module.bind(py).clone())
}

/// The cached `volas.NA` singleton object.
pub(crate) fn na(py: Python<'_>) -> Py<PyAny> {
    NA_SINGLETON.get(py).expect("NA initialized with the module").clone_ref(py)
}

/// A timedelta operand as nanoseconds: an `np.timedelta64` in any unit (scaled
/// exactly by the core unit owner — its `NaT`, a calendar unit, or a duration past
/// the i64 range raise), a `datetime.timedelta` (a `pd.Timedelta` included, to its
/// nanosecond) or a raw integer nanosecond count — never a bool (`True` is not
/// "1 ns"). Any other operand is a `TypeError`. Backs `Timestamp` `+` / `-`
/// arithmetic.
fn delta_ns(delta: &Bound<'_, PyAny>) -> PyResult<i64> {
    let unsupported = || {
        crate::errors::type_err(
            "a Timestamp operand must be an np.timedelta64, a datetime.timedelta or an integer ns count",
        )
    };
    // a masked NumPy scalar is no duration: its hidden value is never read as one
    if crate::convert::is_bool_scalar(delta) || crate::coerce::is_masked_numpy_scalar(delta)? {
        return Err(unsupported());
    }
    if let Some(integer) = crate::convert::index_integer(delta)? {
        return <i64 as crate::convert::IntegerArgument>::from_py_int(&integer);
    }
    if is_python_timedelta(delta) {
        return timedelta_ns(delta);
    }
    let (unit, count, raw) = numpy_time_value(delta, "m").ok_or_else(unsupported)??;
    datetime::timedelta64_to_ns(raw, &unit, count).map_err(pyerr)
}

pub(crate) fn is_python_timedelta(value: &Bound<'_, PyAny>) -> bool {
    value.is_instance_of::<pyo3::types::PyDelta>()
}

pub(crate) fn is_python_date(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(value.is_instance_of::<pyo3::types::PyDate>() && !is_pandas_nat(value)?)
}

/// Extract the exact nanosecond count of a `datetime.timedelta` (plus the
/// `nanoseconds` a `pd.Timedelta` carries) via `volas_core::datetime::duration_parts_to_ns`.
/// Returns `Ok(None)` if `delta` is not a `datetime.timedelta` instance.
pub(crate) fn py_delta_parts_ns(delta: &Bound<'_, PyAny>) -> PyResult<Option<i128>> {
    if !is_python_timedelta(delta) {
        return Ok(None);
    }
    let field = |name: &str| -> PyResult<i128> {
        let attr = delta.getattr(name)?;
        let int = crate::convert::integer_argument(&attr, name)?;
        int.extract::<i128>().map_err(|_| {
            crate::pyerr(volas_core::VolasError::Overflow(
                "the timedelta is outside the int64 nanosecond range".into(),
            ))
        })
    };
    let nanos = if delta.hasattr("nanoseconds")? { field("nanoseconds")? } else { 0 };
    let (days, seconds, micros) = (field("days")?, field("seconds")?, field("microseconds")?);
    datetime::duration_parts_to_ns(days, seconds, micros, nanos).map(Some).map_err(pyerr)
}

/// Extract exact UTC epoch nanoseconds from a `datetime.datetime` / `datetime.date`
/// (naive treated as UTC; aware shifted by its fixed UTC offset). Returns `Ok(None)`
/// if `obj` is not a `datetime.date` (or is `pd.NaT`).
pub(crate) fn py_date_utc_ns(obj: &Bound<'_, PyAny>) -> PyResult<Option<i128>> {
    if !is_python_date(obj)? {
        return Ok(None);
    }
    let (wall, offset) = datetime_wall_and_offset(obj)?;
    Ok(Some(datetime::offset_wall_ns(&wall, offset.unwrap_or(0))))
}

/// A `datetime.timedelta` as nanoseconds, exactly, from its normalized components
/// (plus the `nanoseconds` a `pd.Timedelta` carries); a duration past the i64
/// nanosecond range is an `OutOfBoundsError`.
fn timedelta_ns(delta: &Bound<'_, PyAny>) -> PyResult<i64> {
    let ns = py_delta_parts_ns(delta)?.expect("caller checked PyDelta");
    i64::try_from(ns).map_err(|_| {
        crate::pyerr(volas_core::VolasError::Overflow(
            "the timedelta is outside the int64 nanosecond range".into(),
        ))
    })
}

/// ``volas.Timestamp(value, tz=None)`` — a typed datetime scalar, either
/// tz-naive (unanchored wall clock, ``tz is None``) or tz-aware (an absolute
/// instant with its display timezone).
///
/// Use an aware Timestamp for precise / cross-tz ``.loc`` / ``.loc[a:b]`` /
/// ``.at`` lookups: a Timestamp built in one zone matches the right row of a
/// frame displayed in another, because both compare on the UTC axis. (A bare
/// string label is instead interpreted in the index's own tz.)
///
/// Args:
///     value (str | int | datetime | Timestamp): a datetime string (e.g.
///         ``'2021-01-04 09:30'``), epoch nanoseconds, ``datetime``, or
///         ``Timestamp``. A naive string is interpreted in ``tz``.
///     tz (str | tzinfo, optional): the zone the value is given in — a fixed
///         offset (``'+08:00'``), ``'UTC'``, an exact-case canonical IANA key
///         (``'America/New_York'``), a ``zoneinfo.ZoneInfo``, or a ``tzinfo``.
///         When omitted, an input carrying a zone keeps it and a naive input
///         stays naive (``tz is None``); pass ``tz='UTC'`` for UTC.
///
/// Raises:
///     ValueError: text that is not a datetime, or a wall clock ``tz`` skips (a
///         DST gap) or repeats (a DST fold) — the message names which, and the zone
///         (as pandas). The same text used as a row label is a missing label
///         (``KeyError``, carrying that reason).
///     TypeError: a value of no timestamp type.
///     OverflowError: an instant outside the ``datetime64[ns]`` range.
///
/// Usage::
///
///     ts = volas.Timestamp('2021-01-04 09:30', tz='America/New_York')
///     df.at[ts, 'close']    # matches the right row across timezones
#[pyclass(name = "Timestamp", module = "volas_rs")]
pub struct PyTimestamp {
    /// UTC epoch-ns (the absolute instant).
    pub(crate) ns: i64,
    /// The zone `value` was specified in (for display).
    pub(crate) tz: Tz,
}

#[pymethods]
impl PyTimestamp {
    // Constructor — args & usage live in the class docstring (pyo3 does not
    // surface a `#[new]` doc comment to Python).
    #[new]
    #[pyo3(signature = (value, tz = None))]
    fn new(value: &Bound<'_, PyAny>, tz: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let tzv = match tz {
            Some(obj) => tz_from_py(obj)?,
            // A value that carries a zone keeps it: a Timestamp its own tz, an
            // aware datetime / pd.Timestamp its tzinfo, an offset-aware string its
            // offset — '... 09:00:00+08:00' stays a +08:00 instant.
            None => zone_of(value)?,
        };
        Ok(PyTimestamp {
            ns: parse_timestamp_arg(value, Some(&tzv))?,
            tz: tzv,
        })
    }

    /// The absolute instant as UTC epoch nanoseconds.
    #[getter]
    fn value(&self) -> i64 {
        self.ns
    }

    /// The timezone name (`"UTC"` / `"+08:00"` / IANA), or `None` if naive
    /// (unanchored) — UTC-anchored and naive are distinct states.
    #[getter]
    fn tz(&self) -> Option<String> {
        match &self.tz {
            Tz::Naive => None,
            other => Some(other.name()),
        }
    }

    /// The instant as a NumPy `datetime64[ns]` **scalar** (UTC) — a scalar class
    /// converts to a scalar, matching the stub and pandas `Timestamp.to_numpy()`.
    fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        numpy_module(py)?
            .getattr("datetime64")?
            .call1((self.ns, "ns"))
    }

    /// Calendar year in the timestamp's timezone (pandas `Timestamp.year`).
    #[getter]
    fn year(&self) -> i64 {
        self.civil().year()
    }
    /// Calendar month, 1..=12 (pandas `Timestamp.month`).
    #[getter]
    fn month(&self) -> i64 {
        self.civil().month()
    }
    /// Day of month, 1..=31 (pandas `Timestamp.day`).
    #[getter]
    fn day(&self) -> i64 {
        self.civil().day()
    }
    /// Hour, 0..=23 (pandas `Timestamp.hour`).
    #[getter]
    fn hour(&self) -> i64 {
        self.civil().hour()
    }
    /// Minute, 0..=59 (pandas `Timestamp.minute`).
    #[getter]
    fn minute(&self) -> i64 {
        self.civil().minute()
    }
    /// Second, 0..=59 (pandas `Timestamp.second`).
    #[getter]
    fn second(&self) -> i64 {
        self.civil().second()
    }
    /// Day of week with Monday=0 .. Sunday=6 (pandas `Timestamp.weekday()`).
    fn weekday(&self) -> i64 {
        self.civil().weekday()
    }
    /// Microsecond component, 0..=999_999 (pandas `Timestamp.microsecond`).
    #[getter]
    pub(crate) fn microsecond(&self) -> i64 {
        self.ns.rem_euclid(datetime::NS_PER_SEC) / 1_000
    }
    /// Nanosecond component, 0..=999 (pandas `Timestamp.nanosecond`).
    #[getter]
    pub(crate) fn nanosecond(&self) -> i64 {
        self.ns.rem_euclid(1_000)
    }
    /// Quarter of the year, 1..=4 (pandas `Timestamp.quarter`).
    #[getter]
    fn quarter(&self) -> i64 {
        self.civil().quarter()
    }
    /// Day of week, Monday=0 (pandas `Timestamp.dayofweek`).
    #[getter]
    fn dayofweek(&self) -> i64 {
        self.weekday()
    }
    /// Alias of `dayofweek` (pandas keeps both spellings).
    #[getter]
    fn day_of_week(&self) -> i64 {
        self.weekday()
    }
    /// ISO weekday, Monday=1 .. Sunday=7 (stdlib `datetime.isoweekday()`).
    fn isoweekday(&self) -> i64 {
        self.weekday() + 1
    }
    /// Ordinal day of the year, 1..=366 (pandas `Timestamp.dayofyear`).
    #[getter]
    fn dayofyear(&self) -> i64 {
        self.civil().day_of_year()
    }
    /// Alias of `dayofyear`.
    #[getter]
    fn day_of_year(&self) -> i64 {
        self.dayofyear()
    }
    /// ISO week number, 1..=53 (pandas `Timestamp.week`).
    #[getter]
    fn week(&self) -> i64 {
        self.civil().iso_calendar().1
    }
    /// Alias of `week`.
    #[getter]
    fn weekofyear(&self) -> i64 {
        self.week()
    }
    /// The ISO calendar triple `(iso_year, iso_week, iso_weekday)` (stdlib / pandas `isocalendar()`).
    fn isocalendar(&self) -> (i64, i64, i64) {
        let (y, w, d) = datetime::isocalendar_ns(self.ns, &self.tz);
        (i64::from(y), i64::from(w), i64::from(d))
    }
    /// Days in the timestamp's month, 28..=31 (pandas `Timestamp.days_in_month`).
    #[getter]
    fn days_in_month(&self) -> i64 {
        self.civil().days_in_month()
    }
    /// Alias of `days_in_month`.
    #[getter]
    fn daysinmonth(&self) -> i64 {
        self.days_in_month()
    }
    /// Whether this is the first day of its month (pandas `is_month_start`).
    #[getter]
    fn is_month_start(&self) -> bool {
        self.civil().is_month_start()
    }
    /// Whether this is the last day of its month (pandas `is_month_end`).
    #[getter]
    fn is_month_end(&self) -> bool {
        self.civil().is_month_end()
    }
    /// Whether this is the first day of its quarter (pandas `is_quarter_start`).
    #[getter]
    fn is_quarter_start(&self) -> bool {
        self.civil().is_quarter_start()
    }
    /// Whether this is the last day of its quarter (pandas `is_quarter_end`).
    #[getter]
    fn is_quarter_end(&self) -> bool {
        self.civil().is_quarter_end()
    }
    /// Whether this is January 1st (pandas `is_year_start`).
    #[getter]
    fn is_year_start(&self) -> bool {
        self.civil().is_year_start()
    }
    /// Whether this is December 31st (pandas `is_year_end`).
    #[getter]
    fn is_year_end(&self) -> bool {
        self.civil().is_year_end()
    }
    /// Whether the timestamp's year is a leap year (pandas `is_leap_year`).
    #[getter]
    fn is_leap_year(&self) -> bool {
        self.civil().is_leap_year()
    }
    /// The English day name, e.g. `"Monday"` (pandas `day_name()`).
    fn day_name(&self) -> &'static str {
        datetime::day_name_ns(self.ns, &self.tz)
    }
    /// The English month name, e.g. `"June"` (pandas `month_name()`).
    fn month_name(&self) -> &'static str {
        datetime::month_name_ns(self.ns, &self.tz)
    }

    /// The wall-clock calendar date as a python `datetime.date` (pandas `date()`).
    fn date<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let c = self.civil();
        datetime_module(py)?.getattr("date")?.call1((c.year(), c.month(), c.day()))
    }
    /// The wall-clock time-of-day as a Python `datetime.time`, with its fold.
    fn time<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.to_pydatetime(py)?.call_method0("time")
    }
    /// A new Timestamp with the given wall-clock components replaced (pandas
    /// `replace`); unspecified components and the zone are kept. A repeated
    /// destination wall clock uses this Timestamp's fold.
    #[pyo3(signature = (year = None, month = None, day = None, hour = None, minute = None, second = None))]
    fn replace(
        &self,
        #[pyo3(from_py_with = crate::convert::extract_optional_integer)] year: Option<i64>,
        #[pyo3(from_py_with = crate::convert::extract_optional_integer)] month: Option<i64>,
        #[pyo3(from_py_with = crate::convert::extract_optional_integer)] day: Option<i64>,
        #[pyo3(from_py_with = crate::convert::extract_optional_integer)] hour: Option<i64>,
        #[pyo3(from_py_with = crate::convert::extract_optional_integer)] minute: Option<i64>,
        #[pyo3(from_py_with = crate::convert::extract_optional_integer)] second: Option<i64>,
    ) -> PyResult<Self> {
        let fields = [year, month, day, hour, minute, second];
        let ns = self.tz.replace_civil(self.ns, fields).map_err(pyerr)?;
        Ok(PyTimestamp { ns, tz: self.tz.clone() })
    }

    /// Floor to a frequency boundary in the timestamp's wall-clock:
    /// `'D' 'h' 'min' 's' 'ms' 'us' 'ns'` with an optional multiple (`'15min'`).
    /// A boundary skipped or repeated in the timestamp's zone raises `ValueError`.
    pub(crate) fn floor(&self, freq: &str) -> PyResult<Self> {
        self.rounded(datetime::parse_freq_ns(freq).map_err(pyerr)?, Rounding::Floor)
    }
    /// Ceil to a frequency boundary (see `floor`).
    pub(crate) fn ceil(&self, freq: &str) -> PyResult<Self> {
        self.rounded(datetime::parse_freq_ns(freq).map_err(pyerr)?, Rounding::Ceil)
    }
    /// Round to the nearest frequency boundary (see `floor`), ties to even.
    pub(crate) fn round(&self, freq: &str) -> PyResult<Self> {
        self.rounded(datetime::parse_freq_ns(freq).map_err(pyerr)?, Rounding::HalfEven)
    }
    /// Midnight of the timestamp's wall-clock day (see `floor`).
    pub(crate) fn normalize(&self) -> PyResult<Self> {
        self.floor("D")
    }

    /// Anchor a NAIVE timestamp's wall-clock in `tz` (pandas `tz_localize`): the
    /// wall-clock is kept, the instant moves. An already-aware timestamp errors —
    /// use `tz_convert`.
    fn tz_localize(&self, tz: &Bound<'_, PyAny>) -> PyResult<Self> {
        if self.tz.is_aware() {
            return Err(crate::errors::type_err(format!(
                "Timestamp is already tz-aware ({}); use tz_convert",
                self.tz.name()
            )));
        }
        let tzv = tz_from_py(tz)?;
        let ns = tzv.localize_from(self.ns, &self.tz).map_err(pyerr)?;
        Ok(PyTimestamp { ns, tz: tzv })
    }
    /// Restate an AWARE timestamp in another zone (pandas `tz_convert`): the
    /// instant is kept, only the wall-clock presentation moves. A naive
    /// timestamp errors — anchor it with `tz_localize` first.
    fn tz_convert(&self, tz: &Bound<'_, PyAny>) -> PyResult<Self> {
        if !self.tz.is_aware() {
            return Err(crate::errors::type_err(
                "cannot tz_convert a tz-naive Timestamp; use tz_localize to anchor it first",
            ));
        }
        Ok(PyTimestamp { ns: self.ns, tz: tz_from_py(tz)? })
    }
    /// stdlib-datetime spelling of `tz_convert`.
    fn astimezone(&self, tz: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.tz_convert(tz)
    }
    /// The UTC offset as a `datetime.timedelta`, or `None` if naive (stdlib).
    fn utcoffset<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        if !self.tz.is_aware() {
            return Ok(None);
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("seconds", self.tz.offset_secs_at(self.ns))?;
        Ok(Some(datetime_module(py)?.getattr("timedelta")?.call((), Some(&kwargs))?))
    }
    /// The zone name (`"UTC"` / `"+08:00"` / IANA), or `None` if naive (stdlib).
    fn tzname(&self) -> Option<String> {
        self.tz.is_aware().then(|| self.tz.name())
    }
    /// The DST component of the offset as a `datetime.timedelta`, or `None` if
    /// naive (stdlib `dst()`).
    fn dst<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        if !self.tz.is_aware() {
            return Ok(None);
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("seconds", self.tz.dst_secs_at(self.ns))?;
        Ok(Some(datetime_module(py)?.getattr("timedelta")?.call((), Some(&kwargs))?))
    }
    /// The zone as a python `tzinfo` (`datetime.timezone` for UTC / fixed
    /// offsets, `zoneinfo.ZoneInfo` for IANA names), or `None` if naive.
    #[getter]
    fn tzinfo<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        crate::timezone::to_python(py, &self.tz)
    }

    /// POSIX epoch seconds as a float (stdlib / pandas `timestamp()`).
    fn timestamp(&self) -> f64 {
        self.ns as f64 / 1e9
    }
    /// The instant as `np.datetime64[ns]` (pandas `to_datetime64`; same as
    /// `to_numpy`).
    fn to_datetime64<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.to_numpy(py)
    }
    /// The ISO-8601 wall-clock string, with the offset suffix when aware
    /// (stdlib / pandas `isoformat()`).
    fn isoformat(&self) -> PyResult<String> {
        datetime::isoformat_ns(self.ns, &self.tz, 'T').map_err(pyerr)
    }
    /// The storage resolution, always `"ns"` (pandas `Timestamp.unit`).
    #[getter]
    fn unit(&self) -> &'static str {
        "ns"
    }
    /// volas Timestamps are ns-resolution only: `as_unit('ns')` is the identity,
    /// any other unit raises (no silent precision change).
    fn as_unit(&self, unit: &str) -> PyResult<Self> {
        if unit == "ns" {
            Ok(PyTimestamp { ns: self.ns, tz: self.tz.clone() })
        } else {
            Err(crate::errors::val_err(
                "volas Timestamps are ns-resolution; only as_unit('ns') is supported",
            ))
        }
    }
    /// The current instant (pandas `Timestamp.now(tz=None)`): naive UTC
    /// wall-clock by default, or anchored in `tz`.
    #[staticmethod]
    #[pyo3(signature = (tz = None))]
    fn now(tz: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| crate::errors::val_err(e.to_string()))?
            .as_nanos() as i64;
        let tzv = match tz {
            Some(obj) => tz_from_py(obj)?,
            None => Tz::Naive,
        };
        Ok(PyTimestamp { ns, tz: tzv })
    }
    /// Alias of `now` (pandas `Timestamp.today`).
    #[staticmethod]
    #[pyo3(signature = (tz = None))]
    fn today(tz: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        Self::now(tz)
    }

    /// Format the wall-clock time with a `strftime` format string (pandas
    /// `Timestamp.strftime`). Raises `ValueError` on an invalid format.
    fn strftime(&self, fmt: &str) -> PyResult<String> {
        datetime::strftime(self.ns, &self.tz, fmt).map_err(pyerr)
    }

    /// As a Python `datetime.datetime` at microsecond precision (`datetime`'s
    /// maximum; sub-µs ns are truncated): naive for a naive Timestamp, else aware
    /// with this Timestamp's `tzinfo` — the same instant, `fold` set on a
    /// DST-repeated wall clock.
    fn to_pydatetime<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self.tzinfo(py)? {
            None => self.epoch_offset(py, None),
            Some(zone) => self.utc_datetime(py)?.call_method1("astimezone", (zone,)),
        }
    }

    /// `ts + delta` where `delta` is an `np.timedelta64`, a `datetime.timedelta`
    /// (a `pd.Timedelta` included) or an integer count of nanoseconds, yielding a
    /// Timestamp (pandas `Timestamp + Timedelta`); any other operand — a bool
    /// included — is unsupported (`TypeError`).
    /// Overflow raises — arithmetic is a constructor boundary, so a wrapped
    /// result can never resurrect the NaT sentinel or a bogus 1677/2262 instant.
    fn __add__(&self, delta: &Bound<'_, PyAny>) -> PyResult<PyTimestamp> {
        let ns = datetime::shift(self.ns, delta_ns(delta)?).map_err(pyerr)?;
        Ok(PyTimestamp { ns, tz: self.tz.clone() })
    }

    /// `delta + ts`: addition commutes, so `timedelta(hours=1) + ts` is `ts + ...`.
    fn __radd__(&self, delta: &Bound<'_, PyAny>) -> PyResult<PyTimestamp> {
        self.__add__(delta)
    }

    /// `ts - other`: another Timestamp gives the `np.timedelta64` difference (a
    /// tz-naive and a tz-aware one have none: `TypeError`, as they cannot be
    /// ordered either); a timedelta as `__add__` takes it gives a shifted
    /// Timestamp. Both are checked like `__add__` — a difference that exceeds the
    /// i64 ns range (or lands on the NaT sentinel) raises instead of wrapping.
    fn __sub__<'py>(&self, py: Python<'py>, other: &Bound<'py, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(o) = other.extract::<PyRef<PyTimestamp>>() {
            if o.tz.is_aware() != self.tz.is_aware() {
                return Err(crate::errors::type_err(
                    "Cannot subtract tz-naive and tz-aware timestamps",
                ));
            }
            // a difference past the i64 range, or one on the NaT sentinel, raises
            let delta = datetime::instant(self.ns.checked_sub(o.ns)).map_err(pyerr)?;
            return Ok(numpy_module(py)?
                .getattr("timedelta64")?
                .call1((delta, "ns"))?
                .into_any()
                .unbind());
        }
        let delta = delta_ns(other)?;
        let ns = datetime::instant(self.ns.checked_sub(delta)).map_err(pyerr)?;
        Ok(Py::new(py, PyTimestamp { ns, tz: self.tz.clone() })?.into_any())
    }

    fn __repr__(&self) -> String {
        let stamp = datetime::format_timestamp(self.ns, &self.tz, true);
        match &self.tz {
            Tz::Naive => format!("Timestamp('{stamp}')"),
            other => format!("Timestamp('{stamp}', tz='{}')", other.name()),
        }
    }

    /// The wall-clock string, with its UTC offset when timezone-aware.
    fn __str__(&self) -> String {
        datetime::format_timestamp(self.ns, &self.tz, false)
    }

    /// Compare with another instant (a Timestamp, a `datetime` / `pd.Timestamp` or
    /// an `np.datetime64`). A naive and an aware instant are never equal and cannot
    /// be ordered (`TypeError`), as in pandas. Anything else — a string, an integer
    /// (an epoch included), `None`, a plain `date`, `NaT`, … — is not an instant:
    /// `==` is False, `!=` True and ordering raises `TypeError` (pandas' rule; it
    /// keeps `a == b` implying `hash(a) == hash(b)`). Parse text with `Timestamp(s)`.
    /// NumPy defers a comparison with a `datetime64` / array to this class
    /// instead of first turning its operand into an integer (pandas' value).
    #[classattr]
    fn __array_priority__() -> f64 {
        100.0
    }

    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: pyo3::basic::CompareOp,
    ) -> PyResult<Py<PyAny>> {
        use pyo3::basic::CompareOp::{Eq, Ne};
        // a NumPy array by NumPy's own type check — never by its `__class__`
        if let Ok(array) = other.cast::<numpy::PyUntypedArray>() {
            if crate::coerce::numpy_ma(other)?.is_some() {
                return Ok(py.NotImplemented()); // the masked array owns its mask
            }
            let np = numpy_module(py)?;
            return self.compare_array(py, &np, array, op);
        }
        let (order, aware) = if let Some((ns, aware)) = comparable_instant(other)? {
            (i128::from(self.ns).cmp(&ns), aware)
        } else if let Some(value) = crate::coerce::numpy_time_value(other, "M") {
            let (unit, count, raw) = value?;
            if raw == datetime::NAT {
                return Ok(py.NotImplemented());
            }
            let grid = datetime::Datetime64Comparison::new(self.ns, &unit, count).map_err(pyerr)?;
            (grid.compare(raw).expect("non-NaT count"), false)
        } else {
            return Ok(py.NotImplemented());
        };
        let answer = if aware == self.tz.is_aware() {
            match op {
                Eq | Ne if aware && order.is_eq() && self.ns.rem_euclid(1_000) == 0
                    && other.is_instance_of::<pyo3::types::PyDateTime>() => {
                    // Use the same UTC datetime for equality and hashing. Python
                    // rejects inter-zone equality when the operand's offset depends on fold.
                    self.utc_datetime(py)?.rich_compare(other, op)?.is_truthy()?
                }
                _ => op.matches(order),
            }
        } else {
            match op {
                Eq => false,
                Ne => true,
                _ => {
                    return Err(crate::errors::type_err(
                        "Cannot compare tz-naive and tz-aware timestamps",
                    ))
                }
            }
        };
        Ok(answer.into_pyobject(py)?.to_owned().into_any().unbind())
    }

    /// Consistent with `==`: a whole-microsecond instant hashes like the equal
    /// `datetime` (so `datetime in {Timestamp}` works); a sub-microsecond one by
    /// its nanosecond value — pandas' rule (an equal sub-microsecond
    /// `np.datetime64` hashes by NumPy's own rule, as it does against pandas).
    ///
    /// Aware instants use their UTC `datetime` for hashing and for equality with
    /// whole-microsecond aware datetimes, including Python's fold rule.
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        if self.ns.rem_euclid(1_000) != 0 {
            return self.ns.into_pyobject(py)?.hash();
        }
        match self.tz.is_aware() {
            true => self.utc_datetime(py)?.hash(),
            false => self.to_pydatetime(py)?.hash(),
        }
    }
}

mod parse;
pub(crate) use parse::*;
