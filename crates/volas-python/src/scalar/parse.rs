use super::*;

/// The `(instant, is_aware)` of a comparison operand that is an instant — a
/// Timestamp or a `datetime.datetime` (incl. `pd.Timestamp`). NumPy instants
/// compare on their own unit grid in `__richcmp__`.
pub(super) fn comparable_instant(other: &Bound<'_, PyAny>) -> PyResult<Option<(i128, bool)>> {
    if let Ok(t) = other.extract::<PyRef<PyTimestamp>>() {
        return Ok(Some((i128::from(t.ns), t.tz.is_aware())));
    }
    if other.is_instance_of::<pyo3::types::PyDateTime>() {
        if is_pandas_nat(other)? {
            return Ok(None);
        }
        let offset = other.call_method0("utcoffset")?;
        let wall = datetime_wall(other)?;
        let (ns, aware) = if offset.is_none() {
            (wall.epoch_nanoseconds(), false)
        } else {
            (datetime::offset_wall_ns_exact(&wall, offset_ns(&offset)?), true)
        };
        return Ok(Some((ns, aware)));
    }
    Ok(None)
}

/// The zone a constructor value carries: a Timestamp's tz, the canonical key
/// rules of an aware datetime's keyed tzinfo (its fixed offset when unkeyed),
/// an offset-aware string's offset; [`Tz::Naive`] otherwise.
pub(crate) fn zone_of(value: &Bound<'_, PyAny>) -> PyResult<Tz> {
    if let Ok(t) = value.extract::<PyRef<PyTimestamp>>() {
        return Ok(t.tz.clone());
    }
    if value.is_instance_of::<pyo3::types::PyDateTime>() {
        if is_pandas_nat(value)? {
            return Ok(Tz::Naive); // the instant parser reports the missing value
        }
        let offset = value.call_method0("utcoffset")?;
        if offset.is_none() {
            return Ok(Tz::Naive);
        }
        let tzinfo = value.getattr("tzinfo")?;
        for name in ["key", "zone"] {
            if let Some(key) = tzinfo.getattr_opt(name)? {
                if key.extract::<String>().is_ok() {
                    return tz_from_py(&tzinfo);
                }
            }
        }
        return Tz::fixed(offset_secs(&offset)?).map_err(pyerr);
    }
    Ok(match value.extract::<String>().ok().and_then(|s| datetime::offset_suffix_secs(&s)) {
        Some(off) => Tz::fixed(off).map_err(pyerr)?,
        None => Tz::Naive,
    })
}

/// CPython UTC offsets are timedeltas of less than a day in either direction.
pub(super) fn offset_ns(delta: &Bound<'_, PyAny>) -> PyResult<i64> {
    use pyo3::types::{PyDelta, PyDeltaAccess};
    let delta = delta.cast::<PyDelta>()?;
    datetime::utc_offset_ns(
        i128::from(delta.get_days()),
        i128::from(delta.get_seconds()),
        i128::from(delta.get_microseconds()),
    )
    .map_err(pyerr)
}

/// The stored timezone representation has whole-second precision.
pub(crate) fn offset_secs(delta: &Bound<'_, PyAny>) -> PyResult<i32> {
    offset_parts(delta)?.map_err(pyerr)
}

pub(super) fn offset_parts(delta: &Bound<'_, PyAny>) -> PyResult<volas_core::Result<i32>> {
    use pyo3::types::{PyDelta, PyDeltaAccess};
    let delta = delta.cast::<PyDelta>()?;
    Ok(datetime::utc_offset_secs(
        i128::from(delta.get_days()),
        i128::from(delta.get_seconds()),
        i128::from(delta.get_microseconds()),
    ))
}

/// Recognize pandas' missing datetime even though pandas is optional.
pub(crate) fn is_pandas_nat(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if value.get_type().name()?.to_str()? != "NaTType" {
        return Ok(false);
    }
    let modules = value.py().import("sys")?.getattr("modules")?.cast_into::<PyDict>()?;
    let nat = modules.get_item("pandas")?.map(|pandas| pandas.getattr("NaT")).transpose()?;
    Ok(nat.is_some_and(|nat| value.is(&nat)))
}

/// Read civil components exactly, including pandas' extra nanosecond fraction.
pub(super) fn datetime_wall(value: &Bound<'_, PyAny>) -> PyResult<Civil> {
    datetime_wall_parts(value)?.map_err(pyerr)
}

pub(super) fn datetime_wall_parts(value: &Bound<'_, PyAny>) -> PyResult<volas_core::Result<Civil>> {
    let field = |name: &str| -> PyResult<i64> {
        let attr = value.getattr(name)?;
        let int = crate::convert::integer_argument(&attr, name)?;
        crate::convert::try_py_int_i64(&int).ok_or_else(|| {
            pyerr(volas_core::VolasError::Overflow(format!(
                "datetime field {name} is outside the int64 range"
            )))
        })
    };
    let is_dt = value.is_instance_of::<pyo3::types::PyDateTime>();
    let time = |name: &str| if is_dt { field(name) } else { Ok(0) };
    let fields = [field("year")?, field("month")?, field("day")?, time("hour")?, time("minute")?, time("second")?];
    let micros = i128::from(time("microsecond")?);
    let extra = if value.hasattr("nanosecond")? { i128::from(field("nanosecond")?) } else { 0 };
    let [y, m, d, h, min, sec] = fields;
    Ok(u32::try_from(micros * 1_000 + extra).ok()
        .and_then(|ns| Civil::new(y, m, d, h, min, sec, ns))
        .ok_or_else(|| volas_core::VolasError::Value(format!("{fields:?} is not a valid wall clock"))))
}

/// Read a Python datetime/date and its own offset, if supplied.
pub(crate) fn datetime_wall_and_offset(value: &Bound<'_, PyAny>) -> PyResult<(Civil, Option<i32>)> {
    datetime_components(value)?.map_err(pyerr)
}

/// Python protocol failures are distinct from civil and offset representation failures.
pub(super) fn datetime_components(value: &Bound<'_, PyAny>) -> PyResult<volas_core::Result<(Civil, Option<i32>)>> {
    if is_pandas_nat(value)? {
        return Ok(Err(volas_core::VolasError::Value(
            "NaT is not a valid timestamp; a missing instant is volas.NA".into(),
        )));
    }
    let wall = match datetime_wall_parts(value)? {
        Ok(wall) => wall,
        Err(error) => return Ok(Err(error)),
    };
    if value.is_instance_of::<pyo3::types::PyDateTime>() {
        let offset = value.call_method0("utcoffset")?;
        if !offset.is_none() {
            return Ok(offset_parts(&offset)?.map(|seconds| (wall, Some(seconds))));
        }
    }
    Ok(Ok((wall, None)))
}

pub(crate) enum DatetimeFill {
    Native(i64),
    Object,
}

pub(crate) fn datetime_fill(fill: &Bound<'_, PyAny>) -> PyResult<DatetimeFill> {
    if let Some(ts) = crate::convert::borrowed::<PyTimestamp>(fill)? {
        return Ok(DatetimeFill::Native(ts.ns));
    }
    if is_pandas_nat(fill)? {
        return Ok(DatetimeFill::Native(datetime::NAT));
    }
    let instant = if fill.is_instance_of::<pyo3::types::PyDate>() {
        datetime_components(fill)?.and_then(|(wall, offset)| {
            datetime::offset_wall_instant(&wall, offset.unwrap_or(0))
        })
    } else if crate::array_like::dtype_kind(fill)? == Some(crate::array_like::NumpyKind::Instant) {
        let cell = crate::cell_scalar::CellScalar::of(fill)?;
        if cell.is_missing_symbol() {
            return Ok(DatetimeFill::Native(datetime::NAT));
        }
        let Some(value) = numpy_time_value(cell.value(), "M") else {
            return Ok(DatetimeFill::Object);
        };
        let (unit, count, raw) = value?;
        datetime::datetime64_to_ns(raw, &unit, count)
    } else {
        return Ok(DatetimeFill::Object);
    };
    Ok(match instant {
        Ok(ns) => DatetimeFill::Native(ns),
        Err(_) => DatetimeFill::Object,
    })
}

/// Parse a Python timestamp argument (Timestamp, string, datetime/date, epoch-ns
/// integer, or numpy datetime64 scalar) to UTC ns, interpreting naive wall clocks
/// in `tz` (defaulting to [`Tz::Naive`]).
pub(crate) fn parse_timestamp_arg<'py>(
    obj: &Bound<'py, PyAny>,
    tz: Option<&Tz>,
) -> PyResult<i64> {
    crate::convert::parse_timestamp_value(obj, tz.unwrap_or(&Tz::Naive))
}

/// Parse a Python timestamp (datetime string or epoch-ns integer) to UTC ns,
/// interpreting a naive string's wall-clock as-is (zero offset).
pub(crate) fn parse_ts(key: &Bound<'_, PyAny>) -> PyResult<i64> {
    parse_timestamp_arg(key, None)
}

/// Resolve a Python `tz=` argument: a string spec (IANA / `"+08:00"` / `"UTC"`),
/// a `zoneinfo.ZoneInfo` (its IANA key), or any `tzinfo` object (its fixed UTC
/// offset). An empty string is rejected by `Tz::parse`.
pub(crate) fn tz_from_py(obj: &Bound<'_, PyAny>) -> PyResult<Tz> {
    if let Ok(s) = obj.extract::<String>() {
        return crate::timezone::parse(obj.py(), &s);
    }
    // zoneinfo.ZoneInfo carries its IANA name in `.key` (pytz in `.zone`).
    for attr in ["key", "zone"] {
        if let Some(value) = obj.getattr_opt(attr)? {
            if let Ok(key) = value.extract::<String>() {
                return crate::timezone::from_object(obj, &key);
            }
        }
    }
    // any datetime.tzinfo: take its UTC offset (fixed-offset zones), exactly.
    if let Some(utcoffset) = obj.getattr_opt("utcoffset")? {
        let off = utcoffset.call1((obj.py().None(),))?;
        if !off.is_none() {
            return Tz::fixed(offset_secs(&off)?).map_err(pyerr);
        }
    }
    Err(crate::errors::type_err(
        "tz must be a timezone string (IANA name, '+08:00', 'UTC'), a zoneinfo.ZoneInfo, or a tzinfo",
    ))
}

/// A label the index cannot carry, or an error raised while converting the key.
pub(crate) enum LabelError<'py> {
    Missing(crate::array_like::DeferredError<'py>),
    Conversion(PyErr),
}

impl From<PyErr> for LabelError<'_> {
    fn from(error: PyErr) -> Self {
        Self::Conversion(error)
    }
}

impl<'py> From<LabelError<'py>> for crate::array_like::DeferredError<'py> {
    fn from(error: LabelError<'py>) -> Self {
        match error {
            LabelError::Missing(error) => error,
            LabelError::Conversion(error) => Self::Ready(error),
        }
    }
}

/// Parse a Python label to the [`Label`] kind expected by `index`: a string for
/// a string index, a parsed datetime (in the index's tz) for a datetime index, or
/// a numeric value equal to an `i64` (Python `int` excluding `bool`, Python `float`,
/// NumPy integer/float scalar, or unmasked 0-d integer/float array) for an integer
/// index. Labels match by value equality and never call `__index__` or `__float__`:
/// any key equal to no label of the index — including `__index__`-only objects,
/// bools, non-integral or non-finite floats, `Decimal`/`Fraction`/`complex`, text,
/// instants against integers, and numbers past int64 — is absent (`KeyError`).
pub(crate) fn parse_label<'py>(key: &Bound<'py, PyAny>, index: &Index) -> Result<Label, LabelError<'py>> {
    match index.kind() {
        IndexKind::Str(_) => key.extract::<String>().map(Label::Str).map_err(|_| {
            LabelError::Missing(crate::array_like::DeferredError::Ready(crate::errors::key_err(
                "label must be a string for a string index",
            )))
        }),
        IndexKind::Datetime(_, tz) => crate::convert::parse_label_in_tz(key, tz).map(Label::I64),
        _ => {
            if crate::coerce::is_masked_numpy_scalar(key)? {
                return Err(LabelError::Conversion(crate::convert::masked_label_error()));
            }
            match crate::array_like::integer_index_label(key)?
                .and_then(crate::array_like::NumericLabel::exact_i64)
            {
                Some(label) => Ok(Label::I64(label)),
                None => Err(LabelError::Missing(crate::array_like::DeferredError::MissingLabel(
                    key.clone(),
                ))),
            }
        }
    }
}

impl PyTimestamp {
    /// The instant as a `datetime.datetime` at microsecond precision in UTC — aware.
    pub(super) fn utc_datetime<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let utc = datetime_module(py)?.getattr("timezone")?.getattr("utc")?;
        self.epoch_offset(py, Some(utc))
    }

    /// The Unix epoch in `zone` (naive for `None`) plus this instant's whole
    /// microseconds: a naive one's wall clock, an aware one's UTC instant.
    pub(super) fn epoch_offset<'py>(&self, py: Python<'py>, zone: Option<Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
        let dt = datetime_module(py)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("microseconds", self.ns.div_euclid(1_000))?;
        let delta = dt.getattr("timedelta")?.call((), Some(&kwargs))?;
        let epoch = dt.getattr("datetime")?.call1((1970, 1, 1, 0, 0, 0, 0, zone))?;
        epoch.call_method1("__add__", (delta,))
    }

    pub(super) fn rounded(&self, unit_ns: i64, mode: Rounding) -> PyResult<Self> {
        let ns = datetime::round_wall(self.ns, &self.tz, unit_ns, mode).map_err(pyerr)?;
        Ok(PyTimestamp { ns, tz: self.tz.clone() })
    }

    /// The wall-clock calendar view of this instant in its zone — decomposed once
    /// per read; every calendar getter projects it.
    pub(crate) fn civil(&self) -> Civil {
        self.tz.civil(self.ns)
    }
}
