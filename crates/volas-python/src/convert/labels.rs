use super::*;

/// Render an index label at position `i` as a **typed** Python object: a
/// [`Timestamp`](PyTimestamp) for a DatetimeIndex (carrying the frame tz, so
/// `df.loc[row.name]` round-trips on the absolute instant), else the int / str
/// label. Display layers render the readable string form separately.
pub(crate) fn label_to_py(py: Python<'_>, index: &Index, i: usize) -> PyResult<Py<PyAny>> {
    Ok(match index.kind() {
        IndexKind::Datetime(v, tz) => {
            return Py::new(py, PyTimestamp { ns: v[i], tz: tz.clone() })
            .map(|v| v.into_any())
        }
        IndexKind::Int64(v) => v[i].into_pyobject(py).unwrap().into_any().unbind(),
        IndexKind::Range { start, .. } => (start + i as i64).into_pyobject(py).unwrap().into_any().unbind(),
        IndexKind::IntRange(_) => index.label_at(i).as_i64().unwrap().into_pyobject(py).unwrap().into_any().unbind(),
        IndexKind::Str(v) => crate::pyheap::text_object(py, v.get(i))?.unbind(),
    })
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
    if labels.cast::<PyUntypedArray>().is_ok_and(|array| NumpyKind::of_dtype(&array.dtype()) != NumpyKind::Object) {
        return Ok(None);
    }
    if let Some(tz) = labels.getattr_opt("tz")? {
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
    let raw = crate::array_like::dtype_kind(labels)?.is_some_and(|kind| kind != NumpyKind::Object);
    if raw {
        return Ok(None);
    }
    let mut seen: Option<Option<Tz>> = None;
    let mut inspect = |item: &Bound<'_, PyAny>| -> PyResult<()> {
        let scalar = CellScalar::of(item)?;
        if !scalar.is_instant() {
            return Ok(());
        }
        // a plain `date` is a day's wall clock: naive, as a naive `datetime` is;
        // raw NumPy datetime64 values carry no zone.
        let zone = match timestamp_zone(scalar.value())? {
            Zone::Aware(tz) => Some(tz),
            Zone::Naive => None,
            Zone::Unzoned => return Ok(()),
        };
        match &seen {
            None => seen = Some(zone),
            Some(first) if *first == zone => {}
            Some(first) => {
                return Err(crate::errors::val_err(match (first, zone) {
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
        Ok(())
    };
    let budget = crate::try_tracked()?;
    if let Some(snap) = crate::sequence::SequenceSnapshot::try_from_container_in(
        labels,
        "list",
        &budget,
    )? {
        for item in snap.as_slice() {
            inspect(item)?;
        }
        snap.check_source_unchanged()?;
        return Ok(seen.flatten());
    }
    let Ok(items) = crate::sequence::sequence_iter(labels) else {
        return Ok(None);
    };
    for item in items {
        inspect(&item?)?;
    }
    Ok(seen.flatten())
}

/// The one error for a masked NumPy scalar used as a timestamp or index label.
pub(crate) fn masked_label_error() -> PyErr {
    crate::errors::val_err(
        "a masked value is not a valid timestamp; a missing instant is volas.NA",
    )
}

/// Structured error for datetime slice bounds, distinguishing a non-timestamp
/// type from domain or Python errors without inspecting `PyErr` classes.
pub(crate) enum LabelBoundTsError {
    BadType,
    Other(PyErr),
}

pub(crate) fn parse_ts_for_slice_bound(
    key: &Bound<'_, PyAny>,
    tz: &Tz,
) -> Result<i64, LabelBoundTsError> {
    parse_ts_with(key, tz, TimestampUse::Label).map_err(|error| {
        if error.bad_type {
            LabelBoundTsError::BadType
        } else {
            LabelBoundTsError::Other(error.cause)
        }
    })
}

pub(super) struct TimestampError {
    cause: PyErr,
    invalid_wall: bool,
    bad_type: bool,
}

impl TimestampError {
    /// A text or civil clock can name no local instant. Keep that distinct
    /// from errors raised while extracting a key's Python fields.
    fn wall(error: volas_core::VolasError) -> Self {
        Self {
            invalid_wall: matches!(error, volas_core::VolasError::Value(_)),
            bad_type: false,
            cause: pyerr(error),
        }
    }

    fn bad_type(cause: PyErr) -> Self {
        Self { invalid_wall: false, bad_type: true, cause }
    }
}

impl From<PyErr> for TimestampError {
    fn from(cause: PyErr) -> Self {
        Self { cause, invalid_wall: false, bad_type: false }
    }
}

#[derive(Clone, Copy)]
pub(super) enum TimestampUse {
    Value,
    Label,
}

pub(crate) fn parse_timestamp_value(key: &Bound<'_, PyAny>, tz: &Tz) -> PyResult<i64> {
    parse_ts_with(key, tz, TimestampUse::Value).map_err(|error| error.cause)
}

pub(super) fn parse_ts_with(
    key: &Bound<'_, PyAny>,
    tz: &Tz,
    usage: TimestampUse,
) -> Result<i64, TimestampError> {
    // None is not a constructable instant: volas has no NaT scalar — a missing
    // instant is volas.NA. A clean ValueError, never a label
    // KeyError.
    if key.is_none() {
        return Err(crate::errors::val_err(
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
        if matches!(usage, TimestampUse::Value) {
            return datetime::parse_ns_in_tz(&s, tz).map_err(|err| pyerr(err).into());
        }
        // Text names no instant when it is not a datetime, lies between nanosecond grid
        // points, or names a wall clock `tz` skips (a DST gap) or repeats (a fold). A
        // row-label lookup turns these into a missing label ([`parse_label_in_tz`]).
        let instant = datetime::locate_ns_in_tz(&s, tz).map_err(TimestampError::wall)?;
        return instant.exact().ok_or_else(|| TimestampError {
            invalid_wall: true,
            bad_type: false,
            cause: pyerr(volas_core::VolasError::PrecisionLoss(
                "fractional seconds beyond nanosecond precision cannot match an exact datetime64[ns] label".into(),
            )),
        });
    }
    // A stdlib `datetime.datetime` / `datetime.date` — and their subclasses,
    // notably `pd.Timestamp` and `pd.NaT`: read from its components
    // (exact to the nanosecond, any second-precision offset) — an aware value at
    // its own offset, a naive one as a wall clock in `tz`. `pd.NaT` has no
    // components -> a clean ValueError, not a label KeyError.
    if key.is_instance_of::<pyo3::types::PyDate>() {
        let (wall, offset) = crate::scalar::datetime_wall_and_offset(key)?;
        return if let Some(offset) = offset {
            datetime::offset_wall_instant(&wall, offset).map_err(|err| pyerr(err).into())
        } else {
            tz.localize(wall).map_err(TimestampError::wall)
        };
    }
    if matches!(usage, TimestampUse::Value) && is_bool_scalar(key) {
        return Err(crate::errors::type_err(
            "cannot convert bool to Timestamp (a bool is not an epoch)",
        ).into());
    }
    // A masked NumPy scalar names no instant. Its hidden value is never read.
    if !key.is_exact_instance_of::<PyInt>() && crate::coerce::is_masked_numpy_scalar(key)? {
        return Err(masked_label_error().into());
    }
    let integer = match usage {
        TimestampUse::Value => index_integer(key)?,
        TimestampUse::Label => crate::array_like::label_integer(key)?,
    };
    if let Some(integer) = integer {
        return integer_epoch_ns(&integer).map_err(Into::into);
    }
    if let Some(value) = crate::coerce::numpy_time_value(key, "M") {
        let (unit, count, raw) = value?;
        if raw == datetime::NAT {
            return Err(crate::errors::val_err(
                "NaT (i64::MIN) is not a valid timestamp; a missing instant is volas.NA",
            ).into());
        }
        return datetime::datetime64_to_ns(raw, &unit, count).map_err(|err| pyerr(err).into());
    }
    let cause = match usage {
        TimestampUse::Label => not_a_timestamp(key)?,
        TimestampUse::Value => crate::errors::type_err(format!(
            "cannot convert {} to a timestamp: expected a datetime string, Timestamp, datetime, numpy.datetime64 or epoch-ns int",
            key.get_type().name()?,
        )),
    };
    Err(TimestampError::bad_type(cause))
}

/// The error for a value of no timestamp type.
pub(super) fn not_a_timestamp(key: &Bound<'_, PyAny>) -> PyResult<PyErr> {
    Ok(crate::errors::type_err(format!(
        "cannot convert {} to a timestamp: expected a datetime string, a datetime, an \
         integer (epoch ns) or a numpy datetime64",
        key.get_type().name()?
    )))
}

/// A row label of a datetime index in `tz`: the instant [`parse_ts_with`] builds,
/// except that a key which names no instant — unparseable text, a wall
/// clock in a DST gap / fold, or a value of no timestamp type — is a missing label: a
/// KeyError carrying the reason, as pandas' `.loc` raises KeyError for it. `None`, NaT
/// and an out-of-range instant keep their ValueError / OverflowError.
pub(crate) fn parse_label_in_tz<'py>(key: &Bound<'py, PyAny>, tz: &Tz) -> Result<i64, LabelError<'py>> {
    parse_ts_with(key, tz, TimestampUse::Label).map_err(|error| {
        let TimestampError { cause, invalid_wall, bad_type } = error;
        if invalid_wall || bad_type || cause.is_instance_of::<PyTypeError>(key.py()) {
            LabelError::Missing(crate::array_like::DeferredError::InvalidDatetimeLabel { key: key.clone(), cause })
        } else {
            LabelError::Conversion(cause)
        }
    })
}

/// The `.index` row labels as a NumPy array. A DatetimeIndex exports its **UTC**
/// instants as `datetime64[ns]` (NumPy has no zone slot, the rule for datetime data
/// at the NumPy boundary; such a label read back is the same instant, see
/// [`Zone::Unzoned`]); a string index becomes an object array. Built by
/// [`index_plan`].
pub(crate) fn index_values_in<'py>(
    py: Python<'py>, index: &Index, budget: &MemoryBudget,
) -> PyResult<Bound<'py, PyAny>> {
    let role = match index.kind() {
        IndexKind::Datetime(..) => "datetime index labels",
        IndexKind::Str(_) => "string index labels",
        _ => "integer index labels",
    };
    let mut build = index_plan(py, index)?.admit_in(role, budget)?;
    let out = build_index(py, &mut build, index)?;
    build.finish()?;
    Ok(out)
}

/// The labels of `index` as a NumPy array, built by `build` from the buffers
/// [`index_plan`] lists.
pub(crate) fn build_index<'py>(py: Python<'py>, build: &mut crate::export_plan::Build, index: &Index) -> PyResult<Bound<'py, PyAny>> {
    let n = index.len();
    Ok(match index.kind() {
        IndexKind::Datetime(v, _) => build
            .values(
                py,
                || {
                    let mut out = Vec::new();
                    crate::errors::reserve_exact_vec(&mut out, v.len(), "datetime index labels")?;
                    out.extend_from_slice(v);
                    Ok(out)
                },
                n,
            )?
            .call_method1("view", ("datetime64[ns]",))?,
        IndexKind::Int64(v) => build.values(
            py,
            || {
                let mut out = Vec::new();
                crate::errors::reserve_exact_vec(&mut out, v.len(), "integer index labels")?;
                out.extend_from_slice(v);
                Ok(out)
            },
            n,
        )?,
        IndexKind::Range { start, len } => build.values(
            py,
            || {
                let mut out = Vec::new();
                crate::errors::reserve_exact_vec(&mut out, *len, "integer index labels")?;
                for i in 0..*len {
                    out.push(start.wrapping_add(i as i64));
                }
                Ok(out)
            },
            n,
        )?,
        IndexKind::IntRange(range) => build.values(
            py,
            || {
                let mut out = Vec::new();
                crate::errors::reserve_exact_vec(&mut out, range.len(), "integer index labels")?;
                out.extend(range.iter());
                Ok(out)
            },
            n,
        )?,
        IndexKind::Str(v) => build.object_array(py, n, |i| {
            Ok(crate::pyheap::text_object(py, v.get(i))?.unbind())
        })?,
    })
}

/// [`index_values`]'s buffers: the labels as an `int64` / `datetime64[ns]`
/// array, or a string index's labels boxed into an object array.
pub(crate) fn index_plan(py: Python<'_>, index: &Index) -> PyResult<crate::export_plan::ExportPlan> {
    let n = index.len();
    let mut plan = crate::export_plan::ExportPlan::new(n);
    match index.kind() {
        IndexKind::Str(_) => {
            plan.object_array(n, crate::pyheap::label_objects(py, index)?);
        }
        _ => {
            plan.hold(crate::export_plan::Buffer::Values { cells: n, itemsize: 8 });
        }
    }
    Ok(plan)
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

/// Parse the `keep` option (`"first"`, `"last"`, or `"none"`) shared by `duplicated` and `drop_duplicates`.
pub(crate) fn parse_duplicate_keep(keep: &str) -> PyResult<volas_core::DuplicateKeep> {
    volas_core::DuplicateKeep::from_name(keep).map_err(pyerr)
}

/// Resolve a possibly-negative index to `[0, len)`.
pub(crate) fn norm_idx(i: isize, len: usize) -> PyResult<usize> {
    let n = len as isize;
    let i = if i < 0 { i + n } else { i };
    if i < 0 || i >= n { Err(crate::errors::index_err("index out of range")) } else { Ok(i as usize) }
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
            crate::array_like::PyIntRange::Exact(k) => {
                    k.clamp(i32::MIN as i64, i32::MAX as i64) as i32
                }
                crate::array_like::PyIntRange::AboveMax => i32::MAX,
            crate::array_like::PyIntRange::BelowMin => i32::MIN,
        }))
    }
}
