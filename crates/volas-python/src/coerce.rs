//! Coerce Python objects into volas columns / dtypes for construction.

use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};

use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;
use pyo3::types::PyList;
use volas_core::{datetime, CastTarget, Column, DType, FloatNaNMode, Validity};

use crate::array_like::ndarray_method;
use crate::array_like::{Materializes, NumpyKind};
use crate::errors::pyerr;
use crate::frame_input::{check_planned, Inspected, Planned};
use crate::numpy_input::{numpy_bools, numpy_input, NumpyValues, Plain};
use crate::sequence::{admit_cells, declared_cells, is_sequence, listed, CellLayout, SequenceSnapshot, LIST_SLOT};

/// Genuine NumPy time scalars, separate from any container with a time dtype.
pub(crate) fn is_numpy_time_scalar(obj: &Bound<'_, PyAny>, kind: &str) -> PyResult<bool> {
    let types = crate::convert::numpy_types(obj.py())?;
    let ty = if kind == "M" { &types.datetime64 } else { &types.timedelta64 };
    obj.is_instance(ty.bind(obj.py()))
}

pub(crate) fn numpy_time_dtype(dtype: &Bound<'_, PyAny>) -> PyResult<(String, i64)> {
    crate::scalar::numpy_module(dtype.py())?.call_method1("datetime_data", (dtype,))?.extract()
}

/// Read a datetime array in its native unit. Pandas Series and DatetimeIndex
/// expose their UTC values as a datetime64 ndarray, including for a zoned dtype.
fn datetime_array_column(values: &Bound<'_, PyUntypedArray>) -> PyResult<Column> {
    let (unit, count) = numpy_time_dtype(&values.dtype().into_any())?;
    let counts = numpy_time_counts(values)?;
    let counts = numpy_input::<i64>(&counts)?
        .ok_or_else(column_rank_error)?;
    fn read(values: impl ExactSizeIterator<Item = i64> + Clone, unit: &str, count: i64) -> PyResult<Column> {
        let len = values.len();
        let validity = validity_for(len, values.clone().map(|raw| raw != datetime::NAT))?;
        let mut ns = Vec::new();
        crate::errors::reserve_exact_vec(&mut ns, len, "datetime values")?;
        for raw in values {
            ns.push(if raw == datetime::NAT { 0 } else { datetime::datetime64_to_ns(raw, unit, count).map_err(pyerr)? });
        }
        Column::datetime_with(ns, validity).map_err(pyerr)
    }
    match counts.values() {
        NumpyValues::Regular(values) if unit == "ns" && count == 1 => {
            let validity = validity_for(values.len(), values.iter().map(|&raw| raw != datetime::NAT))?;
            let mut ns = Vec::new();
            crate::errors::reserve_exact_vec(&mut ns, values.len(), "datetime values")?;
            if validity.has_nulls() {
                ns.extend(values.iter().enumerate().map(|(i, &raw)| if validity.is_valid(i) { raw } else { 0 }));
            } else {
                ns.extend_from_slice(values);
            }
            Column::datetime_with(ns, validity).map_err(pyerr)
        }
        NumpyValues::Regular(values) => read(values.iter().copied(), &unit, count),
        NumpyValues::Strided(values) => read(values, &unit, count),
    }
}

/// A datetime array-like's column, read from its `datetime64` values: its `.values`
/// NumPy array, or else what its array protocol makes of it ([`asarray`]). The values
/// must be a NumPy `ndarray` itself (a masked array's mask would be dropped) of the
/// `planned` layout and rows ([`PlannedSource::check_values`]) — of a `datetime64` dtype
/// without a plan (a `ValueError` otherwise: a duration read as an instant is no instant).
///
/// [`PlannedSource::check_values`]: crate::frame_input::PlannedSource::check_values
pub(crate) fn datetime_array_like_column(obj: &Bound<'_, PyAny>, planned: Planned) -> PyResult<Column> {
    let (values, conversion) = match obj.getattr_opt("values")?.filter(|values| values.is_instance_of::<PyUntypedArray>()) {
        Some(values) => (values, ".values"),
        None => {
            // A pandas DatetimeArray also implements NumPy's array protocol.
            // Its base dtype carries the native unit without the display zone.
            let budget = planned.map_or_else(volas_core::MemoryBudget::tracked, crate::frame_input::PlannedSource::open_budget);
            let _admitted = admit_cells(declared_cells(obj)?, 8, "NumPy values", &budget)?;
            let base = obj.getattr("dtype")?.getattr_opt("base")?
                .ok_or_else(column_value_error)?;
            (asarray(obj, Some(&base), planned)?, ASARRAY)
        }
    };
    let values = match planned {
        Some(planned) => planned.check_values(conversion, &values)?,
        None => converted_values(conversion, &values, NumpyKind::Instant, "a datetime64")?,
    };
    datetime_array_column(values)
}

/// What a conversion by NumPy's array protocol is called in a refusal.
const ASARRAY: &str = "numpy.asarray()";

/// What NumPy's array protocol makes of the array-like `obj` (of `dtype` when given), its
/// items read at most to the `planned` rows ([`asarray_source`]) — an `ndarray` subclass
/// its `__array__` hands back (a masked array) kept, never stripped of its mask, so the
/// route refuses it ([`converted_values`], [`PlannedSource::check_values`]).
///
/// [`PlannedSource::check_values`]: crate::frame_input::PlannedSource::check_values
fn asarray<'py>(obj: &Bound<'py, PyAny>, dtype: Option<&Bound<'py, PyAny>>, planned: Planned) -> PyResult<Bound<'py, PyAny>> {
    let source = asarray_source(obj, planned)?;
    crate::scalar::numpy_module(obj.py())?.call_method1("asanyarray", (source, dtype))
}

/// The NumPy array of element kind `kind` the conversion `conversion` of an unplanned
/// array-like (`what`: `a datetime64`, `an unsigned`) handed back: a `ValueError` for
/// anything else — another kind, or no `ndarray` itself (a masked array's mask would be
/// dropped).
fn converted_values<'a, 'py>(
    conversion: &str,
    values: &'a Bound<'py, PyAny>,
    kind: NumpyKind,
    what: &str,
) -> PyResult<&'a Bound<'py, PyUntypedArray>> {
    let array = values.cast::<PyUntypedArray>()?;
    if values.is_exact_instance_of::<PyUntypedArray>() && NumpyKind::of_dtype(&array.dtype()) == kind {
        return Ok(array);
    }
    Err(crate::errors::val_err(format!(
        "{what} array-like's {conversion} returned a {} of dtype {}, not {what} NumPy array",
        values.get_type().fully_qualified_name()?,
        array.dtype().str()?
    )))
}

/// What `numpy.asarray` converts `obj` from: `obj` itself when NumPy reads it through an
/// array protocol (`__array__`, `__array_interface__`, `__array_struct__`, the buffer
/// protocol) or not at all; otherwise — NumPy would list a sequence's items whatever
/// their count before checking it — its items, read at most to the rows it was admitted
/// at ([`listed`]).
fn asarray_source<'py>(obj: &Bound<'py, PyAny>, planned: Planned) -> PyResult<Bound<'py, PyAny>> {
    // SAFETY: `obj` is a live Python object, borrowed for the call; the check runs no
    // Python code and cannot fail.
    let buffer = unsafe { pyo3::ffi::PyObject_CheckBuffer(obj.as_ptr()) } != 0;
    let protocol = buffer
        || obj.hasattr("__array__")?
        || obj.hasattr("__array_interface__")?
        || obj.hasattr("__array_struct__")?;
    if protocol || !is_sequence(obj)? {
        return Ok(obj.clone());
    }
    Ok(listed(obj, planned)?.into_any())
}

/// A datetime array's raw counts as a view — int64 in the array's own byte order, a
/// base-class `ndarray` of its shape (a subclass such as `np.matrix`, which keeps every
/// result 2-D, never decides what its counts look like). Nothing is expanded: counts
/// in the other byte order are read, swapped, by [`numpy_input`].
pub(crate) fn numpy_time_counts<'py>(array: &Bound<'py, PyUntypedArray>) -> PyResult<Bound<'py, PyAny>> {
    let py = array.py();
    let order = char::from(array.dtype().byteorder()).to_string();
    let kwargs = pyo3::types::PyDict::new(py);
    kwargs.set_item("dtype", numpy::dtype::<i64>(py).call_method1("newbyteorder", (order,))?)?;
    kwargs.set_item("type", py.get_type::<PyUntypedArray>())?;
    ndarray_method(array.as_any(), "view", &[], Some(&kwargs))
}

/// `array` viewed as a base-class `ndarray`: a subclass (e.g. `np.matrix`, which
/// keeps every result 2-D) never decides the shape of what is read from it.
pub(crate) fn base_ndarray<'py>(array: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    ndarray_method(array, "view", &[array.py().get_type::<PyUntypedArray>().into_any()], None)
}

/// A NumPy datetime64 / timedelta64 SCALAR of `kind` as `(unit, count, raw)` —
/// its raw count in its native unit (`NaT` is `i64::MIN`); `None` for any other
/// object. The core unit owner then scales `raw` (checked).
pub(crate) fn numpy_time_value(
    obj: &Bound<'_, PyAny>,
    kind: &str,
) -> Option<PyResult<(String, i64, i64)>> {
    let read = || -> PyResult<Option<(String, i64, i64)>> {
        if !is_numpy_time_scalar(obj, kind)? {
            return Ok(None);
        }
        let (unit, count) = numpy_time_dtype(&obj.getattr("dtype")?)?;
        let raw = obj.call_method1("astype", ("int64",))?.call_method0("item")?.extract::<i64>()?;
        Ok(Some((unit, count, raw)))
    };
    read().transpose()
}

/// Parse a pandas-style dtype string to a volas [`DType`].
pub(crate) fn parse_dtype(s: &str) -> PyResult<DType> {
    if let Some(dtype) = DType::from_name(s) {
        return Ok(dtype);
    }
    Ok(match s {
        "float" | "float_" | "double" | "f64" => DType::F64,
        "single" | "f32" => DType::F32,
        "int" | "int_" | "long" | "i64" => DType::I64,
        "i32" => DType::I32,
        "boolean" => DType::Bool,
        "string" => DType::Utf8,
        "datetime" | "datetime64" => DType::Datetime,
        // volas has no object dtype. Reject pandas's catch-all spelling at the
        // boundary rather than silently aliasing it to str (which would stringify
        // numbers and reintroduce the object vocabulary into the API).
        "object" | "O" => {
            return Err(crate::pyerr(volas_core::VolasError::UnsupportedDType(
                "volas has no object dtype; use \"str\" for text columns".into(),
            )))
        }
        _ => {
            return Err(crate::pyerr(volas_core::VolasError::UnsupportedDType(format!(
                "unknown dtype {s:?}"
            ))))
        }
    })
}

/// The epoch unit a `datetime64[...]` dtype string implies, or `None` when `s` is
/// not a datetime dtype. Bare `datetime` / `datetime64` / `datetime64[ns]` mean
/// nanoseconds; `datetime64[s|ms|us]` carry their own unit (pandas-aligned).
pub(crate) fn datetime_unit_of(s: &str) -> Option<datetime::EpochUnit> {
    use volas_core::datetime::EpochUnit;

    if matches!(s, "datetime" | "datetime64") {
        return Some(EpochUnit::Nanoseconds);
    }
    let unit = s.strip_prefix("datetime64[")?.strip_suffix(']')?;
    EpochUnit::parse(unit).ok()
}

/// Parse a pandas-style `astype` dtype string into the core cast target shared by
/// `Series.astype`, `DataFrame.astype` and `DataFrame(..., dtype=...)`: a
/// `datetime64[...]` spelling carries its epoch unit.
pub(crate) fn parse_cast_target(s: &str) -> PyResult<CastTarget<'static>> {
    match datetime_unit_of(s) {
        Some(unit) => Ok(CastTarget::Datetime { unit }),
        None => Ok(CastTarget::DType(parse_dtype(s)?)),
    }
}

/// The NumPy mask API for a genuine MaskedArray, including `np.ma.masked`.
pub(crate) fn numpy_ma<'py>(v: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyModule>>> {
    if !v.is_instance_of::<PyUntypedArray>() || v.is_exact_instance_of::<PyUntypedArray>() {
        return Ok(None);
    }
    let ma = v.py().import("numpy.ma")?;
    Ok(v.is_instance(&ma.getattr("MaskedArray")?)?.then_some(ma))
}

/// Read a scalar's mask before Python can coerce its hidden value to a number.
pub(crate) fn is_masked_numpy_scalar(v: &Bound<'_, PyAny>) -> PyResult<bool> {
    let Ok(array) = v.cast::<PyUntypedArray>() else { return Ok(false) };
    if array.ndim() != 0 || v.is_exact_instance_of::<PyUntypedArray>() {
        return Ok(false);
    }
    match numpy_ma(v)? {
        Some(ma) => ma.call_method1("getmask", (v,))?.is_truthy(),
        None => Ok(false),
    }
}

/// Whether `v` is NumPy's untyped `np.ma.masked` (`MaskedConstant`) sentinel.
pub(crate) fn is_masked_constant(v: &Bound<'_, PyAny>) -> PyResult<bool> {
    match numpy_ma(v)? {
        Some(ma) => Ok(v.is(&ma.getattr("masked")?)
            || v.is_instance(&ma.getattr("core")?.getattr("MaskedConstant")?)?),
        None => Ok(false),
    }
}

/// Dtype for a missing scalar in a Series bitwise op: `np.ma.masked` and untyped
/// NA values adopt `series_dtype`; any other 0-d masked scalar carrying a
/// non-bitwise NumPy dtype raises `DTypeError`.
pub(crate) fn missing_bitwise_dtype(
    value: &Bound<'_, PyAny>,
    series_dtype: DType,
) -> PyResult<DType> {
    if is_masked_constant(value)? {
        return Ok(series_dtype);
    }
    let Some(dt) = crate::array_like::numpy_dtype(value)? else {
        return Ok(series_dtype);
    };
    match crate::array_like::Materializes::numpy(
        crate::array_like::NumpyKind::of_dtype(&dt),
        dt.itemsize(),
    ) {
        crate::array_like::Materializes::To(d @ (DType::Bool | DType::I32 | DType::I64)) => Ok(d),
        crate::array_like::Materializes::Undecided
        | crate::array_like::Materializes::To(_)
        | crate::array_like::Materializes::Refused(_) => {
            Err(pyerr(volas_core::bitwise_dtype_error()))
        }
    }
}

/// Hard upper bound on internal coercion stage transitions (defence in depth).
pub(crate) const MAX_COERCE_DEPTH: u8 = 4;

/// Bounded depth token for internal coercion stages.
#[derive(Clone, Copy)]
pub(crate) struct CoerceDepth(u8);

impl CoerceDepth {
    pub(crate) const ROOT: Self = Self(0);

    pub(crate) fn descend(self) -> PyResult<Self> {
        let next = self.0.saturating_add(1);
        if next > MAX_COERCE_DEPTH {
            return Err(crate::errors::val_err(format!("column conversion exceeded maximum nesting depth ({MAX_COERCE_DEPTH})")));
        }
        Ok(Self(next))
    }
}

/// Require an exact Python `list` from an external conversion method (e.g. `tolist()`).
pub(crate) fn expect_list<'a, 'py>(raw: &'a Bound<'py, PyAny>, source: &str) -> PyResult<&'a Bound<'py, PyList>> {
    raw.cast_exact::<PyList>().map_err(|_| crate::errors::type_err(format!("{source} must return a list")))
}

/// A NumPy masked array (`numpy.ma.MaskedArray`): its mask marks missing cells,
/// so they become volas NA in the column built from the underlying data.
///
/// The mask is read first: a masked cell holds no value, so whatever its slot hides (an
/// integer past int64, an instant out of range, any object) is never converted — the
/// slot is converted holding the dtype's zero (`None` in an `object` array) instead.
///
/// NumPy expands both before the column is read — the mask (a flag a cell, made when the
/// array has none) and a copy of the data — so a cell's value and flag are admitted first.
pub(crate) fn masked_array_column(
    v: &Bound<'_, PyAny>, budget: &mut volas_core::MemoryBudget,
) -> PyResult<Option<Column>> {
    match crate::masked_array::MaskedArrayPlan::inspect(v, FloatNaNMode::Preserve)? {
        Some(plan) => plan.build(CoerceDepth::ROOT, budget, None).map(Some),
        None => Ok(None),
    }
}

/// Inspect, admit and materialize a single column using the shared source plans.
pub(crate) fn pyany_to_column_named_in(
    v: &Bound<'_, PyAny>,
    mode: Option<FloatNaNMode>,
    column_name: Option<&str>,
    budget: &mut volas_core::MemoryBudget,
) -> PyResult<Column> {
    crate::frame_budget::materialize_input_in_budget(
        Inspected::inspect(v, mode, budget)?, column_name, None, budget,
    )
}

/// A `range`'s integers, read directly (an empty one is an empty float64 column:
/// [`Materializes::range`]).
pub(crate) fn range_column(v: &Bound<'_, PyAny>, budget: &volas_core::MemoryBudget) -> PyResult<Column> {
    // A real range's length can overflow independently of its values.
    // Read the length outside numeric probing so that error propagates.
    let len = v.len()?;
    let values = crate::sequence::sequence_with_in(v, "int64 values", budget, |item| {
        Ok(std::ops::ControlFlow::Continue(Some(item.extract::<i64>()?)))
    })
    .map(Option::unwrap_or_default)
    .map_err(|error| {
        if error.is_instance_of::<PyOverflowError>(v.py()) { int64_overflow() } else { error }
    })?;
    Ok(match Materializes::range(len) {
        Materializes::To(DType::I64) => Column::i64(values),
        _ => Column::f64(Vec::new()),
    })
}

/// How the values of an array-like or a sequence — no NumPy array, Arrow array, pandas
/// object or `range` — are read, decided once from the dtype it declares
/// ([`Materializes::array_like`]): an unplanned conversion decides and reads at once; a
/// plan decides when it is made and its build reads by the route decided, whatever the
/// input has become since.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ValuesRoute {
    /// `datetime64` values, read through `.values` or `numpy.asarray`.
    Datetime,
    /// `object` values, listed by `tolist()`.
    Objects,
    /// Unsigned values, converted by `numpy.asarray` and widened.
    Unsigned,
    /// Integer, float, bool or text values, read item by item as the dtype decided
    /// ([`items_column`]).
    Items(DType),
    /// The items of a sequence whose dtype decides nothing, read by the sequence protocol.
    Listed,
}

impl ValuesRoute {
    /// The route `v` of array-like rank `rank` is read by, and what it materializes to
    /// — the one owner of both, for a plan and an unplanned read alike. An element
    /// kind volas has no dtype for is refused before anything is read. The route is
    /// `None` when `v` is neither an array-like nor a sequence volas reads. A declared
    /// dtype decides the route when [`Materializes::array_like`] says it does (a NumPy
    /// dtype, which declares an item size); otherwise the items are read and their
    /// values decide.
    pub(crate) fn of(v: &Bound<'_, PyAny>, rank: Option<usize>) -> PyResult<(Option<Self>, Materializes)> {
        match Materializes::array_like(v)? {
            Some(read) => Ok((Self::decided(v, read, rank)?, read)),
            None => Ok((is_sequence(v)?.then_some(Self::Listed), Materializes::Undecided)),
        }
    }

    /// The route of the array-like `v` of rank `rank` whose declared dtype decided
    /// `read` ([`Materializes::array_like`]): an `object` one lowers once via an exact
    /// `PyList` from `tolist()`, an unsigned one converts once via `numpy.asarray` and is
    /// widened, a datetime64 one reads its instants, and an integer, float, bool or text
    /// one is read item by item as the dtype decided (`None` when it is no sequence).
    fn decided(v: &Bound<'_, PyAny>, read: Materializes, rank: Option<usize>) -> PyResult<Option<Self>> {
        match read {
            Materializes::Refused(no) => Err(no.error()),
            Materializes::Undecided if rank != Some(1) => Err(column_rank_error()),
            Materializes::Undecided => Ok(Some(Self::Objects)),
            Materializes::To(DType::Datetime) => Ok(Some(Self::Datetime)),
            Materializes::To(_) if crate::array_like::dtype_kind(v)? == Some(NumpyKind::Unsigned) => {
                Ok(Some(Self::Unsigned))
            }
            Materializes::To(dtype) if is_sequence(v)? => Ok(Some(Self::Items(dtype))),
            Materializes::To(_) => Ok(None),
        }
    }

    /// Read `v` by this route into a [`Column`], every conversion's result checked
    /// against the `planned` rows and a string column against the `planned` bytes.
    pub(crate) fn read(self, v: &Bound<'_, PyAny>, depth: CoerceDepth, planned: Planned) -> PyResult<Column> {
        match self {
            Self::Datetime => datetime_array_like_column(v, planned),
            Self::Objects => {
                let budget = planned.map_or_else(volas_core::MemoryBudget::tracked, crate::frame_input::PlannedSource::open_budget);
                let _admitted = admit_cells(declared_cells(v)?, LIST_SLOT, "NumPy values", &budget)?;
                let raw = v.call_method0("tolist")?;
                let list = expect_list(&raw, "tolist()")?;
                check_planned(planned, list.len())?;
                depth.descend()?;
                list_to_column(list, planned)
            }
            Self::Unsigned => {
                let budget = planned.map_or_else(volas_core::MemoryBudget::tracked, crate::frame_input::PlannedSource::open_budget);
                let _admitted = admit_cells(declared_cells(v)?, 8, "NumPy values", &budget)?;
                let raw = asarray(v, None, planned)?;
                let converted = raw.cast::<PyUntypedArray>()?;
                if converted.ndim() != 1 {
                    return Err(column_rank_error());
                }
                if NumpyKind::of_dtype(&converted.dtype()) != NumpyKind::Unsigned {
                    return Err(crate::errors::type_err(
                        "unsigned array-like must convert to a 1-D unsigned NumPy array",
                    ));
                }
                // an unsigned `ndarray` itself: never a masked array, whose mask is dropped
                let array = match planned {
                    Some(planned) => planned.check_values(ASARRAY, &raw)?,
                    None => converted_values(ASARRAY, &raw, NumpyKind::Unsigned, "an unsigned")?,
                };
                unsigned_ndarray_column(array)
            }
            Self::Items(dtype) => items_column(v, dtype, planned),
            Self::Listed => {
                let list = listed(v, planned)?;
                check_planned(planned, list.len())?;
                depth.descend()?;
                list_to_column(&list, planned)
            }
        }
    }
}

/// Stage 1: convert a 1-D NumPy ndarray (never a MaskedArray) into a [`Column`] of the
/// dtype [`Materializes::numpy`] decides for its dtype, a string column admitted against
/// the `planned` source's priced bytes.
pub(crate) fn plain_ndarray_to_column(
    array: &Bound<'_, PyUntypedArray>,
    depth: CoerceDepth,
    planned: Planned,
) -> PyResult<Column> {
    let v = array.as_any();
    let (kind, itemsize) = (NumpyKind::of_dtype(&array.dtype()), array.dtype().itemsize());
    let budget = planned.map_or_else(
        volas_core::MemoryBudget::tracked,
        crate::frame_input::PlannedSource::open_budget,
    );
    match Materializes::numpy(kind, itemsize) {
        Materializes::Refused(no) => Err(no.error()),
        Materializes::To(DType::Datetime) => datetime_array_column(array),
        Materializes::To(DType::Utf8) => crate::sequence::numpy_str_column(array, planned, &budget),
        Materializes::To(DType::Bool) => numpy_bools(v)?.map(Column::bool).ok_or_else(column_value_error),
        Materializes::To(DType::I64) if kind == NumpyKind::Unsigned => unsigned_ndarray_column(array),
        Materializes::To(DType::I64) if itemsize == 1 => narrow_signed_column::<i8>(array),
        Materializes::To(DType::I64) if itemsize == 2 => narrow_signed_column::<i16>(array),
        // a width NumPy holds natively is copied through its layout; any other (a
        // float16, a longdouble) is read item by item
        Materializes::To(dtype) => match native_numeric_column(v, dtype, planned.map_or(FloatNaNMode::Preserve, |source| source.mode()))? {
            Some(col) => Ok(col),
            None => items_column(v, dtype, planned),
        },
        Materializes::Undecided => {
            let _admitted = admit_cells(Some(array.len()), LIST_SLOT, "NumPy values", &budget)?;
            if array.len() > 1 && array.strides()[0] == 0 {
                let idx = 0usize.into_pyobject(v.py())?.into_any();
                let first = ndarray_method(v, "item", &[idx], None)?;
                let cell = normalize_list_cell(&first)?.unwrap_or(first);
                if let Ok(s) = cell.cast::<pyo3::types::PyString>() {
                    return crate::sequence::repeated_str_column_in(s, array.len(), planned, &budget);
                }
            }
            let raw = ndarray_method(v, "tolist", &[], None)?;
            depth.descend()?;
            let list = expect_list(&raw, "tolist()")?;
            check_planned(planned, list.len())?;
            list_to_column(list, planned)
        }
    }
}

/// The items of the 1-D sequence `v` read as `dtype` (int64, float64, bool or str): an
/// input whose dtype decides its column but whose values NumPy does not hold in a
/// layout volas reads directly — read at most to the `planned` rows, each item by the
/// scalar intake's rules for the declared dtype ([`crate::sequence::declared_column`]),
/// a string column admitted against the `planned` source's priced bytes.
fn items_column(v: &Bound<'_, PyAny>, dtype: DType, planned: Planned) -> PyResult<Column> {
    if !is_sequence(v)? {
        return Err(column_value_error());
    }
    let budget = planned.map_or_else(
        volas_core::MemoryBudget::tracked,
        crate::frame_input::PlannedSource::open_budget,
    );
    let listed = listed(v, planned)?;
    check_planned(planned, listed.len())?;
    let snap = SequenceSnapshot::from_list_in(
        &listed,
        planned.map_or("sequence", |source| source.source()),
        &budget,
    )?;
    let col = crate::sequence::declared_column(snap.as_slice(), dtype, planned)?;
    snap.check_source_unchanged()?;
    Ok(col)
}

/// Stage 2: a column from the cells of a Python `list`, snapshotted before any item
/// callback runs, classified once and built from that snapshot.
pub(crate) fn list_to_column(list: &Bound<'_, PyList>, planned: Planned) -> PyResult<Column> {
    let source = planned.map_or("list", |source| source.source());
    let budget = planned.map_or_else(
        volas_core::MemoryBudget::tracked,
        crate::frame_input::PlannedSource::open_budget,
    );
    let snap = SequenceSnapshot::from_list_in(list, source, &budget)?;
    let mode = planned.map_or(FloatNaNMode::Preserve, |source| source.mode());
    CellLayout::read_snapshot(&snap, mode)?.build_snapshot(&snap, planned)
}

pub(crate) fn normalize_list_cell<'py>(item: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Ok(array) = item.cast::<PyUntypedArray>() else { return Ok(None) };
    if array.ndim() != 0 {
        return Err(crate::errors::type_err("column list elements must be scalars"));
    }
    crate::cell_scalar::normalize_numpy_scalar(array).map(Some)
}

/// Copy a NumPy array of a width volas holds (float64, float32, int64, int32) into a
/// column of `dtype` through the checked NumPy layout; `None` when the array does not
/// hold `dtype` natively.
fn native_numeric_column(v: &Bound<'_, PyAny>, dtype: DType, mode: FloatNaNMode) -> PyResult<Option<Column>> {
    Ok(match dtype {
        DType::F64 => numpy_input::<f64>(v)?.map(|array| {
            let values = array.into_vec()?;
            let validity = float_validity(&values, mode)?;
            Column::f64_with(values, validity).map_err(pyerr)
        }).transpose()?,
        DType::F32 => numpy_input::<f32>(v)?.map(|array| {
            let values = array.into_vec()?;
            let validity = float_validity(&values, mode)?;
            Column::f32_with(values, validity).map_err(pyerr)
        }).transpose()?,
        DType::I64 => numpy_input::<i64>(v)?.map(|a| a.into_vec().map(Column::i64)).transpose()?,
        DType::I32 => numpy_input::<i32>(v)?.map(|a| a.into_vec().map(Column::i32)).transpose()?,
        _ => unreachable!("a NumPy-native width is float64, float32, int64 or int32"), // LCOV_EXCL_LINE
    })
}

pub(crate) fn validity_for(len: usize, mut present: impl Iterator<Item = bool> + Clone) -> PyResult<Validity> {
    if present.clone().all(|valid| valid) {
        Ok(Validity::dense())
    } else {
        Validity::from_valid_iter(len, &mut present).map_err(pyerr)
    }
}

fn float_validity<T: Copy + Into<f64>>(values: &[T], mode: FloatNaNMode) -> PyResult<Validity> {
    if mode == FloatNaNMode::Preserve {
        return Ok(Validity::dense());
    }
    validity_for(values.len(), values.iter().map(|&value| !mode.is_na(value)))
}

/// Widen a signed NumPy dtype narrower than volas's smallest integer column.
fn narrow_signed_column<T: Plain + Into<i64>>(array: &Bound<'_, PyUntypedArray>) -> PyResult<Column> {
    let input = numpy_input::<T>(array.as_any())?.ok_or_else(column_value_error)?;
    Ok(Column::i64(input.map("NumPy values", Into::into)?))
}

/// The refusal of a `bytes`, `bytearray` or `memoryview` given as column values.
pub(crate) fn binary_column_error() -> PyErr {
    crate::pyerr(volas_core::VolasError::UnsupportedDType(
        "bytes have no volas dtype; decode them to str, or pass a list of integers".into(),
    ))
}

/// Widen a 1-D unsigned NumPy array (`uint8`/`uint16`/`uint32`/`uint64`) into an
/// exact `int64` column in Rust (`uint64` past `i64::MAX` raises `OverflowError`).
fn unsigned_ndarray_column(array: &Bound<'_, PyUntypedArray>) -> PyResult<Column> {
    let v = array.as_any();
    let values = if let Some(a) = numpy_input::<u32>(v)? {
        a.map("NumPy values", i64::from)?
    } else if let Some(a) = numpy_input::<u16>(v)? {
        a.map("NumPy values", i64::from)?
    } else if let Some(a) = numpy_input::<u8>(v)? {
        a.map("NumPy values", i64::from)?
    } else {
        let Some(a) = numpy_input::<u64>(v)? else {
            return Err(column_rank_error()); // LCOV_EXCL_LINE
        };
        a.try_map("NumPy values", |x| i64::try_from(x).map_err(|_| int64_overflow()))?
    };
    Ok(Column::i64(values))
}

/// The error for an integer past int64 (volas has no uint64 / big-int dtype).
pub(crate) fn int64_overflow() -> PyErr {
    crate::pyerr(
        volas_core::numeric::exact_wide_int_overflow(
            volas_core::numeric::ExactTarget::I64,
            &"integer",
        )
        .with_message(
            "integer does not fit int64 (volas has no uint64); pass floats explicitly \
             if lossy float64 is acceptable"
                .into(),
        ),
    )
}

pub(crate) fn column_rank_error() -> PyErr {
    crate::errors::type_err("column values must be a 1-D array")
}

pub(crate) fn column_value_error() -> PyErr {
    crate::errors::type_err(
        "column values must be a 1-D numeric array, a list of numbers, or a list of strings",
    )
}

#[cfg(test)]
mod tests {
    use super::{CoerceDepth, MAX_COERCE_DEPTH};

    #[test]
    fn coerce_depth_guard_refuses_past_limit() {
        let mut depth = CoerceDepth::ROOT;
        for _ in 0..MAX_COERCE_DEPTH {
            depth = depth.descend().expect("within limit");
        }
        assert!(depth.descend().is_err(), "past limit must error");
    }
}
