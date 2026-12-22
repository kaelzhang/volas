//! Coerce Python objects into volas columns / dtypes for construction.

use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};

use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;
use pyo3::types::PyList;
use volas_core::budget::{try_alloc_exact_vec, MemoryBudget, MemoryReservation};
use volas_core::{datetime, Buffer, CastTarget, Column, DType, FloatNaNMode, Validity};

use crate::array_like::ndarray_method;
use crate::array_like::{Materializes, NumpyKind};
use crate::errors::pyerr;
use crate::frame_input::{check_planned, Inspected, Planned};
use crate::numpy_input::{numpy_bools, numpy_input, NumpyValues, Plain};
use crate::sequence::{
    admit_cells, declared_cells, is_sequence, listed, CellLayout, HeldPyList, SequenceSnapshot,
    LIST_SLOT,
};

fn shrink_back(res: &mut MemoryReservation, before_logical: u64) {
    let cur = res.logical_bytes();
    if cur > before_logical {
        res.shrink(cur - before_logical);
    }
}

fn finish_vec_carved<T: volas_core::Element>(
    out: Vec<T>,
    res: &mut MemoryReservation,
    role: &'static str,
) -> PyResult<Buffer<T>> {
    let bytes = (out.capacity() as u128).saturating_mul(std::mem::size_of::<T>() as u128);
    let carved = res
        .carve_retained(bytes.min(u64::MAX as u128) as u64, role)
        .map_err(pyerr)?;
    Buffer::try_from_vec_with_reservation(out, carved).map_err(pyerr)
}

fn finish_validity_words(
    words: Option<Vec<u64>>,
    rows: usize,
    res: &mut MemoryReservation,
) -> PyResult<Validity> {
    let Some(words) = words else {
        return Ok(Validity::dense());
    };
    let bytes = (words.capacity() as u128).saturating_mul(8);
    let carved = res
        .carve_retained(bytes.min(u64::MAX as u128) as u64, "validity words")
        .map_err(pyerr)?;
    Validity::from_words_funded(words, rows, carved).map_err(pyerr)
}

/// Genuine NumPy time scalars, separate from any container with a time dtype.
pub(crate) fn is_numpy_time_scalar(obj: &Bound<'_, PyAny>, kind: &str) -> PyResult<bool> {
    let types = crate::convert::numpy_types(obj.py())?;
    let ty = if kind == "M" {
        &types.datetime64
    } else {
        &types.timedelta64
    };
    obj.is_instance(ty.bind(obj.py()))
}

pub(crate) fn numpy_time_dtype(dtype: &Bound<'_, PyAny>) -> PyResult<(String, i64)> {
    crate::scalar::numpy_module(dtype.py())?
        .call_method1("datetime_data", (dtype,))?
        .extract()
}

/// Read a datetime array in its native unit directly on `res`.
fn datetime_array_column(
    values: &Bound<'_, PyUntypedArray>,
    res: &mut MemoryReservation,
) -> PyResult<Column> {
    let (unit, count) = numpy_time_dtype(&values.dtype().into_any())?;
    let counts = numpy_time_counts(values)?;
    let counts = numpy_input::<i64>(&counts)?.ok_or_else(column_rank_error)?;
    fn read(
        values: impl ExactSizeIterator<Item = i64> + Clone,
        unit: &str,
        count: i64,
        res: &mut MemoryReservation,
    ) -> PyResult<Column> {
        let len = values.len();
        let has_nat = values.clone().any(|raw| raw == datetime::NAT);
        let before = res.logical_bytes();
        let mut words = if has_nat && len > 0 {
            let wc = len.div_ceil(64);
            let mut w = try_alloc_exact_vec::<u64>(wc, res, "validity words").map_err(pyerr)?;
            w.resize(wc, 0);
            Some(w)
        } else {
            None
        };
        let mut ns = match try_alloc_exact_vec::<i64>(len, res, "datetime values") {
            Ok(v) => v,
            Err(err) => {
                drop(words);
                shrink_back(res, before);
                return Err(pyerr(err));
            }
        };
        let native_ns = unit == "ns" && count == 1;
        for (i, raw) in values.enumerate() {
            if raw == datetime::NAT {
                ns.push(0);
            } else {
                if let Some(w) = words.as_mut() {
                    w[i / 64] |= 1u64 << (i % 64);
                }
                let val = if native_ns {
                    raw
                } else {
                    match datetime::datetime64_to_ns(raw, unit, count) {
                        Ok(v) => v,
                        Err(err) => {
                            drop(ns);
                            drop(words);
                            shrink_back(res, before);
                            return Err(pyerr(err));
                        }
                    }
                };
                ns.push(val);
            }
        }
        let validity = finish_validity_words(words, len, res)?;
        let buf = finish_vec_carved(ns, res, "datetime values")?;
        Column::from_datetime_buffer(buf, validity).map_err(pyerr)
    }
    match counts.values() {
        NumpyValues::Regular(values) if unit == "ns" && count == 1 => {
            let len = values.len();
            let has_nat = values.contains(&datetime::NAT);
            let before = res.logical_bytes();
            let mut words = if has_nat && len > 0 {
                let wc = len.div_ceil(64);
                let mut w =
                    try_alloc_exact_vec::<u64>(wc, res, "validity words").map_err(pyerr)?;
                w.resize(wc, 0);
                Some(w)
            } else {
                None
            };
            let mut ns = match try_alloc_exact_vec::<i64>(len, res, "datetime values") {
                Ok(v) => v,
                Err(err) => {
                    drop(words);
                    shrink_back(res, before);
                    return Err(pyerr(err));
                }
            };
            if let Some(w) = words.as_mut() {
                for (i, &raw) in values.iter().enumerate() {
                    if raw != datetime::NAT {
                        w[i / 64] |= 1u64 << (i % 64);
                        ns.push(raw);
                    } else {
                        ns.push(0);
                    }
                }
            } else {
                ns.extend_from_slice(values);
            }
            let validity = finish_validity_words(words, len, res)?;
            let buf = finish_vec_carved(ns, res, "datetime values")?;
            Column::from_datetime_buffer(buf, validity).map_err(pyerr)
        }
        NumpyValues::Regular(values) => read(values.iter().copied(), &unit, count, res),
        NumpyValues::Strided(values) => read(values, &unit, count, res),
    }
}

/// A datetime array-like's column funded directly on `res`.
pub(crate) fn datetime_array_like_column_in(
    obj: &Bound<'_, PyAny>,
    planned: Planned,
    res: &mut MemoryReservation,
) -> PyResult<Column> {
    let (values, conversion) = match obj
        .getattr_opt("values")?
        .filter(|values| values.is_instance_of::<PyUntypedArray>())
    {
        Some(values) => (values, ".values"),
        None => {
            let budget = match res.budget() {
                Some(budget) => budget,
                None => match planned {
                    Some(planned) => planned.open_budget()?,
                    None => crate::try_tracked()?,
                },
            };
            let _admitted = admit_cells(declared_cells(obj)?, 8, "NumPy values", &budget)?;
            let base = obj
                .getattr("dtype")?
                .getattr_opt("base")?
                .ok_or_else(column_value_error)?;
            (asarray(obj, Some(&base), planned)?, ASARRAY)
        }
    };
    let values = match planned {
        Some(planned) => planned.check_values(conversion, &values)?,
        None => converted_values(conversion, &values, NumpyKind::Instant, "a datetime64")?,
    };
    datetime_array_column(values, res)
}

/// What a conversion by NumPy's array protocol is called in a refusal.
const ASARRAY: &str = "numpy.asarray()";

/// What NumPy's array protocol makes of the array-like `obj`, keeping any
/// materialized Python list's slot reservation alive across `numpy.asanyarray`.
fn asarray<'py>(
    obj: &Bound<'py, PyAny>,
    dtype: Option<&Bound<'py, PyAny>>,
    planned: Planned,
) -> PyResult<Bound<'py, PyAny>> {
    let source = asarray_source(obj, planned)?;
    crate::scalar::numpy_module(obj.py())?.call_method1("asanyarray", (source.as_any(), dtype))
}

enum AsArraySource<'py> {
    Direct(Bound<'py, PyAny>),
    Listed(HeldPyList<'py>),
}

impl<'py> AsArraySource<'py> {
    fn as_any(&self) -> &Bound<'py, PyAny> {
        match self {
            Self::Direct(obj) => obj,
            Self::Listed(held) => held.as_any(),
        }
    }
}

/// The NumPy array of element kind `kind` the conversion `conversion` of an unplanned
/// array-like handed back.
fn converted_values<'a, 'py>(
    conversion: &str,
    values: &'a Bound<'py, PyAny>,
    kind: NumpyKind,
    what: &str,
) -> PyResult<&'a Bound<'py, PyUntypedArray>> {
    let array = values.cast::<PyUntypedArray>()?;
    if values.is_exact_instance_of::<PyUntypedArray>()
        && NumpyKind::of_dtype(&array.dtype()) == kind
    {
        return Ok(array);
    }
    Err(crate::errors::val_err(format!(
        "{what} array-like's {conversion} returned a {} of dtype {}, not {what} NumPy array",
        values.get_type().fully_qualified_name()?,
        array.dtype().str()?
    )))
}

/// What `numpy.asarray` converts `obj` from.
fn asarray_source<'py>(
    obj: &Bound<'py, PyAny>,
    planned: Planned,
) -> PyResult<AsArraySource<'py>> {
    // SAFETY: `obj` is a live Python object, borrowed for the call; the check runs no
    // Python code and cannot fail.
    let buffer = unsafe { pyo3::ffi::PyObject_CheckBuffer(obj.as_ptr()) } != 0;
    let protocol = buffer
        || obj.hasattr("__array__")?
        || obj.hasattr("__array_interface__")?
        || obj.hasattr("__array_struct__")?;
    if protocol || !is_sequence(obj)? {
        return Ok(AsArraySource::Direct(obj.clone()));
    }
    Ok(AsArraySource::Listed(listed(obj, planned)?))
}

/// A datetime array's raw counts as a view — int64 in the array's own byte order.
pub(crate) fn numpy_time_counts<'py>(
    array: &Bound<'py, PyUntypedArray>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = array.py();
    let order = char::from(array.dtype().byteorder()).to_string();
    let kwargs = pyo3::types::PyDict::new(py);
    kwargs.set_item(
        "dtype",
        numpy::dtype::<i64>(py).call_method1("newbyteorder", (order,))?,
    )?;
    kwargs.set_item("type", py.get_type::<PyUntypedArray>())?;
    ndarray_method(array.as_any(), "view", &[], Some(&kwargs))
}

/// `array` viewed as a base-class `ndarray`.
pub(crate) fn base_ndarray<'py>(array: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    ndarray_method(
        array,
        "view",
        &[array.py().get_type::<PyUntypedArray>().into_any()],
        None,
    )
}

/// A NumPy datetime64 / timedelta64 SCALAR of `kind` as `(unit, count, raw)`.
pub(crate) fn numpy_time_value(
    obj: &Bound<'_, PyAny>,
    kind: &str,
) -> Option<PyResult<(String, i64, i64)>> {
    let read = || -> PyResult<Option<(String, i64, i64)>> {
        if !is_numpy_time_scalar(obj, kind)? {
            return Ok(None);
        }
        let (unit, count) = numpy_time_dtype(&obj.getattr("dtype")?)?;
        let raw = obj
            .call_method1("astype", ("int64",))?
            .call_method0("item")?
            .extract::<i64>()?;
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
        "object" | "O" => {
            return Err(crate::pyerr(volas_core::VolasError::UnsupportedDType(
                "volas has no object dtype; use \"str\" for text columns".into(),
            )))
        }
        _ => {
            return Err(crate::pyerr(volas_core::VolasError::UnsupportedDType(
                format!("unknown dtype {s:?}"),
            )))
        }
    })
}

/// The epoch unit a `datetime64[...]` dtype string implies, or `None`.
pub(crate) fn datetime_unit_of(s: &str) -> Option<datetime::EpochUnit> {
    use volas_core::datetime::EpochUnit;

    if matches!(s, "datetime" | "datetime64") {
        return Some(EpochUnit::Nanoseconds);
    }
    let unit = s.strip_prefix("datetime64[")?.strip_suffix(']')?;
    EpochUnit::parse(unit).ok()
}

/// Parse a pandas-style `astype` dtype string into the core cast target.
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
    let Ok(array) = v.cast::<PyUntypedArray>() else {
        return Ok(false);
    };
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

/// Dtype for a missing scalar in a Series bitwise op.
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
            return Err(crate::errors::val_err(format!(
                "column conversion exceeded maximum nesting depth ({MAX_COERCE_DEPTH})"
            )));
        }
        Ok(Self(next))
    }
}

/// Require an exact Python `list` from an external conversion method (e.g. `tolist()`).
pub(crate) fn expect_list<'a, 'py>(
    raw: &'a Bound<'py, PyAny>,
    source: &str,
) -> PyResult<&'a Bound<'py, PyList>> {
    raw.cast_exact::<PyList>()
        .map_err(|_| crate::errors::type_err(format!("{source} must return a list")))
}

/// A NumPy masked array (`numpy.ma.MaskedArray`).
pub(crate) fn masked_array_column(
    v: &Bound<'_, PyAny>,
    budget: &mut MemoryBudget,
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
    budget: &mut MemoryBudget,
) -> PyResult<Column> {
    crate::frame_budget::materialize_input_in_budget(
        Inspected::inspect(v, mode, budget)?,
        column_name,
        None,
        budget,
    )
}

/// A `range`'s integers, read directly (an empty one is an empty float64 column:
/// [`Materializes::range`]), funded directly on `res`.
pub(crate) fn range_column_in(
    v: &Bound<'_, PyAny>,
    res: &mut MemoryReservation,
    budget: &MemoryBudget,
) -> PyResult<Column> {
    let len = v.len()?;
    let values = crate::sequence::sequence_with_funded(v, "int64 values", res, budget, |item| {
        Ok(std::ops::ControlFlow::Continue(Some(item.extract::<i64>()?)))
    })
    .map(Option::unwrap_or_default)
    .map_err(|error| {
        if error.is_instance_of::<PyOverflowError>(v.py()) {
            int64_overflow()
        } else {
            error
        }
    })?;
    match Materializes::range(len) {
        Materializes::To(DType::I64) => {
            let buf = finish_vec_carved(values, res, "int64 values")?;
            Column::from_i64_buffer(buf, Validity::dense()).map_err(pyerr)
        }
        _ => {
            let bytes = (values.capacity() as u128).saturating_mul(8);
            drop(values);
            res.shrink(bytes.min(u64::MAX as u128) as u64);
            Ok(Column::f64(Vec::new()))
        }
    }
}

/// How the values of an array-like or a sequence are read.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ValuesRoute {
    /// `datetime64` values, read through `.values` or `numpy.asarray`.
    Datetime,
    /// `object` values, listed by `tolist()`.
    Objects,
    /// Unsigned values, converted by `numpy.asarray` and widened.
    Unsigned,
    /// Integer, float, bool or text values, read item by item as the dtype decided.
    Items(DType),
    /// The items of a sequence whose dtype decides nothing, read by the sequence protocol.
    Listed,
}

impl ValuesRoute {
    pub(crate) fn of(
        v: &Bound<'_, PyAny>,
        rank: Option<usize>,
    ) -> PyResult<(Option<Self>, Materializes)> {
        match Materializes::array_like(v)? {
            Some(read) => Ok((Self::decided(v, read, rank)?, read)),
            None => Ok((is_sequence(v)?.then_some(Self::Listed), Materializes::Undecided)),
        }
    }

    fn decided(
        v: &Bound<'_, PyAny>,
        read: Materializes,
        rank: Option<usize>,
    ) -> PyResult<Option<Self>> {
        match read {
            Materializes::Refused(no) => Err(no.error()),
            Materializes::Undecided if rank != Some(1) => Err(column_rank_error()),
            Materializes::Undecided => Ok(Some(Self::Objects)),
            Materializes::To(DType::Datetime) => Ok(Some(Self::Datetime)),
            Materializes::To(_)
                if crate::array_like::dtype_kind(v)? == Some(NumpyKind::Unsigned) =>
            {
                Ok(Some(Self::Unsigned))
            }
            Materializes::To(dtype) if is_sequence(v)? => Ok(Some(Self::Items(dtype))),
            Materializes::To(_) => Ok(None),
        }
    }

    /// Read `v` by this route into a [`Column`] funded directly on `res`.
    pub(crate) fn read_in(
        self,
        v: &Bound<'_, PyAny>,
        depth: CoerceDepth,
        planned: Planned,
        res: &mut MemoryReservation,
    ) -> PyResult<Column> {
        let budget = match res.budget() {
            Some(budget) => budget,
            None => match planned {
                Some(planned) => planned.open_budget()?,
                None => crate::try_tracked()?,
            },
        };
        match self {
            Self::Datetime => datetime_array_like_column_in(v, planned, res),
            Self::Objects => {
                let _admitted = admit_cells(declared_cells(v)?, LIST_SLOT, "NumPy values", &budget)?;
                let raw = v.call_method0("tolist")?;
                let list = expect_list(&raw, "tolist()")?;
                check_planned(planned, list.len())?;
                depth.descend()?;
                list_to_column_in(list, planned, res)
            }
            Self::Unsigned => {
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
                let array = match planned {
                    Some(planned) => planned.check_values(ASARRAY, &raw)?,
                    None => converted_values(ASARRAY, &raw, NumpyKind::Unsigned, "an unsigned")?,
                };
                unsigned_ndarray_column(array, res)
            }
            Self::Items(dtype) => items_column(v, dtype, planned, res),
            Self::Listed => {
                let list = listed(v, planned)?;
                check_planned(planned, list.len())?;
                depth.descend()?;
                list_to_column_in(&list, planned, res)
            }
        }
    }
}

/// Stage 1: convert a 1-D NumPy ndarray (never a MaskedArray) into a [`Column`] funded on `res`.
pub(crate) fn plain_ndarray_to_column_in(
    array: &Bound<'_, PyUntypedArray>,
    depth: CoerceDepth,
    planned: Planned,
    res: &mut MemoryReservation,
) -> PyResult<Column> {
    let v = array.as_any();
    let (kind, itemsize) = (NumpyKind::of_dtype(&array.dtype()), array.dtype().itemsize());
    let budget = match res.budget() {
        Some(budget) => budget,
        None => match planned {
            Some(planned) => planned.open_budget()?,
            None => crate::try_tracked()?,
        },
    };
    match Materializes::numpy(kind, itemsize) {
        Materializes::Refused(no) => Err(no.error()),
        Materializes::To(DType::Datetime) => datetime_array_column(array, res),
        Materializes::To(DType::Utf8) => {
            crate::sequence::numpy_str_column_on(array, planned, res, &budget)
        }
        Materializes::To(DType::Bool) => {
            let bools = numpy_bools(v)?.ok_or_else(column_value_error)?;
            let buf = Buffer::try_from_slice_funded(&bools, res, "NumPy values").map_err(pyerr)?;
            Column::from_bool_buffer(buf, Validity::dense()).map_err(pyerr)
        }
        Materializes::To(DType::I64) if kind == NumpyKind::Unsigned => {
            unsigned_ndarray_column(array, res)
        }
        Materializes::To(DType::I64) if itemsize == 1 => narrow_signed_column::<i8>(array, res),
        Materializes::To(DType::I64) if itemsize == 2 => narrow_signed_column::<i16>(array, res),
        Materializes::To(dtype) => match native_numeric_column(
            v,
            dtype,
            planned.map_or(FloatNaNMode::Preserve, |source| source.mode()),
            res,
        )? {
            Some(col) => Ok(col),
            None => items_column(v, dtype, planned, res),
        },
        Materializes::Undecided => {
            let _admitted = admit_cells(Some(array.len()), LIST_SLOT, "NumPy values", &budget)?;
            if array.len() > 1 && array.strides()[0] == 0 {
                let idx = 0usize.into_pyobject(v.py())?.into_any();
                let first = ndarray_method(v, "item", &[idx], None)?;
                let cell = normalize_list_cell(&first)?.unwrap_or(first);
                if let Ok(s) = cell.cast::<pyo3::types::PyString>() {
                    return crate::sequence::repeated_str_column_on(s, array.len(), planned, res);
                }
            }
            let raw = ndarray_method(v, "tolist", &[], None)?;
            depth.descend()?;
            let list = expect_list(&raw, "tolist()")?;
            check_planned(planned, list.len())?;
            list_to_column_in(list, planned, res)
        }
    }
}

/// The items of the 1-D sequence `v` read as `dtype` directly on `res`.
fn items_column(
    v: &Bound<'_, PyAny>,
    dtype: DType,
    planned: Planned,
    res: &mut MemoryReservation,
) -> PyResult<Column> {
    if !is_sequence(v)? {
        return Err(column_value_error());
    }
    let listed = listed(v, planned)?;
    check_planned(planned, listed.len())?;
    let snap = SequenceSnapshot::from_list_carved(
        &listed,
        planned.map_or("sequence", |source| source.source()),
        res,
    )?;
    let col = crate::sequence::declared_column_in(snap.as_slice(), dtype, planned, res)?;
    snap.check_source_unchanged()?;
    Ok(col)
}

/// Stage 2: a column from the cells of a Python `list`, funded directly on `res`.
pub(crate) fn list_to_column_in(
    list: &Bound<'_, PyList>,
    planned: Planned,
    res: &mut MemoryReservation,
) -> PyResult<Column> {
    let source = planned.map_or("list", |source| source.source());
    let budget = match res.budget() {
        Some(budget) => budget,
        None => match planned {
            Some(planned) => planned.open_budget()?,
            None => crate::try_tracked()?,
        },
    };
    let snap = SequenceSnapshot::from_list_carved(list, source, res)?;
    let mode = planned.map_or(FloatNaNMode::Preserve, |source| source.mode());
    CellLayout::read_snapshot_in(&snap, mode, &budget)?.build_snapshot_in(&snap, planned, res)
}

pub(crate) fn normalize_list_cell<'py>(
    item: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Ok(array) = item.cast::<PyUntypedArray>() else {
        return Ok(None);
    };
    if array.ndim() != 0 {
        return Err(crate::errors::type_err("column list elements must be scalars"));
    }
    crate::cell_scalar::normalize_numpy_scalar(array).map(Some)
}

/// Copy a NumPy array of a width volas holds (float64, float32, int64, int32) into a
/// column of `dtype` directly on `res`.
fn native_numeric_column(
    v: &Bound<'_, PyAny>,
    dtype: DType,
    mode: FloatNaNMode,
    res: &mut MemoryReservation,
) -> PyResult<Option<Column>> {
    fn copy_float<T: Plain + volas_core::Element + Into<f64>>(
        input: crate::numpy_input::NumpyInput<'_, T>,
        zero: T,
        mode: FloatNaNMode,
        res: &mut MemoryReservation,
        build: fn(Buffer<T>, Validity) -> volas_core::Result<Column>,
    ) -> PyResult<Column> {
        let len = input.len();
        let has_na = mode == FloatNaNMode::AsNA
            && match input.values() {
                NumpyValues::Regular(s) => s.iter().any(|&v| mode.is_na(v)),
                NumpyValues::Strided(it) => it.clone().any(|v| mode.is_na(v)),
            };
        let before = res.logical_bytes();
        let mut words = if has_na && len > 0 {
            let wc = len.div_ceil(64);
            let mut w = try_alloc_exact_vec::<u64>(wc, res, "validity words").map_err(pyerr)?;
            w.resize(wc, 0);
            Some(w)
        } else {
            None
        };
        let mut out = match try_alloc_exact_vec::<T>(len, res, "NumPy values") {
            Ok(v) => v,
            Err(err) => {
                drop(words);
                shrink_back(res, before);
                return Err(pyerr(err));
            }
        };
        match (input.values(), words.as_mut()) {
            (NumpyValues::Regular(s), None) => out.extend_from_slice(s),
            (NumpyValues::Strided(it), None) => out.extend(it),
            (NumpyValues::Regular(s), Some(w)) => {
                for (i, &val) in s.iter().enumerate() {
                    if !mode.is_na(val) {
                        w[i / 64] |= 1u64 << (i % 64);
                        out.push(val);
                    } else {
                        out.push(zero);
                    }
                }
            }
            (NumpyValues::Strided(it), Some(w)) => {
                for (i, val) in it.enumerate() {
                    if !mode.is_na(val) {
                        w[i / 64] |= 1u64 << (i % 64);
                        out.push(val);
                    } else {
                        out.push(zero);
                    }
                }
            }
        }
        let validity = finish_validity_words(words, len, res)?;
        let buf = finish_vec_carved(out, res, "NumPy values")?;
        build(buf, validity).map_err(pyerr)
    }

    fn copy_int<T: Plain + volas_core::Element>(
        input: crate::numpy_input::NumpyInput<'_, T>,
        res: &mut MemoryReservation,
        build: fn(Buffer<T>, Validity) -> volas_core::Result<Column>,
    ) -> PyResult<Column> {
        let len = input.len();
        let mut out = try_alloc_exact_vec::<T>(len, res, "NumPy values").map_err(pyerr)?;
        match input.values() {
            NumpyValues::Regular(s) => out.extend_from_slice(s),
            NumpyValues::Strided(it) => out.extend(it),
        }
        let buf = finish_vec_carved(out, res, "NumPy values")?;
        build(buf, Validity::dense()).map_err(pyerr)
    }

    Ok(match dtype {
        DType::F64 => numpy_input::<f64>(v)?
            .map(|a| copy_float(a, 0.0, mode, res, Column::from_f64_buffer))
            .transpose()?,
        DType::F32 => numpy_input::<f32>(v)?
            .map(|a| copy_float(a, 0.0, mode, res, Column::from_f32_buffer))
            .transpose()?,
        DType::I64 => numpy_input::<i64>(v)?
            .map(|a| copy_int(a, res, Column::from_i64_buffer))
            .transpose()?,
        DType::I32 => numpy_input::<i32>(v)?
            .map(|a| copy_int(a, res, Column::from_i32_buffer))
            .transpose()?,
        _ => unreachable!("a NumPy-native width is float64, float32, int64 or int32"), // LCOV_EXCL_LINE
    })
}

/// Widen a signed NumPy dtype narrower than volas's smallest integer column directly on `res`.
fn narrow_signed_column<T: Plain + Into<i64>>(
    array: &Bound<'_, PyUntypedArray>,
    res: &mut MemoryReservation,
) -> PyResult<Column> {
    let input = numpy_input::<T>(array.as_any())?.ok_or_else(column_value_error)?;
    let mut out = try_alloc_exact_vec::<i64>(input.len(), res, "NumPy values").map_err(pyerr)?;
    match input.values() {
        NumpyValues::Regular(s) => out.extend(s.iter().map(|&v| v.into())),
        NumpyValues::Strided(it) => out.extend(it.map(Into::into)),
    }
    let buf = finish_vec_carved(out, res, "NumPy values")?;
    Column::from_i64_buffer(buf, Validity::dense()).map_err(pyerr)
}

/// The refusal of a `bytes`, `bytearray` or `memoryview` given as column values.
pub(crate) fn binary_column_error() -> PyErr {
    crate::pyerr(volas_core::VolasError::UnsupportedDType(
        "bytes have no volas dtype; decode them to str, or pass a list of integers".into(),
    ))
}

/// Widen a 1-D unsigned NumPy array (`uint8`/`uint16`/`uint32`/`uint64`) into an
/// exact `int64` column directly on `res`.
fn unsigned_ndarray_column(
    array: &Bound<'_, PyUntypedArray>,
    res: &mut MemoryReservation,
) -> PyResult<Column> {
    let v = array.as_any();
    let before = res.logical_bytes();
    let out = if let Some(a) = numpy_input::<u32>(v)? {
        let mut out = try_alloc_exact_vec::<i64>(a.len(), res, "NumPy values").map_err(pyerr)?;
        match a.values() {
            NumpyValues::Regular(s) => out.extend(s.iter().map(|&x| i64::from(x))),
            NumpyValues::Strided(it) => out.extend(it.map(i64::from)),
        }
        out
    } else if let Some(a) = numpy_input::<u16>(v)? {
        let mut out = try_alloc_exact_vec::<i64>(a.len(), res, "NumPy values").map_err(pyerr)?;
        match a.values() {
            NumpyValues::Regular(s) => out.extend(s.iter().map(|&x| i64::from(x))),
            NumpyValues::Strided(it) => out.extend(it.map(i64::from)),
        }
        out
    } else if let Some(a) = numpy_input::<u8>(v)? {
        let mut out = try_alloc_exact_vec::<i64>(a.len(), res, "NumPy values").map_err(pyerr)?;
        match a.values() {
            NumpyValues::Regular(s) => out.extend(s.iter().map(|&x| i64::from(x))),
            NumpyValues::Strided(it) => out.extend(it.map(i64::from)),
        }
        out
    } else {
        let Some(a) = numpy_input::<u64>(v)? else {
            return Err(column_rank_error()); // LCOV_EXCL_LINE
        };
        let mut out = try_alloc_exact_vec::<i64>(a.len(), res, "NumPy values").map_err(pyerr)?;
        let fill: PyResult<()> = match a.values() {
            NumpyValues::Regular(s) => s.iter().try_for_each(|&x| {
                out.push(i64::try_from(x).map_err(|_| int64_overflow())?);
                Ok(())
            }),
            NumpyValues::Strided(mut it) => it.try_for_each(|x| {
                out.push(i64::try_from(x).map_err(|_| int64_overflow())?);
                Ok(())
            }),
        };
        if let Err(err) = fill {
            drop(out);
            shrink_back(res, before);
            return Err(err);
        }
        out
    };
    let buf = finish_vec_carved(out, res, "NumPy values")?;
    Column::from_i64_buffer(buf, Validity::dense()).map_err(pyerr)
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
