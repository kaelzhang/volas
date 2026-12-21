//! Shared source extraction for Series and frame membership.

use numpy::{PyArrayDescrMethods, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyFrozenSet, PyInt, PyList, PyModule, PyRange, PySet, PyString};
use volas_core::{
    DType, FloatNaNMode, MembershipInput, MembershipValue, MemoryBudget, MemoryReservation, Scalar,
};

use crate::array_like::NumpyKind;
use crate::cell_scalar::{normalize_cell, NormalizedCell};
use crate::coerce::ValuesRoute;
use crate::errors::pyerr;

const VALUES: &str = "isin values";

enum Source<'py> {
    Column,
    Arrow(Bound<'py, PyAny>),
    Items { values: Bound<'py, PyAny>, as_list: bool, mode: FloatNaNMode },
}

enum Probe {
    Scalar(Scalar),
    Text(String, Option<MemoryReservation>),
    DatetimeNs(i64),
    U64(u64),
    Integer { negative: bool, magnitude: Vec<u8>, _credit: MemoryReservation },
}

impl Probe {
    fn value(&self) -> MembershipValue<'_> {
        match self {
            Self::Scalar(value) => MembershipValue::Scalar(*value),
            Self::Text(text, _credit) => MembershipValue::Text(text),
            Self::DatetimeNs(ns) => MembershipValue::DatetimeNs(*ns),
            Self::U64(value) => MembershipValue::U64(*value),
            Self::Integer { negative, magnitude, .. } => MembershipValue::Integer {
                negative: *negative, magnitude_le: magnitude,
            },
        }
    }
}

pub(crate) fn with_membership<R>(
    values: &Bound<'_, PyAny>, budget: &mut MemoryBudget,
    run: impl FnOnce(&[MembershipInput<'_>], &mut MemoryBudget) -> volas_core::Result<R>,
) -> PyResult<R> {
    let out = match source(values)? {
        Source::Arrow(source) => {
            let options = volas_arrow::BudgetImportOptions { copy: true, nan_to_na: FloatNaNMode::Preserve };
            let (import, empty) = crate::arrow::column_import(&source, options, budget)?;
            match empty {
                Some(_) => {
                    drop(import);
                    run(&[], budget)
                }
                None => import.with_membership(budget, run),
            }
        }
        Source::Column => {
            let input = crate::frame_input::Inspected::inspect(values, None, budget)?;
            let column = crate::frame_budget::materialize_input_in_budget(input, None, Some(VALUES), budget)?;
            let _credit = crate::frame_budget::reserve_in_budget(
                budget,
                column.len(),
                column.allocated_bytes(),
                VALUES,
            )?;
            run(&[MembershipInput::Column(&column)], budget)
        }
        Source::Items { values, as_list, mode } => {
            let len = crate::sequence::declared_cells(&values)?
                .ok_or_else(|| isin_values_type_error(&values))?;
            let snap_budget = budget.ledger().open_budget();
            let (_snapshot, _text_credit, probes) = {
                let mut scope = budget.scope();
                let res = {
                    let mut sink = scope.sink(VALUES);
                    let _snapshot = sink.reserve(len, len as u128 * crate::sequence::LIST_SLOT as u128)
                        .map_err(pyerr)?;
                    let items = if as_list {
                        let list = values.call_method0("tolist")?.cast_into::<PyList>()?;
                        if list.len() != len {
                            return Err(crate::errors::val_err("isin values changed length during tolist()"));
                        }
                        list
                    } else {
                        PyList::empty(values.py())
                    };
                    let items = if as_list {
                        crate::sequence::SequenceSnapshot::from_list_in(&items, VALUES, &snap_budget)?
                    } else if let Ok(list) = values.cast_exact::<PyList>() {
                        crate::sequence::SequenceSnapshot::from_list_in(list, VALUES, &snap_budget)?
                    } else {
                        if mode == FloatNaNMode::AsNA {
                            // Read pandas integer-backed cells by position. Its iterator may
                            // promote a nullable categorical to float before yielding items.
                            for row in 0..len {
                                items.append(values.get_item(row)?)?;
                            }
                        } else {
                            for item in values.try_iter()? {
                                if items.len() == len {
                                    return Err(crate::errors::val_err("isin values grew during iteration"));
                                }
                                items.append(item?)?;
                            }
                        }
                        crate::sequence::SequenceSnapshot::from_list_in(&items, VALUES, &snap_budget)?
                    };
                    let mut utf8 = crate::sequence::Utf8Counter::default();
                    let (text_count, text_bytes) = preflight_text_bytes(items.as_slice(), &mut utf8)?;
                    let _text_credit = if text_count > 0 {
                        Some(sink.reserve(text_count, text_bytes).map_err(pyerr)?)
                    } else {
                        None
                    };
                    let mut prepaid_text_bytes = text_bytes;
                    let mut probes = sink.vec(items.as_slice().len()).map_err(pyerr)?;
                    for item in items.as_slice() {
                        let probe = read_probe(item, mode, &mut sink, &mut utf8, &mut prepaid_text_bytes)?;
                        probes.try_push(probe, &mut sink).map_err(pyerr)?;
                    }
                    items.check_source_unchanged()?;
                    (_snapshot, _text_credit, probes)
                };
                scope.commit();
                res
            };
            let input = {
                let mut scope = budget.scope();
                let input = {
                    let mut sink = scope.sink(VALUES);
                    let mut input = sink.vec(probes.len()).map_err(pyerr)?;
                    for probe in probes.as_slice() {
                        input.try_push(probe.value(), &mut sink).map_err(pyerr)?;
                    }
                    input
                };
                scope.commit();
                input
            };
            run(&[MembershipInput::Values(input.as_slice())], budget)
        }
    }.map_err(pyerr)?;
    Ok(out)
}

fn source<'py>(values: &Bound<'py, PyAny>) -> PyResult<Source<'py>> {
    let items = |values, as_list, mode| Source::Items { values, as_list, mode };
    let preserve = FloatNaNMode::Preserve;
    if values.is_instance_of::<PySet>() || values.is_instance_of::<PyFrozenSet>() {
        return Ok(items(values.clone(), false, preserve));
    }
    if let Some(pd) = crate::array_like::loaded_module(values.py(), "pandas")? {
        if crate::pandas::is_pandas_input(&pd, values)? {
            let dtype = pandas_isin_dtype(&pd, values)?.ok_or_else(|| isin_values_type_error(values))?;
            let declared = values.getattr("dtype")?;
            if declared.is_instance(&pd.getattr("ArrowDtype")?)? {
                let array = crate::pandas::pandas_array(values)?;
                let exported = array.call_method0("__arrow_array__")?;
                if exported.len()? != values.len()? || !exported.getattr("type")?.eq(declared.getattr("pyarrow_dtype")?)? {
                    return Err(crate::errors::val_err("isin values changed their pandas Arrow layout"));
                }
                return Ok(Source::Arrow(exported));
            }
            if is_uint64_dtype(&dtype)? {
                return Ok(items(crate::pandas::pandas_array(values)?, false, FloatNaNMode::AsNA));
            }
            if dtype.cast::<numpy::PyArrayDescr>().is_ok_and(|descr| NumpyKind::of_dtype(descr) == NumpyKind::Object) {
                return Ok(items(values.clone(), true, FloatNaNMode::AsNA));
            }
            return Ok(Source::Column);
        }
    }
    if values.is_instance_of::<crate::series::PySeries>() {
        return Ok(Source::Column);
    }
    if values.hasattr("__arrow_c_array__")? || crate::arrow::chunked_array_module(values)?.is_some() {
        return Ok(Source::Arrow(values.clone()));
    }
    let rank = crate::array_detect::rank(values)?;
    if rank.is_some_and(|rank| rank != 1) {
        return Err(isin_values_type_error(values));
    }
    if let Ok(array) = values.cast::<PyUntypedArray>() {
        let dtype = array.dtype();
        if is_uint64_dtype(dtype.as_any())? {
            return Ok(items(values.clone(), false, preserve));
        }
        if NumpyKind::of_dtype(&dtype) == NumpyKind::Object {
            return Ok(items(values.clone(), true, preserve));
        }
        return Ok(Source::Column);
    }
    if values.is_instance_of::<PyRange>()
        || values.getattr_opt("dtype")?.as_ref().map(is_uint64_dtype).transpose()?.unwrap_or(false)
    {
        return Ok(items(values.clone(), false, preserve));
    }
    match ValuesRoute::of(values, rank)?.0 {
        Some(ValuesRoute::Listed) => Ok(items(values.clone(), false, preserve)),
        Some(ValuesRoute::Objects) => Ok(items(values.clone(), true, preserve)),
        Some(_) => Ok(Source::Column),
        None => Err(isin_values_type_error(values)),
    }
}

/// Whether a declared dtype holds unsigned 64-bit integers, including pandas
/// nullable integers and Arrow dictionary values.
fn is_uint64_dtype(dtype: &Bound<'_, PyAny>) -> PyResult<bool> {
    if let Ok(descr) = dtype.cast::<numpy::PyArrayDescr>() {
        return Ok(NumpyKind::of_dtype(descr) == NumpyKind::Unsigned && descr.itemsize() == 8);
    }
    if crate::array_like::dtype_attr_kind(dtype)? == Some(NumpyKind::Unsigned) {
        if let Some(itemsize) = dtype.getattr_opt("itemsize")? {
            if itemsize.cast::<pyo3::types::PyInt>().is_ok_and(|n| {
                matches!(crate::array_like::py_int_range(n), crate::array_like::PyIntRange::Exact(8))
            }) {
                return Ok(true);
            }
        }
    }
    if let Some(pa_dt) = dtype.getattr_opt("pyarrow_dtype")? {
        return Ok(crate::arrow::arrow_probe_schema(&pa_dt)?.is_some_and(volas_arrow::ColumnSchema::is_uint64));
    }
    Ok(false)
}

fn preflight_text_bytes<'py>(
    items: &[Bound<'py, PyAny>],
    utf8: &mut crate::sequence::Utf8Counter<'py>,
) -> PyResult<(usize, u128)> {
    let mut count = 0usize;
    let mut bytes = 0u128;
    for item in items {
        if let Ok(text) = item.cast::<PyString>() {
            count += 1;
            bytes = bytes.saturating_add(utf8.count(text)? as u128);
        } else if let Ok(array) = item.cast::<PyUntypedArray>() {
            if array.ndim() == 0 && NumpyKind::of_dtype(&array.dtype()) == NumpyKind::Object {
                if let Ok(arr0) = array.cast::<numpy::PyArray0<Py<PyAny>>>() {
                    if let Some(cell) = arr0.get_owned([]) {
                        if let Ok(text) = cell.bind(item.py()).cast::<PyString>() {
                            count += 1;
                            bytes = bytes.saturating_add(utf8.count(text)? as u128);
                        }
                    }
                }
            }
        }
    }
    Ok((count, bytes))
}

fn read_probe<'py>(
    item: &Bound<'py, PyAny>,
    mode: FloatNaNMode,
    sink: &mut volas_core::AllocSink<'_, '_>,
    utf8: &mut crate::sequence::Utf8Counter<'py>,
    prepaid_text_bytes: &mut u128,
) -> PyResult<Probe> {
    let present = match normalize_cell(item)? {
        NormalizedCell::Missing => Scalar::NA(DType::F64),
        NormalizedCell::MissingInstant(_) => return Ok(Probe::DatetimeNs(volas_core::datetime::NAT)),
        NormalizedCell::Bool(value) => Scalar::Bool(value),
        NormalizedCell::Float(value) if value.is_nan() && mode == FloatNaNMode::AsNA => Scalar::NA(DType::F64),
        NormalizedCell::Float(value) => Scalar::F64(value),
        NormalizedCell::Int(value) => {
            if let Some(value) = crate::convert::try_py_int_i64(&value) {
                Scalar::I64(value)
            } else if let Ok(value) = value.extract::<u64>() {
                return Ok(Probe::U64(value));
            } else {
                return wide_integer(&value, sink);
            }
        }
        NormalizedCell::Text(text) => {
            let len = utf8.count(&text)? as u128;
            let extra = len.saturating_sub(*prepaid_text_bytes);
            *prepaid_text_bytes = prepaid_text_bytes.saturating_sub(len);
            let credit = if extra > 0 {
                Some(sink.reserve(1, extra).map_err(pyerr)?)
            } else {
                None
            };
            let text = crate::sequence::code_point_copy(&text, VALUES)?;
            return Ok(Probe::Text(text, credit));
        }
        NormalizedCell::Instant(value) => return crate::scalar::parse_ts(&value).map(Probe::DatetimeNs),
    };
    Ok(Probe::Scalar(present))
}

fn wide_integer(value: &Bound<'_, PyInt>, sink: &mut volas_core::AllocSink<'_, '_>) -> PyResult<Probe> {
    let ty = value.py().get_type::<PyInt>();
    let bits: usize = ty.getattr("bit_length")?.call1((value,))?.extract()?;
    let len = bits.div_ceil(8);
    let negative = ty.getattr("__lt__")?.call1((value, 0))?.is_truthy()?;
    let _temporary = sink.reserve(1, len as u128 * 3 + 128).map_err(pyerr)?;
    let credit = sink.reserve(1, len as u128).map_err(pyerr)?;
    let abs = ty.getattr("__abs__")?.call1((value,))?;
    let bytes = ty.getattr("to_bytes")?.call1((abs, len, "little"))?;
    let bytes = bytes.cast::<PyBytes>()?.as_bytes();
    let mut magnitude = Vec::new();
    crate::errors::reserve_exact_vec(&mut magnitude, len, VALUES)?;
    magnitude.extend_from_slice(bytes);
    Ok(Probe::Integer { negative, magnitude, _credit: credit })
}

fn pandas_isin_dtype<'py>(
    pd: &Bound<'py, PyModule>,
    values: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let mut dtype = values.getattr("dtype")?;
    if dtype.is_instance(&pd.getattr("CategoricalDtype")?)? {
        dtype = dtype.getattr("categories")?.getattr("dtype")?;
    }
    if dtype.is_instance(&pd.getattr("PeriodDtype")?)? || crate::pandas::interval_dtype(pd, &dtype)? {
        return Ok(None);
    }
    if !dtype.is_instance(&pd.getattr("ArrowDtype")?)? {
        if let Some(descr) = crate::pandas::resolve_numpy_descr(&dtype)? {
            return Ok(Some(descr.into_any()));
        }
    }
    Ok(Some(dtype))
}

fn isin_values_type_error(values: &Bound<'_, PyAny>) -> PyErr {
    let ty = values
        .get_type()
        .name()
        .map(|n| n.to_string())
        .unwrap_or_else(|_| "unknown".to_string());
    crate::errors::type_err(format!(
        "only list-like objects and sets are allowed to be passed to isin(), got {ty}"
    ))
}
