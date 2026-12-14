//! `Series.isin` / `DataFrame.isin` element-wise admission following `==`
//! ([`CellScalar::comparison`] and [`volas_core::column::pair::check_comparable_dtypes`]).

use pyo3::prelude::*;
use pyo3::types::{PyFrozenSet, PyList, PySet};
use volas_core::column::pair::check_comparable_dtypes;
use volas_core::materialization::MemoryBudget;
use volas_core::{Column, DType};

use crate::cell_scalar::{parse_datetime_text_eq, CellScalar, DatetimeTextEq};
use crate::coerce::pyany_to_column;
use crate::errors::pyerr;
use crate::series::PySeries;

/// Prepared `isin` lookup source, evaluated once per `Series.isin` / `DataFrame.isin` call.
pub(crate) enum IsInSource<'py> {
    Items {
        items: Bound<'py, PyList>,
        nan_as_na: bool,
    },
    WideInts {
        values: Bound<'py, PyAny>,
        arrow_scalars: bool,
    },
    TypedColumn(Column),
}

/// Classify `values` for `isin`: sized `set`/`frozenset`, untyped sequences, and 1-D
/// `object` arrays (including `object` `MaskedArray` and pandas `object` containers) are
/// kept as element lists so each element goes through [`CellScalar::comparison`] (matching
/// `==`); 1-D `uint64` containers (NumPy, pandas, PyArrow including dictionary-encoded
/// `uint64`) and out-of-`i64` `range` objects go through exact-`f64` admission; all other
/// typed containers (including pandas `Series`/`Index`/`ExtensionArray`/`category`)
/// materialize once via `pyany_to_column`.
pub(crate) fn prepare_isin_source<'py>(
    values: &Bound<'py, PyAny>,
    budget: &mut MemoryBudget,
) -> PyResult<IsInSource<'py>> {
    if values.is_instance_of::<PySet>() || values.is_instance_of::<PyFrozenSet>() {
        let len = values.len()?;
        budget
            .check_transient(
                len,
                (len as u128).saturating_mul(crate::sequence::LIST_SLOT as u128),
                "isin values",
            )
            .map_err(pyerr)?;
        let list = PyList::empty(values.py());
        let mut seen = 0usize;
        for item in values.try_iter()? {
            seen += 1;
            if seen > len {
                return Err(crate::errors::val_err(format!(
                    "set changed past {len} items after admission"
                )));
            }
            list.append(item?)?;
        }
        return Ok(IsInSource::Items {
            items: list,
            nan_as_na: false,
        });
    }
    if let Some(arrow_scalars) = classify_wide_int_source(values)? {
        return Ok(IsInSource::WideInts {
            values: values.clone(),
            arrow_scalars,
        });
    }
    if is_pandas_container(values)? {
        let is_object = values.getattr("dtype")?.cast::<numpy::PyArrayDescr>().is_ok_and(
            |descr| {
                crate::array_like::NumpyKind::of_dtype(descr)
                    == crate::array_like::NumpyKind::Object
            },
        );
        if is_object {
            return list_object_source(values, true, budget);
        }
        return Ok(IsInSource::TypedColumn(pyany_to_column(values, None)?));
    }
    match isin_untyped_route(values)? {
        Some(crate::coerce::ValuesRoute::Listed) => {
            let list = if let Ok(list) = values.cast::<PyList>() {
                list.clone()
            } else {
                crate::sequence::listed(values, None)?
            };
            Ok(IsInSource::Items {
                items: list,
                nan_as_na: false,
            })
        }
        Some(crate::coerce::ValuesRoute::Objects) => list_object_source(values, false, budget),
        _ => {
            if is_typed_isin_container(values)? {
                Ok(IsInSource::TypedColumn(pyany_to_column(values, None)?))
            } else {
                Err(isin_values_type_error(values))
            }
        }
    }
}

fn is_pandas_container(values: &Bound<'_, PyAny>) -> PyResult<bool> {
    let Some(pd) = crate::array_like::loaded_module(values.py(), "pandas")? else {
        return Ok(false);
    };
    crate::pandas::is_pandas_input(&pd, values)
}

fn is_typed_isin_container(values: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(values.is_instance_of::<PySeries>()
        || values.is_instance_of::<numpy::PyUntypedArray>()
        || values.is_instance_of::<pyo3::types::PyRange>()
        || values.hasattr("__arrow_c_array__")?
        || crate::arrow::chunked_array_module(values)?.is_some()
        || crate::array_like::dtype_kind(values)?.is_some())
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

fn list_object_source<'py>(
    values: &Bound<'py, PyAny>,
    nan_as_na: bool,
    budget: &mut MemoryBudget,
) -> PyResult<IsInSource<'py>> {
    if let Some(len) = crate::sequence::declared_cells(values)? {
        budget
            .check_transient(
                len,
                (len as u128).saturating_mul(crate::sequence::LIST_SLOT as u128),
                "NumPy values",
            )
            .map_err(pyerr)?;
    }
    let raw = values.call_method0("tolist")?;
    let list = raw.cast_into::<PyList>().map_err(|_| {
        crate::errors::val_err("object array-like tolist() did not return a list")
    })?;
    Ok(IsInSource::Items {
        items: list,
        nan_as_na,
    })
}

/// Return `Some(arrow_scalars)` when `values` is a 1-D `uint64` container (NumPy, pandas,
/// PyArrow) or an out-of-`i64` `range` that must be admitted element-wise like `==`.
fn classify_wide_int_source(values: &Bound<'_, PyAny>) -> PyResult<Option<bool>> {
    use numpy::{PyArrayDescrMethods, PyUntypedArrayMethods};

    if let Ok(array) = values.cast::<numpy::PyUntypedArray>() {
        if array.ndim() == 1 {
            let dtype = array.dtype();
            if crate::array_like::NumpyKind::of_dtype(&dtype)
                == crate::array_like::NumpyKind::Unsigned
                && dtype.itemsize() == 8
            {
                return Ok(Some(false));
            }
        }
        return Ok(None);
    }
    if let Some(pa) = crate::arrow::chunked_array_module(values)? {
        let ty = values.getattr("type")?;
        return Ok(crate::array_like::is_arrow_uint64(&pa, &ty)?.then_some(true));
    }
    if values.hasattr("__arrow_c_array__")? {
        if let Some(pa) = crate::array_like::loaded_module(values.py(), "pyarrow")? {
            if let Some(ty) = values.getattr_opt("type")? {
                if crate::array_like::is_arrow_uint64(&pa, &ty)? {
                    return Ok(Some(true));
                }
            }
        }
        return Ok(None);
    }
    if values.is_instance_of::<pyo3::types::PyRange>() {
        let len = values.len()?;
        if len > 0 {
            let first = values.get_item(0)?.cast_into::<pyo3::types::PyInt>()?;
            let last = values.get_item(len - 1)?.cast_into::<pyo3::types::PyInt>()?;
            let first_fits = matches!(
                crate::array_like::py_int_range(&first),
                crate::array_like::PyIntRange::Exact(_)
            );
            let last_fits = matches!(
                crate::array_like::py_int_range(&last),
                crate::array_like::PyIntRange::Exact(_)
            );
            if !first_fits || !last_fits {
                return Ok(Some(false));
            }
        }
        return Ok(None);
    }
    if values.is_instance_of::<PySeries>() {
        return Ok(None);
    }
    if crate::array_like::rank(values)?.is_some_and(|r| r != 1) {
        return Ok(None);
    }
    if crate::array_like::is_uint64_dtype(values)? {
        return Ok(Some(false));
    }
    Ok(None)
}

/// Admit a prepared `isin` lookup source for a column of `target` dtype, using the
/// exact same per-element admission as `==` ([`CellScalar::comparison`]).
pub(crate) fn admit_isin_source(
    target: DType,
    source: &IsInSource<'_>,
    budget: &mut MemoryBudget,
) -> PyResult<Vec<Column>> {
    match source {
        IsInSource::TypedColumn(col) => Ok(vec![admit_isin_probe(target, col)?.into_owned()]),
        IsInSource::WideInts {
            values,
            arrow_scalars,
        } => admit_isin_wide_ints(target, values, *arrow_scalars, budget),
        IsInSource::Items { items, nan_as_na } => {
            build_isin_probes_from_items(target, items, *nan_as_na, budget)
        }
    }
}

fn admit_isin_wide_ints(
    target: DType,
    values: &Bound<'_, PyAny>,
    arrow_scalars: bool,
    budget: &mut MemoryBudget,
) -> PyResult<Vec<Column>> {
    check_comparable_dtypes(target, DType::I64).map_err(pyerr)?;
    if !arrow_scalars && values.is_exact_instance_of::<numpy::PyUntypedArray>() {
        if let Some(input) = crate::numpy_input::numpy_input::<u64>(values)? {
            return admit_isin_uint64_input(target, &input, budget);
        }
    }
    let len = crate::sequence::declared_cells(values)?
        .ok_or_else(|| crate::errors::type_err("isin values must have a length"))?;
    if len == 0 {
        return Ok(Vec::new());
    }
    budget
        .check_transient(
            len,
            (len as u128).saturating_mul(std::mem::size_of::<i64>() as u128),
            "isin probe values",
        )
        .map_err(pyerr)?;
    let mut i64s = Vec::new();
    let mut f64s = Vec::new();
    let mut has_na = false;
    let mut seen = 0usize;
    for item in values.try_iter()? {
        let item = item?;
        let item = if arrow_scalars {
            item.call_method0("as_py")?
        } else {
            item
        };
        seen += 1;
        if seen > len {
            return Err(crate::errors::val_err(format!(
                "isin values grew past {len} rows after admission"
            )));
        }
        let scalar = CellScalar::of(&item)?;
        let cell = scalar.comparison(target)?;
        push_numeric_comparison_cell(&cell, &mut i64s, &mut f64s, &mut has_na)?;
    }
    build_numeric_isin_probes(target, i64s, f64s, has_na)
}

fn admit_isin_uint64_input(
    target: DType,
    input: &crate::numpy_input::NumpyInput<'_, u64>,
    budget: &mut MemoryBudget,
) -> PyResult<Vec<Column>> {
    use crate::numpy_input::NumpyValues;

    let len = input.len();
    if len == 0 {
        return Ok(Vec::new());
    }
    budget
        .check_transient(
            len,
            (len as u128).saturating_mul(std::mem::size_of::<i64>() as u128),
            "NumPy values",
        )
        .map_err(pyerr)?;

    let mut i64_count = 0usize;
    let mut f64_count = 0usize;
    let mut classify = |v: u64| -> PyResult<()> {
        if v <= i64::MAX as u64 {
            i64_count += 1;
        } else {
            volas_core::numeric::exact_into(
                volas_core::numeric::ExactValue::Int(i128::from(v)),
                volas_core::numeric::ExactTarget::F64,
            )
            .map_err(pyerr)?;
            f64_count += 1;
        }
        Ok(())
    };
    match input.values() {
        NumpyValues::Regular(values) => {
            for &v in values {
                classify(v)?;
            }
        }
        NumpyValues::Strided(values) => {
            for v in values {
                classify(v)?;
            }
        }
    }

    if f64_count == 0 {
        let i64s = input.map("NumPy values", |v| v as i64)?;
        return build_numeric_isin_probes(target, i64s, Vec::new(), false);
    }
    if i64_count == 0 {
        let f64s = input.map("NumPy values", |v| v as f64)?;
        return build_numeric_isin_probes(target, Vec::new(), f64s, false);
    }

    let mut i64s = volas_core::reserve_rows::<i64>(i64_count, "NumPy values").map_err(pyerr)?;
    let mut f64s = volas_core::reserve_rows::<f64>(f64_count, "NumPy values").map_err(pyerr)?;
    let mut push = |v: u64| {
        if v <= i64::MAX as u64 {
            i64s.push(v as i64);
        } else {
            f64s.push(v as f64);
        }
    };
    match input.values() {
        NumpyValues::Regular(values) => {
            for &v in values {
                push(v);
            }
        }
        NumpyValues::Strided(values) => {
            for v in values {
                push(v);
            }
        }
    }
    build_numeric_isin_probes(target, i64s, f64s, false)
}

fn push_numeric_comparison_cell(
    cell: &Column,
    i64s: &mut Vec<i64>,
    f64s: &mut Vec<f64>,
    has_na: &mut bool,
) -> PyResult<()> {
    if !cell.is_valid(0) {
        *has_na = true;
        return Ok(());
    }
    match cell.view() {
        volas_core::ColumnView::I64(v, _) => {
            i64s.try_reserve(1)
                .map_err(|_| crate::errors::memory_err("out of memory while building isin probe"))?;
            i64s.push(v[0]);
        }
        volas_core::ColumnView::I32(v, _) => {
            i64s.try_reserve(1)
                .map_err(|_| crate::errors::memory_err("out of memory while building isin probe"))?;
            i64s.push(i64::from(v[0]));
        }
        volas_core::ColumnView::Bool(v, _) => {
            i64s.try_reserve(1)
                .map_err(|_| crate::errors::memory_err("out of memory while building isin probe"))?;
            i64s.push(i64::from(v[0]));
        }
        volas_core::ColumnView::F64(v, _) => {
            f64s.try_reserve(1)
                .map_err(|_| crate::errors::memory_err("out of memory while building isin probe"))?;
            f64s.push(v[0]);
        }
        volas_core::ColumnView::F32(v, _) => {
            f64s.try_reserve(1)
                .map_err(|_| crate::errors::memory_err("out of memory while building isin probe"))?;
            f64s.push(f64::from(v[0]));
        }
        _ => unreachable!("numeric/bool CellScalar::comparison yields numeric, bool, or NA"),
    }
    Ok(())
}

fn build_numeric_isin_probes(
    target: DType,
    i64s: Vec<i64>,
    f64s: Vec<f64>,
    has_na: bool,
) -> PyResult<Vec<Column>> {
    let mut probes = Vec::new();
    if !i64s.is_empty() {
        probes.push(Column::i64(i64s));
    }
    if !f64s.is_empty() {
        probes.push(Column::f64(f64s));
    }
    if has_na {
        probes.push(Column::na_of(target, 1).map_err(pyerr)?);
    }
    Ok(probes)
}

fn check_isin_list_len(items: &Bound<'_, pyo3::types::PyList>, expected: usize) -> PyResult<()> {
    let actual = items.len();
    if actual != expected {
        return Err(crate::errors::val_err(format!(
            "list changed from {expected} to {actual} rows after admission"
        )));
    }
    Ok(())
}

fn build_isin_probes_from_items(
    target: DType,
    items: &Bound<'_, PyList>,
    nan_as_na: bool,
    budget: &mut MemoryBudget,
) -> PyResult<Vec<Column>> {
    let expected = items.len();
    if expected == 0 {
        return Ok(Vec::new());
    }
    match target {
        DType::Datetime => {
            let mut instants =
                volas_core::reserve_rows::<i64>(expected, "datetime isin probe").map_err(pyerr)?;
            let mut has_na = false;
            for idx in 0..expected {
                check_isin_list_len(items, expected)?;
                let item = items.get_item(idx)?;
                let scalar = CellScalar::of(&item)?;
                if scalar.is_missing_symbol() || (nan_as_na && scalar.is_float_nan()) {
                    has_na = true;
                    continue;
                }
                if let Some(text) = scalar.text()? {
                    match parse_datetime_text_eq(&text.to_cow()?)? {
                        DatetimeTextEq::Missing => has_na = true,
                        DatetimeTextEq::Exact(ns) => instants.push(ns),
                        DatetimeTextEq::Between => {}
                    }
                    continue;
                }
                let cell = scalar.comparison(DType::Datetime)?;
                if let volas_core::ColumnView::Datetime(v, validity) = cell.view() {
                    if validity.is_valid(0) {
                        instants.push(v[0]);
                    } else {
                        has_na = true;
                    }
                }
            }
            check_isin_list_len(items, expected)?;
            Ok(vec![build_datetime_probe(instants, has_na)?])
        }
        DType::Utf8 => {
            let mut total_bytes =
                (expected as u128).saturating_mul(std::mem::size_of::<usize>() as u128);
            let mut has_na = false;
            for idx in 0..expected {
                check_isin_list_len(items, expected)?;
                let item = items.get_item(idx)?;
                let scalar = CellScalar::of(&item)?;
                if scalar.is_missing_symbol() {
                    scalar.require_missing_operand_dtype(DType::Utf8)?;
                    has_na = true;
                    continue;
                }
                if nan_as_na && scalar.is_float_nan() {
                    has_na = true;
                    continue;
                }
                if let Some(text) = scalar.text()? {
                    total_bytes = total_bytes.saturating_add(text.to_cow()?.len() as u128);
                    budget
                        .check_transient(expected, total_bytes, "string bytes")
                        .map_err(pyerr)?;
                } else {
                    let _ = scalar.comparison(DType::Utf8)?;
                }
            }
            check_isin_list_len(items, expected)?;
            let mut strings = Vec::new();
            let mut copied_bytes =
                (expected as u128).saturating_mul(std::mem::size_of::<usize>() as u128);
            for idx in 0..expected {
                check_isin_list_len(items, expected)?;
                let item = items.get_item(idx)?;
                let scalar = CellScalar::of(&item)?;
                if let Some(text) = scalar.text()? {
                    let s = text.to_cow()?;
                    copied_bytes = copied_bytes.saturating_add(s.len() as u128);
                    if copied_bytes > total_bytes {
                        return Err(crate::errors::val_err(format!(
                            "list changed from {total_bytes} to {copied_bytes} bytes after admission"
                        )));
                    }
                    strings.try_reserve(1).map_err(|_| {
                        crate::errors::memory_err("out of memory while building isin probe")
                    })?;
                    strings.push(s.into_owned());
                }
            }
            let mut probes = Vec::new();
            if !strings.is_empty() {
                probes.push(Column::str(strings));
            }
            if has_na {
                probes.push(Column::na_of(DType::Utf8, 1).map_err(pyerr)?);
            }
            Ok(probes)
        }
        DType::I64 | DType::I32 | DType::F64 | DType::F32 | DType::Bool => {
            budget
                .check_transient(
                    expected,
                    (expected as u128).saturating_mul(std::mem::size_of::<i64>() as u128),
                    "isin probe values",
                )
                .map_err(pyerr)?;
            let mut i64s = Vec::new();
            let mut f64s = Vec::new();
            let mut has_na = false;
            for idx in 0..expected {
                check_isin_list_len(items, expected)?;
                let item = items.get_item(idx)?;
                let scalar = CellScalar::of(&item)?;
                if nan_as_na && scalar.is_float_nan() {
                    has_na = true;
                    continue;
                }
                let cell = scalar.comparison(target)?;
                push_numeric_comparison_cell(&cell, &mut i64s, &mut f64s, &mut has_na)?;
            }
            check_isin_list_len(items, expected)?;
            build_numeric_isin_probes(target, i64s, f64s, has_na)
        }
    }
}

/// Return the untyped sequence/object-array route for `values` if it does not declare
/// a concrete volas dtype (`list`, `tuple`, `deque`, or 1-D `object` ndarray / MaskedArray).
/// Typed containers (`Series`, typed `ndarray`, typed `MaskedArray`, Arrow, `range`,
/// typed pandas) return `Ok(None)`.
fn isin_untyped_route(
    values: &Bound<'_, PyAny>,
) -> PyResult<Option<crate::coerce::ValuesRoute>> {
    use numpy::PyUntypedArrayMethods;

    if values.is_instance_of::<PySeries>()
        || values.is_instance_of::<pyo3::types::PyRange>()
        || values.hasattr("__arrow_c_array__")?
        || crate::arrow::chunked_array_module(values)?.is_some()
    {
        return Ok(None);
    }
    if let Ok(array) = values.cast::<numpy::PyUntypedArray>() {
        if array.ndim() != 1 {
            return Ok(None);
        }
        return Ok(
            (crate::array_like::NumpyKind::of_dtype(&array.dtype())
                == crate::array_like::NumpyKind::Object)
                .then_some(crate::coerce::ValuesRoute::Objects),
        );
    }
    let rank = crate::array_like::rank(values)?;
    let (route, _) = crate::coerce::ValuesRoute::of(values, rank)?;
    Ok(route.filter(|r| {
        matches!(
            r,
            crate::coerce::ValuesRoute::Listed | crate::coerce::ValuesRoute::Objects
        )
    }))
}

/// Admit a typed probe column for `isin` on a column of `target` dtype, delegating
/// dtype-pair admission to [`check_comparable_dtypes`] so `isin` shares the core rule.
fn admit_isin_probe<'a>(
    target: DType,
    probe: &'a Column,
) -> PyResult<std::borrow::Cow<'a, Column>> {
    if target == DType::Datetime && probe.dtype() == DType::Utf8 {
        return parse_datetime_text_probe(probe).map(std::borrow::Cow::Owned);
    }
    check_comparable_dtypes(target, probe.dtype()).map_err(pyerr)?;
    Ok(std::borrow::Cow::Borrowed(probe))
}

fn build_datetime_probe(mut instants: Vec<i64>, has_na: bool) -> PyResult<Column> {
    if !has_na {
        return Column::datetime(instants).map_err(pyerr);
    }
    let valid_count = instants.len();
    instants.push(0);
    let validity = volas_core::Validity::from_valid_iter(
        valid_count + 1,
        (0..valid_count + 1).map(|i| i < valid_count),
    )
    .map_err(pyerr)?;
    Column::from_datetime_buffer(volas_core::Buffer::from_vec(instants), validity).map_err(pyerr)
}

fn parse_datetime_text_probe(probe: &Column) -> PyResult<Column> {
    let volas_core::ColumnView::Str(strings, validity) = probe.view() else {
        unreachable!("only Utf8 probes reach parse_datetime_text_probe");
    };
    let mut instants =
        volas_core::reserve_rows::<i64>(probe.len(), "datetime isin probe").map_err(pyerr)?;
    let mut has_na = false;
    for row in 0..probe.len() {
        if !validity.is_valid(row) {
            has_na = true;
            continue;
        }
        match parse_datetime_text_eq(strings.get(row))? {
            DatetimeTextEq::Missing => has_na = true,
            DatetimeTextEq::Exact(ns) => instants.push(ns),
            DatetimeTextEq::Between => {}
        }
    }
    build_datetime_probe(instants, has_na)
}
