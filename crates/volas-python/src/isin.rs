//! `Series.isin` / `DataFrame.isin` element-wise admission following `==`
//! ([`CellScalar::comparison`] and [`volas_core::column::pair::check_comparable_dtypes`]).

use numpy::{PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyFrozenSet, PyList, PyModule, PyRange, PySet};
use volas_core::column::pair::check_comparable_dtypes;
use volas_core::materialization::MemoryBudget;
use volas_core::{Column, DType};

use crate::array_like::{is_float_nan, NumpyKind};
use crate::cell_scalar::{parse_datetime_text_eq, CellScalar, DatetimeTextEq};
use crate::coerce::ValuesRoute;
use crate::errors::pyerr;
use crate::series::PySeries;

const VALUES: &str = "isin values";

/// Prepared `isin` source, evaluated once per call before admitting each target dtype.
pub(crate) enum IsInSource<'py> {
    Items {
        items: Bound<'py, PyList>,
        nan_as_na: bool,
    },
    WideInts {
        values: Bound<'py, PyAny>,
        arrow_scalars: bool,
        nan_as_na: bool,
    },
    Missing { nonempty: bool },
    TypedColumn(Column),
}

/// Keep object values as independent scalar operands so each follows `==`.
/// Keep uint64 values exact until each scalar has been admitted for the target.
pub(crate) fn prepare_isin_source<'py>(
    values: &Bound<'py, PyAny>,
    budget: &mut MemoryBudget,
) -> PyResult<IsInSource<'py>> {
    if values.is_instance_of::<PySet>() || values.is_instance_of::<PyFrozenSet>() {
        return list_isin_source(values, budget);
    }
    if let Some(pd) = crate::array_like::loaded_module(values.py(), "pandas")? {
        if crate::pandas::is_pandas_input(&pd, values)? {
            let dtype = pandas_isin_dtype(&pd, values)?
                .ok_or_else(|| isin_values_type_error(values))?;
            if crate::array_like::is_uint64_dtype(&dtype)? {
                return Ok(IsInSource::WideInts {
                    values: crate::pandas::pandas_array(values)?,
                    arrow_scalars: false,
                    nan_as_na: true,
                });
            }
            if dtype.cast::<numpy::PyArrayDescr>().is_ok_and(|descr| {
                NumpyKind::of_dtype(descr) == NumpyKind::Object
            }) {
                return list_object_source(values, true, budget);
            }
            return materialize_typed_source(values, budget);
        }
    }
    if values.is_instance_of::<PySeries>() {
        return materialize_typed_source(values, budget);
    }
    let chunked = crate::arrow::chunked_array_module(values)?;
    if chunked.is_some() || values.hasattr("__arrow_c_array__")? {
        let pa = match chunked {
            Some(pa) => Some(pa),
            None => crate::array_like::loaded_module(values.py(), "pyarrow")?,
        };
        if let Some(pa) = pa {
            if let Some(source) = prepare_arrow_isin_source(&pa, values)? {
                return Ok(source);
            }
        }
        return materialize_typed_source(values, budget);
    }
    let rank = crate::array_like::rank(values)?;
    if rank.is_some_and(|rank| rank != 1) {
        return Err(isin_values_type_error(values));
    }
    if let Ok(array) = values.cast::<PyUntypedArray>() {
        let dtype = array.dtype();
        if crate::array_like::is_uint64_dtype(dtype.as_any())? {
            return Ok(IsInSource::WideInts {
                values: values.clone(),
                arrow_scalars: false,
                nan_as_na: false,
            });
        }
        if NumpyKind::of_dtype(&dtype) == NumpyKind::Object {
            return list_object_source(values, false, budget);
        }
        return materialize_typed_source(values, budget);
    }
    if values.is_instance_of::<PyRange>() {
        if range_needs_wide_ints(values)? {
            return Ok(IsInSource::WideInts {
                values: values.clone(),
                arrow_scalars: false,
                nan_as_na: false,
            });
        }
        return materialize_typed_source(values, budget);
    }
    if let Some(dtype) = values.getattr_opt("dtype")? {
        if crate::array_like::is_uint64_dtype(&dtype)? {
            return Ok(IsInSource::WideInts {
                values: values.clone(),
                arrow_scalars: false,
                nan_as_na: false,
            });
        }
    }
    match ValuesRoute::of(values, rank)?.0 {
        Some(ValuesRoute::Listed) => list_isin_source(values, budget),
        Some(ValuesRoute::Objects) => list_object_source(values, false, budget),
        Some(_) => materialize_typed_source(values, budget),
        None => Err(isin_values_type_error(values)),
    }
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

fn prepare_arrow_isin_source<'py>(
    pa: &Bound<'py, PyModule>,
    values: &Bound<'py, PyAny>,
) -> PyResult<Option<IsInSource<'py>>> {
    let Some(dtype) = values.getattr_opt("type")? else { return Ok(None) };
    if !dtype.is_instance(&pa.getattr("DataType")?)? {
        return Ok(None);
    }
    if pa.getattr("types")?.call_method1("is_null", (&dtype,))?.is_truthy()? {
        return Ok(Some(IsInSource::Missing { nonempty: values.len()? != 0 }));
    }
    if crate::array_like::is_arrow_uint64(pa, &dtype)? {
        return Ok(Some(IsInSource::WideInts {
            values: values.clone(),
            arrow_scalars: true,
            nan_as_na: false,
        }));
    }
    Ok(None)
}

fn materialize_typed_source<'py>(
    values: &Bound<'py, PyAny>,
    budget: &mut MemoryBudget,
) -> PyResult<IsInSource<'py>> {
    let input = crate::frame_input::PyColumnPlan::inspect(values, None)?;
    let borrowed = input.budget().borrowed;
    let column = crate::frame_budget::materialize_input_in_budget(input, None, None, budget)?;
    if !borrowed {
        charge_probe_bytes(budget, column.len(), column.allocated_bytes())?;
    }
    Ok(IsInSource::TypedColumn(column))
}

fn charge_probe_bytes(budget: &mut MemoryBudget, len: usize, bytes: u128) -> PyResult<()> {
    let mut scope = budget.scope();
    scope.charge_persistent(len, bytes, VALUES).map_err(pyerr)?;
    scope.commit();
    Ok(())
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

fn list_isin_source<'py>(
    values: &Bound<'py, PyAny>,
    budget: &mut MemoryBudget,
) -> PyResult<IsInSource<'py>> {
    if let Ok(items) = values.cast::<PyList>() {
        return Ok(IsInSource::Items { items: items.clone(), nan_as_na: false });
    }
    let len = crate::sequence::declared_cells(values)?
        .ok_or_else(|| isin_values_type_error(values))?;
    let mut scope = budget.scope();
    scope.charge_persistent(len, len as u128 * crate::sequence::LIST_SLOT as u128, VALUES)
        .map_err(pyerr)?;
    let items = PyList::empty(values.py());
    for item in values.try_iter()? {
        if items.len() == len {
            return Err(crate::errors::val_err(format!(
                "isin values grew past {len} rows after admission"
            )));
        }
        items.append(item?)?;
    }
    scope.commit();
    Ok(IsInSource::Items { items, nan_as_na: false })
}

fn list_object_source<'py>(
    values: &Bound<'py, PyAny>,
    nan_as_na: bool,
    budget: &mut MemoryBudget,
) -> PyResult<IsInSource<'py>> {
    let len = crate::sequence::declared_cells(values)?
        .ok_or_else(|| isin_values_type_error(values))?;
    let mut scope = budget.scope();
    let role = if values.cast::<PyUntypedArray>().is_ok() { "NumPy values" } else { VALUES };
    scope.charge_persistent(len, len as u128 * crate::sequence::LIST_SLOT as u128, role)
        .map_err(pyerr)?;
    let raw = values.call_method0("tolist")?;
    let items = raw.cast_into::<PyList>().map_err(|_| {
        crate::errors::val_err("object array-like tolist() did not return a list")
    })?;
    check_isin_list_len(&items, len)?;
    scope.commit();
    Ok(IsInSource::Items { items, nan_as_na })
}

fn range_needs_wide_ints(values: &Bound<'_, PyAny>) -> PyResult<bool> {
    let len = values.len()?;
    if len == 0 {
        return Ok(false);
    }
    for idx in [0, len - 1] {
        let item = values.get_item(idx)?.cast_into::<pyo3::types::PyInt>()?;
        if !matches!(crate::array_like::py_int_range(&item), crate::array_like::PyIntRange::Exact(_)) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Admit a prepared `isin` lookup source for a column of `target` dtype, using the
/// exact same per-element admission as `==` ([`CellScalar::comparison`]).
pub(crate) fn admit_isin_source(
    target: DType,
    source: &IsInSource<'_>,
    budget: &mut MemoryBudget,
) -> PyResult<Vec<Column>> {
    let probes = match source {
        IsInSource::TypedColumn(col) => {
            if target != DType::Datetime || col.dtype() != DType::Utf8 {
                check_comparable_dtypes(target, col.dtype()).map_err(pyerr)?;
                return Ok(vec![col.clone()]);
            }
            parse_datetime_text_probe(col, budget)?
        }
        IsInSource::Missing { nonempty } => {
            if *nonempty { vec![missing_probe(target, 0, budget)?] } else { Vec::new() }
        }
        IsInSource::WideInts { values, arrow_scalars, nan_as_na } => {
            admit_isin_wide_ints(target, values, *arrow_scalars, *nan_as_na, budget)?
        }
        IsInSource::Items { items, nan_as_na } => {
            build_isin_probes_from_items(target, items, *nan_as_na, budget)?
        }
    };
    charge_probe_bytes(budget, probes.iter().map(Column::len).sum(),
        probes.iter().map(Column::allocated_bytes).sum())?;
    Ok(probes)
}

fn admit_isin_wide_ints(
    target: DType,
    values: &Bound<'_, PyAny>,
    arrow_scalars: bool,
    nan_as_na: bool,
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
            VALUES,
        )
        .map_err(pyerr)?;
    let mut i64s = Vec::new();
    let mut f64s = Vec::new();
    let mut has_na = false;
    let mut visit = |item: Bound<'_, PyAny>| -> PyResult<()> {
        let scalar = CellScalar::of(&item)?;
        if nan_as_na && is_float_nan(scalar.value()) {
            has_na = true;
            return Ok(());
        }
        let cell = scalar.comparison(target)?;
        push_numeric_comparison_cell(&cell, &mut i64s, &mut f64s, &mut has_na, len, budget)
    };
    if nan_as_na {
        // Index the backing array directly: a Categorical with missing codes can
        // otherwise expand uint64 categories to float64 and round before comparison.
        for row in 0..len {
            visit(values.get_item(row)?)?;
        }
    } else {
        for (row, item) in values.try_iter()?.enumerate() {
            if row == len {
                return Err(crate::errors::val_err(format!(
                    "isin values grew past {len} rows after admission"
                )));
            }
            let item = item?;
            visit(if arrow_scalars { item.call_method0("as_py")? } else { item })?;
        }
    }
    build_numeric_isin_probes(target, i64s, f64s, has_na, budget)
}

fn admit_isin_uint64_input(
    target: DType,
    input: &crate::numpy_input::NumpyInput<'_, u64>,
    budget: &mut MemoryBudget,
) -> PyResult<Vec<Column>> {
    let len = input.len();
    let workspace = budget.workspace(VALUES);
    workspace.check(len, len as u128 * 8).map_err(pyerr)?;
    let mut i64_count = 0usize;
    for value in input.iter() {
        if value <= i64::MAX as u64 {
            i64_count += 1;
        } else {
            volas_core::numeric::exact_into(
                volas_core::numeric::ExactValue::Int(i128::from(value)),
                volas_core::numeric::ExactTarget::F64,
            )
            .map_err(pyerr)?;
        }
    }
    let mut i64s = workspace.alloc_vec(i64_count, 0).map_err(pyerr)?;
    let mut f64s = workspace
        .alloc_vec(len - i64_count, i64s.capacity() as u128 * 8)
        .map_err(pyerr)?;
    for value in input.iter() {
        if value <= i64::MAX as u64 {
            i64s.push(value as i64);
        } else {
            f64s.push(value as f64);
        }
    }
    build_numeric_isin_probes(target, i64s, f64s, false, budget)
}

fn push_numeric_comparison_cell(
    cell: &Column,
    i64s: &mut Vec<i64>,
    f64s: &mut Vec<f64>,
    has_na: &mut bool,
    rows: usize,
    budget: &MemoryBudget,
) -> PyResult<()> {
    if !cell.is_valid(0) {
        *has_na = true;
        return Ok(());
    }
    match cell.view() {
        volas_core::ColumnView::I64(v, _) => push_probe(i64s, v[0], f64s.capacity(), rows, budget),
        volas_core::ColumnView::I32(v, _) => push_probe(i64s, i64::from(v[0]), f64s.capacity(), rows, budget),
        volas_core::ColumnView::Bool(v, _) => push_probe(i64s, i64::from(v[0]), f64s.capacity(), rows, budget),
        volas_core::ColumnView::F64(v, _) => push_probe(f64s, v[0], i64s.capacity(), rows, budget),
        volas_core::ColumnView::F32(v, _) => push_probe(f64s, f64::from(v[0]), i64s.capacity(), rows, budget),
        _ => unreachable!("numeric/bool CellScalar::comparison yields numeric, bool, or NA"),
    }
}

fn push_probe<T>(
    out: &mut Vec<T>, value: T, sibling_capacity: usize, rows: usize, budget: &MemoryBudget,
) -> PyResult<()> {
    if out.len() == out.capacity() {
        volas_core::grow_vec_with_base(budget, sibling_capacity as u128 * 8, out, rows, VALUES)
            .map_err(pyerr)?;
    }
    out.push(value);
    Ok(())
}

fn build_numeric_isin_probes(
    target: DType,
    i64s: Vec<i64>,
    f64s: Vec<f64>,
    has_na: bool,
    budget: &mut MemoryBudget,
) -> PyResult<Vec<Column>> {
    let mut probes = Vec::new();
    let live = (i64s.capacity() as u128 + f64s.capacity() as u128) * 8;
    if !i64s.is_empty() {
        probes.push(Column::i64(i64s));
    }
    if !f64s.is_empty() {
        probes.push(Column::f64(f64s));
    }
    if has_na {
        probes.push(missing_probe(target, live, budget)?);
    }
    Ok(probes)
}

fn missing_probe(target: DType, live: u128, budget: &mut MemoryBudget) -> PyResult<Column> {
    let mut plan = volas_core::MaterializationPlan::new(VALUES, 1);
    let slot = plan.push(
        Column::na_buffer_kind(target, 1),
        volas_core::SharingMode::Owned,
        volas_core::Lifetime::Persistent,
    );
    let mut work = budget.workspace(VALUES).sub_budget(1, live).map_err(pyerr)?;
    let mut scope = work.scope();
    let mut admitted = plan.admit(&mut scope).map_err(pyerr)?;
    let probe = Column::na_of_admitted(target, 1, &mut admitted, slot).map_err(pyerr)?;
    admitted.finish();
    Ok(probe)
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
            let mut instants = datetime_probe_slots(expected, budget)?;
            let mut has_na = false;
            for idx in 0..expected {
                check_isin_list_len(items, expected)?;
                let item = items.get_item(idx)?;
                let scalar = CellScalar::of(&item)?;
                if scalar.is_missing_symbol() || (nan_as_na && is_float_nan(scalar.value())) {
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
            build_datetime_probes(instants, has_na, budget)
        }
        DType::Utf8 => build_string_probes(items, nan_as_na, budget),
        DType::I64 | DType::I32 | DType::F64 | DType::F32 | DType::Bool => {
            budget
                .check_transient(
                    expected,
                    (expected as u128).saturating_mul(std::mem::size_of::<i64>() as u128),
                    VALUES,
                )
                .map_err(pyerr)?;
            let mut i64s = Vec::new();
            let mut f64s = Vec::new();
            let mut has_na = false;
            for idx in 0..expected {
                check_isin_list_len(items, expected)?;
                let item = items.get_item(idx)?;
                let scalar = CellScalar::of(&item)?;
                if nan_as_na && is_float_nan(scalar.value()) {
                    has_na = true;
                    continue;
                }
                let cell = scalar.comparison(target)?;
                push_numeric_comparison_cell(&cell, &mut i64s, &mut f64s, &mut has_na, expected, budget)?;
            }
            check_isin_list_len(items, expected)?;
            build_numeric_isin_probes(target, i64s, f64s, has_na, budget)
        }
    }
}

fn build_string_probes(
    items: &Bound<'_, PyList>,
    nan_as_na: bool,
    budget: &mut MemoryBudget,
) -> PyResult<Vec<Column>> {
    let expected = items.len();
    let mut rows = 0usize;
    let mut payload = 0usize;
    let mut has_na = false;
    for idx in 0..expected {
        check_isin_list_len(items, expected)?;
        let item = items.get_item(idx)?;
        let scalar = CellScalar::of(&item)?;
        if scalar.is_missing_symbol() {
            scalar.require_missing_operand_dtype(DType::Utf8)?;
            has_na = true;
        } else if nan_as_na && is_float_nan(scalar.value()) {
            has_na = true;
        } else if let Some(text) = scalar.text()? {
            rows += 1;
            payload = payload.checked_add(text.to_cow()?.len())
                .ok_or_else(|| pyerr(volas_core::materialization::capacity_overflow(VALUES)))?;
        } else {
            scalar.comparison(DType::Utf8)?;
        }
    }
    check_isin_list_len(items, expected)?;
    let mut probes = Vec::new();
    if rows != 0 {
        let mut plan = volas_core::MaterializationPlan::new(VALUES, rows);
        let slot = plan.push(
            volas_core::BufferKind::StrColumn {
                rows, spare_rows: 0, payload_bytes: payload as u128, spare_bytes: 0,
                validity: volas_core::ValiditySpec::None,
            },
            volas_core::SharingMode::Owned,
            volas_core::Lifetime::Persistent,
        );
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope).map_err(pyerr)?;
        let mut strings = admitted.alloc_str_builder(slot, rows, 0, payload, 0).map_err(pyerr)?;
        let mut remaining_rows = rows;
        let mut remaining_bytes = payload;
        for idx in 0..expected {
            check_isin_list_len(items, expected)?;
            let item = items.get_item(idx)?;
            let scalar = CellScalar::of(&item)?;
            if let Some(text) = scalar.text()? {
                let text = text.to_cow()?;
                remaining_rows = remaining_rows.checked_sub(1).ok_or_else(|| {
                    crate::errors::val_err("isin values changed the number of strings after admission")
                })?;
                remaining_bytes = remaining_bytes.checked_sub(text.len()).ok_or_else(|| {
                    crate::errors::val_err("isin values grew past their admitted string bytes")
                })?;
                strings.push(&text);
            }
        }
        check_isin_list_len(items, expected)?;
        if remaining_rows != 0 || remaining_bytes != 0 {
            return Err(crate::errors::val_err("isin values changed their string data after admission"));
        }
        probes.push(Column::from_str_buffer(strings.finish(), volas_core::Validity::dense()).map_err(pyerr)?);
        admitted.finish();
    }
    if has_na {
        let live = probes.iter().map(Column::allocated_bytes).sum();
        probes.push(missing_probe(DType::Utf8, live, budget)?);
    }
    Ok(probes)
}

/// Admit the instant buffer before parsing either a list or a typed string column.
fn datetime_probe_slots(rows: usize, budget: &MemoryBudget) -> PyResult<Vec<i64>> {
    budget.workspace(VALUES).alloc_vec(rows, 0).map_err(pyerr)
}

fn build_datetime_probes(
    instants: Vec<i64>, has_na: bool, budget: &mut MemoryBudget,
) -> PyResult<Vec<Column>> {
    let mut probes = Vec::new();
    if !instants.is_empty() {
        probes.push(Column::datetime(instants).map_err(pyerr)?);
    }
    if has_na {
        let live = probes.iter().map(Column::allocated_bytes).sum();
        probes.push(missing_probe(DType::Datetime, live, budget)?);
    }
    Ok(probes)
}

fn parse_datetime_text_probe(probe: &Column, budget: &mut MemoryBudget) -> PyResult<Vec<Column>> {
    let volas_core::ColumnView::Str(strings, validity) = probe.view() else {
        unreachable!("only Utf8 probes reach parse_datetime_text_probe");
    };
    let mut instants = datetime_probe_slots(probe.len(), budget)?;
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
    build_datetime_probes(instants, has_na, budget)
}
