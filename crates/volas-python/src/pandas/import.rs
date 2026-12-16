//! Whole pandas frame construction, including its separately labelled row axis.

use std::collections::HashMap;

use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;
use volas_core::{BudgetScope, DType, DataFrame, FloatNaNMode, Index, IndexKind, MemoryBudget, MemoryReservation, Tz};

use super::dtype::{declared_dtype, PandasInspectCtx};
use super::PandasColumnPlan;
use crate::errors::pyerr;
use crate::frame::PyDataFrame;
use crate::frame_budget::{materialize_plans_in, note_column_declaration_error};
use crate::frame_input::{check_column_dtype, check_index_dtype, declared as input_declared, ColumnPlan};

/// `DataFrame.from_pandas`: build a volas frame from a `pandas.DataFrame` — the faithful
/// inverse of `to_pandas` ([`crate::pandas_export::frame_to_pandas`]). Check the index
/// declaration first, then the column declarations, before reading any values. The
/// same [`PandasColumnPlan`] builds dict columns, assignments and indices.
pub(crate) fn frame_from_pandas(py: Python<'_>, pdf: &Bound<'_, PyAny>, mode: Option<FloatNaNMode>) -> PyResult<PyDataFrame> {
    let pd = py.import("pandas")?;
    let type_error = || crate::errors::type_err("expected a pandas.DataFrame with columns and an index");
    let ctx = PandasInspectCtx::new(&pd)?;
    let idx = pdf.getattr_opt("index")?.ok_or_else(type_error)?;
    let is_range = idx.is_instance(&pd.getattr("RangeIndex")?)?;
    if !is_range {
        check_index_dtype(input_declared(&idx)?)?;
    }

    let columns = pdf.getattr_opt("columns")?.ok_or_else(type_error)?;
    let mut budget = MemoryBudget::host_default();
    let (mut labels, names, mut labels_debit) = frame_columns(py, &columns, &mut budget)?;
    let is_frame = pdf.is_instance(&pd.getattr("DataFrame")?)?;
    if is_frame {
        for (pos, dtype) in crate::sequence::sequence_iter(&pdf.getattr("dtypes")?)?.enumerate() {
            dtype.and_then(|dtype| declared_dtype(&ctx, &dtype))
                .and_then(|materializes| check_column_dtype(materializes, None))
                .inspect_err(|error| {
                    note_column_declaration_error(py, error, names.get(pos).map(String::as_str));
                })?;
        }
    }
    for label in &mut labels {
        *label = pdf.get_item(&*label)?;
    }
    if !is_frame {
        for (series, name) in labels.iter().zip(&names) {
            input_declared(series).and_then(|materializes| check_column_dtype(materializes, None))
                .inspect_err(|error| note_column_declaration_error(py, error, Some(name)))?;
        }
    }
    let mut metadata = budget.scope();
    metadata.charge_persistent(names.len(), names.len() as u128 * size_of::<PandasColumnPlan<'_>>() as u128,
        "pandas column plans").map_err(pyerr)?;
    let mut col_plans = volas_core::reserve_rows(names.len(), "pandas column plans").map_err(pyerr)?;
    let mut inspected = 0u128;
    for series in labels {
        let available = metadata.workspace("pandas columns").sub_budget(0, inspected).map_err(pyerr)?;
        let plan = PandasColumnPlan::inspect(&ctx, &series, false, mode, &available)?;
        let price = plan.budget();
        inspected = inspected.saturating_add(price.retained).saturating_add(price.held);
        col_plans.push(plan);
    }
    labels_debit.shrink_to(0);
    let index_plan = if is_range {
        None
    } else {
        let available = metadata.workspace("pandas index").sub_budget(0, inspected).map_err(pyerr)?;
        Some(PandasColumnPlan::inspect(&ctx, &idx, true, None, &available)?)
    };
    metadata.commit();
    let typed_datetime = index_plan.as_ref().is_some_and(|plan| plan.budget().dtype() == Some(DType::Datetime));
    let mut reservation = MemoryReservation::untracked();
    let (cols, labels, mut budget) = materialize_plans_in(
        col_plans, index_plan, None, &names, budget, Some(&mut reservation),
    )?;

    // The index is built as an index directly — never routed through the column
    // namespace, where it would collide with (and replace) a same-named column. An
    // unnamed pandas index stays unnamed.
    let idx_name = {
        let n = idx.getattr("name")?;
        if n.is_none() {
            None
        } else {
            let text = n.str()?;
            let bytes = crate::sequence::Utf8Counter::default().count(&text)?;
            budget.check_transient(1, bytes as u128, "pandas index name").map_err(pyerr)?;
            Some(crate::sequence::code_point_copy(&text, "pandas index name")?)
        }
    };
    let index = match labels {
        None => pandas_range_index(&idx, idx_name, &budget)?,
        Some(col) => {
            let zone = if typed_datetime { crate::convert::labels_zone(&idx)? } else { None };
            col.into_index(zone.unwrap_or(Tz::Naive), idx_name, &mut budget, &mut reservation)?
        }
    };
    // Index construction validates labels; keep the named default RangeIndex too.
    PyDataFrame::plain(DataFrame::new(names, cols, Some(index)).map_err(pyerr)?)
}

/// Retain each stringified name once. The directory owns its names until they
/// move into the ordered frame-name vector.
fn frame_columns<'py>(
    py: Python<'py>, columns: &Bound<'py, PyAny>, budget: &mut MemoryBudget,
) -> PyResult<(Vec<Bound<'py, PyAny>>, Vec<String>, MemoryReservation)> {
    const ROLE: &str = "pandas column metadata";
    let mut scope = budget.scope();
    let mut labels = Vec::new();
    let mut positions: HashMap<String, usize> = HashMap::new();
    let mut key_bytes = 0u128;
    for label in crate::sequence::sequence_iter(columns)? {
        let label = label?;
        let text = label.str()?;
        let len = crate::sequence::Utf8Counter::default().count(&text)?;
        scope.charge_persistent(1, len as u128, ROLE).map_err(pyerr)?;
        key_bytes += len as u128;
        let name = crate::sequence::code_point_copy(&text, ROLE)?;
        if positions.contains_key(name.as_str()) {
            let error = crate::errors::val_err(format!("duplicate column name {name:?} after stringification"));
            note_column_declaration_error(py, &error, Some(&name));
            return Err(error);
        }
        reserve_pandas_metadata(&mut labels, &mut positions, &mut scope)?;
        positions.insert(name, labels.len());
        labels.push(label);
    }
    let count = labels.len();
    let names_bytes = count as u128 * size_of::<String>() as u128;
    scope.check_transient(count, names_bytes, ROLE).map_err(pyerr)?;
    let mut names = volas_core::reserve_rows(count, ROLE).map_err(pyerr)?;
    names.resize_with(count, String::new);
    for (name, at) in positions {
        names[at] = name;
    }
    drop(scope);
    let labels_debit = MemoryReservation::try_reserve(
        budget, count, labels.capacity() as u128 * size_of::<Bound<'py, PyAny>>() as u128, ROLE,
    ).map_err(pyerr)?;
    let mut scope = budget.scope();
    scope.charge_persistent(count, key_bytes + names_bytes, ROLE).map_err(pyerr)?;
    scope.commit();
    Ok((labels, names, labels_debit))
}

fn reserve_pandas_metadata(
    labels: &mut Vec<Bound<'_, PyAny>>, positions: &mut HashMap<String, usize>, budget: &mut BudgetScope<'_>,
) -> PyResult<()> {
    const ROLE: &str = "pandas column metadata";
    let count = labels.len() + 1;
    if labels.len() == labels.capacity() {
        let old = labels.capacity();
        let capacity = volas_core::materialization::growth_capacity(old, count);
        let slot = size_of::<Bound<'_, PyAny>>() as u128;
        budget.check_transient(count, capacity as u128 * slot, ROLE).map_err(pyerr)?;
        volas_core::reserve_row_storage(count, ROLE, |_| labels.try_reserve_exact(capacity - labels.len()))
            .map_err(pyerr)?;
        budget.charge_persistent(count, (labels.capacity() - old) as u128 * slot, ROLE).map_err(pyerr)?;
    }
    if positions.len() == positions.capacity() {
        let bytes = volas_core::materialization::hashmap_table_bytes::<String, usize>;
        let old = bytes(positions.capacity());
        budget.check_transient(count, bytes(count), ROLE).map_err(pyerr)?;
        volas_core::reserve_row_storage(count, ROLE, |_| positions.try_reserve(1)).map_err(pyerr)?;
        budget.charge_persistent(count, bytes(positions.capacity()) - old, ROLE).map_err(pyerr)?;
    }
    Ok(())
}

fn pandas_range_index(idx: &Bound<'_, PyAny>, name: Option<String>, budget: &MemoryBudget) -> PyResult<Index> {
    let len = idx.len()?;
    let raw_start = idx.getattr("start")?;
    let start_int = crate::convert::integer_argument(&raw_start, "start")?;
    let first = match crate::convert::try_py_int_i64(&start_int) {
        Some(v) => v,
        None if len == 0 => return Index::new_in_budget(name, IndexKind::Range { start: 0, len: 0 }, budget).map_err(pyerr),
        None => return Err(pyerr(volas_core::numeric::exact_wide_int_overflow(
            volas_core::numeric::ExactTarget::I64,
            &start_int,
        ))),
    };
    let raw_step = idx.getattr("step")?;
    let step_int = crate::convert::integer_argument(&raw_step, "step")?;
    let step = match step_int.extract::<i128>() {
        Ok(v) => v,
        Err(error) if len <= 1 && error.is_instance_of::<PyOverflowError>(idx.py()) => {
            if step_int.lt(0)? { -1 } else { 1 }
        }
        Err(error) if error.is_instance_of::<PyOverflowError>(idx.py()) => {
            return Err(pyerr(volas_core::VolasError::Overflow(format!(
                "step {step_int} is out of the int64 range"
            ))));
        }
        Err(error) => return Err(error),
    };
    if (first, step) == (0, 1) {
        Index::new_in_budget(name, IndexKind::Range { start: 0, len }, budget).map_err(pyerr)
    } else {
        Index::integer_range(name, first, step, len).map_err(pyerr)
    }
}
