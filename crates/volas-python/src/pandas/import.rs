//! Whole pandas frame construction, including its separately labelled row axis.

use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;
use volas_core::{AdmittedHashMap, AdmittedVec, DType, DataFrame, FloatNaNMode, Index, IndexKind, MemoryBudget, Tz};

use super::dtype::{declared_dtype, PandasInspectCtx};
use super::PandasColumnPlan;
use crate::errors::{pyerr, service_pyerr};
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
    let mut budget = MemoryBudget::tracked();
    let (mut labels, names) = frame_columns(py, &columns, &mut budget)?;
    let is_frame = pdf.is_instance(&pd.getattr("DataFrame")?)?;
    if is_frame {
        for (pos, dtype) in crate::sequence::sequence_iter(&pdf.getattr("dtypes")?)?.enumerate() {
            dtype.and_then(|dtype| declared_dtype(&ctx, &dtype))
                .and_then(|materializes| check_column_dtype(materializes, None))
                .inspect_err(|error| {
                    note_column_declaration_error(py, error, names.as_slice().get(pos).map(String::as_str));
                })?;
        }
    }
    for label in labels.as_mut_slice() {
        *label = pdf.get_item(&*label)?;
    }
    if !is_frame {
        for (series, name) in labels.as_slice().iter().zip(names.as_slice()) {
            input_declared(series).and_then(|materializes| check_column_dtype(materializes, None))
                .inspect_err(|error| note_column_declaration_error(py, error, Some(name)))?;
        }
    }
    let mut col_plans = {
        let mut metadata = budget.scope();
        let plans = {
            let mut sink = metadata.sink("pandas column plans");
            sink.vec(names.len()).map_err(pyerr)?
        };
        metadata.commit();
        plans
    };
    let mut inspected = 0u128;
    {
        let (labels_vec, _labels_owner) = labels.into_parts();
        for series in labels_vec {
            let _pending = crate::frame_budget::reserve_in_budget(
                &mut budget,
                0,
                inspected,
                "pandas columns",
            )?;
            let plan = PandasColumnPlan::inspect(&ctx, &series, false, mode, &budget)?;
            let price = plan.budget();
            inspected = inspected.saturating_add(price.retained).saturating_add(price.held);
            let mut metadata = budget.scope();
            let mut sink = metadata.sink("pandas column plans");
            col_plans.try_push(plan, &mut sink).map_err(pyerr)?;
            drop(sink);
            metadata.commit();
        }
    }
    let (col_plans, _col_plans_owner) = col_plans.into_parts();
    let index_plan = if is_range {
        None
    } else {
        let _pending = crate::frame_budget::reserve_in_budget(
            &mut budget,
            0,
            inspected,
            "pandas index",
        )?;
        Some(PandasColumnPlan::inspect(&ctx, &idx, true, None, &budget)?)
    };
    let typed_datetime = index_plan.as_ref().is_some_and(|plan| plan.budget().dtype() == Some(DType::Datetime));
    let (cols, labels, credits) = materialize_plans_in(
        col_plans, index_plan, None, names.as_slice(), &mut budget,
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
            let _guard = crate::frame_budget::reserve_in_budget(&mut budget, 1, bytes as u128, "pandas index name")?;
            Some(crate::sequence::code_point_copy(&text, "pandas index name")?)
        }
    };
    let index = match labels {
        None => pandas_range_index(&idx, idx_name, &mut budget)?,
        Some(col) => {
            let zone = if typed_datetime { crate::convert::labels_zone(&idx)? } else { None };
            Index::from_column_tz_in_budget(&col, zone.unwrap_or(Tz::Naive), &mut budget)
                .map_err(pyerr)?.with_name(idx_name)
        }
    };
    // Index construction validates labels; keep the named default RangeIndex too.
    drop(credits);
    let (names_vec, _names_owner) = names.into_parts();
    drop(_names_owner);
    let frame = DataFrame::new_in_budget(names_vec, cols, index, &mut budget).map_err(pyerr)?;
    let live = volas_directive::live::LiveFrame::new_in_budget(frame, &mut budget).map_err(service_pyerr)?;
    Ok(PyDataFrame::from_live(live))
}

/// Retain each stringified name once. The directory owns its names until they
/// move into the ordered frame-name vector.
fn frame_columns<'py>(
    py: Python<'py>, columns: &Bound<'py, PyAny>, budget: &mut MemoryBudget,
) -> PyResult<(AdmittedVec<Bound<'py, PyAny>>, AdmittedVec<String>)> {
    const ROLE: &str = "pandas column metadata";
    let mut scope = budget.scope();
    let (labels, names) = {
        let mut sink = scope.sink(ROLE);
        let mut labels = sink.vec(0).map_err(pyerr)?;
        let mut positions: AdmittedHashMap<String, usize> = sink.hash_map(0).map_err(pyerr)?;
        let mut names = sink.vec(0).map_err(pyerr)?;
        for label in crate::sequence::sequence_iter(columns)? {
            let label = label?;
            let text = label.str()?;
            let len = crate::sequence::Utf8Counter::default().count(&text)?;
            let _text_res = sink.reserve(1, len as u128).map_err(pyerr)?;
            let name = crate::sequence::code_point_copy(&text, ROLE)?;
            if positions.contains_key(name.as_str()) {
                let error = crate::errors::val_err(format!("duplicate column name {name:?} after stringification"));
                note_column_declaration_error(py, &error, Some(&name));
                return Err(error);
            }
            positions.try_insert(name.clone(), labels.len(), &mut sink).map_err(pyerr)?;
            names.try_push(name, &mut sink).map_err(pyerr)?;
            labels.try_push(label, &mut sink).map_err(pyerr)?;
        }
        drop(positions);
        (labels, names)
    };
    scope.commit();
    Ok((labels, names))
}

fn pandas_range_index(idx: &Bound<'_, PyAny>, name: Option<String>, budget: &mut MemoryBudget) -> PyResult<Index> {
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
