//! Whole pandas frame construction, including its separately labelled row axis.

use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;
use volas_core::{DType, DataFrame, FloatNaNMode, Index, IndexKind, MemoryBudget, MemoryReservation, Tz};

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
    let mut seen = std::collections::HashSet::new();
    let mut labels = Vec::new();
    for c in crate::sequence::sequence_iter(&columns)? {
        let c = c?;
        let name = c.str()?.to_string();
        if !seen.insert(name.clone()) {
            let error = crate::errors::val_err(format!(
                "duplicate column name {name:?} after stringification"
            ));
            note_column_declaration_error(py, &error, Some(&name));
            return Err(error);
        }
        labels.push((c, name));
    }
    let is_frame = pdf.is_instance(&pd.getattr("DataFrame")?)?;
    if is_frame {
        for (pos, dtype) in crate::sequence::sequence_iter(&pdf.getattr("dtypes")?)?.enumerate() {
            dtype.and_then(|dtype| declared_dtype(&ctx, &dtype))
                .and_then(|materializes| check_column_dtype(materializes, None))
                .inspect_err(|error| {
                    note_column_declaration_error(py, error, labels.get(pos).map(|(_, name)| name.as_str()));
                })?;
        }
    }
    let mut names = Vec::with_capacity(labels.len());
    let mut series = Vec::with_capacity(labels.len());
    for (c, name) in labels {
        series.push(pdf.get_item(&c)?);
        names.push(name);
    }
    if !is_frame {
        for (s, name) in series.iter().zip(&names) {
            input_declared(s).and_then(|materializes| check_column_dtype(materializes, None))
                .inspect_err(|error| note_column_declaration_error(py, error, Some(name)))?;
        }
    }
    let col_plans = series.iter().map(|s| PandasColumnPlan::inspect(&ctx, s, false, mode)).collect::<PyResult<Vec<_>>>()?;
    let index_plan = if is_range { None } else { Some(PandasColumnPlan::inspect(&ctx, &idx, true, None)?) };
    let typed_datetime = index_plan.as_ref().is_some_and(|plan| plan.budget().dtype() == Some(DType::Datetime));
    let mut reservation = MemoryReservation::untracked();
    let (cols, labels, mut budget) = materialize_plans_in(
        col_plans, index_plan, None, &names, MemoryBudget::host_default(), Some(&mut reservation),
    )?;

    // The index is built as an index directly — never routed through the column
    // namespace, where it would collide with (and replace) a same-named column. An
    // unnamed pandas index stays unnamed.
    let idx_name = {
        let n = idx.getattr("name")?;
        if n.is_none() { None } else { Some(n.str()?.to_string()) }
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
