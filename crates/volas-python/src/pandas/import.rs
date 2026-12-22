//! Whole pandas frame construction, including its separately labelled row axis.

use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;
use volas_core::budget::{
    try_alloc_exact_vec, try_push_exact_vec, vec_cap_bytes, HeldString, MemoryBudget,
    MemoryReservation, ReservationHashSet,
};
use volas_core::index::SharedIndex;
use volas_core::{DType, DataFrame, FloatNaNMode, Index, IndexKind, Tz};

use super::dtype::{declared_dtype, PandasInspectCtx};
use super::PandasColumnPlan;
use crate::errors::{pyerr, service_pyerr};
use crate::frame::PyDataFrame;
use crate::frame_budget::{materialize_plans_in, note_column_declaration_error};
use crate::frame_input::{
    check_column_dtype, check_index_dtype, declared as input_declared, ColumnPlan,
};

/// `DataFrame.from_pandas`: build a volas frame from a `pandas.DataFrame` — the faithful
/// inverse of `to_pandas` ([`crate::pandas_export::frame_to_pandas`]). Check the index
/// declaration first, then the column declarations, before reading any values. The
/// same [`PandasColumnPlan`] builds dict columns, assignments and indices.
pub(crate) fn frame_from_pandas(
    py: Python<'_>,
    pdf: &Bound<'_, PyAny>,
    mode: Option<FloatNaNMode>,
) -> PyResult<PyDataFrame> {
    let pd = py.import("pandas")?;
    let type_error = || {
        crate::errors::type_err("expected a pandas.DataFrame with columns and an index")
    };
    let ctx = PandasInspectCtx::new(&pd)?;
    let idx = pdf.getattr_opt("index")?.ok_or_else(type_error)?;
    let is_range = idx.is_instance(&pd.getattr("RangeIndex")?)?;
    if !is_range {
        check_index_dtype(input_declared(&idx)?)?;
    }

    let columns = pdf.getattr_opt("columns")?.ok_or_else(type_error)?;
    let mut budget = crate::try_tracked()?;
    let mut meta = frame_columns(py, &columns, &budget)?;
    let is_frame = pdf.is_instance(&pd.getattr("DataFrame")?)?;
    if is_frame {
        for (pos, dtype) in crate::sequence::sequence_iter(&pdf.getattr("dtypes")?)?.enumerate() {
            dtype
                .and_then(|dtype| declared_dtype(&ctx, &dtype))
                .and_then(|materializes| check_column_dtype(materializes, None))
                .inspect_err(|error| {
                    note_column_declaration_error(
                        py,
                        error,
                        meta.names.as_slice().get(pos).map(String::as_str),
                    );
                })?;
        }
    }
    for label in meta.labels.as_mut_slice() {
        *label = pdf.get_item(&*label)?;
    }
    if !is_frame {
        for (series, name) in meta.labels.as_slice().iter().zip(meta.names.as_slice()) {
            input_declared(series)
                .and_then(|materializes| check_column_dtype(materializes, None))
                .inspect_err(|error| note_column_declaration_error(py, error, Some(name)))?;
        }
    }
    let mut plans_res = budget
        .try_reserve(0, "pandas column plans")
        .map_err(pyerr)?;
    let mut col_plans = try_alloc_exact_vec::<PandasColumnPlan<'_>>(
        meta.names.len(),
        &mut plans_res,
        "pandas column plans",
    )
    .map_err(pyerr)?;
    let mut inspect_res = budget.try_reserve(0, "pandas columns").map_err(pyerr)?;
    let mut inspected = 0u128;
    let labels_bytes = vec_cap_bytes(&meta.labels);
    let labels = std::mem::take(&mut meta.labels);
    {
        let inspect_all: PyResult<()> = (|| {
            for series in labels {
                crate::frame_budget::grow_reservation_to(
                    &mut inspect_res,
                    inspected,
                    "pandas columns",
                )?;
                let plan = PandasColumnPlan::inspect(&ctx, &series, false, mode, &budget)?;
                let price = plan.budget();
                inspected = inspected
                    .saturating_add(price.retained)
                    .saturating_add(price.held);
                try_push_exact_vec(&mut col_plans, plan, &mut plans_res, "pandas column plans")
                    .map_err(pyerr)?;
            }
            Ok(())
        })();
        // `labels` was moved into the loop and is now dropped; refund its slots.
        meta.res.shrink(labels_bytes);
        if let Err(err) = inspect_all {
            drop(col_plans);
            drop(plans_res);
            drop(inspect_res);
            drop(meta);
            return Err(err);
        }
    }
    let index_plan = if is_range {
        None
    } else {
        crate::frame_budget::grow_reservation_to(&mut inspect_res, inspected, "pandas index")?;
        Some(PandasColumnPlan::inspect(&ctx, &idx, true, None, &budget)?)
    };
    drop(inspect_res);
    let typed_datetime = index_plan
        .as_ref()
        .is_some_and(|plan| plan.budget().dtype() == Some(DType::Datetime));
    let (cols, labels) =
        materialize_plans_in(col_plans, index_plan, None, meta.names.as_slice(), &mut budget)?;
    drop(plans_res);

    // The index is built as an index directly — never routed through the column
    // namespace, where it would collide with (and replace) a same-named column. An
    // unnamed pandas index stays unnamed.
    let idx_name: Option<HeldString> = {
        let n = idx.getattr("name")?;
        if n.is_none() {
            None
        } else {
            let mut idx_name_res = budget.try_reserve(0, "pandas index name").map_err(pyerr)?;
            let text = n.str()?;
            let bytes = crate::sequence::Utf8Counter::default().count(&text)?;
            idx_name_res
                .try_grow(bytes as u128, "pandas index name")
                .map_err(pyerr)?;
            let copied = crate::sequence::code_point_copy(&text, "pandas index name")?;
            let cap = copied.capacity() as u128;
            if cap > bytes as u128 {
                if let Err(err) = idx_name_res.try_grow(cap - bytes as u128, "pandas index name") {
                    drop(copied);
                    return Err(pyerr(err));
                }
            }
            Some(HeldString::try_from_reservation(copied, idx_name_res).map_err(pyerr)?)
        }
    };
    let index = match labels {
        None => pandas_range_index(&idx, idx_name, &budget)?,
        Some(col) => {
            let zone = if typed_datetime {
                crate::convert::labels_zone(&idx)?
            } else {
                None
            };
            Index::from_column_tz_funded(&col, zone.unwrap_or(Tz::Naive), &budget)
                .map_err(pyerr)?
                .with_held_name(idx_name)
                .map_err(pyerr)?
        }
    };
    let shared_index = SharedIndex::try_new_funded(index).map_err(pyerr)?;
    let names_bytes = u128::from(vec_cap_bytes(&meta.names))
        .saturating_add(meta.names.iter().map(|s| s.capacity() as u128).sum::<u128>());
    meta.res
        .try_resize(names_bytes, "pandas column metadata")
        .map_err(pyerr)?;
    let FrameColumns { names, res: mut meta_res, .. } = meta;
    let (cols, cols_hold) = cols.into_parts();
    let frame = DataFrame::try_from_funded_parts_with_funded_names(
        names,
        cols,
        cols_hold,
        shared_index,
        None,
        &mut meta_res,
        &budget,
    )
    .map_err(pyerr)?;
    drop(meta_res);
    let live = volas_directive::live::LiveFrame::new_in_budget(frame, &mut budget)
        .map_err(service_pyerr)?;
    PyDataFrame::from_live_in(live, &budget)
}

/// Field order is load-bearing (AR7 §5.2): `labels` and `names` drop strictly before `res` refunds.
struct FrameColumns<'py> {
    labels: Vec<Bound<'py, PyAny>>,
    names: Vec<String>,
    res: MemoryReservation,
}

/// Retain each stringified name once. The directory owns its names until they
/// move into the ordered frame-name vector.
fn frame_columns<'py>(
    py: Python<'py>,
    columns: &Bound<'py, PyAny>,
    budget: &MemoryBudget,
) -> PyResult<FrameColumns<'py>> {
    const ROLE: &str = "pandas column metadata";
    let mut res = budget.try_reserve(0, ROLE).map_err(pyerr)?;
    let mut labels: Vec<Bound<'py, PyAny>> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    let mut positions: ReservationHashSet<String> =
        ReservationHashSet::try_with_capacity(0, budget, ROLE).map_err(pyerr)?;
    let build: PyResult<()> = (|| {
        for label in crate::sequence::sequence_iter(columns)? {
            let label = label?;
            let text = label.str()?;
            let len = crate::sequence::Utf8Counter::default().count(&text)?;
            res.try_grow(len as u128, ROLE).map_err(pyerr)?;
            let name = crate::sequence::code_point_copy(&text, ROLE)?;
            if positions.contains(name.as_str()) {
                let error = crate::errors::val_err(format!(
                    "duplicate column name {name:?} after stringification"
                ));
                note_column_declaration_error(py, &error, Some(&name));
                return Err(error);
            }
            positions.try_insert(name.clone()).map_err(pyerr)?;
            try_push_exact_vec(&mut names, name, &mut res, ROLE).map_err(pyerr)?;
            try_push_exact_vec(&mut labels, label, &mut res, ROLE).map_err(pyerr)?;
        }
        Ok(())
    })();
    drop(positions);
    match build {
        Ok(()) => Ok(FrameColumns { labels, names, res }),
        Err(err) => {
            drop(labels);
            drop(names);
            drop(res);
            Err(err)
        }
    }
}

fn pandas_range_index(
    idx: &Bound<'_, PyAny>,
    name: Option<HeldString>,
    budget: &MemoryBudget,
) -> PyResult<Index> {
    let len = idx.len()?;
    let raw_start = idx.getattr("start")?;
    let start_int = crate::convert::integer_argument(&raw_start, "start")?;
    let first = match crate::convert::try_py_int_i64(&start_int) {
        Some(v) => v,
        None if len == 0 => {
            return Index::new_funded(None, IndexKind::Range { start: 0, len: 0 }, budget)
                .map_err(pyerr)?
                .with_held_name(name)
                .map_err(pyerr)
        }
        None => {
            return Err(pyerr(volas_core::numeric::exact_wide_int_overflow(
                volas_core::numeric::ExactTarget::I64,
                &start_int,
            )))
        }
    };
    let raw_step = idx.getattr("step")?;
    let step_int = crate::convert::integer_argument(&raw_step, "step")?;
    let step = match step_int.extract::<i128>() {
        Ok(v) => v,
        Err(error) if len <= 1 && error.is_instance_of::<PyOverflowError>(idx.py()) => {
            if step_int.lt(0)? {
                -1
            } else {
                1
            }
        }
        Err(error) if error.is_instance_of::<PyOverflowError>(idx.py()) => {
            return Err(pyerr(volas_core::VolasError::Overflow(format!(
                "step {step_int} is out of the int64 range"
            ))));
        }
        Err(error) => return Err(error),
    };
    if (first, step) == (0, 1) {
        Index::new_funded(None, IndexKind::Range { start: 0, len }, budget)
            .map_err(pyerr)?
            .with_held_name(name)
            .map_err(pyerr)
    } else {
        Index::integer_range(None, first, step, len)
            .map_err(pyerr)?
            .with_held_name(name)
            .map_err(pyerr)
    }
}
