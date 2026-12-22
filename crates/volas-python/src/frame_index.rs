//! The DataFrame indexing surface: the `.iloc` / `.loc` / `.iat` / `.at`
//! accessors, axis resolution, and assignment-value coercion.

use pyo3::prelude::*;
use pyo3::types::slice::PySliceIndices;
use pyo3::types::{PySlice, PyString, PyTuple};
use volas_core::budget::{
    try_alloc_exact_string, try_alloc_exact_vec, FundedStrBuilder, MemoryBudget, MemoryHold,
    MemoryReservation, ReservationHashSet,
};
use volas_core::index::RowStride;
use volas_core::{Column, DType, DataFrame, Index, IndexKind};

use crate::convert::{
    borrowed, is_bool_scalar, norm_idx, np_scalar_to_py, position_key,
    slice_indices, ColumnPosition, Position,
};
use crate::errors::pyerr;
use crate::frame::{Fresh, PyDataFrame};
pub(crate) use crate::frame_derive::HeldVec;
use crate::frame_derive::{stride_positions, uncarried_cached, RowSel};
use crate::frame_row::PyRow;
use crate::scalar::parse_label;
use crate::series::PySeries;
use crate::series_support::{bool_mask_key, require_aligned};

mod label_bounds;
pub(crate) use label_bounds::{label_rows, loc_positions};
#[cfg(test)]
use label_bounds::period_rows;
pub(crate) use label_bounds::loc_row_axis_labels;

fn column_bool_mask(
    sel: &Bound<'_, PyAny>,
    names: &[String],
    reject_na: bool,
    budget: &mut MemoryBudget,
) -> PyResult<Option<HeldVec<usize>>> {
    as_bool_mask(sel, names.len(), "column", reject_na, budget, |budget| {
        let text_bytes = names.iter().map(String::len).try_fold(0usize, usize::checked_add)
            .ok_or_else(|| pyerr(volas_core::budget::capacity_overflow("column labels")))?;
        let str_buf = {
            let mut res = budget.try_reserve(0, "column labels").map_err(pyerr)?;
            let mut builder =
                FundedStrBuilder::try_with_capacity(names.len(), text_bytes, &mut res)
                    .map_err(pyerr)?;
            for name in names {
                builder.try_push(name).map_err(pyerr)?;
            }
            builder.finish().map_err(pyerr)?
        };
        let index = Index::new_funded(None, IndexKind::Str(str_buf), budget).map_err(pyerr)?;
        Ok(std::borrow::Cow::Owned(index))
    })
}

// --- Helpers shared by label and position assignment ---------------------

/// Resolve a scalar or a vector for the selected rows. A labelled operand must
/// have the same labels and order as the destination, even for positional writes.
pub(crate) fn resolve_assignment(
    value: &Bound<'_, PyAny>,
    target: DType,
    labels: &Labels<'_>,
    rows: &[usize],
    budget: &mut MemoryBudget,
) -> PyResult<Column> {
    let series = borrowed::<PySeries>(value)?;
    let col = if let Some(series) = &series {
        series.inner.data().clone()
    } else if crate::array_detect::is_array(value)? {
        let input = crate::frame_input::Inspected::inspect(value, None, budget)?;
        crate::frame_budget::materialize_input_in_budget(input, None, None, budget)?
    } else {
        return assignment_scalar(value, target, budget);
    };
    let n = rows.len();
    if col.len() != n {
        return Err(crate::errors::val_err(format!(
            "cannot assign {} values to {n} selected rows", col.len()
        )));
    }
    if let Some(series) = series {
        let index = labels.index_in(budget)?;
        let selected = index.take_funded(rows, budget).map_err(pyerr)?;
        require_aligned(&selected, series.inner.index())?;
    }
    Ok(col)
}

/// Resolve a one-dimensional bool mask for either axis. A recognized bool dtype
/// never becomes integer positions; an untyped empty list remains a list selector.
pub(crate) fn as_bool_mask<'a>(
    sel: &Bound<'_, PyAny>, height: usize, axis: &str, writing: bool,
    budget: &mut MemoryBudget,
    labels: impl FnOnce(&mut MemoryBudget) -> PyResult<std::borrow::Cow<'a, Index>>,
) -> PyResult<Option<HeldVec<usize>>> {
    if is_bool_scalar(sel) {
        return Err(crate::convert::boolean_position_error(axis));
    }
    if sel.is_exact_instance_of::<pyo3::types::PyInt>()
        || sel.is_instance_of::<PyString>()
        || sel.cast::<PySlice>().is_ok()
    {
        return Ok(None);
    }
    if let Some(mask) = bool_mask_key(sel, budget, labels)? {
        if mask.len() != height {
            return Err(crate::errors::val_err(format!(
                "boolean mask length {} != axis length {height}", mask.len()
            )));
        }
        return mask.positions(writing, budget).map(Some);
    }
    if crate::array_like::dtype_kind(sel)? == Some(crate::array_like::NumpyKind::Bool) {
        return Err(crate::errors::type_err("boolean mask must be a one-dimensional bool array, Series or list"));
    }
    Ok(None)
}

pub(crate) fn assignment_scalar(
    value: &Bound<'_, PyAny>, dtype: DType, budget: &mut MemoryBudget,
) -> PyResult<Column> {
    crate::cell_scalar::CellScalar::of(value)?.write_in_budget(dtype, budget)
}

pub(crate) fn iloc_positions(
    sel: &Bound<'_, PyAny>, labels: &Labels<'_>, budget: &mut MemoryBudget,
) -> PyResult<HeldVec<usize>> {
    let row = iloc_row_axis_labels_in(sel, labels, true, budget)?;
    selection_positions(row, budget)
}

pub(crate) fn selection_positions(row: RowAxis, budget: &mut MemoryBudget) -> PyResult<HeldVec<usize>> {
    let rows = match row {
        RowAxis::One(pos) => RowSel::range(pos, pos + 1),
        RowAxis::Rows(rows) => rows,
    };
    rows.checked_positions(budget)
}

/// Copy `positions` into a funded buffer charged to `budget` until drop.
pub(crate) fn fund_positions(
    positions: &[usize], role: &'static str, budget: &mut MemoryBudget,
) -> PyResult<HeldVec<usize>> {
    let mut res = budget.try_reserve(0, role).map_err(pyerr)?;
    let mut out = try_alloc_exact_vec::<usize>(positions.len(), &mut res, role).map_err(pyerr)?;
    out.extend_from_slice(positions);
    HeldVec::try_from_reservation(out, res).map_err(pyerr)
}

/// Allocate a row-position vector whose storage stays charged to `budget` until drop.
pub(crate) fn reserve_positions(
    count: usize, role: &'static str, budget: &mut MemoryBudget,
) -> PyResult<HeldVec<usize>> {
    let mut res = budget.try_reserve(0, role).map_err(pyerr)?;
    let out = try_alloc_exact_vec::<usize>(count, &mut res, role).map_err(pyerr)?;
    HeldVec::try_from_reservation(out, res).map_err(pyerr)
}

/// Keep a contiguous filter as a stride and only allocate for disjoint rows.
pub(crate) fn filtered_rows(
    len: usize, keep: impl Fn(usize) -> bool, budget: &mut MemoryBudget,
) -> PyResult<RowSel> {
    const ROLE: &str = "filtered row positions";
    let mut selected = (0..len).filter(|&row| keep(row));
    let Some(first) = selected.next() else { return Ok(RowSel::range(0, 0)); };
    let (count, last) = selected.fold((1, first), |(count, _), row| (count + 1, row));
    if last - first + 1 == count {
        return Ok(RowSel::range(first, last + 1));
    }
    let mut res = budget.try_reserve(0, ROLE).map_err(pyerr)?;
    let mut positions = try_alloc_exact_vec::<usize>(count, &mut res, ROLE).map_err(pyerr)?;
    for row in (first..=last).filter(|&row| keep(row)) {
        positions.push(row);
    }
    Ok(RowSel::Positions(HeldVec::try_from_reservation(positions, res).map_err(pyerr)?))
}

/// Fund the position directory and keep the returned ordering charged to `budget` until drop.
pub(crate) fn index_order_in(
    index: &Index, ascending: bool, budget: &mut MemoryBudget,
) -> PyResult<HeldVec<usize>> {
    const ROLE: &str = "row positions for index sorting";
    let mut res = budget.try_reserve(0, ROLE).map_err(pyerr)?;
    let out = index.argsort_funded(ascending, &mut res).map_err(pyerr)?;
    HeldVec::try_from_reservation(out, res).map_err(pyerr)
}

pub(crate) fn top_positions_in(
    column: &Column, n: usize, ascending: bool, budget: &mut MemoryBudget,
) -> PyResult<HeldVec<usize>> {
    column.require_numeric().map_err(pyerr)?;
    let mut order = column
        .argsort_into_held(
            volas_core::SortOptions {
                ascending,
                ..volas_core::SortOptions::default()
            },
            budget,
        )
        .map_err(pyerr)?;
    order.retain(|&i| column.is_valid(i) && !column.is_nan_at(i));
    order.truncate(n);
    Ok(order)
}

/// The labels of a frame's visible rows, looked up where they lie: a windowed frame's
/// visible rows are a range of its stored index, never copied out to resolve a label.
pub(crate) struct Labels<'a> {
    index: &'a Index,
    rows: std::ops::Range<usize>,
}

impl<'a> Labels<'a> {
    /// The labels at positions `rows` of `index`.
    pub(crate) fn of(index: &'a Index, rows: std::ops::Range<usize>) -> Labels<'a> {
        Labels { index, rows }
    }

    /// Every label of `index`.
    pub(crate) fn whole(index: &'a Index) -> Labels<'a> {
        Labels::of(index, 0..index.len())
    }

    /// The visible position of the row `key` labels — the first, when several do — in
    /// O(log rows) over ordered labels ([`Index::position_in`]); a `KeyError` when none
    /// does.
    pub(crate) fn locate<'py>(&self, key: &Bound<'py, PyAny>) -> Result<usize, crate::array_like::DeferredError<'py>> {
        let label = parse_label(key, self.index)?;
        self.position(&label)
            .ok_or_else(|| crate::errors::key_err("label not found").into())
    }

    pub(crate) fn physical_index(&self) -> &Index {
        self.index
    }

    pub(crate) fn position(&self, label: &volas_core::Label) -> Option<usize> {
        self.index.position_in(label, self.rows.clone()).map(|pos| pos - self.rows.start)
    }

    pub(crate) fn index_in(&self, budget: &mut MemoryBudget) -> PyResult<std::borrow::Cow<'a, Index>> {
        if self.rows == (0..self.index.len()) {
            Ok(std::borrow::Cow::Borrowed(self.index))
        } else {
            Ok(std::borrow::Cow::Owned(
                self.index.slice_funded(self.rows.start, self.rows.end, budget).map_err(pyerr)?,
            ))
        }
    }
}

/// Columns targeted by a 2-D `iloc` / `loc` assignment.
pub(crate) enum AssignmentColumns {
    One(usize),
    Many(HeldVec<usize>),
    All,
}

/// Resolve an `iloc` row axis: a bare int reduces the axis; a slice, list or
/// boolean mask keeps it.
pub(crate) fn iloc_row_axis_labels_in(
    sel: &Bound<'_, PyAny>,
    labels: &Labels<'_>,
    writing: bool,
    budget: &mut MemoryBudget,
) -> PyResult<RowAxis> {
    let height = labels.rows.len();
    const SELECTOR: &str = "iloc row selector must be an int, slice, int list, or boolean mask";
    if let Ok(slice) = sel.cast::<PySlice>() {
        return Ok(RowAxis::Rows(positional_slice(&slice_indices(slice, height)?)));
    }
    if sel.is_exact_instance_of::<pyo3::types::PyRange>() && sel.len().is_err() {
        return Err(crate::errors::type_err(SELECTOR));
    }
    if let Some(positions) = as_bool_mask(sel, height, "row", writing, budget, |scope| labels.index_in(scope))? {
        return Ok(RowAxis::Rows(RowSel::Positions(positions)));
    }
    if let Some(i) = position_key(sel)? {
        return Ok(RowAxis::One(norm_idx(i, height)?));
    }
    if let Some(positions) = position_rows(sel, height, budget)? {
        return Ok(RowAxis::Rows(RowSel::Positions(positions)));
    }
    Err(crate::errors::type_err(SELECTOR))
}

/// Normalize positions straight into the funded output vector.
fn position_rows(
    sel: &Bound<'_, PyAny>,
    height: usize,
    budget: &mut MemoryBudget,
) -> PyResult<Option<HeldVec<usize>>> {
    const ROLE: &str = "row positions";
    if sel.is_exact_instance_of::<numpy::PyUntypedArray>() {
        if let Some(array) = crate::numpy_input::numpy_input::<i64>(sel)? {
            let len = array.len();
            let mut res = budget.try_reserve(0, ROLE).map_err(pyerr)?;
            let mut positions = try_alloc_exact_vec::<usize>(len, &mut res, ROLE).map_err(pyerr)?;
            let mut read = |value: i64| -> PyResult<()> {
                let value = isize::try_from(value).unwrap_or(if value < 0 { isize::MIN } else { isize::MAX });
                positions.push(norm_idx(value, height)?);
                Ok(())
            };
            match array.values() {
                crate::numpy_input::NumpyValues::Regular(values) => values.iter().copied().try_for_each(&mut read)?,
                crate::numpy_input::NumpyValues::Strided(mut values) => values.try_for_each(read)?,
            }
            return Ok(Some(HeldVec::try_from_reservation(positions, res).map_err(pyerr)?));
        }
    }
    if !crate::sequence::is_sequence(sel)? {
        return Ok(None);
    }
    let mut res = budget.try_reserve(0, ROLE).map_err(pyerr)?;
    let raw = crate::sequence::sequence_with_funded(sel, ROLE, &mut res, budget, |item| {
        Ok(match position_key(&item)? {
            Some(i) => std::ops::ControlFlow::Continue(Some(norm_idx(i, height)?)),
            None => std::ops::ControlFlow::Break(()),
        })
    })?;
    match raw {
        Some(raw) => Ok(Some(HeldVec::try_from_reservation(raw, res).map_err(pyerr)?)),
        None => Ok(None),
    }
}

/// The row axis of a 2-D `iloc` / `loc` get: a single row (the axis is reduced away,
/// pandas-style) or a selection of rows (the axis is kept) — a range staying a range,
/// so the one derivation decides it as the 1-D forms do.
pub(crate) enum RowAxis {
    One(usize),
    Rows(RowSel),
}

/// A scalar column reduces the axis. A projection names specific columns.
/// A whole-frame slice leaves the row derivation's columns intact.
enum ColumnAxis {
    One(usize),
    Projection(HeldVec<usize>),
    WholeFrame,
}

impl ColumnAxis {
    fn slice<'py>(
        slice: &Bound<'py, PySlice>,
        step: isize,
        positions: impl FnOnce(Bound<'py, PyAny>, Bound<'py, PyAny>) -> PyResult<HeldVec<usize>>,
    ) -> PyResult<Self> {
        let start = slice.getattr("start")?;
        let stop = slice.getattr("stop")?;
        if step == 1 && start.is_none() && stop.is_none() {
            Ok(Self::WholeFrame)
        } else {
            Ok(Self::Projection(positions(start, stop)?))
        }
    }
}

/// Resolve an `iloc` column axis, including the same bool masks as the row axis.
fn iloc_col_axis(sel: &Bound<'_, PyAny>, df: &DataFrame, budget: &mut MemoryBudget) -> PyResult<ColumnAxis> {
    let width = df.width();

    if let Ok(slice) = sel.cast::<PySlice>() {
        let info = slice_indices(slice, width)?;
        return ColumnAxis::slice(slice, info.step, |_, _| {
            let stride = RowStride::new(info.start.max(0) as usize, info.slicelength, info.step);
            stride_positions(stride, "column positions", budget)
        });
    }
    if let Some(positions) = column_bool_mask(sel, df.names(), false, budget)? {
        return Ok(ColumnAxis::Projection(positions));
    }
    if let Some(j) = position_key(sel)? {
        return Ok(ColumnAxis::One(norm_idx(j, width)?));
    }
    if let Some(positions) = position_rows(sel, width, budget)? {
        return Ok(ColumnAxis::Projection(positions));
    }
    Err(crate::errors::type_err(
        "iloc column selector must be an int, slice, or int list",
    ))
}

/// Resolve a `loc` column axis (name / name-list / inclusive name-slice) to
/// column positions.
fn loc_col_axis(sel: &Bound<'_, PyAny>, df: &DataFrame, budget: &mut MemoryBudget) -> PyResult<ColumnAxis> {
    if let Some(positions) = column_bool_mask(sel, df.names(), false, budget)? {
        return Ok(ColumnAxis::Projection(positions));
    }
    let pos_of = |name: &str| PyDataFrame::column_position(df, name);
    if let Ok(name) = sel.extract::<String>() {
        return Ok(ColumnAxis::One(pos_of(&name)?));
    }
    let mut utf8 = crate::sequence::Utf8Counter::default();
    let mut col_res = budget.try_reserve(0, "column positions").map_err(pyerr)?;
    if let Some(positions) = crate::sequence::probe(crate::sequence::sequence_with_funded(
        sel, "column positions", &mut col_res, budget, |item| {
            let text = item.cast::<PyString>()?;
            let _label = budget.try_reserve(utf8.count(text)? as u128, "column label").map_err(pyerr)?;
            let name = crate::sequence::code_point_copy(text, "column label")?;
            Ok(std::ops::ControlFlow::Continue(Some(pos_of(&name)?)))
        },
    ))?.flatten() {
        return Ok(ColumnAxis::Projection(
            HeldVec::try_from_reservation(positions, col_res).map_err(pyerr)?,
        ));
    }
    drop(col_res);
    if let Ok(slice) = sel.cast::<PySlice>() {
        // inclusive name bounds, then the step over the columns between them; a
        // negative step reads the bounds from the far end (`'c':'a':-1`)
        let step = slice_step(slice)?;
        return ColumnAxis::slice(slice, step, |start, stop| {
            let (start, stop) = if step < 0 { (stop, start) } else { (start, stop) };
            let lo = if start.is_none() { 0 } else { pos_of(&start.extract::<String>()?)? };
            let end = if stop.is_none() { df.width() } else { pos_of(&stop.extract::<String>()?)? + 1 };
            let stride = stepped(lo, end, step);
            stride_positions(stride, "column positions", budget)
        });
    }
    Err(crate::errors::key_err(
        "loc column selector must be a name, name list, or name slice",
    ))
}

/// Field order is load-bearing (AR7 §5.2): `names` drops strictly before `res` refunds.
struct FundedNames {
    names: Vec<String>,
    res: MemoryReservation,
}

enum ProjectionNames<'a> {
    Borrowed(&'a [String]),
    // Field order is load-bearing (AR7 §5.2): Vec<String> drops before MemoryReservation refunds.
    Owned(Vec<String>, MemoryReservation),
}

impl ProjectionNames<'_> {
    fn as_slice(&self) -> &[String] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v, _) => v.as_slice(),
        }
    }

    fn into_vec(self, budget: &MemoryBudget) -> PyResult<FundedNames> {
        match self {
            Self::Owned(names, res) => Ok(FundedNames { names, res }),
            Self::Borrowed(s) => {
                let mut res = budget.try_reserve(0, "selected column names").map_err(pyerr)?;
                let mut out =
                    try_alloc_exact_vec::<String>(s.len(), &mut res, "selected column names")
                        .map_err(pyerr)?;
                for name in s {
                    let mut owned =
                        try_alloc_exact_string(name.len(), &mut res, "selected column names")
                            .map_err(pyerr)?;
                    owned.push_str(name);
                    out.push(owned);
                }
                Ok(FundedNames { names: out, res })
            }
        }
    }
}

fn projection_names<'a>(
    df: &'a DataFrame, columns: &[usize], budget: &MemoryBudget,
) -> PyResult<ProjectionNames<'a>> {
    match columns {
        [] => return Ok(ProjectionNames::Borrowed(&[])),
        [col] => return Ok(ProjectionNames::Borrowed(std::slice::from_ref(&df.names()[*col]))),
        _ => {}
    }
    {
        let mut seen = ReservationHashSet::<usize>::try_with_capacity(
            columns.len().min(df.width()),
            budget,
            "selected columns",
        )
        .map_err(pyerr)?;
        for &column in columns {
            if !seen.try_insert(column).map_err(pyerr)? {
                return Err(crate::errors::val_err(format!("duplicate column name {:?}", df.names()[column])));
            }
        }
        drop(seen);
    }
    let mut res = budget.try_reserve(0, "selected column names").map_err(pyerr)?;
    let mut names =
        try_alloc_exact_vec::<String>(columns.len(), &mut res, "selected column names")
            .map_err(pyerr)?;
    for &col in columns {
        let source = &df.names()[col];
        let mut name =
            try_alloc_exact_string(source.len(), &mut res, "selected column name bytes")
                .map_err(pyerr)?;
        name.push_str(source);
        names.push(name);
    }
    Ok(ProjectionNames::Owned(names, res))
}

/// Build a 2-D `iloc` / `loc` get result from already-resolved row & column
/// positions of the visible rows of `pf` (`view`), reproducing pandas's shape rules:
/// scalar×scalar -> cell, rows×col -> a column Series, row×cols -> the row (volas's
/// 1-row frame) — reads of values — and rows×cols -> a sub-frame: the derived frame of
/// those rows ([`PyDataFrame::derive_rows`]), with an explicit projection if requested.
/// A non-contiguous row selection starts a new series and rejects explicitly projected
/// cached columns.
fn select_2d(
    py: Python<'_>,
    pf: &PyDataFrame,
    view: &Fresh<'_>,
    rows: RowAxis,
    cols: ColumnAxis,
    budget: &mut MemoryBudget,
) -> PyResult<Py<PyAny>> {
    let df = view.view().physical_frame();
    let phys = view.phys_range();
    match (rows, cols) {
        (RowAxis::One(i), ColumnAxis::One(j)) => read_cell(py, view, i, j),
        (RowAxis::Rows(rows), ColumnAxis::One(j)) => {
            let mut positions = rows.checked_positions(budget)?;
            for row in positions.as_mut_slice() {
                *row = view.resolve_row(*row).ok_or_else(|| crate::errors::index_err("index out of range"))?;
            }
            let source = volas_core::Series::new(
                Some(df.names()[j].clone()), df.columns()[j].clone(), df.index().clone(),
            ).map_err(pyerr)?;
            let series = crate::series_support::gather_series_in(&source, positions.as_slice(), budget)?;
            Ok(Py::new(py, series)?.into_any())
        }
        (RowAxis::One(i), ColumnAxis::WholeFrame) => {
            let row = view.resolve_row(i).ok_or_else(|| crate::errors::index_err("index out of range"))?;
            let out = accessors::row_at_in(df, row, budget)?;
            Ok(Py::new(py, out)?.into_any())
        }
        (RowAxis::Rows(sel), ColumnAxis::WholeFrame) => {
            let out = pf.derive_rows_in(view, &sel, budget)?;
            Ok(Py::new(py, out)?.into_any())
        }
        (RowAxis::One(i), ColumnAxis::Projection(c)) => {
            let row = view.resolve_row(i).ok_or_else(|| crate::errors::index_err("index out of range"))?;
            let funded = projection_names(df, c.as_slice(), budget)?.into_vec(budget)?;
            // Declare `names_res` strictly before `names` so `names` drops before `names_res` refunds.
            let mut names_res = funded.res;
            let names = funded.names;
            let mut cols =
                try_alloc_exact_vec::<Column>(c.len(), &mut names_res, "selected columns")
                    .map_err(pyerr)?;
            for &j in c.as_slice() {
                cols.push(df.columns()[j].clone());
            }
            let cols_bytes = (cols.capacity() as u128)
                .saturating_mul(std::mem::size_of::<Column>() as u128)
                .min(u64::MAX as u128) as u64;
            let cols_hold = names_res
                .carve_retained(cols_bytes, "selected columns")
                .map_err(pyerr)?
                .into_hold()
                .map_err(pyerr)?;
            let projection = DataFrame::try_from_funded_parts_with_funded_names(
                names,
                cols,
                cols_hold,
                df.index().clone(),
                Some(df.height()),
                &mut names_res,
                budget,
            )
            .map_err(pyerr)?;
            drop(names_res);
            if row < projection.height() {
                let total_floor = projection.columns().iter().fold(0u128, |acc, col| {
                    let col_bytes = match col.view() {
                        volas_core::ColumnView::Str(sb, valid) => {
                            let cell = if valid.is_valid(row) {
                                sb.get(row).len() as u128
                            } else {
                                0
                            };
                            16u128.saturating_add(cell)
                        }
                        _ => col.dtype().fixed_byte_width() as u128,
                    };
                    acc.saturating_add(col_bytes)
                });
                if total_floor > 0 {
                    let preflight = budget
                        .try_reserve(total_floor, "selected frame columns")
                        .map_err(pyerr)?;
                    drop(preflight);
                }
            }
            let sub = projection.take_funded(&[row], budget).map_err(pyerr)?;
            Ok(Py::new(py, PyRow { inner: sub })?.into_any())
        }
        (RowAxis::Rows(sel), ColumnAxis::Projection(c)) => {
            let _ = phys;
            // The funded position vectors stay live and charged until derivation finishes.
            let names = projection_names(df, c.as_slice(), budget)?;
            let rows = pf.derive_rows_in(view, &sel, budget)?;
            drop(sel);
            drop(c);
            if let Some(cached) = names
                .as_slice()
                .iter()
                .find(|n| pf.inner.is_computed(n) && !rows.inner.frame().has_column(n))
            {
                return Err(uncarried_cached(cached));
            }
            let mut refs_res = budget.try_reserve(0, "Python projection selectors").map_err(pyerr)?;
            let mut refs = try_alloc_exact_vec::<&str>(
                names.as_slice().len(),
                &mut refs_res,
                "Python projection selectors",
            )
            .map_err(pyerr)?;
            for name in names.as_slice() {
                refs.push(name.as_str());
            }
            let inner = rows
                .inner
                .project_columns(refs.as_slice(), budget)
                .map_err(crate::errors::service_pyerr);
            drop(refs);
            drop(refs_res);
            drop(names);
            let result = PyDataFrame::from_live_in(inner?, budget)?;
            Ok(Py::new(py, result)?.into_any())
        }
    }
}

fn read_cell(py: Python<'_>, view: &Fresh<'_>, row: usize, column: usize) -> PyResult<Py<PyAny>> {
    let phys = view.resolve_row(row).ok_or_else(|| crate::errors::index_err("index out of range"))?;
    np_scalar_to_py(py, view.column(column), phys)
}

/// Split a `df.loc[rows, col]` / `df.iloc[rows, col]` assignment key into its two
/// parts, with a clear error directing to the supported 2-tuple form.
pub(crate) fn split_row_col<'py>(
    key: &Bound<'py, PyAny>,
    accessor: &str,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let tup = key.cast::<PyTuple>().map_err(|_| {
        crate::errors::type_err(format!(
            "{accessor} assignment needs a (rows, column) key, e.g. df.{accessor}[mask, 'col'] = value"
        ))
    })?;
    if tup.len() != 2 {
        return Err(crate::errors::type_err(format!(
            "{accessor} assignment key must be (rows, column)"
        )));
    }
    Ok((tup.get_item(0)?, tup.get_item(1)?))
}

mod accessors;
pub use accessors::{DataFrameAt, DataFrameILoc, DataFrameIat, DataFrameLoc};
pub(crate) use accessors::{
    positional_slice, scalar_label_position, slice_rows, slice_step, stepped, CachedScalar,
};

#[cfg(test)]
mod tests;
