//! The DataFrame indexing surface: the `.iloc` / `.loc` / `.iat` / `.at`
//! accessors, axis resolution, and assignment-value coercion.

use pyo3::prelude::*;
use pyo3::types::slice::PySliceIndices;
use pyo3::types::{PySlice, PyString, PyTuple};
use volas_core::{AdmittedVec, Column, DType, DataFrame, Index, IndexKind, MemoryBudget};
use volas_core::index::RowStride;

use crate::convert::{
    borrowed, is_bool_scalar, norm_idx, np_scalar_to_py, position_key,
    slice_indices, ColumnPosition, Position,
};
use crate::errors::pyerr;
use crate::frame::{Fresh, PyDataFrame};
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
) -> PyResult<Option<AdmittedVec<usize>>> {
    as_bool_mask(sel, names.len(), "column", reject_na, budget, |budget| {
        let text_bytes = names.iter().map(String::len).try_fold(0usize, usize::checked_add)
            .ok_or_else(|| pyerr(volas_core::materialization::capacity_overflow("column labels")))?;
        let str_buf = {
            let mut scope = budget.scope();
            let out = {
                let mut sink = scope.sink("column labels");
                let mut offsets = sink.vec::<i64>(names.len() + 1).map_err(pyerr)?;
                let mut data = sink.vec::<u8>(text_bytes).map_err(pyerr)?;
                offsets.try_push(0, &mut sink).map_err(pyerr)?;
                let mut written = 0usize;
                for name in names {
                    data.try_extend_from_slice(name.as_bytes(), &mut sink).map_err(pyerr)?;
                    written += name.len();
                    offsets.try_push(written as i64, &mut sink).map_err(pyerr)?;
                }
                let offsets = volas_core::Buffer::from_admitted(offsets, &mut sink).map_err(pyerr)?;
                let data = volas_core::Buffer::from_admitted(data, &mut sink).map_err(pyerr)?;
                volas_core::StrBuffer::try_from_buffers(offsets, data, &volas_core::Validity::dense()).map_err(pyerr)?
            };
            scope.commit();
            out
        };
        let index = Index::new_in_budget(None, IndexKind::Str(str_buf), budget).map_err(pyerr)?;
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
        let selected = index.take_in_budget(rows, budget).map_err(pyerr)?;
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
) -> PyResult<Option<AdmittedVec<usize>>> {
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
) -> PyResult<AdmittedVec<usize>> {
    let row = iloc_row_axis_labels_in(sel, labels, true, budget)?;
    selection_positions(row, budget)
}

pub(crate) fn selection_positions(row: RowAxis, budget: &mut MemoryBudget) -> PyResult<AdmittedVec<usize>> {
    let rows = match row {
        RowAxis::One(pos) => RowSel::range(pos, pos + 1),
        RowAxis::Rows(rows) => rows,
    };
    rows.checked_positions(budget)
}

/// Copy `positions` into an admitted buffer charged to `budget` until drop.
pub(crate) fn fund_positions(
    positions: &[usize], role: &'static str, budget: &mut MemoryBudget,
) -> PyResult<AdmittedVec<usize>> {
    let mut scope = budget.scope();
    let out = {
        let mut sink = scope.sink(role);
        let mut out = sink.vec(positions.len()).map_err(pyerr)?;
        out.try_extend_from_slice(positions, &mut sink).map_err(pyerr)?;
        out
    };
    scope.commit();
    Ok(out)
}

/// Allocate a row-position vector whose storage stays charged to `budget` until drop.
pub(crate) fn reserve_positions(
    count: usize, role: &'static str, budget: &mut MemoryBudget,
) -> PyResult<AdmittedVec<usize>> {
    let mut scope = budget.scope();
    let out = {
        let mut sink = scope.sink(role);
        sink.vec(count).map_err(pyerr)?
    };
    scope.commit();
    Ok(out)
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
    let mut scope = budget.scope();
    let positions = {
        let mut sink = scope.sink(ROLE);
        let mut positions = sink.vec(count).map_err(pyerr)?;
        for row in (first..=last).filter(|&row| keep(row)) {
            positions.try_push(row, &mut sink).map_err(pyerr)?;
        }
        positions
    };
    scope.commit();
    Ok(RowSel::Positions(positions))
}

/// Admit the position directory and keep the returned ordering charged to `budget` until drop.
pub(crate) fn index_order_in(
    index: &Index, ascending: bool, budget: &mut MemoryBudget,
) -> PyResult<AdmittedVec<usize>> {
    const ROLE: &str = "row positions for index sorting";
    let count = index.len();
    let bytes = (count as u128)
        .checked_mul(size_of::<usize>() as u128)
        .ok_or_else(|| pyerr(volas_core::materialization::capacity_overflow(ROLE)))?;
    let mut scope = budget.scope();
    let out = {
        let mut sink = scope.pre_reserve(ROLE, count, bytes).map_err(pyerr)?;
        let order = index.argsort(ascending).map_err(pyerr)?;
        let mut out = sink.vec::<usize>(order.len()).map_err(pyerr)?;
        out.try_extend_from_slice(&order, &mut sink).map_err(pyerr)?;
        out
    };
    scope.commit();
    Ok(out)
}

pub(crate) fn top_positions_in(
    column: &Column, n: usize, ascending: bool, budget: &mut MemoryBudget,
) -> PyResult<AdmittedVec<usize>> {
    const ROLE: &str = "sort positions";
    column.require_numeric().map_err(pyerr)?;
    let count = column.len();
    let bytes = (count as u128)
        .checked_mul(size_of::<usize>() as u128)
        .ok_or_else(|| pyerr(volas_core::materialization::capacity_overflow(ROLE)))?;
    let mut scope = budget.scope();
    let out = {
        let mut sink = scope.pre_reserve(ROLE, count, bytes).map_err(pyerr)?;
        let order = column.top_positions(n, ascending).map_err(pyerr)?;
        let mut out = sink.vec::<usize>(order.len()).map_err(pyerr)?;
        out.try_extend_from_slice(&order, &mut sink).map_err(pyerr)?;
        out
    };
    scope.commit();
    Ok(out)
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
                self.index.try_slice_in_budget(self.rows.start, self.rows.end, budget).map_err(pyerr)?,
            ))
        }
    }
}

/// Columns targeted by a 2-D `iloc` / `loc` assignment.
pub(crate) enum AssignmentColumns {
    One(usize),
    Many(AdmittedVec<usize>),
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

/// Normalize positions straight into the admitted output vector.
fn position_rows(
    sel: &Bound<'_, PyAny>,
    height: usize,
    budget: &mut MemoryBudget,
) -> PyResult<Option<AdmittedVec<usize>>> {
    const ROLE: &str = "row positions";
    if sel.is_exact_instance_of::<numpy::PyUntypedArray>() {
        if let Some(array) = crate::numpy_input::numpy_input::<i64>(sel)? {
            let len = array.len();
            let mut scope = budget.scope();
            let positions = {
                let mut sink = scope.sink(ROLE);
                let mut positions = sink.vec(len).map_err(pyerr)?;
                let mut read = |value: i64| -> PyResult<()> {
                    let value = isize::try_from(value).unwrap_or(if value < 0 { isize::MIN } else { isize::MAX });
                    positions.try_push(norm_idx(value, height)?, &mut sink).map_err(pyerr)?;
                    Ok(())
                };
                match array.values() {
                    crate::numpy_input::NumpyValues::Regular(values) => values.iter().copied().try_for_each(&mut read)?,
                    crate::numpy_input::NumpyValues::Strided(mut values) => values.try_for_each(read)?,
                }
                positions
            };
            scope.commit();
            return Ok(Some(positions));
        }
    }
    if !crate::sequence::is_sequence(sel)? {
        return Ok(None);
    }
    let raw = crate::sequence::sequence_with_in(sel, ROLE, budget, |item| {
        Ok(match position_key(&item)? {
            Some(i) => std::ops::ControlFlow::Continue(Some(norm_idx(i, height)?)),
            None => std::ops::ControlFlow::Break(()),
        })
    })?;
    match raw {
        Some(raw) => Ok(Some(fund_positions(&raw, ROLE, budget)?)),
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
    Projection(AdmittedVec<usize>),
    WholeFrame,
}

impl ColumnAxis {
    fn slice<'py>(
        slice: &Bound<'py, PySlice>,
        step: isize,
        positions: impl FnOnce(Bound<'py, PyAny>, Bound<'py, PyAny>) -> PyResult<AdmittedVec<usize>>,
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
    if let Some(positions) = crate::sequence::probe(crate::sequence::sequence_with_in(
        sel, "column positions", budget, |item| {
            let text = item.cast::<PyString>()?;
            let _label = crate::frame_budget::reserve_shared(budget, 1, utf8.count(text)? as u128, "column label")?;
            let name = crate::sequence::code_point_copy(text, "column label")?;
            Ok(std::ops::ControlFlow::Continue(Some(pos_of(&name)?)))
        },
    ))?.flatten() {
        return Ok(ColumnAxis::Projection(fund_positions(&positions, "column positions", budget)?));
    }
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

enum ProjectionNames<'a> {
    Borrowed(&'a [String]),
    Owned(AdmittedVec<String>),
}

impl ProjectionNames<'_> {
    fn as_slice(&self) -> &[String] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v.as_slice(),
        }
    }

    fn into_admitted(self, scope: &mut volas_core::BudgetScope<'_>) -> PyResult<AdmittedVec<String>> {
        match self {
            Self::Owned(v) => Ok(v),
            Self::Borrowed(s) => {
                let mut sink = scope.sink("selected column names");
                let mut out = sink.vec(s.len()).map_err(pyerr)?;
                for name in s {
                    out.try_push(name.clone(), &mut sink).map_err(pyerr)?;
                }
                Ok(out)
            }
        }
    }
}

fn projection_names<'a>(
    df: &'a DataFrame, columns: &[usize], scope: &mut volas_core::BudgetScope<'_>,
) -> PyResult<ProjectionNames<'a>> {
    match columns {
        [] => return Ok(ProjectionNames::Borrowed(&[])),
        [col] => return Ok(ProjectionNames::Borrowed(std::slice::from_ref(&df.names()[*col]))),
        _ => {}
    }
    let mut sink = scope.sink("selected columns");
    let mut seen: volas_core::AdmittedHashSet<usize> =
        sink.hash_set(columns.len().min(df.width())).map_err(pyerr)?;
    for &column in columns {
        if seen.contains(&column) {
            return Err(crate::errors::val_err(format!("duplicate column name {:?}", df.names()[column])));
        }
        seen.try_insert(column, &mut sink).map_err(pyerr)?;
    }
    drop(seen);
    let mut names = sink.with_role("selected column names").vec(columns.len()).map_err(pyerr)?;
    for &col in columns {
        let source = &df.names()[col];
        let mut name = String::new();
        crate::errors::reserve_exact_string(&mut name, source.len(), "selected column name bytes")?;
        name.push_str(source);
        names.try_push(name, &mut sink.with_role("selected column names")).map_err(pyerr)?;
    }
    Ok(ProjectionNames::Owned(names))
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
            let projection = {
                let mut scope = budget.scope();
                let names = projection_names(df, c.as_slice(), &mut scope)?.into_admitted(&mut scope)?;
                let columns = {
                    let mut sink = scope.sink("selected columns");
                    let mut cols = sink.vec(c.len()).map_err(pyerr)?;
                    for &j in c.as_slice() {
                        cols.try_push(df.columns()[j].clone(), &mut sink).map_err(pyerr)?;
                    }
                    cols
                };
                let proj = DataFrame::from_admitted_parts(
                    names, columns, df.index().as_ref().clone(), &mut scope,
                ).map_err(pyerr)?;
                scope.commit();
                proj
            };
            let sub = projection.take_in_budget(&[row], budget).map_err(pyerr)?;
            Ok(Py::new(py, PyRow { inner: sub })?.into_any())
        }
        (RowAxis::Rows(sel), ColumnAxis::Projection(c)) => {
            let _ = phys;
            // The admitted position vectors stay live and charged until derivation finishes.
            let names = {
                let mut scope = budget.scope();
                let n = projection_names(df, c.as_slice(), &mut scope)?;
                scope.commit();
                n
            };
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
            let refs = {
                let mut scope = budget.scope();
                let refs = {
                    let mut sink = scope.sink("Python projection selectors");
                    let mut refs = sink.vec(names.as_slice().len()).map_err(pyerr)?;
                    for name in names.as_slice() {
                        refs.try_push(name.as_str(), &mut sink).map_err(pyerr)?;
                    }
                    refs
                };
                scope.commit();
                refs
            };
            let inner = rows.inner.project_columns(refs.as_slice(), budget).map_err(crate::errors::service_pyerr)?;
            let result = PyDataFrame::from_live(inner);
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
