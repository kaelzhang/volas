//! The DataFrame indexing surface: the `.iloc` / `.loc` / `.iat` / `.at`
//! accessors, axis resolution, and assignment-value coercion.

use pyo3::prelude::*;
use pyo3::types::slice::PySliceIndices;
use pyo3::types::{PySlice, PyString, PyTuple};
use volas_core::{Column, DType, DataFrame, Index, IndexKind, MemoryBudget};
use volas_core::index::RowStride;

use crate::convert::{
    borrowed, is_bool_scalar, norm_idx, np_scalar_to_py, position_key,
    slice_indices, ColumnPosition, Position,
};
use crate::errors::pyerr;
use crate::frame::{Fresh, PyDataFrame};
use crate::frame_derive::{uncarried_cached, RowSel};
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
) -> PyResult<Option<Vec<usize>>> {
    as_bool_mask(sel, names.len(), "column", reject_na, budget, |budget| {
        let text_bytes = names.iter().map(String::len).try_fold(0usize, usize::checked_add)
            .ok_or_else(|| pyerr(volas_core::materialization::capacity_overflow("column labels")))?;
        let bytes = (names.len() as u128 + 1) * size_of::<i64>() as u128 + text_bytes as u128;
        let mut scope = budget.scope();
        scope.charge_persistent(names.len(), bytes, "column labels").map_err(pyerr)?;
        let mut labels = volas_core::StrBufferBuilder::try_with_capacities(names.len(), text_bytes).map_err(pyerr)?;
        for name in names {
            labels.push(name);
        }
        let index = Index::new_in_budget(None, IndexKind::Str(labels.finish()), &mut scope).map_err(pyerr)?;
        scope.commit();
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
    budget: &mut volas_core::BudgetScope<'_>,
) -> PyResult<Column> {
    let series = borrowed::<PySeries>(value)?;
    let col = if let Some(series) = &series {
        series.inner.data().clone()
    } else if crate::array_detect::is_array(value)? {
        let input = crate::frame_input::Inspected::inspect(value, None, budget)?;
        let borrowed = input.budget().borrowed;
        let column = crate::frame_budget::materialize_input_in_budget(input, None, None, budget)?;
        if !borrowed {
            budget.charge_persistent(column.len(), column.allocated_bytes(), "assignment values")
                .map_err(pyerr)?;
        }
        column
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
        let mut scope = budget.scope();
        let index = labels.index_in(&mut scope)?;
        let selected = index.take_in_budget(rows, &mut scope).map_err(pyerr)?;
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
) -> PyResult<Option<Vec<usize>>> {
    if is_bool_scalar(sel) {
        return Err(crate::convert::boolean_position_error(axis));
    }
    if sel.is_exact_instance_of::<pyo3::types::PyInt>()
        || sel.is_instance_of::<PyString>()
        || sel.cast::<PySlice>().is_ok()
    {
        return Ok(None);
    }
    if let Some(mask) = {
        let mut scope = budget.scope();
        bool_mask_key(sel, &mut scope, labels)?
    } {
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
    value: &Bound<'_, PyAny>, dtype: DType, scope: &mut volas_core::BudgetScope<'_>,
) -> PyResult<Column> {
    let column = {
        let mut sub = scope.scope();
        crate::cell_scalar::CellScalar::of(value)?.write_in_budget(dtype, &mut sub)?
    };
    scope.charge_persistent(1, column.allocated_bytes(), "assignment value").map_err(pyerr)?;
    Ok(column)
}

pub(crate) fn iloc_positions(
    sel: &Bound<'_, PyAny>, labels: &Labels<'_>, budget: &mut MemoryBudget,
) -> PyResult<Vec<usize>> {
    let row = iloc_row_axis_labels_in(sel, labels, true, budget)?;
    selection_positions(row, budget)
}

pub(crate) fn selection_positions(row: RowAxis, budget: &MemoryBudget) -> PyResult<Vec<usize>> {
    let rows = match row {
        RowAxis::One(pos) => RowSel::range(pos, pos + 1),
        RowAxis::Rows(rows) => rows,
    };
    rows.checked_positions(budget)
}

pub(crate) fn fund_positions(
    positions: &Vec<usize>, role: &'static str, scope: &mut volas_core::BudgetScope<'_>,
) -> PyResult<()> {
    scope.charge_persistent(
        positions.len(), positions.capacity() as u128 * size_of::<usize>() as u128, role,
    ).map_err(pyerr)
}

/// Allocate a row-position vector after admitting its storage alongside current work.
pub(crate) fn reserve_positions(
    count: usize, role: &'static str, budget: &MemoryBudget,
) -> PyResult<Vec<usize>> {
    let _guard = budget
        .workspace(role)
        .reserve(count, count as u128 * size_of::<usize>() as u128)
        .map_err(pyerr)?;
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| pyerr(volas_core::materialization::reservation_error(0, role)))?;
    Ok(out)
}

/// Keep a contiguous filter as a stride and only allocate for disjoint rows.
pub(crate) fn filtered_rows(
    len: usize, keep: impl Fn(usize) -> bool, budget: &MemoryBudget,
) -> PyResult<RowSel> {
    let mut selected = (0..len).filter(|&row| keep(row));
    let Some(first) = selected.next() else { return Ok(RowSel::range(0, 0)); };
    let (count, last) = selected.fold((1, first), |(count, _), row| (count + 1, row));
    if last - first + 1 == count {
        return Ok(RowSel::range(first, last + 1));
    }
    let mut positions = reserve_positions(count, "filtered row positions", budget)?;
    positions.extend((first..=last).filter(|&row| keep(row)));
    Ok(RowSel::Positions(positions))
}

/// Admit the position directory before handing ordering to Core.
pub(crate) fn index_order_in(index: &Index, ascending: bool, budget: &MemoryBudget) -> PyResult<Vec<usize>> {
    let _guard = budget
        .workspace("row positions for index sorting")
        .reserve(index.len(), index.len() as u128 * size_of::<usize>() as u128)
        .map_err(pyerr)?;
    index.argsort(ascending).map_err(pyerr)
}

pub(crate) fn top_positions_in(
    column: &Column, n: usize, ascending: bool, budget: &MemoryBudget,
) -> PyResult<Vec<usize>> {
    column.require_numeric().map_err(pyerr)?;
    let _guard = budget
        .workspace("sort positions")
        .reserve(column.len(), column.len() as u128 * size_of::<usize>() as u128)
        .map_err(pyerr)?;
    column.top_positions(n, ascending).map_err(pyerr)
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
    Many(Vec<usize>),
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
    budget: &MemoryBudget,
) -> PyResult<Option<Vec<usize>>> {
    const ROLE: &str = "row positions";
    if sel.is_exact_instance_of::<numpy::PyUntypedArray>() {
        if let Some(array) = crate::numpy_input::numpy_input::<i64>(sel)? {
            let len = array.len();
            let mut positions = reserve_positions(len, ROLE, budget)?;
            let mut read = |value: i64| -> PyResult<()> {
                let value = isize::try_from(value).unwrap_or(if value < 0 { isize::MIN } else { isize::MAX });
                positions.push(norm_idx(value, height)?);
                Ok(())
            };
            match array.values() {
                crate::numpy_input::NumpyValues::Regular(values) => values.iter().copied().try_for_each(&mut read)?,
                crate::numpy_input::NumpyValues::Strided(mut values) => values.try_for_each(read)?,
            }
            return Ok(Some(positions));
        }
    }
    if !crate::sequence::is_sequence(sel)? {
        return Ok(None);
    }
    crate::sequence::sequence_with_in(sel, ROLE, budget, |item| {
        Ok(match position_key(&item)? {
            Some(i) => std::ops::ControlFlow::Continue(Some(norm_idx(i, height)?)),
            None => std::ops::ControlFlow::Break(()),
        })
    })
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
    Projection(Vec<usize>),
    WholeFrame,
}

impl ColumnAxis {
    fn slice<'py>(
        slice: &Bound<'py, PySlice>,
        step: isize,
        positions: impl FnOnce(Bound<'py, PyAny>, Bound<'py, PyAny>) -> PyResult<Vec<usize>>,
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
            let count = info.slicelength;
            let _guard = budget
                .workspace("column positions")
                .reserve(count, count as u128 * size_of::<usize>() as u128)
                .map_err(pyerr)?;
            positional_slice(&info).positions()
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
            let _guard = budget.workspace("column label").reserve(1, utf8.count(text)? as u128).map_err(pyerr)?;
            let name = crate::sequence::code_point_copy(text, "column label")?;
            Ok(std::ops::ControlFlow::Continue(Some(pos_of(&name)?)))
        },
    ))?.flatten() {
        return Ok(ColumnAxis::Projection(positions));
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
            let (_, count, _) = stride.parts();
            let _guard = budget
                .workspace("column positions")
                .reserve(count, count as u128 * size_of::<usize>() as u128)
                .map_err(pyerr)?;
            stride.positions().map_err(pyerr)
        });
    }
    Err(crate::errors::key_err(
        "loc column selector must be a name, name list, or name slice",
    ))
}

fn projection_names<'a>(
    df: &'a DataFrame, columns: &[usize], scope: &mut volas_core::BudgetScope<'_>,
) -> PyResult<std::borrow::Cow<'a, [String]>> {
    match columns {
        [] => return Ok(std::borrow::Cow::Borrowed(&[])),
        [col] => return Ok(std::borrow::Cow::Borrowed(std::slice::from_ref(&df.names()[*col]))),
        _ => {}
    }
    let ws = scope.workspace("selected columns");
    let mut seen = ws.hash_set::<usize>(columns.len().min(df.width())).map_err(pyerr)?;
    for &column in columns {
        if seen.contains(&column) {
            return Err(crate::errors::val_err(format!("duplicate column name {:?}", df.names()[column])));
        }
        seen.try_insert(column, &ws).map_err(pyerr)?;
    }
    drop(seen);
    let text = columns.iter().map(|&col| df.names()[col].len() as u128).sum::<u128>();
    scope.charge_persistent(
        columns.len(), columns.len() as u128 * size_of::<String>() as u128 + text,
        "selected column names",
    ).map_err(pyerr)?;
    let mut names = Vec::new();
    names
        .try_reserve_exact(columns.len())
        .map_err(|_| pyerr(volas_core::materialization::reservation_error(0, "selected column names")))?;
    for &col in columns {
        let source = &df.names()[col];
        let mut name = String::new();
        name.try_reserve_exact(source.len()).map_err(|_| {
            pyerr(volas_core::materialization::reservation_error(source.len(), "selected column name bytes"))
        })?;
        name.push_str(source);
        names.push(name);
    }
    Ok(std::borrow::Cow::Owned(names))
}

fn select_columns_in<T>(
    rows: &RowSel,
    budget: &mut MemoryBudget,
    resolve: impl FnOnce(&mut volas_core::BudgetScope<'_>) -> PyResult<T>,
) -> PyResult<T> {
    let mut scope = budget.scope();
    if let RowSel::Positions(positions) = rows {
        fund_positions(positions, "selected row positions", &mut scope)?;
    }
    resolve(&mut scope)
}

impl RowAxis {
    fn select_columns(
        &self,
        budget: &mut MemoryBudget,
        resolve: impl FnOnce(&mut MemoryBudget) -> PyResult<ColumnAxis>,
    ) -> PyResult<ColumnAxis> {
        match self {
            Self::One(_) => resolve(budget),
            Self::Rows(rows) => select_columns_in(rows, budget, |scope| resolve(scope)),
        }
    }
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
    let mut scope = budget.scope();
    let df = view.view().physical_frame();
    let phys = view.phys_range();
    if let ColumnAxis::Projection(positions) = &cols {
        fund_positions(positions, "selected column positions", &mut scope)?;
    }
    match (rows, cols) {
        (RowAxis::One(i), ColumnAxis::One(j)) => read_cell(py, view, i, j),
        (RowAxis::Rows(rows), ColumnAxis::One(j)) => {
            let mut positions = rows.checked_positions(&scope)?;
            fund_positions(&positions, "selected row positions", &mut scope)?;
            for row in &mut positions {
                *row = view.resolve_row(*row).ok_or_else(|| crate::errors::index_err("index out of range"))?;
            }
            let source = volas_core::Series::new(
                Some(df.names()[j].clone()), df.columns()[j].clone(), df.index().clone(),
            ).map_err(pyerr)?;
            let series = crate::series_support::gather_series_in(&source, &positions, &mut scope)?;
            Ok(Py::new(py, series)?.into_any())
        }
        (RowAxis::One(i), ColumnAxis::WholeFrame) => {
            let row = view.resolve_row(i).ok_or_else(|| crate::errors::index_err("index out of range"))?;
            Ok(Py::new(py, row_at_in(df, row, &mut scope)?)?.into_any())
        }
        (RowAxis::Rows(sel), ColumnAxis::WholeFrame) => Ok(Py::new(py, pf.derive_rows_in(view, &sel, &mut scope)?)?.into_any()),
        (RowAxis::One(i), ColumnAxis::Projection(c)) => {
            let row = view.resolve_row(i).ok_or_else(|| crate::errors::index_err("index out of range"))?;
            let names = projection_names(df, &c, &mut scope)?;
            let columns = c.iter().map(|&j| df.columns()[j].clone()).collect();
            let projection = DataFrame::new(names.into_owned(), columns, Some(df.index().as_ref().clone()))
                .map_err(pyerr)?;
            let sub = projection.take_in_budget(&[row], &mut scope).map_err(pyerr)?;
            Ok(Py::new(py, PyRow { inner: sub })?.into_any())
        }
        (RowAxis::Rows(sel), ColumnAxis::Projection(c)) => {
            let _ = phys;
            // The position vector stays live until projection has resolved its names.
            // Check names beside it and the row selector before deriving any rows.
            let names = select_columns_in(&sel, &mut scope, |scope| projection_names(df, &c, scope))?;
            if let std::borrow::Cow::Owned(names) = &names {
                let text = names.iter().map(|name| name.capacity() as u128).sum::<u128>();
                scope.charge_persistent(
                    names.len(), names.capacity() as u128 * size_of::<String>() as u128 + text,
                    "selected column names",
                ).map_err(pyerr)?;
            }
            let rows = pf.derive_rows_in(view, &sel, &mut scope)?;
            drop(sel);
            if let Some(cached) = names
                .iter()
                .find(|n| pf.inner.is_computed(n) && !rows.inner.frame().has_column(n))
            {
                return Err(uncarried_cached(cached));
            }
            let ws = scope.workspace("Python projection selectors");
            let mut refs = ws.vec(names.len()).map_err(pyerr)?;
            for name in names.iter() {
                refs.try_push(name.as_str(), &ws).map_err(pyerr)?;
            }
            let inner = rows.inner.project_columns(refs.as_slice(), &mut scope).map_err(crate::errors::service_pyerr)?;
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

#[pyclass(module = "volas_rs")]
pub struct DataFrameILoc {
    pub(crate) parent: Py<PyDataFrame>,
}

#[pymethods]
impl DataFrameILoc {
    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let pf = self.parent.try_borrow(py)?;
        let view = pf.read()?;
        let labels = pf.meta().labels();
        let mut budget = MemoryBudget::host_default();
        let (rows, cols) = match key.cast::<PyTuple>() {
            Ok(tuple) if tuple.len() == 2 => {
                let rows = iloc_row_axis_labels_in(&tuple.get_item(0)?, &labels, false, &mut budget)?;
                let cols = rows.select_columns(&mut budget, |scope| {
                    iloc_col_axis(&tuple.get_item(1)?, view.physical().frame(), scope)
                })?;
                (rows, cols)
            }
            _ => (
                iloc_row_axis_labels_in(key, &labels, false, &mut budget)?,
                ColumnAxis::WholeFrame,
            ),
        };
        select_2d(py, &pf, &view, rows, cols, &mut budget)
    }

    /// `df.iloc[i, j] = scalar` or `df.iloc[rows, j] = scalar | array` (positional;
    /// copy-on-write). `rows` is an int / slice / int-list / boolean mask; `j` is a
    /// column position.
    fn __setitem__(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let mut pf = self.parent.try_borrow_mut(py)?;
        let (rows, col) = split_row_col(key, "iloc")?;
        let mut budget = MemoryBudget::host_default();
        let mut scope = budget.scope();
        // Positions of the visible rows; the write path maps them onto the frame.
        let columns = match column_bool_mask(&col, pf.inner.frame().names(), true, &mut scope)? {
            Some(selected) => {
                fund_positions(&selected, "selected column positions", &mut scope)?;
                AssignmentColumns::Many(selected)
            },
            None => AssignmentColumns::One(norm_idx(match position_key(&col)? {
                Some(j) => j,
                None => return Err(crate::errors::type_err(format!(
                    "'{}' object cannot be interpreted as an integer", col.get_type().name()?,
                ))),
            }, pf.inner.frame().width())?),
        };
        let positions = iloc_positions(&rows, &pf.meta().labels(), &mut scope)?;
        pf.assign_columns(columns, positions, value, &mut scope)
    }
}

/// Per-dtype cache so multi-column scalar assignment converts one Python scalar
/// at most once per distinct dtype rather than allocating per column.
pub(crate) struct CachedScalar(crate::cell_scalar::PerDType<Column>);

impl CachedScalar {
    pub(crate) fn new() -> Self {
        Self(crate::cell_scalar::PerDType::new())
    }

    pub(crate) fn get(
        &mut self, value: &Bound<'_, PyAny>, dtype: DType, scope: &mut volas_core::BudgetScope<'_>,
    ) -> PyResult<Column> {
        self.0.get_or_try_init(dtype, || assignment_scalar(value, dtype, scope)).cloned()
    }
}

pub(crate) fn clone_positions(positions: &[usize]) -> PyResult<Vec<usize>> {
    let mut out = Vec::new();
    out.try_reserve_exact(positions.len())
        .map_err(|_| pyerr(volas_core::materialization::reservation_error(0, "cell-write positions")))?;
    out.extend_from_slice(positions);
    Ok(out)
}


impl PyDataFrame {
    /// Resolve every target value before the existing atomic cell-write owner runs.
    pub(crate) fn assign_columns(
        &mut self, columns: AssignmentColumns, positions: Vec<usize>, value: &Bound<'_, PyAny>,
        scope: &mut volas_core::BudgetScope<'_>,
    ) -> PyResult<()> {
        fund_positions(&positions, "cell-write positions", scope)?;
        let frame = self.inner.frame();
        let selected = match &columns {
            AssignmentColumns::One(j) => std::slice::from_ref(j),
            AssignmentColumns::Many(cols) => cols.as_slice(),
            AssignmentColumns::All => &[],
        };
        let count = if matches!(columns, AssignmentColumns::All) { frame.width() } else { selected.len() };
        if count == 0 || positions.is_empty() && matches!(columns, AssignmentColumns::All) {
            crate::cell_scalar::CellScalar::of(value)?.require_supported()?;
            return self.write_cells(Vec::new(), scope);
        }
        if count == 1 && !matches!(columns, AssignmentColumns::All) {
            let j = selected[0];
            let values = resolve_assignment(value, frame.columns()[j].dtype(), &self.meta().labels(), &positions, scope)?;
            return self.write_cells(vec![(j, positions, values)], scope);
        }
        if !matches!(columns, AssignmentColumns::All) && crate::array_detect::is_array(value)? {
            return Err(crate::errors::type_err("array assignment requires a single selected column"));
        }

        let pos_bytes = (count - 1) as u128 * positions.len() as u128 * size_of::<usize>() as u128;
        scope.charge_persistent(count, pos_bytes, "cell-write positions").map_err(pyerr)?;
        let mut scalar_cache = CachedScalar::new();
        let mut positions = positions;
        let mut writes = Vec::new();
        writes
            .try_reserve_exact(count)
            .map_err(|_| pyerr(volas_core::materialization::reservation_error(0, "cell writes")))?;
        for i in 0..count {
            let j = if selected.is_empty() { i } else { selected[i] };
            let values = scalar_cache.get(value, frame.columns()[j].dtype(), scope)?;
            let rows = if i + 1 == count { std::mem::take(&mut positions) } else { clone_positions(&positions)? };
            writes.push((j, rows, values));
        }
        self.write_cells(writes, scope)
    }

}

fn row_at_in(df: &DataFrame, i: usize, budget: &mut MemoryBudget) -> PyResult<PyRow> {
    // A 1-row frame already holds row 0 in place: materialize only the index label
    // and share the column buffers without copying every column.
    if df.height() == 1 && i == 0 {
        let index = df.index().take_in_budget(&[0], budget).map_err(pyerr)?;
        return Ok(PyRow {
            inner: DataFrame::new(df.names().to_vec(), df.columns().to_vec(), Some(index)).map_err(pyerr)?,
        });
    }
    // `take` materializes the index label (Range -> Int64([i])) and preserves
    // every column's dtype — a faithful 1-row frame.
    Ok(PyRow {
        inner: df.take_in_budget(&[i], budget).map_err(pyerr)?,
    })
}

/// A positional slice of the visible rows, without allocating positions.
pub(crate) fn positional_slice(info: &PySliceIndices) -> RowSel {
    RowSel::Stride(RowStride::new(info.start.max(0) as usize, info.slicelength, info.step))
}

/// The rows a Python slice selects — label-based when either bound is a string
/// (`df['a':'b']`), positional otherwise.
pub(crate) fn slice_rows<'py>(
    labels: &Labels<'_>,
    slice: &Bound<'py, PySlice>,
    budget: &mut MemoryBudget,
) -> Result<RowSel, crate::array_like::DeferredError<'py>> {
    let is_text = |o: &Bound<'_, PyAny>| o.is_instance_of::<PyString>();
    if is_text(&slice.getattr("start")?) || is_text(&slice.getattr("stop")?) {
        let mut scope = budget.scope();
        label_rows(&*labels.index_in(&mut scope)?, slice)
    } else {
        Ok(positional_slice(&slice_indices(slice, labels.rows.len())?))
    }
}

/// The step of a label slice: 1 when absent. A zero step is a `ValueError`, a
/// non-integer step a `TypeError`, as for a Python sequence; a step past `isize`
/// saturates, as Python's own slice resolution does.
pub(crate) fn slice_step(slice: &Bound<'_, PySlice>) -> PyResult<isize> {
    match crate::convert::slice_part(&slice.getattr("step")?, "step")? {
        None => Ok(1),
        Some(0) => Err(crate::errors::val_err("slice step cannot be zero")),
        Some(step) => Ok(step),
    }
}

/// Every `step`-th position of `[a, b)`: from `a` upwards for a positive step, from
/// `b - 1` downwards for a negative one (pandas' label-slice rule: the bounds select
/// the rows, the step then walks them).
pub(crate) fn stepped(a: usize, b: usize, step: isize) -> RowStride {
    let first = if step > 0 { a } else { b.saturating_sub(1) };
    RowStride::new(first, b.saturating_sub(a).div_ceil(step.unsigned_abs()), step)
}

/// `df.loc[...]` label indexer.
#[pyclass(module = "volas_rs")]
pub struct DataFrameLoc {
    pub(crate) parent: Py<PyDataFrame>,
}

#[pymethods]
impl DataFrameLoc {
    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let pf = self.parent.try_borrow(py)?;
        let out: Result<Py<PyAny>, crate::array_like::DeferredError<'_>> = (|| {
            let pf = pf;
            let view = pf.read()?;
            let labels = pf.meta().labels();
            let mut budget = MemoryBudget::host_default();
            let (rows, cols) = match key.cast::<PyTuple>() {
                Ok(tuple) if tuple.len() == 2 => {
                    let rows = loc_row_axis_labels(&tuple.get_item(0)?, &labels, view.rows(), false, &mut budget)?;
                    let cols = rows.select_columns(&mut budget, |scope| {
                        loc_col_axis(&tuple.get_item(1)?, view.physical().frame(), scope)
                    })?;
                    (rows, cols)
                }
                _ => (loc_row_axis_labels(key, &labels, view.rows(), false, &mut budget)?, ColumnAxis::WholeFrame),
            };
            Ok(select_2d(py, &pf, &view, rows, cols, &mut budget)?)
        })();
        out.map_err(|err| err.into_pyerr(py))
    }

    /// `df.loc[rows, col] = scalar | array` (label-based; copy-on-write). `rows` is
    /// a boolean mask, a label slice, a single label, or a label list; `col` is a
    /// single column name. The classic `df.loc[mask, 'signal'] = 1`.
    fn __setitem__(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let pf = self.parent.try_borrow_mut(py)?;
        let out: Result<(), crate::array_like::DeferredError<'_>> = (|| {
            let mut pf = pf;
            let (rows, col) = split_row_col(key, "loc")?;
            let mut budget = MemoryBudget::host_default();
            let mut scope = budget.scope();
            let columns = match column_bool_mask(&col, pf.inner.frame().names(), true, &mut scope)? {
                Some(selected) => {
                fund_positions(&selected, "selected column positions", &mut scope)?;
                AssignmentColumns::Many(selected)
            },
                None => {
                    let name = col.extract::<String>().map_err(|_| crate::errors::type_err("loc assignment column must be a single column name or boolean mask"))?;
                    AssignmentColumns::One(pf.live_column_position(&name)?)
                }
            };
            let len = pf.meta().height();
            let positions = loc_positions(&rows, &pf.meta().labels(), len, &mut scope)?;
            pf.assign_columns(columns, positions, value, &mut scope)?;
            Ok(())
        })();
        out.map_err(|err| err.into_pyerr(py))
    }
}

/// `df.iat[i, j]` scalar access by position.
#[pyclass(module = "volas_rs")]
pub struct DataFrameIat {
    pub(crate) parent: Py<PyDataFrame>,
}

#[pymethods]
impl DataFrameIat {
    fn __getitem__(&self, py: Python<'_>, key: (Position, ColumnPosition)) -> PyResult<Py<PyAny>> {
        let pf = self.parent.try_borrow(py)?;
        let view = pf.read()?;
        let i = norm_idx(key.0 .0, view.rows())?;
        let j = norm_idx(key.1 .0, view.physical().frame().width())?;
        read_cell(py, &view, i, j)
    }

    /// `df.iat[i, j] = scalar` — set a single cell by position (copy-on-write).
    fn __setitem__(
        &self,
        py: Python<'_>,
        key: (Position, ColumnPosition),
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let mut pf = self.parent.try_borrow_mut(py)?;
        let i = norm_idx(key.0 .0, pf.meta().height())?;
        let j = norm_idx(key.1 .0, pf.inner.frame().width())?;
        let target = pf.inner.frame().columns()[j].dtype();
        let mut budget = MemoryBudget::host_default();
        let mut scope = budget.scope();
        let val = assignment_scalar(value, target, &mut scope)?;
        let rows = vec![i];
        fund_positions(&rows, "cell-write positions", &mut scope)?;
        pf.write_cells(vec![(j, rows, val)], &mut scope)
    }
}

/// `df.at[label, col]` scalar access by label + column name.
#[pyclass(module = "volas_rs")]
pub struct DataFrameAt {
    pub(crate) parent: Py<PyDataFrame>,
}

#[pymethods]
impl DataFrameAt {
    fn __getitem__(&self, py: Python<'_>, key: (Py<PyAny>, String)) -> PyResult<Py<PyAny>> {
        let pf = self.parent.try_borrow(py)?;
        let out: Result<Py<PyAny>, crate::array_like::DeferredError<'_>> = (|| {
            let pf = pf;
            let view = pf.read()?;
            let i = pf.meta().labels().locate(key.0.bind(py))?;
            let j = PyDataFrame::column_position(view.physical().frame(), &key.1)?;
            Ok(read_cell(py, &view, i, j)?)
        })();
        out.map_err(|err| err.into_pyerr(py))
    }

    /// `df.at[label, col] = scalar` — set a single cell by label + column name
    /// (copy-on-write).
    fn __setitem__(
        &self,
        py: Python<'_>,
        key: (Py<PyAny>, String),
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let pf = self.parent.try_borrow_mut(py)?;
        let out: Result<(), crate::array_like::DeferredError<'_>> = (|| {
            let mut pf = pf;
            let i = pf.meta().labels().locate(key.0.bind(py))?;
            let j = pf.live_column_position(&key.1)?;
            let target = pf.inner.frame().columns()[j].dtype();
            let mut budget = MemoryBudget::host_default();
            let mut scope = budget.scope();
            let val = assignment_scalar(value, target, &mut scope)?;
            let rows = vec![i];
            fund_positions(&rows, "cell-write positions", &mut scope)?;
            pf.write_cells(vec![(j, rows, val)], &mut scope)?;
            Ok(())
        })();
        out.map_err(|err| err.into_pyerr(py))
    }
}

/// Resolve a scalar label for the `.at` accessors.
pub(crate) fn scalar_label_position<'py>(
    key: &Bound<'py, PyAny>,
    labels: &Labels<'_>,
) -> Result<usize, crate::array_like::DeferredError<'py>> {
    if key.is_instance_of::<PySlice>() || crate::array_detect::is_array(key)? {
        return Err(crate::errors::type_err("at requires a single row label").into());
    }
    labels.locate(key)
}

#[cfg(test)]
mod tests;
