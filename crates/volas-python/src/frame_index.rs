//! The DataFrame indexing surface: the `.iloc` / `.loc` / `.iat` / `.at`
//! accessors, axis resolution, and assignment-value coercion.

use pyo3::prelude::*;
use pyo3::types::slice::PySliceIndices;
use pyo3::types::{PySlice, PyString, PyTuple};
use volas_core::{Column, DType, DataFrame, Index, IndexKind, MemoryBudget};
use volas_core::index::RowStride;

use crate::cell_scalar::scalar_to_column;
use crate::coerce::pyany_to_column;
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
use volas_directive::live::{Derivation, TfDerivation};

mod label_bounds;
pub(crate) use label_bounds::{label_rows, loc_positions, loc_row_axis};
#[cfg(test)]
use label_bounds::period_rows;
use label_bounds::loc_row_axis_labels;

fn column_bool_mask(
    sel: &Bound<'_, PyAny>,
    names: &[String],
    reject_na: bool,
    budget: &mut MemoryBudget,
) -> PyResult<Option<Vec<usize>>> {
    as_bool_mask(sel, names.len(), "column", reject_na, budget, |_| {
        Index::new(None, IndexKind::Str(names.to_vec().into()))
            .map(std::borrow::Cow::Owned)
            .map_err(pyerr)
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
) -> PyResult<Column> {
    let series = borrowed::<PySeries>(value)?;
    let col = if let Some(series) = &series {
        series.inner.data().clone()
    } else if crate::array_like::is_array(value)? {
        pyany_to_column(value, None)?
    } else {
        return scalar_to_column(value, target);
    };
    let n = rows.len();
    if col.len() != n {
        return Err(crate::errors::val_err(format!(
            "cannot assign {} values to {n} selected rows", col.len()
        )));
    }
    if let Some(series) = series {
        let selected = labels.index()?.take(rows).map_err(pyerr)?;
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
    if let Some(mask) = budget.transient(|scope| bool_mask_key(sel, scope, labels))? {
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

/// Resolve an `iloc` row selector (int / slice / int-list / bool-mask) to row
/// positions.
pub(crate) fn iloc_positions(sel: &Bound<'_, PyAny>, labels: &Labels<'_>) -> PyResult<Vec<usize>> {
    selection_positions(iloc_row_axis_labels(sel, labels, true)?)
}

pub(crate) fn selection_positions(row: RowAxis) -> PyResult<Vec<usize>> {
    match row {
        RowAxis::One(pos) => Ok(vec![pos]),
        RowAxis::Rows(rows) => rows.positions(),
    }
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
        self.index
            .position_in(&label, self.rows.clone())
            .map(|p| p - self.rows.start)
            .ok_or_else(|| crate::errors::key_err("label not found").into())
    }

    /// The visible labels as an index of their own — for a label slice, an alignment,
    /// an export (a copy when they are not every stored label).
    pub(crate) fn index(&self) -> PyResult<std::borrow::Cow<'a, Index>> {
        self.index_in(&mut MemoryBudget::host_default())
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
enum AssignmentColumns {
    One(usize),
    Many(Vec<usize>),
}

/// Resolve an `iloc` row axis: a bare int reduces the axis; a slice, list or
/// boolean mask keeps it.
pub(crate) fn iloc_row_axis(sel: &Bound<'_, PyAny>, index: &Index) -> PyResult<RowAxis> {
    iloc_row_axis_labels(sel, &Labels::whole(index), false)
}

fn iloc_row_axis_labels(sel: &Bound<'_, PyAny>, labels: &Labels<'_>, writing: bool) -> PyResult<RowAxis> {
    iloc_row_axis_labels_in(sel, labels, writing, &mut MemoryBudget::host_default())
}

fn iloc_row_axis_labels_in(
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
            budget.check_transient(len, len as u128 * size_of::<usize>() as u128, ROLE).map_err(pyerr)?;
            let mut positions = volas_core::reserve_rows(len, ROLE).map_err(pyerr)?;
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
            budget.check_transient(count, count as u128 * size_of::<usize>() as u128, "column positions")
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
    if let Some(positions) = crate::sequence::probe(budget.transient(|scope| {
        let names = crate::sequence::string_items_in_budget(sel, scope, 0, "column labels", |s| s)?;
        scope.check_transient(
            names.len(), names.len() as u128 * size_of::<usize>() as u128, "column positions",
        ).map_err(pyerr)?;
        let mut positions = volas_core::reserve_rows(names.len(), "column positions").map_err(pyerr)?;
        for name in &names {
            positions.push(pos_of(name)?);
        }
        Ok(positions)
    }))? {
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
            budget.check_transient(count, count as u128 * size_of::<usize>() as u128, "column positions")
                .map_err(pyerr)?;
            stride.positions().map_err(pyerr)
        });
    }
    Err(crate::errors::key_err(
        "loc column selector must be a name, name list, or name slice",
    ))
}

/// Project `df` onto `cols` (by position), carrying the index — the column-axis
/// counterpart of `DataFrame::take` (which selects rows).
pub(crate) fn project_cols(df: &DataFrame, cols: &[usize]) -> PyResult<DataFrame> {
    let names: Vec<String> = cols.iter().map(|&j| df.names()[j].clone()).collect();
    let data: Vec<Column> = cols.iter().map(|&j| df.columns()[j].clone()).collect();
    let idx = (*df.index().as_ref()).clone();
    DataFrame::new(names, data, Some(idx)).map_err(pyerr)
}

fn select_columns_in(
    rows: &RowAxis,
    budget: &mut MemoryBudget,
    resolve: impl FnOnce(&mut MemoryBudget) -> PyResult<ColumnAxis>,
) -> PyResult<ColumnAxis> {
    budget.transient(|scope| {
        if let RowAxis::Rows(RowSel::Positions(positions)) = rows {
            scope.charge_persistent(
                positions.len(),
                positions.capacity() as u128 * size_of::<usize>() as u128,
                "selected row positions",
            ).map_err(pyerr)?;
        }
        resolve(scope)
    })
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
    if let ColumnAxis::Projection(positions) = &cols {
        scope.charge_persistent(
            positions.len(),
            positions.capacity() as u128 * size_of::<usize>() as u128,
            "selected column positions",
        ).map_err(pyerr)?;
    }
    let budget = &mut *scope;
    let df = view.physical().frame();
    let start = view.range().0;
    match (rows, cols) {
        (RowAxis::One(i), ColumnAxis::One(j)) => np_scalar_to_py(py, &df.columns()[j], start + i),
        (RowAxis::Rows(r), ColumnAxis::One(j)) => {
            let mut scope = budget.scope();
            let (count, capacity) = match &r {
                RowSel::Stride(stride) => {
                    let (_, count, _) = stride.parts();
                    (count, count)
                }
                RowSel::Positions(positions) => (positions.len(), positions.capacity()),
            };
            scope.charge_persistent(count, capacity as u128 * size_of::<usize>() as u128,
                "selected row positions").map_err(pyerr)?;
            scope.mark_transient();
            let mut positions = r.positions()?;
            for row in &mut positions {
                *row += start;
            }
            let sub = project_cols(df, &[j])?.take_in_budget(&positions, &mut scope).map_err(pyerr)?;
            drop(positions);
            scope.commit();
            let series = PySeries { inner: sub.series_at(0) };
            Ok(Py::new(py, series)?.into_any())
        }
        (RowAxis::One(i), ColumnAxis::WholeFrame) => Ok(Py::new(py, row_at_in(df, start + i, budget)?)?.into_any()),
        (RowAxis::Rows(sel), ColumnAxis::WholeFrame) => Ok(Py::new(py, pf.derive_rows_in(view, &sel, budget)?)?.into_any()),
        (RowAxis::One(i), ColumnAxis::Projection(c)) => {
            let sub = project_cols(df, &c)?.take_in_budget(&[start + i], budget).map_err(pyerr)?;
            Ok(Py::new(py, PyRow { inner: sub })?.into_any())
        }
        (RowAxis::Rows(sel), ColumnAxis::Projection(c)) => {
            let names: Vec<String> = c.iter().map(|&j| df.names()[j].clone()).collect();
            let rows = pf.derive_rows_in(view, &sel, budget)?;
            drop(sel);
            if let Some(cached) = names
                .iter()
                .find(|n| pf.inner.is_computed(n) && !rows.inner.frame().has_column(n))
            {
                return Err(uncarried_cached(cached));
            }
            let inner = rows.inner.into_projection(&names, budget).map_err(pyerr)?;
            let result = PyDataFrame::derive_frame_in(
                inner, Derivation::NewSeries, rows.tf.as_deref(), TfDerivation::Project, budget,
            )?;
            Ok(Py::new(py, result)?.into_any())
        }
    }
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
                let cols = select_columns_in(&rows, &mut budget, |scope| {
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
        // Positions of the visible rows; the write path maps them onto the frame.
        let columns = match column_bool_mask(&col, pf.inner.frame().names(), true, &mut MemoryBudget::host_default())? {
            Some(selected) => AssignmentColumns::Many(selected),
            None => AssignmentColumns::One(norm_idx(match position_key(&col)? {
                Some(j) => j,
                None => return Err(crate::errors::type_err(format!(
                    "'{}' object cannot be interpreted as an integer", col.get_type().name()?,
                ))),
            }, pf.inner.frame().width())?),
        };
        let positions = iloc_positions(&rows, &pf.meta().labels())?;
        pf.assign_columns(columns, positions, value)
    }
}

/// Per-dtype cache so multi-column scalar assignment converts one Python scalar
/// at most once per distinct dtype rather than allocating per column.
pub(crate) struct CachedScalar(crate::cell_scalar::PerDType<Column>);

impl CachedScalar {
    pub(crate) fn new() -> Self {
        Self(crate::cell_scalar::PerDType::new())
    }

    pub(crate) fn get(&mut self, value: &Bound<'_, PyAny>, dtype: DType) -> PyResult<Column> {
        self.0.get_or_try_init(dtype, || scalar_to_column(value, dtype)).cloned()
    }
}

pub(crate) fn clone_positions(positions: &[usize]) -> PyResult<Vec<usize>> {
    let mut out = volas_core::reserve_rows(positions.len(), "cell-write positions").map_err(pyerr)?;
    out.extend_from_slice(positions);
    Ok(out)
}


impl PyDataFrame {
    /// Resolve every target value before the existing atomic cell-write owner runs.
    fn assign_columns(&mut self, columns: AssignmentColumns, positions: Vec<usize>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let columns = match columns {
            AssignmentColumns::One(j) => {
                let values = resolve_assignment(value, self.inner.frame().columns()[j].dtype(), &self.meta().labels(), &positions)?;
                return self.write_cells(vec![(j, positions, values)]);
            }
            AssignmentColumns::Many(cols) => cols,
        };
        if columns.len() > 1 && crate::array_like::is_array(value)? {
            return Err(crate::errors::type_err("array assignment requires a single selected column"));
        }
        let count = columns.len();
        if count == 0 {
            crate::cell_scalar::CellScalar::of(value)?.require_supported()?;
            return self.write_cells(Vec::new());
        }
        if count == 1 {
            let j = columns[0];
            let values = resolve_assignment(value, self.inner.frame().columns()[j].dtype(), &self.meta().labels(), &positions)?;
            return self.write_cells(vec![(j, positions, values)]);
        }
        let pos_bytes = (count as u128)
            .saturating_mul(positions.len() as u128)
            .saturating_mul(std::mem::size_of::<usize>() as u128);
        volas_core::admit_bytes(count, pos_bytes, "cell-write positions").map_err(pyerr)?;
        let mut scalar_cache = CachedScalar::new();
        let mut positions = positions;
        let mut writes = Vec::with_capacity(count);
        for (i, j) in columns.into_iter().enumerate() {
            let values = scalar_cache.get(value, self.inner.frame().columns()[j].dtype())?;
            let rows = if i + 1 == count { std::mem::take(&mut positions) } else { clone_positions(&positions)? };
            writes.push((j, rows, values));
        }
        self.write_cells(writes)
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
        budget.transient(|scope| label_rows(&*labels.index_in(scope)?, slice))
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
                    let cols = select_columns_in(&rows, &mut budget, |scope| {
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
            let columns = match column_bool_mask(&col, pf.inner.frame().names(), true, &mut MemoryBudget::host_default())? {
                Some(selected) => AssignmentColumns::Many(selected),
                None => {
                    let name = col.extract::<String>().map_err(|_| crate::errors::type_err("loc assignment column must be a single column name or boolean mask"))?;
                    AssignmentColumns::One(pf.live_column_position(&name)?)
                }
            };
            let len = pf.meta().range().1;
            let positions = loc_positions(&rows, &pf.meta().labels(), len)?;
            pf.assign_columns(columns, positions, value)?;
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
        let frame = view.frame_in(&mut MemoryBudget::host_default())?;
        let j = norm_idx(key.1 .0, frame.width())?;
        np_scalar_to_py(py, &frame.columns()[j], i)
    }

    /// `df.iat[i, j] = scalar` — set a single cell by position (copy-on-write).
    fn __setitem__(
        &self,
        py: Python<'_>,
        key: (Position, ColumnPosition),
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let mut pf = self.parent.try_borrow_mut(py)?;
        let i = norm_idx(key.0 .0, pf.meta().range().1)?;
        let j = norm_idx(key.1 .0, pf.inner.frame().width())?;
        let target = pf.inner.frame().columns()[j].dtype();
        let val = scalar_to_column(value, target)?;
        pf.write_cells(vec![(j, vec![i], val)])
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
            let frame = view.frame_in(&mut MemoryBudget::host_default())?;
            Ok(np_scalar_to_py(py, &frame.columns()[j], i)?)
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
            let val = scalar_to_column(value, target)?;
            pf.write_cells(vec![(j, vec![i], val)])?;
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
    if key.is_instance_of::<PySlice>() || crate::array_like::is_array(key)? {
        return Err(crate::errors::type_err("at requires a single row label").into());
    }
    labels.locate(key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::exceptions::PyMemoryError;

    #[test]
    fn rows_and_columns_transfer_shared_storage_to_the_result() {
        use volas_core::index::Label;
        use volas_directive::LiveFrame;

        crate::entry_budget::initialize();
        Python::attach(|py| {
            let values = [2.0, 3.0, 5.0, 7.0, 11.0];
            let labels = [10_i64, 11, 20, 40, 45];
            let parent_bytes = (values.len() * (2 * size_of::<i64>() + size_of::<i32>())) as u64;
            let projection_bytes = (values.len() * 2 * size_of::<i64>()) as u128;
            for same_ledger in [true, false] {
                let mut source_budget = MemoryBudget::host_default();
                let source_charge = if same_ledger { parent_bytes } else { 0 };
                // Fund the temporary row frame and the column selector. The
                // retained projection must reuse the row frame's reservation.
                let mut budget = MemoryBudget::with_cap(Some(
                    source_charge + parent_bytes + size_of::<usize>() as u64,
                ));
                let data = DataFrame::new(
                    vec!["price".into(), "volume".into()],
                    vec![Column::f64(values.to_vec()), Column::i32(vec![1; values.len()])],
                    Some(Index::new(None, IndexKind::Int64(labels.to_vec().into())).unwrap()),
                ).unwrap();
                let funding = if same_ledger { &mut budget } else { &mut source_budget };
                let parent = PyDataFrame::from_parts(LiveFrame::from_projected_in(data, None, funding).unwrap(), None);
                let child = select_2d(
                    py, &parent, &parent.read().unwrap(), RowAxis::Rows(RowSel::range(0, values.len())),
                    ColumnAxis::Projection(vec![0]), &mut budget,
                ).unwrap();
                assert_eq!(budget.committed(), u128::from(source_charge) + projection_bytes);
                assert_eq!(source_budget.committed(), u128::from(parent_bytes - source_charge));
                drop(parent);
                assert_eq!(source_budget.committed(), 0);
                assert_eq!(budget.committed(), projection_bytes);
                {
                    let child = child.bind(py).cast::<PyDataFrame>().unwrap().borrow();
                    let frame = child.inner.frame();
                    assert_eq!(frame.names(), ["price"]);
                    assert_eq!(frame.columns()[0].as_f64().unwrap(), &values);
                    for (row, label) in labels.into_iter().enumerate() {
                        assert_eq!(frame.index().label_at(row), Label::I64(label));
                    }
                }
                drop(child);
                assert_eq!(budget.committed(), 0);
            }
        });
    }

    #[test]
    fn assign_columns_returns_memory_error_when_allocator_refuses() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let n = 1003usize;
            let mut df = PyDataFrame::plain(
                DataFrame::new(
                    vec!["a".into(), "b".into()],
                    vec![Column::i64(vec![0; n]), Column::i64(vec![0; n])],
                    None,
                )
                .unwrap(),
            )
            .unwrap();
            let positions: Vec<usize> = (0..n).collect();
            let val = 9i64.into_pyobject(py).unwrap().into_any();
            let (res, fired) = crate::entry_budget::refuse_next_layout(
                n * std::mem::size_of::<usize>(),
                std::mem::align_of::<usize>(),
                || df.assign_columns(AssignmentColumns::Many(vec![0, 1]), positions, &val),
            );
            assert!(fired, "expected assign_columns positions clone to hit refusal");
            assert!(res.unwrap_err().is_instance_of::<PyMemoryError>(py));
        });
    }

    #[test]
    fn period_rows_returns_stride_without_allocating_position_vector() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let n = 1003usize;
            let base = 1_735_689_600_000_000_000i64; // 2025-01-01T00:00:00Z
            let ts: Vec<i64> = (0..n as i64).map(|i| base + i * 1_000_000_000).collect();
            let index = Index::new(None, IndexKind::Datetime(ts.into(), volas_core::Tz::Utc)).unwrap();
            let labels = Labels::whole(&index);
            let key = "2025".into_pyobject(py).unwrap().into_any();
            let (res, fired) = crate::entry_budget::refuse_next_layout(
                n * std::mem::size_of::<usize>(),
                std::mem::align_of::<usize>(),
                || period_rows(&key, &labels),
            );
            assert!(!fired, "monotonic datetime index period_rows must not allocate a positions Vec");
            assert!(matches!(res, Ok(Some(RowSel::Stride(_)))));
        });
    }

    #[test]
    fn iloc_position_list_returns_memory_error_when_allocator_refuses() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let n = 5003usize;
            // A list with a declared shape must report a fallible reservation
            // error before keeping any partially normalized selector.
            let list = pyo3::types::PyList::new(py, 0..n).unwrap();
            let index = Index::new(None, IndexKind::Range { start: 0, len: n }).unwrap();
            let (res, fired) = crate::entry_budget::refuse_next_layout(
                n * std::mem::size_of::<usize>(),
                std::mem::align_of::<usize>(),
                || iloc_row_axis(list.as_any(), &index),
            );
            assert!(fired, "expected iloc position list normalization to hit refusal");
            let Err(err) = res else { panic!("expected MemoryError") };
            assert!(err.is_instance_of::<PyMemoryError>(py));
        });
    }
}
