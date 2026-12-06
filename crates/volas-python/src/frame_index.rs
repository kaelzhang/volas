//! The DataFrame indexing surface: the `.iloc` / `.loc` / `.iat` / `.at`
//! accessors, axis resolution, and assignment-value coercion.

use std::sync::Arc;

use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::slice::PySliceIndices;
use pyo3::types::{PySlice, PyString, PyTuple};
use volas_core::{Column, DType, DataFrame, Index, IndexKind, Label, Series, SliceBound};
use volas_core::index::RowStride;

#[allow(unused_imports)]
use crate::*;

// --- Helpers shared by label and position assignment ---------------------

/// Convert an array-like assignment value (list / NumPy array / `Series`) to a
/// [`Column`]; core coerces it toward the target dtype.
pub(crate) fn value_to_column(v: &Bound<'_, PyAny>) -> PyResult<Column> {
    if let Some(s) = borrowed::<PySeries>(v)? {
        return Ok(s.inner.data().clone());
    }
    pyany_to_column(v)
}

/// Resolve a `df[...] = value` right-hand side for `n` selected rows: a scalar is
/// broadcast (length-1 column), an array-like must match `n`.
pub(crate) fn resolve_assignment(
    v: &Bound<'_, PyAny>,
    target: DType,
    n: usize,
) -> PyResult<Column> {
    if crate::array_like::is_array(v)? {
        let col = value_to_column(v)?;
        if col.len() != n {
            return Err(PyValueError::new_err(format!(
                "cannot assign {} values to {n} selected rows",
                col.len()
            )));
        }
        Ok(col)
    } else {
        scalar_to_column(v, target)
    }
}

/// Resolve a one-dimensional bool mask for either axis. A recognized bool dtype
/// never becomes integer positions; an untyped empty list remains a list selector.
pub(crate) fn as_bool_mask<'a>(
    sel: &Bound<'_, PyAny>, height: usize,
    labels: impl FnOnce() -> PyResult<std::borrow::Cow<'a, Index>>,
) -> PyResult<Option<Vec<usize>>> {
    if sel.is_exact_instance_of::<pyo3::types::PyBool>() {
        return Err(PyTypeError::new_err("boolean mask must be one-dimensional"));
    }
    if sel.is_exact_instance_of::<pyo3::types::PyInt>()
        || sel.is_instance_of::<PyString>()
        || sel.cast::<PySlice>().is_ok()
    {
        return Ok(None);
    }
    let collect = |bits: &[bool]| -> PyResult<Option<Vec<usize>>> {
        if bits.len() != height {
            return Err(PyValueError::new_err(format!("boolean mask length {} != axis length {height}", bits.len())));
        }
        Ok(Some({
            bits.iter()
                .enumerate()
                .filter_map(|(i, &b)| b.then_some(i))
                .collect()
        }))
    };
    if let Some(bits) = bool_mask_key(sel, labels)? {
        return collect(&bits.values());
    }
    if crate::array_like::dtype_kind(sel)? == Some(b'b') {
        return Err(PyTypeError::new_err("boolean mask must be a one-dimensional bool array, Series or list"));
    }
    Ok(None)
}

/// Resolve an `iloc` row selector (int / slice / int-list / bool-mask) to row
/// positions.
pub(crate) fn iloc_positions(sel: &Bound<'_, PyAny>, labels: &Labels<'_>) -> PyResult<Vec<usize>> {
    let height = labels.rows.len();

    if let Ok(slice) = sel.cast::<PySlice>() {
        let info = slice_indices(slice, height)?;
        return positional_slice(&info).positions();
    }
    if let Some(pos) = as_bool_mask(sel, height, || Ok(labels.index()))? {
        return Ok(pos);
    }
    if let Some(i) = position_key(sel)? {
        return Ok(vec![norm_idx(i, height)?]);
    }
    if let Some(idxs) = position_list(sel)? {
        return idxs.into_iter().map(|i| norm_idx(i, height)).collect();
    }
    Err(PyTypeError::new_err(
        "iloc row selector must be an int, slice, int list, or boolean mask",
    ))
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
            .ok_or_else(|| PyKeyError::new_err("label not found").into())
    }

    /// The visible labels as an index of their own — for a label slice, an alignment,
    /// an export (a copy when they are not every stored label).
    pub(crate) fn index(&self) -> std::borrow::Cow<'a, Index> {
        if self.rows == (0..self.index.len()) {
            std::borrow::Cow::Borrowed(self.index)
        } else {
            std::borrow::Cow::Owned(self.index.slice(self.rows.start, self.rows.end))
        }
    }
}

/// Resolve a one-dimensional sequence of row labels (list, tuple, 1-D ndarray,
/// `Series`, pandas `Index`, `range`, ...) to row positions. Returns `None` for
/// text, bytes, non-sequences, and arrays whose rank is not 1 (0-D scalars and
/// 2-D+ arrays).
fn label_sequence_positions<'py>(
    sel: &Bound<'py, PyAny>,
    labels: &Labels<'_>,
) -> Result<Option<Vec<usize>>, crate::array_like::DeferredError<'py>> {
    if !crate::sequence::is_sequence(sel)? {
        return Ok(None);
    }
    let mut pending: Option<crate::array_like::DeferredError<'py>> = None;
    let positions = crate::sequence::sequence_with(sel, "row labels", |item| match labels.locate(&item) {
        Ok(pos) => Ok(std::ops::ControlFlow::Continue(Some(pos))),
        Err(err) => {
            pending = Some(err);
            Ok(std::ops::ControlFlow::Break(()))
        }
    })?;
    if let Some(err) = pending {
        return Err(err);
    }
    Ok(positions)
}

/// Resolve a `loc` row selector over `labels`: a single label reduces the axis
/// (`RowAxis::One`); a label slice, a year / month string (its period), any 1-D
/// label sequence or a boolean mask keeps it (`RowAxis::Rows`).
fn loc_row_axis_labels<'py>(
    sel: &Bound<'py, PyAny>,
    labels: &Labels<'_>,
    height: usize,
) -> Result<RowAxis, crate::array_like::DeferredError<'py>> {
    if let Ok(slice) = sel.cast::<PySlice>() {
        return Ok(RowAxis::Rows(label_rows(&labels.index(), slice)?));
    }
    if let Some(positions) = as_bool_mask(sel, height, || Ok(labels.index()))? {
        return Ok(RowAxis::Rows(RowSel::Positions(positions)));
    }
    if let Some(positions) = label_sequence_positions(sel, labels)? {
        return Ok(RowAxis::Rows(RowSel::Positions(positions)));
    }
    if let Some(period) = period_rows(sel, labels)? {
        return Ok(RowAxis::Rows(period));
    }
    Ok(RowAxis::One(labels.locate(sel)?))
}

/// Resolve a `loc` row selector (bool-mask / label-slice / label / 1-D label
/// sequence) to row positions.
pub(crate) fn loc_positions<'py>(
    sel: &Bound<'py, PyAny>,
    labels: &Labels<'_>,
    height: usize,
) -> Result<Vec<usize>, crate::array_like::DeferredError<'py>> {
    match loc_row_axis_labels(sel, labels, height)? {
        RowAxis::One(pos) => Ok(vec![pos]),
        RowAxis::Rows(rows) => rows.positions().map_err(Into::into),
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
    let height = index.len();

    // A slice has its own index protocol. Testing it as a scalar first creates
    // and checks a TypeError on every contiguous selection.
    if let Ok(slice) = sel.cast::<PySlice>() {
        return Ok(RowAxis::Rows(positional_slice(
            &slice_indices(slice, height)?,
        )));
    }
    if let Some(positions) = as_bool_mask(sel, height, || Ok(std::borrow::Cow::Borrowed(index)))? {
        return Ok(RowAxis::Rows(RowSel::Positions(positions)));
    }
    if let Some(i) = position_key(sel)? {
        return Ok(RowAxis::One(norm_idx(i, height)?));
    }
    Ok(RowAxis::Rows(RowSel::Positions(iloc_positions(
        sel, &Labels::whole(index),
    )?)))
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
fn iloc_col_axis(sel: &Bound<'_, PyAny>, df: &DataFrame) -> PyResult<ColumnAxis> {
    let width = df.width();

    if let Ok(slice) = sel.cast::<PySlice>() {
        let info = slice_indices(slice, width)?;
        return ColumnAxis::slice(slice, info.step, |_, _| positional_slice(&info).positions());
    }
    if let Some(positions) = as_bool_mask(sel, width, || Index::new(None, volas_core::IndexKind::Str(df.names().to_vec().into())).map(std::borrow::Cow::Owned).map_err(pyerr))? {
        return Ok(ColumnAxis::Projection(positions));
    }
    if let Some(j) = position_key(sel)? {
        return Ok(ColumnAxis::One(norm_idx(j, width)?));
    }
    if let Some(idxs) = position_list(sel)? {
        return Ok(ColumnAxis::Projection(
            idxs.into_iter()
                .map(|j| norm_idx(j, width))
                .collect::<PyResult<_>>()?,
        ));
    }
    Err(PyTypeError::new_err(
        "iloc column selector must be an int, slice, or int list",
    ))
}

/// Resolve a `loc` row axis over `index`: a single label reduces the axis
/// (`RowAxis::One`); a label slice, a year / month string (its period), any 1-D
/// label sequence or a boolean mask keeps it (`RowAxis::Rows`).
pub(crate) fn loc_row_axis<'py>(
    sel: &Bound<'py, PyAny>,
    index: &Index,
    height: usize,
) -> Result<RowAxis, crate::array_like::DeferredError<'py>> {
    loc_row_axis_labels(sel, &Labels::whole(index), height)
}

/// The rows a year or a month string selects among `labels` on a datetime index — its
/// whole period (pandas partial-string indexing), as positions among them; `None` for
/// any other key. A period no row falls in is a `KeyError`. The one reading of a period
/// key, for every `.loc` read and write.
pub(crate) fn period_rows(key: &Bound<'_, PyAny>, labels: &Labels<'_>) -> PyResult<Option<RowSel>> {
    let (IndexKind::Datetime(_, tz), Ok(text)) = (labels.index.kind(), key.extract::<String>()) else {
        return Ok(None);
    };
    let Some((lo, hi, _)) = tz.period_of_text(&text, 2).map_err(pyerr)? else {
        return Ok(None);
    };
    let positions: Vec<usize> = labels
        .rows
        .clone()
        .filter(|&i| {
            labels
                .index
                .label_at(i)
                .as_i64()
                .is_some_and(|ns| ns >= lo && ns < hi)
        })
        .map(|i| i - labels.rows.start)
        .collect();
    if positions.is_empty() {
        return Err(PyKeyError::new_err(format!("label {text:?} not found")));
    }
    // contiguous on an increasing index: the selection continues
    Ok(Some(RowSel::Positions(positions)))
}

/// Resolve a `loc` column axis (name / name-list / inclusive name-slice) to
/// column positions.
fn loc_col_axis(sel: &Bound<'_, PyAny>, df: &DataFrame) -> PyResult<ColumnAxis> {
    if let Some(positions) = as_bool_mask(sel, df.width(), || Index::new(None, volas_core::IndexKind::Str(df.names().to_vec().into())).map(std::borrow::Cow::Owned).map_err(pyerr))? {
        return Ok(ColumnAxis::Projection(positions));
    }
    let pos_of = |name: &str| PyDataFrame::column_position(df, name);
    if let Ok(name) = sel.extract::<String>() {
        return Ok(ColumnAxis::One(pos_of(&name)?));
    }
    if let Some(names) = crate::sequence::probe(crate::sequence::string_items(sel, "column labels"))? {
        return Ok(ColumnAxis::Projection(
            names.iter().map(|n| pos_of(n)).collect::<PyResult<_>>()?,
        ));
    }
    if let Ok(slice) = sel.cast::<PySlice>() {
        // inclusive name bounds, then the step over the columns between them; a
        // negative step reads the bounds from the far end (`'c':'a':-1`)
        let step = slice_step(slice)?;
        return ColumnAxis::slice(slice, step, |start, stop| {
            let (start, stop) = if step < 0 { (stop, start) } else { (start, stop) };
            let lo = if start.is_none() { 0 } else { pos_of(&start.extract::<String>()?)? };
            let end = if stop.is_none() { df.width() } else { pos_of(&stop.extract::<String>()?)? + 1 };
            stepped(lo, end, step).positions().map_err(pyerr)
        });
    }
    Err(PyKeyError::new_err(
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
) -> PyResult<Py<PyAny>> {
    let df: &DataFrame = view;
    match (rows, cols) {
        (RowAxis::One(i), ColumnAxis::One(j)) => np_scalar_to_py(py, &df.columns()[j], i),
        (RowAxis::Rows(r), ColumnAxis::One(j)) => {
            let sub = project_cols(df, &[j])?.take(&r.positions()?).map_err(pyerr)?;
            let series = PySeries { inner: sub.series_at(0) };
            Ok(Py::new(py, series)?.into_any())
        }
        (RowAxis::One(i), ColumnAxis::WholeFrame) => Ok(Py::new(py, row_at(df, i)?)?.into_any()),
        (RowAxis::Rows(sel), ColumnAxis::WholeFrame) => Ok(Py::new(py, pf.derive_rows(view, &sel)?)?.into_any()),
        (RowAxis::One(i), ColumnAxis::Projection(c)) => {
            let sub = project_cols(df, &c)?.take(&[i]).map_err(pyerr)?;
            Ok(Py::new(py, PyRow { inner: sub })?.into_any())
        }
        (RowAxis::Rows(sel), ColumnAxis::Projection(c)) => {
            let names: Vec<String> = c.iter().map(|&j| df.names()[j].clone()).collect();
            let rows = pf.derive_rows(view, &sel)?;
            if let Some(cached) = names
                .iter()
                .find(|n| df.is_computed(n) && !rows.inner.has_column(n))
            {
                return Err(uncarried_cached(cached));
            }
            let inner = rows.inner.project(&names, 0, rows.inner.height()).map_err(pyerr)?;
            Ok(Py::new(py, rows.derive_frame(inner, volas_core::Derivation::NewSeries, TfDerivation::Project)?)?.into_any())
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
        PyTypeError::new_err(format!(
            "{accessor} assignment needs a (rows, column) key, e.g. df.{accessor}[mask, 'col'] = value"
        ))
    })?;
    if tup.len() != 2 {
        return Err(PyTypeError::new_err(format!(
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
        // Position the read against the logical M view (zero-cost borrow when
        // unbounded), so `iloc[i]` indexes the visible window, never the margin.
        let view = pf.read()?;
        let df = view.as_ref();
        // 2-D positional get: df.iloc[rows, cols], symmetric with __setitem__.
        if let Ok(tup) = key.cast::<PyTuple>() {
            if tup.len() == 2 {
                let rows = iloc_row_axis(&tup.get_item(0)?, df.index())?;
                let cols = iloc_col_axis(&tup.get_item(1)?, df)?;
                return select_2d(py, &pf, &view, rows, cols);
            }
        }
        match iloc_row_axis(key, df.index())? {
            RowAxis::One(i) => Ok(Py::new(py, row_at(df, i)?)?.into_any()),
            RowAxis::Rows(sel) => Ok(Py::new(py, pf.derive_rows(&view, &sel)?)?.into_any()),
        }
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
        let columns = match as_bool_mask(&col, pf.inner.width(), || Index::new(None, volas_core::IndexKind::Str(pf.inner.names().to_vec().into())).map(std::borrow::Cow::Owned).map_err(pyerr))? {
            Some(selected) => AssignmentColumns::Many(selected),
            None => AssignmentColumns::One(norm_idx(match position_key(&col)? {
                Some(j) => j,
                None => return Err(PyTypeError::new_err(format!(
                    "'{}' object cannot be interpreted as an integer", col.get_type().name()?,
                ))),
            }, pf.inner.width())?),
        };
        let positions = iloc_positions(&rows, &pf.meta().labels())?;
        pf.assign_columns(columns, positions, value)
    }
}

/// Per-dtype cache so multi-column scalar assignment converts one Python scalar
/// at most once per distinct dtype rather than allocating per column.
pub(crate) struct CachedScalar([Option<Column>; 7]);

impl CachedScalar {
    pub(crate) fn new() -> Self {
        Self([None, None, None, None, None, None, None])
    }

    pub(crate) fn get(&mut self, value: &Bound<'_, PyAny>, dtype: DType) -> PyResult<Column> {
        let slot = match dtype {
            DType::F64 => 0,
            DType::F32 => 1,
            DType::I64 => 2,
            DType::I32 => 3,
            DType::Bool => 4,
            DType::Utf8 => 5,
            DType::Datetime => 6,
        };
        if let Some(col) = &self.0[slot] {
            return Ok(col.clone());
        }
        let col = scalar_to_column(value, dtype)?;
        self.0[slot] = Some(col.clone());
        Ok(col)
    }
}

impl PyDataFrame {
    /// Resolve every target value before the existing atomic cell-write owner runs.
    fn assign_columns(&mut self, columns: AssignmentColumns, positions: Vec<usize>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let columns = match columns {
            AssignmentColumns::One(j) => {
                let values = resolve_assignment(value, self.inner.columns()[j].dtype(), positions.len())?;
                return self.write_cells(vec![(j, positions, values)]);
            }
            AssignmentColumns::Many(cols) => cols,
        };
        if columns.len() > 1 && crate::array_like::is_array(value)? {
            return Err(PyTypeError::new_err("array assignment requires a single selected column"));
        }
        let count = columns.len();
        if count == 1 {
            let j = columns[0];
            let values = resolve_assignment(value, self.inner.columns()[j].dtype(), positions.len())?;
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
            let values = scalar_cache.get(value, self.inner.columns()[j].dtype())?;
            let rows = if i + 1 == count { std::mem::take(&mut positions) } else { positions.clone() };
            writes.push((j, rows, values));
        }
        self.write_cells(writes)
    }
}

pub(crate) fn row_at(df: &DataFrame, i: usize) -> PyResult<PyRow> {
    // A 1-row frame already holds row 0 in place: materialize only the index label
    // and share the column buffers without copying every column.
    if df.height() == 1 && i == 0 {
        let index = df.index().take(&[0]).map_err(pyerr)?;
        return Ok(PyRow {
            inner: DataFrame::new(df.names().to_vec(), df.columns().to_vec(), Some(index)).map_err(pyerr)?,
        });
    }
    // `take` materializes the index label (Range -> Int64([i])) and preserves
    // every column's dtype — a faithful 1-row frame.
    Ok(PyRow {
        inner: df.take(&[i]).map_err(pyerr)?,
    })
}

/// A positional slice of the visible rows, without allocating positions.
pub(crate) fn positional_slice(info: &PySliceIndices) -> RowSel {
    RowSel::Stride(RowStride::new(info.start.max(0) as usize, info.slicelength, info.step))
}

/// The rows a Python slice selects — label-based when either bound is a string
/// (`df['a':'b']`), positional otherwise.
pub(crate) fn slice_rows<'py>(
    df: &DataFrame,
    slice: &Bound<'py, PySlice>,
) -> Result<RowSel, crate::array_like::DeferredError<'py>> {
    let is_text = |o: &Bound<'_, PyAny>| o.is_instance_of::<PyString>();
    if is_text(&slice.getattr("start")?) || is_text(&slice.getattr("stop")?) {
        label_rows(df.index(), slice)
    } else {
        Ok(positional_slice(&slice_indices(slice, df.height())?))
    }
}

/// The step of a label slice: 1 when absent. A zero step is a `ValueError`, a
/// non-integer step a `TypeError`, as for a Python sequence; a step past `isize`
/// saturates, as Python's own slice resolution does.
pub(crate) fn slice_step(slice: &Bound<'_, PySlice>) -> PyResult<isize> {
    match crate::convert::slice_part(&slice.getattr("step")?, "step")? {
        None => Ok(1),
        Some(0) => Err(PyValueError::new_err("slice step cannot be zero")),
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

/// The rows a label slice (`df.loc[lo:hi:step]`, both bounds inclusive) selects — the
/// one owner of label-slice semantics, for every `.loc` form and `df['a':'b']`. A
/// negative step reads the slice from its far end: `start` is then the upper bound.
pub(crate) fn label_rows<'py>(
    index: &Index,
    slice: &Bound<'py, PySlice>,
) -> Result<RowSel, crate::array_like::DeferredError<'py>> {
    let step = slice_step(slice)?;
    let (a, b) = match index.kind() {
        IndexKind::Range { .. } | IndexKind::IntRange(_) | IndexKind::Int64(_) => {
            integer_label_slice(slice, index, step < 0)?
        }
        IndexKind::Str(_) => {
            let (lo, hi) = label_bounds(slice, None, step < 0)?;
            index.label_slice(lo.as_ref(), hi.as_ref()).map_err(pyerr)?
        }
        IndexKind::Datetime(_, tz) => {
            let (lo, hi) = label_bounds(slice, Some(tz), step < 0)?;
            index.label_slice(lo.as_ref(), hi.as_ref()).map_err(pyerr)?
        }
    };
    Ok(RowSel::Stride(stepped(a, b, step)))
}

/// Resolve a label slice on an integer index (`Range`, `IntRange`, `Int64`) using exact
/// numeric bounds ([`volas_core::IntBound`]), without converting `i64` labels to `f64`
/// or calling `__index__` / `__float__` / comparison dunders. Error formatting is
/// deferred until the caller drops any live frame borrow.
fn integer_label_slice<'py>(
    slice: &Bound<'py, PySlice>,
    index: &Index,
    reversed: bool,
) -> Result<(usize, usize), crate::array_like::DeferredError<'py>> {
    let kind = if matches!(index.kind(), IndexKind::Range { .. }) {
        "a range"
    } else {
        "an int64"
    };
    let bound = |obj: &Bound<'py, PyAny>| -> Result<Option<volas_core::IntBound>, crate::array_like::DeferredError<'py>> {
        if obj.is_none() {
            return Ok(None);
        }
        if crate::coerce::is_masked_numpy_scalar(obj)? {
            return Err(crate::convert::masked_label_error().into());
        }
        match crate::array_like::integer_index_label(obj)? {
            Some(crate::array_like::NumericLabel::Ordered(bound)) => Ok(Some(bound)),
            Some(crate::array_like::NumericLabel::Nan) => {
                Err(crate::array_like::DeferredError::MissingLabel(obj.clone()))
            }
            None => Err(crate::array_like::DeferredError::BadSliceBound {
                kind,
                obj: obj.clone(),
            }),
        }
    };
    let (lower, upper) = match reversed {
        true => (slice.getattr("stop")?, slice.getattr("start")?),
        false => (slice.getattr("start")?, slice.getattr("stop")?),
    };
    let lo = bound(&lower)?;
    let hi = bound(&upper)?;
    match index.numeric_label_slice(lo, hi).map_err(pyerr)? {
        volas_core::NumericSlice::Bounds(a, b) => Ok((a, b)),
        volas_core::NumericSlice::MissingBound { right } => {
            Err(crate::array_like::DeferredError::MissingSliceBound {
                obj: if right { upper } else { lower },
                right,
            })
        }
    }
}

/// The lower and upper bound of a string (`tz == None`) or datetime (`tz == Some`)
/// label slice (`None` for an open end; `reversed`, a negative step, makes `stop` the
/// lower one), each tagged with whether it was written as a string. A bound of an
/// incomparable type raises `TypeError` without calling `__index__`.
///
/// A string bound on a `DatetimeIndex` written as a partial date (`'2024-01'`,
/// `'2024-01-02 10'`, …) names a period, as pandas reads it: a start bound is the
/// period's first instant and a stop bound its last, so `df.loc['2024-01':'2024-02']`
/// holds both whole months ([`Tz::period_of_text`](volas_core::Tz::period_of_text)).
fn label_bounds<'py>(
    slice: &Bound<'py, PySlice>,
    tz: Option<&volas_core::Tz>,
    reversed: bool,
) -> Result<(Option<SliceBound>, Option<SliceBound>), crate::array_like::DeferredError<'py>> {
    let bound = |obj: Bound<'py, PyAny>, stop: bool| -> Result<Option<SliceBound>, crate::array_like::DeferredError<'py>> {
        if obj.is_none() {
            return Ok(None);
        }
        let text = obj.is_instance_of::<PyString>();
        let label = match tz {
            None => {
                if text {
                    Label::Str(obj.extract()?)
                } else {
                    return Err(crate::array_like::DeferredError::BadSliceBound {
                        kind: "a string",
                        obj,
                    });
                }
            }
            Some(tz) if text => {
                let ns = match tz.period_of_text(&obj.extract::<String>()?, 6).map_err(pyerr)? {
                    Some((start, end, _)) => if stop { end - 1 } else { start },
                    // A string naming no instant cannot bound a datetime slice.
                    None => match crate::convert::parse_ts_in_tz(&obj, tz) {
                        Ok(ns) => ns,
                        Err(e) if e.is_instance_of::<PyValueError>(obj.py()) => {
                            return Err(crate::array_like::DeferredError::InvalidDatetimeSliceBound {
                                obj,
                                cause: e,
                            });
                        }
                        Err(e) => return Err(e.into()),
                    },
                };
                Label::I64(ns)
            }
            Some(tz) => match crate::convert::parse_ts_for_label(&obj, tz) {
                Ok(ns) => Label::I64(ns),
                Err(e) if e.is_instance_of::<PyTypeError>(obj.py()) => {
                    return Err(crate::array_like::DeferredError::BadSliceBound {
                        kind: "a datetime",
                        obj,
                    });
                }
                Err(e) => return Err(e.into()),
            },
        };
        Ok(Some(if text {
            SliceBound::text(label)
        } else {
            SliceBound::exact(label)
        }))
    };
    let (lower, upper) = match reversed {
        true => (slice.getattr("stop")?, slice.getattr("start")?),
        false => (slice.getattr("start")?, slice.getattr("stop")?),
    };
    Ok((bound(lower, false)?, bound(upper, true)?))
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
            // Resolve labels against the logical M view (zero-cost borrow when
            // unbounded), so a margin label is never addressable through `loc`.
            let view = pf.read()?;
            let df = view.as_ref();
            let index = df.index();
            // 2-D label get: df.loc[rows, col], symmetric with __setitem__.
            if let Ok(tup) = key.cast::<PyTuple>() {
                if tup.len() == 2 {
                    let rows = loc_row_axis(&tup.get_item(0)?, index, df.height())?;
                    let cols = loc_col_axis(&tup.get_item(1)?, df)?;
                    return Ok(select_2d(py, &pf, &view, rows, cols)?);
                }
            }
            match loc_row_axis(key, index, df.height())? {
                RowAxis::One(i) => Ok(Py::new(py, row_at(df, i)?)?.into_any()),
                RowAxis::Rows(sel) => Ok(Py::new(py, pf.derive_rows(&view, &sel)?)?.into_any()),
            }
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
            let columns = match as_bool_mask(&col, pf.inner.width(), || Index::new(None, volas_core::IndexKind::Str(pf.inner.names().to_vec().into())).map(std::borrow::Cow::Owned).map_err(pyerr))? {
                Some(selected) => AssignmentColumns::Many(selected),
                None => {
                    let name = col.extract::<String>().map_err(|_| PyTypeError::new_err("loc assignment column must be a single column name or boolean mask"))?;
                    AssignmentColumns::One(PyDataFrame::column_position(&pf.inner, &name)?)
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
    fn __getitem__(&self, py: Python<'_>, key: (Position, Position)) -> PyResult<Py<PyAny>> {
        let pf = self.parent.try_borrow(py)?;
        let view = pf.read()?;
        let i = norm_idx(key.0 .0, view.rows())?;
        let (col, at) = view.cells(norm_idx(key.1 .0, view.width())?);
        np_scalar_to_py(py, col, at + i)
    }

    /// `df.iat[i, j] = scalar` — set a single cell by position (copy-on-write).
    fn __setitem__(
        &self,
        py: Python<'_>,
        key: (Position, Position),
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let mut pf = self.parent.try_borrow_mut(py)?;
        let i = norm_idx(key.0 .0, pf.meta().range().1)?;
        let j = norm_idx(key.1 .0, pf.inner.width())?;
        let target = pf.inner.columns()[j].dtype();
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
            let j = PyDataFrame::column_position(&view, &key.1)?;
            let (col, at) = view.cells(j);
            Ok(np_scalar_to_py(py, col, at + i)?)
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
            let j = PyDataFrame::column_position(&pf.inner, &key.1)?;
            let target = pf.inner.columns()[j].dtype();
            let val = scalar_to_column(value, target)?;
            pf.write_cells(vec![(j, vec![i], val)])?;
            Ok(())
        })();
        out.map_err(|err| err.into_pyerr(py))
    }
}

/// `series.loc[...]` label indexer.
#[pyclass(module = "volas_rs")]
pub struct SeriesLoc {
    pub(crate) inner: Series,
}

#[pymethods]
impl SeriesLoc {
    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        match loc_row_axis(key, self.inner.index(), self.inner.len()).map_err(|e| e.into_pyerr(py))? {
            RowAxis::One(pos) => np_scalar_to_py(py, self.inner.data(), pos),
            RowAxis::Rows(rows) => {
                let positions = rows.positions()?;
                let index = Arc::new(self.inner.index().take(&positions).map_err(pyerr)?);
                let data = self.inner.data().take(&positions).map_err(pyerr)?;
                let series = PySeries {
                    inner: Series::new(self.inner.name().map(str::to_owned), data, index).map_err(pyerr)?,
                };
                Ok(Py::new(py, series)?.into_any())
            }
        }
    }
}
