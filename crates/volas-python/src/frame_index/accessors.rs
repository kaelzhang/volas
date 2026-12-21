use super::*;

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
        let mut budget = MemoryBudget::tracked();
        let (rows, cols) = match key.cast::<PyTuple>() {
            Ok(tuple) if tuple.len() == 2 => {
                let rows = iloc_row_axis_labels_in(&tuple.get_item(0)?, &labels, false, &mut budget)?;
                let cols = iloc_col_axis(&tuple.get_item(1)?, view.physical().frame(), &mut budget)?;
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
        let mut budget = MemoryBudget::tracked();
        // Positions of the visible rows; the write path maps them onto the frame.
        let columns = match column_bool_mask(&col, pf.inner.frame().names(), true, &mut budget)? {
            Some(selected) => AssignmentColumns::Many(selected),
            None => AssignmentColumns::One(norm_idx(match position_key(&col)? {
                Some(j) => j,
                None => return Err(crate::errors::type_err(format!(
                    "'{}' object cannot be interpreted as an integer", col.get_type().name()?,
                ))),
            }, pf.inner.frame().width())?),
        };
        let positions = iloc_positions(&rows, &pf.meta().labels(), &mut budget)?;
        pf.assign_columns(columns, positions, value, &mut budget)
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
        &mut self, value: &Bound<'_, PyAny>, dtype: DType, budget: &mut MemoryBudget,
    ) -> PyResult<Column> {
        self.0.get_or_try_init(dtype, || assignment_scalar(value, dtype, budget)).cloned()
    }
}

impl PyDataFrame {
    /// Resolve every target value before the existing atomic cell-write owner runs.
    pub(crate) fn assign_columns(
        &mut self, columns: AssignmentColumns, positions: HeldVec<usize>, value: &Bound<'_, PyAny>,
        budget: &mut MemoryBudget,
    ) -> PyResult<()> {
        let frame = self.inner.frame();
        let selected = match &columns {
            AssignmentColumns::One(j) => std::slice::from_ref(j),
            AssignmentColumns::Many(cols) => cols.as_slice(),
            AssignmentColumns::All => &[],
        };
        let count = if matches!(columns, AssignmentColumns::All) { frame.width() } else { selected.len() };
        if count == 0 || positions.is_empty() && matches!(columns, AssignmentColumns::All) {
            crate::cell_scalar::CellScalar::of(value)?.require_supported()?;
            return self.write_cells(Vec::new(), budget);
        }
        if count == 1 && !matches!(columns, AssignmentColumns::All) {
            let j = selected[0];
            let values = resolve_assignment(value, frame.columns()[j].dtype(), &self.meta().labels(), positions.as_slice(), budget)?;
            let (rows, _rows_owner) = positions.into_parts();
            return self.write_cells(vec![(j, rows, values)], budget);
        }
        if !matches!(columns, AssignmentColumns::All) && crate::array_detect::is_array(value)? {
            return Err(crate::errors::type_err("array assignment requires a single selected column"));
        }

        if count > 1 && !positions.is_empty() {
            let extra_pos_bytes = ((count - 1) as u128)
                .saturating_mul(positions.len() as u128)
                .saturating_mul(std::mem::size_of::<usize>() as u128);
            let preflight = budget
                .try_reserve(extra_pos_bytes, "cell-write positions")
                .map_err(pyerr)?;
            drop(preflight);
        }
        let mut scalar_cache = CachedScalar::new();
        let mut remaining = Some(positions);
        let mut writes = Vec::new();
        let mut owners: Vec<MemoryHold> = Vec::new();
        crate::errors::reserve_exact_vec(&mut writes, count, "cell writes")?;
        crate::errors::reserve_exact_vec(&mut owners, count, "cell-write position owners")?;
        for i in 0..count {
            let j = if selected.is_empty() { i } else { selected[i] };
            let values = scalar_cache.get(value, frame.columns()[j].dtype(), budget)?;
            let rows = if i + 1 == count {
                remaining.take().expect("last iteration consumes owned positions")
            } else {
                fund_positions(
                    remaining.as_ref().expect("positions live until last iteration").as_slice(),
                    "cell-write positions",
                    budget,
                )?
            };
            let (rows_vec, owner) = rows.into_parts();
            owners.push(owner);
            writes.push((j, rows_vec, values));
        }
        self.write_cells(writes, budget)
    }

}

pub(super) fn row_at_in(df: &DataFrame, i: usize, budget: &mut MemoryBudget) -> PyResult<PyRow> {
    // A 1-row frame already holds row 0 in place: materialize only the index label
    // and share the column buffers without copying every column.
    if df.height() == 1 && i == 0 {
        let index = df.index().take_funded(&[0], budget).map_err(pyerr)?;
        let shared_index = volas_core::index::SharedIndex::try_new_funded(index).map_err(pyerr)?;
        let mut names_res = budget.try_reserve(0, "row frame parts").map_err(pyerr)?;
        let mut names =
            try_alloc_exact_vec::<String>(df.width(), &mut names_res, "row frame parts")
                .map_err(pyerr)?;
        for name in df.names() {
            let mut owned =
                try_alloc_exact_string(name.len(), &mut names_res, "row frame parts")
                    .map_err(pyerr)?;
            owned.push_str(name);
            names.push(owned);
        }
        let mut cols_res = budget.try_reserve(0, "row frame parts").map_err(pyerr)?;
        let mut columns =
            try_alloc_exact_vec::<Column>(df.width(), &mut cols_res, "row frame parts")
                .map_err(pyerr)?;
        for col in df.columns() {
            columns.push(col.clone());
        }
        let cols_hold = cols_res.into_hold().map_err(pyerr)?;
        let inner = DataFrame::try_from_funded_parts(
            names,
            columns,
            cols_hold,
            shared_index,
            Some(1),
            &mut names_res,
            budget,
        )
        .map_err(pyerr)?;
        drop(names_res);
        return Ok(PyRow { inner });
    }
    // Upfront O(1)-per-column aggregate floor for 1-row gather across all columns
    // before column 0 allocates (zero double-charging via drop before take_funded).
    if i < df.height() {
        let total_floor = df.columns().iter().fold(0u128, |acc, col| {
            let col_bytes = match col.view() {
                volas_core::ColumnView::Str(sb, valid) => {
                    let cell = if valid.is_valid(i) {
                        sb.get(i).len() as u128
                    } else {
                        0
                    };
                    16u128.saturating_add(cell)
                }
                _ => crate::frame_transform::fixed_dtype_bytes(col.dtype()),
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
    // `take` materializes the index label (Range -> Int64([i])) and preserves
    // every column's dtype — a faithful 1-row frame.
    Ok(PyRow {
        inner: df.take_funded(&[i], budget).map_err(pyerr)?,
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
        label_rows(&*labels.index_in(budget)?, slice)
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
            let mut budget = MemoryBudget::tracked();
            let (rows, cols) = match key.cast::<PyTuple>() {
                Ok(tuple) if tuple.len() == 2 => {
                    let rows = loc_row_axis_labels(&tuple.get_item(0)?, &labels, view.rows(), false, &mut budget)?;
                    let cols = loc_col_axis(&tuple.get_item(1)?, view.physical().frame(), &mut budget)?;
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
            let mut budget = MemoryBudget::tracked();
            let columns = match column_bool_mask(&col, pf.inner.frame().names(), true, &mut budget)? {
                Some(selected) => AssignmentColumns::Many(selected),
                None => {
                    let name = col.extract::<String>().map_err(|_| crate::errors::type_err("loc assignment column must be a single column name or boolean mask"))?;
                    AssignmentColumns::One(pf.live_column_position(&name)?)
                }
            };
            let len = pf.meta().height();
            let positions = loc_positions(&rows, &pf.meta().labels(), len, &mut budget)?;
            pf.assign_columns(columns, positions, value, &mut budget)?;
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
        let mut budget = MemoryBudget::tracked();
        let val = assignment_scalar(value, target, &mut budget)?;
        let rows = fund_positions(&[i], "cell-write positions", &mut budget)?;
        let (rows_vec, _rows_owner) = rows.into_parts();
        pf.write_cells(vec![(j, rows_vec, val)], &mut budget)?;
        Ok(())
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
            let mut budget = MemoryBudget::tracked();
            let val = assignment_scalar(value, target, &mut budget)?;
            let rows = fund_positions(&[i], "cell-write positions", &mut budget)?;
            let (rows_vec, _rows_owner) = rows.into_parts();
            pf.write_cells(vec![(j, rows_vec, val)], &mut budget)?;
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

