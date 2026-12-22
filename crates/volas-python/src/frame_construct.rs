//! `DataFrame` construction, the windowing setup, and frame-level accessors
//! (timezone, shape, index, dtypes, the `.iloc`/`.loc`/`.iat`/`.at` accessors).

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use volas_core::budget::{try_alloc_exact_vec, MemoryBudget};
use volas_core::{CmpOp, DataFrame, FloatNaNMode, ReductionOptions, Tz, VolasError};
use volas_compute::IndicatorOptions;
use volas_directive::live::{BoundedOptions, FrameEdit, LiveFrame, RowSelection};
use volas_time::FormingBar;

use crate::coerce::parse_cast_target;
use crate::convert::index_values_in;
use crate::errors::{pyerr, service_pyerr};
use crate::frame::PyDataFrame;
use crate::frame_bounded::LookbackBound;
use crate::frame_index::{DataFrameAt, DataFrameILoc, DataFrameIat, DataFrameLoc};
use crate::scalar::tz_from_py;
use crate::timeframe::{build_agg_spec_for, resolve_time_frame};

#[pymethods]
impl PyDataFrame {
    // Constructor — the user-facing argument list & usage live in the class
    // docstring (pyo3 does not surface a `#[new]` doc comment to Python).
    #[new]
    #[pyo3(
        signature = (data, columns = None, index = None, time_frame = None, cumulators = None, dtype = None, window = None, max_lookback = None, *, nan_to_na = None,
            nan_policy = "propagate", ignore_na = true, window_basis = "observations", skipna = true, min_count = crate::convert::PyCount::Valid(1)
        ),
        text_signature = "(data, columns=None, index=None, time_frame=None, cumulators=None, dtype=None, window=None, max_lookback=None, *, nan_to_na=None, nan_policy='propagate', ignore_na=True, window_basis='observations', skipna=True, min_count=1)"
    )]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        data: &Bound<'_, PyAny>,
        columns: Option<&Bound<'_, PyAny>>,
        index: Option<&Bound<'_, PyAny>>,
        time_frame: Option<&Bound<'_, PyAny>>,
        cumulators: Option<&Bound<'_, PyDict>>,
        dtype: Option<&str>,
        #[pyo3(from_py_with = crate::convert::extract_optional_count)] window: Option<crate::convert::PyCount>,
        max_lookback: Option<LookbackBound>,
        nan_to_na: Option<bool>,
        nan_policy: &str,
        ignore_na: bool,
        window_basis: &str,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
    ) -> PyResult<Self> {
        let columns = crate::sequence::optional_argument_strings(columns, "columns", "column labels")?;
        // The windowing arguments are checked before any data is read.
        let indicator_options = crate::reduction::indicator_options(nan_policy, ignore_na, window_basis)?;
        let reduction_options = crate::reduction::options(skipna, min_count, nan_policy)?;
        let float_mode = crate::reduction::nan_mode(nan_to_na);
        let mut bounds = crate::frame_bounded::bounds(window, max_lookback, indicator_options)?;
        let defaults = IndicatorOptions::default();
        if time_frame.is_none() && cumulators.is_some() {
            return Err(crate::errors::val_err("cumulators requires time_frame"));
        }
        if time_frame.is_none() && (!skipna || reduction_options.min_count != ReductionOptions::default().min_count) {
            return Err(crate::errors::val_err("non-default skipna or min_count requires time_frame"));
        }
        let require_directive = indicator_options.recursive_clock != defaults.recursive_clock
            || indicator_options.window_clock != defaults.window_clock
            || (time_frame.is_none() && indicator_options.nan_policy != defaults.nan_policy);
        let source = data.cast::<PyDataFrame>();
        if require_directive && (source.is_err() || columns.as_ref().is_none_or(|cols| cols.is_empty())) {
            crate::frame_bounded::require_directive_declaration(&mut bounds)?;
        }
        // `data` is polymorphic over volas's own inputs: another volas DataFrame (copied —
        // index and any tf-state carried, exactly like `df.copy()`), or a dict of
        // columns (a fresh RangeIndex); with `columns` the frame is projected onto them. A
        // pandas DataFrame is deliberately NOT accepted here — use `DataFrame.from_pandas`, which keeps
        // volas pandas-free at import. To build a DatetimeIndex from a column, parse it with
        // `to_datetime` then `set_index` (or use `read_csv`).
        let spec = BuildSpec {
            index,
            dtype,
            has_window: window.is_some(),
            time_frame,
            cumulators,
            float_mode,
            reduction_options,
            bounds,
        };
        let Ok(cell) = source else {
            let Ok(dict) = data.cast::<PyDict>() else {
                return Err(crate::errors::type_err(
                    "DataFrame(data): data must be a dict of columns or a volas DataFrame \
                     (for a pandas DataFrame use DataFrame.from_pandas)",
                ));
            };
            return Self::from_dict_source(dict, columns.as_deref(), spec);
        };
        if let Some(cols) = columns {
            return Self::from_frame_projection(
                cell,
                &cols,
                indicator_options,
                defaults,
                require_directive,
                spec,
            );
        }
        Self::from_frame_source(cell, spec)
    }

    /// The DatetimeIndex timezone name (`"UTC"` / `"+08:00"` /
    /// `"America/New_York"`), or `None` for a tz-naive or non-datetime index —
    /// mirroring pandas `df.index.tz`. UTC-aware reports `"UTC"`: a naive
    /// axis and a UTC-anchored one are different states.
    #[getter]
    pub(crate) fn tz(&self) -> Option<String> {
        match self.inner.frame().index().tz() {
            Tz::Naive => None,
            other => Some(other.name()),
        }
    }

    /// Reinterpret the index wall-clock as `tz` (pandas `tz_localize`): the
    /// displayed wall-clock is unchanged, each instant is recomputed. Use when
    /// data was ingested without a tz. Returns a new frame.
    pub(crate) fn tz_localize(&self, tz: &Bound<'_, PyAny>) -> PyResult<PyDataFrame> {
        let tz = tz_from_py(tz)?;
        self.require_fresh()?;
        let mut budget = crate::try_tracked()?;
        self.edit_frame(FrameEdit::Localize(Some(tz)), &mut budget)
    }

    /// Change the index display / matching tz without moving any instant (pandas
    /// `tz_convert`). Returns a new frame.
    pub(crate) fn tz_convert(&self, tz: &Bound<'_, PyAny>) -> PyResult<PyDataFrame> {
        let tz = tz_from_py(tz)?;
        self.require_fresh()?;
        let mut budget = crate::try_tracked()?;
        self.edit_frame(FrameEdit::Rezone(tz), &mut budget)
    }

    /// The column names, in order.
    ///
    /// Returns:
    ///     list[str]
    #[getter]
    pub(crate) fn columns(&self) -> Vec<String> {
        self.inner.frame().names().to_vec()
    }

    /// The frame dimensions as ``(n_rows, n_columns)`` (pandas ``shape``).
    ///
    /// Returns:
    ///     tuple[int, int]
    #[getter]
    pub(crate) fn shape(&self) -> (usize, usize) {
        let view = self.inner.visible_view();
        (view.height(), view.width())
    }

    /// Whether every declared directive (``max_lookback=[...]``) in a windowed frame
    /// has recoverable history and is past its warm-up on every visible row. Its first
    /// value must be at or before the first visible row. Call ``fulfill`` for fresh values.
    /// Always ``True`` for an unbounded frame (no warm-up contract).
    ///
    /// Returns:
    ///     bool
    #[getter]
    pub(crate) fn ready(&self) -> bool {
        self.inner.is_warmed()
    }

    /// The row index as a NumPy array (``datetime64[ns]`` for a DatetimeIndex,
    /// an object array for a string index, else an integer array).
    ///
    /// Returns:
    ///     numpy.ndarray
    #[getter]
    pub(crate) fn index<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut budget = crate::try_tracked()?;
        let index = self.meta().labels().index_in(&mut budget)?;
        index_values_in(py, &index, &budget)
    }

    // The indexers hold a live reference to this frame (`Py<PyDataFrame>`), not a
    // snapshot, so `df.iloc[...] = ` / `df.loc[...] = ` mutate the frame in place
    // (copy-on-write under the hood) and reads always see the current rows.

    /// Purely integer-location indexing for selection and assignment.
    ///
    /// Get ``df.iloc[i]`` (a row), ``df.iloc[a:b]`` (a sub-frame),
    /// ``df.iloc[i, j]`` (a cell), ``df.iloc[:, j]`` (a column as a Series), or
    /// ``df.iloc[rows, cols]`` (a sub-frame). Assign ``df.iloc[rows, j] = value``
    /// (copy-on-write; a prior ``copy()`` is unaffected).
    ///
    /// Usage::
    ///
    ///     df.iloc[0]            # first row
    ///     df.iloc[-1, 3]        # last row, 4th column -> scalar
    ///     df.iloc[:, 0]         # first column as a Series
    ///     df.iloc[10:20, 0:2]   # a block
    ///     df.iloc[mask, 1] = 0  # assign a column where a boolean mask is True
    #[getter]
    pub(crate) fn iloc(slf: Bound<'_, Self>) -> DataFrameILoc {
        DataFrameILoc {
            parent: slf.unbind(),
        }
    }

    /// Label-based indexing for selection and assignment.
    ///
    /// Get ``df.loc[label]`` (a row), ``df.loc[a:b]`` (a stop-inclusive label
    /// slice), ``df.loc[label, col]`` (a cell), ``df.loc[:, col]`` (a column),
    /// or ``df.loc[mask, col]``. Assign ``df.loc[mask, 'signal'] = 1``
    /// (copy-on-write).
    ///
    /// Usage::
    ///
    ///     df.loc['2021-01-04']               # row by datetime label
    ///     df.loc['2021-01':'2021-03']        # inclusive label slice
    ///     df.loc[df['close'] > df['open'], 'signal'] = 1
    #[getter]
    pub(crate) fn loc(slf: Bound<'_, Self>) -> DataFrameLoc {
        DataFrameLoc {
            parent: slf.unbind(),
        }
    }

    /// Fast scalar access by integer position: ``df.iat[i, j]`` to get or set a
    /// single cell (copy-on-write).
    ///
    /// Usage::
    ///
    ///     df.iat[0, 3]        # the cell at row 0, column 3
    ///     df.iat[0, 3] = 1.5  # set it
    #[getter]
    pub(crate) fn iat(slf: Bound<'_, Self>) -> DataFrameIat {
        DataFrameIat {
            parent: slf.unbind(),
        }
    }

    /// Fast scalar access by label + column name: ``df.at[label, col]`` to get
    /// or set a single cell (copy-on-write).
    ///
    /// Usage::
    ///
    ///     df.at['2021-01-04', 'close']         # one cell
    ///     df.at['2021-01-04', 'close'] = 100.0 # set it
    #[getter]
    pub(crate) fn at(slf: Bound<'_, Self>) -> DataFrameAt {
        DataFrameAt {
            parent: slf.unbind(),
        }
    }

    pub(crate) fn __len__(&self) -> usize {
        self.inner.visible_view().height()
    }

    /// `name in df` — whether a column exists (exact name or equivalent directive spelling).
    pub(crate) fn __contains__(&self, key: &Bound<'_, PyAny>) -> bool {
        key.extract::<&str>().is_ok_and(|name| self.live_column_position(name).is_ok())
    }

    #[classattr]
    fn __array_priority__() -> f64 {
        1000.0
    }

    /// `for x in df` — iterate the column names (pandas semantics).
    pub(crate) fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let names = PyList::new(py, self.inner.frame().names())?;
        Ok(names.try_iter()?.into_any().unbind())
    }

    /// Guard the ambiguous `if df:` footgun: a DataFrame has no single truth
    /// value (pandas-style).
    pub(crate) fn __bool__(&self) -> PyResult<bool> {
        Err(crate::errors::val_err(
            "The truth value of a DataFrame is ambiguous — use len(df) or an explicit reduction",
        ))
    }

    /// Element-wise `==` -> a bool DataFrame (pandas semantics), not identity. The
    /// operand is another DataFrame (same columns + shared index) or a scalar.
    pub(crate) fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyDataFrame> {
        self.compare(other, CmpOp::Eq)
    }

    /// Element-wise `!=` -> a bool DataFrame.
    pub(crate) fn __ne__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyDataFrame> {
        self.compare(other, CmpOp::Ne)
    }

    /// Per-column dtypes as `{name: dtype_str}` (pandas `dtypes`).
    #[getter]
    pub(crate) fn dtypes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let frame = self.inner.frame();
        for (name, col) in frame.names().iter().zip(frame.columns()) {
            d.set_item(name, col.dtype().to_string())?;
        }
        Ok(d)
    }
}

struct BuildSpec<'a, 'py> {
        index: Option<&'a Bound<'py, PyAny>>,
        dtype: Option<&'a str>,
        has_window: bool,
        time_frame: Option<&'a Bound<'py, PyAny>>,
        cumulators: Option<&'a Bound<'py, PyDict>>,
        float_mode: Option<FloatNaNMode>,
        reduction_options: ReductionOptions,
        bounds: Option<BoundedOptions>,
    }

    impl PyDataFrame {
        fn from_dict_source(
            dict: &Bound<'_, PyDict>,
            columns: Option<&[String]>,
            spec: BuildSpec<'_, '_>,
        ) -> PyResult<Self> {
            let (names, raw_values) = match columns {
                None => {
                    let items = crate::sequence::dict_items(dict);
                    let mut names = Vec::with_capacity(items.len());
                    let mut values = Vec::with_capacity(items.len());
                    for entry in items {
                        let (k, v) = entry?;
                        names.push(k.extract::<String>()?);
                        values.push(v);
                    }
                    (names, values)
                }
                Some(cols) => {
                    let items = crate::sequence::dict_items(dict);
                    let mut entries = volas_core::SeededHashMap::with_capacity_and_hasher(
                        items.len(),
                        Default::default(),
                    );
                    for entry in items {
                        let (k, v) = entry?;
                        if let Ok(key) = k.extract::<String>() {
                            entries.entry(key).or_insert(v);
                        }
                    }
                    let mut values = Vec::with_capacity(cols.len());
                    for name in cols {
                        let v = entries
                            .get(name)
                            .ok_or_else(|| pyerr(VolasError::ColumnNotFound(name.to_string())))?;
                        values.push(v.clone());
                    }
                    (cols.to_vec(), values)
                }
            };
            let cast_target = spec.dtype.map(parse_cast_target).transpose()?;
        let mut budget = crate::try_tracked()?;
        let (col_plans, index_plan) = crate::frame_budget::FrameBudget::plan_in(
            &raw_values, spec.index, cast_target, &names, spec.float_mode, &mut budget,
        )?;
        let (columns, labels) = crate::frame_budget::materialize_plans_in(
            col_plans, index_plan, cast_target, &names, &mut budget,
        )?;
        let height = columns.first().map_or(0, volas_core::Column::len);
        let index = if let Some((source, labels)) = spec.index.zip(labels) {
            let tz = crate::convert::labels_zone(source)?.unwrap_or(Tz::Naive);
            volas_core::Index::from_column_tz_funded(&labels, tz, &budget).map_err(pyerr)?
        } else {
            volas_core::Index::positional(height).map_err(pyerr)?
        };
        let shared_index = volas_core::index::SharedIndex::try_new_funded(index).map_err(pyerr)?;
        let mut schema_res = budget.try_reserve(0, "frame schema").map_err(pyerr)?;
        let (columns, cols_hold) = columns.into_parts();
        let frame = DataFrame::try_from_funded_parts(
            names, columns, cols_hold, shared_index, None, &mut schema_res, &budget,
        )
        .map_err(pyerr)?;
        drop(schema_res);
        let live = LiveFrame::new_in_budget(frame, &mut budget).map_err(service_pyerr)?;
        Self::assemble(live, spec, cast_target, &mut budget)
    }

    fn from_frame_projection(
        cell: &Bound<'_, PyDataFrame>,
        cols: &[String],
        indicator_options: IndicatorOptions,
        defaults: IndicatorOptions,
        require_directive: bool,
        mut spec: BuildSpec<'_, '_>,
    ) -> PyResult<Self> {
        let mut budget = crate::try_tracked()?;
        let (revision, mut staged) = {
            let source = cell.try_borrow()?;
            if spec.index.is_some() || spec.dtype.is_some() || spec.has_window || spec.time_frame.is_some() {
                source.read()?;
            }
            let staged = source.remask_for_construction(spec.float_mode, &mut budget)?;
            let revision = (staged.is_none() && indicator_options == defaults).then(|| source.revision());
            (
                revision,
                match staged {
                    Some(staged) => staged,
                    None => source.copy_in(&mut budget)?,
                },
            )
        };
        let options = (indicator_options != defaults).then_some(indicator_options);
        let projected = staged.project_staged(cols, options, &mut budget)?;
        if require_directive && !projected.inner.frame().names().iter().any(|name| staged.inner.is_computed(name)) {
            crate::frame_bounded::require_directive_declaration(&mut spec.bounds)?;
        }
        let cache = staged.into_projection_cache().zip(revision);
        let result = Self::assemble_source(projected.inner, spec, &mut budget)?;
        if let Some((cache, revision)) = cache {
            let mut source = cell.try_borrow_mut()?;
            if source.revision() == revision {
                source.install_projection_cache(cache);
            }
        }
        Ok(result)
    }

    fn from_frame_source(
        cell: &Bound<'_, PyDataFrame>,
        spec: BuildSpec<'_, '_>,
    ) -> PyResult<Self> {
        let mut budget = crate::try_tracked()?;
        let df = {
            let source = cell.try_borrow()?;
            let remasked = source.remask_for_construction(spec.float_mode, &mut budget)?;
            let source = remasked.as_ref().unwrap_or(&source);
            if spec.index.is_none()
                && spec.dtype.is_none()
                && !spec.has_window
                && spec.time_frame.is_none()
                && spec.cumulators.is_none()
            {
                return source.copy_in(&mut budget);
            }
            source.require_fresh()?;
            source.inner.select_rows(RowSelection::Contiguous(0..source.inner.visible_view().height()), &mut budget)
                .map_err(service_pyerr)?
        };
        Self::assemble_source(df, spec, &mut budget)
    }

    /// Reclassifying source values creates a new series of bars. Its derived
    /// directives bind to the reclassified values and leave the caller's cache alone.
    fn remask_for_construction(
        &self, mode: Option<FloatNaNMode>, budget: &mut MemoryBudget,
    ) -> PyResult<Option<Self>> {
        if mode != Some(FloatNaNMode::AsNA) {
            return Ok(None);
        }
        let view = self.read()?;
        let phys = view.phys_range();
        let frame = view.view().physical_frame();
        let mut remask_res = budget.try_reserve(0, "NaN column flags").map_err(pyerr)?;
        let mut remask =
            try_alloc_exact_vec::<bool>(frame.width(), &mut remask_res, "NaN column flags")
                .map_err(pyerr)?;
        for (pos, col) in frame.columns().iter().enumerate() {
            if !self.inner.is_computed_at(pos) {
                remask.push(col.dtype().is_float() && phys.clone().any(|row| col.is_nan_at(row)));
            }
        }
        if !remask.iter().any(|&has_nan| has_nan) {
            drop(remask);
            drop(remask_res);
            return Ok(None);
        }
        let data = self.inner.data_slice_in_budget(phys.start, phys.end, budget).map_err(pyerr)?;
        let mut cols_res = budget.try_reserve(0, "NaN reclassified columns").map_err(pyerr)?;
        let mut columns = try_alloc_exact_vec::<volas_core::Column>(
            data.width(),
            &mut cols_res,
            "NaN reclassified columns",
        )
        .map_err(pyerr)?;
        for (col, &has_nan) in data.columns().iter().zip(remask.as_slice()) {
            let col = if has_nan {
                crate::series_support::fill_nan_selection_funded(
                    col,
                    volas_core::Replacement::Missing,
                    budget,
                )
                .map_err(pyerr)?
            } else {
                col.clone()
            };
            columns.push(col);
        }
        drop(remask);
        drop(remask_res);
        let cols_hold = cols_res.into_hold().map_err(pyerr)?;
        let frame = data
            .same_schema_funded(columns, cols_hold, data.index().clone(), budget)
            .map_err(pyerr)?;
        let forming = self.inner.forming_bar().map(|forming| forming.reseeded(&frame, budget))
            .transpose().map_err(crate::errors::time_pyerr)?;
        let live = Self::with_display(frame, forming, budget)?;
        Ok(Some(Self::from_live_in(live, budget)?))
    }

    fn assemble_source(
        mut df: LiveFrame, spec: BuildSpec<'_, '_>, budget: &mut MemoryBudget,
    ) -> PyResult<Self> {
        if let Some(source) = spec.index {
            let (_, labels) = crate::frame_budget::FrameBudget::plan_in(&[], Some(source), None, &[], None, budget)?;
            let (_, labels) = crate::frame_budget::materialize_plans_in(
                Vec::<crate::frame_input::PyColumnPlan<'_>>::new(), labels, None, &[], budget,
            )?;
            let labels = labels.expect("explicit labels have an input plan");
            let tz = crate::convert::labels_zone(source)?.unwrap_or(Tz::Naive);
            let labels = volas_core::Index::from_column_tz_funded(&labels, tz, budget).map_err(pyerr)?;
            let source_frame = df.data_frame_in_budget(budget).map_err(pyerr)?;
            let width = source_frame.width();
            let height = source_frame.height();
            if (width != 0 || height != 0) && labels.len() != height {
                return Err(pyerr(VolasError::Shape(format!(
                    "index length {} != frame height {height}", labels.len()
                ))));
            }
            let shared_index = volas_core::index::SharedIndex::try_new_funded(labels).map_err(pyerr)?;
            let mut cols_res = budget.try_reserve(0, "reindexed frame columns").map_err(pyerr)?;
            let mut cols = try_alloc_exact_vec::<volas_core::Column>(
                source_frame.width(),
                &mut cols_res,
                "reindexed frame columns",
            )
            .map_err(pyerr)?;
            cols.extend(source_frame.columns().iter().cloned());
            let (cols, cols_hold) =
                crate::frame_derive::HeldVec::try_from_reservation(cols, cols_res)
                    .map_err(pyerr)?
                    .into_parts();
            let frame = source_frame
                .same_schema_funded(cols, cols_hold, shared_index, budget)
                .map_err(pyerr)?;
            let forming = if spec.time_frame.is_none() {
                df.forming_bar().map(|forming| forming.reseeded(&frame, budget))
                    .transpose().map_err(crate::errors::time_pyerr)?
            } else {
                None
            };
            drop(source_frame);
            df = Self::with_display(frame, forming, budget)?;
        }
        let target = spec.dtype.map(parse_cast_target).transpose()?;
        Self::assemble(df, spec, target, budget)
    }

    fn with_display(
        frame: DataFrame, forming: Option<FormingBar>, budget: &mut MemoryBudget,
    ) -> PyResult<LiveFrame> {
        match forming {
            Some(forming) => LiveFrame::with_forming_bar(frame, forming, budget),
            None => LiveFrame::new_in_budget(frame, budget),
        }.map_err(service_pyerr)
    }

    fn assemble(
        mut df: LiveFrame,
        spec: BuildSpec<'_, '_>,
        cast: Option<volas_core::CastTarget<'_>>,
        budget: &mut MemoryBudget,
    ) -> PyResult<Self> {
        if spec.time_frame.is_some() {
            df.clear_forming_bar();
        } else if spec.cumulators.is_some() {
            return Err(crate::errors::val_err("cumulators requires time_frame"));
        }
        if let Some(target) = cast {
            df.frame()
                .preflight_cast_columns_funded(
                    df.frame()
                        .names()
                        .iter()
                        .enumerate()
                        .filter(|(_, name)| !df.is_computed(name))
                        .map(|(pos, _)| (pos, target)),
                    "cast columns",
                    budget,
                )
                .map_err(pyerr)?;
            let mut targets_res = budget.try_reserve(0, "construction casts").map_err(pyerr)?;
            let mut targets = try_alloc_exact_vec::<(String, volas_core::CastTarget<'_>)>(
                df.frame().width(),
                &mut targets_res,
                "construction casts",
            )
            .map_err(pyerr)?;
            for name in df.frame().names().iter().filter(|name| !df.is_computed(name)) {
                targets.push((name.clone(), target));
            }
            let edited = df.edit(FrameEdit::CastColumns(targets.as_slice()), budget).map_err(service_pyerr);
            drop(targets);
            drop(targets_res);
            df = edited?;
        }
        if let Some(tf_obj) = spec.time_frame {
            let interval = resolve_time_frame(tf_obj)?;
            let agg = build_agg_spec_for(spec.cumulators, df.frame(), |name| df.is_computed(name))?
                .with_reduction_options(spec.reduction_options);
            df.attach_forming_bar(interval, agg, budget).map_err(service_pyerr)?;
        }
        let result = Self::from_live_in(df, budget)?.bounded(spec.bounds, budget)?;
        Ok(result)
    }
}
