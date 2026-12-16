//! `DataFrame` construction, the windowing setup, and frame-level accessors
//! (timezone, shape, index, dtypes, the `.iloc`/`.loc`/`.iat`/`.at` accessors).

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use volas_core::{CmpOp, DataFrame, FloatNaNMode, MemoryBudget, MemoryReservation, ReductionOptions, Tz, VolasError};
use volas_compute::IndicatorOptions;
use volas_directive::live::{BoundedOptions, Derivation, LiveFrame, TfDerivation};
use volas_time::FormingBar;

use crate::coerce::parse_cast_target;
use crate::convert::index_values_in;
use crate::errors::pyerr;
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
        let tzv = tz_from_py(tz)?;
        let mut budget = volas_core::MemoryBudget::host_default();
        let inner = budget.transient(|budget| {
            self.data_view(budget)?.tz_localize(Some(tzv.clone()), budget).map_err(pyerr)
        })?;
        self.derive_new_series_in(
            inner,
            TfDerivation::Rezone(&|bars, budget| bars.tz_localize(Some(tzv.clone()), budget)),
            None,
            &mut budget,
        )
    }

    /// Change the index display / matching tz without moving any instant (pandas
    /// `tz_convert`). Returns a new frame.
    pub(crate) fn tz_convert(&self, tz: &Bound<'_, PyAny>) -> PyResult<PyDataFrame> {
        let tzv = tz_from_py(tz)?;
        let mut budget = volas_core::MemoryBudget::host_default();
        let mut scope = budget.scope();
        let inner = self.data_view(&mut scope)?.tz_convert(tzv.clone()).map_err(pyerr)?;
        let bytes = scope.added_bytes();
        let credit = (bytes != 0).then(|| {
            volas_core::MemoryReservation::hold_plan_bytes(&mut scope, bytes, "visible frame")
        }).transpose().map_err(pyerr)?;
        self.derive_new_series_in(
            inner,
            TfDerivation::Rezone(&|bars, _| bars.tz_convert(tzv.clone())),
            credit,
            &mut scope,
        )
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
        (self.logical_range().1, self.inner.frame().width())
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

    /// The physical row count actually retained (at most twice the retention: the window
    /// M and its margin, at least the margin + 2). Internal — equals ``len(df)`` for an unbounded
    /// frame; exposed so the test suite can assert a windowed frame's memory stays
    /// bounded across unbounded appends.
    #[getter]
    pub(crate) fn _physical_height(&self) -> usize {
        self.inner.frame().height()
    }

    /// The row index as a NumPy array (``datetime64[ns]`` for a DatetimeIndex,
    /// an object array for a string index, else an integer array).
    ///
    /// Returns:
    ///     numpy.ndarray
    #[getter]
    pub(crate) fn index<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut budget = volas_core::MemoryBudget::host_default();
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
        self.logical_range().1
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
        let budget = MemoryBudget::host_default();
        let (col_plans, index_plan) = crate::frame_budget::FrameBudget::plan_in(
            &raw_values, spec.index, cast_target, &names, spec.float_mode, &budget,
        )?;
        let mut reservation = MemoryReservation::untracked();
        let (vcols, labels, budget) = crate::frame_budget::materialize_plans_in(
            col_plans, index_plan, cast_target, &names, budget, Some(&mut reservation),
        )?;
        let df = LiveFrame::new(DataFrame::new(names, vcols, None).map_err(pyerr)?).map_err(pyerr)?;
        Self::assemble_planned(df, None, labels, cast_target, budget, Some(reservation), spec)
    }

    fn from_frame_projection(
        cell: &Bound<'_, PyDataFrame>,
        cols: &[String],
        indicator_options: IndicatorOptions,
        defaults: IndicatorOptions,
        require_directive: bool,
        mut spec: BuildSpec<'_, '_>,
    ) -> PyResult<Self> {
        let mut budget = MemoryBudget::host_default();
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
        let (inner, mut reservation) = staged.project_staged(cols, Some(indicator_options), &mut budget)?;
        if require_directive && !inner.names().iter().any(|name| staged.inner.is_computed(name)) {
            crate::frame_bounded::require_directive_declaration(&mut spec.bounds)?;
        }
        let (projected_inner, projected_tf) = if spec.time_frame.is_some() || spec.index.is_some() || spec.dtype.is_some() {
            let live = LiveFrame::new(inner).map_err(pyerr)?;
            let tf = if spec.time_frame.is_some() {
                None
            } else {
                staged
                    .tf
                    .as_deref()
                    .map(|bar| bar.try_clone(&mut budget).map(Box::new))
                    .transpose()
                    .map_err(pyerr)?
            };
            (live, tf)
        } else {
            let projected = staged.derive_new_series_in(
                inner, TfDerivation::Project, reservation.take(), &mut budget
            )?;
            (projected.inner, projected.tf)
        };
        let cache = staged.into_projection_cache().zip(revision);
        let result = Self::assemble(projected_inner, projected_tf, spec, budget, reservation)?;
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
        let mut budget = MemoryBudget::host_default();
        let (df, tf, reservation) = {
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
            let (df, reservation) = if spec.index.is_some() || spec.dtype.is_some() {
                let view = source.read()?;
                let live = budget.transient(|scope| view.derive_data_in(Derivation::NewSeries, scope))?;
                let credit = crate::frame_budget::hold_visible_slice(
                    live.frame(), view.range(), source.inner.frame().height(), &mut budget,
                )?;
                (live, credit)
            } else if source.inner.window().is_some() {
                let view = source.read()?;
                (view.derive_data_in(Derivation::Continue, &mut budget)?, None)
            } else {
                if spec.has_window || spec.time_frame.is_some() {
                    source.read()?;
                }
                (source.inner.try_clone(&mut budget).map_err(pyerr)?, None)
            };
            let tf = if spec.time_frame.is_some() {
                None
            } else {
                source
                    .tf
                    .as_deref()
                    .map(|bar| bar.try_clone(&mut budget).map(Box::new))
                    .transpose()
                    .map_err(pyerr)?
            };
            (df, tf, reservation)
        };
        Self::assemble(df, tf, spec, budget, reservation)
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
        let (start, len) = view.range();
        let frame = self.inner.frame();
        let mut remask = volas_core::reserve_rows(frame.width(), "NaN column flags").map_err(pyerr)?;
        for (pos, col) in frame.columns().iter().enumerate() {
            if !self.inner.is_computed_at(pos) {
                remask.push(col.dtype().is_float() && (start..start + len).any(|row| col.is_nan_at(row)));
            }
        }
        if !remask.iter().any(|&has_nan| has_nan) {
            return Ok(None);
        }
        let inner = budget.transient(|budget| {
            let data = view.derive_data_in(Derivation::NewSeries, budget)?.into_frame();
            let columns = data.columns().iter().zip(remask).map(|(col, has_nan)| {
                if has_nan {
                    col.fill_nan_in_budget(volas_core::Replacement::Missing, budget).map_err(pyerr)
                } else {
                    Ok(col.clone())
                }
            }).collect::<PyResult<Vec<_>>>()?;
            DataFrame::new(data.names().to_vec(), columns, Some(data.index().as_ref().clone())).map_err(pyerr)
        })?;
        self.derive_new_series_in(inner, TfDerivation::Relabel, None, budget).map(Some)
    }

    /// Assemble a derived frame with explicit labels, dtype and lifecycle settings.
    fn assemble(
        df: LiveFrame,
        tf: Option<Box<FormingBar>>,
        spec: BuildSpec<'_, '_>,
        budget: MemoryBudget,
        mut reservation: Option<MemoryReservation>,
    ) -> PyResult<Self> {
        let (_, index_plan) =
            crate::frame_budget::FrameBudget::plan_in(&[], spec.index, None, &[], None, &budget)?;
        let cast_target = spec.dtype.map(parse_cast_target).transpose()?;
        if index_plan.is_some() && reservation.is_none() {
            reservation = Some(MemoryReservation::untracked());
        }
        let (_, labels, budget) = crate::frame_budget::materialize_plans_in(
            Vec::<crate::frame_input::PyColumnPlan<'_>>::new(),
            index_plan,
            None,
            &[],
            budget,
            reservation.as_mut(),
        )?;
        Self::assemble_planned(df, tf, labels, cast_target, budget, reservation, spec)
    }

    fn assemble_planned(
        df: LiveFrame,
        tf: Option<Box<FormingBar>>,
        labels: Option<crate::frame_budget::BuiltLabels>,
        cast_target: Option<volas_core::CastTarget<'static>>,
        mut budget: MemoryBudget,
        mut reservation: Option<MemoryReservation>,
        spec: BuildSpec<'_, '_>,
    ) -> PyResult<Self> {
        let index = spec.index.zip(labels);
        let time_frame = spec.time_frame;
        let cumulators = spec.cumulators;
        let reduction_options = spec.reduction_options;
        let bounds = spec.bounds;
        let has_index = index.is_some();
        let df = match index {
            None => df,
            Some((ix, col)) => {
                let tz = crate::convert::labels_zone(ix)?.unwrap_or(Tz::Naive);
                let base = df.frame();
                if (base.width() != 0 || base.height() != 0) && col.column.len() != base.height() {
                    return Err(pyerr(VolasError::Shape(format!(
                        "index length {} != frame height {}", col.column.len(), base.height()
                    ))));
                }
                let credit = reservation.as_mut().expect("materialized labels carry build credit");
                let index = col.into_index(tz, None, &mut budget, credit)?;
                let labelled = DataFrame::new(base.names().to_vec(), base.columns().to_vec(), Some(index))
                    .map_err(pyerr)?;
                let rebind = df.reservation_bytes() != 0;
                drop(df);
                if rebind {
                    let bytes = DataFrame::allocated_storage_bytes_in_budget(
                        labelled.columns(), Some(labelled.index().as_ref()), &mut budget,
                    ).map_err(pyerr)?;
                    credit.try_resize(&mut budget, labelled.height(), bytes, "frame input bytes").map_err(pyerr)?;
                }
                LiveFrame::new(labelled).map_err(pyerr)?
            }
        };
        let df = match cast_target {
            None => df,
            Some(target) => {
                let mut projection = budget.scope();
                let base = df.data_frame_in(&mut projection).map_err(pyerr)?;
                let targets: Vec<(usize, volas_core::CastTarget)> =
                    (0..base.width()).map(|pos| (pos, target)).collect();
                let (cast, bytes) = projection.transient(|scope| {
                    let cast = base.cast_columns(&targets, scope)?;
                    let bytes = DataFrame::allocated_storage_bytes_in_budget(
                        cast.columns(), Some(cast.index().as_ref()), scope,
                    )?;
                    Ok::<_, VolasError>((cast, bytes))
                }).map_err(pyerr)?;
                drop(base);
                drop(projection);
                drop(df);
                if let Some(credit) = &mut reservation {
                    credit.try_resize(&mut budget, cast.height(), bytes, "cast frame bytes")
                        .map_err(pyerr)?;
                } else {
                    reservation = Some(MemoryReservation::try_reserve(
                        &mut budget, cast.height(), bytes, "cast frame bytes",
                    ).map_err(pyerr)?);
                }
                LiveFrame::new(cast).map_err(pyerr)?
            }
        };
        if let Some(tf_obj) = time_frame {
            let frame = resolve_time_frame(tf_obj)?;
            let mut projection = budget.scope();
            let data = df.data_frame_in(&mut projection).map_err(pyerr)?;
            let spec = build_agg_spec_for(cumulators, &data, |_| false)?.with_reduction_options(reduction_options);
            let tf = FormingBar::seeded(frame, spec, &data, &mut projection).map_err(pyerr)?;
            let df = if data.height() == 0 {
                let mut tabular = if df.has_computed() {
                    data.into_owned()
                } else {
                    drop(data);
                    df.into_frame()
                };
                tf.type_empty_display(&mut tabular).map_err(pyerr)?;
                LiveFrame::new(tabular).map_err(pyerr)?
            } else {
                drop(data);
                df
            };
            drop(projection);
            return Self::from_parts(df, Some(Box::new(tf))).bounded(bounds, reservation, &mut budget);
        }
        if cumulators.is_some() {
            return Err(crate::errors::val_err("cumulators requires time_frame"));
        }
        let tf = match tf {
            Some(mut t) if has_index || cast_target.is_some() => {
                let mut projection = budget.scope();
                let data = df.data_frame_in(&mut projection).map_err(pyerr)?;
                *t = t.reseeded(&data, &mut projection).map_err(pyerr)?;
                Some(t)
            }
            tf => tf,
        };
        Self::from_parts(df, tf).bounded(bounds, reservation, &mut budget)
    }
}
