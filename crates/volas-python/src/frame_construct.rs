//! `DataFrame` construction, the windowing setup, and frame-level accessors
//! (timezone, shape, index, dtypes, the `.iloc`/`.loc`/`.iat`/`.at` accessors).

use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use volas_core::{CmpOp, DataFrame, Derivation, FloatNaNMode, IndicatorOptions, ReductionOptions, Tz};

use crate::timeframe::{build_agg_spec_for, resolve_time_frame};
#[allow(unused_imports)]
use crate::*;

#[pymethods]
impl PyDataFrame {
    // Constructor — the user-facing argument list & usage live in the class
    // docstring (pyo3 does not surface a `#[new]` doc comment to Python).
    #[new]
    #[pyo3(signature = (data, columns = None, index = None, time_frame = None, cumulators = None, dtype = None, window = None, max_lookback = None, *, nan_to_na = None,
        nan_policy = "propagate", ignore_na = true, window_basis = "observations", skipna = true, min_count = 1
    ))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        data: &Bound<'_, PyAny>,
        columns: Option<&Bound<'_, PyAny>>,
        index: Option<&Bound<'_, PyAny>>,
        time_frame: Option<&Bound<'_, PyAny>>,
        cumulators: Option<&Bound<'_, PyDict>>,
        dtype: Option<&str>,
        #[pyo3(from_py_with = crate::convert::extract_optional_integer)] window: Option<i128>,
        max_lookback: Option<LookbackBound>,
        nan_to_na: Option<bool>,
        nan_policy: &str,
        ignore_na: bool,
        window_basis: &str,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
    ) -> PyResult<Self> {
        let columns = crate::sequence::optional_argument_strings(columns, "columns", "column labels")?;
        // The windowing arguments are checked before any data is read.
        let indicator_options = crate::reduction::indicator_options(nan_policy, ignore_na, window_basis)?;
        let reduction_options = crate::reduction::options(skipna, min_count, nan_policy)?;
        let float_mode = crate::reduction::nan_mode(nan_to_na);
        let mut bounds = crate::frame_bounded::bounds(window, max_lookback, indicator_options)?;
        let defaults = IndicatorOptions::default();
        if time_frame.is_none() && (!skipna || reduction_options.min_count != ReductionOptions::default().min_count) {
            return Err(PyValueError::new_err("non-default skipna or min_count requires time_frame"));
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
        let Ok(cell) = source else {
            let Ok(dict) = data.cast::<PyDict>() else {
                return Err(PyTypeError::new_err(
                    "DataFrame(data): data must be a dict of columns or a volas DataFrame \
                     (for a pandas DataFrame use DataFrame.from_pandas)",
                ));
            };
            let (names, raw_values) = match &columns {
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
                    // Snapshot the whole dict once in C before any lookup or conversion
                    // so key `__eq__` or value callbacks cannot mutate later lookups.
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
                        let v = entries.get(name).ok_or_else(|| {
                            PyKeyError::new_err(format!("column \"{name}\" not found"))
                        })?;
                        values.push(v.clone());
                    }
                    (cols.clone(), values)
                }
            };
            let cast_target = dtype.map(parse_cast_target).transpose()?;
            // every input is planned within the frame's budget: what a plan holds until its
            // column is built counts while every input before it is built
            let (col_plans, index_plan) = crate::frame_budget::FrameBudget::plan(&raw_values, index, cast_target, &names, float_mode)?;
            let (vcols, labels, used) = crate::frame_budget::materialize_plans(col_plans, index_plan, cast_target, &names)?;
            // Fresh columns have no source to stage: the frame is built once, in
            // the place it is returned in.
            let df = DataFrame::new(names, vcols, None).map_err(pyerr)?;
            return Self::assemble_planned(
                df,
                None,
                index.zip(labels),
                cast_target,
                used,
                time_frame,
                cumulators,
                reduction_options,
                bounds,
            );
        };
        if let Some(cols) = columns {
            // Only projection can write to the source cache. Take a shared-buffer
            // snapshot and release the source borrow before running Python assembly
            // callbacks (such as `index=`). A callback can write equal values,
            // so only an unchanged source revision permits cache publication.
            let (revision, mut staged) = {
                let source = cell.try_borrow()?;
                if index.is_some() || dtype.is_some() || window.is_some() || time_frame.is_some() {
                    source.read()?;
                }
                let staged = source.remask_for_construction(float_mode)?;
                let revision = (staged.is_none() && indicator_options == defaults).then(|| source.revision());
                (revision, match staged {
                    Some(staged) => staged,
                    None => source.copy()?,
                })
            };
            let inner = staged.project_staged(&cols, Some(indicator_options))?;
            if require_directive && !inner.names().iter().any(|name| staged.inner.is_computed(name)) {
                crate::frame_bounded::require_directive_declaration(&mut bounds)?;
            }
            let (projected_inner, projected_tf) = if time_frame.is_some() || index.is_some() || dtype.is_some() {
                Self::validate_schema(&inner)?;
                let tf = if time_frame.is_some() { None } else { staged.tf.clone() };
                (inner, tf)
            } else {
                let projected = staged.derive_frame(inner, Derivation::NewSeries, TfDerivation::Project)?;
                (projected.inner, projected.tf)
            };
            let cache = revision.and_then(|revision| staged.into_projection_cache().map(|cache| (cache, revision)));
            let result = Self::assemble(projected_inner, projected_tf, index, dtype, time_frame, cumulators, reduction_options, bounds)?;
            if let Some((cache, revision)) = cache {
                let mut source = cell.try_borrow_mut()?;
                if source.revision() == revision {
                    source.install_projection_cache(cache);
                }
            }
            return Ok(result);
        }
        // Every other derivation only reads the source; release the borrow before
        // `Self::assemble` so Python callbacks on `index=` / `time_frame=` see it.
        let (df, tf) = {
            let source = cell.try_borrow()?;
            let remasked = source.remask_for_construction(float_mode)?;
            let source = remasked.as_ref().unwrap_or(&source);
            if index.is_none()
                && dtype.is_none()
                && window.is_none()
                && time_frame.is_none()
                && cumulators.is_none()
            {
                // `DataFrame(other)` takes exactly one snapshot, including
                // window, staleness and time-frame continuation state.
                return source.copy();
            }
            let df = if index.is_some() || dtype.is_some() {
                // Re-labelled or re-typed: a new series of the visible rows' data columns.
                let view = source.read()?;
                view.derive_data(Derivation::NewSeries)?
            } else if source.window.is_some() {
                // A windowed source exposes only its visible rows (never its hidden margin or
                // uncompacted prefix); contiguous derivation preserves any cached columns' lead
                // and checkpoints through volas-core.
                let view = source.read()?;
                view.derive_data(Derivation::Continue)?
            } else {
                if window.is_some() || time_frame.is_some() {
                    // Re-windowing or re-framing an unbounded source reads its rows.
                    source.read()?;
                }
                source.inner.try_clone().map_err(pyerr)?
            };
            (df, if time_frame.is_some() { None } else { source.tf.clone() })
        };
        Self::assemble(df, tf, index, dtype, time_frame, cumulators, reduction_options, bounds)
    }

    /// The DatetimeIndex timezone name (`"UTC"` / `"+08:00"` /
    /// `"America/New_York"`), or `None` for a tz-naive or non-datetime index —
    /// mirroring pandas `df.index.tz`. UTC-aware reports `"UTC"`: a naive
    /// axis and a UTC-anchored one are different states.
    #[getter]
    pub(crate) fn tz(&self) -> Option<String> {
        match self.inner.index().tz() {
            Tz::Naive => None,
            other => Some(other.name()),
        }
    }

    /// Reinterpret the index wall-clock as `tz` (pandas `tz_localize`): the
    /// displayed wall-clock is unchanged, each instant is recomputed. Use when
    /// data was ingested without a tz. Returns a new frame.
    pub(crate) fn tz_localize(&self, tz: &Bound<'_, PyAny>) -> PyResult<PyDataFrame> {
        let tzv = tz_from_py(tz)?;
        let inner = self.read()?.tz_localize(tzv.clone()).map_err(pyerr)?;
        self.derive_frame(inner, Derivation::NewSeries, TfDerivation::Rezone(&|bars| bars.tz_localize(tzv.clone())))
    }

    /// Tag the index's zone directly (interop-internal): `from_pandas` imports a
    /// tz-aware pandas index whose instants are ALREADY true UTC, so the zone is
    /// attached without the naive-guard that protects user-facing `tz_convert`.
    pub(crate) fn _set_index_tz(&self, py: Python<'_>, tz: &str) -> PyResult<PyDataFrame> {
        let tzv = crate::timezone::parse(py, tz)?;
        self.derive_frame(self.read()?.set_index_tz(tzv).map_err(pyerr)?, Derivation::NewSeries, TfDerivation::Drop)
    }

    /// Change the index display / matching tz without moving any instant (pandas
    /// `tz_convert`). Returns a new frame.
    pub(crate) fn tz_convert(&self, tz: &Bound<'_, PyAny>) -> PyResult<PyDataFrame> {
        let tzv = tz_from_py(tz)?;
        let inner = self.read()?.tz_convert(tzv.clone()).map_err(pyerr)?;
        self.derive_frame(inner, Derivation::NewSeries, TfDerivation::Rezone(&|bars| bars.tz_convert(tzv.clone())))
    }

    /// The column names, in order.
    ///
    /// Returns:
    ///     list[str]
    #[getter]
    pub(crate) fn columns(&self) -> Vec<String> {
        self.inner.names().to_vec()
    }

    /// The frame dimensions as ``(n_rows, n_columns)`` (pandas ``shape``).
    ///
    /// Returns:
    ///     tuple[int, int]
    #[getter]
    pub(crate) fn shape(&self) -> (usize, usize) {
        (self.logical_range().1, self.inner.width())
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
        self.window.as_ref().is_none_or(|window| self.warmed(window))
    }

    /// The physical row count actually retained (at most twice the retention: the window
    /// M and its margin, at least the margin + 2). Internal — equals ``len(df)`` for an unbounded
    /// frame; exposed so the test suite can assert a windowed frame's memory stays
    /// bounded across unbounded appends.
    #[getter]
    pub(crate) fn _physical_height(&self) -> usize {
        self.inner.height()
    }

    /// The row index as a NumPy array (``datetime64[ns]`` for a DatetimeIndex,
    /// an object array for a string index, else an integer array).
    ///
    /// Returns:
    ///     numpy.ndarray
    #[getter]
    pub(crate) fn index<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        index_values(py, &self.meta().labels().index())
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
        key.extract::<&str>().is_ok_and(|name| Self::column_position(&self.inner, name).is_ok())
    }

    #[classattr]
    fn __array_priority__() -> f64 {
        1000.0
    }

    /// `for x in df` — iterate the column names (pandas semantics).
    pub(crate) fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let names = PyList::new(py, self.inner.names())?;
        Ok(names.try_iter()?.into_any().unbind())
    }

    /// Guard the ambiguous `if df:` footgun: a DataFrame has no single truth
    /// value (pandas-style).
    pub(crate) fn __bool__(&self) -> PyResult<bool> {
        Err(PyValueError::new_err(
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
        for (name, col) in self.inner.names().iter().zip(self.inner.columns()) {
            d.set_item(name, col.dtype().to_string())?;
        }
        Ok(d)
    }
}

impl PyDataFrame {
    /// Reclassifying source values creates a new series of bars. Its derived
    /// directives bind to the reclassified values and leave the caller's cache alone.
    fn remask_for_construction(&self, mode: Option<FloatNaNMode>) -> PyResult<Option<Self>> {
        if mode != Some(FloatNaNMode::AsNA) {
            return Ok(None);
        }
        let view = self.read()?;
        let (start, len) = view.range();
        let mut remask = volas_core::reserve_rows(self.inner.width(), "NaN column flags").map_err(pyerr)?;
        for (pos, col) in self.inner.columns().iter().enumerate() {
            if !self.inner.is_computed_at(pos) {
                remask.push(col.dtype().is_float() && (start..start + len).any(|row| is_nan_at(col, row)));
            }
        }
        if !remask.iter().any(|&has_nan| has_nan) {
            return Ok(None);
        }
        let data = view.derive_data(Derivation::NewSeries)?;
        let mut budget = volas_core::MemoryBudget::host_default();
        let columns = data.columns().iter().zip(remask).map(|(col, has_nan)| {
            if has_nan {
                col.fill_nan_in_budget(volas_core::Replacement::Missing, &mut budget).map_err(pyerr)
            } else {
                Ok(col.clone())
            }
        }).collect::<PyResult<Vec<_>>>()?;
        let inner = DataFrame::new(data.names().to_vec(), columns, Some(data.index().as_ref().clone()))
            .map_err(pyerr)?;
        self.derive_frame(inner, Derivation::NewSeries, TfDerivation::Relabel).map(Some)
    }

    /// Assemble a derived frame with explicit labels, dtype and lifecycle settings.
    #[allow(clippy::too_many_arguments)]
    fn assemble(
        df: DataFrame,
        tf: Option<Box<TfState>>,
        index: Option<&Bound<'_, PyAny>>,
        dtype: Option<&str>,
        time_frame: Option<&Bound<'_, PyAny>>,
        cumulators: Option<&Bound<'_, PyDict>>,
        reduction_options: ReductionOptions,
        bounds: Option<crate::frame_bounded::Bounds>,
    ) -> PyResult<Self> {
        let (_, index_plan) = crate::frame_budget::FrameBudget::plan(&[], index, None, &[], None)?;
        let cast_target = dtype.map(parse_cast_target).transpose()?;
        let (_, labels, used) = crate::frame_budget::materialize_plans(
            Vec::<crate::frame_input::PyColumnPlan<'_>>::new(),
            index_plan,
            None,
            &[],
        )?;
        Self::assemble_planned(
            df,
            tf,
            index.zip(labels),
            cast_target,
            used,
            time_frame,
            cumulators,
            reduction_options,
            bounds,
        )
    }

    /// The frame of `df` (with a source's time-frame state `tf`) given its `index=`
    /// labels, built within the frame's budget ([`materialize_plans`]: `used_bytes` the
    /// bytes its columns and labels use), and the constructor's `dtype` / `time_frame` /
    /// window arguments.
    ///
    /// [`materialize_plans`]: crate::frame_budget::materialize_plans
    #[allow(clippy::too_many_arguments)]
    fn assemble_planned(
        df: DataFrame,
        tf: Option<Box<TfState>>,
        index: Option<(&Bound<'_, PyAny>, Column)>,
        cast_target: Option<volas_core::CastTarget<'static>>,
        used_bytes: u128,
        time_frame: Option<&Bound<'_, PyAny>>,
        cumulators: Option<&Bound<'_, PyDict>>,
        reduction_options: ReductionOptions,
        bounds: Option<crate::frame_bounded::Bounds>,
    ) -> PyResult<Self> {
        let has_index = index.is_some();
        // an explicit `index=` attaches row labels at construction (pandas
        // `DataFrame(data, index=...)`): a list / array of int64, str or datetime labels,
        // keyed like set_index keys them (a re-sent row replaces the one before; any
        // other repeated label raises). Aware labels (a frame's own `.index`) keep their
        // zone.
        let df = match index {
            None => df,
            Some((ix, col)) => {
                let tz = crate::convert::labels_zone(ix)?.unwrap_or(Tz::Naive);
                if df.width() == 0 && df.height() == 0 {
                    // a frame of no columns is as tall as its index (pandas
                    // `DataFrame({}, index=[...])`): the labels are its rows
                    let index = volas_core::Index::from_column_tz(&col, tz).map_err(pyerr)?;
                    DataFrame::new(Vec::new(), Vec::new(), Some(index)).map_err(pyerr)?
                } else {
                    df.with_labels(&col, tz, None).map_err(pyerr)?
                }
            }
        };
        // `dtype=` casts every column through the same dtype and admission owner as `astype`.
        let df = match cast_target {
            None => df,
            Some(target) => {
                // a new series: its data columns cast (a cached one is not carried)
                let base = df.derive_data(0, df.height(), Derivation::NewSeries).map_err(pyerr)?;
                let targets: Vec<(usize, volas_core::CastTarget)> = (0..base.width()).map(|pos| (pos, target)).collect();
                base.cast_columns(&targets, used_bytes).map_err(pyerr)?
            }
        };
        // A `time_frame` makes this a cumulating frame: the given rows are bars at that
        // frame (not re-aggregated), each labelled with its period start; the last one is
        // the forming bar — the first entry of the open period — so a later finer bar in
        // its period folds into it. Requires a DatetimeIndex (build one with `set_index`).
        if let Some(tf_obj) = time_frame {
            let frame = resolve_time_frame(tf_obj)?;
            let spec = build_agg_spec_for(cumulators, &df)?.with_reduction_options(reduction_options);
            let tf = TfState::seeded(frame, spec, &df)?;
            let mut df = df;
            tf.type_empty_display(&mut df)?;
            return Self::from_parts(df, Some(Box::new(tf)), None).bounded(bounds);
        }
        if cumulators.is_some() {
            return Err(PyValueError::new_err("cumulators requires time_frame"));
        }
        // Re-labelled or re-typed rows of a time-frame frame are bars that the open
        // period's fine bars no longer describe: the frame is the time-frame frame of its
        // new rows, the last one the forming bar, checked as the `time_frame` argument
        // checks its seed.
        let tf = match tf {
            Some(mut t) if has_index || cast_target.is_some() => {
                *t = t.reseeded(&df)?;
                Some(t)
            }
            tf => tf,
        };
        Self::from_parts(df, tf, None).bounded(bounds)
    }
}
