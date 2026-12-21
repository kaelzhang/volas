//! The `volas.DataFrame` pyclass: its fields and the non-`#[pymethods]` helpers.
//! `PyRow` lives in `frame_row`; the Python method surface is split by concern
//! across `frame_construct` / `frame_reduce` / `frame_transform` / `frame_reshape`
//! / `frame_io` / `frame_repr` / `frame_access` / `frame_index` / `frame_window`.

use std::borrow::Cow;

use volas_core::ColumnView;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use volas_core::budget::{try_alloc_exact_vec, MemoryBudget, MemoryHold};
use volas_core::{CmpOp, Column, DataFrame, DType, Index, IndexKind};
use volas_directive::live::{LiveFrame, VisRow, VisibleView};

use crate::cell_scalar::{scalar_to_column, CellScalar};
use crate::coerce::pyany_to_column_named_in;
use crate::convert::borrowed;
use crate::errors::{pyerr, service_pyerr};
use crate::frame_derive::HeldVec;
use crate::frame_index::Labels;
use crate::series_support::{
    needs_replacement, require_aligned, select_funded, select_output_bytes, FillScalar,
};

// --- DataFrame state -------------------------------------------------------

/// The new series of the transformed `cols` of `df` (a [`PyDataFrame::data_view`]): its
/// names and index, its row 0 at position 0.
pub(crate) fn cells(df: &DataFrame, cols: Vec<Column>) -> PyResult<PyDataFrame> {
    let inner = df.derive_new_series_columns(cols).map_err(pyerr)?;
    PyDataFrame::plain(inner)
}

/// The new series of funded `cols` of `df`, keeping the column-vector hold live through
/// publication via [`DataFrame::same_schema_funded`].
pub(crate) fn cells_funded(
    df: &DataFrame,
    cols: Vec<Column>,
    cols_hold: MemoryHold,
    budget: &MemoryBudget,
) -> PyResult<PyDataFrame> {
    let inner = df
        .same_schema_funded(cols, cols_hold, df.index().clone(), budget)
        .map_err(pyerr)?;
    PyDataFrame::plain_in(inner, budget)
}

/// A frame's values as a reader may see them: fresh (no cached directive column waits
/// for a refresh) and only the visible rows. Only the read gate
/// ([`PyDataFrame::read`]) makes one, so every helper that takes a `&Fresh` reads
/// values the gate admitted.
pub(crate) struct Fresh<'a> {
    /// The whole (physical) live frame.
    frame: &'a LiveFrame,
    /// The read-only visible window view published by [`LiveFrame::visible_view`].
    view: VisibleView<'a>,
}

impl<'a> Fresh<'a> {
    /// Borrow the whole frame or materialize its visible rows on the caller's ledger.
    pub(crate) fn frame_in(&self, budget: &mut MemoryBudget) -> PyResult<Cow<'a, DataFrame>> {
        let physical = self.view.physical_frame();
        if self.view.height() == physical.height()
            && (self.view.is_empty()
                || self.view.resolve_visible_row(VisRow(0)).map(|p| p.0) == Some(0))
        {
            Ok(Cow::Borrowed(physical))
        } else {
            self.view.slice_frame_in(budget).map(Cow::Owned).map_err(pyerr)
        }
    }

    /// The physical live frame the visible rows are part of (a windowed frame's hidden
    /// margin included) — for a derivation, which maps the visible rows onto it so the
    /// margin serves as the lead of its cached columns; never for reading values.
    pub(crate) fn physical(&self) -> &LiveFrame {
        self.frame
    }

    /// The read-only visible window view.
    pub(crate) fn view(&self) -> VisibleView<'a> {
        self.view
    }

    /// The physical row range covered by this visible view.
    pub(crate) fn phys_range(&self) -> std::ops::Range<usize> {
        self.view
            .resolve_visible_slice(VisRow(0), self.view.height())
            .map(|r| r.start.0..r.end.0)
            .unwrap_or(0..0)
    }

    /// Resolve a visible row index to its physical row index.
    pub(crate) fn resolve_row(&self, vis: usize) -> Option<usize> {
        self.view.resolve_visible_row(VisRow(vis)).map(|p| p.0)
    }

    /// Column `j` as stored in the physical frame (for schema/dtype or indexed cell reads
    /// paired with [`Self::resolve_row`] / [`Self::phys_range`]).
    pub(crate) fn column(&self, j: usize) -> &'a Column {
        &self.view.physical_frame().columns()[j]
    }

    /// The number of visible rows.
    pub(crate) fn rows(&self) -> usize {
        self.view.height()
    }
}

/// The value-free view of a frame ([`PyDataFrame::meta`]): what a caller may read
/// without the read gate — names, dtypes, the visible row range and labels.
pub(crate) struct Meta<'a>(&'a PyDataFrame);

impl<'a> Meta<'a> {
    /// The read-only visible window view.
    pub(crate) fn view(&self) -> VisibleView<'a> {
        self.0.inner.visible_view()
    }

    /// The number of visible rows.
    pub(crate) fn height(&self) -> usize {
        self.view().height()
    }

    /// The visible rows' labels, where they lie in the frame's index.
    pub(crate) fn labels(&self) -> Labels<'a> {
        let view = self.view();
        let phys = view
            .resolve_visible_slice(VisRow(0), view.height())
            .map(|r| r.start.0..r.end.0)
            .unwrap_or(0..0);
        Labels::of(view.physical_frame().index(), phys)
    }
}

/// ``volas.DataFrame`` — an ordered, named, time-indexed OHLCV table with
/// indicator-directive indexing and pandas-compatible positional / label access.
///
/// Construct from a dict of columns, or read a CSV::
///
///     df = volas.DataFrame({'close': [10.0, 11.0], 'volume': [100, 120]})
///     df = volas.read_csv('ohlcv.csv', index_col='time')
///
/// The headline feature is string indexing: a plain column name returns that
/// column, and an *indicator directive* is computed on demand, cached, and
/// incrementally refreshed thereafter::
///
///     df['close']            # a column, as a Series
///     df['ma:5']             # SMA(5) of close (directive) — computed & cached
///     df['macd.signal']      # MACD signal line
///     df['close > open']     # a boolean directive -> bool Series
///     df[['open', 'close']]  # a sub-frame
///     df[df['close'] > 100]  # boolean-mask row filter
///
/// Positional / label access mirrors pandas via ``.iloc`` / ``.loc`` (2-D get +
/// set) and the scalar ``.iat`` / ``.at``; common transforms (``head``,
/// ``tail``, ``dropna``, ``sort_index``, ``reset_index``, ``set_index``,
/// ``rename``, ``astype``, ``to_numpy``, ``to_pandas``, ``to_csv``) follow the
/// pandas spelling. ``cumulate`` resamples to a coarser timeframe; ``append``
/// grows the frame in place for live streaming.
///
/// Passing ``window=`` makes a **bounded rolling-window** frame: only the last
/// ``window`` rows are visible, while a hidden margin of older rows
/// (``max_lookback``) is retained behind them, and memory stays bounded no matter how
/// many bars you ``append`` (ideal as a fixed-size NN feature buffer). Every indicator
/// it computes equals an unbounded frame's bit for bit: the directives declared in
/// ``max_lookback`` (computed over all the given rows; a recursion keeps a checkpoint of
/// its history across the periodic front-drop), and any other directive whose values
/// depend on a trailing window the margin holds — anything else raises. Every
/// row-facing surface (indexing, ``to_numpy``, ``to_csv``, reductions, …) sees only the
/// window; ``ready`` reports whether it has warmed up; ``fill_into`` writes the window
/// straight into a preallocated array with no temporary storage that grows with
/// the frame's rows or columns::
///
///     wf = volas.DataFrame(seed, time_frame='15m', window=30, max_lookback=['atr:14'])
///     wf.append(bar); wf.fulfill()        # fold a bar, refresh the cached atr:14
///     x = wf[['close', 'atr:14']].to_numpy('float32')   # the 30×2 feature window
///
/// Args:
///     data (dict[str, Sequence] | DataFrame): a dict of column name -> equal-length
///         values, or another volas DataFrame to copy (``DataFrame(df)`` is
///         ``df.copy()``: its cached columns, window and tf-state are carried;
///         re-labelled with ``index=`` or re-typed with ``dtype=`` it is a new series of
///         its visible data columns, and a tf-aware source gives the tf-aware frame of
///         its new rows, the last one the forming bar). A pandas DataFrame is not accepted; use
///         ``DataFrame.from_pandas``. Build a DatetimeIndex from a column with ``read_csv`` or
///         ``to_datetime`` + ``set_index`` (+ ``tz_localize`` / ``tz_convert``).
///     columns (list[str], optional): select and order the columns to keep (like
///         ``df[[...]]``: the same rows, a listed cached column as a data column of its
///         values — refreshed if stale, never continued —, a windowed source gives its
///         visible rows). On a DataFrame source, valid directives are computed on
///         first request and all entries are validated before the source changes;
///         invalid directives raise the same error as ``df[[...]]``. The constructor
///         publishes its cache to the source only with default indicator options,
///         after success, and if evaluating arguments such as ``index=`` left the
///         source unchanged. Dict sources
///         require existing keys. Duplicate identities raise, an empty list keeps no
///         column, and absent columns are never NA-filled.
///     index (Sequence, optional): row labels (int64, str or datetime), one per row,
///         unique as ``set_index`` requires them: a repeated label raises (``NaT`` is no
///         label).
///     time_frame (str | TimeFrame, optional): make this a tf-aware (cumulating) frame at
///         this bar interval. The given rows are bars at that frame, each labelled with its
///         period start; the last one is the forming bar, so a later ``append`` of a finer
///         bar in its period folds into it. Requires a DatetimeIndex.
///     cumulators (dict[str, str], optional): per-column aggregator overrides for folding
///         (e.g. ``{'amount': 'sum'}``); only meaningful together with ``time_frame``.
///     nan_policy: NaN policy for declared directives and ``time_frame`` folds.
///     ignore_na, window_basis: clocks for recursive and finite-window directives,
///         respectively. Non-default indicator options require a directive in
///         ``columns`` or ``max_lookback``. With ``time_frame``, ``nan_policy``
///         can configure folding on its own.
///     skipna, min_count: participation rules for ``time_frame`` folds.
///     dtype (str, optional): cast every column to a single dtype at construction
///         (e.g. ``'float32'``), like pandas ``DataFrame(data, dtype=...)``.
///     window (int, optional): make this a bounded rolling-window frame showing only
///         the last ``window`` rows (see above). Requires ``max_lookback``.
///     max_lookback (int | list[str], optional): REQUIRED with ``window`` (and valid only
///         with it). A **list of directives** declares them: the hidden margin
///         covers both lookback and resume reach (e.g. ``['atr:14', 'ma:50']`` -> margin 50),
///         and each is computed at construction over all the given rows and cached — a
///         recursion (EMA, Wilder smoothing, a cumulative line, …) can only be computed
///         this way, including nested and combined recursions. An **int** is the margin
///         alone. A directive requested later is computed only when it depends on a
///         trailing window of at most the margin's rows, else it raises. A list entry must
///         be a valid directive: a raw column (``'close'``) has lookback zero and stays
///         data; an unknown name (``'ma50'``) and an empty list are rejected.
#[pyclass(name = "DataFrame", module = "volas_rs")]
pub struct PyDataFrame {
    pub(crate) inner: LiveFrame,
    /// Changes when this frame writes data, column roles, or continuation state.
    /// Projection snapshots use it across Python callbacks, which can re-enter the frame.
    revision: u64,
}

impl PyDataFrame {
    /// Wrap a core frame as a plain (non-cumulating) DataFrame on the caller's budget.
    pub(crate) fn plain_in(inner: DataFrame, budget: &MemoryBudget) -> PyResult<Self> {
        let mut budget = budget.clone();
        let live = LiveFrame::new_in_budget(inner, &mut budget).map_err(service_pyerr)?;
        Ok(Self::from_live(live))
    }

    /// Wrap a core frame as a plain (non-cumulating) DataFrame — `LiveFrame::new`
    /// enforces directive-identity uniqueness so no entry point can return a frame
    /// with conflicting column identities.
    pub(crate) fn plain(inner: DataFrame) -> PyResult<Self> {
        let live = LiveFrame::new(inner).map_err(service_pyerr)?;
        Ok(Self::from_live(live))
    }

    /// Wrap already validated parts as a new frame with its own write history.
    pub(crate) fn from_live(inner: LiveFrame) -> Self {
        Self { inner, revision: 0 }
    }

    pub(crate) fn revision(&self) -> u64 {
        self.revision
    }

    pub(crate) fn record_write(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    /// THE read gate — the one freshness rule every reader of this frame's values goes
    /// through, and the only way to obtain them: while a cached directive column is stale
    /// (an append or a column write left it to recompute), a read raises instead of
    /// returning or deriving from its placeholders. The check covers the whole physical
    /// frame, a windowed frame's hidden margin included (a visible slice would no longer
    /// know the column is cached). The [`Fresh`] it returns holds the visible rows only.
    /// A column read (`df[d]`, `df[[...]]`, `get_column`) refreshes the columns it reads
    /// first; every other read and every frame operand (comparison right-hand side,
    /// `where` / mask condition, append source, constructor source) reads through this.
    /// O(cached columns).
    pub(crate) fn read(&self) -> PyResult<Fresh<'_>> {
        self.require_fresh()?;
        Ok(Fresh { frame: &self.inner, view: self.inner.visible_view() })
    }

    /// The freshness rule shared by the read gate and the write paths.
    pub(crate) fn require_fresh(&self) -> PyResult<()> {
        match self.inner.stale_cause() {
            None => Ok(()),
            Some(cause) => {
                let names = std::fmt::from_fn(|f| f.debug_list().entries(self.inner.stale_computed_names()).finish());
                Err(crate::errors::val_err(format!(
                    "frame has stale computed (directive) columns after {cause}: {names}; call fulfill() \
                     before a bulk or positional read or write, or remove a failing column with drop(axis=1)"
                )))
            }
        }
    }

    /// The value-free view of the frame a caller may read without the gate: names,
    /// dtypes, the visible row range and labels — none of a column's values.
    pub(crate) fn meta(&self) -> Meta<'_> {
        Meta(self)
    }

    /// Element-wise comparison backing `__eq__` / `__ne__`: against another
    /// DataFrame (identical column names + shared index) or a scalar (broadcast),
    /// producing a bool DataFrame. Compared by position; never auto-aligned.
    pub(crate) fn compare(&self, other: &Bound<'_, PyAny>, op: CmpOp) -> PyResult<PyDataFrame> {
        // Compare the logical M views (zero-cost borrow when unbounded) so the
        // result and the operand both span only the visible window.
        let mut budget = MemoryBudget::tracked();
        let df = &self.data_view(&mut budget)?;
        if let Some(o) = borrowed::<PyDataFrame>(other)? {
            let odf = &o.data_view(&mut budget)?;
            if df.names() != odf.names() {
                return Err(crate::errors::val_err(
                    "cannot compare DataFrames with different columns",
                ));
            }
            require_aligned(df.index(), odf.index())?;
            let mut res = budget.try_reserve(0, "compared frame bytes").map_err(pyerr)?;
            let mut cols =
                try_alloc_exact_vec::<Column>(df.width(), &mut res, "compared frame bytes")
                    .map_err(pyerr)?;
            for (pos, a) in df.columns().iter().enumerate() {
                let col = a
                    .compare_funded(volas_core::Operand::from(&odf.columns()[pos]), op, &budget)
                    .map_err(pyerr)?;
                cols.push(col);
            }
            let cols_hold = res.into_hold().map_err(pyerr)?;
            cells_funded(df, cols, cols_hold, &budget)
        } else {
            // a scalar is broadcast and typed per column; a column whose dtype the
            // scalar cannot match is a TypeError (no silent all-False mask).
            let scalar = CellScalar::of(other)?;
            let mut res = budget.try_reserve(0, "compared frame bytes").map_err(pyerr)?;
            let mut cols =
                try_alloc_exact_vec::<Column>(df.width(), &mut res, "compared frame bytes")
                    .map_err(pyerr)?;
            for c in df.columns() {
                let col = scalar.compare_column_in(c, op, &mut budget)?;
                cols.push(col);
            }
            let cols_hold = res.into_hold().map_err(pyerr)?;
            cells_funded(df, cols, cols_hold, &budget)
        }
    }

    /// The cells every value transform reads (`compare`, `fillna`, `where` / `mask`, the
    /// column-wise transforms): every column of the visible rows as data — a cached
    /// directive column's values as plain data, never continued, as a projection
    /// gives them. Read through the gate; the hidden margin of a windowed frame never
    /// reaches it.
    pub(crate) fn data_view(&self, budget: &mut MemoryBudget) -> PyResult<Cow<'_, DataFrame>> {
        self.read()?.frame_in(budget)
    }

    /// Directional fill (`forward` = ffill, else bfill) over every column,
    /// delegating to the per-column validity-aware `Column::fill_dir` so int /
    /// bool / str holes carry directionally too (like the Series version), not
    /// only float NaN. Backs `ffill` / `bfill`.
    pub(crate) fn fill_dir(&self, forward: bool) -> PyResult<PyDataFrame> {
        let mut budget = MemoryBudget::tracked();
        let df = &self.data_view(&mut budget)?;
        const ROLE: &str = "filled frame bytes";
        let op = volas_core::UnaryOp::FillDir { forward };
        // M16: check O(1) metadata-only floor across all columns first (zero scan).
        let mut has_missing_str = false;
        let meta_floor = df.columns().iter().fold(0u128, |acc, col| {
            if !col.has_missing() {
                return acc;
            }
            let bytes = match col.view() {
                ColumnView::Str(sb, _) => {
                    has_missing_str = true;
                    sb.storage_bytes()
                }
                _ => (col.len() as u128)
                    .saturating_mul(crate::frame_transform::fixed_dtype_bytes(col.dtype())),
            };
            acc.saturating_add(bytes)
        });
        if !has_missing_str {
            return crate::frame_transform::apply_column_op_with_floor(
                df,
                ROLE,
                &budget,
                |_, c| {
                    if !c.has_missing() {
                        0
                    } else {
                        (c.len() as u128)
                            .saturating_mul(crate::frame_transform::fixed_dtype_bytes(c.dtype()))
                    }
                },
                |_, c, b| c.unary_funded(op, b).map_err(pyerr),
            );
        }
        let meta_probe = budget.try_reserve(meta_floor, ROLE).map_err(pyerr)?;
        drop(meta_probe);

        let mut floors_res = budget.try_reserve(0, ROLE).map_err(pyerr)?;
        let mut floors =
            try_alloc_exact_vec::<u128>(df.width(), &mut floors_res, ROLE).map_err(pyerr)?;
        let mut cache: [Option<(volas_core::ColumnIdentity, u128)>; 8] = [None; 8];
        let mut cache_len = 0usize;
        for col in df.columns() {
            let floor = if !col.has_missing() {
                0
            } else if let ColumnView::Str(sb, valid) = col.view() {
                let id = col.storage_identity();
                if let Some(&(_, cached)) = cache[..cache_len]
                    .iter()
                    .flatten()
                    .find(|(cid, _)| *cid == id)
                {
                    cached
                } else {
                    let len = col.len();
                    let mut last_len = 0u128;
                    let mut payload = 0u128;
                    for k in 0..len {
                        let i = if forward { k } else { len - 1 - k };
                        if valid.is_valid(i) {
                            last_len = sb.get(i).len() as u128;
                        }
                        payload = payload.saturating_add(last_len);
                    }
                    let computed = ((len as u128).saturating_add(1))
                        .saturating_mul(8)
                        .saturating_add(payload);
                    if cache_len < cache.len() {
                        cache[cache_len] = Some((id, computed));
                        cache_len += 1;
                    }
                    computed
                }
            } else {
                (col.len() as u128)
                    .saturating_mul(crate::frame_transform::fixed_dtype_bytes(col.dtype()))
            };
            floors.push(floor);
        }
        let out = crate::frame_transform::apply_column_op_with_floor(
            df,
            ROLE,
            &budget,
            |pos, _| floors[pos],
            |_, c, b| c.unary_funded(op, b).map_err(pyerr),
        );
        drop(floors);
        drop(floors_res);
        out
    }

    /// `df.where` / `df.mask` shared core: per-cell keep/replace against a
    /// same-shape Boolean frame with identical columns and labels. Unknown
    /// conditions produce NA. Known conditions can select a typed replacement.
    pub(crate) fn where_mask(
        &self,
        cond: &PyDataFrame,
        other: Option<&Bound<'_, PyAny>>,
        is_where: bool,
    ) -> PyResult<PyDataFrame> {
        // Operate on the logical M view (zero-cost borrow when unbounded) so a
        // windowed frame's `cond` is matched against — and the result built from —
        // the visible rows, never the hidden margin.
        let mut budget = MemoryBudget::tracked();
        let base = &self.data_view(&mut budget)?;
        let cond_df = &cond.data_view(&mut budget)?;
        if cond_df.width() != base.width() || cond_df.height() != base.height() {
            return Err(crate::errors::val_err(
                "where/mask: `cond` must have the same shape as the frame",
            ));
        }
        if base.names() != cond_df.names() {
            return Err(crate::errors::val_err(
                "where/mask: condition columns must match the frame in the same order",
            ));
        }
        require_aligned(base.index(), cond_df.index())?;
        if let Some(cc) = cond_df.columns().iter().find(|c| c.dtype() != DType::Bool) {
            return Err(pyerr(volas_core::VolasError::DType(format!(
                "where/mask: condition must be a boolean frame, got a {} column",
                cc.dtype()
            ))));
        }
        let conditions = cond_df.columns();
        let fill = other.map(FillScalar::of_frame).transpose()?.flatten();
        const ROLE: &str = "masked frame bytes";
        let mut floors_res = budget.try_reserve(0, ROLE).map_err(pyerr)?;
        let mut floors =
            try_alloc_exact_vec::<u128>(base.width(), &mut floors_res, ROLE).map_err(pyerr)?;
        let mut cache: [Option<(volas_core::ColumnIdentity, volas_core::ColumnIdentity, u128)>; 8] =
            [None; 8];
        let mut cache_len = 0usize;
        for (pos, col) in base.columns().iter().enumerate() {
            let condition = &conditions[pos];
            let pair = (col.storage_identity(), condition.storage_identity());
            let floor = if let Some(&(_, _, cached)) = cache[..cache_len]
                .iter()
                .flatten()
                .find(|(a, b, _)| *a == pair.0 && *b == pair.1)
            {
                cached
            } else {
                let keep = volas_core::column::selection::Keep::Condition {
                    values: condition,
                    keep_on_true: is_where,
                };
                let replacement = fill
                    .as_ref()
                    .filter(|_| needs_replacement(condition, is_where));
                let computed = select_output_bytes(col, keep, replacement)?;
                if cache_len < cache.len() {
                    cache[cache_len] = Some((pair.0, pair.1, computed));
                    cache_len += 1;
                }
                computed
            };
            floors.push(floor);
        }
        let out = crate::frame_transform::apply_column_res_op_with_floors(
            base,
            ROLE,
            &floors,
            &budget,
            |pos, col, res| {
                let condition = &conditions[pos];
                let keep = volas_core::column::selection::Keep::Condition {
                    values: condition,
                    keep_on_true: is_where,
                };
                let replacement = fill
                    .as_ref()
                    .filter(|_| needs_replacement(condition, is_where));
                select_funded(col, keep, replacement, res)
            },
        );
        drop(floors);
        drop(floors_res);
        out
    }

    /// Upfront aggregate output byte floor across all distinct targeted columns
    /// of a cell-write batch (zero heap allocation). Returns `None` if any write
    /// fails basic shape/dtype/bounds checks or targets duplicate columns, so
    /// downstream validation reports the exact error.
    fn cell_writes_output_floor(&self, writes: &[(usize, Vec<usize>, Column)]) -> Option<u128> {
        let view = self.inner.visible_view();
        let vis_height = view.height();
        let frame = view.physical_frame();
        let phys_start = view.resolve_visible_row(VisRow(0)).map_or(0, |p| p.0);
        let mut prev_col: Option<usize> = None;
        let mut total = 0u128;
        for (col_pos, rows, values) in writes {
            if rows.is_empty() {
                continue;
            }
            if prev_col.is_some_and(|prev| *col_pos <= prev) {
                return None;
            }
            prev_col = Some(*col_pos);
            let col = frame.columns().get(*col_pos)?;
            let n = col.len();
            if values.len() != 1 && values.len() != rows.len() {
                return None;
            }
            if !col.dtype().accepts_write_from(values.dtype()) {
                return None;
            }
            if rows.iter().any(|&r| r >= vis_height) {
                return None;
            }
            let col_floor = match col.view() {
                ColumnView::Str(sb, valid) => {
                    let offsets = (n as u128).saturating_add(1).saturating_mul(8);
                    let existing_payload = sb.slice_bytes(0, n).saturating_sub(offsets);
                    let monotonic = rows.windows(2).all(|w| w[0] < w[1]);
                    let new_payload = if monotonic {
                        let removed = if rows.len() == n {
                            existing_payload
                        } else {
                            rows.iter().fold(0u128, |acc, &vis| {
                                let p = phys_start + vis;
                                let cell = if valid.is_valid(p) {
                                    sb.get(p).len() as u128
                                } else {
                                    0
                                };
                                acc.saturating_add(cell)
                            })
                        };
                        let added = match values.view() {
                            ColumnView::Str(vs, vv) if values.len() == 1 => {
                                let cell = if vv.is_valid(0) {
                                    vs.get(0).len() as u128
                                } else {
                                    0
                                };
                                (rows.len() as u128).saturating_mul(cell)
                            }
                            ColumnView::Str(vs, _) => {
                                let v_off = (values.len() as u128)
                                    .saturating_add(1)
                                    .saturating_mul(8);
                                vs.slice_bytes(0, values.len()).saturating_sub(v_off)
                            }
                            _ => 0,
                        };
                        existing_payload
                            .saturating_sub(removed)
                            .saturating_add(added)
                    } else {
                        match values.view() {
                            ColumnView::Str(vs, vv) if values.len() == 1 && vv.is_valid(0) => {
                                vs.get(0).len() as u128
                            }
                            _ => 0,
                        }
                    };
                    offsets.saturating_add(new_payload)
                }
                _ => (n as u128)
                    .saturating_mul(crate::frame_transform::fixed_dtype_bytes(col.dtype())),
            };
            total = total.saturating_add(col_floor);
        }
        Some(total)
    }

    /// THE cell write path — every positional, label and mask write (`iloc` / `loc` /
    /// `iat` / `at` assignment, `df[mask] = v`): each `(column, visible rows, values)`
    /// write lands in place, the values of the column's dtype (or one value,
    /// broadcast). A stale frame accepts no write — the rule of the read gate, decided
    /// here once. All or nothing: the whole batch is validated and staged before
    /// landing ([`LiveFrame::write_cells`]: a written cached column becomes plain data, every
    /// other one goes stale). Indexers supply valid, distinct column positions.
    /// A write selecting no row changes nothing.
    ///
    /// The domain stages any forming-period changes with the cell writes.
    pub(crate) fn write_cells(
        &mut self, writes: Vec<(usize, Vec<usize>, Column)>, budget: &mut MemoryBudget,
    ) -> PyResult<()> {
        self.require_fresh()?;
        if let Some(total_floor) = self.cell_writes_output_floor(&writes).filter(|&b| b > 0) {
            let preflight = budget
                .try_reserve(total_floor, "staged cell writes")
                .map_err(pyerr)?;
            drop(preflight);
        }
        let role = "Python cell writes";
        let _directory = crate::frame_budget::reserve_in_budget(
            budget,
            writes.len(),
            writes.len() as u128 * size_of::<volas_core::CellWrite>() as u128,
            role,
        )?;
        let mut typed = Vec::new();
        crate::errors::reserve_exact_vec(&mut typed, writes.len(), role)?;
        typed.extend(writes.into_iter().map(|(col, rows, values)| volas_core::CellWrite { col, rows, values }));
        let changed = typed.iter().any(|write| !write.rows.is_empty());
        self.inner.write_cells(&typed, budget).map_err(service_pyerr)?;
        if changed {
            self.record_write();
        }
        Ok(())
    }

    /// `df[row_mask] = v`: set every column's True rows to the scalar, keeping each
    /// column's dtype (pandas' whole-row boolean assignment). Every column's typed fill
    /// is resolved first (a lossy fill fails before any write), then written through
    /// `write_cells`.
    pub(crate) fn assign_row_mask(
        &mut self, mask: &[bool], value: &Bound<'_, PyAny>, budget: &mut MemoryBudget,
    ) -> PyResult<()> {
        let len = self.inner.visible_view().height();
        if mask.len() != len {
            return Err(crate::errors::val_err(format!(
                "boolean mask length {} != frame height {}",
                mask.len(),
                len
            )));
        }
        let count = mask.iter().filter(|&&m| m).count();
        let rows = {
            let mut res = budget.try_reserve(0, "mask row positions").map_err(pyerr)?;
            let mut rows =
                try_alloc_exact_vec::<usize>(count, &mut res, "mask row positions").map_err(pyerr)?;
            for (i, &m) in mask.iter().enumerate() {
                if m {
                    rows.push(i);
                }
            }
            HeldVec::try_from_reservation(rows, res).map_err(pyerr)?
        };
        self.assign_columns(crate::frame_index::AssignmentColumns::All, rows, value, budget)?;
        Ok(())
    }

    /// `df[bool_frame] = v`: per-cell assignment where the mask is True, keeping
    /// each column's dtype, through `write_cells`. The condition frame is an operand
    /// read through its gate, must be boolean (the contract of `DataFrame.where`: a
    /// numeric / string mask is rejected up front), pairs with the columns by NAME and
    /// with the rows by the one alignment rule.
    pub(crate) fn assign_cell_mask(&mut self, cond: &PyDataFrame, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let len = self.inner.visible_view().height();
        let mut budget = MemoryBudget::tracked();
        let cview = cond.data_view(&mut budget)?;
        let frame = self.inner.frame();
        if cview.width() != frame.width() || cview.height() != len {
            return Err(crate::errors::val_err(
                "df[mask] = v: `mask` must have the same shape as the frame",
            ));
        }
        let cond_df = if cview.names() == frame.names() {
            cview.into_owned()
        } else {
            let mut want: Vec<&String> = frame.names().iter().collect();
            let mut got: Vec<&String> = cview.names().iter().collect();
            want.sort();
            got.sort();
            if want != got {
                return Err(crate::errors::val_err(
                    "df[mask] = v: `mask` columns must match the frame's columns by name",
                ));
            }
            cview
                .project_funded(frame.names(), 0, cview.height(), &budget)
                .map_err(pyerr)?
        };
        self.meta().labels().index_in(&mut budget)?.require_aligned(cond_df.index()).map_err(pyerr)?;
        if let Some(cc) = cond_df.columns().iter().find(|c| !matches!(c.view(), ColumnView::Bool(..))) {
            return Err(pyerr(volas_core::VolasError::DType(format!(
                "df[mask] = v: `mask` must be a boolean frame, got a {} column",
                cc.dtype()
            ))));
        }
        let mut total_true = 0u128;
        for cond_col in cond_df.columns() {
            let ColumnView::Bool(vals, validity) = cond_col.view() else {
                unreachable!("validated boolean frame above"); // LCOV_EXCL_LINE
            };
            if validity.has_nulls() {
                return Err(crate::errors::val_err(
                    "boolean mask/condition contains volas.NA; an unknown signal is not \
                     treated as False — fill or drop the NA before masking",
                ));
            }
            total_true = total_true.saturating_add(vals.iter().filter(|&&m| m).count() as u128);
        }
        if total_true == 0 {
            CellScalar::of(value)?.require_supported()?;
        }
        let pos_bytes = total_true.saturating_mul(std::mem::size_of::<usize>() as u128);
        let frame = self.inner.frame();
        let _pos_guard = crate::frame_budget::reserve_in_budget(
            &budget,
            frame.width(),
            pos_bytes,
            "cell-write positions",
        )?;
        let mut scalar_cache = crate::frame_index::CachedScalar::new();
        let mut writes = Vec::new();
        for (j, (col, cond_col)) in frame.columns().iter().zip(cond_df.columns()).enumerate() {
            let ColumnView::Bool(vals, _) = cond_col.view() else {
                unreachable!("validated boolean frame above"); // LCOV_EXCL_LINE
            };
            let col_true = vals.iter().filter(|&&m| m).count();
            if col_true > 0 {
                let mut rows = Vec::new();
                crate::errors::reserve_exact_vec(&mut rows, col_true, "cell-write positions")?;
                rows.extend(vals.iter().enumerate().filter_map(|(i, &m)| m.then_some(i)));
                writes.push((j, rows, scalar_cache.get(value, col.dtype(), &mut budget)?));
            }
        }
        self.write_cells(writes, &mut budget)
    }
    /// Per-cell missing mask -> a bool frame; backs `isna` (want_na=true) /
    /// `notna`. Reads the column validity (every dtype), so an int/bool/str NA
    /// and a datetime NaT are detected, not just a float NaN.
    pub(crate) fn mask_na(&self, want_na: bool) -> PyResult<PyDataFrame> {
        let mut budget = MemoryBudget::tracked();
        let df = &self.data_view(&mut budget)?;
        crate::frame_transform::apply_column_op_with_floor(
            df,
            "missing-mask frame bytes",
            &budget,
            |_, c| c.len() as u128,
            |_, c, b| {
                c.unary_funded(volas_core::UnaryOp::NaMask { present: !want_na }, b)
                    .map_err(pyerr)
            },
        )
    }

    /// Build a one-row bar frame from a scalar `dict` for `append`. The timestamp lives
    /// under the key equal to the index's name (a labeled index) and is read in its own
    /// zone — an aware value an instant, a naive one a wall clock, an integer epoch-ns in
    /// the frame's — so the append's index rule judges its awareness; a `RangeIndex`
    /// auto-extends. Every other key becomes a bar column (a data column of the frame
    /// typed by it, any other key as inferred), so the append's admission judges an
    /// unknown key or a cached directive column exactly as for every other form — and a
    /// data column the dict leaves out exactly as well: it is missing in the bar.
    pub(crate) fn bar_from_dict(&self, dict: &Bound<'_, PyDict>) -> PyResult<DataFrame> {
        let live = &self.inner;
        let inner = live.frame();
        let labeled = !matches!(inner.index().kind(), IndexKind::Range { .. });
        let idx_name: Option<String> = if labeled {
            Some(inner.index().name().map(str::to_string).ok_or_else(|| {
                crate::errors::val_err(
                    "append(dict): the frame's index is unnamed — name it (set_index) so a \
                     bar's timestamp has a key, or append a Row / DataFrame instead",
                )
            })?)
        } else {
            None
        };
        // One snapshot of the bar dict before any conversion runs Python code.
        let mut data_vals: Vec<Option<Bound<'_, PyAny>>> = vec![None; inner.width()];
        let mut extras: Vec<(String, Bound<'_, PyAny>)> = Vec::new();
        let mut ts: Option<Bound<'_, PyAny>> = None;
        for entry in crate::sequence::dict_items(dict) {
            let (k, v) = entry?;
            let key: &str = k.extract()?;
            let is_idx = idx_name.as_deref() == Some(key);
            if is_idx {
                ts = Some(v.clone());
            }
            if let Some(pos) = inner.column_pos(key).filter(|&pos| !live.is_computed_at(pos)) {
                data_vals[pos] = Some(v);
            } else if !is_idx {
                extras.push((key.to_owned(), v));
            }
        }
        // The data columns in frame order, typed for raw admission, then other keys.
        let raw = self.inner.forming_bar().and_then(|tf| tf.raw_bars_or_seed());
        let mut names = Vec::with_capacity(inner.width() + extras.len());
        let mut cols = Vec::with_capacity(inner.width() + extras.len());
        for (pos, value) in data_vals.into_iter().enumerate() {
            let Some(v) = value else { continue };
            let name = &inner.names()[pos];
            let dt = match raw {
                Some(frame) => frame.column(name).map_err(pyerr)?.dtype(),
                None => inner.columns()[pos].dtype(),
            };
            cols.push(scalar_to_column(&v, dt)?);
            names.push(name.clone());
        }
        for (key, v) in extras {
            cols.push(pyany_to_column_named_in(
                &pyo3::types::PyList::new(dict.py(), [v])?.into_any(),
                None,
                None,
                &mut MemoryBudget::tracked(),
            )?);
            names.push(key);
        }
        // The one-row index. A RangeIndex auto-extends (None → a fresh range of len 1).
        let index = match idx_name {
            None => None,
            Some(key) => {
                let ts = ts.ok_or_else(|| {
                    crate::errors::val_err(format!(
                        "append(dict): missing index key {key:?} (the bar's timestamp)"
                    ))
                })?;
                Some(match inner.index().kind() {
                    IndexKind::Datetime(_, frame_tz) => {
                        let tz = match crate::convert::timestamp_zone(&ts)? {
                            crate::convert::Zone::Aware(tz) => tz,
                            crate::convert::Zone::Naive => volas_core::Tz::Naive,
                            crate::convert::Zone::Unzoned => frame_tz.clone(),
                        };
                        let ns = crate::scalar::parse_timestamp_arg(&ts, Some(&tz))?;
                        Index::new(None, volas_core::IndexKind::Datetime(vec![ns].into(), tz)).map_err(pyerr)?
                    }
                    IndexKind::Int64(_) | IndexKind::IntRange(_) => {
                        let raw = crate::convert::integer_argument(&ts, "append(dict) index label")?;
                        let label = crate::cell_scalar::py_int_to_int(
                            &raw,
                            volas_core::numeric::ExactTarget::I64,
                        )? as i64;
                        Index::from_column(&Column::i64(vec![label])).map_err(pyerr)?
                    }
                    IndexKind::Str(_) => {
                        Index::from_column(&scalar_to_column(&ts, DType::Utf8)?)
                            .map_err(pyerr)?
                    }
                    IndexKind::Range { .. } => unreachable!("labeled excludes Range"), // LCOV_EXCL_LINE
                })
            }
        };
        // a bar is one row — also one that names no column (`append({})`: every data
        // column missing in it), which no column's length can say
        match index {
            Some(index) => DataFrame::new(names, cols, Some(index)),
            None => DataFrame::from_columns(names, cols, 1),
        }
        .map_err(pyerr)
    }
}

#[cfg(test)]
mod tests;
