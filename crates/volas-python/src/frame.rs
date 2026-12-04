//! The `volas.DataFrame` pyclass: its fields and the non-`#[pymethods]` helpers.
//! `PyRow` lives in `frame_row`; the Python method surface is split by concern
//! across `frame_construct` / `frame_reduce` / `frame_transform` / `frame_reshape`
//! / `frame_io` / `frame_repr` / `frame_access` / `frame_index` / `frame_window`.

use volas_core::ColumnView;
use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use volas_core::{
    CellWrite, CmpOp, Column, DataFrame, Derivation, DType, Index,
    IndexKind, Series,
};

#[allow(unused_imports)]
use crate::*;

// --- DataFrame state -------------------------------------------------------

/// Whether a column takes part in a column-wise reduction (`sum` / `prod` / `min` /
/// `max` / `mean` / `var` / `std` / `median` / `sem` / `skew` / `kurt` / `corr` /
/// `cov` / `any` / `all`): the numeric columns and bool (counted as 0 / 1, pandas)
/// — one predicate, so no reduction drops a column another one keeps.
pub(crate) fn reduces(col: &Column) -> bool {
    col.require_numeric().is_ok()
}

/// The new series of the transformed `cols` of `df` (a [`PyDataFrame::data_view`]): its
/// names and index, its row 0 at position 0.
pub(crate) fn cells(df: &DataFrame, cols: Vec<Column>) -> PyResult<PyDataFrame> {
    let inner = df.derive_new_series_columns(cols).map_err(pyerr)?;
    PyDataFrame::plain(inner)
}

/// A frame's values as a reader may see them: fresh (no cached directive column waits
/// for a refresh) and only the visible rows. Only the read gate
/// ([`PyDataFrame::read`]) makes one, so every helper that takes a `&Fresh` reads
/// values the gate admitted.
pub(crate) struct Fresh<'a> {
    /// The whole (physical) frame.
    frame: &'a DataFrame,
    /// The visible rows `[start, start + len)`; the whole frame when not windowed.
    start: usize,
    len: usize,
    /// The visible rows as their own frame, sliced on first use (windowed only).
    view: std::cell::OnceCell<DataFrame>,
}

impl std::ops::Deref for Fresh<'_> {
    type Target = DataFrame;
    fn deref(&self) -> &DataFrame {
        if self.start == 0 && self.len == self.frame.height() {
            return self.frame;
        }
        self.view.get_or_init(|| {
            self.frame
                .view_rows(self.start, self.start + self.len)
                .expect("visible window admitted in PyDataFrame::read")
        })
    }
}

impl AsRef<DataFrame> for Fresh<'_> {
    fn as_ref(&self) -> &DataFrame {
        self
    }
}

impl Fresh<'_> {
    /// The visible rows as an owned frame.
    pub(crate) fn into_owned(self) -> DataFrame {
        let whole = self.start == 0 && self.len == self.frame.height();
        match self.view.into_inner() {
            Some(view) => view,
            None if whole => self.frame.clone(),
            None => self
                .frame
                .view_rows(self.start, self.start + self.len)
                .expect("visible window admitted in PyDataFrame::read"),
        }
    }

    /// The physical frame the visible rows are part of (a windowed frame's hidden margin
    /// included) — for a derivation, which maps the visible rows onto it so the margin
    /// serves as the lead of its cached columns; never for reading values.
    pub(crate) fn physical(&self) -> &DataFrame {
        self.frame
    }

    /// The visible rows: `(start, len)` in the physical frame.
    pub(crate) fn range(&self) -> (usize, usize) {
        (self.start, self.len)
    }

    /// Column `j` as stored with the offset of visible row 0 in it: one cell read in
    /// O(1), without slicing a windowed frame's visible rows.
    pub(crate) fn cells(&self, j: usize) -> (&Column, usize) {
        (&self.frame.columns()[j], self.start)
    }

    /// The number of visible rows.
    pub(crate) fn rows(&self) -> usize {
        self.len
    }
}

/// The value-free view of a frame ([`PyDataFrame::meta`]): what a caller may read
/// without the read gate — names, dtypes, the visible row range and labels.
pub(crate) struct Meta<'a>(&'a PyDataFrame);

impl<'a> Meta<'a> {
    /// The visible rows: `(start, len)` in the physical frame.
    pub(crate) fn range(&self) -> (usize, usize) {
        self.0.logical_range()
    }

    /// The visible rows' labels, where they lie in the frame's index.
    pub(crate) fn labels(&self) -> Labels<'a> {
        let (start, len) = self.range();
        Labels::of(self.0.inner.index(), start..start + len)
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
///         publishes its cache only on success and only if the source has not been
///         modified while evaluating other arguments such as ``index=``. Dict sources
///         require existing keys. Duplicate identities raise, an empty list keeps no
///         column, and absent columns are never NaN-filled.
///     index (Sequence, optional): row labels (int64, str or datetime), one per row,
///         unique as ``set_index`` requires them: a repeated label raises (``NaT`` is no
///         label).
///     time_frame (str | TimeFrame, optional): make this a tf-aware (cumulating) frame at
///         this bar interval. The given rows are bars at that frame, each labelled with its
///         period start; the last one is the forming bar, so a later ``append`` of a finer
///         bar in its period folds into it. Requires a DatetimeIndex.
///     cumulators (dict[str, str], optional): per-column aggregator overrides for folding
///         (e.g. ``{'amount': 'sum'}``); only meaningful together with ``time_frame``.
///     dtype (str, optional): cast every column to a single dtype at construction
///         (e.g. ``'float32'``), like pandas ``DataFrame(data, dtype=...)``.
///     window (int, optional): make this a bounded rolling-window frame showing only
///         the last ``window`` rows (see above). Requires ``max_lookback``.
///     max_lookback (int | list[str], optional): REQUIRED with ``window`` (and valid only
///         with it). A **list of directives** declares them: the hidden margin
///         is the largest of their lookbacks (e.g. ``['atr:14', 'ma:50']`` -> margin 49),
///         and each is computed at construction over all the given rows and cached — a
///         recursion (EMA, Wilder smoothing, a cumulative line, …) can only be computed
///         this way, including nested and combined recursions. An **int** is the margin
///         alone. A directive requested later is computed only when it depends on a
///         trailing window of at most the margin's rows, else it raises. A list entry must
///         be a valid directive: a raw column (``'close'``) has lookback zero and stays
///         data; an unknown name (``'ma50'``) and an empty list are rejected.
#[pyclass(name = "DataFrame", module = "volas_rs")]
pub struct PyDataFrame {
    pub(crate) inner: DataFrame,
    /// Changes when this frame writes data, column roles, or continuation state.
    /// Projection snapshots use it across Python callbacks, which can re-enter the frame.
    revision: u64,
    /// Cumulation state when this is a tf-aware frame; `None` for a plain frame.
    /// Only cumulating frames allocate storage for their open period and checkpoints.
    pub(crate) tf: Option<Box<TfState>>,
    /// Bounded rolling-window state when this is a windowed frame; `None` otherwise.
    pub(crate) window: Option<WindowState>,
}

impl PyDataFrame {
    /// Wrap a core frame as a plain (non-cumulating) DataFrame — the one validated
    /// construction owner for plain frames, enforcing directive-identity uniqueness
    /// so no entry point can return a frame with conflicting column identities.
    pub(crate) fn plain(inner: DataFrame) -> PyResult<Self> {
        Self::validate_schema(&inner)?;
        Ok(Self::from_parts(inner, None, None))
    }

    /// Wrap already validated parts as a new frame with its own write history.
    pub(crate) fn from_parts(inner: DataFrame, tf: Option<Box<TfState>>, window: Option<WindowState>) -> Self {
        Self { inner, revision: 0, tf, window }
    }

    pub(crate) fn revision(&self) -> u64 {
        self.revision
    }

    pub(crate) fn record_write(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    /// The logical `[start, len)` row range a windowed frame exposes (the last
    /// `window` rows); `(0, height)` for an unbounded frame.
    pub(crate) fn logical_range(&self) -> (usize, usize) {
        match &self.window {
            Some(w) => {
                let h = self.inner.height();
                let len = h.min(w.window);
                (h - len, len)
            }
            None => (0, self.inner.height()),
        }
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
        let (start, len) = self.logical_range();
        if start != 0 || len != self.inner.height() {
            self.inner.admit_slice_bytes(start, start + len).map_err(pyerr)?;
        }
        Ok(Fresh { frame: &self.inner, start, len, view: std::cell::OnceCell::new() })
    }

    /// The freshness rule shared by the read gate and the write paths.
    pub(crate) fn require_fresh(&self) -> PyResult<()> {
        match self.inner.stale_cause() {
            None => Ok(()),
            Some(cause) => Err(PyValueError::new_err(format!(
                "frame has stale computed (directive) columns after {cause}; call fulfill() \
                 before a bulk or positional read or write"
            ))),
        }
    }

    /// The value-free view of the frame a caller may read without the gate: names,
    /// dtypes, the visible row range and labels — none of a column's values.
    pub(crate) fn meta(&self) -> Meta<'_> {
        Meta(self)
    }

    /// Extract the final logical extent from its frame owner, carrying its shape.
    pub(crate) fn present_series(&self, name: String) -> PyResult<PySeries> {
        let inner = match &self.window {
            Some(_) => {
                let (start, len) = self.logical_range();
                self.inner.series_rows(name, start, start + len).map_err(pyerr)?
            }
            None => self.inner.series(name).map_err(pyerr)?,
        };
        Ok(PySeries { inner })
    }

    /// Element-wise comparison backing `__eq__` / `__ne__`: against another
    /// DataFrame (identical column names + shared index) or a scalar (broadcast),
    /// producing a bool DataFrame. Compared by position; never auto-aligned.
    pub(crate) fn compare(&self, other: &Bound<'_, PyAny>, op: CmpOp) -> PyResult<PyDataFrame> {
        // Compare the logical M views (zero-cost borrow when unbounded) so the
        // result and the operand both span only the visible window.
        let df = &self.data_view()?;
        let cols: Vec<Column> = if let Some(o) = borrowed::<PyDataFrame>(other)? {
            let odf = &o.data_view()?;
            if df.names() != odf.names() {
                return Err(PyValueError::new_err(
                    "cannot compare DataFrames with different columns",
                ));
            }
            require_aligned(df.index(), odf.index())?;
            let bytes = (df.width() as u128)
                .saturating_mul(volas_core::dtype_storage_bytes(DType::Bool, df.height()));
            volas_core::admit_bytes(df.height(), bytes, "compared frame bytes").map_err(pyerr)?;
            df.columns()
                .iter()
                .zip(odf.columns())
                .map(|(a, b)| a.compare(b, op))
                .collect::<Result<_, _>>()
                .map_err(pyerr)?
        } else {
            // a scalar is broadcast and typed per column; a column whose dtype the
            // scalar cannot match is a TypeError (no silent all-False mask).
            let scalar = CellScalar::of(other)?;
            let bytes = (df.width() as u128)
                .saturating_mul(volas_core::dtype_storage_bytes(DType::Bool, df.height()));
            volas_core::admit_bytes(df.height(), bytes, "compared frame bytes").map_err(pyerr)?;
            df.columns()
                .iter()
                .map(|c| scalar.compare_column(c, op))
                .collect::<PyResult<_>>()?
        };
        cells(df, cols)
    }

    /// The cells every value transform reads (`compare`, `fillna`, `where` / `mask`, the
    /// column-wise transforms): every column of the visible rows as data — a cached
    /// directive column's values as plain data, never continued, as a projection
    /// gives them. Read through the gate; the hidden margin of a windowed frame never
    /// reaches it.
    pub(crate) fn data_view(&self) -> PyResult<DataFrame> {
        let view = self.read()?;
        let (start, len) = view.range();
        view.physical()
            .derive_slice(start, start + len, Derivation::NewSeries)
            .map_err(pyerr)
    }

    /// Apply a Series transform to every column -> a new frame (pandas column-wise
    /// `df.cumsum()` etc.). Each column's own dtype rule applies; a column the op
    /// rejects (e.g. a string column under a numeric transform) propagates its error.
    pub(crate) fn map_cols(&self, op: impl Fn(&PySeries) -> PyResult<PySeries>) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        let cols = (0..df.width())
            .map(|position| {
                let s = PySeries {
                    inner: df.series_at(position),
                };
                Ok(op(&s)?.inner.into_data())
            })
            .collect::<PyResult<Vec<_>>>()?;
        cells(df, cols)
    }

    /// Reduce each reducible column ([`reduces`]) to a float64 statistic -> a Series
    /// indexed by column name (pandas column-wise `df.sem()` etc.). `op` reads the
    /// column's float64 domain values (`op_name` names it): an int64 past 2^53
    /// raises.
    pub(crate) fn reduce_cols(&self, op_name: &str, op: impl Fn(&[f64]) -> f64) -> PyResult<PySeries> {
        let view = self.read()?;
        let df = view.as_ref();
        let mut names = Vec::new();
        let mut vals = Vec::new();
        for (name, col) in df.names().iter().zip(df.columns()).filter(|(_, c)| reduces(c)) {
            names.push(name.clone());
            vals.push(op(&col.to_f64_domain(op_name).map_err(pyerr)?));
        }
        Ok(PySeries {
            inner: Series::new(None, Column::f64(vals), Arc::new(Index::new(None, volas_core::IndexKind::Str(names.into())).map_err(pyerr)?)).map_err(pyerr)?,
        })
    }

    /// Directional fill (`forward` = ffill, else bfill) over every column,
    /// delegating to the per-column validity-aware `Column::fill_dir` so int /
    /// bool / str holes carry directionally too (like the Series version), not
    /// only float NaN. Backs `ffill` / `bfill`.
    pub(crate) fn fill_dir(&self, forward: bool) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        volas_core::admit_column_bytes(
            df.height(),
            df.columns(),
            "filled frame bytes",
            |c| c.fill_dir_bytes(forward),
        )
        .map_err(pyerr)?;
        let cols = df
            .columns()
            .iter()
            .map(|c| c.fill_dir(forward).map_err(pyerr))
            .collect::<PyResult<Vec<_>>>()?;
        cells(df, cols)
    }

    /// Pairwise matrix (corr / cov) over the reducible columns ([`reduces`]); result column `j`
    /// is `[op(col_i, col_j) for i]`, indexed and labelled by the column names.
    /// Backs `corr` / `cov`.
    pub(crate) fn corr_cov(&self, op_name: &str, op: fn(&[f64], &[f64]) -> f64) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let df = view.as_ref();
        let k = df.columns().iter().filter(|c| reduces(c)).count() as u128;
        let work_bytes = k
            .saturating_mul(df.height() as u128)
            .saturating_add(k.saturating_mul(k))
            .saturating_mul(std::mem::size_of::<f64>() as u128);
        volas_core::admit_bytes(df.height(), work_bytes, "pairwise matrix bytes").map_err(pyerr)?;
        // float64 math: an int64 past 2^53 raises
        let numeric: Vec<(String, Vec<f64>)> = df
            .names()
            .iter()
            .zip(df.columns())
            .filter(|(_, c)| reduces(c))
            .map(|(n, c)| Ok((n.clone(), c.to_f64_domain(op_name).map_err(pyerr)?)))
            .collect::<PyResult<_>>()?;
        let names: Vec<String> = numeric.iter().map(|(n, _)| n.clone()).collect();
        let cols: Vec<Column> = numeric
            .iter()
            .map(|(_, cj)| Column::f64(numeric.iter().map(|(_, ci)| op(ci, cj)).collect()))
            .collect();
        let inner = DataFrame::new(
            names.clone(),
            cols,
            Some(Index::new(None, volas_core::IndexKind::Str(names.into())).map_err(pyerr)?),
        )
        .map_err(pyerr)?;
        PyDataFrame::plain(inner)
    }

    /// `df.where` / `df.mask` shared core: per-cell keep/replace against a
    /// same-shape boolean frame, dtype-preservingly per column (the default
    /// `other = None` keeps each column's dtype and fills NA; an explicit numeric
    /// `other` promotes via the supertype).
    pub(crate) fn where_mask(
        &self,
        cond: &PyDataFrame,
        other: Option<&Bound<'_, PyAny>>,
        is_where: bool,
    ) -> PyResult<PyDataFrame> {
        // Operate on the logical M view (zero-cost borrow when unbounded) so a
        // windowed frame's `cond` is matched against — and the result built from —
        // the visible rows, never the hidden margin.
        let base = &self.data_view()?;
        let cond_df = &cond.data_view()?;
        if cond_df.width() != base.width() || cond_df.height() != base.height() {
            return Err(PyValueError::new_err(
                "where/mask: `cond` must have the same shape as the frame",
            ));
        }
        // a DataFrame condition pairs with columns by NAME, never by
        // position — a same-set/different-order cond is reordered to match, and
        // a different name set is an error (silently mis-applying a mask to the
        // wrong column is the worst failure mode for signal filtering).
        let cond_inner = if cond_df.names() == base.names() {
            cond_df.clone()
        } else {
            let mut sorted_a: Vec<&String> = base.names().iter().collect();
            let mut sorted_b: Vec<&String> = cond_df.names().iter().collect();
            sorted_a.sort();
            sorted_b.sort();
            if sorted_a != sorted_b {
                return Err(PyValueError::new_err(
                    "where/mask: `cond` columns must match the frame's columns by name",
                ));
            }
            cond_df.project(base.names(), 0, cond_df.height()).map_err(pyerr)?
        };
        // and the row labels must agree (the one alignment rule) — a cond built on a
        // different index would silently filter the wrong rows.
        require_aligned(base.index(), cond_inner.index())?;
        let cond = &PyDataFrame::plain(cond_inner)?;
        // the condition must be boolean — a numeric mask is rejected (pandas-shaped)
        if let Some(cc) = cond
            .inner
            .columns()
            .iter()
            .find(|c| !matches!(c.view(), ColumnView::Bool(..)))
        {
            return Err(PyTypeError::new_err(format!(
                "where/mask: `cond` must be a boolean frame, got a {} column",
                cc.dtype()
            )));
        }
        // a missing `other` (default) or an explicit NA / NaN fill is a dtype-
        // preserving all-NA fill — the typed scalar (str / Timestamp / number /
        // bool) path runs per column otherwise, mirroring the Series surface.
        // The fill is read once, whatever the data: a value that is no fill raises even
        // where every cell is kept.
        let fill = other.map(FillScalar::of_frame).transpose()?.flatten();
        // Admit cumulative output bytes across all modified columns before any
        // column allocates, deduplicating Arc-shared (data, cond) pairs.
        let mut cache: [Option<((volas_core::ColumnIdentity, volas_core::ColumnIdentity), u128)>; 4] =
            [None; 4];
        let mut next_slot = 0usize;
        let mut total_bytes = 0u128;
        for (keep_col, cond_col) in base.columns().iter().zip(cond.inner.columns()) {
            let key = (keep_col.storage_identity(), cond_col.storage_identity());
            let bytes = if let Some((_, cached)) = cache.iter().flatten().find(|&&(k, _)| k == key) {
                *cached
            } else {
                let ColumnView::Bool(vals, validity) = cond_col.view() else {
                    unreachable!("validated boolean frame above"); // LCOV_EXCL_LINE
                };
                if validity.has_nulls() {
                    return Err(PyValueError::new_err(
                        "boolean mask/condition contains volas.NA; an unknown signal is not \
                         treated as False — fill or drop the NA before masking",
                    ));
                }
                let computed = if vals.iter().all(|&b| b == is_where) {
                    0
                } else {
                    crate::series_support::select_output_bytes(
                        keep_col,
                        fill.as_ref(),
                        |i| vals[i] == is_where,
                    )?
                };
                cache[next_slot] = Some((key, computed));
                next_slot = (next_slot + 1) & 3;
                computed
            };
            total_bytes = total_bytes.saturating_add(bytes);
        }
        volas_core::admit_bytes(base.height(), total_bytes, "masked frame bytes").map_err(pyerr)?;
        let cols = base
            .columns()
            .iter()
            .zip(cond.inner.columns())
            .map(|(keep_col, cond_col)| -> PyResult<Column> {
                let mut c = bool_mask_vec(cond_col)?;
                if !is_where {
                    c.iter_mut().for_each(|b| *b = !*b);
                }
                // Lazy: a column whose cells are all kept is returned unchanged, so an
                // all-keep column never type-checks a fill it does not use (parity with
                // Series.select_with).
                if c.iter().all(|&b| b) {
                    return Ok(keep_col.clone());
                }
                let kd = keep_col.dtype();
                match &fill {
                    Some(fill) => fill.apply(keep_col, &c),
                    None => keep_col.select(&c, &Column::na_of(kd, keep_col.len()).map_err(pyerr)?, kd).map_err(pyerr),
                }
            })
            .collect::<PyResult<Vec<_>>>()?;
        cells(base, cols)
    }

    /// THE cell write path — every positional, label and mask write (`iloc` / `loc` /
    /// `iat` / `at` assignment, `df[mask] = v`): each `(column, visible rows, values)`
    /// write lands in place, the values of the column's dtype (or one value,
    /// broadcast). A stale frame accepts no write — the rule of the read gate, decided
    /// here once. All or nothing: the whole batch is checked before the first write
    /// ([`DataFrame::check_writes`]), then lands in O(cells written)
    /// ([`DataFrame::write_cells`]: a written cached column becomes plain data, every
    /// other one goes stale). Indexers supply valid, distinct column positions.
    /// A write selecting no row changes nothing.
    ///
    /// On a time-frame frame the writes go through its one write entry
    /// ([`TfState::write`]): the open period follows the forming cells they leave — or
    /// the writes are refused, the frame unchanged.
    pub(crate) fn write_cells(&mut self, writes: Vec<(usize, Vec<usize>, Column)>) -> PyResult<()> {
        self.require_fresh()?;
        let start = self.logical_range().0;
        let mut introduced = Vec::new();
        let mut has_rows = false;
        let writes = writes
            .into_iter()
            .map(|(col, rows, values)| {
                if !rows.is_empty() {
                    has_rows = true;
                    let name = self.inner.names()[col].as_str();
                    if self.inner.is_computed(name) {
                        introduced.push(name);
                    }
                }
                CellWrite { col, rows: rows.into_iter().map(|r| r + start).collect(), values }
            })
            .collect();
        self.admit_assignment(&introduced, false)?;
        let converts_cached_columns = !introduced.is_empty();
        let writes = self.inner.check_writes(writes).map_err(pyerr)?;
        match self.tf.as_mut() {
            Some(tfs) => tfs.write(TfWrite::Cells(writes))?,
            None => writes.land(),
        }
        if has_rows {
            self.record_write();
        }
        if converts_cached_columns {
            self.prune_window_declarations();
        }
        Ok(())
    }

    /// `df[row_mask] = v`: set every column's True rows to the scalar, keeping each
    /// column's dtype (pandas' whole-row boolean assignment). Every column's typed fill
    /// is resolved first (a lossy fill fails before any write), then written through
    /// `write_cells`.
    pub(crate) fn assign_row_mask(&mut self, mask: &[bool], value: &Bound<'_, PyAny>) -> PyResult<()> {
        let len = self.logical_range().1;
        if mask.len() != len {
            return Err(PyValueError::new_err(format!(
                "boolean mask length {} != frame height {}",
                mask.len(),
                len
            )));
        }
        let rows: Vec<usize> = mask.iter().enumerate().filter_map(|(i, &m)| m.then_some(i)).collect();
        let writes = if rows.is_empty() {
            Vec::new()
        } else {
            let pos_bytes = (self.inner.width() as u128)
                .saturating_mul(rows.len() as u128)
                .saturating_mul(std::mem::size_of::<usize>() as u128);
            volas_core::admit_bytes(self.inner.width(), pos_bytes, "cell-write positions")
                .map_err(pyerr)?;
            let mut scalar_cache = crate::frame_index::CachedScalar::new();
            self.inner
                .columns()
                .iter()
                .enumerate()
                .map(|(j, c)| Ok((j, rows.clone(), scalar_cache.get(value, c.dtype())?)))
                .collect::<PyResult<Vec<_>>>()?
        };
        self.write_cells(writes)
    }

    /// `df[bool_frame] = v`: per-cell assignment where the mask is True, keeping
    /// each column's dtype, through `write_cells`. The condition frame is an operand
    /// read through its gate, must be boolean (the contract of `DataFrame.where`: a
    /// numeric / string mask is rejected up front), pairs with the columns by NAME and
    /// with the rows by the one alignment rule.
    pub(crate) fn assign_cell_mask(&mut self, cond: &PyDataFrame, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let len = self.logical_range().1;
        let cview = cond.read()?;
        if cview.width() != self.inner.width() || cview.height() != len {
            return Err(PyValueError::new_err(
                "df[mask] = v: `mask` must have the same shape as the frame",
            ));
        }
        let cond_df = if cview.names() == self.inner.names() {
            cview.into_owned()
        } else {
            let mut want: Vec<&String> = self.inner.names().iter().collect();
            let mut got: Vec<&String> = cview.names().iter().collect();
            want.sort();
            got.sort();
            if want != got {
                return Err(PyValueError::new_err(
                    "df[mask] = v: `mask` columns must match the frame's columns by name",
                ));
            }
            cview.project(self.inner.names(), 0, cview.height()).map_err(pyerr)?
        };
        self.meta().labels().index().require_aligned(cond_df.index()).map_err(pyerr)?;
        if let Some(cc) = cond_df.columns().iter().find(|c| !matches!(c.view(), ColumnView::Bool(..))) {
            return Err(PyTypeError::new_err(format!(
                "df[mask] = v: `mask` must be a boolean frame, got a {} column",
                cc.dtype()
            )));
        }
        let mut total_true = 0u128;
        for cond_col in cond_df.columns() {
            let ColumnView::Bool(vals, validity) = cond_col.view() else {
                unreachable!("validated boolean frame above"); // LCOV_EXCL_LINE
            };
            if validity.has_nulls() {
                return Err(PyValueError::new_err(
                    "boolean mask/condition contains volas.NA; an unknown signal is not \
                     treated as False — fill or drop the NA before masking",
                ));
            }
            total_true = total_true.saturating_add(vals.iter().filter(|&&m| m).count() as u128);
        }
        let pos_bytes = total_true.saturating_mul(std::mem::size_of::<usize>() as u128);
        volas_core::admit_bytes(self.inner.width(), pos_bytes, "cell-write positions")
            .map_err(pyerr)?;
        let mut scalar_cache = crate::frame_index::CachedScalar::new();
        let mut writes = Vec::new();
        for (j, (col, cond_col)) in self.inner.columns().iter().zip(cond_df.columns()).enumerate() {
            let ColumnView::Bool(vals, _) = cond_col.view() else {
                unreachable!("validated boolean frame above"); // LCOV_EXCL_LINE
            };
            let rows: Vec<usize> = vals.iter().enumerate().filter_map(|(i, &m)| m.then_some(i)).collect();
            if !rows.is_empty() {
                writes.push((j, rows, scalar_cache.get(value, col.dtype())?));
            }
        }
        self.write_cells(writes)
    }
    /// Per-cell missing mask -> a bool frame; backs `isna` (want_na=true) /
    /// `notna`. Reads the column validity (every dtype), so an int/bool/str NA
    /// and a datetime NaT are detected, not just a float NaN.
    pub(crate) fn mask_na(&self, want_na: bool) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        let bytes = (df.width() as u128)
            .saturating_mul(volas_core::dtype_storage_bytes(DType::Bool, df.height()));
        volas_core::admit_bytes(df.height(), bytes, "missing-mask frame bytes").map_err(pyerr)?;
        let cols = df
            .columns()
            .iter()
            .map(|c| Ok(Column::bool(c.validity_mask(!want_na))))
            .collect::<PyResult<Vec<_>>>()?;
        cells(df, cols)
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
        let inner = &self.inner;
        let labeled = !matches!(inner.index().kind(), IndexKind::Range { .. });
        let idx_name: Option<String> = if labeled {
            Some(inner.index().name().map(str::to_string).ok_or_else(|| {
                PyValueError::new_err(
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
            if let Some(pos) = inner.column_pos(key).filter(|&pos| !inner.is_computed_at(pos)) {
                data_vals[pos] = Some(v);
            } else if !is_idx {
                extras.push((key.to_owned(), v));
            }
        }
        // The frame's data columns, in its order, then any other key.
        let mut names = Vec::with_capacity(inner.width() + extras.len());
        let mut cols = Vec::with_capacity(inner.width() + extras.len());
        for (pos, value) in data_vals.into_iter().enumerate() {
            let Some(v) = value else { continue };
            let dt = inner.columns()[pos].dtype();
            cols.push(scalar_to_column(&v, dt)?);
            names.push(inner.names()[pos].clone());
        }
        for (key, v) in extras {
            cols.push(pyany_to_column(&pyo3::types::PyList::new(dict.py(), [v])?.into_any())?);
            names.push(key);
        }
        // The one-row index. A RangeIndex auto-extends (None → a fresh range of len 1).
        let index = match idx_name {
            None => None,
            Some(key) => {
                let ts = ts.ok_or_else(|| {
                    PyValueError::new_err(format!(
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
                        let ns = crate::convert::parse_ts_in_tz(&ts, &tz)?;
                        Index::new(None, volas_core::IndexKind::Datetime(vec![ns].into(), tz)).map_err(pyerr)?
                    }
                    IndexKind::Int64(_) | IndexKind::IntRange(_) => {
                        let label = crate::convert::integer_argument(&ts, "append(dict) index label")?.extract::<i64>()?;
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
