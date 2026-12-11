//! `DataFrame` element access and the live-stream lifecycle
//! (`__getitem__`/`__setitem__`, `append`, `fulfill`).

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PySlice;
use volas_core::{Column, DataFrame, IndicatorOptions, MemoryBudget, Series, VolasError};
use volas_directive::live::{LiveFrame, TfDerivation};
use volas_directive::parse;

use crate::cell_scalar::CellScalar;
use crate::convert::borrowed;
use crate::errors::pyerr;
use crate::frame::PyDataFrame;
use crate::frame_derive::RowSel;
use crate::frame_index::slice_rows;
use crate::frame_row::PyRow;
use crate::series::PySeries;
use crate::series_support::{bool_mask_key, require_aligned, snapshot_self_alias};

/// A requested name, resolved against the frame (see `PyDataFrame::resolve`).
enum Resolved {
    /// An existing column: data, or a cached directive under its canonical name.
    Column(String),
    /// A new directive: original text, bound tree, and its final storage label.
    New(String, std::sync::Arc<volas_directive::Ast>, String),
}

/// Publication identifies installed values without constructing an unused Series.
/// Detached results have not inherited the frame's shape and remain checked.
pub(crate) enum CachedColumn {
    Frame(String),
    Detached(String, Column),
}

use volas_directive::PreparedCache;

#[pymethods]
impl PyDataFrame {
    /// `df[key] = value`. With a column name, add or replace that column —
    /// `value` may be a scalar (broadcast, keeping its exact type: an int is an int64
    /// column), a 1-D array / list, or a Series (its index must equal the frame's —
    /// the alignment rule of every operand; pairing is by position). With a boolean mask and
    /// a scalar fill, assign by mask: a boolean Series / array sets whole rows
    /// (`df[df['a'] > 0] = 0`), a boolean frame sets cells (`df[df.isna()] = 0`).
    /// On a bounded (`window=`) frame a column assignment writes the visible rows only:
    /// the hidden margin keeps its history. Copy-on-write: a prior `copy()` is unaffected.
    pub(crate) fn __setitem__(
        slf: &Bound<'_, Self>,
        key: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        // `df[df] = v` / `df[k] = df`: key or value aliases this frame, which the write
        // below borrows exclusively — snapshot it first (sharing its buffers).
        let py = slf.py();
        let (own_key, own_value) = snapshot_self_alias(slf, key, value, PyDataFrame::copy)?;
        let key = own_key.as_ref().map_or(key, |cond| cond.bind(py).as_any());
        let value = own_value
            .as_ref()
            .map_or(value, |val| val.bind(py).as_any());
        let mut this = slf.try_borrow_mut()?;
        let this = &mut *this;
        // Boolean-mask assignment with a scalar fill: df[mask] = v
        if let Some(cond) = borrowed::<PyDataFrame>(key)? {
            return this.assign_cell_mask(&cond, value);
        }
        if let Some(mask) = bool_mask_key(key, || this.meta().labels().index())? {
            if mask.len() != this.logical_range().1 {
                return Err(crate::errors::val_err(
                    "boolean mask must match the frame height",
                ));
            }
            return this.assign_row_mask(mask.write_values()?, value);
        }
        // Column assignment: df[name] = value
        let name: String = key.extract().map_err(|_| {
            crate::errors::type_err("DataFrame key must be a column name or a boolean mask")
        })?;
        // The values of the visible rows: a Series (aligned with them), one cell broadcast
        // over them, or an array-like of their length.
        let rows = this.logical_range().1;
        let values = if let Some(s) = borrowed::<PySeries>(value)? {
            match this.inner.window() {
                None => require_aligned(this.inner.frame().index(), s.inner.index())?,
                Some(_) => this
                    .meta()
                    .labels()
                    .index()?
                    .require_aligned(s.inner.index())
                    .map_err(pyerr)?,
            }
            s.inner.data().clone()
        } else if let Some(one) = CellScalar::broadcast_cell(value)? {
            let existing =
                this.inner.frame().column(&name).ok().filter(|_| {
                    !one.is_valid(0) && !value.is_instance_of::<numpy::PyUntypedArray>()
                });
            if let Some(existing) = existing {
                let scalar = CellScalar::of(value)?;
                if scalar.is_missing_symbol() && !scalar.is_missing_instant() {
                    Column::na_of(existing.dtype(), rows).map_err(pyerr)?
                } else {
                    one.repeat_first(rows).map_err(pyerr)?
                }
            } else {
                one.repeat_first(rows).map_err(pyerr)?
            }
        } else {
            crate::coerce::pyany_to_column_named(value, None, Some(&name))?
        };
        let converts_cached_column = this.inner.is_computed(&name);
        if converts_cached_column && this.inner.window().is_some() {
            this.require_fresh()?;
        }
        let (col, protected_rows) = this
            .inner
            .prepare_whole_column(&name, values)
            .map_err(pyerr)?;
        // A data column under a name a cached directive reads as a command is refused;
        // replacing a column stales the caches that may read it (inside `set_data_column`).
        let names = [name.as_str()];
        let introduced = if converts_cached_column || !this.inner.frame().has_column(&name) {
            &names[..]
        } else {
            &[]
        };
        let adds_rows =
            this.inner.frame().height() == 0 && this.inner.frame().width() == 0 && !col.is_empty();
        this.admit_assignment(introduced, adds_rows)?;
        // A time-frame frame takes the column through `FormingBar::follow`: the open
        // period follows the forming cell it leaves, or the write is refused unchanged.
        match this.tf.as_mut() {
            Some(tfs) => {
                let mut next = this.inner.try_clone().map_err(pyerr)?;
                next.set_data_column(&name, col, protected_rows)
                    .map_err(pyerr)?;
                let after = next
                    .frame()
                    .height()
                    .checked_sub(1)
                    .map(|last| next.data_slice(last, last + 1).map_err(pyerr))
                    .transpose()?;
                let empty_next = if next.frame().height() == 0 {
                    Some(next.data_frame().map_err(pyerr)?)
                } else {
                    None
                };
                let staged_tf = PyDataFrame::stage_tf_follow(
                    &this.inner,
                    tfs,
                    after.as_ref(),
                    empty_next.as_deref(),
                    &mut MemoryBudget::host_default(),
                )?;
                this.inner = next;
                *tfs = staged_tf;
            }
            None => this
                .inner
                .set_data_column(&name, col, protected_rows)
                .map_err(pyerr)?,
        }
        this.record_write();
        if converts_cached_column {
            this.prune_window_declarations();
        }
        this.observe_warmup();
        if adds_rows {
            this.maybe_compact()?;
        }
        Ok(())
    }

    // `df[key]` — column name / indicator directive / list / boolean mask /
    // slice. The user-facing usage lives in the class docstring (pyo3 implements
    // `__getitem__` as a type slot and does not surface its doc comment).
    pub(crate) fn __getitem__(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        // label / positional slice: df[:'date'], df[1:5]
        if let Ok(slice) = key.cast::<PySlice>() {
            let pf = slf.try_borrow()?;
            let out: Result<Py<PyAny>, crate::array_like::DeferredError<'_>> = (|| {
                let pf = pf;
                let view = pf.read()?;
                let sel = slice_rows(&view, slice)?;
                Ok(Py::new(py, pf.derive_rows(&view, &sel)?)?.into_any())
            })();
            return out.map_err(|err| err.into_pyerr(py));
        }
        let mut this = slf.try_borrow_mut()?;
        // Row-selecting reads (mask / slice) operate on the logical M view, so a
        // windowed frame's hidden margin is never selectable (a zero-cost borrow
        // when unbounded).
        // boolean mask (Series or numpy)
        if let Some(mask) = bool_mask_key(key, || this.meta().labels().index())? {
            let height = this.logical_range().1;
            if mask.len() != height
                && (key.is_instance_of::<pyo3::types::PyList>()
                    || key.is_instance_of::<pyo3::types::PyTuple>())
            {
                return Err(crate::errors::index_err(format!(
                    "boolean index has wrong length: {} instead of {}",
                    mask.len(),
                    height
                )));
            }
            if mask.len() != height {
                return Err(crate::errors::val_err(
                    "boolean mask must match the frame height",
                ));
            }
            let view = this.read()?;
            let selected = this.derive_rows(&view, &RowSel::Positions(mask.positions(false)?))?;
            return Ok(Py::new(py, selected)?.into_any());
        }
        // column name or directive — materialize + auto-refresh a stale cached
        // directive (O(lookback), not O(n)) on the physical frame, then present the
        // result sliced to the logical M view.
        if let Ok(name) = key.extract::<&str>() {
            let this = &mut *this;
            let series = py.detach(|| {
                let cached = this.materialize_refresh(name)?;
                this.present_cached(cached)
            })?;
            return Ok(Py::new(py, series)?.into_any());
        }
        // list of names / directives — each entry auto-refreshes exactly like the
        // single-name form, so `df[['ma:3']]` and `df['ma:3']` stay consistent.
        if let Some(list) =
            crate::sequence::probe(crate::sequence::string_items(key, "column labels"))?
        {
            let this = &mut *this;
            let df = py.detach(|| this.project(&list))?;
            return Ok(Py::new(py, df)?.into_any());
        }
        Err(crate::errors::key_err(
            "key must be a column name, directive, list, boolean mask, or slice",
        ))
    }

    /// Append the rows of another DataFrame or a single Row **in place** and
    /// return the same frame (amortized O(1), like ``list.append`` — the live
    /// single-bar hot path, no full-column copy).
    ///
    /// On a **time_frame** frame (see the constructor / ``cumulate``) each row is
    /// a bar folded into the current period. A bar stamped like the latest fine bar
    /// replaces that bar. An earlier timestamp raises ``ValueError``. The cumulated
    /// period replaces the forming last row (``df.iloc[-1]``). A bar of a later
    /// period starts a new row. A bar of the frame's own time frame stamped at the
    /// period start replaces the last row whole while it is the only bar held. The last
    /// constructed row is the open period's first bar, so it must not already hold
    /// the finer bars appended after it. Every bar is first made a complete bar of the
    /// frame's data columns (a column it leaves out is a missing value); a column
    /// written onto the frame later is missing in the open period's earlier bars.
    ///
    /// On any other frame each row is keyed by its index label: a row labelled like
    /// the last row replaces it whole; a ``DatetimeIndex`` only increases (a row
    /// labelled before the last raises ``ValueError``) and an integer / string index
    /// stays unique (a row labelled like an earlier row raises), the frame unchanged on
    /// an error; unlabelled rows (a ``RangeIndex``) take the next labels.
    ///
    /// Missing columns are NA-padded; cached directive columns go stale until
    /// ``fulfill()``. The rows may carry only the frame's data columns (a cached
    /// directive column raises ``ValueError`` — select the data columns first), values
    /// its dtypes hold exactly (a value its dtype cannot hold exactly raises
    /// ``PrecisionLossError`` — a ``ValueError`` — and one past its range raises
    /// ``OutOfBoundsError`` — an ``OverflowError``), and labels of its
    /// index kind and awareness; a source frame must be fresh, and only its visible rows
    /// are read. The rows are checked whole before anything is written, so on an error
    /// the frame is unchanged. A snapshot taken via ``copy()`` / ``iloc`` is unaffected
    /// (it pays one copy-on-write the next time *it* is appended to).
    ///
    /// Args:
    ///     other (DataFrame | Row | dict): the rows to append (fine bars if tf-aware).
    ///         A scalar dict is one bar — its data columns (one left out is missing, as
    ///         in every form) plus the timestamp under the key equal to the index's
    ///         name (a RangeIndex auto-extends).
    ///
    /// Usage::
    ///
    ///     df.append(bar)                          # append / fold one bar (Row / 1-row frame)
    ///     df.append({'time': ts, 'open': o, ...}) # append / fold one bar (scalar dict)
    ///     df.append(other_frame)                  # append / fold many bars
    ///
    /// Returns:
    ///     DataFrame: ``self`` (enabling chaining).
    pub(crate) fn append<'py>(
        slf: Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        if let Some(df) = borrowed::<PyDataFrame>(other)? {
            // A source frame is read like any bulk read: its visible rows only, and never
            // while a cached column of it is stale (its placeholders are not data).
            if slf.as_ptr() == other.as_ptr() {
                // `df.append(df)` needs an owned snapshot before taking `self` mutably.
                let rows = df.read()?.into_owned();
                drop(df);
                let mut me = slf.try_borrow_mut()?;
                let me_ref: &mut PyDataFrame = &mut me;
                slf.py().detach(|| me_ref.append_rows(&rows))?;
                return Ok(slf);
            }
            // Normal live path: append a distinct frame without cloning it.
            let rows = df.read()?;
            let rows_ref: &DataFrame = &rows;
            let mut me = slf.try_borrow_mut()?;
            let me_ref: &mut PyDataFrame = &mut me;
            slf.py().detach(|| me_ref.append_rows(rows_ref))?;
            return Ok(slf);
        }
        if let Ok(row) = other.extract::<PyRef<PyRow>>() {
            slf.try_borrow_mut()?.append_rows(&row.inner)?;
            return Ok(slf);
        }
        // A scalar bar dict — the timestamp under the index-name key. Built straight into a
        // one-row frame (no intermediate Python DataFrame), then folded / appended.
        if let Ok(dict) = other.cast::<pyo3::types::PyDict>() {
            let mut me = slf.try_borrow_mut()?;
            let bar = me.bar_from_dict(dict)?;
            me.append_rows(&bar)?;
            return Ok(slf);
        }
        Err(crate::errors::type_err(
            "append expects a DataFrame, a Row, or a bar dict",
        ))
    }

    /// Whether the column ``name`` is a cached **directive (computed)** column —
    /// one derived from a directive (e.g. ``df['rsi:14']``) and refreshed by
    /// ``fulfill`` — rather than a plain data column supplied per bar.
    ///
    /// Raises:
    ///     KeyError: if ``name`` is not a column of the frame.
    ///
    /// Returns:
    ///     bool
    pub(crate) fn is_computed(&self, name: &str) -> PyResult<bool> {
        let column = self
            .column_name(name)
            .ok_or_else(|| pyerr(VolasError::ColumnNotFound(name.to_string())))?;
        Ok(self.inner.is_computed(&column))
    }

    /// Refresh the stale tail of every materialized (auto-cached) directive
    /// column at once — the batch form needed before any read that is NOT a
    /// column projection (`to_numpy`, `.iloc`, the reductions, `to_csv`, …),
    /// since those fail loud while the frame is stale. A column read
    /// (`df[directive]` / `df[[...]]`) already auto-refreshes on its own. In
    /// place, incremental — O(lookback + new rows) per column, not O(n).
    pub(crate) fn fulfill(&mut self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.refresh_computed(None))
    }
}

impl PyDataFrame {
    /// An existing physical column named by exact label or an equivalent directive.
    /// Never computes; data columns take precedence over cached directives.
    pub(crate) fn column_name(&self, name: &str) -> Option<String> {
        Self::column_name_in(&self.inner, name)
    }

    fn column_name_in(frame: &LiveFrame, name: &str) -> Option<String> {
        match Self::resolve_on(frame, name).ok()? {
            Resolved::Column(actual) => Some(actual),
            Resolved::New(..) => None,
        }
    }

    /// Named selection on a live frame (exact label, data alias, or cached directive).
    #[inline]
    pub(crate) fn live_column_position(&self, name: &str) -> PyResult<usize> {
        if let Some(position) = self.inner.frame().column_pos(name) {
            return Ok(position);
        }
        Self::column_name_in(&self.inner, name)
            .and_then(|actual| self.inner.frame().column_pos(&actual))
            .ok_or_else(|| pyerr(VolasError::ColumnNotFound(name.to_string())))
    }

    /// Named selection on a tabular DataFrame; exact labels retain the O(1)
    /// allocation-free path used by per-bar feature export.
    #[inline]
    pub(crate) fn column_position(frame: &DataFrame, name: &str) -> PyResult<usize> {
        if let Some(position) = frame.column_pos(name) {
            return Ok(position);
        }
        let canonical = crate::frame_identity::data_identity(name);
        frame
            .names()
            .iter()
            .position(|actual| crate::frame_identity::data_identity(actual) == canonical)
            .ok_or_else(|| pyerr(VolasError::ColumnNotFound(name.to_string())))
    }

    /// The one path every append form takes once its rows are built: a time-frame frame
    /// folds them, any other frame appends them keyed by label; then a windowed frame
    /// compacts. The rows are checked whole before the first write, so on an error the
    /// frame is unchanged.
    pub(crate) fn append_rows(&mut self, rows: &DataFrame) -> PyResult<()> {
        if self.tf.is_some() {
            self.fold_append(rows)?;
        } else {
            self.inner.append_rows(rows).map_err(pyerr)?;
        }
        if rows.height() != 0 {
            self.record_write();
            self.observe_warmup();
        }
        self.maybe_compact()?;
        Ok(())
    }

    /// Resolve `name` (a real column or a directive), materializing + caching a
    /// directive on first use and refreshing a cached directive's stale tail
    /// (O(lookback); a no-op for a plain column or an already-fresh one). Returns
    /// the installed identity or a detached computation. Shared by the
    /// single-name and list forms of `__getitem__` so both auto-refresh identically
    /// after an append.
    fn materialize_refresh(&mut self, name: &str) -> PyResult<CachedColumn> {
        match self.resolve(name)? {
            Resolved::Column(name) => {
                self.refresh_computed(Some(&name))?;
                Ok(CachedColumn::Frame(name))
            }
            Resolved::New(text, node, storage) => {
                self.admit_bound(&node, &text)?;
                self.cache_new(&storage, &node, IndicatorOptions::default())
            }
        }
    }

    /// Installed values retain the frame's proof. A detached computation has no
    /// such proof and uses the arbitrary-parts constructor over the final extent.
    fn present_cached(&self, cached: CachedColumn) -> PyResult<PySeries> {
        match cached {
            CachedColumn::Frame(name) => self.present_series(name),
            CachedColumn::Detached(name, col) => {
                let frame = self.inner.frame();
                let (data, index) = match self.inner.window() {
                    Some(_) => {
                        let (start, len) = self.logical_range();
                        (
                            col.slice(start, start + len).map_err(pyerr)?,
                            Arc::new(frame.index().try_slice(start, start + len).map_err(pyerr)?),
                        )
                    }
                    None => (col, Arc::clone(frame.index())),
                };
                Ok(PySeries {
                    inner: Series::new(Some(name), data, index).map_err(pyerr)?,
                })
            }
        }
    }

    /// Compute the new directive `node` (spelled `text`) over the binding frame and cache
    /// it, returning the installed identity or the detached computation.
    pub(crate) fn cache_new(
        &mut self,
        storage: &str,
        node: &std::sync::Arc<volas_directive::Ast>,
        options: IndicatorOptions,
    ) -> PyResult<CachedColumn> {
        let new = self.compute_new(node, storage, options)?;
        self.cache(new)
    }

    /// What a requested name reads: an existing column (data, or a cached directive under
    /// its canonical name), or a new directive to compute. Writes nothing.
    fn resolve(&self, name: &str) -> PyResult<Resolved> {
        Self::resolve_on(&self.inner, name)
    }

    fn resolve_on(frame: &LiveFrame, name: &str) -> PyResult<Resolved> {
        if frame.frame().has_column(name) {
            return Ok(Resolved::Column(name.to_string()));
        }
        if let Some(actual) = volas_directive::live::namespace::data_column_name(frame, name, false) {
            return Ok(Resolved::Column(actual));
        }
        let parsed = parse(name).map_err(pyerr)?;
        let bound = Self::bind(frame, &parsed)?;
        let storage = volas_directive::stringify(&bound);
        if frame.is_computed(&storage) {
            return Ok(Resolved::Column(storage));
        }
        Ok(Resolved::New(
            name.to_string(),
            std::sync::Arc::new(bound),
            storage,
        ))
    }

    fn compute_new(
        &self,
        node: &volas_directive::Ast,
        storage: &str,
        options: IndicatorOptions,
    ) -> PyResult<PreparedCache> {
        PreparedCache::prepare(&self.inner, node, storage, self.retained_start(), options)
            .map_err(pyerr)
    }

    /// A column already owning the canonical identity keeps it.
    fn cache(&mut self, new: PreparedCache) -> PyResult<CachedColumn> {
        if volas_directive::live::namespace::identity_owner(&self.inner, new.name()).is_some() {
            let (name, col) = new.into_values();
            return Ok(CachedColumn::Detached(name, col));
        }
        let name = new.publish(&mut self.inner).map_err(pyerr)?;
        self.record_write();
        Ok(CachedColumn::Frame(name))
    }

    /// `df[[...]]` (and the constructor's `columns=`): the named columns / directives
    /// as a plain frame over the visible rows. Every entry is resolved and every new
    /// directive computed before any is cached, so a bad entry caches nothing; cached
    /// entries are refreshed like single-column reads.
    pub(crate) fn project(&mut self, list: &[String]) -> PyResult<PyDataFrame> {
        // Stage refresh and cache writes on shared buffers; publish only after every
        // bound storage name, selection and schema invariant has succeeded.
        let mut next = self.copy()?;
        let data = next.project_staged(list, None)?;
        let result = next.derive_new_series(data, TfDerivation::Project)?;
        if let Some(cache) = next.into_projection_cache() {
            self.install_projection_cache(cache);
        }
        Ok(result)
    }

    /// The staged source starts with no writes. Only return a cache to install
    /// when the projection materialized or refreshed a column.
    pub(crate) fn into_projection_cache(self) -> Option<LiveFrame> {
        (self.revision() != 0).then_some(self.inner)
    }

    pub(crate) fn install_projection_cache(&mut self, cache: LiveFrame) {
        self.inner = cache;
        self.record_write();
    }

    pub(crate) fn project_staged(
        &mut self,
        list: &[String],
        options: Option<IndicatorOptions>,
    ) -> PyResult<DataFrame> {
        let resolved = list
            .iter()
            .map(|n| self.resolve(n))
            .collect::<PyResult<Vec<_>>>()?;
        if let Some(options) = options {
            for entry in &resolved {
                if let Resolved::Column(name) = entry {
                    self.require_cached_options(name, options)?;
                }
            }
        }
        let options = options.unwrap_or_default();
        let names: Vec<String> = resolved
            .iter()
            .map(|r| match r {
                Resolved::Column(name) | Resolved::New(_, _, name) => name.clone(),
            })
            .collect();
        volas_directive::live::namespace::validate_data_names(names.iter().map(String::as_str)).map_err(pyerr)?;
        let mut computed: Vec<PreparedCache> = Vec::new();
        for r in &resolved {
            if let Resolved::New(text, node, storage) = r {
                self.admit_bound(node, text)?;
                if !computed.iter().any(|c| c.name() == storage) {
                    computed.push(self.compute_new(node, storage, options)?);
                }
            }
        }
        for c in computed {
            self.cache(c)?;
        }
        for name in &names {
            self.refresh_computed(Some(name))?;
        }
        let (start, len) = self.logical_range();
        self.inner
            .project(&names, start, start + len)
            .map_err(pyerr)
    }

    /// A persistent declaration's options participate in its identity.
    pub(crate) fn require_cached_options(
        &self,
        name: &str,
        requested: IndicatorOptions,
    ) -> PyResult<()> {
        if self.inner.is_computed(name)
            && self
                .inner
                .computed_options(name)
                .is_some_and(|opts| opts != requested)
        {
            return Err(crate::directive_value_err(format!(
                "cached directive {name:?} has different options; rebuild its declaration or use another name"
            )));
        }
        Ok(())
    }

    /// Bind a new directive (`node`) against `frame`: a physical data column owns
    /// every equivalent directive spelling; otherwise the name binds to its built-in
    /// command.
    pub(crate) fn bind(
        frame: &LiveFrame,
        node: &volas_directive::Ast,
    ) -> PyResult<volas_directive::Ast> {
        volas_directive::bind_frame_resolved(node, &|n| {
            volas_directive::live::namespace::data_column_name(frame, n, true)
        })
            .map_err(pyerr)
    }

    /// Bind a directive against a pure data-column tabular [`DataFrame`].
    pub(crate) fn bind_data(
        frame: &DataFrame,
        node: &volas_directive::Ast,
    ) -> PyResult<volas_directive::Ast> {
        volas_directive::bind_frame_resolved(node, &|n| {
            if frame.has_column(n) {
                return Some(n.to_string());
            }
            frame
                .names()
                .iter()
                .find(|actual| crate::frame_identity::data_identity(actual) == n)
                .cloned()
        })
        .map_err(pyerr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_open_period_projection_does_not_publish_refreshed_columns() {
        use pyo3::types::PyList;
        use std::mem::{align_of, size_of};

        const FINE_ROWS: usize = 137;
        const SECOND: i64 = 1_000_000_000;
        let bars = |times: Vec<i64>| {
            let close = Column::f64((1..=times.len()).map(|n| n as f64).collect());
            let index = volas_core::Index::new(
                None,
                volas_core::IndexKind::Datetime(times.into(), volas_core::Tz::Utc),
            )
            .unwrap();
            DataFrame::new(vec!["close".into()], vec![close], Some(index)).unwrap()
        };

        crate::entry_budget::initialize();
        Python::attach(|py| {
            let inner = bars(vec![0, 300 * SECOND, 600 * SECOND]);
            let tf = volas_time::FormingBar::seeded(
                volas_time::TimeFrame::from_label("5m").unwrap(),
                volas_time::AggSpec::ohlcv(),
                &inner,
            )
            .unwrap();
            let mut source =
                PyDataFrame::from_parts(LiveFrame::new(inner).unwrap(), Some(Box::new(tf)));
            let names = ["ema:2", "close>0"];
            source.project(&names.map(str::to_owned)).unwrap();
            source
                .append_rows(&bars(
                    (0..FINE_ROWS as i64).map(|i| (900 + i) * SECOND).collect(),
                ))
                .unwrap();
            let inner = source.inner.clone();
            let before = inner.continuation().unwrap();
            assert_eq!(
                before
                    .computed
                    .iter()
                    .map(|col| col.valid_rows)
                    .collect::<Vec<_>>(),
                [3, 3]
            );

            let mut control = source.copy().unwrap();
            control.project(&names.map(str::to_owned)).unwrap();
            assert!(control
                .inner
                .continuation()
                .unwrap()
                .computed
                .iter()
                .all(|col| col.valid_rows == 4));

            let original_open = source
                .tf
                .as_ref()
                .unwrap()
                .bars()
                .unwrap()
                .clone();
            assert_eq!(original_open.height(), FINE_ROWS);
            let keys = PyList::new(py, names).unwrap();
            let df = Py::new(py, source).unwrap();
            let df = df.bind(py);
            let revision = df.borrow().revision();
            for constructor in [false, true] {
                let (error, fired) = crate::entry_budget::refuse_next_layout(
                    FINE_ROWS * size_of::<f64>(),
                    align_of::<f64>(),
                    || {
                        if constructor {
                            PyDataFrame::new(
                                df.as_any(),
                                Some(keys.as_any()),
                                None,
                                None,
                                None,
                                None,
                                None,
                                None,
                                None,
                                "propagate",
                                true,
                                "observations",
                                true,
                                crate::convert::PyCount::Valid(1),
                            )
                            .err()
                            .expect("constructor must refuse the allocation")
                        } else {
                            df.get_item(&keys).unwrap_err()
                        }
                    },
                );
                assert!(fired);
                assert!(
                    error.is_instance_of::<pyo3::exceptions::PyMemoryError>(py),
                    "{error}"
                );
                assert!(error.to_string().contains("open period bytes"), "{error}");
                let after = df.borrow();
                assert_eq!(after.revision(), revision);
                assert!(after.inner.frame().equals(inner.frame()));
                assert_eq!(after.inner.continuation().unwrap(), before);
                assert!(after
                    .tf
                    .as_ref()
                    .unwrap()
                    .bars()
                    .unwrap()
                    .equals(&original_open));
            }
        });
    }

    #[test]
    fn cache_keeps_colliding_data_alias_detached() {
        crate::entry_budget::initialize();
        Python::attach(|_py| {
            let inner = DataFrame::new(
                vec!["close".into(), "1.0".into()],
                vec![Column::f64(vec![1.0, 2.0]), Column::f64(vec![10.0, 20.0])],
                None,
            )
            .unwrap();
            let mut df = PyDataFrame::plain(inner).unwrap();
            let node = std::sync::Arc::new((*parse("1").unwrap()).clone());
            let cached = df
                .cache_new("1", &node, IndicatorOptions::default())
                .unwrap();
            assert!(matches!(cached, CachedColumn::Detached(ref name, _) if name == "1"));
            assert_eq!(df.inner.frame().names(), &["close", "1.0"]);
        });
    }
}
