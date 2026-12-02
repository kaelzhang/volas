//! `DataFrame` element access and the live-stream lifecycle
//! (`__getitem__`/`__setitem__`, `append`, `fulfill`).

use pyo3::exceptions::{PyIndexError, PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PySlice;
use volas_core::{Column, DataFrame};
use volas_directive::{execute, parse};

#[allow(unused_imports)]
use crate::*;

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

/// A new directive computed over the binding frame, not yet cached.
struct Computed {
    canonical: String,
    /// The directive bound against the binding frame (what a refresh continues).
    directive: volas_core::Directive,
    reach: volas_core::Reach,
    col: Column,
    state: Option<Vec<f64>>,
    before: Option<Vec<f64>>,
    /// The checkpoints of its history at the anchor rows it passed.
    anchors: Vec<volas_core::Checkpoint>,
}

/// A value assigned to a whole column as the one cell it names, when it is a scalar —
/// classified by its Python type, never by whether it converts to a number: a Python
/// `int` / `float` / `bool` / `str` (an int an exact int64), a NumPy scalar
/// (`np.generic`, keeping its width: `np.int32` an int32 column) or a 0-d array (its
/// one element, likewise), an instant (a `Timestamp` / `datetime` / `date`: a
/// datetime column) or a missing value (`None` / `volas.NA`: a float64 column of
/// `NaN`, the dtype a column of no present value has). An array (any dimension but
/// 0), a list or a tuple is a sequence of values: `None`.
fn scalar_cell(value: &Bound<'_, PyAny>) -> PyResult<Option<Column>> {
    use pyo3::types::{PyBool, PyDate, PyFloat, PyInt, PyList, PyString};
    let py = value.py();
    if value.is_instance_of::<PyBool>()
        || value.is_instance_of::<PyInt>()
        || value.is_instance_of::<PyFloat>()
        || value.is_instance_of::<PyString>()
        || value.is_instance_of::<PyDate>()
        || value.extract::<PyRef<PyTimestamp>>().is_ok()
        || value.is_none()
        || value.is(na(py).bind(py))
    {
        return pyany_to_column(&PyList::new(py, [value])?.into_any()).map(Some);
    }
    if crate::frame_index::is_array(value) {
        return Ok(None);
    }
    let np = py.import("numpy")?;
    if value.is_instance(&np.getattr("ndarray")?)? || value.is_instance(&np.getattr("generic")?)? {
        // Reshape a MaskedArray before coercion so the column owner sees its mask.
        let one = if let Some(ma) = crate::coerce::numpy_ma(value)? {
            ma.getattr("MaskedArray")?.call_method1("reshape", (value, 1))?
        } else {
            np.call_method1("asarray", (value,))?.call_method1("reshape", (1,))?
        };
        return pyany_to_column(&one).map(Some);
    }
    Ok(None)
}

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
        // `df[df] = v`: the condition is this frame, which the write below borrows
        // exclusively — so it is read through a copy taken first (sharing its buffers).
        let own = match slf.is(key) {
            true => Some(Py::new(slf.py(), slf.try_borrow()?.copy())?),
            false => None,
        };
        let key = own.as_ref().map_or(key, |cond| cond.bind(slf.py()).as_any());
        let mut this = slf.try_borrow_mut()?;
        let this = &mut *this;
        // Boolean-mask assignment with a scalar fill: df[mask] = v
        if let Some(mask) = bool_mask_key(key, || Ok(this.meta().labels().index()))? {
            return this.assign_row_mask(&mask.values(), value);
        }
        if let Ok(cond) = key.extract::<PyRef<PyDataFrame>>() {
            return this.assign_cell_mask(&cond, value);
        }
        // Column assignment: df[name] = value
        let name: String = key.extract().map_err(|_| {
            PyTypeError::new_err("DataFrame key must be a column name or a boolean mask")
        })?;
        // The values of the visible rows: a Series (aligned with them), one cell broadcast
        // over them, or an array-like of their length.
        let rows = this.logical_range().1;
        let values = if let Ok(s) = value.extract::<PyRef<PySeries>>() {
            match &this.window {
                None => require_aligned(this.inner.index(), s.inner.index())?,
                Some(_) => this
                    .meta()
                    .labels()
                    .index()
                    .require_aligned(s.inner.index())
                    .map_err(pyerr)?,
            }
            s.inner.data().clone()
        } else if let Some(one) = scalar_cell(value)? {
            one.take(&vec![0; rows])
        } else {
            pyany_to_column(value)?
        };
        let col = this.whole_column(&name, values)?;
        // A data column under a name a cached directive reads as a command is refused;
        // replacing a column stales the caches that may read it (inside `set_column`).
        if !this.inner.has_column(&name) || this.inner.is_computed(&name) {
            this.check_new_data_column(&name)?;
        }
        // A time-frame frame takes the column through its one write entry: the open
        // period follows the forming cell it leaves, or the write is refused unchanged.
        match this.tf.as_mut() {
            Some(tfs) => {
                let mut next = this.inner.clone(); // shares every buffer the write keeps
                next.set_column(&name, col).map_err(pyerr)?;
                tfs.write(TfWrite::Frame {
                    inner: &mut this.inner,
                    next,
                })?
            }
            None => this.inner.set_column(&name, col).map_err(pyerr)?,
        }
        Ok(())
    }

    // `df[key]` — column name / indicator directive / list / boolean mask /
    // slice. The user-facing usage lives in the class docstring (pyo3 implements
    // `__getitem__` as a type slot and does not surface its doc comment).
    pub(crate) fn __getitem__(
        &mut self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        // Row-selecting reads (mask / slice) operate on the logical M view, so a
        // windowed frame's hidden margin is never selectable (a zero-cost borrow
        // when unbounded).
        // boolean mask (Series or numpy)
        if let Some(mask) = bool_mask_key(key, || Ok(self.meta().labels().index()))? {
            let bits = mask.values();
            let height = self.logical_range().1;
            if bits.len() != height
                && (key.is_instance_of::<pyo3::types::PyList>() || key.is_instance_of::<pyo3::types::PyTuple>())
            {
                return Err(PyIndexError::new_err(format!(
                    "boolean index has wrong length: {} instead of {}", bits.len(), height
                )));
            }
            return Ok(Py::new(py, self.masked(&bits)?)?.into_any());
        }
        // label / positional slice: df[:'date'], df[1:5]
        if let Ok(slice) = key.cast::<PySlice>() {
            let view = self.read()?;
            let sel = slice_rows(&view, slice)?;
            return Ok(Py::new(py, self.derive_rows(&view, &sel)?)?.into_any());
        }
        // column name or directive — materialize + auto-refresh a stale cached
        // directive (O(lookback), not O(n)) on the physical frame, then present the
        // result sliced to the logical M view.
        if let Ok(name) = key.extract::<&str>() {
            let cached = self.materialize_refresh(name)?;
            return Ok(Py::new(py, self.present_cached(cached)?)?.into_any());
        }
        // list of names / directives — each entry auto-refreshes exactly like the
        // single-name form, so `df[['ma:3']]` and `df['ma:3']` stay consistent.
        if let Some(list) = applies(key.extract::<Vec<String>>())? {
            let df = self.project(&list)?;
            return Ok(Py::new(py, df)?.into_any());
        }
        Err(PyKeyError::new_err(
            "key must be a column name, directive, list, boolean mask, or slice",
        ))
    }

    /// Append the rows of another DataFrame or a single Row **in place** and
    /// return the same frame (amortized O(1), like ``list.append`` — the live
    /// single-bar hot path, no full-column copy).
    ///
    /// On a **time_frame** frame (see the constructor / ``cumulate``) each row is
    /// a bar folded into the current period, whose bars are kept in a small frame: a
    /// bar of the open period joins it — replacing a bar with the same timestamp, so a
    /// re-sent bar never double-counts — and the cumulated period replaces the forming
    /// last row (``df.iloc[-1]``); a bar of a later period starts a new row. A bar of
    /// the frame's own time frame stamped at the period start (an exchange kline
    /// re-sent while it forms) therefore replaces the last row whole. The last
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
    /// Missing columns are NaN-padded; cached directive columns go stale until
    /// ``fulfill()``. The rows may carry only the frame's data columns (a cached
    /// directive column raises ``ValueError`` — select the data columns first), values
    /// its dtypes hold exactly (a lossy value raises ``TypeError``), and labels of its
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
        if let Ok(df) = other.extract::<PyRef<PyDataFrame>>() {
            // A source frame is read like any bulk read: its visible rows only, and never
            // while a cached column of it is stale (its placeholders are not data).
            if slf.as_ptr() == other.as_ptr() {
                // `df.append(df)` needs an owned snapshot before taking `self` mutably.
                let rows = df.read()?.into_owned();
                drop(df);
                slf.try_borrow_mut()?.append_rows(&rows)?;
                return Ok(slf);
            }
            // Normal live path: append a distinct frame without cloning it.
            let rows = df.read()?;
            slf.try_borrow_mut()?.append_rows(&rows)?;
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
        Err(PyTypeError::new_err(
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
            .ok_or_else(|| PyKeyError::new_err(format!("column {name:?} not found")))?;
        Ok(self.inner.is_computed(&column))
    }

    /// Refresh the stale tail of every materialized (auto-cached) directive
    /// column at once — the batch form needed before any read that is NOT a
    /// column projection (`to_numpy`, `.iloc`, the reductions, `to_csv`, …),
    /// since those fail loud while the frame is stale. A column read
    /// (`df[directive]` / `df[[...]]`) already auto-refreshes on its own. In
    /// place, incremental — O(lookback + new rows) per column, not O(n).
    pub(crate) fn fulfill(&mut self) -> PyResult<()> {
        self.refresh_computed(None)
    }
}

impl PyDataFrame {
    /// An existing physical column named by exact label or an equivalent directive.
    /// Never computes; data columns take precedence over cached directives.
    pub(crate) fn column_name(&self, name: &str) -> Option<String> {
        Self::column_name_in(&self.inner, name)
    }

    fn column_name_in(frame: &DataFrame, name: &str) -> Option<String> {
        match Self::resolve_on(frame, name).ok()? {
            Resolved::Column(actual) => Some(actual),
            Resolved::New(..) => None,
        }
    }

    /// Named selection uses the same identity owner; exact labels retain the O(1)
    /// allocation-free path used by per-bar feature export.
    #[inline]
    pub(crate) fn column_position(frame: &DataFrame, name: &str) -> PyResult<usize> {
        if let Some(position) = frame.column_pos(name) {
            return Ok(position);
        }
        Self::column_name_in(frame, name)
            .and_then(|actual| frame.column_pos(&actual))
            .ok_or_else(|| PyKeyError::new_err(format!("column {name:?} not found")))
    }

    /// The column `df[name] = values` stores, `values` being the visible rows' values —
    /// THE one write of a whole column. An unbounded frame stores `values` as they are. A
    /// windowed frame writes its visible rows only: its hidden margin keeps the history it
    /// holds — an existing column's own values, in the new values' dtype, which must hold
    /// them exactly — or, for a new column, missing values.
    fn whole_column(&self, name: &str, values: Column) -> PyResult<Column> {
        let (start, rows) = self.logical_range();
        if start == 0 {
            return Ok(values);
        }
        if values.len() != rows {
            return Err(PyValueError::new_err(format!(
                "length of values ({}) does not match the window length ({rows})",
                values.len()
            )));
        }
        let dtype = values.dtype();
        let inexact = || {
            PyTypeError::new_err(format!(
                "cannot assign {dtype} values to column '{name}' of a windowed frame: its \
                 hidden rows (the max_lookback margin) hold values {dtype} cannot hold exactly"
            ))
        };
        let mut col = match self.inner.column(name) {
            Ok(old) => {
                let hidden = old.slice(0, start);
                let kept = hidden.convert_lossless(dtype).map_err(|_| inexact())?;
                // a float narrowing rounds by design: every hidden value must survive it
                if dtype.is_float() && hidden.require_numeric().is_ok() {
                    let (was, now) = (hidden.to_f64_vec(), kept.to_f64_vec());
                    if was
                        .iter()
                        .zip(&now)
                        .any(|(a, b)| a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan()))
                    {
                        return Err(inexact());
                    }
                }
                kept
            }
            Err(_) => Column::na_of(dtype, start),
        };
        col.append(&values).map_err(pyerr)?;
        Ok(col)
    }

    /// The one path every append form takes once its rows are built: a time-frame frame
    /// folds them, any other frame appends them keyed by label; then a windowed frame
    /// compacts. The rows are checked whole before the first write, so on an error the
    /// frame is unchanged.
    pub(crate) fn append_rows(&mut self, rows: &DataFrame) -> PyResult<()> {
        if self.tf.is_some() {
            self.fold_append(rows)?;
        } else {
            // a windowed frame keeps its labels unique over the rows it retains (the last
            // window + max_lookback), whatever the physical buffer still holds
            let shown = self.logical_range().0;
            let from = match &self.window {
                Some(w) => self.inner.height().saturating_sub(w.window_and_margin()),
                None => 0,
            };
            let retained = volas_core::Retained { from, shown };
            self.inner.append_retaining(rows, retained, &volas_directive::Replayer).map_err(pyerr)?;
        }
        self.maybe_compact();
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
                self.cache_new(&storage, &node)
            }
        }
    }

    /// Installed values retain the frame's proof. A detached computation has no
    /// such proof and uses the arbitrary-parts constructor over the final extent.
    fn present_cached(&self, cached: CachedColumn) -> PyResult<PySeries> {
        match cached {
            CachedColumn::Frame(name) => self.present_series(name),
            CachedColumn::Detached(name, col) => {
                let (data, index) = match &self.window {
                    Some(_) => {
                        let (start, len) = self.logical_range();
                        (col.slice(start, start + len), Arc::new(self.inner.index().slice(start, start + len)))
                    }
                    None => (col, Arc::clone(self.inner.index())),
                };
                Ok(PySeries { inner: Series::new(Some(name), data, index).map_err(pyerr)? })
            }
        }
    }

    /// Compute the new directive `node` (spelled `text`) over the binding frame and cache
    /// it, returning the installed identity or the detached computation.
    pub(crate) fn cache_new(
        &mut self,
        storage: &str,
        node: &std::sync::Arc<volas_directive::Ast>,
    ) -> PyResult<CachedColumn> {
        let new = self.compute_new(&*self.binding_frame()?, node, storage)?;
        self.cache(new)
    }

    /// What a requested name reads: an existing column (data, or a cached directive under
    /// its canonical name), or a new directive to compute. Writes nothing.
    fn resolve(&self, name: &str) -> PyResult<Resolved> {
        Self::resolve_on(&self.inner, name)
    }

    fn resolve_on(frame: &DataFrame, name: &str) -> PyResult<Resolved> {
        if frame.has_column(name) {
            return Ok(Resolved::Column(name.to_string()));
        }
        if let Some(actual) = Self::data_column_name(frame, name, false) {
            return Ok(Resolved::Column(actual));
        }
        let parsed = parse(name).map_err(directive_err)?;
        let bound = Self::bind(frame, &parsed, name)?;
        let storage = volas_directive::stringify(&bound);
        if frame.is_computed(&storage) {
            return Ok(Resolved::Column(storage));
        }
        Ok(Resolved::New(name.to_string(), std::sync::Arc::new(bound), storage))
    }

    /// Compute a new directive over `frame` (the binding frame) — writing nothing — with
    /// the resume states as of its last row and the row before, so a later append
    /// continues in O(new rows) and a replaced last row recomputes in one step.
    fn compute_new(
        &self,
        frame: &DataFrame,
        node: &std::sync::Arc<volas_directive::Ast>,
        storage: &str,
    ) -> PyResult<Computed> {
        let bound = node.as_ref();
        let (col, state, before, anchors) =
            volas_directive::exec::execute_for_cache(frame, bound)
                .map_err(value_err)?;
        Ok(Computed {
            canonical: storage.to_string(),
            reach: volas_directive::lookback::reach(bound),
            directive: node.clone(),
            col,
            state,
            before,
            anchors,
        })
    }

    /// Cache a computed directive and return its publication identity or detached values. A
    /// data column already holding that name keeps it: the directive's values are
    /// returned, not cached over the data.
    fn cache(&mut self, new: Computed) -> PyResult<CachedColumn> {
        if self.inner.has_column(&new.canonical) {
            return Ok(CachedColumn::Detached(new.canonical, new.col));
        }
        let Computed {
            canonical,
            directive,
            reach,
            col,
            state,
            before,
            anchors,
        } = new;
        self.inner.set_computed_column(&canonical, col, directive, reach).map_err(pyerr)?;
        self.inner.set_computed_states(&canonical, state, before);
        // computed over the binding frame from its row 0: the anchors its history passed
        self.inner.keep_computed_anchors(&canonical, anchors);
        Ok(CachedColumn::Frame(canonical))
    }

    /// `df[[...]]` (and the constructor's `columns=`): the named columns / directives
    /// as a plain frame over the visible rows. Every entry is resolved and every new
    /// directive computed before any is cached, so a bad entry caches nothing; cached
    /// entries are refreshed like single-column reads.
    pub(crate) fn project(&mut self, list: &[String]) -> PyResult<PyDataFrame> {
        // Stage refresh and cache writes on shared buffers; publish only after every
        // bound storage name, selection and schema invariant has succeeded.
        let mut next = self.copy();
        let data = next.project_staged(list)?;
        let result = next.derive_projection(data)?;
        self.inner = next.inner;
        Ok(result)
    }

    fn project_staged(&mut self, list: &[String]) -> PyResult<DataFrame> {
        let resolved = list.iter().map(|n| self.resolve(n)).collect::<PyResult<Vec<_>>>()?;
        let names: Vec<String> = resolved.iter().map(|r| match r {
            Resolved::Column(name) | Resolved::New(_, _, name) => name.clone(),
        }).collect();
        Self::validate_data_names(names.iter().map(String::as_str))?;
        let mut computed: Vec<Computed> = Vec::new();
        {
            let frame = self.binding_frame()?;
            for r in &resolved {
                if let Resolved::New(text, node, storage) = r {
                    self.admit_bound(node, text)?;
                    if !computed.iter().any(|c| &c.canonical == storage) {
                        computed.push(self.compute_new(&frame, node, storage)?);
                    }
                }
            }
        }
        for c in computed { self.cache(c)?; }
        for name in &names { self.refresh_computed(Some(name))?; }
        let (start, len) = self.logical_range();
        self.inner.project(&names, start, start + len).map_err(pyerr)
    }

    /// Bind a new directive (`directive` as written, parsed to `node`) against `frame` —
    /// the binding frame (see [`bind`](Self::bind)) — and compute it over that frame.
    pub(crate) fn evaluate(
        &self,
        frame: &DataFrame,
        node: &volas_directive::Ast,
        directive: &str,
    ) -> PyResult<Column> {
        let bound = Self::bind(frame, node, directive)?;
        self.admit_bound(&bound, directive)?;
        execute(frame, &bound).map_err(value_err)
    }

    /// Bind a new directive (`directive` as written, parsed to `node`) against `frame`:
    /// a physical data column owns every equivalent directive spelling; otherwise
    /// the name binds to its built-in command.
    pub(crate) fn bind(
        frame: &DataFrame,
        node: &volas_directive::Ast,
        directive: &str,
    ) -> PyResult<volas_directive::Ast> {
        volas_directive::bind_frame_resolved(node, &|n| Self::data_column_name(frame, n, true), directive)
            .map_err(value_err)
    }

    /// Refuse data whose equivalent directive spelling shadows a computation within a
    /// cached bound tree. Checking happens on schema changes, outside the refresh path.
    fn check_new_data_column(&self, name: &str) -> PyResult<()> {
        self.check_data_owner(name)?;
        let canonical = crate::frame_identity::data_identity(name);
        let mut users = Vec::new();
        for cached in self.inner.names().iter().filter(|n| n.as_str() != name) {
            let reads = self.inner.computed_directive(cached).map(bound_directive);
            if reads.is_some_and(|node| volas_directive::uses_command_shadow(node, &canonical)) {
                users.push(format!("'{cached}'"));
            }
        }
        if users.is_empty() {
            return Ok(());
        }
        let (which, verb, them) = if users.len() == 1 {
            (
                format!("the cached directive {}", users[0]),
                "uses",
                "the cached directive",
            )
        } else {
            (
                format!("the cached directives {}", users.join(", ")),
                "use",
                "the cached directives",
            )
        };
        Err(PyValueError::new_err(format!(
            "cannot add column '{name}': {which} {verb} the built-in command '{command}' under \
             that name. Rename the new column, or drop {them} first — \
             df.drop([{list}], axis=1).",
            command = canonical,
            list = users.join(", ")
        )))
    }
}
