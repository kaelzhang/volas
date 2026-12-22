//! `DataFrame` element access and the live-stream lifecycle
//! (`__getitem__`/`__setitem__`, `append`, `fulfill`).

use pyo3::prelude::*;
use pyo3::types::PySlice;
use volas_core::budget::{try_alloc_exact_vec, LeaseBag, MemoryBudget};
use volas_core::{Column, DataFrame, VolasError};
use volas_compute::IndicatorOptions;
use volas_directive::live::LiveFrame;

use crate::cell_scalar::CellScalar;
use crate::convert::borrowed;
use crate::errors::{pyerr, service_pyerr};
use crate::frame::PyDataFrame;
use crate::frame_derive::RowSel;
use crate::frame_index::slice_rows;
use crate::frame_row::PyRow;
use crate::series::PySeries;
use crate::series_support::{bool_mask_key, require_aligned, snapshot_self_alias};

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
        let mut budget = this.budget.clone();
        if let Some(mask) = bool_mask_key(key, &mut budget, |b| this.meta().labels().index_in(b))? {
            if mask.len() != this.inner.visible_view().height() {
                return Err(crate::errors::val_err(
                    "boolean mask must match the frame height",
                ));
            }
            let _mask_guard = budget
                .try_reserve(mask.scratch_bytes(), "boolean selection")
                .map_err(pyerr)?;
            this.assign_row_mask(mask.write_values()?, value, &mut budget)?;
            return Ok(());
        }
        let invalid_key = |_| crate::errors::type_err(
            "DataFrame key must be a column name or a boolean mask",
        );
        let key = key.cast::<pyo3::types::PyString>().map_err(invalid_key)?;
        let bytes = crate::sequence::Utf8Counter::default().count(key)?;
        let _name_guard = budget
            .try_reserve(bytes as u128, "assigned column name")
            .map_err(pyerr)?;
        let name = key.to_str().map_err(|_| crate::errors::type_err(
            "DataFrame key must be a column name or a boolean mask",
        ))?;
        let _frame_leases = {
            let mut owners = Vec::new();
            this.inner.frame().collect_owners(&mut owners).map_err(pyerr)?;
            LeaseBag::admit_owners(owners, &budget, "assigned frame storage").map_err(pyerr)?
        };
        let values = if let Some(series) = borrowed::<PySeries>(value)? {
            let labels = this.meta().labels().index_in(&mut budget)?;
            require_aligned(&labels, series.inner.index())?;
            series.inner.data().clone()
        } else {
            let existing = this.inner.frame().column(name).ok().map(Column::dtype);
            let rows = this.inner.visible_view().height();
            match CellScalar::broadcast_column_in(value, rows, existing, &mut budget)? {
                Some(values) => values,
                None => crate::coerce::pyany_to_column_named_in(value, None, Some(name), &mut budget)?,
            }
        };
        this.assign_values(name, values, &mut budget)?;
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
        // Fast path: column name or directive (`df['close']`, `df['ema:12']`) —
        // avoids slice check, boolean-mask probe, and immutable-to-mutable reborrow.
        if let Ok(key_str) = key.cast::<pyo3::types::PyString>() {
            let Ok(name) = key_str.to_str() else {
                return Err(crate::errors::key_err(
                    "key must be a column name, directive, list, boolean mask, or slice",
                ));
            };
            let mut this = slf.try_borrow_mut()?;
            let this = &mut *this;
            let mut budget = this.budget.clone();
            let series = py.detach(|| this.read_column_object_in(name, &mut budget))?;
            return Ok(series.into_any());
        }
        // label / positional slice: df[:'date'], df[1:5]
        if let Ok(slice) = key.cast::<PySlice>() {
            let pf = slf.try_borrow()?;
            let out: Result<Py<PyAny>, crate::array_like::DeferredError<'_>> = (|| {
                let pf = pf;
                let view = pf.read()?;
                let mut budget = crate::try_tracked()?;
                let sel = slice_rows(&pf.meta().labels(), slice, &mut budget)?;
                Ok(Py::new(py, pf.derive_rows_in(&view, &sel, &mut budget)?)?.into_any())
            })();
            return out.map_err(|err| err.into_pyerr(py));
        }
        let this = slf.try_borrow()?;
        // Row-selecting reads (mask / slice) operate on the logical M view, so a
        // windowed frame's hidden margin is never selectable (a zero-cost borrow
        // when unbounded).
        // boolean mask (Series or numpy)
        let mut budget = crate::try_tracked()?;
        if let Some(mask) = bool_mask_key(key, &mut budget, |b| this.meta().labels().index_in(b))? {
            let height = this.inner.visible_view().height();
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
            let positions = mask.positions(false, &mut budget)?;
            drop(mask);
            let selected = this.derive_rows_in(&view, &RowSel::Positions(positions), &mut budget)?;
            return Ok(Py::new(py, selected)?.into_any());
        }
        // list of names / directives — each entry auto-refreshes exactly like the
        // single-name form, so `df[['ma:3']]` and `df['ma:3']` stay consistent.
        if let Some(list) = crate::sequence::probe(crate::sequence::string_items_in_budget(
            key, &mut budget, 0, "column labels", |name| name,
        ))? {
            drop(this);
            let mut this = slf.try_borrow_mut()?;
            let this = &mut *this;
            let frame = py.detach(|| {
                this.project_with(&list, &mut budget, |frame| Python::attach(|py| Py::new(py, frame)))
            })?;
            return Ok(frame.into_any());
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
                let mut budget = df.budget.clone();
                let rows = df.data_view(&mut budget)?.into_owned();
                drop(df);
                let mut me = slf.try_borrow_mut()?;
                let me_ref: &mut PyDataFrame = &mut me;
                slf.py().detach(|| me_ref.append_rows_in(&rows, &mut budget))?;
                return Ok(slf);
            }
            // Normal live path: take mutable borrow first (preserving reentrancy
            // error semantics) and reuse `self.budget` without cloning `other`.
            let mut me = slf.try_borrow_mut()?;
            let mut budget = me.budget.clone();
            let rows = df.data_view(&mut budget)?;
            let me_ref: &mut PyDataFrame = &mut me;
            slf.py().detach(|| me_ref.append_rows_in(&rows, &mut budget))?;
            return Ok(slf);
        }
        if let Ok(row) = other.extract::<PyRef<PyRow>>() {
            let mut me = slf.try_borrow_mut()?;
            let mut budget = me.budget.clone();
            me.append_rows_in(&row.inner, &mut budget)?;
            return Ok(slf);
        }
        // A scalar bar dict — the timestamp under the index-name key. Built straight into a
        // one-row frame (no intermediate Python DataFrame), then folded / appended.
        if let Ok(dict) = other.cast::<pyo3::types::PyDict>() {
            let mut me = slf.try_borrow_mut()?;
            let bar = me.bar_from_dict(dict)?;
            let mut budget = me.budget.clone();
            me.append_rows_in(&bar, &mut budget)?;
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
        let mut budget = self.budget.clone();
        py.detach(|| self.refresh_computed_in(None, &mut budget))
    }
}

impl PyDataFrame {
    /// An existing physical column named by exact label or an equivalent directive.
    /// Never computes; data columns take precedence over cached directives.
    pub(crate) fn column_name(&self, name: &str) -> Option<String> {
        self.inner.column_name(name)
    }

    /// Named selection on a live frame (exact label, data alias, or cached directive).
    #[inline]
    pub(crate) fn live_column_position(&self, name: &str) -> PyResult<usize> {
        self.inner.column_position(name).map_err(pyerr)
    }

    /// Named selection on a tabular DataFrame; exact labels retain the O(1)
    /// allocation-free path used by per-bar feature export.
    #[inline]
    pub(crate) fn column_position(frame: &DataFrame, name: &str) -> PyResult<usize> {
        if let Some(position) = frame.column_pos(name) {
            return Ok(position);
        }
        volas_directive::live::namespace::data_column_name_in(frame, name, false)
            .and_then(|actual| frame.column_pos(&actual))
            .ok_or_else(|| pyerr(VolasError::ColumnNotFound(name.to_string())))
    }

    pub(crate) fn assign_values(
        &mut self, name: &str, values: Column, budget: &mut MemoryBudget,
    ) -> PyResult<()> {
        if self.inner.is_windowed() && self.inner.is_computed(name) {
            self.require_fresh()?;
        }
        self.inner.assign_column(name, values, budget).map_err(service_pyerr)?;
        self.record_write();
        Ok(())
    }

    /// The one path every append form takes once its rows are built: delegates to
    /// [`LiveFrame::append_rows`].
    pub(crate) fn append_rows_in(&mut self, rows: &DataFrame, budget: &mut MemoryBudget) -> PyResult<()> {
        if rows.height() > 0 && self.inner.forming_bar().is_none() {
            let target_frame = self.inner.frame();
            let mut convert_floor = 0u128;
            let mut all_valid = true;
            for (name, col) in rows.names().iter().zip(rows.columns()) {
                let Some(pos) = target_frame.column_pos(name) else {
                    all_valid = false;
                    break;
                };
                if self.inner.is_computed_at(pos) {
                    all_valid = false;
                    break;
                }
                let target_dtype = target_frame.columns()[pos].dtype();
                if col.dtype() != target_dtype {
                    if !target_dtype.accepts_write_from(col.dtype()) {
                        all_valid = false;
                        break;
                    }
                    let col_bytes = (rows.height() as u128)
                        .saturating_mul(target_dtype.fixed_byte_width() as u128);
                    convert_floor = convert_floor.saturating_add(col_bytes);
                }
            }
            if all_valid && convert_floor > 0 {
                let preflight = budget
                    .try_reserve(convert_floor, "converted row columns")
                    .map_err(pyerr)?;
                drop(preflight);
            }
        }
        self.inner.append_rows(rows, budget).map_err(service_pyerr)?;
        if rows.height() != 0 {
            self.record_write();
        }
        Ok(())
    }

    pub(crate) fn read_column_object_in(
        &mut self,
        name: &str,
        budget: &mut MemoryBudget,
    ) -> PyResult<Py<PySeries>> {
        self.read_column_object_with(name, budget, |inner| {
            Python::attach(|py| Py::new(py, PySeries { inner: inner.clone() }))
        })
    }

    pub(crate) fn read_column_object_with<T>(
        &mut self,
        name: &str,
        budget: &mut MemoryBudget,
        present: impl FnOnce(&volas_core::Series) -> PyResult<T>,
    ) -> PyResult<T> {
        let (result, changed) = self.inner.with_series(
            name, None, budget, service_pyerr, |series, _| present(series),
        )?;
        if changed {
            self.record_write();
        }
        Ok(result)
    }

    /// `df[[...]]` (and the constructor's `columns=`): delegates resolution, caching,
    /// refresh, and projection to [`LiveFrame`].
    pub(crate) fn project_with<T>(
        &mut self,
        list: &[String],
        budget: &mut MemoryBudget,
        present: impl FnOnce(PyDataFrame) -> PyResult<T>,
    ) -> PyResult<T> {
        let mut next = self.copy_in(budget)?;
        let result = next.project_staged(list, None, budget)?;
        let result = present(result)?;
        if let Some(cache) = next.into_projection_cache() {
            self.install_projection_cache(cache);
        }
        Ok(result)
    }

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
        budget: &mut MemoryBudget,
    ) -> PyResult<Self> {
        let mut names_res = budget.try_reserve(0, "Python projection selectors").map_err(pyerr)?;
        let mut names =
            try_alloc_exact_vec::<&str>(list.len(), &mut names_res, "Python projection selectors")
                .map_err(pyerr)?;
        for name in list {
            names.push(name.as_str());
        }
        let mut changed = false;
        let step_result = (|| -> PyResult<LiveFrame> {
            for &name in names.as_slice() {
                let (_, step_changed) =
                    self.inner.with_series(name, options, budget, service_pyerr, |_, _| Ok(()))?;
                changed |= step_changed;
            }
            self.inner.project_columns(names.as_slice(), budget).map_err(service_pyerr)
        })();
        drop(names);
        drop(names_res);
        let next = step_result?;
        if changed {
            self.record_write();
        }
        Self::from_live_in(next, budget)
    }

}
