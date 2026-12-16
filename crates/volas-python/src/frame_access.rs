//! `DataFrame` element access and the live-stream lifecycle
//! (`__getitem__`/`__setitem__`, `append`, `fulfill`).

use pyo3::prelude::*;
use pyo3::types::PySlice;
use volas_core::{Column, DataFrame, MemoryBudget, MemoryReservation, VolasError};
use volas_compute::IndicatorOptions;
use volas_directive::live::{LiveFrame, TfDerivation};
#[cfg(test)]
use volas_directive::live::CachedColumn;

use crate::cell_scalar::CellScalar;
use crate::convert::borrowed;
use crate::errors::pyerr;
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
        let mut budget = MemoryBudget::host_default();
        if let Some(mask) = budget.transient(|scope| {
            bool_mask_key(key, scope, |scope| this.meta().labels().index_in(scope))
        })? {
            if mask.len() != this.logical_range().1 {
                return Err(crate::errors::val_err(
                    "boolean mask must match the frame height",
                ));
            }
            let mut scope = budget.scope();
            scope.charge_persistent(mask.len(), mask.scratch_bytes(), "boolean selection")
                .map_err(pyerr)?;
            return this.assign_row_mask(mask.write_values()?, value, &mut scope);
        }
        let invalid_key = |_| crate::errors::type_err(
            "DataFrame key must be a column name or a boolean mask",
        );
        let key = key.cast::<pyo3::types::PyString>().map_err(invalid_key)?;
        let mut operation = budget.scope();
        let bytes = crate::sequence::Utf8Counter::default().count(key)?;
        operation.charge_persistent(1, bytes as u128, "assigned column name").map_err(pyerr)?;
        let name = key.to_str().map_err(|_| crate::errors::type_err(
            "DataFrame key must be a column name or a boolean mask",
        ))?;
        let values = operation.transient(|scope| -> PyResult<Column> {
            let resident = this.inner.retained_bytes_in(scope).map_err(pyerr)?;
            scope.charge_persistent(this.inner.height(), resident, "whole-column assignment source")
                .map_err(pyerr)?;
            if let Some(series) = borrowed::<PySeries>(value)? {
                let labels = this.meta().labels().index_in(scope)?;
                require_aligned(&labels, series.inner.index())?;
                return Ok(series.inner.data().clone());
            }
            let existing = this.inner.frame().column(name).ok().map(Column::dtype);
            let rows = this.logical_range().1;
            if let Some(values) = CellScalar::broadcast_column_in(value, rows, existing, scope)? {
                return Ok(values);
            }
            let values = crate::coerce::pyany_to_column_named_in(value, None, Some(name), scope)?;
            scope.check_transient(values.len(), values.allocated_bytes(), "assigned column values")
                .map_err(pyerr)?;
            Ok(values)
        })?;
        if this.inner.is_computed(name) && this.inner.window().is_some() {
            this.require_fresh()?;
        }
        // Live mutation accounts for resident storage and takes over the input capacity.
        this.inner.assign_column_with_tf(name, values, this.tf.as_mut(), &mut operation)
            .map_err(pyerr)?;
        this.record_write();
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
                let mut budget = MemoryBudget::host_default();
                let sel = slice_rows(&pf.meta().labels(), slice, &mut budget)?;
                Ok(Py::new(py, pf.derive_rows_in(&view, &sel, &mut budget)?)?.into_any())
            })();
            return out.map_err(|err| err.into_pyerr(py));
        }
        let mut this = slf.try_borrow_mut()?;
        // Row-selecting reads (mask / slice) operate on the logical M view, so a
        // windowed frame's hidden margin is never selectable (a zero-cost borrow
        // when unbounded).
        // boolean mask (Series or numpy)
        let mut budget = MemoryBudget::host_default();
        if let Some(mask) = budget.transient(|scope| {
            bool_mask_key(key, scope, |scope| this.meta().labels().index_in(scope))
        })? {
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
            let positions = mask.positions(false, &mut budget)?;
            drop(mask);
            let selected = this.derive_rows_in(&view, &RowSel::Positions(positions), &mut budget)?;
            return Ok(Py::new(py, selected)?.into_any());
        }
        // column name or directive — materialize + auto-refresh a stale cached
        // directive (O(lookback), not O(n)) on the physical frame, then present the
        // result sliced to the logical M view.
        if let Ok(name) = key.extract::<&str>() {
            let this = &mut *this;
            let series = py.detach(|| this.read_column_object_in(name, &mut budget))?;
            return Ok(series.into_any());
        }
        // list of names / directives — each entry auto-refreshes exactly like the
        // single-name form, so `df[['ma:3']]` and `df['ma:3']` stay consistent.
        if key.is_instance_of::<pyo3::types::PyString>() {
            return Err(crate::errors::key_err(
                "key must be a column name, directive, list, boolean mask, or slice",
            ));
        }
        if let Some(list) = crate::sequence::probe(crate::sequence::string_items_in_budget(
            key, &mut budget, 0, "column labels", |name| name,
        ))? {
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
            let mut budget = MemoryBudget::host_default();
            let rows = df.data_view(&mut budget)?;
            if slf.as_ptr() == other.as_ptr() {
                // `df.append(df)` needs an owned snapshot before taking `self` mutably.
                let rows = rows.into_owned();
                drop(df);
                let mut me = slf.try_borrow_mut()?;
                let me_ref: &mut PyDataFrame = &mut me;
                slf.py().detach(|| me_ref.append_rows_in(&rows, &mut budget))?;
                return Ok(slf);
            }
            // Normal live path: append a distinct frame without cloning it.
            let mut me = slf.try_borrow_mut()?;
            let me_ref: &mut PyDataFrame = &mut me;
            slf.py().detach(|| me_ref.append_rows_in(&rows, &mut budget))?;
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

    /// The one path every append form takes once its rows are built: delegates to
    /// [`LiveFrame::append_rows_with_tf`].
    pub(crate) fn append_rows(&mut self, rows: &DataFrame) -> PyResult<()> {
        self.append_rows_in(rows, &mut MemoryBudget::host_default())
    }

    fn append_rows_in(&mut self, rows: &DataFrame, budget: &mut MemoryBudget) -> PyResult<()> {
        let mutated = self
            .inner
            .append_rows_with_tf(rows, self.tf.as_deref_mut(), budget)
            .map_err(pyerr)?;
        if mutated {
            self.record_write();
        }
        Ok(())
    }

    pub(crate) fn read_column_object_in(
        &mut self,
        name: &str,
        budget: &mut MemoryBudget,
    ) -> PyResult<Py<PySeries>> {
        self.read_column_object_with(name, budget, || {
            let inner = volas_core::Series::from_column(None, Column::f64(Vec::new())).map_err(pyerr)?;
            Python::attach(|py| Py::new(py, PySeries { inner }))
        })
    }

    fn read_column_object_with(
        &mut self,
        name: &str,
        budget: &mut MemoryBudget,
        prepare: impl FnOnce() -> PyResult<Py<PySeries>>,
    ) -> PyResult<Py<PySeries>> {
        let set_series = |holder: &mut Py<PySeries>, inner| {
            Python::attach(|py| holder.borrow_mut(py).inner = inner);
        };
        let format = crate::frame_bounded::format_service_error;
        let (series, changed) = if self.logical_range() == (0, self.inner.height()) {
            self.inner.materialize_series_with(name, budget, prepare, set_series, format)?
        } else {
            self.inner.materialize_refresh_with(name, budget, |live, cached, scope| {
                let inner = live.present_series(cached, scope).map_err(pyerr)?;
                let mut holder = prepare()?;
                set_series(&mut holder, inner);
                Ok(holder)
            }, format)?
        };
        if changed {
            self.record_write();
        }
        Ok(series)
    }

    #[cfg(test)]
    pub(crate) fn cache_new(
        &mut self,
        storage: &str,
        node: &std::sync::Arc<volas_directive::Ast>,
        options: IndicatorOptions,
    ) -> PyResult<CachedColumn> {
        let mut budget = MemoryBudget::host_default();
        let (cached, mutated) = self
            .inner
            .cache_new(storage, node, options, &mut budget)
            .map_err(pyerr)?;
        if mutated {
            self.record_write();
        }
        Ok(cached)
    }

    /// `df[[...]]` (and the constructor's `columns=`): delegates resolution, caching,
    /// refresh, and projection to [`LiveFrame`].
    fn project_with<T>(
        &mut self,
        list: &[String],
        budget: &mut MemoryBudget,
        present: impl FnOnce(PyDataFrame) -> PyResult<T>,
    ) -> PyResult<T> {
        let mut next = self.copy_in(budget)?;
        let (data, credit) = next.project_staged(list, None, budget)?;
        let result = next.derive_new_series_in(data, TfDerivation::Project, credit, budget)?;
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
    ) -> PyResult<(DataFrame, Option<MemoryReservation>)> {
        let (projected, mutated) = budget.transient(|scope| self.inner.project_columns(list, options, scope))
            .map_err(crate::frame_bounded::format_service_error)?;
        let credit = crate::frame_budget::hold_visible_slice(
            &projected, self.logical_range(), self.inner.frame().height(), budget,
        )?;
        if mutated {
            self.record_write();
        }
        Ok((projected, credit))
    }

    /// Bind a directive against a pure data-column tabular [`DataFrame`].
    pub(crate) fn bind_data(
        frame: &DataFrame,
        node: &volas_directive::Ast,
    ) -> PyResult<volas_directive::Ast> {
        volas_directive::bind_dataframe(frame, node).map_err(pyerr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_series_presentation_keeps_new_and_stale_cache_entries_unpublished() {
        use pyo3::exceptions::PyMemoryError;

        crate::entry_budget::initialize();
        Python::attach(|py| {
            let base = DataFrame::new(
                vec!["close".into()],
                vec![Column::f64(vec![2., 4., 8., 16.])],
                None,
            ).unwrap();
            let mut frame = PyDataFrame::plain(base).unwrap();
            let mut budget = MemoryBudget::host_default();
            let cached = "ema:2";
            let refuse = || Err(PyMemoryError::new_err("refused result"));
            let identity = frame.inner.frame().columns()[0].storage_identity();

            let error = frame.read_column_object_with(cached, &mut budget, refuse).err().unwrap();
            assert!(error.is_instance_of::<PyMemoryError>(py));
            assert_eq!(frame.revision(), 0);
            assert!(!frame.inner.frame().has_column(cached));
            assert_eq!(budget.committed(), 0);
            assert_eq!(frame.inner.frame().columns()[0].storage_identity(), identity);

            let series = frame.read_column_object_in(cached, &mut budget).unwrap();
            let prior = series.borrow(py).inner.data().as_f64().unwrap()[3];
            assert!((prior - 115.0 / 9.0).abs() < 1e-12);
            let rows = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![32.])], None).unwrap();
            frame.append_rows_in(&rows, &mut budget).unwrap();
            let revision = frame.revision();
            let used = budget.committed();
            let retained = volas_core::DataFrame::allocated_storage_bytes_in_budget(
            frame.inner.frame().columns(), Some(frame.inner.frame().index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap();
            let before = frame.inner.frame().column(cached).unwrap().storage_identity();
            let error = frame.read_column_object_with(cached, &mut budget, refuse).err().unwrap();
            assert!(error.is_instance_of::<PyMemoryError>(py));
            assert_eq!(frame.revision(), revision);
            assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            frame.inner.frame().columns(), Some(frame.inner.frame().index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), retained);
            assert_eq!(budget.committed(), used);
            assert_eq!(frame.inner.frame().column(cached).unwrap().storage_identity(), before);
            assert!(frame.require_fresh().is_err());
            let series = frame.read_column_object_in(cached, &mut budget).unwrap();
            let last = series.borrow(py).inner.data().as_f64().unwrap()[4];
            assert!((last - 691.0 / 27.0).abs() < 1e-12);
        });
    }

    #[test]
    fn a_series_retained_when_presentation_fails_keeps_the_prepared_values() {
        let data = DataFrame::new(
            vec!["close".into()], vec![Column::f64(vec![2., 4., 8., 16.])], None,
        ).unwrap();
        let rows = DataFrame::new(
            vec!["close".into()], vec![Column::f64(vec![32.])], None,
        ).unwrap();
        let mut frame = PyDataFrame::plain(data).unwrap();
        let mut budget = MemoryBudget::host_default();
        let name = "ma:2";
        crate::entry_budget::initialize();
        Python::attach(|_| frame.read_column_object_in(name, &mut budget)).unwrap();
        frame.append_rows_in(&rows, &mut budget).unwrap();
        let revision = frame.revision();
        let committed = budget.committed();
        let mut retained = None;
        crate::entry_budget::initialize();
        Python::attach(|_| {
            let error = frame.inner.materialize_refresh_with(name, &mut budget, |live, cached, scope| {
                let inner = live.present_series(cached, scope).map_err(pyerr)?;
                retained = Some(PySeries { inner });
                Err::<(), _>(pyo3::exceptions::PyMemoryError::new_err("presentation refused"))
            }, crate::frame_bounded::format_service_error);
            assert!(error.is_err());
        });
        assert_eq!(frame.revision(), revision);
        assert_eq!(budget.committed(), committed);
        assert!(frame.require_fresh().is_err());
        assert_eq!(retained.as_ref().unwrap().inner.data().get_f64(4), 24.0);

        let replacement = DataFrame::new(
            vec!["close".into()], vec![Column::f64(vec![64.])], None,
        ).unwrap();
        frame.append_rows_in(&replacement, &mut budget).unwrap();
        frame.refresh_computed(None).unwrap();
        assert_eq!(frame.inner.frame().column(name).unwrap().get_f64(5), 48.0);
        assert_eq!(retained.unwrap().inner.data().get_f64(4), 24.0);
    }

    #[test]
    fn list_result_object_refusal_preserves_cache_revision_and_debit() {
        use pyo3::exceptions::PyMemoryError;

        crate::entry_budget::initialize();
        Python::attach(|py| {
            let data = DataFrame::new(
                vec!["close".into()], vec![Column::f64(vec![2.0, 4.0, 8.0, 16.0])], None,
            ).unwrap();
            let mut frame = PyDataFrame::plain(data).unwrap();
            let mut budget = MemoryBudget::host_default();
            let names = ["ema:2".to_owned()];
            let refuse = |_: PyDataFrame| Err::<Py<PyDataFrame>, _>(PyMemoryError::new_err("refused result"));
            for (row, want) in [(3, 115.0 / 9.0), (4, 691.0 / 27.0)] {
                let before = frame.inner.try_clone(&mut budget).unwrap();
                let revision = frame.revision();
                let committed = budget.committed();
                let error = frame.project_with(&names, &mut budget, refuse).unwrap_err();
                assert!(error.is_instance_of::<PyMemoryError>(py));
                assert_eq!(frame.revision(), revision);
                assert_eq!(budget.committed(), committed);
                assert!(frame.inner.frame().equals(before.frame()));

                let projected = frame.project_with(&names, &mut budget, |result| Py::new(py, result)).unwrap();
                let projected = projected.borrow(py);
                let got = projected.inner.frame().column("ema:2").unwrap().get_f64(row);
                assert!((got - want).abs() < 1e-12);
                if row == 3 {
                    let rows = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![32.0])], None).unwrap();
                    frame.append_rows_in(&rows, &mut budget).unwrap();
                }
            }
        });
    }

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
                &mut MemoryBudget::host_default(),
            )
            .unwrap();
            let mut source =
                PyDataFrame::from_parts(LiveFrame::new(inner).unwrap(), Some(Box::new(tf)));
            let names = ["ema:2", "close>0"];
            source.project_with(&names.map(str::to_owned), &mut MemoryBudget::host_default(), Ok).unwrap();
            source
                .append_rows(&bars(
                    (0..FINE_ROWS as i64).map(|i| (900 + i) * SECOND).collect(),
                ))
                .unwrap();
            let inner = source
                .inner
                .try_clone(&mut MemoryBudget::host_default())
                .unwrap();
            let before = inner.continuation(&mut MemoryBudget::host_default()).unwrap();
            assert_eq!(
                before
                    .computed
                    .iter()
                    .map(|col| col.valid_rows)
                    .collect::<Vec<_>>(),
                [3, 3]
            );

            let mut control = source.copy().unwrap();
            control.project_with(&names.map(str::to_owned), &mut MemoryBudget::host_default(), Ok).unwrap();
            assert!(control
                .inner
                .continuation(&mut MemoryBudget::host_default())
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
                assert_eq!(after.inner.continuation(&mut MemoryBudget::host_default()).unwrap(), before);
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
    fn hidden_history_cast_memory_error_keeps_its_message_and_retries() {
        use pyo3::exceptions::PyMemoryError;
        use pyo3::types::PyString;
        use std::mem::{align_of, size_of};

        crate::entry_budget::initialize();
        Python::attach(|py| {
            const HIDDEN: usize = 131;
            let data = DataFrame::new(
                vec!["close".into()], vec![Column::f64(vec![1.0; HIDDEN + 2])], None,
            ).unwrap();
            let window = volas_directive::live::WindowState::new(2, HIDDEN).unwrap();
            let live = LiveFrame::with_window(data, window).unwrap();
            let frame = Py::new(py, PyDataFrame::from_parts(live, None)).unwrap();
            let frame = frame.bind(py);
            let values = crate::numpy_array::from_vec(py, vec![2.0f32, 3.0]).unwrap();
            let key = PyString::new(py, "close");
            let (result, fired) = crate::entry_budget::refuse_next_layout(
                HIDDEN * size_of::<f32>(), align_of::<f32>(),
                || PyDataFrame::__setitem__(frame, key.as_any(), values.as_any()),
            );
            assert!(fired);
            let error = result.unwrap_err();
            assert!(error.is_instance_of::<PyMemoryError>(py));
            assert!(!error.to_string().contains("cannot hold exactly"), "{error}");
            assert!(error.to_string().contains("lossless cast bytes"), "{error}");
            assert_eq!(frame.borrow().revision(), 0);
            PyDataFrame::__setitem__(frame, key.as_any(), values.as_any()).unwrap();
            let frame = frame.borrow();
            let volas_core::ColumnView::F32(values, _) = frame.inner.frame().column("close").unwrap().view() else {
                panic!("expected float32 close values");
            };
            assert!(values[..HIDDEN].iter().all(|&value| value == 1.0));
            assert_eq!(&values[HIDDEN..], &[2.0, 3.0]);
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
            let node = std::sync::Arc::new((*volas_directive::parse("1").unwrap()).clone());
            let cached = df
                .cache_new("1", &node, IndicatorOptions::default())
                .unwrap();
            assert!(matches!(cached, CachedColumn::Detached(ref name, _) if name == "1"));
            assert_eq!(df.inner.frame().names(), &["close", "1.0"]);
        });
    }
}
