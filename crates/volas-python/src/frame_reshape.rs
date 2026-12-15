//! `DataFrame` structural / row-reshaping ops (head/tail, sort, drop, rename,
//! set_index, astype, dedup, nlargest, resample).

use std::collections::HashMap;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use volas_core::index::RowStride;
use volas_core::{
    reserve_rows, Column, ColumnView, DataFrame, DuplicateKeep, MemoryBudget, Series,
};
use volas_directive::live::{Derivation, TfDerivation};
use volas_time::Cumulator;

use crate::coerce::parse_cast_target;
use crate::convert::head_tail_window;
use crate::scalar::LabelError;
use crate::errors::pyerr;
use crate::frame::{Fresh, PyDataFrame};
use crate::frame_derive::RowSel;
use crate::scalar::parse_label;
use crate::series::PySeries;
use crate::timeframe::{build_agg_spec_for, record_unique_column_key, resolve_time_frame};

#[pymethods]
impl PyDataFrame {

    /// First `n` rows (pandas `head` = `iloc[:n]`, so a negative `n` drops the
    /// last `-n` rows — Python slicing semantics).
    #[pyo3(signature = (n = 5))]
    pub(crate) fn head(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let (a, b) = head_tail_window(n, view.rows(), true);
        self.derive_rows(&view, &RowSel::range(a, b))
    }

    /// Last `n` rows (pandas `tail` = `iloc[-n:]`, so a negative `n` drops the
    /// first `-n` rows — Python slicing semantics).
    #[pyo3(signature = (n = 5))]
    pub(crate) fn tail(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let (a, b) = head_tail_window(n, view.rows(), false);
        self.derive_rows(&view, &RowSel::range(a, b))
    }
    /// The `n` rows with the largest values in `column` (pandas `nlargest`).
    pub(crate) fn nlargest(
        &self,
        py: Python<'_>,
        #[pyo3(from_py_with = crate::convert::extract_count)] n: crate::convert::PyCount,
        column: &str,
    ) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let n = n.into_non_negative("n")?;
        py.detach(|| self.extreme_rows(&view, n, column, false))
    }
    /// The `n` rows with the smallest values in `column` (pandas `nsmallest`).
    pub(crate) fn nsmallest(
        &self,
        py: Python<'_>,
        #[pyo3(from_py_with = crate::convert::extract_count)] n: crate::convert::PyCount,
        column: &str,
    ) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let n = n.into_non_negative("n")?;
        py.detach(|| self.extreme_rows(&view, n, column, true))
    }
    /// Drop later duplicate ROWS, keeping the first (pandas
    /// `drop_duplicates(keep='first')`, over all columns).
    #[pyo3(signature = (keep = "first"))]
    pub(crate) fn drop_duplicates(&self, py: Python<'_>, keep: &str) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let dup_keep = crate::convert::parse_duplicate_keep(keep)?;
        py.detach(|| {
            let mut budget = MemoryBudget::host_default();
            let df = view.frame_in(&mut budget)?;
            if df.width() == 0 {
                let i = match dup_keep {
                    DuplicateKeep::Last => df.height().saturating_sub(1),
                    DuplicateKeep::First => 0,
                    DuplicateKeep::None => unreachable!("parse_duplicate_keep only returns First or Last"),
                };
                return self.derive_rows_in(&view, &RowSel::range(i, (i + 1).min(df.height())), &mut budget);
            }
            let dup = df.row_duplicated(None, dup_keep, &mut budget).map_err(pyerr)?;
            let ColumnView::Bool(flags, _) = dup.view() else {
                unreachable!("row_duplicated returns a bool column"); // LCOV_EXCL_LINE
            };
            let kept = flags.iter().filter(|&&d| !d).count();
            let mut positions = reserve_rows(kept, "unique row positions").map_err(pyerr)?;
            positions.extend((0..df.height()).filter(|&i| !flags[i]));
            self.derive_rows_in(&view, &RowSel::Positions(positions), &mut budget)
        })
    }
    /// True per row for a later duplicate of an earlier row (pandas `duplicated`).
    #[pyo3(signature = (keep = "first"))]
    pub(crate) fn duplicated(&self, py: Python<'_>, keep: &str) -> PyResult<PySeries> {
        let view = self.read()?;
        let dup_keep = crate::convert::parse_duplicate_keep(keep)?;
        py.detach(|| {
            let mut budget = MemoryBudget::host_default();
            let df = view.frame_in(&mut budget)?;
            let dup = df.row_duplicated(None, dup_keep, &mut budget).map_err(pyerr)?;
            Ok(PySeries {
                inner: Series::new(None, dup, Arc::clone(df.index())).map_err(pyerr)?,
            })
        })
    }
    /// The mode of each column as a one-row frame, choosing the smallest value
    /// among tied modes.
    pub(crate) fn mode(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        py.detach(|| {
            let mut budget = MemoryBudget::host_default();
            let df = view.frame_in(&mut budget)?;
            Self::mode_frame_in_budget(&df, &mut budget)
        })
    }
    /// Counts of unique values (pandas `df.value_counts()`); volas has no
    /// MultiIndex, so only a single-column frame is supported — call it on the
    /// column (`df[col].value_counts()`) otherwise.
    pub(crate) fn value_counts(&self, py: Python<'_>) -> PyResult<PySeries> {
        let df = self.data_view(&mut MemoryBudget::host_default())?;
        if df.width() != 1 {
            return Err(crate::errors::type_err(
                "DataFrame.value_counts needs a single column (volas has no MultiIndex); \
                 use df[col].value_counts()",
            ));
        }
        let s = PySeries { inner: df.series_at(0) };
        s.value_counts(py, false, true, false, true)
    }

    /// Sort rows by index label (pandas `sort_index`).
    #[pyo3(signature = (ascending = true))]
    pub(crate) fn sort_index(&self, py: Python<'_>, ascending: bool) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        py.detach(|| {
            let mut budget = MemoryBudget::host_default();
            let df = view.frame_in(&mut budget)?;
            if let Some((_, step, len)) = df.index().range_parameters() {
                let rows = if len <= 1 || (step > 0) == ascending {
                    RowSel::range(0, len)
                } else {
                    RowSel::Stride(RowStride::new(len - 1, len, -1))
                };
                return self.derive_rows_in(&view, &rows, &mut budget);
            }
            let perm = df.index().argsort(ascending).map_err(pyerr)?;
            self.derive_rows_in(&view, &RowSel::Positions(perm), &mut budget)
        })
    }

    /// Move the row index into an `'index'` column and restore a RangeIndex
    /// (pandas `reset_index`); `drop=True` discards the old index.
    #[pyo3(signature = (drop = false))]
    pub(crate) fn reset_index(&self, drop: bool) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let mut budget = MemoryBudget::host_default();
        let inner = budget.transient(|scope| {
            let base = view.derive_data_in(Derivation::NewSeries, scope)?.into_frame();
            let label = (!drop).then(|| base.index().name().unwrap_or("index"));
            base.reset_index_in_budget(label, scope).map_err(pyerr)
        })?;
        self.derive_new_series_in(inner, TfDerivation::Relabel, None, &mut budget)
    }

    /// Drop rows by index label (`axis=0`) or columns by name (`axis=1`) —
    /// returns a new DataFrame. Row labels are parsed against the index kind.
    /// A retained cached directive whose input column is removed becomes plain data.
    #[pyo3(signature = (labels, axis = 0, errors = "raise"))]
    pub(crate) fn drop<'py>(
        slf: &Bound<'py, Self>,
        labels: &Bound<'py, PyAny>,
        #[pyo3(from_py_with = crate::convert::extract_integer)] axis: i64,
        errors: &str,
    ) -> PyResult<PyDataFrame> {
        let ignore_missing = match errors {
            "raise" => false,
            "ignore" => true,
            other => {
                return Err(crate::errors::val_err(format!(
                    "drop: errors must be 'raise' or 'ignore', got {other:?}"
                )))
            }
        };
        if !matches!(axis, 0 | 1) {
            return Err(crate::errors::val_err(format!(
                "No axis named {axis} for object type DataFrame"
            )));
        }
        let py = slf.py();
        let pf = slf.try_borrow()?;
        let out: Result<PyDataFrame, crate::array_like::DeferredError<'py>> = (|| {
            let pf = pf;
            // Each label is converted as it is read — a name, or the row it labels — so no
            // Python object is kept per label.
            if axis == 1 {
                let df = &pf.inner;
                // a column may be named by exact label or any equivalent directive spelling
                let labels = crate::sequence::argument_strings(labels, "labels", "labels")?;
                let mut drop_names = Vec::with_capacity(labels.len());
                for n in labels {
                    match pf.live_column_position(&n) {
                        Ok(pos) => drop_names.push(df.frame().names()[pos].clone()),
                        Err(_) if ignore_missing => {}
                        Err(_) => return Err(crate::errors::key_err(format!("[{n:?}] not found in axis")).into()),
                    }
                }
                if !drop_names.iter().any(|name| df.is_computed(name)) {
                    pf.require_fresh()?;
                }
                let mut budget = MemoryBudget::host_default();
                let mut next_inner = pf.inner.try_clone(&mut budget).map_err(pyerr)?;
                // Refresh retained caches before removing their inputs. The result owns
                // those refreshes, and the dropped caches never have to run.
                for stale in df.stale_computed_names() {
                    if !drop_names.iter().any(|name| name == stale) {
                        let (_, result) =
                            next_inner.refresh_cached_reporting(Some(stale), &mut budget);
                        result.map_err(pyerr)?;
                    }
                }
                let drop_refs: Vec<&str> = drop_names.iter().map(String::as_str).collect();
                next_inner = next_inner.drop_columns(&drop_refs, &mut budget).map_err(pyerr)?;
                let next = PyDataFrame::from_parts(next_inner, None);
                let inner = next.read()?.derive_data_in(Derivation::Continue, &mut budget)?;
                return Ok(Self::derive_frame_in(
                    inner,
                    Derivation::Continue,
                    pf.tf.as_deref(),
                    TfDerivation::Project,
                    &mut budget,
                )?);
            }
            let view = pf.read()?;
            let labels_view = pf.meta().labels();
            let height = view.rows();
            let mut budget = MemoryBudget::host_default();
            let selection = budget.transient(|scope| -> Result<RowSel, crate::array_like::DeferredError<'py>> {
                // Resolve only visible labels. Hidden rows cannot satisfy the drop.
                let mut pending = None;
                let row = |label: Bound<'py, PyAny>| -> PyResult<std::ops::ControlFlow<(), Option<usize>>> {
                    let position = match parse_label(&label, labels_view.physical_index()) {
                        Ok(target) => labels_view.position(&target),
                        Err(LabelError::Missing(_)) if ignore_missing => None,
                        Err(LabelError::Missing(err)) => {
                            pending = Some(err);
                            return Ok(std::ops::ControlFlow::Break(()));
                        }
                        Err(LabelError::Conversion(err)) => return Err(err),
                    };
                    match position {
                        None if !ignore_missing => Err(crate::errors::key_err("label not found in axis")),
                        position => Ok(std::ops::ControlFlow::Continue(position)),
                    }
                };
                let mut dropped = crate::sequence::argument_with_in(labels, "labels", "labels", scope, row)?;
                if let Some(err) = pending {
                    return Err(err);
                }
                dropped.sort_unstable();
                dropped.dedup();
                let remaining = height - dropped.len();
                if remaining == 0 {
                    return Ok(RowSel::Positions(Vec::new()));
                }
                let mut first = 0;
                let mut end = height;
                let mut middle = dropped.as_slice();
                while let [i, rest @ ..] = middle {
                    if *i != first { break; }
                    first += 1;
                    middle = rest;
                }
                while let [rest @ .., i] = middle {
                    if *i + 1 != end { break; }
                    end -= 1;
                    middle = rest;
                }
                if middle.is_empty() {
                    return Ok(RowSel::range(first, end));
                }
                let position_bytes = (remaining as u128 + dropped.capacity() as u128) * size_of::<usize>() as u128;
                scope.check_transient(remaining, position_bytes, "remaining row positions").map_err(pyerr)?;
                let mut positions = reserve_rows(remaining, "remaining row positions").map_err(pyerr)?;
                for &i in middle {
                    positions.extend(first..i);
                    first = i + 1;
                }
                positions.extend(first..end);
                Ok(RowSel::Positions(positions))
            })?;
            Ok(pf.derive_rows_in(&view, &selection, &mut budget)?)
        })();
        out.map_err(|err| err.into_pyerr(py))
    }

    /// Resample to a coarser timeframe (OHLCV cumulation / down-sampling),
    /// returning a **tf-aware** DataFrame you can keep ``append``-ing finer bars
    /// into (the forming period is the live last row).
    ///
    /// Requires a DatetimeIndex. Each data column is aggregated with a sensible
    /// default (open=first, high=max, low=min, close=last, volume=sum); override
    /// per column via ``cumulators``. A cached directive column is not carried (it
    /// is computed over the coarse bars when requested there). If the source already has a ``time_frame``,
    /// the target must be a whole multiple of it (e.g. 5m→15m, not 5m→7m, and not
    /// a week/3-day into a month). The same target requires identical effective
    /// cumulators: it copies the data columns and keeps the open fine bars;
    /// different cumulators raise before any change.
    ///
    /// Args:
    ///     time_frame (str | TimeFrame): the target bucket, e.g. ``'1d'``,
    ///         ``'15m'``, ``'1w'``.
    ///     cumulators (dict[str, str], optional): per-column aggregator
    ///         overrides, e.g. ``{'volume': 'sum', 'close': 'last'}``.
    ///
    /// Usage::
    ///
    ///     daily = df.cumulate('1d')          # a tf-aware 1d frame
    ///     daily.append(intraday_bar)         # folds into the forming day
    ///
    /// Returns:
    ///     DataFrame: the resampled, tf-aware frame.
    #[pyo3(
        signature = (time_frame, cumulators = None, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"),
        text_signature = "($self, time_frame, cumulators=None, *, skipna=True, min_count=1, nan_policy='propagate')"
    )]
    pub(crate) fn cumulate(
        &self,
        py: Python<'_>,
        time_frame: &Bound<'_, PyAny>,
        cumulators: Option<&Bound<'_, PyDict>>,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<PyDataFrame> {
        let options = crate::reduction::options(skipna, min_count, nan_policy)?;
        let target = resolve_time_frame(time_frame)?;
        let view = self.read()?;
        if let Some(tfs) = &self.tf {
            if !tfs.time_frame().can_coarsen(target) {
                return Err(crate::errors::val_err(format!(
                    "cannot cumulate {} -> {}: the target is not a whole multiple of the source frame",
                    tfs.time_frame().label(),
                    target.label()
                )));
            }
        }
        // The data columns only, starting a new series: a cached directive column is not
        // data of the coarse frame — requested there, it is computed over the coarse bars.
        let mut budget = MemoryBudget::host_default();
        let base = budget.transient(|scope| view.derive_data_in(Derivation::NewSeries, scope))?.into_frame();
        let spec = build_agg_spec_for(cumulators, view.physical().frame(), |n| view.physical().is_computed(n))?
            .with_reduction_options(options);
        if let Some(tfs) = &self.tf {
            if tfs.time_frame() == target {
                if !tfs.same_cumulators(&spec, base.names()) {
                    return Err(crate::errors::val_err(
                        "cannot cumulate to the same time frame with different cumulators",
                    ));
                }
                let credit = crate::frame_budget::hold_visible_slice(
                    &base, view.range(), view.physical().height(), &mut budget,
                )?;
                return self.derive_new_series_in(base, TfDerivation::Keep, credit, &mut budget);
            }
        }
        let (frame, tf) = py.detach(|| {
            let cum = Cumulator::from_frame_in_budget(&base, target, spec, &mut budget).map_err(pyerr)?;
            drop(base);
            let (frame, forming) = cum.into_parts(&mut budget).map_err(pyerr)?;
            let forming = forming.ok_or_else(|| crate::errors::runtime_err(
                "a cumulator constructed from a frame must carry its forming state",
            ))?;
            Ok::<_, PyErr>((frame, Box::new(forming)))
        })?;
        self.derive_new_series_in(
            frame,
            TfDerivation::Replace(tf),
            None,
            &mut budget,
        )
    }

    /// Rename columns (pandas `rename(columns={old: new})`), returning a new
    /// frame.
    #[pyo3(signature = (columns))]
    pub(crate) fn rename(&self, columns: &Bound<'_, PyDict>) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let base = view.derive_data(Derivation::NewSeries)?.into_frame();
        let items = crate::sequence::dict_items(columns);
        let mut mapping = HashMap::with_capacity(items.len());
        let mut sources: volas_core::SeededHashMap<usize, String> =
            volas_core::SeededHashMap::with_capacity_and_hasher(items.len(), Default::default());
        for entry in items {
            let (k, v) = entry?;
            let from = k.extract::<String>()?;
            let to = v.extract::<String>()?;
            if let Ok(pos) = Self::column_position(&base, &from) {
                let actual = base.names()[pos].as_str();
                record_unique_column_key(&mut sources, pos, from, actual, "rename")?;
                mapping.insert(actual.to_string(), to);
            }
        }
        // a rename must not collide two columns onto one name (duplicate
        // column names violate the unique-name contract) — fail-loud. A rename is a
        // new series of the data columns: the cached ones are not carried.
        let result: Vec<String> = base
            .names()
            .iter()
            .map(|n| mapping.get(n).cloned().unwrap_or_else(|| n.clone()))
            .collect();
        let mut seen = volas_core::SeededHashSet::with_capacity_and_hasher(result.len(), Default::default());
        for n in &result {
            if !seen.insert(n) {
                return Err(crate::errors::val_err(format!(
                    "rename would produce duplicate column {n:?}"
                )));
            }
        }
        volas_directive::live::namespace::validate_data_names(result.iter().map(String::as_str)).map_err(pyerr)?;
        let inner = base.rename(&mapping).map_err(pyerr)?;
        self.derive_new_series(inner, TfDerivation::Rename(&mapping))
    }

    /// Move a column into the row index (pandas `set_index(col)`), returning a
    /// new frame. A datetime / int / string column becomes the matching index.
    #[pyo3(signature = (keys))]
    pub(crate) fn set_index(&self, keys: &str) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let mut budget = MemoryBudget::host_default();
        let inner = budget.transient(|scope| {
            let base = view.derive_data_in(Derivation::NewSeries, scope)?.into_frame();
            let pos = Self::column_position(&base, keys)?;
            let name = base.names()[pos].clone();
            let labels = &base.columns()[pos];
            let index = volas_core::Index::from_column_tz_in_budget(labels, volas_core::Tz::Naive, scope)
                .map_err(pyerr)?.with_name(Some(name));
            let names = base.names().iter().enumerate()
                .filter(|(j, _)| *j != pos).map(|(_, name)| name.clone()).collect();
            let columns = base.columns().iter().enumerate()
                .filter(|(j, _)| *j != pos).map(|(_, col)| col.clone()).collect();
            DataFrame::new(names, columns, Some(index)).map_err(pyerr)
        })?;
        self.derive_new_series_in(inner, TfDerivation::Relabel, None, &mut budget)
    }

    /// Cast columns to new dtypes (pandas `astype({col: dtype})`), returning a
    /// new frame — a new series: its data columns only, a cached directive being
    /// recomputed from the cast columns when it is asked for again.
    pub(crate) fn astype(&self, dtypes: &Bound<'_, PyDict>) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let mut budget = MemoryBudget::host_default();
        let inner = budget.transient(|scope| {
            let base = view.derive_data_in(Derivation::NewSeries, scope)?.into_frame();
            let items = crate::sequence::dict_items(dtypes);
            let mut targets = Vec::with_capacity(items.len());
            let mut seen: volas_core::SeededHashMap<usize, String> =
                volas_core::SeededHashMap::with_capacity_and_hasher(items.len(), Default::default());
            for entry in items {
                let (k, v) = entry?;
                let name = k.extract::<String>()?;
                let dt = v.extract::<String>()?;
                let pos = Self::column_position(&base, &name)?;
                let actual = base.names()[pos].as_str();
                record_unique_column_key(&mut seen, pos, name, actual, "astype")?;
                targets.push((pos, parse_cast_target(&dt)?));
            }
            base.cast_columns(&targets, scope).map_err(pyerr)
        })?;
        self.derive_new_series_in(inner, TfDerivation::Relabel, None, &mut budget)
    }
}

impl PyDataFrame {
    pub(crate) fn mode_frame_in_budget(df: &DataFrame, budget: &mut MemoryBudget) -> PyResult<PyDataFrame> {
        let mut cache: volas_core::SeededHashMap<volas_core::ColumnIdentity, Option<Column>> = Default::default();
        let mut winners = Vec::with_capacity(df.width());
        let mut any_present = false;
        for col in df.columns() {
            let id = col.storage_identity();
            let winner = match cache.get(&id) {
                Some(cached) => cached.clone(),
                None => {
                    let mut col_scope = budget.scope();
                    let modes = col.mode(true, &mut col_scope).map_err(pyerr)?;
                    let first = if modes.is_empty() {
                        None
                    } else {
                        Some(modes.take(&[0]).map_err(pyerr)?)
                    };
                    drop(modes);
                    let retained = first.as_ref().map_or(0, Column::storage_bytes);
                    col_scope
                        .commit_net(usize::from(first.is_some()), retained, "mode winner")
                        .map_err(pyerr)?;
                    cache.insert(id, first.clone());
                    first
                }
            };
            any_present |= winner.is_some();
            winners.push(winner);
        }
        if !any_present {
            return PyDataFrame::plain(
                DataFrame::new(
                    df.names().to_vec(),
                    df.columns().iter().map(|c| c.take(&[])).collect::<Result<Vec<_>, _>>().map_err(pyerr)?,
                    None,
                )
                .map_err(pyerr)?,
            );
        }
        let mut cols = Vec::with_capacity(df.width());
        for (col, winner) in df.columns().iter().zip(winners) {
            cols.push(match winner {
                Some(c) => c,
                None => Column::na_of(col.dtype(), 1).map_err(pyerr)?,
            });
        }
        PyDataFrame::plain(
            DataFrame::new(df.names().to_vec(), cols, None).map_err(pyerr)?,
        )
    }

    /// The `n` extreme rows by `column` (ascending for nsmallest).
    fn extreme_rows(&self, df: &Fresh<'_>, n: usize, column: &str, ascending: bool) -> PyResult<PyDataFrame> {
        let mut budget = MemoryBudget::host_default();
        let visible = df.frame_in(&mut budget)?;
        let pos = Self::column_position(&visible, column)?;
        let order = visible.columns()[pos].top_positions(n, ascending).map_err(pyerr)?;
        self.derive_rows_in(df, &RowSel::Positions(order), &mut budget)
    }
}

#[cfg(test)]
mod mode_budget_tests {
    use super::*;

    #[test]
    fn mode_releases_discarded_per_column_modes_across_columns() {
        crate::entry_budget::initialize();
        Python::attach(|_py| {
            let rows = 1024;
            let width = 8;
            let names: Vec<String> = (0..width).map(|c| format!("c{c}")).collect();
            let cols: Vec<Column> = (0..width)
                .map(|c| {
                    Column::f64(
                        (0..rows)
                            .map(|r| (c * rows + r) as f64)
                            .collect(),
                    )
                })
                .collect();
            let df = DataFrame::new(names, cols, None).unwrap();

            let mut single_budget = MemoryBudget::host_default();
            let one_modes = df.columns()[0].mode(true, &mut single_budget).unwrap();
            let one_col_bytes = one_modes.storage_bytes();
            assert_eq!(one_modes.len(), rows);
            assert!(one_col_bytes >= (rows * std::mem::size_of::<f64>()) as u128);

            // With per-column transient release, committed() after 8 columns must stay
            // far below the sum of 8 discarded full `modes` columns.
            let mut wide_budget = MemoryBudget::host_default();
            let out = PyDataFrame::mode_frame_in_budget(&df, &mut wide_budget).unwrap();
            assert_eq!(out.inner.height(), 1);
            assert!(
                wide_budget.committed() < one_col_bytes,
                "PyDataFrame::mode leaked discarded per-column modes into shared budget: committed={}, single_col={}",
                wide_budget.committed(),
                one_col_bytes,
            );
        });
    }
}
