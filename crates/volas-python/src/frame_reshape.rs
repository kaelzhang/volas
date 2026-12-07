//! `DataFrame` structural / row-reshaping ops (head/tail, sort, drop, rename,
//! set_index, astype, dedup, nlargest, resample).

use std::collections::HashMap;
use std::sync::Arc;

use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use volas_core::index::RowStride;
use volas_core::{reserve_rows, Column, DataFrame, Derivation, Series};
use volas_time::Cumulator;

use crate::timeframe::{build_agg_spec_for, resolve_time_frame};
#[allow(unused_imports)]
use crate::*;

#[pymethods]
impl PyDataFrame {

    /// First `n` rows (pandas `head` = `iloc[:n]`, so a negative `n` drops the
    /// last `-n` rows — Python slicing semantics).
    #[pyo3(signature = (n = 5))]
    pub(crate) fn head(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let (a, b) = head_tail_window(n, view.height(), true);
        self.derive_rows(&view, &RowSel::range(a, b))
    }

    /// Last `n` rows (pandas `tail` = `iloc[-n:]`, so a negative `n` drops the
    /// first `-n` rows — Python slicing semantics).
    #[pyo3(signature = (n = 5))]
    pub(crate) fn tail(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let (a, b) = head_tail_window(n, view.height(), false);
        self.derive_rows(&view, &RowSel::range(a, b))
    }
    /// The `n` rows with the largest values in `column` (pandas `nlargest`).
    pub(crate) fn nlargest(
        &self,
        #[pyo3(from_py_with = crate::convert::extract_integer)] n: i64,
        column: &str,
    ) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let n = non_negative("n", n)?;
        self.extreme_rows(&view, n, column, false)
    }
    /// The `n` rows with the smallest values in `column` (pandas `nsmallest`).
    pub(crate) fn nsmallest(
        &self,
        #[pyo3(from_py_with = crate::convert::extract_integer)] n: i64,
        column: &str,
    ) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let n = non_negative("n", n)?;
        self.extreme_rows(&view, n, column, true)
    }
    /// Drop later duplicate ROWS, keeping the first (pandas
    /// `drop_duplicates(keep='first')`, over all columns).
    #[pyo3(signature = (keep = "first"))]
    pub(crate) fn drop_duplicates(&self, keep: &str) -> PyResult<PyDataFrame> {
        let df = self.read()?;
        let last = keep_last(keep)?;
        if df.width() == 0 {
            let i = if last { df.height().saturating_sub(1) } else { 0 };
            return self.derive_rows(&df, &RowSel::range(i, (i + 1).min(df.height())));
        }
        let dup = Self::row_duplicated(&df, last)?;
        let positions: Vec<usize> = (0..df.height()).filter(|&i| !dup[i]).collect();
        self.derive_rows(&df, &RowSel::Positions(positions))
    }
    /// True per row for a later duplicate of an earlier row (pandas `duplicated`).
    #[pyo3(signature = (keep = "first"))]
    pub(crate) fn duplicated(&self, keep: &str) -> PyResult<PySeries> {
        let df = self.read()?;
        let dup = Self::row_duplicated(&df, keep_last(keep)?)?;
        Ok(PySeries {
            inner: Series::new(None, Column::bool(dup), Arc::clone(df.index())).map_err(pyerr)?,
        })
    }
    /// The mode of each column as a one-row frame, choosing the smallest value
    /// among tied modes.
    pub(crate) fn mode(&self) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let df = view.as_ref();
        let mut cache: volas_core::SeededHashMap<volas_core::ColumnIdentity, Option<usize>> = Default::default();
        let mut winners = Vec::with_capacity(df.width());
        let mut any_present = false;
        for col in df.columns() {
            let id = col.storage_identity();
            let pos = match cache.get(&id) {
                Some(&cached) => cached,
                None => {
                    let found = crate::series_reshape::first_mode_row(col)?;
                    cache.insert(id, found);
                    found
                }
            };
            any_present |= pos.is_some();
            winners.push(pos);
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
        let mut mat = volas_core::MaterializationPlan::new("mode frame bytes", 1);
        let first_slot = mat.next_slot();
        for (col, &pos) in df.columns().iter().zip(&winners) {
            let kind = match pos {
                Some(i) => col.gather_buffer_kind(std::iter::once(i), 0, 0).map_err(pyerr)?,
                None => Column::na_buffer_kind(col.dtype(), 1),
            };
            mat.push(kind, volas_core::SharingMode::Owned, volas_core::Lifetime::Persistent);
        }
        let mut budget = volas_core::MemoryBudget::host_default();
        let mut admitted = mat.admit(&mut budget).map_err(pyerr)?;
        let mut cols = Vec::with_capacity(df.width());
        for (idx, (col, pos)) in df.columns().iter().zip(winners).enumerate() {
            let slot = first_slot.offset(idx);
            cols.push(match pos {
                Some(i) => col
                    .gather_admitted(std::iter::once(i), 0, 0, &mut admitted, slot)
                    .map_err(pyerr)?,
                None => Column::na_of_admitted(col.dtype(), 1, &mut admitted, slot).map_err(pyerr)?,
            });
        }
        admitted.finish();
        PyDataFrame::plain(
            DataFrame::new(df.names().to_vec(), cols, None).map_err(pyerr)?,
        )
    }
    /// Counts of unique values (pandas `df.value_counts()`); volas has no
    /// MultiIndex, so only a single-column frame is supported — call it on the
    /// column (`df[col].value_counts()`) otherwise.
    pub(crate) fn value_counts(&self) -> PyResult<PySeries> {
        let view = self.read()?;
        let df = view.as_ref();
        if df.width() != 1 {
            return Err(PyTypeError::new_err(
                "DataFrame.value_counts needs a single column (volas has no MultiIndex); \
                 use df[col].value_counts()",
            ));
        }
        let s = PySeries { inner: df.series_at(0) };
        s.value_counts(false, true, false, true)
    }

    /// Sort rows by index label (pandas `sort_index`).
    #[pyo3(signature = (ascending = true))]
    pub(crate) fn sort_index(&self, ascending: bool) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let df = view.as_ref();
        if let Some((_, step, len)) = df.index().range_parameters() {
            let rows = if len <= 1 || (step > 0) == ascending {
                RowSel::range(0, len)
            } else {
                RowSel::Stride(RowStride::new(len - 1, len, -1))
            };
            return self.derive_rows(&view, &rows);
        }
        let perm = df.index().argsort(ascending).map_err(pyerr)?;
        self.derive_rows(&view, &RowSel::Positions(perm))
    }

    /// Move the row index into an `'index'` column and restore a RangeIndex
    /// (pandas `reset_index`); `drop=True` discards the old index.
    #[pyo3(signature = (drop = false))]
    pub(crate) fn reset_index(&self, drop: bool) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        // Restore the index's name as the new column label (pandas parity); an unnamed
        // index falls back to "index". A new series of the data columns.
        let label = (!drop).then(|| view.index().name().unwrap_or("index").to_string());
        let inner = view.reset_index(label.as_deref()).map_err(pyerr)?;
        self.derive_frame(inner, Derivation::NewSeries, TfDerivation::Relabel)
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
                return Err(PyValueError::new_err(format!(
                    "drop: errors must be 'raise' or 'ignore', got {other:?}"
                )))
            }
        };
        if !matches!(axis, 0 | 1) {
            return Err(PyValueError::new_err(format!(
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
                    match Self::column_position(df, &n) {
                        Ok(pos) => drop_names.push(df.names()[pos].clone()),
                        Err(_) if ignore_missing => {}
                        Err(_) => return Err(PyKeyError::new_err(format!("[{n:?}] not found in axis")).into()),
                    }
                }
                if !drop_names.iter().any(|name| df.is_computed(name)) {
                    pf.require_fresh()?;
                }
                let mut next = pf.copy()?;
                // Refresh retained caches before removing their inputs. The result owns
                // those refreshes, and the dropped caches never have to run.
                for stale in df.stale_computed_names() {
                    if !drop_names.iter().any(|name| name == stale) {
                        next.refresh_computed(Some(stale))?;
                    }
                }
                next.inner = next.inner.drop_columns(&drop_names, |directive, retained| {
                    volas_directive::inputs_present(crate::bound_directive(directive), retained)
                }).map_err(pyerr)?;
                let inner = next.read()?.derive_data(Derivation::Continue)?;
                return Ok(pf.derive_frame(inner, Derivation::Continue, TfDerivation::Project)?);
            }
            let view = pf.read()?;
            let df = view.as_ref();
            let index = df.index();
            // every label must exist in the index, else KeyError — unless errors='ignore'.
            let mut pending: Option<crate::array_like::DeferredError<'py>> = None;
            let row = |label: Bound<'py, PyAny>| -> PyResult<std::ops::ControlFlow<(), Option<usize>>> {
                let position = match parse_label(&label, index) {
                    Ok(target) => index.position_of(&target),
                    Err(LabelError::Missing(_)) if ignore_missing => None,
                    Err(LabelError::Missing(err)) => {
                        pending = Some(err);
                        return Ok(std::ops::ControlFlow::Break(()));
                    }
                    Err(LabelError::Conversion(err)) => return Err(err),
                };
                match position {
                    None if !ignore_missing => Err(PyKeyError::new_err("label not found in axis")),
                    position => Ok(std::ops::ControlFlow::Continue(position)),
                }
            };
            let mut dropped = crate::sequence::argument_with(labels, "labels", "labels", row)?;
            if let Some(err) = pending {
                return Err(err);
            }
            dropped.sort_unstable();
            dropped.dedup();
            let remaining = df.height() - dropped.len();
            if remaining == 0 {
                return Ok(pf.derive_rows(&view, &RowSel::Positions(Vec::new()))?);
            }
            let mut first = 0;
            let mut end = df.height();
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
                return Ok(pf.derive_rows(&view, &RowSel::range(first, end))?);
            }
            let mut positions = reserve_rows(remaining, "remaining row positions").map_err(pyerr)?;
            for &i in middle {
                positions.extend(first..i);
                first = i + 1;
            }
            positions.extend(first..end);
            Ok(pf.derive_rows(&view, &RowSel::Positions(positions))?)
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
    #[pyo3(signature = (time_frame, cumulators = None))]
    pub(crate) fn cumulate(
        &self,
        time_frame: &Bound<'_, PyAny>,
        cumulators: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let target = resolve_time_frame(time_frame)?;
        if let Some(tfs) = &self.tf {
            if !tfs.time_frame().can_coarsen(target) {
                return Err(PyValueError::new_err(format!(
                    "cannot cumulate {} -> {}: the target is not a whole multiple of the source frame",
                    tfs.time_frame().label(),
                    target.label()
                )));
            }
        }
        // The data columns only, starting a new series: a cached directive column is not
        // data of the coarse frame — requested there, it is computed over the coarse bars.
        let base = view.derive_data(Derivation::NewSeries)?;
        let spec = build_agg_spec_for(cumulators, &base)?;
        if let Some(tfs) = &self.tf {
            if tfs.time_frame() == target {
                if !tfs.same_cumulators(&spec, base.names()) {
                    return Err(PyValueError::new_err(
                        "cannot cumulate to the same time frame with different cumulators",
                    ));
                }
                return self.derive_frame(base, Derivation::NewSeries, TfDerivation::Keep);
            }
        }
        let cum = Cumulator::from_frame(&base, target, spec.clone()).map_err(pyerr)?;
        let (frame, open, aggregate) = cum.into_parts().map_err(pyerr)?;
        // The result is a fresh frame (no cached directive columns -> cursor 0)
        // that carries the open period's fine bars so further appends fold in.
        let tf = Box::new(TfState::from_cumulated(target, spec, open, aggregate));
        self.derive_frame(frame, Derivation::NewSeries, TfDerivation::Replace(tf))
    }

    /// Rename columns (pandas `rename(columns={old: new})`), returning a new
    /// frame.
    #[pyo3(signature = (columns))]
    pub(crate) fn rename(&self, columns: &Bound<'_, PyDict>) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let df = view.as_ref();
        let items = crate::sequence::dict_items(columns);
        let mut mapping = HashMap::with_capacity(items.len());
        let mut sources: volas_core::SeededHashMap<usize, String> =
            volas_core::SeededHashMap::with_capacity_and_hasher(items.len(), Default::default());
        for entry in items {
            let (k, v) = entry?;
            let from = k.extract::<String>()?;
            let to = v.extract::<String>()?;
            if let Ok(pos) = Self::column_position(df, &from) {
                if !df.is_computed_at(pos) {
                    let actual = df.names()[pos].as_str();
                    if let Some(prev) = sources.insert(pos, from.clone()) {
                        return Err(PyValueError::new_err(format!(
                            "rename: conflicting keys {prev:?} and {from:?} both name column {actual:?}"
                        )));
                    }
                    mapping.insert(actual.to_string(), to);
                }
            }
        }
        // a rename must not collide two columns onto one name (duplicate
        // column names violate the unique-name contract) — fail-loud. A rename is a
        // new series of the data columns: the cached ones are not carried.
        let result: Vec<String> = df
            .data_names()
            .into_iter()
            .map(|n| mapping.get(&n).cloned().unwrap_or(n))
            .collect();
        let mut seen = volas_core::SeededHashSet::with_capacity_and_hasher(result.len(), Default::default());
        for n in &result {
            if !seen.insert(n) {
                return Err(PyValueError::new_err(format!(
                    "rename would produce duplicate column {n:?}"
                )));
            }
        }
        Self::validate_data_names(result.iter().map(String::as_str))?;
        let inner = df.rename(&mapping).map_err(pyerr)?;
        self.derive_frame(inner, Derivation::NewSeries, TfDerivation::Rename(&mapping))
    }

    /// Move a column into the row index (pandas `set_index(col)`), returning a
    /// new frame. A datetime / int / string column becomes the matching index.
    #[pyo3(signature = (keys))]
    pub(crate) fn set_index(&self, keys: &str) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let pos = Self::column_position(&view, keys)?;
        let name = view.names()[pos].as_str();
        if view.is_computed_at(pos) {
            return Err(pyerr(VolasError::ColumnNotFound(keys.to_string())));
        }
        let inner = view.set_index(name).map_err(pyerr)?;
        self.derive_frame(inner, Derivation::NewSeries, TfDerivation::Relabel)
    }

    /// Cast columns to new dtypes (pandas `astype({col: dtype})`), returning a
    /// new frame — a new series: its data columns only, a cached directive being
    /// recomputed from the cast columns when it is asked for again.
    pub(crate) fn astype(&self, dtypes: &Bound<'_, PyDict>) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let base = view.derive_data(Derivation::NewSeries)?;
        let items = crate::sequence::dict_items(dtypes);
        let mut targets = Vec::with_capacity(items.len());
        let mut seen: volas_core::SeededHashMap<usize, String> =
            volas_core::SeededHashMap::with_capacity_and_hasher(items.len(), Default::default());
        for entry in items {
            let (k, v) = entry?;
            let name = k.extract::<String>()?;
            let dt = v.extract::<String>()?;
            let pos = Self::column_position(&base, &name)?;
            let actual = base.names()[pos].clone();
            if let Some(prev) = seen.insert(pos, name.clone()) {
                return Err(PyValueError::new_err(format!(
                    "astype: conflicting keys {prev:?} and {name:?} both name column {actual:?}"
                )));
            }
            targets.push((pos, CastTarget::parse(&dt)?));
        }
        let inner = Self::cast_columns(&base, &targets)?;
        self.derive_frame(inner, Derivation::NewSeries, TfDerivation::Relabel)
    }
}

impl PyDataFrame {
    /// Admit cumulative materialized cast bytes across all targeted columns of `df`
    /// and build a fresh new-series `DataFrame` holding the cast columns (shared by
    /// `DataFrame.astype` and `DataFrame(..., dtype=...)`).
    pub(crate) fn cast_columns(df: &DataFrame, targets: &[(usize, CastTarget)]) -> PyResult<DataFrame> {
        Self::cast_columns_with_used(df, targets, 0)
    }

    pub(crate) fn cast_columns_with_used(
        df: &DataFrame,
        targets: &[(usize, CastTarget)],
        base_used: u128,
    ) -> PyResult<DataFrame> {
        // every column's dtype is checked before any column is cast
        for &(pos, target) in targets {
            target.check(df.columns()[pos].dtype())?;
        }
        let dtype_targets: Vec<(usize, volas_core::DType)> = targets
            .iter()
            .map(|&(pos, target)| (pos, target.target_dtype()))
            .collect();
        let plan = volas_core::ColumnOpPlan::for_astype(
            df.columns(),
            &dtype_targets,
            base_used,
            "cast frame bytes",
        );
        let mut budget = volas_core::MemoryBudget::host_default();
        let mut admitted = plan.admit(&mut budget).map_err(pyerr)?;
        if targets.is_empty() {
            admitted.finish();
            return df.derive_data(0, df.height(), Derivation::NewSeries).map_err(pyerr);
        }
        let mut columns = df.columns().to_vec();
        for (idx, &(pos, target)) in targets.iter().enumerate() {
            let converted = target.cast(&columns[pos])?;
            admitted.record_output(idx, &columns[pos], &converted);
            columns[pos] = converted;
        }
        admitted.finish();
        df.derive_new_series_columns(columns).map_err(pyerr)
    }

    /// The `n` extreme rows by `column` (ascending for nsmallest).
    fn extreme_rows(&self, df: &Fresh<'_>, n: usize, column: &str, ascending: bool) -> PyResult<PyDataFrame> {
        let pos = Self::column_position(df, column)?;
        let order = df.columns()[pos].top_positions(n, ascending).map_err(pyerr)?;
        self.derive_rows(df, &RowSel::Positions(order))
    }

    /// Row-level duplicate mask over all columns, borrowing cell values and
    /// deduplicating pointer-identical columns so shared-buffer frames stay O(rows).
    fn row_duplicated(df: &Fresh<'_>, last: bool) -> PyResult<Vec<bool>> {
        use std::hash::{BuildHasher, Hash, Hasher};
        enum RowBucket {
            One(usize),
            // Keeps RowBucket 16 B in the common non-colliding single-row case.
            #[allow(clippy::box_collection)]
            Many(Box<Vec<usize>>),
        }
        let h = df.height();
        if df.width() == 0 {
            let mut out = volas_core::repeat_rows(true, h, "duplicate flags").map_err(pyerr)?;
            let i = if last { h.saturating_sub(1) } else { 0 };
            if let Some(kept) = out.get_mut(i) { *kept = false; }
            return Ok(out);
        }
        let mut unique_ids = volas_core::SeededHashSet::default();
        let unique_cols: Vec<&Column> = df
            .columns()
            .iter()
            .filter(|c| unique_ids.insert(c.storage_identity()))
            .collect();
        if unique_cols.len() == 1 {
            return crate::series::duplicated_mask_keep(unique_cols[0], if last { "last" } else { "first" });
        }
        let mut out = if last {
            volas_core::repeat_rows(false, h, "duplicate flags").map_err(pyerr)?
        } else {
            reserve_rows(h, "duplicate flags").map_err(pyerr)?
        };
        let out_bytes = out.capacity() as u128;
        let hasher_builder = volas_core::SeededHashBuilder::default();
        let row_hash = |i: usize| -> u64 {
            let mut hasher = hasher_builder.build_hasher();
            for col in &unique_cols {
                crate::series::cell_key(col, i).hash(&mut hasher);
            }
            hasher.finish()
        };
        let rows_equal = |a: usize, b: usize| -> bool {
            unique_cols
                .iter()
                .all(|col| crate::series::cell_key(col, a) == crate::series::cell_key(col, b))
        };
        let mut buckets: volas_core::SeededHashMap<u64, RowBucket> = Default::default();
        let budget = volas_core::MemoryBudget::host_default();
        let mut overflow_bytes = 0u128;
        let mut mark = |i: usize| -> PyResult<bool> {
            let hash = row_hash(i);
            let buckets_cap = buckets.capacity();
            if let Some(bucket) = buckets.get_mut(&hash) {
                match bucket {
                    RowBucket::One(prev) => {
                        let prev = *prev;
                        if rows_equal(prev, i) {
                            return Ok(true);
                        }
                        let mut list = volas_core::reserve_rows(2, "duplicate row bucket").map_err(pyerr)?;
                        list.push(prev);
                        list.push(i);
                        overflow_bytes = overflow_bytes.saturating_add(
                            (list.capacity() as u128)
                                .saturating_mul(std::mem::size_of::<usize>() as u128),
                        );
                        *bucket = RowBucket::Many(Box::new(list));
                        return Ok(false);
                    }
                    RowBucket::Many(list) => {
                        if list.iter().any(|&prev| rows_equal(prev, i)) {
                            return Ok(true);
                        }
                        if list.len() == list.capacity() {
                            let before_cap = list.capacity();
                            let base = out_bytes
                                .saturating_add(overflow_bytes)
                                .saturating_add(volas_core::hashmap_table_bytes::<u64, RowBucket>(buckets_cap));
                            volas_core::grow_vec_with_base(&budget, base, list, h, "duplicate row bucket")
                                .map_err(pyerr)?;
                            overflow_bytes = overflow_bytes.saturating_add(
                                (list.capacity().saturating_sub(before_cap) as u128)
                                    .saturating_mul(std::mem::size_of::<usize>() as u128),
                            );
                        }
                        list.push(i);
                        return Ok(false);
                    }
                }
            }
            if buckets.len() == buckets.capacity() {
                volas_core::grow_hashmap_with_base(
                    &budget,
                    out_bytes.saturating_add(overflow_bytes),
                    &mut buckets,
                    h,
                    "duplicate row table",
                )
                .map_err(pyerr)?;
            }
            buckets.insert(hash, RowBucket::One(i));
            Ok(false)
        };
        if last {
            for i in (0..h).rev() {
                out[i] = mark(i)?;
            }
        } else {
            for i in 0..h {
                out.push(mark(i)?);
            }
        }
        Ok(out)
    }
}

fn keep_last(keep: &str) -> PyResult<bool> {
    match keep {
        "first" => Ok(false),
        "last" => Ok(true),
        other => Err(PyValueError::new_err(format!("keep must be 'first' or 'last', got {other:?}"))),
    }
}
