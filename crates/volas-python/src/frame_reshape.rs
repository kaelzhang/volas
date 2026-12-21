//! `DataFrame` structural / row-reshaping ops (head/tail, sort, drop, rename,
//! set_index, astype, dedup, nlargest, resample).

use pyo3::prelude::*;
use pyo3::types::PyDict;
use volas_core::budget::{try_alloc_exact_vec, MemoryBudget, ReservationHashMap};
use volas_core::index::RowStride;
use volas_core::{ColumnIdentity, ColumnView, DType, DuplicateKeep, Series};
use volas_directive::live::FrameEdit;

use crate::coerce::parse_cast_target;
use crate::convert::head_tail_window;
use crate::scalar::LabelError;
use crate::errors::{pyerr, service_pyerr};
use crate::frame::{Fresh, PyDataFrame};
use crate::frame_derive::RowSel;
use crate::frame_index::{filtered_rows, index_order_in, top_positions_in};
use crate::scalar::parse_label;
use crate::series::PySeries;
use crate::timeframe::{build_agg_spec_for, resolve_time_frame};

#[pymethods]
impl PyDataFrame {

    /// First `n` rows (pandas `head` = `iloc[:n]`, so a negative `n` drops the
    /// last `-n` rows — Python slicing semantics).
    #[pyo3(signature = (n = 5))]
    pub(crate) fn head(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let (a, b) = head_tail_window(n, view.rows(), true);
        self.derive_rows_in(&view, &RowSel::range(a, b), &mut MemoryBudget::tracked())
    }

    /// Last `n` rows (pandas `tail` = `iloc[-n:]`, so a negative `n` drops the
    /// first `-n` rows — Python slicing semantics).
    #[pyo3(signature = (n = 5))]
    pub(crate) fn tail(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let (a, b) = head_tail_window(n, view.rows(), false);
        self.derive_rows_in(&view, &RowSel::range(a, b), &mut MemoryBudget::tracked())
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
            let mut budget = MemoryBudget::tracked();
            let rows = {
                let df = view.frame_in(&mut budget)?;
                if df.width() == 0 {
                    let i = match dup_keep {
                        DuplicateKeep::Last => df.height().saturating_sub(1),
                        DuplicateKeep::First => 0,
                        DuplicateKeep::None => unreachable!("parse_duplicate_keep only returns First or Last"),
                    };
                    RowSel::range(i, (i + 1).min(df.height()))
                } else {
                    let dup = df.row_duplicated_funded(None, dup_keep, &budget).map_err(pyerr)?;
                    let ColumnView::Bool(flags, _) = dup.view() else {
                        unreachable!("row_duplicated returns a bool column");
                    };
                    filtered_rows(df.height(), |row| !flags[row], &mut budget)?
                }
            };
            self.derive_rows_in(&view, &rows, &mut budget)
        })
    }
    /// True per row for a later duplicate of an earlier row (pandas `duplicated`).
    #[pyo3(signature = (keep = "first"))]
    pub(crate) fn duplicated(&self, py: Python<'_>, keep: &str) -> PyResult<PySeries> {
        let view = self.read()?;
        let dup_keep = crate::convert::parse_duplicate_keep(keep)?;
        py.detach(|| {
            let mut budget = MemoryBudget::tracked();
            let df = view.frame_in(&mut budget)?;
            let dup = df.row_duplicated_funded(None, dup_keep, &budget).map_err(pyerr)?;
            Ok(PySeries {
                inner: Series::new(None, dup, df.index().clone()).map_err(pyerr)?,
            })
        })
    }
    /// The mode of each column as a one-row frame, choosing the smallest value
    /// among tied modes.
    pub(crate) fn mode(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        py.detach(|| {
            let mut budget = MemoryBudget::tracked();
            let df = view.frame_in(&mut budget)?;
            let out = df.mode_funded(true, &budget).map_err(pyerr)?;
            PyDataFrame::plain_in(out, &budget)
        })
    }
    /// Counts of unique values (pandas `df.value_counts()`); volas has no
    /// MultiIndex, so only a single-column frame is supported — call it on the
    /// column (`df[col].value_counts()`) otherwise.
    pub(crate) fn value_counts(&self, py: Python<'_>) -> PyResult<PySeries> {
        let df = self.data_view(&mut MemoryBudget::tracked())?;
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
            let mut budget = MemoryBudget::tracked();
            let labels = self.meta().labels();
            let rows = {
                let index = labels.index_in(&mut budget)?;
                if let Some((_, step, len)) = index.range_parameters() {
                    if len <= 1 || (step > 0) == ascending {
                        RowSel::range(0, len)
                    } else {
                        RowSel::Stride(RowStride::new(len - 1, len, -1))
                    }
                } else {
                    index_order_in(&index, ascending, &mut budget).map(RowSel::Positions)?
                }
            };
            self.derive_rows_in(&view, &rows, &mut budget)
        })
    }

    /// Move the row index into an `'index'` column and restore a RangeIndex
    /// (pandas `reset_index`); `drop=True` discards the old index.
    #[pyo3(signature = (drop = false))]
    pub(crate) fn reset_index(&self, drop: bool) -> PyResult<PyDataFrame> {
        self.require_fresh()?;
        let label = (!drop).then(|| self.inner.frame().index().name().unwrap_or("index"));
        self.edit_frame(FrameEdit::ResetIndex { label }, &mut MemoryBudget::tracked())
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
        let out = (move || -> Result<PyDataFrame, crate::array_like::DeferredError<'py>> {
            // Each label is converted as it is read — a name, or the row it labels — so no
            // Python object is kept per label.
            if axis == 1 {
                let df = &pf.inner;
                let width = df.frame().width();
                let mut budget = MemoryBudget::tracked();
                let mut dropped_res = budget.try_reserve(0, "dropped column flags").map_err(pyerr)?;
                let mut dropped =
                    try_alloc_exact_vec::<bool>(width, &mut dropped_res, "dropped column flags")
                        .map_err(pyerr)?;
                dropped.resize(width, false);
                {
                    let names = crate::sequence::argument_strings_in(labels, "labels", "labels", &mut budget)?;
                    for name in names {
                        match pf.live_column_position(&name) {
                            Ok(pos) => dropped[pos] = true,
                            Err(_) if ignore_missing => {}
                            Err(_) => {
                                return Err(crate::errors::key_err(format!("[{name:?}] not found in axis")).into());
                            }
                        }
                    }
                }
                let count = dropped.iter().filter(|&&drop| drop).count();
                let mut refs_res = budget.try_reserve(0, "dropped column names").map_err(pyerr)?;
                let mut drop_refs =
                    try_alloc_exact_vec::<&str>(count, &mut refs_res, "dropped column names")
                        .map_err(pyerr)?;
                for (name, &drop) in df.frame().names().iter().zip(dropped.as_slice()) {
                    if drop {
                        drop_refs.push(name.as_str());
                    }
                }
                let out = pf.edit_frame(FrameEdit::DropColumns(drop_refs.as_slice()), &mut budget);
                drop(drop_refs);
                drop(refs_res);
                drop(dropped);
                drop(dropped_res);
                return Ok(out?);
            }
            let view = pf.read()?;
            let labels_view = pf.meta().labels();
            let height = view.rows();
            let mut budget = MemoryBudget::tracked();
            let selection = (|| -> Result<RowSel, crate::array_like::DeferredError<'py>> {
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
                let mut dropped = crate::sequence::argument_with_in(labels, "labels", "labels", &budget, row)?;
                if let Some(err) = pending {
                    return Err(err);
                }
                dropped.sort_unstable();
                dropped.dedup();
                let remaining = height - dropped.len();
                if remaining == 0 {
                    let empty = crate::frame_index::reserve_positions(0, "remaining row positions", &mut budget)?;
                    return Ok(RowSel::Positions(empty));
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
                let _dropped_admitted = crate::frame_index::fund_positions(&dropped, "dropped row positions", &mut budget)?;
                let mut pos_res = budget.try_reserve(0, "remaining row positions").map_err(pyerr)?;
                let mut positions =
                    try_alloc_exact_vec::<usize>(remaining, &mut pos_res, "remaining row positions")
                        .map_err(pyerr)?;
                for &i in middle {
                    positions.extend(first..i);
                    first = i + 1;
                }
                positions.extend(first..end);
                Ok(RowSel::Positions(
                    crate::frame_derive::HeldVec::try_from_reservation(positions, pos_res).map_err(pyerr)?,
                ))
            })()?;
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
        self.require_fresh()?;
        let spec = build_agg_spec_for(cumulators, self.inner.frame(), |name| self.inner.is_computed(name))?
            .with_reduction_options(options);
        let live = py.detach(|| self.inner.cumulate(target, spec, &mut MemoryBudget::tracked()))
            .map_err(service_pyerr)?;
        Ok(Self::from_live(live))
    }

    /// Rename columns (pandas `rename(columns={old: new})`), returning a new
    /// frame.
    #[pyo3(signature = (columns))]
    pub(crate) fn rename(&self, columns: &Bound<'_, PyDict>) -> PyResult<PyDataFrame> {
        self.require_fresh()?;
        let base = self.inner.frame();
        let mut budget = MemoryBudget::tracked();
        let role = "rename selectors";
        let count = columns.len();
        let mut map_res = budget.try_reserve(0, role).map_err(pyerr)?;
        let mut mapping =
            try_alloc_exact_vec::<(String, String)>(count, &mut map_res, role).map_err(pyerr)?;
        {
            let mut sources =
                ReservationHashMap::<usize, String>::try_with_capacity(count, &budget, role)
                    .map_err(pyerr)?;
            let mut utf8 = crate::sequence::Utf8Counter::default();
            for entry in crate::sequence::dict_items(columns) {
                let (from, to) = entry?;
                let from = from.cast::<pyo3::types::PyString>()?;
                let to = to.cast::<pyo3::types::PyString>()?;
                let _ = utf8.count(from)? + utf8.count(to)?;
                let from = from.to_str()?;
                if let Ok(pos) = self.live_column_position(from) {
                    let actual = &base.names()[pos];
                    if !self.inner.is_computed(actual) {
                        if let Some(prev) = sources.get(&pos) {
                            return Err(crate::errors::val_err(format!(
                                "rename: conflicting keys {prev:?} and {from:?} both name column {actual:?}"
                            )));
                        }
                        sources.try_insert(pos, from.to_owned()).map_err(pyerr)?;
                        mapping.push((actual.clone(), to.to_str()?.to_owned()));
                    }
                }
            }
            drop(sources);
        }
        let out = self.edit_frame(FrameEdit::RenameColumns(mapping.as_slice()), &mut budget);
        drop(mapping);
        drop(map_res);
        out
    }

    /// Move a column into the row index (pandas `set_index(col)`), returning a
    /// new frame. A datetime / int / string column becomes the matching index.
    #[pyo3(signature = (keys))]
    pub(crate) fn set_index(&self, keys: &str) -> PyResult<PyDataFrame> {
        self.require_fresh()?;
        self.edit_frame(FrameEdit::SetIndex(keys), &mut MemoryBudget::tracked())
    }

    /// Cast columns to new dtypes (pandas `astype({col: dtype})`), returning a
    /// new frame — a new series: its data columns only, a cached directive being
    /// recomputed from the cast columns when it is asked for again.
    pub(crate) fn astype(&self, dtypes: &Bound<'_, PyDict>) -> PyResult<PyDataFrame> {
        self.astype_in(dtypes, &mut MemoryBudget::tracked())
    }
}

/// Upfront aggregate output byte floor across all cast-targeted columns of `base`,
/// preserving M11 frame-level `role`, M16 zero-scan for fixed layouts, and zero
/// double-charging (releases the preflight guard before the core cast loop runs).
pub(crate) fn preflight_cast_columns<'a>(
    base: &volas_core::DataFrame,
    targets: impl Iterator<Item = (usize, volas_core::CastTarget<'a>)> + Clone,
    role: &'static str,
    budget: &MemoryBudget,
) -> PyResult<()> {
    let mut meta_floor = 0u128;
    let mut any_utf8_target = false;
    for (pos, target) in targets.clone() {
        let col = &base.columns()[pos];
        target.check(col.dtype()).map_err(pyerr)?;
        let dst = target.dtype();
        if col.dtype() == dst
            || matches!(
                (col.dtype(), target),
                (DType::Datetime, volas_core::CastTarget::DType(DType::I64))
            )
        {
            continue;
        }
        if dst == DType::Utf8 {
            any_utf8_target = true;
            // M16(b): check O(1) offsets floor before scanning formatted UTF-8 payload.
            let offsets = (col.len() as u128).saturating_add(1).saturating_mul(8);
            meta_floor = meta_floor.saturating_add(offsets);
        } else {
            let bytes = volas_core::column::CastPlan::for_layout_bytes(
                col.dtype(),
                col.len(),
                false,
                target,
            )
            .map_err(pyerr)?;
            meta_floor = meta_floor.saturating_add(bytes);
        }
    }
    if meta_floor > 0 {
        let preflight = budget.try_reserve(meta_floor, role).map_err(pyerr)?;
        drop(preflight);
    }
    if any_utf8_target {
        let mut cache: [Option<(ColumnIdentity, DType, u128)>; 8] = [None; 8];
        let mut cache_len = 0usize;
        let mut exact_floor = 0u128;
        for (pos, target) in targets {
            let col = &base.columns()[pos];
            let dst = target.dtype();
            if col.dtype() == dst
                || matches!(
                    (col.dtype(), target),
                    (DType::Datetime, volas_core::CastTarget::DType(DType::I64))
                )
            {
                continue;
            }
            let id = col.storage_identity();
            let col_bytes = if let Some(&(_, _, cached)) = cache[..cache_len]
                .iter()
                .flatten()
                .find(|(cid, cdst, _)| *cid == id && *cdst == dst)
            {
                cached
            } else {
                let bytes = if dst == DType::Utf8 {
                    let offsets = (col.len() as u128).saturating_add(1).saturating_mul(8);
                    offsets.saturating_add(col.utf8_cast_payload_bytes() as u128)
                } else {
                    volas_core::column::CastPlan::for_layout_bytes(
                        col.dtype(),
                        col.len(),
                        false,
                        target,
                    )
                    .map_err(pyerr)?
                };
                if cache_len < cache.len() {
                    cache[cache_len] = Some((id, dst, bytes));
                    cache_len += 1;
                }
                bytes
            };
            exact_floor = exact_floor.saturating_add(col_bytes);
        }
        if exact_floor > 0 {
            let preflight = budget.try_reserve(exact_floor, role).map_err(pyerr)?;
            drop(preflight);
        }
    }
    Ok(())
}

impl PyDataFrame {
    pub(crate) fn edit_frame(&self, edit: FrameEdit<'_>, budget: &mut MemoryBudget) -> PyResult<Self> {
        self.inner.edit(edit, budget).map(Self::from_live).map_err(service_pyerr)
    }

    fn astype_in(&self, dtypes: &Bound<'_, PyDict>, budget: &mut MemoryBudget) -> PyResult<PyDataFrame> {
        use pyo3::types::PyString;
        let fresh = self.read()?;
        let base = fresh.view().physical_frame();
        let count = dtypes.len();
        let role = "astype selectors";
        let mut targets_res = budget.try_reserve(0, role).map_err(pyerr)?;
        let mut targets = try_alloc_exact_vec::<(String, volas_core::CastTarget<'_>)>(
            count,
            &mut targets_res,
            role,
        )
        .map_err(pyerr)?;
        {
            let mut seen =
                ReservationHashMap::<usize, String>::try_with_capacity(count, budget, role)
                    .map_err(pyerr)?;
            let mut utf8 = crate::sequence::Utf8Counter::default();
            for entry in crate::sequence::dict_items(dtypes) {
                let (key, value) = entry?;
                let name = key.cast::<PyString>()?;
                let dtype = value.cast::<PyString>()?;
                let _ = utf8.count(name)? + utf8.count(dtype)?;
                let name = name.to_str()?;
                let pos = Self::column_position(base, name)?;
                let actual = &base.names()[pos];
                if self.inner.is_computed(actual) {
                    return Err(pyerr(volas_core::VolasError::ColumnNotFound(name.to_owned())));
                }
                if let Some(prev) = seen.get(&pos) {
                    return Err(crate::errors::val_err(format!(
                        "astype: conflicting keys {prev:?} and {name:?} both name column {actual:?}"
                    )));
                }
                seen.try_insert(pos, name.to_owned()).map_err(pyerr)?;
                let target = parse_cast_target(dtype.to_str()?)?;
                let col = &base.columns()[pos];
                target.check(col.dtype()).map_err(pyerr)?;
                targets.push((actual.clone(), target));
            }
            drop(seen);
        }
        let preflight = preflight_cast_columns(
            base,
            targets.iter().map(|(name, target)| {
                (
                    base.column_pos(name).expect("validated astype column"),
                    *target,
                )
            }),
            "cast frame bytes",
            budget,
        );
        if let Err(err) = preflight {
            drop(targets);
            drop(targets_res);
            return Err(err);
        }
        let out = self.edit_frame(
            FrameEdit::CastColumnsWithRole(targets.as_slice(), "cast frame bytes"),
            budget,
        );
        drop(targets);
        drop(targets_res);
        out
    }

    /// The `n` extreme rows by `column` (ascending for nsmallest).
    fn extreme_rows(&self, df: &Fresh<'_>, n: usize, column: &str, ascending: bool) -> PyResult<PyDataFrame> {
        let mut budget = MemoryBudget::tracked();
        let pos = Self::column_position(df.view().physical_frame(), column)?;
        let values = df.column(pos);
        let phys = df.phys_range();
        values.require_numeric().map_err(pyerr)?;
        let order = if phys.start == 0 && phys.end == values.len() {
            top_positions_in(values, n, ascending, &mut budget)?
        } else {
            let visible = crate::series_support::optional_gather_column_in(
                values,
                phys.map(Some),
                "visible column values",
                &mut budget,
            ).map_err(pyerr)?;
            top_positions_in(&visible, n, ascending, &mut budget)?
        };
        self.derive_rows_in(df, &RowSel::Positions(order), &mut budget)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::exceptions::PyMemoryError;
    use volas_core::{Column, DType, DataFrame, Validity};

    #[test]
    fn astype_subsecond_datetime_with_nulls_to_utf8_refuses_upfront_under_19_byte_cap() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let rows = 1024usize;
            let valid_rows = rows - 1;
            // 2024-01-01 00:00:00.123456789 UTC (29-byte UTF-8 representation).
            let subsecond_ns = 1_704_067_200_123_456_789i64;
            let mut values = vec![subsecond_ns; rows];
            values[0] = 0;
            let validity = Validity::from_valid_iter(rows, (0..rows).map(|i| i != 0)).unwrap();
            let col = Column::datetime_with(values, validity).unwrap();

            let validity_bytes = (rows.div_ceil(64) * std::mem::size_of::<u64>()) as u128;
            let expected = ((rows as u128) + 1) * 8 + (valid_rows as u128) * 29 + validity_bytes;
            let probe = volas_core::budget::MemoryBudget::tracked_with_quantum(1);
            let _ = col
                .astype_funded(volas_core::column::CastTarget::DType(DType::Utf8), &probe)
                .unwrap();
            let measured = probe.report().peak_reserved_bytes as u128;
            assert_eq!(measured, expected);

            // Cap sized for the old 19-byte / no-validity underestimate plus selector headroom.
            let legacy_underestimate = ((rows as u128) + 1) * 8 + (valid_rows as u128) * 19;
            let tight_cap = (legacy_underestimate + 2048) as u64;
            assert!((tight_cap as u128) < expected);

            let df = PyDataFrame::plain(
                DataFrame::new(vec!["ts".into()], vec![col], None).unwrap(),
            )
            .unwrap();
            let dtypes = PyDict::new(py);
            dtypes.set_item("ts", "str").unwrap();

            let mut cap = volas_core::test_support::ar7_capped_budget_with_quantum(tight_cap, 1);
            let err = df.astype_in(&dtypes, &mut cap).err().unwrap();
            assert!(err.is_instance_of::<PyMemoryError>(py));
            let message = err.value(py).str().unwrap().to_str().unwrap().to_owned();
            assert!(
                message.contains("cast string bytes") || message.contains("cast frame bytes"),
                "expected upfront cast refusal, got: {message}"
            );
            assert_eq!(cap.report().reserved_bytes, 0);

            let mut host = MemoryBudget::tracked();
            let cast_df = df.astype_in(&dtypes, &mut host).unwrap();
            let out_col = &cast_df.inner.frame().columns()[0];
            assert_eq!(out_col.dtype(), DType::Utf8);
            match out_col.view() {
                ColumnView::Str(strings, valid) => {
                    assert!(!valid.is_valid(0));
                    assert!(valid.is_valid(1));
                    assert_eq!(strings.get(1), "2024-01-01 00:00:00.123456789");
                }
                _ => panic!("expected Utf8 column"),
            }
        });
    }
}
