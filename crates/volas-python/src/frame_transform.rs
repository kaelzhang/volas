//! `DataFrame` column-wise transforms and missing-value handling
//! (cumulatives, diff/shift/rank, clip/round, fillna/ffill/where/mask, rolling/ewm).


use pyo3::prelude::*;
use volas_core::budget::{try_alloc_exact_vec, MemoryBudget, MemoryReservation};
use volas_core::{Column, ColumnIdentity, ColumnView, DType};

use crate::cell_scalar::CellScalar;
use crate::convert::DecimalPlaces;
use crate::errors::pyerr;
use crate::frame::{cells, cells_funded, PyDataFrame};
use crate::frame_window::{PyEwmFrame, PyExpandingFrame, PyRollingFrame};
use crate::series_support::FillScalar;
use crate::series_transform::{replacement_key, ReplacedCells};

/// Fixed-width element size in bytes (`0` for variable-width `Utf8`).
#[inline]
pub(crate) fn fixed_dtype_bytes(dtype: DType) -> u128 {
    match dtype {
        DType::F64 | DType::I64 | DType::Datetime => 8,
        DType::F32 | DType::I32 => 4,
        DType::Bool => 1,
        DType::Utf8 => 0,
    }
}

/// Apply a column-wise operation across `df` funded on `budget`.
pub(crate) fn apply_column_op(
    df: &volas_core::DataFrame,
    role: &'static str,
    budget: &MemoryBudget,
    mut apply: impl FnMut(usize, &Column, &MemoryBudget) -> PyResult<Column>,
) -> PyResult<PyDataFrame> {
    let mut cols_res = budget.try_reserve(0, role).map_err(pyerr)?;
    let mut cols = try_alloc_exact_vec::<Column>(df.width(), &mut cols_res, role).map_err(pyerr)?;
    for (pos, col) in df.columns().iter().enumerate() {
        cols.push(apply(pos, col, budget)?);
    }
    let cols_hold = cols_res.into_hold().map_err(pyerr)?;
    cells_funded(df, cols, cols_hold, budget)
}

/// Apply a column-wise operation across `df` funded on `budget`, reserving the
/// aggregate metadata-only floor across ALL columns before column 0 allocates
/// and shrinking each column's share right before it runs (zero double-charging).
pub(crate) fn apply_column_op_with_floor(
    df: &volas_core::DataFrame,
    role: &'static str,
    budget: &MemoryBudget,
    mut col_floor: impl FnMut(usize, &Column) -> u128,
    mut apply: impl FnMut(usize, &Column, &MemoryBudget) -> PyResult<Column>,
) -> PyResult<PyDataFrame> {
    let total_floor = df
        .columns()
        .iter()
        .enumerate()
        .fold(0u128, |acc, (pos, col)| acc.saturating_add(col_floor(pos, col)));
    let mut preflight = budget.try_reserve(total_floor, role).map_err(pyerr)?;
    let mut cols_res = budget.try_reserve(0, role).map_err(pyerr)?;
    let mut cols = try_alloc_exact_vec::<Column>(df.width(), &mut cols_res, role).map_err(pyerr)?;
    for (pos, col) in df.columns().iter().enumerate() {
        preflight.shrink(col_floor(pos, col).min(u64::MAX as u128) as u64);
        cols.push(apply(pos, col, budget)?);
    }
    drop(preflight);
    let cols_hold = cols_res.into_hold().map_err(pyerr)?;
    cells_funded(df, cols, cols_hold, budget)
}

/// Apply a column-wise operation across `df` sharing one operator [`MemoryReservation`],
/// pre-admitting the aggregate per-column `floors` upfront and shrinking each column's
/// share right before it runs (zero double-charging).
pub(crate) fn apply_column_res_op_with_floors(
    df: &volas_core::DataFrame,
    role: &'static str,
    floors: &[u128],
    budget: &MemoryBudget,
    mut apply: impl FnMut(usize, &Column, &mut MemoryReservation) -> PyResult<Column>,
) -> PyResult<PyDataFrame> {
    debug_assert_eq!(floors.len(), df.width());
    let total_floor = floors.iter().copied().fold(0u128, u128::saturating_add);
    let mut preflight = budget.try_reserve(total_floor, role).map_err(pyerr)?;
    let mut cols_res = budget.try_reserve(0, role).map_err(pyerr)?;
    let mut cols = try_alloc_exact_vec::<Column>(df.width(), &mut cols_res, role).map_err(pyerr)?;
    let mut op_res = budget.try_reserve(0, role).map_err(pyerr)?;
    for (pos, col) in df.columns().iter().enumerate() {
        preflight.shrink(floors[pos].min(u64::MAX as u128) as u64);
        cols.push(apply(pos, col, &mut op_res)?);
    }
    drop(op_res);
    drop(preflight);
    let cols_hold = cols_res.into_hold().map_err(pyerr)?;
    cells_funded(df, cols, cols_hold, budget)
}

/// Exact output byte floor for a `Str` column under cumulative `Min` / `Max`.
fn cumulative_str_output_bytes(
    col: &Column,
    want_max: bool,
    options: volas_core::ReductionOptions,
) -> u128 {
    let rows = col.len();
    let offsets = (rows as u128).saturating_add(1).saturating_mul(8);
    let ColumnView::Str(values, valid) = col.view() else {
        return offsets;
    };
    let mut valid_count = 0usize;
    let mut seen_missing = false;
    let mut best: Option<&str> = None;
    let mut payload = 0u128;
    for row in 0..rows {
        if valid.is_valid(row) {
            valid_count += 1;
            let cur = values.get(row);
            let chosen = match best {
                None => cur,
                Some(prev) if (want_max && cur > prev) || (!want_max && cur < prev) => cur,
                Some(prev) => prev,
            };
            best = Some(chosen);
            if valid_count >= options.min_count && (options.skipna || !seen_missing) {
                payload = payload.saturating_add(chosen.len() as u128);
            }
        } else {
            seen_missing = true;
        }
    }
    offsets.saturating_add(payload)
}

#[pymethods]
impl PyDataFrame {

    /// Element-wise membership in `values` -> a boolean frame (pandas `isin`),
    /// following `==` admission per column.
    pub(crate) fn isin(&self, py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<PyDataFrame> {
        let mut budget = MemoryBudget::tracked();
        let df = &self.data_view(&mut budget)?;
        let out = crate::isin::with_membership(values, &mut budget, |inputs, budget| {
            py.detach(|| df.isin_many_funded(inputs, budget))
        })?;
        PyDataFrame::plain_in(out, &budget)
    }
    /// Replace cells equal to `to_replace` with `value`, per column,
    /// dtype-preserving; a matched column that cannot hold the replacement raises.
    pub(crate) fn replace(
        &self,
        to_replace: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<PyDataFrame> {
        let mut budget = MemoryBudget::tracked();
        let frame = {
            let df = &self.data_view(&mut budget)?;
            let operand = CellScalar::of(to_replace)?;
            let replacement = CellScalar::of(value)?;
            operand.require_supported()?;
            replacement.require_supported()?;
            let mut replaced = ReplacedCells::new(&operand, &replacement);
            let role = "replace column plans";
            let mut olds_res = budget.try_reserve(0, role).map_err(pyerr)?;
            let mut olds =
                try_alloc_exact_vec::<Option<Column>>(df.width(), &mut olds_res, role)
                    .map_err(pyerr)?;
            for col in df.columns() {
                olds.push(replaced.matched(col.dtype(), &mut budget)?);
            }
            let mut plans_res = budget.try_reserve(0, role).map_err(pyerr)?;
            let mut plans =
                try_alloc_exact_vec(df.width(), &mut plans_res, role).map_err(pyerr)?;
            let mut floors_res = budget.try_reserve(0, role).map_err(pyerr)?;
            let mut floors =
                try_alloc_exact_vec::<u128>(df.width(), &mut floors_res, role).map_err(pyerr)?;
            let mut floor_cache: [Option<(ColumnIdentity, u128)>; 8] = [None; 8];
            let mut floor_cache_len = 0usize;
            for (col, old) in df.columns().iter().zip(olds.as_slice()) {
                let key = old.as_ref().map(|cell| replacement_key(cell, 0));
                let mut matched_any = false;
                let plan = col
                    .plan_replace(
                        move |i| key.as_ref().is_some_and(|k| replacement_key(col, i) == *k),
                        || {
                            matched_any = true;
                            replaced.written(col.dtype(), &mut budget)
                        },
                    )
                    .map_err(pyerr)??;
                let col_floor = if !matched_any {
                    0
                } else {
                    let id = col.storage_identity();
                    if let Some(&(_, cached)) = floor_cache[..floor_cache_len]
                        .iter()
                        .flatten()
                        .find(|(cid, _)| *cid == id)
                    {
                        cached
                    } else {
                        let computed = if let ColumnView::Str(sb, valid) = col.view() {
                            let written = replaced.written(col.dtype(), &mut budget)?;
                            let cell_valid = written.is_valid(0);
                            let cell_len = match written.view() {
                                ColumnView::Str(s, _) if cell_valid => s.get(0).len() as u128,
                                _ => 0,
                            };
                            let key_ref = old.as_ref().map(|cell| replacement_key(cell, 0));
                            let mut payload = 0u128;
                            for i in 0..col.len() {
                                let is_hit = key_ref
                                    .as_ref()
                                    .is_some_and(|k| replacement_key(col, i) == *k);
                                let len = if is_hit {
                                    cell_len
                                } else if valid.is_valid(i) {
                                    sb.get(i).len() as u128
                                } else {
                                    0
                                };
                                payload = payload.saturating_add(len);
                            }
                            ((col.len() as u128).saturating_add(1))
                                .saturating_mul(8)
                                .saturating_add(payload)
                        } else {
                            (col.len() as u128).saturating_mul(fixed_dtype_bytes(col.dtype()))
                        };
                        if floor_cache_len < floor_cache.len() {
                            floor_cache[floor_cache_len] = Some((id, computed));
                            floor_cache_len += 1;
                        }
                        computed
                    }
                };
                floors.push(col_floor);
                plans.push(plan);
            }
            let total_floor = floors.iter().copied().fold(0u128, u128::saturating_add);
            let mut preflight = budget
                .try_reserve(total_floor, "replacement values")
                .map_err(pyerr)?;
            let mut cols_res = budget.try_reserve(0, "replacement values").map_err(pyerr)?;
            let mut cols =
                try_alloc_exact_vec::<Column>(df.width(), &mut cols_res, "replacement values")
                    .map_err(pyerr)?;
            for (pos, plan) in plans.into_iter().enumerate() {
                preflight.shrink(floors[pos].min(u64::MAX as u128) as u64);
                cols.push(plan.run_funded(&budget).map_err(pyerr)?);
            }
            drop(preflight);
            drop(floors);
            drop(floors_res);
            drop(plans_res);
            drop(olds);
            drop(olds_res);
            drop(replaced);
            let cols_hold = cols_res.into_hold().map_err(pyerr)?;
            df.same_schema_funded(cols, cols_hold, df.index().clone(), &budget)
                .map_err(pyerr)?
        };
        PyDataFrame::plain_in(frame, &budget)
    }
    /// Linear interpolation per numeric column. Leading and trailing gaps stay missing.
    pub(crate) fn interpolate(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
        let mut budget = MemoryBudget::tracked();
        let df = &self.data_view(&mut budget)?;
        let out = py
            .detach(|| df.interpolate_funded(&budget))
            .map_err(pyerr)?;
        PyDataFrame::plain_in(out, &budget)
    }
    /// A fixed-window rolling aggregator over every numeric column (pandas
    /// `df.rolling(window, min_periods, center)`). Compatibility surface —
    /// prefer directives in live systems (see `Series.rolling`).
    #[pyo3(
        signature = (window, min_periods = None, center = false, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"),
        text_signature = "($self, window, min_periods=None, center=False, *, skipna=True, min_count=1, nan_policy='propagate')"
    )]
    pub(crate) fn rolling(
        &self,
        #[pyo3(from_py_with = crate::convert::extract_count)] window: crate::convert::PyCount,
        #[pyo3(from_py_with = crate::convert::extract_optional_count)] min_periods: Option<crate::convert::PyCount>,
        center: bool,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<PyRollingFrame> {
        let spec = crate::window::parse_rolling_spec(window, min_periods, center, skipna, min_count, nan_policy)?;
        Ok(PyRollingFrame {
            frame: self.data_view(&mut MemoryBudget::tracked())?.into_owned(),
            spec,
        })
    }
    /// An expanding (cumulative) aggregator over every numeric column.
    #[pyo3(
        signature = (min_periods = crate::convert::PyCount::Valid(1), *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"),
        text_signature = "($self, min_periods=1, *, skipna=True, min_count=1, nan_policy='propagate')"
    )]
    pub(crate) fn expanding(
        &self,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_periods: crate::convert::PyCount,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<PyExpandingFrame> {
        let spec = crate::window::parse_expanding_spec(min_periods, skipna, min_count, nan_policy)?;
        Ok(PyExpandingFrame {
            frame: self.data_view(&mut MemoryBudget::tracked())?.into_owned(),
            spec,
        })
    }
    /// An exponentially-weighted aggregator over every numeric column (pandas
    /// `ewm`: exactly one of com / span / halflife / alpha).
    #[pyo3(
        signature = (com = None, span = None, halflife = None, alpha = None, min_periods = crate::convert::PyCount::Valid(0), adjust = true, ignore_na = false, *, nan_policy = "propagate"),
        text_signature = "($self, com=None, span=None, halflife=None, alpha=None, min_periods=0, adjust=True, ignore_na=False, *, nan_policy='propagate')"
    )]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ewm(
        &self,
        #[pyo3(from_py_with = crate::convert::extract_optional_real)] com: Option<f64>,
        #[pyo3(from_py_with = crate::convert::extract_optional_real)] span: Option<f64>,
        #[pyo3(from_py_with = crate::convert::extract_optional_real)] halflife: Option<f64>,
        #[pyo3(from_py_with = crate::convert::extract_optional_real)] alpha: Option<f64>,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_periods: crate::convert::PyCount,
        adjust: bool,
        ignore_na: bool,
        nan_policy: &str,
    ) -> PyResult<PyEwmFrame> {
        let spec = crate::window::parse_ewm_spec(com, span, halflife, alpha, min_periods, adjust, ignore_na, nan_policy)?;
        Ok(PyEwmFrame {
            frame: self.data_view(&mut MemoryBudget::tracked())?.into_owned(),
            spec,
        })
    }

    /// Drop rows containing missing values, across every dtype (via the column
    /// validity). `how='any'` (default) drops a row if any column is missing
    /// there; `how='all'` only if every column is missing. An invalid `how`
    /// raises `ValueError`.
    #[pyo3(signature = (how = "any"))]
    pub(crate) fn dropna(&self, py: Python<'_>, how: &str) -> PyResult<PyDataFrame> {
        self.drop_special(py, how, "dropna", |col, row| !col.is_valid(row))
    }

    /// Drop rows containing valid NaN values.
    #[pyo3(signature = (how = "any"))]
    pub(crate) fn drop_nans(&self, py: Python<'_>, how: &str) -> PyResult<PyDataFrame> {
        self.drop_special(py, how, "drop_nans", Column::is_nan_at)
    }

    /// Identify valid IEEE NaN cells.
    pub(crate) fn isnan(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
        self.classify_floats(py, Column::isnan_funded)
    }

    /// Identify valid finite cells.
    pub(crate) fn isfinite(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
        self.classify_floats(py, Column::isfinite_funded)
    }

    /// Replace valid NaN cells in each column.
    pub(crate) fn fill_nan(&self, value: &Bound<'_, PyAny>) -> PyResult<PyDataFrame> {
        let mut budget = MemoryBudget::tracked();
        let df = self.data_view(&mut budget)?;
        let fill = FillScalar::of_frame(value)?;
        apply_column_op(&df, "fill NaN values", &budget, |_, col, b| {
            if col.nan_count() == 0 {
                if let Some(fill) = &fill {
                    if matches!(col.dtype(), volas_core::DType::F32 | volas_core::DType::F64) {
                        fill.with_replacement(col.dtype(), |_| Ok(()))?;
                    }
                }
                return Ok(col.clone());
            }
            match &fill {
                Some(fill) => fill.with_replacement(col.dtype(), |replacement| {
                    crate::series_support::fill_nan_selection_funded(col, replacement, b)
                        .map_err(pyerr)
                }),
                None => crate::series_support::fill_nan_selection_funded(
                    col,
                    volas_core::Replacement::Missing,
                    b,
                )
                .map_err(pyerr),
            }
        })
    }

    /// Replace missing values with `value` in every column (pandas `fillna`),
    /// dtype-preserving like the Series version: `value` is a typed scalar — a
    /// string fills a str column, a Timestamp / datetime string fills a datetime
    /// column, a number / bool fills the numeric family, and `volas.NA` is a no-op.
    /// A dense (no-hole) column is untouched (so a numeric `fillna(0)` over a mixed
    /// frame skips its holeless str / datetime columns); a column whose hole the
    /// fill can't take raises a `TypeError` (volas has no `object` dtype to mix
    /// types). For directional fill use `ffill` / `bfill` (pandas 3.0 removed
    /// `fillna(method=)`).
    #[pyo3(signature = (value, limit = None))]
    pub(crate) fn fillna(
        &self,
        value: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = crate::convert::extract_optional_count)] limit: Option<crate::convert::PyCount>,
    ) -> PyResult<PyDataFrame> {
        let mut budget = MemoryBudget::tracked();
        let view = self.data_view(&mut budget)?;
        // Per column, fill the missing cells with the typed scalar (str into str,
        // Timestamp / datetime string into datetime, number / bool into a numeric-
        // family column), mirroring the Series surface. A `volas.NA` fill is a
        // dtype-preserving no-op. A dense (no-hole) column is untouched, so a numeric
        // `fillna(0)` over a mixed frame skips its holeless str / datetime columns
        // and only rejects a column that actually has a hole the fill can't take
        // (no silent numeric -> non-numeric coercion). Atomic: every column is
        // resolved before any frame is built, so a rejected column mutates nothing.
        let limit = limit.map(|l| l.into_non_negative("limit")).transpose()?;
        // the fill is read once, whatever the data: a value that is no fill raises even
        // on a frame without holes
        let Some(fill) = FillScalar::of_frame(value)?.filter(|_| limit != Some(0)) else {
            return cells(&view, view.columns().to_vec());
        };
        let keep = volas_core::column::selection::Keep::ValidOrBeyondLimit { limit };
        let role = "filled frame bytes";
        let mut floors_res = budget.try_reserve(0, role).map_err(pyerr)?;
        let mut floors =
            try_alloc_exact_vec::<u128>(view.width(), &mut floors_res, role).map_err(pyerr)?;
        let mut cache: [Option<(ColumnIdentity, u128)>; 8] = [None; 8];
        let mut cache_len = 0usize;
        for c in view.columns() {
            let floor = if !c.has_missing() {
                0
            } else {
                let id = c.storage_identity();
                if let Some(&(_, cached)) = cache[..cache_len]
                    .iter()
                    .flatten()
                    .find(|(cid, _)| *cid == id)
                {
                    cached
                } else {
                    let computed =
                        crate::series_support::select_output_bytes(c, keep, Some(&fill))?;
                    if cache_len < cache.len() {
                        cache[cache_len] = Some((id, computed));
                        cache_len += 1;
                    }
                    computed
                }
            };
            floors.push(floor);
        }
        let out = apply_column_res_op_with_floors(
            &view,
            role,
            &floors,
            &budget,
            |_, c, res| {
                if c.has_missing() {
                    crate::series_support::select_funded(c, keep, Some(&fill), res)
                } else {
                    Ok(c.clone())
                }
            },
        );
        drop(floors);
        drop(floors_res);
        out
    }

    /// Forward-fill missing cells in every column (pandas `ffill`), dtype-aware.
    pub(crate) fn ffill(&self) -> PyResult<PyDataFrame> {
        self.fill_dir(true)
    }

    /// Backward-fill missing cells in every column (pandas `bfill`), dtype-aware.
    pub(crate) fn bfill(&self) -> PyResult<PyDataFrame> {
        self.fill_dir(false)
    }

    /// Round each numeric column to `decimals` places (any int): floats to the correctly
    /// rounded decimal (Python's `round`), ints integer-exact; other columns unchanged.
    #[pyo3(signature = (decimals = DecimalPlaces(0)), text_signature = "($self, /, decimals=0)")]
    pub(crate) fn round(&self, py: Python<'_>, decimals: DecimalPlaces) -> PyResult<PyDataFrame> {
        let decimals = decimals.0;
        let mut budget = MemoryBudget::tracked();
        let df = &self.data_view(&mut budget)?;
        // Round numeric columns dtype-preservingly; leave bool / str / datetime
        // untouched, like pandas df.round.
        py.detach(|| {
            let op = volas_core::UnaryOp::Round { decimals };
            apply_column_op_with_floor(
                df,
                "rounded frame bytes",
                &budget,
                |_, c| {
                    if c.dtype().is_numeric() && c.dtype() != DType::Bool {
                        (c.len() as u128).saturating_mul(fixed_dtype_bytes(c.dtype()))
                    } else {
                        0
                    }
                },
                |_, c, b| {
                    if c.dtype().is_numeric() {
                        c.unary_funded(op, b).map_err(pyerr)
                    } else {
                        Ok(c.clone())
                    }
                },
            )
        })
    }

    // --- column-wise numeric transforms (-> a new frame, dtype-preserving per
    // column, pandas df.cumsum() etc.). cumulatives / abs / clip keep dtype;
    // diff / shift / rank are always float. -------------------------------------

    /// Compute the running sum.
    #[pyo3(signature = (*, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn cumsum(
        &self,
        py: Python<'_>,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<PyDataFrame> {
        let options = crate::reduction::options(skipna, min_count, nan_policy)?;
        self.cumulative(py, volas_core::Reduction::Sum, options)
    }

    /// Compute the running product.
    #[pyo3(signature = (*, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn cumprod(
        &self,
        py: Python<'_>,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<PyDataFrame> {
        let options = crate::reduction::options(skipna, min_count, nan_policy)?;
        self.cumulative(py, volas_core::Reduction::Prod, options)
    }

    /// Compute the running minimum.
    #[pyo3(signature = (*, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn cummin(
        &self,
        py: Python<'_>,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<PyDataFrame> {
        let options = crate::reduction::options(skipna, min_count, nan_policy)?;
        self.cumulative(py, volas_core::Reduction::Min, options)
    }

    /// Compute the running maximum.
    #[pyo3(signature = (*, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn cummax(
        &self,
        py: Python<'_>,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<PyDataFrame> {
        let options = crate::reduction::options(skipna, min_count, nan_policy)?;
        self.cumulative(py, volas_core::Reduction::Max, options)
    }

    /// Column-wise absolute value (pandas `abs`), dtype-preserving.
    pub(crate) fn abs(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
        let mut budget = MemoryBudget::tracked();
        let df = &self.data_view(&mut budget)?;
        py.detach(|| {
            for col in df.columns() {
                col.require_numeric().map_err(pyerr)?;
            }
            apply_column_op_with_floor(
                df,
                "absolute frame bytes",
                &budget,
                |_, c| {
                    if c.dtype() == DType::Bool {
                        0
                    } else {
                        (c.len() as u128).saturating_mul(fixed_dtype_bytes(c.dtype()))
                    }
                },
                |_, c, b| c.unary_funded(volas_core::UnaryOp::Abs, b).map_err(pyerr),
            )
        })
    }
    /// Column-wise clip into `[lower, upper]`, promoting columns whose dtype
    /// cannot hold a bound to float64 (including bool bounds outside 0 and 1).
    #[pyo3(signature = (lower = None, upper = None))]
    pub(crate) fn clip(
        &self,
        py: Python<'_>,
        lower: Option<crate::convert::ClipBound>,
        upper: Option<crate::convert::ClipBound>,
    ) -> PyResult<PyDataFrame> {
        let (lower, upper) = crate::convert::clip_limits(lower, upper, || {
            let columns = self.inner.frame().columns();
            !columns.is_empty() && columns.iter().all(|col| col.dtype() == DType::Bool)
        })?;
        volas_core::ClipBound::validate_interval(lower, upper).map_err(pyerr)?;
        let mut budget = MemoryBudget::tracked();
        let df = &self.data_view(&mut budget)?;
        py.detach(|| {
            let is_nan_bound = |b: &volas_core::ClipBound| {
                matches!(b, volas_core::ClipBound::Float(v) | volas_core::ClipBound::WideInteger(v) if v.is_nan())
            };
            let lower_clean = lower.filter(|b| !is_nan_bound(b));
            let upper_clean = upper.filter(|b| !is_nan_bound(b));
            for col in df.columns() {
                if volas_core::ClipBound::output_dtype(col.dtype(), lower_clean, upper_clean)
                    .is_none()
                {
                    return Err(pyerr(volas_core::VolasError::DType(format!(
                        "cannot clip a {} column",
                        col.dtype()
                    ))));
                }
            }
            let op = volas_core::UnaryOp::Clip { lower, upper };
            apply_column_op_with_floor(
                df,
                "clipped frame bytes",
                &budget,
                |_, col| {
                    let out_dtype = volas_core::ClipBound::output_dtype(
                        col.dtype(),
                        lower_clean,
                        upper_clean,
                    )
                    .expect("validated clippable dtype above");
                    (col.len() as u128).saturating_mul(fixed_dtype_bytes(out_dtype))
                },
                |_, col, b| col.unary_funded(op, b).map_err(pyerr),
            )
        })
    }
    /// Column-wise discrete difference (pandas `diff`), dtype-preserving; the gap
    /// is missing (`volas.NA` across every dtype).
    #[pyo3(signature = (n = 1))]
    pub(crate) fn diff(&self, py: Python<'_>, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PyDataFrame> {
        let mut budget = MemoryBudget::tracked();
        let df = &self.data_view(&mut budget)?;
        py.detach(|| {
            for col in df.columns() {
                col.require_numeric().map_err(pyerr)?;
            }
            let op = volas_core::UnaryOp::Diff { n };
            apply_column_op_with_floor(
                df,
                "differenced frame bytes",
                &budget,
                |_, c| (c.len() as u128).saturating_mul(fixed_dtype_bytes(c.dtype())),
                |_, c, b| c.unary_funded(op, b).map_err(pyerr),
            )
        })
    }
    /// Column-wise shift by `n` rows (pandas `shift`), dtype-preserving; the
    /// vacated cells are missing (`volas.NA` across every dtype).
    #[pyo3(signature = (n = 1))]
    pub(crate) fn shift(&self, py: Python<'_>, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PyDataFrame> {
        let mut budget = MemoryBudget::tracked();
        let df = &self.data_view(&mut budget)?;
        py.detach(|| {
            let op = volas_core::UnaryOp::Shift { n };
            apply_column_op_with_floor(
                df,
                "shifted frame bytes",
                &budget,
                |_, c| {
                    let len = c.len();
                    match c.view() {
                        ColumnView::Str(sb, _) => {
                            let (src_start, src_end) = if n >= 0 {
                                (0, len.saturating_sub(n as usize))
                            } else {
                                (n.unsigned_abs().min(len), len)
                            };
                            let kept_off = ((src_end - src_start) as u128)
                                .saturating_add(1)
                                .saturating_mul(8);
                            let payload = sb
                                .slice_bytes(src_start, src_end)
                                .saturating_sub(kept_off);
                            ((len as u128).saturating_add(1))
                                .saturating_mul(8)
                                .saturating_add(payload)
                        }
                        _ => (len as u128).saturating_mul(fixed_dtype_bytes(c.dtype())),
                    }
                },
                |_, c, b| c.unary_funded(op, b).map_err(pyerr),
            )
        })
    }
    /// Column-wise rank (pandas `rank`); always float.
    #[pyo3(signature = (method = "average", ascending = true, pct = false))]
    pub(crate) fn rank(&self, py: Python<'_>, method: &str, ascending: bool, pct: bool) -> PyResult<PyDataFrame> {
        let method = crate::series_transform::rank_method(method)?;
        let mut budget = MemoryBudget::tracked();
        let df = &self.data_view(&mut budget)?;
        py.detach(|| {
            let op = volas_core::UnaryOp::Rank { method, ascending, pct };
            apply_column_op_with_floor(
                df,
                "ranked frame bytes",
                &budget,
                |_, col| (col.len() as u128).saturating_mul(8),
                |_, col, b| col.unary_funded(op, b).map_err(pyerr),
            )
        })
    }

    /// pandas `DataFrame.where`: keep each cell where `cond` is True, else `other`
    /// (a typed scalar, resolved per column like the Series surface; default /
    /// `volas.NA` is a dtype-preserving NA fill). `cond` is a same-shape boolean
    /// frame (e.g. from `isna`). The inverse is `mask`.
    #[pyo3(name = "where", signature = (cond, other = None))]
    pub(crate) fn where_(
        &self,
        cond: &PyDataFrame,
        other: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyDataFrame> {
        self.where_mask(cond, other, true)
    }

    /// pandas `DataFrame.mask`: replace each cell with `other` where `cond` is
    /// True, keep it elsewhere — the inverse of `where`.
    #[pyo3(signature = (cond, other = None))]
    pub(crate) fn mask(
        &self,
        cond: &PyDataFrame,
        other: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyDataFrame> {
        self.where_mask(cond, other, false)
    }

    /// Boolean mask of missing cells (every dtype via the column validity) -> a
    /// bool DataFrame (pandas `isna`).
    pub(crate) fn isna(&self) -> PyResult<PyDataFrame> {
        self.mask_na(true)
    }

    /// Boolean mask of present (valid) cells -> a bool DataFrame (pandas `notna`).
    pub(crate) fn notna(&self) -> PyResult<PyDataFrame> {
        self.mask_na(false)
    }
}

impl PyDataFrame {
    fn cumulative(
        &self, py: Python<'_>, operation: volas_core::Reduction, options: volas_core::ReductionOptions,
    ) -> PyResult<PyDataFrame> {
        let mut budget = MemoryBudget::tracked();
        let df = self.data_view(&mut budget)?;
        py.detach(|| {
            const ROLE: &str = "cumulative frame values";
            let is_extreme = matches!(
                operation,
                volas_core::Reduction::Min | volas_core::Reduction::Max
            );
            let mut has_utf8 = false;
            for col in df.columns() {
                if is_extreme && matches!(col.dtype(), DType::Utf8 | DType::Datetime) {
                    has_utf8 |= col.dtype() == DType::Utf8;
                } else {
                    col.require_numeric().map_err(pyerr)?;
                }
            }
            let fixed_floor = |col: &Column| -> u128 {
                let rows = col.len() as u128;
                if rows == 0 {
                    return 0;
                }
                let out_dtype = match (col.dtype(), operation) {
                    (DType::Bool, volas_core::Reduction::Sum | volas_core::Reduction::Prod) => {
                        DType::I64
                    }
                    (dtype, _) => dtype,
                };
                rows.saturating_mul(fixed_dtype_bytes(out_dtype))
            };
            if !has_utf8 {
                return apply_column_op_with_floor(
                    &df,
                    ROLE,
                    &budget,
                    |_, col| fixed_floor(col),
                    |_, col, b| {
                        col.cumulatively_reduce_funded(operation, options, b)
                            .map_err(pyerr)
                    },
                );
            }
            // M16(b): check O(1) metadata floor before scanning Utf8 values.
            let meta_floor = df.columns().iter().fold(0u128, |acc, col| {
                let bytes = if col.dtype() == DType::Utf8 {
                    (col.len() as u128).saturating_add(1).saturating_mul(8)
                } else {
                    fixed_floor(col)
                };
                acc.saturating_add(bytes)
            });
            let meta_probe = budget.try_reserve(meta_floor, ROLE).map_err(pyerr)?;
            drop(meta_probe);

            let want_max = operation == volas_core::Reduction::Max;
            let mut floors_res = budget.try_reserve(0, ROLE).map_err(pyerr)?;
            let mut floors =
                try_alloc_exact_vec::<u128>(df.width(), &mut floors_res, ROLE).map_err(pyerr)?;
            let mut cache: [Option<(ColumnIdentity, u128)>; 8] = [None; 8];
            let mut cache_len = 0usize;
            for col in df.columns() {
                let col_bytes = if col.dtype() == DType::Utf8 {
                    let id = col.storage_identity();
                    if let Some(&(_, cached)) = cache[..cache_len]
                        .iter()
                        .flatten()
                        .find(|(cid, _)| *cid == id)
                    {
                        cached
                    } else {
                        let computed = cumulative_str_output_bytes(col, want_max, options);
                        if cache_len < cache.len() {
                            cache[cache_len] = Some((id, computed));
                            cache_len += 1;
                        }
                        computed
                    }
                } else {
                    fixed_floor(col)
                };
                floors.push(col_bytes);
            }
            let out = apply_column_op_with_floor(
                &df,
                ROLE,
                &budget,
                |pos, _| floors[pos],
                |_, col, b| {
                    col.cumulatively_reduce_funded(operation, options, b)
                        .map_err(pyerr)
                },
            );
            drop(floors);
            drop(floors_res);
            out
        })
    }

    fn classify_floats(
        &self,
        py: Python<'_>,
        classify: fn(&Column, &MemoryBudget) -> volas_core::Result<Column>,
    ) -> PyResult<PyDataFrame> {
        let mut budget = MemoryBudget::tracked();
        let df = self.data_view(&mut budget)?;
        py.detach(|| {
            apply_column_op_with_floor(
                &df,
                "classified frame bytes",
                &budget,
                |_, col| col.len() as u128,
                |_, col, b| classify(col, b).map_err(pyerr),
            )
        })
    }

    fn drop_special(
        &self, py: Python<'_>, how: &str, operation: &str,
        special: impl Fn(&Column, usize) -> bool + Sync,
    ) -> PyResult<PyDataFrame> {
        if !matches!(how, "any" | "all") {
            return Err(crate::errors::val_err(format!(
                "{operation}: invalid how {how:?} (expected 'any' or 'all')"
            )));
        }
        let view = self.read()?;
        py.detach(|| {
            let mut budget = MemoryBudget::tracked();
            let phys = view.phys_range();
            let rows = view.rows();
            let cols = view.view().physical_frame().columns();
            if cols.is_empty() {
                let selection = crate::frame_derive::RowSel::range(0, rows);
                return self.derive_rows_in(&view, &selection, &mut budget);
            }
            let keep = |row| {
                let phys_row = phys.start + row;
                if how == "all" { cols.iter().any(|c| !special(c, phys_row)) }
                else { cols.iter().all(|c| !special(c, phys_row)) }
            };
            let selection = crate::frame_index::filtered_rows(rows, keep, &mut budget)?;
            self.derive_rows_in(&view, &selection, &mut budget)
        })
    }
}
