//! `DataFrame` column-wise transforms and missing-value handling
//! (cumulatives, diff/shift/rank, clip/round, fillna/ffill/where/mask, rolling/ewm).


use pyo3::prelude::*;
use volas_core::{Column, ColumnIdentity, DType, MemoryBudget};

use crate::cell_scalar::CellScalar;
use crate::convert::DecimalPlaces;
use crate::errors::pyerr;
use crate::frame::{cells, PyDataFrame};
use crate::frame_window::{PyEwmFrame, PyExpandingFrame, PyRollingFrame};
use crate::series_support::{select_output_bytes, FillScalar};
use crate::series_transform::{replacement_key, ReplacedCells};

/// Sum per-column output bytes with a 4-slot stack cache keyed on
/// `ColumnIdentity`, propagating any per-column validation error.
fn sum_column_bytes_checked(
    cols: &[Column],
    mut bytes_of: impl FnMut(&Column) -> PyResult<u128>,
) -> PyResult<u128> {
    let mut cache: [Option<(ColumnIdentity, u128)>; 4] = [None; 4];
    let mut next_slot = 0usize;
    let mut total = 0u128;
    for col in cols {
        let id = col.storage_identity();
        let bytes = if let Some((_, cached)) = cache.iter().flatten().find(|&&(k, _)| k == id) {
            *cached
        } else {
            let computed = bytes_of(col)?;
            cache[next_slot] = Some((id, computed));
            next_slot = (next_slot + 1) & 3;
            computed
        };
        total = total.saturating_add(bytes);
    }
    Ok(total)
}

/// Apply a column-wise operation across `df`. The frame owns the admission
/// ([`volas_core::DataFrame::map_columns`]): every column's planned output is
/// reserved at once before the first column is produced.
pub(crate) fn apply_column_op(
    df: &volas_core::DataFrame,
    role: &'static str,
    budget: &mut MemoryBudget,
    apply: impl FnMut(usize, &Column, &mut MemoryBudget) -> PyResult<Column>,
) -> PyResult<PyDataFrame> {
    let cols = df.map_columns(role, budget, apply).map_err(pyerr)??;
    cells(df, cols)
}

#[pymethods]
impl PyDataFrame {

    /// Element-wise membership in `values` -> a boolean frame (pandas `isin`),
    /// following `==` admission per column.
    pub(crate) fn isin(&self, py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<PyDataFrame> {
        let mut budget = MemoryBudget::host_default();
        let df = &self.data_view(&mut budget)?;
        let out = crate::isin::with_membership(values, &mut budget, |inputs, budget| {
            py.detach(|| df.isin_many(inputs, budget))
        })?;
        let live = volas_directive::live::LiveFrame::new_in(out, &mut budget)
            .map_err(crate::errors::service_pyerr)?;
        Ok(Self::from_live(live))
    }
    /// Replace cells equal to `to_replace` with `value`, per column,
    /// dtype-preserving; a matched column that cannot hold the replacement raises.
    pub(crate) fn replace(
        &self,
        to_replace: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<PyDataFrame> {
        let mut budget = MemoryBudget::host_default();
        let frame = {
            let mut scope = budget.scope();
            let df = &self.data_view(&mut scope)?;
            let mut preparation = scope.scope();
            let operand = CellScalar::of(to_replace)?;
            let replacement = CellScalar::of(value)?;
            operand.require_supported()?;
            replacement.require_supported()?;
            let mut replaced = ReplacedCells::new(&operand, &replacement);
            let role = "replace column plans";
            let ws = preparation.workspace(role);
            let mut olds = ws.vec(df.width()).map_err(pyerr)?;
            for col in df.columns() {
                olds.try_push(replaced.matched(col.dtype(), &mut preparation)?, &ws).map_err(pyerr)?;
            }
            let mut plans = ws.vec(df.width()).map_err(pyerr)?;
            for (col, old) in df.columns().iter().zip(olds.as_slice()) {
                let key = old.as_ref().map(|cell| replacement_key(cell, 0));
                let plan = col.plan_replace(
                    move |i| key.as_ref().is_some_and(|k| replacement_key(col, i) == *k),
                    || replaced.written(col.dtype(), &mut preparation),
                ).map_err(pyerr)??;
                plans.try_push(plan, &ws).map_err(pyerr)?;
            }
            let (plans_vec, _plans_owner) = plans.into_parts();
            let mut plans = plans_vec.into_iter();
            preparation.mark_transient();
            let cols = df.replace_cells_in_budget(
                |_, _| Ok(Ok::<_, PyErr>(plans.next().expect("one plan per column"))),
                &mut preparation,
            ).map_err(pyerr)??;
            drop(plans);
            drop(_plans_owner);
            drop(olds);
            drop(replaced);
            preparation.commit();
            let out = df.derive_new_series_columns(cols).map_err(pyerr)?;
            scope.commit();
            out
        };
        PyDataFrame::plain(frame)
    }
    /// Linear interpolation per numeric column. Leading and trailing gaps stay missing.
    pub(crate) fn interpolate(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
        let mut budget = MemoryBudget::host_default();
        let df = &self.data_view(&mut budget)?;
        let out = py
            .detach(|| df.interpolate_in_budget(&mut budget))
            .map_err(pyerr)?;
        PyDataFrame::plain(out)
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
            frame: self.data_view(&mut MemoryBudget::host_default())?.into_owned(),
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
            frame: self.data_view(&mut MemoryBudget::host_default())?.into_owned(),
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
            frame: self.data_view(&mut MemoryBudget::host_default())?.into_owned(),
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
        self.classify_floats(py, Column::isnan_in_budget)
    }

    /// Identify valid finite cells.
    pub(crate) fn isfinite(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
        self.classify_floats(py, Column::isfinite_in_budget)
    }

    /// Replace valid NaN cells in each column.
    pub(crate) fn fill_nan(&self, value: &Bound<'_, PyAny>) -> PyResult<PyDataFrame> {
        let mut budget = MemoryBudget::host_default();
        let df = self.data_view(&mut budget)?;
        let fill = FillScalar::of_frame(value)?;
        let cols = df.columns().iter().map(|col| {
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
                    col.fill_nan_in_budget(replacement, &mut budget).map_err(pyerr)
                }),
                None => col.fill_nan_in_budget(volas_core::Replacement::Missing, &mut budget).map_err(pyerr),
            }
        }).collect::<PyResult<Vec<_>>>()?;
        cells(&df, cols)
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
        let mut budget = MemoryBudget::host_default();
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
        let total_bytes = sum_column_bytes_checked(view.columns(), |c| {
            if !c.has_missing() {
                return Ok(0);
            }
            select_output_bytes(c, keep, Some(&fill))
        })?;
        let _ = budget
            .workspace("filled frame bytes")
            .reserve(view.height(), total_bytes)
            .map_err(pyerr)?;
        let cols = view.columns().iter().map(|c| {
            if c.has_missing() {
                crate::series_support::select_with_budget(c, keep, Some(&fill), &mut budget)
            } else {
                Ok(c.clone())
            }
        }).collect::<PyResult<Vec<_>>>()?;
        cells(&view, cols)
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
        let mut budget = MemoryBudget::host_default();
        let df = &self.data_view(&mut budget)?;
        // Round numeric columns dtype-preservingly; leave bool / str / datetime
        // untouched, like pandas df.round.
        py.detach(|| {
            apply_column_op(df, "rounded frame bytes", &mut budget, |_, c, _| {
                if c.dtype().is_numeric() {
                    c.round(decimals).map_err(pyerr)
                } else {
                    Ok(c.clone())
                }
            })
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
        let mut budget = MemoryBudget::host_default();
        let df = &self.data_view(&mut budget)?;
        py.detach(|| {
            apply_column_op(df, "absolute frame bytes", &mut budget, |_, c, _| {
                c.abs().map_err(pyerr)
            })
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
        let mut budget = MemoryBudget::host_default();
        let df = &self.data_view(&mut budget)?;
        py.detach(|| {
            let lower_clean = lower.filter(|b| !matches!(b, volas_core::ClipBound::Float(v) if v.is_nan()));
            let upper_clean = upper.filter(|b| !matches!(b, volas_core::ClipBound::Float(v) if v.is_nan()));
            let mut total_bytes = 0u128;
            for col in df.columns() {
                let out_dtype = volas_core::ClipBound::output_dtype(col.dtype(), lower_clean, upper_clean)
                    .ok_or_else(|| pyerr(volas_core::VolasError::DType(format!("cannot clip a {} column", col.dtype()))))?;
                total_bytes = total_bytes
                    .checked_add(crate::frame_input::fixed_bytes(out_dtype, col.len(), false))
                    .ok_or_else(|| pyerr(volas_core::materialization::capacity_overflow("clipped frame bytes")))?;
            }
            let _ = budget
                .workspace("clipped frame bytes")
                .reserve(df.height(), total_bytes)
                .map_err(pyerr)?;
            apply_column_op(
                df,
                "clipped frame bytes",
                &mut budget,
                |_, col, _| col.clip(lower, upper).map_err(pyerr),
            )
        })
    }
    /// Column-wise discrete difference (pandas `diff`), dtype-preserving; the gap
    /// is missing (`volas.NA` across every dtype).
    #[pyo3(signature = (n = 1))]
    pub(crate) fn diff(&self, py: Python<'_>, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PyDataFrame> {
        let mut budget = MemoryBudget::host_default();
        let df = &self.data_view(&mut budget)?;
        py.detach(|| {
            apply_column_op(df, "differenced frame bytes", &mut budget, |_, c, _| {
                c.diff(n).map_err(pyerr)
            })
        })
    }
    /// Column-wise shift by `n` rows (pandas `shift`), dtype-preserving; the
    /// vacated cells are missing (`volas.NA` across every dtype).
    #[pyo3(signature = (n = 1))]
    pub(crate) fn shift(&self, py: Python<'_>, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PyDataFrame> {
        let mut budget = MemoryBudget::host_default();
        let df = &self.data_view(&mut budget)?;
        py.detach(|| {
            apply_column_op(df, "shifted frame bytes", &mut budget, |_, c, _| {
                c.shift(n).map_err(pyerr)
            })
        })
    }
    /// Column-wise rank (pandas `rank`); always float.
    #[pyo3(signature = (method = "average", ascending = true, pct = false))]
    pub(crate) fn rank(&self, py: Python<'_>, method: &str, ascending: bool, pct: bool) -> PyResult<PyDataFrame> {
        let method = crate::series_transform::rank_method(method)?;
        let mut budget = MemoryBudget::host_default();
        let df = &self.data_view(&mut budget)?;
        py.detach(|| {
            apply_column_op(df, "ranked frame bytes", &mut budget, |_, col, _| {
                col.rank(method, ascending, pct).map_err(pyerr)
            })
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
        let mut budget = MemoryBudget::host_default();
        let df = self.data_view(&mut budget)?;
        py.detach(|| {
            let role = "cumulative frame values";
            let mut total_bytes = 0u128;
            for col in df.columns() {
                let col_bytes = match operation {
                    volas_core::Reduction::Sum | volas_core::Reduction::Prod => {
                        let out_dtype = match col.dtype() {
                            DType::Bool | DType::I32 | DType::I64 => DType::I64,
                            DType::F32 => DType::F32,
                            DType::F64 => DType::F64,
                            _ => continue,
                        };
                        let nullable = !col.is_empty() && (col.has_missing() || options.min_count > 1);
                        crate::frame_input::fixed_bytes(out_dtype, col.len(), nullable)
                    }
                    volas_core::Reduction::Min | volas_core::Reduction::Max => {
                        if col.dtype() == DType::Utf8 {
                            col.storage_bytes()
                        } else {
                            let nullable = !col.is_empty() && (col.has_missing() || options.min_count > 1);
                            crate::frame_input::fixed_bytes(col.dtype(), col.len(), nullable)
                        }
                    }
                    _ => 0,
                };
                total_bytes = total_bytes
                    .checked_add(col_bytes)
                    .ok_or_else(|| pyerr(volas_core::materialization::capacity_overflow(role)))?;
            }
            let _ = budget.workspace(role).reserve(df.height(), total_bytes).map_err(pyerr)?;
            apply_column_op(&df, role, &mut budget, |_, col, budget| {
                col.cumulatively_reduce(operation, options, budget).map_err(pyerr)
            })
        })
    }

    fn classify_floats(
        &self,
        py: Python<'_>,
        classify: fn(&Column, &mut volas_core::MemoryBudget) -> volas_core::Result<Column>,
    ) -> PyResult<PyDataFrame> {
        let mut budget = MemoryBudget::host_default();
        let df = self.data_view(&mut budget)?;
        py.detach(|| {
            let cols = df.columns().iter().map(|col| classify(col, &mut budget).map_err(pyerr))
                .collect::<PyResult<Vec<_>>>()?;
            cells(&df, cols)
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
            let mut budget = MemoryBudget::host_default();
            let phys = view.phys_range();
            let rows = view.rows();
            let cols = view.view().physical_frame().columns();
            let keep = |row| {
                if cols.is_empty() {
                    return true;
                }
                let phys_row = phys.start + row;
                if how == "all" { cols.iter().any(|c| !special(c, phys_row)) }
                else { cols.iter().all(|c| !special(c, phys_row)) }
            };
            let selection = crate::frame_index::filtered_rows(rows, keep, &budget)?;
            self.derive_rows_in(&view, &selection, &mut budget)
        })
    }
}
