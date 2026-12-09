//! `DataFrame` column-wise transforms and missing-value handling
//! (cumulatives, diff/shift/rank, clip/round, fillna/ffill/where/mask, rolling/ewm).


use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use volas_core::{Column, ColumnIdentity, DType, UnaryOp};

#[allow(unused_imports)]
use crate::*;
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
    op: volas_core::ColumnOp,
    role: &'static str,
    apply: impl FnMut(usize, &Column) -> PyResult<Column>,
) -> PyResult<PyDataFrame> {
    let cols = df.map_columns(op, role, apply).map_err(pyerr)??;
    cells(df, cols)
}

#[pymethods]
impl PyDataFrame {

    /// Element-wise membership in `values` -> a boolean frame (pandas `isin`).
    pub(crate) fn isin(&self, values: &Bound<'_, PyAny>) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        let probe = pyany_to_column(values, None)?;
        let keys = crate::series_transform::membership_keys(&probe)?;
        apply_column_op(df, volas_core::ColumnOp::IsIn, "membership frame bytes", |position, _| {
            Ok(PySeries { inner: df.series_at(position) }.isin_keys(&keys)?.inner.into_data())
        })
    }
    /// Replace cells equal to `to_replace` with `value`, per column,
    /// dtype-preserving; a matched column that cannot hold the replacement raises.
    pub(crate) fn replace(
        &self,
        to_replace: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        let operand = CellScalar::of(to_replace)?;
        let replacement = CellScalar::of(value)?;
        operand.require_supported()?;
        replacement.require_supported()?;
        let mut replaced = ReplacedCells::new(&operand, &replacement);
        let olds = df
            .columns()
            .iter()
            .map(|c| replaced.matched(c.dtype()))
            .collect::<PyResult<Vec<_>>>()?;
        let keys: Vec<_> = olds.iter().map(|old| old.as_ref().map(|o| replacement_key(o, 0))).collect();
        let cols = df
            .replace_cells(|pos, col| {
                let key = &keys[pos];
                col.plan_replace(move |i| key.as_ref().is_some_and(|k| replacement_key(col, i) == *k), || replaced.written(col.dtype()))
            })
            .map_err(pyerr)??;
        cells(df, cols)
    }
    /// Linear interpolation per numeric column. Leading and trailing gaps stay missing.
    pub(crate) fn interpolate(&self) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        let plan = volas_core::ColumnOpPlan::for_columns(
            df.columns(), volas_core::ColumnOp::Interpolate, "interpolated frame bytes",
        );
        let mut budget = volas_core::MemoryBudget::host_default();
        let mut admitted = plan.admit(&mut budget).map_err(pyerr)?;
        let cols = df.columns().iter().enumerate().map(|(pos, col)| {
            let slot = admitted.slot(pos);
            col.interpolate_admitted(admitted.plan_mut(), slot).map_err(pyerr)
        }).collect::<PyResult<Vec<_>>>()?;
        admitted.finish();
        cells(df, cols)
    }
    /// A fixed-window rolling aggregator over every numeric column (pandas
    /// `df.rolling(window, min_periods, center)`). Compatibility surface —
    /// prefer directives in live systems (see `Series.rolling`).
    #[pyo3(signature = (window, min_periods = None, center = false, *, skipna = true, min_count = 1, nan_policy = "propagate"))]
    pub(crate) fn rolling(
        &self,
        #[pyo3(from_py_with = crate::convert::extract_integer)] window: i64,
        #[pyo3(from_py_with = crate::convert::extract_optional_integer)] min_periods: Option<i64>,
        center: bool,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<PyRollingFrame> {
        if window < 1 {
            return Err(PyValueError::new_err("rolling window must be >= 1"));
        }
        if let Some(m) = min_periods {
            non_negative("min_periods", m)?;
        }
        if min_periods.is_some_and(|m| m > window) {
            return Err(PyValueError::new_err("min_periods must be <= window"));
        }
        let options = crate::reduction::options(skipna, min_count, nan_policy)?;
        Ok(PyRollingFrame {
            frame: self.read()?.into_owned(),
            spec: crate::window::WinSpec {
                window: window as usize,
                min_periods: min_periods.unwrap_or(window) as usize,
                center,
                options,
            },
        })
    }
    /// An expanding (cumulative) aggregator over every numeric column.
    #[pyo3(signature = (min_periods = 1, *, skipna = true, min_count = 1, nan_policy = "propagate"))]
    pub(crate) fn expanding(
        &self,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_periods: i64,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<PyExpandingFrame> {
        non_negative("min_periods", min_periods)?;
        let options = crate::reduction::options(skipna, min_count, nan_policy)?;
        Ok(PyExpandingFrame {
            frame: self.read()?.into_owned(),
            spec: crate::window::WinSpec {
                window: usize::MAX,
                min_periods: min_periods as usize,
                center: false,
                options,
            },
        })
    }
    /// An exponentially-weighted aggregator over every numeric column (pandas
    /// `ewm`: exactly one of com / span / halflife / alpha).
    #[pyo3(signature = (com = None, span = None, halflife = None, alpha = None, min_periods = 0, adjust = true, ignore_na = false, *, nan_policy = "propagate"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ewm(
        &self,
        #[pyo3(from_py_with = crate::convert::extract_optional_real)] com: Option<f64>,
        #[pyo3(from_py_with = crate::convert::extract_optional_real)] span: Option<f64>,
        #[pyo3(from_py_with = crate::convert::extract_optional_real)] halflife: Option<f64>,
        #[pyo3(from_py_with = crate::convert::extract_optional_real)] alpha: Option<f64>,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_periods: i64,
        adjust: bool,
        ignore_na: bool,
        nan_policy: &str,
    ) -> PyResult<PyEwmFrame> {
        let min_periods = non_negative("min_periods", min_periods)?;
        let alpha = crate::window::resolve_alpha(com, span, halflife, alpha)?;
        let nan_policy = crate::reduction::nan_policy(nan_policy)?;
        Ok(PyEwmFrame {
            frame: self.read()?.into_owned(),
            alpha,
            adjust,
            clock: crate::reduction::clock(ignore_na),
            nan_policy,
            min_periods,
        })
    }

    /// Drop rows containing missing values, across every dtype (via the column
    /// validity). `how='any'` (default) drops a row if any column is missing
    /// there; `how='all'` only if every column is missing. An invalid `how`
    /// raises `ValueError`.
    #[pyo3(signature = (how = "any"))]
    pub(crate) fn dropna(&self, how: &str) -> PyResult<PyDataFrame> {
        self.drop_special(how, "dropna", |col, row| !col.is_valid(row), Column::na_count)
    }

    /// Drop rows containing valid NaN values.
    #[pyo3(signature = (how = "any"))]
    pub(crate) fn drop_nans(&self, how: &str) -> PyResult<PyDataFrame> {
        self.drop_special(how, "drop_nans", is_nan_at, Column::nan_count)
    }

    /// Identify valid IEEE NaN cells.
    pub(crate) fn isnan(&self) -> PyResult<PyDataFrame> {
        self.classify_floats(Column::isnan_in_budget)
    }

    /// Identify valid finite cells.
    pub(crate) fn isfinite(&self) -> PyResult<PyDataFrame> {
        self.classify_floats(Column::isfinite_in_budget)
    }

    /// Replace valid NaN cells in each column.
    pub(crate) fn fill_nan(&self, value: &Bound<'_, PyAny>) -> PyResult<PyDataFrame> {
        let df = self.data_view()?;
        let fill = FillScalar::of_frame(value)?;
        let mut budget = volas_core::MemoryBudget::host_default();
        let cols = df.columns().iter().map(|col| {
            if col.nan_count() == 0 {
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
        #[pyo3(from_py_with = crate::convert::extract_optional_integer)] limit: Option<i64>,
    ) -> PyResult<PyDataFrame> {
        let view = self.data_view()?;
        // Per column, fill the missing cells with the typed scalar (str into str,
        // Timestamp / datetime string into datetime, number / bool into a numeric-
        // family column), mirroring the Series surface. A `volas.NA` fill is a
        // dtype-preserving no-op. A dense (no-hole) column is untouched, so a numeric
        // `fillna(0)` over a mixed frame skips its holeless str / datetime columns
        // and only rejects a column that actually has a hole the fill can't take
        // (no silent numeric -> non-numeric coercion). Atomic: every column is
        // resolved before any frame is built, so a rejected column mutates nothing.
        let limit = limit.map(|l| non_negative("limit", l)).transpose()?;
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
        volas_core::admit_bytes(view.height(), total_bytes, "filled frame bytes").map_err(pyerr)?;
        let cols = view.columns().iter().map(|c| {
            if c.has_missing() {
                fill.apply_keep(c, keep)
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
    pub(crate) fn round(&self, decimals: DecimalPlaces) -> PyResult<PyDataFrame> {
        let decimals = decimals.0;
        let df = &self.data_view()?;
        // Round numeric columns dtype-preservingly; leave bool / str / datetime
        // untouched, like pandas df.round.
        apply_column_op(df, volas_core::ColumnOp::Unary(UnaryOp::Round { decimals }), "rounded frame bytes", |_, c| {
            if c.dtype().is_numeric() {
                c.round(decimals).map_err(pyerr)
            } else {
                Ok(c.clone())
            }
        })
    }

    // --- column-wise numeric transforms (-> a new frame, dtype-preserving per
    // column, pandas df.cumsum() etc.). cumulatives / abs / clip keep dtype;
    // diff / shift / rank are always float. -------------------------------------

    /// Compute the running sum.
    #[pyo3(signature = (*, skipna = true, min_count = 1, nan_policy = "propagate"))]
    pub(crate) fn cumsum(
        &self,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<PyDataFrame> {
        let options = crate::reduction::options(skipna, min_count, nan_policy)?;
        self.cumulative(volas_core::Reduction::Sum, options)
    }

    /// Compute the running product.
    #[pyo3(signature = (*, skipna = true, min_count = 1, nan_policy = "propagate"))]
    pub(crate) fn cumprod(
        &self,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<PyDataFrame> {
        let options = crate::reduction::options(skipna, min_count, nan_policy)?;
        self.cumulative(volas_core::Reduction::Prod, options)
    }

    /// Compute the running minimum.
    #[pyo3(signature = (*, skipna = true, min_count = 1, nan_policy = "propagate"))]
    pub(crate) fn cummin(
        &self,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<PyDataFrame> {
        let options = crate::reduction::options(skipna, min_count, nan_policy)?;
        self.cumulative(volas_core::Reduction::Min, options)
    }

    /// Compute the running maximum.
    #[pyo3(signature = (*, skipna = true, min_count = 1, nan_policy = "propagate"))]
    pub(crate) fn cummax(
        &self,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<PyDataFrame> {
        let options = crate::reduction::options(skipna, min_count, nan_policy)?;
        self.cumulative(volas_core::Reduction::Max, options)
    }

    /// Column-wise absolute value (pandas `abs`), dtype-preserving.
    pub(crate) fn abs(&self) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        apply_column_op(df, volas_core::ColumnOp::Unary(UnaryOp::Abs), "absolute frame bytes", |position, _| {
            Ok(PySeries { inner: df.series_at(position) }.abs()?.inner.into_data())
        })
    }
    /// Column-wise clip into `[lower, upper]`, promoting columns whose dtype
    /// cannot hold a bound to float64 (including bool bounds outside 0 and 1).
    #[pyo3(signature = (lower = None, upper = None))]
    pub(crate) fn clip(
        &self,
        lower: Option<crate::convert::ClipBound>,
        upper: Option<crate::convert::ClipBound>,
    ) -> PyResult<PyDataFrame> {
        let (lower, upper) = crate::convert::clip_limits(lower, upper, || {
            let columns = self.inner.columns();
            !columns.is_empty() && columns.iter().all(|col| col.dtype() == DType::Bool)
        })?;
        volas_core::ClipBound::validate_interval(lower, upper).map_err(pyerr)?;
        let df = &self.data_view()?;
        apply_column_op(
            df,
            volas_core::ColumnOp::Unary(UnaryOp::Clip { lower, upper }),
            "clipped frame bytes",
            |_, col| col.clip(lower, upper).map_err(pyerr),
        )
    }
    /// Column-wise discrete difference (pandas `diff`), dtype-preserving; the gap
    /// is missing (`volas.NA` for int/bool).
    #[pyo3(signature = (n = 1))]
    pub(crate) fn diff(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        apply_column_op(df, volas_core::ColumnOp::Unary(UnaryOp::Diff { n }), "differenced frame bytes", |position, _| {
            Ok(PySeries { inner: df.series_at(position) }.diff(n)?.inner.into_data())
        })
    }
    /// Column-wise shift by `n` rows (pandas `shift`), dtype-preserving; the
    /// vacated cells are missing (`volas.NA` for int/bool).
    #[pyo3(signature = (n = 1))]
    pub(crate) fn shift(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        apply_column_op(df, volas_core::ColumnOp::Unary(UnaryOp::Shift { n }), "shifted frame bytes", |_, c| {
            c.shift(n).map_err(pyerr)
        })
    }
    /// Column-wise rank (pandas `rank`); always float.
    #[pyo3(signature = (method = "average", ascending = true, pct = false))]
    pub(crate) fn rank(&self, method: &str, ascending: bool, pct: bool) -> PyResult<PyDataFrame> {
        let method = crate::series_transform::rank_method(method)?;
        let df = &self.data_view()?;
        let op = UnaryOp::Rank { method, ascending, pct };
        apply_column_op(df, volas_core::ColumnOp::Unary(op), "ranked frame bytes", |_, col| {
            col.rank(method, ascending, pct).map_err(pyerr)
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
        &self, operation: volas_core::Reduction, options: volas_core::ReductionOptions,
    ) -> PyResult<PyDataFrame> {
        use volas_core::{ColumnOp, ColumnOpPlan, Reduction};

        let df = self.data_view()?;
        let mut budget = volas_core::MemoryBudget::host_default();
        let role = "cumulative frame values";
        let plan = match operation {
            Reduction::Sum | Reduction::Prod => {
                let op = if operation == Reduction::Sum { UnaryOp::CumSum } else { UnaryOp::CumProd };
                Some(ColumnOpPlan::for_columns(df.columns(), ColumnOp::Unary(op), role))
            }
            Reduction::Min | Reduction::Max => Some(ColumnOpPlan::for_cumulative_extremes(
                df.columns(), operation == Reduction::Max, options, &budget, role,
            ).map_err(pyerr)?),
            _ => None,
        };
        if let Some(plan) = plan {
            // The per-column reduction still admits its own mask and scratch.
            budget.check_transient(df.height(), plan.persistent_bytes(), role).map_err(pyerr)?;
        }
        let cols = df.columns().iter().map(|col| {
            crate::reduction::cumulative(col, operation, options, &mut budget)
        }).collect::<PyResult<Vec<_>>>()?;
        cells(&df, cols)
    }

    fn classify_floats(
        &self,
        classify: fn(&Column, &mut volas_core::MemoryBudget) -> volas_core::Result<Column>,
    ) -> PyResult<PyDataFrame> {
        let df = self.data_view()?;
        let mut budget = volas_core::MemoryBudget::host_default();
        let cols = df.columns().iter().map(|col| classify(col, &mut budget).map_err(pyerr))
            .collect::<PyResult<Vec<_>>>()?;
        cells(&df, cols)
    }

    fn drop_special(
        &self, how: &str, operation: &str,
        special: impl Fn(&Column, usize) -> bool,
        count: impl Fn(&Column) -> usize,
    ) -> PyResult<PyDataFrame> {
        if !matches!(how, "any" | "all") {
            return Err(PyValueError::new_err(format!(
                "{operation}: invalid how {how:?} (expected 'any' or 'all')"
            )));
        }
        let view = self.read()?;
        let cols = view.columns();
        let all = how == "all";
        if cols.is_empty() || (if all { cols.iter().any(|c| count(c) == 0) }
                              else { cols.iter().all(|c| count(c) == 0) }) {
            return self.derive_rows(&view, &RowSel::range(0, view.rows()));
        }
        let keep = |row| {
            if all { cols.iter().any(|c| !special(c, row)) }
            else { cols.iter().all(|c| !special(c, row)) }
        };
        let selected = (0..view.rows()).filter(|&row| keep(row)).count();
        let mut positions = volas_core::reserve_rows(selected, "filtered frame rows").map_err(pyerr)?;
        positions.extend((0..view.rows()).filter(|&row| keep(row)));
        self.derive_rows(&view, &RowSel::Positions(positions))
    }
}
