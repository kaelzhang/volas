//! `DataFrame` column-wise transforms and missing-value handling
//! (cumulatives, diff/shift/rank, clip/round, fillna/ffill/where/mask, rolling/ewm).


use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use volas_core::{Column, ColumnIdentity, ColumnView, DType};

#[allow(unused_imports)]
use crate::*;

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

/// Exact output bytes for replacing cells matching `operand` with `replacement`
/// in `col` (0 when no cell matches), validating the replacement when matched.
fn replace_column_bytes(
    col: &Column,
    operand: &CellScalar<'_, '_>,
    replacement: &CellScalar<'_, '_>,
) -> PyResult<u128> {
    let n = col.len();
    let dtype = col.dtype();
    let old = if operand.is_na()? {
        Column::na_of(dtype, 1).map_err(pyerr)?
    } else if dtype == DType::Datetime {
        match operand.datetime_candidate() {
            None => return Ok(0),
            Some(Err(_)) if operand.is_text() => return Ok(0),
            Some(instant) => Column::datetime(vec![instant?]),
        }
    } else if operand.is_instant() || (dtype == DType::Utf8) != operand.is_text() {
        return Ok(0);
    } else {
        operand.comparison(dtype, 1)?
    };
    let old_key = cell_key(&old, 0);
    let mut matched = 0usize;
    for i in 0..n {
        if cell_key(col, i) == old_key {
            matched += 1;
        }
    }
    if matched == 0 {
        return Ok(0);
    }
    let newc = replacement.write(dtype)?;
    if let ColumnView::Str(buf, validity) = col.view() {
        let new_len = match newc.view() {
            ColumnView::Str(nb, nv) if nv.is_valid(0) => nb.get(0).len() as u128,
            _ => 0,
        };
        let (off, _) = buf.buffers();
        let off = off.as_slice();
        let mut payload = 0u128;
        for i in 0..n {
            if cell_key(col, i) == old_key {
                payload = payload.saturating_add(new_len);
            } else if validity.is_valid(i) {
                payload = payload.saturating_add((off[i + 1] - off[i]) as u128);
            }
        }
        return Ok(volas_core::BufferKind::StrColumn {
            rows: n,
            spare_rows: 0,
            payload_bytes: payload,
            spare_bytes: 0,
            validity: volas_core::ValiditySpec::Bitmap { rows: n },
        }
        .bytes());
    }
    let nullable = matches!(dtype, DType::I64 | DType::I32 | DType::Bool);
    Ok(volas_core::BufferKind::FixedColumn {
        dtype,
        rows: n,
        spare: 0,
        validity: if nullable && (col.has_missing() || !newc.is_valid(0)) {
            volas_core::ValiditySpec::Bitmap { rows: n }
        } else {
            volas_core::ValiditySpec::None
        },
    }
    .bytes())
}

/// Admit a column-wise operation across `df` with a single [`volas_core::ColumnOpPlan`]
/// and audit every produced output column against its planned slot.
pub(crate) fn apply_column_op(
    df: &volas_core::DataFrame,
    op: volas_core::ColumnOp,
    role: &'static str,
    mut apply: impl FnMut(usize, &Column) -> PyResult<Column>,
) -> PyResult<PyDataFrame> {
    let plan = volas_core::ColumnOpPlan::for_columns(df.columns(), op, role);
    let mut budget = volas_core::MemoryBudget::host_default();
    let mut admitted = plan.admit(&mut budget).map_err(pyerr)?;
    let mut cols = Vec::with_capacity(df.width());
    for (pos, col) in df.columns().iter().enumerate() {
        let out = apply(pos, col)?;
        admitted.record_output(pos, col, &out);
        cols.push(out);
    }
    admitted.finish();
    cells(df, cols)
}

#[pymethods]
impl PyDataFrame {

    /// Element-wise membership in `values` -> a boolean frame (pandas `isin`).
    pub(crate) fn isin(&self, values: &Bound<'_, PyAny>) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        let probe = pyany_to_column(values)?;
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
        let total = sum_column_bytes_checked(df.columns(), |c| {
            replace_column_bytes(c, &operand, &replacement)
        })?;
        volas_core::admit_bytes(df.height(), total, "replaced frame bytes").map_err(pyerr)?;
        let cols = (0..df.width())
            .map(|position| {
                Ok(PySeries { inner: df.series_at(position) }
                    .replace(to_replace, value)?
                    .inner
                    .into_data())
            })
            .collect::<PyResult<Vec<_>>>()?;
        cells(df, cols)
    }
    /// Linear interpolation per numeric column. Leading and trailing gaps stay missing.
    pub(crate) fn interpolate(&self) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        apply_column_op(df, volas_core::ColumnOp::Interpolate, "interpolated frame bytes", |position, _| {
            Ok(PySeries { inner: df.series_at(position) }.interpolate()?.inner.into_data())
        })
    }
    /// A fixed-window rolling aggregator over every numeric column (pandas
    /// `df.rolling(window, min_periods, center)`). Compatibility surface —
    /// prefer directives in live systems (see `Series.rolling`).
    #[pyo3(signature = (window, min_periods = None, center = false))]
    pub(crate) fn rolling(
        &self,
        #[pyo3(from_py_with = crate::convert::extract_integer)] window: i64,
        #[pyo3(from_py_with = crate::convert::extract_optional_integer)] min_periods: Option<i64>,
        center: bool,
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
        Ok(PyRollingFrame {
            frame: self.read()?.into_owned(),
            window: window as usize,
            min_periods: min_periods.unwrap_or(window) as usize,
            center,
        })
    }
    /// An expanding (cumulative) aggregator over every numeric column.
    #[pyo3(signature = (min_periods = 1))]
    pub(crate) fn expanding(
        &self,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_periods: i64,
    ) -> PyResult<PyExpandingFrame> {
        non_negative("min_periods", min_periods)?;
        Ok(PyExpandingFrame {
            frame: self.read()?.into_owned(),
            min_periods: min_periods as usize,
        })
    }
    /// An exponentially-weighted aggregator over every numeric column (pandas
    /// `ewm`: exactly one of com / span / halflife / alpha).
    #[pyo3(signature = (com = None, span = None, halflife = None, alpha = None, min_periods = 0, adjust = true, ignore_na = false))]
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
    ) -> PyResult<PyEwmFrame> {
        non_negative("min_periods", min_periods)?;
        Ok(PyEwmFrame {
            frame: self.read()?.into_owned(),
            alpha: crate::window::resolve_alpha(com, span, halflife, alpha)?,
            adjust,
            ignore_na,
            min_periods: min_periods as usize,
        })
    }

    /// Drop rows containing missing values, across every dtype (via the column
    /// validity). `how='any'` (default) drops a row if any column is missing
    /// there; `how='all'` only if every column is missing. An invalid `how`
    /// raises `ValueError`.
    #[pyo3(signature = (how = "any"))]
    pub(crate) fn dropna(&self, how: &str) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        if how != "any" && how != "all" {
            return Err(PyValueError::new_err(format!(
                "dropna: invalid `how` {how:?} (expected 'any' or 'all')"
            )));
        }
        let df = view.as_ref();
        let cols = df.columns();
        let all = how == "all";
        // The common case preserves a contiguous slice without a row scan or
        // a temporary vector of positions.
        let keep_every_row = cols.is_empty() || (df.height() != 0 && if all {
            cols.iter().any(|c| !c.has_missing())
        } else {
            !cols.iter().any(Column::has_missing)
        });
        let rows = if keep_every_row {
            RowSel::range(0, df.height())
        } else {
            RowSel::Positions((0..df.height())
                .filter(|&i| if all { cols.iter().any(|c| c.is_valid(i)) }
                             else { cols.iter().all(|c| c.is_valid(i)) })
                .collect())
        };
        self.derive_rows(&view, &rows)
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
        let fill = FillScalar::of_frame(value)?;
        if limit == Some(0) {
            return cells(&view, view.columns().to_vec());
        }
        let total_bytes = sum_column_bytes_checked(view.columns(), |c| {
            if !c.has_missing() {
                return Ok(0);
            }
            let mut budget = limit.unwrap_or(usize::MAX);
            crate::series_support::select_output_bytes(c, fill.as_ref(), |i| {
                if c.is_valid(i) {
                    true
                } else if budget > 0 {
                    budget -= 1;
                    false
                } else {
                    true
                }
            })
        })?;
        volas_core::admit_bytes(view.height(), total_bytes, "filled frame bytes").map_err(pyerr)?;
        let cols = view
            .columns()
            .iter()
            .map(|c| -> PyResult<Column> {
                if !c.has_missing() {
                    return Ok(c.clone());
                }
                let n = c.len();
                let kd = c.dtype();
                // `limit` caps how many leading holes are filled, PER COLUMN
                // (pandas semantics); a hole beyond the budget stays missing.
                let mut budget = limit.unwrap_or(usize::MAX);
                let keep: Vec<bool> = (0..n)
                    .map(|i| {
                        if c.is_valid(i) {
                            true
                        } else if budget > 0 {
                            budget -= 1;
                            false
                        } else {
                            true
                        }
                    })
                    .collect();
                match &fill {
                    Some(fill) => fill.apply(c, &keep),
                    None => c.select(&keep, &Column::na_of(kd, n).map_err(pyerr)?, kd).map_err(pyerr),
                }
            })
            .collect::<PyResult<Vec<_>>>()?;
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
        apply_column_op(df, volas_core::ColumnOp::Round { decimals }, "rounded frame bytes", |_, c| {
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

    /// Column-wise cumulative sum (pandas `cumsum`), dtype-preserving.
    pub(crate) fn cumsum(&self) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        apply_column_op(df, volas_core::ColumnOp::CumSum, "cumulative frame bytes", |position, _| {
            Ok(PySeries { inner: df.series_at(position) }.cumsum()?.inner.into_data())
        })
    }
    /// Column-wise cumulative maximum (pandas `cummax`).
    pub(crate) fn cummax(&self) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        apply_column_op(df, volas_core::ColumnOp::CumMax, "cumulative frame bytes", |position, _| {
            Ok(PySeries { inner: df.series_at(position) }.cummax()?.inner.into_data())
        })
    }
    /// Column-wise cumulative minimum (pandas `cummin`).
    pub(crate) fn cummin(&self) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        apply_column_op(df, volas_core::ColumnOp::CumMin, "cumulative frame bytes", |position, _| {
            Ok(PySeries { inner: df.series_at(position) }.cummin()?.inner.into_data())
        })
    }
    /// Column-wise cumulative product (pandas `cumprod`).
    pub(crate) fn cumprod(&self) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        apply_column_op(df, volas_core::ColumnOp::CumProd, "cumulative frame bytes", |position, _| {
            Ok(PySeries { inner: df.series_at(position) }.cumprod()?.inner.into_data())
        })
    }
    /// Column-wise absolute value (pandas `abs`), dtype-preserving.
    pub(crate) fn abs(&self) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        apply_column_op(df, volas_core::ColumnOp::Abs, "absolute frame bytes", |position, _| {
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
            volas_core::ColumnOp::Clip { lower, upper },
            "clipped frame bytes",
            |_, col| col.clip(lower, upper).map_err(pyerr),
        )
    }
    /// Column-wise discrete difference (pandas `diff`), dtype-preserving; the gap
    /// is missing (`volas.NA` for int/bool).
    #[pyo3(signature = (n = 1))]
    pub(crate) fn diff(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        apply_column_op(df, volas_core::ColumnOp::Diff { n }, "differenced frame bytes", |position, _| {
            Ok(PySeries { inner: df.series_at(position) }.diff(n)?.inner.into_data())
        })
    }
    /// Column-wise shift by `n` rows (pandas `shift`), dtype-preserving; the
    /// vacated cells are missing (`volas.NA` for int/bool).
    #[pyo3(signature = (n = 1))]
    pub(crate) fn shift(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        apply_column_op(df, volas_core::ColumnOp::Shift { n }, "shifted frame bytes", |_, c| {
            c.shift(n).map_err(pyerr)
        })
    }
    /// Column-wise rank (pandas `rank`); always float.
    #[pyo3(signature = (method = "average", ascending = true, pct = false, na_option = "keep"))]
    pub(crate) fn rank(&self, method: &str, ascending: bool, pct: bool, na_option: &str) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        let (method, na) = crate::series_transform::rank_options(method, na_option)?;
        apply_column_op(df, volas_core::ColumnOp::Rank, "ranked frame bytes", |_, col| {
            Ok(Column::f64(col.rank_with_na(method, ascending, pct, na)))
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

    /// Boolean mask of present (non-NaN) cells -> a bool DataFrame (pandas `notna`).
    pub(crate) fn notna(&self) -> PyResult<PyDataFrame> {
        self.mask_na(false)
    }
}
