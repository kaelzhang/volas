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
        let offsets = (n as u128)
            .saturating_add(1)
            .saturating_mul(std::mem::size_of::<i64>() as u128);
        let nulls = n.div_ceil(8) as u128;
        return Ok(offsets.saturating_add(payload).saturating_add(nulls));
    }
    Ok(volas_core::dtype_storage_bytes(dtype, n))
}

#[pymethods]
impl PyDataFrame {

    /// Element-wise membership in `values` -> a boolean frame (pandas `isin`).
    pub(crate) fn isin(&self, values: &Bound<'_, PyAny>) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        let bytes = (df.width() as u128)
            .saturating_mul(volas_core::dtype_storage_bytes(DType::Bool, df.height()));
        volas_core::admit_bytes(df.height(), bytes, "membership frame bytes").map_err(pyerr)?;
        let cols = (0..df.width())
            .map(|position| Ok(PySeries { inner: df.series_at(position) }.isin(values)?.inner.into_data()))
            .collect::<PyResult<Vec<_>>>()?;
        cells(df, cols)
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
    /// Linear interpolation per numeric column (pandas `interpolate`).
    pub(crate) fn interpolate(&self) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        volas_core::admit_column_bytes(
            df.height(),
            df.columns(),
            "interpolated frame bytes",
            |c| {
                if c.require_numeric().is_ok() {
                    volas_core::dtype_storage_bytes(DType::F64, df.height())
                } else {
                    0
                }
            },
        )
        .map_err(pyerr)?;
        self.map_cols(|s| s.interpolate())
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
        com: Option<f64>,
        span: Option<f64>,
        halflife: Option<f64>,
        alpha: Option<f64>,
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
            RowSel::Range(0, df.height())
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
    #[pyo3(signature = (decimals = DecimalPlaces(0)))]
    pub(crate) fn round(&self, decimals: DecimalPlaces) -> PyResult<PyDataFrame> {
        let decimals = decimals.0;
        let df = &self.data_view()?;
        volas_core::admit_column_bytes(df.height(), df.columns(), "rounded frame bytes", |c| {
            if c.dtype().is_numeric() {
                volas_core::dtype_storage_bytes(c.dtype(), df.height())
            } else {
                0
            }
        })
        .map_err(pyerr)?;
        // Round numeric columns dtype-preservingly; leave bool / str / datetime
        // untouched, like pandas df.round.
        let cols = df
            .columns()
            .iter()
            .map(|c| {
                if c.dtype().is_numeric() {
                    c.round(decimals).map_err(pyerr)
                } else {
                    Ok(c.clone())
                }
            })
            .collect::<PyResult<Vec<_>>>()?;
        cells(df, cols)
    }

    // --- column-wise numeric transforms (-> a new frame, dtype-preserving per
    // column, pandas df.cumsum() etc.). cumulatives / abs / clip keep dtype;
    // diff / shift / rank are always float. -------------------------------------

    /// Column-wise cumulative sum (pandas `cumsum`), dtype-preserving.
    pub(crate) fn cumsum(&self) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        volas_core::admit_column_bytes(df.height(), df.columns(), "cumulative frame bytes", |c| {
            if c.dtype() != DType::Utf8 {
                volas_core::dtype_storage_bytes(c.dtype(), df.height())
            } else {
                0
            }
        })
        .map_err(pyerr)?;
        self.map_cols(|s| s.cumsum())
    }
    /// Column-wise cumulative maximum (pandas `cummax`).
    pub(crate) fn cummax(&self) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        volas_core::admit_column_bytes(
            df.height(),
            df.columns(),
            "cumulative frame bytes",
            |c| c.cum_extreme_bytes(true),
        )
        .map_err(pyerr)?;
        self.map_cols(|s| s.cummax())
    }
    /// Column-wise cumulative minimum (pandas `cummin`).
    pub(crate) fn cummin(&self) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        volas_core::admit_column_bytes(
            df.height(),
            df.columns(),
            "cumulative frame bytes",
            |c| c.cum_extreme_bytes(false),
        )
        .map_err(pyerr)?;
        self.map_cols(|s| s.cummin())
    }
    /// Column-wise cumulative product (pandas `cumprod`).
    pub(crate) fn cumprod(&self) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        volas_core::admit_column_bytes(df.height(), df.columns(), "cumulative frame bytes", |c| {
            if c.dtype() != DType::Utf8 {
                volas_core::dtype_storage_bytes(c.dtype(), df.height())
            } else {
                0
            }
        })
        .map_err(pyerr)?;
        self.map_cols(|s| s.cumprod())
    }
    /// Column-wise absolute value (pandas `abs`), dtype-preserving.
    pub(crate) fn abs(&self) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        volas_core::admit_column_bytes(df.height(), df.columns(), "absolute frame bytes", |c| {
            if c.dtype() != DType::Utf8 {
                volas_core::dtype_storage_bytes(c.dtype(), df.height())
            } else {
                0
            }
        })
        .map_err(pyerr)?;
        self.map_cols(|s| s.abs())
    }
    /// Column-wise clip into `[lower, upper]`, promoting columns whose dtype
    /// cannot hold a bound to float64 (including bool bounds outside 0 and 1).
    #[pyo3(signature = (lower = None, upper = None))]
    pub(crate) fn clip(&self, lower: Option<f64>, upper: Option<f64>) -> PyResult<PyDataFrame> {
        // inverted interval (lower > upper) -> fail-loud, not silent.
        if let (Some(lo), Some(hi)) = (lower, upper) {
            if lo > hi {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "clip lower ({lo}) must be <= upper ({hi})"
                )));
            }
        }
        let df = &self.data_view()?;
        volas_core::admit_column_bytes(df.height(), df.columns(), "clipped frame bytes", |c| {
            if c.dtype() != DType::Utf8 {
                volas_core::dtype_storage_bytes(c.dtype(), df.height())
            } else {
                0
            }
        })
        .map_err(pyerr)?;
        self.map_cols(|s| s.clip(lower, upper))
    }
    /// Column-wise discrete difference (pandas `diff`), dtype-preserving; the gap
    /// is missing (`volas.NA` for int/bool).
    #[pyo3(signature = (n = 1))]
    pub(crate) fn diff(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        volas_core::admit_column_bytes(df.height(), df.columns(), "differenced frame bytes", |c| {
            if c.dtype() != DType::Utf8 {
                volas_core::dtype_storage_bytes(c.dtype(), df.height())
            } else {
                0
            }
        })
        .map_err(pyerr)?;
        self.map_cols(|s| s.diff(n))
    }
    /// Column-wise shift by `n` rows (pandas `shift`), dtype-preserving; the
    /// vacated cells are missing (`volas.NA` for int/bool).
    #[pyo3(signature = (n = 1))]
    pub(crate) fn shift(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        volas_core::admit_column_bytes(df.height(), df.columns(), "shifted frame bytes", |c| {
            c.shift_bytes(n)
        })
        .map_err(pyerr)?;
        let cols = df
            .columns()
            .iter()
            .map(|c| c.shift(n).map_err(pyerr))
            .collect::<PyResult<Vec<_>>>()?;
        cells(df, cols)
    }
    /// Column-wise rank (pandas `rank`); always float.
    #[pyo3(signature = (method = "average", ascending = true, pct = false, na_option = "keep"))]
    pub(crate) fn rank(&self, method: &str, ascending: bool, pct: bool, na_option: &str) -> PyResult<PyDataFrame> {
        let df = &self.data_view()?;
        let bytes = (df.width() as u128)
            .saturating_mul(volas_core::dtype_storage_bytes(DType::F64, df.height()));
        volas_core::admit_bytes(df.height(), bytes, "ranked frame bytes").map_err(pyerr)?;
        self.map_cols(|s| s.rank(method, ascending, pct, na_option))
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
