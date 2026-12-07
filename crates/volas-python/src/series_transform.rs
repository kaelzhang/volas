//! `Series` element-wise transforms + missing-value handling (cumulatives, shift,
//! fillna/ffill, clip/round/rank, the math/trig functions, rolling/ewm, where/mask).

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use volas_core::{
    stats, CmpOp, Column, Series,
};

#[allow(unused_imports)]
use crate::*;

pub(crate) fn rank_options(method: &str, na_option: &str) -> PyResult<(stats::RankMethod, Option<bool>)> {
    if !matches!(na_option, "keep" | "top" | "bottom") {
        return Err(PyValueError::new_err(format!(
            "rank: na_option must be 'keep', 'top' or 'bottom', got {na_option:?}"
        )));
    }
    let method = match method {
        "average" => stats::RankMethod::Average,
        "min" => stats::RankMethod::Min,
        "max" => stats::RankMethod::Max,
        "first" => stats::RankMethod::First,
        "dense" => stats::RankMethod::Dense,
        other => return Err(PyValueError::new_err(format!("rank: unknown method '{other}'"))),
    };
    Ok((method, match na_option { "top" => Some(true), "bottom" => Some(false), _ => None }))
}

#[pymethods]
impl PySeries {

    /// Element-wise membership in `values` -> bool Series (pandas `isin`).
    /// Missing cells match missing values; bool compares as numeric 0 / 1.
    pub(crate) fn isin(&self, values: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        let probe = pyany_to_column(values)?;
        self.isin_keys(&membership_keys(&probe)?)
    }
}

fn membership_key(col: &Column, i: usize) -> Option<CellKey<'_>> {
    match cell_key(col, i) {
        Some(CellKey::Bool(flag)) => Some(CellKey::Int(i64::from(flag))),
        key => key,
    }
}

pub(crate) fn membership_keys(probe: &Column) -> PyResult<volas_core::SeededHashSet<Option<CellKey<'_>>>> {
    let m = probe.len();
    let mut keys = volas_core::SeededHashSet::default();
    let budget = volas_core::MemoryBudget::host_default();
    for i in 0..m {
        let key = membership_key(probe, i);
        if !keys.contains(&key) {
            if keys.len() == keys.capacity() {
                volas_core::grow_hashset_in_budget(&budget, &mut keys, m, "membership set")
                    .map_err(pyerr)?;
            }
            keys.insert(key);
        }
    }
    Ok(keys)
}

impl PySeries {
    pub(crate) fn isin_keys(&self, keys: &volas_core::SeededHashSet<Option<CellKey<'_>>>) -> PyResult<PySeries> {
        let mut budget = volas_core::MemoryBudget::host_default();
        let n = self.inner.len();
        let table_bytes = volas_core::hashset_table_bytes::<Option<CellKey<'_>>>(keys.capacity());
        let mut mat = volas_core::MaterializationPlan::new("membership flags", n);
        let table_slot = mat.push(
            volas_core::BufferKind::Overhead { bytes: table_bytes },
            volas_core::SharingMode::Owned,
            volas_core::Lifetime::Transient { stage: 0 },
        );
        let out_slot = mat.push(
            volas_core::BufferKind::RawWords {
                count: n,
                elem_bytes: std::mem::size_of::<bool>(),
            },
            volas_core::SharingMode::Owned,
            volas_core::Lifetime::Persistent,
        );
        let mut admitted = mat.admit(&mut budget).map_err(pyerr)?;
        admitted.claim_external(table_slot, table_bytes);
        let mut out = admitted.alloc_vec::<bool>(out_slot, n).map_err(pyerr)?;
        out.extend((0..n).map(|i| keys.contains(&membership_key(self.inner.data(), i))));
        admitted.finish();
        bool_series(&self.inner, out)
    }

    /// [`PySeries::replace`] with its cells built once per dtype ([`ReplacedCells`]), so
    /// a frame builds them once for all of its columns.
    pub(crate) fn replace_cells(&self, cells: &mut ReplacedCells<'_, '_, '_>) -> PyResult<PySeries> {
        let data = self.inner.data();
        let Some(old) = cells.matched(data.dtype())? else {
            return col_to_series(&self.inner, data.clone());
        };
        let old_key = cell_key(&old, 0);
        let positions: Vec<usize> = (0..data.len()).filter(|&i| cell_key(data, i) == old_key).collect();
        if positions.is_empty() {
            return col_to_series(&self.inner, data.clone());
        }
        let newc = cells.written(data.dtype())?;
        let mut out = data.clone();
        out.scatter(&positions, &newc).map_err(pyerr)?;
        col_to_series(&self.inner, out)
    }
}

/// A scalar `replace`'s two cells per column dtype — the cell `operand` matches
/// ([`replaced_cell`]) and the cell `replacement` writes — each built the first time a
/// column of that dtype needs it, so a frame's budget and its replacement share one
/// build per dtype. The written cell is built only for a column with a match: a
/// replacement a matched column cannot hold raises, an unmatched column never asks.
pub(crate) struct ReplacedCells<'s, 'a, 'py> {
    operand: &'s CellScalar<'a, 'py>,
    replacement: &'s CellScalar<'a, 'py>,
    matched: crate::cell_scalar::PerDType<Option<Column>>,
    written: crate::cell_scalar::PerDType<Column>,
}

impl<'s, 'a, 'py> ReplacedCells<'s, 'a, 'py> {
    pub(crate) fn new(operand: &'s CellScalar<'a, 'py>, replacement: &'s CellScalar<'a, 'py>) -> Self {
        Self {
            operand,
            replacement,
            matched: crate::cell_scalar::PerDType::new(),
            written: crate::cell_scalar::PerDType::new(),
        }
    }

    /// The one cell the operand matches in a `dtype` column, or `None` when it can
    /// match no cell there.
    pub(crate) fn matched(&mut self, dtype: volas_core::DType) -> PyResult<Option<Column>> {
        let operand = self.operand;
        self.matched.get_or_try_init(dtype, || replaced_cell(operand, dtype)).cloned()
    }

    /// The cell the replacement writes into a `dtype` column.
    pub(crate) fn written(&mut self, dtype: volas_core::DType) -> PyResult<Column> {
        let replacement = self.replacement;
        self.written.get_or_try_init(dtype, || replacement.write(dtype)).cloned()
    }
}

/// The one cell `operand` matches in a `dtype` column, or `None` when it can match no
/// cell there: a `str` column matches text only; a datetime column an instant
/// (`Timestamp`, `datetime`, `np.datetime64`) or text that reads as a datetime, never a
/// number; any other column neither text nor an instant. A missing operand matches the
/// column's missing cells.
pub(crate) fn replaced_cell(operand: &CellScalar<'_, '_>, dtype: volas_core::DType) -> PyResult<Option<Column>> {
    if operand.is_na()? {
        return Column::na_of(dtype, 1).map(Some).map_err(pyerr);
    }
    if dtype == volas_core::DType::Datetime {
        return match operand.datetime_candidate() {
            None => Ok(None),
            Some(Err(_)) if operand.is_text() => Ok(None),
            Some(instant) => Ok(Some(Column::datetime(vec![instant?]))),
        };
    }
    if operand.is_instant() || (dtype == volas_core::DType::Utf8) != operand.is_text() {
        return Ok(None);
    }
    operand.comparison(dtype, 1).map(Some)
}

#[pymethods]
impl PySeries {
    /// Range membership -> bool Series (pandas `between`); `inclusive` selects
    /// which bounds are closed (`'both'` | `'left'` | `'right'` | `'neither'`).
    /// A missing cell is False.
    #[pyo3(signature = (left, right, inclusive = "both"))]
    pub(crate) fn between(
        &self,
        left: &Bound<'_, PyAny>,
        right: &Bound<'_, PyAny>,
        inclusive: &str,
    ) -> PyResult<PySeries> {
        self.inner.data().require_numeric().map_err(pyerr)?;
        let (lo, hi) = match inclusive {
            "both" => (CmpOp::Ge, CmpOp::Le),
            "left" => (CmpOp::Ge, CmpOp::Lt),
            "right" => (CmpOp::Gt, CmpOp::Le),
            "neither" => (CmpOp::Gt, CmpOp::Lt),
            other => {
                return Err(PyValueError::new_err(format!(
                    "between: inclusive must be 'both', 'left', 'right' or 'neither', got {other:?}"
                )))
            }
        };
        // the comparison owner, so the bounds compare exactly; a
        // missing cell compares false on both sides
        let above = series_cmp(&self.inner, left, lo)?;
        let below = series_cmp(&self.inner, right, hi)?;
        let (a, b) = (above.inner.data().as_bool().expect("bool"), below.inner.data().as_bool().expect("bool"));
        bool_series(&self.inner, a.iter().zip(b).map(|(&x, &y)| x && y).collect())
    }

    /// Replace every cell equal to `to_replace` with `value`, dtype-preserving
    /// (pandas scalar `replace`). A `to_replace` of another kind than the column
    /// matches no cell, so the column is unchanged ([`replaced_cell`]). A matched
    /// replacement that cannot be stored raises.
    pub(crate) fn replace(
        &self,
        to_replace: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<PySeries> {
        let operand = CellScalar::of(to_replace)?;
        let replacement = CellScalar::of(value)?;
        operand.require_supported()?;
        replacement.require_supported()?;
        self.replace_cells(&mut ReplacedCells::new(&operand, &replacement))
    }

    /// Linear interpolation across interior missing values (pandas
    /// `interpolate(method='linear')`); leading/trailing gaps stay missing.
    pub(crate) fn interpolate(&self) -> PyResult<PySeries> {
        self.inner.data().require_numeric().map_err(pyerr)?;
        let v = self.f64_domain("interpolate")?;
        let n = v.len();
        let valid: Vec<bool> = (0..n).map(|i| self.inner.data().is_valid(i)).collect();
        let mut out = v.clone();
        let mut last: Option<usize> = None;
        for i in 0..n {
            if valid[i] {
                if let Some(l) = last {
                    if i > l + 1 {
                        volas_numeric::quotient::interpolate_linear_gap(v[l], v[i], &mut out[l + 1..i]);
                    }
                }
                last = Some(i);
            }
        }
        col_to_series(&self.inner, Column::f64(out))
    }

    /// A fixed-window rolling aggregator (pandas `rolling(window, min_periods,
    /// center)`): `s.rolling(20).mean()` etc. `min_periods` defaults to the
    /// window; `center=True` labels each window at its center (reads FUTURE
    /// rows relative to the label — fine for labeling, look-ahead in live use).
    ///
    /// This surface is pandas COMPATIBILITY: the result is a plain Series that
    /// `append` does not refresh. Prefer the directive forms in live systems.
    #[pyo3(signature = (window, min_periods = None, center = false))]
    pub(crate) fn rolling(
        &self,
        #[pyo3(from_py_with = crate::convert::extract_integer)] window: i64,
        #[pyo3(from_py_with = crate::convert::extract_optional_integer)] min_periods: Option<i64>,
        center: bool,
    ) -> PyResult<crate::window::PyRolling> {
        // i64 params + explicit guards: a negative value must be a clean
        // ValueError, not pyo3's unsigned-conversion OverflowError leak.
        if window < 1 {
            return Err(PyValueError::new_err("rolling window must be >= 1"));
        }
        if let Some(m) = min_periods {
            non_negative("min_periods", m)?;
        }
        if min_periods.is_some_and(|m| m > window) {
            return Err(PyValueError::new_err(
                "min_periods must be <= window",
            ));
        }
        self.inner.data().require_numeric().map_err(pyerr)?;
        Ok(crate::window::PyRolling {
            series: self.inner.clone(),
            spec: crate::window::WinSpec {
                window: window as usize,
                min_periods: min_periods.unwrap_or(window) as usize,
                center,
            },
        })
    }

    /// An expanding (cumulative) window aggregator (pandas `expanding()`).
    /// Compatibility surface — see `rolling`.
    #[pyo3(signature = (min_periods = 1))]
    pub(crate) fn expanding(
        &self,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_periods: i64,
    ) -> PyResult<crate::window::PyExpanding> {
        non_negative("min_periods", min_periods)?;
        self.inner.data().require_numeric().map_err(pyerr)?;
        Ok(crate::window::PyExpanding {
            series: self.inner.clone(),
            spec: crate::window::WinSpec {
                window: usize::MAX,
                min_periods: min_periods as usize,
                center: false,
            },
        })
    }

    /// An exponentially-weighted aggregator (pandas `ewm`): exactly one of
    /// `com` / `span` / `halflife` / `alpha`, with `adjust` and `ignore_na`.
    /// Compatibility surface — see `rolling`.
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
    ) -> PyResult<crate::window::PyEwm> {
        non_negative("min_periods", min_periods)?;
        self.inner.data().require_numeric().map_err(pyerr)?;
        Ok(crate::window::PyEwm {
            series: self.inner.clone(),
            alpha: crate::window::resolve_alpha(com, span, halflife, alpha)?,
            adjust,
            ignore_na,
            min_periods: min_periods as usize,
        })
    }

    /// Shift the values by ``n`` rows, padding vacated cells with NaN.
    ///
    /// Args:
    ///     n (int): rows to shift; positive shifts down (default 1), negative up.
    ///
    /// Usage::
    ///
    ///     s.shift(1)    # lag by one bar
    ///     s.shift(-1)   # lead by one bar
    ///
    /// Returns:
    ///     Series: a new series of the same length.
    #[pyo3(signature = (n = 1))]
    pub(crate) fn shift(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PySeries> {
        col_to_series(&self.inner, self.inner.data().shift(n).map_err(pyerr)?)
    }

    /// Discrete difference ``x[i] - x[i-n]`` (equivalent to ``s - s.shift(n)``).
    ///
    /// Args:
    ///     n (int): periods to difference; the first ``n`` rows are NaN
    ///         (default 1). Negative ``n`` differences against later rows.
    ///
    /// Returns:
    ///     Series: a new series of the same length.
    #[pyo3(signature = (n = 1))]
    pub(crate) fn diff(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PySeries> {
        col_to_series(&self.inner, self.inner.data().diff(n).map_err(pyerr)?)
    }

    /// Replace a missing cell with `value` (pandas `fillna`), typed to the
    /// column's dtype like `where` / `mask`: a numeric column fills with a number
    /// (promoting only when the fill needs it — an integral fill keeps int, a
    /// fractional fill promotes to float), a `str` column with a string, a
    /// `datetime` column with a parsed timestamp. An incompatible fill (a number
    /// into a `str` column) raises a `TypeError`. For directional fill use
    /// `ffill` / `bfill` (pandas 3.0 removed `fillna(method=)`).
    #[pyo3(signature = (value, limit = None))]
    pub(crate) fn fillna(
        &self,
        value: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = crate::convert::extract_optional_integer)] limit: Option<i64>,
    ) -> PyResult<PySeries> {
        let limit = limit.map(|l| non_negative("limit", l)).transpose()?;
        // fillna keeps present cells and fills missing ones, so it is `where` over
        // the validity mask — reusing the same typed-fill resolution. `limit`
        // caps how many leading missing cells are filled (pandas).
        let mut budget = limit.unwrap_or(usize::MAX);
        let keep: Vec<bool> = (0..self.inner.len())
            .map(|i| {
                if self.inner.data().is_valid(i) {
                    true
                } else if budget > 0 {
                    budget -= 1;
                    false                       // fill this one
                } else {
                    true                        // budget spent: keep it missing
                }
            })
            .collect();
        self.select_with(&keep, Some(value))
    }

    /// Forward-fill NaN cells from the last valid value (pandas `ffill`).
    pub(crate) fn ffill(&self) -> PyResult<PySeries> {
        self.fill_dir(true)
    }

    /// Backward-fill NaN cells from the next valid value (pandas `bfill`).
    pub(crate) fn bfill(&self) -> PyResult<PySeries> {
        self.fill_dir(false)
    }

    /// Boolean mask of missing (`volas.NA`) values, across every dtype (a float
    /// `NaN`, an int/bool validity hole, a datetime `NaT`).
    pub(crate) fn isna(&self) -> PyResult<PySeries> {
        let c = self.inner.data();
        bool_series(&self.inner, c.validity_mask(false))
    }

    /// Boolean mask of present (non-missing) values.
    pub(crate) fn notna(&self) -> PyResult<PySeries> {
        let c = self.inner.data();
        bool_series(&self.inner, c.validity_mask(true))
    }

    /// Drop missing (NaN) elements (carries their index labels with them).
    pub(crate) fn dropna(&self) -> PyResult<PySeries> {
        let c = self.inner.data();
        let keep: Vec<usize> = (0..c.len()).filter(|&i| c.is_valid(i)).collect();
        let index = Arc::new(self.inner.index().take(&keep).map_err(pyerr)?);
        let data = self.inner.data().take(&keep).map_err(pyerr)?;
        Ok(PySeries {
            inner: Series::new(self.inner.name().map(str::to_owned), data, index).map_err(pyerr)?,
        })
    }

    /// Cast to a dtype (`'float64'` / `'int64'` / `'bool'` / `'str'` /
    /// `'datetime64[ns]'` / ...), pandas `astype`.
    pub(crate) fn astype(&self, dtype: &str) -> PyResult<PySeries> {
        let col = CastTarget::parse(dtype)?.cast(self.inner.data())?;
        Ok(PySeries {
            inner: Series::new(self.inner.name().map(str::to_owned), col, Arc::clone(self.inner.index())).map_err(pyerr)?,
        })
    }

    /// Cumulative sum (pandas `cumsum`, skipna=True), dtype-preserving.
    pub(crate) fn cumsum(&self) -> PyResult<PySeries> {
        col_to_series(&self.inner, self.inner.data().cumsum().map_err(pyerr)?)
    }

    /// Cumulative maximum (pandas `cummax`, skipna=True), dtype-preserving.
    pub(crate) fn cummax(&self) -> PyResult<PySeries> {
        col_to_series(&self.inner, self.inner.data().cummax().map_err(pyerr)?)
    }

    /// Cumulative minimum (pandas `cummin`, skipna=True), dtype-preserving.
    pub(crate) fn cummin(&self) -> PyResult<PySeries> {
        col_to_series(&self.inner, self.inner.data().cummin().map_err(pyerr)?)
    }

    /// Cumulative product (pandas `cumprod`, skipna=True), dtype-preserving.
    pub(crate) fn cumprod(&self) -> PyResult<PySeries> {
        col_to_series(&self.inner, self.inner.data().cumprod().map_err(pyerr)?)
    }

    /// Round each value to `decimals` places (any int; pandas `round`), dtype-preserving:
    /// the correctly rounded decimal for floats (Python's `round`), integer-exact for
    /// ints; NaN stays NaN.
    #[pyo3(signature = (decimals = DecimalPlaces(0)), text_signature = "($self, /, decimals=0)")]
    pub(crate) fn round(&self, decimals: DecimalPlaces) -> PyResult<PySeries> {
        let decimals = decimals.0;
        col_to_series(&self.inner, self.inner.data().round(decimals).map_err(pyerr)?)
    }

    /// Numerical rank (pandas `rank`, 1-based, NaN kept as NaN). Ties resolve by
    /// `method` (`'average'` | `'min'` | `'max'` | `'first'` | `'dense'`); `pct`
    /// returns ranks scaled to (0, 1].
    #[pyo3(signature = (method = "average", ascending = true, pct = false, na_option = "keep"))]
    pub(crate) fn rank(&self, method: &str, ascending: bool, pct: bool, na_option: &str) -> PyResult<PySeries> {
        let (method, na) = rank_options(method, na_option)?;
        // rank is order-based, so it serves any ordered dtype (str lexically,
        // datetime by raw i64) — not the f64 funnel, which loses sub-256ns
        // datetime order. The rank VALUES are always float64 (pandas).
        f64_series(&self.inner, self.inner.data().rank_with_na(method, ascending, pct, na))
    }

    /// Element-wise absolute value (pandas `abs`), dtype-preserving.
    pub(crate) fn abs(&self) -> PyResult<PySeries> {
        col_to_series(&self.inner, self.inner.data().abs().map_err(pyerr)?)
    }

    /// Clip values into `[lower, upper]` (either bound optional). A NaN bound
    /// acts as absent. Bounds outside the column's dtype promote it to float64;
    /// for bool the representable bounds are 0 and 1. Missing cells stay missing.
    #[pyo3(signature = (lower = None, upper = None))]
    pub(crate) fn clip(
        &self,
        lower: Option<crate::convert::ClipBound>,
        upper: Option<crate::convert::ClipBound>,
    ) -> PyResult<PySeries> {
        let data = self.inner.data();
        let (lower, upper) = crate::convert::clip_limits(lower, upper, || data.dtype() == volas_core::DType::Bool)?;
        col_to_series(&self.inner, data.clip(lower, upper).map_err(pyerr)?)
    }

    /// pandas `Series.where`: keep self where `cond` is True, else `other`
    /// (default NaN). `cond` is a boolean Series; `other` is a scalar or a
    /// (same-index) Series.
    #[pyo3(name = "where", signature = (cond, other = None))]
    pub(crate) fn where_(&self, cond: &PySeries, other: Option<&Bound<'_, PyAny>>) -> PyResult<PySeries> {
        self.select_where(cond, other, false)
    }

    /// pandas `Series.mask`: the inverse of `where` — replace with `other` where
    /// `cond` is True, keep self elsewhere.
    #[pyo3(signature = (cond, other = None))]
    pub(crate) fn mask(&self, cond: &PySeries, other: Option<&Bound<'_, PyAny>>) -> PyResult<PySeries> {
        self.select_where(cond, other, true)
    }

    // --- TA-Lib "Math Transform" group: element-wise, NaN-preserving (a NaN or an
    // out-of-domain input — e.g. sqrt of a negative, asin outside [-1, 1] — yields
    // NaN, matching TA-Lib). Implemented as Series methods, not directives.
    /// Element-wise arc cosine (TA-Lib ACOS).
    pub(crate) fn acos(&self) -> PyResult<PySeries> {
        self.map_f64(f64::acos)
    }
    /// Element-wise arc sine (TA-Lib ASIN).
    pub(crate) fn asin(&self) -> PyResult<PySeries> {
        self.map_f64(f64::asin)
    }
    /// Element-wise arc tangent (TA-Lib ATAN).
    pub(crate) fn atan(&self) -> PyResult<PySeries> {
        self.map_f64(f64::atan)
    }
    /// Element-wise ceiling (TA-Lib CEIL).
    pub(crate) fn ceil(&self) -> PyResult<PySeries> {
        self.map_f64(f64::ceil)
    }
    /// Element-wise cosine (TA-Lib COS).
    pub(crate) fn cos(&self) -> PyResult<PySeries> {
        self.map_f64(f64::cos)
    }
    /// Element-wise hyperbolic cosine (TA-Lib COSH).
    pub(crate) fn cosh(&self) -> PyResult<PySeries> {
        self.map_f64(f64::cosh)
    }
    /// Element-wise base-e exponential (TA-Lib EXP).
    pub(crate) fn exp(&self) -> PyResult<PySeries> {
        self.map_f64(f64::exp)
    }
    /// Element-wise floor (TA-Lib FLOOR).
    pub(crate) fn floor(&self) -> PyResult<PySeries> {
        self.map_f64(f64::floor)
    }
    /// Element-wise natural logarithm (TA-Lib LN).
    pub(crate) fn ln(&self) -> PyResult<PySeries> {
        self.map_f64(f64::ln)
    }
    /// Element-wise base-10 logarithm (TA-Lib LOG10).
    pub(crate) fn log10(&self) -> PyResult<PySeries> {
        self.map_f64(f64::log10)
    }
    /// Element-wise sine (TA-Lib SIN).
    pub(crate) fn sin(&self) -> PyResult<PySeries> {
        self.map_f64(f64::sin)
    }
    /// Element-wise hyperbolic sine (TA-Lib SINH).
    pub(crate) fn sinh(&self) -> PyResult<PySeries> {
        self.map_f64(f64::sinh)
    }
    /// Element-wise square root (TA-Lib SQRT).
    pub(crate) fn sqrt(&self) -> PyResult<PySeries> {
        self.map_f64(f64::sqrt)
    }
    /// Element-wise tangent (TA-Lib TAN).
    pub(crate) fn tan(&self) -> PyResult<PySeries> {
        self.map_f64(f64::tan)
    }
    /// Element-wise hyperbolic tangent (TA-Lib TANH).
    pub(crate) fn tanh(&self) -> PyResult<PySeries> {
        self.map_f64(f64::tanh)
    }
}
