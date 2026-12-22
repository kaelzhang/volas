//! `Series` element-wise transforms + missing-value handling (cumulatives, shift,
//! fillna/ffill, clip/round/rank, the math/trig functions, rolling/ewm, where/mask).


use pyo3::prelude::*;
use volas_core::budget::MemoryBudget;
use volas_core::column::selection::{Keep, Replacement, Selection};
use volas_core::{BoolOp, CmpOp, Column, DType, RankMethod, Series, UnaryFloatOp};

use crate::cell_scalar::CellScalar;
use crate::coerce::parse_cast_target;
use crate::convert::DecimalPlaces;
use crate::errors::pyerr;
use crate::series::PySeries;
use crate::series_support::{
    col_to_series, needs_replacement, require_aligned, series_cmp_in, Fill,
};

pub(crate) fn rank_method(method: &str) -> PyResult<RankMethod> {
    RankMethod::from_name(method).map_err(pyerr)
}

#[pymethods]
impl PySeries {

    /// Element-wise membership in `values` -> bool Series (pandas `isin`).
    /// Follows `==` admission (`isin([a, b])` means `== a or == b`): missing cells
    /// match missing values; bool compares as numeric 0 / 1; incompatible dtypes
    /// raise `DTypeError`; integers beyond int64 follow `==` (`f64`-exact by value,
    /// else `PrecisionLossError`); datetime text is parsed via `locate_ns_in_tz`.
    pub(crate) fn isin(&self, py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        let mut budget = crate::try_tracked()?;
        let out = crate::isin::with_membership(values, &mut budget, |inputs, budget| {
            py.detach(|| self.inner.data().isin_inputs_funded(inputs, budget))
        })?;
        col_to_series(&self.inner, out)
    }
}

/// A scalar `replace`'s two cells per column dtype — the cell `operand` matches
/// ([`replaced_cell`]) and the cell `replacement` writes — each built the first time a
/// column of that dtype needs it, so a frame's columns share one build per dtype. The written cell is built only for a column with a match: a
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
    pub(crate) fn matched(
        &mut self, dtype: DType, budget: &mut MemoryBudget,
    ) -> PyResult<Option<Column>> {
        let operand = self.operand;
        self.matched.get_or_try_init(dtype, || {
            let mut cell = replaced_cell(operand, dtype, budget)?;
            if let Some(cell) = &mut cell {
                cell.admit_on(budget, "replace operand").map_err(pyerr)?;
            }
            Ok(cell)
        }).cloned()
    }

    /// The cell the replacement writes into a matched column.
    pub(crate) fn written(
        &mut self, dtype: DType, budget: &mut MemoryBudget,
    ) -> PyResult<Column> {
        let replacement = self.replacement;
        self.written.get_or_try_init(dtype, || {
            let mut cell = replacement.write_in_budget(dtype, budget)?;
            cell.admit_on(budget, "replace value").map_err(pyerr)?;
            Ok(cell)
        }).cloned()
    }
}

/// The one cell `operand` matches in a `dtype` column, or `None` when it can match no
/// cell there: a `str` column matches text only; a datetime column an instant
/// (`Timestamp`, `datetime`, `np.datetime64`) or text that reads as a datetime, never a
/// number; any other column neither text nor an instant. A missing operand matches the
/// column's missing cells.
fn replaced_cell(
    operand: &CellScalar<'_, '_>, dtype: DType, budget: &MemoryBudget,
) -> PyResult<Option<Column>> {
    if operand.is_missing_symbol() {
        operand.require_missing_operand_dtype(dtype)?;
        return crate::cell_scalar::na_column(dtype, 1).map(Some);
    }
    if dtype == volas_core::DType::Datetime {
        if let Some(text) = operand.text()? {
            let s = text.to_cow()?;
            return match crate::cell_scalar::parse_datetime_text_eq(&s) {
                Ok(crate::cell_scalar::DatetimeTextEq::Missing) => {
                    crate::cell_scalar::na_column(DType::Datetime, 1).map(Some)
                }
                Ok(crate::cell_scalar::DatetimeTextEq::Exact(ns)) => {
                    CellScalar::datetime_cell(ns).map(Some)
                }
                Ok(crate::cell_scalar::DatetimeTextEq::Inexact) | Err(_) => Ok(None),
            };
        }
        return match operand.datetime_candidate() {
            None => Ok(None),
            Some(instant) => CellScalar::datetime_cell(instant?).map(Some),
        };
    }
    if operand.is_instant() || (dtype == volas_core::DType::Utf8) != operand.is_text() {
        return Ok(None);
    }
    if dtype == DType::Utf8 {
        let text = operand.text()?.expect("a text operand has text");
        return crate::sequence::repeated_str_column_in(text, 1, None, budget).map(Some);
    }
    let mut sub = budget.clone();
    operand.comparison_in(dtype, &mut sub).map(Some)
}

#[pymethods]
impl PySeries {
    /// Range membership -> bool Series (pandas `between`); `inclusive` selects
    /// which bounds are closed (`'both'` | `'left'` | `'right'` | `'neither'`).
    /// A missing comparison participates as unknown.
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
                return Err(crate::errors::val_err(format!(
                    "between: inclusive must be 'both', 'left', 'right' or 'neither', got {other:?}"
                )))
            }
        };
        let mut budget = crate::try_tracked()?;
        let mut above = series_cmp_in(&self.inner, left, lo, &mut budget)?;
        above.admit_on(&budget, "between mask").map_err(pyerr)?;
        let mut below = series_cmp_in(&self.inner, right, hi, &mut budget)?;
        below.admit_on(&budget, "between mask").map_err(pyerr)?;
        let both = left
            .py()
            .detach(|| above.logical_funded(volas_core::Operand::Column(&below), BoolOp::And, &budget))
            .map_err(pyerr)?;
        col_to_series(&self.inner, both)
    }

    /// Replace every cell equal to `to_replace` with `value`, dtype-preserving
    /// (pandas scalar `replace`). A `to_replace` of another kind than the column
    /// matches no cell, so the column is unchanged ([`replaced_cell`]). A matched
    /// replacement that cannot be stored raises.
    pub(crate) fn replace(
        &self,
        py: Python<'_>,
        to_replace: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<PySeries> {
        let operand = CellScalar::of(to_replace)?;
        let replacement = CellScalar::of(value)?;
        operand.require_supported()?;
        replacement.require_supported()?;
        let mut cells = ReplacedCells::new(&operand, &replacement);
        let mut budget = crate::try_tracked()?;
        let col = self.inner.data();
        let Some(old) = cells.matched(col.dtype(), &mut budget)? else {
            return col_to_series(&self.inner, col.clone());
        };
        let has_match = py.detach(|| col.has_replacement_match(&old));
        if !has_match {
            let mut out = col.clone();
            out.admit_on(&budget, "replacement values").map_err(pyerr)?;
            return col_to_series(&self.inner, out);
        }
        let written = cells.written(col.dtype(), &mut budget)?;
        drop(cells);
        let out = py.detach(|| {
            let key = old.replacement_key(0);
            let planned = col
                .plan_replace(|i| col.replacement_key(i) == key, || Ok::<_, PyErr>(written))
                .map_err(pyerr)??;
            planned.run_funded(&budget).map_err(pyerr)
        })?;
        col_to_series(&self.inner, out)
    }

    /// Linear interpolation across interior missing values (pandas
    /// `interpolate(method='linear')`); leading/trailing gaps stay missing.
    pub(crate) fn interpolate(&self, py: Python<'_>) -> PyResult<PySeries> {
        let budget = crate::try_tracked()?;
        let data = py
            .detach(|| self.inner.data().interpolate_funded(None, &budget))
            .map_err(pyerr)?;
        col_to_series(&self.inner, data)
    }

    /// A fixed-window rolling aggregator (pandas `rolling(window, min_periods,
    /// center)`): `s.rolling(20).mean()` etc. `min_periods` defaults to the
    /// window; `center=True` labels each window at its center (reads FUTURE
    /// rows relative to the label — fine for labeling, look-ahead in live use).
    ///
    /// This surface is pandas COMPATIBILITY: the result is a plain Series that
    /// `append` does not refresh. Prefer the directive forms in live systems.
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
    ) -> PyResult<crate::window::PyRolling> {
        let spec = crate::window::parse_rolling_spec(window, min_periods, center, skipna, min_count, nan_policy)?;
        self.inner.data().require_numeric().map_err(pyerr)?;
        Ok(crate::window::PyRolling {
            series: self.inner.clone(),
            spec,
        })
    }

    /// An expanding (cumulative) window aggregator (pandas `expanding()`).
    /// Compatibility surface — see `rolling`.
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
    ) -> PyResult<crate::window::PyExpanding> {
        let spec = crate::window::parse_expanding_spec(min_periods, skipna, min_count, nan_policy)?;
        self.inner.data().require_numeric().map_err(pyerr)?;
        Ok(crate::window::PyExpanding {
            series: self.inner.clone(),
            spec,
        })
    }

    /// An exponentially-weighted aggregator (pandas `ewm`): exactly one of
    /// `com` / `span` / `halflife` / `alpha`, with `adjust` and `ignore_na`.
    /// Compatibility surface — see `rolling`.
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
    ) -> PyResult<crate::window::PyEwm> {
        let spec = crate::window::parse_ewm_spec(com, span, halflife, alpha, min_periods, adjust, ignore_na, nan_policy)?;
        self.inner.data().require_numeric().map_err(pyerr)?;
        Ok(crate::window::PyEwm {
            series: self.inner.clone(),
            spec,
        })
    }

    /// Shift the values by ``n`` rows, padding vacated cells with NA.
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
    pub(crate) fn shift(&self, py: Python<'_>, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PySeries> {
        let budget = crate::try_tracked()?;
        let data = py
            .detach(|| {
                self.inner
                    .data()
                    .unary_funded(volas_core::UnaryOp::Shift { n }, &budget)
            })
            .map_err(pyerr)?;
        col_to_series(&self.inner, data)
    }

    /// Discrete difference ``x[i] - x[i-n]`` (equivalent to ``s - s.shift(n)``).
    ///
    /// Args:
    ///     n (int): periods to difference; the first ``n`` rows are NA
    ///         (default 1). Negative ``n`` differences against later rows.
    ///
    /// Returns:
    ///     Series: a new series of the same length.
    #[pyo3(signature = (n = 1))]
    pub(crate) fn diff(&self, py: Python<'_>, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PySeries> {
        let budget = crate::try_tracked()?;
        let data = py
            .detach(|| {
                self.inner
                    .data()
                    .unary_funded(volas_core::UnaryOp::Diff { n }, &budget)
            })
            .map_err(pyerr)?;
        col_to_series(&self.inner, data)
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
        py: Python<'_>,
        value: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = crate::convert::extract_optional_count)] limit: Option<crate::convert::PyCount>,
    ) -> PyResult<PySeries> {
        let limit = limit.map(|l| l.into_non_negative("limit")).transpose()?;
        self.apply_fill(py, Keep::ValidOrBeyondLimit { limit }, Some(value))
    }

    /// Identify valid IEEE NaN cells.
    pub(crate) fn isnan(&self, py: Python<'_>) -> PyResult<PySeries> {
        let budget = crate::try_tracked()?;
        let data = py.detach(|| self.inner.data().isnan_funded(&budget)).map_err(pyerr)?;
        col_to_series(&self.inner, data)
    }

    /// Identify valid finite cells.
    pub(crate) fn isfinite(&self, py: Python<'_>) -> PyResult<PySeries> {
        let budget = crate::try_tracked()?;
        let data = py.detach(|| self.inner.data().isfinite_funded(&budget)).map_err(pyerr)?;
        col_to_series(&self.inner, data)
    }

    /// Replace valid NaN cells.
    pub(crate) fn fill_nan(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        let col = self.inner.data();
        let fill = Fill::of(Some(value), &self.inner)?;
        let budget = crate::try_tracked()?;
        let data = match fill {
            Fill::Na => py
                .detach(|| {
                    crate::series_support::fill_nan_selection_funded(
                        col,
                        Replacement::Missing,
                        &budget,
                    )
                })
                .map_err(pyerr)?,
            Fill::Series(other) => py
                .detach(|| {
                    crate::series_support::fill_nan_selection_funded(
                        col,
                        Replacement::Aligned(&other),
                        &budget,
                    )
                })
                .map_err(pyerr)?,
            Fill::Scalar(scalar) => scalar.with_replacement(col.dtype(), |replacement| {
                py.detach(|| {
                    crate::series_support::fill_nan_selection_funded(col, replacement, &budget)
                })
                .map_err(pyerr)
            })?,
        };
        col_to_series(&self.inner, data)
    }

    /// Drop valid NaN cells and their index labels.
    pub(crate) fn drop_nans(&self, py: Python<'_>) -> PyResult<PySeries> {
        py.detach(|| {
            let col = self.inner.data();
            let dropped = col.nan_count();
            if dropped == 0 {
                return col_to_series(&self.inner, col.clone());
            }
            let mut budget = crate::try_tracked()?;
            let rows = crate::frame_index::filtered_rows(col.len(), |row| !col.is_nan_at(row), &mut budget)?;
            crate::series_support::select_series_in(&self.inner, rows, &mut budget)
        })
    }

    /// Forward-fill NA cells from the last valid value (pandas `ffill`).
    pub(crate) fn ffill(&self, py: Python<'_>) -> PyResult<PySeries> {
        py.detach(|| self.fill_dir(true))
    }

    /// Backward-fill NA cells from the next valid value (pandas `bfill`).
    pub(crate) fn bfill(&self, py: Python<'_>) -> PyResult<PySeries> {
        py.detach(|| self.fill_dir(false))
    }

    /// Boolean mask of NA cells across every dtype.
    pub(crate) fn isna(&self, py: Python<'_>) -> PyResult<PySeries> {
        let budget = crate::try_tracked()?;
        let data = py
            .detach(|| {
                self.inner.data().unary_funded(
                    volas_core::UnaryOp::NaMask { present: false },
                    &budget,
                )
            })
            .map_err(pyerr)?;
        col_to_series(&self.inner, data)
    }

    /// Boolean mask of present (non-missing) values.
    pub(crate) fn notna(&self, py: Python<'_>) -> PyResult<PySeries> {
        let budget = crate::try_tracked()?;
        let data = py
            .detach(|| {
                self.inner.data().unary_funded(
                    volas_core::UnaryOp::NaMask { present: true },
                    &budget,
                )
            })
            .map_err(pyerr)?;
        col_to_series(&self.inner, data)
    }

    /// Drop NA elements (carries their index labels with them).
    pub(crate) fn dropna(&self, py: Python<'_>) -> PyResult<PySeries> {
        let budget = crate::try_tracked()?;
        let inner = py.detach(|| self.inner.drop_missing_funded(&budget)).map_err(pyerr)?;
        Ok(PySeries { inner })
    }

    /// Cast to a dtype (`'float64'` / `'int64'` / `'bool'` / `'str'` /
    /// `'datetime64[ns]'` / ...), pandas `astype`.
    pub(crate) fn astype(&self, py: Python<'_>, dtype: &str) -> PyResult<PySeries> {
        let target = parse_cast_target(dtype)?;
        let budget = crate::try_tracked()?;
        let col = py.detach(|| self.inner.data().astype_funded(target, &budget)).map_err(pyerr)?;
        Ok(PySeries {
            inner: Series::new(self.inner.name().map(str::to_owned), col, self.inner.index().clone()).map_err(pyerr)?,
        })
    }

    /// Compute the running sum.
    #[pyo3(signature = (*, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn cumsum(
        &self,
        py: Python<'_>,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<PySeries> {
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
    ) -> PyResult<PySeries> {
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
    ) -> PyResult<PySeries> {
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
    ) -> PyResult<PySeries> {
        let options = crate::reduction::options(skipna, min_count, nan_policy)?;
        self.cumulative(py, volas_core::Reduction::Max, options)
    }

    /// Round each value to `decimals` places (any int; pandas `round`), dtype-preserving:
    /// the correctly rounded decimal for floats (Python's `round`), integer-exact for
    /// ints; NaN stays NaN.
    #[pyo3(signature = (decimals = DecimalPlaces(0)), text_signature = "($self, /, decimals=0)")]
    pub(crate) fn round(&self, py: Python<'_>, decimals: DecimalPlaces) -> PyResult<PySeries> {
        let decimals = decimals.0;
        let budget = crate::try_tracked()?;
        let data = py
            .detach(|| {
                self.inner.data().unary_funded(
                    volas_core::UnaryOp::Round { decimals },
                    &budget,
                )
            })
            .map_err(pyerr)?;
        col_to_series(&self.inner, data)
    }

    /// Numerical rank (pandas `rank`, 1-based, NaN kept as NaN). Ties resolve by
    /// `method` (`'average'` | `'min'` | `'max'` | `'first'` | `'dense'`); `pct`
    /// returns ranks scaled to (0, 1].
    #[pyo3(signature = (method = "average", ascending = true, pct = false))]
    pub(crate) fn rank(&self, py: Python<'_>, method: &str, ascending: bool, pct: bool) -> PyResult<PySeries> {
        let method = rank_method(method)?;
        // rank is order-based, so it serves any ordered dtype (str lexically,
        // datetime by raw i64) — not the f64 funnel, which loses sub-256ns
        // datetime order. The rank VALUES are always float64 (pandas).
        let budget = crate::try_tracked()?;
        let data = py
            .detach(|| {
                self.inner.data().unary_funded(
                    volas_core::UnaryOp::Rank { method, ascending, pct },
                    &budget,
                )
            })
            .map_err(pyerr)?;
        col_to_series(&self.inner, data)
    }

    /// Element-wise absolute value (pandas `abs`), dtype-preserving.
    pub(crate) fn abs(&self, py: Python<'_>) -> PyResult<PySeries> {
        let budget = crate::try_tracked()?;
        let data = py
            .detach(|| {
                self.inner
                    .data()
                    .unary_funded(volas_core::UnaryOp::Abs, &budget)
            })
            .map_err(pyerr)?;
        col_to_series(&self.inner, data)
    }

    /// Clip values into `[lower, upper]` (either bound optional). A NaN bound
    /// acts as absent. Bounds outside the column's dtype promote it to float64;
    /// for bool the representable bounds are 0 and 1. Missing cells stay missing.
    #[pyo3(signature = (lower = None, upper = None))]
    pub(crate) fn clip(
        &self,
        py: Python<'_>,
        lower: Option<crate::convert::ClipBound>,
        upper: Option<crate::convert::ClipBound>,
    ) -> PyResult<PySeries> {
        let data = self.inner.data();
        let (lower, upper) = crate::convert::clip_limits(lower, upper, || data.dtype() == volas_core::DType::Bool)?;
        let budget = crate::try_tracked()?;
        let out = py
            .detach(|| {
                data.unary_funded(
                    volas_core::UnaryOp::Clip { lower, upper },
                    &budget,
                )
            })
            .map_err(pyerr)?;
        col_to_series(&self.inner, out)
    }

    /// pandas `Series.where`: keep self where `cond` is True, else `other`
    /// (default NA). `cond` is a boolean Series; `other` is a scalar or a
    /// (same-index) Series.
    #[pyo3(name = "where", signature = (cond, other = None))]
    pub(crate) fn where_(
        &self,
        py: Python<'_>,
        cond: &PySeries,
        other: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PySeries> {
        self.apply_condition(py, cond, other, true)
    }

    /// pandas `Series.mask`: the inverse of `where` — replace with `other` where
    /// `cond` is True, keep self elsewhere.
    #[pyo3(signature = (cond, other = None))]
    pub(crate) fn mask(
        &self,
        py: Python<'_>,
        cond: &PySeries,
        other: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PySeries> {
        self.apply_condition(py, cond, other, false)
    }

    // --- TA-Lib "Math Transform" group: element-wise, NaN-preserving (a NaN or an
    // out-of-domain input — e.g. sqrt of a negative, asin outside [-1, 1] — yields
    // NaN, matching TA-Lib). Implemented as Series methods, not directives.
    /// Element-wise arc cosine (TA-Lib ACOS).
    pub(crate) fn acos(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map_float(py, UnaryFloatOp::Acos)
    }
    /// Element-wise arc sine (TA-Lib ASIN).
    pub(crate) fn asin(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map_float(py, UnaryFloatOp::Asin)
    }
    /// Element-wise arc tangent (TA-Lib ATAN).
    pub(crate) fn atan(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map_float(py, UnaryFloatOp::Atan)
    }
    /// Element-wise ceiling (TA-Lib CEIL).
    pub(crate) fn ceil(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map_float(py, UnaryFloatOp::Ceil)
    }
    /// Element-wise cosine (TA-Lib COS).
    pub(crate) fn cos(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map_float(py, UnaryFloatOp::Cos)
    }
    /// Element-wise hyperbolic cosine (TA-Lib COSH).
    pub(crate) fn cosh(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map_float(py, UnaryFloatOp::Cosh)
    }
    /// Element-wise base-e exponential (TA-Lib EXP).
    pub(crate) fn exp(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map_float(py, UnaryFloatOp::Exp)
    }
    /// Element-wise floor (TA-Lib FLOOR).
    pub(crate) fn floor(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map_float(py, UnaryFloatOp::Floor)
    }
    /// Element-wise natural logarithm (TA-Lib LN).
    pub(crate) fn ln(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map_float(py, UnaryFloatOp::Ln)
    }
    /// Element-wise base-10 logarithm (TA-Lib LOG10).
    pub(crate) fn log10(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map_float(py, UnaryFloatOp::Log10)
    }
    /// Element-wise sine (TA-Lib SIN).
    pub(crate) fn sin(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map_float(py, UnaryFloatOp::Sin)
    }
    /// Element-wise hyperbolic sine (TA-Lib SINH).
    pub(crate) fn sinh(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map_float(py, UnaryFloatOp::Sinh)
    }
    /// Element-wise square root (TA-Lib SQRT).
    pub(crate) fn sqrt(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map_float(py, UnaryFloatOp::Sqrt)
    }
    /// Element-wise tangent (TA-Lib TAN).
    pub(crate) fn tan(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map_float(py, UnaryFloatOp::Tan)
    }
    /// Element-wise hyperbolic tangent (TA-Lib TANH).
    pub(crate) fn tanh(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.map_float(py, UnaryFloatOp::Tanh)
    }
}

fn apply_selection_detached(
    py: Python<'_>,
    col: &Column,
    keep: Keep<'_>,
    replacement: Replacement<'_>,
) -> PyResult<Column> {
    let budget = crate::try_tracked()?;
    py.detach(|| Selection::new(col, keep, replacement)?.execute(&budget))
        .map_err(pyerr)
}

fn apply_fill_detached(
    py: Python<'_>,
    fill: &Fill<'_, '_>,
    col: &Column,
    keep: Keep<'_>,
) -> PyResult<Column> {
    match fill {
        Fill::Na => apply_selection_detached(py, col, keep, Replacement::Missing),
        Fill::Series(other) => apply_selection_detached(py, col, keep, Replacement::Aligned(other)),
        Fill::Scalar(scalar) => {
            if let Keep::ValidOrBeyondLimit { limit } = keep {
                if limit == Some(0) || !col.has_missing() {
                    scalar.with_replacement(col.dtype(), |_| Ok(()))?;
                    return Ok(col.clone());
                }
            }
            scalar.with_replacement(col.dtype(), |replacement| {
                apply_selection_detached(py, col, keep, replacement)
            })
        }
    }
}

impl PySeries {
    fn apply_condition(
        &self,
        py: Python<'_>,
        cond: &PySeries,
        other: Option<&Bound<'_, PyAny>>,
        keep_on_true: bool,
    ) -> PyResult<PySeries> {
        if !matches!(cond.inner.data().view(), volas_core::ColumnView::Bool(..)) {
            return Err(pyerr(volas_core::VolasError::DType(format!(
                "where/mask: `cond` must be a boolean Series, got {}", cond.inner.data().dtype()
            ))));
        }
        let values = cond.inner.data();
        if values.len() != self.inner.len() {
            return Err(crate::errors::val_err(format!(
                "Array conditional must be same shape as self ({} != {})", values.len(), self.inner.len()
            )));
        }
        let needs = py.detach(|| {
            require_aligned(self.inner.index(), cond.inner.index())?;
            Ok::<_, PyErr>(needs_replacement(values, keep_on_true))
        })?;
        let keep = Keep::Condition { values, keep_on_true };
        let replacement = Fill::of(other, &self.inner)?;
        let out = if needs {
            apply_fill_detached(py, &replacement, self.inner.data(), keep)?
        } else {
            apply_fill_detached(py, &Fill::Na, self.inner.data(), keep)?
        };
        col_to_series(&self.inner, out)
    }

    fn apply_fill(
        &self,
        py: Python<'_>,
        keep: Keep<'_>,
        other: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PySeries> {
        let fill = Fill::of(other, &self.inner)?;
        col_to_series(&self.inner, apply_fill_detached(py, &fill, self.inner.data(), keep)?)
    }

    fn cumulative(
        &self, py: Python<'_>, operation: volas_core::Reduction, options: volas_core::ReductionOptions,
    ) -> PyResult<PySeries> {
        let budget = crate::try_tracked()?;
        let result = py
            .detach(|| {
                self.inner
                    .data()
                    .cumulatively_reduce_funded(operation, options, &budget)
            })
            .map_err(pyerr)?;
        col_to_series(&self.inner, result)
    }

    fn map_float(&self, py: Python<'_>, op: UnaryFloatOp) -> PyResult<PySeries> {
        let budget = crate::try_tracked()?;
        let data = py
            .detach(|| self.inner.data().map_float_funded(op, &budget))
            .map_err(pyerr)?;
        col_to_series(&self.inner, data)
    }
}
