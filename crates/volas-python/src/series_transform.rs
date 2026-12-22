//! `Series` element-wise transforms + missing-value handling (cumulatives, shift,
//! fillna/ffill, clip/round/rank, the math/trig functions, rolling/ewm, where/mask).


use pyo3::prelude::*;
use volas_core::budget::{try_alloc_exact_vec, MemoryBudget};
use volas_core::column::selection::Keep;
use volas_core::{BoolOp, CellKey, CmpOp, Column, DType, MembershipInput, RankMethod, Series};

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
            py.detach(|| isin_inputs_funded(self.inner.data(), inputs, budget))
        })?;
        col_to_series(&self.inner, out)
    }
}

fn clone_membership_input<'a>(input: &MembershipInput<'a>) -> MembershipInput<'a> {
    match input {
        MembershipInput::Column(col) => MembershipInput::Column(col),
        MembershipInput::Values(vals) => MembershipInput::Values(vals),
        MembershipInput::U64s { values, has_na } => MembershipInput::U64s {
            values,
            has_na: *has_na,
        },
    }
}

fn isin_inputs_funded(
    col: &Column,
    inputs: &[MembershipInput<'_>],
    budget: &MemoryBudget,
) -> volas_core::Result<Column> {
    match inputs {
        [] => col.isin_many_funded(MembershipInput::Values(&[]), budget),
        [one] => col.isin_many_funded(clone_membership_input(one), budget),
        [first, rest @ ..] => {
            let mut acc = col.isin_many_funded(clone_membership_input(first), budget)?;
            for next in rest {
                let part = col.isin_many_funded(clone_membership_input(next), budget)?;
                acc = acc.logical_funded(volas_core::Operand::Column(&part), BoolOp::Or, budget)?;
            }
            Ok(acc)
        }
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

/// Integral floats and integers match exactly in replacements. Bool keeps its
/// own keys, while NA and NaN keep the two distinct missing/value keys.
pub(crate) fn replacement_key(col: &Column, row: usize) -> Option<CellKey<'_>> {
    let key = col.cell_key(row)?;
    if col.dtype() == DType::Bool {
        return Some(key);
    }
    Some(match key {
        CellKey::Bool(value) => CellKey::Int(i64::from(value)),
        key @ CellKey::Float(bits) => {
            let x = f64::from_bits(bits);
            if x.is_finite()
                && x.fract() == 0.0
                && x >= i64::MIN as f64
                && x < 9223372036854775808.0
            {
                CellKey::Int(x as i64)
            } else {
                key
            }
        }
        key => key,
    })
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
        let both = above
            .logical_funded(volas_core::Operand::Column(&below), BoolOp::And, &budget)
            .map_err(pyerr)?;
        col_to_series(&self.inner, both)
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
        let mut cells = ReplacedCells::new(&operand, &replacement);
        let mut budget = crate::try_tracked()?;
        let col = self.inner.data();
        let Some(old) = cells.matched(col.dtype(), &mut budget)? else {
            return col_to_series(&self.inner, col.clone());
        };
        let key = replacement_key(&old, 0);
        let planned = col
            .plan_replace(|i| replacement_key(col, i) == key, || cells.written(col.dtype(), &mut budget))
            .map_err(pyerr)??;
        col_to_series(&self.inner, planned.run_funded(&budget).map_err(pyerr)?)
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
        value: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = crate::convert::extract_optional_count)] limit: Option<crate::convert::PyCount>,
    ) -> PyResult<PySeries> {
        let limit = limit.map(|l| l.into_non_negative("limit")).transpose()?;
        self.apply_fill(Keep::ValidOrBeyondLimit { limit }, Some(value))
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
    pub(crate) fn fill_nan(&self, value: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        let col = self.inner.data();
        let fill = Fill::of(Some(value), &self.inner)?;
        let budget = crate::try_tracked()?;
        let data = match fill {
            Fill::Na => crate::series_support::fill_nan_selection_funded(
                col, volas_core::Replacement::Missing, &budget,
            ).map_err(pyerr)?,
            Fill::Series(other) => crate::series_support::fill_nan_selection_funded(
                col, volas_core::Replacement::Aligned(&other), &budget,
            ).map_err(pyerr)?,
            Fill::Scalar(scalar) => scalar.with_replacement(col.dtype(), |replacement| {
                crate::series_support::fill_nan_selection_funded(col, replacement, &budget).map_err(pyerr)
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
    pub(crate) fn where_(&self, cond: &PySeries, other: Option<&Bound<'_, PyAny>>) -> PyResult<PySeries> {
        self.apply_condition(cond, other, true)
    }

    /// pandas `Series.mask`: the inverse of `where` — replace with `other` where
    /// `cond` is True, keep self elsewhere.
    #[pyo3(signature = (cond, other = None))]
    pub(crate) fn mask(&self, cond: &PySeries, other: Option<&Bound<'_, PyAny>>) -> PyResult<PySeries> {
        self.apply_condition(cond, other, false)
    }

    // --- TA-Lib "Math Transform" group: element-wise, NaN-preserving (a NaN or an
    // out-of-domain input — e.g. sqrt of a negative, asin outside [-1, 1] — yields
    // NaN, matching TA-Lib). Implemented as Series methods, not directives.
    /// Element-wise arc cosine (TA-Lib ACOS).
    pub(crate) fn acos(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.math_transform(py, f64::acos)
    }
    /// Element-wise arc sine (TA-Lib ASIN).
    pub(crate) fn asin(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.math_transform(py, f64::asin)
    }
    /// Element-wise arc tangent (TA-Lib ATAN).
    pub(crate) fn atan(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.math_transform(py, f64::atan)
    }
    /// Element-wise ceiling (TA-Lib CEIL).
    pub(crate) fn ceil(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.math_transform(py, f64::ceil)
    }
    /// Element-wise cosine (TA-Lib COS).
    pub(crate) fn cos(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.math_transform(py, f64::cos)
    }
    /// Element-wise hyperbolic cosine (TA-Lib COSH).
    pub(crate) fn cosh(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.math_transform(py, f64::cosh)
    }
    /// Element-wise base-e exponential (TA-Lib EXP).
    pub(crate) fn exp(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.math_transform(py, f64::exp)
    }
    /// Element-wise floor (TA-Lib FLOOR).
    pub(crate) fn floor(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.math_transform(py, f64::floor)
    }
    /// Element-wise natural logarithm (TA-Lib LN).
    pub(crate) fn ln(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.math_transform(py, f64::ln)
    }
    /// Element-wise base-10 logarithm (TA-Lib LOG10).
    pub(crate) fn log10(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.math_transform(py, f64::log10)
    }
    /// Element-wise sine (TA-Lib SIN).
    pub(crate) fn sin(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.math_transform(py, f64::sin)
    }
    /// Element-wise hyperbolic sine (TA-Lib SINH).
    pub(crate) fn sinh(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.math_transform(py, f64::sinh)
    }
    /// Element-wise square root (TA-Lib SQRT).
    pub(crate) fn sqrt(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.math_transform(py, f64::sqrt)
    }
    /// Element-wise tangent (TA-Lib TAN).
    pub(crate) fn tan(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.math_transform(py, f64::tan)
    }
    /// Element-wise hyperbolic tangent (TA-Lib TANH).
    pub(crate) fn tanh(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.math_transform(py, f64::tanh)
    }
}

impl PySeries {
    fn apply_condition(&self, cond: &PySeries, other: Option<&Bound<'_, PyAny>>, keep_on_true: bool) -> PyResult<PySeries> {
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
        require_aligned(self.inner.index(), cond.inner.index())?;
        let keep = Keep::Condition { values, keep_on_true };
        let replacement = Fill::of(other, &self.inner)?;
        let out = if needs_replacement(values, keep_on_true) {
            replacement.apply_keep(self.inner.data(), keep)?
        } else {
            Fill::Na.apply_keep(self.inner.data(), keep)?
        };
        col_to_series(&self.inner, out)
    }

    fn apply_fill(&self, keep: Keep<'_>, other: Option<&Bound<'_, PyAny>>) -> PyResult<PySeries> {
        let fill = Fill::of(other, &self.inner)?;
        col_to_series(&self.inner, fill.apply_keep(self.inner.data(), keep)?)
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

    fn math_transform(&self, py: Python<'_>, map: impl Fn(f64) -> f64 + Send + Sync) -> PyResult<PySeries> {
        let budget = crate::try_tracked()?;
        let data = py
            .detach(|| {
                let col = self.inner.data();
                col.require_numeric()?;
                col.check_f64_domain("a math transform")?;
                let mut res = budget.try_reserve(0, "math transform bytes")?;
                let mut out =
                    try_alloc_exact_vec::<f64>(col.len(), &mut res, "math transform bytes")?;
                for i in 0..col.len() {
                    let v = if col.is_valid(i) { map(col.get_f64(i)) } else { 0.0 };
                    out.push(v);
                }
                let bytes = (out.capacity() as u128)
                    .saturating_mul(std::mem::size_of::<f64>() as u128)
                    .min(u64::MAX as u128) as u64;
                let carved = res.carve_retained(bytes, "math transform bytes")?;
                let buf = volas_core::Buffer::try_from_vec_with_reservation(out, carved)?;
                let mut validity = col.validity().clone();
                validity.admit_on(&budget, "math transform bytes")?;
                Column::from_f64_buffer(buf, validity)
            })
            .map_err(pyerr)?;
        col_to_series(&self.inner, data)
    }
}
