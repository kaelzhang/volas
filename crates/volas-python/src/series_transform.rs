//! `Series` element-wise transforms + missing-value handling (cumulatives, shift,
//! fillna/ffill, clip/round/rank, the math/trig functions, rolling/ewm, where/mask).

use std::sync::Arc;

use pyo3::prelude::*;
use volas_core::column::selection::Keep;
use volas_core::materialization::MemoryBudget;
use volas_core::{BoolOp, CellKey, CmpOp, Column, DType, RankMethod, Series};

use crate::cell_scalar::CellScalar;
use crate::coerce::{parse_cast_target, pyany_to_column};
use crate::convert::DecimalPlaces;
use crate::errors::pyerr;
use crate::series::PySeries;
use crate::series_support::{
    col_to_series, needs_replacement, require_aligned, series_cmp, Fill,
};

pub(crate) fn parse_rank_method(method: &str) -> Option<RankMethod> {
    Some(match method {
        "average" => RankMethod::Average,
        "min" => RankMethod::Min,
        "max" => RankMethod::Max,
        "first" => RankMethod::First,
        "dense" => RankMethod::Dense,
        _ => return None,
    })
}

pub(crate) fn rank_method(method: &str) -> PyResult<RankMethod> {
    parse_rank_method(method)
        .ok_or_else(|| crate::errors::val_err(format!("rank: unknown method '{method}'")))
}

#[pymethods]
impl PySeries {

    /// Element-wise membership in `values` -> bool Series (pandas `isin`).
    /// Follows `==` admission (`isin([a, b])` means `== a or == b`): missing cells
    /// match missing values; bool compares as numeric 0 / 1; incompatible dtypes
    /// raise `DTypeError`; datetime text is parsed via `locate_ns_in_tz`.
    pub(crate) fn isin(&self, py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        let dtype = self.inner.data().dtype();
        let probe = match pyany_to_column(values, None) {
            Ok(col) => match admit_isin_probe(dtype, &col)? {
                std::borrow::Cow::Borrowed(_) => col,
                std::borrow::Cow::Owned(parsed) => parsed,
            },
            Err(err)
                if dtype == DType::Datetime
                    && err.is_instance_of::<pyo3::exceptions::PyTypeError>(py) =>
            {
                match parse_datetime_sequence_probe(values)? {
                    Some(parsed) => parsed,
                    None => return Err(err),
                }
            }
            Err(err) => return Err(err),
        };
        let out = py
            .detach(|| self.inner.data().isin(&probe, &mut MemoryBudget::host_default()))
            .map_err(pyerr)?;
        col_to_series(&self.inner, out)
    }
}

/// Admit a probe column for `isin` on a column of `target` dtype, following `==`
/// admission so `isin([a, b])` never diverges from `== a or == b`.
pub(crate) fn admit_isin_probe<'a>(
    target: DType,
    probe: &'a Column,
) -> PyResult<std::borrow::Cow<'a, Column>> {
    if probe.is_empty() {
        return Ok(std::borrow::Cow::Borrowed(probe));
    }
    if probe.dtype() == DType::F64 && probe.na_count() == probe.len() {
        return Ok(std::borrow::Cow::Borrowed(probe));
    }
    match (target, probe.dtype()) {
        (DType::Datetime, DType::Datetime) => Ok(std::borrow::Cow::Borrowed(probe)),
        (DType::Datetime, DType::Utf8) => parse_datetime_text_probe(probe).map(std::borrow::Cow::Owned),
        (DType::Datetime, _) => Err(pyerr(volas_core::VolasError::DType(
            "cannot compare a datetime column with a non-datetime scalar".into(),
        ))),
        (DType::Utf8, DType::Utf8) => Ok(std::borrow::Cow::Borrowed(probe)),
        (DType::Utf8, DType::Datetime) => Err(pyerr(volas_core::VolasError::DType(
            "a datetime scalar requires a datetime column".into(),
        ))),
        (DType::Utf8, _) => Err(pyerr(volas_core::VolasError::DType(
            "cannot compare a str column with a non-string scalar".into(),
        ))),
        (_, DType::Datetime) => Err(pyerr(volas_core::VolasError::DType(
            "a datetime scalar requires a datetime column".into(),
        ))),
        (_, DType::Utf8) => Err(pyerr(volas_core::VolasError::DType(
            "unsupported operand for a comparison".into(),
        ))),
        _ => Ok(std::borrow::Cow::Borrowed(probe)),
    }
}

fn build_datetime_probe(mut instants: Vec<i64>, has_na: bool) -> PyResult<Column> {
    if !has_na {
        return Column::datetime(instants).map_err(pyerr);
    }
    let valid_count = instants.len();
    instants.push(0);
    let validity = volas_core::Validity::from_valid_iter(
        valid_count + 1,
        (0..valid_count + 1).map(|i| i < valid_count),
    )
    .map_err(pyerr)?;
    Column::from_datetime_buffer(volas_core::Buffer::from_vec(instants), validity).map_err(pyerr)
}

fn parse_datetime_text_probe(probe: &Column) -> PyResult<Column> {
    let volas_core::ColumnView::Str(strings, validity) = probe.view() else {
        unreachable!("only Utf8 probes reach parse_datetime_text_probe");
    };
    let mut instants = volas_core::reserve_rows::<i64>(probe.len(), "datetime isin probe").map_err(pyerr)?;
    let mut has_na = false;
    for row in 0..probe.len() {
        if !validity.is_valid(row) {
            has_na = true;
            continue;
        }
        let text = strings.get(row);
        if volas_core::datetime::is_nat_text(text) {
            has_na = true;
            continue;
        }
        match volas_core::datetime::locate_ns_in_tz(text, &volas_core::tz::Tz::Naive).map_err(pyerr)? {
            volas_core::datetime::TextInstant::Exact(ns) => instants.push(ns),
            volas_core::datetime::TextInstant::Between { .. } => {}
        }
    }
    build_datetime_probe(instants, has_na)
}

/// Parse a Python list/tuple mixing datetime text and datetime scalars/NaT for a
/// datetime column's `isin`, applying the same per-element admission as `==`.
pub(crate) fn parse_datetime_sequence_probe(values: &Bound<'_, PyAny>) -> PyResult<Option<Column>> {
    if !(values.is_instance_of::<pyo3::types::PyList>()
        || values.is_instance_of::<pyo3::types::PyTuple>())
    {
        return Ok(None);
    }
    let len = values.len()?;
    let mut instants = volas_core::reserve_rows::<i64>(len, "datetime isin probe").map_err(pyerr)?;
    let mut has_na = false;
    for item in values.try_iter()? {
        let item = item?;
        let scalar = CellScalar::of(&item)?;
        if scalar.is_missing_symbol() {
            has_na = true;
            continue;
        }
        if let Some(text) = scalar.text()? {
            let s = text.to_cow()?;
            if volas_core::datetime::is_nat_text(&s) {
                has_na = true;
            } else {
                match volas_core::datetime::locate_ns_in_tz(&s, &volas_core::tz::Tz::Naive).map_err(pyerr)? {
                    volas_core::datetime::TextInstant::Exact(ns) => instants.push(ns),
                    volas_core::datetime::TextInstant::Between { .. } => {}
                }
            }
            continue;
        }
        if scalar.is_instant() {
            let ns = crate::scalar::parse_ts(scalar.value())?;
            if ns == volas_core::datetime::NAT {
                has_na = true;
            } else {
                instants.push(ns);
            }
            continue;
        }
        return Err(pyerr(volas_core::VolasError::DType(format!(
            "cannot convert {} to a datetime cell: expected a Timestamp, a datetime or a datetime string",
            scalar.value().get_type().name()?
        ))));
    }
    build_datetime_probe(instants, has_na).map(Some)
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
    if operand.is_missing_symbol() {
        operand.require_missing_operand_dtype(dtype)?;
        return Column::na_of(dtype, 1).map(Some).map_err(pyerr);
    }
    if dtype == volas_core::DType::Datetime {
        if let Some(text) = operand.text()? {
            let s = text.to_cow()?;
            if volas_core::datetime::is_nat_text(&s) {
                return Column::na_of(DType::Datetime, 1).map(Some).map_err(pyerr);
            }
            return match volas_core::datetime::locate_ns_in_tz(&s, &volas_core::tz::Tz::Naive) {
                Ok(volas_core::datetime::TextInstant::Exact(ns)) => CellScalar::datetime_cell(ns).map(Some),
                Ok(volas_core::datetime::TextInstant::Between { .. }) | Err(_) => Ok(None),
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
    operand.comparison(dtype).map(Some)
}

/// Integral floats and integers match exactly in replacements. Bool keeps its
/// own keys, while NA and NaN keep the two distinct missing/value keys.
pub(crate) fn replacement_key(col: &Column, row: usize) -> Option<CellKey<'_>> {
    if col.dtype() == DType::Bool {
        col.cell_key(row)
    } else {
        col.membership_key(row)
    }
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
        let above = series_cmp(&self.inner, left, lo)?;
        let below = series_cmp(&self.inner, right, hi)?;
        let both = above.inner.data().logical(below.inner.data(), BoolOp::And).map_err(pyerr)?;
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
        let col = self.inner.data();
        let Some(old) = cells.matched(col.dtype())? else {
            return col_to_series(&self.inner, col.clone());
        };
        let key = replacement_key(&old, 0);
        let planned = col
            .plan_replace(|i| replacement_key(col, i) == key, || cells.written(col.dtype()))
            .map_err(pyerr)??;
        col_to_series(&self.inner, planned.run().map_err(pyerr)?)
    }

    /// Linear interpolation across interior missing values (pandas
    /// `interpolate(method='linear')`); leading/trailing gaps stay missing.
    pub(crate) fn interpolate(&self, py: Python<'_>) -> PyResult<PySeries> {
        let data = py.detach(|| self.inner.data().interpolate(&mut MemoryBudget::host_default())).map_err(pyerr)?;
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
            alpha: spec.alpha,
            adjust: spec.adjust,
            clock: spec.clock,
            nan_policy: spec.nan_policy,
            min_periods: spec.min_periods,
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
        let data = py.detach(|| self.inner.data().shift(n)).map_err(pyerr)?;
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
        let data = py.detach(|| self.inner.data().diff(n)).map_err(pyerr)?;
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
        let data = py.detach(|| self.inner.data().isnan_in_budget(&mut MemoryBudget::host_default())).map_err(pyerr)?;
        col_to_series(&self.inner, data)
    }

    /// Identify valid finite cells.
    pub(crate) fn isfinite(&self, py: Python<'_>) -> PyResult<PySeries> {
        let data = py.detach(|| self.inner.data().isfinite_in_budget(&mut MemoryBudget::host_default())).map_err(pyerr)?;
        col_to_series(&self.inner, data)
    }

    /// Replace valid NaN cells.
    pub(crate) fn fill_nan(&self, value: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        let col = self.inner.data();
        let fill = Fill::of(Some(value), &self.inner)?;
        let mut budget = MemoryBudget::host_default();
        let data = match fill {
            Fill::Na => col.fill_nan_in_budget(volas_core::Replacement::Missing, &mut budget).map_err(pyerr)?,
            Fill::Series(other) => col.fill_nan_in_budget(volas_core::Replacement::Aligned(&other), &mut budget).map_err(pyerr)?,
            Fill::Scalar(scalar) => scalar.with_replacement(col.dtype(), |replacement| {
                col.fill_nan_in_budget(replacement, &mut budget).map_err(pyerr)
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
            let mut positions = volas_core::reserve_rows(col.len() - dropped, "non-NaN row positions").map_err(pyerr)?;
            positions.extend((0..col.len()).filter(|&row| !col.is_nan_at(row)));
            self.reindexed(&positions)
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
        let data = py.detach(|| self.inner.data().na_mask(false)).map_err(pyerr)?;
        col_to_series(&self.inner, data)
    }

    /// Boolean mask of present (non-missing) values.
    pub(crate) fn notna(&self, py: Python<'_>) -> PyResult<PySeries> {
        let data = py.detach(|| self.inner.data().na_mask(true)).map_err(pyerr)?;
        col_to_series(&self.inner, data)
    }

    /// Drop NA elements (carries their index labels with them).
    pub(crate) fn dropna(&self, py: Python<'_>) -> PyResult<PySeries> {
        let inner = py.detach(|| self.inner.drop_missing(&mut MemoryBudget::host_default())).map_err(pyerr)?;
        Ok(PySeries { inner })
    }

    /// Cast to a dtype (`'float64'` / `'int64'` / `'bool'` / `'str'` /
    /// `'datetime64[ns]'` / ...), pandas `astype`.
    pub(crate) fn astype(&self, py: Python<'_>, dtype: &str) -> PyResult<PySeries> {
        let target = parse_cast_target(dtype)?;
        let col = py.detach(|| self.inner.data().astype(target)).map_err(pyerr)?;
        Ok(PySeries {
            inner: Series::new(self.inner.name().map(str::to_owned), col, Arc::clone(self.inner.index())).map_err(pyerr)?,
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
        let data = py.detach(|| self.inner.data().round(decimals)).map_err(pyerr)?;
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
        let data = py.detach(|| self.inner.data().rank(method, ascending, pct)).map_err(pyerr)?;
        col_to_series(&self.inner, data)
    }

    /// Element-wise absolute value (pandas `abs`), dtype-preserving.
    pub(crate) fn abs(&self, py: Python<'_>) -> PyResult<PySeries> {
        let data = py.detach(|| self.inner.data().abs()).map_err(pyerr)?;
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
        let out = py.detach(|| data.clip(lower, upper)).map_err(pyerr)?;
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
        let result = py
            .detach(|| {
                self.inner
                    .data()
                    .cumulatively_reduce(operation, options, &mut MemoryBudget::host_default())
            })
            .map_err(pyerr)?;
        col_to_series(&self.inner, result)
    }

    fn math_transform(&self, py: Python<'_>, map: impl Fn(f64) -> f64 + Send) -> PyResult<PySeries> {
        let data = py
            .detach(|| self.inner.data().math_transform(map, &mut MemoryBudget::host_default()))
            .map_err(pyerr)?;
        col_to_series(&self.inner, data)
    }
}
