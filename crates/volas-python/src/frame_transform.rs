//! `DataFrame` column-wise transforms and missing-value handling
//! (cumulatives, diff/shift/rank, clip/round, fillna/ffill/where/mask, rolling/ewm).


use pyo3::prelude::*;
use volas_core::budget::try_alloc_exact_vec;
use volas_core::column::selection::Replacement;
use volas_core::{Column, DType};

use crate::cell_scalar::CellScalar;
use crate::convert::DecimalPlaces;
use crate::errors::pyerr;
use crate::frame::PyDataFrame;
use crate::frame_window::{PyEwmFrame, PyExpandingFrame, PyRollingFrame};
use crate::series_support::FillScalar;
use crate::series_transform::ReplacedCells;

/// Resolved, GIL-free scalar replacement values per column dtype.
pub(crate) struct ResolvedFill<'a> {
    cells: [Option<Column>; DType::ALL.len()],
    utf8_text: Option<&'a str>,
}

impl ResolvedFill<'_> {
    #[inline]
    pub(crate) fn replacement(&self, dtype: DType) -> Replacement<'_> {
        if dtype == DType::Utf8 {
            if let Some(text) = self.utf8_text {
                return Replacement::Text(text);
            }
        }
        match &self.cells[dtype as usize] {
            Some(col) => Replacement::Cell(col),
            None => Replacement::Missing,
        }
    }
}

#[inline]
fn push_unique_dtype(out: &mut [DType; DType::ALL.len()], len: &mut usize, dtype: DType) {
    if !out[..*len].contains(&dtype) {
        out[*len] = dtype;
        *len += 1;
    }
}

fn resolve_non_utf8(
    fill: &FillScalar<'_, '_>,
    dtypes: &[DType],
    cells: &mut [Option<Column>; DType::ALL.len()],
) -> PyResult<()> {
    for &dtype in dtypes {
        fill.with_replacement(dtype, |r| {
            cells[dtype as usize] = match r {
                Replacement::Missing => None,
                Replacement::Cell(col) => Some(col.clone()),
                Replacement::Text(_) | Replacement::Aligned(_) => {
                    unreachable!("non-Utf8 scalar fill produces Missing or Cell")
                }
            };
            Ok(())
        })?;
    }
    Ok(())
}

/// Resolve `fill` for each needed `DType` (in column order) while holding the GIL,
/// then run `apply` with a `Send + Sync` [`ResolvedFill`] so the O(N) column passes
/// execute inside a single `py.detach` without copying string fills.
pub(crate) fn with_resolved_fill<T>(
    fill: Option<&FillScalar<'_, '_>>,
    needed_dtypes: &[DType],
    apply: impl FnOnce(&ResolvedFill<'_>) -> PyResult<T>,
) -> PyResult<T> {
    let mut cells: [Option<Column>; DType::ALL.len()] = std::array::from_fn(|_| None);
    let Some(fill) = fill else {
        return apply(&ResolvedFill { cells, utf8_text: None });
    };
    let Some(utf8_pos) = needed_dtypes.iter().position(|&d| d == DType::Utf8) else {
        resolve_non_utf8(fill, needed_dtypes, &mut cells)?;
        return apply(&ResolvedFill { cells, utf8_text: None });
    };
    resolve_non_utf8(fill, &needed_dtypes[..utf8_pos], &mut cells)?;
    fill.with_replacement(DType::Utf8, |utf8_repl| {
        let utf8_text = match utf8_repl {
            Replacement::Text(text) => Some(text),
            Replacement::Missing => None,
            Replacement::Cell(col) => {
                cells[DType::Utf8 as usize] = Some(col.clone());
                None
            }
            Replacement::Aligned(_) => unreachable!("scalar fill never produces Aligned"),
        };
        resolve_non_utf8(fill, &needed_dtypes[utf8_pos + 1..], &mut cells)?;
        apply(&ResolvedFill { cells, utf8_text })
    })
}

#[pymethods]
impl PyDataFrame {

    /// Element-wise membership in `values` -> a boolean frame (pandas `isin`),
    /// following `==` admission per column.
    pub(crate) fn isin(&self, py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<PyDataFrame> {
        let mut budget = crate::try_tracked()?;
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
        py: Python<'_>,
        to_replace: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<PyDataFrame> {
        let mut budget = crate::try_tracked()?;
        let frame = {
            let df = py.detach(|| self.data_view(&mut budget))?;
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
            let (matched_dtypes, matched_len) = py
                .detach(|| df.replacement_matched_dtypes(&olds))
                .map_err(pyerr)?;
            let mut written_by_dtype: [Option<Column>; DType::ALL.len()] =
                std::array::from_fn(|_| None);
            for &dtype in &matched_dtypes[..matched_len] {
                written_by_dtype[dtype as usize] = Some(replaced.written(dtype, &mut budget)?);
            }
            drop(replaced);
            let out = py
                .detach(|| df.replace_cells_funded(&olds, &written_by_dtype, &budget))
                .map_err(pyerr);
            drop(written_by_dtype);
            drop(olds);
            drop(olds_res);
            out?
        };
        PyDataFrame::plain_in(frame, &budget)
    }
    /// Linear interpolation per numeric column. Leading and trailing gaps stay missing.
    pub(crate) fn interpolate(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
        let mut budget = crate::try_tracked()?;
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
        let mut budget = crate::try_tracked()?;
        Ok(PyRollingFrame {
            frame: self.data_view(&mut budget)?.into_owned(),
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
        let mut budget = crate::try_tracked()?;
        Ok(PyExpandingFrame {
            frame: self.data_view(&mut budget)?.into_owned(),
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
        let mut budget = crate::try_tracked()?;
        Ok(PyEwmFrame {
            frame: self.data_view(&mut budget)?.into_owned(),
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
        py.detach(|| {
            let mut budget = crate::try_tracked()?;
            let df = self.data_view(&mut budget)?;
            let out = df.isnan_funded(&budget).map_err(pyerr)?;
            drop(df);
            PyDataFrame::plain_in(out, &budget)
        })
    }

    /// Identify valid finite cells.
    pub(crate) fn isfinite(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
        py.detach(|| {
            let mut budget = crate::try_tracked()?;
            let df = self.data_view(&mut budget)?;
            let out = df.isfinite_funded(&budget).map_err(pyerr)?;
            drop(df);
            PyDataFrame::plain_in(out, &budget)
        })
    }

    /// Replace valid NaN cells in each column.
    pub(crate) fn fill_nan(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<PyDataFrame> {
        let mut budget = crate::try_tracked()?;
        let df = py.detach(|| self.data_view(&mut budget))?;
        let fill = FillScalar::of_frame(value)?;
        let mut needed_dtypes = [DType::F64; DType::ALL.len()];
        let mut needed_len = 0usize;
        if fill.is_some() {
            for col in df.columns() {
                if matches!(col.dtype(), DType::F32 | DType::F64) {
                    push_unique_dtype(&mut needed_dtypes, &mut needed_len, col.dtype());
                }
            }
        }
        with_resolved_fill(fill.as_ref(), &needed_dtypes[..needed_len], |resolved| {
            py.detach(|| {
                let out = df
                    .fill_nan_funded(|d| resolved.replacement(d), &budget)
                    .map_err(pyerr)?;
                PyDataFrame::plain_in(out, &budget)
            })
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
        py: Python<'_>,
        value: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = crate::convert::extract_optional_count)] limit: Option<crate::convert::PyCount>,
    ) -> PyResult<PyDataFrame> {
        let mut budget = crate::try_tracked()?;
        let view = py.detach(|| self.data_view(&mut budget))?;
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
            return py.detach(|| {
                let out = view.try_clone_funded(&budget).map_err(pyerr)?;
                PyDataFrame::plain_in(out, &budget)
            });
        };
        let mut needed_dtypes = [DType::F64; DType::ALL.len()];
        let mut needed_len = 0usize;
        for c in view.columns() {
            if c.has_missing() {
                push_unique_dtype(&mut needed_dtypes, &mut needed_len, c.dtype());
            }
        }
        with_resolved_fill(Some(&fill), &needed_dtypes[..needed_len], |resolved| {
            py.detach(|| {
                let out = view
                    .fillna_funded(limit, |d| resolved.replacement(d), &budget)
                    .map_err(pyerr)?;
                PyDataFrame::plain_in(out, &budget)
            })
        })
    }

    /// Forward-fill missing cells in every column (pandas `ffill`), dtype-aware.
    pub(crate) fn ffill(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
        self.fill_dir(py, true)
    }

    /// Backward-fill missing cells in every column (pandas `bfill`), dtype-aware.
    pub(crate) fn bfill(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
        self.fill_dir(py, false)
    }

    /// Round each numeric column to `decimals` places (any int): floats to the correctly
    /// rounded decimal (Python's `round`), ints integer-exact; other columns unchanged.
    #[pyo3(signature = (decimals = DecimalPlaces(0)), text_signature = "($self, /, decimals=0)")]
    pub(crate) fn round(&self, py: Python<'_>, decimals: DecimalPlaces) -> PyResult<PyDataFrame> {
        self.apply_unary(py, volas_core::UnaryOp::Round { decimals: decimals.0 })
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
        self.apply_unary(py, volas_core::UnaryOp::Abs)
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
        self.apply_unary(py, volas_core::UnaryOp::Clip { lower, upper })
    }
    /// Column-wise discrete difference (pandas `diff`), dtype-preserving; the gap
    /// is missing (`volas.NA` across every dtype).
    #[pyo3(signature = (n = 1))]
    pub(crate) fn diff(&self, py: Python<'_>, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PyDataFrame> {
        self.apply_unary(py, volas_core::UnaryOp::Diff { n })
    }
    /// Column-wise shift by `n` rows (pandas `shift`), dtype-preserving; the
    /// vacated cells are missing (`volas.NA` across every dtype).
    #[pyo3(signature = (n = 1))]
    pub(crate) fn shift(&self, py: Python<'_>, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PyDataFrame> {
        self.apply_unary(py, volas_core::UnaryOp::Shift { n })
    }
    /// Column-wise rank (pandas `rank`); always float.
    #[pyo3(signature = (method = "average", ascending = true, pct = false))]
    pub(crate) fn rank(&self, py: Python<'_>, method: &str, ascending: bool, pct: bool) -> PyResult<PyDataFrame> {
        let method = crate::series_transform::rank_method(method)?;
        self.apply_unary(py, volas_core::UnaryOp::Rank { method, ascending, pct })
    }

    /// pandas `DataFrame.where`: keep each cell where `cond` is True, else `other`
    /// (a typed scalar, resolved per column like the Series surface; default /
    /// `volas.NA` is a dtype-preserving NA fill). `cond` is a same-shape boolean
    /// frame (e.g. from `isna`). The inverse is `mask`.
    #[pyo3(name = "where", signature = (cond, other = None))]
    pub(crate) fn where_(
        &self,
        py: Python<'_>,
        cond: &PyDataFrame,
        other: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyDataFrame> {
        self.where_mask(py, cond, other, true)
    }

    /// pandas `DataFrame.mask`: replace each cell with `other` where `cond` is
    /// True, keep it elsewhere — the inverse of `where`.
    #[pyo3(signature = (cond, other = None))]
    pub(crate) fn mask(
        &self,
        py: Python<'_>,
        cond: &PyDataFrame,
        other: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyDataFrame> {
        self.where_mask(py, cond, other, false)
    }

    /// Boolean mask of missing cells (every dtype via the column validity) -> a
    /// bool DataFrame (pandas `isna`).
    pub(crate) fn isna(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
        self.mask_na(py, true)
    }

    /// Boolean mask of present (valid) cells -> a bool DataFrame (pandas `notna`).
    pub(crate) fn notna(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
        self.mask_na(py, false)
    }
}

impl PyDataFrame {
    fn apply_unary(&self, py: Python<'_>, op: volas_core::UnaryOp) -> PyResult<PyDataFrame> {
        py.detach(|| {
            let mut budget = crate::try_tracked()?;
            let df = self.data_view(&mut budget)?;
            let out = df.unary_funded(op, &budget).map_err(pyerr)?;
            drop(df);
            PyDataFrame::plain_in(out, &budget)
        })
    }

    fn cumulative(
        &self, py: Python<'_>, operation: volas_core::Reduction, options: volas_core::ReductionOptions,
    ) -> PyResult<PyDataFrame> {
        py.detach(|| {
            let mut budget = crate::try_tracked()?;
            let df = self.data_view(&mut budget)?;
            let out = df
                .cumulatively_reduce_funded(operation, options, &budget)
                .map_err(pyerr)?;
            drop(df);
            PyDataFrame::plain_in(out, &budget)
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
            let mut budget = crate::try_tracked()?;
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
