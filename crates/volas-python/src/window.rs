//! The `rolling` / `expanding` / `ewm` window API — thin bindings over the
//! [`volas_compute::window`] kernels (pandas window semantics: NaN = missing,
//! skipped; `min_periods` gates each cell).
//!
//! This surface exists for pandas COMPATIBILITY (research / labeling code that
//! moves over verbatim). It is deliberately not the recommended path: a window
//! result is a plain Series — it does not join the directive cache and is NOT
//! incrementally refreshed by `append` / `fulfill`. In a live trading system
//! use the directive forms (`df['ma:20']`, `df['median:30']`, …), which are
//! the same kernels with caching and O(lookback) per-bar refresh.

use std::{borrow::Cow, sync::Arc};
use crate::{non_negative, pyerr};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use volas_compute::window as w;
use volas_core::{Column, ColumnOp, ColumnView, DType, Series, WindowOutputKind};

use crate::series::PySeries;

pub(crate) fn validate_ewm_sum(adjust: bool) -> PyResult<()> {
    if !adjust {
        return Err(PyValueError::new_err(
            "ewm sum is not implemented with adjust=False (pandas raises too)",
        ));
    }
    Ok(())
}

pub(crate) fn window_err(err: w::WindowError) -> PyErr { PyValueError::new_err(err.to_string()) }

/// Resolve pandas's four exclusive EW decay spellings to the smoothing factor.
pub(crate) fn resolve_alpha(
    com: Option<f64>,
    span: Option<f64>,
    halflife: Option<f64>,
    alpha: Option<f64>,
) -> PyResult<f64> {
    let given = [com.is_some(), span.is_some(), halflife.is_some(), alpha.is_some()];
    if given.iter().filter(|&&g| g).count() != 1 {
        return Err(PyValueError::new_err(
            "ewm requires exactly one of com / span / halflife / alpha",
        ));
    }
    // A NaN or infinite decay degenerates to alpha=0 / NaN — an all-NA or
    // frozen no-signal column. alpha=0 is already rejected, so the other
    // spellings must reject their equivalent too.
    if let Some(c) = com {
        if !(c >= 0.0 && c.is_finite()) {
            return Err(PyValueError::new_err("ewm com must be finite and >= 0"));
        }
        return Ok(1.0 / (1.0 + c));
    }
    if let Some(s) = span {
        if !(s >= 1.0 && s.is_finite()) {
            return Err(PyValueError::new_err("ewm span must be finite and >= 1"));
        }
        return Ok(2.0 / (s + 1.0));
    }
    if let Some(h) = halflife {
        if !(h > 0.0 && h.is_finite()) {
            return Err(PyValueError::new_err("ewm halflife must be finite and > 0"));
        }
        return Ok(-(-(2.0f64.ln()) / h).exp_m1());
    }
    let a = alpha.expect("exactly one spelling is set");
    w::validate_alpha(a).map_err(window_err)?;
    Ok(a)
}

/// The shared engine: a window specification over one series. `window ==
/// usize::MAX` is the expanding window (`center` is rolling-only, like pandas).
pub(crate) struct WinSpec {
    pub(crate) window: usize,
    pub(crate) min_periods: usize,
    pub(crate) center: bool,
}

impl WinSpec {
    /// pandas `center=True` labels each window at its center: the window for
    /// label `i` is `[i - window/2, i + (window - window/2 - 1)]`, CLIPPED at
    /// both edges (a clipped window still emits once `min_periods` present
    /// values remain). Implemented by padding `fwd` trailing NaNs — padding is
    /// "missing", so the trailing kernels produce exactly the clipped
    /// centered semantics — then re-slicing the labels. The kernel receives the
    /// trailing window length to use (see [`geometry`](Self::geometry)).
    fn run(&self, data: &[f64], k: impl FnOnce(&[f64], usize) -> Result<Vec<f64>, w::WindowError>) -> PyResult<Vec<f64>> {
        let n = data.len();
        w::validate_window(self.window, self.min_periods).map_err(window_err)?;
        let (window, fwd) = self.geometry(n);
        if fwd == 0 {
            return k(data, window).map_err(window_err);
        }
        let out = k(&padded(data, fwd), window).map_err(window_err)?;
        Ok(out[fwd..fwd + n].to_vec())
    }

    /// The admitted plan of this window over `n` rows producing `output`, with a
    /// pairwise statistic's `other` operand.
    pub(crate) fn op(&self, n: usize, output: WindowOutputKind, other: Option<DType>) -> ColumnOp {
        ColumnOp::WindowAgg { output, pad: self.pad(n), other }
    }

    /// The forward padding rows a centered window adds to `n` rows.
    pub(crate) fn pad(&self, n: usize) -> usize {
        self.geometry(n).1
    }

    /// A float64 aggregation of `s`, admitted before its input copy, kernel
    /// output or result exists.
    fn f64_window(
        &self,
        s: &Series,
        op: &str,
        k: impl FnOnce(&[f64], usize) -> Result<Vec<f64>, w::WindowError>,
    ) -> PyResult<PySeries> {
        w::validate_window(self.window, self.min_periods).map_err(window_err)?;
        let out = crate::admit_op(s.data(), self.op(s.len(), WindowOutputKind::F64, None), |c| {
            Ok(Column::f64(self.run(&window_input(c, op)?, k)?))
        })?;
        series_like(s, out)
    }

    /// An int64 count-like aggregation of `s` (`nunique`), admitted first.
    fn i64_window(
        &self,
        s: &Series,
        op: &str,
        k: impl FnOnce(&[f64], usize) -> Result<Vec<f64>, w::WindowError>,
    ) -> PyResult<PySeries> {
        w::validate_window(self.window, self.min_periods).map_err(window_err)?;
        let out = crate::admit_op(s.data(), self.op(s.len(), WindowOutputKind::I64, None), |c| {
            Ok(counts(&self.run(&window_input(c, op)?, k)?))
        })?;
        series_like(s, out)
    }

    /// Keep the declared window and bound its forward padding by `n`. Reaching
    /// past all data is equivalent to reaching its end. Kernel scratch buffers
    /// also reserve at most the data length, so a huge window does not allocate
    /// a huge buffer or change the parameter domain seen by the kernel.
    fn geometry(&self, n: usize) -> (usize, usize) {
        if !self.center {
            return (self.window, 0);
        }
        let fwd = self.window - self.window / 2 - 1;
        (self.window, fwd.min(n))
    }

    pub(crate) fn count(&self, s: &Series) -> PyResult<PySeries> {
        // count gates on window COVERAGE (see the kernel), so it handles
        // `center` itself instead of going through the NaN-padding `run`.
        w::validate_window(self.window, self.min_periods).map_err(window_err)?;
        // The count kernel centres its window itself: nothing is padded.
        let op = ColumnOp::WindowAgg { output: WindowOutputKind::I64, pad: 0, other: None };
        let out = crate::admit_op(s.data(), op, |c| {
            let values = match c.view() {
                // The count only needs presence. Every valid int64 is present.
                ColumnView::I64(v, valid) => Cow::Owned((0..v.len()).map(|i| if valid.is_valid(i) { 0.0 } else { f64::NAN }).collect()),
                ColumnView::F64(v) => Cow::Borrowed(v.as_slice()),
                _ => Cow::Owned(c.to_f64_vec().map_err(crate::pyerr)?),
            };
            Ok(counts(&w::count(&values, self.window, self.min_periods, self.center).map_err(window_err)?))
        })?;
        series_like(s, out)
    }
    pub(crate) fn nunique(&self, s: &Series) -> PyResult<PySeries> {
        self.i64_window(s, "nunique", |d, win| w::nunique(d, win, self.min_periods))
    }
    pub(crate) fn sum(&self, s: &Series) -> PyResult<PySeries> {
        self.f64_window(s, "sum", |d, win| w::sum(d, win, self.min_periods))
    }
    pub(crate) fn mean(&self, s: &Series) -> PyResult<PySeries> {
        self.f64_window(s, "mean", |d, win| w::mean(d, win, self.min_periods))
    }
    pub(crate) fn median(&self, s: &Series) -> PyResult<PySeries> {
        self.f64_window(s, "median", |d, win| w::median(d, win, self.min_periods))
    }
    pub(crate) fn min(&self, s: &Series) -> PyResult<PySeries> {
        self.f64_window(s, "min", |d, win| w::min(d, win, self.min_periods))
    }
    pub(crate) fn max(&self, s: &Series) -> PyResult<PySeries> {
        self.f64_window(s, "max", |d, win| w::max(d, win, self.min_periods))
    }
    pub(crate) fn var(&self, s: &Series, ddof: usize) -> PyResult<PySeries> {
        self.f64_window(s, "var", |d, win| w::var(d, win, self.min_periods, ddof))
    }
    pub(crate) fn std(&self, s: &Series, ddof: usize) -> PyResult<PySeries> {
        self.f64_window(s, "std", |d, win| w::std(d, win, self.min_periods, ddof))
    }
    pub(crate) fn sem(&self, s: &Series, ddof: usize) -> PyResult<PySeries> {
        self.f64_window(s, "sem", |d, win| w::sem(d, win, self.min_periods, ddof))
    }
    pub(crate) fn skew(&self, s: &Series) -> PyResult<PySeries> {
        self.f64_window(s, "skew", |d, win| w::skew(d, win, self.min_periods))
    }
    pub(crate) fn kurt(&self, s: &Series) -> PyResult<PySeries> {
        self.f64_window(s, "kurt", |d, win| w::kurt(d, win, self.min_periods))
    }
    pub(crate) fn quantile(&self, s: &Series, q: f64, interpolation: &str) -> PyResult<PySeries> {
        self.f64_window(s, "quantile", |d, win| w::quantile(d, win, self.min_periods, q, interpolation))
    }
    pub(crate) fn rank(&self, s: &Series, method: &str, ascending: bool, pct: bool) -> PyResult<PySeries> {
        // a centered window ending in the padding ranks its last DATA row
        let n = s.len();
        self.f64_window(s, "rank", |d, win| w::rank_padded(d, win, self.min_periods, method, ascending, pct, n))
    }
    /// `first` / `last` preserve the source dtype: gather the edge positions.
    pub(crate) fn edge(&self, s: &Series, last: bool) -> PyResult<PySeries> {
        let n = s.len();
        w::validate_window(self.window, self.min_periods).map_err(window_err)?;
        let out = crate::admit_op(s.data(), self.op(n, WindowOutputKind::SameDType, None), |c| {
            // the same pad-and-relabel trick as `run` (padding is never valid, so
            // it is never selected as an edge position).
            let (window, fwd) = self.geometry(n);
            let mut valid = Vec::with_capacity(n + fwd);
            match c.view() {
                ColumnView::F64(v) => valid.extend(v.iter().map(|&x| !volas_core::missing::is_missing(x))),
                ColumnView::F32(v) => valid.extend(v.iter().map(|&x| !volas_core::missing::is_missing(x as f64))),
                _ => valid.extend((0..n).map(|i| c.is_valid(i))),
            }
            valid.extend(std::iter::repeat_n(false, fwd));
            let pos = w::edge_positions(&valid, window, self.min_periods, last).map_err(window_err)?[fwd..fwd + n].to_vec();
            c.take_optional(&pos).map_err(pyerr)
        })?;
        series_like(s, out)
    }
    pub(crate) fn corr(&self, s: &Series, other: &PySeries) -> PyResult<PySeries> {
        self.pairwise(s, other, |a, b, win| w::corr(a, b, win, self.min_periods))
    }
    pub(crate) fn cov(&self, s: &Series, other: &PySeries, ddof: usize) -> PyResult<PySeries> {
        self.pairwise(s, other, |a, b, win| w::cov(a, b, win, self.min_periods, ddof))
    }

    /// A pairwise statistic against `other`, admitted before either operand is
    /// converted or padded.
    fn pairwise(
        &self,
        s: &Series,
        other: &PySeries,
        k: impl FnOnce(&[f64], &[f64], usize) -> Result<Vec<f64>, w::WindowError>,
    ) -> PyResult<PySeries> {
        let other = paired(s, other)?;
        w::validate_window(self.window, self.min_periods).map_err(window_err)?;
        let op = self.op(s.len(), WindowOutputKind::F64, Some(other.dtype()));
        let out = crate::admit_op(s.data(), op, |c| {
            let [x, y] = pair_values(c, other)?;
            Ok(Column::f64(self.run2(&x, &y, k)?))
        })?;
        series_like(s, out)
    }

    /// Two-series variant of `run` (corr / cov under `center=True`).
    fn run2(
        &self,
        x: &[f64],
        y: &[f64],
        k: impl FnOnce(&[f64], &[f64], usize) -> Result<Vec<f64>, w::WindowError>,
    ) -> PyResult<Vec<f64>> {
        let n = x.len();
        w::validate_window(self.window, self.min_periods).map_err(window_err)?;
        let (window, fwd) = self.geometry(n);
        if fwd == 0 {
            return k(x, y, window).map_err(window_err);
        }
        Ok(k(&padded(x, fwd), &padded(y, fwd), window).map_err(window_err)?[fwd..fwd + n].to_vec())
    }
}

/// `s.rolling(window)` — fixed-window aggregation, pandas semantics (NaN
/// skipped, `min_periods` gates each cell, `center=True` labels the window at
/// its center). Compatibility surface — prefer directives in live systems.
#[pyclass(name = "Rolling", module = "volas_rs")]
pub struct PyRolling {
    pub(crate) series: Series,
    pub(crate) spec: WinSpec,
}

/// `s.expanding()` — the cumulative (all-history) window aggregator.
#[pyclass(name = "Expanding", module = "volas_rs")]
pub struct PyExpanding {
    pub(crate) series: Series,
    pub(crate) spec: WinSpec,
}

/// `s.ewm(...)` — the exponentially-weighted aggregator (pandas `ewm`):
/// exactly one of `com` / `span` / `halflife` / `alpha`, both `adjust` modes,
/// both `ignore_na` modes.
#[pyclass(name = "Ewm", module = "volas_rs")]
pub struct PyEwm {
    pub(crate) series: Series,
    pub(crate) alpha: f64,
    pub(crate) adjust: bool,
    pub(crate) ignore_na: bool,
    pub(crate) min_periods: usize,
}

#[pymethods]
impl PyRolling {
    /// Present-value count per window (pandas `count`); int64, gaps are NA.
    fn count(&self) -> PyResult<PySeries> {
        self.spec.count(&self.series)
    }
    /// Distinct present values per window (pandas `nunique`); int64.
    fn nunique(&self) -> PyResult<PySeries> {
        self.spec.nunique(&self.series)
    }
    /// Rolling sum (pandas `sum`).
    fn sum(&self) -> PyResult<PySeries> {
        self.spec.sum(&self.series)
    }
    /// Rolling mean (pandas `mean`).
    fn mean(&self) -> PyResult<PySeries> {
        self.spec.mean(&self.series)
    }
    /// Rolling median (pandas `median`).
    fn median(&self) -> PyResult<PySeries> {
        self.spec.median(&self.series)
    }
    /// Rolling minimum (pandas `min`).
    fn min(&self) -> PyResult<PySeries> {
        self.spec.min(&self.series)
    }
    /// Rolling maximum (pandas `max`).
    fn max(&self) -> PyResult<PySeries> {
        self.spec.max(&self.series)
    }
    /// Rolling sample variance (pandas `var(ddof=1)`).
    #[pyo3(signature = (ddof = 1))]
    fn var(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64) -> PyResult<PySeries> {
        self.spec.var(&self.series, non_negative("ddof", ddof)?)
    }
    /// Rolling sample standard deviation (pandas `std(ddof=1)`).
    #[pyo3(signature = (ddof = 1))]
    fn std(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64) -> PyResult<PySeries> {
        self.spec.std(&self.series, non_negative("ddof", ddof)?)
    }
    /// Standard error of the mean (pandas `sem`).
    #[pyo3(signature = (ddof = 1))]
    fn sem(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64) -> PyResult<PySeries> {
        self.spec.sem(&self.series, non_negative("ddof", ddof)?)
    }
    /// Bias-corrected sample skewness (pandas `skew`; >= 3 present values).
    fn skew(&self) -> PyResult<PySeries> {
        self.spec.skew(&self.series)
    }
    /// Bias-corrected excess kurtosis (pandas `kurt`; >= 4 present values).
    fn kurt(&self) -> PyResult<PySeries> {
        self.spec.kurt(&self.series)
    }
    /// Rolling quantile (pandas `quantile(q, interpolation='linear')`).
    #[pyo3(signature = (q, interpolation = "linear"))]
    fn quantile(&self, #[pyo3(from_py_with = crate::convert::extract_real)] q: f64, interpolation: &str) -> PyResult<PySeries> {
        self.spec.quantile(&self.series, q, interpolation)
    }
    /// Rank of each row's value within its own window (pandas `rank`).
    #[pyo3(signature = (method = "average", ascending = true, pct = false))]
    fn rank(&self, method: &str, ascending: bool, pct: bool) -> PyResult<PySeries> {
        self.spec.rank(&self.series, method, ascending, pct)
    }
    /// First present value per window (pandas `first`), dtype-preserving.
    fn first(&self) -> PyResult<PySeries> {
        self.spec.edge(&self.series, false)
    }
    /// Last present value per window (pandas `last`), dtype-preserving.
    fn last(&self) -> PyResult<PySeries> {
        self.spec.edge(&self.series, true)
    }
    /// Rolling Pearson correlation against another series (pandas `corr`).
    fn corr(&self, other: &PySeries) -> PyResult<PySeries> {
        self.spec.corr(&self.series, other)
    }
    /// Rolling sample covariance against another series (pandas `cov`).
    #[pyo3(signature = (other, ddof = 1))]
    fn cov(&self, other: &PySeries, #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64) -> PyResult<PySeries> {
        self.spec.cov(&self.series, other, non_negative("ddof", ddof)?)
    }
}

#[pymethods]
impl PyExpanding {
    /// Expanding present-value count; int64.
    fn count(&self) -> PyResult<PySeries> {
        self.spec.count(&self.series)
    }
    /// Expanding distinct present values; int64.
    fn nunique(&self) -> PyResult<PySeries> {
        self.spec.nunique(&self.series)
    }
    /// Expanding sum.
    fn sum(&self) -> PyResult<PySeries> {
        self.spec.sum(&self.series)
    }
    /// Expanding mean.
    fn mean(&self) -> PyResult<PySeries> {
        self.spec.mean(&self.series)
    }
    /// Expanding median.
    fn median(&self) -> PyResult<PySeries> {
        self.spec.median(&self.series)
    }
    /// Expanding minimum.
    fn min(&self) -> PyResult<PySeries> {
        self.spec.min(&self.series)
    }
    /// Expanding maximum.
    fn max(&self) -> PyResult<PySeries> {
        self.spec.max(&self.series)
    }
    /// Expanding sample variance (`ddof=1`).
    #[pyo3(signature = (ddof = 1))]
    fn var(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64) -> PyResult<PySeries> {
        self.spec.var(&self.series, non_negative("ddof", ddof)?)
    }
    /// Expanding sample standard deviation (`ddof=1`).
    #[pyo3(signature = (ddof = 1))]
    fn std(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64) -> PyResult<PySeries> {
        self.spec.std(&self.series, non_negative("ddof", ddof)?)
    }
    /// Expanding standard error of the mean.
    #[pyo3(signature = (ddof = 1))]
    fn sem(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64) -> PyResult<PySeries> {
        self.spec.sem(&self.series, non_negative("ddof", ddof)?)
    }
    /// Expanding skewness.
    fn skew(&self) -> PyResult<PySeries> {
        self.spec.skew(&self.series)
    }
    /// Expanding excess kurtosis.
    fn kurt(&self) -> PyResult<PySeries> {
        self.spec.kurt(&self.series)
    }
    /// Expanding quantile.
    #[pyo3(signature = (q, interpolation = "linear"))]
    fn quantile(&self, #[pyo3(from_py_with = crate::convert::extract_real)] q: f64, interpolation: &str) -> PyResult<PySeries> {
        self.spec.quantile(&self.series, q, interpolation)
    }
    /// Expanding rank of each row's value within all history so far.
    #[pyo3(signature = (method = "average", ascending = true, pct = false))]
    fn rank(&self, method: &str, ascending: bool, pct: bool) -> PyResult<PySeries> {
        self.spec.rank(&self.series, method, ascending, pct)
    }
    /// First present value so far, dtype-preserving.
    fn first(&self) -> PyResult<PySeries> {
        self.spec.edge(&self.series, false)
    }
    /// Last present value so far, dtype-preserving.
    fn last(&self) -> PyResult<PySeries> {
        self.spec.edge(&self.series, true)
    }
    /// Expanding Pearson correlation against another series.
    fn corr(&self, other: &PySeries) -> PyResult<PySeries> {
        self.spec.corr(&self.series, other)
    }
    /// Expanding sample covariance against another series.
    #[pyo3(signature = (other, ddof = 1))]
    fn cov(&self, other: &PySeries, #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64) -> PyResult<PySeries> {
        self.spec.cov(&self.series, other, non_negative("ddof", ddof)?)
    }
}

impl PyEwm {
    /// An exponentially-weighted statistic admitted before its input copy or
    /// output exists (float64 math, so an int64 past 2^53 raises).
    fn admitted(&self, other: Option<&Column>, k: impl FnOnce(&[f64], Option<&[f64]>) -> Result<Vec<f64>, w::WindowError>) -> PyResult<PySeries> {
        let op = ColumnOp::WindowAgg { output: WindowOutputKind::F64, pad: 0, other: other.map(Column::dtype) };
        let out = crate::admit_op(self.series.data(), op, |c| {
            let x = window_input(c, "ewm")?;
            let y = other.map(|o| window_input(o, "ewm")).transpose()?;
            Ok(Column::f64(k(&x, y.as_deref()).map_err(window_err)?))
        })?;
        series_like(&self.series, out)
    }
}

/// A float64 aggregation result carrying the source's name + index.
fn series_like(s: &Series, data: Column) -> PyResult<PySeries> {
    Ok(PySeries {
        inner: Series::new(s.name().map(str::to_owned), data, Arc::clone(s.index())).map_err(pyerr)?,
    })
}

/// An int64 count-like result (`count` / `nunique`): NaN cells become NA. A
/// count is a small non-negative integer, exact in float64.
fn counts(out: &[f64]) -> Column {
    Column::i64_from_options(out.iter().map(|&x| (!x.is_nan()).then_some(x as i64)))
}

/// `data` followed by `fwd` missing rows, in one exactly sized buffer.
fn padded(data: &[f64], fwd: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(data.len() + fwd);
    out.extend_from_slice(data);
    out.extend(std::iter::repeat_n(f64::NAN, fwd));
    out
}

fn window_input<'a>(column: &'a Column, op: &str) -> PyResult<Cow<'a, [f64]>> {
    column.f64_domain(op).map_err(crate::pyerr)
}

/// The other operand of a pairwise window statistic (`corr` / `cov`), paired by
/// position under the shared alignment rule ([`crate::require_aligned`]): equal
/// labels or an error, never a silent positional pairing of different labels.
fn paired<'a>(s: &Series, other: &'a PySeries) -> PyResult<&'a Column> {
    crate::require_aligned(s.index(), other.inner.index())?;
    other.inner.data().require_numeric().map_err(crate::pyerr)?;
    Ok(other.inner.data())
}

/// Both operands of a pairwise statistic as float64 rows.
fn pair_values<'a>(x: &'a Column, y: &'a Column) -> PyResult<[Cow<'a, [f64]>; 2]> {
    let op = "a pairwise window statistic";
    Ok([window_input(x, op)?, window_input(y, op)?])
}

#[pymethods]
impl PyEwm {
    /// Exponentially-weighted mean (pandas `ewm(...).mean()`).
    pub(crate) fn mean(&self) -> PyResult<PySeries> {
        self.admitted(None, |x, _| w::ewm_mean(x, self.alpha, self.adjust, self.ignore_na, self.min_periods))
    }
    /// Exponentially-weighted (un-normalized) sum; like pandas, only defined
    /// for `adjust=True`.
    pub(crate) fn sum(&self) -> PyResult<PySeries> {
        validate_ewm_sum(self.adjust)?;
        self.admitted(None, |x, _| w::ewm_sum(x, self.alpha, self.ignore_na, self.min_periods))
    }
    /// Exponentially-weighted variance (pandas `var(bias=False)`).
    #[pyo3(signature = (bias = false))]
    pub(crate) fn var(&self, bias: bool) -> PyResult<PySeries> {
        self.admitted(None, |x, _| {
            w::ewm_var(x, self.alpha, self.adjust, self.ignore_na, bias, self.min_periods.max(1))
        })
    }
    /// Exponentially-weighted standard deviation.
    #[pyo3(signature = (bias = false))]
    pub(crate) fn std(&self, bias: bool) -> PyResult<PySeries> {
        self.admitted(None, |x, _| {
            w::ewm_std(x, self.alpha, self.adjust, self.ignore_na, bias, self.min_periods.max(1))
        })
    }
    /// Exponentially-weighted covariance against another series.
    #[pyo3(signature = (other, bias = false))]
    fn cov(&self, other: &PySeries, bias: bool) -> PyResult<PySeries> {
        let other = paired(&self.series, other)?;
        self.admitted(Some(other), |x, y| {
            let y = y.expect("a pairwise operand");
            w::ewm_cov(x, y, self.alpha, self.adjust, self.ignore_na, bias, self.min_periods.max(1))
        })
    }
    /// Exponentially-weighted correlation against another series.
    fn corr(&self, other: &PySeries) -> PyResult<PySeries> {
        let other = paired(&self.series, other)?;
        self.admitted(Some(other), |x, y| {
            let y = y.expect("a pairwise operand");
            w::ewm_corr(x, y, self.alpha, self.adjust, self.ignore_na, self.min_periods.max(1))
        })
    }
}
