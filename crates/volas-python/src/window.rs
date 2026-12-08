//! The `rolling` / `expanding` / `ewm` window API — thin bindings over the
//! [`volas_compute::window`] kernels with validity, NaN policy and minimum participation.
//!
//! This surface exists for pandas COMPATIBILITY (research / labeling code that
//! moves over verbatim). It is deliberately not the recommended path: a window
//! result is a plain Series — it does not join the directive cache and is NOT
//! incrementally refreshed by `append` / `fulfill`. In a live trading system
//! use the directive forms (`df['ma:20']`, `df['median:30']`, …), which are
//! the same kernels with caching and O(lookback) per-bar refresh.

use crate::{non_negative, pyerr};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use volas_compute::window::{self as w, EwmMetric, WindowMetric, WindowRequest};
use volas_core::{Clock, MemoryBudget, NanPolicy, ReductionOptions, Series};

use crate::series::PySeries;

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
    pub(crate) options: ReductionOptions,
}

impl WinSpec {
    pub(crate) fn request<'a>(&self, metric: WindowMetric<'a>) -> WindowRequest<'a> {
        WindowRequest::Trailing {
            window: self.window,
            min_periods: self.min_periods,
            center: self.center,
            metric,
            options: self.options,
        }
    }
}

fn apply(
    request: WindowRequest<'_>, series: &Series, other: Option<&PySeries>,
) -> PyResult<PySeries> {
    let other = other.map(|other| {
        crate::require_aligned(series.index(), other.inner.index())?;
        other.inner.data().require_numeric().map_err(pyerr)?;
        Ok::<_, PyErr>(other.inner.data())
    }).transpose()?;
    let data = request.run(series.data(), other, &mut MemoryBudget::host_default()).map_err(pyerr)?;
    crate::col_to_series(series, data)
}

/// `s.rolling(window)` — fixed-window aggregation (`min_periods` gates each
/// result and `center=True` labels the window at its center). Compatibility surface — prefer directives in live systems.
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
    pub(crate) clock: Clock,
    pub(crate) nan_policy: NanPolicy,
    pub(crate) min_periods: usize,
}

#[pymethods]
impl PyRolling {
    /// Present-value count per window (pandas `count`); int64, gaps are NA.
    fn count(&self) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Count), &self.series, None)
    }
    /// Distinct present values per window (pandas `nunique`); int64.
    fn nunique(&self) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Nunique), &self.series, None)
    }
    /// Rolling sum (pandas `sum`).
    fn sum(&self) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Sum), &self.series, None)
    }
    /// Rolling mean (pandas `mean`).
    fn mean(&self) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Mean), &self.series, None)
    }
    /// Rolling median (pandas `median`).
    fn median(&self) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Median), &self.series, None)
    }
    /// Rolling minimum (pandas `min`).
    fn min(&self) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Min), &self.series, None)
    }
    /// Rolling maximum (pandas `max`).
    fn max(&self) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Max), &self.series, None)
    }
    /// Rolling sample variance (pandas `var(ddof=1)`).
    #[pyo3(signature = (ddof = 1))]
    fn var(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Var(non_negative("ddof", ddof)?)), &self.series, None)
    }
    /// Rolling sample standard deviation (pandas `std(ddof=1)`).
    #[pyo3(signature = (ddof = 1))]
    fn std(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Std(non_negative("ddof", ddof)?)), &self.series, None)
    }
    /// Standard error of the mean (pandas `sem`).
    #[pyo3(signature = (ddof = 1))]
    fn sem(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Sem(non_negative("ddof", ddof)?)), &self.series, None)
    }
    /// Bias-corrected sample skewness (pandas `skew`; >= 3 present values).
    fn skew(&self) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Skew), &self.series, None)
    }
    /// Bias-corrected excess kurtosis (pandas `kurt`; >= 4 present values).
    fn kurt(&self) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Kurt), &self.series, None)
    }
    /// Rolling quantile (pandas `quantile(q, interpolation='linear')`).
    #[pyo3(signature = (q, interpolation = "linear"))]
    fn quantile(&self, #[pyo3(from_py_with = crate::convert::extract_real)] q: f64, interpolation: &str) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Quantile { q, interpolation }), &self.series, None)
    }
    /// Rank of each row's value within its own window (pandas `rank`).
    #[pyo3(signature = (method = "average", ascending = true, pct = false))]
    fn rank(&self, method: &str, ascending: bool, pct: bool) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Rank { method, ascending, pct }), &self.series, None)
    }
    /// First present value per window (pandas `first`), dtype-preserving.
    fn first(&self) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::First), &self.series, None)
    }
    /// Last present value per window (pandas `last`), dtype-preserving.
    fn last(&self) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Last), &self.series, None)
    }
    /// Rolling Pearson correlation against another series (pandas `corr`).
    fn corr(&self, other: &PySeries) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Corr), &self.series, Some(other))
    }
    /// Rolling sample covariance against another series (pandas `cov`).
    #[pyo3(signature = (other, ddof = 1))]
    fn cov(&self, other: &PySeries, #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Cov(non_negative("ddof", ddof)?)), &self.series, Some(other))
    }
}

#[pymethods]
impl PyExpanding {
    /// Expanding present-value count; int64.
    fn count(&self) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Count), &self.series, None)
    }
    /// Expanding distinct present values; int64.
    fn nunique(&self) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Nunique), &self.series, None)
    }
    /// Expanding sum.
    fn sum(&self) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Sum), &self.series, None)
    }
    /// Expanding mean.
    fn mean(&self) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Mean), &self.series, None)
    }
    /// Expanding median.
    fn median(&self) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Median), &self.series, None)
    }
    /// Expanding minimum.
    fn min(&self) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Min), &self.series, None)
    }
    /// Expanding maximum.
    fn max(&self) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Max), &self.series, None)
    }
    /// Expanding sample variance (`ddof=1`).
    #[pyo3(signature = (ddof = 1))]
    fn var(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Var(non_negative("ddof", ddof)?)), &self.series, None)
    }
    /// Expanding sample standard deviation (`ddof=1`).
    #[pyo3(signature = (ddof = 1))]
    fn std(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Std(non_negative("ddof", ddof)?)), &self.series, None)
    }
    /// Expanding standard error of the mean.
    #[pyo3(signature = (ddof = 1))]
    fn sem(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Sem(non_negative("ddof", ddof)?)), &self.series, None)
    }
    /// Expanding skewness.
    fn skew(&self) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Skew), &self.series, None)
    }
    /// Expanding excess kurtosis.
    fn kurt(&self) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Kurt), &self.series, None)
    }
    /// Expanding quantile.
    #[pyo3(signature = (q, interpolation = "linear"))]
    fn quantile(&self, #[pyo3(from_py_with = crate::convert::extract_real)] q: f64, interpolation: &str) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Quantile { q, interpolation }), &self.series, None)
    }
    /// Expanding rank of each row's value within all history so far.
    #[pyo3(signature = (method = "average", ascending = true, pct = false))]
    fn rank(&self, method: &str, ascending: bool, pct: bool) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Rank { method, ascending, pct }), &self.series, None)
    }
    /// First present value so far, dtype-preserving.
    fn first(&self) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::First), &self.series, None)
    }
    /// Last present value so far, dtype-preserving.
    fn last(&self) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Last), &self.series, None)
    }
    /// Expanding Pearson correlation against another series.
    fn corr(&self, other: &PySeries) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Corr), &self.series, Some(other))
    }
    /// Expanding sample covariance against another series.
    #[pyo3(signature = (other, ddof = 1))]
    fn cov(&self, other: &PySeries, #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64) -> PyResult<PySeries> {
        apply(self.spec.request(WindowMetric::Cov(non_negative("ddof", ddof)?)), &self.series, Some(other))
    }
}

impl PyEwm {
    fn apply(&self, metric: EwmMetric, other: Option<&PySeries>) -> PyResult<PySeries> {
        let request = WindowRequest::Ewm {
            alpha: self.alpha,
            adjust: self.adjust,
            clock: self.clock,
            nan_policy: self.nan_policy,
            min_periods: self.min_periods,
            metric,
        };
        apply(request, &self.series, other)
    }
}

#[pymethods]
impl PyEwm {
    /// Exponentially-weighted mean (pandas `ewm(...).mean()`).
    pub(crate) fn mean(&self) -> PyResult<PySeries> {
        self.apply(EwmMetric::Mean, None)
    }
    /// Exponentially-weighted (un-normalized) sum; like pandas, only defined
    /// for `adjust=True`.
    pub(crate) fn sum(&self) -> PyResult<PySeries> {
        self.apply(EwmMetric::Sum, None)
    }
    /// Exponentially-weighted variance (pandas `var(bias=False)`).
    #[pyo3(signature = (bias = false))]
    pub(crate) fn var(&self, bias: bool) -> PyResult<PySeries> {
        self.apply(EwmMetric::Var { bias }, None)
    }
    /// Exponentially-weighted standard deviation.
    #[pyo3(signature = (bias = false))]
    pub(crate) fn std(&self, bias: bool) -> PyResult<PySeries> {
        self.apply(EwmMetric::Std { bias }, None)
    }
    /// Exponentially-weighted covariance against another series.
    #[pyo3(signature = (other, bias = false))]
    fn cov(&self, other: &PySeries, bias: bool) -> PyResult<PySeries> {
        self.apply(EwmMetric::Cov { bias }, Some(other))
    }
    /// Exponentially-weighted correlation against another series.
    fn corr(&self, other: &PySeries) -> PyResult<PySeries> {
        self.apply(EwmMetric::Corr, Some(other))
    }
}
