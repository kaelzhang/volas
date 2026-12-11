//! The `rolling` / `expanding` / `ewm` window API — thin bindings over the
//! [`volas_compute::window`] kernels with validity, NaN policy and minimum participation.
//!
//! This surface exists for pandas COMPATIBILITY (research / labeling code that
//! moves over verbatim). It is deliberately not the recommended path: a window
//! result is a plain Series — it does not join the directive cache and is NOT
//! incrementally refreshed by `append` / `fulfill`. In a live trading system
//! use the directive forms (`df['ma:20']`, `df['median:30']`, …), which are
//! the same kernels with caching and O(lookback) per-bar refresh.

use crate::convert::PyCount;
use crate::errors::pyerr;
use crate::series::PySeries;
use crate::series_support::{col_to_series, require_aligned};

use pyo3::prelude::*;
use volas_compute::window::{self as w, EwmMetric, WindowMetric, WindowRequest};
use volas_core::{
    Clock, MemoryBudget, NanPolicy, QuantileInterpolation, RankMethod, ReductionOptions, Series,
};

pub(crate) fn window_err(err: w::WindowError) -> PyErr { crate::errors::val_err(err.to_string()) }

/// Single owner of `rolling(window, min_periods, center, skipna, min_count, nan_policy)`
/// argument validation shared by `Series.rolling` and `DataFrame.rolling`.
pub(crate) fn parse_rolling_spec(
    window: PyCount,
    min_periods: Option<PyCount>,
    center: bool,
    skipna: bool,
    min_count: PyCount,
    nan_policy: &str,
) -> PyResult<WinSpec> {
    let window = window.into_positive("window")?;
    let min_periods = match min_periods {
        Some(m) => m.into_non_negative("min_periods")?,
        None => window,
    };
    w::validate_window(window, min_periods).map_err(window_err)?;
    let options = crate::reduction::options(skipna, min_count, nan_policy)?;
    Ok(WinSpec { window, min_periods, center, options })
}

/// Single owner of `expanding(min_periods, skipna, min_count, nan_policy)`
/// argument validation shared by `Series.expanding` and `DataFrame.expanding`.
pub(crate) fn parse_expanding_spec(
    min_periods: PyCount,
    skipna: bool,
    min_count: PyCount,
    nan_policy: &str,
) -> PyResult<WinSpec> {
    let min_periods = min_periods.into_non_negative("min_periods")?;
    let options = crate::reduction::options(skipna, min_count, nan_policy)?;
    Ok(WinSpec {
        window: usize::MAX,
        min_periods,
        center: false,
        options,
    })
}

pub(crate) struct EwmSpec {
    pub(crate) alpha: f64,
    pub(crate) adjust: bool,
    pub(crate) clock: Clock,
    pub(crate) nan_policy: NanPolicy,
    pub(crate) min_periods: usize,
}

/// Single owner of `ewm(...)` argument validation shared by `Series.ewm` and
/// `DataFrame.ewm`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn parse_ewm_spec(
    com: Option<f64>,
    span: Option<f64>,
    halflife: Option<f64>,
    alpha: Option<f64>,
    min_periods: PyCount,
    adjust: bool,
    ignore_na: bool,
    nan_policy: &str,
) -> PyResult<EwmSpec> {
    let min_periods = min_periods.into_non_negative("min_periods")?;
    let alpha = w::resolve_alpha(com, span, halflife, alpha).map_err(window_err)?;
    let nan_policy = crate::reduction::nan_policy(nan_policy)?;
    Ok(EwmSpec {
        alpha,
        adjust,
        clock: crate::reduction::clock(ignore_na),
        nan_policy,
        min_periods,
    })
}

pub(crate) fn parse_interpolation(spec: &str) -> PyResult<QuantileInterpolation> {
    match spec {
        "linear" => Ok(QuantileInterpolation::Linear),
        "lower" => Ok(QuantileInterpolation::Lower),
        "higher" => Ok(QuantileInterpolation::Higher),
        "nearest" => Ok(QuantileInterpolation::Nearest),
        "midpoint" => Ok(QuantileInterpolation::Midpoint),
        other => Err(crate::errors::val_err(format!(
            "interpolation must be one of linear/lower/higher/nearest/midpoint, got {other:?}"
        ))),
    }
}

pub(crate) fn parse_window_rank_method(method: &str) -> PyResult<RankMethod> {
    let parsed = crate::series_transform::parse_rank_method(method).ok_or_else(|| {
        crate::errors::val_err(format!(
            "rank method must be 'average', 'min' or 'max', got {method:?}"
        ))
    })?;
    w::validate_rank(parsed).map_err(window_err)?;
    Ok(parsed)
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
    pub(crate) fn request(&self, metric: WindowMetric) -> WindowRequest {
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
    py: Python<'_>,
    request: WindowRequest,
    series: &Series,
    other: Option<&PySeries>,
) -> PyResult<PySeries> {
    let other = other.map(|other| {
        require_aligned(series.index(), other.inner.index())?;
        other.inner.data().require_numeric().map_err(pyerr)?;
        Ok::<_, PyErr>(other.inner.data())
    }).transpose()?;
    let data = py.detach(|| {
        request.run(series.data(), other, &mut MemoryBudget::host_default())
    }).map_err(pyerr)?;
    col_to_series(series, data)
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

macro_rules! impl_trailing_series_window {
    ($ty:ty) => {
        #[pymethods]
        impl $ty {
            /// Present-value count per window (pandas `count`); int64, gaps are NA.
            fn count(&self, py: Python<'_>) -> PyResult<PySeries> {
                apply(py, self.spec.request(WindowMetric::Count), &self.series, None)
            }
            /// Distinct present values per window (pandas `nunique`); int64.
            fn nunique(&self, py: Python<'_>) -> PyResult<PySeries> {
                apply(py, self.spec.request(WindowMetric::Nunique), &self.series, None)
            }
            /// Window sum (pandas `sum`).
            fn sum(&self, py: Python<'_>) -> PyResult<PySeries> {
                apply(py, self.spec.request(WindowMetric::Sum), &self.series, None)
            }
            /// Window mean (pandas `mean`).
            fn mean(&self, py: Python<'_>) -> PyResult<PySeries> {
                apply(py, self.spec.request(WindowMetric::Mean), &self.series, None)
            }
            /// Window median (pandas `median`).
            fn median(&self, py: Python<'_>) -> PyResult<PySeries> {
                apply(py, self.spec.request(WindowMetric::Median), &self.series, None)
            }
            /// Window minimum (pandas `min`).
            fn min(&self, py: Python<'_>) -> PyResult<PySeries> {
                apply(py, self.spec.request(WindowMetric::Min), &self.series, None)
            }
            /// Window maximum (pandas `max`).
            fn max(&self, py: Python<'_>) -> PyResult<PySeries> {
                apply(py, self.spec.request(WindowMetric::Max), &self.series, None)
            }
            /// Window sample variance (pandas `var(ddof=1)`).
            #[pyo3(signature = (ddof = PyCount::Valid(1)), text_signature = "($self, ddof=1)")]
            fn var(&self, py: Python<'_>, #[pyo3(from_py_with = crate::convert::extract_count)] ddof: PyCount) -> PyResult<PySeries> {
                apply(py, self.spec.request(WindowMetric::Var(ddof.into_non_negative("ddof")?)), &self.series, None)
            }
            /// Window sample standard deviation (pandas `std(ddof=1)`).
            #[pyo3(signature = (ddof = PyCount::Valid(1)), text_signature = "($self, ddof=1)")]
            fn std(&self, py: Python<'_>, #[pyo3(from_py_with = crate::convert::extract_count)] ddof: PyCount) -> PyResult<PySeries> {
                apply(py, self.spec.request(WindowMetric::Std(ddof.into_non_negative("ddof")?)), &self.series, None)
            }
            /// Standard error of the mean (pandas `sem`).
            #[pyo3(signature = (ddof = PyCount::Valid(1)), text_signature = "($self, ddof=1)")]
            fn sem(&self, py: Python<'_>, #[pyo3(from_py_with = crate::convert::extract_count)] ddof: PyCount) -> PyResult<PySeries> {
                apply(py, self.spec.request(WindowMetric::Sem(ddof.into_non_negative("ddof")?)), &self.series, None)
            }
            /// Bias-corrected sample skewness (pandas `skew`; >= 3 present values).
            fn skew(&self, py: Python<'_>) -> PyResult<PySeries> {
                apply(py, self.spec.request(WindowMetric::Skew), &self.series, None)
            }
            /// Bias-corrected excess kurtosis (pandas `kurt`; >= 4 present values).
            fn kurt(&self, py: Python<'_>) -> PyResult<PySeries> {
                apply(py, self.spec.request(WindowMetric::Kurt), &self.series, None)
            }
            /// Window quantile (pandas `quantile(q, interpolation='linear')`).
            #[pyo3(signature = (q, interpolation = "linear"))]
            fn quantile(&self, py: Python<'_>, #[pyo3(from_py_with = crate::convert::extract_real)] q: f64, interpolation: &str) -> PyResult<PySeries> {
                let interpolation = parse_interpolation(interpolation)?;
                apply(py, self.spec.request(WindowMetric::Quantile { q, interpolation }), &self.series, None)
            }
            /// Rank of each row's value within its window (pandas `rank`).
            #[pyo3(signature = (method = "average", ascending = true, pct = false))]
            fn rank(&self, py: Python<'_>, method: &str, ascending: bool, pct: bool) -> PyResult<PySeries> {
                let method = parse_window_rank_method(method)?;
                apply(py, self.spec.request(WindowMetric::Rank { method, ascending, pct }), &self.series, None)
            }
            /// First present value per window (pandas `first`), dtype-preserving.
            fn first(&self, py: Python<'_>) -> PyResult<PySeries> {
                apply(py, self.spec.request(WindowMetric::First), &self.series, None)
            }
            /// Last present value per window (pandas `last`), dtype-preserving.
            fn last(&self, py: Python<'_>) -> PyResult<PySeries> {
                apply(py, self.spec.request(WindowMetric::Last), &self.series, None)
            }
            /// Window Pearson correlation against another series (pandas `corr`).
            fn corr(&self, py: Python<'_>, other: &PySeries) -> PyResult<PySeries> {
                apply(py, self.spec.request(WindowMetric::Corr), &self.series, Some(other))
            }
            /// Window sample covariance against another series (pandas `cov`).
            #[pyo3(signature = (other, ddof = PyCount::Valid(1)), text_signature = "($self, other, ddof=1)")]
            fn cov(&self, py: Python<'_>, other: &PySeries, #[pyo3(from_py_with = crate::convert::extract_count)] ddof: PyCount) -> PyResult<PySeries> {
                apply(py, self.spec.request(WindowMetric::Cov(ddof.into_non_negative("ddof")?)), &self.series, Some(other))
            }
        }
    };
}

impl_trailing_series_window!(PyRolling);
impl_trailing_series_window!(PyExpanding);

impl PyEwm {
    fn apply(&self, py: Python<'_>, metric: EwmMetric, other: Option<&PySeries>) -> PyResult<PySeries> {
        let request = WindowRequest::Ewm {
            alpha: self.alpha,
            adjust: self.adjust,
            clock: self.clock,
            nan_policy: self.nan_policy,
            min_periods: self.min_periods,
            metric,
        };
        apply(py, request, &self.series, other)
    }
}

#[pymethods]
impl PyEwm {
    /// Exponentially-weighted mean (pandas `ewm(...).mean()`).
    pub(crate) fn mean(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.apply(py, EwmMetric::Mean, None)
    }
    /// Exponentially-weighted (un-normalized) sum; like pandas, only defined
    /// for `adjust=True`.
    pub(crate) fn sum(&self, py: Python<'_>) -> PyResult<PySeries> {
        self.apply(py, EwmMetric::Sum, None)
    }
    /// Exponentially-weighted variance (pandas `var(bias=False)`).
    #[pyo3(signature = (bias = false))]
    pub(crate) fn var(&self, py: Python<'_>, bias: bool) -> PyResult<PySeries> {
        self.apply(py, EwmMetric::Var { bias }, None)
    }
    /// Exponentially-weighted standard deviation.
    #[pyo3(signature = (bias = false))]
    pub(crate) fn std(&self, py: Python<'_>, bias: bool) -> PyResult<PySeries> {
        self.apply(py, EwmMetric::Std { bias }, None)
    }
    /// Exponentially-weighted covariance against another series.
    #[pyo3(signature = (other, bias = false))]
    fn cov(&self, py: Python<'_>, other: &PySeries, bias: bool) -> PyResult<PySeries> {
        self.apply(py, EwmMetric::Cov { bias }, Some(other))
    }
    /// Exponentially-weighted correlation against another series.
    fn corr(&self, py: Python<'_>, other: &PySeries) -> PyResult<PySeries> {
        self.apply(py, EwmMetric::Corr, Some(other))
    }
}
