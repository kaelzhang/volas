//! The rolling / expanding / ewm frame aggregators returned by
//! `DataFrame.rolling` / `.expanding` / `.ewm`.

use volas_core::{DataFrame, MemoryBudget};
use volas_compute::window::{EwmMetric, WindowMetric, WindowRequest};

#[allow(unused_imports)]
use crate::*;

#[pyclass(name = "RollingFrame", module = "volas_rs")]
pub struct PyRollingFrame {
    pub(crate) frame: DataFrame,
    pub(crate) window: usize,
    pub(crate) min_periods: usize,
    pub(crate) center: bool,
}

/// `df.expanding()` — per-numeric-column expanding aggregation -> DataFrame.
#[pyclass(name = "ExpandingFrame", module = "volas_rs")]
pub struct PyExpandingFrame {
    pub(crate) frame: DataFrame,
    pub(crate) min_periods: usize,
}

/// `df.ewm(...)` — per-numeric-column EW aggregation -> DataFrame.
#[pyclass(name = "EwmFrame", module = "volas_rs")]
pub struct PyEwmFrame {
    pub(crate) frame: DataFrame,
    pub(crate) alpha: f64,
    pub(crate) adjust: bool,
    pub(crate) ignore_na: bool,
    pub(crate) min_periods: usize,
}

fn frame_window(frame: &DataFrame, request: WindowRequest<'_>) -> PyResult<PyDataFrame> {
    let output = request.run_frame(frame, &mut MemoryBudget::host_default()).map_err(pyerr)?;
    PyDataFrame::plain(output)
}

impl PyRollingFrame {
    fn agg(&self, metric: WindowMetric<'_>) -> PyResult<PyDataFrame> {
        frame_window(&self.frame, WindowRequest::Trailing {
            window: self.window,
            min_periods: self.min_periods,
            center: self.center,
            metric,
        })
    }
}

impl PyExpandingFrame {
    fn agg(&self, metric: WindowMetric<'_>) -> PyResult<PyDataFrame> {
        frame_window(&self.frame, WindowRequest::Trailing {
            window: usize::MAX,
            min_periods: self.min_periods,
            center: false,
            metric,
        })
    }
}

impl PyEwmFrame {
    fn agg(&self, metric: EwmMetric) -> PyResult<PyDataFrame> {
        frame_window(&self.frame, WindowRequest::Ewm {
            alpha: self.alpha,
            adjust: self.adjust,
            ignore_na: self.ignore_na,
            min_periods: self.min_periods,
            metric,
        })
    }
}

#[pymethods]
impl PyRollingFrame {
    /// Per-column rolling count (int64) -> DataFrame.
    fn count(&self) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Count)
    }
    /// Per-column rolling distinct-count (int64).
    fn nunique(&self) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Nunique)
    }
    /// Per-column rolling sum.
    fn sum(&self) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Sum)
    }
    /// Per-column rolling mean.
    fn mean(&self) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Mean)
    }
    /// Per-column rolling median.
    fn median(&self) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Median)
    }
    /// Per-column rolling minimum.
    fn min(&self) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Min)
    }
    /// Per-column rolling maximum.
    fn max(&self) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Max)
    }
    /// Per-column rolling sample variance.
    #[pyo3(signature = (ddof = 1))]
    fn var(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64) -> PyResult<PyDataFrame> {
        let ddof = non_negative("ddof", ddof)?;
        self.agg(WindowMetric::Var(ddof))
    }
    /// Per-column rolling sample standard deviation.
    #[pyo3(signature = (ddof = 1))]
    fn std(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64) -> PyResult<PyDataFrame> {
        let ddof = non_negative("ddof", ddof)?;
        self.agg(WindowMetric::Std(ddof))
    }
    /// Per-column standard error of the mean.
    #[pyo3(signature = (ddof = 1))]
    fn sem(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64) -> PyResult<PyDataFrame> {
        let ddof = non_negative("ddof", ddof)?;
        self.agg(WindowMetric::Sem(ddof))
    }
    /// Per-column rolling skewness.
    fn skew(&self) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Skew)
    }
    /// Per-column rolling excess kurtosis.
    fn kurt(&self) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Kurt)
    }
    /// Per-column rolling quantile.
    #[pyo3(signature = (q, interpolation = "linear"))]
    fn quantile(
        &self,
        #[pyo3(from_py_with = crate::convert::extract_real)] q: f64,
        interpolation: &str,
    ) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Quantile { q, interpolation })
    }
    /// Per-column rolling rank of the current value within its window.
    #[pyo3(signature = (method = "average", ascending = true, pct = false))]
    fn rank(&self, method: &str, ascending: bool, pct: bool) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Rank { method, ascending, pct })
    }
    /// Per-column first present value per window, dtype-preserving.
    fn first(&self) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::First)
    }
    /// Per-column last present value per window, dtype-preserving.
    fn last(&self) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Last)
    }
}

#[pymethods]
impl PyExpandingFrame {
    /// Per-column expanding count (int64) -> DataFrame.
    fn count(&self) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Count)
    }
    /// Per-column expanding distinct-count (int64).
    fn nunique(&self) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Nunique)
    }
    /// Per-column expanding sum.
    fn sum(&self) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Sum)
    }
    /// Per-column expanding mean.
    fn mean(&self) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Mean)
    }
    /// Per-column expanding median.
    fn median(&self) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Median)
    }
    /// Per-column expanding minimum.
    fn min(&self) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Min)
    }
    /// Per-column expanding maximum.
    fn max(&self) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Max)
    }
    /// Per-column expanding sample variance.
    #[pyo3(signature = (ddof = 1))]
    fn var(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64) -> PyResult<PyDataFrame> {
        let ddof = non_negative("ddof", ddof)?;
        self.agg(WindowMetric::Var(ddof))
    }
    /// Per-column expanding sample standard deviation.
    #[pyo3(signature = (ddof = 1))]
    fn std(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64) -> PyResult<PyDataFrame> {
        let ddof = non_negative("ddof", ddof)?;
        self.agg(WindowMetric::Std(ddof))
    }
    /// Per-column expanding standard error of the mean.
    #[pyo3(signature = (ddof = 1))]
    fn sem(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64) -> PyResult<PyDataFrame> {
        let ddof = non_negative("ddof", ddof)?;
        self.agg(WindowMetric::Sem(ddof))
    }
    /// Per-column expanding skewness.
    fn skew(&self) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Skew)
    }
    /// Per-column expanding excess kurtosis.
    fn kurt(&self) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Kurt)
    }
    /// Per-column expanding quantile.
    #[pyo3(signature = (q, interpolation = "linear"))]
    fn quantile(
        &self,
        #[pyo3(from_py_with = crate::convert::extract_real)] q: f64,
        interpolation: &str,
    ) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Quantile { q, interpolation })
    }
    /// Per-column expanding rank.
    #[pyo3(signature = (method = "average", ascending = true, pct = false))]
    fn rank(&self, method: &str, ascending: bool, pct: bool) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Rank { method, ascending, pct })
    }
    /// Per-column first present value so far, dtype-preserving.
    fn first(&self) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::First)
    }
    /// Per-column last present value so far, dtype-preserving.
    fn last(&self) -> PyResult<PyDataFrame> {
        self.agg(WindowMetric::Last)
    }
}

#[pymethods]
impl PyEwmFrame {
    /// Per-column exponentially-weighted mean -> DataFrame.
    fn mean(&self) -> PyResult<PyDataFrame> {
        self.agg(EwmMetric::Mean)
    }
    /// Per-column exponentially-weighted sum (`adjust=True` only).
    fn sum(&self) -> PyResult<PyDataFrame> {
        self.agg(EwmMetric::Sum)
    }
    /// Per-column exponentially-weighted variance.
    #[pyo3(signature = (bias = false))]
    fn var(&self, bias: bool) -> PyResult<PyDataFrame> {
        self.agg(EwmMetric::Var { bias })
    }
    /// Per-column exponentially-weighted standard deviation.
    #[pyo3(signature = (bias = false))]
    fn std(&self, bias: bool) -> PyResult<PyDataFrame> {
        self.agg(EwmMetric::Std { bias })
    }
}
