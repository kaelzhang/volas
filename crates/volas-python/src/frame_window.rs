//! The rolling / expanding / ewm frame aggregators returned by
//! `DataFrame.rolling` / `.expanding` / `.ewm`.

use pyo3::prelude::*;
use volas_compute::window::{EwmMetric, WindowMetric, WindowRequest};
use volas_core::{DataFrame, MemoryBudget, NanPolicy};
use volas_compute::Clock;

use crate::convert::PyCount;
use crate::errors::pyerr;
use crate::frame::PyDataFrame;
use crate::window::{parse_interpolation, parse_window_rank_method, WinSpec};

#[pyclass(name = "RollingFrame", module = "volas_rs")]
pub struct PyRollingFrame {
    pub(crate) frame: DataFrame,
    pub(crate) spec: WinSpec,
}

/// `df.expanding()` — per-numeric-column expanding aggregation -> DataFrame.
#[pyclass(name = "ExpandingFrame", module = "volas_rs")]
pub struct PyExpandingFrame {
    pub(crate) frame: DataFrame,
    pub(crate) spec: WinSpec,
}

/// `df.ewm(...)` — per-numeric-column EW aggregation -> DataFrame.
#[pyclass(name = "EwmFrame", module = "volas_rs")]
pub struct PyEwmFrame {
    pub(crate) frame: DataFrame,
    pub(crate) alpha: f64,
    pub(crate) adjust: bool,
    pub(crate) clock: Clock,
    pub(crate) nan_policy: NanPolicy,
    pub(crate) min_periods: usize,
}

fn frame_window(py: Python<'_>, frame: &DataFrame, request: WindowRequest) -> PyResult<PyDataFrame> {
    let output = py
        .detach(|| request.run_frame(frame, &mut MemoryBudget::host_default()))
        .map_err(pyerr)?;
    PyDataFrame::plain(output)
}

impl PyRollingFrame {
    fn agg(&self, py: Python<'_>, metric: WindowMetric) -> PyResult<PyDataFrame> {
        frame_window(py, &self.frame, self.spec.request(metric))
    }
}

impl PyExpandingFrame {
    fn agg(&self, py: Python<'_>, metric: WindowMetric) -> PyResult<PyDataFrame> {
        frame_window(py, &self.frame, self.spec.request(metric))
    }
}

impl PyEwmFrame {
    fn agg(&self, py: Python<'_>, metric: EwmMetric) -> PyResult<PyDataFrame> {
        frame_window(
            py,
            &self.frame,
            WindowRequest::Ewm {
                alpha: self.alpha,
                adjust: self.adjust,
                clock: self.clock,
                nan_policy: self.nan_policy,
                min_periods: self.min_periods,
                metric,
            },
        )
    }
}

macro_rules! impl_trailing_frame_window {
    ($ty:ty) => {
        #[pymethods]
        impl $ty {
            /// Per-column window count (int64) -> DataFrame.
            fn count(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
                self.agg(py, WindowMetric::Count)
            }
            /// Per-column window distinct-count (int64).
            fn nunique(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
                self.agg(py, WindowMetric::Nunique)
            }
            /// Per-column window sum.
            fn sum(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
                self.agg(py, WindowMetric::Sum)
            }
            /// Per-column window mean.
            fn mean(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
                self.agg(py, WindowMetric::Mean)
            }
            /// Per-column window median.
            fn median(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
                self.agg(py, WindowMetric::Median)
            }
            /// Per-column window minimum.
            fn min(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
                self.agg(py, WindowMetric::Min)
            }
            /// Per-column window maximum.
            fn max(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
                self.agg(py, WindowMetric::Max)
            }
            /// Per-column window sample variance.
            #[pyo3(signature = (ddof = PyCount::Valid(1)), text_signature = "($self, ddof=1)")]
            fn var(&self, py: Python<'_>, #[pyo3(from_py_with = crate::convert::extract_count)] ddof: PyCount) -> PyResult<PyDataFrame> {
                let ddof = ddof.into_non_negative("ddof")?;
                self.agg(py, WindowMetric::Var(ddof))
            }
            /// Per-column window sample standard deviation.
            #[pyo3(signature = (ddof = PyCount::Valid(1)), text_signature = "($self, ddof=1)")]
            fn std(&self, py: Python<'_>, #[pyo3(from_py_with = crate::convert::extract_count)] ddof: PyCount) -> PyResult<PyDataFrame> {
                let ddof = ddof.into_non_negative("ddof")?;
                self.agg(py, WindowMetric::Std(ddof))
            }
            /// Per-column standard error of the mean.
            #[pyo3(signature = (ddof = PyCount::Valid(1)), text_signature = "($self, ddof=1)")]
            fn sem(&self, py: Python<'_>, #[pyo3(from_py_with = crate::convert::extract_count)] ddof: PyCount) -> PyResult<PyDataFrame> {
                let ddof = ddof.into_non_negative("ddof")?;
                self.agg(py, WindowMetric::Sem(ddof))
            }
            /// Per-column window skewness.
            fn skew(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
                self.agg(py, WindowMetric::Skew)
            }
            /// Per-column window excess kurtosis.
            fn kurt(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
                self.agg(py, WindowMetric::Kurt)
            }
            /// Per-column window quantile.
            #[pyo3(signature = (q, interpolation = "linear"))]
            fn quantile(
                &self,
                py: Python<'_>,
                #[pyo3(from_py_with = crate::convert::extract_real)] q: f64,
                interpolation: &str,
            ) -> PyResult<PyDataFrame> {
                let interpolation = parse_interpolation(interpolation)?;
                self.agg(py, WindowMetric::Quantile { q, interpolation })
            }
            /// Per-column window rank of the current value within its window.
            #[pyo3(signature = (method = "average", ascending = true, pct = false))]
            fn rank(&self, py: Python<'_>, method: &str, ascending: bool, pct: bool) -> PyResult<PyDataFrame> {
                let method = parse_window_rank_method(method)?;
                self.agg(py, WindowMetric::Rank { method, ascending, pct })
            }
            /// Per-column first present value per window, dtype-preserving.
            fn first(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
                self.agg(py, WindowMetric::First)
            }
            /// Per-column last present value per window, dtype-preserving.
            fn last(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
                self.agg(py, WindowMetric::Last)
            }
        }
    };
}

impl_trailing_frame_window!(PyRollingFrame);
impl_trailing_frame_window!(PyExpandingFrame);

#[pymethods]
impl PyEwmFrame {
    /// Per-column exponentially-weighted mean -> DataFrame.
    fn mean(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
        self.agg(py, EwmMetric::Mean)
    }
    /// Per-column exponentially-weighted sum (`adjust=True` only).
    fn sum(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
        self.agg(py, EwmMetric::Sum)
    }
    /// Per-column exponentially-weighted variance.
    #[pyo3(signature = (bias = false))]
    fn var(&self, py: Python<'_>, bias: bool) -> PyResult<PyDataFrame> {
        self.agg(py, EwmMetric::Var { bias })
    }
    /// Per-column exponentially-weighted standard deviation.
    #[pyo3(signature = (bias = false))]
    fn std(&self, py: Python<'_>, bias: bool) -> PyResult<PyDataFrame> {
        self.agg(py, EwmMetric::Std { bias })
    }
}
