//! `Series` reductions (sum / mean / quantile / describe / corr / idxmax / …).

use std::sync::Arc;

use pyo3::prelude::*;
use volas_core::{
    stats, Column, Index, Series,
};
use volas_numeric::moments;

#[allow(unused_imports)]
use crate::*;
use crate::reduction::{Axis, NumpyArgs, Of};

/// The reduction arguments of a Series ([`crate::reduction`]): it has one axis, so
/// `axis` is `None` or `0`.
fn series_args(name: &str, axis: &Axis, dtype: Option<&Bound<'_, PyAny>>, out: Option<&Bound<'_, PyAny>>, keepdims: bool) -> PyResult<()> {
    crate::reduction::over(Of::Series, name, axis, NumpyArgs { dtype, out, keepdims }).map(|_| ())
}

#[pymethods]
impl PySeries {

    // Reductions return numpy scalars (pandas' boundary representation). The
    // dtype-preserving ones (sum/prod/min/max) carry the column's result dtype
    // (np.int64 for an int column, etc.); the always-float statistics box np.float64.

    // Each numeric reduction first asserts the column is numeric — a str/datetime
    // reduction used to funnel through to_f64_vec and silently return 0.0 / NaN,
    // which the API contract forbids.

    /// NaN-skipping mean (pandas `mean`) -> `np.float64`.
    #[pyo3(signature = (axis = Axis::Cells, dtype = None, out = None, keepdims = false), text_signature = "($self, /, axis=None, dtype=None, out=None, keepdims=False)")]
    pub(crate) fn mean(&self, py: Python<'_>, axis: Axis, dtype: Option<&Bound<'_, PyAny>>, out: Option<&Bound<'_, PyAny>>, keepdims: bool) -> PyResult<Py<PyAny>> {
        series_args("mean", &axis, dtype, out, keepdims)?;
        self.inner.data().require_numeric().map_err(pyerr)?;
        self.box_float(py, self.mean_f64()?)
    }
    /// Sum (pandas `sum`), dtype-preserving: float -> `np.float64`, int / bool ->
    /// `np.int64` (computed natively).
    #[pyo3(signature = (axis = Axis::Cells, dtype = None, out = None, keepdims = false), text_signature = "($self, /, axis=None, dtype=None, out=None, keepdims=False)")]
    pub(crate) fn sum(&self, py: Python<'_>, axis: Axis, dtype: Option<&Bound<'_, PyAny>>, out: Option<&Bound<'_, PyAny>>, keepdims: bool) -> PyResult<Py<PyAny>> {
        series_args("sum", &axis, dtype, out, keepdims)?;
        self.inner.data().require_numeric().map_err(pyerr)?;
        scalar_to_numpy(py, self.inner.data().sum().map_err(pyerr)?)
    }
    /// Product (pandas `prod`), dtype-preserving.
    #[pyo3(signature = (axis = Axis::Cells, dtype = None, out = None, keepdims = false), text_signature = "($self, /, axis=None, dtype=None, out=None, keepdims=False)")]
    pub(crate) fn prod(&self, py: Python<'_>, axis: Axis, dtype: Option<&Bound<'_, PyAny>>, out: Option<&Bound<'_, PyAny>>, keepdims: bool) -> PyResult<Py<PyAny>> {
        series_args("prod", &axis, dtype, out, keepdims)?;
        self.inner.data().require_numeric().map_err(pyerr)?;
        scalar_to_numpy(py, self.inner.data().prod().map_err(pyerr)?)
    }
    /// Minimum (pandas `min`). Order-based, so it serves any ordered dtype:
    /// numeric/bool reduce to a numpy scalar (int -> `np.int64`, exact even past
    /// 2^53), str to a Python str, datetime to `np.datetime64` — not the f64
    /// funnel. See [`extreme_value`].
    #[pyo3(signature = (axis = Axis::Cells, dtype = None, out = None, keepdims = false), text_signature = "($self, /, axis=None, dtype=None, out=None, keepdims=False)")]
    pub(crate) fn min(&self, py: Python<'_>, axis: Axis, dtype: Option<&Bound<'_, PyAny>>, out: Option<&Bound<'_, PyAny>>, keepdims: bool) -> PyResult<Py<PyAny>> {
        series_args("min", &axis, dtype, out, keepdims)?;
        extreme_value(py, self.inner.data(), false)
    }
    /// Maximum (pandas `max`), order-based and dtype-typed. See [`extreme_value`].
    #[pyo3(signature = (axis = Axis::Cells, dtype = None, out = None, keepdims = false), text_signature = "($self, /, axis=None, dtype=None, out=None, keepdims=False)")]
    pub(crate) fn max(&self, py: Python<'_>, axis: Axis, dtype: Option<&Bound<'_, PyAny>>, out: Option<&Bound<'_, PyAny>>, keepdims: bool) -> PyResult<Py<PyAny>> {
        series_args("max", &axis, dtype, out, keepdims)?;
        extreme_value(py, self.inner.data(), true)
    }
    /// Variance (pandas `var`) -> `np.float64`: the squared deviations over
    /// `n - ddof` — the sample variance by default (`ddof=1`), the population one for
    /// `ddof=0` (what `np.var(s)` asks for).
    #[pyo3(signature = (axis = Axis::Cells, dtype = None, out = None, ddof = 1, keepdims = false), text_signature = "($self, /, axis=None, dtype=None, out=None, ddof=1, keepdims=False)")]
    pub(crate) fn var(
        &self,
        py: Python<'_>,
        axis: Axis,
        dtype: Option<&Bound<'_, PyAny>>,
        out: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64,
        keepdims: bool,
    ) -> PyResult<Py<PyAny>> {
        series_args("var", &axis, dtype, out, keepdims)?;
        let ddof = non_negative("ddof", ddof)?;
        self.inner.data().require_numeric().map_err(pyerr)?;
        self.box_float(py, self.var_ddof_f64(ddof)?)
    }
    /// Standard deviation (pandas `std`) -> `np.float64`: the square root of
    /// [`var`](Self::var), with the same `ddof` (`np.std(s)` asks for `ddof=0`).
    #[pyo3(signature = (axis = Axis::Cells, dtype = None, out = None, ddof = 1, keepdims = false), text_signature = "($self, /, axis=None, dtype=None, out=None, ddof=1, keepdims=False)")]
    pub(crate) fn std(
        &self,
        py: Python<'_>,
        axis: Axis,
        dtype: Option<&Bound<'_, PyAny>>,
        out: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64,
        keepdims: bool,
    ) -> PyResult<Py<PyAny>> {
        series_args("std", &axis, dtype, out, keepdims)?;
        let ddof = non_negative("ddof", ddof)?;
        self.inner.data().require_numeric().map_err(pyerr)?;
        self.box_float(py, self.std_ddof_f64(ddof)?)
    }
    /// Median (pandas `median`) -> `np.float64`.
    pub(crate) fn median(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.inner.data().require_numeric().map_err(pyerr)?;
        self.box_float(py, self.median_f64()?)
    }
    /// Standard error of the mean (`ddof=1`, pandas `sem`) -> `np.float64`.
    pub(crate) fn sem(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.inner.data().require_numeric().map_err(pyerr)?;
        self.box_float(py, moments::sem(&self.f64_domain("sem")?))
    }
    /// Adjusted Fisher-Pearson skewness (pandas `skew`) -> `np.float64`.
    pub(crate) fn skew(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.inner.data().require_numeric().map_err(pyerr)?;
        self.box_float(py, moments::skew(&self.f64_domain("skew")?))
    }
    /// Excess kurtosis, Fisher's definition (pandas `kurt`) -> `np.float64`.
    pub(crate) fn kurt(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.inner.data().require_numeric().map_err(pyerr)?;
        self.box_float(py, moments::kurt(&self.f64_domain("kurt")?))
    }

    /// Pairwise Pearson correlation with `other` (pandas `corr`), dropping NaN
    /// pairs. The labels must align ([`require_aligned`]; volas does not reindex).
    pub(crate) fn corr(&self, other: &PySeries) -> PyResult<f64> {
        require_aligned(self.inner.index(), other.inner.index())?;
        self.inner.data().require_numeric().map_err(pyerr)?;
        other.inner.data().require_numeric().map_err(pyerr)?;
        Ok(moments::corr(&self.f64_domain("corr")?, &other.f64_domain("corr")?))
    }

    /// Pairwise sample covariance with `other`, ddof=1 (pandas `cov`), dropping NaN
    /// pairs. The labels must align ([`require_aligned`]; volas does not reindex).
    pub(crate) fn cov(&self, other: &PySeries) -> PyResult<f64> {
        require_aligned(self.inner.index(), other.inner.index())?;
        self.inner.data().require_numeric().map_err(pyerr)?;
        other.inner.data().require_numeric().map_err(pyerr)?;
        Ok(moments::cov(&self.f64_domain("cov")?, &other.f64_domain("cov")?, 1))
    }

    /// Summary statistics (pandas `describe`): a Series indexed by
    /// `count / mean / std / min / 25% / 50% / 75% / max`.
    pub(crate) fn describe(&self) -> PyResult<PySeries> {
        // describe is a numeric summary (mean/std/quantiles); a str/datetime column
        // would funnel through to_f64_vec to nonsense, so it raises until a
        // dtype-aware categorical/datetime describe is designed.
        self.inner.data().require_numeric().map_err(pyerr)?;
        let v = self.f64_domain("describe")?;
        let count = v.iter().filter(|x| !x.is_nan()).count() as f64;
        let vals = vec![
            count,
            self.mean_f64()?,
            self.std_f64()?,
            stats::extreme(&v, false).unwrap_or(f64::NAN),
            self.quantile_f64(0.25)?,
            self.quantile_f64(0.5)?,
            self.quantile_f64(0.75)?,
            stats::extreme(&v, true).unwrap_or(f64::NAN),
        ];
        let labels = describe_labels();
        Ok(PySeries {
            inner: Series::new(
                self.inner.name().map(str::to_owned),
                Column::f64(vals),
                Arc::new(Index::new(None, volas_core::IndexKind::Str(labels.into())).map_err(pyerr)?),
            ).map_err(pyerr)?,
        })
    }

    /// Number of non-missing values (pandas `count`) -> `int`.
    pub(crate) fn count(&self) -> usize {
        self.inner.data().count()
    }

    /// Number of distinct non-missing values (pandas `nunique`) -> `int`.
    pub(crate) fn nunique(&self) -> PyResult<usize> {
        self.inner.data().nunique().map_err(pyerr)
    }

    /// True if any element is truthy (NaN skipped) — pandas `any` -> `np.bool_`.
    /// A bool/numeric truthiness reduction, so str/datetime raise rather than
    /// funnel to a silent (and dtype-dependent) answer.
    #[pyo3(signature = (axis = Axis::Cells, out = None, keepdims = false), text_signature = "($self, /, axis=None, out=None, keepdims=False)")]
    pub(crate) fn any(&self, py: Python<'_>, axis: Axis, out: Option<&Bound<'_, PyAny>>, keepdims: bool) -> PyResult<Py<PyAny>> {
        series_args("any", &axis, None, out, keepdims)?;
        self.inner.data().require_numeric().map_err(pyerr)?;
        // skipna: only a *present* true counts (the core validity-aware truth rule)
        let c = self.inner.data();
        np_bool(py, crate::frame_reduce::column_truth(c, true))
    }

    /// True if every non-missing element is truthy (empty / all-NA -> True) — pandas
    /// `all` -> `np.bool_`, default `skipna=True`. Bool/numeric only (see `any`).
    #[pyo3(signature = (axis = Axis::Cells, out = None, keepdims = false), text_signature = "($self, /, axis=None, out=None, keepdims=False)")]
    pub(crate) fn all(&self, py: Python<'_>, axis: Axis, out: Option<&Bound<'_, PyAny>>, keepdims: bool) -> PyResult<Py<PyAny>> {
        series_args("all", &axis, None, out, keepdims)?;
        self.inner.data().require_numeric().map_err(pyerr)?;
        // skipna: a NA is ignored (vacuously satisfies), only a present false fails.
        let c = self.inner.data();
        np_bool(py, crate::frame_reduce::column_truth(c, false))
    }

    /// The `q`-quantile in `[0, 1]` (linear interpolation, NaN-skipping) — pandas
    /// `quantile` -> `np.float64`.
    #[pyo3(signature = (q = 0.5))]
    pub(crate) fn quantile(&self, py: Python<'_>, #[pyo3(from_py_with = crate::convert::extract_real)] q: f64) -> PyResult<Py<PyAny>> {
        self.inner.data().require_numeric().map_err(pyerr)?;
        validate_quantile(q)?;
        self.box_float(py, self.quantile_f64(q)?)
    }

    /// The index **label** of the maximum value (NaN-skipping); raises on an
    /// all-NA series (pandas `idxmax`).
    pub(crate) fn idxmax(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        label_to_py(
            py,
            self.inner.index(),
            argext(self.inner.data(), true)?,
        )
    }

    /// The index **label** of the minimum value (NaN-skipping); raises on an
    /// all-NA series (pandas `idxmin`).
    pub(crate) fn idxmin(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        label_to_py(
            py,
            self.inner.index(),
            argext(self.inner.data(), false)?,
        )
    }
}
