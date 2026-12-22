//! Scalar and summary reductions for Series.

use pyo3::prelude::*;
use volas_core::budget::{try_alloc_exact_vec, MemoryBudget};
use volas_core::{Column, DType, DataFrame, NanPolicy, Reduction, ReductionOptions, Scalar, Series};

use crate::convert::{label_to_py, np_scalar_to_py, scalar_to_numpy};
use crate::errors::pyerr;
use crate::reduction::{self, Axis, NumpyArgs, Of};
use crate::series::PySeries;
use crate::series_support::require_aligned;

fn series_args(name: &str, axis: &Axis, numpy: NumpyArgs<'_, '_>) -> PyResult<()> {
    reduction::over(Of::Series, name, axis, numpy).map(|_| ())
}

fn reduce_paired_funded(
    left: &Column,
    right: &Column,
    operation: Reduction,
    options: ReductionOptions,
    budget: &MemoryBudget,
) -> volas_core::Result<Scalar> {
    left.require_numeric()?;
    right.require_numeric()?;
    if left.len() != right.len() {
        return Err(volas_core::VolasError::Shape(format!(
            "column length mismatch: {} vs {}",
            left.len(),
            right.len()
        )));
    }
    let n = left.len();
    let needs_align_mask = left.dtype() == DType::I64
        || right.dtype() == DType::I64
        || options.nan_policy == NanPolicy::Raise;
    let (l_col, r_col) = if !needs_align_mask {
        (left.clone(), right.clone())
    } else {
        let mut res = budget.try_reserve(0, "paired reduction alignment")?;
        let mut kept = try_alloc_exact_vec::<Option<usize>>(n, &mut res, "paired reduction alignment")?;
        for row in 0..n {
            if !left.is_valid(row) || !right.is_valid(row) {
                if !options.skipna {
                    kept.push(None);
                }
            } else if options.nan_policy == NanPolicy::Omit
                && (left.is_nan_at(row) || right.is_nan_at(row))
            {
                // Excluded from paired evaluation.
            } else {
                kept.push(Some(row));
            }
        }
        let l = left.optional_gather_funded(&kept, &mut res)?;
        let r = right.optional_gather_funded(&kept, &mut res)?;
        drop(kept);
        drop(res);
        (l, r)
    };
    let pair = DataFrame::new(vec!["a".into(), "b".into()], vec![l_col, r_col], None)?;
    let matrix = pair.pairwise_funded(operation, options, budget)?;
    let col = &matrix.columns()[1];
    Ok(if col.is_valid(0) {
        Scalar::F64(col.get_f64(0))
    } else {
        Scalar::NA(DType::F64)
    })
}

impl PySeries {
    fn reduce_value(
        &self, py: Python<'_>, operation: Reduction, other: Option<&Column>, options: ReductionOptions,
    ) -> PyResult<Py<PyAny>> {
        let data = self.inner.data();
        let budget = crate::try_tracked()?;
        let result = py
            .detach(|| match other {
                None => data.reduce_funded(operation, options, &budget),
                Some(rhs) => reduce_paired_funded(data, rhs, operation, options, &budget),
            })
            .map_err(pyerr)?;
        scalar_to_numpy(py, result)
    }

    fn reduce_extreme_value(
        &self, py: Python<'_>, want_max: bool, options: ReductionOptions,
    ) -> PyResult<Py<PyAny>> {
        let col = self.inner.data();
        if matches!(col.dtype(), DType::Utf8 | DType::Datetime) {
            let budget = crate::try_tracked()?;
            let selected = py
                .detach(|| col.reduce_extreme_funded(want_max, options, &budget))
                .map_err(pyerr)?;
            return match selected {
                Some(row) => np_scalar_to_py(py, col, row),
                None => Ok(crate::scalar::na(py)),
            };
        }
        let op = if want_max { Reduction::Max } else { Reduction::Min };
        self.reduce_value(py, op, None, options)
    }

    pub(crate) fn describe_with(&self, py: Python<'_>, options: ReductionOptions) -> PyResult<PySeries> {
        let col = self.inner.data();
        col.require_numeric().map_err(pyerr)?;
        let budget = crate::try_tracked()?;
        let (data, index) = py
            .detach(|| {
                let frame = DataFrame::new(vec![String::new()], vec![col.clone()], None)?;
                let described = frame.describe_funded(options, &budget)?;
                Ok::<_, volas_core::VolasError>((described.columns()[0].clone(), described.index().clone()))
            })
            .map_err(pyerr)?;
        Ok(PySeries {
            inner: Series::new(self.inner.name().map(str::to_owned), data, index).map_err(pyerr)?,
        })
    }
}

#[pymethods]
impl PySeries {
    /// Compute the arithmetic mean.
    #[pyo3(signature = (axis = Axis::Cells, dtype = None, out = None, keepdims = false, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, /, axis=None, dtype=None, out=None, keepdims=False, *, skipna=True, min_count=1, nan_policy='propagate')")]
    #[expect(clippy::too_many_arguments, reason = "the public Python signature binds these arguments separately")]
    pub(crate) fn mean(
        &self,
        py: Python<'_>,
        axis: Axis,
        dtype: Option<&Bound<'_, PyAny>>,
        out: Option<&Bound<'_, PyAny>>,
        keepdims: bool,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        series_args("mean", &axis, NumpyArgs { dtype, out, keepdims })?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_value(py, Reduction::Mean, None, options)
    }

    /// Sum the participating values.
    #[pyo3(signature = (axis = Axis::Cells, dtype = None, out = None, keepdims = false, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, /, axis=None, dtype=None, out=None, keepdims=False, *, skipna=True, min_count=1, nan_policy='propagate')")]
    #[expect(clippy::too_many_arguments, reason = "the public Python signature binds these arguments separately")]
    pub(crate) fn sum(
        &self,
        py: Python<'_>,
        axis: Axis,
        dtype: Option<&Bound<'_, PyAny>>,
        out: Option<&Bound<'_, PyAny>>,
        keepdims: bool,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        series_args("sum", &axis, NumpyArgs { dtype, out, keepdims })?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_value(py, Reduction::Sum, None, options)
    }

    /// Multiply the participating values.
    #[pyo3(signature = (axis = Axis::Cells, dtype = None, out = None, keepdims = false, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, /, axis=None, dtype=None, out=None, keepdims=False, *, skipna=True, min_count=1, nan_policy='propagate')")]
    #[expect(clippy::too_many_arguments, reason = "the public Python signature binds these arguments separately")]
    pub(crate) fn prod(
        &self,
        py: Python<'_>,
        axis: Axis,
        dtype: Option<&Bound<'_, PyAny>>,
        out: Option<&Bound<'_, PyAny>>,
        keepdims: bool,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        series_args("prod", &axis, NumpyArgs { dtype, out, keepdims })?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_value(py, Reduction::Prod, None, options)
    }

    /// Find the smallest participating value.
    #[pyo3(signature = (axis = Axis::Cells, dtype = None, out = None, keepdims = false, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, /, axis=None, dtype=None, out=None, keepdims=False, *, skipna=True, min_count=1, nan_policy='propagate')")]
    #[expect(clippy::too_many_arguments, reason = "the public Python signature binds these arguments separately")]
    pub(crate) fn min(
        &self,
        py: Python<'_>,
        axis: Axis,
        dtype: Option<&Bound<'_, PyAny>>,
        out: Option<&Bound<'_, PyAny>>,
        keepdims: bool,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        series_args("min", &axis, NumpyArgs { dtype, out, keepdims })?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_extreme_value(py, false, options)
    }

    /// Find the largest participating value.
    #[pyo3(signature = (axis = Axis::Cells, dtype = None, out = None, keepdims = false, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, /, axis=None, dtype=None, out=None, keepdims=False, *, skipna=True, min_count=1, nan_policy='propagate')")]
    #[expect(clippy::too_many_arguments, reason = "the public Python signature binds these arguments separately")]
    pub(crate) fn max(
        &self,
        py: Python<'_>,
        axis: Axis,
        dtype: Option<&Bound<'_, PyAny>>,
        out: Option<&Bound<'_, PyAny>>,
        keepdims: bool,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        series_args("max", &axis, NumpyArgs { dtype, out, keepdims })?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_extreme_value(py, true, options)
    }

    /// Compute variance with the given degrees-of-freedom correction.
    #[pyo3(signature = (axis = Axis::Cells, dtype = None, out = None, ddof = crate::convert::PyCount::Valid(1), keepdims = false, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, /, axis=None, dtype=None, out=None, ddof=1, keepdims=False, *, skipna=True, min_count=1, nan_policy='propagate')")]
    #[expect(clippy::too_many_arguments, reason = "the public Python signature binds these arguments separately")]
    pub(crate) fn var(
        &self,
        py: Python<'_>,
        axis: Axis,
        dtype: Option<&Bound<'_, PyAny>>,
        out: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = crate::convert::extract_count)] ddof: crate::convert::PyCount,
        keepdims: bool,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        series_args("var", &axis, NumpyArgs { dtype, out, keepdims })?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_value(py, Reduction::Var { ddof: ddof.into_non_negative("ddof")? }, None, options)
    }

    /// Compute the standard deviation with the given degrees-of-freedom correction.
    #[pyo3(signature = (axis = Axis::Cells, dtype = None, out = None, ddof = crate::convert::PyCount::Valid(1), keepdims = false, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, /, axis=None, dtype=None, out=None, ddof=1, keepdims=False, *, skipna=True, min_count=1, nan_policy='propagate')")]
    #[expect(clippy::too_many_arguments, reason = "the public Python signature binds these arguments separately")]
    pub(crate) fn std(
        &self,
        py: Python<'_>,
        axis: Axis,
        dtype: Option<&Bound<'_, PyAny>>,
        out: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = crate::convert::extract_count)] ddof: crate::convert::PyCount,
        keepdims: bool,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        series_args("std", &axis, NumpyArgs { dtype, out, keepdims })?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_value(py, Reduction::Std { ddof: ddof.into_non_negative("ddof")? }, None, options)
    }

    /// Compute the median of the participating values.
    #[pyo3(signature = (*, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn median(
        &self,
        py: Python<'_>,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_value(py, Reduction::Median, None, options)
    }

    /// Compute the standard error of the mean.
    #[pyo3(signature = (*, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn sem(
        &self,
        py: Python<'_>,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_value(py, Reduction::Sem { ddof: 1 }, None, options)
    }

    /// Compute sample skewness.
    #[pyo3(signature = (*, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn skew(
        &self,
        py: Python<'_>,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_value(py, Reduction::Skew, None, options)
    }

    /// Compute sample excess kurtosis.
    #[pyo3(signature = (*, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn kurt(
        &self,
        py: Python<'_>,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_value(py, Reduction::Kurt, None, options)
    }

    /// Compute Pearson correlation from paired observations.
    #[pyo3(signature = (other, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, other, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn corr(
        &self,
        py: Python<'_>,
        other: &PySeries,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let options = reduction::options(skipna, min_count, nan_policy)?;
        require_aligned(self.inner.index(), other.inner.index())?;
        self.reduce_value(py, Reduction::Corr, Some(other.inner.data()), options)
    }

    /// Compute covariance from paired observations.
    #[pyo3(signature = (other, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, other, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn cov(
        &self,
        py: Python<'_>,
        other: &PySeries,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let options = reduction::options(skipna, min_count, nan_policy)?;
        require_aligned(self.inner.index(), other.inner.index())?;
        self.reduce_value(py, Reduction::Cov { ddof: 1 }, Some(other.inner.data()), options)
    }

    /// Compute the requested quantile.
    #[pyo3(signature = (q = 0.5, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, q=0.5, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn quantile(
        &self,
        py: Python<'_>,
        #[pyo3(from_py_with = crate::convert::extract_real)] q: f64,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_value(py, reduction::quantile(q)?, None, options)
    }

    /// Return the label of the first maximum.
    #[pyo3(signature = (*, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn idxmax(
        &self,
        py: Python<'_>,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let options = reduction::options(skipna, min_count, nan_policy)?;
        let pos = self.inner.data().arg_extreme_with_options(true, options).map_err(pyerr)?;
        match pos {
            Some(row) => label_to_py(py, self.inner.index(), row),
            None => Ok(crate::scalar::na(py)),
        }
    }

    /// Return the label of the first minimum.
    #[pyo3(signature = (*, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn idxmin(
        &self,
        py: Python<'_>,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let options = reduction::options(skipna, min_count, nan_policy)?;
        let pos = self.inner.data().arg_extreme_with_options(false, options).map_err(pyerr)?;
        match pos {
            Some(row) => label_to_py(py, self.inner.index(), row),
            None => Ok(crate::scalar::na(py)),
        }
    }

    /// Summarize the numeric data with counts, moments, and quantiles.
    #[pyo3(signature = (*, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn describe(
        &self,
        py: Python<'_>,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<PySeries> {
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.describe_with(py, options)
    }

    /// Return whether any participating value is true.
    #[pyo3(signature = (axis = Axis::Cells, out = None, keepdims = false, *, skipna = true), text_signature = "($self, /, axis=None, out=None, keepdims=False, *, skipna=True)")]
    pub(crate) fn any(
        &self, py: Python<'_>, axis: Axis, out: Option<&Bound<'_, PyAny>>, keepdims: bool, skipna: bool,
    ) -> PyResult<Py<PyAny>> {
        self.reduce_bool(py, "any", volas_core::BoolReduction::Any, &axis, NumpyArgs { dtype: None, out, keepdims }, skipna)
    }

    /// Return whether all participating values are true.
    #[pyo3(signature = (axis = Axis::Cells, out = None, keepdims = false, *, skipna = true), text_signature = "($self, /, axis=None, out=None, keepdims=False, *, skipna=True)")]
    pub(crate) fn all(
        &self, py: Python<'_>, axis: Axis, out: Option<&Bound<'_, PyAny>>, keepdims: bool, skipna: bool,
    ) -> PyResult<Py<PyAny>> {
        self.reduce_bool(py, "all", volas_core::BoolReduction::All, &axis, NumpyArgs { dtype: None, out, keepdims }, skipna)
    }

    /// Count valid cells, including floating-point NaN.
    pub(crate) fn count(&self) -> usize {
        self.inner.data().count()
    }

    /// Count missing cells.
    pub(crate) fn na_count(&self) -> usize {
        self.inner.data().null_count()
    }

    /// Count valid floating-point NaN cells.
    pub(crate) fn nan_count(&self) -> usize {
        self.inner.data().nan_count()
    }

    /// Count distinct values, using one key for valid NaNs.
    pub(crate) fn nunique(&self) -> PyResult<usize> {
        let budget = crate::try_tracked()?;
        self.inner
            .data()
            .nunique_funded(true, &budget)
            .map_err(pyerr)
    }
}

impl PySeries {
    fn reduce_bool(
        &self,
        py: Python<'_>,
        op: &'static str,
        reduction: volas_core::BoolReduction,
        axis: &Axis,
        args: NumpyArgs<'_, '_>,
        skipna: bool,
    ) -> PyResult<Py<PyAny>> {
        series_args(op, axis, args)?;
        let col = self.inner.data();
        col.require_numeric().map_err(pyerr)?;
        let result = py.detach(|| col.reduce_bool(reduction, skipna));
        scalar_to_numpy(py, result)
    }
}
