//! Column-wise, pairwise and whole-frame reductions.

use volas_core::index::SharedIndex;

use pyo3::prelude::*;
use volas_core::{Column, Index, IndexKind, Reduction, ReductionOptions, Series};

use crate::convert::scalar_to_numpy;
use crate::errors::pyerr;
use crate::frame::PyDataFrame;
use crate::reduction::{self, Axis, NumpyArgs, Of, Over};
use crate::series::PySeries;

fn every_cell(name: &str, axis: &Axis, numpy: NumpyArgs<'_, '_>) -> PyResult<Over> {
    reduction::over(Of::DataFrame { every_cell: true }, name, axis, numpy)
}

fn per_column(name: &str, axis: &Axis) -> PyResult<()> {
    reduction::over(Of::DataFrame { every_cell: false }, name, axis, NumpyArgs::default()).map(|_| ())
}

fn named_values(names: Vec<String>, data: Column) -> PyResult<PySeries> {
    let index = Index::new(None, IndexKind::Str(names.into())).map_err(pyerr)?;
    Ok(PySeries { inner: Series::new(None, data, SharedIndex::try_new(index).map_err(pyerr)?).map_err(pyerr)? })
}

fn boxed(py: Python<'_>, series: PySeries) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, series)?.into_any())
}

impl PyDataFrame {
    fn reduce_result(
        &self, py: Python<'_>, over: Over, operation: Reduction, options: ReductionOptions,
    ) -> PyResult<Py<PyAny>> {
        match over {
            Over::EachColumn => boxed(py, self.reduce_columns(py, operation, options)?),
            Over::EveryCell => {
                let mut budget = crate::try_tracked()?;
                let view = self.data_view(&mut budget)?;
                let value = py
                    .detach(|| view.reduce_all_funded(operation, options, &budget))
                    .map_err(pyerr)?;
                scalar_to_numpy(py, value)
            }
        }
    }

    fn reduce_columns(&self, py: Python<'_>, operation: Reduction, options: ReductionOptions) -> PyResult<PySeries> {
        let mut budget = crate::try_tracked()?;
        let view = self.data_view(&mut budget)?;
        let inner = py
            .detach(|| view.reduce_columns_funded(operation, options, &budget))
            .map_err(pyerr)?;
        Ok(PySeries { inner })
    }

    fn count_slots(
        &self, py: Python<'_>, op: &str, axis: &Axis, count: fn(&Column) -> usize,
    ) -> PyResult<PySeries> {
        per_column(op, axis)?;
        py.detach(|| {
            let mut budget = crate::try_tracked()?;
            let view = self.data_view(&mut budget)?;
            let mut counts = Vec::new();
            crate::errors::reserve_exact_vec(&mut counts, view.width(), "column counts")?;
            counts.extend(view.columns().iter().map(|col| count(col) as i64));
            named_values(view.names().to_vec(), Column::i64(counts))
        })
    }

    fn bool_result(&self, py: Python<'_>, over: Over, want_any: bool, skipna: bool) -> PyResult<Py<PyAny>> {
        let mut budget = crate::try_tracked()?;
        let view = self.data_view(&mut budget)?;
        let op = if want_any {
            volas_core::BoolReduction::Any
        } else {
            volas_core::BoolReduction::All
        };
        match over {
            Over::EveryCell => {
                let result = py.detach(|| view.reduce_bool_all(op, skipna));
                scalar_to_numpy(py, result)
            }
            Over::EachColumn => {
                let inner = py
                    .detach(|| view.reduce_bool_columns_funded(op, skipna, &budget))
                    .map_err(pyerr)?;
                boxed(py, PySeries { inner })
            }
        }
    }

    /// Label values follow the index's dtype, including exact epoch nanoseconds.
    fn idx_extreme(&self, py: Python<'_>, want_max: bool, options: ReductionOptions) -> PyResult<PySeries> {
        let mut budget = crate::try_tracked()?;
        let view = self.data_view(&mut budget)?;
        let inner = py
            .detach(|| view.idx_extreme_funded(want_max, options, &budget))
            .map_err(pyerr)?;
        Ok(PySeries { inner })
    }

    fn pairwise(&self, py: Python<'_>, operation: Reduction, options: ReductionOptions) -> PyResult<PyDataFrame> {
        let mut budget = crate::try_tracked()?;
        let view = self.data_view(&mut budget)?;
        let inner = py
            .detach(|| view.pairwise_funded(operation, options, &budget))
            .map_err(pyerr)?;
        PyDataFrame::plain_in(inner, &budget)
    }
}

#[pymethods]
impl PyDataFrame {
    /// Sum the participating values.
    #[pyo3(signature = (axis = Axis::Index, dtype = None, out = None, keepdims = false, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, /, axis=0, dtype=None, out=None, keepdims=False, *, skipna=True, min_count=1, nan_policy='propagate')")]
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
        let over = every_cell("sum", &axis, NumpyArgs { dtype, out, keepdims })?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_result(py, over, Reduction::Sum, options)
    }

    /// Multiply the participating values.
    #[pyo3(signature = (axis = Axis::Index, dtype = None, out = None, keepdims = false, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, /, axis=0, dtype=None, out=None, keepdims=False, *, skipna=True, min_count=1, nan_policy='propagate')")]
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
        let over = every_cell("prod", &axis, NumpyArgs { dtype, out, keepdims })?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_result(py, over, Reduction::Prod, options)
    }

    /// Compute the arithmetic mean.
    #[pyo3(signature = (axis = Axis::Index, dtype = None, out = None, keepdims = false, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, /, axis=0, dtype=None, out=None, keepdims=False, *, skipna=True, min_count=1, nan_policy='propagate')")]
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
        let over = every_cell("mean", &axis, NumpyArgs { dtype, out, keepdims })?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_result(py, over, Reduction::Mean, options)
    }

    /// Find the smallest participating value.
    #[pyo3(signature = (axis = Axis::Index, dtype = None, out = None, keepdims = false, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, /, axis=0, dtype=None, out=None, keepdims=False, *, skipna=True, min_count=1, nan_policy='propagate')")]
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
        let over = every_cell("min", &axis, NumpyArgs { dtype, out, keepdims })?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_result(py, over, Reduction::Min, options)
    }

    /// Find the largest participating value.
    #[pyo3(signature = (axis = Axis::Index, dtype = None, out = None, keepdims = false, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, /, axis=0, dtype=None, out=None, keepdims=False, *, skipna=True, min_count=1, nan_policy='propagate')")]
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
        let over = every_cell("max", &axis, NumpyArgs { dtype, out, keepdims })?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_result(py, over, Reduction::Max, options)
    }

    /// Compute variance with the given degrees-of-freedom correction.
    #[pyo3(signature = (axis = Axis::Index, dtype = None, out = None, ddof = crate::convert::PyCount::Valid(1), keepdims = false, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, /, axis=0, dtype=None, out=None, ddof=1, keepdims=False, *, skipna=True, min_count=1, nan_policy='propagate')")]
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
        let over = every_cell("var", &axis, NumpyArgs { dtype, out, keepdims })?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_result(py, over, Reduction::Var { ddof: ddof.into_non_negative("ddof")? }, options)
    }

    /// Compute the standard deviation with the given degrees-of-freedom correction.
    #[pyo3(signature = (axis = Axis::Index, dtype = None, out = None, ddof = crate::convert::PyCount::Valid(1), keepdims = false, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, /, axis=0, dtype=None, out=None, ddof=1, keepdims=False, *, skipna=True, min_count=1, nan_policy='propagate')")]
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
        let over = every_cell("std", &axis, NumpyArgs { dtype, out, keepdims })?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_result(py, over, Reduction::Std { ddof: ddof.into_non_negative("ddof")? }, options)
    }

    /// Compute the median of the participating values.
    #[pyo3(signature = (axis = Axis::Index, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, /, axis=0, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn median(
        &self,
        py: Python<'_>,
        axis: Axis,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let over = every_cell("median", &axis, NumpyArgs::default())?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_result(py, over, Reduction::Median, options)
    }

    /// Compute the standard error of the mean.
    #[pyo3(signature = (axis = Axis::Index, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, /, axis=0, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn sem(
        &self,
        py: Python<'_>,
        axis: Axis,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let over = every_cell("sem", &axis, NumpyArgs::default())?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_result(py, over, Reduction::Sem { ddof: 1 }, options)
    }

    /// Compute sample skewness.
    #[pyo3(signature = (axis = Axis::Index, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, /, axis=0, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn skew(
        &self,
        py: Python<'_>,
        axis: Axis,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let over = every_cell("skew", &axis, NumpyArgs::default())?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_result(py, over, Reduction::Skew, options)
    }

    /// Compute sample excess kurtosis.
    #[pyo3(signature = (axis = Axis::Index, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, /, axis=0, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn kurt(
        &self,
        py: Python<'_>,
        axis: Axis,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let over = every_cell("kurt", &axis, NumpyArgs::default())?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_result(py, over, Reduction::Kurt, options)
    }

    /// Compute the requested quantile.
    #[pyo3(signature = (q = 0.5, axis = Axis::Index, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, /, q=0.5, axis=0, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn quantile(
        &self,
        py: Python<'_>,
        #[pyo3(from_py_with = crate::convert::extract_real)] q: f64,
        axis: Axis,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<PySeries> {
        per_column("quantile", &axis)?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_columns(py, reduction::quantile(q)?, options)
    }

    /// Return the label of the first maximum.
    #[pyo3(signature = (axis = Axis::Index, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, /, axis=0, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn idxmax(
        &self,
        py: Python<'_>,
        axis: Axis,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<PySeries> {
        per_column("idxmax", &axis)?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.idx_extreme(py, true, options)
    }

    /// Return the label of the first minimum.
    #[pyo3(signature = (axis = Axis::Index, *, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, /, axis=0, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn idxmin(
        &self,
        py: Python<'_>,
        axis: Axis,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<PySeries> {
        per_column("idxmin", &axis)?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.idx_extreme(py, false, options)
    }

    /// Compute Pearson correlation from paired observations.
    #[pyo3(signature = (*, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn corr(
        &self,
        py: Python<'_>,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<PyDataFrame> {
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.pairwise(py, Reduction::Corr, options)
    }

    /// Compute covariance from paired observations.
    #[pyo3(signature = (*, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn cov(
        &self,
        py: Python<'_>,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<PyDataFrame> {
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.pairwise(py, Reduction::Cov { ddof: 1 }, options)
    }

    /// Summarize the numeric data with counts, moments, and quantiles.
    #[pyo3(signature = (*, skipna = true, min_count = crate::convert::PyCount::Valid(1), nan_policy = "propagate"), text_signature = "($self, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn describe(
        &self,
        py: Python<'_>,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_count)] min_count: crate::convert::PyCount,
        nan_policy: &str,
    ) -> PyResult<PyDataFrame> {
        let options = reduction::options(skipna, min_count, nan_policy)?;
        let mut budget = crate::try_tracked()?;
        let view = self.data_view(&mut budget)?;
        let inner = py
            .detach(|| view.describe_funded(options, &budget))
            .map_err(pyerr)?;
        PyDataFrame::plain_in(inner, &budget)
    }


    /// Return whether any participating value is true.
    #[pyo3(signature = (axis = Axis::Index, out = None, keepdims = false, *, skipna = true), text_signature = "($self, /, axis=0, out=None, keepdims=False, *, skipna=True)")]
    pub(crate) fn any(
        &self, py: Python<'_>, axis: Axis, out: Option<&Bound<'_, PyAny>>, keepdims: bool, skipna: bool,
    ) -> PyResult<Py<PyAny>> {
        let over = every_cell("any", &axis, NumpyArgs { dtype: None, out, keepdims })?;
        self.bool_result(py, over, true, skipna)
    }

    /// Return whether all participating values are true.
    #[pyo3(signature = (axis = Axis::Index, out = None, keepdims = false, *, skipna = true), text_signature = "($self, /, axis=0, out=None, keepdims=False, *, skipna=True)")]
    pub(crate) fn all(
        &self, py: Python<'_>, axis: Axis, out: Option<&Bound<'_, PyAny>>, keepdims: bool, skipna: bool,
    ) -> PyResult<Py<PyAny>> {
        let over = every_cell("all", &axis, NumpyArgs { dtype: None, out, keepdims })?;
        self.bool_result(py, over, false, skipna)
    }

    /// Count valid cells, including floating-point NaN.
    #[pyo3(signature = (axis = Axis::Index), text_signature = "($self, /, axis=0)")]
    pub(crate) fn count(&self, py: Python<'_>, axis: Axis) -> PyResult<PySeries> {
        self.count_slots(py, "count", &axis, Column::count)
    }

    /// Count missing cells.
    #[pyo3(signature = (axis = Axis::Index), text_signature = "($self, /, axis=0)")]
    pub(crate) fn na_count(&self, py: Python<'_>, axis: Axis) -> PyResult<PySeries> {
        self.count_slots(py, "na_count", &axis, Column::null_count)
    }

    /// Count valid floating-point NaN cells.
    #[pyo3(signature = (axis = Axis::Index), text_signature = "($self, /, axis=0)")]
    pub(crate) fn nan_count(&self, py: Python<'_>, axis: Axis) -> PyResult<PySeries> {
        self.count_slots(py, "nan_count", &axis, Column::nan_count)
    }

    /// Per-column count of distinct present values (pandas `df.nunique()`).
    #[pyo3(signature = (axis = Axis::Index), text_signature = "($self, /, axis=0)")]
    pub(crate) fn nunique(&self, py: Python<'_>, axis: Axis) -> PyResult<PySeries> {
        per_column("nunique", &axis)?;
        let mut budget = crate::try_tracked()?;
        let view = self.data_view(&mut budget)?;
        let inner = py.detach(|| view.nunique_funded(&budget)).map_err(pyerr)?;
        Ok(PySeries { inner })
    }
}
