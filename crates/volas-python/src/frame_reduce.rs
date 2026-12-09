//! Column-wise, pairwise and whole-frame reductions.

use std::sync::Arc;

use pyo3::prelude::*;
use volas_core::{
    BufferKind, Column, DType, DataFrame, Index, IndexKind, MaterializationPlan, MemoryBudget,
    Reduction, ReductionOptions, Scalar, Series, Validity, VolasError, reduce_scalars,
};

use crate::*;
use crate::reduction::{self, Axis, NumpyArgs, Of, Over};

fn every_cell(name: &str, axis: &Axis, numpy: NumpyArgs<'_, '_>) -> PyResult<Over> {
    reduction::over(Of::DataFrame { every_cell: true }, name, axis, numpy)
}

fn per_column(name: &str, axis: &Axis) -> PyResult<()> {
    reduction::over(Of::DataFrame { every_cell: false }, name, axis, NumpyArgs::default()).map(|_| ())
}

fn named_values(names: Vec<String>, data: Column) -> PyResult<PySeries> {
    let index = Index::new(None, IndexKind::Str(names.into())).map_err(pyerr)?;
    Ok(PySeries { inner: Series::new(None, data, Arc::new(index)).map_err(pyerr)? })
}

fn boxed(py: Python<'_>, series: PySeries) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, series)?.into_any())
}

impl PyDataFrame {
    fn reduce_result(
        &self, py: Python<'_>, over: Over, operation: Reduction, options: ReductionOptions,
    ) -> PyResult<Py<PyAny>> {
        match over {
            Over::EachColumn => boxed(py, self.reduce_columns(operation, options)?),
            Over::EveryCell => {
                let view = self.read()?;
                let columns = view.columns().iter().filter(|col| reduces(col));
                let count = columns.clone().count().checked_mul(view.height()).ok_or_else(|| {
                    pyerr(VolasError::Memory("whole-frame reduction input length overflow".into()))
                })?;
                let mut budget = MemoryBudget::host_default();
                let (plan, slot) = MaterializationPlan::single(
                    "whole-frame reduction input",
                    count,
                    BufferKind::RawWords { count, elem_bytes: std::mem::size_of::<Scalar>() },
                );
                let mut admitted = plan.admit(&mut budget).map_err(pyerr)?;
                let mut values = admitted.alloc_vec(slot, count).map_err(pyerr)?;
                for col in columns {
                    for row in 0..col.len() {
                        values.push(col.numeric_scalar_at(row).map_err(pyerr)?);
                    }
                }
                admitted.finish();
                let value = reduce_scalars(&values, operation, options, &mut budget).map_err(pyerr)?;
                scalar_to_numpy(py, value)
            }
        }
    }

    fn reduce_columns(&self, operation: Reduction, options: ReductionOptions) -> PyResult<PySeries> {
        let view = self.read()?;
        let mut budget = MemoryBudget::host_default();
        let mut names = Vec::new();
        let mut values = Vec::new();
        for (name, col) in view.names().iter().zip(view.columns()).filter(|(_, col)| reduces(col)) {
            let value = col.reduce(operation, None, options, &mut budget).map_err(pyerr)?;
            names.push(name.clone());
            values.push((value.dtype(), value));
        }
        named_values(names, Column::from_scalars(&values).map_err(pyerr)?)
    }

    fn count_slots(&self, op: &str, axis: &Axis, count: fn(&Column) -> usize) -> PyResult<PySeries> {
        per_column(op, axis)?;
        let view = self.read()?;
        let mut counts = volas_core::reserve_rows(view.width(), "column counts").map_err(pyerr)?;
        counts.extend(view.columns().iter().map(|col| count(col) as i64));
        named_values(view.names().to_vec(), Column::i64(counts))
    }

    fn bool_result(&self, py: Python<'_>, over: Over, want_any: bool, skipna: bool) -> PyResult<Py<PyAny>> {
        let view = self.read()?;
        let columns = view.names().iter().zip(view.columns()).filter(|(_, col)| reduces(col));
        let column_truth = |col: &Column| {
            reduction::truth((0..col.len()).map(|row| col.truth_at(row)), want_any, skipna)
        };
        match over {
            Over::EveryCell => reduction::box_truth(
                py, reduction::truth(columns.map(|(_, col)| column_truth(col)), want_any, skipna),
            ),
            Over::EachColumn => {
                let mut names = Vec::new();
                let mut values = Vec::new();
                for (name, col) in columns {
                    names.push(name.clone());
                    values.push((DType::Bool, column_truth(col).map_or(Scalar::NA(DType::Bool), Scalar::Bool)));
                }
                boxed(py, named_values(names, Column::from_scalars(&values).map_err(pyerr)?)?)
            }
        }
    }

    /// Label values follow the index's dtype, including exact epoch nanoseconds.
    fn idx_extreme(&self, want_max: bool, options: ReductionOptions) -> PyResult<PySeries> {
        let view = self.read()?;
        let mut budget = MemoryBudget::host_default();
        let mut positions = volas_core::reserve_rows(view.width(), "extreme row positions").map_err(pyerr)?;
        for col in view.columns() {
            positions.push(reduction::extreme_position(col, want_max, options, &mut budget)?);
        }
        let validity = Validity::from_valid_iter(positions.len(), positions.iter().map(Option::is_some)).map_err(pyerr)?;
        let index = view.index();
        let labels = match index.kind() {
            IndexKind::Range { .. } | IndexKind::IntRange(_) | IndexKind::Int64(_) => {
                let mut values = volas_core::reserve_rows(positions.len(), "extreme integer labels").map_err(pyerr)?;
                values.extend(positions.iter().map(|p| p.map_or(0, |row| index.label_at(row).as_i64().unwrap())));
                Column::i64_with(values, validity)
            }
            IndexKind::Datetime(values, _) => {
                let mut instants = volas_core::reserve_rows(positions.len(), "extreme datetime labels").map_err(pyerr)?;
                instants.extend(positions.iter().map(|p| p.map_or(0, |row| values[row])));
                Column::datetime_with(instants, validity)
            }
            IndexKind::Str(values) => {
                let labels = volas_core::StrBuffer::try_from_slices(positions.iter().map(|p| p.map_or("", |row| values.get(row))))
                    .map_err(pyerr)?;
                Column::from_str_buffer(labels, validity)
            }
        }.map_err(pyerr)?;
        named_values(view.names().to_vec(), labels)
    }

    fn pairwise(&self, operation: Reduction, options: ReductionOptions) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let (names, sources): (Vec<_>, Vec<_>) = view.names().iter().cloned().zip(view.columns())
            .filter(|(_, col)| reduces(col)).unzip();
        let width = sources.len();
        let mut budget = MemoryBudget::host_default();
        let bytes = volas_core::ColumnOpPlan::for_fixed_output(DType::F64, width, true, "pairwise output")
            .peak_bytes().saturating_mul(width as u128);
        budget.charge_persistent(width, bytes, "pairwise output").map_err(pyerr)?;
        let mut columns = Vec::with_capacity(width);
        for right in &sources {
            let mut values = volas_core::reserve_rows(width, "pairwise reduction results").map_err(pyerr)?;
            for left in &sources {
                let value = left.reduce(operation, Some(*right), options, &mut budget).map_err(pyerr)?;
                values.push((DType::F64, value));
            }
            columns.push(Column::from_scalars(&values).map_err(pyerr)?);
        }
        let index = Index::new(None, IndexKind::Str(names.clone().into())).map_err(pyerr)?;
        PyDataFrame::plain(DataFrame::new(names, columns, Some(index)).map_err(pyerr)?)
    }
}

#[pymethods]
impl PyDataFrame {
    /// Sum the participating values.
    #[pyo3(signature = (axis = Axis::Index, dtype = None, out = None, keepdims = false, *, skipna = true, min_count = 1, nan_policy = "propagate"), text_signature = "($self, /, axis=0, dtype=None, out=None, keepdims=False, *, skipna=True, min_count=1, nan_policy='propagate')")]
    #[expect(clippy::too_many_arguments, reason = "the public Python signature binds these arguments separately")]
    pub(crate) fn sum(
        &self,
        py: Python<'_>,
        axis: Axis,
        dtype: Option<&Bound<'_, PyAny>>,
        out: Option<&Bound<'_, PyAny>>,
        keepdims: bool,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let over = every_cell("sum", &axis, NumpyArgs { dtype, out, keepdims })?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_result(py, over, Reduction::Sum, options)
    }

    /// Multiply the participating values.
    #[pyo3(signature = (axis = Axis::Index, dtype = None, out = None, keepdims = false, *, skipna = true, min_count = 1, nan_policy = "propagate"), text_signature = "($self, /, axis=0, dtype=None, out=None, keepdims=False, *, skipna=True, min_count=1, nan_policy='propagate')")]
    #[expect(clippy::too_many_arguments, reason = "the public Python signature binds these arguments separately")]
    pub(crate) fn prod(
        &self,
        py: Python<'_>,
        axis: Axis,
        dtype: Option<&Bound<'_, PyAny>>,
        out: Option<&Bound<'_, PyAny>>,
        keepdims: bool,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let over = every_cell("prod", &axis, NumpyArgs { dtype, out, keepdims })?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_result(py, over, Reduction::Prod, options)
    }

    /// Compute the arithmetic mean.
    #[pyo3(signature = (axis = Axis::Index, dtype = None, out = None, keepdims = false, *, skipna = true, min_count = 1, nan_policy = "propagate"), text_signature = "($self, /, axis=0, dtype=None, out=None, keepdims=False, *, skipna=True, min_count=1, nan_policy='propagate')")]
    #[expect(clippy::too_many_arguments, reason = "the public Python signature binds these arguments separately")]
    pub(crate) fn mean(
        &self,
        py: Python<'_>,
        axis: Axis,
        dtype: Option<&Bound<'_, PyAny>>,
        out: Option<&Bound<'_, PyAny>>,
        keepdims: bool,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let over = every_cell("mean", &axis, NumpyArgs { dtype, out, keepdims })?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_result(py, over, Reduction::Mean, options)
    }

    /// Find the smallest participating value.
    #[pyo3(signature = (axis = Axis::Index, dtype = None, out = None, keepdims = false, *, skipna = true, min_count = 1, nan_policy = "propagate"), text_signature = "($self, /, axis=0, dtype=None, out=None, keepdims=False, *, skipna=True, min_count=1, nan_policy='propagate')")]
    #[expect(clippy::too_many_arguments, reason = "the public Python signature binds these arguments separately")]
    pub(crate) fn min(
        &self,
        py: Python<'_>,
        axis: Axis,
        dtype: Option<&Bound<'_, PyAny>>,
        out: Option<&Bound<'_, PyAny>>,
        keepdims: bool,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let over = every_cell("min", &axis, NumpyArgs { dtype, out, keepdims })?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_result(py, over, Reduction::Min, options)
    }

    /// Find the largest participating value.
    #[pyo3(signature = (axis = Axis::Index, dtype = None, out = None, keepdims = false, *, skipna = true, min_count = 1, nan_policy = "propagate"), text_signature = "($self, /, axis=0, dtype=None, out=None, keepdims=False, *, skipna=True, min_count=1, nan_policy='propagate')")]
    #[expect(clippy::too_many_arguments, reason = "the public Python signature binds these arguments separately")]
    pub(crate) fn max(
        &self,
        py: Python<'_>,
        axis: Axis,
        dtype: Option<&Bound<'_, PyAny>>,
        out: Option<&Bound<'_, PyAny>>,
        keepdims: bool,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let over = every_cell("max", &axis, NumpyArgs { dtype, out, keepdims })?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_result(py, over, Reduction::Max, options)
    }

    /// Compute variance with the given degrees-of-freedom correction.
    #[pyo3(signature = (axis = Axis::Index, dtype = None, out = None, ddof = 1, keepdims = false, *, skipna = true, min_count = 1, nan_policy = "propagate"), text_signature = "($self, /, axis=0, dtype=None, out=None, ddof=1, keepdims=False, *, skipna=True, min_count=1, nan_policy='propagate')")]
    #[expect(clippy::too_many_arguments, reason = "the public Python signature binds these arguments separately")]
    pub(crate) fn var(
        &self,
        py: Python<'_>,
        axis: Axis,
        dtype: Option<&Bound<'_, PyAny>>,
        out: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64,
        keepdims: bool,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let over = every_cell("var", &axis, NumpyArgs { dtype, out, keepdims })?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_result(py, over, Reduction::Var { ddof: non_negative("ddof", ddof)? }, options)
    }

    /// Compute the standard deviation with the given degrees-of-freedom correction.
    #[pyo3(signature = (axis = Axis::Index, dtype = None, out = None, ddof = 1, keepdims = false, *, skipna = true, min_count = 1, nan_policy = "propagate"), text_signature = "($self, /, axis=0, dtype=None, out=None, ddof=1, keepdims=False, *, skipna=True, min_count=1, nan_policy='propagate')")]
    #[expect(clippy::too_many_arguments, reason = "the public Python signature binds these arguments separately")]
    pub(crate) fn std(
        &self,
        py: Python<'_>,
        axis: Axis,
        dtype: Option<&Bound<'_, PyAny>>,
        out: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64,
        keepdims: bool,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let over = every_cell("std", &axis, NumpyArgs { dtype, out, keepdims })?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_result(py, over, Reduction::Std { ddof: non_negative("ddof", ddof)? }, options)
    }

    /// Compute the median of the participating values.
    #[pyo3(signature = (axis = Axis::Index, *, skipna = true, min_count = 1, nan_policy = "propagate"), text_signature = "($self, /, axis=0, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn median(
        &self,
        py: Python<'_>,
        axis: Axis,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let over = every_cell("median", &axis, NumpyArgs::default())?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_result(py, over, Reduction::Median, options)
    }

    /// Compute the standard error of the mean.
    #[pyo3(signature = (axis = Axis::Index, *, skipna = true, min_count = 1, nan_policy = "propagate"), text_signature = "($self, /, axis=0, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn sem(
        &self,
        py: Python<'_>,
        axis: Axis,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let over = every_cell("sem", &axis, NumpyArgs::default())?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_result(py, over, Reduction::Sem { ddof: 1 }, options)
    }

    /// Compute sample skewness.
    #[pyo3(signature = (axis = Axis::Index, *, skipna = true, min_count = 1, nan_policy = "propagate"), text_signature = "($self, /, axis=0, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn skew(
        &self,
        py: Python<'_>,
        axis: Axis,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let over = every_cell("skew", &axis, NumpyArgs::default())?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_result(py, over, Reduction::Skew, options)
    }

    /// Compute sample excess kurtosis.
    #[pyo3(signature = (axis = Axis::Index, *, skipna = true, min_count = 1, nan_policy = "propagate"), text_signature = "($self, /, axis=0, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn kurt(
        &self,
        py: Python<'_>,
        axis: Axis,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<Py<PyAny>> {
        let over = every_cell("kurt", &axis, NumpyArgs::default())?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_result(py, over, Reduction::Kurt, options)
    }

    /// Compute the requested quantile.
    #[pyo3(signature = (q = 0.5, axis = Axis::Index, *, skipna = true, min_count = 1, nan_policy = "propagate"), text_signature = "($self, /, q=0.5, axis=0, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn quantile(
        &self,
        #[pyo3(from_py_with = crate::convert::extract_real)] q: f64,
        axis: Axis,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<PySeries> {
        per_column("quantile", &axis)?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.reduce_columns(reduction::quantile(q)?, options)
    }

    /// Return the label of the first maximum.
    #[pyo3(signature = (axis = Axis::Index, *, skipna = true, min_count = 1, nan_policy = "propagate"), text_signature = "($self, /, axis=0, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn idxmax(
        &self,
        axis: Axis,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<PySeries> {
        per_column("idxmax", &axis)?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.idx_extreme(true, options)
    }

    /// Return the label of the first minimum.
    #[pyo3(signature = (axis = Axis::Index, *, skipna = true, min_count = 1, nan_policy = "propagate"), text_signature = "($self, /, axis=0, *, skipna=True, min_count=1, nan_policy='propagate')")]
    pub(crate) fn idxmin(
        &self,
        axis: Axis,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<PySeries> {
        per_column("idxmin", &axis)?;
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.idx_extreme(false, options)
    }

    /// Compute Pearson correlation from paired observations.
    #[pyo3(signature = (*, skipna = true, min_count = 1, nan_policy = "propagate"))]
    pub(crate) fn corr(
        &self,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<PyDataFrame> {
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.pairwise(Reduction::Corr, options)
    }

    /// Compute covariance from paired observations.
    #[pyo3(signature = (*, skipna = true, min_count = 1, nan_policy = "propagate"))]
    pub(crate) fn cov(
        &self,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<PyDataFrame> {
        let options = reduction::options(skipna, min_count, nan_policy)?;
        self.pairwise(Reduction::Cov { ddof: 1 }, options)
    }

    /// Summarize the numeric data with counts, moments, and quantiles.
    #[pyo3(signature = (*, skipna = true, min_count = 1, nan_policy = "propagate"))]
    pub(crate) fn describe(
        &self,
        skipna: bool,
        #[pyo3(from_py_with = crate::convert::extract_integer)] min_count: i64,
        nan_policy: &str,
    ) -> PyResult<PyDataFrame> {
        let options = reduction::options(skipna, min_count, nan_policy)?;
        let view = self.read()?;
        let df = view.as_ref();
        let mut names = Vec::new();
        let mut cols = Vec::new();
        for (position, (name, col)) in df.names().iter().zip(df.columns()).enumerate() {
            if reduces(col) {
                let s = PySeries {
                    inner: df.series_at(position),
                };
                names.push(name.clone());
                cols.push(s.describe_with(options)?.inner.into_data());
            }
        }
        // No numeric columns (empty / str-only / datetime-only frame) -> a 0x0
        // frame, consistent with corr / cov — not an 8-row describe index over zero
        // columns, which the core rejects as a height mismatch. volas describe is
        // numeric-only (pandas would return object-column stats here instead).
        let index = if cols.is_empty() {
            Index::new(None, volas_core::IndexKind::Str(Vec::<String>::new().into())).map_err(pyerr)?
        } else {
            Index::new(None, volas_core::IndexKind::Str(describe_labels().into())).map_err(pyerr)?
        };
        let inner = DataFrame::new(names, cols, Some(index)).map_err(pyerr)?;
        PyDataFrame::plain(inner)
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
    pub(crate) fn count(&self, axis: Axis) -> PyResult<PySeries> {
        self.count_slots("count", &axis, Column::count)
    }

    /// Count missing cells.
    #[pyo3(signature = (axis = Axis::Index), text_signature = "($self, /, axis=0)")]
    pub(crate) fn na_count(&self, axis: Axis) -> PyResult<PySeries> {
        self.count_slots("na_count", &axis, Column::na_count)
    }

    /// Count valid floating-point NaN cells.
    #[pyo3(signature = (axis = Axis::Index), text_signature = "($self, /, axis=0)")]
    pub(crate) fn nan_count(&self, axis: Axis) -> PyResult<PySeries> {
        self.count_slots("nan_count", &axis, Column::nan_count)
    }

    /// Per-column count of distinct present values (pandas `df.nunique()`).
    #[pyo3(signature = (axis = Axis::Index), text_signature = "($self, /, axis=0)")]
    pub(crate) fn nunique(&self, axis: Axis) -> PyResult<PySeries> {
        per_column("nunique", &axis)?;
        let view = self.read()?;
        let df = view.as_ref();
        let names: Vec<String> = df.names().to_vec();
        let mut cache: volas_core::SeededHashMap<volas_core::ColumnIdentity, i64> = Default::default();
        let mut counts = volas_core::reserve_rows(df.width(), "nunique counts").map_err(pyerr)?;
        for c in df.columns() {
            let id = c.storage_identity();
            let count = match cache.get(&id) {
                Some(&cached) => cached,
                None => {
                    let computed = c.nunique().map_err(pyerr)? as i64;
                    cache.insert(id, computed);
                    computed
                }
            };
            counts.push(count);
        }
        Ok(PySeries {
            inner: Series::new(None, Column::i64(counts), Arc::new(Index::new(None, volas_core::IndexKind::Str(names.into())).map_err(pyerr)?)).map_err(pyerr)?,
        })
    }
}
