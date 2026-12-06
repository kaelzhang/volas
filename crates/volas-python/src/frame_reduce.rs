//! `DataFrame` column-wise reductions (sum / mean / quantile / describe / corr / …).

use std::sync::Arc;

use pyo3::prelude::*;
use volas_core::{Column, DType, DataFrame, Index, IndexKind, Scalar, Series};
use volas_numeric::moments;

#[allow(unused_imports)]
use crate::*;
use crate::reduction::{self, Axis, NumpyArgs, Of, Over};

pub(crate) fn column_truth(col: &Column, want_any: bool) -> bool {
    let mut truth = (0..col.len()).filter_map(|i| col.truth_at(i));
    if want_any { truth.any(|t| t) } else { truth.all(|t| t) }
}

#[pymethods]
impl PyDataFrame {

    // Each reduction takes the pandas `axis` and the arguments NumPy passes
    // ([`crate::reduction`]): `axis=0` (the default) reduces each column to a Series
    // indexed by column name, `axis=None` reduces every cell of the columns a
    // per-column reduction reads ([`whole`](Self::whole)) to one scalar — the Series
    // reduction of their cells, so `np.sum(df)` is the sum of every cell.

    /// Per-column count of non-missing values (pandas `count`) -> a Series indexed
    /// by column name (`int64`), reading each column's validity.
    #[pyo3(signature = (axis = Axis::Index), text_signature = "($self, /, axis=0)")]
    pub(crate) fn count(&self, axis: Axis) -> PyResult<PySeries> {
        per_column("count", &axis)?;
        let view = self.read()?;
        let df = view.as_ref();
        let names: Vec<String> = df.names().to_vec();
        let counts: Vec<i64> = df.columns().iter().map(|c| c.count() as i64).collect();
        Ok(PySeries {
            inner: Series::new(None, Column::i64(counts), Arc::new(Index::new(None, volas_core::IndexKind::Str(names.into())).map_err(pyerr)?)).map_err(pyerr)?,
        })
    }

    /// Sum (pandas `df.sum()`; str / datetime skipped, bool counts), in the columns'
    /// own dtype: an all-int frame sums in int64, exactly, and an int64 overflow
    /// raises.
    #[pyo3(signature = (axis = Axis::Index, dtype = None, out = None, keepdims = false), text_signature = "($self, /, axis=0, dtype=None, out=None, keepdims=False)")]
    pub(crate) fn sum(&self, py: Python<'_>, axis: Axis, dtype: Option<&Bound<'_, PyAny>>, out: Option<&Bound<'_, PyAny>>, keepdims: bool) -> PyResult<Py<PyAny>> {
        match every_cell("sum", &axis, NumpyArgs { dtype, out, keepdims })? {
            Over::EveryCell => self.whole()?.sum(py, Axis::Cells, None, None, false),
            Over::EachColumn => boxed(py, self.reduce_typed(|c| c.sum().map(|s| (s.dtype(), s)))?),
        }
    }
    /// Product (pandas `df.prod()`), typed like `sum`.
    #[pyo3(signature = (axis = Axis::Index, dtype = None, out = None, keepdims = false), text_signature = "($self, /, axis=0, dtype=None, out=None, keepdims=False)")]
    pub(crate) fn prod(&self, py: Python<'_>, axis: Axis, dtype: Option<&Bound<'_, PyAny>>, out: Option<&Bound<'_, PyAny>>, keepdims: bool) -> PyResult<Py<PyAny>> {
        match every_cell("prod", &axis, NumpyArgs { dtype, out, keepdims })? {
            Over::EveryCell => self.whole()?.prod(py, Axis::Cells, None, None, false),
            Over::EachColumn => boxed(py, self.reduce_typed(|c| c.prod().map(|s| (s.dtype(), s)))?),
        }
    }
    /// NaN-skipping mean (pandas `df.mean()`).
    #[pyo3(signature = (axis = Axis::Index, dtype = None, out = None, keepdims = false), text_signature = "($self, /, axis=0, dtype=None, out=None, keepdims=False)")]
    pub(crate) fn mean(&self, py: Python<'_>, axis: Axis, dtype: Option<&Bound<'_, PyAny>>, out: Option<&Bound<'_, PyAny>>, keepdims: bool) -> PyResult<Py<PyAny>> {
        match every_cell("mean", &axis, NumpyArgs { dtype, out, keepdims })? {
            Over::EveryCell => self.whole()?.mean(py, Axis::Cells, None, None, false),
            Over::EachColumn => boxed(py, self.try_reduce_with(|s| s.mean_f64())?),
        }
    }
    /// Variance over `n - ddof` (pandas `df.var()`): the sample variance by default
    /// (`ddof=1`), the population one for `ddof=0` (what `np.var(df)` asks for).
    #[pyo3(signature = (axis = Axis::Index, dtype = None, out = None, ddof = 1, keepdims = false), text_signature = "($self, /, axis=0, dtype=None, out=None, ddof=1, keepdims=False)")]
    pub(crate) fn var(
        &self,
        py: Python<'_>,
        axis: Axis,
        dtype: Option<&Bound<'_, PyAny>>,
        out: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64,
        keepdims: bool,
    ) -> PyResult<Py<PyAny>> {
        match every_cell("var", &axis, NumpyArgs { dtype, out, keepdims })? {
            Over::EveryCell => self.whole()?.var(py, Axis::Cells, None, None, ddof, false),
            Over::EachColumn => {
                let ddof = non_negative("ddof", ddof)?;
                boxed(py, self.try_reduce_with(|s| s.var_ddof_f64(ddof))?)
            }
        }
    }
    /// Standard deviation, the square root of [`var`](Self::var) with the same `ddof`
    /// (pandas `df.std()`; `np.std(df)` asks for `ddof=0`).
    #[pyo3(signature = (axis = Axis::Index, dtype = None, out = None, ddof = 1, keepdims = false), text_signature = "($self, /, axis=0, dtype=None, out=None, ddof=1, keepdims=False)")]
    pub(crate) fn std(
        &self,
        py: Python<'_>,
        axis: Axis,
        dtype: Option<&Bound<'_, PyAny>>,
        out: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = crate::convert::extract_integer)] ddof: i64,
        keepdims: bool,
    ) -> PyResult<Py<PyAny>> {
        match every_cell("std", &axis, NumpyArgs { dtype, out, keepdims })? {
            Over::EveryCell => self.whole()?.std(py, Axis::Cells, None, None, ddof, false),
            Over::EachColumn => {
                let ddof = non_negative("ddof", ddof)?;
                boxed(py, self.try_reduce_with(|s| s.std_ddof_f64(ddof))?)
            }
        }
    }
    /// NaN-skipping median (pandas `df.median()`).
    #[pyo3(signature = (axis = Axis::Index), text_signature = "($self, /, axis=0)")]
    pub(crate) fn median(&self, py: Python<'_>, axis: Axis) -> PyResult<Py<PyAny>> {
        match every_cell("median", &axis, NumpyArgs::default())? {
            Over::EveryCell => self.whole()?.median(py),
            Over::EachColumn => boxed(py, self.try_reduce_with(|s| s.quantile_f64(0.5))?),
        }
    }
    /// Per-column `q`-quantile (pandas `df.quantile(q)`).
    #[pyo3(signature = (q = 0.5, axis = Axis::Index), text_signature = "($self, /, q=0.5, axis=0)")]
    pub(crate) fn quantile(&self, #[pyo3(from_py_with = crate::convert::extract_real)] q: f64, axis: Axis) -> PyResult<PySeries> {
        per_column("quantile", &axis)?;
        validate_quantile(q)?;
        self.try_reduce_with(|s| s.quantile_f64(q))
    }
    /// Minimum (pandas `df.min()`; numeric columns), in the columns' own dtype: an
    /// all-int frame stays int, exactly.
    #[pyo3(signature = (axis = Axis::Index, dtype = None, out = None, keepdims = false), text_signature = "($self, /, axis=0, dtype=None, out=None, keepdims=False)")]
    pub(crate) fn min(&self, py: Python<'_>, axis: Axis, dtype: Option<&Bound<'_, PyAny>>, out: Option<&Bound<'_, PyAny>>, keepdims: bool) -> PyResult<Py<PyAny>> {
        match every_cell("min", &axis, NumpyArgs { dtype, out, keepdims })? {
            Over::EveryCell => self.whole()?.min(py, Axis::Cells, None, None, false),
            Over::EachColumn => boxed(py, self.reduce_typed(|c| Ok((c.dtype(), c.extreme(false))))?),
        }
    }
    /// Maximum (pandas `df.max()`), typed like `min`.
    #[pyo3(signature = (axis = Axis::Index, dtype = None, out = None, keepdims = false), text_signature = "($self, /, axis=0, dtype=None, out=None, keepdims=False)")]
    pub(crate) fn max(&self, py: Python<'_>, axis: Axis, dtype: Option<&Bound<'_, PyAny>>, out: Option<&Bound<'_, PyAny>>, keepdims: bool) -> PyResult<Py<PyAny>> {
        match every_cell("max", &axis, NumpyArgs { dtype, out, keepdims })? {
            Over::EveryCell => self.whole()?.max(py, Axis::Cells, None, None, false),
            Over::EachColumn => boxed(py, self.reduce_typed(|c| Ok((c.dtype(), c.extreme(true))))?),
        }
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
    /// Truthiness `any` (pandas `df.any()`): a present, non-zero / True / non-empty
    /// cell counts.
    #[pyo3(signature = (axis = Axis::Index, out = None, keepdims = false), text_signature = "($self, /, axis=0, out=None, keepdims=False)")]
    pub(crate) fn any(&self, py: Python<'_>, axis: Axis, out: Option<&Bound<'_, PyAny>>, keepdims: bool) -> PyResult<Py<PyAny>> {
        match every_cell("any", &axis, NumpyArgs { dtype: None, out, keepdims })? {
            Over::EveryCell => np_bool(py, self.whole_truth(true)?),
            Over::EachColumn => boxed(py, Self::bool_reduce(&self.read()?, true)?),
        }
    }
    /// Truthiness `all` (pandas `df.all()`), NA-skipping.
    #[pyo3(signature = (axis = Axis::Index, out = None, keepdims = false), text_signature = "($self, /, axis=0, out=None, keepdims=False)")]
    pub(crate) fn all(&self, py: Python<'_>, axis: Axis, out: Option<&Bound<'_, PyAny>>, keepdims: bool) -> PyResult<Py<PyAny>> {
        match every_cell("all", &axis, NumpyArgs { dtype: None, out, keepdims })? {
            Over::EveryCell => np_bool(py, self.whole_truth(false)?),
            Over::EachColumn => boxed(py, Self::bool_reduce(&self.read()?, false)?),
        }
    }
    /// Per-column index label of the maximum (pandas `df.idxmax()`).
    #[pyo3(signature = (axis = Axis::Index), text_signature = "($self, /, axis=0)")]
    pub(crate) fn idxmax(&self, py: Python<'_>, axis: Axis) -> PyResult<Py<PyAny>> {
        per_column("idxmax", &axis)?;
        Self::idx_extreme(py, &self.read()?, true)
    }
    /// Per-column index label of the minimum (pandas `df.idxmin()`).
    #[pyo3(signature = (axis = Axis::Index), text_signature = "($self, /, axis=0)")]
    pub(crate) fn idxmin(&self, py: Python<'_>, axis: Axis) -> PyResult<Py<PyAny>> {
        per_column("idxmin", &axis)?;
        Self::idx_extreme(py, &self.read()?, false)
    }

    // --- the moment statistics (numeric and bool columns, pandas df.sem() etc.). ---

    /// Standard error of the mean (pandas `sem`).
    #[pyo3(signature = (axis = Axis::Index), text_signature = "($self, /, axis=0)")]
    pub(crate) fn sem(&self, py: Python<'_>, axis: Axis) -> PyResult<Py<PyAny>> {
        match every_cell("sem", &axis, NumpyArgs::default())? {
            Over::EveryCell => self.whole()?.sem(py),
            Over::EachColumn => boxed(py, self.reduce_cols("sem", moments::sem)?),
        }
    }
    /// Unbiased skewness (pandas `skew`).
    #[pyo3(signature = (axis = Axis::Index), text_signature = "($self, /, axis=0)")]
    pub(crate) fn skew(&self, py: Python<'_>, axis: Axis) -> PyResult<Py<PyAny>> {
        match every_cell("skew", &axis, NumpyArgs::default())? {
            Over::EveryCell => self.whole()?.skew(py),
            Over::EachColumn => boxed(py, self.reduce_cols("skew", moments::skew)?),
        }
    }
    /// Unbiased excess kurtosis (pandas `kurt`).
    #[pyo3(signature = (axis = Axis::Index), text_signature = "($self, /, axis=0)")]
    pub(crate) fn kurt(&self, py: Python<'_>, axis: Axis) -> PyResult<Py<PyAny>> {
        match every_cell("kurt", &axis, NumpyArgs::default())? {
            Over::EveryCell => self.whole()?.kurt(py),
            Over::EachColumn => boxed(py, self.reduce_cols("kurt", moments::kurt)?),
        }
    }

    /// Per-column summary statistics over the numeric columns (pandas `describe`):
    /// a frame indexed by `count / mean / std / min / 25% / 50% / 75% / max`.
    pub(crate) fn describe(&self) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        let df = view.as_ref();
        let mut names = Vec::new();
        let mut cols = Vec::new();
        for (position, (name, col)) in df.names().iter().zip(df.columns()).enumerate() {
            if col.dtype().is_numeric() {
                let s = PySeries {
                    inner: df.series_at(position),
                };
                names.push(name.clone());
                cols.push(s.describe()?.inner.into_data());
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

    /// Pairwise Pearson correlation matrix over the numeric columns (pandas
    /// `corr`): a square frame indexed and labelled by those column names.
    pub(crate) fn corr(&self) -> PyResult<PyDataFrame> {
        self.corr_cov("corr", moments::corr)
    }

    /// Pairwise sample covariance matrix over the numeric columns (pandas `cov`).
    pub(crate) fn cov(&self) -> PyResult<PyDataFrame> {
        self.corr_cov("cov", |x, y| moments::cov(x, y, 1))
    }
}

/// What a frame reduction defined over every cell reduces over ([`reduction::over`]).
fn every_cell(name: &str, axis: &Axis, numpy: NumpyArgs<'_, '_>) -> PyResult<Over> {
    reduction::over(Of::DataFrame { every_cell: true }, name, axis, numpy)
}

/// Check the axis of a frame reduction pandas defines per column only (`axis=None`
/// raises, as in pandas).
fn per_column(name: &str, axis: &Axis) -> PyResult<()> {
    reduction::over(Of::DataFrame { every_cell: false }, name, axis, NumpyArgs::default()).map(|_| ())
}

/// A per-column result as the Python object a reduction returns.
fn boxed(py: Python<'_>, series: PySeries) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, series)?.into_any())
}

impl PyDataFrame {
    /// Every cell of the columns a per-column reduction reads ([`frame::reduces`]:
    /// numeric and bool; text and datetime are skipped), column after column, as one
    /// Series in their supertype ([`Column::concat`]) — what `axis=None` reduces.
    fn whole(&self) -> PyResult<PySeries> {
        let view = self.read()?;
        let df = view.as_ref();
        let parts: Vec<&Column> = df.columns().iter().filter(|c| crate::frame::reduces(c)).collect();
        let data = Column::concat(&parts).map_err(pyerr)?;
        let index = Index::new(None, IndexKind::Range { start: 0, len: data.len() }).map_err(pyerr)?;
        Ok(PySeries { inner: Series::new(None, data, Arc::new(index)).map_err(pyerr)? })
    }

    /// Per-reducible-column (`frame::reduces`, like `reduce_cols`) typed reduce:
    /// `op` gives each column's `(contributed dtype, value)` and the result Series
    /// is assembled by the core [`Column::from_scalars`] — the supertype of the
    /// parts, each value converted losslessly (no float64 round trip).
    fn reduce_typed(&self, op: impl Fn(&Column) -> volas_core::Result<(DType, Scalar)>) -> PyResult<PySeries> {
        let view = self.read()?;
        let df = view.as_ref();
        let mut names = Vec::new();
        let mut parts = Vec::new();
        for (name, col) in df.names().iter().zip(df.columns()) {
            if crate::frame::reduces(col) {
                names.push(name.clone());
                parts.push(op(col).map_err(pyerr)?);
            }
        }
        let data = Column::from_scalars(&parts).map_err(pyerr)?;
        Ok(PySeries { inner: Series::new(None, data, Arc::new(Index::new(None, volas_core::IndexKind::Str(names.into())).map_err(pyerr)?)).map_err(pyerr)? })
    }


    /// Per-numeric-column reduce via a fallible Series-level float64 helper ->
    /// f64 Series keyed by column name (non-numeric columns are skipped).
    fn try_reduce_with(&self, op: impl Fn(&PySeries) -> PyResult<f64>) -> PyResult<PySeries> {
        let view = self.read()?;
        let df = view.as_ref();
        let mut names = Vec::new();
        let mut vals = Vec::new();
        for (position, (name, col)) in df.names().iter().zip(df.columns()).enumerate() {
            if crate::frame::reduces(col) {
                let s = PySeries {
                    inner: df.series_at(position),
                };
                names.push(name.clone());
                vals.push(op(&s)?);
            }
        }
        Ok(PySeries {
            inner: Series::new(None, Column::f64(vals), Arc::new(Index::new(None, volas_core::IndexKind::Str(names.into())).map_err(pyerr)?)).map_err(pyerr)?,
        })
    }

    fn whole_truth(&self, want_any: bool) -> PyResult<bool> {
        let view = self.read()?;
        let mut cols = view.columns().iter().filter(|c| crate::frame::reduces(c));
        Ok(if want_any {
            cols.any(|col| column_truth(col, true))
        } else {
            cols.all(|col| column_truth(col, false))
        })
    }

    /// Per-column truthiness any/all over the numeric / bool columns (a str /
    /// datetime column has no truth value, as `Series.any` raises for it), NA
    /// skipped — the same core truth owner as the Series surface.
    fn bool_reduce(df: &Fresh<'_>, want_any: bool) -> PyResult<PySeries> {
        let (mut names, mut vals) = (Vec::new(), Vec::new());
        for (name, c) in df.names().iter().zip(df.columns()) {
            if crate::frame::reduces(c) {
                names.push(name.clone());
                vals.push(column_truth(c, want_any));
            }
        }
        Ok(PySeries {
            inner: Series::new(None, Column::bool(vals), Arc::new(Index::new(None, volas_core::IndexKind::Str(names.into())).map_err(pyerr)?)).map_err(pyerr)?,
        })
    }

    /// Per-column index label of the extreme -> a Series of labels keyed by
    /// column name (the label dtype follows the index kind).
    fn idx_extreme(py: Python<'_>, df: &Fresh<'_>, want_max: bool) -> PyResult<Py<PyAny>> {
        let names: Vec<String> = df.names().to_vec();
        let mut positions = Vec::with_capacity(names.len());
        for col in df.columns() {
            positions.push(argext(col, want_max)?);
        }
        let index = df.index();
        // These are result values, not a new row axis: several columns may
        // choose the same label, and their extrema need not follow time order.
        let labels = match index.kind() {
            IndexKind::Range { start, .. } => Column::i64(positions.iter().map(|&i| start + i as i64).collect()),
            IndexKind::IntRange(_) => Column::i64(positions.iter().map(|&i| index.label_at(i).as_i64().unwrap()).collect()),
            IndexKind::Int64(v) => Column::i64(positions.iter().map(|&i| v[i]).collect()),
            IndexKind::Datetime(v, _) => Column::datetime(positions.iter().map(|&i| v[i]).collect()),
            IndexKind::Str(v) => Column::from_str_buffer(
                volas_core::StrBuffer::try_from_slices(positions.iter().map(|&i| v.get(i))).map_err(pyerr)?,
                volas_core::Validity::dense(),
            )
            .map_err(pyerr)?,
        };
        let s = PySeries {
            inner: Series::new(None, labels, Arc::new(Index::new(None, volas_core::IndexKind::Str(names.into())).map_err(pyerr)?)).map_err(pyerr)?,
        };
        Ok(Py::new(py, s)?.into_any())
    }
}
