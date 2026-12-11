//! `Series` import / export (NumPy, Arrow, DLPack, list / dict / items).


use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict, PyList, PyString, PyTuple};
use volas_core::{
    Series,
};

use crate::convert::{borrowed, label_to_py, scalar_to_py};
use crate::errors::pyerr;
use crate::export_plan::{Buffer as Planned, ExportPlan};
use crate::numpy_export::column_to_numpy_with;
use crate::series::PySeries;
use crate::series_support::indexes_equal;

#[pymethods]
impl PySeries {

    /// Export the values as a NumPy array. A floating array represents missing
    /// values as NaN. An object array preserves the NA singleton.
    /// A nullable integer or boolean column raises `TypeError` if both `dtype`
    /// and `na_value` are omitted. An inexact numeric cast raises `PrecisionLossError` (`ValueError`).
    #[pyo3(signature = (dtype = None, na_value = None))]
    pub(crate) fn to_numpy<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<&str>,
        na_value: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let dtype = dtype.map(|dt| PyString::new(py, dt).into_any());
        column_to_numpy_with(py, self.inner.data(), self.inner.name(), dtype.as_ref(), na_value.as_ref())
    }

    /// NumPy array protocol, so `np.isnan(series)` etc. work directly. Honors a
    /// requested `dtype` (casts).
    #[pyo3(signature = (dtype = None, copy = None))]
    pub(crate) fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<Py<PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let dtype = crate::numpy_export::array_dtype(py, dtype, copy)?;
        column_to_numpy_with(py, self.inner.data(), self.inner.name(), dtype.as_ref(), None)
    }

    /// Arrow PyCapsule schema protocol: a lone `arrow_schema` capsule (the column's
    /// dtype), so Arrow consumers can read the type without materialising the data.
    pub(crate) fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        crate::arrow::column_c_schema(py, self.inner.data())
    }

    /// Arrow PyCapsule array protocol — lets pyarrow / polars consume the series
    /// zero-copy (`pa.array(s)`, `pl.Series(s)`). Returns the `(schema, array)` capsule
    /// pair. A `requested_schema` capsule is honoured best-effort: one the values can be
    /// represented in (any numeric type for a number column, any string encoding for
    /// `str`, any timestamp for datetime, a dictionary of those) gets the native dtype,
    /// which the consumer casts; an incompatible one raises `DTypeError` (a `TypeError`).
    #[pyo3(signature = (requested_schema = None))]
    pub(crate) fn __arrow_c_array__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        crate::arrow::column_c_array(py, self.inner.data(), requested_schema.as_ref())
    }

    /// Build a Series from any object implementing the Arrow array protocol
    /// (`__arrow_c_array__`) — a pyarrow `Array`, a polars `Series`, … — matching buffers borrowed by default. Arrow data is immutable.
    /// `copy=False` borrows matching buffers; `copy=True` takes an owned snapshot; the producer and every alias must never write
    /// borrowed memory again while imported objects or views survive. The result carries a fresh `RangeIndex`; `name` labels it.
    /// An import that would materialize more than `max_bytes` (at most the host's physical memory, the default) raises `ValueError`.
    /// By default (`nan_to_na=None` or `False`), valid floating-point `NaN` is preserved as a value distinct from `volas.NA`; pass `nan_to_na=True` to convert valid `NaN` to `volas.NA`.
    #[staticmethod]
    #[pyo3(signature = (data, name = None, *, copy = volas_arrow::DEFAULT_IMPORT_COPY, max_bytes = None, nan_to_na = None), text_signature = "(data, name=None, *, copy=False, max_bytes=None, nan_to_na=None)")]
    pub(crate) fn from_arrow(data: &Bound<'_, PyAny>, name: Option<String>, copy: bool, max_bytes: Option<crate::arrow::MaxBytes>, nan_to_na: Option<bool>) -> PyResult<PySeries> {
        let col = crate::arrow::column_from_arrow_obj(data, volas_arrow::ImportOptions { copy, max_bytes: max_bytes.map(|m| m.0), nan_to_na: crate::reduction::nan_mode(nan_to_na).unwrap_or(volas_core::FloatNaNMode::Preserve) })?;
        Ok(PySeries { inner: Series::from_column(name, col).map_err(pyerr)? })
    }

    /// Convert to a `pandas.Series`, keeping the name and the index in its own zone.
    /// The default `'numpy_nullable'` and the `'pyarrow'` backend preserve exact
    /// integers and distinguish NA from valid floating-point NaN.
    /// `'numpy'` writes both floating-point states as NaN and promotes integers
    /// with NA to float64, raising `PrecisionLossError` (`ValueError`) for a present
    /// integer that float64 cannot represent exactly (every integer within ±2⁵³ is
    /// exact; outside, values like `2**60` are accepted while `2**53 + 1` raises).
    #[pyo3(signature = (dtype_backend = "numpy_nullable"))]
    pub(crate) fn to_pandas<'py>(&self, py: Python<'py>, dtype_backend: &str) -> PyResult<Bound<'py, PyAny>> {
        crate::pandas_export::series_to_pandas(py, &self.inner, dtype_backend)
    }

    /// Export as a `pyarrow.Array` (zero-copy where dtypes match; requires pyarrow).
    pub(crate) fn to_arrow<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        py.import("pyarrow")?.call_method1("array", (slf,))
    }

    /// DLPack export (`np.from_dlpack(s)`, `torch.from_dlpack(s)`): borrow a dense numeric
    /// / bool column. A consumer that negotiates DLPack ≥ 1.0 via `max_version` gets a
    /// **read-only** view; an older consumer gets an independent **copy** (it has no
    /// read-only flag, so a shared borrow could bypass copy-on-write). `copy=True` forces a
    /// writable copy. A non-CPU `dl_device` or a `stream` is refused with `BufferError`, as
    /// is any column with `NA` missing values (dense float columns with valid `NaN` are
    /// allowed) or a str / datetime column.
    #[pyo3(signature = (stream = None, max_version = None, dl_device = None, copy = None))]
    pub(crate) fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<Py<PyAny>>,
        #[pyo3(from_py_with = crate::convert::extract_optional_i32_pair)] max_version: Option<(i32, i32)>,
        #[pyo3(from_py_with = crate::convert::extract_optional_i32_pair)] dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        crate::dlpack::column_to_dlpack(
            py,
            self.inner.data(),
            max_version,
            dl_device,
            copy,
            stream.is_some(),
        )
    }

    /// DLPack device: always CPU (`kDLCPU`, device 0).
    pub(crate) fn __dlpack_device__(&self) -> (i32, i32) {
        crate::dlpack::DEVICE_CPU
    }

    /// `{label: value}` (pandas `to_dict`); a missing value is `volas.NA`.
    pub(crate) fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let n = self.inner.len();
        let mut build = self.dict_plan(py)?.admit("dict cells")?;
        let d = build.dict(py, n)?;
        build.boxes(&[Planned::Objects(n), Planned::Objects(n)], n, |i| {
            d.set_item(label_to_py(py, self.inner.index(), i)?, scalar_to_py(py, self.inner.data(), i)?)
        })?;
        build.finish()?;
        Ok(d)
    }

    /// `[(label, value), ...]` (pandas `items()`, materialised).
    pub(crate) fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let n = self.inner.len();
        let mut build = self.items_plan(py)?.admit("item cells")?;
        let list = build.list(py, n)?;
        build.boxes(&[Planned::Objects(n), Planned::Objects(n), Planned::Pairs(n)], n, |i| {
            list.set_item(i, (label_to_py(py, self.inner.index(), i)?, scalar_to_py(py, self.inner.data(), i)?))
        })?;
        build.finish()?;
        Ok(list)
    }

    /// Return the values in order as a Python list. Index labels are omitted.
    pub(crate) fn to_list<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let n = self.inner.len();
        let mut build = self.list_plan(py)?.admit("list cells")?;
        let list = build.list(py, n)?;
        build.boxes(&[Planned::Objects(n)], n, |i| list.set_item(i, scalar_to_py(py, self.inner.data(), i)?))?;
        build.finish()?;
        Ok(list)
    }

    /// Export values and their independent missing-value mask.
    pub(crate) fn to_masked_array<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::numpy_export::to_masked(py, std::slice::from_ref(self.inner.data()), self.inner.len(), false)
    }

    /// The bytes the export named `export` admits before its first buffer
    /// exists: its plan's peak, `na_value` as the export takes it (`dtype`
    /// for `"to_numpy_dtype"`, which needs it). One of [`_export_catalog`]; a
    /// plan raises what its export raises. Exposed so the test suite can
    /// measure each plan against the real export's peak.
    #[pyo3(signature = (export, na_value = None, dtype = None))]
    pub(crate) fn _export_plan<'py>(
        &self,
        py: Python<'py>,
        export: &str,
        na_value: Option<Bound<'py, PyAny>>,
        dtype: Option<&str>,
    ) -> PyResult<u128> {
        use crate::export_plan::{Catalog, SeriesExport};
        let col = self.inner.data();
        let export = SeriesExport::requested(export, na_value.is_some(), dtype.is_some())?;
        let plan = match export {
            SeriesExport::List => self.list_plan(py)?,
            SeriesExport::Items => self.items_plan(py)?,
            SeriesExport::Dict => self.dict_plan(py)?,
            SeriesExport::Numpy => crate::numpy_export::default_plan(py, col, na_value.as_ref())?,
            SeriesExport::NumpyObject | SeriesExport::NumpyDtype => {
                let dtype = PyString::new(py, dtype.unwrap_or("object")).into_any();
                let names = crate::numpy_export::ColumnNames::Single(self.inner.name());
                let explicit = crate::numpy_export::explicit_export(py, std::slice::from_ref(col), names, col.len(), &dtype, na_value.as_ref(), false)?;
                return explicit.peak(std::slice::from_ref(col), names);
            }
            SeriesExport::Index => crate::convert::index_plan(py, self.inner.index())?,
            SeriesExport::Masked => crate::numpy_export::masked_plan(py, std::slice::from_ref(col), col.len(), false)?,
            SeriesExport::Pandas | SeriesExport::PandasNumpy | SeriesExport::PandasArrow => {
                let backend = match export {
                    SeriesExport::PandasNumpy => crate::pandas_export::PandasBackend::Numpy,
                    SeriesExport::PandasArrow => crate::pandas_export::PandasBackend::PyArrow,
                    _ => crate::pandas_export::PandasBackend::NumpyNullable,
                };
                crate::pandas_export::series_plan(py, &self.inner, backend)?
            }
        };
        Ok(plan.peak())
    }

    /// The exports [`_export_plan`] names.
    #[staticmethod]
    pub(crate) fn _export_catalog() -> Vec<&'static str> {
        use crate::export_plan::{Catalog, SeriesExport};
        SeriesExport::names()
    }

    /// Same labels, dtype and values (NaN equals NaN); names and display zones
    /// are ignored. Naive / aware datetime indexes cannot be compared.
    pub(crate) fn equals(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Some(other) = borrowed::<PySeries>(other)? else { return Ok(false) };
        Ok(indexes_equal(self.inner.index(), other.inner.index())?
            && self.inner.data().dtype() == other.inner.data().dtype()
            && self.inner.data().equals(other.inner.data()))
    }
}

impl PySeries {
    /// [`to_list`](Self::to_list)'s buffers: the list's pointer per cell, then
    /// the cell objects.
    fn list_plan(&self, py: Python<'_>) -> PyResult<ExportPlan> {
        let n = self.inner.len();
        let mut plan = ExportPlan::new(n);
        plan.hold(Planned::Pointers(n));
        plan.priced(Planned::Objects(n), crate::pyheap::cell_objects(py, self.inner.data())?);
        Ok(plan)
    }

    /// [`items`](Self::items)'s buffers: the list, the labels, the values and a
    /// `(label, value)` tuple per row.
    fn items_plan(&self, py: Python<'_>) -> PyResult<ExportPlan> {
        let n = self.inner.len();
        let mut plan = ExportPlan::new(n);
        plan.hold(Planned::Pointers(n));
        self.labelled_objects(py, &mut plan)?;
        plan.priced(Planned::Pairs(n), crate::pyheap::tuple_pairs(py, n)?);
        Ok(plan)
    }

    /// [`to_dict`](Self::to_dict)'s buffers: the dict's tables, then the
    /// labels and the values its entries hold.
    fn dict_plan(&self, py: Python<'_>) -> PyResult<ExportPlan> {
        let n = self.inner.len();
        let mut plan = ExportPlan::new(n);
        let unicode = matches!(self.inner.index().kind(), volas_core::IndexKind::Str(_));
        plan.priced(Planned::Tables(n), crate::pyheap::dict_peak(py, n, 0, unicode)?);
        self.labelled_objects(py, &mut plan)?;
        Ok(plan)
    }

    /// List every label's object, then every cell's.
    fn labelled_objects(&self, py: Python<'_>, plan: &mut ExportPlan) -> PyResult<()> {
        let n = self.inner.len();
        plan.priced(Planned::Objects(n), crate::pyheap::label_objects(py, self.inner.index())?);
        plan.priced(Planned::Objects(n), crate::pyheap::cell_objects(py, self.inner.data())?);
        Ok(())
    }
}
