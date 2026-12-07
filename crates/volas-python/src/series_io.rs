//! `Series` import / export (NumPy, Arrow, DLPack, list / dict / items).


use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict, PyList, PyString, PyTuple};
use volas_core::{
    Series,
};

#[allow(unused_imports)]
use crate::*;

#[pymethods]
impl PySeries {

    /// The values as a typed NumPy array; `dtype` casts (e.g. `'float32'`). Tracks
    /// `pandas.Series.to_numpy`: an integer `dtype` over missing values **raises** (an
    /// NA has no integer representation) unless `na_value` is given, in which case each
    /// missing cell is filled with it. When missing integers require default float64
    /// export, a present integer outside ±2⁵³ raises `TypeError` naming the column.
    /// Use `dtype='object'` for exact values and missing cells, or `dtype='int64'`
    /// with an integer fill. An explicit float dtype allows rounding.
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
    /// which the consumer casts; an incompatible one raises `ValueError`.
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
    #[staticmethod]
    #[pyo3(signature = (data, name = None, *, copy = volas_arrow::DEFAULT_IMPORT_COPY, max_bytes = None), text_signature = "(data, name=None, *, copy=False, max_bytes=None)")]
    pub(crate) fn from_arrow(data: &Bound<'_, PyAny>, name: Option<String>, copy: bool, max_bytes: Option<crate::arrow::MaxBytes>) -> PyResult<PySeries> {
        let col = crate::arrow::column_from_arrow_obj(data, volas_arrow::ImportOptions { copy, max_bytes: max_bytes.map(|m| m.0) })?;
        Ok(PySeries { inner: Series::from_column(name, col).map_err(pyerr)? })
    }

    /// Convert to a `pandas.Series` — the single-column form of
    /// `DataFrame.to_pandas`, with the same `dtype_backend` (`'numpy'` /
    /// `'numpy_nullable'`): the values as that method exports a column, the index in
    /// its own zone and the name carried. pandas is imported lazily, here only.
    /// The `'numpy'` backend promotes integers with missing values to float64
    /// and raises `TypeError` for a present integer outside ±2⁵³. Use
    /// `dtype_backend='numpy_nullable'` for exact integers and missing values.
    #[pyo3(signature = (dtype_backend = "numpy"))]
    pub(crate) fn to_pandas<'py>(&self, py: Python<'py>, dtype_backend: &str) -> PyResult<Bound<'py, PyAny>> {
        let nullable = crate::pandas::nullable_backend(dtype_backend)?;
        crate::pandas::admit_series_to_pandas(&self.inner, nullable)?;
        let pd = py.import("pandas")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("index", crate::pandas::index_to_pandas(py, &pd, self.inner.index())?)?;
        kwargs.set_item("name", self.inner.name())?;
        let values = crate::pandas::column_to_pandas(py, &pd, self.inner.data(), self.inner.name(), nullable)?;
        pd.call_method("Series", (values,), Some(&kwargs))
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
    /// is a missing value in an int/bool column or a str / datetime column.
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
        // A dict entry is a hash, a key and a value pointer, kept at most two
        // thirds full, beside one sparse index slot.
        self.admit_labelled_objects(DICT_ENTRY, "dict cells")?;
        let d = PyDict::new(py);
        for i in 0..self.inner.len() {
            d.set_item(
                label_to_py(py, self.inner.index(), i)?,
                scalar_to_py(py, self.inner.data(), i)?,
            )?;
        }
        Ok(d)
    }

    /// `[(label, value), ...]` (pandas `items()`, materialised).
    pub(crate) fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        // A `(label, value)` tuple object, its pair in the vector and the list slot.
        self.admit_labelled_objects(TUPLE_PAIR + 2 * size_of::<usize>() as u128 + size_of::<usize>() as u128, "item cells")?;
        let pairs: Vec<(Py<PyAny>, Py<PyAny>)> = (0..self.inner.len())
            .map(|i| {
                Ok((
                    label_to_py(py, self.inner.index(), i)?,
                    scalar_to_py(py, self.inner.data(), i)?,
                ))
            })
            .collect::<PyResult<_>>()?;
        PyList::new(py, pairs)
    }

    pub(crate) fn to_list<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        // The cell objects, the item vector and the list.
        admit_cell_objects(self.inner.data(), 2, "list cells")?;
        let items: Vec<Py<PyAny>> = (0..self.inner.len())
            .map(|i| scalar_to_py(py, self.inner.data(), i))
            .collect::<PyResult<_>>()?;
        PyList::new(py, items)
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

/// The bytes of one dict entry (see `to_dict`).
const DICT_ENTRY: u128 = 3 * 8 * 3 / 2 + 8;
/// The bytes of one two-item tuple object.
const TUPLE_PAIR: u128 = 56;

impl PySeries {
    /// Admit boxing every label and cell beside `per_row` container bytes.
    fn admit_labelled_objects(&self, per_row: u128, role: &str) -> PyResult<()> {
        let n = self.inner.len();
        let containers = (n as u128).saturating_mul(per_row);
        let labels = label_object_bytes(self.inner.index());
        let extra = containers.saturating_add(labels);
        admit_cell_objects_with(self.inner.data(), extra, role)
    }
}
