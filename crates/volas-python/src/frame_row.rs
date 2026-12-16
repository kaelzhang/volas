//! `volas.Row` — a single DataFrame row (the result of `df.iloc[i]` /
//! `df.loc[label]`), a faithful 1-row frame carrying its typed cells + index label.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};
use volas_core::{DataFrame, MemoryBudget};

use crate::convert::{borrowed, label_to_py, np_scalar_to_py, scalar_to_py};
use crate::export_plan::{Buffer, Catalog, ExportPlan, RowExport};
use crate::format::render_row;
use crate::frame::PyDataFrame;

/// A single DataFrame row (the result of `df.iloc[i]` / `df.loc[label]`): a
/// faithful 1-row frame carrying its index label and every column's *typed*
/// value (no lossy f64 coercion, no flag pair to remember the index kind).
#[pyclass(name = "Row", module = "volas_rs")]
pub struct PyRow {
    pub(crate) inner: DataFrame,
}

impl PyRow {
    /// Construct a `Row` from a single-row frame, validating its column schema
    /// through the same owner as [`PyDataFrame`].
    pub(crate) fn from_frame(inner: DataFrame) -> PyResult<Self> {
        volas_directive::live::namespace::validate_column_names(
            inner.names().iter().map(|n| (n.as_str(), volas_directive::live::namespace::ColumnRole::Data)),
        ).map_err(crate::errors::pyerr)?;
        Ok(PyRow { inner })
    }
}

#[pymethods]
impl PyRow {
    /// The row's index label.
    #[getter]
    pub(crate) fn name(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        label_to_py(py, self.inner.index(), 0)
    }

    /// A single value by column name (``row[col]``).
    ///
    /// Returns:
    ///     the typed scalar at that column.
    pub(crate) fn __getitem__(&self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> {
        let pos = PyDataFrame::column_position(&self.inner, key)?;
        np_scalar_to_py(py, &self.inner.columns()[pos], 0)
    }

    fn __len__(&self) -> usize {
        self.inner.width()
    }

    fn __contains__(&self, key: &Bound<'_, PyAny>) -> bool {
        key.extract::<&str>().is_ok_and(|name| PyDataFrame::column_position(&self.inner, name).is_ok())
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(PyList::new(py, self.inner.names())?.try_iter()?.into_any().unbind())
    }

    fn keys(slf: Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        mapping_view(&slf, "KeysView")
    }

    fn values(slf: Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        mapping_view(&slf, "ValuesView")
    }

    fn items(slf: Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        mapping_view(&slf, "ItemsView")
    }

    #[pyo3(signature = (key, default = None, /))]
    fn get<'py>(&self, key: &Bound<'py, PyAny>, default: Option<&Bound<'py, PyAny>>) -> PyResult<Py<PyAny>> {
        if let Ok(name) = key.extract::<&str>() {
            if let Ok(pos) = PyDataFrame::column_position(&self.inner, name) {
                return np_scalar_to_py(key.py(), &self.inner.columns()[pos], 0);
            }
        }
        Ok(default.map_or_else(|| key.py().None(), |value| value.clone().unbind()))
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let py = other.py();
        if let Some(other) = borrowed::<PyRow>(other)? {
            return self.to_dict(py)?.eq(other.to_dict(py)?);
        }
        let mapping = collections_abc(py)?.getattr("Mapping")?;
        if other.is_instance(&mapping)? {
            return self.to_dict(py)?.eq(py.get_type::<PyDict>().call1((other,))?);
        }
        Ok(false)
    }

    /// Export one NumPy value per column, preserving the column order.
    #[pyo3(signature = (dtype = None, na_value = None))]
    pub(crate) fn to_numpy<'py>(
        &self, py: Python<'py>, dtype: Option<Bound<'py, PyAny>>, na_value: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.export_numpy(py, dtype.as_ref(), na_value.as_ref())
    }

    #[pyo3(signature = (dtype = None, copy = None))]
    pub(crate) fn __array__<'py>(
        &self, py: Python<'py>, dtype: Option<Py<PyAny>>, copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let dtype = crate::numpy_export::array_dtype(py, dtype, copy)?;
        self.export_numpy(py, dtype.as_ref(), None)
    }

    /// The row as a typed `{column: value}` dict (pandas `Series.to_dict`): the
    /// dict, each column name and each value boxed, admitted together before
    /// the dict exists.
    pub(crate) fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.export_dict(py, &MemoryBudget::host_default())
    }

    /// The bytes the export named `kind` (one of [`_export_catalog`]:
    /// `to_numpy`, `to_dict`) admits before its first buffer exists: its plan's
    /// peak. Exposed so the test suite can measure each plan against the real
    /// export's peak.
    #[pyo3(signature = (kind, na_value = None, dtype = None))]
    pub(crate) fn _export_plan<'py>(
        &self, py: Python<'py>, kind: &str, na_value: Option<Bound<'py, PyAny>>, dtype: Option<Bound<'py, PyAny>>,
    ) -> PyResult<u128> {
        let cols = self.inner.columns();
        let peak = match RowExport::requested(kind, na_value.is_some(), dtype.is_some())? {
            RowExport::Numpy => crate::numpy_export::matrix_plan(py, cols, 1, na_value.as_ref())?.peak(),
            RowExport::NumpyObject | RowExport::NumpyDtype => {
                let dtype = dtype.unwrap_or_else(|| PyString::new(py, "object").into_any());
                let names = crate::numpy_export::ColumnNames::Frame(self.inner.names());
                crate::numpy_export::explicit_export(py, cols, names, 1, &dtype, na_value.as_ref(), true)?.peak(cols, names)?
            }
            RowExport::Dict => self.dict_plan(py)?.peak(),
        };
        Ok(peak)
    }

    /// The exports [`_export_plan`] names.
    #[staticmethod]
    pub(crate) fn _export_catalog() -> Vec<&'static str> {
        RowExport::names()
    }

    /// Vertical repr — `column   value` lines plus a `Name: <row label>` footer.
    /// No `dtype:` is printed: a Row is a typed record, not a Series, and has no
    /// single dtype (pandas prints `dtype: object` only because its row IS an
    /// object Series). `str` and `repr` are identical.
    pub(crate) fn __repr__(&self) -> PyResult<String> {
        render_row(&self.inner, true)
    }

    pub(crate) fn __str__(&self) -> PyResult<String> {
        self.__repr__()
    }

    /// Render the row as text without the `Name` footer (pandas
    /// `Series.to_string`).
    // Pandas-parity method name, exposed to Python; not a Rust `Display` impl.
    #[allow(clippy::inherent_to_string)]
    pub(crate) fn to_string(&self) -> PyResult<String> {
        render_row(&self.inner, false)
    }
}

impl PyRow {
    fn export_dict<'py>(&self, py: Python<'py>, budget: &MemoryBudget) -> PyResult<Bound<'py, PyDict>> {
        let width = self.inner.width();
        let mut build = self.dict_plan(py)?.admit_in("row dict cells", budget)?;
        let d = build.dict(py, width)?;
        let (names, cols) = (self.inner.names(), self.inner.columns());
        build.boxes(&[Buffer::Objects(width), Buffer::Objects(width)], width, |j| {
            d.set_item(crate::pyheap::text_object(py, &names[j])?, scalar_to_py(py, &cols[j], 0)?)
        })?;
        build.finish()?;
        Ok(d)
    }

    fn export_numpy<'py>(
        &self, py: Python<'py>, dtype: Option<&Bound<'py, PyAny>>, fill: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let cols = self.inner.columns();
        let matrix = match dtype {
            Some(dtype) => crate::numpy_export::columns_to_numpy_with(
                py,
                cols,
                crate::numpy_export::ColumnNames::Frame(self.inner.names()),
                1,
                dtype,
                fill,
                true,
            )?,
            None => crate::numpy_export::matrix_to_numpy(py, cols, 1, fill, &volas_core::MemoryBudget::host_default())?,
        };
        matrix.get_item(0)
    }

    /// [`to_dict`](Self::to_dict)'s buffers: the dict's tables for a str key
    /// per column, then the boxed column names and the boxed values.
    fn dict_plan(&self, py: Python<'_>) -> PyResult<ExportPlan> {
        let width = self.inner.width();
        let mut plan = ExportPlan::new(width);
        plan.priced(Buffer::Tables(width), crate::pyheap::dict_peak(py, width, 0, true)?);
        plan.priced(Buffer::Objects(width), crate::pyheap::name_objects(py, self.inner.names())?);
        let values = self.inner.columns().iter().map(|col| crate::pyheap::cell_objects(py, col)).sum::<PyResult<u128>>()?;
        plan.priced(Buffer::Objects(width), values);
        Ok(plan)
    }
}

static COLLECTIONS_ABC: pyo3::sync::PyOnceLock<Py<pyo3::types::PyModule>> = pyo3::sync::PyOnceLock::new();

fn collections_abc<'py>(py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyModule>> {
    let module = COLLECTIONS_ABC.get_or_try_init(py, || Ok::<_, PyErr>(py.import("collections.abc")?.unbind()))?;
    Ok(module.bind(py).clone())
}

#[cfg(test)]
#[test]
fn a_wide_row_with_short_names_fits_as_numbers_but_exceeds_the_dict_budget() {
    use numpy::PyArrayMethods;
    use pyo3::exceptions::PyMemoryError;
    use volas_core::Column;

    crate::entry_budget::initialize();
    Python::attach(|py| {
        let page_size: usize = py.import("mmap").unwrap().getattr("PAGESIZE").unwrap().extract().unwrap();
        let cap = 64 * page_size;
        let width = cap / 64;
        let names = (0..width).map(|j| format!("c{j}")).collect();
        let columns = (0..width).map(|j| Column::f64(vec![j as f64 + 0.5])).collect();
        let row = PyRow::from_frame(DataFrame::new(names, columns, None).unwrap()).unwrap();
        let host = MemoryBudget::host_default();
        let budget = host.workspace("row export").sub_budget(width, host.remaining() - cap as u128).unwrap();
        assert_eq!(budget.remaining(), cap as u128);
        assert_eq!(row._export_plan(py, "to_numpy", None, None).unwrap(), 8 * width as u128);
        let matrix = crate::numpy_export::matrix_to_numpy(py, row.inner.columns(), 1, None, &budget).unwrap();
        let matrix = matrix.cast::<numpy::PyArray2<f64>>().unwrap().readonly();
        let values = matrix.as_slice().unwrap();
        assert_eq!(values.len(), width);
        assert!(values.iter().enumerate().all(|(j, &value)| value == j as f64 + 0.5));
        assert!(row._export_plan(py, "to_dict", None, None).unwrap() > cap as u128);
        let error = row.export_dict(py, &budget).unwrap_err();
        assert!(error.is_instance_of::<PyMemoryError>(py));
        assert!(error.to_string().contains("physical memory"), "{error}");
    });
}

fn mapping_view(slf: &Bound<'_, PyRow>, class: &str) -> PyResult<Py<PyAny>> {
    let abc = collections_abc(slf.py())?;
    Ok(abc.getattr(class)?.call1((slf,))?.unbind())
}
