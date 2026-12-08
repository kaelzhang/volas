//! `volas.Row` — a single DataFrame row (the result of `df.iloc[i]` /
//! `df.loc[label]`), a faithful 1-row frame carrying its typed cells + index label.

use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use volas_core::DataFrame;

use crate::export_plan::{Buffer, Catalog, ExportPlan, RowExport};
use crate::format::render_row;
#[allow(unused_imports)]
use crate::*;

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
        PyDataFrame::validate_schema(&inner)?;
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
        let mapping = py.import("collections.abc")?.getattr("Mapping")?;
        if other.is_instance(&mapping)? {
            return self.to_dict(py)?.eq(py.get_type::<PyDict>().call1((other,))?);
        }
        Ok(false)
    }

    /// The row's values as a 1-D ``(n_columns,)`` float64 NumPy array. Only valid for
    /// a numeric/bool row with every integer in the float64-exact range, which is
    /// checked before the array is allocated.
    /// Read large integers, strings and datetimes via ``to_dict()`` or ``row[col]``.
    ///
    /// Returns:
    ///     numpy.ndarray
    pub(crate) fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        for (name, col) in self.inner.names().iter().zip(self.inner.columns()) {
            let problem = if col.require_numeric().is_err() {
                Some(format!("has dtype {}", col.dtype()))
            } else if col.check_f64_export(0..1, name).is_err() {
                let value = col.as_i64().expect("only int64 is checked for float64 exactness")[0];
                Some(format!("contains int64 {value} outside the float64-exact range"))
            } else {
                None
            };
            if let Some(problem) = problem {
                return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "cannot export Row column {name:?} as float64: it {problem}. Read typed values with row.to_dict() or row[{name:?}]."
                )));
            }
        }
        let width = self.inner.width();
        let mut build = self.numpy_plan().admit("row array cells")?;
        let values = || -> PyResult<Vec<f64>> {
            Ok(self.inner.columns().iter().map(|col| if col.is_valid(0) { col.get_f64(0) } else { f64::NAN }).collect())
        };
        let out = build.values(py, values, width)?;
        build.finish()?;
        Ok(out.cast_into::<PyArray1<f64>>()?)
    }

    /// The row as a typed `{column: value}` dict (pandas `Series.to_dict`): the
    /// dict, each column name and each value boxed, admitted together before
    /// the dict exists.
    pub(crate) fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let width = self.inner.width();
        let mut build = self.dict_plan(py)?.admit("row dict cells")?;
        let d = build.dict(py, width)?;
        let (names, cols) = (self.inner.names(), self.inner.columns());
        build.boxes(&[Buffer::Objects(width), Buffer::Objects(width)], width, |j| {
            d.set_item(crate::pyheap::text_object(py, &names[j])?, scalar_to_py(py, &cols[j], 0)?)
        })?;
        build.finish()?;
        Ok(d)
    }

    /// The bytes the export named `kind` (one of [`_export_catalog`]:
    /// `to_numpy`, `to_dict`) admits before its first buffer exists: its plan's
    /// peak. Exposed so the test suite can measure each plan against the real
    /// export's peak.
    pub(crate) fn _export_plan(&self, py: Python<'_>, kind: &str) -> PyResult<u128> {
        let plan = match RowExport::named(kind, false)? {
            RowExport::Numpy => self.numpy_plan(),
            RowExport::Dict => self.dict_plan(py)?,
        };
        Ok(plan.peak())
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
    /// [`to_numpy`](Self::to_numpy)'s buffer: a float64 per column.
    fn numpy_plan(&self) -> ExportPlan {
        let width = self.inner.width();
        let mut plan = ExportPlan::new(width);
        plan.hold(Buffer::Values { cells: width, itemsize: size_of::<f64>() });
        plan
    }

    /// [`to_dict`](Self::to_dict)'s buffers: the dict's tables for a str key
    /// per column, then the boxed column names and the boxed values.
    fn dict_plan(&self, py: Python<'_>) -> PyResult<ExportPlan> {
        let width = self.inner.width();
        let mut plan = ExportPlan::new(width);
        plan.priced(Buffer::Tables(width), crate::pyheap::dict_peak(py, width, 0, true)?);
        plan.priced(Buffer::Objects(width), crate::pyheap::name_objects(py, self.inner.names())?);
        let values = self.inner.columns().iter().map(|col| crate::pyheap::cell_objects(py, col, false)).sum::<PyResult<u128>>()?;
        plan.priced(Buffer::Objects(width), values);
        Ok(plan)
    }
}

fn mapping_view(slf: &Bound<'_, PyRow>, class: &str) -> PyResult<Py<PyAny>> {
    let abc = slf.py().import("collections.abc")?;
    Ok(abc.getattr(class)?.call1((slf,))?.unbind())
}
