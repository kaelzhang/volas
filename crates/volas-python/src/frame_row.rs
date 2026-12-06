//! `volas.Row` — a single DataFrame row (the result of `df.iloc[i]` /
//! `df.loc[label]`), a faithful 1-row frame carrying its typed cells + index label.

use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use volas_core::DataFrame;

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
    /// a numeric/bool row with every integer in the float64-exact range.
    /// Read large integers, strings and datetimes via ``to_dict()`` or ``row[col]``.
    ///
    /// Returns:
    ///     numpy.ndarray
    pub(crate) fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let mut data = Vec::with_capacity(self.inner.width());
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
            data.push(if col.is_valid(0) { col.get_f64(0) } else { f64::NAN });
        }
        crate::numpy_array::from_vec(py, data)
    }

    /// The row as a typed `{column: value}` dict (pandas `Series.to_dict`).
    pub(crate) fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let mut total_bytes = volas_core::sum_column_bytes(self.inner.columns(), |col| match col.view() {
            volas_core::ColumnView::Str(v, val) if val.is_valid(0) => v.get(0).len() as u128,
            _ => 0,
        });
        let entry_overhead = (std::mem::size_of::<usize>() * 4) as u128;
        for name in self.inner.names() {
            total_bytes = total_bytes
                .saturating_add(name.len() as u128)
                .saturating_add(entry_overhead);
        }
        volas_core::admit_bytes(self.inner.width(), total_bytes, "row dict bytes").map_err(pyerr)?;
        let d = PyDict::new(py);
        for (name, col) in self.inner.names().iter().zip(self.inner.columns()) {
            d.set_item(name, scalar_to_py(py, col, 0)?)?;
        }
        Ok(d)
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

fn mapping_view(slf: &Bound<'_, PyRow>, class: &str) -> PyResult<Py<PyAny>> {
    let abc = slf.py().import("collections.abc")?;
    Ok(abc.getattr(class)?.call1((slf,))?.unbind())
}
