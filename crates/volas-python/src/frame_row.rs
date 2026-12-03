//! `volas.Row` — a single DataFrame row (the result of `df.iloc[i]` /
//! `df.loc[label]`), a faithful 1-row frame carrying its typed cells + index label.

use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;
use pyo3::types::PyDict;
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

    /// The row's values as a 1-D ``(n_columns,)`` float64 NumPy array. Only valid for
    /// a numeric/bool row with every integer in the float64-exact range.
    /// Read large integers, strings and datetimes via ``to_dict()`` or ``row[col]``.
    ///
    /// Returns:
    ///     numpy.ndarray
    pub(crate) fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        for c in self.inner.columns() {
            c.require_numeric().map_err(pyerr)?;
        }
        // a Row is a single 1-D record -> shape (n,), like pandas
        // df.iloc[0].to_numpy() (was a 2-D (1, n) frame export).
        let (data, _h, _w) = self.inner.to_row_major_f64().map_err(pyerr)?;
        Ok(data.into_pyarray(py))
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
