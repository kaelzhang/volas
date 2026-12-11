//! Read and write Series selections using the shared row-axis resolvers.

use pyo3::prelude::*;

use crate::array_like::DeferredError;
use crate::cell_scalar::scalar_to_column;
use crate::convert::{norm_idx, np_scalar_to_py, Position};
use crate::errors::pyerr;
use crate::frame_index::{
    iloc_positions, iloc_row_axis, loc_positions, loc_row_axis, resolve_assignment,
    scalar_label_position, Labels, RowAxis,
};
use crate::series::PySeries;

fn read_rows(py: Python<'_>, series: &PySeries, rows: RowAxis) -> PyResult<Py<PyAny>> {
    match rows {
        RowAxis::One(pos) => np_scalar_to_py(py, series.inner.data(), pos),
        RowAxis::Rows(rows) => Ok(Py::new(py, series.reindexed(&rows.positions()?)?)?.into_any()),
    }
}

fn write_rows<'py>(
    parent: &Py<PySeries>,
    value: &Bound<'py, PyAny>,
    select: impl FnOnce(&PySeries) -> Result<Vec<usize>, DeferredError<'py>>,
    scalar: bool,
) -> PyResult<()> {
    let py = value.py();
    // Resolve with a shared borrow so the parent can also be a selector or RHS.
    // Complete all Python conversions before borrowing it for the actual write.
    let prepared = (|| -> Result<_, DeferredError<'py>> {
        let series = parent.try_borrow(py).map_err(PyErr::from)?;
        let rows = select(&series)?;
        let dtype = series.inner.dtype();
        let values = if scalar {
            scalar_to_column(value, dtype)?
        } else {
            resolve_assignment(value, dtype, &Labels::whole(series.inner.index()), &rows)?
        };
        Ok((rows, values))
    })();
    let (rows, values) = prepared.map_err(|err| err.into_pyerr(py))?;
    parent.try_borrow_mut(py)?.inner.scatter(&rows, &values).map_err(pyerr)
}

/// Positional Series selection and assignment.
#[pyclass(module = "volas_rs")]
pub struct SeriesILoc {
    pub(crate) parent: Py<PySeries>,
}

#[pymethods]
impl SeriesILoc {
    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let series = self.parent.try_borrow(py)?;
        read_rows(py, &series, iloc_row_axis(key, series.inner.index())?)
    }

    fn __setitem__(&self, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        write_rows(&self.parent, value, |s| {
            Ok(iloc_positions(key, &Labels::whole(s.inner.index()))?)
        }, false)
    }
}

/// Label-based Series selection and assignment.
#[pyclass(module = "volas_rs")]
pub struct SeriesLoc {
    pub(crate) parent: Py<PySeries>,
}

#[pymethods]
impl SeriesLoc {
    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let result = (|| -> Result<_, DeferredError<'_>> {
            let series = self.parent.try_borrow(py).map_err(PyErr::from)?;
            let rows = loc_row_axis(key, series.inner.index(), series.inner.len())?;
            Ok(read_rows(py, &series, rows)?)
        })();
        result.map_err(|err| err.into_pyerr(py))
    }

    fn __setitem__(&self, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        write_rows(&self.parent, value, |s| {
            loc_positions(key, &Labels::whole(s.inner.index()), s.inner.len())
        }, false)
    }
}

/// Single Series cell by integer position.
#[pyclass(module = "volas_rs")]
pub struct SeriesIat {
    pub(crate) parent: Py<PySeries>,
}

#[pymethods]
impl SeriesIat {
    fn __getitem__(&self, py: Python<'_>, key: Position) -> PyResult<Py<PyAny>> {
        let series = self.parent.try_borrow(py)?;
        np_scalar_to_py(py, series.inner.data(), norm_idx(key.0, series.inner.len())?)
    }

    fn __setitem__(&self, key: Position, value: &Bound<'_, PyAny>) -> PyResult<()> {
        write_rows(&self.parent, value, |s| Ok(vec![norm_idx(key.0, s.inner.len())?]), true)
    }
}

/// Single Series cell by exact index label.
#[pyclass(module = "volas_rs")]
pub struct SeriesAt {
    pub(crate) parent: Py<PySeries>,
}

#[pymethods]
impl SeriesAt {
    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let result = (|| -> Result<_, DeferredError<'_>> {
            let series = self.parent.try_borrow(py).map_err(PyErr::from)?;
            let pos = scalar_label_position(key, &Labels::whole(series.inner.index()))?;
            Ok(np_scalar_to_py(py, series.inner.data(), pos)?)
        })();
        result.map_err(|err| err.into_pyerr(py))
    }

    fn __setitem__(&self, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        write_rows(&self.parent, value, |s| {
            Ok(vec![scalar_label_position(key, &Labels::whole(s.inner.index()))?])
        }, true)
    }
}
