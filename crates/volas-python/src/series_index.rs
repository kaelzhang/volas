//! Read and write Series selections using the shared row-axis resolvers.

use pyo3::prelude::*;

use crate::array_like::DeferredError;
use crate::convert::{norm_idx, np_scalar_to_py, Position};
use crate::errors::pyerr;
use crate::frame_index::{
    assignment_scalar, fund_positions, iloc_positions, iloc_row_axis_labels_in,
    loc_positions, loc_row_axis_labels, resolve_assignment, scalar_label_position, Labels, RowAxis,
};
use crate::series::PySeries;

fn read_rows(
    py: Python<'_>, series: &PySeries, rows: RowAxis, budget: &mut volas_core::MemoryBudget,
) -> PyResult<Py<PyAny>> {
    match rows {
        RowAxis::One(pos) => np_scalar_to_py(py, series.inner.data(), pos),
        RowAxis::Rows(rows) => {
            let result = crate::series_support::select_series_in(&series.inner, rows, budget)?;
            Ok(Py::new(py, result)?.into_any())
        }
    }
}

pub(crate) fn write_rows<'py>(
    parent: &Bound<'py, PySeries>,
    value: &Bound<'py, PyAny>,
    select: impl FnOnce(&PySeries, &mut volas_core::MemoryBudget) -> Result<volas_core::AdmittedVec<usize>, DeferredError<'py>>,
    scalar: bool,
) -> PyResult<()> {
    let py = value.py();
    // Refuse a nested write before its selector or RHS can run Python code.
    drop(parent.try_borrow_mut()?);
    let mut budget = volas_core::MemoryBudget::host_default();
    let mut scope = budget.scope();
    // Conversion may read the parent, which can also be a selector or RHS.
    // A shared borrow refuses mutating reentry until preparation has finished.
    let prepared = (|| -> Result<_, DeferredError<'py>> {
        let series = parent.try_borrow().map_err(PyErr::from)?;
        let rows = {
            let mut select_scope = scope.scope();
            select(&series, &mut select_scope)?
        };
        let dtype = series.inner.dtype();
        let values = if scalar {
            assignment_scalar(value, dtype, &mut scope)?
        } else {
            resolve_assignment(value, dtype, &Labels::whole(series.inner.index()), rows.as_slice(), &mut scope)?
        };
        Ok((rows, values))
    })();
    let (rows, values) = prepared.map_err(|err| err.into_pyerr(py))?;
    parent.try_borrow_mut()?.inner.scatter_in_budget(rows.as_slice(), &values, &mut scope).map_err(pyerr)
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
        let mut budget = volas_core::MemoryBudget::host_default();
        let rows = iloc_row_axis_labels_in(key, &Labels::whole(series.inner.index()), false, &mut budget)?;
        read_rows(py, &series, rows, &mut budget)
    }

    fn __setitem__(&self, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        write_rows(self.parent.bind(value.py()), value, |s, budget| {
            Ok(iloc_positions(key, &Labels::whole(s.inner.index()), budget)?)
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
            let mut budget = volas_core::MemoryBudget::host_default();
            let rows = loc_row_axis_labels(
                key, &Labels::whole(series.inner.index()), series.inner.len(), false, &mut budget,
            )?;
            Ok(read_rows(py, &series, rows, &mut budget)?)
        })();
        result.map_err(|err| err.into_pyerr(py))
    }

    fn __setitem__(&self, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        write_rows(self.parent.bind(value.py()), value, |s, budget| {
            loc_positions(key, &Labels::whole(s.inner.index()), s.inner.len(), budget)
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

    fn __setitem__(&self, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        write_rows(self.parent.bind(value.py()), value, |s, budget| {
            let key = key.extract::<Position>()?;
            Ok(fund_positions(&[norm_idx(key.0, s.inner.len())?], "cell-write positions", budget)?)
        }, true)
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
        write_rows(self.parent.bind(value.py()), value, |s, budget| {
            let pos = scalar_label_position(key, &Labels::whole(s.inner.index()))?;
            Ok(fund_positions(&[pos], "cell-write positions", budget)?)
        }, true)
    }
}
