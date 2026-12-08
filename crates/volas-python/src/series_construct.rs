//! `Series` accessors and construction-adjacent surface (name / dtype / index /
//! timezone / shape / the `.iloc`/`.loc`/`.iat`/`.at` accessors / `.dt`).

use volas_core::ColumnView;
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use volas_core::{
    Series, Tz,
};

#[allow(unused_imports)]
use crate::*;

#[pymethods]
impl PySeries {
    /// The series name — the column it was drawn from, or ``None``.
    ///
    /// Returns:
    ///     str | None
    #[getter]
    pub(crate) fn name(&self) -> Option<String> {
        self.inner.name().map(str::to_owned)
    }

    /// The dtype name (``'float64'``, ``'float32'``, ``'int64'``, ``'int32'``,
    /// ``'bool'``, ``'str'``, or ``'datetime64[ns]'`` — never ``'object'``, which
    /// volas has no dtype for).
    ///
    /// Returns:
    ///     str
    #[getter]
    pub(crate) fn dtype(&self) -> String {
        self.inner.dtype().to_string()
    }

    /// The row index shared with the parent frame, as a NumPy array (a
    /// ``datetime64[ns]`` array for a DatetimeIndex, an object array for a string
    /// index).
    ///
    /// Returns:
    ///     numpy.ndarray
    #[getter]
    pub(crate) fn index<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        index_values(py, self.inner.index())
    }

    /// The DatetimeIndex timezone name, or `None` for a tz-naive / non-datetime
    /// index (mirrors `df.tz`).
    #[getter]
    pub(crate) fn tz(&self) -> Option<String> {
        match self.inner.index().tz() {
            Tz::Naive => None,
            other => Some(other.name()),
        }
    }

    /// Positional (integer-location) accessor: ``s.iloc[i]`` returns the i-th
    /// value (negative indices count from the end); ``s.iloc[a:b]`` returns a
    /// sub-series. Selections also support assignment.
    ///
    /// Usage::
    ///
    ///     s.iloc[0]      # first value
    ///     s.iloc[-1]     # last value
    ///     s.iloc[1:4]    # a sub-series
    #[getter]
    pub(crate) fn iloc(slf: Bound<'_, Self>) -> SeriesILoc {
        SeriesILoc { parent: slf.unbind() }
    }

    /// Label-based accessor: ``s.loc[label]`` returns the value at an index
    /// label; ``s.loc[a:b]`` returns the (stop-inclusive) label slice. Selections also support assignment.
    ///
    /// Usage::
    ///
    ///     s.loc[20210104]              # by integer label
    ///     s.loc['2021-01-04':'2021-02-01']  # inclusive datetime slice
    #[getter]
    pub(crate) fn loc(slf: Bound<'_, Self>) -> SeriesLoc {
        SeriesLoc { parent: slf.unbind() }
    }

    /// The shape as a 1-tuple `(len,)` (pandas `Series.shape`).
    #[getter]
    pub(crate) fn shape(&self) -> (usize,) {
        (self.inner.len(),)
    }

    pub(crate) fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// A Series has a truth value when it holds exactly one present bool or integer.
    pub(crate) fn __bool__(&self) -> PyResult<bool> {
        match self.inner.len() {
            1 => {
                let data = self.inner.data();
                if !data.is_valid(0) {
                    return Err(pyo3::exceptions::PyTypeError::new_err("boolean value of NA is ambiguous"));
                }
                data.require_bitwise_dtype().map_err(pyerr)?;
                Ok(data.truth_at(0).expect("checked cell validity"))
            }
            _ => Err(PyValueError::new_err(
                "The truth value of a Series is ambiguous — use s.any() or s.all()",
            )),
        }
    }

    /// Anchor a NAIVE DatetimeIndex's wall-clock in `tz` (pandas `tz_localize`)
    /// — the Series-level mirror of `df.tz_localize`.
    pub(crate) fn tz_localize(&self, tz: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        let tzv = tz_from_py(tz)?;
        let df = volas_core::DataFrame::new(
            vec![self.inner.name().map(str::to_owned).unwrap_or_else(|| "x".to_string())],
            vec![self.inner.data().clone()],
            Some(self.inner.index().as_ref().clone()),
        )
        .map_err(pyerr)?
        .tz_localize(tzv)
        .map_err(pyerr)?;
        Ok(PySeries {
            inner: Series::new(
                self.inner.name().map(str::to_owned),
                df.columns()[0].clone(),
                Arc::clone(df.index()),
            ).map_err(pyerr)?,
        })
    }

    /// Restate an AWARE DatetimeIndex in another zone (pandas `tz_convert`) —
    /// the Series-level mirror of `df.tz_convert`.
    pub(crate) fn tz_convert(&self, tz: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        let tzv = tz_from_py(tz)?;
        let df = volas_core::DataFrame::new(
            vec![self.inner.name().map(str::to_owned).unwrap_or_else(|| "x".to_string())],
            vec![self.inner.data().clone()],
            Some(self.inner.index().as_ref().clone()),
        )
        .map_err(pyerr)?
        .tz_convert(tzv)
        .map_err(pyerr)?;
        Ok(PySeries {
            inner: Series::new(
                self.inner.name().map(str::to_owned),
                df.columns()[0].clone(),
                Arc::clone(df.index()),
            ).map_err(pyerr)?,
        })
    }

    /// Scalar positional accessor (pandas `iat`): `s.iat[i]` == `s.iloc[i]`.
    #[getter]
    pub(crate) fn iat(slf: Bound<'_, Self>) -> SeriesIat {
        SeriesIat { parent: slf.unbind() }
    }

    /// Scalar label accessor (pandas `at`): `s.at[label]` == `s.loc[label]`.
    #[getter]
    pub(crate) fn at(slf: Bound<'_, Self>) -> SeriesAt {
        SeriesAt { parent: slf.unbind() }
    }

    /// The datetime accessor (pandas `Series.dt`): per-element calendar
    /// components / predicates / names / floor-ceil-round, on a
    /// `datetime64[ns]` Series only.
    #[getter]
    pub(crate) fn dt(slf: Bound<'_, Self>) -> PyResult<crate::dt::PyDt> {
        if !matches!(slf.try_borrow()?.inner.data().view(), ColumnView::Datetime(_)) {
            return Err(pyo3::exceptions::PyAttributeError::new_err(
                "Can only use .dt accessor with datetimelike values",
            ));
        }
        Ok(crate::dt::PyDt { parent: slf.unbind() })
    }
}
