//! `Series` operators (arithmetic / comparison / logical) and element access
//! (`__getitem__` / `__setitem__`).


use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PySlice;
use volas_core::{
    BinOp, BoolOp, CmpOp,
};

#[allow(unused_imports)]
use crate::*;

/// Iteration keeps the column snapshot alive and boxes only the next scalar.
#[pyclass(module = "volas_rs")]
struct SeriesValues {
    data: Column,
    positions: std::ops::Range<usize>,
    reverse: bool,
}

#[pymethods]
impl SeriesValues {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let pos = if self.reverse { self.positions.next_back() } else { self.positions.next() };
        pos.map(|i| scalar_to_py(py, &self.data, i)).transpose()
    }
}

#[pymethods]
impl PySeries {

    pub(crate) fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        series_arith(&self.inner, other, BinOp::Add, false)
    }
    pub(crate) fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        series_arith(&self.inner, other, BinOp::Sub, false)
    }
    pub(crate) fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        series_arith(&self.inner, other, BinOp::Mul, false)
    }
    pub(crate) fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        series_div(&self.inner, other, false)
    }
    pub(crate) fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        series_arith(&self.inner, other, BinOp::Add, true)
    }
    pub(crate) fn __rsub__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        series_arith(&self.inner, other, BinOp::Sub, true)
    }
    pub(crate) fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        series_arith(&self.inner, other, BinOp::Mul, true)
    }
    pub(crate) fn __rtruediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        series_div(&self.inner, other, true)
    }
    pub(crate) fn __floordiv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        series_floordiv(&self.inner, other, false)
    }
    pub(crate) fn __rfloordiv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        series_floordiv(&self.inner, other, true)
    }

    // Element-wise comparisons -> bool Series (pandas-style), dtype-aware.
    pub(crate) fn __lt__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        series_cmp(&self.inner, other, CmpOp::Lt)
    }
    pub(crate) fn __le__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        series_cmp(&self.inner, other, CmpOp::Le)
    }
    pub(crate) fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        series_cmp(&self.inner, other, CmpOp::Eq)
    }
    pub(crate) fn __ne__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        series_cmp(&self.inner, other, CmpOp::Ne)
    }
    pub(crate) fn __ge__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        series_cmp(&self.inner, other, CmpOp::Ge)
    }
    pub(crate) fn __gt__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        series_cmp(&self.inner, other, CmpOp::Gt)
    }

    // Element-wise bitwise operators share the same dtype rule in both directions.
    pub(crate) fn __and__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        series_logical(&self.inner, other, BoolOp::And)
    }
    pub(crate) fn __or__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        series_logical(&self.inner, other, BoolOp::Or)
    }
    pub(crate) fn __xor__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        series_logical(&self.inner, other, BoolOp::Xor)
    }
    pub(crate) fn __rand__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        series_logical(&self.inner, other, BoolOp::And)
    }
    pub(crate) fn __ror__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        series_logical(&self.inner, other, BoolOp::Or)
    }
    pub(crate) fn __rxor__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySeries> {
        series_logical(&self.inner, other, BoolOp::Xor)
    }
    pub(crate) fn __invert__(&self) -> PyResult<PySeries> {
        col_to_series(&self.inner, self.inner.data().not().map_err(pyerr)?)
    }

    /// `-s`: element-wise negation, dtype-preserving ([`Column::neg`]).
    pub(crate) fn __neg__(&self) -> PyResult<PySeries> {
        col_to_series(&self.inner, self.inner.data().neg().map_err(pyerr)?)
    }

    fn __contains__(&self, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        let index = self.inner.index();
        match parse_label(key, index) {
            Ok(label) => Ok(index.position_of(&label).is_some()),
            Err(crate::scalar::LabelError::Missing(_)) => Ok(false),
            Err(crate::scalar::LabelError::Conversion(err)) => Err(err),
        }
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<SeriesValues>> {
        Py::new(py, SeriesValues { data: self.inner.data().clone(), positions: 0..self.inner.len(), reverse: false })
    }

    fn __reversed__(&self, py: Python<'_>) -> PyResult<Py<SeriesValues>> {
        Py::new(py, SeriesValues { data: self.inner.data().clone(), positions: 0..self.inner.len(), reverse: true })
    }

    /// NumPy defers a binary operator whose LEFT operand is an array or a NumPy
    /// scalar to this class (`arr + s`, `np.float64(2) * s`, `arr > s`), so the
    /// reflected form returns a Series like the direct one — instead of NumPy
    /// converting the Series to an array first. Ufuncs called by name
    /// (`np.sqrt(s)`, `np.isnan(s)`) still take the values through `__array__`.
    #[classattr]
    fn __array_priority__() -> f64 {
        1000.0
    }

    /// `series[key]`: an integer position, a datetime label, or a slice.
    pub(crate) fn __getitem__(slf: &Bound<'_, Self>, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let this = slf.try_borrow()?;
        let out: Result<Py<PyAny>, crate::array_like::DeferredError<'_>> = (|| {
            let this = this;
            // boolean mask -> the True rows, as a new Series (pandas `s[bool_mask]`)
            if let Some(mask) = bool_mask_key(key, || Ok(std::borrow::Cow::Borrowed(this.inner.index())))? {
                let sub = this.inner.filter_mask(&mask.values()).map_err(pyerr)?;
                return Ok(Py::new(py, PySeries { inner: sub })?.into_any());
            }
            if let Some(i) = position_key(key)? {
                let i = norm_idx(i, this.inner.len())?;
                return Ok(np_scalar_to_py(py, this.inner.data(), i)?);
            }
            if let Ok(slice) = key.cast::<PySlice>() {
                return Ok(Py::new(py, slice_series(&this.inner, slice)?)?.into_any());
            }
            // label lookup
            let label = parse_label(key, this.inner.index())?;
            let pos = this
                .inner
                .index()
                .position_of(&label)
                .ok_or_else(|| PyKeyError::new_err("label not found"))?;
            Ok(np_scalar_to_py(py, this.inner.data(), pos)?)
        })();
        out.map_err(|err| err.into_pyerr(py))
    }

    /// In-place assignment by boolean mask (`s[mask] = v`) or integer position
    /// (`s[i] = v`). Follows pandas 3.0 dtype rules: the column dtype is kept when
    /// the value fits (an integral number stays in an int series), `NaN` upcasts
    /// an int series to float, and a lossy write (e.g. `2.5` into an int series)
    /// raises `TypeError`.
    pub(crate) fn __setitem__(slf: &Bound<'_, Self>, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        // `s[s] = v` / `s[k] = s`: key or value aliases this series, which the write
        // below borrows exclusively — snapshot it first (sharing its buffers).
        let py = slf.py();
        let own_key = match slf.is(key) {
            true => Some(Py::new(py, slf.try_borrow()?.copy()?)?),
            false => None,
        };
        let own_value = match slf.is(value) {
            true => Some(match &own_key {
                Some(copy) => copy.clone_ref(py),
                None => Py::new(py, slf.try_borrow()?.copy()?)?,
            }),
            false => None,
        };
        let key = own_key.as_ref().map_or(key, |mask| mask.bind(py).as_any());
        let value = own_value.as_ref().map_or(value, |val| val.bind(py).as_any());
        let mut this = slf.try_borrow_mut()?;
        let this = &mut *this;
        let n = this.inner.len();
        let positions: Vec<usize> = if let Some(mask) = bool_mask_key(key, || Ok(std::borrow::Cow::Borrowed(this.inner.index())))? {
            let mask = mask.values();
            if mask.len() != n {
                return Err(PyValueError::new_err(format!(
                    "boolean mask length {} != series length {n}",
                    mask.len()
                )));
            }
            mask.iter()
                .enumerate()
                .filter_map(|(i, &m)| m.then_some(i))
                .collect()
        } else if let Some(i) = position_key(key)? {
            vec![norm_idx(i, n)?]
        } else {
            return Err(PyTypeError::new_err(
                "Series assignment takes a boolean mask or an integer position",
            ));
        };
        // One assignment path for every value kind (number, bool, string, datetime
        // string, None/NaN): convert to a typed single-cell column for this dtype
        // and scatter it — identical rules to the DataFrame indexers and mask
        // assignment (keep dtype, update validity, lossy values error).
        let values = scalar_to_column(value, this.inner.dtype())?;
        this.inner.scatter(&positions, &values).map_err(pyerr)
    }
}
