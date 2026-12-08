//! The allocation operations of an admitted [`Build`]: the only way an export
//! allocates a buffer its plan prices.
//!
//! Each operation first consumes the next listed buffer, checking that the
//! dtype and the cell count it is about to allocate are that buffer's, and only
//! then constructs it (through [`crate::numpy_array`], the owner of NumPy array
//! construction, or Python's own container constructors). An operation that
//! does not match the listed buffer is refused before anything is allocated.

use numpy::{Element, PyArrayDescr, PyArrayDescrMethods, PyArrayDyn, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::array_like::NumpyKind;

use super::{drift, Buffer, Build, Cells};

impl Cells {
    /// What one cell of an array of `dtype` holds.
    fn of(dtype: &Bound<'_, PyArrayDescr>) -> PyResult<Self> {
        Ok(match NumpyKind::of_dtype(dtype) {
            NumpyKind::Bool => Self::Bool,
            NumpyKind::Object => Self::Object,
            // StringDType's NumPy conversion owns its variable payload. The
            // listed array buffer is its descriptor-sized slots.
            NumpyKind::VarText | NumpyKind::Signed | NumpyKind::Unsigned | NumpyKind::Float | NumpyKind::Complex | NumpyKind::Instant
            | NumpyKind::Duration | NumpyKind::FixedText | NumpyKind::Bytes | NumpyKind::Void => Self::Typed(dtype.itemsize()),
            NumpyKind::Other => return Err(drift(format!("it builds unsupported NumPy dtype {dtype}"))),
        })
    }
}

impl Build {
    /// A new array of `dtype` and `shape`, its cells not yet written (an
    /// object array's are `None`). NumPy appends a subarray dtype's axes; the
    /// listed buffer is the `shape`'s cells of the dtype's whole item.
    pub(crate) fn matrix<'py>(
        &mut self,
        py: Python<'py>,
        dtype: &Bound<'py, PyArrayDescr>,
        shape: &[usize],
    ) -> PyResult<Bound<'py, PyAny>> {
        // A zero-cell array holds nothing, whatever its item.
        let cells = if shape.contains(&0) { 0 } else { crate::numpy_array::admit_shape(shape, dtype.itemsize())? };
        self.take_array(cells, Cells::of(dtype)?)?;
        crate::numpy_array::empty(py, dtype, shape)
    }

    /// A zeroed C-contiguous array of `T` and `shape`, which the export then
    /// writes in place.
    pub(crate) fn zeros<'py, T: Element>(&mut self, py: Python<'py>, shape: &[usize]) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
        let cells = crate::numpy_array::admit_shape(shape, size_of::<T>())?;
        self.take_array(cells, Cells::of(&T::get_dtype(py))?)?;
        crate::numpy_array::zeros::<T>(py, shape)
    }

    /// `values` (a NumPy array) as `dtype`: the values themselves when they
    /// already are of an equivalent dtype (NumPy then casts nothing), else a
    /// new array of their cells converted, the listed buffer of their cells of
    /// the dtype's whole item.
    pub(crate) fn cast<'py>(
        &mut self,
        values: &Bound<'py, PyAny>,
        dtype: &Bound<'py, PyArrayDescr>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let array = values.cast::<PyUntypedArray>()?;
        if array.dtype().is_equiv_to(dtype) {
            return Ok(values.clone());
        }
        self.take_array(array.len(), Cells::of(dtype)?)?;
        values.call_method1("astype", (dtype,))
    }

    /// An empty dict whose tables the plan lists for `cells` entries.
    pub(crate) fn dict<'py>(&mut self, py: Python<'py>, cells: usize) -> PyResult<Bound<'py, PyDict>> {
        self.take(Buffer::Tables(cells))?;
        Ok(PyDict::new(py))
    }

    /// A NumPy object array of `cells` slots, each the object `cell` boxes
    /// ([`super::ExportPlan::object_array`]).
    pub(crate) fn object_array<'py>(
        &mut self,
        py: Python<'py>,
        cells: usize,
        cell: impl FnMut(usize) -> PyResult<Py<PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.take(Buffer::Pointers(cells))?;
        self.take(Buffer::Objects(cells))?;
        Ok(crate::numpy_array::object_1d(py, cells, cell)?.into_any())
    }

    /// A list of `cells` `None` placeholders, one exactly sized pointer array the
    /// export then fills in place.
    pub(crate) fn list<'py>(&mut self, py: Python<'py>, cells: usize) -> PyResult<Bound<'py, PyList>> {
        self.take(Buffer::Pointers(cells))?;
        PyList::new(py, (0..cells).map(|_| py.None()))
    }

    /// Run `each` for every one of `cells` cells, which boxes the listed
    /// object buffers `slots` (labels, values, `(label, value)` tuples), in
    /// the order the plan lists them, into a container this build allocated.
    pub(crate) fn boxes(&mut self, slots: &[Buffer], cells: usize, mut each: impl FnMut(usize) -> PyResult<()>) -> PyResult<()> {
        for &slot in slots {
            if !matches!(slot, Buffer::Objects(n) | Buffer::Pairs(n) if n == cells) {
                return Err(drift(format!("it boxes {slot:?} for {cells} cells")));
            }
            self.take(slot)?;
        }
        (0..cells).try_for_each(&mut each)
    }

    /// Run `construct`, a constructor outside volas (pandas, pyarrow) that
    /// itself allocates the listed `slots`, in the order the plan lists them:
    /// buffers the export prices but does not build.
    pub(crate) fn constructed<T>(&mut self, slots: &[Buffer], construct: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
        for &slot in slots {
            self.take(slot)?;
        }
        construct()
    }

    /// A typed NumPy array of `cells` values, built by `values` once its
    /// listed buffer is consumed.
    pub(crate) fn values<'py, T: Element + Send + Sync>(
        &mut self,
        py: Python<'py>,
        values: impl FnOnce() -> PyResult<Vec<T>>,
        cells: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.take_array(cells, Cells::of(&T::get_dtype(py))?)?;
        let values = values()?;
        if values.len() != cells {
            return Err(drift(format!("it builds {} values where the plan lists {cells}", values.len())));
        }
        Ok(crate::numpy_array::from_vec(py, values)?.into_any())
    }

    /// A row-major `(rows, cols)` NumPy array of typed values, built by
    /// `values` once its listed buffer is consumed.
    pub(crate) fn values_matrix<'py, T: Element + Send + Sync>(
        &mut self,
        py: Python<'py>,
        values: impl FnOnce() -> PyResult<Vec<T>>,
        rows: usize,
        cols: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let cells = crate::numpy_array::admit_shape(&[rows, cols], size_of::<T>())?;
        self.take_array(cells, Cells::of(&T::get_dtype(py))?)?;
        Ok(crate::numpy_array::matrix_from_vec(py, values()?, rows, cols)?.into_any())
    }

    /// The missing mask of `col` (`True` exactly at its missing cells).
    pub(crate) fn mask<'py>(&mut self, py: Python<'py>, col: &volas_core::Column) -> PyResult<Bound<'py, PyAny>> {
        self.values(py, || Ok(col.validity_mask(false)), col.len())
    }

    /// The inverse of a `cells`-cell `mask`, a new mask.
    pub(crate) fn invert<'py>(&mut self, mask: &Bound<'py, PyAny>, cells: usize) -> PyResult<Bound<'py, PyAny>> {
        self.take_array(cells, Cells::Bool)?;
        mask.call_method0("__invert__")
    }
}
