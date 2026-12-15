//! Single owner for NumPy array construction in the Python binding.
//!
//! Every NumPy array created from Rust goes through this module so every raw
//! C-API constructor (`PyArray_Zeros`, `PyArray_NewFromDescr`) and base-object
//! attachment (`PyArray_SetBaseObject`) is checked for `NULL` / error returns
//! and converted into a Python exception (`MemoryError` or the error NumPy set)
//! rather than panicking across FFI or dereferencing `NULL`.

use std::ffi::{c_int, c_void};
use std::mem::{size_of, ManuallyDrop};
use std::ptr;

use ndarray::{Dimension, Ix1, Ix2};
use numpy::npyffi::{
    get_type_object, npy_intp, NpyTypes, PyArrayObject, NPY_ARRAY_WRITEABLE, PY_ARRAY_API,
};
use numpy::{Element, PyArray, PyArray1, PyArray2, PyArrayDescr, PyArrayDescrMethods, PyArrayDyn, PyArrayMethods};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

/// Maximum dimensionality accepted by [`zeros`]. All binding exports are 1-D or 2-D.
const MAX_NDIM: usize = 32;

/// Python-heap owner for a Rust `Vec<T>` backing a NumPy array (`arr.base`).
#[pyclass(frozen)]
struct OwnedBuffer {
    ptr: *mut u8,
    len: usize,
    cap: usize,
    drop_fn: unsafe fn(*mut u8, usize, usize),
}

pub(crate) fn pickle_array_metadata(py: Python<'_>, layout: &crate::pyheap::Layout) -> PyResult<u128> {
    use pyo3::PyTypeInfo;
    let array = layout.pickle_typed_object(&PyArray1::<f64>::type_object(py))?;
    let owner = layout.pickle_typed_object(&py.get_type::<OwnedBuffer>())?;
    // NumPy's one-dimensional shape and strides share a two-word allocation.
    Ok(array + owner + crate::pyheap::native_buffer_bytes(2 * size_of::<npy_intp>() as u128))
}

// SAFETY: `OwnedBuffer` is built exclusively from `Vec<T>` where `T: Send + Sync`,
// is `frozen` (no Python mutation), and only runs `drop_fn` when Python drops the
// last reference to the base object.
unsafe impl Send for OwnedBuffer {}
unsafe impl Sync for OwnedBuffer {}

impl OwnedBuffer {
    fn from_vec<T: Send + Sync>(data: Vec<T>) -> Self {
        unsafe fn drop_vec<T>(ptr: *mut u8, len: usize, cap: usize) {
            // SAFETY: `ptr`, `len`, and `cap` came from `ManuallyDrop<Vec<T>>` below.
            drop(unsafe { Vec::from_raw_parts(ptr.cast::<T>(), len, cap) });
        }
        #[cfg(test)]
        test_hooks::LIVE_OWNERS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut data = ManuallyDrop::new(data);
        Self {
            ptr: data.as_mut_ptr().cast::<u8>(),
            len: data.len(),
            cap: data.capacity(),
            drop_fn: drop_vec::<T>,
        }
    }
}

impl Drop for OwnedBuffer {
    fn drop(&mut self) {
        // SAFETY: `drop_fn` matches the exact `Vec<T>` allocation recorded in `from_vec`.
        unsafe { (self.drop_fn)(self.ptr, self.len, self.cap) };
        #[cfg(test)]
        test_hooks::LIVE_OWNERS.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Refuse a shape whose non-empty dimensions exceed `isize::MAX` bytes (the
/// signed `npy_intp` bound NumPy enforces). Checked before allocating buffers or
/// calling NumPy so oversized zero-column shapes fail deterministically.
pub(crate) fn admit_shape(shape: &[usize], itemsize: usize) -> PyResult<usize> {
    volas_core::materialization::checked_array_cells(shape, itemsize, "matrix cells")
        .map_err(|_| crate::errors::val_err(format!(
            "a {shape:?} array of {itemsize}-byte cells is more than NumPy can hold"
        )))
}

/// Allocate a C-contiguous, zero-initialized NumPy array of shape `shape`. The
/// export plan that owns it admitted its bytes ([`crate::export_plan`]).
pub(crate) fn zeros<'py, T: Element>(
    py: Python<'py>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    const { assert!(size_of::<T>() > 0) };
    if shape.len() > MAX_NDIM {
        return Err(crate::errors::val_err(format!(
            "cannot allocate a {}-D NumPy array (maximum {MAX_NDIM} dimensions)",
            shape.len()
        )));
    }
    admit_shape(shape, size_of::<T>())?;
    let mut dims = [0 as npy_intp; MAX_NDIM];
    for (dst, &dim) in dims.iter_mut().zip(shape) {
        *dst = dim as npy_intp;
    }
    let ptr = raw_zeros(py, shape.len() as c_int, dims.as_mut_ptr(), T::get_dtype(py));
    // SAFETY: `PyArray_Zeros` returns a new owned `PyArrayObject` of dtype `T` or NULL.
    unsafe { owned_array(py, ptr, "NumPy failed to allocate zeroed array") }
}

/// A new C-contiguous array of `dtype` and `shape`, its cells not yet written
/// (an object array's are `None`): `numpy.empty`, which appends a subarray
/// dtype's axes to `shape`. The export plan that owns it admitted its bytes.
pub(crate) fn empty<'py>(py: Python<'py>, dtype: &Bound<'py, PyArrayDescr>, shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    if !shape.contains(&0) {
        admit_shape(shape, dtype.itemsize())?;
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", dtype)?;
    crate::scalar::numpy_module(py)?.call_method("empty", (PyTuple::new(py, shape.iter().copied())?,), Some(&kwargs))
}

/// Allocate a 1-D NumPy `object` array of length `len` and populate each slot
/// from `next_cell`. On error mid-fill, remaining slots stay NULL (NumPy
/// zero-initializes `NPY_OBJECT` buffers), so dropping the partial array is safe.
/// The caller admits the export, the objects `next_cell` boxes included.
pub(crate) fn object_1d<'py>(
    py: Python<'py>,
    len: usize,
    mut next_cell: impl FnMut(usize) -> PyResult<Py<PyAny>>,
) -> PyResult<Bound<'py, PyArray1<Py<PyAny>>>> {
    admit_shape(&[len], size_of::<Py<PyAny>>())?;
    let mut dims = [len as npy_intp];
    let ptr = raw_new_from_descr(
        py,
        Py::<PyAny>::get_dtype(py),
        &mut dims,
        ptr::null_mut(),
        0,
    );
    // SAFETY: `PyArray_NewFromDescr` returns a new owned `object` array or NULL.
    let array: Bound<'py, PyArray1<Py<PyAny>>> =
        unsafe { owned_array(py, ptr, "NumPy failed to allocate object array") }?;
    let data = array.data();
    for slot in 0..len {
        let cell = next_cell(slot)?;
        // SAFETY: `slot < len` is an in-bounds, NULL-initialized object slot.
        // Writing transfers the owned `Py<PyAny>` reference to NumPy.
        unsafe { data.add(slot).write(cell) };
    }
    Ok(array)
}

/// Move a `Vec<T>` into a 1-D writeable C-contiguous NumPy array without copying.
pub(crate) fn from_vec<'py, T: Element + Send + Sync>(
    py: Python<'py>,
    data: Vec<T>,
) -> PyResult<Bound<'py, PyArray1<T>>> {
    const { assert!(size_of::<T>() > 0) };
    let len = data.len();
    admit_shape(&[len], size_of::<T>())?;
    let mut dims = [len as npy_intp];
    wrap_owned_vec::<T, Ix1>(py, data, &mut dims)
}

/// Move a row-major `Vec<T>` of length `rows * cols` into a 2-D writeable
/// C-contiguous NumPy array without copying.
pub(crate) fn matrix_from_vec<'py, T: Element + Send + Sync>(
    py: Python<'py>,
    data: Vec<T>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    const { assert!(size_of::<T>() > 0) };
    if rows.checked_mul(cols) != Some(data.len()) {
        return Err(crate::errors::val_err(format!(
            "cannot reshape {} cells into ({rows}, {cols})",
            data.len()
        )));
    }
    admit_shape(&[rows, cols], size_of::<T>())?;
    let mut dims = [rows as npy_intp, cols as npy_intp];
    let array = wrap_owned_vec::<T, Ix2>(py, data, &mut dims);
    #[cfg(test)]
    crate::entry_budget::record_native_matrix_end();
    array
}

fn wrap_owned_vec<'py, T: Element + Send + Sync, D: Dimension>(
    py: Python<'py>,
    data: Vec<T>,
    dims: &mut [npy_intp],
) -> PyResult<Bound<'py, PyArray<T, D>>> {
    let owner = OwnedBuffer::from_vec(data);
    let data_ptr = owner.ptr.cast::<c_void>();
    let owner = new_owner(py, owner)?;
    let ptr = raw_new_from_descr(
        py,
        T::get_dtype(py),
        dims,
        data_ptr,
        NPY_ARRAY_WRITEABLE,
    );
    // Check NULL before attaching `owner`: if `PyArray_NewFromDescr` failed,
    // returning here drops `owner` (freeing the `Vec`) and never calls
    // `PyArray_SetBaseObject(NULL, ...)`.
    // SAFETY: `PyArray_NewFromDescr` returns a new owned `PyArray<T, D>` or NULL.
    let array = unsafe { owned_array::<T, D>(py, ptr, "NumPy failed to allocate array") }?;
    let rc = raw_set_base_object(py, array.as_ptr().cast::<PyArrayObject>(), owner);
    if rc < 0 {
        return Err(numpy_error(py, "NumPy failed to attach array buffer"));
    }
    Ok(array)
}

#[cold]
fn numpy_error(py: Python<'_>, fallback: &'static str) -> PyErr {
    PyErr::take(py).unwrap_or_else(|| crate::errors::memory_err(fallback))
}

/// Wrap a newly owned NumPy C-API `PyObject*` as `Bound<'py, PyArray<T, D>>`.
///
/// # Safety
/// If `ptr` is non-null, it must be a freshly owned reference (refcount owned by
/// the caller) to a NumPy `ndarray` whose element type and dimensionality match
/// `T` and `D`, created while holding the Python GIL (`py`).
unsafe fn owned_array<'py, T: Element, D: Dimension>(
    py: Python<'py>,
    ptr: *mut ffi::PyObject,
    fallback: &'static str,
) -> PyResult<Bound<'py, PyArray<T, D>>> {
    if ptr.is_null() {
        return Err(numpy_error(py, fallback));
    }
    // SAFETY: `ptr` is non-null and is a newly owned `PyArray<T, D>` reference.
    Ok(unsafe { Bound::from_owned_ptr(py, ptr).cast_into_unchecked() })
}

fn new_owner<'py>(py: Python<'py>, owner: OwnedBuffer) -> PyResult<Bound<'py, OwnedBuffer>> {
    #[cfg(test)]
    if test_hooks::inject_owner_err() {
        return Err(crate::errors::memory_err("NumPy buffer owner allocation failed"));
    }
    Bound::new(py, owner)
}

fn raw_zeros(
    py: Python<'_>,
    nd: c_int,
    dims: *mut npy_intp,
    dtype: Bound<'_, PyArrayDescr>,
) -> *mut ffi::PyObject {
    #[cfg(test)]
    if test_hooks::inject_null(
        py,
        test_hooks::FailPoint::ZerosWithMemoryError,
        test_hooks::FailPoint::ZerosWithoutPyErr,
    ) {
        return ptr::null_mut();
    }
    // SAFETY: `dims` has `nd` valid non-negative elements; `PyArray_Zeros` steals
    // the `dtype` reference (even on failure) and returns an owned object or NULL.
    unsafe { PY_ARRAY_API.PyArray_Zeros(py, nd, dims, dtype.into_dtype_ptr(), 0) }
}

fn raw_new_from_descr(
    py: Python<'_>,
    dtype: Bound<'_, PyArrayDescr>,
    dims: &mut [npy_intp],
    data: *mut c_void,
    flags: c_int,
) -> *mut ffi::PyObject {
    #[cfg(test)]
    if test_hooks::inject_null(
        py,
        test_hooks::FailPoint::NewFromDescrWithMemoryError,
        test_hooks::FailPoint::NewFromDescrWithoutPyErr,
    ) {
        return ptr::null_mut();
    }
    // SAFETY: `dims` holds valid non-negative dimensions; `strides` is NULL so
    // NumPy computes canonical C-order strides; `data` is either NULL (NumPy
    // allocates) or a live aligned pointer backed by `OwnedBuffer`;
    // `PyArray_NewFromDescr` steals the `dtype` reference (even on failure).
    unsafe {
        PY_ARRAY_API.PyArray_NewFromDescr(
            py,
            get_type_object(py, NpyTypes::PyArray_Type),
            dtype.into_dtype_ptr(),
            dims.len() as c_int,
            dims.as_mut_ptr(),
            ptr::null_mut(),
            data,
            flags,
            ptr::null_mut(),
        )
    }
}

fn raw_set_base_object(
    py: Python<'_>,
    arr: *mut PyArrayObject,
    base: Bound<'_, OwnedBuffer>,
) -> c_int {
    #[cfg(test)]
    if test_hooks::inject_null(
        py,
        test_hooks::FailPoint::SetBaseObjectWithMemoryError,
        test_hooks::FailPoint::SetBaseObjectWithoutPyErr,
    ) {
        return -1;
    }
    // SAFETY: `arr` is a valid newly constructed `PyArrayObject` with no base yet.
    // `PyArray_SetBaseObject` steals the `base` reference even if it returns -1.
    unsafe { PY_ARRAY_API.PyArray_SetBaseObject(py, arr, base.into_ptr()) }
}

#[cfg(test)]
mod test_hooks {
    use std::cell::Cell;
    use std::sync::atomic::AtomicUsize;

    use pyo3::{ffi, Python};

    pub(super) static LIVE_OWNERS: AtomicUsize = AtomicUsize::new(0);

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(super) enum FailPoint {
        ZerosWithMemoryError,
        ZerosWithoutPyErr,
        NewFromDescrWithMemoryError,
        NewFromDescrWithoutPyErr,
        SetBaseObjectWithMemoryError,
        SetBaseObjectWithoutPyErr,
        NewOwnerContainer,
    }

    thread_local! {
        static FAIL_POINT: Cell<Option<FailPoint>> = const { Cell::new(None) };
    }

    pub(super) struct FailGuard;

    impl Drop for FailGuard {
        fn drop(&mut self) {
            FAIL_POINT.with(|cell| cell.set(None));
        }
    }

    pub(super) fn arm(point: FailPoint) -> FailGuard {
        FAIL_POINT.with(|cell| cell.set(Some(point)));
        FailGuard
    }

    pub(super) fn inject_owner_err() -> bool {
        FAIL_POINT.with(|cell| {
            if cell.get() == Some(FailPoint::NewOwnerContainer) {
                cell.set(None);
                true
            } else {
                false
            }
        })
    }

    pub(super) fn inject_null(_py: Python<'_>, with_err: FailPoint, without_err: FailPoint) -> bool {
        FAIL_POINT.with(|cell| match cell.get() {
            Some(fp) if fp == with_err => {
                cell.set(None);
                // SAFETY: GIL is held (`py`).
                unsafe { ffi::PyErr_NoMemory() };
                true
            }
            Some(fp) if fp == without_err => {
                cell.set(None);
                true
            }
            _ => false,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use numpy::{PyArrayMethods, PyUntypedArrayMethods};
    use pyo3::exceptions::{PyMemoryError, PyValueError};
    use pyo3::prelude::*;
    use volas_core::MAX_ROWS;

    use super::test_hooks::{arm, FailPoint, LIVE_OWNERS};
    use super::{admit_shape, from_vec, matrix_from_vec, object_1d, zeros};

    #[test]
    fn a_shape_is_admitted_while_its_bytes_fit_numpy() {
        for (shape, itemsize) in [
            (&[MAX_ROWS, 0][..], 8),
            (&[0, MAX_ROWS][..], 8),
            (&[0, 0][..], 16),
            (&[MAX_ROWS][..], 8),
        ] {
            assert!(admit_shape(shape, itemsize).is_ok(), "{shape:?}");
        }
        for (shape, itemsize) in [
            (&[MAX_ROWS + 1, 0][..], 8),
            (&[MAX_ROWS, 0][..], 16),
            (&[1 << 62, 4][..], 8),
            (&[0, usize::MAX][..], 1),
            (&[usize::MAX, 2][..], size_of::<i64>()),
        ] {
            assert!(admit_shape(shape, itemsize).is_err(), "{shape:?}");
        }
    }

    #[test]
    fn checked_numpy_constructors_handle_null_and_errors_without_panicking_or_leaking() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let live = || LIVE_OWNERS.load(Ordering::SeqCst);
            let baseline = live();

            // --- zeros: happy path, dimension limit, shape overflow, NULL injection ---
            let z = zeros::<f64>(py, &[2, 3]).unwrap();
            assert_eq!(z.shape(), &[2, 3]);
            assert_eq!(z.readonly().as_slice().unwrap(), &[0.0; 6]);
            drop(z);

            let too_many_dims = zeros::<f64>(py, &[1; 33]).unwrap_err();
            assert!(too_many_dims.is_instance_of::<PyValueError>(py));

            let oversized = zeros::<f64>(py, &[MAX_ROWS + 1, 0]).unwrap_err();
            assert!(oversized.is_instance_of::<PyValueError>(py));

            for fp in [FailPoint::ZerosWithMemoryError, FailPoint::ZerosWithoutPyErr] {
                let _guard = arm(fp);
                let err = zeros::<f64>(py, &[4]).unwrap_err();
                assert!(err.is_instance_of::<PyMemoryError>(py));
            }

            // --- object_1d: happy path, mid-fill error cleanup, NULL injection ---
            let objs = object_1d(py, 3, |i| Ok(i.into_pyobject(py)?.into_any().unbind())).unwrap();
            assert_eq!(objs.shape(), &[3]);
            for i in 0..3 {
                assert_eq!(objs.get_item(i).unwrap().extract::<usize>().unwrap(), i);
            }
            drop(objs);

            let partial_err = object_1d(py, 4, |i| {
                if i == 2 {
                    Err(crate::errors::val_err("stop mid-fill"))
                } else {
                    Ok(i.into_pyobject(py)?.into_any().unbind())
                }
            })
            .unwrap_err();
            assert!(partial_err.is_instance_of::<PyValueError>(py));

            for fp in [
                FailPoint::NewFromDescrWithMemoryError,
                FailPoint::NewFromDescrWithoutPyErr,
            ] {
                let _guard = arm(fp);
                let err = object_1d(py, 3, |_| unreachable!("must fail before fill")).unwrap_err();
                assert!(err.is_instance_of::<PyMemoryError>(py));
            }

            // --- from_vec: happy paths + every failure point frees OwnedBuffer ---
            let v = from_vec(py, vec![1.5f64, 2.5, 3.5]).unwrap();
            assert_eq!(live(), baseline + 1);
            assert_eq!(v.shape(), &[3]);
            assert_eq!(v.readonly().as_slice().unwrap(), &[1.5, 2.5, 3.5]);
            drop(v);
            assert_eq!(live(), baseline);

            let empty = from_vec::<i64>(py, Vec::new()).unwrap();
            assert_eq!(empty.shape(), &[0]);
            drop(empty);
            assert_eq!(live(), baseline);

            for fp in [
                FailPoint::NewOwnerContainer,
                FailPoint::NewFromDescrWithMemoryError,
                FailPoint::NewFromDescrWithoutPyErr,
                FailPoint::SetBaseObjectWithMemoryError,
                FailPoint::SetBaseObjectWithoutPyErr,
            ] {
                let _guard = arm(fp);
                let err = from_vec(py, vec![10i64, 20, 30]).unwrap_err();
                assert!(err.is_instance_of::<PyMemoryError>(py));
                assert_eq!(live(), baseline);
            }

            // --- matrix_from_vec: happy paths, empty axes, shape mismatch, failure points ---
            let m = matrix_from_vec(py, vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3).unwrap();
            assert_eq!(live(), baseline + 1);
            assert_eq!(m.shape(), &[2, 3]);
            assert!(m.is_c_contiguous());
            assert_eq!(m.readonly().as_slice().unwrap(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
            drop(m);
            assert_eq!(live(), baseline);

            for (r, c) in [(0, 3), (3, 0), (0, 0)] {
                let empty_m = matrix_from_vec::<bool>(py, Vec::new(), r, c).unwrap();
                assert_eq!(empty_m.shape(), &[r, c]);
                assert!(empty_m.is_c_contiguous());
                drop(empty_m);
                assert_eq!(live(), baseline);
            }

            let bad_len = matrix_from_vec(py, vec![1.0f64, 2.0], 2, 2).unwrap_err();
            assert!(bad_len.is_instance_of::<PyValueError>(py));
            let mul_overflow = matrix_from_vec::<f64>(py, Vec::new(), usize::MAX, 2).unwrap_err();
            assert!(mul_overflow.is_instance_of::<PyValueError>(py));
            let too_wide = matrix_from_vec::<f64>(py, Vec::new(), MAX_ROWS + 1, 0).unwrap_err();
            assert!(too_wide.is_instance_of::<PyValueError>(py));
            assert_eq!(live(), baseline);

            for fp in [
                FailPoint::NewOwnerContainer,
                FailPoint::NewFromDescrWithMemoryError,
                FailPoint::NewFromDescrWithoutPyErr,
                FailPoint::SetBaseObjectWithMemoryError,
                FailPoint::SetBaseObjectWithoutPyErr,
            ] {
                let _guard = arm(fp);
                let err = matrix_from_vec(py, vec![1.0f64, 2.0, 3.0, 4.0], 2, 2).unwrap_err();
                assert!(err.is_instance_of::<PyMemoryError>(py));
                assert_eq!(live(), baseline);
            }
        });
    }
}
