//! **DLPack** export (`__dlpack__` / `__dlpack_device__`) for dense numeric columns,
//! so NumPy / PyTorch / JAX can borrow a volas buffer with no copy.
//!
//! All DLPack ABI / capsule unsafety is confined to this module. Two managed-tensor
//! flavours are produced, picked by the consumer's `max_version`:
//! - **versioned** (`"dltensor_versioned"`, DLPack ≥ 1.0) — carries a `read-only` flag,
//!   so a borrowed view cannot be written through into volas's buffer (which would
//!   bypass copy-on-write and corrupt aliasing columns);
//! - **unversioned** (`"dltensor"`) — the legacy fallback for a consumer that did not
//!   negotiate ≥ 1.0; it has no read-only flag, so a borrow is forced to a **copy** (a
//!   pre-1.0 consumer never gets a writable alias into the frame's buffer).
//!
//! `copy=True` returns an **independent** owned copy (writable, flagged `IS_COPIED`); a
//! non-CPU `dl_device` or a `stream` is refused with `BufferError` (CPU-only producer).

use std::ffi::{c_void, CStr};
use std::ptr;

use pyo3::ffi;
use pyo3::prelude::*;
use volas_core::budget::{try_alloc_exact_vec, KeepAlive, LeaseBag, MemoryBudget};
use volas_core::{Buffer, Column, ColumnView, Element};

/// (`kDLCPU`, device 0) — the only device volas data lives on.
pub(crate) use crate::dlpack_tensor::DEVICE_CPU;

const KDL_INT: u8 = 0;
const KDL_FLOAT: u8 = 2;
const KDL_BOOL: u8 = 6;

use crate::dlpack_tensor::*;

/// Capsule destructor for the unversioned tensor: free it only while still un-taken
/// (named `"dltensor"`); once a consumer renames it to `"used_dltensor"` it owns it.
unsafe extern "C" fn capsule_destructor(capsule: *mut ffi::PyObject) {
    let name = ffi::PyCapsule_GetName(capsule);
    if name.is_null() || CStr::from_ptr(name) != c"dltensor" {
        return;
    }
    let tensor = ffi::PyCapsule_GetPointer(capsule, name) as *mut DLManagedTensor;
    if !tensor.is_null() {
        if let Some(d) = (*tensor).deleter {
            d(tensor);
        }
    }
}

/// Capsule destructor for the versioned tensor (named `"dltensor_versioned"`).
unsafe extern "C" fn capsule_destructor_versioned(capsule: *mut ffi::PyObject) {
    let name = ffi::PyCapsule_GetName(capsule);
    if name.is_null() || CStr::from_ptr(name) != c"dltensor_versioned" {
        return;
    }
    let tensor = ffi::PyCapsule_GetPointer(capsule, name) as *mut DLManagedTensorVersioned;
    if !tensor.is_null() {
        if let Some(d) = (*tensor).deleter {
            d(tensor);
        }
    }
}

/// `(data ptr, dtype, element count, keep-alive)` for a DLPack-exportable column. With
/// `copy`, the buffer is materialised into a fresh owned allocation (an independent,
/// writable view); otherwise it is borrowed (the keep-alive shares the frame's buffer).
/// DLPack represents dense numeric and boolean cells directly.
fn dl_parts(col: &Column, copy: bool, budget: &MemoryBudget) -> DlParts {
    let view = col.view();
    if matches!(view, ColumnView::Str(..) | ColumnView::Datetime(..)) {
        return Err(unsupported(col.dtype().name()));
    }
    if col.has_missing() {
        return Err(crate::errors::buffer_err("cannot export a column with missing values via DLPack"));
    }
    let export = DlExport { copy, budget };
    match view {
        ColumnView::F64(v, _) => export.parts(v, KDL_FLOAT, 64),
        ColumnView::F32(v, _) => export.parts(v, KDL_FLOAT, 32),
        ColumnView::I64(v, _) => export.parts(v, KDL_INT, 64),
        ColumnView::I32(v, _) => export.parts(v, KDL_INT, 32),
        ColumnView::Bool(v, _) => export.parts(v, KDL_BOOL, 8),
        ColumnView::Str(..) | ColumnView::Datetime(..) => unreachable!(),
    }
}

struct DlExport<'a> { copy: bool, budget: &'a MemoryBudget }
type DlParts = PyResult<(*mut c_void, DLDataType, usize, KeepAlive)>;

impl DlExport<'_> {
    fn parts<T: Element + Clone + Send + Sync + 'static>(self, buffer: &Buffer<T>, code: u8, bits: u8) -> DlParts {
        if self.copy {
            let mut res = self
                .budget
                .try_reserve(0, "DLPack copy cells")
                .map_err(crate::errors::pyerr)?;
            let mut copy = try_alloc_exact_vec::<T>(buffer.len(), &mut res, "DLPack copy cells")
                .map_err(crate::errors::pyerr)?;
            copy.extend_from_slice(buffer.as_slice());
            let len = copy.len();
            if len == 0 {
                return Ok((ptr::null_mut(), DLDataType { code, bits, lanes: 1 }, 0, KeepAlive::empty()));
            }
            let data = copy.as_ptr() as *mut c_void;
            let keepalive = KeepAlive::try_from_reservation(
                copy,
                res,
                LeaseBag::empty(),
                "DLPack copy cells",
            )
            .map_err(crate::errors::pyerr)?;
            Ok((data, DLDataType { code, bits, lanes: 1 }, len, keepalive))
        } else {
            let data = if buffer.is_empty() { ptr::null_mut() } else { buffer.as_ptr() as *mut c_void };
            let keepalive = buffer.try_keepalive().map_err(crate::errors::pyerr)?;
            Ok((data, DLDataType { code, bits, lanes: 1 }, buffer.len(), keepalive))
        }
    }
}
fn unsupported(dtype: &str) -> PyErr {
    crate::errors::buffer_err(format!("cannot export a {dtype} column via DLPack (only numeric / bool dtypes are supported)"))
}

/// Raw pointer transferred out of `py.detach` after preparing an owned DLPack
/// managed tensor allocation.
struct SendPtr(*mut c_void);

// SAFETY: `managed_tensor` produces a freshly boxed, unaliased `ExportedTensor`
// (owning a `Send + Sync` `KeepAlive`), and transferring sole ownership of its
// raw pointer back to the GIL thread to wrap in a `PyCapsule` is sound.
unsafe impl Send for SendPtr {}

/// The `__dlpack__` payload: a `"dltensor(_versioned)"` PyCapsule over the column.
///
/// `max_version` selects the flavour (≥ 1.0 → versioned, read-only unless `copy`);
/// `dl_device` other than CPU, or a non-`None` `stream`, is refused (`BufferError`).
pub(crate) fn column_to_dlpack_in<'py>(
    py: Python<'py>,
    col: &Column,
    max_version: Option<(i32, i32)>,
    dl_device: Option<(i32, i32)>,
    copy: Option<bool>,
    stream: bool,
    budget: &MemoryBudget,
) -> PyResult<Bound<'py, PyAny>> {
    if let Some(dev) = dl_device {
        if dev != DEVICE_CPU {
            return Err(crate::errors::buffer_err(format!(
                "volas exports DLPack on CPU ({DEVICE_CPU:?}) only; cannot honor device {dev:?}"
            )));
        }
    }
    if stream {
        return Err(crate::errors::buffer_err(
            "volas's CPU DLPack export takes no stream (pass stream=None)",
        ));
    }
    let versioned = matches!(max_version, Some((major, _)) if major >= 1);
    // An unversioned (pre-1.0) tensor has no read-only flag, so a borrow would be a
    // writable alias into volas's buffer (bypassing copy-on-write). Force a copy on that
    // path; if the consumer explicitly forbade copying, we cannot serve it safely.
    if !versioned && copy == Some(false) {
        return Err(crate::errors::buffer_err(
            "cannot lend a zero-copy DLPack view to a pre-1.0 consumer (no read-only flag); \
             negotiate max_version >= (1, 0), or drop copy=False",
        ));
    }
    let do_copy = copy == Some(true) || !versioned;
    // Native metadata is built after the optional data copy, in one owned block.
    // SAFETY: `managed_tensor` returns a heap-allocated `DLManagedTensor[Versioned]`
    // whose keep-alive keeps `data` valid for `len` elements until its deleter runs;
    // `PyCapsule_New` receives a static NUL-terminated name and matching destructor,
    // and on NULL return we invoke the matching deleter directly so nothing leaks.
    let SendPtr(ptr) = if do_copy {
        py.detach(|| {
            let (data, dtype, len, keepalive) = dl_parts(col, true, budget)?;
            managed_tensor(data, dtype, len, keepalive, versioned, true).map(SendPtr)
        })?
    } else {
        let (data, dtype, len, keepalive) = dl_parts(col, false, budget)?;
        SendPtr(managed_tensor(data, dtype, len, keepalive, versioned, false)?)
    };
    unsafe {
        let (name, dtor): (&CStr, ffi::PyCapsule_Destructor) = if versioned {
            (c"dltensor_versioned", capsule_destructor_versioned)
        } else {
            (c"dltensor", capsule_destructor)
        };
        let cap = ffi::PyCapsule_New(ptr, name.as_ptr(), Some(dtor));
        if cap.is_null() {
            // reclaim, don't leak
            if versioned {
                deleter_versioned(ptr as *mut DLManagedTensorVersioned);
            } else {
                deleter(ptr as *mut DLManagedTensor);
            }
            return Err(PyErr::fetch(py));
        }
        Bound::from_owned_ptr_or_err(py, cap)
    }
}
