//! Native DLPack metadata owner. Buffer preparation and explicit copies precede it.
use std::ffi::c_void;
use std::ptr;

use pyo3::PyResult;
use volas_core::budget::{try_box, KeepAlive};

/// CPU is the only supported export device.
pub(crate) const DEVICE_CPU: (i32, i32) = (1, 0);

/// `DLPACK_FLAG_BITMASK_READ_ONLY` — set on a borrowed (non-copy) versioned export.
const DLPACK_FLAG_READ_ONLY: u64 = 1;
/// `DLPACK_FLAG_BITMASK_IS_COPIED` — set when the producer materialised an owned copy,
/// the standard signal a consumer reads to tell a copy from a view.
const DLPACK_FLAG_IS_COPIED: u64 = 1 << 1;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DLDevice {
    pub(crate) device_type: i32,
    pub(crate) device_id: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DLDataType {
    pub(crate) code: u8,
    pub(crate) bits: u8,
    pub(crate) lanes: u16,
}

#[repr(C)]
pub(crate) struct DLTensor {
    pub(crate) data: *mut c_void,
    pub(crate) device: DLDevice,
    pub(crate) ndim: i32,
    pub(crate) dtype: DLDataType,
    pub(crate) shape: *mut i64,
    pub(crate) strides: *mut i64,
    pub(crate) byte_offset: u64,
}

#[repr(C)]
pub(crate) struct DLManagedTensor {
    pub(crate) dl_tensor: DLTensor,
    pub(crate) manager_ctx: *mut c_void,
    pub(crate) deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DLPackVersion {
    pub(crate) major: u32,
    pub(crate) minor: u32,
}

#[repr(C)]
pub(crate) struct DLManagedTensorVersioned {
    pub(crate) version: DLPackVersion,
    pub(crate) manager_ctx: *mut c_void,
    pub(crate) deleter: Option<unsafe extern "C" fn(*mut DLManagedTensorVersioned)>,
    pub(crate) flags: u64,
    pub(crate) dl_tensor: DLTensor,
}

/// One allocation owns the ABI tensor, its inline shape and the shared buffer. The
/// tensor's `manager_ctx` holds the owning allocation's pointer: the deleter frees
/// through it, whatever provenance the consumer's tensor pointer carries.
#[repr(C)]
pub(crate) struct ExportedTensor<T> {
    pub(crate) tensor: T,
    pub(crate) _keepalive: KeepAlive,
    pub(crate) shape: [i64; 1],
}

pub(crate) unsafe extern "C" fn deleter(tensor: *mut DLManagedTensor) {
    if !tensor.is_null() { drop(Box::from_raw((*tensor).manager_ctx.cast::<ExportedTensor<DLManagedTensor>>())); }
}

pub(crate) unsafe extern "C" fn deleter_versioned(tensor: *mut DLManagedTensorVersioned) {
    if !tensor.is_null() { drop(Box::from_raw((*tensor).manager_ctx.cast::<ExportedTensor<DLManagedTensorVersioned>>())); }
}

/// Allocate the complete managed-tensor metadata block, after preparing its buffer.
pub(crate) fn managed_tensor(
    data: *mut c_void,
    dtype: DLDataType,
    len: usize,
    keepalive: KeepAlive,
    versioned: bool,
    do_copy: bool,
) -> PyResult<*mut c_void> {
    let dl_tensor = DLTensor {
        data,
        device: DLDevice { device_type: DEVICE_CPU.0, device_id: DEVICE_CPU.1 },
        ndim: 1,
        dtype,
        shape: ptr::null_mut(), // filled after the owning allocation is stable
        strides: ptr::null_mut(), // contiguous
        byte_offset: 0,
    };
    if versioned {
        let t = try_box(
            ExportedTensor {
                tensor: DLManagedTensorVersioned {
                    version: DLPackVersion { major: 1, minor: 0 },
                    manager_ctx: ptr::null_mut(),
                    deleter: Some(deleter_versioned),
                    flags: if do_copy { DLPACK_FLAG_IS_COPIED } else { DLPACK_FLAG_READ_ONLY },
                    dl_tensor,
                },
                _keepalive: keepalive,
                shape: [len as i64],
            },
            "DLPack tensor metadata",
        )
        .map_err(crate::errors::pyerr)?;
        let raw = Box::into_raw(t);
        // SAFETY: `raw` is the live allocation the `Box` just released; `shape` and
        // `manager_ctx` are derived from it, so no later move of an owner can
        // invalidate either pointer.
        unsafe {
            (*raw).tensor.dl_tensor.shape = (&raw mut (*raw).shape).cast();
            (*raw).tensor.manager_ctx = raw.cast();
        }
        Ok(raw as *mut c_void)
    } else {
        let t = try_box(
            ExportedTensor {
                tensor: DLManagedTensor { dl_tensor, manager_ctx: ptr::null_mut(), deleter: Some(deleter) },
                _keepalive: keepalive,
                shape: [len as i64],
            },
            "DLPack tensor metadata",
        )
        .map_err(crate::errors::pyerr)?;
        let raw = Box::into_raw(t);
        // SAFETY: as above.
        unsafe {
            (*raw).tensor.dl_tensor.shape = (&raw mut (*raw).shape).cast();
            (*raw).tensor.manager_ctx = raw.cast();
        }
        Ok(raw as *mut c_void)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use volas_core::budget::{LeaseBag, MemoryHold};

    use super::*;

    fn test_keepalive<T: Send + Sync + 'static>(payload: T) -> KeepAlive {
        KeepAlive::try_new(payload, MemoryHold::empty(), LeaseBag::empty(), "test keepalive")
            .unwrap()
    }

    #[test]
    fn dlpack_metadata_budget_excludes_input_preparation_and_explicit_copies() {
        for (versioned, copied) in [(false, true), (true, false), (true, true)] {
            for len in [0, 3, 100_000] {
                let source = Arc::new(vec![7.0_f64; len]);
                let prepared = if copied {
                    Arc::new(source.as_ref().clone())
                } else {
                    Arc::clone(&source)
                };
                let weak = Arc::downgrade(&prepared);
                let data = if len == 0 {
                    std::ptr::null_mut()
                } else {
                    prepared.as_ptr() as *mut c_void
                };
                let keepalive = test_keepalive(prepared);
                let dtype = DLDataType {
                    code: 2,
                    bits: 64,
                    lanes: 1,
                };
                let (pointer, calls, _) = crate::entry_budget::measure(|| {
                    managed_tensor(data, dtype, len, keepalive, versioned, copied).unwrap()
                });
                assert_eq!(
                    calls, 1,
                    "versioned={versioned}, copied={copied}, len={len}"
                );
                drop(source);
                assert!(weak.upgrade().is_some());
                unsafe {
                    let tensor = if versioned {
                        let t = &*pointer.cast::<DLManagedTensorVersioned>();
                        assert_eq!(t.flags, if copied { 2 } else { 1 });
                        &t.dl_tensor
                    } else {
                        &(*pointer.cast::<DLManagedTensor>()).dl_tensor
                    };
                    assert_eq!(tensor.data, data);
                    assert_eq!(*tensor.shape, len as i64);
                    if len > 0 {
                        assert_eq!(*tensor.data.cast::<f64>(), 7.0);
                    }
                    if versioned {
                        deleter_versioned(pointer.cast());
                    } else {
                        deleter(pointer.cast());
                    }
                }
                assert!(
                    weak.upgrade().is_none(),
                    "the consumer deleter releases the prepared buffer"
                );
            }
        }
        unsafe {
            deleter(std::ptr::null_mut());
            deleter_versioned(std::ptr::null_mut());
        }
    }

    #[test]
    fn the_shape_points_into_the_handed_over_allocation() {
        let dtype = DLDataType {
            code: 2,
            bits: 64,
            lanes: 1,
        };
        for versioned in [false, true] {
            let guard = Arc::new(());
            let weak = Arc::downgrade(&guard);
            let keepalive = test_keepalive(guard);
            let pointer =
                managed_tensor(std::ptr::null_mut(), dtype, 7, keepalive, versioned, false)
                    .unwrap();
            unsafe {
                let shape = if versioned {
                    (*pointer.cast::<DLManagedTensorVersioned>())
                        .dl_tensor
                        .shape
                } else {
                    (*pointer.cast::<DLManagedTensor>()).dl_tensor.shape
                };
                assert_eq!(*shape, 7);
                *shape = 7;
                if versioned {
                    deleter_versioned(pointer.cast());
                } else {
                    deleter(pointer.cast());
                }
            }
            assert!(weak.upgrade().is_none());
        }
    }

    #[test]
    fn the_deleter_frees_through_the_producer_handle() {
        let dtype = DLDataType {
            code: 2,
            bits: 64,
            lanes: 1,
        };
        for versioned in [false, true] {
            let guard = Arc::new(());
            let weak = Arc::downgrade(&guard);
            let keepalive = test_keepalive(guard);
            let pointer =
                managed_tensor(std::ptr::null_mut(), dtype, 7, keepalive, versioned, false)
                    .unwrap();
            unsafe {
                if versioned {
                    let tensor = &mut *pointer.cast::<DLManagedTensorVersioned>();
                    assert_eq!((tensor.version.major, tensor.version.minor), (1, 0));
                    (tensor.deleter.unwrap())(tensor);
                } else {
                    let tensor = &mut *pointer.cast::<DLManagedTensor>();
                    (tensor.deleter.unwrap())(tensor);
                }
            }
            assert!(weak.upgrade().is_none());
        }
    }
}

