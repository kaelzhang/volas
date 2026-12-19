//! Exercise the Python exporter’s actual native metadata owner without Python allocations.
#[path = "../src/dlpack_tensor.rs"]
mod dlpack_tensor;
use dlpack_tensor::*;
use std::any::Any;
use std::ffi::c_void;
use std::sync::Arc;

#[global_allocator]
static ALLOCATOR: volas_core::test_support::CountingAllocator =
    volas_core::test_support::CountingAllocator;

#[test]
fn dlpack_metadata_budget_excludes_input_preparation_and_explicit_copies() {
    for (versioned, copied) in [(false, true), (true, false), (true, true)] {
        for len in [0, 3, 100_000] {
            let source = Arc::new(vec![7.0_f64; len]);
            // Legacy exports and copy=True prepare their independent data before metadata.
            let prepared = if copied { Arc::new(source.as_ref().clone()) } else { Arc::clone(&source) };
            let weak = Arc::downgrade(&prepared);
            let data = if len == 0 { std::ptr::null_mut() } else { prepared.as_ptr() as *mut c_void };
            let keepalive: Arc<dyn Any + Send + Sync> = prepared;
            let dtype = DLDataType { code: 2, bits: 64, lanes: 1 };
            let (pointer, calls, _) = volas_core::test_support::measure(|| managed_tensor(data, dtype, len, keepalive, versioned, copied));
            assert_eq!(calls, 1, "versioned={versioned}, copied={copied}, len={len}");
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
                if len > 0 { assert_eq!(*tensor.data.cast::<f64>(), 7.0); }
                if versioned { deleter_versioned(pointer.cast()); } else { deleter(pointer.cast()); }
            }
            assert!(weak.upgrade().is_none(), "the consumer deleter releases the prepared buffer");
        }
    }
    // Defensive null deleters must also be no-ops.
    unsafe { deleter(std::ptr::null_mut()); deleter_versioned(std::ptr::null_mut()); }
}

/// The tensor's `shape` points into the allocation handed to the consumer, derived
/// after that allocation left its `Box`: a consumer reads and writes it through the
/// tensor until the deleter frees it (run under Miri, a pointer derived before the
/// `Box` moved is invalid by the time the consumer uses it).
#[test]
fn the_shape_points_into_the_handed_over_allocation() {
    let dtype = DLDataType { code: 2, bits: 64, lanes: 1 };
    for versioned in [false, true] {
        let keepalive: Arc<dyn Any + Send + Sync> = Arc::new(());
        let weak = Arc::downgrade(&keepalive);
        let pointer = managed_tensor(std::ptr::null_mut(), dtype, 7, keepalive, versioned, false);
        unsafe {
            let shape = if versioned {
                (*pointer.cast::<DLManagedTensorVersioned>()).dl_tensor.shape
            } else {
                (*pointer.cast::<DLManagedTensor>()).dl_tensor.shape
            };
            assert_eq!(*shape, 7);
            *shape = 7;
            if versioned { deleter_versioned(pointer.cast()); } else { deleter(pointer.cast()); }
        }
        assert!(weak.upgrade().is_none());
    }
}

/// A consumer holding the tensor through a reference to its ABI struct — as a Rust
/// consumer does — hands the deleter a pointer whose provenance spans that struct
/// alone. The deleter recovers the owning allocation through `manager_ctx`, the
/// producer's own handle, never by widening the consumer's pointer (run under Miri,
/// widening it to free the whole allocation is undefined behaviour).
#[test]
fn the_deleter_frees_through_the_producer_handle() {
    let dtype = DLDataType { code: 2, bits: 64, lanes: 1 };
    for versioned in [false, true] {
        let keepalive: Arc<dyn Any + Send + Sync> = Arc::new(());
        let weak = Arc::downgrade(&keepalive);
        let pointer = managed_tensor(std::ptr::null_mut(), dtype, 7, keepalive, versioned, false);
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
