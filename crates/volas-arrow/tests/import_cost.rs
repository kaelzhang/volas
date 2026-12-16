//! Snapshot imports allocate each final value buffer once, including multi-batch input.
#[path = "support/allocation.rs"]
mod allocation;
#[path = "support/ffi_helpers.rs"]
mod ffi_helpers;
use std::{ffi::c_void, sync::Arc};
use arrow_array::ffi::{to_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::{Float64Array, RecordBatch, RecordBatchIterator};
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use volas_arrow::{ArrowInput, ImportOptions};
use ffi_helpers::frame_from_c_stream_with;

#[test]
fn one_final_allocation_per_dense_or_nullable_float_column() {
    const N: usize = 100_000;
    for nullable in [false, true] {
        let a: arrow_array::ArrayRef = if nullable {
            Arc::new(Float64Array::from((0..N).map(|i| (i != 42).then_some(i as f64)).collect::<Vec<_>>()))
        } else { Arc::new(Float64Array::from(vec![1.; N])) };
        let (mut array, schema) = to_ffi(&a.to_data()).unwrap();
        let input = unsafe {
            ArrowInput::from_c_capsules(
                (&mut array as *mut FFI_ArrowArray).cast(),
                (&schema as *const FFI_ArrowSchema).cast(),
            )
            .unwrap()
        };
        let (c, _, bytes) = allocation::measure(|| {
            input
                .into_column(ImportOptions {
                    nan_to_na: volas_core::FloatNaNMode::Preserve,
                    copy: true,
                    max_bytes: None,
                })
                .unwrap()
        });
        let mask_bytes = if nullable { N.div_ceil(64) * 8 } else { 0 };
        let retained = N * 8 + mask_bytes;
        assert!((retained..retained + 1024).contains(&bytes), "{bytes}");
        assert_eq!(c.len(), N);
        assert_eq!(c.validity().null_count(), usize::from(nullable));
    }
}

#[test]
fn stream_copies_each_batch_directly_into_the_final_buffer() {
    const N: usize = 100_000;
    let batches = (0..5).map(|_| {
        RecordBatch::try_from_iter(vec![("close", Arc::new(Float64Array::from(vec![1.; N])) as arrow_array::ArrayRef)]).unwrap()
    }).collect::<Vec<_>>();
    let schema = batches[0].schema();
    let mut stream = FFI_ArrowArrayStream::new(Box::new(RecordBatchIterator::new(
        batches.into_iter().map(Ok), schema,
    )));
    let ((_, cols, height), _, bytes) = allocation::measure(|| {
        // SAFETY: this test owns a fresh, valid stream.
        unsafe { frame_from_c_stream_with(&mut stream as *mut _ as *mut c_void, ImportOptions { nan_to_na: volas_core::FloatNaNMode::Preserve, copy: true, max_bytes: None }) }.unwrap()
    });
    assert_eq!(height, N * 5);
    assert_eq!(cols[0].len(), height);
    assert!((height * 8..height * 8 + 100_000).contains(&bytes), "{bytes}");
}

#[test]
fn default_dense_import_allocation_is_independent_of_row_count() {
    for n in [1_999, 1_000_000] {
        let a: arrow_array::ArrayRef = Arc::new(Float64Array::from(vec![1.; n]));
        let ptr = a.as_any().downcast_ref::<Float64Array>().unwrap().values().as_ptr();
        let (mut array, schema) = to_ffi(&a.to_data()).unwrap();
        let input = unsafe {
            ArrowInput::from_c_capsules(
                (&mut array as *mut FFI_ArrowArray).cast(),
                (&schema as *const FFI_ArrowSchema).cast(),
            )
            .unwrap()
        };
        let (column, _, bytes) = allocation::measure(|| {
            input.into_column(ImportOptions::default()).unwrap()
        });
        assert_eq!(column.as_f64().unwrap().as_ptr(), ptr);
        assert!(bytes < 1024, "{n} rows allocated {bytes} bytes");
        let names = vec!["close".into()];
        let mut stream = volas_arrow::frame_to_c_stream_in_budget(&names, &[column], n, &mut volas_core::MemoryBudget::host_default()).unwrap();
        let ((_, columns, height), _, bytes) = allocation::measure(|| {
            // SAFETY: a fresh stream backed by immutable Arrow storage.
            unsafe {
                frame_from_c_stream_with(
                    &mut stream as *mut _ as *mut c_void,
                    ImportOptions::default(),
                )
            }
            .unwrap()
        });
        assert_eq!(height, n);
        assert_eq!(columns[0].as_f64().unwrap().as_ptr(), ptr);
        assert!(bytes < 16_384, "{n} rows allocated {bytes} bytes");
    }
}
