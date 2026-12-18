//! Boundary tests for Arrow standalone borrow caps, planned_bytes / payload_bytes
//! pricing, and copy-vs-borrow header symmetry.

use std::ffi::c_void;
use std::sync::Arc;

use arrow_array::ffi::to_ffi;
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::{Array, Float32Array, Float64Array, RecordBatch, RecordBatchIterator, StringArray};
use arrow_schema::{DataType, Field, Schema};
use volas_arrow::{
    import_frame_stream, ArrowColumnImport, ArrowInput, BudgetImportOptions, ImportOptions,
};
use volas_core::materialization::{buffer_bytes, vec_bytes};
use volas_core::{FloatNaNMode, MemoryBudget, VolasError};

fn make_input(array: &dyn Array) -> ArrowInput {
    let (mut ffi_array, ffi_schema) = to_ffi(&array.to_data()).expect("export to FFI");
    // SAFETY: `ffi_array` and `ffi_schema` are live, aligned structs owned by this helper.
    unsafe {
        ArrowInput::from_c_capsules(
            (&mut ffi_array as *mut arrow_array::ffi::FFI_ArrowArray).cast::<c_void>(),
            (&ffi_schema as *const arrow_array::ffi::FFI_ArrowSchema).cast::<c_void>(),
        )
        .expect("admit FFI array")
    }
}

#[test]
fn standalone_float_remask_refuses_7_and_accepts_8_bytes() {
    let word = vec_bytes::<u64>(1) as u64;
    let f32_arr = Float32Array::from(vec![1.0_f32, f32::NAN]);
    let f64_arr = Float64Array::from(vec![1.0_f64, f64::NAN]);
    for arr in [&f32_arr as &dyn Array, &f64_arr as &dyn Array] {
        let err = make_input(arr)
            .into_column(ImportOptions {
                copy: false,
                max_bytes: Some(word - 1),
                nan_to_na: FloatNaNMode::AsNA,
            })
            .unwrap_err();
        assert!(
            matches!(&err, VolasError::Value(msg) if msg.contains(&format!("{word} bytes")) && msg.contains(&format!("max_bytes={}", word - 1))),
            "unexpected error: {err:?}"
        );

        let col = make_input(arr)
            .into_column(ImportOptions {
                copy: false,
                max_bytes: Some(word),
                nan_to_na: FloatNaNMode::AsNA,
            })
            .expect("one validity word covers 2 rows");
        assert!(col.is_valid(0));
        assert!(!col.is_valid(1));
    }
}

#[test]
fn arrow_input_planned_bytes_includes_utf8_payload() {
    let cell = "x".repeat(1000);
    let arr = StringArray::from(vec![cell.as_str(); 6]);
    let input = make_input(&arr);
    let (peak, retained) = input
        .planned_bytes(BudgetImportOptions {
            copy: true,
            nan_to_na: FloatNaNMode::Preserve,
        })
        .expect("plan utf8");
    let expected = vec_bytes::<i64>(7) + vec_bytes::<u8>(6 * 1000);
    assert_eq!(peak, expected);
    assert_eq!(retained, expected);
}

#[test]
fn arrow_column_import_planned_and_payload_bytes_track_chunks_and_nulls() {
    let opts = BudgetImportOptions {
        copy: true,
        nan_to_na: FloatNaNMode::Preserve,
    };
    let budget = MemoryBudget::host_default();

    let dense = Float32Array::from(vec![1.0_f32; 1000]);
    let mut dense_import = ArrowColumnImport::new_in(opts, &budget);
    dense_import.push(make_input(&dense)).expect("push dense");
    let (dense_planned, dense_retained) = dense_import.planned_bytes().expect("dense planned");
    let (dense_payload, _) = dense_import.payload_bytes().expect("dense payload");
    let one_chunk_payload = vec_bytes::<f32>(1000);
    assert_eq!(dense_payload, one_chunk_payload);
    assert_eq!(dense_retained, one_chunk_payload);
    let descriptor_overhead = dense_planned - dense_payload;
    assert!(descriptor_overhead > 0, "planned_bytes must include chunk descriptor overhead");

    dense_import.push(make_input(&dense)).expect("push second dense");
    let (two_planned, two_retained) = dense_import.planned_bytes().expect("two planned");
    let (two_payload, _) = dense_import.payload_bytes().expect("two payload");
    assert_eq!(two_payload, vec_bytes::<f32>(2000));
    assert_eq!(two_retained, vec_bytes::<f32>(2000));
    assert_eq!(two_planned - two_payload, 2 * descriptor_overhead);

    let mut nullable_vals = vec![Some(1.0_f32); 1000];
    nullable_vals[0] = None;
    let nullable = Float32Array::from(nullable_vals);
    let mut null_import = ArrowColumnImport::new_in(opts, &budget);
    null_import.push(make_input(&nullable)).expect("push nullable");
    let (null_payload, _) = null_import.payload_bytes().expect("nullable payload");
    let bitmap = vec_bytes::<u64>(1000usize.div_ceil(64));
    assert_eq!(null_payload - dense_payload, bitmap);
}

fn exact_stream_cap(rows: usize, copy: bool) -> u64 {
    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Float64, false)]));
    let make_stream = || {
        let array = Arc::new(Float64Array::from((0..rows).map(|i| i as f64).collect::<Vec<_>>()));
        let batch = RecordBatch::try_new(schema.clone(), vec![array]).expect("batch");
        FFI_ArrowArrayStream::new(Box::new(RecordBatchIterator::new(
            vec![Ok(batch)],
            schema.clone(),
        )))
    };
    let mut low = 0u64;
    let mut high = (rows as u64) * 8 + 8192;
    while low < high {
        let mid = low + (high - low) / 2;
        let ok = unsafe {
            import_frame_stream(
                make_stream(),
                ImportOptions {
                    copy,
                    max_bytes: Some(mid),
                    nan_to_na: FloatNaNMode::Preserve,
                },
            )
        }
        .is_ok();
        if ok {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    low
}

#[test]
fn stream_copy_and_borrow_scale_according_to_ownership_contract() {
    let base_borrow = exact_stream_cap(2, false);
    let floats_borrow = exact_stream_cap(1000, false);
    let base_copy = exact_stream_cap(2, true);
    let floats_copy = exact_stream_cap(1000, true);
    assert_eq!(floats_borrow, base_borrow);
    assert_eq!(floats_copy - base_copy, vec_bytes::<f64>(998) as u64);
    assert!(floats_copy >= buffer_bytes::<f64>(1000) as u64);
    assert!(floats_copy > floats_borrow);
}
