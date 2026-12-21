//! Boundary tests for Arrow standalone borrow caps, planned_bytes / payload_bytes
//! pricing, and copy-vs-borrow header symmetry.

mod support;

use std::ffi::c_void;
use std::sync::Arc;

use arrow_array::ffi::to_ffi;
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::{Array, Float32Array, Float64Array, RecordBatch, RecordBatchIterator, StringArray};
use arrow_schema::{DataType, Field, Schema};
use support::{assert_reclaimed, capped_budget, tracked_budget};
use volas_arrow::{
    frame_to_c_stream_in_budget, import_frame_stream, import_frame_stream_bytes,
    import_frame_stream_in, ArrowColumnImport, ArrowInput, BudgetImportOptions, FFI_ArrowSchema,
    ImportOptions,
};
use volas_core::materialization::{
    AllocLayout, ArcLayout, BufferLayout, Utf8BufferLayout, ValidityLayout, VecLayout,
};
use volas_core::{Column, FloatNaNMode, VolasError};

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
fn standalone_float_remask_refuses_below_and_accepts_exact_validity_bytes() {
    let keepalive = ArcLayout::<arrow_buffer::Buffer>::new().exact_bytes().unwrap();
    let total = (ValidityLayout::new(2).exact_bytes().unwrap() + keepalive) as u64;
    let f32_arr = Float32Array::from(vec![1.0_f32, f32::NAN]);
    let f64_arr = Float64Array::from(vec![1.0_f64, f64::NAN]);
    for arr in [&f32_arr as &dyn Array, &f64_arr as &dyn Array] {
        let err = make_input(arr)
            .into_column(ImportOptions {
                copy: false,
                max_bytes: Some(total - 1),
                nan_to_na: FloatNaNMode::AsNA,
            })
            .unwrap_err();
        assert!(
            matches!(&err, VolasError::Value(msg) if msg.contains(&format!("{total} bytes")) && msg.contains(&format!("max_bytes={}", total - 1))),
            "unexpected error: {err:?}"
        );

        let col = make_input(arr)
            .into_column(ImportOptions {
                copy: false,
                max_bytes: Some(total),
                nan_to_na: FloatNaNMode::AsNA,
            })
            .expect("exact validity + keepalive bytes covers 2 rows");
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
    let expected = Utf8BufferLayout::new(6, 6 * 1000).exact_bytes().unwrap();
    assert_eq!(peak, expected);
    assert_eq!(retained, expected);
}

#[test]
fn arrow_column_import_planned_and_payload_bytes_track_chunks_and_nulls() {
    let opts = BudgetImportOptions {
        copy: true,
        nan_to_na: FloatNaNMode::Preserve,
    };
    let (_handle, budget) = tracked_budget();

    let dense = Float32Array::from(vec![1.0_f32; 1000]);
    let mut dense_import = ArrowColumnImport::new_in(opts, &budget);
    dense_import.push(make_input(&dense)).expect("push dense");
    let (dense_planned, dense_retained) = dense_import.planned_bytes().expect("dense planned");
    let (dense_payload, _) = dense_import.payload_bytes().expect("dense payload");
    let one_chunk_payload = BufferLayout::<f32>::new(1000).exact_bytes().unwrap();
    assert_eq!(dense_payload, one_chunk_payload);
    assert_eq!(dense_retained, one_chunk_payload);
    let descriptor_overhead = dense_planned - dense_payload;
    assert!(descriptor_overhead > 0, "planned_bytes must include chunk descriptor overhead");

    dense_import.push(make_input(&dense)).expect("push second dense");
    let (two_planned, two_retained) = dense_import.planned_bytes().expect("two planned");
    let (two_payload, _) = dense_import.payload_bytes().expect("two payload");
    assert_eq!(two_payload, BufferLayout::<f32>::new(2000).exact_bytes().unwrap());
    assert_eq!(two_retained, BufferLayout::<f32>::new(2000).exact_bytes().unwrap());
    assert_eq!(two_planned - two_payload, 2 * descriptor_overhead);

    let mut nullable_vals = vec![Some(1.0_f32); 1000];
    nullable_vals[0] = None;
    let nullable = Float32Array::from(nullable_vals);
    let mut null_import = ArrowColumnImport::new_in(opts, &budget);
    null_import.push(make_input(&nullable)).expect("push nullable");
    let (null_payload, _) = null_import.payload_bytes().expect("nullable payload");
    let bitmap = ValidityLayout::new(1000).exact_bytes().unwrap();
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
    assert_eq!(floats_copy - base_copy, VecLayout::<f64>::new(998).exact_bytes().unwrap() as u64);
    assert!(floats_copy >= BufferLayout::<f64>::new(1000).exact_bytes().unwrap() as u64);
    assert!(floats_copy > floats_borrow);
}

#[test]
fn import_frame_stream_bytes_separates_working_set_quote_from_payload_cap() {
    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Float64, false)]));
    let make_stream = |chunk_rows: &[usize]| {
        let batches = chunk_rows
            .iter()
            .map(|&rows| {
                let array =
                    Arc::new(Float64Array::from((0..rows).map(|i| i as f64).collect::<Vec<_>>()));
                Ok(RecordBatch::try_new(schema.clone(), vec![array]).expect("batch"))
            })
            .collect::<Vec<_>>();
        FFI_ArrowArrayStream::new(Box::new(RecordBatchIterator::new(batches, schema.clone())))
    };

    // Single-batch borrowable column: working-set quote is independent of row count.
    let single_small = import_frame_stream_bytes(&schema, &[2]);
    let single_large = import_frame_stream_bytes(&schema, &[1000]);
    assert_eq!(single_small, single_large);

    let (borrow_handle, mut borrow_budget) = capped_budget(single_large as u64);
    let borrowed = unsafe {
        import_frame_stream_in(
            make_stream(&[1000]),
            BudgetImportOptions {
                copy: false,
                nan_to_na: FloatNaNMode::Preserve,
            },
            &mut borrow_budget,
        )
    }
    .expect("published working-set quote admits single-batch borrow");
    assert_eq!(borrowed.height(), 1000);
    assert!(borrow_handle.report().peak_committed_bytes <= single_large);
    drop(borrowed);
    assert_reclaimed(&borrow_handle, 1);

    // Multi-batch stream must materialize owned storage; quote scales by exact value bytes.
    let f64_buf_1000 = BufferLayout::<f64>::new(1000).exact_bytes().unwrap();
    let multi_small = import_frame_stream_bytes(&schema, &[1, 1]);
    let multi_large = import_frame_stream_bytes(&schema, &[500, 500]);
    assert_eq!(multi_large - multi_small, VecLayout::<f64>::new(998).exact_bytes().unwrap());
    assert!(multi_large >= f64_buf_1000);
    assert!(multi_large > single_large);

    let (multi_handle, mut multi_budget) = capped_budget(multi_large as u64);
    let owned = unsafe {
        import_frame_stream_in(
            make_stream(&[500, 500]),
            BudgetImportOptions {
                copy: false,
                nan_to_na: FloatNaNMode::Preserve,
            },
            &mut multi_budget,
        )
    }
    .expect("published working-set quote admits multi-batch owned import");
    assert_eq!(owned.height(), 1000);
    assert!(multi_handle.report().peak_committed_bytes <= multi_large);
    assert!(multi_handle.committed() >= f64_buf_1000);
    drop(owned);
    assert_reclaimed(&multi_handle, f64_buf_1000);

    // A cap below the materialized column payload must fail closed with zero leak.
    let (short_handle, mut short) = capped_budget((f64_buf_1000 - 1) as u64);
    let err = unsafe {
        import_frame_stream_in(
            make_stream(&[500, 500]),
            BudgetImportOptions {
                copy: false,
                nan_to_na: FloatNaNMode::Preserve,
            },
            &mut short,
        )
    }
    .unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "expected memory refusal, got {err:?}");
    assert_eq!(short_handle.committed(), 0);
}

#[test]
fn arrow_column_import_planned_bytes_prices_capacity_and_finish_checks_ledger() {
    let opts = BudgetImportOptions {
        copy: true,
        nan_to_na: FloatNaNMode::Preserve,
    };
    let (handle_a, budget_a) = tracked_budget();
    let (handle_b, mut budget_b) = tracked_budget();

    let chunk = Float32Array::from(vec![1.0_f32; 8]);
    let mut import = ArrowColumnImport::new_in(opts, &budget_a);
    import.push(make_input(&chunk)).expect("push 1");
    import.push(make_input(&chunk)).expect("push 2");
    import.push(make_input(&chunk)).expect("push 3");

    // 3 pushes grow the chunk directory capacity to 4; planned_bytes must price capacity, not len.
    let (planned, _) = import.planned_bytes().expect("planned");
    let (payload, _) = import.payload_bytes().expect("payload");
    assert_eq!(planned - payload, VecLayout::<ArrowInput>::new(4).exact_bytes().unwrap());

    // finish must enforce mandatory ledger_id match (V-04).
    let mut foreign_scope = budget_b.scope();
    let err = import.finish(&mut foreign_scope).unwrap_err();
    assert!(matches!(err, VolasError::Value(_)), "expected cross-ledger refusal, got {err:?}");
    drop(foreign_scope);
    assert_eq!(handle_a.committed(), 0);
    assert_eq!(handle_b.committed(), 0);
}

#[test]
fn stream_export_holds_first_schema_credit_across_shared_ledger_drain() {
    let (handle, mut export_budget) = capped_budget(64 * 1024);
    let mut sibling_budget = handle.open_budget();
    let mut stream = frame_to_c_stream_in_budget(
        &["x".into(), "y".into()],
        &[Column::f64(vec![1.0, 2.0]), Column::i64(vec![3, 4])],
        2,
        &mut export_budget,
    )
    .expect("export stream");

    // Drain every remaining byte on the shared ledger before calling get_schema (V-10).
    let remaining = (handle.limit() - handle.committed()) as usize;
    let drain = {
        let mut scope = sibling_budget.scope();
        let held = {
            let mut sink = scope.sink("shared ledger drain");
            sink.vec::<u8>(remaining).expect("drain remaining headroom")
        };
        scope.commit();
        held
    };
    assert_eq!(handle.committed(), handle.limit());

    let mut ffi_schema = FFI_ArrowSchema::empty();
    let get_schema = stream.get_schema.expect("get_schema callback");
    // SAFETY: `stream` is live and `ffi_schema` is an empty output slot.
    let rc = unsafe { get_schema(&mut stream, &mut ffi_schema) };
    assert_eq!(rc, 0, "first get_schema must use pre-funded credit without ENOMEM");
    drop(ffi_schema);
    drop(stream);
    drop(drain);
    assert_reclaimed(&handle, 1);
}

#[test]
fn borrowed_column_funds_keepalive_arc_metadata_and_standalone_float_as_na_refuses_below_floor() {
    // V-09 / M10: borrowed column charges keepalive Arc metadata on the caller's ledger.
    let keepalive = ArcLayout::<arrow_buffer::Buffer>::new().exact_bytes().unwrap();
    let (handle, mut budget) = tracked_budget();
    let arr = Float64Array::from(vec![1.0_f64; 1024]);
    let mut import = ArrowColumnImport::new_in(
        BudgetImportOptions {
            copy: false,
            nan_to_na: FloatNaNMode::Preserve,
        },
        &budget,
    );
    import.push(make_input(&arr)).unwrap();
    let col = {
        let mut scope = budget.scope();
        let col = import.finish(&mut scope).unwrap();
        scope.commit();
        col
    };
    assert!(handle.committed() >= keepalive);
    drop(col);
    assert_reclaimed(&handle, keepalive);

    // V-15 cat (a): owned Float64 + AsNA refuses below BufferLayout::<f64> floor from metadata.
    let floor = BufferLayout::<f64>::new(1024).exact_bytes().unwrap() as u64;
    let err = make_input(&arr)
        .into_column(ImportOptions {
            copy: true,
            max_bytes: Some(floor - 1),
            nan_to_na: FloatNaNMode::AsNA,
        })
        .unwrap_err();
    assert!(matches!(err, VolasError::Value(_)), "expected cap refusal, got {err:?}");
}
