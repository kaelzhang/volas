//! Boundary tests for Arrow standalone borrow caps, planned_bytes / payload_bytes
//! pricing, M10 borrowed exclusion, and copy-vs-borrow scaling.

mod support;

use std::ffi::c_void;
use std::sync::Arc;

use arrow_array::ffi::to_ffi;
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::{Array, Float32Array, Float64Array, RecordBatch, RecordBatchIterator, StringArray};
use arrow_schema::{DataType, Field, Schema};
use support::{
    ar7_capped_budget, ar7_capped_budget_with_quantum, ar7_tracked_budget, assert_ar7_cap_bounded,
    assert_ar7_reclaimed,
};
use volas_arrow::{
    frame_to_c_stream_in_budget, import_frame_stream, import_frame_stream_bytes,
    import_frame_stream_in, ArrowColumnImport, ArrowInput, BudgetImportOptions, FFI_ArrowSchema,
    ImportOptions,
};
use volas_core::{Column, ColumnView, FloatNaNMode, MemoryRefusalOrigin, VolasError};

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
    // M10: borrowed float payload is ExcludedProducer (0 bytes); rebuilt AsNA
    // validity bitmap for 2 rows is 1 u64 word = 8 bytes.
    let total = (2usize.div_ceil(64) * std::mem::size_of::<u64>()) as u64;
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
            .expect("exact validity bytes covers 2 rows");
        match col.view() {
            ColumnView::F32(b, _) => assert!(b.is_excluded_producer()),
            ColumnView::F64(b, _) => assert!(b.is_excluded_producer()),
            other => panic!("unexpected dtype: {other:?}"),
        }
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
    let expected = ((6 + 1) * std::mem::size_of::<i64>() + 6 * 1000) as u128;
    assert_eq!(peak, expected);
    assert_eq!(retained, expected);
}

#[test]
fn arrow_column_import_planned_and_payload_bytes_track_chunks_and_nulls() {
    let opts = BudgetImportOptions {
        copy: true,
        nan_to_na: FloatNaNMode::Preserve,
    };
    let budget = ar7_tracked_budget();

    let dense = Float32Array::from(vec![1.0_f32; 1000]);
    let mut dense_import = ArrowColumnImport::new_funded(opts, &budget);
    dense_import.push(make_input(&dense)).expect("push dense");
    let (dense_planned, dense_retained) = dense_import.planned_bytes().expect("dense planned");
    let (dense_payload, _) = dense_import.payload_bytes().expect("dense payload");
    let one_chunk_payload = (1000 * std::mem::size_of::<f32>()) as u128;
    assert_eq!(dense_payload, one_chunk_payload);
    assert_eq!(dense_retained, one_chunk_payload);
    let descriptor_overhead = dense_planned - dense_payload;
    assert_eq!(descriptor_overhead, std::mem::size_of::<ArrowInput>() as u128);

    dense_import.push(make_input(&dense)).expect("push second dense");
    let (two_planned, two_retained) = dense_import.planned_bytes().expect("two planned");
    let (two_payload, _) = dense_import.payload_bytes().expect("two payload");
    assert_eq!(two_payload, (2000 * std::mem::size_of::<f32>()) as u128);
    assert_eq!(two_retained, (2000 * std::mem::size_of::<f32>()) as u128);
    assert_eq!(two_planned - two_payload, 2 * descriptor_overhead);

    let mut nullable_vals = vec![Some(1.0_f32); 1000];
    nullable_vals[0] = None;
    let nullable = Float32Array::from(nullable_vals);
    let mut null_import = ArrowColumnImport::new_funded(opts, &budget);
    null_import.push(make_input(&nullable)).expect("push nullable");
    let (null_payload, _) = null_import.payload_bytes().expect("nullable payload");
    let bitmap = (1000usize.div_ceil(64) * std::mem::size_of::<u64>()) as u128;
    assert_eq!(null_payload - dense_payload, bitmap);

    drop((dense_import, null_import));
    assert_ar7_reclaimed(&budget, 1);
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
    let mut high = (rows as u64) * 8 + 256 * 1024;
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
    let floats_borrow = exact_stream_cap(100_000, false);
    let base_copy = exact_stream_cap(2, true);
    let floats_copy = exact_stream_cap(100_000, true);
    // M10: borrowed payload does not scale the stream cap regardless of row count.
    assert_eq!(floats_borrow, base_borrow);
    // Owned copy scales with the exact quantized payload delta and exceeds borrow cap.
    let q = volas_core::budget::DEFAULT_QUANTUM_BYTES;
    let expected_delta = (100_000u64 * 8).div_ceil(q) * q - (2u64 * 8).div_ceil(q) * q;
    assert_eq!(floats_copy - base_copy, expected_delta);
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

    let mut borrow_budget = ar7_capped_budget_with_quantum(single_large as u64 + 4096, 64);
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
    let ColumnView::F64(vals, _) = borrowed.columns()[0].view() else {
        panic!("expected f64");
    };
    assert!(vals.is_excluded_producer());
    assert_ar7_cap_bounded(&borrow_budget);
    drop(borrowed);
    assert_ar7_reclaimed(&borrow_budget, 1);

    // Multi-batch stream must materialize owned storage; quote scales by exact value bytes.
    let f64_buf_1000 = (1000 * std::mem::size_of::<f64>()) as u128;
    let multi_small = import_frame_stream_bytes(&schema, &[1, 1]);
    let multi_large = import_frame_stream_bytes(&schema, &[500, 500]);
    assert_eq!(multi_large - multi_small, (998 * std::mem::size_of::<f64>()) as u128);
    assert!(multi_large >= f64_buf_1000);
    assert!(multi_large > single_large);

    let mut multi_budget = ar7_capped_budget_with_quantum(multi_large as u64 + 4096, 64);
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
    assert_ar7_cap_bounded(&multi_budget);
    assert!(u128::from(multi_budget.report().reserved_bytes) >= f64_buf_1000);
    drop(owned);
    assert_ar7_reclaimed(&multi_budget, f64_buf_1000 as u64);

    // A cap below the materialized column payload must fail closed with zero leak.
    let mut short = ar7_capped_budget((f64_buf_1000 - 1) as u64);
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
    assert!(
        matches!(err, VolasError::Memory(ref f) if f.origin == MemoryRefusalOrigin::ExplicitCap),
        "expected explicit cap Memory refusal, got {err:?}"
    );
    assert_eq!(short.report().reserved_bytes, 0);
    assert!(short.report().refusal_count >= 1);
}

#[test]
fn arrow_column_import_planned_bytes_prices_capacity_and_finish_checks_ledger() {
    let opts = BudgetImportOptions {
        copy: true,
        nan_to_na: FloatNaNMode::Preserve,
    };
    let budget_a = ar7_tracked_budget();
    let budget_b = ar7_tracked_budget();

    let chunk = Float32Array::from(vec![1.0_f32; 8]);
    let mut import = ArrowColumnImport::new_funded(opts, &budget_a);
    import.push(make_input(&chunk)).expect("push 1");
    import.push(make_input(&chunk)).expect("push 2");
    import.push(make_input(&chunk)).expect("push 3");

    // 3 pushes grow the chunk directory capacity to 4; planned_bytes must price capacity, not len.
    let (planned, _) = import.planned_bytes().expect("planned");
    let (payload, _) = import.payload_bytes().expect("payload");
    assert_eq!(planned - payload, (4 * std::mem::size_of::<ArrowInput>()) as u128);

    // finish_funded must enforce mandatory ledger_id match (V-04).
    let err = import.finish_funded(&budget_b).unwrap_err();
    assert!(matches!(err, VolasError::Value(_)), "expected cross-ledger refusal, got {err:?}");
    assert_eq!(budget_a.report().reserved_bytes, 0);
    assert_eq!(budget_b.report().reserved_bytes, 0);
}

#[test]
fn stream_export_holds_first_schema_credit_across_shared_ledger_drain() {
    let mut export_budget = ar7_capped_budget_with_quantum(64 * 1024, 1);
    let sibling_budget = export_budget.clone();
    let mut stream = frame_to_c_stream_in_budget(
        &["x".into(), "y".into()],
        &[Column::f64(vec![1.0, 2.0]), Column::i64(vec![3, 4])],
        2,
        &mut export_budget,
    )
    .expect("export stream");

    // Drain every byte remaining on the shared ledger before calling get_schema (V-10).
    let remaining = export_budget.limit() - export_budget.report().reserved_bytes;
    let drain = sibling_budget
        .try_reserve(u128::from(remaining), "shared ledger drain")
        .expect("drain remaining headroom");
    assert_eq!(export_budget.report().reserved_bytes, export_budget.limit());

    let mut ffi_schema = FFI_ArrowSchema::empty();
    let get_schema = stream.get_schema.expect("get_schema callback");
    // SAFETY: `stream` is live and `ffi_schema` is an empty output slot.
    let rc = unsafe { get_schema(&mut stream, &mut ffi_schema) };
    assert_eq!(rc, 0, "first get_schema must use pre-funded credit without ENOMEM");
    drop(ffi_schema);
    drop(stream);
    drop(drain);
    assert_ar7_reclaimed(&export_budget, 1);
}

#[test]
fn borrowed_column_is_excluded_producer_and_standalone_float_as_na_refuses_below_floor() {
    // M10 / AR7-13: borrowed dense producer payload is ExcludedProducer (0 retained bytes),
    // while newly generated AsNA validity masks remain charged.
    let budget = ar7_tracked_budget();
    let arr = Float64Array::from(vec![1.0_f64; 1024]);
    let mut import = ArrowColumnImport::new_funded(
        BudgetImportOptions {
            copy: false,
            nan_to_na: FloatNaNMode::Preserve,
        },
        &budget,
    );
    import.push(make_input(&arr)).unwrap();
    let col = import.finish_funded(&budget).unwrap();
    let ColumnView::F64(values, _) = col.view() else { panic!("expected f64") };
    assert!(values.is_excluded_producer());
    assert_eq!(budget.report().reserved_bytes, 0);
    drop(col);
    assert_ar7_reclaimed(&budget, 1);

    // Borrowed float with NaN under AsNA: values stay ExcludedProducer, mask is charged.
    let mut with_nan = vec![1.0_f64; 1024];
    with_nan[17] = f64::NAN;
    let nan_arr = Float64Array::from(with_nan);
    let mask_budget = ar7_tracked_budget();
    let mut mask_import = ArrowColumnImport::new_funded(
        BudgetImportOptions {
            copy: false,
            nan_to_na: FloatNaNMode::AsNA,
        },
        &mask_budget,
    );
    mask_import.push(make_input(&nan_arr)).unwrap();
    let masked_col = mask_import.finish_funded(&mask_budget).unwrap();
    let expected_mask = (1024usize.div_ceil(64) * std::mem::size_of::<u64>()) as u64;
    let ColumnView::F64(mvals, _) = masked_col.view() else { panic!("expected f64") };
    assert!(mvals.is_excluded_producer());
    assert!(mask_budget.report().reserved_bytes >= expected_mask);
    assert!(mask_budget.report().reserved_bytes < 1024 * 8);
    drop(masked_col);
    assert_ar7_reclaimed(&mask_budget, expected_mask);

    // M16(a): owned Float64 + AsNA refuses below the metadata value floor (1024 * 8).
    let floor = (1024 * std::mem::size_of::<f64>()) as u64;
    let err = make_input(&arr)
        .into_column(ImportOptions {
            copy: true,
            max_bytes: Some(floor - 1),
            nan_to_na: FloatNaNMode::AsNA,
        })
        .unwrap_err();
    assert!(matches!(err, VolasError::Value(_)), "expected cap refusal, got {err:?}");
}
