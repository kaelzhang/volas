//! Export bitmap coverage (Boolean values + non-borrowable validity),
//! fallible keepalive OOM teardown-before-refund ordering, and C-Data release reclamation.

mod support;
#[path = "support/ffi_helpers.rs"]
mod ffi_helpers;

use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use arrow_array::ffi::{to_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::{Array, Float64Array};
use arrow_buffer::{Buffer as ArrowBuf, ScalarBuffer};
use support::{
    ar7_capped_budget, ar7_tracked_budget, assert_ar7_cap_bounded, assert_ar7_reclaimed,
};
use volas_arrow::{column_to_c_data_in, ArrowColumnImport, ArrowInput, BudgetImportOptions};
use volas_core::budget::{KeepAlive, LeaseBag, MemoryBudget, MemoryHold};
use volas_core::test_support::{
    measure, refuse_next_layout, refuse_nth_allocation, CountingAllocator,
};
use volas_core::{
    Buffer, Column, DType, FloatNaNMode, MemoryRefusalOrigin, StrBuffer, Validity, VolasError,
};

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[test]
fn stream_export_shares_bitmap_capacity_for_aliased_columns() {
    use arrow_array::cast::AsArray;
    use arrow_array::ffi_stream::ArrowArrayStreamReader;

    const ROWS: usize = 8192;
    let bools = || {
        Column::bool_with(
            vec![true; ROWS],
            Validity::from_valid_iter(ROWS, (0..ROWS).map(|row| row != 2)).unwrap(),
        )
        .unwrap()
    };
    let shared = bools();
    let names = ["first".into(), "second".into()];
    let mut shared_budget = ar7_tracked_budget();
    let mut distinct_budget = ar7_tracked_budget();
    let shared_stream = volas_arrow::frame_to_c_stream_in_budget(
        &names,
        &[shared.clone(), shared],
        ROWS,
        &mut shared_budget,
    )
    .unwrap();
    let distinct_stream = volas_arrow::frame_to_c_stream_in_budget(
        &names,
        &[bools(), bools()],
        ROWS,
        &mut distinct_budget,
    )
    .unwrap();
    assert!(shared_budget.report().reserved_bytes < distinct_budget.report().reserved_bytes);

    for stream in [shared_stream, distinct_stream] {
        let batch = ArrowArrayStreamReader::try_new(stream)
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        for column in batch.columns() {
            let array = column.as_boolean();
            assert_eq!(array.len(), ROWS);
            assert_eq!(array.null_count(), 1);
            assert!(array.value(0) && array.is_null(2));
        }
    }
    assert_ar7_reclaimed(&shared_budget, (ROWS / 8) as u64);
    assert_ar7_reclaimed(&distinct_budget, (2 * ROWS / 8) as u64);
}

#[test]
fn aliased_nullable_floats_share_the_export_mask_after_append() {
    let values = || {
        let validity =
            Validity::from_valid_iter(8192, (0..8192).map(|row| row != 2)).unwrap();
        let mut column = Column::f64_with(vec![1.0; 8192], validity).unwrap();
        let b = ar7_tracked_budget();
        let mut res = b.try_reserve(0, "na").unwrap();
        let na = Column::na_of_funded(DType::F64, 1, &mut res).unwrap();
        column.append_funded(&na, &b).unwrap();
        column
    };
    let first = values();
    let names = ["first".into(), "second".into()];
    let mut shared_budget = ar7_tracked_budget();
    let mut distinct_budget = ar7_tracked_budget();
    let shared = volas_arrow::frame_to_c_stream_in_budget(
        &names,
        &[first.clone(), first],
        8193,
        &mut shared_budget,
    )
    .unwrap();
    let distinct = volas_arrow::frame_to_c_stream_in_budget(
        &names,
        &[values(), values()],
        8193,
        &mut distinct_budget,
    )
    .unwrap();
    assert!(shared_budget.report().reserved_bytes < distinct_budget.report().reserved_bytes);
    for stream in [shared, distinct] {
        let frame = unsafe {
            volas_arrow::import_frame_stream(stream, volas_arrow::ImportOptions::default())
        }
        .unwrap();
        assert_eq!(frame.height(), 8193);
        for column in frame.columns() {
            assert!(column.is_valid(8191) && !column.is_valid(8192));
        }
    }
    assert_ar7_reclaimed(&shared_budget, 1);
    assert_ar7_reclaimed(&distinct_budget, 1);
}

#[test]
fn export_retains_validity_after_the_source_appends_and_drops() {
    let validity = Validity::from_valid_iter(65, (0..65).map(|row| row != 2)).unwrap();
    let mut column = Column::f64_with(vec![1.0; 65], validity).unwrap();
    let exported = ffi_helpers::column_to_arrow(&column).unwrap();
    let b = ar7_tracked_budget();
    let mut res = b.try_reserve(0, "na").unwrap();
    let na = Column::na_of_funded(DType::F64, 1, &mut res).unwrap();
    column.append_funded(&na, &b).unwrap();
    drop(column);
    assert_eq!(exported.len(), 65);
    assert_eq!(exported.null_count(), 1);
    assert!(exported.is_null(2) && exported.is_valid(64));
}

#[test]
fn c_data_float_export_keeps_values_and_owner() {
    for dtype in [DType::F64, DType::F32] {
        for values in [
            vec![-0., f64::INFINITY, f64::NEG_INFINITY],
            vec![1., f64::NAN, 3.],
        ] {
            let expected = Column::f64(values.clone())
                .astype(volas_core::CastTarget::DType(dtype))
                .unwrap();
            let col = Column::f64(values)
                .astype(volas_core::CastTarget::DType(dtype))
                .unwrap();
            let (mut array, schema) = volas_arrow::column_to_c_data(&col).unwrap();
            drop(col);
            // SAFETY: the fresh C-Data pair owns its buffers even after the source drops.
            let back = unsafe {
                ffi_helpers::column_from_c_capsules_with(
                    (&mut array as *mut FFI_ArrowArray).cast(),
                    (&schema as *const FFI_ArrowSchema).cast(),
                    volas_arrow::ImportOptions::default(),
                )
            }
            .unwrap();
            assert!(back.equals(&expected));
            assert_eq!(back.get_f64(0).to_bits(), expected.get_f64(0).to_bits());
            assert_eq!(back.has_nan(), expected.has_nan());
        }
    }
}

#[test]
fn dense_float_export_space_is_independent_of_row_count() {
    // Warm up one-time process statics (no-op Allocation OnceLock) before comparing counts.
    let _ = volas_arrow::column_to_c_data(&Column::f64(vec![1.0])).unwrap();
    for dtype in [DType::F64, DType::F32] {
        let export = |rows| {
            let c = Column::f64(vec![1.; rows])
                .astype(volas_core::CastTarget::DType(dtype))
                .unwrap();
            let ((array, schema), _, bytes) = measure(|| volas_arrow::column_to_c_data(&c).unwrap());
            let data = unsafe { arrow_array::ffi::from_ffi(array, &schema) }.unwrap();
            assert_eq!(data.null_count(), 0);
            assert!(data.nulls().is_none());
            assert_eq!(data.len(), rows);
            bytes
        };
        assert_eq!(export(1000), export(100_000));
    }
}

#[test]
fn export_uses_validity_without_scanning_nan_facts() {
    let owned = Column::f64(vec![-0., 1.]);
    assert_eq!(owned.known_has_nan(), None);
    assert_eq!(ffi_helpers::column_to_arrow(&owned).unwrap().null_count(), 0);
    assert_eq!(owned.known_has_nan(), None);
    assert!(!owned.has_nan());
    assert_eq!(owned.known_has_nan(), Some(false));

    let backing = vec![-0f64, f64::NAN];
    let ptr = NonNull::new(backing.as_ptr() as *mut f64).unwrap();
    let ka = KeepAlive::try_new(backing, MemoryHold::empty(), LeaseBag::empty(), "test foreign")
        .unwrap();
    // SAFETY: `ka` retains the immutable backing vector for the buffer's lifetime.
    let buffer = unsafe { Buffer::try_from_foreign_excluded(ptr, 2, ka).unwrap() };
    let c = Column::from_f64_buffer(buffer.clone(), Validity::dense()).unwrap();
    assert_eq!(ffi_helpers::column_to_arrow(&c).unwrap().null_count(), 0);
    assert_eq!(c.known_has_nan(), None);
    let a = ffi_helpers::column_to_arrow(&c).unwrap();
    assert_eq!(a.null_count(), 0);
    assert!(!a.is_null(1));
    let floats = a.as_any().downcast_ref::<Float64Array>().unwrap();
    assert_eq!(floats.value(1).to_bits(), f64::NAN.to_bits());
    drop(a);
    assert_eq!(c.known_has_nan(), None);

    let fill = Column::f64(vec![7.0]);
    let fill_missing = |source: &Column| {
        let budget = ar7_tracked_budget();
        source
            .plan_replace(|i| !source.is_valid(i), || Ok::<_, std::convert::Infallible>(fill.clone()))
            .unwrap()
            .unwrap()
            .run_funded(&budget)
            .unwrap()
    };
    let filled = fill_missing(&c);
    assert_eq!(filled.as_f64().unwrap()[0].to_bits(), (-0f64).to_bits());
    assert_eq!(filled.as_f64().unwrap()[1].to_bits(), f64::NAN.to_bits());
    assert_eq!(ffi_helpers::column_to_arrow(&c).unwrap().null_count(), 0);
    assert_eq!(c.known_has_nan(), None);

    let missing = Validity::from_valid_iter(2, [true, false]).unwrap();
    let nullable = Column::from_f64_buffer(buffer, missing).unwrap();
    let a = ffi_helpers::column_to_arrow(&nullable).unwrap();
    assert_eq!(a.null_count(), 1);
    assert!(a.is_null(1));
    assert_eq!(fill_missing(&nullable).get_f64(1), 7.);
}

#[test]
fn the_c_schema_is_read_from_the_dtype_alone() {
    let n = 100_000;
    let missing_every_other = || Validity::from_valid_iter(n, (0..n).map(|i| i % 2 == 0)).unwrap();
    let columns = [
        Column::f64((0..n).map(|i| if i % 2 == 0 { f64::NAN } else { 1. }).collect()),
        Column::f64(vec![f64::NAN; n])
            .astype(volas_core::CastTarget::DType(DType::F32))
            .unwrap(),
        Column::from_bool_buffer(Buffer::from_vec(vec![true; n]), missing_every_other()).unwrap(),
        Column::i64_with(vec![1; n], missing_every_other()).unwrap(),
        Column::i64_with(vec![1; n], missing_every_other())
            .unwrap()
            .astype(volas_core::CastTarget::DType(DType::I32))
            .unwrap(),
        Column::from_datetime_buffer(
            Buffer::from_vec(vec![i64::MIN; n]),
            Validity::from_valid_iter(n, std::iter::repeat_n(false, n)).unwrap(),
        )
        .unwrap(),
        Column::from_str_buffer(
            StrBuffer::from_vec(vec!["a".to_string(); n]),
            missing_every_other(),
        )
        .unwrap(),
    ];
    assert_eq!(
        columns.iter().map(Column::dtype).collect::<Vec<_>>(),
        DType::ALL
    );
    for col in &columns {
        let (schema, _, bytes) = measure(|| volas_arrow::column_to_c_schema(col));
        assert!(bytes < 1024, "{}: {bytes} bytes", col.dtype());
        let described = arrow_schema::DataType::try_from(&schema.unwrap()).unwrap();
        assert_eq!(&described, ffi_helpers::column_to_arrow(col).unwrap().data_type());
    }
}

#[test]
fn c_stream_callbacks_reject_null_and_released_handles() {
    use arrow_array::ffi_stream::FFI_ArrowArrayStream;

    let mut budget = ar7_tracked_budget();
    let names = ["x".to_string()];
    let columns = [Column::f64(vec![1.0, 2.0])];
    let mut stream =
        volas_arrow::frame_to_c_stream_in_budget(&names, &columns, 2, &mut budget).unwrap();

    let get_schema = stream.get_schema.expect("stream exports get_schema");
    let get_next = stream.get_next.expect("stream exports get_next");
    let get_last_error = stream.get_last_error.expect("stream exports get_last_error");
    let release = stream.release.expect("stream exports release");

    let mut schema_out = FFI_ArrowSchema::empty();
    let mut array_out = FFI_ArrowArray::empty();

    unsafe {
        assert_eq!(get_schema(std::ptr::null_mut(), &mut schema_out), 22);
        assert_eq!(get_next(std::ptr::null_mut(), &mut array_out), 22);
        assert!(get_last_error(std::ptr::null_mut()).is_null());
        release(std::ptr::null_mut());

        assert_eq!(get_schema(&mut stream, std::ptr::null_mut()), 22);
        assert_eq!(get_next(&mut stream, std::ptr::null_mut()), 22);
        assert!(budget.report().reserved_bytes > 0);

        release(&mut stream);
        assert!(stream.private_data.is_null());
        assert_ar7_reclaimed(&budget, 1);

        // Releasing an already-released or zeroed stream must be a safe no-op.
        release(&mut stream);
        assert_eq!(get_schema(&mut stream, &mut schema_out), 22);
        assert_eq!(get_next(&mut stream, &mut array_out), 22);
        assert!(get_last_error(&mut stream).is_null());

        let mut zeroed = FFI_ArrowArrayStream::empty();
        release(&mut zeroed);
        assert_eq!(get_schema(&mut zeroed, &mut schema_out), 22);
        assert_eq!(get_next(&mut zeroed, &mut array_out), 22);
        assert!(get_last_error(&mut zeroed).is_null());
    }
}

#[test]
fn export_covers_packed_boolean_and_non_borrowable_prefix_validity_bitmaps() {
    // AR7-10: Boolean value bitmaps AND repacked validity bitmaps whenever
    // `borrowed_validity(validity)` is `None` (e.g. contiguous aligned `Prefix`
    // validity!) must be reserved before allocation and reclaimed on release.
    const ROWS: usize = 65_536;
    const BITMAP_BYTES: u64 = (ROWS / 64 * 8) as u64; // 8192 bytes

    // 1. Contiguous aligned f64 column with Prefix validity (`contiguous_words() == None`).
    let prefix_val = Validity::missing_prefix(ROWS, 128);
    assert!(prefix_val.contiguous_words().is_none());
    let f64_prefix = Column::f64_with(vec![1.5; ROWS], prefix_val.clone()).unwrap();

    let mut tight_f64 = ar7_capped_budget(BITMAP_BYTES - 1);
    let err = column_to_c_data_in(&f64_prefix, &mut tight_f64).unwrap_err();
    assert!(
        matches!(err, VolasError::Memory(ref f) if f.origin == MemoryRefusalOrigin::ExplicitCap),
        "prefix validity bitmap must be refused below {BITMAP_BYTES}: {err:?}"
    );
    assert_eq!(tight_f64.report().reserved_bytes, 0);

    let mut ok_f64 = ar7_tracked_budget();
    let (exported, _, alloc_bytes) = measure(|| column_to_c_data_in(&f64_prefix, &mut ok_f64).unwrap());
    assert!(alloc_bytes >= BITMAP_BYTES as usize);
    assert!(ok_f64.report().reserved_bytes >= BITMAP_BYTES);
    assert_ar7_cap_bounded(&ok_f64);
    drop(exported);
    assert_ar7_reclaimed(&ok_f64, BITMAP_BYTES);

    // 2. Boolean column with Prefix validity: BOTH value bitmap AND validity bitmap (2 * 8192 bytes).
    let bool_prefix = Column::bool_with(vec![true; ROWS], prefix_val).unwrap();
    let mut tight_bool = ar7_capped_budget(2 * BITMAP_BYTES - 1);
    let err = column_to_c_data_in(&bool_prefix, &mut tight_bool).unwrap_err();
    assert!(
        matches!(err, VolasError::Memory(ref f) if f.origin == MemoryRefusalOrigin::ExplicitCap),
        "bool + prefix validity must be refused below {}: {err:?}",
        2 * BITMAP_BYTES
    );
    assert_eq!(tight_bool.report().reserved_bytes, 0);

    let mut ok_bool = ar7_tracked_budget();
    let (exported, _, alloc_bytes) = measure(|| column_to_c_data_in(&bool_prefix, &mut ok_bool).unwrap());
    assert!(alloc_bytes >= (2 * BITMAP_BYTES) as usize);
    assert!(ok_bool.report().reserved_bytes >= 2 * BITMAP_BYTES);
    assert_ar7_cap_bounded(&ok_bool);
    drop(exported);
    assert_ar7_reclaimed(&ok_bool, 2 * BITMAP_BYTES);
}

#[test]
fn export_keepalive_retains_backing_owner_and_serving_leases_until_release() {
    let budget_a = ar7_tracked_budget();
    let budget_b = ar7_tracked_budget();
    let mut budget_c = ar7_tracked_budget();

    // Build an owned column on `budget_a`, then admit a serving lease onto `budget_b`.
    let mut res_a = budget_a.try_reserve(0, "backing").unwrap();
    let mut col = Column::na_of_funded(DType::I64, 1024, &mut res_a).unwrap();
    drop(res_a);
    assert!(budget_a.report().reserved_bytes >= 1024 * 8);

    col.admit_on(&budget_b, "serving").unwrap();
    assert!(budget_b.report().reserved_bytes >= 1024 * 8);

    // Export on `budget_c` and drop the Rust `Column`: all three ledgers must stay live!
    let exported = column_to_c_data_in(&col, &mut budget_c).unwrap();
    drop(col);
    assert!(budget_a.report().reserved_bytes >= 1024 * 8);
    assert!(budget_b.report().reserved_bytes >= 1024 * 8);
    assert!(budget_c.report().reserved_bytes > 0);

    // Consumer release callback drops keepalive -> all three ledgers refund to 0!
    drop(exported);
    assert_ar7_reclaimed(&budget_a, 1024 * 8);
    assert_ar7_reclaimed(&budget_b, 1024 * 8);
    assert_ar7_reclaimed(&budget_c, 1);
}

#[test]
fn injected_oom_in_import_keepalive_destroys_producer_before_refund() {
    struct WatchedProducer {
        values: [f64; 2],
        budget: MemoryBudget,
        releases: Arc<AtomicUsize>,
        saw_reserved_on_drop: Arc<AtomicBool>,
    }
    impl Drop for WatchedProducer {
        fn drop(&mut self) {
            self.releases.fetch_add(1, Ordering::SeqCst);
            if self.budget.report().reserved_bytes > 0 {
                self.saw_reserved_on_drop.store(true, Ordering::SeqCst);
            }
        }
    }

    let mut saw_keepalive_teardown_before_refund = false;
    let mut failures = 0usize;
    for ordinal in 1..=16 {
        let budget = ar7_tracked_budget();
        let releases = Arc::new(AtomicUsize::new(0));
        let saw_reserved = Arc::new(AtomicBool::new(false));
        let owner = Arc::new(WatchedProducer {
            values: [1.0, f64::NAN],
            budget: budget.clone(),
            releases: releases.clone(),
            saw_reserved_on_drop: saw_reserved.clone(),
        });
        let ptr = NonNull::from(&owner.values[0]).cast::<u8>();
        let buf = unsafe { ArrowBuf::from_custom_allocation(ptr, size_of::<[f64; 2]>(), owner) };
        let arr = Float64Array::new(ScalarBuffer::new(buf, 0, 2), None);
        let (mut ffi_array, ffi_schema) = to_ffi(&arr.to_data()).unwrap();
        let input = unsafe {
            ArrowInput::from_c_capsules(
                (&mut ffi_array as *mut FFI_ArrowArray).cast(),
                (&ffi_schema as *const FFI_ArrowSchema).cast(),
            )
        }
        .unwrap();
        drop(arr);

        let mut import = ArrowColumnImport::new_funded(
            BudgetImportOptions {
                copy: false,
                nan_to_na: FloatNaNMode::AsNA,
            },
            &budget,
        );
        import.push(input).unwrap();

        let (result, fired) = refuse_nth_allocation(ordinal, || import.finish_funded(&budget));
        if !fired {
            let col = result.expect("unfired ordinal must succeed");
            drop(col);
            assert_eq!(releases.load(Ordering::SeqCst), 1);
            assert_eq!(budget.report().reserved_bytes, 0);
            break;
        }
        failures += 1;
        let err = result.unwrap_err();
        assert!(
            matches!(err, VolasError::Memory(ref f) if f.origin == MemoryRefusalOrigin::Allocator),
            "ordinal {ordinal}: expected Allocator OOM, got {err:?}"
        );
        assert_eq!(releases.load(Ordering::SeqCst), 1, "ordinal {ordinal}: producer leaked");
        assert_eq!(budget.report().reserved_bytes, 0, "ordinal {ordinal}: budget leaked");
        if saw_reserved.load(Ordering::SeqCst) {
            saw_keepalive_teardown_before_refund = true;
        }
    }
    assert!(failures >= 4, "expected fallible OOM coverage across validity & keepalive");
    assert!(
        saw_keepalive_teardown_before_refund,
        "producer must drop strictly before debit refund on import keepalive OOM"
    );
}

#[test]
fn injected_oom_in_export_keepalive_destroys_bitmaps_before_refund() {
    struct TeardownProbe {
        budget: MemoryBudget,
        saw_reserved_on_drop: Arc<AtomicBool>,
    }
    impl Drop for TeardownProbe {
        fn drop(&mut self) {
            if self.budget.report().reserved_bytes > 0 {
                self.saw_reserved_on_drop.store(true, Ordering::SeqCst);
            }
        }
    }

    // 1. Direct KeepAlive::try_from_reservation OOM: payload drops strictly BEFORE reservation refunds.
    {
        let budget = ar7_tracked_budget();
        let res = budget.try_reserve(8192, "Arrow export bitmap").unwrap();
        let saw_reserved = Arc::new(AtomicBool::new(false));
        let probe = TeardownProbe {
            budget: budget.clone(),
            saw_reserved_on_drop: saw_reserved.clone(),
        };
        let (result, fired) = refuse_nth_allocation(1, || {
            KeepAlive::try_from_reservation(probe, res, LeaseBag::empty(), "Arrow export bitmap")
        });
        assert!(fired);
        assert!(matches!(
            result,
            Err(VolasError::Memory(ref f)) if f.origin == MemoryRefusalOrigin::Allocator
        ));
        assert!(
            saw_reserved.load(Ordering::SeqCst),
            "payload must be destroyed strictly BEFORE reservation refunds on keepalive OOM"
        );
        assert_eq!(budget.report().reserved_bytes, 0);
    }

    // 2. OOM at keepalives Vec (alloc #1) and SchemaRelease try_box (alloc #2) in column_to_c_data_in.
    const ROWS: usize = 65_537;
    const BITMAP_BYTES: usize = ROWS.div_ceil(64) * 8; // 8200 bytes (unique layout size)
    let bool_col = Column::bool_with(vec![true; ROWS], Validity::missing_prefix(ROWS, 5)).unwrap();
    let f64_prefix = Column::f64_with(vec![2.0; ROWS], Validity::missing_prefix(ROWS, 5)).unwrap();
    for ordinal in [1, 2] {
        let mut budget = ar7_tracked_budget();
        let (res, fired) =
            refuse_nth_allocation(ordinal, || column_to_c_data_in(&bool_col, &mut budget));
        assert!(fired, "ordinal {ordinal} refusal must fire");
        assert!(matches!(
            res,
            Err(VolasError::Memory(ref f)) if f.origin == MemoryRefusalOrigin::Allocator
        ));
        assert_eq!(budget.report().reserved_bytes, 0);
    }

    // 3. OOM at packed Boolean value bitmap and repacked Prefix validity bitmap.
    for col in [&bool_col, &f64_prefix] {
        let mut budget = ar7_tracked_budget();
        let (res, fired) = refuse_next_layout(BITMAP_BYTES, 8, || {
            column_to_c_data_in(col, &mut budget)
        });
        assert!(fired, "bitmap allocation refusal must fire");
        assert!(matches!(
            res,
            Err(VolasError::Memory(ref f)) if f.origin == MemoryRefusalOrigin::Allocator
        ));
        assert_eq!(budget.report().reserved_bytes, 0);
    }

    // 4. Clean export followed by C-Data release callback returns reserved == 0.
    let mut budget = ar7_tracked_budget();
    let (array, schema) = column_to_c_data_in(&bool_col, &mut budget).unwrap();
    assert!(budget.report().reserved_bytes >= (2 * BITMAP_BYTES) as u64);
    drop((array, schema));
    assert_ar7_reclaimed(&budget, (2 * BITMAP_BYTES) as u64);
}
