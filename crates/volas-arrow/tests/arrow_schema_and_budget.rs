use std::ffi::{c_char, c_void};
use std::ptr::{null, null_mut};
use std::sync::Arc;

use arrow_array::ffi::{to_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::types::Int32Type;
use arrow_array::{
    Array, ArrayRef, Date32Array, Date64Array, Decimal128Array, Decimal256Array, DictionaryArray,
    Float64Array, Int64Array, RecordBatch, RecordBatchIterator, StringArray,
    TimestampMicrosecondArray, TimestampMillisecondArray, TimestampSecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use volas_arrow::{
    import_column_stream_in, import_frame_stream, ArrowColumnImport, ArrowInput,
    BudgetImportOptions, ColumnSchema, ImportOptions,
};
use volas_core::budget::MemoryBudget;
use volas_core::test_support::{
    ar7_capped_budget, ar7_capped_budget_with_quantum, ar7_tracked_budget, assert_ar7_cap_bounded,
    assert_ar7_reclaimed,
};
use volas_core::{DType, FloatNaNMode, MemoryRefusalOrigin, VolasError};

#[repr(C)]
struct RawSchema {
    format: *const c_char,
    name: *const c_char,
    metadata: *const c_char,
    flags: i64,
    n_children: i64,
    children: *mut *mut RawSchema,
    dictionary: *mut RawSchema,
    release: Option<unsafe extern "C" fn(*mut RawSchema)>,
    private_data: *mut c_void,
}

unsafe extern "C" fn release_schema(schema: *mut RawSchema) {
    // SAFETY: called by the consumer on the live struct being released.
    unsafe { (*schema).release = None };
}

fn make_arrow_input(array: &ArrayRef) -> ArrowInput {
    let (mut ffi_array, ffi_schema) = to_ffi(&array.to_data()).unwrap();
    // SAFETY: arrow-rs just exported a live C-Data pair.
    unsafe {
        ArrowInput::from_c_capsules(
            (&mut ffi_array as *mut FFI_ArrowArray).cast(),
            (&ffi_schema as *const FFI_ArrowSchema).cast(),
        )
    }
    .unwrap()
}

#[test]
fn schema_classification_maps_supported_types_and_rejects_decimal32_and_decimal64() {
    let supported = [
        (DataType::Float64, DType::F64),
        (DataType::Float32, DType::F32),
        (DataType::Int64, DType::I64),
        (DataType::Int32, DType::I32),
        (DataType::Int8, DType::I64),
        (DataType::Int16, DType::I64),
        (DataType::UInt8, DType::I64),
        (DataType::UInt16, DType::I64),
        (DataType::UInt32, DType::I64),
        (DataType::UInt64, DType::I64),
        (DataType::Boolean, DType::Bool),
        (DataType::Utf8, DType::Utf8),
        (DataType::LargeUtf8, DType::Utf8),
        (DataType::Utf8View, DType::Utf8),
        (DataType::Null, DType::F64),
        (DataType::Decimal128(18, 2), DType::F64),
        (DataType::Decimal256(40, 2), DType::F64),
        (DataType::Date32, DType::Datetime),
        (DataType::Date64, DType::Datetime),
        (DataType::Timestamp(TimeUnit::Second, None), DType::Datetime),
        (DataType::Timestamp(TimeUnit::Millisecond, None), DType::Datetime),
        (DataType::Timestamp(TimeUnit::Microsecond, None), DType::Datetime),
        (
            DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
            DType::Datetime,
        ),
        (
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            DType::Utf8,
        ),
    ];
    for (arrow_dt, expected) in supported {
        let schema = FFI_ArrowSchema::try_from(&arrow_dt).unwrap();
        // SAFETY: `schema` is a live `FFI_ArrowSchema` created by arrow-rs.
        assert_eq!(
            unsafe { ColumnSchema::from_c_schema(&schema) }.unwrap().dtype(),
            expected,
            "{arrow_dt:?}"
        );
    }

    // Decimal32 (`d:9,2,32`) and Decimal64 (`d:18,2,64`) are unsupported.
    for raw_fmt in [c"d:9,2,32", c"d:18,2,64"] {
        let raw = RawSchema {
            format: raw_fmt.as_ptr(),
            name: null(),
            metadata: null(),
            flags: 0,
            n_children: 0,
            children: null_mut(),
            dictionary: null_mut(),
            release: Some(release_schema),
            private_data: null_mut(),
        };
        // SAFETY: `RawSchema` matches `FFI_ArrowSchema`'s C ABI layout.
        let schema = unsafe { std::mem::transmute::<RawSchema, FFI_ArrowSchema>(raw) };
        // SAFETY: `schema` is live for the duration of this call.
        let err = unsafe { ColumnSchema::from_c_schema(&schema) }.unwrap_err();
        assert!(
            matches!(&err, VolasError::UnsupportedDType(_)),
            "expected UnsupportedDType for {raw_fmt:?}, got {err:?}",
        );
    }
}

fn import_chunks(
    arrays: &[ArrayRef],
    options: BudgetImportOptions,
    budget: &MemoryBudget,
) -> volas_core::Result<volas_core::Column> {
    let mut import = ArrowColumnImport::new_funded(options, budget);
    for array in arrays {
        import.push(make_arrow_input(array))?;
    }
    import.finish_funded(budget)
}

#[test]
fn chunk_import_expands_text_and_checks_decimal_schema() {
    let owned = BudgetImportOptions {
        copy: true,
        nan_to_na: FloatNaNMode::Preserve,
    };
    let strings: [ArrayRef; 2] = [
        Arc::new(StringArray::from(vec!["ab"])),
        Arc::new(StringArray::from(vec!["cde", ""])),
    ];
    let budget = ar7_tracked_budget();
    let column = import_chunks(&strings, owned, &budget).unwrap();
    assert_eq!(column.dtype(), DType::Utf8);
    assert_eq!(
        (column.str_at(0), column.str_at(1), column.str_at(2)),
        (Some("ab"), Some("cde"), Some(""))
    );
    drop(column);
    assert_ar7_reclaimed(&budget, 1);

    let dec128: ArrayRef = Arc::new(
        Decimal128Array::from(vec![100])
            .with_precision_and_scale(10, 2)
            .unwrap(),
    );
    let dec256: ArrayRef = Arc::new(
        Decimal256Array::from(vec![arrow_buffer::i256::from_i128(100)])
            .with_precision_and_scale(40, 2)
            .unwrap(),
    );
    for array in [dec128, dec256] {
        assert_eq!(make_arrow_input(&array).schema().dtype(), DType::F64);
        let column = import_chunks(&[array], owned, &budget).unwrap();
        assert_eq!(column.as_f64().unwrap(), &[1.0]);
        drop(column);
    }
    assert_ar7_reclaimed(&budget, 8);
}

#[test]
fn instant_sources_convert_via_typed_time_unit() {
    let s: ArrayRef = Arc::new(TimestampSecondArray::from(vec![Some(2), None]));
    let ms: ArrayRef = Arc::new(TimestampMillisecondArray::from(vec![Some(3), None]));
    let us: ArrayRef = Arc::new(TimestampMicrosecondArray::from(vec![Some(4), None]));
    let d32: ArrayRef = Arc::new(Date32Array::from(vec![Some(1), None]));
    let d64: ArrayRef = Arc::new(Date64Array::from(vec![Some(5), None]));

    let import = |arr: &ArrayRef| {
        make_arrow_input(arr)
            .into_column(ImportOptions::default())
            .unwrap()
    };
    assert_eq!(import(&s).as_datetime().unwrap()[0], 2_000_000_000);
    assert_eq!(import(&ms).as_datetime().unwrap()[0], 3_000_000);
    assert_eq!(import(&us).as_datetime().unwrap()[0], 4_000);
    assert_eq!(import(&d32).as_datetime().unwrap()[0], 86_400_000_000_000);
    assert_eq!(import(&d64).as_datetime().unwrap()[0], 5_000_000);
}

#[test]
fn capsule_arrow_input_import_charges_and_reports_parent_budget() {
    let values: Vec<i64> = (0..16).collect();
    let arr: ArrayRef = Arc::new(Int64Array::from(values.clone()));
    let options = BudgetImportOptions {
        copy: true,
        nan_to_na: FloatNaNMode::Preserve,
    };

    // Parent budget has cap = 1024 with 960 bytes already reserved (available = 64).
    // Materializing 16 i64s needs 128 bytes > 64 available, so it must fail with
    // VolasError::Memory citing the parent's real cap (1024), never a forged max_bytes=64.
    let budget = ar7_capped_budget_with_quantum(1024, 64);
    let _held = budget.try_reserve(960, "prior column").unwrap();
    assert_eq!(budget.report().reserved_bytes, 960);
    assert_eq!(budget.limit() - budget.report().reserved_bytes, 64);

    let err = import_chunks(std::slice::from_ref(&arr), options, &budget).unwrap_err();
    match &err {
        VolasError::Memory(failure) => {
            assert_eq!(failure.origin, MemoryRefusalOrigin::ExplicitCap);
            assert_eq!(failure.limit_bytes, 1024);
            let msg = &failure.message;
            assert!(msg.contains("1024"), "expected parent cap 1024 in error: {msg}");
            assert!(!msg.contains("max_bytes"), "must not forge max_bytes label: {msg}");
            assert!(
                !msg.contains("of 64 bytes"),
                "must not report local remaining 64 as cap: {msg}"
            );
        }
        other => panic!("expected VolasError::Memory, got {other:?}"),
    }
    assert_eq!(budget.report().reserved_bytes, 960);
    assert_ar7_cap_bounded(&budget);

    // Importing within budget charges the 128 materialized bytes directly to the caller budget.
    let ok_budget = ar7_capped_budget(8192);
    let col = import_chunks(std::slice::from_ref(&arr), options, &ok_budget).unwrap();
    assert_eq!(col.as_i64().unwrap(), values.as_slice());
    assert!(ok_budget.report().reserved_bytes >= 128);
    drop(col);
    assert_ar7_reclaimed(&ok_budget, 128);
}

#[test]
fn import_column_stream_in_reports_parent_real_cap_and_charges_budget() {
    let make_stream = || {
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, true)]));
        let b1 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from((0..8).collect::<Vec<i64>>())) as ArrayRef],
        )
        .unwrap();
        let b2 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from((8..16).collect::<Vec<i64>>())) as ArrayRef],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(b1), Ok(b2)], schema);
        FFI_ArrowArrayStream::new(Box::new(reader))
    };
    let options = BudgetImportOptions {
        copy: true,
        nan_to_na: FloatNaNMode::Preserve,
    };

    let mut budget = ar7_capped_budget_with_quantum(1024, 64);
    let _held = budget.try_reserve(960, "prior column").unwrap();
    // SAFETY: fresh valid stream owned by this test.
    let err = unsafe { import_column_stream_in(make_stream(), options, &mut budget) }.unwrap_err();
    match &err {
        VolasError::Memory(failure) => {
            assert_eq!(failure.origin, MemoryRefusalOrigin::ExplicitCap);
            assert_eq!(failure.limit_bytes, 1024);
            let msg = &failure.message;
            assert!(msg.contains("1024"), "expected parent cap 1024 in error: {msg}");
            assert!(!msg.contains("max_bytes"), "must not forge max_bytes label: {msg}");
            assert!(
                !msg.contains("of 64 bytes"),
                "must not report local remaining 64 as cap: {msg}"
            );
        }
        other => panic!("expected VolasError::Memory, got {other:?}"),
    }
    assert_eq!(budget.report().reserved_bytes, 960);

    let mut ok_budget = ar7_capped_budget(8192);
    // SAFETY: fresh valid stream owned by this test.
    let col = unsafe { import_column_stream_in(make_stream(), options, &mut ok_budget) }.unwrap();
    let expected: Vec<i64> = (0..16).collect();
    assert_eq!(col.as_i64().unwrap(), expected.as_slice());
    assert!(ok_budget.report().reserved_bytes >= 128);
    drop(col);
    assert_ar7_reclaimed(&ok_budget, 128);
}

#[test]
fn standalone_imports_enforce_max_bytes_and_caller_import_uses_parent_budget() {
    let values: Vec<i64> = (0..16).collect();
    let arr: ArrayRef = Arc::new(Int64Array::from(values.clone()));
    let make_stream = || {
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, true)]));
        let b1 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from((0..8).collect::<Vec<i64>>())) as ArrayRef],
        )
        .unwrap();
        let b2 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from((8..16).collect::<Vec<i64>>())) as ArrayRef],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(b1), Ok(b2)], schema);
        FFI_ArrowArrayStream::new(Box::new(reader))
    };

    let opts = ImportOptions {
        copy: true,
        max_bytes: Some(127),
        ..ImportOptions::default()
    };
    let error = make_arrow_input(&arr).into_column(opts).unwrap_err();
    assert!(matches!(error, VolasError::Value(message) if message.contains("max_bytes=127")));

    // SAFETY: a fresh stream backed by the test's immutable Arrow data.
    let error = unsafe { import_frame_stream(make_stream(), opts) }.unwrap_err();
    assert!(matches!(error, VolasError::Value(message) if message.contains("max_bytes=127")));

    let col_opts = ImportOptions {
        max_bytes: Some(8192),
        ..opts
    };
    let column = make_arrow_input(&arr).into_column(col_opts).unwrap();
    assert_eq!(column.as_i64().unwrap(), &values);

    let frame_opts = ImportOptions {
        max_bytes: Some(256 * 1024),
        ..opts
    };
    let frame = unsafe { import_frame_stream(make_stream(), frame_opts) }.unwrap();
    assert_eq!(frame.names(), ["v"]);
    assert_eq!(frame.height(), 16);
    assert_eq!(frame.column("v").unwrap().as_i64().unwrap(), &values);

    // Caller-budgeted ArrowColumnImport charges the parent budget directly and
    // reports its real cap as VolasError::Memory.
    let options = BudgetImportOptions {
        copy: true,
        nan_to_na: FloatNaNMode::Preserve,
    };
    let budget = ar7_capped_budget_with_quantum(1024, 64);
    let _held = budget.try_reserve(960, "prior column").unwrap();
    let budgeted_err = import_chunks(std::slice::from_ref(&arr), options, &budget).unwrap_err();
    match &budgeted_err {
        VolasError::Memory(failure) => {
            assert_eq!(failure.origin, MemoryRefusalOrigin::ExplicitCap);
            assert_eq!(failure.limit_bytes, 1024);
            let msg = &failure.message;
            assert!(msg.contains("1024"), "expected parent cap 1024 in error: {msg}");
            assert!(!msg.contains("max_bytes"), "must not forge max_bytes label: {msg}");
            assert!(
                !msg.contains("of 64 bytes"),
                "must not report local remaining 64 as cap: {msg}"
            );
        }
        other => panic!("expected VolasError::Memory, got {other:?}"),
    }
    assert_eq!(budget.report().reserved_bytes, 960);

    let ok_budget = ar7_capped_budget(8192);
    let budgeted_col = import_chunks(std::slice::from_ref(&arr), options, &ok_budget).unwrap();
    assert_eq!(budgeted_col.as_i64().unwrap(), values.as_slice());
    assert!(ok_budget.report().reserved_bytes >= 128);
    drop(budgeted_col);
    assert_ar7_reclaimed(&ok_budget, 128);
}

#[test]
fn budgeted_column_and_stream_preserve_float_bits_under_either_nan_policy() {
    let array = Float64Array::from(vec![1.0, f64::from_bits(0x7ff8_0000_0000_1234)]);
    let array: ArrayRef = Arc::new(array);
    let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Float64, true)]));
    let make_stream = || {
        let batch = RecordBatch::try_new(schema.clone(), vec![array.clone()]).unwrap();
        FFI_ArrowArrayStream::new(Box::new(RecordBatchIterator::new(
            [Ok(batch)],
            schema.clone(),
        )))
    };

    for nan_to_na in [false, true] {
        let options = BudgetImportOptions {
            copy: false,
            nan_to_na: if nan_to_na {
                FloatNaNMode::AsNA
            } else {
                FloatNaNMode::Preserve
            },
        };
        let column_budget = ar7_tracked_budget();
        let column = import_chunks(std::slice::from_ref(&array), options, &column_budget).unwrap();
        let mut stream_budget = ar7_tracked_budget();
        // SAFETY: a fresh, valid stream backed by immutable Arrow storage.
        let stream_column =
            unsafe { import_column_stream_in(make_stream(), options, &mut stream_budget) }.unwrap();
        for result in [column, stream_column] {
            let values = result.as_f64().unwrap();
            assert_eq!(values[0], 1.0);
            assert_eq!(values[1].to_bits(), 0x7ff8_0000_0000_1234);
            assert!(result.validity().is_valid(0));
            assert_eq!(result.validity().is_valid(1), !nan_to_na);
        }
        assert_ar7_reclaimed(&column_budget, 1);
        assert_ar7_reclaimed(&stream_budget, 1);
    }
}

#[test]
fn single_column_stream_refuses_two_columns_before_requesting_batches() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("first", DataType::Int64, false),
        Field::new("second", DataType::Int64, false),
    ]));
    let stream = || {
        let batches = [Err(arrow_schema::ArrowError::CDataInterface(
            "producer batch failed".into(),
        ))];
        FFI_ArrowArrayStream::new(Box::new(RecordBatchIterator::new(batches, schema.clone())))
    };
    let options = BudgetImportOptions {
        copy: true,
        nan_to_na: FloatNaNMode::Preserve,
    };

    let bytes = 2 * 2 * size_of::<i64>() as u64;
    assert_eq!(bytes, 32);
    for cap in [bytes, bytes * 2] {
        let mut budget = ar7_capped_budget_with_quantum(cap, 8);
        let _held = budget.try_reserve(8, "prior column").unwrap();

        // SAFETY: a fresh stream backed by a live record-batch iterator.
        let error =
            unsafe { import_column_stream_in(stream(), options, &mut budget) }.unwrap_err();
        assert!(matches!(error, VolasError::Value(message)
            if message == "expected a single-column Arrow stream, got 2 columns"));
        assert_eq!(budget.report().reserved_bytes, 8);
    }

    // SAFETY: a fresh stream backed by a live record-batch iterator.
    let error = unsafe {
        volas_arrow::import_column_stream(
            stream(),
            ImportOptions {
                copy: true,
                max_bytes: Some(0),
                ..ImportOptions::default()
            },
        )
    }
    .unwrap_err();
    assert!(matches!(error, VolasError::Value(message) if message.contains("got 2 columns")));
}

#[test]
fn array_and_stream_operations_decode_nullable_chunks_and_dictionaries() {
    let dictionary: DictionaryArray<Int32Type> =
        [Some("aa"), None, Some("bbb")].into_iter().collect();
    let cases: [Vec<ArrayRef>; 3] = [
        vec![Arc::new(Int64Array::from(vec![Some(4), None, Some(8)]))],
        vec![
            Arc::new(Int64Array::from(vec![Some(4)])),
            Arc::new(Int64Array::from(vec![None, Some(8)])),
        ],
        vec![Arc::new(dictionary)],
    ];
    for arrays in cases {
        let options = BudgetImportOptions {
            copy: true,
            nan_to_na: FloatNaNMode::Preserve,
        };
        let schema = Arc::new(Schema::new(vec![Field::new(
            "v",
            arrays[0].data_type().clone(),
            true,
        )]));
        let stream = || {
            let batches: Vec<_> = arrays
                .iter()
                .map(|array| RecordBatch::try_new(schema.clone(), vec![array.clone()]))
                .collect();
            FFI_ArrowArrayStream::new(Box::new(RecordBatchIterator::new(batches, schema.clone())))
        };
        let mut tight = ar7_capped_budget(0);
        assert!(matches!(
            import_chunks(&arrays, options, &tight),
            Err(VolasError::Memory(ref f)) if f.origin == MemoryRefusalOrigin::ExplicitCap
        ));
        assert!(matches!(
            unsafe { import_column_stream_in(stream(), options, &mut tight) },
            Err(VolasError::Memory(ref f)) if f.origin == MemoryRefusalOrigin::ExplicitCap
        ));
        assert_eq!(tight.report().reserved_bytes, 0);
        assert!(tight.report().refusal_count >= 2);

        let arr_budget = ar7_tracked_budget();
        let mut stream_budget = ar7_tracked_budget();
        let array_column = import_chunks(&arrays, options, &arr_budget).unwrap();
        let stream_column =
            unsafe { import_column_stream_in(stream(), options, &mut stream_budget) }.unwrap();
        assert!(array_column.equals_exact(&stream_column));
        assert!(!array_column.is_valid(1));
        if let Some(values) = array_column.as_i64() {
            assert_eq!((values[0], values[2]), (4, 8));
        } else {
            assert_eq!(
                (array_column.str_at(0), array_column.str_at(2)),
                (Some("aa"), Some("bbb"))
            );
        }
        drop((array_column, stream_column));
        assert_ar7_reclaimed(&arr_budget, 1);
        assert_ar7_reclaimed(&stream_budget, 1);
    }
}

#[test]
fn capsule_budget_errors_report_combined_bytes_and_preserve_the_ledger() {
    let options = BudgetImportOptions {
        copy: true,
        nan_to_na: FloatNaNMode::Preserve,
    };
    for chunks in [1, 3] {
        let arrays: Vec<ArrayRef> = (0..chunks)
            .map(|chunk| Arc::new(Int64Array::from(vec![chunk as i64; 4096])) as ArrayRef)
            .collect();
        let tight = ar7_capped_budget(8192);
        let rows = chunks * 4096;
        let expected_bytes = (rows * std::mem::size_of::<i64>()) as u128;
        let error = import_chunks(&arrays, options, &tight).unwrap_err();
        assert!(
            matches!(
                error,
                VolasError::Memory(ref failure)
                    if failure.origin == MemoryRefusalOrigin::ExplicitCap
                        && failure.limit_bytes == 8192
                        && failure.requested_bytes >= expected_bytes
            ),
            "unexpected refusal for {chunks} chunks: {error:?}"
        );
        assert_eq!(tight.report().reserved_bytes, 0);
        assert!(tight.report().refusal_count >= 1);

        let ample = ar7_tracked_budget();
        let column = import_chunks(&arrays, options, &ample).unwrap();
        for (chunk, values) in column.as_i64().unwrap().chunks_exact(4096).enumerate() {
            assert!(values.iter().all(|&value| value == chunk as i64));
        }
        drop(column);
        assert_ar7_reclaimed(&ample, expected_bytes as u64);
    }
}

thread_local! {
    static REFUSE_NAME: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

const NAME_BYTES: usize = 4_093;

struct FieldNameAllocator;

unsafe impl std::alloc::GlobalAlloc for FieldNameAllocator {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        if layout.size() == NAME_BYTES
            && layout.align() == 1
            && REFUSE_NAME
                .try_with(|armed| armed.replace(false))
                .unwrap_or(false)
        {
            std::ptr::null_mut()
        } else {
            unsafe { std::alloc::System.alloc(layout) }
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        unsafe { std::alloc::System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: FieldNameAllocator = FieldNameAllocator;

#[test]
fn arrow_export_funds_its_identity_map_and_reuses_aliased_bitmaps() {
    use arrow_array::ffi_stream::ArrowArrayStreamReader;
    use volas_core::Column;

    let aliased = Column::bool(vec![true, false, true]);
    let separate = Column::bool(vec![false, true, false]);
    let names = ["a".into(), "b".into(), "c".into()];
    let cols = [aliased.clone(), aliased, separate];
    let mut tight = ar7_capped_budget(0);
    let denied = volas_arrow::frame_to_c_stream_in_budget(&names, &cols, 3, &mut tight);
    assert!(
        matches!(denied, Err(VolasError::Memory(ref failure)) if failure.message.contains("Arrow export identities")),
        "unexpected refusal: {denied:?}"
    );
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 1);

    let mut tracked = ar7_tracked_budget();
    let stream = volas_arrow::frame_to_c_stream_in_budget(&names, &cols, 3, &mut tracked).unwrap();
    let batch = ArrowArrayStreamReader::try_new(stream)
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    let a = batch.column(0).to_data();
    let b = batch.column(1).to_data();
    let c = batch.column(2).to_data();
    assert_eq!(a, b);
    assert_ne!(a, c);
    drop((a, b, c, batch));
    assert_ar7_reclaimed(&tracked, 1);
}

#[test]
fn arrow_export_field_name_refusal_preserves_the_ledger_and_reports_the_reservation() {
    use arrow_array::ffi_stream::ArrowArrayStreamReader;

    let names = ["x".repeat(NAME_BYTES)];
    let columns = [volas_core::Column::i64(vec![42])];
    let mut budget = ar7_tracked_budget();
    REFUSE_NAME.with(|armed| armed.set(true));
    let result = volas_arrow::frame_to_c_stream_in_budget(&names, &columns, 1, &mut budget);
    assert!(
        !REFUSE_NAME.with(std::cell::Cell::get),
        "the field-name refusal did not fire"
    );
    assert!(matches!(
        result,
        Err(VolasError::Memory(ref failure))
            if failure.origin == MemoryRefusalOrigin::Allocator
                && failure.message == "cannot reserve 4093 Arrow field name bytes"
    ));
    assert_eq!(budget.report().reserved_bytes, 0);

    let stream = volas_arrow::frame_to_c_stream_in_budget(&names, &columns, 1, &mut budget).unwrap();
    let batch = ArrowArrayStreamReader::try_new(stream)
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    assert_eq!(batch.schema().field(0).name(), &names[0]);
    assert_eq!(
        batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        42
    );
    drop(batch);
    assert_ar7_reclaimed(&budget, NAME_BYTES as u64);
    assert!(matches!(
        volas_core::budget::capacity_overflow("Arrow stream batches"),
        VolasError::Overflow(_)
    ));
}
