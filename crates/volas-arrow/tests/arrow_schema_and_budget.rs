#[path = "support/ffi_helpers.rs"]
mod ffi_helpers;
use std::ffi::{c_char, c_void};
use std::fs;
use std::path::Path;
use std::ptr::{null, null_mut};
use std::sync::Arc;

#[path = "../../test-support/prod_source.rs"]
mod prod_source;

use arrow_array::ffi::{to_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::types::Int32Type;
use arrow_array::{
    Array, ArrayRef, Date32Array, Date64Array, Decimal128Array, Decimal256Array, DictionaryArray,
    Float64Array, Int64Array, RecordBatch, RecordBatchIterator, StringArray,
    TimestampMicrosecondArray, TimestampMillisecondArray, TimestampSecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use prod_source::{call_lines, prod_source, production_rs_files, tokenize_rust, Token};
use volas_arrow::{
    column_from_c_stream_in_budget, frame_from_c_stream, column_import_budget, ColumnSchema,
    ArrowInput, BudgetImportOptions, ImportOptions,
};
use volas_core::{DType, MemoryBudget, FloatNaNMode, VolasError};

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
        (DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())), DType::Datetime),
        (
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            DType::Utf8,
        ),
    ];
    for (arrow_dt, expected) in supported {
        let schema = FFI_ArrowSchema::try_from(&arrow_dt).unwrap();
        // SAFETY: `schema` is a live `FFI_ArrowSchema` created by arrow-rs.
        assert_eq!(unsafe { ColumnSchema::from_c_schema(&schema) }.unwrap().dtype(), expected, "{arrow_dt:?}");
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

#[test]
fn column_import_budget_prices_single_and_multi_chunk_inputs() {
    let owned = BudgetImportOptions { copy: true, nan_to_na: FloatNaNMode::Preserve };
    assert_eq!(column_import_budget(&[], owned).unwrap(), (0, 0));

    // Multi-chunk Int64: 2 chunks of 3 rows (one with a null) -> 6 * 8 + 8 = 56 bytes.
    let c1: ArrayRef = Arc::new(Int64Array::from(vec![Some(1), Some(2), Some(3)]));
    let c2: ArrayRef = Arc::new(Int64Array::from(vec![Some(4), None, Some(6)]));
    let inputs = [make_arrow_input(&c1), make_arrow_input(&c2)];
    assert_eq!(inputs[0].schema().dtype(), DType::I64);
    let (peak, retained) = column_import_budget(&inputs, owned).unwrap();
    assert_eq!(retained, 6 * 8 + 8);
    assert_eq!(peak, retained);

    // Multi-chunk String: 2 chunks with total payload 5 bytes ("ab" + "cde"), 3 rows + 4 i64 offsets = 32 + 5.
    let s1: ArrayRef = Arc::new(StringArray::from(vec!["ab"]));
    let s2: ArrayRef = Arc::new(StringArray::from(vec!["cde", ""]));
    let s_inputs = [make_arrow_input(&s1), make_arrow_input(&s2)];
    assert_eq!(s_inputs[0].schema().dtype(), DType::Utf8);
    let (s_peak, s_retained) = column_import_budget(&s_inputs, owned).unwrap();
    assert_eq!(s_retained, 4 * 8 + 5);
    assert_eq!(s_peak, s_retained);

    // Remasking charges a validity bitmap when a chunk contains NaN.
    let f1: ArrayRef = Arc::new(Float64Array::from(vec![1.0, f64::NAN]));
    let f_input = [make_arrow_input(&f1)];
    let (_, retained_preserve) = column_import_budget(
        &f_input,
        owned,
    )
    .unwrap();
    let (_, retained_as_na) = column_import_budget(
        &f_input,
        BudgetImportOptions { nan_to_na: FloatNaNMode::AsNA, ..owned },
    )
    .unwrap();
    assert_eq!(retained_preserve, 16);
    assert_eq!(retained_as_na, 16 + 8);

    // Dictionary-encoded string column reports Utf8 dtype and budgets expanded payload.
    let dict: DictionaryArray<Int32Type> = vec![Some("aa"), Some("bbb"), Some("aa")].into_iter().collect();
    let d_arr: ArrayRef = Arc::new(dict);
    let d_input = [make_arrow_input(&d_arr)];
    assert_eq!(d_input[0].schema().dtype(), DType::Utf8);
    let (_, d_retained) = column_import_budget(&d_input, owned).unwrap();
    assert_eq!(d_retained, 4 * 8 + 7);

    // Decimal128 and Decimal256 report F64 dtype.
    let dec128: ArrayRef = Arc::new(
        Decimal128Array::from(vec![Some(100)])
            .with_precision_and_scale(10, 2)
            .unwrap(),
    );
    let dec256: ArrayRef = Arc::new(
        Decimal256Array::from(vec![Some(arrow_buffer::i256::from_i128(100))])
            .with_precision_and_scale(40, 2)
            .unwrap(),
    );
    assert_eq!(make_arrow_input(&dec128).schema().dtype(), DType::F64);
    assert_eq!(make_arrow_input(&dec256).schema().dtype(), DType::F64);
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
    let options = BudgetImportOptions { copy: true, nan_to_na: FloatNaNMode::Preserve };

    // Parent budget has cap = 1024 with 960 bytes already committed (remaining = 64).
    // Materializing 16 i64s needs 128 bytes > 64 remaining, so it must fail with
    // VolasError::Memory citing the parent's real cap (1024), never a forged max_bytes=64.
    let mut budget = MemoryBudget::with_cap(Some(1024));
    {
        let mut scope = budget.scope();
        scope.charge_persistent(120, 960, "prior column").unwrap();
        scope.commit();
    }
    assert_eq!(budget.committed(), 960);
    assert_eq!(budget.remaining(), 64);

    let err = make_arrow_input(&arr)
        .into_column_in_budget(options, &mut budget, "Arrow import")
        .unwrap_err();
    match &err {
        VolasError::Memory(msg) => {
            assert!(msg.contains("1024"), "expected parent cap 1024 in error: {msg}");
            assert!(!msg.contains("max_bytes"), "must not forge max_bytes label: {msg}");
            assert!(!msg.contains("of 64 bytes"), "must not report local remaining 64 as cap: {msg}");
        }
        other => panic!("expected VolasError::Memory, got {other:?}"),
    }
    assert_eq!(budget.committed(), 960);

    // Importing within budget charges the 128 materialized bytes directly to the caller budget.
    let mut ok_budget = MemoryBudget::with_cap(Some(1024));
    let col = make_arrow_input(&arr)
        .into_column_in_budget(options, &mut ok_budget, "Arrow import")
        .unwrap();
    assert_eq!(col.as_i64().unwrap(), values.as_slice());
    assert_eq!(ok_budget.committed(), 128);
}

#[test]
fn column_from_c_stream_in_budget_reports_parent_real_cap_and_charges_budget() {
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
    let options = BudgetImportOptions { copy: true, nan_to_na: FloatNaNMode::Preserve };

    let mut budget = MemoryBudget::with_cap(Some(1024));
    {
        let mut scope = budget.scope();
        scope.charge_persistent(120, 960, "prior column").unwrap();
        scope.commit();
    }
    // SAFETY: fresh valid stream owned by this test.
    let err = unsafe { column_from_c_stream_in_budget(make_stream(), options, &mut budget) }
        .unwrap_err();
    match &err {
        VolasError::Memory(msg) => {
            assert!(msg.contains("1024"), "expected parent cap 1024 in error: {msg}");
            assert!(!msg.contains("max_bytes"), "must not forge max_bytes label: {msg}");
            assert!(!msg.contains("of 64 bytes"), "must not report local remaining 64 as cap: {msg}");
        }
        other => panic!("expected VolasError::Memory, got {other:?}"),
    }
    assert_eq!(budget.committed(), 960);

    let mut ok_budget = MemoryBudget::with_cap(Some(1024));
    // SAFETY: fresh valid stream owned by this test.
    let col = unsafe { column_from_c_stream_in_budget(make_stream(), options, &mut ok_budget) }
        .unwrap();
    let expected: Vec<i64> = (0..16).collect();
    assert_eq!(col.as_i64().unwrap(), expected.as_slice());
    assert_eq!(ok_budget.committed(), 128);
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

    // A copied column of 16 i64s needs 128 bytes.
    let err = make_arrow_input(&arr)
        .into_column(ImportOptions {
            copy: true,
            max_bytes: Some(127),
            ..ImportOptions::default()
        })
        .unwrap_err();
    assert!(
        matches!(&err, VolasError::Value(msg) if msg.contains("would materialize 128 bytes, over max_bytes=127")),
        "expected VolasError::Value for max_bytes=127, got {err:?}",
    );
    let ok_col = make_arrow_input(&arr)
        .into_column(ImportOptions {
            copy: true,
            max_bytes: Some(128),
            ..ImportOptions::default()
        })
        .unwrap();
    assert_eq!(ok_col.as_i64().unwrap(), values.as_slice());

    // The two stream batches fill a single 16-element i64 buffer.
    let directory = (ffi_helpers::stream_directory_bytes(2, 2, 1)
        + ffi_helpers::stream_schema_bytes(&["v"], true, 0)) as u64;
    let peak = directory + 128;
    // SAFETY: fresh valid stream owned by this test.
    let stream_err = unsafe {
        frame_from_c_stream(
            make_stream(),
            ImportOptions {
                copy: true,
                max_bytes: Some(peak - 1),
                ..ImportOptions::default()
            },
        )
    }
    .unwrap_err();
    assert!(
        matches!(&stream_err, VolasError::Value(msg) if msg.contains(&format!("would materialize {peak} bytes, over max_bytes={}", peak - 1))),
        "expected VolasError::Value for stream max_bytes={}, got {stream_err:?}", peak - 1,
    );
    // SAFETY: fresh valid stream owned by this test.
    let (names, cols, height) = unsafe {
        frame_from_c_stream(
            make_stream(),
            ImportOptions {
                copy: true,
                max_bytes: Some(peak),
                ..ImportOptions::default()
            },
        )
    }
    .unwrap();
    assert_eq!(names, ["v"]);
    assert_eq!(height, 16);
    assert_eq!(cols[0].as_i64().unwrap(), values.as_slice());

    // Caller-budgeted ArrowInput::into_column_in_budget charges the parent budget
    // directly and reports its real cap as VolasError::Memory.
    let options = BudgetImportOptions { copy: true, nan_to_na: FloatNaNMode::Preserve };
    let mut budget = MemoryBudget::with_cap(Some(1024));
    {
        let mut scope = budget.scope();
        scope.charge_persistent(120, 960, "prior column").unwrap();
        scope.commit();
    }
    let budgeted_err = make_arrow_input(&arr)
        .into_column_in_budget(options, &mut budget, "Arrow import")
        .unwrap_err();
    match &budgeted_err {
        VolasError::Memory(msg) => {
            assert!(msg.contains("1024"), "expected parent cap 1024 in error: {msg}");
            assert!(!msg.contains("max_bytes"), "must not forge max_bytes label: {msg}");
            assert!(!msg.contains("of 64 bytes"), "must not report local remaining 64 as cap: {msg}");
        }
        other => panic!("expected VolasError::Memory, got {other:?}"),
    }
    assert_eq!(budget.committed(), 960);

    let mut ok_budget = MemoryBudget::with_cap(Some(1024));
    let budgeted_col = make_arrow_input(&arr)
        .into_column_in_budget(options, &mut ok_budget, "Arrow import")
        .unwrap();
    assert_eq!(budgeted_col.as_i64().unwrap(), values.as_slice());
    assert_eq!(ok_budget.committed(), 128);
}

#[test]
fn budgeted_column_and_stream_charge_only_the_requested_nan_mask() {
    let array = Float64Array::from(vec![1.0, f64::from_bits(0x7ff8_0000_0000_1234)]);
    let pointer = array.values().as_ptr();
    let array: ArrayRef = Arc::new(array);
    let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Float64, true)]));
    let make_stream = || {
        let batch = RecordBatch::try_new(schema.clone(), vec![array.clone()]).unwrap();
        FFI_ArrowArrayStream::new(Box::new(RecordBatchIterator::new([Ok(batch)], schema.clone())))
    };

    for nan_to_na in [false, true] {
        let options = BudgetImportOptions { copy: false, nan_to_na: if nan_to_na { FloatNaNMode::AsNA } else { FloatNaNMode::Preserve } };
        // Two validity bits occupy one u64 word, and borrowed values cost zero bytes.
        let mask_bytes = if nan_to_na { 8 } else { 0 };
        let mut column_budget = MemoryBudget::with_cap(Some(mask_bytes));
        let column = make_arrow_input(&array)
            .into_column_in_budget(options, &mut column_budget, "Arrow import")
            .unwrap();
        let directory = (ffi_helpers::stream_directory_bytes(1, 1, 1)
            + ffi_helpers::stream_schema_bytes(&["v"], false, 0)) as u64;
        let mut stream_budget = MemoryBudget::with_cap(Some(mask_bytes + directory));
        // SAFETY: a fresh, valid stream backed by immutable Arrow storage.
        let stream_column = unsafe {
            column_from_c_stream_in_budget(make_stream(), options, &mut stream_budget)
        }
        .unwrap();
        for result in [column, stream_column] {
            let values = result.as_f64().unwrap();
            assert_eq!(values.as_ptr(), pointer);
            assert_eq!(values[0], 1.0);
            assert_eq!(values[1].to_bits(), 0x7ff8_0000_0000_1234);
            assert!(result.validity().is_valid(0));
            assert_eq!(result.validity().is_valid(1), !nan_to_na);
        }
        assert_eq!(column_budget.committed(), u128::from(mask_bytes));
        assert_eq!(stream_budget.committed(), u128::from(mask_bytes));
    }
}

#[test]
fn single_column_stream_refuses_two_columns_before_requesting_batches() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let schema = Arc::new(Schema::new(vec![
        Field::new("first", DataType::Int64, false),
        Field::new("second", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![8, 9])),
            Arc::new(Int64Array::from(vec![10, 11])),
        ],
    ).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let stream = || {
        let calls = Arc::clone(&calls);
        let mut batch = Some(batch.clone());
        let next = std::iter::from_fn(move || {
            calls.fetch_add(1, Ordering::Relaxed);
            batch.take().map(Ok::<_, arrow_schema::ArrowError>)
        });
        FFI_ArrowArrayStream::new(Box::new(RecordBatchIterator::new(next, schema.clone())))
    };
    let options = BudgetImportOptions { copy: true, nan_to_na: FloatNaNMode::Preserve };

    let bytes = 2 * 2 * size_of::<i64>() as u64;
    assert_eq!(bytes, 32);
    for cap in [bytes, bytes * 2] {
        let mut budget = MemoryBudget::with_cap(Some(cap));
        let mut scope = budget.scope();
        scope.charge_persistent(1, 8, "prior column").unwrap();
        scope.commit();

        // SAFETY: a fresh stream backed by a live record-batch iterator.
        let error = unsafe { column_from_c_stream_in_budget(stream(), options, &mut budget) }.unwrap_err();
        assert!(matches!(error, VolasError::Value(message)
            if message == "expected a single-column Arrow stream, got 2 columns"));
        assert_eq!(budget.committed(), 8);
        assert_eq!(calls.load(Ordering::Relaxed), 0);
    }

    // SAFETY: a fresh stream backed by a live record-batch iterator.
    let error = unsafe {
        volas_arrow::column_from_c_stream(stream(), ImportOptions { copy: true, max_bytes: Some(0), ..ImportOptions::default() })
    }.unwrap_err();
    assert!(matches!(error, VolasError::Value(message) if message.contains("got 2 columns")));
    assert_eq!(calls.load(Ordering::Relaxed), 0);
}

#[test]
fn array_chunk_and_dictionary_materialization_obey_their_priced_layouts() {
    let dictionary: DictionaryArray<Int32Type> =
        [Some("aa"), None, Some("bbb")].into_iter().collect();
    let cases: [(Vec<ArrayRef>, u64); 3] = [
        (vec![Arc::new(Int64Array::from(vec![Some(4), None, Some(8)]))], 3 * 8 + 8),
        (vec![
            Arc::new(Int64Array::from(vec![Some(4)])),
            Arc::new(Int64Array::from(vec![None, Some(8)])),
        ], 3 * 8 + 8),
        (vec![Arc::new(dictionary)], 4 * 8 + 2 + 3 + 8),
    ];
    for (arrays, bytes) in cases {
        let options = BudgetImportOptions { copy: true, nan_to_na: FloatNaNMode::Preserve };
        let inputs: Vec<_> = arrays.iter().map(make_arrow_input).collect();
        assert_eq!(column_import_budget(&inputs, options).unwrap(), (bytes.into(), bytes.into()));
        let schema = Arc::new(Schema::new(vec![Field::new("v", arrays[0].data_type().clone(), true)]));
        let stream = || {
            let batches: Vec<_> = arrays.iter().map(|array| RecordBatch::try_new(schema.clone(), vec![array.clone()])).collect();
            FFI_ArrowArrayStream::new(Box::new(RecordBatchIterator::new(batches, schema.clone())))
        };
        let import = |budget: &mut MemoryBudget| {
            if arrays.len() == 1 {
                make_arrow_input(&arrays[0]).into_column_in_budget(options, budget, "Arrow import")
            } else {
                // SAFETY: the reader owns immutable batches with the declared schema.
                unsafe { column_from_c_stream_in_budget(stream(), options, budget) }
            }
        };
        let directory = if arrays.len() == 1 { 0 } else {
            (ffi_helpers::stream_directory_bytes(arrays.len(), arrays.len(), 1)
                + ffi_helpers::stream_schema_bytes(&["v"], false, 0)) as u64
        };
        let mut tight = MemoryBudget::with_cap(Some(bytes + directory - 1));
        assert!(matches!(import(&mut tight), Err(VolasError::Memory(_))));
        assert_eq!(tight.committed(), 0);
        let mut exact = MemoryBudget::with_cap(Some(bytes + directory));
        let column = import(&mut exact).unwrap();
        assert_eq!(column.storage_bytes(), bytes as u128);
        assert_eq!(exact.committed(), bytes as u128);
        assert!(!column.is_valid(1));
        if let Some(values) = column.as_i64() {
            assert_eq!((values[0], values[2]), (4, 8));
        } else if let volas_core::ColumnView::Str(values, _) = column.view() {
            assert_eq!((values.get(0), values.get(2)), ("aa", "bbb"));
        } else {
            panic!("expected integers or decoded strings");
        }
    }
}

#[test]
fn capsule_budget_errors_report_the_combined_row_count() {
    let array: ArrayRef = Arc::new(Int64Array::from(vec![10, 20, 35]));
    let options = BudgetImportOptions { copy: true, nan_to_na: FloatNaNMode::Preserve };
    for chunks in [1, 3] {
        let rows = 3 * chunks;
        let bytes = (rows * size_of::<i64>()) as u64;
        let load = |budget: &mut MemoryBudget| {
            volas_arrow::column_from_inputs_in_budget(
                (0..chunks).map(|_| make_arrow_input(&array)).collect(),
                options, budget, "Arrow import",
            )
        };
        let mut tight = MemoryBudget::with_cap(Some(bytes - 1));
        let error = load(&mut tight).unwrap_err().to_string();
        assert!(error.contains(&format!("cannot reserve {rows} Arrow import")), "{error}");
        assert_eq!(tight.committed(), 0);
        let mut exact = MemoryBudget::with_cap(Some(bytes));
        assert_eq!(load(&mut exact).unwrap().as_i64().unwrap(), [10, 20, 35].repeat(chunks));
        assert_eq!(exact.committed(), u128::from(bytes));
    }
}

thread_local! {
    static REFUSE_NAME: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static TRACK_ALIGNED_TABLES: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

const NAME_BYTES: usize = 4_093;

struct FieldNameAllocator;

unsafe impl std::alloc::GlobalAlloc for FieldNameAllocator {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        if layout.align() > 1 && layout.size() >= 4 * size_of::<volas_core::ColumnIdentity>() {
            let _ = TRACK_ALIGNED_TABLES.try_with(|hits| hits.set(hits.get().map(|count| count + 1)));
        }
        if layout.size() == NAME_BYTES && layout.align() == 1
            && REFUSE_NAME.try_with(|armed| armed.replace(false)).unwrap_or(false)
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
    let mut tight = MemoryBudget::with_cap(Some(0));
    TRACK_ALIGNED_TABLES.set(Some(0));
    let denied = volas_arrow::frame_to_c_stream_in_budget(&names, &cols, 3, &mut tight);
    let hits = TRACK_ALIGNED_TABLES.take().unwrap();
    assert!(matches!(denied, Err(VolasError::Memory(message)) if message.contains("Arrow export identities")));
    assert_eq!(hits, 0, "the refused export allocated a directory");
    assert_eq!(tight.committed(), 0);

    let stream = volas_arrow::frame_to_c_stream_in_budget(&names, &cols, 3, &mut MemoryBudget::host_default())
        .unwrap();
    let batch = ArrowArrayStreamReader::try_new(stream).unwrap().next().unwrap().unwrap();
    let a = batch.column(0).to_data();
    let b = batch.column(1).to_data();
    let c = batch.column(2).to_data();
    assert_eq!(a.buffers()[0].as_ptr(), b.buffers()[0].as_ptr());
    assert_ne!(a.buffers()[0].as_ptr(), c.buffers()[0].as_ptr());
    assert_eq!(a.buffers()[0].as_slice(), &[0b101]);
    assert_eq!(c.buffers()[0].as_slice(), &[0b010]);
}

#[test]
fn arrow_export_field_name_refusal_preserves_the_ledger_and_reports_the_reservation() {
    use arrow_array::ffi_stream::ArrowArrayStreamReader;

    let names = ["x".repeat(NAME_BYTES)];
    let columns = [volas_core::Column::i64(vec![42])];
    let mut budget = MemoryBudget::host_default();
    REFUSE_NAME.with(|armed| armed.set(true));
    let result = volas_arrow::frame_to_c_stream_in_budget(&names, &columns, 1, &mut budget);
    assert!(!REFUSE_NAME.with(std::cell::Cell::get), "the field-name refusal did not fire");
    assert!(matches!(result, Err(VolasError::Memory(message))
        if message == "cannot reserve 4093 Arrow field name bytes"));
    assert_eq!(budget.committed(), 0);

    let stream = volas_arrow::frame_to_c_stream_in_budget(&names, &columns, 1, &mut budget).unwrap();
    let batch = ArrowArrayStreamReader::try_new(stream).unwrap().next().unwrap().unwrap();
    assert_eq!(batch.schema().field(0).name(), &names[0]);
    assert_eq!(batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap().value(0), 42);
    assert!(matches!(
        volas_core::materialization::capacity_overflow("Arrow stream batches"),
        VolasError::Overflow(_)
    ));
}

#[test]
fn source_call_scan_ignores_declarations_literals_comments_and_test_items() {
    let source = r#"
        fn materialize_batches() {}
        // materialize_batches();
        const LABEL: &str = "materialize_batches()";
        #[cfg(test)]
        fn fixture() { materialize_batches(); }
        fn from_stream() { materialize_batches
            (); }
        fn from_capsules() { crate::import::materialize_batches(); }
    "#;
    assert_eq!(call_lines(source, "materialize_batches"), [7, 9]);
    assert!(call_lines(source, "plan_import").is_empty());
}

#[test]
fn arrow_import_budget_refusal_does_not_parse_error_messages() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for file in production_rs_files(&src) {
        let source = fs::read_to_string(&file).expect("read Arrow source");
        assert!(!source.contains("map_max_bytes_error"), "{} contains an Arrow budget error mapper", file.display());
        let parses_arrow_error = source.match_indices("split_once").any(|(offset, name)| {
            source[offset + name.len()..]
                .trim_start()
                .strip_prefix('(')
                .is_some_and(|arg| arg.trim_start().starts_with("\"Arrow import:"))
        });
        assert!(!parses_arrow_error, "{} parses Arrow budget error text", file.display());
    }
}

fn check_single_budgeted_import_owner(rel: &str, source: &str) -> Vec<String> {
    let stripped = prod_source(source);
    let tokens = tokenize_rust(&stripped);
    let mut violations = Vec::new();
    for (idx, &(line, token)) in tokens.iter().enumerate() {
        match (token, tokens.get(idx + 1)) {
            (Token::Ident("format_as_max_bytes"), _) => {
                violations.push(format!("{rel}:{line}: forbidden format_as_max_bytes flag"));
            }
            (Token::Ident("fn"), Some((_, Token::Ident(name @ (
                "column_from_imported" | "import_batch" | "import_batches" | "import_batches_with_budget"
            ))))) => {
                violations.push(format!("{rel}:{line}: forbidden duplicate import twin `fn {name}`"));
            }
            _ => {}
        }
    }
    violations
}

#[test]
fn import_module_has_single_budgeted_core_without_twins_or_flag() {
    let import_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/import.rs");
    let content = fs::read_to_string(&import_path).expect("read src/import.rs");
    let violations = check_single_budgeted_import_owner("src/import.rs", &content);
    assert!(
        violations.is_empty(),
        "volas-arrow import must route through one budgeted core without twins or mode flags:\n{}",
        violations.join("\n")
    );
}

#[test]
fn single_budgeted_import_gate_catches_twins_and_flag_and_ignores_comments_and_tests() {
    let bad = r#"
        pub(crate) fn column_from_imported() {}
        pub(crate) fn import_batch() {}
        pub(crate) fn import_batches() {}
        fn import_batches_with_budget(format_as_max_bytes: bool) {
            let _ = format_as_max_bytes;
        }
    "#;
    let hits = check_single_budgeted_import_owner("synthetic.rs", bad);
    assert_eq!(hits.len(), 6, "expected 4 twin fns + 2 format_as_max_bytes hits, got {hits:?}");

    let good = r#"
        // format_as_max_bytes fn import_batch fn import_batches fn column_from_imported
        pub(crate) fn materialize_batches() {}
        #[cfg(test)]
        mod tests {
            fn column_from_imported() {}
            fn import_batch() {}
            fn import_batches() {}
            fn helper(format_as_max_bytes: bool) { let _ = format_as_max_bytes; }
        }
    "#;
    assert!(check_single_budgeted_import_owner("synthetic.rs", good).is_empty());
}
