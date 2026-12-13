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
    column_from_c_capsules_in_budget, column_from_c_stream_in_budget, owned_column_budget,
    schema_dtype, ArrowInput, ImportOptions,
};
use volas_core::{DType, FloatNaNMode, MemoryBudget, VolasError};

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
fn schema_dtype_maps_supported_types_and_rejects_decimal32_and_decimal64() {
    let supported = [
        (DataType::Float64, DType::F64),
        (DataType::Float32, DType::F32),
        (DataType::Int64, DType::I64),
        (DataType::Int32, DType::I32),
        (DataType::Int16, DType::I64),
        (DataType::UInt32, DType::I64),
        (DataType::Boolean, DType::Bool),
        (DataType::Utf8, DType::Utf8),
        (DataType::LargeUtf8, DType::Utf8),
        (DataType::Utf8View, DType::Utf8),
        (DataType::Null, DType::F64),
        (DataType::Decimal128(18, 2), DType::F64),
        (DataType::Decimal256(40, 2), DType::F64),
        (DataType::Date32, DType::Datetime),
        (DataType::Date64, DType::Datetime),
        (DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())), DType::Datetime),
        (
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            DType::Utf8,
        ),
    ];
    for (arrow_dt, expected) in supported {
        let schema = FFI_ArrowSchema::try_from(&arrow_dt).unwrap();
        // SAFETY: `schema` is a live `FFI_ArrowSchema` created by arrow-rs.
        assert_eq!(unsafe { schema_dtype(&schema) }.unwrap(), expected, "{arrow_dt:?}");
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
        let err = unsafe { schema_dtype(&schema) }.unwrap_err();
        assert!(
            matches!(&err, VolasError::UnsupportedDType(_)),
            "expected UnsupportedDType for {raw_fmt:?}, got {err:?}",
        );
    }
}

#[test]
fn owned_column_budget_prices_single_and_multi_chunk_inputs() {
    assert_eq!(owned_column_budget(&[], ImportOptions::default()).unwrap(), (0, 0));

    // Multi-chunk Int64: 2 chunks of 3 rows (one with a null) -> 6 * 8 + 8 = 56 bytes.
    let c1: ArrayRef = Arc::new(Int64Array::from(vec![Some(1), Some(2), Some(3)]));
    let c2: ArrayRef = Arc::new(Int64Array::from(vec![Some(4), None, Some(6)]));
    let inputs = [make_arrow_input(&c1), make_arrow_input(&c2)];
    assert_eq!(inputs[0].dtype(), DType::I64);
    let (peak, retained) = owned_column_budget(&inputs, ImportOptions::default()).unwrap();
    assert_eq!(retained, 6 * 8 + 8);
    assert_eq!(peak, retained);

    // Multi-chunk String: 2 chunks with total payload 5 bytes ("ab" + "cde"), 3 rows + 4 i64 offsets = 32 + 5.
    let s1: ArrayRef = Arc::new(StringArray::from(vec!["ab"]));
    let s2: ArrayRef = Arc::new(StringArray::from(vec!["cde", ""]));
    let s_inputs = [make_arrow_input(&s1), make_arrow_input(&s2)];
    assert_eq!(s_inputs[0].dtype(), DType::Utf8);
    let (s_peak, s_retained) = owned_column_budget(&s_inputs, ImportOptions::default()).unwrap();
    assert_eq!(s_retained, 4 * 8 + 5);
    assert_eq!(s_peak, s_retained);

    // FloatNaNMode::AsNA charges validity bitmap when a chunk contains NaN.
    let f1: ArrayRef = Arc::new(Float64Array::from(vec![1.0, f64::NAN]));
    let f_input = [make_arrow_input(&f1)];
    let (_, retained_preserve) = owned_column_budget(
        &f_input,
        ImportOptions { nan_to_na: FloatNaNMode::Preserve, ..ImportOptions::default() },
    )
    .unwrap();
    let (_, retained_as_na) = owned_column_budget(
        &f_input,
        ImportOptions { nan_to_na: FloatNaNMode::AsNA, ..ImportOptions::default() },
    )
    .unwrap();
    assert_eq!(retained_preserve, 16);
    assert_eq!(retained_as_na, 16 + 8);

    // Dictionary-encoded string column reports Utf8 dtype and budgets expanded payload.
    let dict: DictionaryArray<Int32Type> = vec![Some("aa"), Some("bbb"), Some("aa")].into_iter().collect();
    let d_arr: ArrayRef = Arc::new(dict);
    let d_input = [make_arrow_input(&d_arr)];
    assert_eq!(d_input[0].dtype(), DType::Utf8);
    let (_, d_retained) = owned_column_budget(&d_input, ImportOptions::default()).unwrap();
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
    assert_eq!(make_arrow_input(&dec128).dtype(), DType::F64);
    assert_eq!(make_arrow_input(&dec256).dtype(), DType::F64);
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
fn column_from_c_capsules_in_budget_reports_parent_real_cap_not_local_remaining() {
    let values: Vec<i64> = (0..16).collect();
    let arr: ArrayRef = Arc::new(Int64Array::from(values.clone()));
    let options = ImportOptions { copy: true, max_bytes: None, ..ImportOptions::default() };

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

    let (mut ffi_array, ffi_schema) = to_ffi(&arr.to_data()).unwrap();
    // SAFETY: arrow-rs just exported a live C-Data pair.
    let err = unsafe {
        column_from_c_capsules_in_budget(
            (&mut ffi_array as *mut FFI_ArrowArray).cast(),
            (&ffi_schema as *const FFI_ArrowSchema).cast(),
            options,
            &mut budget,
        )
    }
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
    let (mut ffi_array, ffi_schema) = to_ffi(&arr.to_data()).unwrap();
    // SAFETY: arrow-rs just exported a live C-Data pair.
    let col = unsafe {
        column_from_c_capsules_in_budget(
            (&mut ffi_array as *mut FFI_ArrowArray).cast(),
            (&ffi_schema as *const FFI_ArrowSchema).cast(),
            options,
            &mut ok_budget,
        )
    }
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
    let options = ImportOptions { copy: true, max_bytes: None, ..ImportOptions::default() };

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
