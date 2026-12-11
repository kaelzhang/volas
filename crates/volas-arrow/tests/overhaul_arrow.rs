use std::ffi::{c_char, c_void};
use std::ptr::{null, null_mut};
use std::sync::Arc;

use arrow_array::ffi::{to_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::types::Int32Type;
use arrow_array::{
    Array, ArrayRef, Date32Array, Date64Array, Decimal128Array, Decimal256Array, DictionaryArray,
    Float64Array, Int64Array, StringArray, TimestampMicrosecondArray, TimestampMillisecondArray,
    TimestampSecondArray,
};
use arrow_schema::{ArrowError, DataType, TimeUnit};
use volas_arrow::{
    column_from_arrow, column_from_c_capsules_with, owned_column_budget, schema_dtype, ArrowInput,
    ImportOptions,
};
use volas_core::{DType, FloatNaNMode, VolasError};

#[repr(C)]
struct RawArray {
    length: i64,
    null_count: i64,
    offset: i64,
    n_buffers: i64,
    n_children: i64,
    buffers: *mut *const c_void,
    children: *mut *mut RawArray,
    dictionary: *mut RawArray,
    release: Option<unsafe extern "C" fn(*mut RawArray)>,
    private_data: *mut c_void,
}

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

unsafe extern "C" fn release_array(array: *mut RawArray) {
    // SAFETY: called by the consumer on the live struct being released.
    unsafe { (*array).release = None };
}

unsafe extern "C" fn release_schema(schema: *mut RawSchema) {
    // SAFETY: called by the consumer on the live struct being released.
    unsafe { (*schema).release = None };
}

fn make_inline_view(text: &[u8]) -> [u8; 16] {
    let mut v = [0u8; 16];
    v[..4].copy_from_slice(&(text.len() as u32).to_le_bytes());
    v[4..4 + text.len()].copy_from_slice(text);
    v
}

fn make_outline_view(len: u32, prefix: &[u8; 4], buf_index: u32, offset: u32) -> [u8; 16] {
    let mut v = [0u8; 16];
    v[..4].copy_from_slice(&len.to_le_bytes());
    v[4..8].copy_from_slice(prefix);
    v[8..12].copy_from_slice(&buf_index.to_le_bytes());
    v[12..16].copy_from_slice(&offset.to_le_bytes());
    v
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

/// Producers such as DuckDB may leave arbitrary residual bytes in NULL slots of a
/// StringView (`vu`) views buffer. The Arrow Columnar Format leaves NULL slot
/// payloads unspecified, so C-Data validation must skip NULL slots when checking
/// view buffer indices and ranges.
#[test]
fn string_view_null_slot_with_residual_bytes_imports_cleanly() {
    let data_buf = b"hello_world_long_string";
    let sizes: [i64; 1] = [data_buf.len() as i64];

    // Row 0: valid outline string ("hello_world_long_string")
    // Row 1: NULL slot carrying garbage out-of-range buffer index (99) and offset (999999)
    // Row 2: valid inline string ("ok")
    let mut views = [0u8; 16 * 3];
    views[0..16].copy_from_slice(&make_outline_view(
        data_buf.len() as u32,
        b"hell",
        0,
        0,
    ));
    views[16..32].copy_from_slice(&make_outline_view(64, b"XXXX", 99, 999_999));
    views[32..48].copy_from_slice(&make_inline_view(b"ok"));

    // Validity bitmap: bit 0 = 1 (valid), bit 1 = 0 (null), bit 2 = 1 (valid) -> 0b101
    let validity: [u8; 1] = [0b0000_0101];
    let mut buffers: [*const c_void; 4] = [
        validity.as_ptr().cast(),
        views.as_ptr().cast(),
        data_buf.as_ptr().cast(),
        sizes.as_ptr().cast(),
    ];

    let raw = RawArray {
        length: 3,
        null_count: 1,
        offset: 0,
        n_buffers: 4,
        n_children: 0,
        buffers: buffers.as_mut_ptr(),
        children: null_mut(),
        dictionary: null_mut(),
        release: Some(release_array),
        private_data: null_mut(),
    };
    // SAFETY: `RawArray` matches `FFI_ArrowArray`'s C ABI layout; all backing buffers
    // remain alive for the duration of the import call.
    let mut ffi_array = unsafe { std::mem::transmute::<RawArray, FFI_ArrowArray>(raw) };
    let ffi_schema = FFI_ArrowSchema::try_from(&DataType::Utf8View).unwrap();

    // SAFETY: live C-Data pair with valid backing buffers.
    let col = unsafe {
        column_from_c_capsules_with(
            (&mut ffi_array as *mut FFI_ArrowArray).cast(),
            (&ffi_schema as *const FFI_ArrowSchema).cast(),
            ImportOptions { copy: true, ..ImportOptions::default() },
        )
    }
    .unwrap();

    assert_eq!(col.len(), 3);
    assert!(col.is_valid(0));
    assert!(!col.is_valid(1));
    assert!(col.is_valid(2));
    assert_eq!(col.str_at(0), Some("hello_world_long_string"));
    assert_eq!(col.str_at(2), Some("ok"));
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
            matches!(
                &err,
                ArrowError::ExternalError(inner)
                    if matches!(inner.downcast_ref::<VolasError>(), Some(VolasError::UnsupportedDType(_)))
            ),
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

    assert_eq!(column_from_arrow(&s).unwrap().as_datetime().unwrap()[0], 2_000_000_000);
    assert_eq!(column_from_arrow(&ms).unwrap().as_datetime().unwrap()[0], 3_000_000);
    assert_eq!(column_from_arrow(&us).unwrap().as_datetime().unwrap()[0], 4_000);
    assert_eq!(column_from_arrow(&d32).unwrap().as_datetime().unwrap()[0], 86_400_000_000_000);
    assert_eq!(column_from_arrow(&d64).unwrap().as_datetime().unwrap()[0], 5_000_000);
}
