use super::*;
use crate::c_abi::{check_raw_array, format_spec, is_column_format, RawArray, RawSchema};
use crate::column_to_arrow;
use crate::import::ImportOptions;
use arrow_array::ffi::{to_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::Array;
use arrow_data::ArrayData;
use arrow_schema::DataType;
use std::ffi::{c_char, c_int, c_void};
use std::ptr::null_mut;
use volas_core::Column;

unsafe extern "C" fn noop(_: *mut RawSchema) {}

fn raw(format: *const c_char, name: *const c_char) -> RawSchema {
    RawSchema {
        format,
        name,
        metadata: std::ptr::null(),
        flags: 0,
        n_children: 0,
        children: null_mut(),
        dictionary: null_mut(),
        release: Some(noop),
        private_data: null_mut(),
    }
}

fn check(s: &RawSchema) -> String {
    // SAFETY: `s` is a live, fully initialised RawSchema with identical C-ABI layout to FFI_ArrowSchema.
    match unsafe { crate::ColumnSchema::from_c_schema((s as *const RawSchema).cast()) } {
        Ok(_) => "ok".into(),
        Err(e) => e.to_string(),
    }
}

fn check_stream_schema(mut schema: FFI_ArrowSchema) -> String {
    unsafe extern "C" fn get_schema(
        stream: *mut FFI_ArrowArrayStream,
        out: *mut FFI_ArrowSchema,
    ) -> c_int {
        // SAFETY: `private_data` points at `schema` on the caller's stack; move ownership into `*out`.
        let src = unsafe { &mut *(*stream).private_data.cast::<FFI_ArrowSchema>() };
        unsafe { *out = std::mem::replace(src, FFI_ArrowSchema::empty()) };
        0
    }
    unsafe extern "C" fn get_next(
        _: *mut FFI_ArrowArrayStream,
        out: *mut FFI_ArrowArray,
    ) -> c_int {
        // SAFETY: empty array signals end of stream.
        unsafe { *out = FFI_ArrowArray::empty() };
        0
    }
    unsafe extern "C" fn release_stream(stream: *mut FFI_ArrowArrayStream) {
        // SAFETY: mark this stack-backed stream released.
        unsafe { (*stream).release = None };
    }
    let stream = FFI_ArrowArrayStream {
        get_schema: Some(get_schema),
        get_next: Some(get_next),
        get_last_error: None,
        release: Some(release_stream),
        private_data: (&mut schema as *mut FFI_ArrowSchema).cast(),
    };
    // SAFETY: `schema` outlives `import_frame_stream` and its release callback owns its storage.
    unsafe { crate::import_frame_stream(stream, ImportOptions::default()) }
        .unwrap_err()
        .to_string()
}

#[test]
fn foreign_schemas_are_checked_before_arrow_reads_them() {
    let (fmt, bad) = (c"l".as_ptr(), c"\xff".as_ptr());
    let valid_schema = raw(fmt, c"x".as_ptr());
    assert_eq!(check(&valid_schema), "ok");
    // SAFETY: `valid_schema` is live and describes an Int64 column.
    assert_eq!(
        unsafe { crate::ColumnSchema::from_c_schema((&valid_schema as *const RawSchema).cast()) }
            .unwrap()
            .dtype(),
        volas_core::DType::I64
    );
    // SAFETY: `noop` ignores its argument (it only stands in for a live release).
    unsafe { noop(null_mut()) };
    // SAFETY: a null pointer is rejected before any read.
    assert!(unsafe { crate::ColumnSchema::from_c_schema(std::ptr::null()) }
        .unwrap_err()
        .to_string()
        .contains("released"));
    let mut released = raw(fmt, std::ptr::null());
    released.release = None;
    assert!(check(&released).contains("released"));
    assert!(check(&raw(std::ptr::null(), std::ptr::null())).contains("format"));
    assert!(check(&raw(bad, std::ptr::null())).contains("format"));
    assert!(check(&raw(fmt, bad)).contains("name"));
    let mut negative = raw(fmt, std::ptr::null());
    negative.n_children = -1;
    assert!(check(&negative).contains("children"));
    let mut missing = raw(fmt, std::ptr::null());
    missing.n_children = 1;
    assert!(check(&missing).contains("children"));

    // Capsule import checks the foreign schema before consuming the array capsule.
    let (mut live_array, _) = to_ffi(&arrow_array::Int64Array::from(vec![1i64]).to_data()).unwrap();
    // SAFETY: `live_array` is live; `released` is an already-released schema rejected before reading.
    let capsule_err = unsafe {
        ArrowInput::from_c_capsules(
            (&mut live_array as *mut FFI_ArrowArray).cast(),
            (&released as *const RawSchema).cast(),
        )
    }
    .err()
    .expect("released schema must fail capsule import")
    .to_string();
    assert!(capsule_err.contains("released"), "{capsule_err}");
    assert!(!live_array.is_released());
    drop(live_array);

    // a column has no children: only a stream's struct envelope does
    let stream_raw = |s: RawSchema| {
        // SAFETY: `RawSchema` matches `FFI_ArrowSchema` field for field and uses `noop` release.
        check_stream_schema(unsafe { std::mem::transmute::<RawSchema, FFI_ArrowSchema>(s) })
    };
    let mut slots: [*mut RawSchema; 1] = [null_mut()];
    let mut null_child = raw(c"+s".as_ptr(), std::ptr::null());
    null_child.n_children = 1;
    null_child.children = slots.as_mut_ptr();
    assert!(stream_raw(null_child).contains("child schema is null"));
    let mut child = raw(bad, std::ptr::null());
    slots[0] = &mut child;
    let mut bad_child_struct = raw(c"+s".as_ptr(), std::ptr::null());
    bad_child_struct.n_children = 1;
    bad_child_struct.children = slots.as_mut_ptr();
    assert!(stream_raw(bad_child_struct).contains("format"));
    let mut dict_value = raw(bad, std::ptr::null());
    let mut with_dict = raw(fmt, std::ptr::null());
    with_dict.dictionary = &mut dict_value;
    assert!(check(&with_dict).contains("format"));
    with_dict.format = c"g".as_ptr();
    assert!(check(&with_dict).contains(r#"unsupported Arrow column format "g""#));

    let column = FFI_ArrowSchema::try_from(&DataType::Int64).unwrap();
    let wrong_root = check_stream_schema(column);
    assert!(wrong_root.contains(r#"unsupported Arrow stream format "l""#));
}

unsafe extern "C" fn released(array: *mut RawArray) {
    // SAFETY: the consumer passes the live struct it is releasing.
    unsafe { (*array).release = None };
}

#[test]
fn unsupported_columns_are_rejected_by_c_format() {
    let types = [
        (DataType::FixedSizeBinary(64), "w:64"),
        (DataType::FixedSizeList(
            std::sync::Arc::new(arrow_schema::Field::new("item", DataType::Int64, true)), 64,
        ), "+w:64"),
        (DataType::Dictionary(
            Box::new(DataType::Int32), Box::new(DataType::FixedSizeBinary(64)),
        ), "w:64"),
    ];
    for (dtype, format) in types {
        let (mut array, schema) = to_ffi(&ArrayData::new_empty(&dtype)).unwrap();
        // SAFETY: arrow-rs just exported the live pair.
        let result = unsafe {
            column_from_c_capsules_with(
                (&mut array as *mut FFI_ArrowArray).cast(),
                (&schema as *const FFI_ArrowSchema).cast(),
                ImportOptions { nan_to_na: volas_core::FloatNaNMode::Preserve, copy: false, max_bytes: None },
            )
        };
        let error = result.unwrap_err().to_string();
        assert!(error.contains(&format!("unsupported Arrow column format {format:?}")), "{error}");
    }
}

/// The C-format admission and the import dispatch name one set of types: a
/// type is admitted exactly when volas can import it.
#[test]
fn admitted_formats_are_exactly_the_importable_types() {
    use arrow_schema::{Field, IntervalUnit, TimeUnit};
    use std::sync::Arc;
    let item = || Arc::new(Field::new("item", DataType::Int64, true));
    let tz = Some("UTC".into());
    let types = [
        DataType::Null, DataType::Boolean, DataType::Int8, DataType::Int16, DataType::Int32,
        DataType::Int64, DataType::UInt8, DataType::UInt16, DataType::UInt32, DataType::UInt64,
        DataType::Float16, DataType::Float32, DataType::Float64,
        DataType::Timestamp(TimeUnit::Second, None), DataType::Timestamp(TimeUnit::Millisecond, None),
        DataType::Timestamp(TimeUnit::Microsecond, None), DataType::Timestamp(TimeUnit::Nanosecond, tz),
        DataType::Date32, DataType::Date64, DataType::Time32(TimeUnit::Second),
        DataType::Time64(TimeUnit::Nanosecond), DataType::Duration(TimeUnit::Second),
        DataType::Interval(IntervalUnit::MonthDayNano), DataType::Decimal128(12, 2),
        DataType::Decimal256(40, 2), DataType::Utf8, DataType::LargeUtf8, DataType::Utf8View,
        DataType::Binary, DataType::LargeBinary, DataType::BinaryView, DataType::FixedSizeBinary(64),
        DataType::List(item()), DataType::LargeList(item()), DataType::FixedSizeList(item(), 64),
        DataType::Struct(vec![Field::new("a", DataType::Int64, true)].into()),
    ];
    for dtype in types {
        let format = FFI_ArrowSchema::try_from(&dtype).unwrap().format().to_owned();
        let owned = |dtype| crate::column_from_arrow_with(&arrow_array::new_empty_array(dtype), ImportOptions { nan_to_na: volas_core::FloatNaNMode::Preserve, copy: true, max_bytes: None }).is_ok();
        let imported = owned(&dtype);
        assert_eq!(is_column_format(&format, false), imported, "{dtype:?} ({format:?})");
        let keyed = DataType::Dictionary(Box::new(DataType::Int32), Box::new(dtype.clone()));
        let dictionary = owned(&keyed);
        assert_eq!(imported, dictionary, "dictionary of {dtype:?}");
    }
    for key in ["c", "C", "s", "S", "i", "I", "l", "L"] {
        assert!(is_column_format(key, true));
    }
    assert!(!is_column_format("g", true));
}

/// An empty string array still has its two buffers (offsets, values): a producer
/// handing over none is refused before arrow-rs builds — and asserts on — the array.
#[test]
fn an_empty_string_array_without_its_buffers_is_refused() {
    for dtype in [DataType::Utf8, DataType::LargeUtf8] {
        let bare = RawArray {
            length: 0,
            null_count: 0,
            offset: 0,
            n_buffers: 0,
            n_children: 0,
            buffers: null_mut(),
            children: null_mut(),
            dictionary: null_mut(),
            release: Some(released),
            private_data: null_mut(),
        };
        // SAFETY: `RawArray` is the C-Data array struct `FFI_ArrowArray` wraps, field
        // for field; the array is live until its `release` runs.
        let mut array = unsafe { std::mem::transmute::<RawArray, FFI_ArrowArray>(bare) };
        let schema = FFI_ArrowSchema::try_from(&dtype).unwrap();
        // SAFETY: a live C-Data pair, as a faulty producer exports it.
        let err = unsafe {
            column_from_c_capsules_with(
                (&mut array as *mut FFI_ArrowArray).cast(),
                (&schema as *const FFI_ArrowSchema).cast(),
                ImportOptions { nan_to_na: volas_core::FloatNaNMode::Preserve, copy: true, max_bytes: None },
            )
        }
        .unwrap_err();
        assert!(err.to_string().contains("has 3 buffers, got 0"), "{err}");
        // the empty array a real producer exports is still read
        let whole = column_to_arrow(&Column::str(Vec::new())).unwrap();
        let (mut array, schema) = to_ffi(&whole.to_data()).unwrap();
        // SAFETY: a live, just-exported C-Data pair.
        assert_eq!(
            unsafe {
                column_from_c_capsules_with(
                    (&mut array as *mut FFI_ArrowArray).cast(),
                    (&schema as *const FFI_ArrowSchema).cast(),
                    ImportOptions { nan_to_na: volas_core::FloatNaNMode::Preserve, copy: true, max_bytes: None },
                )
            }
            .unwrap()
            .len(),
            0
        );
    }
}

/// `a` checked against a schema of its own shape: format `n` (no buffers) or `l`
/// (two), and as many `n` children — and an `n` dictionary — as it has.
fn check_shaped(a: &RawArray) -> Result<()> {
    let mut leaf = raw(c"n".as_ptr(), std::ptr::null());
    let leaf: *mut RawSchema = &mut leaf;
    let mut children = vec![leaf; a.n_children.max(0) as usize];
    let format = if a.n_buffers == 2 { c"l" } else { c"n" };
    let schema = RawSchema {
        n_children: a.n_children,
        children: children.as_mut_ptr(),
        dictionary: if a.dictionary.is_null() { null_mut() } else { leaf },
        ..raw(format.as_ptr(), std::ptr::null())
    };
    check_raw_array(a, &schema)
}

/// A foreign array struct is checked field by field before arrow-rs reads it.
#[test]
fn foreign_array_fields_are_checked_before_arrow_reads_them() {
    let blank = || RawArray {
        length: 2,
        null_count: 0,
        offset: 0,
        n_buffers: 0,
        n_children: 0,
        buffers: null_mut(),
        children: null_mut(),
        dictionary: null_mut(),
        release: Some(released),
        private_data: null_mut(),
    };
    let check = |a: &RawArray| match check_shaped(a) {
        Ok(()) => "ok".to_string(),
        Err(e) => e.to_string(),
    };
    assert_eq!(check(&blank()), "ok");
    for (length, offset) in [(-1, 0), (0, -1)] {
        assert!(check(&RawArray { length, offset, ..blank() }).contains("out of range"));
    }
    // a bitmap-only array may be as long as the C type allows; values scale by item
    assert_eq!(check(&RawArray { length: i64::MAX - 1, ..blank() }), "ok");
    let mut slots: [*const c_void; 2] = [std::ptr::null(), std::ptr::null()];
    let with_buffers = |n: i64, buffers: *mut *const c_void| RawArray { n_buffers: n, buffers, ..blank() };
    assert!(check(&RawArray { length: i64::MAX / 16, ..with_buffers(2, slots.as_mut_ptr()) }).contains("out of range"));
    assert!(check(&with_buffers(-1, null_mut())).contains("buffers are inconsistent"));
    assert!(check(&with_buffers(2, null_mut())).contains("buffers are inconsistent"));
    for null_count in [-2, 3] {
        assert!(check(&RawArray { null_count, ..blank() }).contains("null count"));
    }
    assert_eq!(check(&RawArray { null_count: -1, ..with_buffers(2, slots.as_mut_ptr()) }), "ok");
    // nulls counted without a validity bitmap
    assert!(check(&RawArray { null_count: 1, ..with_buffers(2, slots.as_mut_ptr()) }).contains("a null count of 1 for 2 cells"));
    let bits = [0b01u8];
    slots[0] = bits.as_ptr().cast();
    assert_eq!(check(&RawArray { null_count: 1, ..with_buffers(2, slots.as_mut_ptr()) }), "ok");
    assert!(check(&RawArray { n_children: -1, ..blank() }).contains("children are inconsistent"));
    assert!(check(&RawArray { n_children: 1, ..blank() }).contains("children are inconsistent"));
    let mut children: [*mut RawArray; 1] = [null_mut()];
    assert!(check(&RawArray { n_children: 1, children: children.as_mut_ptr(), ..blank() }).contains("child array is null"));
    let mut child = RawArray { length: -1, ..blank() };
    children[0] = &mut child;
    assert!(check(&RawArray { n_children: 1, children: children.as_mut_ptr(), ..blank() }).contains("out of range"));
    // SAFETY: `children[0]` points at `child`, live on this frame.
    unsafe { (*children[0]).length = 2 };
    assert_eq!(check(&RawArray { n_children: 1, children: children.as_mut_ptr(), ..blank() }), "ok");
    let mut dictionary = RawArray { offset: -3, ..blank() };
    assert!(check(&RawArray { dictionary: &mut dictionary, ..blank() }).contains("out of range"));
}

#[test]
fn primitive_buffer_bound_accounts_for_arrow_rusts_bit_arithmetic() {
    // An `int64` ("l") window whose bit count passes `usize`, though its bytes would not.
    let mut slots = [std::ptr::null::<c_void>(); 2];
    let array = RawArray {
        length: (usize::MAX / 64) as i64,
        null_count: 0,
        offset: 0,
        n_buffers: 2,
        n_children: 0,
        buffers: slots.as_mut_ptr(),
        children: null_mut(),
        dictionary: null_mut(),
        release: Some(released),
        private_data: null_mut(),
    };
    let error = check_shaped(&array).unwrap_err().to_string();
    assert!(error.contains("out of range"), "{error}");
}

/// An empty string array whose offsets buffer starts at `offsets`, imported as a
/// producer exports it with `offset` and `null_count`.
fn import_empty_strings(dtype: &DataType, offsets: *const c_void, offset: i64, null_count: i64) -> Result<Column> {
    let values = [0u8; 8];
    let mut buffers: [*const c_void; 3] = [std::ptr::null(), offsets, values.as_ptr().cast()];
    let raw = RawArray {
        length: 0,
        null_count,
        offset,
        n_buffers: 3,
        n_children: 0,
        buffers: buffers.as_mut_ptr(),
        children: null_mut(),
        dictionary: null_mut(),
        release: Some(released),
        private_data: null_mut(),
    };
    // SAFETY: `RawArray` is the C-Data array struct `FFI_ArrowArray` wraps, field for
    // field; it and the buffers it points to live until the import returns.
    let mut array = unsafe { std::mem::transmute::<RawArray, FFI_ArrowArray>(raw) };
    let schema = FFI_ArrowSchema::try_from(dtype).unwrap();
    // SAFETY: a live C-Data pair, as a faulty producer exports it.
    unsafe {
        column_from_c_capsules_with(
            (&mut array as *mut FFI_ArrowArray).cast(),
            (&schema as *const FFI_ArrowSchema).cast(),
            ImportOptions { nan_to_na: volas_core::FloatNaNMode::Preserve, copy: true, max_bytes: None },
        )
    }
}

/// An empty string array is still checked as far as building it reads it: a
/// misaligned offsets buffer, an offset past it (or negative) and a null count are
/// refused with an error — never a panic inside arrow-rs.
#[test]
fn an_empty_string_array_is_checked_before_it_is_built() {
    let offsets = [0u64; 4]; // 32 zeroed bytes, aligned for either offset width
    let base = offsets.as_ptr().cast::<u8>();
    for dtype in [DataType::Utf8, DataType::LargeUtf8] {
        let refused = |offsets: *const u8, offset: i64, null_count: i64| {
            std::panic::catch_unwind(|| import_empty_strings(&dtype, offsets.cast(), offset, null_count))
                .expect("an error, not a panic")
                .expect_err("refused")
                .to_string()
        };
        // SAFETY: one byte into the 32-byte buffer above.
        let misaligned = unsafe { base.add(1) };
        assert!(refused(misaligned, 0, 0).contains("not aligned"));
        assert!(refused(base, 1 << 62, 0).contains("out of range"));
        assert!(refused(base, -1, 0).contains("out of range"));
        assert!(refused(base, 0, 5).contains("a null count of 5 for 0 cells"));
        // a zero-length slice at an offset inside its parent's offsets is read
        assert_eq!(import_empty_strings(&dtype, base.cast(), 2, 0).unwrap().len(), 0);
    }
}

/// `array`'s C-Data pair taken through the capsule path, nothing of it read yet.
fn input(array: &ArrayData) -> ArrowInput {
    let (mut array, schema) = to_ffi(array).unwrap();
    // SAFETY: a live pair arrow-rs just exported, handed over as capsule payloads.
    unsafe { ArrowInput::from_c_capsules((&mut array as *mut FFI_ArrowArray).cast(), (&schema as *const FFI_ArrowSchema).cast()) }
        .unwrap()
}

/// An admitted input prices its import — with the live slice it copies to read
/// An unaligned decimal128 array on Arrow's 8-byte alignment (not Rust's 16)
/// is admitted, classified, and materialized into the expected float64 column.
#[test]
fn an_unaligned_arrow_input_materializes_its_decoded_cells() {
    use arrow_array::Decimal128Array;
    use arrow_buffer::Buffer;

    // decimal values 8 bytes past a 16-byte boundary: Arrow's alignment, not Rust's
    let decimals = Decimal128Array::from(vec![Some(150), None, Some(-25), Some(7)])
        .with_precision_and_scale(10, 2)
        .unwrap()
        .to_data();
    let values = decimals.buffers()[0].as_slice();
    let mut words = vec![0u64; values.len() / 8 + 1];
    let skip = usize::from((words.as_ptr() as usize).is_multiple_of(16));
    for (word, chunk) in words[skip..].iter_mut().zip(values.chunks(8)) {
        *word = u64::from_ne_bytes(chunk.try_into().unwrap());
    }
    let moved = Buffer::from_vec(words).slice_with_length(skip * 8, values.len());
    assert_eq!(moved.as_ptr() as usize % 16, 8);
    // SAFETY: the same values, at an address Arrow admits.
    let window = unsafe { decimals.clone().into_builder().buffers(vec![moved]).build_unchecked() }.slice(1, 3);
    let decimal = input(&window);
    assert_eq!(decimal.rows(), 3);
    assert_eq!(decimal.schema().dtype(), volas_core::DType::F64);
    let column = decimal.into_column(ImportOptions::default()).unwrap();
    assert!(!column.is_valid(0));
    assert_eq!((column.get_f64(1), column.get_f64(2)), (-0.25, 0.07));
}

/// Schema-only and array capsules use the same validated Arrow leaf mapping.
#[test]
fn schema_classification_matches_materialized_dtype_for_every_admitted_format() {
    use arrow_schema::TimeUnit;

    let admitted = [
        DataType::Null,
        DataType::Boolean,
        DataType::Int8,
        DataType::Int16,
        DataType::Int32,
        DataType::Int64,
        DataType::UInt8,
        DataType::UInt16,
        DataType::UInt32,
        DataType::UInt64,
        DataType::Float32,
        DataType::Float64,
        DataType::Timestamp(TimeUnit::Second, None),
        DataType::Timestamp(TimeUnit::Millisecond, None),
        DataType::Timestamp(TimeUnit::Microsecond, None),
        DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
        DataType::Date32,
        DataType::Date64,
        DataType::Decimal128(12, 2),
        DataType::Decimal256(40, 2),
        DataType::Utf8,
        DataType::LargeUtf8,
        DataType::Utf8View,
    ];

    for dtype in admitted {
        for wrapped in [
            dtype.clone(),
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(dtype.clone())),
        ] {
            let empty = arrow_array::new_empty_array(&wrapped);
            let (mut array, schema) = to_ffi(&empty.to_data()).unwrap();
            let from_schema = unsafe { crate::ColumnSchema::from_c_schema(&schema) }.unwrap().dtype();
            let input = unsafe {
                ArrowInput::from_c_capsules(
                    (&mut array as *mut FFI_ArrowArray).cast(),
                    (&schema as *const FFI_ArrowSchema).cast(),
                )
            }
            .unwrap();
            let from_input = input.schema().dtype();
            let column = input
                .into_column(ImportOptions {
                    copy: true,
                    ..ImportOptions::default()
                })
                .unwrap();
            assert_eq!(from_schema, from_input, "{wrapped:?}");
            assert_eq!(from_input, column.dtype(), "{wrapped:?}");
        }
    }

    for key in ["c", "C", "s", "S", "i", "I", "l", "L"] {
        let spec =
            format_spec(key.as_bytes()).expect("dictionary key format must be in format_spec");
        assert!(
            spec.dictionary_key,
            "expected dictionary_key=true for {key:?}"
        );
        assert!(is_column_format(key, true));
    }
    for non_key in [
        "+s",
        "n",
        "b",
        "f",
        "g",
        "u",
        "U",
        "vu",
        "tdD",
        "tdm",
        "tsn:",
        "d:10,2",
        "d:40,2,256",
    ] {
        let spec = format_spec(non_key.as_bytes()).expect("format must be in format_spec");
        assert!(
            !spec.dictionary_key,
            "expected dictionary_key=false for {non_key:?}"
        );
        assert!(!is_column_format(non_key, true));
    }
}

#[test]
fn arrow_input_from_c_capsules_empties_array_and_is_send() {
    fn assert_send<T: Send>() {}
    assert_send::<ArrowInput>();

    let (mut array, schema) = column_to_c_data(&Column::i64(vec![7, 8, 9])).unwrap();
    let array_ptr = (&mut array as *mut FFI_ArrowArray).cast::<c_void>();
    let schema_ptr = (&schema as *const FFI_ArrowSchema).cast::<c_void>();
    // SAFETY: `array` and `schema` are a fresh, valid C-Data pair owned by this test.
    let input = unsafe { ArrowInput::from_c_capsules(array_ptr, schema_ptr) }.unwrap();
    assert!(array.is_released(), "array capsule slot must be emptied on take");
    // SAFETY: `array` is alive and already released; `schema` is alive.
    let second = unsafe { ArrowInput::from_c_capsules(array_ptr, schema_ptr) }
        .err()
        .expect("second consume must fail")
        .to_string();
    assert!(second.contains("already released"), "{second}");
    drop((array, schema));

    let col = std::thread::spawn(move || input.into_column(ImportOptions::default()))
        .join()
        .unwrap()
        .unwrap();
    assert_eq!(col.as_i64().unwrap(), &[7, 8, 9]);
}
