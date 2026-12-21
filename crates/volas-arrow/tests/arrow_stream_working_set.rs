mod support;
#[path = "support/ffi_helpers.rs"]
mod ffi_helpers;
use ffi_helpers::{column_from_c_capsules_with, take_and_import_frame};
use support::{
    ar7_capped_budget, ar7_tracked_budget, assert_ar7_cap_bounded, assert_ar7_reclaimed,
};
use std::cell::Cell;
use std::ffi::c_int;
use std::ptr::NonNull;
use std::sync::Arc;

use arrow_array::ffi::to_ffi;
use arrow_array::{
    Array, Decimal128Array, Decimal256Array, Float64Array, Int32Array, Int64Array, StringViewArray,
    TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
    TimestampSecondArray, UInt64Array,
};
use arrow_buffer::{i256, Buffer, MutableBuffer};
use arrow_data::ArrayData;
use arrow_schema::{DataType, Field};
use volas_arrow::{FFI_ArrowArray, FFI_ArrowArrayStream, FFI_ArrowSchema, ImportOptions};
use volas_core::{Column, ColumnView, DType, DataFrame, MemoryRefusalOrigin, Result, VolasError};

const BATCH_ROWS: [usize; 3] = [4097, 8179, 16_381];
const ROWS: usize = BATCH_ROWS[0] + BATCH_ROWS[1] + BATCH_ROWS[2];
const WORD: usize = size_of::<i128>();
const LONG: &str = "a payload stored outside the string view";

thread_local! {
    static STREAM_COUNTS: Cell<(usize, usize, usize)> = const { Cell::new((0, 0, 0)) };
}

struct ProducerBuffer {
    _buffer: Buffer,
}

impl Drop for ProducerBuffer {
    fn drop(&mut self) {
        let (pulls, batches, streams) = STREAM_COUNTS.get();
        STREAM_COUNTS.set((pulls, batches + 1, streams));
    }
}

struct Producer {
    dtype: DataType,
    batches: std::vec::IntoIter<ArrayData>,
}

unsafe extern "C" fn get_schema(
    stream: *mut FFI_ArrowArrayStream,
    out: *mut FFI_ArrowSchema,
) -> c_int {
    // SAFETY: the stream owns a live Producer and the consumer supplies an empty schema.
    let producer = unsafe { &*(*stream).private_data.cast::<Producer>() };
    unsafe { out.write(FFI_ArrowSchema::try_from(&producer.dtype).unwrap()) };
    0
}

unsafe extern "C" fn get_next(
    stream: *mut FFI_ArrowArrayStream,
    out: *mut FFI_ArrowArray,
) -> c_int {
    let (pulls, batches, streams) = STREAM_COUNTS.get();
    STREAM_COUNTS.set((pulls + 1, batches, streams));
    // SAFETY: the stream owns a live Producer and the consumer supplies an empty array.
    let producer = unsafe { &mut *(*stream).private_data.cast::<Producer>() };
    let array = producer
        .batches
        .next()
        .map_or_else(FFI_ArrowArray::empty, |data| FFI_ArrowArray::new(&data));
    unsafe { out.write(array) };
    0
}

unsafe extern "C" fn release_stream(stream: *mut FFI_ArrowArrayStream) {
    let (pulls, batches, streams) = STREAM_COUNTS.get();
    STREAM_COUNTS.set((pulls, batches, streams + 1));
    // SAFETY: the consumer calls the release callback once on the live Producer.
    unsafe {
        drop(Box::from_raw((*stream).private_data.cast::<Producer>()));
        (*stream).release = None;
    }
}

fn stream(batches: Vec<ArrayData>) -> FFI_ArrowArrayStream {
    let producer = Producer {
        dtype: batches[0].data_type().clone(),
        batches: batches.into_iter(),
    };
    FFI_ArrowArrayStream {
        get_schema: Some(get_schema),
        get_next: Some(get_next),
        get_last_error: None,
        release: Some(release_stream),
        private_data: Box::into_raw(Box::new(producer)).cast(),
    }
}

fn batch(columns: Vec<ArrayData>) -> ArrayData {
    let fields = columns
        .iter()
        .enumerate()
        .map(|(i, col)| Field::new(i.to_string(), col.data_type().clone(), true));
    // SAFETY: the children describe equal-length immutable buffers. Some fixtures
    // deliberately place or corrupt a buffer to test the consumer's validation.
    unsafe {
        ArrayData::builder(DataType::Struct(fields.collect::<Vec<_>>().into()))
            .len(columns[0].len())
            .child_data(columns)
            .build_unchecked()
    }
}

fn place(bytes: &[u8], offset: usize) -> Buffer {
    let mut buffer = MutableBuffer::new(offset + bytes.len());
    buffer.resize(offset, 0);
    buffer.extend_from_slice(bytes);
    let buffer = Buffer::from(buffer).slice_with_length(offset, bytes.len());
    assert_eq!(buffer.as_ptr() as usize % 16, offset);
    buffer
}

fn replace_values(data: ArrayData, values: Buffer) -> ArrayData {
    let mut buffers = data.buffers().to_vec();
    buffers[0] = values;
    // SAFETY: the buffer backs the full declared extent. Only the import under
    // test interprets its contents, through the checks at the C interface.
    unsafe { data.into_builder().buffers(buffers).build_unchecked() }
}

fn move_values(data: ArrayData, offset: usize) -> ArrayData {
    let values = place(data.buffers()[0].as_slice(), offset);
    replace_values(data, values)
}

fn present(row: usize) -> bool {
    !row.is_multiple_of(4)
}

fn working_batch(index: usize, malformed: bool) -> ArrayData {
    let rows = BATCH_ROWS[index];
    let decimal = Decimal128Array::from_iter(
        (0..rows + 2).map(|row| present(row).then_some((1000 * index + row) as i128)),
    );
    let decimal = decimal.with_precision_and_scale(8, 0).unwrap().to_data();
    let buffer = place(decimal.buffers()[0].as_slice(), 8);
    let ptr = NonNull::new(buffer.as_ptr().cast_mut()).unwrap();
    let bytes = buffer.len();
    let owner = Arc::new(ProducerBuffer { _buffer: buffer });
    // SAFETY: owner retains the complete, read-only allocation behind ptr.
    let watched = unsafe { Buffer::from_custom_allocation(ptr, bytes, owner) };
    let decimal = replace_values(decimal, watched).slice(1, rows);

    let views =
        StringViewArray::from_iter((0..rows + 2).map(|row| present(row).then_some(LONG))).to_data();
    let mut raw = views.buffers()[0].as_slice().to_vec();
    if malformed {
        // Corrupt the first present long view's embedded prefix. Its range is
        // sound, so the C-Data checks pass and validation fails after realignment.
        let at = WORD;
        let view = u128::from_ne_bytes(raw[at..at + WORD].try_into().unwrap());
        let view = view ^ (1u128 << 32);
        raw[at..at + WORD].copy_from_slice(&view.to_ne_bytes());
    }
    let views = replace_values(views, place(&raw, 8)).slice(1, rows);
    batch(vec![decimal, views])
}

type StreamResult = Result<DataFrame>;

fn import_stream(batches: Vec<ArrayData>, options: ImportOptions) -> StreamResult {
    let mut stream = stream(batches);
    // SAFETY: the stream is fresh and each callback keeps its backing buffers alive.
    unsafe { take_and_import_frame((&mut stream as *mut FFI_ArrowArrayStream).cast(), options) }
}

fn import_working_set(
    copy: bool,
    cap: u64,
    malformed: Option<usize>,
) -> (StreamResult, usize, usize) {
    let mut batches: Vec<_> = (0..BATCH_ROWS.len())
        .map(|i| working_batch(i, malformed == Some(i)))
        .collect();
    batches.insert(1, ArrayData::new_empty(batches[0].data_type()));
    STREAM_COUNTS.set((0, 0, 0));
    let result = import_stream(
        batches,
        ImportOptions {
            copy,
            max_bytes: Some(cap),
            ..Default::default()
        },
    );
    let (_, released, stream_released) = STREAM_COUNTS.get();
    (result, released, stream_released)
}

#[test]
fn a_multibatch_stream_decodes_sliced_unaligned_values_and_releases_inputs() {
    // The cap fits decoded values and the active alignment copy while refusing room
    // for alignment copies of all batches beside the output.
    const CAP: u64 = 1792 * 1024;
    for copy in [false, true] {
        let (result, released, stream_released) = import_working_set(copy, CAP, None);
        assert_eq!((released, stream_released), (BATCH_ROWS.len(), 1));
        let frame = result.unwrap();
        assert_eq!(frame.names(), ["0", "1"]);
        assert_eq!(frame.height(), ROWS);
        let cols = frame.columns();
        let mut start = 0;
        for (batch, rows) in BATCH_ROWS.into_iter().enumerate() {
            for row in 1..=rows {
                let i = start + row - 1;
                if present(row) {
                    assert!(cols[0].is_valid(i));
                    assert_eq!(
                        cols[0].get_f64(i).to_bits(),
                        ((1000 * batch + row) as f64).to_bits()
                    );
                    assert_eq!(cols[1].str_at(i), Some(LONG));
                } else {
                    assert!(!cols[0].is_valid(i));
                    assert!(!cols[1].is_valid(i));
                }
            }
            start += rows;
        }

        let (error, released, stream_released) = import_working_set(copy, 1024, None);
        assert!(matches!(error, Err(VolasError::Value(message)) if message.contains("max_bytes=1024")));
        assert_eq!((released, stream_released), (BATCH_ROWS.len(), 1));

        for malformed in [0, 2] {
            let (result, released, stream_released) = import_working_set(copy, CAP, Some(malformed));
            assert!(matches!(result, Err(VolasError::Value(message)) if message.contains("Mismatch between embedded prefix and data")));
            assert_eq!((released, stream_released), (BATCH_ROWS.len(), 1));
        }
    }
}

#[test]
fn stream_directories_stop_fragmented_ingest_at_the_first_unfunded_batch() {
    const ROWS: usize = 128;
    let value_at = |row| 3 * row as i32 - 71;
    let make_batches = |batch_rows| {
        (0..ROWS)
            .step_by(batch_rows)
            .map(|start| {
                let native = Int32Array::from_iter_values((start..start + batch_rows).map(value_at));
                let array = native.to_data();
                let buffer = array.buffers()[0].clone();
                let ptr = NonNull::new(buffer.as_ptr() as *mut u8).unwrap();
                let owner = Arc::new(ProducerBuffer {
                    _buffer: buffer.clone(),
                });
                // SAFETY: the owner retains the original immutable Arrow allocation.
                let watched = unsafe { Buffer::from_custom_allocation(ptr, buffer.len(), owner) };
                batch(vec![replace_values(array, watched)])
            })
            .collect::<Vec<_>>()
    };
    let run = |batch_rows, cap| {
        STREAM_COUNTS.set((0, 0, 0));
        let result = import_stream(
            make_batches(batch_rows),
            ImportOptions {
                copy: true,
                max_bytes: Some(cap as u64),
                ..ImportOptions::default()
            },
        );
        (result, STREAM_COUNTS.get())
    };
    let (result, (pulled, released, streams)) = run(1, 4096);
    assert!(matches!(result, Err(VolasError::Value(message)) if message.contains("max_bytes=4096")));
    assert!(pulled < ROWS, "refused only after ingesting the entire stream");
    assert_eq!((released, streams), (ROWS, 1));

    for batch_rows in [1, ROWS] {
        let count = ROWS / batch_rows;
        let (result, (_, released, streams)) = run(batch_rows, 256 * 1024);
        let frame = result.unwrap();
        assert_eq!((released, streams), (count, 1));
        assert_eq!(frame.names(), ["0"]);
        assert_eq!(frame.height(), ROWS);
        let columns = frame.columns();
        let volas_core::ColumnView::I32(values, validity) = columns[0].view() else {
            panic!("expected int32 stream values");
        };
        assert_eq!(
            values.as_slice(),
            (0..ROWS).map(value_at).collect::<Vec<_>>()
        );
        assert!(!validity.has_nulls());
    }
}

#[test]
fn stream_admits_current_batch_floor_before_requesting_next_batch() {
    // AR7 Step 6 contract: batch 2 (cumulative 16_384 bytes) must refuse its floor
    // BEFORE calling get_next for batch 3.
    let make_batch = |offset: i64| {
        let native = Int64Array::from_iter_values(offset..offset + 1024);
        let array = native.to_data();
        let buffer = array.buffers()[0].clone();
        let ptr = NonNull::new(buffer.as_ptr() as *mut u8).unwrap();
        let owner = Arc::new(ProducerBuffer {
            _buffer: buffer.clone(),
        });
        // SAFETY: owner retains the immutable Arrow allocation.
        let watched = unsafe { Buffer::from_custom_allocation(ptr, buffer.len(), owner) };
        batch(vec![replace_values(array, watched)])
    };
    let batches = vec![make_batch(0), make_batch(1024), make_batch(2048)];
    STREAM_COUNTS.set((0, 0, 0));
    let result = import_stream(
        batches,
        ImportOptions {
            copy: true,
            max_bytes: Some(10_000),
            ..ImportOptions::default()
        },
    );
    let (pulled, released, streams) = STREAM_COUNTS.get();
    assert!(
        matches!(result, Err(VolasError::Value(ref msg)) if msg.contains("max_bytes=10000")),
        "expected cap refusal on batch 2, got {result:?}"
    );
    assert_eq!(
        pulled, 2,
        "batch 2 must admit cumulative floor and stop BEFORE requesting batch 3"
    );
    assert_eq!((released, streams), (3, 1));
}

fn read_column(data: &ArrayData, options: ImportOptions) -> Result<Column> {
    let (mut array, schema) = to_ffi(data).map_err(|e| VolasError::Value(e.to_string()))?;
    // SAFETY: this test hands over the array with its matching live schema.
    unsafe {
        column_from_c_capsules_with(
            (&mut array as *mut FFI_ArrowArray).cast(),
            (&schema as *const FFI_ArrowSchema).cast(),
            options,
        )
    }
}

#[derive(Clone, Copy, Debug)]
enum Expected {
    I64(i64),
    I32(i32),
    Instant(i64),
    Str(&'static str),
    F64(f64),
    Missing,
}

fn check_cells(label: &str, col: &Column, dtype: DType, expected: &[Expected]) {
    assert_eq!(col.dtype(), dtype, "{label}");
    assert_eq!(col.len(), expected.len(), "{label}");
    for (row, expect) in expected.iter().enumerate() {
        assert_eq!(
            col.is_valid(row),
            !matches!(expect, Expected::Missing),
            "{label}, row {row}"
        );
        match *expect {
            Expected::I64(x) => assert_eq!(col.as_i64().unwrap()[row], x, "{label}, row {row}"),
            Expected::I32(x) => {
                let ColumnView::I32(values, _) = col.view() else {
                    panic!("{label}: expected int32")
                };
                assert_eq!(values[row], x, "{label}, row {row}");
            }
            Expected::Instant(x) => {
                assert_eq!(col.as_datetime().unwrap()[row], x, "{label}, row {row}")
            }
            Expected::Str(x) => assert_eq!(col.str_at(row), Some(x), "{label}, row {row}"),
            Expected::F64(x) => {
                assert_eq!(col.get_f64(row).to_bits(), x.to_bits(), "{label}, row {row}")
            }
            Expected::Missing => {}
        }
    }
}

fn check_text_cast_budget(label: &str, single: &Column, doubled: &Column, dtype: DType) {
    let measure = |col: &Column| {
        let probe = volas_core::budget::MemoryBudget::tracked_with_quantum(1);
        let utf8 = col
            .astype_funded(volas_core::CastTarget::DType(DType::Utf8), &probe)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        let report = probe.report();
        let text_bytes: usize = (0..utf8.len())
            .map(|i| utf8.str_at(i).map_or(0, str::len))
            .sum();
        let validity_bytes = if utf8.validity().bitmap().is_some() {
            utf8.len().div_ceil(64) * std::mem::size_of::<u64>()
        } else {
            0
        };
        let retained_min =
            ((utf8.len() + 1) * std::mem::size_of::<i64>() + text_bytes + validity_bytes) as u64;
        (utf8, probe, report, retained_min)
    };
    let (utf8, probe, report, retained_min) = measure(single);
    if dtype == DType::Utf8 {
        assert_eq!(utf8.storage_identity(), single.storage_identity(), "{label}");
        let admitted_budget = ar7_tracked_budget();
        let mut admitted = single.clone();
        admitted.admit_on(&admitted_budget, "cast").unwrap();
        admitted_budget.reset_peak();
        let before = admitted_budget.report().reserved_bytes;
        let again = admitted
            .astype_funded(volas_core::CastTarget::DType(DType::Utf8), &admitted_budget)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        assert_eq!(again.storage_identity(), single.storage_identity(), "{label}");
        assert_eq!(admitted_budget.report().reserved_bytes, before, "{label}");
        assert_eq!(admitted_budget.report().peak_reserved_bytes, before, "{label}");
        drop((again, admitted));
        assert_ar7_reclaimed(&admitted_budget, 0);
        return;
    }
    let (utf8_2, probe_2, report_2, retained_min_2) = measure(doubled);
    assert_ar7_cap_bounded(&probe);
    assert_ar7_cap_bounded(&probe_2);
    assert_eq!(report.reserved_bytes, retained_min, "{label}");
    assert_eq!(report_2.reserved_bytes, retained_min_2, "{label}");
    drop(utf8);
    assert_ar7_reclaimed(&probe, retained_min);
    drop(utf8_2);
    assert_ar7_reclaimed(&probe_2, retained_min_2);

    let short = ar7_capped_budget(retained_min.saturating_sub(1));
    assert!(
        matches!(
            single.astype_funded(volas_core::CastTarget::DType(DType::Utf8), &short),
            Err(VolasError::Memory(ref f)) if f.origin == MemoryRefusalOrigin::ExplicitCap
        ),
        "{label}"
    );
    assert_eq!(short.report().reserved_bytes, 0, "{label}");
}

#[test]
fn arrow_leaf_dispatch_is_shared_by_both_import_shapes() {
    use Expected::*;

    let views = StringViewArray::from(vec![
        Some("before"),
        Some(LONG),
        None,
        Some("short"),
        Some("after"),
    ]);
    let cases: [(_, _, _, &[_]); 10] = [
        (
            "uint64",
            UInt64Array::from(vec![Some(i64::MAX as u64), None]).to_data(),
            DType::I64,
            &[I64(i64::MAX), Missing],
        ),
        (
            "seconds",
            TimestampSecondArray::from(vec![Some(2), None]).to_data(),
            DType::Datetime,
            &[Instant(2_000_000_000), Missing],
        ),
        (
            "milliseconds",
            TimestampMillisecondArray::from(vec![Some(-7), None]).to_data(),
            DType::Datetime,
            &[Instant(-7_000_000), Missing],
        ),
        (
            "microseconds",
            TimestampMicrosecondArray::from(vec![Some(42), None]).to_data(),
            DType::Datetime,
            &[Instant(42_000), Missing],
        ),
        (
            "nanoseconds",
            TimestampNanosecondArray::from(vec![Some(-97), None]).to_data(),
            DType::Datetime,
            &[Instant(-97), Missing],
        ),
        (
            "aligned view window",
            views.to_data().slice(1, 3),
            DType::Utf8,
            &[Str(LONG), Missing, Str("short")],
        ),
        (
            "eight-byte view window",
            move_values(views.to_data(), 8).slice(1, 3),
            DType::Utf8,
            &[Str(LONG), Missing, Str("short")],
        ),
        (
            "four-byte int32",
            move_values(Int32Array::from(vec![Some(-7), None]).to_data(), 4),
            DType::I32,
            &[I32(-7), Missing],
        ),
        (
            "eight-byte float64",
            move_values(Float64Array::from(vec![3.5, 0.0]).to_data(), 8),
            DType::F64,
            &[F64(3.5), F64(0.0)],
        ),
        (
            "sixteen-byte float64",
            move_values(Float64Array::from(vec![-0.0, 1.0]).to_data(), 0),
            DType::F64,
            &[F64(-0.0), F64(1.0)],
        ),
    ];

    for (label, data, dtype, cells) in cases {
        for copy in [false, true] {
            let options = ImportOptions {
                nan_to_na: volas_core::FloatNaNMode::Preserve,
                copy,
                max_bytes: None,
            };
            let single = read_column(&data, options).unwrap_or_else(|error| panic!("{label}: {error}"));
            check_cells(label, &single, dtype, cells);
            let frame = import_stream(vec![batch(vec![data.clone()]), batch(vec![data.clone()])], options)
                .unwrap_or_else(|error| panic!("{label}: {error}"));
            assert_eq!(frame.height(), cells.len() * 2, "{label}");
            let cols = frame.columns();
            check_cells(label, &cols[0], dtype, &cells.repeat(2));
            check_text_cast_budget(label, &single, &cols[0], dtype);
        }
    }

    for (label, data, why) in [
        (
            "uint64 overflow",
            UInt64Array::from(vec![Some(9), Some(i64::MAX as u64 + 1)]).to_data(),
            "exceeds i64::MAX",
        ),
        (
            "timestamp overflow",
            TimestampSecondArray::from(vec![Some(1), Some(i64::MAX)]).to_data(),
            "outside the datetime64[ns] range",
        ),
        (
            "four-byte views",
            move_values(views.to_data(), 4),
            "views buffer is not aligned to 8 bytes",
        ),
        (
            "four-byte float64",
            move_values(Float64Array::from(vec![1.0]).to_data(), 4),
            "values buffer is not aligned to 8 bytes",
        ),
        (
            "two-byte int32",
            move_values(Int32Array::from(vec![1]).to_data(), 2),
            "values buffer is not aligned to 4 bytes",
        ),
    ] {
        for copy in [false, true] {
            let options = ImportOptions {
                nan_to_na: volas_core::FloatNaNMode::Preserve,
                copy,
                max_bytes: None,
            };
            let single = read_column(&data, options).unwrap_err().to_string();
            let streamed = import_stream(vec![batch(vec![data.clone()])], options)
                .unwrap_err()
                .to_string();
            let mut budget = ar7_tracked_budget();
            let budgeted = unsafe {
                volas_arrow::import_column_stream_in(
                    stream(vec![batch(vec![data.clone()])]),
                    volas_arrow::BudgetImportOptions {
                        copy,
                        nan_to_na: volas_core::FloatNaNMode::Preserve,
                    },
                    &mut budget,
                )
            }
            .unwrap_err()
            .to_string();
            assert!(single.contains(why), "{label}: {single}");
            assert_eq!(single, streamed, "{label}");
            assert_eq!(single, budgeted, "{label}");
            assert_eq!(budget.report().refusal_count, 0, "{label}");
            assert_eq!(budget.report().reserved_bytes, 0, "{label}");
        }
    }
}

#[test]
fn decimal_width_selects_the_validated_decoder() {
    use Expected::*;

    let wide = i256::from_string("10000000000000000000000000000000000000000").unwrap();
    let narrow = Decimal128Array::from(vec![Some(99), Some(-125), None, Some(350)])
        .with_precision_and_scale(8, 2)
        .unwrap()
        .to_data();
    let wide = Decimal256Array::from(vec![
        Some(i256::ONE),
        Some(wide),
        None,
        Some(i256::from_i128(-125)),
    ])
    .with_precision_and_scale(45, 2)
    .unwrap()
    .to_data();
    let largest = i256::from_string(&"9".repeat(76)).unwrap();
    let extreme = Decimal256Array::from(vec![None, Some(largest), None, Some(i256::ZERO)])
        .with_precision_and_scale(76, i8::MIN)
        .unwrap()
        .to_data();
    for (label, data, cells) in [
        ("Decimal128", narrow, [F64(-1.25), Missing, F64(3.5)]),
        ("Decimal256", wide, [F64(1e38), Missing, F64(-1.25)]),
        (
            "Decimal256 with minimum scale",
            extreme,
            [F64(1e204), Missing, F64(0.0)],
        ),
    ] {
        for offset in [0, 8] {
            let data = move_values(data.clone(), offset).slice(1, 3);
            for copy in [false, true] {
                let options = ImportOptions {
                    nan_to_na: volas_core::FloatNaNMode::Preserve,
                    copy,
                    max_bytes: None,
                };
                let single = read_column(&data, options).unwrap();
                check_cells(label, &single, DType::F64, &cells);
                let frame = import_stream(
                    vec![batch(vec![data.clone()]), batch(vec![data.clone()])],
                    options,
                )
                .unwrap();
                assert_eq!(frame.height(), cells.len() * 2, "{label}");
                let doubled = &frame.columns()[0];
                check_cells(label, doubled, DType::F64, &cells.repeat(2));
                check_text_cast_budget(label, &single, doubled, DType::F64);
            }
        }
    }
}

#[test]
fn a_stream_funds_schema_names_and_retained_foreign_values() {
    let name = "long".repeat(1024);
    let dtype = DataType::Struct(vec![Field::new(&name, DataType::Float64, false)].into());
    let producer = |rows| {
        let child = Float64Array::from(vec![3.25; rows]).to_data();
        let entry = ArrayData::builder(dtype.clone())
            .len(rows)
            .child_data(vec![child])
            .build()
            .unwrap();
        stream(vec![entry])
    };
    let options = ImportOptions {
        max_bytes: Some(1024),
        ..ImportOptions::default()
    };
    let error = unsafe { volas_arrow::import_frame_stream(producer(0), options) }.unwrap_err();
    assert!(matches!(error, VolasError::Value(message) if message.contains("max_bytes=1024")));

    let options = ImportOptions {
        max_bytes: Some(256 * 1024),
        ..options
    };
    for rows in [0, 2000] {
        let frame = unsafe { volas_arrow::import_frame_stream(producer(rows), options) }.unwrap();
        assert_eq!(frame.names(), [name.as_str()]);
        assert_eq!(frame.height(), rows);
        assert_eq!(frame.columns()[0].as_f64().unwrap(), vec![3.25; rows]);
    }
    let mut budget = ar7_capped_budget(0);
    let error = unsafe {
        volas_arrow::import_column_stream_in(
            producer(2000),
            volas_arrow::BudgetImportOptions {
                copy: false,
                nan_to_na: volas_core::FloatNaNMode::Preserve,
            },
            &mut budget,
        )
    }
    .unwrap_err();
    assert!(matches!(error, VolasError::Memory(ref f) if f.origin == MemoryRefusalOrigin::ExplicitCap));
    assert_eq!(budget.report().reserved_bytes, 0);
}
