#[path = "support/ffi_helpers.rs"]
mod ffi_helpers;
use ffi_helpers::{column_from_c_capsules_with, frame_from_c_stream_with};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ffi::c_int;
use std::ptr::NonNull;
use std::sync::Arc;

use arrow_array::ffi::to_ffi;
use arrow_array::{
    Array, Decimal128Array, Decimal256Array, Float64Array, Int32Array, StringViewArray, TimestampMicrosecondArray,
    TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray, UInt64Array,
};
use arrow_buffer::{i256, Buffer, MutableBuffer};
use arrow_data::ArrayData;
use arrow_schema::{DataType, Field};
use volas_arrow::{
    ArrowInput, FFI_ArrowArray,
    FFI_ArrowArrayStream, FFI_ArrowSchema, ImportOptions,
};
use volas_core::{text_cast_price, Column, ColumnView, DType, FloatNaNMode, Result, TextCastCell, VolasError};

const BATCH_ROWS: [usize; 3] = [257, 509, 1021];
const ROWS: usize = BATCH_ROWS[0] + BATCH_ROWS[1] + BATCH_ROWS[2];
const WORD: usize = size_of::<i128>();
const LONG: &str = "a payload stored outside the string view";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Event {
    Next,
    Destination,
    Copy(usize),
    Free(usize),
    BatchReleased(usize),
    StreamReleased,
}

#[derive(Clone, Copy)]
struct Trace {
    events: [Option<Event>; 32],
    count: usize,
}

thread_local! {
    static STREAM_COUNTS: Cell<(usize, usize, usize)> = const { Cell::new((0, 0, 0)) };
    static TRACE: Cell<Option<Trace>> = const { Cell::new(None) };
}

fn record(event: Event) {
    let _ = STREAM_COUNTS.try_with(|counts| {
        let (pulls, batches, streams) = counts.get();
        match event {
            Event::Next => counts.set((pulls + 1, batches, streams)),
            Event::BatchReleased(_) => counts.set((pulls, batches + 1, streams)),
            Event::StreamReleased => counts.set((pulls, batches, streams + 1)),
            _ => {}
        }
    });
    let _ = TRACE.try_with(|trace| {
        if let Some(mut log) = trace.get() {
            if let Some(slot) = log.events.get_mut(log.count) {
                *slot = Some(event);
            }
            log.count += 1;
            trace.set(Some(log));
        }
    });
}

fn copy_bytes(layout: Layout) -> Option<usize> {
    let bytes = layout.size();
    (layout.align() == align_of::<i128>() && BATCH_ROWS.iter().any(|rows| WORD * rows == bytes))
        .then_some(bytes)
}

struct Counting;

// SAFETY: allocation and deallocation are forwarded to System with the original layout.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            if let Some(bytes) = copy_bytes(layout) {
                record(Event::Copy(bytes));
            } else if layout.size() == size_of::<f64>() * ROWS && layout.align() == align_of::<f64>() {
                record(Event::Destination);
            }
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if let Some(bytes) = copy_bytes(layout) {
            record(Event::Free(bytes));
        }
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

struct ProducerBuffer {
    _buffer: Buffer,
    batch: usize,
}

impl Drop for ProducerBuffer {
    fn drop(&mut self) {
        record(Event::BatchReleased(self.batch));
    }
}

struct Producer {
    dtype: DataType,
    batches: std::vec::IntoIter<ArrayData>,
}

unsafe extern "C" fn get_schema(stream: *mut FFI_ArrowArrayStream, out: *mut FFI_ArrowSchema) -> c_int {
    // SAFETY: the stream owns a live Producer and the consumer supplies an empty schema.
    let producer = unsafe { &*(*stream).private_data.cast::<Producer>() };
    unsafe { out.write(FFI_ArrowSchema::try_from(&producer.dtype).unwrap()) };
    0
}

unsafe extern "C" fn get_next(stream: *mut FFI_ArrowArrayStream, out: *mut FFI_ArrowArray) -> c_int {
    record(Event::Next);
    // SAFETY: the stream owns a live Producer and the consumer supplies an empty array.
    let producer = unsafe { &mut *(*stream).private_data.cast::<Producer>() };
    let array = producer.batches.next().map_or_else(FFI_ArrowArray::empty, |data| FFI_ArrowArray::new(&data));
    unsafe { out.write(array) };
    0
}

unsafe extern "C" fn release_stream(stream: *mut FFI_ArrowArrayStream) {
    record(Event::StreamReleased);
    // SAFETY: the consumer calls the release callback once on the live Producer.
    unsafe {
        drop(Box::from_raw((*stream).private_data.cast::<Producer>()));
        (*stream).release = None;
    }
}

fn stream(batches: Vec<ArrayData>) -> FFI_ArrowArrayStream {
    let producer = Producer { dtype: batches[0].data_type().clone(), batches: batches.into_iter() };
    FFI_ArrowArrayStream {
        get_schema: Some(get_schema),
        get_next: Some(get_next),
        get_last_error: None,
        release: Some(release_stream),
        private_data: Box::into_raw(Box::new(producer)).cast(),
    }
}

fn batch(columns: Vec<ArrayData>) -> ArrayData {
    let fields = columns.iter().enumerate().map(|(i, col)| Field::new(i.to_string(), col.data_type().clone(), true));
    // SAFETY: the children describe equal-length immutable buffers. Some fixtures
    // deliberately place or corrupt a buffer to test the consumer's validation.
    unsafe {
        ArrayData::builder(DataType::Struct(fields.collect::<Vec<_>>().into()))
            .len(columns[0].len())
            .child_data(columns)
            .build_unchecked()
    }
}

// The schema owns Arc field holders and its fixed-length field pointer slice.
fn schema_and_build_bytes(names: &[&str], nested_type_bytes: usize) -> usize {
    let header = 2 * size_of::<usize>();
    let schema = header + names.len() * (size_of::<Field>() + header + size_of::<arrow_schema::FieldRef>());
    let strings = names.len() * size_of::<String>() + 2 * names.iter().map(|name| name.len()).sum::<usize>();
    // The larger builder variant owns two vectors, their layout tag, a
    // validity builder and a NaN policy. A C tag precedes the union.
    let vectors = 2 * size_of::<Vec<u64>>() + size_of::<usize>();
    let writer = (vectors + size_of::<Option<volas_core::ValidityBuilder>>() + size_of::<FloatNaNMode>())
        .next_multiple_of(align_of::<usize>());
    let builders = names.len() * (size_of::<usize>() + size_of::<Column>().max(writer));
    schema + strings + nested_type_bytes + builders + names.len() * size_of::<Column>()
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
    let decimal = Decimal128Array::from_iter((0..rows + 2).map(|row| {
        present(row).then_some((1000 * index + row) as i128)
    }));
    let decimal = decimal.with_precision_and_scale(8, 0).unwrap().to_data();
    let buffer = place(decimal.buffers()[0].as_slice(), 8);
    let ptr = NonNull::new(buffer.as_ptr().cast_mut()).unwrap();
    let bytes = buffer.len();
    let owner = Arc::new(ProducerBuffer { _buffer: buffer, batch: index });
    // SAFETY: owner retains the complete, read-only allocation behind ptr.
    let watched = unsafe { Buffer::from_custom_allocation(ptr, bytes, owner) };
    let decimal = replace_values(decimal, watched).slice(1, rows);

    let views = StringViewArray::from_iter((0..rows + 2).map(|row| present(row).then_some(LONG))).to_data();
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

type StreamResult = Result<(Vec<String>, Vec<Column>, usize)>;

fn import_stream(batches: Vec<ArrayData>, options: ImportOptions) -> StreamResult {
    let mut stream = stream(batches);
    // SAFETY: the stream is fresh and each callback keeps its backing buffers alive.
    unsafe { frame_from_c_stream_with((&mut stream as *mut FFI_ArrowArrayStream).cast(), options) }
}

fn traced_import(copy: bool, cap: usize, malformed: Option<usize>) -> (StreamResult, Vec<Event>) {
    let mut batches: Vec<_> = (0..BATCH_ROWS.len()).map(|i| working_batch(i, malformed == Some(i))).collect();
    batches.insert(1, ArrayData::new_empty(batches[0].data_type()));
    TRACE.set(Some(Trace { events: [None; 32], count: 0 }));
    let result = import_stream(batches, ImportOptions { nan_to_na: volas_core::FloatNaNMode::Preserve, copy, max_bytes: Some(cap as u64) });
    let trace = TRACE.replace(None).unwrap();
    assert!(trace.count <= trace.events.len());
    (result, trace.events.into_iter().flatten().collect())
}

#[test]
fn only_the_current_arrow_batch_owns_realigned_buffers() {
    let present_rows: usize = BATCH_ROWS.iter().map(|&rows| (1..=rows).filter(|&row| present(row)).count()).sum();
    let masks = 2 * ROWS.div_ceil(64) * 8;
    let retained = ROWS * size_of::<f64>() + (ROWS + 1) * 8 + present_rows * LONG.len() + masks;
    let scratch = 2 * WORD * BATCH_ROWS[2];
    let peak = retained + scratch + ffi_helpers::stream_directory_bytes(4, 3, 2)
        + schema_and_build_bytes(&["0", "1"], 0);

    for copy in [false, true] {
        let (result, events) = traced_import(copy, peak, None);
        let (names, cols, rows) = result.unwrap();
        assert_eq!(names, ["0", "1"]);
        assert_eq!(rows, ROWS);
        let mut start = 0;
        for (batch, rows) in BATCH_ROWS.into_iter().enumerate() {
            for row in 1..=rows {
                let i = start + row - 1;
                if present(row) {
                    assert!(cols[0].is_valid(i));
                    assert_eq!(cols[0].get_f64(i).to_bits(), ((1000 * batch + row) as f64).to_bits());
                    assert_eq!(cols[1].str_at(i), Some(LONG));
                } else {
                    assert!(!cols[0].is_valid(i));
                    assert!(!cols[1].is_valid(i));
                }
            }
            start += rows;
        }

        let mut expected = vec![Event::Next; 5];
        expected.push(Event::Destination);
        let mut live = 0;
        let mut measured_peak = 0;
        for event in &events {
            match *event {
                Event::Copy(bytes) => {
                    live += bytes;
                    measured_peak = measured_peak.max(live);
                }
                Event::Free(bytes) => live -= bytes,
                _ => {}
            }
        }
        assert_eq!(live, 0, "{events:?}");
        assert_eq!(measured_peak, scratch, "{events:?}");
        for (batch, rows) in BATCH_ROWS.into_iter().enumerate() {
            let bytes = WORD * rows;
            expected.extend([Event::Copy(bytes), Event::Copy(bytes), Event::Free(bytes), Event::Free(bytes)]);
            expected.push(Event::BatchReleased(batch));
        }
        expected.push(Event::StreamReleased);
        assert_eq!(events, expected);

        let (result, events) = traced_import(copy, peak - 1, None);
        let error = result.unwrap_err().to_string();
        assert!(error.contains(&format!("would materialize {peak} bytes, over max_bytes={}", peak - 1)), "{error}");
        assert!(!events.iter().any(|event| matches!(event, Event::Destination | Event::Copy(_))), "{events:?}");
        assert_eq!(events.iter().filter(|event| matches!(event, Event::BatchReleased(_))).count(), 3, "{events:?}");

        for malformed in [0, 2] {
            let (result, events) = traced_import(copy, peak, Some(malformed));
            assert!(matches!(result, Err(VolasError::Value(message)) if message.contains("Mismatch between embedded prefix and data")));
            assert_eq!(events.iter().filter(|event| matches!(event, Event::BatchReleased(_))).count(), 3, "{events:?}");
            let expected_copies = 2 * (malformed + 1);
            assert_eq!(events.iter().filter(|event| matches!(event, Event::Copy(_))).count(), expected_copies, "{events:?}");
            assert_eq!(events.iter().filter(|event| matches!(event, Event::Free(_))).count(), expected_copies, "{events:?}");
            assert_eq!(events.last(), Some(&Event::StreamReleased));
        }
    }
}

#[test]
fn stream_directories_stop_fragmented_ingest_at_the_first_unfunded_batch() {
    const ROWS: usize = 128;
    let value_at = |row| 3 * row as i32 - 71;
    let make_batches = |batch_rows| {
        (0..ROWS).step_by(batch_rows).enumerate().map(|(i, start)| {
            let native = Int32Array::from_iter_values((start..start + batch_rows).map(value_at));
            let array = native.to_data();
            let buffer = array.buffers()[0].clone();
            let ptr = NonNull::new(buffer.as_ptr() as *mut u8).unwrap();
            let owner = Arc::new(ProducerBuffer { _buffer: buffer.clone(), batch: i });
            // SAFETY: the owner retains the original immutable Arrow allocation.
            let watched = unsafe { Buffer::from_custom_allocation(ptr, buffer.len(), owner) };
            batch(vec![replace_values(array, watched)])
        }).collect::<Vec<_>>()
    };
    let run = |batch_rows, cap| {
        STREAM_COUNTS.set((0, 0, 0));
        let result = import_stream(make_batches(batch_rows), ImportOptions {
            copy: true, max_bytes: Some(cap as u64), ..ImportOptions::default()
        });
        (result, STREAM_COUNTS.get())
    };
    #[cfg(target_pointer_width = "64")]
    // Keep the Python stream-cap fixture pinned to this independent C layout.
    assert_eq!(ffi_helpers::stream_directory_bytes(0, 1, 1), 176);
    let two_entries = ffi_helpers::stream_directory_bytes(2, 2, 1);
    let schema = schema_and_build_bytes(&["0"], 0);
    let cap = schema + two_entries + 2 * size_of::<i32>();
    let (result, counts) = run(1, cap);
    assert!(matches!(result, Err(VolasError::Value(message))
        if message.contains(&format!("over max_bytes={cap}"))));
    assert_eq!(counts, (3, ROWS, 1));

    for batch_rows in [1, ROWS] {
        let count = ROWS / batch_rows;
        let peak = schema + ffi_helpers::stream_directory_bytes(count.next_power_of_two(), count, 1)
            + ROWS * size_of::<i32>();
        let (error, failed_counts) = run(batch_rows, peak - 1);
        assert!(matches!(error, Err(VolasError::Value(message))
            if message.contains(&format!("would materialize {peak} bytes, over max_bytes={}", peak - 1))));
        assert_eq!(failed_counts, (count, count, 1));
        let (result, counts) = run(batch_rows, peak);
        let (names, columns, rows) = result.unwrap();
        assert_eq!(counts, (count + 1, count, 1));
        assert_eq!(names, ["0"]);
        assert_eq!(rows, ROWS);
        let volas_core::ColumnView::I32(values, validity) = columns[0].view() else {
            panic!("expected int32 stream values");
        };
        assert_eq!(values.as_slice(), (0..ROWS).map(value_at).collect::<Vec<_>>());
        assert!(!validity.has_nulls());
    }
}

fn read_input(data: &ArrayData) -> Result<ArrowInput> {
    let (mut array, schema) = to_ffi(data).map_err(|e| VolasError::Value(e.to_string()))?;
    // SAFETY: the array and schema are live, disjoint and stay alive through the call.
    unsafe { ArrowInput::from_c_capsules((&mut array as *mut FFI_ArrowArray).cast(), (&schema as *const FFI_ArrowSchema).cast()) }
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
        assert_eq!(col.is_valid(row), !matches!(expect, Expected::Missing), "{label}, row {row}");
        match *expect {
            Expected::I64(x) => assert_eq!(col.as_i64().unwrap()[row], x, "{label}, row {row}"),
            Expected::I32(x) => {
                let ColumnView::I32(values, _) = col.view() else { panic!("{label}: expected int32") };
                assert_eq!(values[row], x, "{label}, row {row}");
            }
            Expected::Instant(x) => assert_eq!(col.as_datetime().unwrap()[row], x, "{label}, row {row}"),
            Expected::Str(x) => assert_eq!(col.str_at(row), Some(x), "{label}, row {row}"),
            Expected::F64(x) => assert_eq!(col.get_f64(row).to_bits(), x.to_bits(), "{label}, row {row}"),
            Expected::Missing => {}
        }
    }
}

fn check_prices(label: &str, data: &ArrayData, dtype: DType, expected: &[Expected]) {
    let input = read_input(data).unwrap_or_else(|error| panic!("{label}: {error}"));
    let wanted = (dtype != DType::Utf8).then(|| text_cast_price(expected.iter().map(|cell| match *cell {
        Expected::I64(x) => TextCastCell::I64(x),
        Expected::I32(x) => TextCastCell::I32(x),
        Expected::Instant(x) => TextCastCell::Datetime(x),
        Expected::F64(x) => TextCastCell::F64(x),
        Expected::Missing => TextCastCell::Missing,
        Expected::Str(_) => panic!("a text column does not have a cast price"),
    })));
    assert_eq!(input.text_cast_price(volas_core::FloatNaNMode::Preserve).unwrap(), wanted, "{label}");
}

#[test]
fn arrow_leaf_dispatch_is_shared_by_both_import_shapes() {
    use Expected::*;

    let views = StringViewArray::from(vec![Some("before"), Some(LONG), None, Some("short"), Some("after")]);
    let cases: [(_, _, _, &[_]); 10] = [
        ("uint64", UInt64Array::from(vec![Some(i64::MAX as u64), None]).to_data(), DType::I64, &[I64(i64::MAX), Missing]),
        ("seconds", TimestampSecondArray::from(vec![Some(2), None]).to_data(), DType::Datetime, &[Instant(2_000_000_000), Missing]),
        ("milliseconds", TimestampMillisecondArray::from(vec![Some(-7), None]).to_data(), DType::Datetime, &[Instant(-7_000_000), Missing]),
        ("microseconds", TimestampMicrosecondArray::from(vec![Some(42), None]).to_data(), DType::Datetime, &[Instant(42_000), Missing]),
        ("nanoseconds", TimestampNanosecondArray::from(vec![Some(-97), None]).to_data(), DType::Datetime, &[Instant(-97), Missing]),
        ("aligned view window", views.to_data().slice(1, 3), DType::Utf8, &[Str(LONG), Missing, Str("short")]),
        ("eight-byte view window", move_values(views.to_data(), 8).slice(1, 3), DType::Utf8, &[Str(LONG), Missing, Str("short")]),
        ("four-byte int32", move_values(Int32Array::from(vec![Some(-7), None]).to_data(), 4), DType::I32, &[I32(-7), Missing]),
        ("eight-byte float64", move_values(Float64Array::from(vec![3.5, 0.0]).to_data(), 8), DType::F64, &[F64(3.5), F64(0.0)]),
        ("sixteen-byte float64", move_values(Float64Array::from(vec![-0.0, 1.0]).to_data(), 0), DType::F64, &[F64(-0.0), F64(1.0)]),
    ];

    for (label, data, dtype, cells) in cases {
        check_prices(label, &data, dtype, cells);
        for copy in [false, true] {
            let options = ImportOptions { nan_to_na: volas_core::FloatNaNMode::Preserve, copy, max_bytes: None };
            let single = read_column(&data, options).unwrap_or_else(|error| panic!("{label}: {error}"));
            check_cells(label, &single, dtype, cells);
            if dtype == DType::Utf8 {
                let input = read_input(&data).unwrap();
                let (_, retained) = volas_arrow::column_import_budget(
                    &[input], volas_arrow::BudgetImportOptions { copy, nan_to_na: FloatNaNMode::Preserve },
                ).unwrap();
                assert_eq!(retained, single.storage_bytes(), "{label}");
            }
            let (_, cols, height) = import_stream(vec![batch(vec![data.clone()]), batch(vec![data.clone()])], options)
                .unwrap_or_else(|error| panic!("{label}: {error}"));
            assert_eq!(height, cells.len() * 2, "{label}");
            check_cells(label, &cols[0], dtype, &cells.repeat(2));
        }
    }

    for (label, data, why) in [
        ("uint64 overflow", UInt64Array::from(vec![Some(9), Some(i64::MAX as u64 + 1)]).to_data(), "exceeds i64::MAX"),
        ("timestamp overflow", TimestampSecondArray::from(vec![Some(1), Some(i64::MAX)]).to_data(), "outside the datetime64[ns] range"),
        ("four-byte views", move_values(views.to_data(), 4), "views buffer is not aligned to 8 bytes"),
        ("four-byte float64", move_values(Float64Array::from(vec![1.0]).to_data(), 4), "values buffer is not aligned to 8 bytes"),
        ("two-byte int32", move_values(Int32Array::from(vec![1]).to_data(), 2), "values buffer is not aligned to 4 bytes"),
    ] {
        let priced = read_input(&data).and_then(|input| input.text_cast_price(volas_core::FloatNaNMode::Preserve)).unwrap_err().to_string();
        assert!(priced.contains(why), "{label}: {priced}");
        for copy in [false, true] {
            let options = ImportOptions { nan_to_na: volas_core::FloatNaNMode::Preserve, copy, max_bytes: None };
            let single = read_column(&data, options).unwrap_err().to_string();
            let streamed = import_stream(vec![batch(vec![data.clone()])], options).unwrap_err().to_string();
            assert_eq!(single, priced, "{label}");
            assert_eq!(streamed, priced, "{label}");
        }
    }
}

#[test]
fn decimal_width_selects_the_validated_decoder() {
    use Expected::*;

    let wide = i256::from_string("10000000000000000000000000000000000000000").unwrap();
    let narrow = Decimal128Array::from(vec![Some(99), Some(-125), None, Some(350)])
        .with_precision_and_scale(8, 2).unwrap().to_data();
    let wide = Decimal256Array::from(vec![Some(i256::ONE), Some(wide), None, Some(i256::from_i128(-125))])
        .with_precision_and_scale(45, 2).unwrap().to_data();
    let largest = i256::from_string(&"9".repeat(76)).unwrap();
    let extreme = Decimal256Array::from(vec![None, Some(largest), None, Some(i256::ZERO)])
        .with_precision_and_scale(76, i8::MIN).unwrap().to_data();
    for (label, data, cells) in [
        ("Decimal128", narrow, [F64(-1.25), Missing, F64(3.5)]),
        ("Decimal256", wide, [F64(1e38), Missing, F64(-1.25)]),
        ("Decimal256 with minimum scale", extreme, [F64(1e204), Missing, F64(0.0)]),
    ] {
        for offset in [0, 8] {
            let data = move_values(data.clone(), offset).slice(1, 3);
            check_prices(label, &data, DType::F64, &cells);
            for copy in [false, true] {
                let options = ImportOptions { nan_to_na: volas_core::FloatNaNMode::Preserve, copy, max_bytes: None };
                check_cells(label, &read_column(&data, options).unwrap(), DType::F64, &cells);
                let (_, cols, rows) = import_stream(vec![batch(vec![data.clone()]), batch(vec![data.clone()])], options).unwrap();
                assert_eq!(rows, cells.len() * 2, "{label}");
                check_cells(label, &cols[0], DType::F64, &cells.repeat(2));
            }
        }
    }
}

#[test]
fn stream_schema_refusal_precedes_pulls_and_counts_owned_names_without_borrowed_values() {
    for name in ["v".to_owned(), "long".repeat(1024)] {
        let dtype = DataType::Struct(vec![Field::new(&name, DataType::Float64, false)].into());
        let producer = |rows| {
            let child = Float64Array::from(vec![3.25; rows]).to_data();
            let entry = ArrayData::builder(dtype.clone()).len(rows).child_data(vec![child]).build().unwrap();
            stream(vec![entry])
        };
        let schema = schema_and_build_bytes(&[&name], 0);
        let empty_peak = schema + ffi_helpers::stream_directory_bytes(0, 1, 1);
        STREAM_COUNTS.set((0, 0, 0));
        let options = ImportOptions { max_bytes: Some((empty_peak - 1) as u64), ..ImportOptions::default() };
        let error = unsafe { volas_arrow::frame_from_c_stream(producer(0), options) }.unwrap_err();
        assert!(matches!(error, VolasError::Value(message)
            if message.contains(&format!("would materialize {empty_peak} bytes"))));
        assert_eq!(STREAM_COUNTS.get(), (0, 0, 1));
        let options = ImportOptions { max_bytes: Some(empty_peak as u64), ..options };
        let (names, columns, rows) = unsafe { volas_arrow::frame_from_c_stream(producer(0), options) }.unwrap();
        assert_eq!(names, [name.as_str()]);
        assert_eq!((columns[0].dtype(), rows), (DType::F64, 0));

        let peak = schema + ffi_helpers::stream_directory_bytes(1, 1, 1);
        let rows = 2000;
        let options = ImportOptions { copy: false, max_bytes: Some(peak as u64), ..options };
        let (names, columns, count) = unsafe { volas_arrow::frame_from_c_stream(producer(rows), options) }.unwrap();
        assert_eq!(names, [name.as_str()]);
        assert_eq!(count, rows);
        assert_eq!(columns[0].as_f64().unwrap(), vec![3.25; rows].as_slice());
        let mut caller = volas_core::MemoryBudget::with_cap(Some(0));
        let error = unsafe {
            volas_arrow::column_from_c_stream_in_budget(
                producer(rows), volas_arrow::BudgetImportOptions { copy: false, nan_to_na: FloatNaNMode::Preserve },
                &mut caller,
            )
        }.unwrap_err();
        assert!(matches!(error, VolasError::Memory(_)));
        assert_eq!(caller.committed(), 0);
    }
}
