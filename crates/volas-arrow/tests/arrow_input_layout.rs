//! Arrow defines what an import admits. A decimal's format is held to Arrow's precision
//! and scale rules when its schema is admitted, before any value is read, whether the
//! decimal is a column, a dictionary's values or a stream's column. A buffer Arrow
//! aligns — string views on 8 bytes, as an IPC reader leaves them — imports wherever
//! it lies, through C-Data, capsules and streams alike: the live slice Rust cannot
//! borrow in place is copied once the import, priced with that copy, is admitted.
#[path = "support/ffi_helpers.rs"]
mod ffi_helpers;
use ffi_helpers::{column_from_c_capsules_with, frame_from_c_stream_with};
#[path = "support/allocation.rs"]
mod allocation;

use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use arrow_array::ffi::to_ffi;
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::types::Int32Type;
use arrow_array::{Array, ArrayRef, Decimal128Array, Decimal256Array, DictionaryArray, Int32Array, StringViewArray};
use arrow_buffer::{i256, Buffer};
use arrow_data::ArrayData;
use arrow_schema::ffi::Flags;
use arrow_schema::{DataType, Field};
use volas_arrow::{
    FFI_ArrowArray, FFI_ArrowSchema,
    ImportOptions,
};
use volas_core::Column;

/// A stream producer: one nullable column `x` of format `column`, then `batches`.
struct Producer {
    column: String,
    batches: Vec<ArrayData>,
    requested: Arc<AtomicUsize>,
}

unsafe extern "C" fn produce_schema(stream: *mut FFI_ArrowArrayStream, out: *mut FFI_ArrowSchema) -> c_int {
    // SAFETY: the stream's private data is its live producer; `out` is the consumer's
    // empty schema struct.
    unsafe {
        let producer = &*(*stream).private_data.cast::<Producer>();
        let column = FFI_ArrowSchema::try_new(&producer.column, vec![], None)
            .and_then(|column| column.with_name("x"))
            .and_then(|column| column.with_flags(Flags::NULLABLE))
            .unwrap();
        out.write(FFI_ArrowSchema::try_new("+s", vec![column], None).unwrap());
    }
    0
}

unsafe extern "C" fn produce_batch(stream: *mut FFI_ArrowArrayStream, out: *mut FFI_ArrowArray) -> c_int {
    // SAFETY: as for the schema, with the consumer's empty array struct.
    unsafe {
        let producer = &mut *(*stream).private_data.cast::<Producer>();
        let next = producer.requested.fetch_add(1, Ordering::SeqCst);
        out.write(producer.batches.get(next).map_or_else(FFI_ArrowArray::empty, FFI_ArrowArray::new));
    }
    0
}

unsafe extern "C" fn release_producer(stream: *mut FFI_ArrowArrayStream) {
    // SAFETY: the consumer releases the live stream once.
    unsafe {
        drop(Box::from_raw((*stream).private_data.cast::<Producer>()));
        (*stream).release = None;
    }
}

/// Import a stream of `batches` whose column `x` has format `column`: the frame, and
/// how many batches the import requested.
fn import_stream(column: &str, batches: Vec<ArrayData>, options: ImportOptions) -> (Result<Vec<Column>, String>, usize) {
    let requested = Arc::new(AtomicUsize::new(0));
    let producer = Box::new(Producer { column: column.into(), batches, requested: requested.clone() });
    let mut stream = FFI_ArrowArrayStream {
        get_schema: Some(produce_schema),
        get_next: Some(produce_batch),
        get_last_error: None,
        release: Some(release_producer),
        private_data: Box::into_raw(producer).cast(),
    };
    // SAFETY: a live stream owning its producer; the import takes it over.
    let imported = unsafe { frame_from_c_stream_with((&mut stream as *mut FFI_ArrowArrayStream).cast(), options) };
    (imported.map(|(_, columns, _)| columns).map_err(|e| e.to_string()), requested.load(Ordering::SeqCst))
}

/// A one-column stream batch over `column`.
fn batch(column: ArrayData) -> ArrayData {
    let field = Field::new("x", column.data_type().clone(), true);
    // SAFETY: the struct's one child holds its rows; the column itself may lie where
    // only Arrow, not arrow-rs, admits it, which the import checks.
    unsafe {
        ArrayData::builder(DataType::Struct(vec![field].into()))
            .len(column.len())
            .add_child_data(column)
            .build_unchecked()
    }
}

const COPY: ImportOptions = ImportOptions { nan_to_na: volas_core::FloatNaNMode::Preserve, copy: true, max_bytes: None };

fn schema(format: &str) -> FFI_ArrowSchema {
    FFI_ArrowSchema::try_new(format, vec![], None).unwrap()
}

/// Cells `[5, missing]` of the decimal width `format` names.
fn decimals(format: &str) -> ArrayRef {
    if format.ends_with(",256") {
        Arc::new(Decimal256Array::from(vec![Some(i256::from_i128(5)), None]))
    } else {
        Arc::new(Decimal128Array::from(vec![Some(5i128), None]))
    }
}

/// The first cell of `decimals(format)` imported under the decimal format `format` as
/// a column, as a dictionary's values and as a stream's column; and the batches the
/// stream import requested.
fn decimal_imports(format: &str) -> ([Result<f64, String>; 3], usize) {
    let first = |column: Result<Column, String>| column.map(|column| {
        assert!(!column.is_valid(1), "{format}: the missing cell stays missing");
        column.get_f64(0)
    });
    let (mut array, _) = to_ffi(&decimals(format).to_data()).unwrap();
    let sch = schema(format);
    // SAFETY: a live array arrow-rs just exported, read under a live schema of its width.
    let column = unsafe {
        column_from_c_capsules_with(
            (&mut array as *mut FFI_ArrowArray).cast(),
            (&sch as *const FFI_ArrowSchema).cast(),
            COPY,
        )
    }
    .map_err(|e| e.to_string());
    let keyed = DictionaryArray::<Int32Type>::try_new(Int32Array::from(vec![Some(0), Some(1)]), decimals(format)).unwrap();
    let (mut array, _) = to_ffi(&keyed.to_data()).unwrap();
    let keys = FFI_ArrowSchema::try_new("i", vec![], Some(schema(format))).unwrap();
    // SAFETY: as above, the keys' schema holding the decimal's.
    let dictionary = unsafe {
        column_from_c_capsules_with(
            (&mut array as *mut FFI_ArrowArray).cast(),
            (&keys as *const FFI_ArrowSchema).cast(),
            COPY,
        )
    }
    .map_err(|e| e.to_string());
    let (stream, requested) = import_stream(format, vec![batch(decimals(format).to_data())], COPY);
    ([first(column), first(dictionary), first(stream.map(|mut columns| columns.swap_remove(0)))], requested)
}

#[test]
fn decimal_format_is_rejected_at_schema_admission() {
    // the precision and width bounds, and negative scales, Arrow admits
    let valid = [
        ("d:1,0", 5.0),
        ("d:38,2", 0.05),
        ("d:38,2,128", 0.05),
        ("d:38,38", 5e-38),
        ("d:38,-5", 500_000.0),
        ("d:1,0,256", 5.0),
        ("d:76,2,256", 0.05),
        ("d:76,-3,256", 5_000.0),
    ];
    for (format, value) in valid {
        let (imports, requested) = decimal_imports(format);
        assert_eq!(imports, [Ok(value), Ok(value), Ok(value)], "{format}");
        assert_eq!(requested, 2, "{format}: the stream's batch and its end");
    }
    let malformed = [
        ("d:0,0", "precision cannot be 0, has to be between [1, 38]"),
        ("d:39,2", "precision 39 is greater than max 38"),
        ("d:39,2,128", "precision 39 is greater than max 38"),
        ("d:0,0,256", "precision cannot be 0, has to be between [1, 76]"),
        ("d:77,2,256", "precision 77 is greater than max 76"),
        ("d:200,2,256", "precision 200 is greater than max 76"),
        ("d:5,6", "scale 6 is greater than precision 5"),
        ("d:38,39", "scale 39 is greater than max 38"),
        ("d:x,2", "its precision is not an integer from 0 to 255"),
        ("d:300,2", "its precision is not an integer from 0 to 255"),
        ("d:5", "its scale is not an integer from -128 to 127"),
        ("d:5,-129,256", "its scale is not an integer from -128 to 127"),
    ];
    for (format, why) in malformed {
        let ([column, dictionary, stream], requested) = decimal_imports(format);
        let error = column.expect_err(format);
        assert!(error.contains(&format!("malformed Arrow schema: decimal format {format:?}: {why}")), "{error}");
        assert_eq!(dictionary, Err(error.clone()), "{format}: as a dictionary's values");
        assert_eq!(stream, Err(error), "{format}: as a stream's column");
        assert_eq!(requested, 0, "{format}: refused before any batch is read");
    }
}

/// `bytes` placed 8 bytes past a 16-byte boundary: Arrow's alignment for a string
/// view, not Rust's for a `u128`.
fn on_eight(bytes: &[u8]) -> Buffer {
    let mut words = vec![0u64; bytes.len().div_ceil(8) + 1];
    let skip = usize::from((words.as_ptr() as usize).is_multiple_of(16));
    for (word, chunk) in words[skip..].iter_mut().zip(bytes.chunks(8)) {
        let mut padded = [0u8; 8];
        padded[..chunk.len()].copy_from_slice(chunk);
        *word = u64::from_ne_bytes(padded);
    }
    let buffer = Buffer::from_vec(words).slice_with_length(skip * 8, bytes.len());
    assert_eq!(buffer.as_ptr() as usize % 16, 8);
    buffer
}

/// `views` with its views buffer moved 8 bytes past a 16-byte boundary.
fn eight_aligned(views: &StringViewArray) -> ArrayData {
    let data = views.to_data();
    let mut buffers = data.buffers().to_vec();
    buffers[0] = on_eight(data.buffers()[0].as_slice());
    // SAFETY: the same valid views over the same data, at an address Arrow admits and
    // arrow-rs would not read in place.
    unsafe { data.into_builder().buffers(buffers).build_unchecked() }
}

fn cells(column: &Column) -> Vec<Option<&str>> {
    (0..column.len()).map(|i| column.is_valid(i).then(|| column.str_at(i)).flatten()).collect()
}

/// The bytes a `str` column of `cells` retains: its offsets, its text and its mask.
fn str_column_bytes(cells: &[Option<&str>]) -> u128 {
    let rows = cells.len() as u128;
    let text: u128 = cells.iter().flatten().map(|cell| cell.len() as u128).sum();
    (rows + 1) * 8 + text + rows.div_ceil(64) * 8
}

/// An import's refusal one byte under `peak`.
fn over(peak: u128) -> String {
    format!("would materialize {peak} bytes, over max_bytes={}", peak - 1)
}

#[test]
fn eight_aligned_view_imports_with_and_without_copy() {
    let source = StringViewArray::from(vec![
        Some("a cell before the window"),
        Some("alpha"),
        None,
        Some("a string well past twelve bytes"),
        Some(""),
        Some("omega, also past twelve bytes"),
        Some("a cell after the window"),
    ]);
    let window = eight_aligned(&source).slice(1, 5);
    let expected = [Some("alpha"), None, Some("a string well past twelve bytes"), Some(""), Some("omega, also past twelve bytes")];
    // the window's views copied, then the column built from them
    let peak = 16 * 5 + str_column_bytes(&expected);
    for copy in [false, true] {
        let options = |max_bytes| ImportOptions { copy, max_bytes, ..COPY };
        let (mut array, schema) = to_ffi(&window).unwrap();
        // SAFETY: a live C-Data pair over buffers this test keeps alive.
        let column = unsafe {
            column_from_c_capsules_with(
                (&mut array as *mut FFI_ArrowArray).cast::<c_void>(),
                (&schema as *const FFI_ArrowSchema).cast::<c_void>(),
                options(Some(peak as u64)),
            )
        }
        .unwrap();
        assert_eq!(cells(&column), expected, "copy={copy}");
        let (mut array, schema) = to_ffi(&window).unwrap();
        // SAFETY: as above, handed over as the capsule payloads it would be.
        let column = unsafe {
            column_from_c_capsules_with(
                (&mut array as *mut FFI_ArrowArray).cast::<c_void>(),
                (&schema as *const FFI_ArrowSchema).cast::<c_void>(),
                options(Some(peak as u64)),
            )
        }
        .unwrap();
        assert_eq!(cells(&column), expected, "copy={copy}, capsules");
        let (mut array, schema) = to_ffi(&window).unwrap();
        // SAFETY: as above.
        let error = unsafe {
            column_from_c_capsules_with(
                (&mut array as *mut FFI_ArrowArray).cast::<c_void>(),
                (&schema as *const FFI_ArrowSchema).cast::<c_void>(),
                options(Some(peak as u64 - 1)),
            )
        }
        .unwrap_err();
        assert!(error.to_string().contains(&over(peak)), "{error}");
    }

    // only the window is copied: never the whole views buffer
    let long = StringViewArray::from_iter_values((0..4096).map(|i| format!("a value past twelve bytes, number {i}")));
    let narrow = eight_aligned(&long).slice(2000, 3);
    let (mut array, schema) = to_ffi(&narrow).unwrap();
    // SAFETY: as above.
    let (column, _, allocated) = allocation::measure(|| {
        unsafe {
            column_from_c_capsules_with(
                (&mut array as *mut FFI_ArrowArray).cast::<c_void>(),
                (&schema as *const FFI_ArrowSchema).cast::<c_void>(),
                COPY,
            )
        }
        .unwrap()
    });
    assert_eq!(cells(&column)[0], Some("a value past twelve bytes, number 2000"));
    assert!(allocated < 16 * 4096 / 4, "{allocated} bytes allocated for a 3-row window");

    // a dictionary whose values' views lie on Arrow's alignment
    let values = eight_aligned(&StringViewArray::from(vec![
        Some("not a value of the dictionary"),
        Some("first value, past twelve bytes"),
        Some("ab"),
        None,
    ]))
    .slice(1, 3);
    let keys = Int32Array::from(vec![Some(1), Some(0), None, Some(2), Some(1), Some(0)]).to_data();
    let keyed = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8View));
    // SAFETY: every key names one of the three values.
    let dictionary = unsafe { keys.into_builder().data_type(keyed).child_data(vec![values]).build_unchecked() }.slice(1, 5);
    let expected = [Some("first value, past twelve bytes"), None, None, Some("ab"), Some("first value, past twelve bytes")];
    let peak = 16 * 3 + str_column_bytes(&expected);
    for copy in [false, true] {
        let options = |max_bytes| ImportOptions { copy, max_bytes, ..COPY };
        let (mut array, schema) = to_ffi(&dictionary).unwrap();
        // SAFETY: as above.
        let column = unsafe {
            column_from_c_capsules_with(
                (&mut array as *mut FFI_ArrowArray).cast::<c_void>(),
                (&schema as *const FFI_ArrowSchema).cast::<c_void>(),
                options(Some(peak as u64)),
            )
        }
        .unwrap();
        assert_eq!(cells(&column), expected, "copy={copy}, dictionary");
        let (mut array, schema) = to_ffi(&dictionary).unwrap();
        // SAFETY: as above.
        let error = unsafe {
            column_from_c_capsules_with(
                (&mut array as *mut FFI_ArrowArray).cast::<c_void>(),
                (&schema as *const FFI_ArrowSchema).cast::<c_void>(),
                options(Some(peak as u64 - 1)),
            )
        }
        .unwrap_err();
        assert!(error.to_string().contains(&over(peak)), "{error}");
    }

    // a stream of two such batches: only the current window's copy is held with the final column
    let first = eight_aligned(&source).slice(1, 5);
    let second = eight_aligned(&StringViewArray::from(vec![Some("second batch, past twelve bytes"), None])).slice(0, 2);
    let expected = [
        Some("alpha"),
        None,
        Some("a string well past twelve bytes"),
        Some(""),
        Some("omega, also past twelve bytes"),
        Some("second batch, past twelve bytes"),
        None,
    ];
    let peak = 16 * std::cmp::max(5u128, 2) + str_column_bytes(&expected);
    for copy in [false, true] {
        let options = |max_bytes| ImportOptions { copy, max_bytes, ..COPY };
        let batches = || vec![batch(first.clone()), batch(second.clone())];
        let (columns, _) = import_stream("vu", batches(), options(Some(peak as u64)));
        assert_eq!(cells(&columns.unwrap()[0]), expected, "copy={copy}, stream");
        let (error, _) = import_stream("vu", batches(), options(Some(peak as u64 - 1)));
        assert!(error.as_ref().unwrap_err().contains(&over(peak)), "{error:?}");
    }
}

#[test]
fn decimal_import_does_not_assume_infallible_conversion() {
    let writer = include_str!("../src/chunks.rs");
    assert!(!writer.contains("expect(\"Arrow decimal fits f64\")"),
        "Arrow decimal import must propagate conversion errors");
}
