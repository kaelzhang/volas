//! A foreign array's buffers are admitted before arrow-rs's import reads them: the
//! buffer count of every format, and the contents that import reads unchecked — a
//! string array's last offset, a string view array's variadic buffer sizes — which
//! must be aligned, present and in range. Every malformed array is an error, never a
//! panic or a read outside the memory the array declares.

use super::*;
use crate::c_abi::{check_array, check_schema_kind as check_schema, count, RawArray, RawSchema, SchemaKind};
use crate::import::ImportOptions;
use arrow_array::ffi::{to_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::Array;
use arrow_schema::DataType;
use std::ffi::{c_void, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr::null_mut;

unsafe extern "C" fn release(array: *mut RawArray) {
    // SAFETY: the consumer passes the live struct it is releasing.
    unsafe { (*array).release = None };
}

/// Scratch memory for placing buffers at chosen alignments.
#[repr(C, align(64))]
struct Block([u8; 256]);

const TEXT: &[u8] = b"abcdefghijklmnopqrstuvwxyz";
/// Bytes a producer holds right after the array's data, outside what it declares.
const SECRET: &[u8] = b"SECRET-bytes-not-in-array";
const VIEWS: usize = 0;
const SIZES: usize = 64;
const DATA: usize = 128;

impl Block {
    fn new() -> Self {
        let mut block = Block([0; 256]);
        block.0[DATA..DATA + TEXT.len()].copy_from_slice(TEXT);
        block.0[DATA + TEXT.len()..DATA + TEXT.len() + SECRET.len()].copy_from_slice(SECRET);
        block
    }

    fn put(&mut self, at: usize, bytes: &[u8]) -> *const c_void {
        self.0[at..at + bytes.len()].copy_from_slice(bytes);
        self.at(at)
    }

    fn at(&self, at: usize) -> *const c_void {
        self.0[at..].as_ptr().cast()
    }
}

/// A view of `len` (> 12) bytes at `offset` in data buffer `index`.
fn view(len: u32, index: u32, offset: u32) -> [u8; 16] {
    let mut v = [0u8; 16];
    let prefix = &[TEXT, SECRET].concat()[offset as usize..][..4];
    v[..4].copy_from_slice(&len.to_le_bytes());
    v[4..8].copy_from_slice(prefix);
    v[8..12].copy_from_slice(&index.to_le_bytes());
    v[12..].copy_from_slice(&offset.to_le_bytes());
    v
}

fn inline(text: &[u8]) -> [u8; 16] {
    let mut v = [0u8; 16];
    v[..4].copy_from_slice(&(text.len() as u32).to_le_bytes());
    v[4..4 + text.len()].copy_from_slice(text);
    v
}

fn sizes(sizes: &[i64]) -> Vec<u8> {
    sizes.iter().flat_map(|s| s.to_le_bytes()).collect()
}

fn raw_array(length: i64, offset: i64, buffers: &mut [*const c_void]) -> RawArray {
    RawArray {
        length,
        null_count: 0,
        offset,
        n_buffers: buffers.len() as i64,
        n_children: 0,
        buffers: buffers.as_mut_ptr(),
        children: null_mut(),
        dictionary: null_mut(),
        release: Some(release),
        private_data: null_mut(),
    }
}

/// Import `raw` as `dtype`, both ways (borrowing, copying); a panic fails the test.
fn import_raw(dtype: &DataType, raw: RawArray) -> std::result::Result<Vec<Option<String>>, String> {
    let schema = FFI_ArrowSchema::try_from(dtype).unwrap();
    // SAFETY: `RawArray` is the C-Data array struct `FFI_ArrowArray` wraps, field for
    // field; it and every buffer it points to live until the import returns.
    let mut array = unsafe { std::mem::transmute::<RawArray, FFI_ArrowArray>(raw) };
    // SAFETY: a live C-Data pair, as a (possibly faulty) producer exports it.
    let column = catch_unwind(AssertUnwindSafe(|| unsafe {
        column_from_c_capsules_with(
            (&mut array as *mut FFI_ArrowArray).cast(),
            (&schema as *const FFI_ArrowSchema).cast(),
            ImportOptions { copy: true, ..ImportOptions::default() },
        )
    }))
        .expect("an error, not a panic");
    column.map(|c| (0..c.len()).map(|i| c.str_at(i).map(str::to_owned)).collect()).map_err(|e| e.to_string())
}

fn import(dtype: &DataType, length: i64, offset: i64, buffers: &mut [*const c_void]) -> std::result::Result<Vec<Option<String>>, String> {
    import_raw(dtype, raw_array(length, offset, buffers))
}

fn refused(dtype: &DataType, length: i64, buffers: &mut [*const c_void]) -> String {
    import(dtype, length, 0, buffers).expect_err("refused")
}

fn strings(values: &[&str]) -> Vec<Option<String>> {
    values.iter().map(|v| Some(v.to_string())).collect()
}

#[test]
fn a_string_view_arrays_sizes_are_admitted_before_arrow_reads_them() {
    let vu = DataType::Utf8View;
    let mut b = Block::new();
    let views = b.put(VIEWS, &view(15, 0, 0));
    let data = b.at(DATA);
    let sized = |b: &mut Block, at: usize, s: &[i64]| b.put(at, &sizes(s));
    let honest = sized(&mut b, SIZES, &[26]);
    assert_eq!(import(&vu, 1, 0, &mut [std::ptr::null(), views, data, honest]), Ok(strings(&["abcdefghijklmno"])));
    // arrow-rs slices the sizes as aligned `i64`s
    for at in [SIZES + 1, SIZES + 4] {
        let misaligned = sized(&mut b, at, &[26]);
        let error = refused(&vu, 1, &mut [std::ptr::null(), views, data, misaligned]);
        assert!(error.contains("the variadic buffer sizes buffer is not aligned to 8 bytes"), "{error}");
    }
    // a negative size turns into a huge length: a view could then read anywhere
    for size in [-1, i64::MIN] {
        let negative = sized(&mut b, SIZES, &[size]);
        let error = refused(&vu, 1, &mut [std::ptr::null(), views, data, negative]);
        assert!(error.contains(&format!("data buffer 0 has a size of {size}")), "{error}");
    }
    // ... such as the producer's bytes after the data the array declares
    let past = b.put(VIEWS, &view(20, 0, 26));
    let negative = sized(&mut b, SIZES, &[-1]);
    let error = refused(&vu, 1, &mut [std::ptr::null(), past, data, negative]);
    assert!(error.contains("data buffer 0 has a size of -1"), "{error}");
    // a counted data buffer needs its size
    let error = refused(&vu, 1, &mut [std::ptr::null(), views, data, std::ptr::null()]);
    assert!(error.contains("the variadic buffer sizes buffer is missing"), "{error}");
    let honest = sized(&mut b, SIZES, &[26]);
    let error = refused(&vu, 1, &mut [std::ptr::null(), views, std::ptr::null(), honest]);
    assert!(error.contains("data buffer 0 is missing"), "{error}");
}

#[test]
fn a_string_view_array_has_its_buffers() {
    let vu = DataType::Utf8View;
    let mut b = Block::new();
    let views = b.put(VIEWS, &inline(b"abc"));
    // validity, views and sizes at least: fewer made arrow-rs's count wrap
    for n in 0..3 {
        let mut buffers = [std::ptr::null(), views, b.at(SIZES)];
        let error = refused(&vu, 1, &mut buffers[..n]);
        assert!(error.contains(&format!("a 'vu' array has at least 3 buffers, got {n}")), "{error}");
    }
    assert_eq!(import(&vu, 1, 0, &mut [std::ptr::null(), views, std::ptr::null()]), Ok(strings(&["abc"])));
    // an empty array declares no view, and so needs no views buffer
    assert_eq!(import(&vu, 0, 0, &mut [std::ptr::null(), std::ptr::null(), std::ptr::null()]), Ok(vec![]));
}

#[test]
fn a_string_view_arrays_views_lie_inside_their_declared_buffers() {
    let vu = DataType::Utf8View;
    let mut b = Block::new();
    let (data, size) = (b.at(DATA), b.put(SIZES, &sizes(&[26])));
    let mut refused_view = |v: [u8; 16]| {
        let views = b.put(VIEWS, &v);
        refused(&vu, 1, &mut [std::ptr::null(), views, data, size])
    };
    assert!(refused_view(view(15, 1, 0)).contains("view 0 names data buffer 1 of 1"));
    assert!(refused_view(view(15, 0, 20)).contains("view 0 (20..35) is outside data buffer 0 of 26 bytes"));
    // Arrow aligns views to 8 bytes, Rust a `u128` to 16: 8 bytes past a 16-byte
    // boundary is Arrow's alignment and imports, 4 is below it
    let on_eight = b.put(VIEWS + 8, &view(15, 0, 0));
    assert_eq!(import(&vu, 1, 0, &mut [std::ptr::null(), on_eight, data, size]), Ok(strings(&["abcdefghijklmno"])));
    let misaligned = b.put(VIEWS + 4, &view(15, 0, 0));
    let error = refused(&vu, 1, &mut [std::ptr::null(), misaligned, data, size]);
    assert!(error.contains("the views buffer is not aligned to 8 bytes"), "{error}");
    // only the array's window is read: a view before it is not the array's
    b.put(VIEWS, &view(15, 7, 0));
    b.put(VIEWS + 16, &view(16, 0, 1));
    let window = import(&vu, 1, 1, &mut [std::ptr::null(), b.at(VIEWS), data, size]);
    assert_eq!(window, Ok(strings(&["bcdefghijklmnopq"])));
}

#[test]
fn a_string_arrays_offsets_are_admitted_before_arrow_reads_them() {
    let mut b = Block::new();
    let values = b.at(DATA);
    for (dtype, width) in [(DataType::Utf8, 4), (DataType::LargeUtf8, 8)] {
        let offsets = |b: &mut Block, at: usize, o: &[i64]| -> *const c_void {
            let bytes: Vec<u8> = o.iter().flat_map(|&o| o.to_le_bytes()[..width].to_vec()).collect();
            b.put(at, &bytes)
        };
        let good = offsets(&mut b, 0, &[0, 3, 5]);
        assert_eq!(import(&dtype, 2, 0, &mut [std::ptr::null(), good, values]), Ok(strings(&["abc", "de"])));
        // arrow-rs reads the last offset as an aligned `O` to size the value buffer
        let misaligned = offsets(&mut b, width / 2, &[0, 3, 5]);
        let error = refused(&dtype, 2, &mut [std::ptr::null(), misaligned, values]);
        assert!(error.contains(&format!("the offsets buffer is not aligned to {width} bytes")), "{error}");
        // ... and sizes it by that offset: a negative one is a huge value buffer
        let negative = offsets(&mut b, 0, &[0, 3, -1]);
        let error = refused(&dtype, 2, &mut [std::ptr::null(), negative, values]);
        assert!(error.contains("the last offset (-1) is out of range"), "{error}");
        let error = refused(&dtype, 2, &mut [std::ptr::null(), std::ptr::null(), values]);
        assert!(error.contains("the offsets buffer is missing"), "{error}");
        // the value buffer the last offset declares is there
        let good = offsets(&mut b, 0, &[0, 3, 5]);
        let error = refused(&dtype, 2, &mut [std::ptr::null(), good, std::ptr::null()]);
        assert!(error.contains("the values buffer is missing"), "{error}");
        // an empty array's one offset is still an offset
        let error = refused(&dtype, 0, &mut [std::ptr::null(), offsets(&mut b, 0, &[-1]), values]);
        assert!(error.contains("the last offset (-1) is out of range"), "{error}");
        let zero = offsets(&mut b, 0, &[0]);
        assert_eq!(import(&dtype, 0, 0, &mut [std::ptr::null(), zero, std::ptr::null()]), Ok(vec![]));
        let format = if width == 4 { "u" } else { "U" };
        let error = refused(&dtype, 2, &mut [std::ptr::null(), good]);
        assert!(error.contains(&format!("a '{format}' array has 3 buffers, got 2")), "{error}");
    }
}

#[test]
fn a_dictionarys_values_are_admitted_like_a_column() {
    let keyed = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8View));
    let mut b = Block::new();
    let keys = 0i32.to_le_bytes();
    let views = b.put(VIEWS, &view(20, 0, 26));
    let negative = b.put(SIZES, &sizes(&[-1]));
    let mut value_buffers = [std::ptr::null(), views, b.at(DATA), negative];
    let mut values = raw_array(1, 0, &mut value_buffers);
    let mut key_buffers = [std::ptr::null(), keys.as_ptr().cast()];
    let error = import_raw(&keyed, RawArray { dictionary: &mut values, ..raw_array(1, 0, &mut key_buffers) });
    assert!(error.as_ref().unwrap_err().contains("data buffer 0 has a size of -1"), "{error:?}");
    // a dictionary-encoded array has its dictionary, and only such an array has one
    let error = import_raw(&keyed, raw_array(1, 0, &mut key_buffers)).unwrap_err();
    assert!(error.contains("a dictionary-encoded array has no dictionary"), "{error}");
    let mut plain = raw_array(1, 0, &mut value_buffers);
    let mut int_buffers = [std::ptr::null(), keys.as_ptr().cast()];
    let error = import_raw(&DataType::Int32, RawArray { dictionary: &mut plain, ..raw_array(1, 0, &mut int_buffers) });
    assert!(error.unwrap_err().contains("an array that is not dictionary-encoded has a dictionary"));
}

#[test]
fn a_column_array_has_its_schemas_children() {
    let mut empty: [*const c_void; 0] = [];
    let mut child = raw_array(1, 0, &mut empty);
    let mut children = [&mut child as *mut RawArray];
    let value = 7i64.to_le_bytes();
    let mut buffers = [std::ptr::null(), value.as_ptr().cast()];
    let schema = FFI_ArrowSchema::try_from(&DataType::Int64).unwrap();
    let raw = RawArray { n_children: 1, children: children.as_mut_ptr(), ..raw_array(1, 0, &mut buffers) };
    // SAFETY: `RawArray` is the C-Data array struct `FFI_ArrowArray` wraps; all it points
    // to lives until the import returns.
    let mut array = unsafe { std::mem::transmute::<RawArray, FFI_ArrowArray>(raw) };
    // SAFETY: a live C-Data pair, as a faulty producer exports it.
    let error = unsafe {
        column_from_c_capsules_with(
            (&mut array as *mut FFI_ArrowArray).cast(),
            (&schema as *const FFI_ArrowSchema).cast(),
            ImportOptions { copy: true, ..ImportOptions::default() },
        )
    }
    .unwrap_err()
    .to_string();
    assert!(error.contains("1 child arrays for 0 child fields"), "{error}");
}

/// A schema whose pointers loop back on themselves is refused, not walked forever:
/// the walk follows only the shape volas imports.
#[test]
fn a_schema_cycle_is_refused_not_walked() {
    unsafe extern "C" fn live(_: *mut RawSchema) {}
    let leaf = |format: &CStr| RawSchema {
        format: format.as_ptr(),
        name: std::ptr::null(),
        metadata: std::ptr::null(),
        flags: 0,
        n_children: 0,
        children: null_mut(),
        dictionary: null_mut(),
        release: Some(live),
        private_data: null_mut(),
    };
    let check = |s: &mut RawSchema, kind: SchemaKind| {
        // SAFETY: `s` and everything it points to live on this frame.
        unsafe { check_schema((s as *mut RawSchema).cast(), kind) }.unwrap_err().to_string()
    };
    // SAFETY: `live` ignores its argument (it only stands in for a live release).
    unsafe { live(null_mut()) };
    // a dictionary that is its own values
    let mut keys = leaf(c"i");
    keys.dictionary = &mut keys;
    assert!(check(&mut keys, SchemaKind::Column).contains("a dictionary's values are dictionary-encoded"));
    // ... or whose values are dictionary-encoded in turn
    let mut inner = leaf(c"u");
    let mut values = RawSchema { dictionary: &mut inner, ..leaf(c"i") };
    let mut outer = RawSchema { dictionary: &mut values, ..leaf(c"i") };
    assert!(check(&mut outer, SchemaKind::Column).contains("a dictionary's values are dictionary-encoded"));
    // a column that is its own child
    let mut column = leaf(c"l");
    let mut slot: [*mut RawSchema; 1] = [&mut column];
    column.n_children = 1;
    column.children = slot.as_mut_ptr();
    assert!(check(&mut column, SchemaKind::Column).contains("a column schema has no children, got 1"));
    // a stream that is its own column
    let mut root = leaf(c"+s");
    slot[0] = &mut root;
    root.n_children = 1;
    root.children = slot.as_mut_ptr();
    assert!(check(&mut root, SchemaKind::Stream).contains(r#"unsupported Arrow column format "+s""#));
}

/// A struct array's window `[offset, offset + length)` lies inside every child: arrow-rs
/// slices each child by it and asserts, and its own check ignores the offset.
#[test]
fn a_struct_window_lies_inside_its_children() {
    use arrow_array::{ArrayRef, Float64Array, StructArray};
    use std::sync::Arc;
    let column: ArrayRef = Arc::new(Float64Array::from(vec![1.0]));
    let batch = StructArray::try_from(vec![("x", column)]).unwrap();
    for (offset, length, admitted) in [(0, 1, true), (1, 0, true), (1, 1, false), (0, 2, false), (1 << 62, 1, false)] {
        let (array, schema) = to_ffi(&batch.to_data()).unwrap();
        // SAFETY: `RawArray` is the C-Data array struct `FFI_ArrowArray` wraps, field
        // for field; only the window moves, the producer's release is kept.
        let array = unsafe {
            let mut raw = std::mem::transmute::<FFI_ArrowArray, RawArray>(array);
            (raw.offset, raw.length) = (offset, length);
            std::mem::transmute::<RawArray, FFI_ArrowArray>(raw)
        };
        // SAFETY: a live stream-batch schema arrow-rs just exported.
        unsafe { check_schema(&schema, SchemaKind::Stream) }.unwrap();
        match check_array(&array, &schema) {
            Ok(()) => assert!(admitted, "{offset} + {length} admitted"),
            Err(e) => {
                assert!(!admitted, "{e}");
                let expected = format!("the window {offset}..{} is outside child 0 of 1 cells", offset + length);
                assert!(e.to_string().contains(&expected), "{e}");
            }
        }
    }
}

/// A `null` array has no buffers. Import must check the budget for its float
/// values and validity bits before reserving either buffer.
#[test]
fn a_null_array_too_long_to_hold_is_refused() {
    let mut none: [*const c_void; 0] = [];
    for length in [1i64 << 40, 1i64 << 60, i64::MAX - 1] {
        let raw = RawArray { null_count: length, ..raw_array(length, 0, &mut none) };
        let error = import_raw(&DataType::Null, raw).unwrap_err();
        let rows = u128::from(length.unsigned_abs());
        let bytes = 8 * rows + 8 * rows.div_ceil(64);
        let peak = error.split_once("would materialize ")
            .and_then(|(_, text)| text.split_once(" bytes"))
            .and_then(|(bytes, _)| bytes.parse::<u128>().ok()).unwrap();
        assert!(peak >= bytes && error.contains("over the host's physical memory"), "{error}");
    }
    assert_eq!(import_raw(&DataType::Null, RawArray { null_count: 3, ..raw_array(3, 0, &mut none) }), Ok(vec![None; 3]));
}

/// A `null` array has no buffers: one declaring a buffer is refused by its count
/// before that buffer is read — not first taken for a validity bitmap of its `length`
/// cells (2^30 here, 128 MiB of bitmap behind an 8-byte buffer).
#[test]
fn a_null_array_declaring_a_buffer_is_refused_before_it_is_read() {
    let stray = [0xffu8; 8];
    let mut one = [stray.as_ptr().cast::<c_void>()];
    for null_count in [0, -1, 1] {
        let raw = RawArray { null_count, ..raw_array(1 << 30, 0, &mut one) };
        assert_eq!(import_raw(&DataType::Null, raw), Err("value error: malformed Arrow array: a 'n' array has 0 buffers, got 1".into()));
    }
}

/// The C ABI's `i64` counts and positions become sizes only through [`count`], which
/// refuses what this target's `usize` cannot represent rather than wrapping it.
#[test]
fn a_count_this_target_cannot_represent_is_refused() {
    for value in [-1, i64::MIN, 0, 1, i64::MAX] {
        assert_eq!(count(value), usize::try_from(value).ok(), "{value}");
    }
    assert_eq!(count(-1), None);
    assert_eq!(count(i64::MAX).is_some(), usize::BITS >= 64);
}

/// A zero-length slice of a string array keeps its parent's first offset over no
/// value bytes; as a dictionary's values it is read like a column of its own.
#[test]
fn a_dictionary_over_a_zero_length_string_slice_imports() {
    use arrow_array::{ArrayRef, DictionaryArray, Int32Array, LargeStringArray, StringArray};
    use std::sync::Arc;
    let slices: [ArrayRef; 2] = [
        Arc::new(StringArray::from(vec!["hello", "world"]).slice(1, 0)),
        Arc::new(LargeStringArray::from(vec!["hello", "world"]).slice(1, 0)),
    ];
    for values in slices {
        let dictionary = DictionaryArray::try_new(Int32Array::from(vec![None, None]), values).unwrap();
        for copy in [false, true] {
            let (mut array, schema) = to_ffi(&dictionary.to_data()).unwrap();
            // SAFETY: a live C-Data pair arrow-rs just exported.
            let column = unsafe {
                column_from_c_capsules_with(
                    (&mut array as *mut FFI_ArrowArray).cast(),
                    (&schema as *const FFI_ArrowSchema).cast(),
                    ImportOptions { copy, ..ImportOptions::default() },
                )
            }
            .unwrap();
            assert_eq!((column.len(), column.is_valid(0), column.is_valid(1)), (2, false, false));
        }
    }
}

mod stream {
    use super::*;
    use arrow_array::ffi_stream::FFI_ArrowArrayStream;
    use arrow_array::{Int64Array, RecordBatch, RecordBatchIterator};
    use std::ffi::c_int;
    use std::sync::{Arc, OnceLock};

    type GetNext = unsafe extern "C" fn(*mut FFI_ArrowArrayStream, *mut FFI_ArrowArray) -> c_int;
    static NEXT: OnceLock<GetNext> = OnceLock::new();

    /// The producer's next batch, sent with one child array fewer than it has.
    unsafe extern "C" fn next_missing_a_column(stream: *mut FFI_ArrowArrayStream, out: *mut FFI_ArrowArray) -> c_int {
        // SAFETY: the wrapped producer's own `get_next`, on its own stream.
        let rc = unsafe { NEXT.get().unwrap()(stream, out) };
        // SAFETY: a live batch the producer just filled in (its release frees every
        // child it allocated, whatever the count says).
        if rc == 0 && !unsafe { &*out }.is_released() {
            unsafe { (*out.cast::<RawArray>()).n_children -= 1 };
        }
        rc
    }

    #[test]
    fn a_stream_batch_has_its_schemas_columns() {
        let column = || -> arrow_array::ArrayRef { Arc::new(Int64Array::from(vec![1, 2])) };
        let batch = RecordBatch::try_from_iter([("x", column()), ("y", column())]).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let mut stream = FFI_ArrowArrayStream::new(Box::new(reader));
        NEXT.get_or_init(|| stream.get_next.unwrap());
        stream.get_next = Some(next_missing_a_column);
        // SAFETY: a fresh stream owned by this test; arrow-rs asserted on the count.
        let result = catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            crate::stream::import_frame_stream(stream, ImportOptions::default())
        }))
            .expect("an error, not a panic");
        let error = result.unwrap_err().to_string();
        assert!(error.contains("1 child arrays for 2 child fields"), "{error}");
    }
}
