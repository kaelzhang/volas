//! The Arrow C interface's foreign structs reach volas as raw pointers: the capsule
//! payloads, a stream, and the children / dictionary pointers inside them. Each is
//! admitted — present, aligned, the array and schema disjoint — before volas or
//! arrow-rs dereferences it, and a validity bitmap is never dropped behind a declared
//! null count of 0. Every refusal is an error, never a crash.
#[path = "support/ffi_helpers.rs"]
mod ffi_helpers;
use ffi_helpers::{column_from_c_capsules_with, take_and_import_frame};
use std::ffi::{c_int, c_void};
use std::sync::Arc;

use arrow_array::ffi::to_ffi;
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::{
    Array, ArrayRef, DictionaryArray, Float64Array, Int32Array, Int8Array, LargeStringArray, RecordBatch,
    RecordBatchIterator, StringArray, StructArray,
};
use arrow_schema::{DataType, Field};
use volas_arrow::{
    FFI_ArrowArray, FFI_ArrowSchema,
    ImportOptions,
};
use volas_core::Column;

/// The C ABI `ArrowSchema` (the Arrow C Data Interface's stable layout).
#[repr(C)]
struct RawSchema {
    format: *const u8,
    name: *const u8,
    metadata: *const u8,
    flags: i64,
    n_children: i64,
    children: *mut *mut RawSchema,
    dictionary: *mut RawSchema,
    release: *const c_void,
    private_data: *mut c_void,
}

/// The C ABI `ArrowArray`.
#[repr(C)]
struct RawArray {
    length: i64,
    null_count: i64,
    offset: i64,
    n_buffers: i64,
    n_children: i64,
    buffers: *mut *const u8,
    children: *mut *mut RawArray,
    dictionary: *mut RawArray,
    release: *const c_void,
    private_data: *mut c_void,
}

/// A bitwise copy of `value` at an address one byte past an aligned one, leaked: the
/// original keeps ownership (its release frees what both name).
fn misaligned<T>(value: *const T) -> *mut T {
    let block: &'static mut [u64] = Box::leak(vec![0u64; std::mem::size_of::<T>() / 8 + 2].into_boxed_slice());
    let at = (block.as_mut_ptr() as *mut u8).wrapping_add(1).cast::<T>();
    assert!(!at.is_aligned());
    // SAFETY: `value` is a live `T`; `at` has `size_of::<T>()` writable bytes.
    unsafe { std::ptr::copy_nonoverlapping(value.cast::<u8>(), at.cast::<u8>(), std::mem::size_of::<T>()) };
    at
}

fn c_data(array: ArrayRef) -> (Box<FFI_ArrowArray>, Box<FFI_ArrowSchema>) {
    let (array, schema) = to_ffi(&array.to_data()).unwrap();
    (Box::new(array), Box::new(schema))
}

fn import(array: *mut FFI_ArrowArray, schema: *const FFI_ArrowSchema) -> String {
    // SAFETY: each test hands live structs (or their bitwise copies) over.
    match unsafe { column_from_c_capsules_with(array.cast(), schema.cast(), ImportOptions::default()) } {
        Ok(col) => format!("imported {col:?}"),
        Err(e) => e.to_string(),
    }
}

fn dictionary() -> ArrayRef {
    Arc::new(DictionaryArray::try_new(Int32Array::from(vec![0, 1, 0]), Arc::new(StringArray::from(vec!["a", "b"]))).unwrap())
}

#[test]
fn a_misaligned_array_or_schema_capsule_is_refused() {
    let (mut array, schema) = c_data(Arc::new(Float64Array::from(vec![1., 2.])));
    let error = import(misaligned(&*array), &*schema);
    assert!(error.contains("not aligned"), "{error}");
    let error = import(&mut *array, misaligned(&*schema));
    assert!(error.contains("not aligned"), "{error}");
    assert_eq!(import(&mut *array, &*schema), format!("imported {:?}", Column::f64(vec![1., 2.])));
}

#[test]
fn a_misaligned_dictionary_is_refused() {
    let (mut array, schema) = c_data(dictionary());
    let raw = (&mut *array as *mut FFI_ArrowArray).cast::<RawArray>();
    // SAFETY: the exported array is live; its release frees the dictionary through its
    // private data, never through this field.
    unsafe { (*raw).dictionary = misaligned((*raw).dictionary) };
    let error = import(&mut *array, &*schema);
    assert!(error.contains("not aligned"), "{error}");

    let (mut array, schema) = c_data(dictionary());
    let raw = (&*schema as *const FFI_ArrowSchema).cast_mut().cast::<RawSchema>();
    // SAFETY: as above, for the schema.
    unsafe { (*raw).dictionary = misaligned((*raw).dictionary) };
    let error = import(&mut *array, &*schema);
    assert!(error.contains("not aligned"), "{error}");
}

#[test]
fn an_array_and_schema_sharing_memory_are_refused() {
    let (_, schema) = c_data(Arc::new(Float64Array::from(vec![1., 2.])));
    // One struct as both payloads: marking the array consumed would erase the schema.
    let same = (&*schema as *const FFI_ArrowSchema).cast_mut();
    let error = import(same.cast(), &*schema);
    assert!(error.contains("overlap"), "{error}");
    // A schema starting inside the array struct.
    let block: &'static mut [u64] = Box::leak(vec![0u64; 32].into_boxed_slice());
    let (mut array, schema) = c_data(Arc::new(Float64Array::from(vec![1., 2.])));
    let base = block.as_mut_ptr();
    // SAFETY: the block holds both structs; the originals' release still owns them.
    unsafe {
        std::ptr::copy_nonoverlapping(&*array as *const FFI_ArrowArray, base.cast::<FFI_ArrowArray>(), 1);
        std::ptr::copy_nonoverlapping(&*schema as *const FFI_ArrowSchema, base.add(8).cast::<FFI_ArrowSchema>(), 1);
    }
    let error = import(base.cast(), base.wrapping_add(8).cast());
    assert!(error.contains("overlap"), "{error}");
    assert!(import(&mut *array, &*schema).starts_with("imported"));
}

#[test]
fn a_declared_null_count_of_zero_never_drops_the_validity_bitmap() {
    let (mut array, schema) = c_data(Arc::new(Float64Array::from(vec![Some(42.), None, None])));
    // SAFETY: the exported array is live.
    unsafe { (*(&mut *array as *mut FFI_ArrowArray).cast::<RawArray>()).null_count = 0 };
    let error = import(&mut *array, &*schema);
    assert!(error.contains("null count of 0"), "{error}");
    // A bitmap whose window holds no null bit is consistent with a count of 0.
    let (mut array, schema) = c_data(Arc::new(Float64Array::from(vec![None, Some(1.), Some(2.)])));
    // SAFETY: the exported array is live; the window [1, 3) of its bitmap is all valid.
    unsafe {
        let raw = (&mut *array as *mut FFI_ArrowArray).cast::<RawArray>();
        ((*raw).offset, (*raw).length, (*raw).null_count) = (1, 2, 0);
    }
    assert_eq!(import(&mut *array, &*schema), format!("imported {:?}", Column::f64(vec![1., 2.])));
}

/// A stream whose exported schema and batch `tamper` edits before volas reads them.
struct Tampered {
    inner: FFI_ArrowArrayStream,
    schema: fn(*mut RawSchema),
    batch: fn(*mut RawArray),
}

unsafe extern "C" fn get_schema(s: *mut FFI_ArrowArrayStream, out: *mut FFI_ArrowSchema) -> c_int {
    let t = &mut *(*s).private_data.cast::<Tampered>();
    let rc = (t.inner.get_schema.unwrap())(&mut t.inner, out);
    (t.schema)(out.cast());
    rc
}

unsafe extern "C" fn get_next(s: *mut FFI_ArrowArrayStream, out: *mut FFI_ArrowArray) -> c_int {
    let t = &mut *(*s).private_data.cast::<Tampered>();
    let rc = (t.inner.get_next.unwrap())(&mut t.inner, out);
    if !(*out).is_released() {
        (t.batch)(out.cast());
    }
    rc
}

unsafe extern "C" fn release(s: *mut FFI_ArrowArrayStream) {
    drop(Box::from_raw((*s).private_data.cast::<Tampered>()));
    (*s).release = None;
}

fn stream(batch: RecordBatch, schema: fn(*mut RawSchema), tamper: fn(*mut RawArray)) -> FFI_ArrowArrayStream {
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    let inner = FFI_ArrowArrayStream::new(Box::new(reader));
    let private = Box::into_raw(Box::new(Tampered { inner, schema, batch: tamper }));
    FFI_ArrowArrayStream {
        get_schema: Some(get_schema),
        get_next: Some(get_next),
        get_last_error: None,
        release: Some(release),
        private_data: private.cast(),
    }
}

fn read(mut s: FFI_ArrowArrayStream) -> String {
    // SAFETY: a live stream owned by the test.
    match unsafe { take_and_import_frame((&mut s as *mut FFI_ArrowArrayStream).cast(), ImportOptions::default()) } {
        Ok(frame) => format!("imported {:?} {:?} {}", frame.names(), frame.columns(), frame.height()),
        Err(e) => e.to_string(),
    }
}

fn batch() -> RecordBatch {
    RecordBatch::try_from_iter([("x", Arc::new(Float64Array::from(vec![1., 2.])) as ArrayRef)]).unwrap()
}

fn untouched_schema(_: *mut RawSchema) {}
fn untouched_batch(_: *mut RawArray) {}

#[test]
fn a_null_or_misaligned_stream_is_refused() {
    // SAFETY: a null pointer is refused before any read.
    let error = unsafe { take_and_import_frame(std::ptr::null_mut(), ImportOptions::default()) }.unwrap_err().to_string();
    assert!(error.contains("released"), "{error}");
    let mut s = stream(batch(), untouched_schema, untouched_batch);
    let shifted = misaligned(&s);
    // SAFETY: the bitwise copy is refused before any read; `s` keeps ownership.
    let error = unsafe { take_and_import_frame(shifted.cast(), ImportOptions::default()) }.unwrap_err().to_string();
    assert!(error.contains("not aligned"), "{error}");
    // SAFETY: `s` is live and owned by the test.
    assert!(unsafe { take_and_import_frame((&mut s as *mut FFI_ArrowArrayStream).cast(), ImportOptions::default()) }.is_ok());
}

#[test]
fn misaligned_child_schemas_and_slots_are_refused() {
    fn child(s: *mut RawSchema) {
        // SAFETY: the schema arrow-rs just exported is live and has one child. A fresh
        // slot list names the copy: the producer's own list is what its release frees.
        unsafe { (*s).children = Box::leak(Box::new([misaligned(*(*s).children)])).as_mut_ptr() };
    }
    fn slots(s: *mut RawSchema) {
        // SAFETY: as above; the slot array is copied whole.
        unsafe { (*s).children = misaligned((*s).children.cast::<[*mut RawSchema; 1]>()).cast() };
    }
    for tamper in [child as fn(_), slots] {
        let error = read(stream(batch(), tamper, untouched_batch));
        assert!(error.contains("not aligned"), "{error}");
    }
}

#[test]
fn a_misaligned_child_array_is_refused() {
    fn child(a: *mut RawArray) {
        // SAFETY: the batch arrow-rs just exported is live and has one child; a fresh
        // slot list names the copy, as for a schema.
        unsafe { (*a).children = Box::leak(Box::new([misaligned(*(*a).children)])).as_mut_ptr() };
    }
    let error = read(stream(batch(), untouched_schema, child));
    assert!(error.contains("not aligned"), "{error}");
}

#[test]
fn a_struct_batch_declaring_no_nulls_over_null_rows_is_refused() {
    fn zero(a: *mut RawArray) {
        // SAFETY: the batch arrow-rs just exported is live.
        unsafe { (*a).null_count = 0 };
    }
    let fields = vec![Field::new("x", DataType::Float64, true)];
    let column: ArrayRef = Arc::new(Float64Array::from(vec![1., 2.]));
    let rows = StructArray::try_new(fields.into(), vec![column], Some(vec![false, true].into())).unwrap();
    assert_eq!(rows.null_count(), 1);
    let error = read(struct_stream(rows, zero));
    assert!(error.contains("null count of 0"), "{error}");
}

/// A one-batch stream yielding `rows` itself (a top-level struct with its nulls).
fn struct_stream(rows: StructArray, tamper: fn(*mut RawArray)) -> FFI_ArrowArrayStream {
    struct Rows(Option<StructArray>);
    unsafe extern "C" fn rows_schema(s: *mut FFI_ArrowArrayStream, out: *mut FFI_ArrowSchema) -> c_int {
        let t = &mut *(*s).private_data.cast::<(Rows, fn(*mut RawArray))>();
        let dtype = t.0 .0.as_ref().map_or(DataType::Null, |r| r.data_type().clone());
        out.write(FFI_ArrowSchema::try_from(&dtype).unwrap());
        0
    }
    unsafe extern "C" fn rows_next(s: *mut FFI_ArrowArrayStream, out: *mut FFI_ArrowArray) -> c_int {
        let t = &mut *(*s).private_data.cast::<(Rows, fn(*mut RawArray))>();
        match t.0 .0.take() {
            Some(rows) => {
                out.write(FFI_ArrowArray::new(&rows.to_data()));
                (t.1)(out.cast());
            }
            None => out.write(FFI_ArrowArray::empty()),
        }
        0
    }
    unsafe extern "C" fn rows_release(s: *mut FFI_ArrowArrayStream) {
        drop(Box::from_raw((*s).private_data.cast::<(Rows, fn(*mut RawArray))>()));
        (*s).release = None;
    }
    let private = Box::into_raw(Box::new((Rows(Some(rows)), tamper)));
    FFI_ArrowArrayStream {
        get_schema: Some(rows_schema),
        get_next: Some(rows_next),
        get_last_error: None,
        release: Some(rows_release),
        private_data: private.cast(),
    }
}

#[test]
fn stream_schema_metadata_volas_never_reads_is_never_parsed() {
    // A metadata block declaring a negative entry count (or, as cheaply, 2^31 - 1
    // entries, which arrow-rs would reserve up front) is ignored: volas reads names and
    // types only.
    static NEGATIVE: [u8; 4] = (-1i32).to_ne_bytes();
    fn top(s: *mut RawSchema) {
        // SAFETY: the schema arrow-rs just exported is live.
        unsafe { (*s).metadata = NEGATIVE.as_ptr() };
    }
    fn child(s: *mut RawSchema) {
        // SAFETY: as above; it has one child.
        unsafe { (**(*s).children).metadata = NEGATIVE.as_ptr() };
    }
    for tamper in [top as fn(_), child] {
        let got = read(stream(batch(), tamper, untouched_batch));
        assert_eq!(got, format!("imported [\"x\"] {:?} 2", [Column::f64(vec![1., 2.])]));
    }
}

#[test]
fn an_empty_string_window_needs_no_value_buffer() {
    // An empty window past a cell with text: arrow-rs reads no value byte for it (the
    // value buffer of an empty array is empty), so a producer may leave it null.
    for column in [Arc::new(StringArray::from(vec!["abc"])) as ArrayRef, Arc::new(LargeStringArray::from(vec!["abc"]))] {
        let (mut array, schema) = c_data(column);
        // SAFETY: the exported array is live; its release frees its buffers through its
        // private data, never through this pointer list.
        unsafe {
            let raw = (&mut *array as *mut FFI_ArrowArray).cast::<RawArray>();
            ((*raw).offset, (*raw).length) = (1, 0);
            *(*raw).buffers.add(2) = std::ptr::null();
        }
        let imported = import(&mut *array, &*schema);
        assert!(imported.starts_with("imported"), "{imported}");
    }
}

#[test]
fn an_array_extent_is_bounded_by_its_own_item_width() {
    // 2^58 one-byte cells fit an `isize` of bytes: the window is admitted (and the
    // import refused by its memory budget, before any cell is read), where the item of
    // the widest format (32 bytes) would put it past every address space.
    let (mut array, schema) = c_data(Arc::new(Int8Array::from(vec![1i8])));
    // SAFETY: the exported array is live; no cell past the first is ever read.
    unsafe { (*(&mut *array as *mut FFI_ArrowArray).cast::<RawArray>()).length = 1 << 58 };
    let error = import(&mut *array, &*schema);
    // The dense int8 input widens to one i64 per row without allocating a bitmap.
    let bytes = (1u128 << 58) * 8;
    let peak = error.split_once("would materialize ")
            .and_then(|(_, text)| text.split_once(" bytes"))
            .and_then(|(bytes, _)| bytes.parse::<u128>().ok()).unwrap();
        assert!(peak >= bytes && error.contains("over the host's physical memory"), "{error}");
    let (mut array, schema) = c_data(Arc::new(Int8Array::from(vec![1i8])));
    // SAFETY: as above; this window's one-byte cells (and the one past it) pass an `isize`.
    unsafe { (*(&mut *array as *mut FFI_ArrowArray).cast::<RawArray>()).length = i64::MAX };
    let error = import(&mut *array, &*schema);
    assert!(error.contains("are out of range"), "{error}");
}
