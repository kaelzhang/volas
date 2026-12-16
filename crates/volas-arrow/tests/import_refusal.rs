//! Within the import's budget a host may still refuse an allocation. Every buffer an
//! import builds — values, a missing-value mask, a borrowed column's mask — is reserved
//! fallibly, so that refusal is an import error, never an abort. The allocator here
//! refuses requests of one exact size, as a host refuses the one allocation that
//! crosses what it holds; the inputs are built before it is armed.
#[path = "support/ffi_helpers.rs"]
mod ffi_helpers;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use arrow_array::types::Int8Type;
use arrow_array::{
    ArrayRef, BooleanArray, Decimal128Array, DictionaryArray, Float32Array, Float64Array, Int16Array, Int32Array,
    Int64Array, Int8Array, RecordBatch, RecordBatchIterator, StringArray, StringViewArray, TimestampMicrosecondArray, UInt64Array,
};
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_buffer::{Buffer, ScalarBuffer};
use volas_arrow::ImportOptions;
use ffi_helpers::frame_from_c_stream_with;

thread_local! {
    static REFUSED: Cell<usize> = const { Cell::new(0) };
    static DESTINATION: Cell<Option<(usize, bool)>> = const { Cell::new(None) };
}

fn refuses(size: usize) -> bool {
    REFUSED.try_with(|refused| refused.get() == size).unwrap_or(false)
}

struct Refusing;
// SAFETY: forwards to the system allocator, refusing (null) only the armed size.
unsafe impl GlobalAlloc for Refusing {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if refuses(layout.size()) {
            return std::ptr::null_mut();
        }
        let pointer = System.alloc(layout);
        if layout.size() == STREAM_VALUES_BYTES {
            let _ = DESTINATION.try_with(|destination| {
                if destination.get().is_some() {
                    destination.set(Some((pointer as usize, true)));
                }
            });
        }
        pointer
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if refuses(layout.size()) { std::ptr::null_mut() } else { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if refuses(size) { std::ptr::null_mut() } else { System.realloc(ptr, layout, size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if layout.size() == STREAM_VALUES_BYTES {
            let _ = DESTINATION.try_with(|destination| {
                if destination.get() == Some((ptr as usize, true)) {
                    destination.set(Some((ptr as usize, false)));
                }
            });
        }
        System.dealloc(ptr, layout)
    }
}
#[global_allocator]
static ALLOCATOR: Refusing = Refusing;

/// Cells per column: its 8-, 4- and 1-byte values and its mask are distinct sizes.
const LEN: usize = 1_000_003;
const MASK: usize = LEN.div_ceil(64) * 8;

fn present(i: usize) -> bool {
    i % 7 != 3
}

/// Import `column` while a request of `size` bytes is refused: the import's error.
fn refused_import(column: ArrayRef, copy: bool, size: usize) -> String {
    REFUSED.with(|refused| refused.set(size));
    let imported = ffi_helpers::column_from_arrow_with(&column, ImportOptions { nan_to_na: volas_core::FloatNaNMode::Preserve, copy, max_bytes: None });
    REFUSED.with(|refused| refused.set(0));
    let error = imported.unwrap_err().to_string();
    assert!(error.contains(&format!("cannot reserve {}", if size == MASK { MASK / 8 } else { LEN })), "{error}");
    error
}

fn keys() -> Int8Array {
    (0..LEN).map(|i| present(i).then_some((i % 2) as i8)).collect()
}

fn dictionary(values: ArrayRef) -> ArrayRef {
    Arc::new(DictionaryArray::<Int8Type>::try_new(keys(), values).unwrap())
}

#[test]
fn refused_float_values() {
    let f64s = || Arc::new((0..LEN).map(|i| present(i).then_some(i as f64)).collect::<Float64Array>()) as ArrayRef;
    let f32s = || Arc::new((0..LEN).map(|i| present(i).then_some(i as f32)).collect::<Float32Array>()) as ArrayRef;
    refused_import(f64s(), true, 8 * LEN);
    refused_import(f32s(), true, 4 * LEN);
    refused_import(f64s(), false, MASK);
    refused_import(f32s(), false, MASK);
    refused_import(dictionary(Arc::new(Float64Array::from(vec![1.0, 2.0]))), false, 8 * LEN);
}

#[test]
fn refused_native_integer_values_and_masks() {
    let int64 = || -> ArrayRef { Arc::new((0..LEN).map(|i| present(i).then_some(i as i64)).collect::<Int64Array>()) };
    let int32 = || -> ArrayRef { Arc::new((0..LEN).map(|i| present(i).then_some(i as i32)).collect::<Int32Array>()) };
    refused_import(int64(), true, 8 * LEN);
    refused_import(int64(), true, MASK);
    refused_import(int32(), true, 4 * LEN);
    refused_import(int32(), true, MASK);
    refused_import(dictionary(Arc::new(Int64Array::from(vec![1, 2]))), false, 8 * LEN);
}

#[test]
fn refused_borrowed_integer_masks() {
    refused_import(Arc::new((0..LEN).map(|i| present(i).then_some(i as i64)).collect::<Int64Array>()), false, MASK);
    refused_import(Arc::new((0..LEN).map(|i| present(i).then_some(i as i32)).collect::<Int32Array>()), false, MASK);
}

#[test]
fn refused_widened_integer_values_and_masks() {
    let int16 = || -> ArrayRef { Arc::new((0..LEN).map(|i| present(i).then_some(i as i16)).collect::<Int16Array>()) };
    let uint64 = || -> ArrayRef { Arc::new((0..LEN).map(|i| present(i).then_some(i as u64)).collect::<UInt64Array>()) };
    refused_import(int16(), false, 8 * LEN);
    refused_import(int16(), false, MASK);
    refused_import(uint64(), false, 8 * LEN);
    refused_import(uint64(), false, MASK);
}

#[test]
fn refused_bool_values_and_masks() {
    let bools = || -> ArrayRef { Arc::new((0..LEN).map(|i| present(i).then_some(i % 2 == 0)).collect::<BooleanArray>()) };
    refused_import(bools(), false, LEN);
    refused_import(bools(), false, MASK);
    refused_import(dictionary(Arc::new(BooleanArray::from(vec![true, false]))), false, LEN);
}

#[test]
fn refused_instants_and_decimals() {
    let micros = (0..LEN).map(|i| present(i).then_some(i as i64)).collect::<TimestampMicrosecondArray>();
    refused_import(Arc::new(micros), false, 8 * LEN);
    let decimals = (0..LEN).map(|i| present(i).then_some(i as i128)).collect::<Decimal128Array>();
    refused_import(Arc::new(decimals.with_precision_and_scale(20, 2).unwrap()), false, 8 * LEN);
}

#[test]
fn refused_string_masks() {
    let cells = || (0..LEN).map(|i| present(i).then_some("ab"));
    refused_import(Arc::new(cells().collect::<StringArray>()), false, MASK);
    refused_import(Arc::new(cells().collect::<StringViewArray>()), false, MASK);
}


// Two small batches, deliberately using unequal sizes. The float destination
// needs 268 bytes, a different size from either producer buffer or the mask.
const FIRST_ROWS: usize = 2;
const SECOND_ROWS: usize = 65;
const STREAM_VALUES_BYTES: usize = (FIRST_ROWS + SECOND_ROWS) * size_of::<f32>();

struct ProducerValues {
    values: [f32; FIRST_ROWS],
    release: Arc<Mutex<Option<(usize, bool)>>>,
}

impl Drop for ProducerValues {
    fn drop(&mut self) {
        *self.release.lock().unwrap() = DESTINATION.with(Cell::get);
    }
}

fn import_two_batches(max_bytes: u64) -> (String, (usize, bool)) {
    let release = Arc::new(Mutex::new(None));
    let owner = Arc::new(ProducerValues { values: [3.0, 5.0], release: release.clone() });
    let pointer = NonNull::from(&owner.values[0]).cast();
    // SAFETY: the owner keeps the complete, immutable array alive until Arrow releases it.
    let data = unsafe { Buffer::from_custom_allocation(pointer, size_of::<[f32; FIRST_ROWS]>(), owner) };
    let first = RecordBatch::try_from_iter([
        ("price", Arc::new(Float32Array::new(ScalarBuffer::new(data, 0, FIRST_ROWS), None)) as ArrayRef),
        ("volume", Arc::new(UInt64Array::from(vec![1; FIRST_ROWS])) as ArrayRef),
    ]).unwrap();
    let second = RecordBatch::try_from_iter([
        ("price", Arc::new(Float32Array::from(vec![7.0; SECOND_ROWS])) as ArrayRef),
        // This is valid Arrow data. Only copying it to volas's signed column fails.
        ("volume", Arc::new(UInt64Array::from(vec![u64::MAX; SECOND_ROWS])) as ArrayRef),
    ]).unwrap();
    let schema = first.schema();
    let reader = RecordBatchIterator::new([Ok(first), Ok(second)], schema);
    let mut stream = FFI_ArrowArrayStream::new(Box::new(reader));

    DESTINATION.set(Some((0, false)));
    // SAFETY: this test owns the fresh stream and its producer buffers are immutable.
    let imported = unsafe {
        frame_from_c_stream_with((&mut stream as *mut FFI_ArrowArrayStream).cast(), ImportOptions { nan_to_na: volas_core::FloatNaNMode::Preserve,
            copy: true,
            max_bytes: Some(max_bytes),
        })
    };
    DESTINATION.set(None);
    let state_at_release = release.lock().unwrap().expect("first producer batch was released");
    (imported.unwrap_err().to_string(), state_at_release)
}

#[test]
fn stream_refusal_reports_the_whole_total_before_allocating_values() {
    // Both columns are dense. The 268-byte float destination and the 536-byte integer
    // destination must be admitted together before any value allocation or conversion.
    let peak = 804 + (ffi_helpers::stream_directory_bytes(2, 2, 2)
        + ffi_helpers::stream_schema_bytes(&["price", "volume"], true, 0)) as u64;
    let (error, state_at_release) = import_two_batches(peak - 1);
    assert!(error.contains(&format!("would materialize {peak} bytes, over max_bytes={}", peak - 1)), "{error}");
    assert_eq!(state_at_release, (0, false));
}

#[test]
fn stream_releases_the_first_batch_before_copying_the_second() {
    let peak = 804 + (ffi_helpers::stream_directory_bytes(2, 2, 2)
        + ffi_helpers::stream_schema_bytes(&["price", "volume"], true, 0)) as u64;
    let (error, (address, live)) = import_two_batches(peak);
    assert!(error.contains("exceeds i64::MAX"), "{error}");
    assert_ne!(address, 0, "the admitted value buffers were reserved");
    assert!(live, "the first producer batch was held until the later conversion failed");
}

#[cfg(debug_assertions)]
#[test]
fn refused_plan_bookkeeping_is_a_memory_error_within_budget() {
    // The ninth slot is the first outside the core plan's inline audit storage.
    // Each debug audit entry holds two u128 byte counts and two flags, aligned
    // to u128, including the Option discriminant.
    let align = std::mem::align_of::<u128>();
    let audit_entry_bytes = (2 * size_of::<u128>() + 2).next_multiple_of(align);
    let columns: Vec<_> = (0..10).map(|i| {
        (format!("v{i}"), Arc::new(Float64Array::from(vec![1.0])) as ArrayRef)
    }).collect();
    let batch = RecordBatch::try_from_iter(columns).unwrap();
    let schema = batch.schema();
    let reader = RecordBatchIterator::new([Ok(batch)], schema);
    let mut stream = FFI_ArrowArrayStream::new(Box::new(reader));

    REFUSED.set(9 * audit_entry_bytes);
    // SAFETY: a fresh stream over valid, immutable arrays.
    let imported = unsafe {
        frame_from_c_stream_with((&mut stream as *mut FFI_ArrowArrayStream).cast(), ImportOptions { nan_to_na: volas_core::FloatNaNMode::Preserve,
            copy: true,
            max_bytes: Some(80 + (ffi_helpers::stream_directory_bytes(1, 1, 10)
                + ffi_helpers::stream_schema_bytes(
                    &["v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9"], true, 0,
                )) as u64),
        })
    };
    REFUSED.set(0);
    let error = imported.unwrap_err().to_string();
    assert!(error.contains("cannot reserve 1 Arrow import"), "{error}");
}
