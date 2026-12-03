//! Within the import's budget a host may still refuse an allocation. Every buffer an
//! import builds — values, a missing-value mask, a borrowed column's mask — is reserved
//! fallibly, so that refusal is an import error, never an abort. The allocator here
//! refuses requests of one exact size, as a host refuses the one allocation that
//! crosses what it holds; the inputs are built before it is armed.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

use arrow_array::types::Int8Type;
use arrow_array::{
    ArrayRef, BooleanArray, Decimal128Array, DictionaryArray, Float32Array, Float64Array, Int16Array, Int32Array,
    Int64Array, Int8Array, StringArray, StringViewArray, TimestampMicrosecondArray, UInt64Array,
};
use volas_arrow::ImportOptions;

thread_local! {
    static REFUSED: Cell<usize> = const { Cell::new(0) };
}

fn refuses(size: usize) -> bool {
    REFUSED.try_with(|refused| refused.get() == size).unwrap_or(false)
}

struct Refusing;
// SAFETY: forwards to the system allocator, refusing (null) only the armed size.
unsafe impl GlobalAlloc for Refusing {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if refuses(layout.size()) { std::ptr::null_mut() } else { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if refuses(layout.size()) { std::ptr::null_mut() } else { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if refuses(size) { std::ptr::null_mut() } else { System.realloc(ptr, layout, size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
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
    let imported = volas_arrow::column_from_arrow_with(&column, ImportOptions { copy, max_bytes: None });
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
    refused_import(Arc::new((0..LEN).map(|i| present(i).then_some(i as f64)).collect::<Float64Array>()), false, 8 * LEN);
    refused_import(Arc::new((0..LEN).map(|i| present(i).then_some(i as f32)).collect::<Float32Array>()), false, 4 * LEN);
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
