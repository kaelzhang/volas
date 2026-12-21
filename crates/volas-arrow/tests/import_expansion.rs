//! A dictionary-encoded string column expands on import: every key copies its value.
//! A few kilobytes of keys over one long value can ask for more memory than a host
//! holds; that request is an import error, never an abort. The allocator here refuses
//! any single request past 1 GiB, as a host without overcommit refuses one past its
//! memory — so the test needs only the compact input itself.
#[path = "support/ffi_helpers.rs"]
mod ffi_helpers;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;

use arrow_array::{ArrayRef, DictionaryArray, Int32Array, LargeStringArray, NullArray, StringArray, StringViewArray};
use volas_arrow::ImportOptions;

const CAP: usize = 1 << 30;

struct Capped;
// SAFETY: forwards to the system allocator, refusing (null) only past `CAP`.
unsafe impl GlobalAlloc for Capped {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() > CAP { std::ptr::null_mut() } else { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if size > CAP { std::ptr::null_mut() } else { System.realloc(ptr, layout, size) }
    }
}
#[global_allocator]
static ALLOCATOR: Capped = Capped;

#[test]
fn an_expansion_past_what_the_host_holds_is_an_import_error() {
    let long = "x".repeat(1 << 20);
    let keys = || Int32Array::from(vec![0; 2048]); // 2048 × 1 MiB = 2 GiB expanded
    let columns: [ArrayRef; 3] = [
        Arc::new(DictionaryArray::try_new(keys(), Arc::new(StringArray::from(vec![long.as_str()]))).unwrap()),
        Arc::new(DictionaryArray::try_new(keys(), Arc::new(LargeStringArray::from(vec![long.as_str()]))).unwrap()),
        Arc::new(DictionaryArray::try_new(keys(), Arc::new(StringViewArray::from(vec![long.as_str()]))).unwrap()),
    ];
    for column in columns {
        for copy in [false, true] {
            let error = ffi_helpers::column_from_arrow_with(&column, ImportOptions { nan_to_na: volas_core::FloatNaNMode::Preserve, copy, max_bytes: None }).unwrap_err().to_string();
            assert!(error.contains("cannot reserve 2147483648 string bytes"), "{error}");
        }
    }
    // Within what the host holds, the same expansion imports.
    let small = DictionaryArray::try_new(Int32Array::from(vec![0, 0]), Arc::new(StringViewArray::from(vec![long.as_str()])));
    let col = ffi_helpers::column_from_arrow(&(Arc::new(small.unwrap()) as ArrayRef)).unwrap();
    assert_eq!((col.len(), col.str_at(1).map(str::len)), (2, Some(1 << 20)));
}

/// Under the import's budget a host may still refuse the allocation: a buffer-less
/// `null` column of 2 GiB of missing floats is then an import error, never an abort.
#[test]
fn a_null_column_the_host_refuses_is_an_import_error() {
    let column: ArrayRef = Arc::new(NullArray::new(1 << 28));
    for copy in [false, true] {
        let error = ffi_helpers::column_from_arrow_with(&column, ImportOptions { nan_to_na: volas_core::FloatNaNMode::Preserve, copy, max_bytes: None }).unwrap_err().to_string();
        assert!(error.contains("cannot hold 268435456 missing values"), "{error}");
    }
}

/// The text an expanded string column holds is counted exactly, past what a 32-bit
/// address space holds (4097 keys over one 1 MiB value): a
/// count that stopped at `usize::MAX` there would sit under a larger budget.
#[test]
fn an_expansion_past_a_32_bit_address_space_is_counted_exactly() {
    use volas_core::materialization::{AllocLayout, Utf8BufferLayout};

    let long = "x".repeat(1 << 20);
    let keys = || arrow_array::Int16Array::from(vec![0; 4097]);
    let columns: [ArrayRef; 2] = [
        Arc::new(DictionaryArray::try_new(keys(), Arc::new(LargeStringArray::from(vec![long.as_str()]))).unwrap()),
        Arc::new(DictionaryArray::try_new(keys(), Arc::new(StringViewArray::from(vec![long.as_str()]))).unwrap()),
    ];
    let offsets_floor = Utf8BufferLayout::new(4097, 0).exact_bytes().unwrap() as u64;
    for column in columns {
        // Under M16(b), a cap below the metadata-only offsets floor refuses immediately at the floor.
        let floor_err = ffi_helpers::column_from_arrow_with(
            &column,
            ImportOptions { nan_to_na: volas_core::FloatNaNMode::Preserve, copy: false, max_bytes: Some(16 * 1024) },
        )
        .unwrap_err()
        .to_string();
        let floor_peak = floor_err
            .split_once("would materialize ")
            .and_then(|(_, text)| text.split_once(" bytes"))
            .and_then(|(bytes, _)| bytes.parse::<u64>().ok())
            .unwrap();
        assert_eq!(floor_peak, offsets_floor, "metadata floor mismatch: {floor_err}");
        assert!(floor_err.contains("max_bytes=16384"), "{floor_err}");

        // Above the metadata offsets floor, dictionary expansion is counted exactly past 4 GiB.
        let cap = 64 * 1024;
        let error = ffi_helpers::column_from_arrow_with(
            &column,
            ImportOptions { nan_to_na: volas_core::FloatNaNMode::Preserve, copy: false, max_bytes: Some(cap) },
        )
        .unwrap_err()
        .to_string();
        let minimum = 4097 * (1u64 << 20) + (4097 + 1) * 8;
        let peak = error
            .split_once("would materialize ")
            .and_then(|(_, text)| text.split_once(" bytes"))
            .and_then(|(bytes, _)| bytes.parse::<u64>().ok())
            .unwrap();
        assert!(peak >= minimum, "expanded size was undercounted: {error}");
        assert!(error.contains(&format!("max_bytes={cap}")), "{error}");
    }
}
