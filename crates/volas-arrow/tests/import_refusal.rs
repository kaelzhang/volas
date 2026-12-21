//! Within the import's budget a host may still refuse an allocation. Every buffer an
//! import builds — values, a missing-value mask, a borrowed column's mask — is reserved
//! fallibly, so that refusal is an import error, never an abort. The allocator here
//! refuses requests of one exact size, as a host refuses the one allocation that
//! crosses what it holds; the inputs are built before it is armed.
mod support;
#[path = "support/ffi_helpers.rs"]
mod ffi_helpers;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ffi::c_void;
use std::ptr::{null_mut, NonNull};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use arrow_array::ffi::{to_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::types::Int8Type;
use arrow_array::{
    Array, ArrayRef, BooleanArray, Decimal128Array, DictionaryArray, Float32Array, Float64Array,
    Int16Array, Int32Array, Int64Array, Int8Array, RecordBatch, RecordBatchIterator, StringArray,
    StringViewArray, TimestampMicrosecondArray, UInt64Array,
};
use arrow_buffer::{Buffer, ScalarBuffer};
use arrow_schema::DataType;
use ffi_helpers::take_and_import_frame;
use support::{
    ar7_capped_budget, ar7_capped_budget_with_quantum, ar7_tracked_budget, assert_ar7_reclaimed,
};
use volas_arrow::{ArrowColumnImport, ArrowInput, BudgetImportOptions, ImportOptions};
use volas_core::{FloatNaNMode, MemoryRefusalOrigin, VolasError};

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
        if refuses(layout.size()) {
            return std::ptr::null_mut();
        }
        System.alloc(layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if refuses(layout.size()) {
            std::ptr::null_mut()
        } else {
            System.alloc_zeroed(layout)
        }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if refuses(size) {
            std::ptr::null_mut()
        } else {
            System.realloc(ptr, layout, size)
        }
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
    let imported = ffi_helpers::column_from_arrow_with(
        &column,
        ImportOptions {
            nan_to_na: FloatNaNMode::Preserve,
            copy,
            max_bytes: None,
        },
    );
    REFUSED.with(|refused| refused.set(0));
    let err = imported.unwrap_err();
    assert!(
        matches!(err, VolasError::Memory(ref f) if f.origin == MemoryRefusalOrigin::Allocator),
        "injected OOM must stay VolasError::Memory(Allocator), got {err:?}"
    );
    let error = err.to_string();
    assert!(
        error.contains(&format!(
            "cannot reserve {}",
            if size == MASK { MASK / 8 } else { LEN }
        )),
        "{error}"
    );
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
    let f64s = || {
        Arc::new((0..LEN).map(|i| present(i).then_some(i as f64)).collect::<Float64Array>())
            as ArrayRef
    };
    let f32s = || {
        Arc::new((0..LEN).map(|i| present(i).then_some(i as f32)).collect::<Float32Array>())
            as ArrayRef
    };
    refused_import(f64s(), true, 8 * LEN);
    refused_import(f32s(), true, 4 * LEN);
    refused_import(f64s(), false, MASK);
    refused_import(f32s(), false, MASK);
    refused_import(dictionary(Arc::new(Float64Array::from(vec![1.0, 2.0]))), false, 8 * LEN);
}

#[test]
fn refused_native_integer_values_and_masks() {
    let int64 = || -> ArrayRef {
        Arc::new((0..LEN).map(|i| present(i).then_some(i as i64)).collect::<Int64Array>())
    };
    let int32 = || -> ArrayRef {
        Arc::new((0..LEN).map(|i| present(i).then_some(i as i32)).collect::<Int32Array>())
    };
    refused_import(int64(), true, 8 * LEN);
    refused_import(int64(), true, MASK);
    refused_import(int32(), true, 4 * LEN);
    refused_import(int32(), true, MASK);
    refused_import(dictionary(Arc::new(Int64Array::from(vec![1, 2]))), false, 8 * LEN);
}

#[test]
fn refused_borrowed_integer_masks() {
    refused_import(
        Arc::new((0..LEN).map(|i| present(i).then_some(i as i64)).collect::<Int64Array>()),
        false,
        MASK,
    );
    refused_import(
        Arc::new((0..LEN).map(|i| present(i).then_some(i as i32)).collect::<Int32Array>()),
        false,
        MASK,
    );
}

#[test]
fn refused_widened_integer_values_and_masks() {
    let int16 = || -> ArrayRef {
        Arc::new((0..LEN).map(|i| present(i).then_some(i as i16)).collect::<Int16Array>())
    };
    let uint64 = || -> ArrayRef {
        Arc::new((0..LEN).map(|i| present(i).then_some(i as u64)).collect::<UInt64Array>())
    };
    refused_import(int16(), false, 8 * LEN);
    refused_import(int16(), false, MASK);
    refused_import(uint64(), false, 8 * LEN);
    refused_import(uint64(), false, MASK);
}

#[test]
fn refused_bool_values_and_masks() {
    let bools = || -> ArrayRef {
        Arc::new(
            (0..LEN)
                .map(|i| present(i).then_some(i % 2 == 0))
                .collect::<BooleanArray>(),
        )
    };
    refused_import(bools(), false, LEN);
    refused_import(bools(), false, MASK);
    refused_import(
        dictionary(Arc::new(BooleanArray::from(vec![true, false]))),
        false,
        LEN,
    );
}

#[test]
fn refused_instants_and_decimals() {
    let micros = (0..LEN)
        .map(|i| present(i).then_some(i as i64))
        .collect::<TimestampMicrosecondArray>();
    refused_import(Arc::new(micros), false, 8 * LEN);
    let decimals = (0..LEN)
        .map(|i| present(i).then_some(i as i128))
        .collect::<Decimal128Array>();
    refused_import(
        Arc::new(decimals.with_precision_and_scale(20, 2).unwrap()),
        false,
        8 * LEN,
    );
}

#[test]
fn refused_string_masks() {
    let cells = || (0..LEN).map(|i| present(i).then_some("ab"));
    refused_import(Arc::new(cells().collect::<StringArray>()), false, MASK);
    refused_import(Arc::new(cells().collect::<StringViewArray>()), false, MASK);
}

// Two batches whose second unsigned column cannot fit signed storage.
const FIRST_ROWS: usize = 2;
const SECOND_ROWS: usize = 65;

struct ProducerValues {
    values: [f32; FIRST_ROWS],
    release: Arc<AtomicBool>,
}

impl Drop for ProducerValues {
    fn drop(&mut self) {
        self.release.store(true, Ordering::Relaxed);
    }
}

fn import_two_batches(max_bytes: u64) -> String {
    let release = Arc::new(AtomicBool::new(false));
    let owner = Arc::new(ProducerValues {
        values: [3.0, 5.0],
        release: release.clone(),
    });
    let pointer = NonNull::from(&owner.values[0]).cast();
    // SAFETY: the owner keeps the complete, immutable array alive until Arrow releases it.
    let data =
        unsafe { Buffer::from_custom_allocation(pointer, size_of::<[f32; FIRST_ROWS]>(), owner) };
    let first = RecordBatch::try_from_iter([
        (
            "price",
            Arc::new(Float32Array::new(
                ScalarBuffer::new(data, 0, FIRST_ROWS),
                None,
            )) as ArrayRef,
        ),
        (
            "volume",
            Arc::new(UInt64Array::from(vec![1; FIRST_ROWS])) as ArrayRef,
        ),
    ])
    .unwrap();
    let second = RecordBatch::try_from_iter([
        (
            "price",
            Arc::new(Float32Array::from(vec![7.0; SECOND_ROWS])) as ArrayRef,
        ),
        // This is valid Arrow data. Only copying it to volas's signed column fails.
        (
            "volume",
            Arc::new(UInt64Array::from(vec![u64::MAX; SECOND_ROWS])) as ArrayRef,
        ),
    ])
    .unwrap();
    let schema = first.schema();
    let reader = RecordBatchIterator::new([Ok(first), Ok(second)], schema);
    let mut stream = FFI_ArrowArrayStream::new(Box::new(reader));

    // SAFETY: this test owns the fresh stream and its producer buffers are immutable.
    let imported = unsafe {
        take_and_import_frame(
            (&mut stream as *mut FFI_ArrowArrayStream).cast(),
            ImportOptions {
                nan_to_na: FloatNaNMode::Preserve,
                copy: true,
                max_bytes: Some(max_bytes),
            },
        )
    };
    assert!(release.load(Ordering::Relaxed));
    imported.unwrap_err().to_string()
}

#[test]
fn stream_budget_refusal_releases_consumed_input() {
    let error = import_two_batches(256);
    assert!(error.contains("max_bytes=256"), "{error}");
}

#[test]
fn stream_conversion_failure_releases_consumed_input() {
    let error = import_two_batches(16 * 1024);
    assert!(error.contains("exceeds i64::MAX"), "{error}");
}

#[test]
fn a_wide_stream_refused_under_a_small_cap_can_be_retried() {
    let stream = || {
        let columns: Vec<_> = (0..10)
            .map(|i| (format!("v{i}"), Arc::new(Float64Array::from(vec![1.0])) as ArrayRef))
            .collect();
        let batch = RecordBatch::try_from_iter(columns).unwrap();
        let schema = batch.schema();
        FFI_ArrowArrayStream::new(Box::new(RecordBatchIterator::new([Ok(batch)], schema)))
    };
    let options = BudgetImportOptions {
        copy: true,
        nan_to_na: FloatNaNMode::Preserve,
    };
    let mut budget = ar7_capped_budget(128);
    let error =
        unsafe { volas_arrow::import_frame_stream_in(stream(), options, &mut budget) }.unwrap_err();
    assert!(
        matches!(error, VolasError::Memory(ref f) if f.origin == MemoryRefusalOrigin::ExplicitCap)
    );
    assert_eq!(budget.report().reserved_bytes, 0);
    assert!(budget.report().refusal_count >= 1);

    let mut tracked = ar7_tracked_budget();
    let frame =
        unsafe { volas_arrow::import_frame_stream_in(stream(), options, &mut tracked) }.unwrap();
    assert_eq!((frame.width(), frame.height()), (10, 1));
    drop(frame);
    assert_ar7_reclaimed(&tracked, 80);
}

#[test]
fn standalone_quantized_refusal_formats_exact_ar7_wording() {
    // AR7 §6.6: when a standalone request has `requested_bytes <= limit_bytes` but
    // its quantized debit exceeds remaining capacity, report the quantized wording
    // `(requiring {additional} additional reserved bytes, only {available} available under max_bytes={limit})`.
    let req = std::mem::size_of::<ArrowInput>() as u64;
    let q = req.next_power_of_two().max(64);
    let limit = q + q / 2;
    let available = limit - q;
    let budget = ar7_capped_budget_with_quantum(limit, q);
    let _held = budget.try_reserve(u128::from(q), "prior").unwrap();
    assert_eq!(budget.report().reserved_bytes, q);

    let arr = BooleanArray::from(vec![true]);
    let (mut ffi_array, ffi_schema) = to_ffi(&arr.to_data()).unwrap();
    let input = unsafe {
        ArrowInput::from_c_capsules(
            (&mut ffi_array as *mut FFI_ArrowArray).cast(),
            (&ffi_schema as *const FFI_ArrowSchema).cast(),
        )
    }
    .unwrap();
    let mut import = ArrowColumnImport::new_funded(
        BudgetImportOptions {
            copy: true,
            nan_to_na: FloatNaNMode::Preserve,
        },
        &budget,
    );
    let err = import.push_standalone(input, &budget).unwrap_err();
    let expected = format!(
        "the Arrow import requested {req} bytes (requiring {q} additional reserved bytes, only {available} available under max_bytes={limit})"
    );
    assert_eq!(err, VolasError::Value(expected));
    assert_eq!(budget.report().reserved_bytes, q);
}

#[test]
fn standalone_host_cap_over_u64_caller_budget_and_oom_origins_match_ar7_contract() {
    #[repr(C)]
    struct RawNullArray {
        length: i64,
        null_count: i64,
        offset: i64,
        n_buffers: i64,
        n_children: i64,
        buffers: *mut *const c_void,
        children: *mut *mut RawNullArray,
        dictionary: *mut RawNullArray,
        release: Option<unsafe extern "C" fn(*mut RawNullArray)>,
        private_data: *mut c_void,
    }
    unsafe extern "C" fn release_null(a: *mut RawNullArray) {
        unsafe { (*a).release = None };
    }

    // 1. Over-u64 declaration on standalone host cap -> ValueError citing host physical memory.
    let huge_rows: i64 = 1i64 << 62; // 8 * 2^62 = 2^65 > u64::MAX
    let raw = RawNullArray {
        length: huge_rows,
        null_count: huge_rows,
        offset: 0,
        n_buffers: 0,
        n_children: 0,
        buffers: null_mut(),
        children: null_mut(),
        dictionary: null_mut(),
        release: Some(release_null),
        private_data: null_mut(),
    };
    let mut ffi_array = unsafe { std::mem::transmute::<RawNullArray, FFI_ArrowArray>(raw) };
    let ffi_schema = FFI_ArrowSchema::try_from(&DataType::Null).unwrap();
    let input = unsafe {
        ArrowInput::from_c_capsules(
            (&mut ffi_array as *mut FFI_ArrowArray).cast(),
            (&ffi_schema as *const FFI_ArrowSchema).cast(),
        )
    }
    .unwrap();
    let err = input
        .into_column(ImportOptions {
            copy: true,
            max_bytes: None,
            nan_to_na: FloatNaNMode::Preserve,
        })
        .unwrap_err();
    match &err {
        VolasError::Value(msg) => {
            assert!(
                msg.contains("over the host's physical memory of "),
                "expected host-cap ValueError, got: {msg}"
            );
            let bytes: u128 = msg
                .split_once("would materialize ")
                .and_then(|(_, rest)| rest.split_once(" bytes"))
                .and_then(|(n, _)| n.parse().ok())
                .expect("materialized byte count in message");
            assert!(bytes > u128::from(u64::MAX), "expected > u64::MAX, got {bytes}");
        }
        other => panic!("expected VolasError::Value for host-cap refusal, got {other:?}"),
    }

    // 2. Non-standalone caller-budget refusal remains VolasError::Memory.
    let tight = ar7_capped_budget(64);
    let arr: ArrayRef = Arc::new(Int64Array::from(vec![1i64; 1024]));
    let (mut fa, fs) = to_ffi(&arr.to_data()).unwrap();
    let input = unsafe {
        ArrowInput::from_c_capsules(
            (&mut fa as *mut FFI_ArrowArray).cast(),
            (&fs as *const FFI_ArrowSchema).cast(),
        )
    }
    .unwrap();
    let mut import = ArrowColumnImport::new_funded(
        BudgetImportOptions {
            copy: true,
            nan_to_na: FloatNaNMode::Preserve,
        },
        &tight,
    );
    let err = import
        .push(input)
        .and_then(|()| import.finish_funded(&tight))
        .unwrap_err();
    assert!(
        matches!(err, VolasError::Memory(ref f) if f.origin == MemoryRefusalOrigin::ExplicitCap),
        "caller-budget refusal must stay VolasError::Memory, got {err:?}"
    );
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 1);

    // 3. Injected OS OOM under standalone explicit max_bytes STILL remains VolasError::Memory(Allocator).
    let arr: ArrayRef = Arc::new(Int64Array::from(vec![7i64; LEN]));
    REFUSED.with(|refused| refused.set(8 * LEN));
    let oom = ffi_helpers::column_from_arrow_with(
        &arr,
        ImportOptions {
            copy: true,
            max_bytes: Some(1 << 30),
            nan_to_na: FloatNaNMode::Preserve,
        },
    )
    .unwrap_err();
    REFUSED.with(|refused| refused.set(0));
    assert!(
        matches!(oom, VolasError::Memory(ref f) if f.origin == MemoryRefusalOrigin::Allocator),
        "standalone OS OOM must stay VolasError::Memory(Allocator), got {oom:?}"
    );
}
