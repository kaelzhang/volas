//! Standalone allocator-instrumented integration test for frame window peak memory.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ptr;

use volas_compute::window::{WindowMetric, WindowRequest};
use volas_core::{Column, DType, DataFrame, MemoryBudget, VolasError};

thread_local! {
    static LIVE: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

struct MeasureLive;

#[global_allocator]
static ALLOCATOR: MeasureLive = MeasureLive;

fn allocated(bytes: usize) {
    let _ = LIVE.try_with(|state| {
        if let Some((live, peak)) = state.get() {
            let live = live + bytes;
            state.set(Some((live, live.max(peak))));
        }
    });
}

fn freed(bytes: usize) {
    let _ = LIVE.try_with(|state| {
        if let Some((live, peak)) = state.get() {
            state.set(Some((live - bytes, peak)));
        }
    });
}

unsafe impl GlobalAlloc for MeasureLive {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forward the allocator's layout to System.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            allocated(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        freed(layout.size());
        // SAFETY: ptr was allocated by System with this layout.
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // Count concurrent old and new blocks for a moving reallocation.
        let Ok(replacement) = Layout::from_size_align(size, layout.align()) else {
            return ptr::null_mut();
        };
        // SAFETY: the new layout carries the original alignment.
        let next = unsafe { self.alloc(replacement) };
        if !next.is_null() {
            // SAFETY: the blocks are disjoint and the copy fits both layouts.
            unsafe {
                ptr::copy_nonoverlapping(ptr, next, layout.size().min(size));
                self.dealloc(ptr, layout);
            }
        }
        next
    }
}

fn measure<T>(work: impl FnOnce() -> T) -> (T, u128) {
    LIVE.with(|state| assert!(state.replace(Some((0, 0))).is_none()));
    let value = work();
    let (_, peak) = LIVE.with(|state| state.replace(None)).unwrap();
    (value, peak as u128)
}

fn check_values(actual: &Column, expected: &[f64]) {
    assert_eq!(actual.dtype(), DType::F64);
    assert_eq!(actual.len(), expected.len());
    let actual = (0..actual.len()).map(|i| {
        if actual.is_valid(i) { actual.get_f64(i) } else { f64::NAN }
    });
    for (row, (got, &want)) in actual.zip(expected).enumerate() {
        assert!(
            got.is_nan() && want.is_nan() || got.to_bits() == want.to_bits(),
            "row {row}: {got} vs {want}",
        );
    }
}

#[test]
fn frame_layout_peak_respects_admitted_memory_budget() {
    let frame = DataFrame::new(
        vec!["narrow".into(), "wide".into(), "int".into()],
        vec![
            Column::i32(vec![1, 2, 3, 4]),
            Column::f64(vec![1.0, f64::NAN, -3.0, 0.0]),
            Column::i64(vec![1, 2, 3, 4]),
        ],
        None,
    ).unwrap();
    let request = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(5)),
        min_periods: volas_compute::ObsCount(1),
        center: true,
        metric: WindowMetric::Mean,
        options: volas_core::ReductionOptions::default(),
    };
    let run = |cap| {
        let (budget_h, mut budget) = volas_core::test_support::capped_budget(cap);
        let result = request.run_frame(&frame, &mut budget);
        if result.is_err() {
            assert_eq!(budget_h.committed(), 0);
        }
        result
    };
    let mut low = 0;
    let mut high = 1 << 20;
    while low < high {
        let mid = low + (high - low) / 2;
        if run(mid).is_ok() {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    assert!(matches!(run(high - 1), Err(VolasError::Memory(_))));
    let (output, measured) = measure(|| run(high));
    let output = output.unwrap();
    assert!(measured <= u128::from(high) + 512, "measured {measured} > high {high} + 512");
    for (original, column) in frame.columns().iter().zip(output.columns()) {
        let standalone = request.run(original, None, &mut MemoryBudget::unbounded()).unwrap();
        assert!((0..frame.height()).all(|i| column.is_valid(i) == standalone.is_valid(i)));
        let expected = (0..frame.height()).map(|i| {
            if standalone.is_valid(i) { standalone.get_f64(i) } else { f64::NAN }
        }).collect::<Vec<_>>();
        check_values(column, &expected);
    }

    let invalid = DataFrame::new(
        vec!["first".into(), "invalid".into()],
        vec![Column::i32(vec![2]), Column::i64(vec![1 << 54])],
        None,
    ).unwrap();
    let (budget_h, mut budget) = volas_core::test_support::tracked_budget();
    let _resident = {
        let mut scope = budget.scope();
        let mut sink = scope.sink("resident data");
        let reservation = sink.reserve(1, 8).unwrap();
        drop(sink);
        scope.commit();
        reservation
    };
    assert!(matches!(request.run_frame(&invalid, &mut budget), Err(VolasError::PrecisionLoss(_))));
    assert_eq!(budget_h.committed(), 8);
    assert_eq!(invalid.columns()[1].as_i64().unwrap(), &[1 << 54]);
}
