//! Thread-local allocation accounting, fault injection, and shared budget fixtures for tests.
//!
//! Downstream crates enabling `volas-core/test-support` should install
//! [`CountingAllocator`] as their test binary's `#[global_allocator]`:
//! ```ignore
//! #[global_allocator]
//! static ALLOCATOR: volas_core::test_support::CountingAllocator =
//!     volas_core::test_support::CountingAllocator;
//! ```

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static TOTAL: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    static LAYOUT_COUNT: Cell<Option<(usize, usize, usize)>> = const { Cell::new(None) };
    static REFUSED: Cell<Option<Refusal>> = const { Cell::new(None) };
    static LIVE: Cell<(isize, isize)> = const { Cell::new((0, 0)) };
}

/// Global allocator wrapper providing thread-local byte counting, peak tracking,
/// and deterministic allocation refusal injection on top of the single `System` backend.
pub struct CountingAllocator;

#[derive(Clone, Copy)]
struct Refusal {
    layout: Option<(usize, usize)>,
    remaining: usize,
}

fn record(bytes: usize, align: usize) {
    let _ = LAYOUT_COUNT.try_with(|state| {
        if let Some((wanted_bytes, wanted_align, count)) = state.get() {
            if (bytes, align) == (wanted_bytes, wanted_align) {
                state.set(Some((bytes, align, count + 1)));
            }
        }
    });
    if ACTIVE.try_with(Cell::get).unwrap_or(false) {
        TOTAL.with(|v| {
            let (calls, size) = v.get();
            v.set((calls + 1, size + bytes));
        });
    }
}

fn shift_live(delta: isize) {
    if ACTIVE.try_with(Cell::get).unwrap_or(false) {
        LIVE.with(|v| {
            let (live, peak) = v.get();
            let live = live + delta;
            v.set((live, peak.max(live)));
        });
    }
}

fn refuse(size: usize, align: usize) -> bool {
    REFUSED
        .try_with(|target| {
            let Some(mut refusal) = target.get() else {
                return false;
            };
            if refusal.layout.is_some_and(|layout| layout != (size, align)) {
                return false;
            }
            refusal.remaining -= 1;
            let fired = refusal.remaining == 0;
            target.set((!fired).then_some(refusal));
            fired
        })
        .unwrap_or(false)
}

// SAFETY: Delegates directly to `System` with unchanged layouts and pointers.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size(), layout.align());
        if refuse(layout.size(), layout.align()) {
            return std::ptr::null_mut();
        }
        let ptr = System.alloc(layout);
        if !ptr.is_null() {
            shift_live(layout.size() as isize);
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size(), layout.align());
        if refuse(layout.size(), layout.align()) {
            return std::ptr::null_mut();
        }
        let ptr = System.alloc_zeroed(layout);
        if !ptr.is_null() {
            shift_live(layout.size() as isize);
        }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size, layout.align());
        if refuse(size, layout.align()) {
            return std::ptr::null_mut();
        }
        let out = System.realloc(ptr, layout, size);
        if !out.is_null() {
            shift_live(size as isize);
            shift_live(-(layout.size() as isize));
        }
        out
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        shift_live(-(layout.size() as isize));
        System.dealloc(ptr, layout)
    }
}

/// Measure `(result, alloc_calls, total_requested_bytes)` for `f`.
pub fn measure<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    TOTAL.with(|v| v.set((0, 0)));
    ACTIVE.with(|v| v.set(true));
    let out = f();
    ACTIVE.with(|v| v.set(false));
    let (calls, bytes) = TOTAL.with(Cell::get);
    (out, calls, bytes)
}

/// Snapshot the totals at a boundary inside a measured operation.
pub fn measured_allocations() -> Option<(usize, usize)> {
    ACTIVE.get().then(|| TOTAL.get())
}

/// Run `f` and return its result with the most bytes it held live at once.
pub fn measure_peak<T>(f: impl FnOnce() -> T) -> (T, usize) {
    LIVE.with(|v| v.set((0, 0)));
    ACTIVE.with(|v| v.set(true));
    let out = f();
    ACTIVE.with(|v| v.set(false));
    let (_, peak) = LIVE.with(Cell::get);
    (out, peak.max(0) as usize)
}

/// Inject an allocation refusal on the next allocation matching `(size, align)`.
pub fn refuse_next_layout<T>(size: usize, align: usize, f: impl FnOnce() -> T) -> (T, bool) {
    refuse_nth_layout(size, align, 1, f)
}

/// Inject an allocation refusal on the `ordinal`-th allocation matching `(size, align)`.
pub fn refuse_nth_layout<T>(
    size: usize,
    align: usize,
    ordinal: usize,
    f: impl FnOnce() -> T,
) -> (T, bool) {
    with_refusal(Some((size, align)), ordinal, f)
}

/// Inject an allocation refusal on the `ordinal`-th allocation of any layout.
pub fn refuse_nth_allocation<T>(ordinal: usize, f: impl FnOnce() -> T) -> (T, bool) {
    with_refusal(None, ordinal, f)
}

fn with_refusal<T>(
    layout: Option<(usize, usize)>,
    ordinal: usize,
    f: impl FnOnce() -> T,
) -> (T, bool) {
    assert!(ordinal > 0);
    let refusal = Refusal {
        layout,
        remaining: ordinal,
    };
    assert!(REFUSED.with(|target| target.replace(Some(refusal))).is_none());
    let result = f();
    let fired = REFUSED.with(|target| target.replace(None)).is_none();
    (result, fired)
}

/// Measure the net live allocator bytes when the measured operation returns.
pub fn measure_retained<T>(f: impl FnOnce() -> T) -> (T, isize) {
    LIVE.with(|v| v.set((0, 0)));
    ACTIVE.with(|v| v.set(true));
    let out = f();
    ACTIVE.with(|v| v.set(false));
    let (live, _) = LIVE.with(Cell::get);
    (out, live)
}

/// Count allocations matching `(size, align)` during `f`.
pub fn measure_layout<T>(size: usize, align: usize, f: impl FnOnce() -> T) -> (T, usize, usize) {
    assert!(LAYOUT_COUNT
        .with(|state| state.replace(Some((size, align, 0))))
        .is_none());
    let out = f();
    let (_, _, calls) = LAYOUT_COUNT.with(|state| state.replace(None)).unwrap();
    (out, calls, calls * size)
}

/// Create an AR7 host-bounded tracked [`crate::budget::MemoryBudget`].
pub fn ar7_tracked_budget() -> crate::budget::MemoryBudget {
    crate::budget::MemoryBudget::tracked()
}

/// Create an AR7 explicitly capped [`crate::budget::MemoryBudget`] with the default quantum.
pub fn ar7_capped_budget(max_bytes: u64) -> crate::budget::MemoryBudget {
    crate::budget::MemoryBudget::with_cap(max_bytes)
}

/// Create an AR7 explicitly capped [`crate::budget::MemoryBudget`] with a custom positive quantum.
pub fn ar7_capped_budget_with_quantum(
    max_bytes: u64,
    quantum_bytes: u64,
) -> crate::budget::MemoryBudget {
    crate::budget::MemoryBudget::with_cap_and_quantum(max_bytes, quantum_bytes)
}

/// Assert that all reserved bytes on an AR7 [`crate::budget::MemoryBudget`] have been
/// reclaimed (`reserved_bytes == 0`) and that its recorded peak reached at least `min_peak`.
pub fn assert_ar7_reclaimed(budget: &crate::budget::MemoryBudget, min_peak: u64) {
    let report = budget.report();
    assert_eq!(
        report.reserved_bytes, 0,
        "expected all AR7 reserved bytes to be reclaimed, still live: {}",
        report.reserved_bytes
    );
    assert!(
        report.peak_reserved_bytes >= min_peak,
        "expected AR7 peak reserved bytes >= {min_peak}, observed {}",
        report.peak_reserved_bytes
    );
}

/// Assert that an AR7 [`crate::budget::MemoryBudget`] satisfies `reserved <= peak <= limit`.
pub fn assert_ar7_cap_bounded(budget: &crate::budget::MemoryBudget) {
    let report = budget.report();
    assert!(
        report.reserved_bytes <= report.peak_reserved_bytes,
        "AR7 invariant violated: reserved ({}) > peak ({})",
        report.reserved_bytes,
        report.peak_reserved_bytes
    );
    assert!(
        u128::from(report.peak_reserved_bytes) <= report.limit_bytes,
        "AR7 invariant violated: peak ({}) > limit ({})",
        report.peak_reserved_bytes,
        report.limit_bytes
    );
}
