//! Exact single-capacity allocation regression test for live lead history joins.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use volas_core::{Column, DataFrame};
use volas_directive::live::{History, LiveFrame, Reach};
use volas_directive::parse;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    static LARGEST: Cell<usize> = const { Cell::new(0) };
}

struct TrackingAlloc;

fn on_alloc(size: usize) {
    if COUNTING.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCS.try_with(|c| {
            let (calls, bytes) = c.get();
            c.set((calls + 1, bytes + size));
        });
        let _ = LARGEST.try_with(|m| m.set(m.get().max(size)));
    }
}

unsafe impl GlobalAlloc for TrackingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        on_alloc(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        on_alloc(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        on_alloc(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: TrackingAlloc = TrackingAlloc;

struct Disarm;
impl Drop for Disarm {
    fn drop(&mut self) {
        COUNTING.with(|c| c.set(false));
    }
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize, usize) {
    let _guard = Disarm;
    ALLOCS.with(|c| c.set((0, 0)));
    LARGEST.with(|m| m.set(0));
    COUNTING.with(|c| c.set(true));
    let out = f();
    COUNTING.with(|c| c.set(false));
    let (calls, bytes) = ALLOCS.with(Cell::get);
    let largest = LARGEST.with(Cell::get);
    (out, calls, bytes, largest)
}

#[test]
fn lead_history_join_allocates_exact_single_capacity() {
    let n = 4096usize;
    let reach = Reach {
        lookback: n,
        resume: 0,
        continuation: n + 1,
        history: History::Window,
    };
    let mut base = LiveFrame::new(
        DataFrame::new(
            vec!["x".into(), "ma".into()],
            vec![
                Column::f64((0..2 * n + 2).map(|i| i as f64).collect()),
                Column::f64(vec![0.0; 2 * n + 2]),
            ],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    role_fixtures::publish_fixture(&mut base, "ma", (*parse("x").unwrap()).clone(), reach)
        .unwrap();

    // First slice creates a shared lead of n + 1 rows; second slice joins n older rows + 1 own row.
    let sub1 = base.slice_rows(n + 1, 2 * n + 2, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(sub1.lead_rows(), n + 1);

    let exact_bytes = (n + 1) * std::mem::size_of::<f64>();
    let (sub2, _, _, largest) = measure_allocs(|| sub1.slice_rows(1, 2, &mut volas_core::MemoryBudget::host_default()));
    let sub2 = sub2.unwrap();
    assert_eq!(sub2.lead_rows(), n + 1);
    assert!(
        largest <= exact_bytes + 64,
        "lead_before join must allocate exact 1x ({exact_bytes} B), not doubled (largest={largest})"
    );

    // LiveFrame::led must also allocate exact 1x when joining lead + visible rows.
    let vis = sub1.slice_rows(0, 1, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let exact_led = (n + 1 + 1) * std::mem::size_of::<f64>();
    let (joined, _, _, largest_led) = measure_allocs(|| sub1.led_in(&vis, n + 1, &mut volas_core::MemoryBudget::host_default()));
    let joined = joined.unwrap();
    assert_eq!(joined.height(), n + 2);
    assert!(
        largest_led <= exact_led + 64,
        "led join must allocate exact 1x ({exact_led} B), not doubled (largest={largest_led})"
    );
}

#[path = "support/checkpoints.rs"]
mod role_fixtures;
