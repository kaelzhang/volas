use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use volas_numeric::wide::Wide;
use volas_numeric::window::SlidingWideSum;

thread_local! {
    static ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) };
}

struct CountingAllocator;

// SAFETY: the wrapper forwards each allocation and layout to System unchanged.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|count| count.set(count.get().map(|n| n + 1)));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn allocations(run: impl FnOnce()) -> usize {
    ALLOCATIONS.set(Some(0));
    run();
    ALLOCATIONS.replace(None).unwrap()
}

#[test]
fn reservation_covers_promotion_again_after_an_undo() {
    let mut ring = SlidingWideSum::try_new(2, SlidingWideSum::max_storage(2).unwrap()).unwrap();
    ring.push_f64(3.0);
    ring.push_f64(-0.0);
    let extreme = Wide::new(1.0, 4000);
    let count = allocations(|| {
        for _ in 0..2 {
            let undo = ring.push_with_undo(extreme).unwrap();
            assert_eq!(ring.total(), extreme);
            ring.undo(undo);
            assert_eq!(ring.total(), Wide::of(3.0));
        }
    });
    assert_eq!(count, 0, "the admitted arena must cover promotion and undo");
}


#[test]
fn a_reserved_sparse_trial_after_reset_restores_without_allocating() {
    let capacity = SlidingWideSum::max_storage(2).unwrap();
    let mut ring = SlidingWideSum::try_new(2, capacity).unwrap();
    assert_eq!(ring.storage_bytes(), capacity);
    let high = Wide::new(1.0, 2048);
    let tiny = Wide::new(1.0, -2048);
    ring.push(high);
    ring.push(-tiny);
    let count = allocations(|| {
        let mut reset = ring.reset_record();
        let mut row = ring.push_with_undo(-high).unwrap();
        ring.swap_advance(&mut row);
        assert!(ring.is_empty());
        ring.swap_reset(&mut reset);
        assert_eq!(ring.total(), high);
        let mut row = ring.push_with_undo(tiny).unwrap();
        assert_eq!(ring.total().value().to_bits(), 0);
        ring.swap_advance(&mut row);
        assert_eq!(ring.total(), high);
        ring.swap_advance(&mut row);
        assert_eq!(ring.total().value().to_bits(), 0);
    });
    assert_eq!(count, 0);
    assert_eq!(ring.storage_bytes(), capacity);
}
