use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use volas_numeric::SpillBudget;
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
        // SAFETY: forwards the caller's layout unchanged to System.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: pointer was allocated by System with this layout.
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
fn reservation_covers_promotion_and_reset_without_allocating() {
    let capacity = SlidingWideSum::max_storage(2).unwrap();
    let budget = SpillBudget::new(u128::MAX);
    let mut ring = SlidingWideSum::try_new(2, capacity, &budget).unwrap();
    assert_eq!(ring.storage_bytes(), capacity);
    ring.try_push(Wide::of(3.0)).unwrap();
    ring.try_push(Wide::of(-0.0)).unwrap();
    let high = Wide::new(1.0, 4000);
    let tiny = Wide::new(1.0, -4000);
    let count = allocations(|| {
        ring.try_push(high).unwrap();
        assert_eq!(ring.total(), high);
        ring.try_push(-high).unwrap();
        assert_eq!(ring.total().value().to_bits(), 0);
        ring.reset();
        assert!(ring.is_empty());
        ring.try_push(high).unwrap();
        ring.try_push(-tiny).unwrap();
        assert_eq!(ring.total(), high);
        ring.try_push(tiny).unwrap();
        assert_eq!(ring.total().value().to_bits(), 0);
    });
    assert_eq!(count, 0, "the admitted arena must cover promotion and reset");
    assert_eq!(ring.storage_bytes(), capacity);
}
