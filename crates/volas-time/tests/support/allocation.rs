//! Thread-local allocation accounting: input construction stays outside the measured call.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static TOTAL: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    static NET_LIVE: Cell<isize> = const { Cell::new(0) };
}
struct Counting;
fn record_alloc(bytes: usize) {
    if ACTIVE.try_with(Cell::get).unwrap_or(false) {
        TOTAL.with(|v| {
            let (calls, size) = v.get();
            v.set((calls + 1, size + bytes));
        });
        NET_LIVE.with(|v| v.set(v.get().saturating_add(bytes as isize)));
    }
}
fn record_dealloc(bytes: usize) {
    if ACTIVE.try_with(Cell::get).unwrap_or(false) {
        NET_LIVE.with(|v| v.set(v.get().saturating_sub(bytes as isize)));
    }
}
fn record_realloc(old_bytes: usize, new_bytes: usize) {
    if ACTIVE.try_with(Cell::get).unwrap_or(false) {
        TOTAL.with(|v| {
            let (calls, size) = v.get();
            v.set((calls + 1, size + new_bytes));
        });
        NET_LIVE.with(|v| {
            v.set(
                v.get()
                    .saturating_sub(old_bytes as isize)
                    .saturating_add(new_bytes as isize),
            );
        });
    }
}
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        System.alloc(layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record_realloc(layout.size(), size);
        System.realloc(ptr, layout, size)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record_dealloc(layout.size());
        System.dealloc(ptr, layout)
    }
}
#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[allow(dead_code)]
pub fn measure<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    TOTAL.with(|v| v.set((0, 0)));
    NET_LIVE.with(|v| v.set(0));
    ACTIVE.with(|v| v.set(true));
    let out = f();
    ACTIVE.with(|v| v.set(false));
    let (calls, bytes) = TOTAL.with(Cell::get);
    (out, calls, bytes)
}

/// Measure net live heap bytes (`alloc - dealloc`, clamped at 0) allocated on
/// the current thread during `f` and still live when `f` returns.
#[allow(dead_code)]
pub fn measure_net_live<T>(f: impl FnOnce() -> T) -> (T, u128) {
    TOTAL.with(|v| v.set((0, 0)));
    NET_LIVE.with(|v| v.set(0));
    ACTIVE.with(|v| v.set(true));
    let out = f();
    ACTIVE.with(|v| v.set(false));
    let net = NET_LIVE.with(Cell::get).max(0) as u128;
    (out, net)
}
