//! Thread-local allocation accounting: input construction stays outside the measured call.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static TOTAL: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    static REFUSED: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}
struct Counting;
fn record(bytes: usize) {
    if ACTIVE.try_with(Cell::get).unwrap_or(false) {
        TOTAL.with(|v| {
            let (calls, size) = v.get();
            v.set((calls + 1, size + bytes));
        });
    }
}
fn refuse(size: usize, align: usize) -> bool {
    REFUSED.try_with(|target| {
        if target.get() == Some((size, align)) {
            target.set(None);
            true
        } else {
            false
        }
    }).unwrap_or(false)
}
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        if refuse(layout.size(), layout.align()) { return std::ptr::null_mut(); }
        System.alloc(layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        if refuse(layout.size(), layout.align()) { return std::ptr::null_mut(); }
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size);
        if refuse(size, layout.align()) { return std::ptr::null_mut(); }
        System.realloc(ptr, layout, size)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}
#[global_allocator]
static ALLOCATOR: Counting = Counting;

pub fn measure<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    TOTAL.with(|v| v.set((0, 0)));
    ACTIVE.with(|v| v.set(true));
    let out = f();
    ACTIVE.with(|v| v.set(false));
    let (calls, bytes) = TOTAL.with(Cell::get);
    (out, calls, bytes)
}

#[allow(dead_code, reason = "only tests that inject a reservation failure use this helper")]
pub fn refuse_next_layout<T>(size: usize, align: usize, f: impl FnOnce() -> T) -> (T, bool) {
    assert!(REFUSED.with(|target| target.replace(Some((size, align)))).is_none());
    let result = f();
    let fired = REFUSED.with(|target| target.replace(None)).is_none();
    (result, fired)
}
