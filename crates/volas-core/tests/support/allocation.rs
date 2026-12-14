//! Thread-local allocation accounting: input construction stays outside the measured call.
//! [`measure`] adds up every requested byte; [`measure_peak`] tracks the bytes
//! simultaneously live (frees subtract), whose maximum is the call's peak.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static TOTAL: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    static REFUSED: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    static LIVE: Cell<(isize, isize)> = const { Cell::new((0, 0)) };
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
/// Move the live byte count by `delta` (an allocation adds, a free subtracts).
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
        let ptr = System.alloc(layout);
        if !ptr.is_null() { shift_live(layout.size() as isize); }
        ptr
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        if refuse(layout.size(), layout.align()) { return std::ptr::null_mut(); }
        let ptr = System.alloc_zeroed(layout);
        if !ptr.is_null() { shift_live(layout.size() as isize); }
        ptr
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size);
        if refuse(size, layout.align()) { return std::ptr::null_mut(); }
        let out = System.realloc(ptr, layout, size);
        // A moving realloc holds both buffers while it copies.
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

/// Run `f` and return its result with the most bytes it held live at once.
#[allow(dead_code, reason = "only tests that compare a plan with a peak use this helper")]
pub fn measure_peak<T>(f: impl FnOnce() -> T) -> (T, usize) {
    LIVE.with(|v| v.set((0, 0)));
    ACTIVE.with(|v| v.set(true));
    let out = f();
    ACTIVE.with(|v| v.set(false));
    let (_, peak) = LIVE.with(Cell::get);
    (out, peak.max(0) as usize)
}

#[allow(dead_code, reason = "only tests that inject a reservation failure use this helper")]
pub fn refuse_next_layout<T>(size: usize, align: usize, f: impl FnOnce() -> T) -> (T, bool) {
    assert!(REFUSED.with(|target| target.replace(Some((size, align)))).is_none());
    let result = f();
    let fired = REFUSED.with(|target| target.replace(None)).is_none();
    (result, fired)
}

/// Measure the net live allocator bytes when the measured operation returns.
#[allow(dead_code, reason = "only release-lifetime tests need the final balance")]
pub fn measure_retained<T>(f: impl FnOnce() -> T) -> (T, isize) {
    LIVE.with(|v| v.set((0, 0)));
    ACTIVE.with(|v| v.set(true));
    let out = f();
    ACTIVE.with(|v| v.set(false));
    let (live, _) = LIVE.with(Cell::get);
    (out, live)
}
