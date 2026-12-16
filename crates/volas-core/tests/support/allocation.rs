//! Thread-local allocation accounting: input construction stays outside the measured call.
//! [`measure`] adds up every requested byte; [`measure_peak`] tracks the bytes
//! simultaneously live (frees subtract), whose maximum is the call's peak.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static FIXTURE_ALLOCATOR: Cell<Option<&'static dyn GlobalAlloc>> = const { Cell::new(None) };
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static TOTAL: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    static LAYOUT_COUNT: Cell<Option<(usize, usize, usize)>> = const { Cell::new(None) };
    static REFUSED: Cell<Option<Refusal>> = const { Cell::new(None) };
    static LIVE: Cell<(isize, isize)> = const { Cell::new((0, 0)) };
}
struct Counting;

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
        let Some(mut refusal) = target.get() else { return false; };
        if refusal.layout.is_some_and(|layout| layout != (size, align)) {
            return false;
        }
        refusal.remaining -= 1;
        let fired = refusal.remaining == 0;
        target.set((!fired).then_some(refusal));
        fired
    }).unwrap_or(false)
}
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if let Some(allocator) = FIXTURE_ALLOCATOR.try_with(Cell::get).ok().flatten() {
            return allocator.alloc(layout);
        }
        record(layout.size(), layout.align());
        if refuse(layout.size(), layout.align()) { return std::ptr::null_mut(); }
        let ptr = System.alloc(layout);
        if !ptr.is_null() { shift_live(layout.size() as isize); }
        ptr
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if let Some(allocator) = FIXTURE_ALLOCATOR.try_with(Cell::get).ok().flatten() {
            return allocator.alloc_zeroed(layout);
        }
        record(layout.size(), layout.align());
        if refuse(layout.size(), layout.align()) { return std::ptr::null_mut(); }
        let ptr = System.alloc_zeroed(layout);
        if !ptr.is_null() { shift_live(layout.size() as isize); }
        ptr
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if let Some(allocator) = FIXTURE_ALLOCATOR.try_with(Cell::get).ok().flatten() {
            return allocator.realloc(ptr, layout, size);
        }
        record(size, layout.align());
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
        if let Some(allocator) = FIXTURE_ALLOCATOR.try_with(Cell::get).ok().flatten() {
            allocator.dealloc(ptr, layout);
            return;
        }
        shift_live(-(layout.size() as isize));
        System.dealloc(ptr, layout)
    }
}
#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Mount a fixture's original measurement or fault allocator for its test thread.
#[allow(dead_code, reason = "only tests sharing a binary need a scoped allocator")]
pub fn with_allocator<T>(allocator: &'static dyn GlobalAlloc, run: impl FnOnce() -> T) -> T {
    struct Reset(Option<&'static dyn GlobalAlloc>);
    impl Drop for Reset {
        fn drop(&mut self) {
            FIXTURE_ALLOCATOR.set(self.0);
        }
    }
    let _reset = Reset(FIXTURE_ALLOCATOR.replace(Some(allocator)));
    run()
}

#[allow(dead_code, reason = "some fixtures only inject allocation refusals")]
pub fn measure<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    TOTAL.with(|v| v.set((0, 0)));
    ACTIVE.with(|v| v.set(true));
    let out = f();
    ACTIVE.with(|v| v.set(false));
    let (calls, bytes) = TOTAL.with(Cell::get);
    (out, calls, bytes)
}

/// Snapshot the totals at a boundary inside a measured operation.
#[allow(dead_code, reason = "only tests with an internal measurement boundary use this helper")]
pub fn measured_allocations() -> Option<(usize, usize)> {
    ACTIVE.get().then(|| TOTAL.get())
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
    refuse_nth_layout(size, align, 1, f)
}

pub fn refuse_nth_layout<T>(size: usize, align: usize, ordinal: usize, f: impl FnOnce() -> T) -> (T, bool) {
    with_refusal(Some((size, align)), ordinal, f)
}

#[allow(dead_code, reason = "only tests that sweep allocation ordinals use this helper")]
pub fn refuse_nth_allocation<T>(ordinal: usize, f: impl FnOnce() -> T) -> (T, bool) {
    with_refusal(None, ordinal, f)
}

fn with_refusal<T>(layout: Option<(usize, usize)>, ordinal: usize, f: impl FnOnce() -> T) -> (T, bool) {
    assert!(ordinal > 0);
    let refusal = Refusal { layout, remaining: ordinal };
    assert!(REFUSED.with(|target| target.replace(Some(refusal))).is_none());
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

#[allow(dead_code, reason = "only tests with a destination layout use this helper")]
pub fn measure_layout<T>(size: usize, align: usize, f: impl FnOnce() -> T) -> (T, usize, usize) {
    assert!(LAYOUT_COUNT.with(|state| state.replace(Some((size, align, 0)))).is_none());
    let out = f();
    let (_, _, calls) = LAYOUT_COUNT.with(|state| state.replace(None)).unwrap();
    (out, calls, calls * size)
}
