//! Test-only work counter for proving O(n) amortized range recovery (no timing).

use std::cell::Cell;

thread_local! {
    static WORK: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

/// Charge actual window elements scanned, rebuilt, or combined by recovery paths.
/// Panics immediately on overrun so a quadratic or O(n*W) path fails fast.
#[inline]
pub fn count_work(visits: usize) {
    WORK.with(|work| {
        if let Some((used, limit)) = work.get() {
            let used = used + visits;
            assert!(
                used <= limit,
                "{used} recovery operations exceed linear budget {limit}"
            );
            work.set(Some((used, limit)));
        }
    });
}

/// Run `f` under a strict recovery operation budget `limit` and return `(out, used)`.
pub fn measure_work<T>(limit: usize, f: impl FnOnce() -> T) -> (T, usize) {
    WORK.set(Some((0, limit)));
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            WORK.set(None);
        }
    }
    let _reset = Reset;
    let out = f();
    let (used, _) = WORK.replace(None).unwrap();
    (out, used)
}
