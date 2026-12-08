//! Test-only work counters for amortized recovery and rolling statistics.

use std::cell::Cell;
use std::thread::LocalKey;

thread_local! {
    static RECOVERY: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    static STATISTIC: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    static WINDOW_LAYOUT: Cell<Option<[usize; 3]>> = const { Cell::new(None) };
}

#[inline]
fn charge(counter: &'static LocalKey<Cell<Option<(usize, usize)>>>, visits: usize) {
    counter.with(|work| {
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

fn measure<T>(
    counter: &'static LocalKey<Cell<Option<(usize, usize)>>>,
    limit: usize,
    f: impl FnOnce() -> T,
) -> (T, usize) {
    counter.set(Some((0, limit)));
    struct Reset(&'static LocalKey<Cell<Option<(usize, usize)>>>);
    impl Drop for Reset {
        fn drop(&mut self) {
            self.0.set(None);
        }
    }
    let _reset = Reset(counter);
    let out = f();
    let (used, _) = counter.replace(None).unwrap();
    (out, used)
}

/// Charge actual window elements scanned, rebuilt, or combined by recovery paths.
#[inline]
pub fn count_work(visits: usize) {
    charge(&RECOVERY, visits);
}

/// Run the recovery under a strict operation budget.
pub fn measure_work<T>(limit: usize, f: impl FnOnce() -> T) -> (T, usize) {
    measure(&RECOVERY, limit, f)
}

/// Charge rows or expansion-word operations in rolling statistics.
#[inline]
pub fn count_statistic_work(visits: usize) {
    charge(&STATISTIC, visits);
}

/// Run a rolling statistic under a strict operation budget.
pub fn measure_statistic_work<T>(limit: usize, f: impl FnOnce() -> T) -> (T, usize) {
    measure(&STATISTIC, limit, f)
}

/// Record layout classifications and the rows visited by domain and span checks.
pub fn count_window_layout_work(layouts: usize, domain_rows: usize, span_rows: usize) {
    WINDOW_LAYOUT.with(|count| {
        if let Some([classified, checked, scanned]) = count.get() {
            count.set(Some([classified + layouts, checked + domain_rows, scanned + span_rows]));
        }
    });
}

/// Measure completed window layout classifications, domain checks and span scans.
pub fn measure_window_layout_work<T>(f: impl FnOnce() -> T) -> (T, [usize; 3]) {
    struct Restore(Option<[usize; 3]>);
    impl Drop for Restore {
        fn drop(&mut self) {
            WINDOW_LAYOUT.set(self.0);
        }
    }
    let _restore = Restore(WINDOW_LAYOUT.replace(Some([0; 3])));
    let output = f();
    (output, WINDOW_LAYOUT.get().unwrap())
}
