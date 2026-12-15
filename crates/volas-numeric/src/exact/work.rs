//! Test-only work counters for amortized recovery and rolling statistics.

use std::cell::Cell;
use std::thread::LocalKey;

thread_local! {
    static RECOVERY: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    static STATISTIC: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    static PROJECTION_READS: Cell<Option<usize>> = const { Cell::new(None) };
    static UNSELECTED_MAVP: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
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

/// Count actual MAVP advances for periods other than the current selector.
pub fn count_unselected_mavp_work() {
    charge(&UNSELECTED_MAVP, 1);
}

/// Measure the work spent advancing MAVP periods other than the current selector.
pub fn measure_unselected_mavp_work<T>(limit: usize, f: impl FnOnce() -> T) -> (T, usize) {
    measure(&UNSELECTED_MAVP, limit, f)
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

/// Charge scalar reads in finite-composition projection loops.
#[inline]
pub fn count_projection_reads(reads: usize) {
    PROJECTION_READS.with(|work| {
        if let Some(used) = work.get() {
            work.set(Some(used + reads));
        }
    });
}

/// Measure scalar reads performed by finite-composition projections during `f`.
pub fn measure_projection_reads<T>(f: impl FnOnce() -> T) -> (T, usize) {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PROJECTION_READS.set(self.0);
        }
    }
    let _restore = Restore(PROJECTION_READS.replace(Some(0)));
    let out = f();
    (out, PROJECTION_READS.get().unwrap())
}
