//! Test-only counters for continuation work.

use std::cell::Cell;

thread_local! {
    static F64_INPUT_ROWS: Cell<Option<usize>> = const { Cell::new(None) };
    static RETAINED_RING_READS: Cell<Option<usize>> = const { Cell::new(None) };
    static MAVP_SOURCE_READS: Cell<Option<usize>> = const { Cell::new(None) };
    static UNSELECTED_MAVP: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

/// Charge one advance for a period other than the current selector.
pub(super) fn count_unselected_mavp_work() {
    UNSELECTED_MAVP.with(|work| {
        if let Some((used, limit)) = work.get() {
            let used = used + 1;
            assert!(used <= limit, "{used} unselected MAVP advances exceed budget {limit}");
            work.set(Some((used, limit)));
        }
    });
}

/// Measure advances of periods other than the current selector.
pub fn measure_unselected_mavp_work<T>(limit: usize, f: impl FnOnce() -> T) -> (T, usize) {
    struct Reset(Option<(usize, usize)>);
    impl Drop for Reset {
        fn drop(&mut self) {
            UNSELECTED_MAVP.set(self.0);
        }
    }
    let _reset = Reset(UNSELECTED_MAVP.replace(Some((0, limit))));
    let result = f();
    (result, UNSELECTED_MAVP.get().unwrap().0)
}


pub(super) fn count_mavp_source_read() {
    MAVP_SOURCE_READS.with(|reads| {
        if let Some(count) = reads.get() {
            reads.set(Some(count + 1));
        }
    });
}

/// Count all covered MAVP source reads performed within this operation.
pub fn measure_mavp_source_reads<T>(f: impl FnOnce() -> T) -> (T, usize) {
    struct Reset(Option<usize>);
    impl Drop for Reset {
        fn drop(&mut self) {
            MAVP_SOURCE_READS.set(self.0);
        }
    }
    let _reset = Reset(MAVP_SOURCE_READS.replace(Some(0)));
    let result = f();
    (result, MAVP_SOURCE_READS.get().unwrap())
}


pub(super) fn count_retained_ring_read() {
    RETAINED_RING_READS.with(|reads| {
        if let Some(count) = reads.get() {
            reads.set(Some(count + 1));
        }
    });
}

/// Count retained input rows read while advancing an owned or borrowed ring.
pub fn measure_retained_ring_reads<T>(f: impl FnOnce() -> T) -> (T, usize) {
    struct Reset(Option<usize>);
    impl Drop for Reset {
        fn drop(&mut self) {
            RETAINED_RING_READS.set(self.0);
        }
    }
    let _reset = Reset(RETAINED_RING_READS.replace(Some(0)));
    let result = f();
    (result, RETAINED_RING_READS.get().unwrap())
}

pub(crate) fn count_f64_input_row() {
    if let Some(rows) = F64_INPUT_ROWS.get() {
        F64_INPUT_ROWS.set(Some(rows + 1));
    }
}

/// Count physical Int64 rows visited during precision admission.
pub fn measure_f64_input_rows<T>(f: impl FnOnce() -> T) -> (T, usize) {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            F64_INPUT_ROWS.set(self.0);
        }
    }
    let _restore = Restore(F64_INPUT_ROWS.replace(Some(0)));
    let result = f();
    (result, F64_INPUT_ROWS.get().unwrap())
}
