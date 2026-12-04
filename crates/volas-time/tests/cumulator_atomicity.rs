//! Failed open-period index reservations never publish partial cumulator state.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ptr;

use volas_core::{Column, DataFrame, Index, IndexKind, Tz, VolasError};
use volas_time::{AggSpec, Cumulator, TimeFrame};

thread_local! {
    static FAIL_LARGE: Cell<usize> = const { Cell::new(0) };
}

struct FailReservation;

fn should_fail(size: usize) -> bool {
    if size < 65536 {
        return false;
    }
    FAIL_LARGE
        .try_with(|left| {
            let n = left.get();
            if n == 0 {
                return false;
            }
            left.set(n - 1);
            n == 1
        })
        .unwrap_or(false)
}

unsafe impl GlobalAlloc for FailReservation {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if should_fail(layout.size()) {
            ptr::null_mut()
        } else {
            System.alloc(layout)
        }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if should_fail(size) {
            ptr::null_mut()
        } else {
            System.realloc(ptr, layout, size)
        }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
    }
}

#[global_allocator]
static ALLOCATOR: FailReservation = FailReservation;

#[test]
fn open_period_index_reservation_failure_does_not_mutate_aggregate_or_double_count() {
    let base_ns = 1_577_836_800_000_000_000i64; // 2020-01-01T00:00:00Z
    let stamps: Vec<i64> = (0..8192i64).map(|i| base_ns + i * 1_000_000_000).collect();
    let initial = DataFrame::new(
        vec!["volume".into()],
        vec![Column::f64(vec![1.0; 8192])],
        Some(Index::new(None, IndexKind::Datetime(stamps.into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let mut cum = Cumulator::from_frame(&initial, TimeFrame::Day1, AggSpec::ohlcv()).unwrap();
    assert_eq!(cum.open_period().unwrap().bars().height(), 8192);
    assert_eq!(cum.last().unwrap().unwrap().column("volume").unwrap().get_f64(0), 8192.0);
    let last_ts_before = cum.open_period().unwrap().last_ts();

    let next = DataFrame::new(
        vec!["volume".into()],
        vec![Column::f64(vec![10.0])],
        Some(Index::new(None, IndexKind::Datetime(vec![base_ns + 8192 * 1_000_000_000].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();

    // Open-period volume column growth succeeds first; open-period datetime index growth fails second.
    FAIL_LARGE.with(|n| n.set(2));
    let error = cum.append(&next).unwrap_err();
    let remaining = FAIL_LARGE.with(|n| n.replace(0));
    assert_eq!(remaining, 0, "open-period datetime index reservation must use the allocator");
    assert!(
        matches!(error, VolasError::Memory(ref m) if m.contains("datetime index labels")),
        "{error:?}"
    );
    assert_eq!(cum.open_period().unwrap().bars().height(), 8192);
    assert_eq!(cum.open_period().unwrap().last_ts(), last_ts_before);
    assert_eq!(
        cum.last().unwrap().unwrap().column("volume").unwrap().get_f64(0),
        8192.0,
        "failed index reservation must not update the running aggregate"
    );

    // Retrying the same bar adds its volume exactly once without double-counting.
    cum.append(&next).unwrap();
    assert_eq!(cum.open_period().unwrap().bars().height(), 8193);
    assert_eq!(cum.last().unwrap().unwrap().column("volume").unwrap().get_f64(0), 8202.0);
}
