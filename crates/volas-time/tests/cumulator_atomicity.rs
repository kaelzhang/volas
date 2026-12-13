//! Failed open-period index reservations never publish partial cumulator state.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ptr;

use volas_core::{Column, ColumnView, DataFrame, Index, IndexKind, MemoryBudget, Tz, VolasError};
use volas_time::{Agg, AggSpec, Cumulator, TimeFrame};

thread_local! {
    static FAIL_LARGE: Cell<usize> = const { Cell::new(0) };
    static FAIL_SIZE: Cell<Option<usize>> = const { Cell::new(None) };
}

struct FailReservation;

fn should_fail(size: usize) -> bool {
    if size < 65536 || FAIL_SIZE.try_with(Cell::get).ok().flatten().is_some_and(|expected| size != expected) {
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
fn checkpoint_allocation_failure_is_returned_by_append() {
    // The raw period holds both strings, but the before-last checkpoint holds
    // only the 64 KiB first bar. Reject that checkpoint's exact reservation.
    let fine = DataFrame::new(
        vec!["label".into()],
        vec![Column::str(vec!["x".repeat(65_536), "last".into()])],
        Some(Index::new(None, IndexKind::Datetime(vec![0, 1].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let mut budget = MemoryBudget::host_default();
    let mut cum = Cumulator::new(TimeFrame::Sec1, AggSpec::new(Agg::Last, []));
    FAIL_SIZE.with(|n| n.set(Some(65_536)));
    FAIL_LARGE.with(|n| n.set(1));
    let result = cum.append(&fine, &mut budget);
    let remaining = FAIL_LARGE.with(|n| n.replace(0));
    FAIL_SIZE.with(|n| n.set(None));
    assert_eq!(remaining, 0, "the checkpoint reservation must hit the allocator");
    assert!(matches!(result, Err(VolasError::Memory(_))), "{result:?}");
    assert!(cum.forming_bar().is_none());
    assert!(cum.last(&mut budget).unwrap().is_none());
    assert_eq!(cum.frame(&mut budget).unwrap().height(), 0);

    cum.append(&fine, &mut budget).unwrap();
    assert_eq!(cum.forming_bar().unwrap().bars().unwrap().height(), 2);
    let last = cum.last(&mut budget).unwrap().unwrap();
    let ColumnView::Str(values, _) = last.column("label").unwrap().view() else {
        panic!("expected string label");
    };
    assert_eq!(values.get(0), "last");
}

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
    let mut budget = MemoryBudget::host_default();
    let mut cum = Cumulator::from_frame(&initial, TimeFrame::Day1, AggSpec::ohlcv()).unwrap();
    assert_eq!(cum.forming_bar().unwrap().bars().unwrap().height(), 8192);
    assert_eq!(cum.last(&mut budget).unwrap().unwrap().column("volume").unwrap().get_f64(0), 8192.0);
    let last_ts_before = cum.forming_bar().unwrap().last_ts().unwrap();

    let next = DataFrame::new(
        vec!["volume".into()],
        vec![Column::f64(vec![10.0])],
        Some(Index::new(None, IndexKind::Datetime(vec![base_ns + 8192 * 1_000_000_000].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();

    // Open-period volume column growth succeeds first; open-period datetime index growth fails second.
    FAIL_LARGE.with(|n| n.set(2));
    let error = cum.append(&next, &mut budget).unwrap_err();
    let remaining = FAIL_LARGE.with(|n| n.replace(0));
    assert_eq!(remaining, 0, "open-period datetime index reservation must use the allocator");
    assert!(
        matches!(error, VolasError::Memory(ref m) if m.contains("datetime index labels")),
        "{error:?}"
    );
    assert_eq!(cum.forming_bar().unwrap().bars().unwrap().height(), 8192);
    assert_eq!(cum.forming_bar().unwrap().last_ts().unwrap(), last_ts_before);
    assert_eq!(
        cum.last(&mut budget).unwrap().unwrap().column("volume").unwrap().get_f64(0),
        8192.0,
        "failed index reservation must not update the running aggregate"
    );

    // Retrying the same bar adds its volume exactly once without double-counting.
    cum.append(&next, &mut budget).unwrap();
    assert_eq!(cum.forming_bar().unwrap().bars().unwrap().height(), 8193);
    assert_eq!(cum.last(&mut budget).unwrap().unwrap().column("volume").unwrap().get_f64(0), 8202.0);
}
