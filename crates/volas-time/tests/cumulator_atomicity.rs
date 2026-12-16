//! Failed open-period index reservations never publish partial cumulator state.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ptr;

use volas_core::{Column, ColumnView, DataFrame, Index, IndexKind, MemoryBudget, Tz, VolasError};
use volas_time::{Agg, AggSpec, Cumulator, TimeFrame};

thread_local! {
    static FAIL_CENSUS: Cell<bool> = const { Cell::new(false) };
    static FAIL_LARGE: Cell<usize> = const { Cell::new(0) };
    static FAIL_SIZE: Cell<Option<usize>> = const { Cell::new(None) };
}

struct FailReservation;

fn should_fail(size: usize) -> bool {
    if FAIL_CENSUS.try_with(|armed| armed.replace(false)).unwrap_or(false) {
        return true;
    }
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

    let committed = budget.committed();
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
    assert_eq!(budget.committed(), committed);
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

#[test]
fn unknown_rename_sources_leave_the_established_aggregator_unchanged() {
    use std::collections::HashMap;
    use volas_time::FormingBar;

    let input = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![2.0, 1.0])],
        Some(Index::new(None, IndexKind::Datetime(vec![0, 1].into(), Tz::Utc)).unwrap()),
    ).unwrap();
    let mut spec = AggSpec::ohlcv();
    spec.set("close", Agg::First);
    let mut budget = MemoryBudget::host_default();
    let original = FormingBar::from_bars(input.clone(), TimeFrame::Sec1, spec, &mut budget).unwrap();
    for destination in ["x", "close"] {
        let mapping = HashMap::from([("ghost".to_owned(), destination.to_owned())]);
        let mut renamed = original.renamed(&mapping, &mut budget).unwrap();
        assert_eq!(renamed.bars().unwrap().names(), &["close"]);
        assert_eq!(renamed.spec().override_names().collect::<Vec<_>>(), ["close"]);
        assert_eq!(renamed.refold(&mut budget).unwrap().columns()[0].as_f64().unwrap(), [2.0]);
    }
    let mut renamed = original.renamed(
        &HashMap::from([("close".to_owned(), "price".to_owned())]), &mut budget,
    ).unwrap();
    assert_eq!(renamed.bars().unwrap().names(), &["price"]);
    assert_eq!(renamed.refold(&mut budget).unwrap().columns()[0].as_f64().unwrap(), [2.0]);
}

#[test]
fn snapshot_restores_explicit_overrides_equal_to_the_baseline() {
    use volas_time::{cumulate, FormingBar};

    let input = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![2.0, 1.0])],
        Some(Index::new(None, IndexKind::Datetime(vec![0, 1].into(), Tz::Utc)).unwrap()),
    ).unwrap();
    let empty = input.slice_rows_in_budget(0, 0, volas_core::SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let tf = TimeFrame::Sec1;
    let mut explicit = AggSpec::ohlcv();
    explicit.set("volume", Agg::Sum);
    let snapshot = explicit.assignments();
    assert_eq!(snapshot.by_name, [("volume".to_owned(), Agg::Sum)]);
    let restored = AggSpec::from_assignments(snapshot).unwrap();
    let mut budget = MemoryBudget::host_default();
    for spec in [explicit, restored] {
        let absent_volume = |error: VolasError| {
            assert_eq!(error, VolasError::Value(
                "aggregation spec: column \"volume\" is not in the input frame".into(),
            ));
        };
        absent_volume(cumulate(&input, tf, &spec).unwrap_err());
        absent_volume(FormingBar::from_bars(input.clone(), tf, spec.clone(), &mut budget).err().unwrap());
        absent_volume(FormingBar::admit_restored_header(
            false, Some(&Tz::Utc), None, &empty, tf, &spec, false,
        ).unwrap_err());
    }
    let defaults = AggSpec::ohlcv().assignments();
    assert!(defaults.by_name.is_empty());
    let implicit = AggSpec::from_assignments(defaults).unwrap();
    assert_eq!(cumulate(&input, tf, &implicit).unwrap().columns()[0].as_f64().unwrap(), [1.0]);
    assert_eq!(FormingBar::admit_restored_header(
        false, Some(&Tz::Utc), None, &empty, tf, &implicit, false,
    ).unwrap(), None);
}

#[test]
fn count_uses_validity_for_empty_selections_and_omitted_rows() {
    use volas_core::{NanPolicy, ReductionOptions, Validity};
    use volas_time::aggregate_period;

    let samples = Column::f64_with(
        vec![0.0, f64::NAN, f64::INFINITY],
        Validity::from_valid_iter(3, [false, true, true]).unwrap(),
    ).unwrap();
    let options = ReductionOptions { nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    let result = Agg::Count.reduce(&samples, &[], options).unwrap();
    assert!(result.is_valid(0));
    assert_eq!(result.as_i64().unwrap(), [0]);
    let input = |labels: &[i64], samples: Option<Column>| {
        let mut names = vec!["close".into()];
        let mut columns = vec![Column::f64(vec![1.0; labels.len()])];
        if let Some(samples) = samples {
            names.push("samples".into());
            columns.push(samples);
        }
        DataFrame::new(
            names, columns,
            Some(Index::new(None, IndexKind::Datetime(labels.to_vec().into(), Tz::Utc)).unwrap()),
        ).unwrap()
    };
    let spec = AggSpec::new(Agg::Last, [("samples".into(), Agg::Count)]).with_reduction_options(options);
    let fine = input(&[0, 1, 2], Some(samples));
    let coarse = aggregate_period(&fine, &spec, TimeFrame::Sec1, &Tz::Utc).unwrap();
    assert_eq!(coarse.column("samples").unwrap().as_i64().unwrap(), [2]);

    let mut budget = MemoryBudget::host_default();
    let mut cum = Cumulator::new(TimeFrame::Sec1, spec);
    for row in 0..fine.height() {
        cum.append(
            &fine.slice_rows_in_budget(row, row + 1, volas_core::SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut budget,
        ).unwrap();
        let result = cum.last(&mut budget).unwrap().unwrap();
        assert_eq!(result.column("samples").unwrap().as_i64().unwrap(), [[0, 1, 2][row]]);
    }
    cum.append(&input(&[3], None), &mut budget).unwrap();
    assert!(!cum.forming_bar().unwrap().bars().unwrap().column("samples").unwrap().is_valid(3));
    assert_eq!(cum.last(&mut budget).unwrap().unwrap().column("samples").unwrap().as_i64().unwrap(), [2]);
}

#[test]
fn a_wide_resident_census_reports_allocator_refusal_without_releasing_credit() {
    const WIDTH: usize = 40;
    let seed = DataFrame::new(
        (0..WIDTH).map(|column| format!("price_{column}")).collect(),
        (0..WIDTH).map(|column| Column::i64(vec![column as i64])).collect(),
        Some(Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap()),
    ).unwrap();
    let mut budget = MemoryBudget::host_default();
    let holder = volas_time::FormingBar::from_bars(
        seed.clone(), TimeFrame::Sec1, AggSpec::new(Agg::Last, []), &mut budget,
    ).unwrap();
    let committed = budget.committed();
    FAIL_CENSUS.with(|armed| armed.set(true));
    let result = holder.retained_bytes_in_budget(&mut budget);
    let hit_allocator = FAIL_CENSUS.with(|armed| !armed.replace(false));
    assert!(hit_allocator, "the wide identity census must allocate");
    assert!(matches!(result, Err(VolasError::Memory(message)) if message.contains("frame storage identities")));
    assert!(holder.bars().unwrap().equals(&seed));
    assert_eq!(holder.last_ts(), Some(0));
    assert_eq!(holder.reservation_bytes(), committed);
    assert_eq!(budget.committed(), committed);
    assert_eq!(holder.retained_bytes_in_budget(&mut budget).unwrap(), committed);
    assert_eq!(budget.committed(), committed);
}
