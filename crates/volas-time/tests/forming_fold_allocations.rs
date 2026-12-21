//! Allocation bounds and reservation-failure atomicity for `FormingBar` folds.

mod support;

#[global_allocator]
static ALLOCATOR: volas_core::test_support::CountingAllocator =
    volas_core::test_support::CountingAllocator;

use volas_core::budget::MemoryBudget;
use volas_core::test_support::measure as measure_allocs;
use volas_core::{Column, DataFrame, Index, IndexKind, Tz, VolasError};
use volas_time::{CombineOp, AggSpec, FoldOutcome, FormingBar, TimeFrame};

const SEC: i64 = 1_000_000_000;

fn float_bar(ts: i64, value: f64) -> DataFrame {
    DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![value])],
        Some(Index::new(None, IndexKind::Datetime(vec![ts].into(), Tz::Utc)).unwrap()),
    )
    .unwrap()
}

fn str_bar(ts: i64, value: &str) -> DataFrame {
    DataFrame::new(
        vec!["text".into()],
        vec![Column::str(vec![value.into()])],
        Some(Index::new(None, IndexKind::Datetime(vec![ts].into(), Tz::Utc)).unwrap()),
    )
    .unwrap()
}

#[test]
fn warm_float_resend_allocation_is_independent_of_the_retained_prefix() {
    let measure = |rows: usize| {
        let seed = DataFrame::new(
            vec!["x".into()], vec![Column::f64(vec![1.0; rows])],
            Some(Index::new(None, IndexKind::Datetime(
                (0..rows as i64).map(|i| i * SEC).collect::<Vec<_>>().into(), Tz::Utc,
            )).unwrap()),
        ).unwrap();
        let mut budget = MemoryBudget::tracked();
        let mut forming = FormingBar::from_bars(
            seed, TimeFrame::Day1, AggSpec::new(CombineOp::Sum, []), &mut budget,
        ).unwrap();
        let ts = (rows as i64 - 1) * SEC;
        forming.fold_bar(&float_bar(ts, 2.0), 0, &mut budget).unwrap();
        let resend = float_bar(ts, 3.0);
        let (last, _, bytes) = measure_allocs(|| {
            let mut out = forming.fold_bar(&resend, 0, &mut budget).unwrap();
            for _ in 1..10 {
                out = forming.fold_bar(&resend, 0, &mut budget).unwrap();
            }
            out
        });
        let FoldOutcome::Updated { row, replaced_last_fine: true } = last else {
            panic!("expected a latest-row update");
        };
        assert_eq!(row.columns()[0].get_f64(0), rows as f64 + 2.0);
        assert_eq!(forming.bars().unwrap().height(), rows);
        assert_eq!(forming.last_ts(), Some(ts));
        bytes
    };
    let short = measure(2);
    let long = measure(4096);
    assert!(long <= short + 8_192, "warm resend requested {long} bytes with 4096 rows and {short} with two");
}

#[test]
fn incremental_string_fold_refuses_a_checkpoint_reservation_before_publication() {
    let mut budget = MemoryBudget::tracked();
    let spec = AggSpec::new(CombineOp::Replace, std::iter::empty::<(String, CombineOp)>());
    let mut fb = FormingBar::from_bars(
        str_bar(0, "checkpoints"),
        TimeFrame::Day1,
        spec,
        &mut budget,
    )
    .unwrap();
    let next_bar = str_bar(SEC, "bar");

    // Tight budget refuses the fold before publishing or mutating FormingBar state.
    let mut tight = MemoryBudget::with_cap(1);
    let err = fb.fold_bar(&next_bar, 0, &mut tight).unwrap_err();
    assert!(matches!(err, volas_time::TimeError::Core(VolasError::Memory(_))), "got {err:?}");
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 1);
    assert_eq!(fb.bars().unwrap().height(), 1);
    assert_eq!(
        fb.bars().unwrap().columns()[0].str_at(0),
        Some("checkpoints")
    );

    // With normal budget, the fold succeeds cleanly.
    match fb.fold_bar(&next_bar, 0, &mut budget).unwrap() {
        FoldOutcome::Updated {
            row,
            replaced_last_fine,
        } => {
            assert!(!replaced_last_fine);
            assert_eq!(row.columns()[0].str_at(0), Some("bar"));
        }
        FoldOutcome::RolledOver { .. } => panic!("expected update"),
    }
    assert_eq!(fb.bars().unwrap().height(), 2);
}

#[test]
fn admitted_append_and_forming_fold_preserve_state_on_budget_refusal() {
    let mut budget = MemoryBudget::tracked();
    let ts: Vec<i64> = (0..128i64).map(|i| i * SEC).collect();
    let xs = vec![1.0; 128];
    let seed = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(xs.clone()), Column::f64(vec![2.0; 128])],
        Some(Index::new(None, IndexKind::Datetime(ts.into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let spec = AggSpec::new(CombineOp::Sum, std::iter::empty::<(String, CombineOp)>());
    let mut fb = FormingBar::from_bars(seed, TimeFrame::Day1, spec, &mut budget).unwrap();
    let before_bars = fb.bars().unwrap().clone();
    let next = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![10.0]), Column::f64(vec![20.0])],
        Some(Index::new(None, IndexKind::Datetime(vec![128 * SEC].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();

    // Refused budget leaves FormingBar completely unchanged.
    let mut tight = MemoryBudget::with_cap(8);
    let err = fb.fold_bar(&next, 0, &mut tight).unwrap_err();
    assert!(matches!(err, volas_time::TimeError::Core(VolasError::Memory(_))), "got {err:?}");
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 1);
    assert!(fb.bars().unwrap().equals(&before_bars));

    // Retry with host budget succeeds atomically.
    match fb.fold_bar(&next, 0, &mut budget).unwrap() {
        FoldOutcome::Updated { row, .. } => {
            assert_eq!(row.column("a").unwrap().get_f64(0), 138.0);
            assert_eq!(row.column("b").unwrap().get_f64(0), 276.0);
        }
        FoldOutcome::RolledOver { .. } => panic!("expected update"),
    }
    assert_eq!(fb.bars().unwrap().height(), 129);
}
