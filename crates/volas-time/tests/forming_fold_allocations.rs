//! Allocation bounds and reservation-failure atomicity for `FormingBar` folds.

#[allow(dead_code)]
#[path = "../../volas-core/tests/support/allocation.rs"]
mod allocation;

use volas_core::{Column, DataFrame, Index, IndexKind, MemoryBudget, Tz, VolasError};
use volas_time::{Agg, AggSpec, FoldOutcome, FormingBar, TimeFrame};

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
fn warm_float_resends_allocate_only_bounded_checkpoint_and_row_storage() {
    let mut budget = MemoryBudget::host_default();
    let spec = AggSpec::new(Agg::Sum, std::iter::empty::<(String, Agg)>());
    let mut fb =
        FormingBar::from_bars(float_bar(0, 1.0), TimeFrame::Day1, spec, &mut budget).unwrap();
    // Warm up with a same-timestamp resend so buffers and layout are initialized.
    fb.fold_bar(&float_bar(0, 2.0), 0, &mut budget).unwrap();

    // Subsequent same-timestamp revisions on a warm float fold should stay bounded.
    let bar = float_bar(0, 3.0);
    let (last, calls, bytes) = allocation::measure(|| {
        let mut out = None;
        for _ in 0..10 {
            out = Some(fb.fold_bar(&bar, 0, &mut budget).unwrap());
        }
        out.unwrap()
    });
    match last {
        FoldOutcome::Updated {
            row,
            replaced_last_fine,
        } => {
            assert!(replaced_last_fine);
            assert_eq!(row.columns()[0].get_f64(0), 3.0);
        }
        FoldOutcome::RolledOver { .. } => panic!("expected same-period update"),
    }
    assert!(
        calls < 200 && bytes < 64_000,
        "unexpected warm fold allocation: {calls} calls, {bytes} bytes"
    );
    // Ten resends may request at most six allocations each and 8 KiB total,
    // covering checkpoint state, publication descriptors and raw-row staging.
    assert!(
        calls <= 60 && bytes <= 8_192,
        "unexpected warm fold allocation: {calls} calls, {bytes} bytes"
    );
    assert_eq!(fb.bars().unwrap().height(), 1);
    assert_eq!(fb.bars().unwrap().column("x").unwrap().as_f64().unwrap(), [3.0]);
    assert_eq!(fb.last_ts(), Some(0));
}

#[test]
fn incremental_string_fold_refuses_a_checkpoint_reservation_before_publication() {
    let mut budget = MemoryBudget::host_default();
    let spec = AggSpec::new(Agg::Last, std::iter::empty::<(String, Agg)>());
    let mut fb = FormingBar::from_bars(
        str_bar(0, "checkpoints"),
        TimeFrame::Day1,
        spec,
        &mut budget,
    )
    .unwrap();
    let next_bar = str_bar(SEC, "bar");

    // Tight budget refuses the fold before publishing or mutating FormingBar state.
    let mut tight = MemoryBudget::with_cap(Some(1));
    let err = fb.fold_bar(&next_bar, 0, &mut tight).unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "got {err:?}");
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
    let mut budget = MemoryBudget::host_default();
    let ts: Vec<i64> = (0..128i64).map(|i| i * SEC).collect();
    let xs = vec![1.0; 128];
    let seed = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(xs.clone()), Column::f64(vec![2.0; 128])],
        Some(Index::new(None, IndexKind::Datetime(ts.into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let spec = AggSpec::new(Agg::Sum, std::iter::empty::<(String, Agg)>());
    let mut fb = FormingBar::from_bars(seed, TimeFrame::Day1, spec, &mut budget).unwrap();
    let before_bars = fb.bars().unwrap().clone();
    let next = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![10.0]), Column::f64(vec![20.0])],
        Some(Index::new(None, IndexKind::Datetime(vec![128 * SEC].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();

    // Refused budget leaves FormingBar completely unchanged.
    let mut tight = MemoryBudget::with_cap(Some(8));
    let err = fb.fold_bar(&next, 0, &mut tight).unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "got {err:?}");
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
