mod support;
use support::{ar7_tracked_budget, assert_ar7_reclaimed};

use volas_core::budget::MemoryBudget;
use volas_core::{Column, DType, DataFrame, Index, IndexKind, Tz, VolasError};
use volas_time::{CombineOp, AggSpec, FormingBar, TimeError, TimeFrame};

fn utc_bar(ts_sec: i64, names: Vec<&str>, cols: Vec<Column>) -> DataFrame {
    let idx = Index::new(
        Some("t".into()),
        IndexKind::Datetime(vec![ts_sec * 1_000_000_000].into(), Tz::Utc),
    )
    .unwrap();
    DataFrame::new(names.into_iter().map(String::from).collect(), cols, Some(idx)).unwrap()
}

fn empty_utc_frame(names: Vec<&str>, cols: Vec<Column>) -> DataFrame {
    let idx = Index::new(Some("t".into()), IndexKind::Datetime(Vec::new().into(), Tz::Utc)).unwrap();
    DataFrame::new(names.into_iter().map(String::from).collect(), cols, Some(idx)).unwrap()
}

#[test]
fn fold_bar_overflow_preserves_state_and_budget() {
    let seed = utc_bar(0, vec!["volume"], vec![Column::i64(vec![i64::MAX])]);
    let bad = utc_bar(60, vec!["volume"], vec![Column::i64(vec![1])]);
    let good = utc_bar(60, vec!["volume"], vec![Column::i64(vec![0])]);

    let mut budget = ar7_tracked_budget();
    let mut fb = FormingBar::seeded(TimeFrame::Min5, AggSpec::ohlcv(), &seed, &mut budget).unwrap();
    let before = budget.report().reserved_bytes;
    let err = fb.fold_bar(&bad, 0, &mut budget).unwrap_err();
    assert!(matches!(err, TimeError::Core(VolasError::Overflow(_))), "expected overflow, got {err:?}");
    assert_eq!(budget.report().reserved_bytes, before);
    fb.fold_bar(&good, 0, &mut budget).unwrap();

    let mut clean_budget = ar7_tracked_budget();
    let mut clean = FormingBar::seeded(TimeFrame::Min5, AggSpec::ohlcv(), &seed, &mut clean_budget).unwrap();
    clean.fold_bar(&good, 0, &mut clean_budget).unwrap();
    assert_eq!(budget.report().reserved_bytes, clean_budget.report().reserved_bytes);
    drop((fb, clean, seed, bad, good));
    assert_ar7_reclaimed(&budget, 1);
    assert_ar7_reclaimed(&clean_budget, 1);
}

#[test]
fn unseeded_forming_bar_does_not_panic_on_empty_seed_paths() {
    let empty = empty_utc_frame(vec!["close"], vec![Column::f64(vec![])]);
    let mut budget = MemoryBudget::tracked();
    let seed = utc_bar(0, vec!["close"], vec![Column::f64(vec![1.0])]);
    let mut fb = FormingBar::from_bars(seed, TimeFrame::Min5, AggSpec::ohlcv(), &mut budget).unwrap();
    fb.follow(None, None, None, &mut budget).unwrap();
    assert!(fb.raw_bars_or_seed().is_none());
    let projected = fb.projected(&empty, &mut budget).unwrap();
    assert_eq!(projected.empty_raw_seed().map(DataFrame::height), Some(0));
    let reseeded = fb.reseeded(&empty, &mut budget).unwrap();
    assert_eq!(reseeded.empty_raw_seed().map(DataFrame::height), Some(0));
    let mut followed = fb.try_clone(&mut budget).unwrap();
    followed.follow(None, None, Some(&empty), &mut budget).unwrap();
    assert_eq!(followed.empty_raw_seed().map(DataFrame::height), Some(0));
}

#[test]
fn follow_rejects_non_i64_count_display_dtype() {
    let spec = AggSpec::new(CombineOp::Count, []);
    let bar1 = utc_bar(0, vec!["c"], vec![Column::i64(vec![1])]);
    let bar2 = utc_bar(60, vec!["c"], vec![Column::i64(vec![20])]);
    let mut budget = MemoryBudget::tracked();

    // 2-bar open period: changing count display column to F64 must fail with DType.
    let mut fb2 = FormingBar::seeded(TimeFrame::Min5, spec.clone(), &bar1, &mut budget).unwrap();
    fb2.fold_bar(&bar2, 0, &mut budget).unwrap();
    let before2 = utc_bar(0, vec!["c"], vec![Column::i64(vec![2])]);
    let after2 = utc_bar(0, vec!["c"], vec![Column::f64(vec![2.0])]);
    let err2 = fb2.follow(Some(&before2), Some(&after2), None, &mut budget).unwrap_err();
    assert!(matches!(err2, TimeError::Core(VolasError::DType(_))), "expected DType, got {err2:?}");

    // 1-bar open period: changing count display column to Str must fail with DType.
    let mut fb1 = FormingBar::seeded(TimeFrame::Min5, spec.clone(), &bar1, &mut budget).unwrap();
    let before1 = utc_bar(0, vec!["c"], vec![Column::i64(vec![1])]);
    let after1 = utc_bar(0, vec!["c"], vec![Column::str(vec!["x".into()])]);
    let err1 = fb1.follow(Some(&before1), Some(&after1), None, &mut budget).unwrap_err();
    assert!(matches!(err1, TimeError::Core(VolasError::DType(_))), "expected DType, got {err1:?}");

    // Adding a new count column with non-I64 dtype must fail with DType.
    let after_new = utc_bar(
        0,
        vec!["c", "extra"],
        vec![Column::i64(vec![1]), Column::f64(vec![1.0])],
    );
    let err_new = fb1.follow(Some(&before1), Some(&after_new), None, &mut budget).unwrap_err();
    assert!(matches!(err_new, TimeError::Core(VolasError::DType(_))), "expected DType, got {err_new:?}");
}

#[test]
fn empty_fold_keeps_the_target_and_empty_resampling_uses_display_dtype() {
    let spec = AggSpec::new(CombineOp::Count, []);
    let seed = utc_bar(0, vec!["c"], vec![Column::i64(vec![1])]);
    let empty = empty_utc_frame(vec!["c"], vec![Column::f32(vec![])]);
    let mut budget = MemoryBudget::tracked();
    let mut fb = FormingBar::seeded(TimeFrame::Min5, spec, &seed, &mut budget).unwrap();
    let empty_fine = empty_utc_frame(vec!["c"], vec![Column::i64(vec![])]);
    let next = fb.prepare(
        volas_time::FormingEdit::Append { fine: &empty_fine, tz: &Tz::Utc, index_name: Some("grid") },
        |_, _| Ok(()), &mut budget,
    ).unwrap();
    assert!(next.rows().is_none());
    next.land();
    let empty = DataFrame::new(
        empty.names().to_vec(),
        empty.columns().to_vec(),
        Some((**empty.index()).clone().with_name(Some("grid".into()))),
    ).unwrap();
    let out = volas_time::Cumulator::from_frame(&empty, TimeFrame::Min5, AggSpec::new(CombineOp::Count, []))
        .unwrap().into_frame(&mut budget).unwrap();
    assert_eq!(out.height(), 0);
    assert_eq!(out.column("c").unwrap().dtype(), DType::I64);
    assert_eq!(out.index().name(), Some("grid"));
}
