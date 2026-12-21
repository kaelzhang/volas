use volas::time::{AggSpec, Cumulator, FoldOutcome, FormingBar};
use volas::{Column, CombineOp, DataFrame, Index, IndexKind, MemoryBudget, ReductionOptions, Tz};

#[test]
fn rejected_append_cannot_publish_an_extended_index() {
    let mut target = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1])], None).unwrap();
    let rows = DataFrame::new(vec!["x".into()], vec![Column::str(vec!["bad".into()])], None).unwrap();
    assert!(target.append_in_window_funded(&rows, 0, 0, &MemoryBudget::tracked()).is_err());
    assert_eq!(target.index().len(), target.height());
    assert_eq!(target.column("x").unwrap().as_i64(), Some(&[1][..]));
}

#[test]
fn column_scatter_rejects_all_invalid_positions_before_writing() {
    let mut col = Column::i64(vec![1, 2]);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| col.scatter_funded(&[0, 2], &Column::i64(vec![9]), &MemoryBudget::tracked())));
    assert!(result.is_ok(), "scatter must return an error rather than panic");
    assert!(result.unwrap().is_err());
    assert_eq!(col.as_i64(), Some(&[1, 2][..]));
}

#[test]
fn column_scatter_rejects_short_sources_before_writing() {
    let mut col = Column::i64(vec![1, 2, 3]);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| col.scatter_funded(&[0, 1, 2], &Column::i64(vec![9, 8]), &MemoryBudget::tracked())));
    assert!(result.is_ok(), "scatter must check source length before writing");
    assert!(result.unwrap().is_err());
    assert_eq!(col.as_i64(), Some(&[1, 2, 3][..]));
}

#[test]
fn open_period_rejects_unadmitted_schema_atomically() {
    let index = |t| Some(Index::new(None, IndexKind::Datetime(vec![t].into(), Tz::Utc)).unwrap());
    let seed = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1])], index(1)).unwrap();
    let bad = DataFrame::new(vec!["x".into()], vec![Column::str(vec!["bad".into()])], index(2)).unwrap();
    let mut budget = MemoryBudget::tracked();
    let mut forming = FormingBar::from_bars(seed, volas::TimeFrame::Min1, AggSpec::ohlcv(), &mut budget).unwrap();
    assert!(forming.fold_bar(&bad, 0, &mut budget).is_err());
    assert_eq!(forming.bars().unwrap().index().len(), forming.bars().unwrap().height());
    assert_eq!(forming.last_ts(), Some(1));
    assert_eq!(forming.bars().unwrap().column("x").unwrap().as_i64(), Some(&[1][..]));
}

fn invalid_column_write(action: usize) {
    let mut col = Column::i64(vec![1, 2]);
    let src = Column::i64(vec![9]);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match action {
        0 => col.set_last_from_funded(&src, 1, &MemoryBudget::tracked()),
        _ => col.write_rows_funded(&[3], &src, &MemoryBudget::tracked()),
    }));
    assert!(result.is_ok(), "action {action} panicked");
    assert!(result.unwrap().is_err());
    assert_eq!(col.as_i64(), Some(&[1, 2][..]));
}

#[test] fn last_write_rejects_invalid_source() { invalid_column_write(0); }
#[test] fn range_write_rejects_invalid_start() { invalid_column_write(1); }

#[test]
fn aggregate_push_does_not_treat_another_schema_as_admitted_bars() {
    let make = |name: &str, value, time| DataFrame::new(vec![name.into()], vec![Column::i64(vec![value])],
        Some(Index::new(None, IndexKind::Datetime(vec![time].into(), Tz::Utc)).unwrap())).unwrap();
    let seed = make("close", 1, 1);
    let mut budget = MemoryBudget::tracked();
    let (_, forming) = Cumulator::from_frame(&seed, volas::TimeFrame::Min1, AggSpec::ohlcv()).unwrap().into_parts(&mut budget).unwrap();
    let mut forming = forming.unwrap();
    let before = forming.refold(&mut budget).unwrap();
    assert!(forming.fold_bar(&make("other", 9, 2), 0, &mut budget).is_err());
    assert!(forming.refold(&mut budget).unwrap().equals(&before));
}

#[test]
fn aggregate_restart_cannot_publish_an_unchecked_shape() {
    let index = || Some(Index::new(None, IndexKind::Datetime(vec![1].into(), Tz::Utc)).unwrap());
    let seed = DataFrame::new(vec!["close".into()], vec![Column::i64(vec![1])], index()).unwrap();
    let mut budget = MemoryBudget::tracked();
    let (_, forming) = Cumulator::from_frame(&seed, volas::TimeFrame::Min1, AggSpec::ohlcv()).unwrap().into_parts(&mut budget).unwrap();
    let mut forming = forming.unwrap();
    let before = forming.refold(&mut budget).unwrap();
    let bad = DataFrame::new(vec!["other".into()], vec![Column::i64(vec![9])], index()).unwrap();
    assert!(forming.rollover(&bad, 0, &mut budget).is_err());
    assert!(forming.refold(&mut budget).unwrap().equals(&before));
}

fn make_close_bar(time: i64, value: i64) -> DataFrame {
    DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![value])],
        Some(Index::new(None, IndexKind::Datetime(vec![time].into(), Tz::Utc)).unwrap()),
    )
    .unwrap()
}

#[test]
fn aggregate_push_rejects_a_different_period() {
    let mut budget = MemoryBudget::tracked();
    let (_, forming) = Cumulator::from_frame(&make_close_bar(1, 1), volas::TimeFrame::Min1, AggSpec::ohlcv()).unwrap().into_parts(&mut budget).unwrap();
    let mut forming = forming.unwrap();
    // Same-period bar is rejected by rollover; next-period bar produces RolledOver, not Updated.
    assert!(forming.rollover(&make_close_bar(2, 9), 0, &mut budget).is_err());
    assert!(matches!(
        forming.fold_bar(&make_close_bar(60_000_000_001, 9), 0, &mut budget).unwrap(),
        FoldOutcome::RolledOver { closed_key: 0, .. }
    ));
}

#[test]
fn aggregate_push_rejects_a_false_resend() {
    let mut budget = MemoryBudget::tracked();
    let (_, forming) = Cumulator::from_frame(&make_close_bar(1, 1), volas::TimeFrame::Min1, AggSpec::ohlcv()).unwrap().into_parts(&mut budget).unwrap();
    let mut forming = forming.unwrap();
    let FoldOutcome::Updated { replaced_last_fine, .. } = forming.fold_bar(&make_close_bar(2, 9), 0, &mut budget).unwrap() else {
        panic!("expected same-period update");
    };
    assert!(!replaced_last_fine, "a strictly later timestamp must not be treated as a resend");
}

#[test]
fn aggregate_push_rejects_an_older_bar() {
    let mut budget = MemoryBudget::tracked();
    let (_, forming) = Cumulator::from_frame(&make_close_bar(1, 1), volas::TimeFrame::Min1, AggSpec::ohlcv()).unwrap().into_parts(&mut budget).unwrap();
    let mut forming = forming.unwrap();
    let before = forming.refold(&mut budget).unwrap();
    assert!(forming.fold_bar(&make_close_bar(0, 9), 0, &mut budget).is_err());
    assert!(forming.refold(&mut budget).unwrap().equals(&before));
}

#[test]
fn replacing_then_appending_materializes_a_range_only_once() {
    let mut target = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1, 2, 3])], None).unwrap();
    let rows = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![9, 8, 7])],
        Some(Index::new(None, IndexKind::Int64(vec![2, 3, 4].into())).unwrap())).unwrap();
    let budget = MemoryBudget::tracked();
    target.append_in_window_funded(&rows, 0, 0, &budget).unwrap();
    let mut res = budget.try_reserve(0, "test").unwrap();
    assert_eq!(target.index().to_i64_labels_funded(&mut res).unwrap().as_slice(), &[0, 1, 2, 3, 4]);
    assert_eq!(target.columns()[0].as_i64(), Some(&[1, 2, 9, 8, 7][..]));
}

#[test]
fn aggregate_admissions_preserve_schema_grid_and_latest_bar() {
    let make = |time, values: Vec<i64>| DataFrame::new(vec!["close".into()], vec![Column::i64(values.clone())],
        Some(Index::new(None, IndexKind::Datetime((0..values.len()).map(|i| time + i as i64).collect(), Tz::Utc)).unwrap())).unwrap();
    let spec = AggSpec::ohlcv();
    let mut budget = MemoryBudget::tracked();
    let (_, forming) = Cumulator::from_frame(&make(1, vec![1]), volas::TimeFrame::Min1, spec.clone()).unwrap().into_parts(&mut budget).unwrap();
    let mut forming = forming.unwrap();
    assert!(forming.fold_bar(&make(2, vec![]), 0, &mut budget).is_err());
    assert!(forming.fold_bar(&make(2, vec![2, 3]), 2, &mut budget).is_err());
    assert!(forming.rollover(&make(2, vec![3]), 0, &mut budget).is_err());
    let FoldOutcome::Updated { replaced_last_fine: true, .. } = forming.fold_bar(&make(1, vec![2]), 0, &mut budget).unwrap() else {
        panic!("expected resend update");
    };
    let FoldOutcome::Updated { replaced_last_fine: false, .. } = forming.fold_bar(&make(2, vec![3]), 0, &mut budget).unwrap() else {
        panic!("expected append update");
    };
    let FoldOutcome::Updated { row, replaced_last_fine: true } = forming.fold_bar(&make(2, vec![4]), 0, &mut budget).unwrap() else {
        panic!("expected resend update");
    };
    assert_eq!(row.columns()[0].as_i64(), Some(&[4][..]));
    let bar = make(60_000_000_001, vec![5]);
    let rolled = forming.rollover(&bar, 0, &mut budget).unwrap();
    let mut res = budget.try_reserve(0, "test").unwrap();
    assert_eq!(rolled.index().to_i64_labels_funded(&mut res).unwrap().as_slice(), &[60_000_000_000]);
    let FoldOutcome::Updated { row, replaced_last_fine: true } = forming.fold_bar(&bar, 0, &mut budget).unwrap() else {
        panic!("expected resend update on new period");
    };
    assert_eq!(row.columns()[0].as_i64(), Some(&[5][..]));
}

#[test]
fn checked_reduction_validates_the_whole_selection_before_publication() {
    let op = CombineOp::Sum;
    let options = ReductionOptions::default();
    let source = Column::i64(vec![2, 3]);
    let budget = MemoryBudget::tracked();
    assert!(source.reduce_selection_funded(op, &[0, 2], options, &budget).is_err());
    let overflow = Column::i64(vec![i64::MAX, 1]);
    assert!(overflow.reduce_selection_funded(op, &[0, 1], options, &budget).is_err());
    let reduced = source.reduce_selection_funded(op, &[0, 1], options, &budget).unwrap();
    assert_eq!(reduced.as_i64(), Some(&[5][..]));
}
