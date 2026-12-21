//! Refused appends preserve the committed cumulator state.

mod support;
use support::{ar7_capped_budget_with_quantum, assert_ar7_cap_bounded, assert_ar7_reclaimed};

use volas_core::budget::MemoryBudget;
use volas_core::{Column, ColumnView, DataFrame, Index, IndexKind, Tz, VolasError};
use volas_time::{AggSpec, CombineOp, Cumulator, TimeFrame};

#[test]
fn a_large_prior_checkpoint_requires_room_before_initial_publication() {
    // The raw string and the before-last checkpoint both remain live.
    let fine = DataFrame::new(
        vec!["label".into()],
        vec![Column::str(vec!["x".repeat(65_536), "last".into()])],
        Some(Index::new(None, IndexKind::Datetime(vec![0, 1].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let mut budget = ar7_capped_budget_with_quantum(120_000, 64);
    let mut cum = Cumulator::new(TimeFrame::Sec1, AggSpec::new(CombineOp::Replace, []));
    let result = cum.append(&fine, &mut budget);
    assert!(matches!(result, Err(volas_time::TimeError::Core(VolasError::Memory(_)))), "{result:?}");
    assert!(cum.forming_bar().is_none());
    assert!(cum.last(&mut budget).unwrap().is_none());
    assert_eq!(cum.frame(&mut budget).unwrap().height(), 0);
    assert_eq!(budget.report().reserved_bytes, 0);
    assert!(budget.report().refusal_count >= 1);
    assert_ar7_cap_bounded(&budget);
    let mut budget = MemoryBudget::tracked();

    cum.append(&fine, &mut budget).unwrap();
    assert_eq!(cum.forming_bar().unwrap().bars().unwrap().height(), 2);
    let last = cum.last(&mut budget).unwrap().unwrap();
    let ColumnView::Str(values, _) = last.column("label").unwrap().view() else {
        panic!("expected string label");
    };
    assert_eq!(values.get(0), "last");
}

#[test]
fn refused_period_growth_preserves_both_the_aggregate_and_raw_timestamps() {
    let base_ns = 1_577_836_800_000_000_000i64; // 2020-01-01T00:00:00Z
    let stamps: Vec<i64> = (0..8192i64).map(|i| base_ns + i * 1_000_000_000).collect();
    let initial = DataFrame::new(
        vec!["volume".into()],
        vec![Column::f64(vec![1.0; 8192])],
        Some(Index::new(None, IndexKind::Datetime(stamps.into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let mut budget = ar7_capped_budget_with_quantum(1024 * 1024, 4096);
    let mut cum = Cumulator::from_frame_in_budget(
        &initial, TimeFrame::Day1, AggSpec::ohlcv(), &mut budget,
    ).unwrap();
    assert_eq!(cum.forming_bar().unwrap().bars().unwrap().height(), 8192);
    assert_eq!(cum.last(&mut budget).unwrap().unwrap().column("volume").unwrap().get_f64(0), 8192.0);
    let last_ts_before = cum.forming_bar().unwrap().last_ts().unwrap();

    let next = DataFrame::new(
        vec!["volume".into()],
        vec![Column::f64(vec![10.0])],
        Some(Index::new(None, IndexKind::Datetime(vec![base_ns + 8192 * 1_000_000_000].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();

    let reserved = budget.report().reserved_bytes;
    let remaining = budget.limit() - reserved;
    let ballast = budget.try_reserve(u128::from(remaining), "held data").unwrap();
    let error = cum.append(&next, &mut budget).unwrap_err();
    assert!(matches!(error, volas_time::TimeError::Core(VolasError::Memory(_))), "{error:?}");
    assert_eq!(budget.report().reserved_bytes, budget.limit());
    assert!(budget.report().refusal_count >= 1);
    assert_ar7_cap_bounded(&budget);
    drop(ballast);
    assert_eq!(cum.forming_bar().unwrap().bars().unwrap().height(), 8192);
    assert_eq!(cum.forming_bar().unwrap().last_ts().unwrap(), last_ts_before);
    assert_eq!(budget.report().reserved_bytes, reserved);
    assert_eq!(
        cum.last(&mut budget).unwrap().unwrap().column("volume").unwrap().get_f64(0),
        8192.0,
        "failed index reservation must not update the running aggregate"
    );

    // Retrying the same bar adds its volume exactly once without double-counting.
    cum.append(&next, &mut budget).unwrap();
    assert_eq!(cum.forming_bar().unwrap().bars().unwrap().height(), 8193);
    assert_eq!(cum.last(&mut budget).unwrap().unwrap().column("volume").unwrap().get_f64(0), 8202.0);
    drop((cum, initial, next));
    assert_ar7_reclaimed(&budget, 1);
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
    spec.set("close", CombineOp::Keep);
    let mut budget = MemoryBudget::tracked();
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
fn explicit_overrides_are_checked_even_when_equal_to_the_baseline() {
    use volas_time::{cumulate, FormingBar};

    let input = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![2.0, 1.0])],
        Some(Index::new(None, IndexKind::Datetime(vec![0, 1].into(), Tz::Utc)).unwrap()),
    ).unwrap();
    let tf = TimeFrame::Sec1;
    let mut explicit = AggSpec::ohlcv();
    explicit.set("volume", CombineOp::Sum);
    let mut budget = MemoryBudget::tracked();
    assert!(matches!(explicit.check(&input), Err(volas_time::TimeError::MissingOverrideColumn { column }) if column == "volume"));
    for err in [
        cumulate(&input, tf, &explicit).unwrap_err(),
        FormingBar::from_bars(input.clone(), tf, explicit.clone(), &mut budget).err().unwrap(),
    ] {
        assert_eq!(err, volas_time::TimeError::MissingOverrideColumn { column: "volume".into() });
    }
    assert_eq!(cumulate(&input, tf, &AggSpec::ohlcv()).unwrap().columns()[0].as_f64().unwrap(), [1.0]);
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
    let result = samples
        .reduce_selection_funded(CombineOp::Count, &[], options, &MemoryBudget::tracked())
        .unwrap();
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
    let spec = AggSpec::new(CombineOp::Replace, [("samples".into(), CombineOp::Count)]).with_reduction_options(options);
    let fine = input(&[0, 1, 2], Some(samples));
    let coarse = aggregate_period(&fine, &spec, TimeFrame::Sec1, &Tz::Utc).unwrap();
    assert_eq!(coarse.column("samples").unwrap().as_i64().unwrap(), [2]);

    let mut budget = MemoryBudget::tracked();
    let mut cum = Cumulator::new(TimeFrame::Sec1, spec);
    for row in 0..fine.height() {
        cum.append(
            &fine.slice_rows_funded(row, row + 1, volas_core::SliceMode::ReadOnly, &MemoryBudget::tracked()).unwrap(), &mut budget,
        ).unwrap();
        let result = cum.last(&mut budget).unwrap().unwrap();
        assert_eq!(result.column("samples").unwrap().as_i64().unwrap(), [[0, 1, 2][row]]);
    }
    cum.append(&input(&[3], None), &mut budget).unwrap();
    assert!(!cum.forming_bar().unwrap().bars().unwrap().column("samples").unwrap().is_valid(3));
    assert_eq!(cum.last(&mut budget).unwrap().unwrap().column("samples").unwrap().as_i64().unwrap(), [2]);
}
