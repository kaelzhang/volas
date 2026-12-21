use volas_core::budget::MemoryBudget;
use volas_core::{Column, DataFrame, Index, IndexKind, ReductionOptions, Tz};
use volas_time::{aggregate_period, AggSpec, CombineOp, Cumulator, TimeFrame};

#[test]
fn empty_reduction_returns_a_missing_cell() {
    let result = Column::f64(vec![])
        .reduce_selection_funded(
            CombineOp::Keep,
            &[],
            ReductionOptions::default(),
            &MemoryBudget::tracked(),
        )
        .unwrap();
    assert_eq!(result.len(), 1);
    assert!(!result.is_valid(0));
}

#[test]
fn one_period_aggregator_rejects_multiple_periods() {
    let frame = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![10., 20.])],
        Some(
            Index::new(
                None,
                volas_core::IndexKind::Datetime(vec![0, 300_000_000_000].into(), Tz::Utc),
            )
            .unwrap(),
        ),
    )
    .unwrap();
    assert!(aggregate_period(&frame, &AggSpec::ohlcv(), TimeFrame::Min5, &Tz::Utc).is_err());
}

#[test]
fn reduction_rejects_out_of_range_positions_for_every_aggregator() {
    let budget = MemoryBudget::tracked();
    for agg in [
        CombineOp::Keep,
        CombineOp::Replace,
        CombineOp::Min,
        CombineOp::Max,
        CombineOp::Sum,
        CombineOp::Count,
    ] {
        let col = Column::i64(vec![1, 2]);
        let empty = col
            .reduce_selection_funded(agg, &[], ReductionOptions::default(), &budget)
            .unwrap();
        if agg == CombineOp::Count {
            assert!(empty.is_valid(0));
            assert_eq!(empty.as_i64().unwrap(), [0]);
        } else {
            assert!(!empty.is_valid(0));
        }
        assert!(col
            .reduce_selection_funded(agg, &[0, 2], ReductionOptions::default(), &budget)
            .is_err());
        assert!(col
            .reduce_selection_funded(agg, &[usize::MAX], ReductionOptions::default(), &budget)
            .is_err());
    }
}

#[test]
fn datetime_index_rejects_unordered_and_missing_timestamps() {
    for ts in [vec![60_000_000_000, 0], vec![0, i64::MIN]] {
        assert!(Index::new(None, volas_core::IndexKind::Datetime(ts.into(), Tz::Utc)).is_err());
    }
}

#[test]
fn one_period_aggregator_keeps_last_duplicate_and_grid_label() {
    let bar = |ts: i64, open: f64, close: f64| {
        DataFrame::new(
            vec!["open".into(), "close".into()],
            vec![Column::f64(vec![open]), Column::f64(vec![close])],
            Some(Index::new(None, IndexKind::Datetime(vec![ts].into(), Tz::Utc)).unwrap()),
        )
        .unwrap()
    };
    let mut budget = MemoryBudget::tracked();
    let mut cum = Cumulator::new(TimeFrame::Min5, AggSpec::ohlcv());
    cum.append(&bar(60_000_000_000, 1., 10.), &mut budget)
        .unwrap();
    cum.append(&bar(60_000_000_000, 2., 20.), &mut budget)
        .unwrap();
    cum.append(&bar(120_000_000_000, 3., 30.), &mut budget)
        .unwrap();
    let out = cum.into_frame(&mut budget).unwrap();
    assert_eq!(out.column("open").unwrap().to_f64_vec().unwrap(), [2.]);
    assert_eq!(out.column("close").unwrap().to_f64_vec().unwrap(), [30.]);
    let mut res = budget.try_reserve(0, "index labels").unwrap();
    assert_eq!(out.index().to_i64_labels_funded(&mut res).unwrap(), [0]);
}
