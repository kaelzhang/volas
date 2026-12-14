//! Composed period folds retain the checked entry's timestamp/spec rules.
use volas_core::{Column, DataFrame, Index, IndexKind, MemoryBudget, Tz};
use volas_time::{Agg, AggSpec, FoldOutcome, FormingBar, TimeFrame};
const MIN: i64 = 60_000_000_000;
fn bar(t: i64, v: f64) -> DataFrame {
    DataFrame::new(vec!["volume".into()], vec![Column::f64(vec![v])], Some(Index::new(None, IndexKind::Datetime(vec![t].into(), Tz::Utc)).unwrap())).unwrap()
}
#[test]
fn admitted_push_and_correction_match_the_raw_period() {
    let seed = bar(0, 1.);
    let spec = AggSpec::ohlcv();
    let mut budget = MemoryBudget::host_default();
    let mut forming = FormingBar::from_bars(seed.clone(), TimeFrame::Min5, spec, &mut budget).unwrap();
    assert_eq!(forming.projected(&seed, &mut budget).unwrap().bars().unwrap().width(), 1);
    let mut last_row = forming.refold(&mut budget).unwrap();
    for (t, value, resent) in [(MIN, 2., false), (MIN, 4., true), (2 * MIN, 8., false)] {
        let rows = bar(t, value);
        let FoldOutcome::Updated { row, replaced_last_fine } = forming.fold_bar(&rows, 0, &mut budget).unwrap() else {
            panic!("expected same-period update");
        };
        assert_eq!(forming.open_key(), Some(0));
        assert_eq!(replaced_last_fine, resent);
        let refolded = forming.refold(&mut budget).unwrap();
        assert!(row.equals(&refolded));
        last_row = row;
    }
    assert_eq!(last_row.columns()[0].get_f64(0), 13.);
    assert_eq!(forming.bars().unwrap().height(), 3);
}
#[test]
fn first_correction_and_invalid_time_or_spec_preserve_checkpoints() {
    let seed = bar(0, 1.);
    let mut spec = AggSpec::ohlcv();
    let mut budget = MemoryBudget::host_default();
    let mut forming = FormingBar::from_bars(seed, TimeFrame::Min5, spec.clone(), &mut budget).unwrap();
    let rows = bar(0, 4.);
    let FoldOutcome::Updated { row, replaced_last_fine } = forming.fold_bar(&rows, 0, &mut budget).unwrap() else {
        panic!("expected same-period correction");
    };
    assert!(replaced_last_fine);
    assert_eq!(row.columns()[0].get_f64(0), 4.);
    // Non-datetime index is rejected without mutating the forming bar.
    let ranged = DataFrame::new(vec!["volume".into()], vec![Column::f64(vec![1.])], None).unwrap();
    assert!(forming.fold_bar(&ranged, 0, &mut budget).is_err());
    // Naive timezone against a UTC grid is rejected without mutating the forming bar.
    let naive = DataFrame::new(
        vec!["volume".into()],
        vec![Column::f64(vec![2.])],
        Some(Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Naive)).unwrap()),
    )
    .unwrap();
    assert!(forming.fold_bar(&naive, 0, &mut budget).is_err());
    // Earlier timestamp is rejected without mutating the forming bar.
    assert!(forming.fold_bar(&bar(-MIN, 9.), 0, &mut budget).is_err());
    assert_eq!(forming.refold(&mut budget).unwrap().columns()[0].get_f64(0), 4.);
    // An independent rollover starts a fresh period.
    spec.set("volume", Agg::Sum);
    let rolled = forming.rollover(&bar(5 * MIN, 1.), 0, &mut budget).unwrap();
    assert_eq!(rolled.columns()[0].get_f64(0), 1.);
}

#[test]
fn rollover_consumes_the_existing_bar_and_grid_admissions() {
    let seed = bar(0, 1.);
    let mut budget = MemoryBudget::host_default();
    let mut forming = FormingBar::from_bars(seed, TimeFrame::Min5, AggSpec::ohlcv(), &mut budget).unwrap();
    let rows = bar(5 * MIN, f64::INFINITY);
    let rolled = forming.rollover(&rows, 0, &mut budget).unwrap();
    assert_eq!(rolled.columns()[0].get_f64(0), f64::INFINITY);
    assert_eq!(forming.refold(&mut budget).unwrap().columns()[0].get_f64(0), f64::INFINITY);
    assert!(forming.rollover(&rows, 0, &mut budget).is_err());
}

#[test]
fn rollover_rejects_schema_changes_before_touching_either_frame() {
    let seed = bar(0, 1.);
    let rows = bar(5 * MIN, 2.);
    for (names, columns) in [
        (vec!["volume".into(), "extra".into()], vec![Column::f64(vec![2.]), Column::f64(vec![3.])]),
        (vec!["renamed".into()], vec![Column::f64(vec![2.])]),
        (vec!["volume".into()], vec![Column::str(vec!["bad".into()])]),
        (vec!["volume".into()], vec![Column::i64(vec![i64::MAX])]),
    ] {
        let mut budget = MemoryBudget::host_default();
        let mut forming = FormingBar::from_bars(seed.clone(), TimeFrame::Min5, AggSpec::ohlcv(), &mut budget).unwrap();
        let source = DataFrame::new(names, columns, Some((**rows.index()).clone())).unwrap();
        let before = forming.refold(&mut budget).unwrap();
        let bars_before = forming.bars().unwrap().clone();
        assert!(forming.rollover(&source, 0, &mut budget).is_err());
        assert!(forming.refold(&mut budget).unwrap().equals(&before));
        assert!(forming.bars().unwrap().equals(&bars_before));
    }
}

#[test]
fn admitted_cumulator_rejects_late_bars_before_rollover_or_fold() {
    for timestamp in [-MIN, MIN] {
        let mut budget = MemoryBudget::host_default();
        let mut cumulator = volas_time::Cumulator::new(TimeFrame::Min5, AggSpec::ohlcv());
        cumulator.append(&bar(0, 1.), &mut budget).unwrap();
        cumulator.append(&bar(2 * MIN, 2.), &mut budget).unwrap();
        let before = cumulator.frame(&mut budget).unwrap();
        assert!(cumulator.append(&bar(timestamp, 9.), &mut budget).is_err());
        assert!(before.equals(&cumulator.frame(&mut budget).unwrap()));
    }
}

fn named_bar(t: i64, name: Option<&str>) -> DataFrame {
    let index = Index::new(name.map(str::to_owned), IndexKind::Datetime(vec![t].into(), Tz::Utc)).unwrap();
    DataFrame::new(vec!["volume".into()], vec![Column::f64(vec![1.])], Some(index)).unwrap()
}

#[test]
fn starting_a_period_uses_the_destination_index_name() {
    let empty_target = DataFrame::new(
        vec!["volume".into()],
        vec![Column::f64(vec![])],
        Some(Index::new(Some("target".into()), IndexKind::Datetime(vec![].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let mut budget = MemoryBudget::host_default();
    let mut forming = restore_raw_period(TimeFrame::Min5, AggSpec::ohlcv(), &empty_target, &mut budget).unwrap();
    let rows = named_bar(5 * MIN, None);
    let FoldOutcome::Updated { row, .. } = forming.fold_bar(&rows, 0, &mut budget).unwrap() else {
        panic!("expected initial period start");
    };
    assert_eq!(row.index().name(), Some("target"));
    assert_eq!(forming.bars().unwrap().index().name(), Some("target"));
}

#[test]
fn restarting_with_an_admitted_bar_retains_the_aggregates_index_name() {
    let mut budget = MemoryBudget::host_default();
    let mut forming = FormingBar::from_bars(named_bar(0, Some("aggregate")), TimeFrame::Min5, AggSpec::ohlcv(), &mut budget).unwrap();
    let rows = named_bar(5 * MIN, None);
    let rolled = forming.rollover(&rows, 0, &mut budget).unwrap();
    assert_eq!(rolled.index().name(), Some("aggregate"));
    assert_eq!(forming.bars().unwrap().index().name(), Some("aggregate"));
}

#[test]
fn checking_a_restart_retains_the_aggregates_index_name() {
    let mut budget = MemoryBudget::host_default();
    let mut forming = FormingBar::from_bars(named_bar(0, Some("aggregate")), TimeFrame::Min5, AggSpec::ohlcv(), &mut budget).unwrap();
    let rows = named_bar(5 * MIN, Some("fine"));
    let rolled = forming.rollover(&rows, 0, &mut budget).unwrap();
    assert_eq!(rolled.index().name(), Some("aggregate"));
    assert_eq!(forming.bars().unwrap().index().name(), Some("aggregate"));
}

fn restore_raw_period(
    timeframe: TimeFrame,
    spec: AggSpec,
    data: &DataFrame,
    budget: &mut MemoryBudget,
) -> volas_core::Result<FormingBar> {
    let key = match data.index().kind() {
        IndexKind::Datetime(labels, tz) if !labels.is_empty() => timeframe.period_start(labels[0], tz)?,
        _ => 0,
    };
    FormingBar::from_restored(timeframe, spec, data.try_clone()?, key, None, budget)
}
