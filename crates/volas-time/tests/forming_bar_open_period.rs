//! Open-period invariants ported onto `FormingBar` and `Cumulator`.

use volas_core::budget::MemoryBudget;
use volas_core::{datetime, Column, DataFrame, Index, IndexKind, Tz};
use volas_time::{AggSpec, Cumulator, FormingBar, TimeFrame};

const MIN: i64 = 60_000_000_000;

fn bars(ts: &[i64], volume: &[f64]) -> DataFrame {
    DataFrame::new(
        vec!["volume".into()],
        vec![Column::f64(volume.to_vec())],
        Some(Index::new(None, IndexKind::Datetime(ts.to_vec().into(), Tz::Utc)).unwrap()),
    )
    .unwrap()
}

fn ohlcv_frame(
    stamps: &[&str],
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    vol: &[f64],
) -> DataFrame {
    let idx: Vec<i64> = stamps
        .iter()
        .map(|s| datetime::parse_ns(s).unwrap())
        .collect();
    DataFrame::new(
        vec![
            "open".into(),
            "high".into(),
            "low".into(),
            "close".into(),
            "volume".into(),
        ],
        vec![
            Column::f64(open.to_vec()),
            Column::f64(high.to_vec()),
            Column::f64(low.to_vec()),
            Column::f64(close.to_vec()),
            Column::f64(vol.to_vec()),
        ],
        Some(Index::new(None, IndexKind::Datetime(idx.into(), Tz::Utc)).unwrap()),
    )
    .unwrap()
}

fn volumes(fb: &FormingBar) -> Vec<f64> {
    fb.bars().unwrap().columns()[0].as_f64().unwrap().to_vec()
}

fn stamps_of(fb: &FormingBar) -> Vec<i64> {
    match fb.bars().unwrap().index().kind() {
        IndexKind::Datetime(ts, _) => ts.to_vec(),
        other => panic!("expected DatetimeIndex, got {other:?}"),
    }
}

#[test]
fn new_keeps_already_validated_bars() {
    let mut budget = MemoryBudget::tracked();
    let fb = FormingBar::from_bars(
        bars(&[0, MIN, 2 * MIN], &[1.0, 7.0, 5.0]),
        TimeFrame::Min5,
        AggSpec::ohlcv(),
        &mut budget,
    )
    .unwrap();
    assert_eq!(stamps_of(&fb), vec![0, MIN, 2 * MIN]);
    assert_eq!(volumes(&fb), vec![1.0, 7.0, 5.0]);
    assert_eq!(fb.open_key(), Some(0));
    assert_eq!(fb.last_ts(), Some(2 * MIN));

    let fb = FormingBar::from_bars(
        bars(&[0, MIN], &[1.0, 2.0]),
        TimeFrame::Min5,
        AggSpec::ohlcv(),
        &mut budget,
    )
    .unwrap();
    assert_eq!(volumes(&fb), vec![1.0, 2.0]);
}

#[test]
fn new_rejects_what_is_not_an_open_period() {
    let mut budget = MemoryBudget::tracked();
    let empty = FormingBar::from_bars(
        bars(&[], &[]),
        TimeFrame::Min5,
        AggSpec::ohlcv(),
        &mut budget,
    )
    .err()
    .unwrap();
    assert!(empty.to_string().contains("at least one bar"), "{empty}");

    let disorder = Index::new(None, IndexKind::Datetime(vec![MIN, 0].into(), Tz::Utc)).unwrap_err();
    assert!(disorder.to_string().contains("monotonic"), "{disorder}");

    let ranged = DataFrame::new(vec!["volume".into()], vec![Column::f64(vec![1.0])], None).unwrap();
    let err = FormingBar::from_bars(ranged, TimeFrame::Min5, AggSpec::ohlcv(), &mut budget)
        .err()
        .unwrap();
    assert!(err.to_string().contains("DatetimeIndex"), "{err}");
}

#[test]
fn push_keeps_one_bar_per_timestamp() {
    let mut budget = MemoryBudget::tracked();
    let mut fb = FormingBar::from_bars(
        bars(&[0], &[1.0]),
        TimeFrame::Min5,
        AggSpec::ohlcv(),
        &mut budget,
    )
    .unwrap();
    fb.fold_bar(&bars(&[MIN], &[2.0]), 0, &mut budget).unwrap();
    fb.fold_bar(&bars(&[MIN], &[3.0]), 0, &mut budget).unwrap();
    assert_eq!(stamps_of(&fb), vec![0, MIN]);
    assert_eq!(volumes(&fb), vec![1.0, 3.0]);
    assert!(fb.fold_bar(&bars(&[0], &[9.0]), 0, &mut budget).is_err());
    assert_eq!(volumes(&fb), vec![1.0, 3.0]);
}

#[test]
fn select_projects_every_bar() {
    let mut budget = MemoryBudget::tracked();
    let two = DataFrame::new(
        vec!["close".into(), "volume".into()],
        vec![Column::f64(vec![1.0, 2.0]), Column::f64(vec![3.0, 4.0])],
        Some(Index::new(None, IndexKind::Datetime(vec![0, MIN].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let mut fb = FormingBar::from_bars(two, TimeFrame::Min5, AggSpec::ohlcv(), &mut budget).unwrap();
    let row = fb.refold(&mut budget).unwrap();
    let projected = fb
        .projected(&row.project_funded(&["volume".to_string()], 0, row.height(), &budget).unwrap(), &mut budget)
        .unwrap();
    assert_eq!(projected.bars().unwrap().names(), &["volume".to_string()]);
    assert_eq!(volumes(&projected), vec![3.0, 4.0]);
}

#[test]
fn the_open_period_keeps_no_superseded_bar() {
    let first_two = ohlcv_frame(
        &["2020-01-01 00:00:00", "2020-01-01 00:01:00"],
        &[10.0, 11.0],
        &[12.0, 30.0],
        &[9.0, 9.5],
        &[11.0, 12.0],
        &[10.0, 5.0],
    );
    let supersede = ohlcv_frame(
        &["2020-01-01 00:01:00"],
        &[12.0],
        &[13.0],
        &[9.5],
        &[12.5],
        &[7.0],
    );
    let last_wins = ohlcv_frame(
        &["2020-01-01 00:00:00", "2020-01-01 00:01:00"],
        &[10.0, 12.0],
        &[12.0, 13.0],
        &[9.0, 9.5],
        &[11.0, 12.5],
        &[10.0, 7.0],
    );

    let mut budget = MemoryBudget::tracked();
    let mut cum = Cumulator::new(TimeFrame::Min5, AggSpec::ohlcv());
    cum.append(&first_two, &mut budget).unwrap();
    cum.append(&supersede, &mut budget).unwrap();
    let snapshot = cum.frame(&mut budget).unwrap();
    let batch = Cumulator::from_frame(&last_wins, TimeFrame::Min5, AggSpec::ohlcv())
        .unwrap()
        .into_frame(&mut budget)
        .unwrap();
    assert!(snapshot.equals(&batch));

    // Re-sending 00:01 again produces the batch of the last-wins feed and keeps only 2 bars.
    let resend = ohlcv_frame(
        &["2020-01-01 00:01:00"],
        &[12.0],
        &[13.5],
        &[9.5],
        &[12.9],
        &[8.0],
    );
    cum.append(&resend, &mut budget).unwrap();
    let out = cum.frame(&mut budget).unwrap();
    assert_eq!(out.column("high").unwrap().as_f64().unwrap(), &[13.5][..]);
    assert_eq!(out.column("volume").unwrap().as_f64().unwrap(), &[18.0][..]);

    let (_, forming) = cum.into_parts(&mut budget).unwrap();
    let open = forming.unwrap();
    assert_eq!(open.bars().unwrap().height(), 2);
    assert_eq!(
        open.bars()
            .unwrap()
            .column("high")
            .unwrap()
            .as_f64()
            .unwrap(),
        &[12.0, 13.5][..]
    );
}
