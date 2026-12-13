use volas_core::{
    datetime, Column, DType, DataFrame, Index, IndexKind, MemoryBudget, Tz, ValueConflict,
    VolasError,
};
use volas_time::{Agg, AggSpec, Cumulator, FoldOutcome, FormingBar, RestoredOpenMeta, TimeFrame};

fn bar_frame(stamps: &[&str], open: &[f64], high: &[f64], low: &[f64], close: &[f64], vol: &[f64]) -> DataFrame {
    let idx: Vec<i64> = stamps.iter().map(|s| datetime::parse_ns(s).unwrap()).collect();
    DataFrame::new(
        vec!["open".into(), "high".into(), "low".into(), "close".into(), "volume".into()],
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

#[test]
fn forming_bar_fold_bar_updates_revises_and_rolls_over() {
    let mut budget = MemoryBudget::host_default();
    let seed = bar_frame(&["2024-01-01 00:00:00"], &[10.0], &[15.0], &[9.0], &[12.0], &[100.0]);
    let mut fb = FormingBar::from_bars(seed, TimeFrame::Min5, AggSpec::ohlcv(), &mut budget).unwrap();

    assert_eq!(fb.time_frame(), TimeFrame::Min5);
    assert_eq!(fb.open_key(), Some(datetime::parse_ns("2024-01-01 00:00:00").unwrap()));
    assert_eq!(fb.last_ts(), Some(datetime::parse_ns("2024-01-01 00:00:00").unwrap()));

    // Same-period append.
    let bar2 = bar_frame(&["2024-01-01 00:01:00"], &[12.0], &[20.0], &[8.0], &[18.0], &[50.0]);
    match fb.fold_bar(&bar2, 0, &mut budget).unwrap() {
        FoldOutcome::Updated { row, replaced_last_fine } => {
            assert!(!replaced_last_fine);
            assert_eq!(row.column("open").unwrap().as_f64().unwrap()[0], 10.0);
            assert_eq!(row.column("high").unwrap().as_f64().unwrap()[0], 20.0);
            assert_eq!(row.column("low").unwrap().as_f64().unwrap()[0], 8.0);
            assert_eq!(row.column("close").unwrap().as_f64().unwrap()[0], 18.0);
            assert_eq!(row.column("volume").unwrap().as_f64().unwrap()[0], 150.0);
        }
        FoldOutcome::RolledOver { .. } => panic!("expected same-period update"),
    }

    // Same-timestamp re-send revises the last fine bar without double-counting.
    let bar2_rev = bar_frame(&["2024-01-01 00:01:00"], &[12.0], &[16.0], &[9.5], &[14.0], &[75.0]);
    match fb.fold_bar(&bar2_rev, 0, &mut budget).unwrap() {
        FoldOutcome::Updated { row, replaced_last_fine } => {
            assert!(replaced_last_fine);
            assert_eq!(row.column("high").unwrap().as_f64().unwrap()[0], 16.0);
            assert_eq!(row.column("low").unwrap().as_f64().unwrap()[0], 9.0);
            assert_eq!(row.column("close").unwrap().as_f64().unwrap()[0], 14.0);
            assert_eq!(row.column("volume").unwrap().as_f64().unwrap()[0], 175.0);
        }
        FoldOutcome::RolledOver { .. } => panic!("expected re-send update"),
    }

    // Cross-period rollover closes previous period and emits new period row.
    let bar3 = bar_frame(&["2024-01-01 00:05:00"], &[30.0], &[35.0], &[29.0], &[33.0], &[10.0]);
    match fb.fold_bar(&bar3, 0, &mut budget).unwrap() {
        FoldOutcome::RolledOver { closed_key, new_row } => {
            assert_eq!(closed_key, datetime::parse_ns("2024-01-01 00:00:00").unwrap());
            assert_eq!(new_row.column("open").unwrap().as_f64().unwrap()[0], 30.0);
            assert_eq!(new_row.column("volume").unwrap().as_f64().unwrap()[0], 10.0);
        }
        FoldOutcome::Updated { .. } => panic!("expected rollover"),
    }
    assert_eq!(fb.open_key(), Some(datetime::parse_ns("2024-01-01 00:05:00").unwrap()));
}

#[test]
fn forming_bar_rollover_refold_and_select_columns() {
    let mut budget = MemoryBudget::host_default();
    let bars = bar_frame(
        &["2024-01-01 00:00:00", "2024-01-01 00:02:00"],
        &[10.0, 11.0],
        &[15.0, 17.0],
        &[8.0, 9.0],
        &[12.0, 16.0],
        &[40.0, 60.0],
    );
    let mut fb = FormingBar::from_cumulated(TimeFrame::Min5, AggSpec::ohlcv(), Some(bars), None).unwrap();

    // Refold computes the aggregate from the open bars.
    let row = fb.refold(&mut budget).unwrap();
    assert_eq!(row.column("volume").unwrap().as_f64().unwrap()[0], 100.0);

    // Explicit rollover rejects same-period bar and accepts later-period bar.
    let same_period = bar_frame(&["2024-01-01 00:03:00"], &[1.0], &[1.0], &[1.0], &[1.0], &[1.0]);
    assert!(matches!(fb.rollover(&same_period, 0, &mut budget), Err(VolasError::Value(_))));

    let later = bar_frame(&["2024-01-01 00:10:00"], &[20.0], &[22.0], &[19.0], &[21.0], &[5.0]);
    let rolled = fb.rollover(&later, 0, &mut budget).unwrap();
    assert_eq!(rolled.column("open").unwrap().as_f64().unwrap()[0], 20.0);

    // Column projection preserves open bars and filters spec.
    let kept = rolled.select(&["close".into(), "volume".into()]).unwrap();
    let projected = fb.projected(&kept, &mut budget).unwrap();
    assert_eq!(projected.bars().unwrap().names(), &["close", "volume"]);
    let snap = projected.snapshot();
    assert_eq!(snap.time_frame, TimeFrame::Min5);
    assert!(snap.open_bars.is_some());
    assert!(snap.empty_raw_seed.is_none());
}

#[test]
fn forming_bar_two_phase_restore_admission_and_from_restored() {
    let t0 = datetime::parse_ns("2024-01-01 00:00:00").unwrap();
    let t5 = datetime::parse_ns("2024-01-01 00:05:00").unwrap();
    let t_bad = datetime::parse_ns("2024-01-01 00:03:00").unwrap();

    // admit_labels accepts exact period starts and rejects off-grid labels with a structured conflict.
    assert_eq!(FormingBar::admit_labels(TimeFrame::Min5, &Tz::Utc, [t0, t5].into_iter()).unwrap(), Some(t5));
    let err = FormingBar::admit_labels(TimeFrame::Min5, &Tz::Utc, [t0, t_bad].into_iter()).unwrap_err();
    assert_eq!(
        err,
        VolasError::value_conflict(ValueConflict::LabelOffTimeFrameGrid {
            interval: "5m".into(),
            label: "2024-01-01 00:03:00+00:00".into(),
        })
    );
    assert_eq!(err.detail().as_ref(), "time_frame 5m: label 2024-01-01 00:03:00+00:00 is not a period start");

    let spec = AggSpec::new(Agg::Last, [("volume".into(), Agg::Sum)]);
    let main = DataFrame::new(
        vec!["close".into(), "volume".into()],
        vec![Column::f64(vec![10.0, 20.0]), Column::f64(vec![100.0, 50.0])],
        Some(Index::new(None, IndexKind::Datetime(vec![t0, t5].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let open = DataFrame::new(
        vec!["close".into(), "volume".into()],
        vec![Column::f64(vec![20.0]), Column::f64(vec![50.0])],
        Some(Index::new(None, IndexKind::Datetime(vec![t5 + 60_000_000_000].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();

    // Phase-1 header validation.
    let forming = FormingBar::admit_restored_header(
        true,
        Some(&Tz::Utc),
        Some(t5),
        &main,
        TimeFrame::Min5,
        &spec,
        true,
    )
    .unwrap();
    assert_eq!(forming, Some(t5));

    // Missing open bars when has_rows is true must fail.
    assert!(matches!(
        FormingBar::admit_restored_header(true, Some(&Tz::Utc), Some(t5), &main, TimeFrame::Min5, &spec, false),
        Err(VolasError::Value(_))
    ));

    // Phase-1 open meta validation.
    let meta = RestoredOpenMeta {
        spec: &spec,
        data_names: main.names(),
        data_dtypes: &[DType::F64, DType::F64],
        main_tz: &Tz::Utc,
        time_frame: TimeFrame::Min5,
        forming_key: forming,
        open_names: open.names(),
        open_dtypes: &[DType::F64, DType::F64],
        open_tz: Some(&Tz::Utc),
    };
    FormingBar::admit_restored_open_meta(&meta, [t5 + 60_000_000_000].into_iter()).unwrap();

    // Off-period open timestamp must fail.
    assert!(matches!(
        FormingBar::admit_restored_open_meta(&meta, [t0].into_iter()),
        Err(VolasError::Value(_))
    ));

    // Phase-2 full restoration.
    let restored = FormingBar::from_restored(&main, TimeFrame::Min5, spec, Some(open), None).unwrap();
    assert_eq!(restored.open_key(), Some(t5));
    assert_eq!(restored.raw_bars_or_seed().map(DataFrame::height), Some(1));
}

#[test]
fn cumulator_into_parts_hands_off_forming_bar() {
    let fine = bar_frame(
        &["2024-01-01 00:00:00", "2024-01-01 00:01:00", "2024-01-01 00:05:00"],
        &[10.0, 11.0, 20.0],
        &[15.0, 16.0, 25.0],
        &[5.0, 6.0, 15.0],
        &[11.0, 12.0, 21.0],
        &[100.0, 50.0, 10.0],
    );
    let mut budget = MemoryBudget::host_default();
    let cum = Cumulator::from_frame(&fine, TimeFrame::Min5, AggSpec::ohlcv()).unwrap();
    let (frame, forming) = cum.into_parts(&mut budget).unwrap();
    assert_eq!(frame.height(), 2);
    let forming = forming.unwrap();
    assert_eq!(forming.open_key(), Some(datetime::parse_ns("2024-01-01 00:05:00").unwrap()));
    assert_eq!(forming.bars().unwrap().height(), 1);
}


#[test]
fn forming_bar_seeded_rename_rezone_follow_and_fold_batch() {
    use std::collections::HashMap;

    let bars = bar_frame(
        &["2024-01-01 00:00:00", "2024-01-01 00:05:00"],
        &[10.0, 20.0],
        &[15.0, 25.0],
        &[5.0, 15.0],
        &[11.0, 21.0],
        &[100.0, 50.0],
    );
    let mut forming = FormingBar::seeded(TimeFrame::Min5, AggSpec::ohlcv(), &bars).unwrap();
    assert_eq!(forming.last_ts(), Some(datetime::parse_ns("2024-01-01 00:05:00").unwrap()));

    // Rename preserves open bars and remaps spec.
    let mut mapping = HashMap::new();
    mapping.insert("volume".to_string(), "vol".to_string());
    let renamed = forming.renamed(&mapping).unwrap();
    assert!(renamed.bars().unwrap().has_column("vol"));

    // Rezone to UTC keeps grid alignment.
    let rezoned = forming
        .rezoned(&bars, |b| b.tz_convert(Tz::Utc))
        .unwrap()
        .expect("still on grid");
    assert_eq!(rezoned.bars().unwrap().height(), 1);

    // fold_batch handles multi-bar same-period + rollover atomically.
    let fine = bar_frame(
        &["2024-01-01 00:06:00", "2024-01-01 00:10:00"],
        &[21.0, 30.0],
        &[26.0, 35.0],
        &[16.0, 25.0],
        &[22.0, 31.0],
        &[25.0, 40.0],
    );
    let mut budget = MemoryBudget::host_default();
    let (rows, replaces_forming) = forming
        .fold_batch(&fine, &Tz::Utc, None, &mut budget)
        .unwrap();
    assert!(replaces_forming);
    assert_eq!(rows.height(), 2);
    assert_eq!(rows.column("volume").unwrap().get_f64(0), 75.0);
    assert_eq!(rows.column("volume").unwrap().get_f64(1), 40.0);

    // Out-of-order bar is rejected without mutating state.
    let stale = bar_frame(
        &["2024-01-01 00:01:00"],
        &[1.0],
        &[2.0],
        &[0.5],
        &[1.5],
        &[1.0],
    );
    assert!(forming.fold_batch(&stale, &Tz::Utc, None, &mut budget).is_err());
    assert_eq!(forming.last_ts(), Some(datetime::parse_ns("2024-01-01 00:10:00").unwrap()));
}
