//! Lifecycle tests for `FormingBar` and `Cumulator`: folding, resending,
//! rollover, refold, column projection, and cumulator handoff.

mod support;
use support::forming_bar::{capture_batch, checkpoint, restore_raw_period};
use support::{
    ar7_capped_budget, ar7_capped_budget_with_quantum, ar7_tracked_budget, assert_ar7_cap_bounded,
    assert_ar7_reclaimed,
};

use volas_core::budget::MemoryBudget;
use volas_core::{datetime, Column, DataFrame, Index, IndexKind, Tz, VolasError};
use volas_time::{CombineOp, AggSpec, Cumulator, FoldOutcome, FormingBar, TimeFrame};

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
    let mut budget = MemoryBudget::tracked();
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
    let mut budget = MemoryBudget::tracked();
    let bars = bar_frame(
        &["2024-01-01 00:00:00", "2024-01-01 00:02:00"],
        &[10.0, 11.0],
        &[15.0, 17.0],
        &[8.0, 9.0],
        &[12.0, 16.0],
        &[40.0, 60.0],
    );
    let mut fb = restore_raw_period(TimeFrame::Min5, AggSpec::ohlcv(), &bars, &mut budget).unwrap();

    // Refold computes the aggregate from the open bars.
    let row = fb.refold(&mut budget).unwrap();
    assert_eq!(row.column("volume").unwrap().as_f64().unwrap()[0], 100.0);

    // Explicit rollover rejects same-period bar and accepts later-period bar.
    let same_period = bar_frame(&["2024-01-01 00:03:00"], &[1.0], &[1.0], &[1.0], &[1.0], &[1.0]);
    assert!(matches!(fb.rollover(&same_period, 0, &mut budget), Err(volas_time::TimeError::Core(VolasError::Value(_)))));

    let later = bar_frame(&["2024-01-01 00:10:00"], &[20.0], &[22.0], &[19.0], &[21.0], &[5.0]);
    let rolled = fb.rollover(&later, 0, &mut budget).unwrap();
    assert_eq!(rolled.column("open").unwrap().as_f64().unwrap()[0], 20.0);

    // Column projection preserves open bars and filters spec.
    let kept = rolled.project_funded(&["close".into(), "volume".into()], 0, rolled.height(), &budget).unwrap();
    let projected = fb.projected(&kept, &mut budget).unwrap();
    assert_eq!(projected.bars().unwrap().names(), &["close", "volume"]);
    assert_eq!(projected.time_frame(), TimeFrame::Min5);
    assert!(projected.empty_raw_seed().is_none());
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
    let mut budget = MemoryBudget::tracked();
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
    let mut budget = MemoryBudget::tracked();
    let mut forming = FormingBar::seeded(TimeFrame::Min5, AggSpec::ohlcv(), &bars, &mut budget).unwrap();
    assert_eq!(forming.last_ts(), Some(datetime::parse_ns("2024-01-01 00:05:00").unwrap()));

    let mut mapping = HashMap::new();
    mapping.insert("volume".to_string(), "vol".to_string());
    let renamed = forming.renamed(&mapping, &mut budget).unwrap();
    assert!(renamed.bars().unwrap().has_column("vol"));

    let mut rezone_budget = ar7_tracked_budget();
    let rezoned = forming
        .rezoned(&bars, &mut rezone_budget, |b, _| b.tz_convert(Tz::Utc))
        .unwrap()
        .expect("still on grid");
    assert_eq!(rezoned.bars().unwrap().height(), 1);
    assert!(rezone_budget.report().reserved_bytes > 0);
    let source_floor = rezone_budget.report().reserved_bytes;
    drop(rezoned);
    assert!(rezone_budget.report().reserved_bytes < source_floor);
    assert_ar7_reclaimed(&rezone_budget, source_floor);

    let fine = bar_frame(
        &["2024-01-01 00:06:00", "2024-01-01 00:10:00"],
        &[21.0, 30.0],
        &[26.0, 35.0],
        &[16.0, 25.0],
        &[22.0, 31.0],
        &[25.0, 40.0],
    );
    let mut budget = MemoryBudget::tracked();
    let (rows, replaces_forming) = capture_batch(&mut forming, &fine, &Tz::Utc, None, &mut budget)
        .unwrap();
    assert!(replaces_forming);
    assert_eq!(rows.height(), 2);
    assert_eq!(rows.column("volume").unwrap().get_f64(0), 75.0);
    assert_eq!(rows.column("volume").unwrap().get_f64(1), 40.0);

    let stale = bar_frame(
        &["2024-01-01 00:01:00"],
        &[1.0],
        &[2.0],
        &[0.5],
        &[1.5],
        &[1.0],
    );
    assert!(capture_batch(&mut forming, &stale, &Tz::Utc, None, &mut budget).is_err());
    assert_eq!(forming.last_ts(), Some(datetime::parse_ns("2024-01-01 00:10:00").unwrap()));
}

#[test]
fn derived_periods_attach_to_the_destination_budget_and_refund_on_drop() {
    use std::collections::HashMap;

    let grid = TimeFrame::Min5;
    let last_ts = 300_000_000_000;
    let mapping = HashMap::from([("label".to_owned(), "name".to_owned())]);
    for entry in ["renamed", "relabelled", "reseeded", "seeded", "restored", "cumulated"] {
        let spec = AggSpec::new(CombineOp::Replace, []);
        let index = Index::new(None, IndexKind::Datetime(vec![0, 300_000_000_000].into(), Tz::Utc)).unwrap();
        let display = DataFrame::new(
            vec!["label".into()],
            vec![Column::str(vec!["a".repeat(4_096), "b".repeat(4_096)])],
            Some(index),
        ).unwrap();
        let mut source_budget = ar7_tracked_budget();
        let source = FormingBar::seeded(grid, spec.clone(), &display, &mut source_budget).unwrap();
        let source_bytes = source_budget.report().reserved_bytes;
        let create = |entry, budget: &mut MemoryBudget| -> Result<FormingBar, volas_time::TimeError> {
            match entry {
                "renamed" => source.renamed(&mapping, budget).map_err(Into::into),
                "relabelled" => source.relabelled(&display, budget).map(Option::unwrap),
                "reseeded" => source.reseeded(&display, budget),
                "seeded" => FormingBar::seeded(grid, spec.clone(), &display, budget),
                "restored" => checkpoint(&source, &display, budget),
                "cumulated" => restore_raw_period(grid, spec.clone(), source.bars().unwrap(), budget),
                _ => unreachable!(),
            }
        };
        let mut budget = ar7_capped_budget(4_095);
        assert!(matches!(create(entry, &mut budget), Err(volas_time::TimeError::Core(VolasError::Memory(_)))), "{entry}");
        assert_eq!(budget.report().reserved_bytes, 0, "{entry}");
        assert!(budget.report().refusal_count >= 1, "{entry}");
        let mut budget = ar7_capped_budget_with_quantum(32_768, 64);
        let derived = create(entry, &mut budget).unwrap();
        assert_eq!(derived.last_ts(), Some(last_ts), "{entry}");
        assert_eq!(derived.bars().unwrap().height(), 1, "{entry}");
        assert!(budget.report().reserved_bytes >= 4_096 + 2 * 4 + 8, "{entry}");
        assert_ar7_cap_bounded(&budget);
        drop(derived);
        assert_eq!(source_budget.report().reserved_bytes, source_bytes, "{entry}");
        // M13: dropping the derived serving object refunds its destination ledger immediately.
        assert_ar7_reclaimed(&budget, 4_096);
        drop((source, display, spec));
        assert_ar7_reclaimed(&source_budget, 1);
    }
}

#[test]
fn readonly_numeric_slab_is_admitted_once_by_forming_bar() {
    let rows = 500;
    let width = 20;
    let frame = DataFrame::new(
        (0..width).map(|col| format!("x{col}")).collect(),
        (0..width).map(|col| Column::f64(vec![col as f64 + 1.0; rows])).collect(),
        Some(Index::new(None, IndexKind::Datetime(
            (0..rows as i64).map(|row| row * 1_000_000_000).collect::<Vec<_>>().into(),
            Tz::Utc,
        )).unwrap()),
    ).unwrap();
    let slab = frame
        .slice_rows_funded(0, rows, volas_core::SliceMode::ReadOnly, &MemoryBudget::tracked())
        .unwrap();
    let mut budget = ar7_capped_budget_with_quantum(500_000, 64);
    let mut forming = FormingBar::from_bars(
        slab, TimeFrame::Day1, AggSpec::new(CombineOp::Sum, []), &mut budget,
    ).unwrap();
    // Each input value and label is an f64/i64 word. The packed values
    // occupy one allocation regardless of the number of column views.
    let expected_floor = ((1 + width) * rows * 8) as u64;
    assert!(budget.report().reserved_bytes >= expected_floor);
    assert_ar7_cap_bounded(&budget);
    let row = forming.refold(&mut budget).unwrap();
    for col in 0..width {
        assert_eq!(row.columns()[col].get_f64(0), rows as f64 * (col as f64 + 1.0));
    }
    drop((forming, row, frame));
    assert_ar7_reclaimed(&budget, expected_floor);
}

// A signed net count detects freed live storage as well as leaked allocations.
