//! Boundary contract tests for `FormingBar::validate_against`,
//! `FormingBar::check_coarsen`, and non-erased `TimeError` propagation.

use volas_core::budget::MemoryBudget;
use volas_core::{Column, CombineOp, DataFrame, Index, IndexKind, Tz, VolasError};
use volas_time::{aggregate_period, cumulate, AggSpec, Cumulator, FormingBar, TimeError, TimeFrame};

const BASE_NS: i64 = 1_767_225_600_000_000_000; // 2026-01-01T00:00:00Z
const MIN_NS: i64 = 60_000_000_000;

fn dt_index(minutes: &[i64], tz: Tz) -> Index {
    let labels: Vec<i64> = minutes.iter().map(|&m| BASE_NS + m * MIN_NS).collect();
    Index::new(None, IndexKind::Datetime(labels.into(), tz)).expect("datetime index")
}

fn close_frame(minutes: &[i64], tz: Tz) -> DataFrame {
    let values: Vec<f64> = (1..=minutes.len()).map(|v| v as f64).collect();
    DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(values)],
        Some(dt_index(minutes, tz)),
    )
    .expect("close frame")
}

#[test]
fn validate_against_accepts_matching_display_and_rejects_column_grid_and_period_mismatches() {
    let mut budget = MemoryBudget::tracked();
    let fine = close_frame(&[0, 1, 2], Tz::Utc);
    let spec = AggSpec::ohlcv();
    let display = cumulate(&fine, TimeFrame::Min5, &spec).expect("cumulate");
    let forming = FormingBar::from_bars(fine, TimeFrame::Min5, spec, &mut budget).expect("forming");

    forming
        .validate_against(&display)
        .expect("matching display must validate");

    // Mismatched column schema
    let wrong_col = DataFrame::new(
        vec!["price".into()],
        vec![Column::f64(vec![3.0])],
        Some(dt_index(&[0], Tz::Utc)),
    )
    .expect("wrong_col");
    assert!(matches!(
        forming.validate_against(&wrong_col),
        Err(TimeError::InvalidFormingBar(_))
    ));

    // Mismatched timezone
    let wrong_tz = close_frame(&[0], Tz::Naive);
    assert!(matches!(
        forming.validate_against(&wrong_tz),
        Err(TimeError::InvalidFormingBar(_))
    ));

    // Off-grid display label (1 minute is not on the 5-minute grid)
    let off_grid = close_frame(&[1], Tz::Utc);
    assert!(matches!(
        forming.validate_against(&off_grid),
        Err(TimeError::LabelOffGrid {
            interval: TimeFrame::Min5,
            ..
        })
    ));

    // On-grid label belonging to a different period than the open forming bar
    let wrong_period = close_frame(&[5], Tz::Utc);
    assert!(matches!(
        forming.validate_against(&wrong_period),
        Err(TimeError::InvalidFormingBar(_))
    ));

    // Empty display cannot match an open forming bar
    let empty_display = close_frame(&[], Tz::Utc);
    assert!(matches!(
        forming.validate_against(&empty_display),
        Err(TimeError::InvalidFormingBar(_))
    ));

    // Mismatched display dtype for a column
    let wrong_dtype = DataFrame::new(
        vec!["close".into()],
        vec![Column::str(vec!["bad".into()])],
        Some(dt_index(&[0], Tz::Utc)),
    )
    .expect("wrong_dtype");
    assert!(matches!(
        forming.validate_against(&wrong_dtype),
        Err(TimeError::Core(VolasError::DType(_)))
    ));
}

#[test]
fn check_coarsen_rejects_day3_to_month1_and_accepts_compatible_targets() {
    let mut budget = MemoryBudget::tracked();
    let fine = close_frame(&[0], Tz::Utc);
    let forming = FormingBar::from_bars(fine, TimeFrame::Day3, AggSpec::ohlcv(), &mut budget)
        .expect("Day3 forming");

    forming
        .check_coarsen(TimeFrame::Day3)
        .expect("identity coarsen must succeed");

    assert!(matches!(
        forming.check_coarsen(TimeFrame::Month1),
        Err(TimeError::CoarsenIncompatible {
            from: TimeFrame::Day3,
            to: TimeFrame::Month1,
        })
    ));
    assert!(matches!(
        forming.check_coarsen(TimeFrame::Week1),
        Err(TimeError::CoarsenIncompatible {
            from: TimeFrame::Day3,
            to: TimeFrame::Week1,
        })
    ));
    assert!(matches!(
        forming.check_coarsen(TimeFrame::Day1),
        Err(TimeError::CoarsenIncompatible {
            from: TimeFrame::Day3,
            to: TimeFrame::Day1,
        })
    ));

    let fine_5m = close_frame(&[0], Tz::Utc);
    let forming_5m = FormingBar::from_bars(fine_5m, TimeFrame::Min5, AggSpec::ohlcv(), &mut budget)
        .expect("Min5 forming");
    forming_5m
        .check_coarsen(TimeFrame::Hour1)
        .expect("5m -> 1h must succeed");
    forming_5m
        .check_coarsen(TimeFrame::Month1)
        .expect("5m -> 1M must succeed");
}

#[test]
fn missing_override_column_is_preserved_as_time_error_not_erased() {
    let mut budget = MemoryBudget::tracked();
    let input = close_frame(&[0, 1], Tz::Utc);
    let mut spec = AggSpec::ohlcv();
    spec.set("volume", CombineOp::Sum);

    assert!(matches!(
        spec.check(&input),
        Err(TimeError::MissingOverrideColumn { ref column }) if column == "volume"
    ));
    assert!(matches!(
        cumulate(&input, TimeFrame::Min5, &spec),
        Err(TimeError::MissingOverrideColumn { ref column }) if column == "volume"
    ));
    assert!(matches!(
        Cumulator::from_frame(&input, TimeFrame::Min5, spec.clone()),
        Err(TimeError::MissingOverrideColumn { ref column }) if column == "volume"
    ));
    assert!(matches!(
        aggregate_period(&input, &spec, TimeFrame::Min5, &Tz::Utc),
        Err(TimeError::MissingOverrideColumn { ref column }) if column == "volume"
    ));
    assert!(matches!(
        FormingBar::from_bars(input, TimeFrame::Min5, spec, &mut budget),
        Err(TimeError::MissingOverrideColumn { ref column }) if column == "volume"
    ));
}
