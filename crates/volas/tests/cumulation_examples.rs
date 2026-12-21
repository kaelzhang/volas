mod support;

use std::mem::size_of;

use support::{ar7_capped_budget, ar7_capped_budget_with_quantum, ar7_tracked_budget};
use volas::directive::{execute, parse, ServiceError};
use volas::time::{cumulate, AggSpec, Cumulator};
use volas::{
    frame_to_csv_string_funded, Column, DataFrame, HeldString, Index, IndexKind, IndicatorOptions,
    NanPolicy, TimeFrame, Tz, VolasError, WriteCsvOptions,
};

fn utc_index(labels: Vec<i64>) -> Index {
    Index::new(Some("time".into()), IndexKind::Datetime(labels.into(), Tz::Utc)).unwrap()
}

// Input used in both facade guides.
fn utc_minute_bars() -> DataFrame {
    let index = utc_index(vec![0, 60_000_000_000, 300_000_000_000, 360_000_000_000]);
    DataFrame::new(
        vec!["open".into(), "high".into(), "low".into(), "close".into(), "volume".into()],
        vec![
            Column::f64(vec![10.0, 11.0, 20.0, 21.0]),
            Column::f64(vec![12.0, 15.0, 24.0, 23.0]),
            Column::f64(vec![9.0, 8.0, 19.0, 18.0]),
            Column::f64(vec![11.0, 14.0, 22.0, 21.0]),
            Column::f64(vec![2.0, 3.0, 5.0, 7.0]),
        ],
        Some(index),
    ).unwrap()
}

fn assert_utc_five_minute_bars(bars: &DataFrame) {
    let IndexKind::Datetime(labels, Tz::Utc) = bars.index().kind() else {
        panic!("expected a UTC DatetimeIndex");
    };
    assert_eq!(labels.as_slice(), &[0, 300_000_000_000]);
    assert_eq!(bars.column("open").unwrap().as_f64().unwrap(), &[10.0, 20.0]);
    assert_eq!(bars.column("high").unwrap().as_f64().unwrap(), &[15.0, 24.0]);
    assert_eq!(bars.column("low").unwrap().as_f64().unwrap(), &[8.0, 18.0]);
    assert_eq!(bars.column("close").unwrap().as_f64().unwrap(), &[14.0, 21.0]);
    assert_eq!(bars.column("volume").unwrap().as_f64().unwrap(), &[5.0, 12.0]);
}

#[test]
fn batch_and_budgeted_cumulation_produce_utc_five_minute_ohlcv() {
    let fine = utc_minute_bars();
    let spec = AggSpec::ohlcv();
    let batch = cumulate(&fine, TimeFrame::Min5, &spec).unwrap();
    assert_utc_five_minute_bars(&batch);

    let mut budget = ar7_capped_budget_with_quantum(1 << 20, 4096);
    let live = Cumulator::from_frame_in_budget(&fine, TimeFrame::Min5, spec, &mut budget).unwrap();
    // The open bucket alone holds two rows of five f64 values each.
    let retained = budget.report().reserved_bytes;
    assert!(u128::from(retained) >= 2 * 5 * size_of::<f64>() as u128);

    let mut tight = ar7_capped_budget(1);
    assert!(matches!(live.frame(&mut tight), Err(VolasError::Memory(_))));
    assert_eq!((budget.report().reserved_bytes, tight.report().reserved_bytes), (retained, 0));
    assert!(tight.report().refusal_count >= 1);

    let streamed = live.into_frame(&mut budget).unwrap();
    assert_utc_five_minute_bars(&streamed);
    assert!(budget.report().reserved_bytes > 0);
    drop(streamed);
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn cumulation_reports_memory_refusal_and_integer_overflow_separately() {
    let fine = utc_minute_bars();
    let mut tight = ar7_capped_budget(1);
    assert!(matches!(
        Cumulator::from_frame_in_budget(&fine, TimeFrame::Min5, AggSpec::ohlcv(), &mut tight),
        Err(volas::time::TimeError::Core(VolasError::Memory(_)))
    ));
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 1);

    // The first bucket closes with a mathematical volume of i64::MAX + 1.
    let overflowing = DataFrame::new(
        vec!["volume".into()],
        vec![Column::i64(vec![i64::MAX, 1, 0])],
        Some(utc_index(vec![0, 60_000_000_000, 300_000_000_000])),
    ).unwrap();
    let mut budget = ar7_capped_budget_with_quantum(1 << 20, 4096);
    assert!(matches!(
        Cumulator::from_frame_in_budget(&overflowing, TimeFrame::Min5, AggSpec::ohlcv(), &mut budget),
        Err(volas::time::TimeError::Core(VolasError::Overflow(_)))
    ));
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn directive_parse_distinguishes_syntax_from_command_and_argument_errors() {
    assert!(matches!(parse("ma:)"), Err(volas::directive::DirectiveError::Parse(_))));
    for source in [
        "ma:", "unknown_indicator:5", "linearreg:1", "supertrend:0,3",
        "stoch_momentum:0,3,3", "adosc:0,10", "kdj.k:0,3,3",
    ] {
        assert!(matches!(parse(source), Err(volas::directive::DirectiveError::Directive(_))), "{source}");
    }
}

#[test]
fn directive_execute_reports_missing_operand_dtype_precision_and_nan_errors() {
    let frame = |name: &str, column: Column| {
        DataFrame::new(vec![name.into()], vec![column], None).unwrap()
    };
    let ma = parse("ma:5").unwrap();
    let options = IndicatorOptions::default();
    let absent = frame("open", Column::f64(vec![1.0; 30]));
    assert!(matches!(execute(&absent, &ma, options), Err(ServiceError::MissingInput { column }) if column == "close"));

    let text = frame("close", Column::str(vec!["1".to_owned(); 30]));
    assert!(matches!(execute(&text, &ma, options), Err(ServiceError::Core(VolasError::DType(_)))));

    let wide = frame("close", Column::i64(vec![9_007_199_254_740_993; 30]));
    assert!(matches!(execute(&wide, &ma, options), Err(ServiceError::Core(VolasError::PrecisionLoss(_)))));

    let mut values = vec![1.0; 30];
    values[10] = f64::NAN;
    let nan = frame("close", Column::f64(values));
    let raise = IndicatorOptions { nan_policy: NanPolicy::Raise, ..options };
    assert!(matches!(execute(&nan, &ma, raise), Err(ServiceError::Core(VolasError::Value(_)))));
}

#[test]
fn empty_cumulation_seeds_the_first_published_coarse_row() {
    let mut budget = ar7_tracked_budget();
    for rollover in [false, true] {
        let empty = DataFrame::new(
            vec!["x".into()], vec![Column::i64(vec![])], Some(utc_index(vec![])),
        ).unwrap();
        let fine = DataFrame::new(
            vec!["x".into()], vec![Column::i64(vec![42])], Some(utc_index(vec![60_000_000_000])),
        ).unwrap();
        let cum = Cumulator::from_frame_in_budget(&empty, TimeFrame::Min5, AggSpec::ohlcv(), &mut budget).unwrap();
        let (closed, forming) = cum.into_parts(&mut budget).unwrap();
        assert_eq!(closed.height(), 0);
        let mut forming = forming.unwrap();
        assert_eq!(forming.open_key(), None);
        let row = if rollover {
            forming.rollover(&fine, 0, &mut budget).unwrap()
        } else {
            let volas::time::FoldOutcome::Updated { row, replaced_last_fine: false } =
                forming.fold_bar(&fine, 0, &mut budget).unwrap()
            else { panic!("empty seed must publish its first row"); };
            row
        };
        assert_eq!(forming.open_key(), Some(0));
        assert_eq!(row.height(), 1);
        assert_eq!(row.index().name(), Some("time"));
        let IndexKind::Datetime(labels, Tz::Utc) = row.index().kind() else { panic!("expected UTC labels"); };
        assert_eq!(labels.as_slice(), &[0]);
        assert!(row.columns()[0].is_valid(0));
        assert_eq!(row.columns()[0].as_i64().unwrap(), [42]);
        assert!(budget.report().reserved_bytes > 0);
        drop(closed);
        drop(forming);
        assert!(budget.report().reserved_bytes > 0);
        drop(row);
        drop(empty);
        drop(fine);
        assert_eq!(budget.report().reserved_bytes, 0);
    }
}

#[test]
fn held_csv_string_stays_charged_across_competing_reservation_and_refunds_on_drop() {
    let frame = utc_minute_bars();
    let budget = ar7_capped_budget_with_quantum(1 << 16, 64);
    let csv: HeldString =
        frame_to_csv_string_funded(&frame, &WriteCsvOptions::default(), &budget).unwrap();
    assert!(csv.as_str().contains("open,high,low,close,volume"));
    let csv_reserved = budget.report().reserved_bytes;
    assert!(csv_reserved >= csv.len() as u64);

    let competing = budget.try_reserve(1024, "competing reservation").unwrap();
    assert!(budget.report().reserved_bytes >= csv_reserved + 1024);
    drop(competing);
    assert_eq!(budget.report().reserved_bytes, csv_reserved);
    drop(csv);
    assert_eq!(budget.report().reserved_bytes, 0);
}
