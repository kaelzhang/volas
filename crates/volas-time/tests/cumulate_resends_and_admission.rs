//! Resend (last-wins) and admission (NaT, disorder, malformed schema) tests for Cumulator.

mod support;
use support::{ar7_capped_budget_with_quantum, assert_ar7_cap_bounded, assert_ar7_reclaimed};

use volas_core::budget::MemoryBudget;
use volas_core::{datetime, Column, DataFrame, Index, IndexKind, Result, Tz, VolasError};
use volas_time::{AggSpec, Cumulator, TimeFrame};

fn ohlcv_frame(
    ts: &[&str],
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
) -> DataFrame {
    let ns: Vec<i64> = ts.iter().map(|s| datetime::parse_ns(s).unwrap()).collect();
    let idx = Index::new(None, IndexKind::Datetime(ns.into(), Tz::Utc)).unwrap();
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
            Column::f64(volume.to_vec()),
        ],
        Some(idx),
    )
    .unwrap()
}

fn volume_frame(ts: Vec<i64>, values: Vec<i64>) -> Result<DataFrame> {
    let idx = Index::new(Some("time".into()), IndexKind::Datetime(ts.into(), Tz::Utc))?;
    DataFrame::new(vec!["volume".into()], vec![Column::i64(values)], Some(idx))
}

#[test]
fn dedup_keeps_last_same_timestamp() {
    // Two bars share 00:00:00 — the later one (open 99, volume 7) overrides the first.
    let first = ohlcv_frame(
        &["2020-01-01 00:00:00"],
        &[10.0],
        &[15.0],
        &[5.0],
        &[11.0],
        &[100.0],
    );
    let follow = ohlcv_frame(
        &["2020-01-01 00:00:00", "2020-01-01 00:01:00"],
        &[99.0, 12.0],
        &[99.0, 17.0],
        &[99.0, 7.0],
        &[99.0, 13.0],
        &[7.0, 100.0],
    );
    let mut budget = MemoryBudget::tracked();
    let mut cum = Cumulator::from_frame(&first, TimeFrame::Min5, AggSpec::ohlcv()).unwrap();
    cum.append(&follow, &mut budget).unwrap();
    let out = cum.into_frame(&mut budget).unwrap();
    assert_eq!(out.height(), 1);
    // volume = 7 (dup kept) + 100 = 107, not 100 + 7 + 100
    assert_eq!(out.column("volume").unwrap().as_f64().unwrap()[0], 107.0);
    // open = first kept = the second 00:00 bar's open (99)
    assert_eq!(out.column("open").unwrap().as_f64().unwrap()[0], 99.0);
}

#[test]
fn raw_resends_are_last_wins_before_frame_construction() {
    let first = volume_frame(vec![0], vec![100]).unwrap();
    let next = volume_frame(vec![0, 60_000_000_000], vec![7, 2]).unwrap();
    let mut budget = MemoryBudget::tracked();
    let mut cum = Cumulator::from_frame(&first, TimeFrame::Min5, AggSpec::ohlcv()).unwrap();
    cum.append(&next, &mut budget).unwrap();
    assert_eq!(
        cum.last(&mut budget).unwrap().unwrap().columns()[0].as_i64().unwrap(),
        &[9]
    );
    assert_eq!(cum.forming_bar().unwrap().bars().unwrap().height(), 2);

    cum.append(&volume_frame(vec![60_000_000_000], vec![5]).unwrap(), &mut budget)
        .unwrap();
    cum.append(&volume_frame(vec![60_000_000_000], vec![8]).unwrap(), &mut budget)
        .unwrap();
    assert_eq!(
        cum.last(&mut budget).unwrap().unwrap().columns()[0].as_i64().unwrap(),
        &[15]
    );
    assert_eq!(cum.frame(&mut budget).unwrap().index().name(), Some("time"));
}

#[test]
fn raw_admission_rejects_nat_disorder_and_malformed_schema() {
    // NaT timestamp is rejected with a Value error mentioning NaT.
    let nat_err = volume_frame(vec![i64::MIN], vec![1]).unwrap_err();
    assert!(
        matches!(nat_err, VolasError::Value(_)),
        "unexpected error: {nat_err:?}"
    );
    assert!(
        nat_err.to_string().contains("NaT"),
        "unexpected message: {nat_err}"
    );

    // Out-of-order timestamps in a single batch are rejected as non-monotonic.
    let order_err = volume_frame(vec![2, 1], vec![1, 2]).unwrap_err();
    assert!(
        matches!(order_err, VolasError::Value(_)),
        "unexpected error: {order_err:?}"
    );
    assert!(
        order_err.to_string().contains("monotonic"),
        "unexpected message: {order_err}"
    );

    // Out-of-order append through Cumulator is also rejected as non-monotonic / out-of-order.
    let mut budget = MemoryBudget::tracked();
    let mut cum = Cumulator::from_frame(
        &volume_frame(vec![2], vec![1]).unwrap(),
        TimeFrame::Min5,
        AggSpec::ohlcv(),
    )
    .unwrap();
    let append_order_err = cum
        .append(&volume_frame(vec![1], vec![2]).unwrap(), &mut budget)
        .unwrap_err();
    assert!(
        matches!(append_order_err, volas_time::TimeError::Core(VolasError::Value(_))),
        "unexpected error: {append_order_err:?}"
    );
    assert!(
        append_order_err.to_string().contains("out-of-order")
            || append_order_err.to_string().contains("increases")
            || append_order_err.to_string().contains("monotonic"),
        "unexpected message: {append_order_err}"
    );

    // Mismatched column/index length and duplicate timestamps in a single batch are rejected.
    assert!(volume_frame(vec![0, 0], vec![1]).is_err());
    assert!(volume_frame(vec![0, 1], vec![1]).is_err());

    // Duplicate column names are rejected.
    let dup_cols = DataFrame::new(
        vec!["v".into(), "v".into()],
        vec![Column::i64(vec![1]); 2],
        Some(Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap()),
    );
    assert!(dup_cols.is_err());

    // Non-datetime index is rejected by Cumulator.
    let non_dt = DataFrame::new(vec!["volume".into()], vec![Column::i64(vec![1])], None).unwrap();
    assert!(matches!(
        Cumulator::from_frame(&non_dt, TimeFrame::Min5, AggSpec::ohlcv()),
        Err(volas_time::TimeError::Core(VolasError::DType(_)))
    ));

    // Empty valid datetime input produces an empty cumulated frame.
    let empty = volume_frame(vec![], vec![]).unwrap();
    assert_eq!(
        Cumulator::from_frame(&empty, TimeFrame::Min5, AggSpec::ohlcv())
            .unwrap()
            .into_frame(&mut budget)
            .unwrap()
            .height(),
        0
    );
}

#[test]
fn refusal_during_resend_preserves_the_published_frame_and_allows_retry() {
    let mut budget = ar7_capped_budget_with_quantum(64 * 1024, 64);
    let seed = volume_frame(vec![0, 1], vec![10, 20]).unwrap();
    let mut cum =
        Cumulator::from_frame_in_budget(&seed, TimeFrame::Sec1, AggSpec::ohlcv(), &mut budget)
            .unwrap();
    let prior = cum.frame(&mut budget).unwrap();
    let remaining = budget.limit() - budget.report().reserved_bytes;
    let pressure = budget
        .try_reserve(u128::from(remaining), "held snapshot capacity")
        .unwrap();
    let resend = volume_frame(vec![1, 2], vec![30, 40]).unwrap();
    assert!(matches!(
        cum.append(&resend, &mut budget),
        Err(volas_time::TimeError::Core(VolasError::Memory(_)))
    ));
    assert_eq!(budget.report().reserved_bytes, budget.limit());
    assert!(budget.report().refusal_count >= 1);
    assert_ar7_cap_bounded(&budget);
    assert_eq!(
        cum.forming_bar()
            .unwrap()
            .bars()
            .unwrap()
            .columns()[0]
            .as_i64()
            .unwrap(),
        [10, 20]
    );
    drop(pressure);
    cum.append(&resend, &mut budget).unwrap();
    assert_eq!(prior.columns()[0].as_i64().unwrap(), [30]);
    assert_eq!(
        cum.last(&mut budget).unwrap().unwrap().columns()[0]
            .as_i64()
            .unwrap(),
        [80]
    );
    drop((prior, cum, seed, resend));
    assert_ar7_reclaimed(&budget, 1);
}
