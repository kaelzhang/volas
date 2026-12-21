//! One-shot output owns its closed buffers, with room for the forming row.
#[path = "support/allocation.rs"]
mod allocation;
use allocation::measure;
use volas_core::budget::MemoryBudget;
use volas_core::{Column, DType, DataFrame, Index, Tz};
use volas_time::{cumulate, AggSpec, Cumulator, TimeFrame};

#[test]
fn one_shot_cumulation_does_not_copy_and_regrow_closed_output() {
    let n = 30_000;
    let names = ["open", "high", "low", "close", "volume"].map(String::from).to_vec();
    let columns = names.iter().map(|_| Column::f64(vec![1.; n])).collect();
    let fine = DataFrame::new(names, columns, Some(Index::new(None, volas_core::IndexKind::Datetime(
        (0..n).map(|i| i as i64 * 60_000_000_000).collect(), Tz::Utc,
    )).unwrap())).unwrap();
    let (out, calls, bytes) = measure(|| cumulate(&fine, TimeFrame::Min1, &AggSpec::ohlcv()).unwrap());
    assert!(out.equals(&fine));
    assert!(bytes < n * 170, "{calls} allocations, {bytes} bytes");
}

#[test]
fn first_append_after_materialization_retains_live_capacity() {
    for dtype in [DType::F64, DType::F32, DType::I64, DType::I32, DType::Bool, DType::Utf8, DType::Datetime] {
        let n = 30_000;
        let col = match dtype {
            DType::Utf8 => Column::str(vec!["bar".into(); n]),
            DType::Datetime => Column::datetime(vec![0; n]).unwrap(),
            _ => Column::f64(vec![1.; n]).astype(volas_core::CastTarget::DType(dtype)).unwrap(),
        };
        let fine = DataFrame::new(vec!["v".into()], vec![col], Some(Index::new(None, volas_core::IndexKind::Datetime(
            (0..n).map(|i| i as i64 * 60_000_000_000).collect(), Tz::Utc,
        )).unwrap())).unwrap();
        let budget = MemoryBudget::tracked();
        let bar = DataFrame::new(vec!["v".into()], vec![fine.columns()[0].slice_in_ar7_budget(0, 1, &budget).unwrap()],
            Some(Index::new(None, volas_core::IndexKind::Datetime(vec![n as i64 * 60_000_000_000].into(), Tz::Utc)).unwrap())).unwrap();
        let mut out = cumulate(&fine, TimeFrame::Min1, &AggSpec::ohlcv()).unwrap();
        let (_, calls, bytes) = measure(|| out.append_in_window_funded(&bar, 0, 0, &budget).unwrap());
        assert_eq!(out.height(), n + 1);
        assert_eq!(out.columns()[0].dtype(), dtype);
        assert_eq!(calls, 0, "{dtype}: {calls} allocations / {bytes} bytes on first append");
    }
}

#[test]
fn incremental_snapshot_keeps_its_original_allocation_budget() {
    let n = 30_000;
    let names = ["open", "high", "low", "close", "volume"].map(String::from).to_vec();
    let fine = DataFrame::new(names.clone(), names.iter().map(|_| Column::f64(vec![1.; n])).collect(),
        Some(Index::new(None, volas_core::IndexKind::Datetime((0..n).map(|i| i as i64 * 60_000_000_000).collect(), Tz::Utc)).unwrap())).unwrap();
    let (out, calls, bytes) = measure(|| {
        let mut budget = MemoryBudget::tracked();
        let mut cum = Cumulator::new(TimeFrame::Min1, AggSpec::ohlcv());
        cum.append(&fine, &mut budget).unwrap();
        cum.frame(&mut budget).unwrap()
    });
    assert!(out.equals(&fine));
    assert!(bytes < n * 280, "{calls} allocations / {bytes} bytes");
}
