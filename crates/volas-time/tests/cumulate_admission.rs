//! Host-memory admission tests for cumulation, period aggregation, and raw fine input.

use volas_core::{host_memory, Column, DataFrame, Index, IndexKind, MemoryBudget, Tz, Validity, VolasError};
use volas_time::{aggregate_period, cumulate, CombineOp, AggSpec, Cumulator, FormingBar, TimeError, TimeFrame};

const SEC: i64 = 1_000_000_000;

fn shared_str_dt_frame(timestamps: Vec<i64>, cell_len: usize, ncols: usize, nullable: bool) -> DataFrame {
    let rows = timestamps.len();
    let big = "x".repeat(cell_len);
    let col = if nullable {
        Column::str_with(vec![big; rows], Validity::from_valid_iter(rows, (0..rows).map(|i| i != 0)).unwrap()).unwrap()
    } else {
        Column::str(vec![big; rows])
    };
    let names: Vec<String> = (0..ncols).map(|i| format!("txt_{i}")).collect();
    let cols = vec![col; ncols];
    let index = Index::new(None, IndexKind::Datetime(timestamps.into(), Tz::Utc)).unwrap();
    DataFrame::new(names, cols, Some(index)).unwrap()
}

#[test]
fn cumulate_admits_materializing_and_non_materializing_outputs() {
    let cell_len = 4_000_000;
    let nrows = 10;
    let closed = nrows - 1;
    let ts: Vec<i64> = (0..nrows as i64).map(|i| i * SEC).collect();

    // 1x closed output (~0.65x RAM) fits alone, but materializing 2x string spare exceeds RAM.
    let spare_cols = ((host_memory() as f64 * 0.65) as usize) / (closed * cell_len);
    let df_spare = shared_str_dt_frame(ts.clone(), cell_len, spare_cols, false);
    assert!(matches!(cumulate(&df_spare, TimeFrame::Sec1, &AggSpec::ohlcv()), Err(TimeError::Core(VolasError::Memory(_)))));

    // Non-materializing Cumulator::append with oversized closed string columns (with Keep + Replace + nulls).
    let over_cols = (host_memory() as usize) / (closed * cell_len) + 2;
    let df_over = shared_str_dt_frame(ts.clone(), cell_len, over_cols, true);
    let spec = AggSpec::new(CombineOp::Replace, [("txt_0".to_string(), CombineOp::Keep)]);
    let mut cum = Cumulator::new(TimeFrame::Sec1, spec);
    assert!(matches!(cum.append(&df_over, &mut MemoryBudget::host_default()), Err(TimeError::Core(VolasError::Memory(_)))));

    // Fixed-width cumulation with oversized shared f64 columns refuses before allocating.
    let f_rows = 200_000;
    let f_cols = (host_memory() as usize) / ((f_rows - 1) * 16) + 2;
    let f_ts: Vec<i64> = (0..f_rows as i64).map(|i| i * SEC).collect();
    let f_col = Column::f64(vec![1.0; f_rows]);
    let f_names: Vec<String> = (0..f_cols).map(|i| format!("val_{i}")).collect();
    let f_idx = Index::new(None, IndexKind::Datetime(f_ts.into(), Tz::Utc)).unwrap();
    let f_df = DataFrame::new(f_names, vec![f_col; f_cols], Some(f_idx)).unwrap();
    assert!(matches!(cumulate(&f_df, TimeFrame::Sec1, &AggSpec::ohlcv()), Err(TimeError::Core(VolasError::Memory(_)))));
}

#[test]
fn single_period_aggregate_and_period_aggregate_admit_total_bytes() {
    let cell_len = 16_000_000;
    let over_cols = (host_memory() as usize) / cell_len + 2;
    let spec = AggSpec::new(CombineOp::Replace, [("txt_0".to_string(), CombineOp::Keep)]);

    // Direct aggregate_period on present shared wide string columns refuses before reducing.
    let single = shared_str_dt_frame(vec![0, 500_000_000], cell_len, over_cols, false);
    assert!(matches!(aggregate_period(&single, &spec, TimeFrame::Sec1, &Tz::Utc), Err(TimeError::Core(VolasError::Memory(_)))));

    // A partial gap still admits the valid endpoint payload and refuses the oversized output.
    let partial = shared_str_dt_frame(vec![0, 500_000_000], cell_len, over_cols, true);
    assert!(matches!(aggregate_period(&partial, &spec, TimeFrame::Sec1, &Tz::Utc), Err(TimeError::Core(VolasError::Memory(_)))));

    // An all-NA group stores an invalid cell with zero payload bytes.
    let single_missing = shared_str_dt_frame(vec![0], cell_len, over_cols, true);
    let out_missing = aggregate_period(&single_missing, &spec, TimeFrame::Sec1, &Tz::Utc).unwrap();
    assert!(!out_missing.columns()[0].is_valid(0));
    if let volas_core::ColumnView::Str(buf, _) = out_missing.columns()[0].view() {
        assert_eq!(buf.buffers().1.as_slice(), b"");
    } else {
        panic!("expected string column");
    }

    // FormingBar::from_bars materializes current and checkpoint branches:
    // 1x (~0.65x RAM) fits alone, current + checkpoint (>1.30x RAM) exceeds physical memory.
    let half_cols = ((host_memory() as f64 * 0.65) as usize) / cell_len;
    let two_rows = shared_str_dt_frame(vec![0, 500_000_000], cell_len, half_cols, false);
    let mut budget = MemoryBudget::host_default();
    assert!(matches!(FormingBar::from_bars(two_rows, TimeFrame::Sec1, spec, &mut budget), Err(TimeError::Core(VolasError::Memory(_)))));
}

#[test]
fn append_one_rollover_and_raw_fine_input_dedup_admit_total_bytes() {
    let cell_len = 16_000_000;
    let over_cols = (host_memory() as usize) / cell_len + 2;

    // Re-sending the latest timestamp with oversized string columns refuses before materializing.
    let names: Vec<String> = (0..over_cols).map(|i| format!("txt_{i}")).collect();
    let seed_col = Column::str(vec![String::new()]);
    let seed_idx = Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap();
    let seed = DataFrame::new(names.clone(), vec![seed_col; over_cols], Some(seed_idx)).unwrap();
    let mut cum_resend = Cumulator::from_frame(&seed, TimeFrame::Sec1, AggSpec::new(CombineOp::Replace, [])).unwrap();
    let resend = DataFrame::new(
        names.clone(),
        vec![Column::str(vec!["r".repeat(cell_len)]); over_cols],
        Some(Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap()),
    ).unwrap();
    assert!(matches!(cum_resend.append(&resend, &mut MemoryBudget::host_default()), Err(TimeError::Core(VolasError::Memory(_)))));

    // Cumulator::append_one rollover slices bar 0 across all columns before opening the next period.
    let mut cum = Cumulator::from_frame(&seed, TimeFrame::Sec1, AggSpec::new(CombineOp::Replace, [])).unwrap();

    let next_col = Column::str(vec!["n".repeat(cell_len)]);
    let next_idx = Index::new(None, IndexKind::Datetime(vec![SEC].into(), Tz::Utc)).unwrap();
    let next = DataFrame::new(names, vec![next_col; over_cols], Some(next_idx)).unwrap();
    assert!(matches!(cum.append(&next, &mut MemoryBudget::host_default()), Err(TimeError::Core(VolasError::Memory(_)))));

    // Rollover where slice(0, 1) (~0.60x RAM) fits alone, but slice + PeriodAggregate::from_bar (~1.20x RAM) exceeds RAM.
    let half_cols = ((host_memory() as f64 * 0.60) as usize) / cell_len;
    let half_names: Vec<String> = (0..half_cols).map(|i| format!("txt_{i}")).collect();
    let seed_half = DataFrame::new(
        half_names.clone(),
        vec![Column::str(vec![String::new()]); half_cols],
        Some(Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap()),
    ).unwrap();
    let mut cum_half = Cumulator::from_frame(&seed_half, TimeFrame::Sec1, AggSpec::new(CombineOp::Replace, [])).unwrap();
    let next_half = DataFrame::new(
        half_names,
        vec![Column::str(vec!["n".repeat(cell_len)]); half_cols],
        Some(Index::new(None, IndexKind::Datetime(vec![SEC].into(), Tz::Utc)).unwrap()),
    ).unwrap();
    assert!(matches!(cum_half.append(&next_half, &mut MemoryBudget::host_default()), Err(TimeError::Core(VolasError::Memory(_)))));
}

#[test]
fn append_inner_jointly_admits_open_slice_and_period_aggregate_and_propagates_memory() {
    let cell_len = 16_000_000;
    let spec = AggSpec::new(CombineOp::Replace, []);

    // Single period [16M, "b"] across ~0.60x RAM columns: open slice (~0.60x) + checkpoint (~0.60x) > RAM.
    let cols60 = ((host_memory() as f64 * 0.60) as usize) / cell_len;
    let col = Column::str(vec!["a".repeat(cell_len), "b".into()]);
    let names: Vec<String> = (0..cols60).map(|i| format!("txt_{i}")).collect();
    let single_period = DataFrame::new(
        names,
        vec![col; cols60],
        Some(Index::new(None, IndexKind::Datetime(vec![0, 500_000_000].into(), Tz::Utc)).unwrap()),
    ).unwrap();
    assert!(matches!(Cumulator::from_frame(&single_period, TimeFrame::Sec1, spec.clone()), Err(TimeError::Core(VolasError::Memory(_)))));

    // Multi-period ["x", 16M, 16M] across ~0.30x RAM columns: closing+open (~0.90x) fits, + PeriodAggregate (~0.63x) > RAM.
    let cols30 = ((host_memory() as f64 * 0.30) as usize) / cell_len;
    let col3 = Column::str(vec!["x".into(), "a".repeat(cell_len), "a".repeat(cell_len)]);
    let names3: Vec<String> = (0..cols30).map(|i| format!("txt_{i}")).collect();
    let multi_period = DataFrame::new(
        names3,
        vec![col3; cols30],
        Some(Index::new(None, IndexKind::Datetime(vec![0, SEC, SEC + 500_000_000].into(), Tz::Utc)).unwrap()),
    ).unwrap();
    assert!(matches!(cumulate(&multi_period, TimeFrame::Sec1, &spec), Err(TimeError::Core(VolasError::Memory(_)))));
}
