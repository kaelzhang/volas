//! Host-memory admission tests for cumulation, period aggregation, and raw fine input.

use volas_core::{host_memory, Column, DataFrame, Index, IndexKind, Tz, Validity, VolasError};
use volas_time::{aggregate_period, cumulate, Agg, AggSpec, Cumulator, OpenPeriod, PeriodAggregate, RawFineInput, TimeFrame};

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
    assert!(matches!(cumulate(&df_spare, TimeFrame::Sec1, &AggSpec::ohlcv()), Err(VolasError::Memory(_))));

    // Non-materializing Cumulator::append with oversized closed string columns (with Keep + Replace + nulls).
    let over_cols = (host_memory() as usize) / (closed * cell_len) + 2;
    let df_over = shared_str_dt_frame(ts.clone(), cell_len, over_cols, true);
    let spec = AggSpec::from_assignments(Agg::Last, [("txt_0".to_string(), Agg::First)]);
    let mut cum = Cumulator::new(TimeFrame::Sec1, spec);
    assert!(matches!(cum.append(&df_over), Err(VolasError::Memory(_))));

    // Fixed-width cumulation with oversized shared f64 columns refuses before allocating.
    let f_rows = 200_000;
    let f_cols = (host_memory() as usize) / ((f_rows - 1) * 16) + 2;
    let f_ts: Vec<i64> = (0..f_rows as i64).map(|i| i * SEC).collect();
    let f_col = Column::f64(vec![1.0; f_rows]);
    let f_names: Vec<String> = (0..f_cols).map(|i| format!("val_{i}")).collect();
    let f_idx = Index::new(None, IndexKind::Datetime(f_ts.into(), Tz::Utc)).unwrap();
    let f_df = DataFrame::new(f_names, vec![f_col; f_cols], Some(f_idx)).unwrap();
    assert!(matches!(cumulate(&f_df, TimeFrame::Sec1, &AggSpec::ohlcv()), Err(VolasError::Memory(_))));
}

#[test]
fn single_period_aggregate_and_period_aggregate_admit_total_bytes() {
    let cell_len = 16_000_000;
    let over_cols = (host_memory() as usize) / cell_len + 2;
    let spec = AggSpec::from_assignments(Agg::Last, [("txt_0".to_string(), Agg::First)]);

    // Direct aggregate_period on shared wide string columns refuses before reducing.
    let single = shared_str_dt_frame(vec![0, 500_000_000], cell_len, over_cols, true);
    assert!(matches!(aggregate_period(&single, &spec, TimeFrame::Sec1, &Tz::Utc), Err(VolasError::Memory(_))));

    // PeriodAggregate::new materializes both current and before_last (2x 1-row):
    // 1x (~0.65x RAM) fits alone, 2x (~1.30x RAM) exceeds physical memory.
    let half_cols = ((host_memory() as f64 * 0.65) as usize) / cell_len;
    let two_rows = shared_str_dt_frame(vec![0, 500_000_000], cell_len, half_cols, false);
    let open = OpenPeriod::new(two_rows).unwrap();
    assert!(matches!(PeriodAggregate::new(&open, &spec, TimeFrame::Sec1, &Tz::Utc), Err(VolasError::Memory(_))));
}

#[test]
fn append_one_rollover_and_raw_fine_input_dedup_admit_total_bytes() {
    let cell_len = 16_000_000;
    let over_cols = (host_memory() as usize) / cell_len + 2;

    // RawFineInput::new with repeated timestamps runs Column::take(&kept) across all columns.
    let big = "r".repeat(cell_len);
    let shared = Column::str(vec![big; 3]);
    let names: Vec<String> = (0..over_cols).map(|i| format!("txt_{i}")).collect();
    assert!(matches!(
        RawFineInput::new(names.clone(), vec![shared; over_cols], vec![0, 0, SEC], Tz::Utc, None),
        Err(VolasError::Memory(_))
    ));

    // Cumulator::append_one rollover slices bar 0 across all columns before opening the next period.
    let seed_col = Column::str(vec![String::new()]);
    let seed_idx = Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap();
    let seed = DataFrame::new(names.clone(), vec![seed_col; over_cols], Some(seed_idx)).unwrap();
    let mut cum = Cumulator::from_frame(&seed, TimeFrame::Sec1, AggSpec::from_assignments(Agg::Last, [])).unwrap();

    let next_col = Column::str(vec!["n".repeat(cell_len)]);
    let next_idx = Index::new(None, IndexKind::Datetime(vec![SEC].into(), Tz::Utc)).unwrap();
    let next = DataFrame::new(names, vec![next_col; over_cols], Some(next_idx)).unwrap();
    assert!(matches!(cum.append(&next), Err(VolasError::Memory(_))));
}
