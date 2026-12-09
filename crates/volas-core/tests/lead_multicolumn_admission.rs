//! Host-memory admission tests for lead history, concatenation, and row admission.

use std::sync::Arc;

use volas_core::{
    host_memory, CarriedStates, CellWrite, Checkpoint, Column, DType, DataFrame, History, Reach,
    Replay, Result, Validity, VolasError,
};

struct NoReplay;

impl Replay for NoReplay {
    fn boundary(&self, _: &DataFrame, _: &str, _: usize) -> Result<Option<Checkpoint>> {
        Ok(None)
    }

    fn continuation(&self, _: &DataFrame, _: &str, _: usize) -> Result<Option<CarriedStates>> {
        Ok(None)
    }
}

fn window_reach(lead_rows: usize) -> Reach {
    Reach { lookback: lead_rows - 1, resume: 0, continuation: lead_rows, history: History::Window }
}

fn shared_string_frame(rows: usize, last_empty: bool, cell_len: usize, ncols: usize) -> DataFrame {
    let big = "a".repeat(cell_len);
    let mut vals = vec![big; rows];
    if last_empty && rows > 0 {
        vals[rows - 1] = String::new();
    }
    let shared = Column::str(vals);
    let mut names = Vec::with_capacity(ncols + 1);
    let mut cols = Vec::with_capacity(ncols + 1);
    names.push("close".to_string());
    cols.push(Column::f64((1..=rows).map(|i| i as f64).collect()));
    for i in 0..ncols {
        names.push(format!("txt_{i}"));
        cols.push(shared.clone());
    }
    DataFrame::new(names, cols, None).unwrap()
}

#[test]
fn lead_before_and_combined_slice_plus_lead_admit_total_bytes() {
    let cell_len = 4_000_000;
    let nrows = 10;
    let lead_rows = 3;
    let ncols = (host_memory() as usize) / (lead_rows * cell_len) + 2;

    // 1. Generic non-all-F64 lead_before refuses before slicing lead columns.
    let mut df = shared_string_frame(nrows, true, cell_len, ncols);
    df.set_computed_column("ma_short", Column::f64(vec![1.0; nrows]), Arc::new(()), window_reach(lead_rows), std::sync::Arc::from("ma_short"), Default::default())
        .unwrap();
    assert!(matches!(df.rows(nrows - 1, nrows, &NoReplay), Err(VolasError::Memory(_))));
    let mut compact_df = df.clone();
    assert!(matches!(compact_df.compact_tail(1, &NoReplay), Err(VolasError::Memory(_))));

    // 2. Combined visible slice + lead exceeds RAM even though each fits alone.
    let vis_rows = 4;
    let combo_cols = ((host_memory() as f64 * 0.65) as usize) / (vis_rows * cell_len);
    let mut combo = shared_string_frame(nrows, false, cell_len, combo_cols);
    combo
        .set_computed_column("ma_short", Column::f64(vec![1.0; nrows]), Arc::new(()), window_reach(lead_rows), std::sync::Arc::from("ma_short"), Default::default())
        .unwrap();
    assert!(matches!(combo.rows(4, 8, &NoReplay), Err(VolasError::Memory(_))));
    let mut combo_compact = combo.clone();
    assert!(matches!(combo_compact.compact_tail(4, &NoReplay), Err(VolasError::Memory(_))));
}

#[test]
fn lead_trimmed_continuation_and_led_return_memory_errors_atomically() {
    let cell_len = 4_000_000;
    let nrows = 10;
    let trim_rows = 3;
    let full_lead = 6;
    let ncols = (host_memory() as usize) / (trim_rows * cell_len) + 2;

    let mut df = shared_string_frame(nrows, true, cell_len, ncols);
    df.set_computed_column("ma_short", Column::f64(vec![1.0; nrows]), Arc::new(()), window_reach(trim_rows), std::sync::Arc::from("ma_short"), Default::default())
        .unwrap();
    df.set_computed_column("ma_long", Column::f64(vec![2.0; nrows]), Arc::new(()), window_reach(full_lead), std::sync::Arc::from("ma_long"), Default::default())
        .unwrap();

    // 2 * 6 >= 10 -> zero-copy shared lead, while visible row 9 is empty.
    let mut sub = df.rows(nrows - 1, nrows, &NoReplay).unwrap();
    assert_eq!(sub.lead_rows(), full_lead);

    // drop_columns triggers Lead::trimmed(3) -> MemoryError, no panic.
    assert!(matches!(sub.drop_columns(&["ma_long".to_string()], |_, _| true), Err(VolasError::Memory(_))));

    // set_column on ma_long triggers Lead::trimmed(3) -> MemoryError, frame unchanged.
    assert!(matches!(sub.set_column("ma_long", Column::f64(vec![9.0])), Err(VolasError::Memory(_))));
    assert!(sub.is_computed("ma_long"));
    assert_eq!(sub.column("ma_long").unwrap().get_f64(0), 2.0);
    assert_eq!(sub.lead_rows(), full_lead);

    // set_computed on existing ma_long triggers Lead::trimmed(3) -> MemoryError, frame unchanged.
    assert!(matches!(sub.set_computed("ma_long", Arc::new(()), window_reach(full_lead)), Err(VolasError::Memory(_))));
    assert_eq!(sub.lead_rows(), full_lead);

    // invalidate_computed_on_write triggers Lead::trimmed(3) -> MemoryError, frame unchanged.
    assert!(matches!(sub.invalidate_computed_on_write("ma_long"), Err(VolasError::Memory(_))));
    assert!(sub.is_computed("ma_long"));
    assert_eq!(sub.lead_rows(), full_lead);

    // check_writes on ma_long triggers Lead::trimmed(3) -> MemoryError, frame unchanged.
    let ma_long_col = sub.names().iter().position(|n| n == "ma_long").unwrap();
    assert!(matches!(
        sub.check_writes(vec![CellWrite { col: ma_long_col, rows: vec![0], values: Column::f64(vec![9.0]) }]),
        Err(VolasError::Memory(_))
    ));
    assert!(sub.is_computed("ma_long"));
    assert_eq!(sub.column("ma_long").unwrap().get_f64(0), 2.0);

    // continuation (Lead::rows_of) on zero-copy shared lead refuses instead of panicking.
    assert!(matches!(sub.continuation(), Err(VolasError::Memory(_))));

    // DataFrame::led refuses cumulative lead + frame join before allocating.
    assert!(matches!(sub.led(&sub, full_lead), Err(VolasError::Memory(_))));
}

#[test]
fn lead_before_with_older_lead_and_raw_checkpoint_admits_total_bytes() {
    let cell_len = 4_000_000;
    let ncols = (host_memory() as usize) / (2 * cell_len) + 2;
    let big = "b".repeat(cell_len);
    let shared_vis = Column::str(vec![String::new(); 4]);
    let shared_hist = Column::str(vec![big; 2]);
    let mut names = vec!["close".to_string()];
    let mut cols = vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0])];
    let mut lead_pairs = vec![("close".to_string(), Column::f64(vec![0.0, 0.5]))];
    for i in 0..ncols {
        let name = format!("txt_{i}");
        names.push(name.clone());
        cols.push(shared_vis.clone());
        lead_pairs.push((name, shared_hist.clone()));
    }
    let reach = Reach { lookback: 4, resume: 5, continuation: 4, history: History::Carried };
    let mut base = DataFrame::new(names.clone(), cols, None).unwrap();
    base.set_column("rec", Column::f64(vec![0.0; 4])).unwrap();
    let source = volas_core::SourceGeneration::from_words([0, 0, 1]).unwrap();
    let carried = volas_core::Continuation {
        source_history: volas_core::SourceHistory { spans: vec![volas_core::GenerationSpan { rows: 6..14, generation: source }] },
        origin: 10,
        stale_by_write: false,
        lead_rows: 2,
        lead: lead_pairs,
        computed: vec![volas_core::ComputedContinuation {
            name: "rec".to_string(), binding_key: "rec".into(), options: Default::default(),
            valid_rows: 4,
            since: 6,
            first_present: Some(6),
            state: None,
            state_before_last: None,
            checkpoint: Some(Checkpoint::with_raw(
                volas_core::CheckpointBinding {
                    key: "rec".into(), options: Default::default(), source,
                    history_start: 6, covered: 6..8, phase: volas_core::CheckpointPhase::Closed,
                },
                vec![("close".to_string(), Column::f64(vec![-2.0, -1.0]))],
            ).unwrap()),
            lost: None,
        }],
    };
    let frame = base
        .with_continuation(carried, |_| Ok((Arc::new(()), reach)), |_, _| true)
        .unwrap();
    // Selecting [1, 4) needs 1 own row + 2 older lead rows + 2 raw checkpoint rows -> MemoryError.
    assert!(matches!(frame.rows(1, 4, &NoReplay), Err(VolasError::Memory(_))));
    // Also exercise led with fixed-width numeric join + absent lead column.
    let small_vis = DataFrame::new(
        vec!["close".into(), "added".into()],
        vec![Column::i64_with(vec![1], Validity::from_valid_iter(1, [false]).unwrap()).unwrap(), Column::i32(vec![7])],
        None,
    )
    .unwrap()
    .with_origin(10)
    .unwrap();
    let joined = frame.led(&small_vis, 2).unwrap();
    assert_eq!(joined.height(), 3);
    assert_eq!(joined.column("close").unwrap().dtype(), DType::F64);
    assert!(!joined.column("added").unwrap().is_valid(0));
}

#[test]
fn column_concat_and_admit_data_rows_admit_cumulative_bytes() {
    let nrows = 5_000_000;
    let ncols = (host_memory() as usize) / (nrows * 8) + 2;
    let shared_f64 = Column::f64(vec![1.0; nrows]);
    let refs: Vec<&Column> = vec![&shared_f64; ncols];
    assert!(matches!(Column::concat(&refs), Err(VolasError::Memory(_))));

    // String concat admission on shared string columns.
    let big = "s".repeat(4_000_000);
    let str_n = (host_memory() as usize) / big.len() + 2;
    let shared_str = Column::str_with(vec![big], Validity::from_valid_iter(1, [true]).unwrap()).unwrap();
    let str_refs: Vec<&Column> = vec![&shared_str; str_n];
    assert!(matches!(Column::concat(&str_refs), Err(VolasError::Memory(_))));

    // Nullable int64 concat admission.
    let shared_i64 = Column::i64_with(vec![1; nrows], Validity::from_valid_iter(nrows, (0..nrows).map(|i| i != 0)).unwrap()).unwrap();
    let i64_refs: Vec<&Column> = vec![&shared_i64; ncols];
    assert!(matches!(Column::concat(&i64_refs), Err(VolasError::Memory(_))));

    // admit_data_rows dtype conversion across shared columns refuses before allocating.
    let names: Vec<String> = (0..ncols).map(|i| format!("col_{i}")).collect();
    let empty_f64 = Column::f64(vec![]);
    let target = DataFrame::new(names.clone(), vec![empty_f64; ncols], None).unwrap();
    let shared_f32 = Column::f32(vec![1.0; nrows]);
    let incoming = DataFrame::new(names.clone(), vec![shared_f32; ncols], None).unwrap();
    assert!(matches!(target.admit_data_rows(&incoming), Err(VolasError::Memory(_))));

    // admit_data_rows missing-column padding across many columns refuses before allocating.
    let empty_i64 = Column::i64(vec![]);
    let wide_i64_target = DataFrame::new(names, vec![empty_i64; ncols], None).unwrap();
    let one_col = DataFrame::new(vec!["col_0".into()], vec![Column::i64(vec![1; nrows])], None).unwrap();
    assert!(matches!(wide_i64_target.admit_data_rows(&one_col), Err(VolasError::Memory(_))));

    // Nullable i32 -> i64 conversion via admit_data_rows preserves NA and admits validity bytes.
    let small_target = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1])], None).unwrap();
    let small_in = DataFrame::new(
        vec!["x".into()],
        vec![Column::i32_with(vec![2, 0], Validity::from_valid_iter(2, [true, false]).unwrap()).unwrap()],
        None,
    )
    .unwrap();
    let converted = small_target.admit_data_rows(&small_in).unwrap();
    assert!(converted.column("x").unwrap().is_valid(0) && !converted.column("x").unwrap().is_valid(1));
}

#[test]
fn small_frame_lead_trim_succeeds_across_column_and_cell_writes() {
    let mut base = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((1..=10).map(|i| i as f64).collect())],
        None,
    )
    .unwrap();
    base.set_computed_column("ma_short", Column::f64(vec![1.0; 10]), Arc::new(()), window_reach(2), std::sync::Arc::from("ma_short"), Default::default()).unwrap();
    base.set_computed_column("ma_long", Column::f64(vec![2.0; 10]), Arc::new(()), window_reach(6), std::sync::Arc::from("ma_long"), Default::default()).unwrap();

    // set_column on ma_long trims lead from 6 to 2.
    let mut via_set = base.rows(9, 10, &NoReplay).unwrap();
    assert_eq!(via_set.lead_rows(), 6);
    via_set.set_column("ma_long", Column::f64(vec![9.0])).unwrap();
    assert_eq!(via_set.lead_rows(), 2);

    // set_computed on existing ma_long resets since=origin and trims lead from 6 to 2.
    let mut via_mark = base.rows(9, 10, &NoReplay).unwrap();
    via_mark.set_computed("ma_long", Arc::new(()), window_reach(6)).unwrap();
    assert_eq!(via_mark.lead_rows(), 2);

    // check_writes + land on ma_long trims lead from 6 to 2; then on ma_short trims lead to 0.
    let mut via_cell = base.rows(9, 10, &NoReplay).unwrap();
    let pos_long = via_cell.names().iter().position(|n| n == "ma_long").unwrap();
    via_cell
        .check_writes(vec![CellWrite { col: pos_long, rows: vec![0], values: Column::f64(vec![5.0]) }])
        .unwrap()
        .land();
    assert_eq!(via_cell.lead_rows(), 2);
    let pos_short = via_cell.names().iter().position(|n| n == "ma_short").unwrap();
    via_cell
        .check_writes(vec![CellWrite { col: pos_short, rows: vec![0], values: Column::f64(vec![5.0]) }])
        .unwrap()
        .land();
    assert_eq!(via_cell.lead_rows(), 0);
}
