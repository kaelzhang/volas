//! Host-memory admission tests for live lead history, trimming, and compaction.

use crate::checkpoint_fixtures as checkpoints;

use std::sync::Arc;

use checkpoints::with_origin;
use volas_core::{
    host_memory, CellWrite, Column, DType, DataFrame, MemoryBudget, Validity, VolasError,
};
use volas_directive::live::{
    CachePublication, Checkpoint, CheckpointBinding, CheckpointPhase, ComputedContinuation,
    GenerationSpan, History, LiveContinuation, LiveFrame, Reach, SourceGeneration, SourceHistory,
};
use volas_directive::{parse, Ast};

fn window_reach(lead_rows: usize) -> Reach {
    Reach {
        lookback: lead_rows - 1,
        resume: 0,
        continuation: lead_rows,
        history: History::Window,
    }
}

fn dummy_ast() -> Ast {
    (*parse("close").unwrap()).clone()
}

fn install_window(frame: &mut LiveFrame, name: &str, values: Column, lead_rows: usize) {
    let source_binding = (frame.height() > 0).then(|| {
        frame
            .checkpoint_binding(
                Arc::from(name),
                Default::default(),
                frame.origin(),
                frame.origin() + frame.height(),
            )
            .unwrap()
    });
    frame
        .publish_computed_in(
            name,
            CachePublication::Install {
                values,
                directive: dummy_ast(),
                reach: window_reach(lead_rows),
                states: [None, None],
                anchors: Vec::new(),
                options: Default::default(),
                binding_key: Arc::from(name),
                source_binding,
            },
         &mut volas_core::MemoryBudget::host_default())
        .unwrap();
}

fn shared_string_frame(rows: usize, last_empty: bool, cell_len: usize, ncols: usize) -> LiveFrame {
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
    LiveFrame::new(DataFrame::new(names, cols, None).unwrap()).unwrap()
}

#[test]
fn lead_before_and_combined_slice_plus_lead_admit_total_bytes() {
    let cell_len = 4_000_000;
    let nrows = 10;
    let lead_rows = 3;
    let ncols = (host_memory() as usize) / (lead_rows * cell_len) + 2;

    // 1. Generic non-all-F64 lead_before refuses before slicing lead columns.
    let mut df = shared_string_frame(nrows, true, cell_len, ncols);
    install_window(
        &mut df,
        "ma_short",
        Column::f64(vec![1.0; nrows]),
        lead_rows,
    );
    assert!(matches!(
        df.slice_rows(nrows - 1, nrows, &mut volas_core::MemoryBudget::host_default()),
        Err(VolasError::Memory(_))
    ));
    let mut compact_df = df.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(matches!(
        compact_df.compact_to(1, &mut MemoryBudget::host_default()),
        Err(VolasError::Memory(_))
    ));

    // 2. Combined visible slice + lead exceeds RAM even though each fits alone.
    let vis_rows = 4;
    let combo_cols = ((host_memory() as f64 * 0.65) as usize) / (vis_rows * cell_len);
    let mut combo = shared_string_frame(nrows, false, cell_len, combo_cols);
    install_window(
        &mut combo,
        "ma_short",
        Column::f64(vec![1.0; nrows]),
        lead_rows,
    );
    assert!(matches!(combo.slice_rows(4, 8, &mut volas_core::MemoryBudget::host_default()), Err(VolasError::Memory(_))));
    let mut combo_compact = combo.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(matches!(
        combo_compact.compact_to(4, &mut MemoryBudget::host_default()),
        Err(VolasError::Memory(_))
    ));
}

#[test]
fn lead_trimmed_continuation_and_led_return_memory_errors_atomically() {
    let cell_len = 4_000_000;
    let nrows = 10;
    let trim_rows = 3;
    let full_lead = 6;
    let ncols = (host_memory() as usize) / (trim_rows * cell_len) + 2;

    let mut df = shared_string_frame(nrows, true, cell_len, ncols);
    install_window(
        &mut df,
        "ma_short",
        Column::f64(vec![1.0; nrows]),
        trim_rows,
    );
    install_window(&mut df, "ma_long", Column::f64(vec![2.0; nrows]), full_lead);

    // 2 * 6 >= 10 -> zero-copy shared lead, while visible row 9 is empty.
    let mut sub = df.slice_rows(nrows - 1, nrows, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(sub.lead_rows(), full_lead);

    // drop_columns triggers Lead::trimmed(3) -> MemoryError, no panic.
    assert!(matches!(
        sub.drop_columns(&["ma_long"], &mut volas_core::MemoryBudget::host_default()),
        Err(VolasError::Memory(_))
    ));

    // set_data_column on ma_long triggers Lead::trimmed(3) -> MemoryError, frame unchanged.
    assert!(matches!(
        {
            let values = Column::f64(vec![9.0]);
            let budget = &mut volas_core::MemoryBudget::host_default();
            sub.stage_mutation_in(budget, |candidate, scope| {
                candidate.stage_data_column_in("ma_long", values, 0, scope)
            }).and_then(|(candidate, ())| sub.commit_staged_candidate(candidate, None, budget))
        },
        Err(VolasError::Memory(_))
    ));
    assert!(sub.is_computed("ma_long"));
    assert_eq!(sub.frame().column("ma_long").unwrap().get_f64(0), 2.0);
    assert_eq!(sub.lead_rows(), full_lead);

    // set_computed on existing ma_long triggers Lead::trimmed(3) -> MemoryError, frame unchanged.
    assert!(matches!(
        checkpoints::publish_fixture(&mut sub, "ma_long", dummy_ast(), window_reach(full_lead)),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(sub.lead_rows(), full_lead);

    // invalidate_computed_on_write triggers Lead::trimmed(3) -> MemoryError, frame unchanged.
    assert!(matches!(
        checkpoints::write_changed_input(&mut sub, "ma_long"),
        Err(VolasError::Memory(_))
    ));
    assert!(sub.is_computed("ma_long"));
    assert_eq!(sub.lead_rows(), full_lead);

    // apply_cell_writes on ma_long triggers Lead::trimmed(3) -> MemoryError, frame unchanged.
    let ma_long_col = sub
        .frame()
        .names()
        .iter()
        .position(|n| n == "ma_long")
        .unwrap();
    assert!(matches!(
        sub.apply_cell_writes(
            vec![CellWrite {
                col: ma_long_col,
                rows: vec![0],
                values: Column::f64(vec![9.0])
            }],
            &mut MemoryBudget::host_default(),
        ),
        Err(VolasError::Memory(_))
    ));
    assert!(sub.is_computed("ma_long"));
    assert_eq!(sub.frame().column("ma_long").unwrap().get_f64(0), 2.0);

    // continuation (Lead::rows_of) on zero-copy shared lead refuses instead of panicking.
    assert!(matches!(sub.continuation(&mut MemoryBudget::host_default()), Err(VolasError::Memory(_))));

    // LiveFrame::led refuses cumulative lead + frame join before allocating.
    assert!(matches!(
        sub.led_in(&sub, full_lead, &mut volas_core::MemoryBudget::host_default()),
        Err(VolasError::Memory(_))
    ));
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
    let reach = Reach {
        lookback: 4,
        resume: 5,
        continuation: 4,
        history: History::Recursive,
    };
    let mut base_df = DataFrame::new(names, cols, None).unwrap();
    base_df
        .set_column("rec", Column::f64(vec![0.0; 4]))
        .unwrap();
    let source = SourceGeneration::from_words([0, 0, 1]).unwrap();
    let carried = LiveContinuation {
        source_history: SourceHistory {
            spans: vec![GenerationSpan {
                rows: 6..14,
                generation: source,
            }],
        },
        origin: 10,
        stale_by_write: false,
        lead_rows: 2,
        lead: lead_pairs,
        computed: vec![ComputedContinuation {
            name: "rec".to_string(),
            binding_key: "rec".into(),
            options: Default::default(),
            valid_rows: 4,
            since: 6,
            first_present: Some(6),
            state: None,
            state_before_last: None,
            checkpoint: Some(
                Checkpoint::with_raw_in(
                    CheckpointBinding {
                        key: "rec".into(),
                        options: Default::default(),
                        source,
                        history_start: 6,
                        covered: 6..8,
                        phase: CheckpointPhase::Closed,
                    },
                    vec![("close".to_string(), Column::f64(vec![-2.0, -1.0]))], &mut volas_core::MemoryBudget::host_default())
                .unwrap(),
            ),
            lost: None,
        }],
    };
    let frame = LiveFrame::new(base_df)
        .unwrap()
        .with_continuation(carried, |_| Ok((dummy_ast(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    // Selecting [1, 4) needs 1 own row + 2 older lead rows + 2 raw checkpoint rows -> MemoryError.
    assert!(matches!(frame.slice_rows(1, 4, &mut volas_core::MemoryBudget::host_default()), Err(VolasError::Memory(_))));
    // Also exercise led with fixed-width numeric join + absent lead column.
    let small_vis = with_origin(
        DataFrame::new(
            vec!["close".into(), "added".into()],
            vec![
                Column::i64_with(vec![1], Validity::from_valid_iter(1, [false]).unwrap()).unwrap(),
                Column::i32(vec![7]),
            ],
            None,
        )
        .unwrap(),
        10,
    );
    let joined = frame.led_in(&small_vis, 2, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(joined.height(), 3);
    assert_eq!(joined.frame().column("close").unwrap().dtype(), DType::F64);
    assert!(!joined.frame().column("added").unwrap().is_valid(0));
}

#[test]
fn small_frame_lead_trim_succeeds_across_column_and_cell_writes() {
    let mut base = LiveFrame::new(
        DataFrame::new(
            vec!["close".into()],
            vec![Column::f64((1..=10).map(|i| i as f64).collect())],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    install_window(&mut base, "ma_short", Column::f64(vec![1.0; 10]), 2);
    install_window(&mut base, "ma_long", Column::f64(vec![2.0; 10]), 6);

    // set_data_column on ma_long trims lead from 6 to 2.
    let mut via_set = base.slice_rows(9, 10, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(via_set.lead_rows(), 6);
    {
        let values = Column::f64(vec![9.0]);
        let budget = &mut volas_core::MemoryBudget::host_default();
        via_set.stage_mutation_in(budget, |candidate, scope| {
            candidate.stage_data_column_in("ma_long", values, 0, scope)
        }).and_then(|(candidate, ())| via_set.commit_staged_candidate(candidate, None, budget))
    }
        .unwrap();
    assert_eq!(via_set.lead_rows(), 2);

    // set_computed on existing ma_long resets since=origin and trims lead from 6 to 2.
    let mut via_mark = base.slice_rows(9, 10, &mut volas_core::MemoryBudget::host_default()).unwrap();
    checkpoints::publish_fixture(&mut via_mark, "ma_long", dummy_ast(), window_reach(6))
        .unwrap();
    assert_eq!(via_mark.lead_rows(), 2);

    // apply_cell_writes on ma_long trims lead from 6 to 2; then on ma_short trims lead to 0.
    let mut via_cell = base.slice_rows(9, 10, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let pos_long = via_cell
        .frame()
        .names()
        .iter()
        .position(|n| n == "ma_long")
        .unwrap();
    via_cell
        .apply_cell_writes(
            vec![CellWrite {
                col: pos_long,
                rows: vec![0],
                values: Column::f64(vec![5.0]),
            }],
            &mut MemoryBudget::host_default(),
        )
        .unwrap();
    assert_eq!(via_cell.lead_rows(), 2);
    let pos_short = via_cell
        .frame()
        .names()
        .iter()
        .position(|n| n == "ma_short")
        .unwrap();
    via_cell
        .apply_cell_writes(
            vec![CellWrite {
                col: pos_short,
                rows: vec![0],
                values: Column::f64(vec![5.0]),
            }],
            &mut MemoryBudget::host_default(),
        )
        .unwrap();
    assert_eq!(via_cell.lead_rows(), 0);
}
