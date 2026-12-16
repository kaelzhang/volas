//! Raw checkpoint lead retention, integer-precision guards, raw checkpoint counting,
//! and replay memory error propagation tests.

use std::sync::Arc;

use volas_core::{CellWrite, Column, DataFrame, MemoryBudget, VolasError};
use volas_directive::live::{
    CachePublication, Checkpoint, History, LiveFrame, Reach, ANCHOR_SPACING,
};

use super::fixtures::{
    binding, directive_close, directive_ema, restored_binding, state_at, update_computed_tail,
    with_origin,
};

#[test]
fn advancing_past_a_raw_checkpoint_retains_its_prefix_in_the_new_lead() {
    let mut frame = with_origin(
        DataFrame::new(
            vec!["close".into(), "short".into(), "extra".into()],
            vec![
                Column::f64((550..1130).map(|i| i as f64).collect()),
                Column::f64((550..1130).map(|i| i as f64).collect()),
                Column::f64((550..1130).map(|i| i as f64).collect()),
            ],
            None,
        )
        .unwrap(),
        550,
    );
    let reach = Reach {
        lookback: 599,
        resume: 600,
        continuation: 599,
        history: History::Recursive,
    };
    for name in ["full", "part"] {
        let key: Arc<str> = Arc::from(name);
        let source_binding = frame
            .checkpoint_binding(key.clone(), Default::default(), 550, 1130)
            .unwrap();
        frame
            .publish_computed_in(
                name,
                CachePublication::Install {
                    values: Column::f64(vec![0.0; 580]),
                    directive: directive_close(),
                    reach,
                    states: [None, None],
                    anchors: Vec::new(),
                    options: Default::default(),
                    binding_key: key,
                    source_binding: Some(source_binding),
                },
             &mut volas_core::MemoryBudget::host_default())
            .unwrap();
    }
    let mut carried = frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    carried.source_history.spans[0].rows.start = 0;
    carried.computed[0].since = 0;
    carried.computed[0].checkpoint = Some(
        Checkpoint::with_raw_in(
            restored_binding(&carried.source_history, &carried.computed[0], 549),
            vec![("close".into(), Column::i64((0..550).collect()))], &mut volas_core::MemoryBudget::host_default())
        .unwrap(),
    );
    carried.computed[1].since = 500;
    carried.computed[1].checkpoint = Some(
        Checkpoint::with_raw_in(
            restored_binding(&carried.source_history, &carried.computed[1], 549),
            vec![("short".into(), Column::i64((500..550).collect()))], &mut volas_core::MemoryBudget::host_default())
        .unwrap(),
    );
    let base = LiveFrame::new(
        DataFrame::new(
            frame.frame().names().to_vec(),
            frame.frame().columns().to_vec(),
            None,
        )
        .unwrap(),
    )
    .unwrap();
    let mut frame = base
        .with_continuation(carried, |_| Ok((directive_close(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    // Place valid state anchors at boundary 1069 so slice_rows(520, 580) keeps them as boundary checkpoints.
    for name in ["full", "part"] {
        let anchor = state_at(&frame, name, 1069, vec![1.0]);
        frame.publish_anchor_batch_for_fixture(name, vec![anchor], &mut volas_core::MemoryBudget::host_default()).unwrap();
    }

    let sliced = frame.slice_rows(520, 580, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(sliced.lead_rows(), 600);
    let cont = sliced.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let lead_col = |name: &str| {
        cont.lead
            .iter()
            .find(|(n, _)| n == name)
            .unwrap()
            .1
            .to_f64_vec()
            .unwrap()
    };
    let close_lead = lead_col("close");
    assert_eq!(close_lead[0], 470.0);
    assert_eq!(close_lead[79], 549.0);
    assert_eq!(close_lead[80], 550.0);
    let short_lead = lead_col("short");
    assert!(short_lead[..30].iter().all(|v| v.is_nan()));
    assert_eq!(short_lead[30], 500.0);
    assert_eq!(short_lead[80], 550.0);
    let extra_lead = lead_col("extra");
    assert!(extra_lead[..80].iter().all(|v| v.is_nan()));
    assert_eq!(extra_lead[80], 550.0);
}

#[test]
fn lead_before_and_led_return_errors_instead_of_panicking_on_mismatched_history() {
    let inexact = (1_i64 << 53) + 1;
    let reach = Reach {
        lookback: 599,
        resume: 600,
        continuation: 599,
        history: History::Recursive,
    };
    let mut frame = with_origin(
        DataFrame::new(vec!["close".into()], vec![Column::i64(vec![1; 580])], None).unwrap(),
        550,
    );
    let key: Arc<str> = Arc::from("full");
    let source_binding = frame
        .checkpoint_binding(key.clone(), Default::default(), 550, 1130)
        .unwrap();
    frame
        .publish_computed_in(
            "full",
            CachePublication::Install {
                values: Column::f64(vec![0.0; 580]),
                directive: directive_close(),
                reach,
                states: [None, None],
                anchors: Vec::new(),
                options: Default::default(),
                binding_key: key,
                source_binding: Some(source_binding),
            },
         &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let mut carried = frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    carried.source_history.spans[0].rows.start = 0;
    carried.computed[0].since = 0;
    carried.lead_rows = 20;
    carried.lead = vec![("close".into(), Column::i64(vec![inexact; 20]))];
    let base = LiveFrame::new(
        DataFrame::new(
            frame.frame().names().to_vec(),
            frame.frame().columns().to_vec(),
            None,
        )
        .unwrap(),
    )
    .unwrap();
    let mut frame = base
        .with_continuation(carried, |_| Ok((directive_close(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    {
        let boundary = Checkpoint::with_raw_in(
                binding(&frame, "full", 0, 529),
                vec![("close".into(), Column::f64(vec![1.0; 530]))], &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        crate::live::active_boundary_fixtures::seed(&mut frame, "full", boundary, &mut volas_core::MemoryBudget::host_default())
    }
        .unwrap();
    let anchor = state_at(&frame, "full", 1069, vec![1.0]);
    frame.publish_anchor_batch_for_fixture("full", vec![anchor], &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(matches!(
        frame.slice_rows(520, 580, &mut volas_core::MemoryBudget::host_default()),
        Err(VolasError::PrecisionLoss(_))
    ));

    let zero_origin = LiveFrame::new(
        DataFrame::new(vec!["close".into()], vec![Column::i64(vec![1])], None).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        frame.led_in(&zero_origin, 5, &mut volas_core::MemoryBudget::host_default()),
        Err(VolasError::Shape(_))
    ));
    let str_frame = with_origin(
        DataFrame::new(
            vec!["close".into()],
            vec![Column::str(vec!["x".into()])],
            None,
        )
        .unwrap(),
        550,
    );
    assert!(matches!(
        frame.led_in(&str_frame, 5, &mut volas_core::MemoryBudget::host_default()),
        Err(VolasError::DType(_))
    ));
    let empty_cols = with_origin(DataFrame::from_columns(vec![], vec![], 3).unwrap(), 550);
    let led_empty = frame.led_in(&empty_cols, 5, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        (led_empty.origin(), led_empty.height(), led_empty.width()),
        (545, 8, 0)
    );
}

#[test]
fn advancing_past_a_zero_column_raw_checkpoint_retains_its_row_extent() {
    let reach = Reach {
        lookback: 599,
        resume: 600,
        continuation: 599,
        history: History::Recursive,
    };
    let mut frame = with_origin(
        DataFrame::new(
            vec!["unused".into()],
            vec![Column::f64((550..1130).map(|i| i as f64).collect())],
            None,
        )
        .unwrap(),
        550,
    );
    let key: Arc<str> = Arc::from("const_chain");
    let source_binding = frame
        .checkpoint_binding(key.clone(), Default::default(), 550, 1130)
        .unwrap();
    frame
        .publish_computed_in(
            "const_chain",
            CachePublication::Install {
                values: Column::f64(vec![0.0; 580]),
                directive: (*volas_directive::parse("unused").unwrap()).clone(),
                reach,
                states: [None, None],
                anchors: Vec::new(),
                options: Default::default(),
                binding_key: key,
                source_binding: Some(source_binding),
            },
         &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let mut carried = frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    carried.source_history.spans[0].rows.start = 0;
    carried.computed[0].since = 0;
    carried.computed[0].checkpoint = Some(
        Checkpoint::with_raw_in(
            restored_binding(&carried.source_history, &carried.computed[0], 549),
            vec![], &mut volas_core::MemoryBudget::host_default())
        .unwrap(),
    );
    let base = LiveFrame::new(
        DataFrame::new(
            frame.frame().names().to_vec(),
            frame.frame().columns().to_vec(),
            None,
        )
        .unwrap(),
    )
    .unwrap();
    let mut frame = base
        .with_continuation(
            carried,
            |_| Ok(((*volas_directive::parse("unused").unwrap()).clone(), reach)),
            |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()
        )
        .unwrap();
    let anchor = state_at(&frame, "const_chain", 1069, vec![1.0]);
    frame
        .publish_anchor_batch_for_fixture("const_chain", vec![anchor], &mut volas_core::MemoryBudget::host_default())
        .unwrap();

    let sliced = frame.slice_rows(520, 580, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(sliced.lead_rows(), 600);
}

#[test]
fn zero_origin_raw_checkpoint_guards_cell_append_replace_and_fold_writes() {
    let inexact = (1_i64 << 53) + 1;
    let reach = Reach {
        lookback: 9,
        resume: 10,
        continuation: 9,
        history: History::Recursive,
    };
    let mut seed = LiveFrame::new(
        DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1, 2, 3])], None).unwrap(),
    )
    .unwrap();
    let key: Arc<str> = Arc::from("ema");
    let source_binding = seed
        .checkpoint_binding(key.clone(), Default::default(), 0, 3)
        .unwrap();
    seed.publish_computed_in(
        "ema",
        CachePublication::Install {
            values: Column::f64(vec![f64::NAN; 3]),
            directive: (*volas_directive::parse("x").unwrap()).clone(),
            reach,
            states: [None, None],
            anchors: Vec::new(),
            options: Default::default(),
            binding_key: key,
            source_binding: Some(source_binding),
        },
     &mut volas_core::MemoryBudget::host_default())
    .unwrap();
    let mut carried = seed.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    carried.computed[0].checkpoint = Some(
        Checkpoint::with_raw_in(
            restored_binding(&carried.source_history, &carried.computed[0], 1),
            vec![("x".into(), Column::f64(vec![1.0, 2.0]))], &mut volas_core::MemoryBudget::host_default())
        .unwrap(),
    );
    let base = LiveFrame::new(
        DataFrame::new(
            seed.frame().names().to_vec(),
            seed.frame().columns().to_vec(),
            None,
        )
        .unwrap(),
    )
    .unwrap();
    let frame = base
        .with_continuation(
            carried,
            |_| Ok(((*volas_directive::parse("x").unwrap()).clone(), reach)),
            |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()
        )
        .unwrap();
    assert_eq!((frame.origin(), frame.lead_rows()), (0, 0));

    let mut f_cell = frame.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(matches!(
        f_cell.apply_cell_writes(
            vec![CellWrite {
                col: 0,
                rows: vec![0],
                values: Column::i64(vec![inexact])
            }],
            &mut MemoryBudget::host_default(),
        ),
        Err(VolasError::PrecisionLoss(_)),
    ));
    let mut f_append = frame.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let incoming =
        DataFrame::new(vec!["x".into()], vec![Column::i64(vec![inexact])], None).unwrap();
    assert!(matches!(
        f_append.append_rows(&incoming, &mut volas_core::MemoryBudget::host_default()),
        Err(VolasError::PrecisionLoss(_))
    ));
    let mut f_replace = frame.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(matches!(
        f_replace.append_folded(&incoming, true, &mut volas_core::MemoryBudget::host_default()),
        Err(VolasError::PrecisionLoss(_))
    ));
    assert!(matches!(
        frame.check_history_integer("x", inexact),
        Err(VolasError::PrecisionLoss(_))
    ));

    // Switching to state checkpoint lifts the raw-checkpoint guard; switching back enables it.
    let mut f_switch = frame.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    {
        let boundary = state_at(&f_switch, "ema", 1, vec![1.0]);
        crate::live::active_boundary_fixtures::seed(&mut f_switch, "ema", boundary, &mut volas_core::MemoryBudget::host_default())
    }
        .unwrap();
    assert!(f_switch.append_rows(&incoming, &mut volas_core::MemoryBudget::host_default()).is_ok());
    let mut f_raw_again = frame.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    {
        let boundary = Checkpoint::with_raw_in(
                binding(&f_raw_again, "ema", 0, 1),
                vec![("x".into(), Column::f64(vec![1.0, 2.0]))], &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        crate::live::active_boundary_fixtures::seed(&mut f_raw_again, "ema", boundary, &mut volas_core::MemoryBudget::host_default())
    }
        .unwrap();
    assert!(matches!(
        f_raw_again.append_rows(&incoming, &mut volas_core::MemoryBudget::host_default()),
        Err(VolasError::PrecisionLoss(_))
    ));

    // Restarting history from row 0 on a non-zero-origin frame clears its raw checkpoint guard.
    let mut shifted_seed = with_origin(
        DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1, 2, 3])], None).unwrap(),
        2,
    );
    let key: Arc<str> = Arc::from("ema");
    let source_binding = shifted_seed
        .checkpoint_binding(key.clone(), Default::default(), 2, 5)
        .unwrap();
    shifted_seed
        .publish_computed_in(
            "ema",
            CachePublication::Install {
                values: Column::f64(vec![f64::NAN; 3]),
                directive: (*volas_directive::parse("x").unwrap()).clone(),
                reach,
                states: [None, None],
                anchors: Vec::new(),
                options: Default::default(),
                binding_key: key,
                source_binding: Some(source_binding),
            },
         &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let mut sc = shifted_seed.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    sc.source_history.spans[0].rows.start = 0;
    sc.computed[0].since = 0;
    sc.computed[0].checkpoint = Some(
        Checkpoint::with_raw_in(
            restored_binding(&sc.source_history, &sc.computed[0], 1),
            vec![("x".into(), Column::f64(vec![1.0, 2.0]))], &mut volas_core::MemoryBudget::host_default())
        .unwrap(),
    );
    let mut shifted = LiveFrame::new(
        DataFrame::new(
            shifted_seed.frame().names().to_vec(),
            shifted_seed.frame().columns().to_vec(),
            None,
        )
        .unwrap(),
    )
    .unwrap()
    .with_continuation(
        sc,
        |_| Ok(((*volas_directive::parse("x").unwrap()).clone(), reach)),
        |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()
    )
    .unwrap();
    assert!(matches!(
        shifted.append_rows(&incoming, &mut volas_core::MemoryBudget::host_default()),
        Err(VolasError::PrecisionLoss(_))
    ));
    update_computed_tail(&mut shifted, "ema", 0, &Column::f64(vec![1.0, 2.0, 3.0])).unwrap();
    assert!(shifted.append_rows(&incoming, &mut volas_core::MemoryBudget::host_default()).is_ok());
}

#[test]
fn raw_checkpoint_count_tracks_every_transition_removal_copy_and_restore() {
    let inexact = (1_i64 << 53) + 1;
    let incoming =
        DataFrame::new(vec!["x".into()], vec![Column::i64(vec![inexact])], None).unwrap();
    let reach = Reach {
        lookback: 9,
        resume: 10,
        continuation: 9,
        history: History::Recursive,
    };
    let raw_cp = |frame: &LiveFrame, name: &str| {
        Checkpoint::with_raw_in(
            binding(frame, name, 0, 1),
            vec![("x".into(), Column::f64(vec![1.0, 2.0]))], &mut volas_core::MemoryBudget::host_default())
        .unwrap()
    };
    let state_cp = |frame: &LiveFrame, name: &str| state_at(frame, name, 1, vec![1.0]);
    let guarded = |frame: &LiveFrame| {
        matches!(
            frame.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap().append_rows(&incoming, &mut volas_core::MemoryBudget::host_default()),
            Err(VolasError::PrecisionLoss(_))
        )
    };
    let ast_x = (*volas_directive::parse("x").unwrap()).clone();

    let mut df = LiveFrame::new(
        DataFrame::new(
            vec!["x".into(), "a".into(), "b".into(), "s".into()],
            vec![
                Column::i64(vec![1, 2, 3]),
                Column::f64(vec![0.0; 3]),
                Column::f64(vec![0.0; 3]),
                Column::f64(vec![0.0; 3]),
            ],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    for name in ["a", "b", "s"] {
        super::fixtures::checkpoint_fixtures::publish_fixture(&mut df, name, ast_x.clone(), reach).unwrap();
    }
    {
        let boundary = state_cp(&df, "s");
        crate::live::active_boundary_fixtures::seed(&mut df, "s", boundary, &mut volas_core::MemoryBudget::host_default())
    }
        .unwrap();
    assert!(!guarded(&df));

    // State -> raw (0 -> 1), second raw (1 -> 2), raw -> raw (2 -> 2).
    {
        let boundary = raw_cp(&df, "a");
        crate::live::active_boundary_fixtures::seed(&mut df, "a", boundary, &mut volas_core::MemoryBudget::host_default())
    }
        .unwrap();
    assert!(guarded(&df));
    {
        let boundary = raw_cp(&df, "b");
        crate::live::active_boundary_fixtures::seed(&mut df, "b", boundary, &mut volas_core::MemoryBudget::host_default())
    }
        .unwrap();
    assert!(guarded(&df));
    {
        let boundary = raw_cp(&df, "a");
        crate::live::active_boundary_fixtures::seed(&mut df, "a", boundary, &mut volas_core::MemoryBudget::host_default())
    }
        .unwrap();
    assert!(guarded(&df));

    // Raw -> state on one column leaves the second raw checkpoint active (2 -> 1).
    {
        let boundary = state_cp(&df, "a");
        crate::live::active_boundary_fixtures::seed(&mut df, "a", boundary, &mut volas_core::MemoryBudget::host_default())
    }
        .unwrap();
    assert!(guarded(&df));
    // Clearing the last raw checkpoint via Err(None) or Err(Some) lifts the guard (1 -> 0).
    let mut cleared_none = df.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    crate::live::active_boundary_fixtures::transition(&mut cleared_none, "b", None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert!(!guarded(&cleared_none));
    let mut cleared_err = df.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    crate::live::active_boundary_fixtures::transition(&mut cleared_err, "b", Some(VolasError::Value("lost".into())), &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert!(!guarded(&cleared_err));
    assert!(guarded(&df));

    // Re-enable raw on "a" (now count = 2 across "a" and "b").
    {
        let boundary = raw_cp(&df, "a");
        crate::live::active_boundary_fixtures::seed(&mut df, "a", boundary, &mut volas_core::MemoryBudget::host_default())
    }
        .unwrap();

    // Clone, check_history_integer, and continuation round-trip all preserve the exact count.
    assert!(matches!(
        df.check_history_integer("x", inexact),
        Err(VolasError::PrecisionLoss(_))
    ));
    let carried = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let restored = LiveFrame::new(
        DataFrame::new(
            df.frame().names().to_vec(),
            df.frame().columns().to_vec(),
            None,
        )
        .unwrap(),
    )
    .unwrap()
    .with_continuation(carried, |_| Ok((ast_x.clone(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
    .unwrap();
    assert!(guarded(&restored));

    // drop_columns: dropping state column or one of two raw columns keeps guard; dropping the last lifts it.
    let drop_s = df.drop_columns(&["s"], &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(guarded(&drop_s));
    let drop_a = drop_s.drop_columns(&["a"], &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(guarded(&drop_a));
    let drop_b = drop_a.drop_columns(&["b"], &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(!guarded(&drop_b));

    let tail = df.slice_rows(2, 3, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let mut f_inv = tail.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    super::fixtures::checkpoint_fixtures::write_changed_input(&mut f_inv, "a").unwrap();
    assert!(guarded(&f_inv));
    super::fixtures::checkpoint_fixtures::write_changed_input(&mut f_inv, "b").unwrap();
    assert!(!guarded(&f_inv));

    let mut f_col = tail.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    f_col.assign_column_with_tf("a", Column::f64(vec![1.0]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert!(guarded(&f_col));
    f_col.assign_column_with_tf("b", Column::f64(vec![1.0]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert!(!guarded(&f_col));

    let mut f_cell = tail.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    f_cell
        .apply_cell_writes(
            vec![CellWrite {
                col: 1,
                rows: vec![0],
                values: Column::f64(vec![5.0]),
            }],
            &mut MemoryBudget::host_default(),
        )
        .unwrap();
    assert!(guarded(&f_cell));
    f_cell
        .apply_cell_writes(
            vec![CellWrite {
                col: 2,
                rows: vec![0],
                values: Column::f64(vec![5.0]),
            }],
            &mut MemoryBudget::host_default(),
        )
        .unwrap();
    assert!(!guarded(&f_cell));

    let mut f_rec = tail.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    super::fixtures::checkpoint_fixtures::publish_fixture(&mut f_rec, "a", ast_x.clone(), reach).unwrap();
    assert!(guarded(&f_rec));
    super::fixtures::checkpoint_fixtures::publish_fixture(&mut f_rec, "b", ast_x.clone(), reach).unwrap();
    assert!(!guarded(&f_rec));

    // Restarting history from row 0 on two raw columns lifts guard only after the second restarts.
    let mut shifted_seed = with_origin(
        DataFrame::new(
            vec!["x".into(), "a".into(), "b".into()],
            vec![
                Column::i64(vec![1, 2, 3]),
                Column::f64(vec![0.0; 3]),
                Column::f64(vec![0.0; 3]),
            ],
            None,
        )
        .unwrap(),
        2,
    );
    super::fixtures::checkpoint_fixtures::publish_fixture(&mut shifted_seed, "a", ast_x.clone(), reach)
        .unwrap();
    super::fixtures::checkpoint_fixtures::publish_fixture(&mut shifted_seed, "b", ast_x.clone(), reach)
        .unwrap();
    let mut sc = shifted_seed.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    sc.source_history.spans[0].rows.start = 0;
    for meta in &mut sc.computed {
        meta.since = 0;
        meta.checkpoint = Some(
            Checkpoint::with_raw_in(
                restored_binding(&sc.source_history, meta, 1),
                vec![("x".into(), Column::f64(vec![1.0, 2.0]))], &mut volas_core::MemoryBudget::host_default())
            .unwrap(),
        );
    }
    let mut shifted = LiveFrame::new(
        DataFrame::new(
            shifted_seed.frame().names().to_vec(),
            shifted_seed.frame().columns().to_vec(),
            None,
        )
        .unwrap(),
    )
    .unwrap()
    .with_continuation(sc, |_| Ok((ast_x.clone(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
    .unwrap();
    assert!(guarded(&shifted));
    update_computed_tail(&mut shifted, "a", 0, &Column::f64(vec![1.0, 2.0, 3.0])).unwrap();
    assert!(guarded(&shifted));
    update_computed_tail(&mut shifted, "b", 0, &Column::f64(vec![1.0, 2.0, 3.0])).unwrap();
    assert!(!guarded(&shifted));
}

#[test]
fn replay_memory_error_propagates_out_of_derived_frame_and_compaction() {
    let n = ANCHOR_SPACING + 5;
    let mut frame = LiveFrame::new(
        DataFrame::new(
            vec!["close".into()],
            vec![Column::f64((0..n).map(|i| i as f64).collect())],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    let ast = directive_ema();
    let mut host = MemoryBudget::host_default();
    frame
        .install_computed("ema:2", ast, Default::default(), &mut host)
        .unwrap();

    // Past ANCHOR_SPACING without anchors, derived selection and compaction require checkpoint replay.
    let mut tight = MemoryBudget::with_cap(Some(1));
    let err = frame
        .slice_rows(ANCHOR_SPACING + 1, n, &mut tight)
        .err()
        .expect("tight budget must fail derived slice");
    assert!(matches!(err, VolasError::Memory(_)), "{err}");

    let mut compacting = frame.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let mut tight = MemoryBudget::with_cap(Some(1));
    let err = compacting
        .compact_to(4, &mut tight)
        .expect_err("tight budget must fail compaction");
    assert!(matches!(err, VolasError::Memory(_)), "{err}");
}
