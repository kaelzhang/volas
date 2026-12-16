#[path = "support/checkpoints.rs"]
mod checkpoints;

#[path = "support/session.rs"]
mod session;

use volas_core::{CellWrite, Column, DType, DataFrame, Index, IndexKind, MemoryBudget, Validity, VolasError};
use volas_compute::IndicatorOptions;
use volas_directive::live::{
    CachePublication, CacheStates, ComputedMeta, History, LiveFrame, Reach, StaleComputed,
};
use volas_directive::parse;

fn ema_ast() -> volas_directive::types::Ast {
    (*parse("ema:5").unwrap()).clone()
}

fn ma_ast() -> volas_directive::types::Ast {
    (*parse("ma:3").unwrap()).clone()
}

fn reach(lookback: usize, resume: usize, continuation: usize, history: History) -> Reach {
    Reach {
        lookback,
        resume,
        continuation,
        history,
    }
}

fn meta(df: &LiveFrame, name: &str) -> ComputedMeta {
    df.computed_entries().find(|(n, _)| *n == name)
        .unwrap()
        .1.clone()
}

fn lead_of(df: &LiveFrame, name: &str) -> Vec<f64> {
    let n = df.lead_rows();
    df.led_in(df, n, &mut volas_core::MemoryBudget::host_default())
        .unwrap()
        .frame()
        .column(name)
        .unwrap()
        .to_f64_vec()
        .unwrap()[..n]
        .to_vec()
}

fn lead(df: &LiveFrame) -> Vec<f64> {
    lead_of(df, "close")
}

fn publish_all(df: &mut LiveFrame, name: &str) {
    let col = df.frame().column(name).unwrap().clone();
    let key = df.computed_binding_key(name).unwrap();
    let since = df.computed_since(name).unwrap();
    let opts = df.computed_options(name).unwrap();
    let sb = df
        .checkpoint_binding(key.into(), opts, since, df.origin() + df.height())
        .unwrap();
    df.publish_computed_in(
        name,
        CachePublication::Rows {
            from: 0,
            tail: &col,
            continues: false,
            states: CacheStates::Unchanged,
            anchors: Vec::new(),
            pending: None,
            source_binding: Some(sb),
        },
     &mut volas_core::MemoryBudget::host_default())
    .unwrap();
}

fn frame(rows: usize) -> LiveFrame {
    let values: Vec<f64> = (0..rows).map(|i| i as f64).collect();
    let df = DataFrame::new(
        vec!["close".into(), "ma".into(), "ema".into()],
        vec![
            Column::f64(values.clone()),
            Column::f64(values.clone()),
            Column::f64(values),
        ],
        None,
    )
    .unwrap();
    let mut live = LiveFrame::new(df).unwrap();
    checkpoints::publish_fixture(&mut live, "ma", ma_ast(), reach(2, 3, 2, History::Window))
        .unwrap();
    checkpoints::publish_fixture(&mut live, "ema", ema_ast(), reach(4, 0, 4, History::Recursive))
        .unwrap();
    publish_all(&mut live, "ma");
    publish_all(&mut live, "ema");
    live
}

#[test]
fn shared_stale_snapshots_filter_invalidated_columns_and_survive_refresh_writes() {
    let mut df = frame(4).slice_rows(2, 4, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let ma = StaleComputed {
        name: "ma",
        directive: ma_ast().into(),
        reach: reach(2, 3, 2, History::Window),
        valid_rows: 0,
        since: 0,
        warm: true,
        state_ready: false,
        first_present: Some(0),
    };
    let ema = StaleComputed {
        name: "ema",
        directive: ema_ast().into(),
        reach: reach(4, 0, 4, History::Recursive),
        valid_rows: 0,
        since: 0,
        warm: false,
        state_ready: false,
        first_present: Some(0),
    };
    let filters: [(Option<&str>, &[&StaleComputed<&str>]); 5] = [
        (None, &[&ema, &ma]),
        (Some("ma"), &[&ma]),
        (Some("ema"), &[&ema]),
        (Some("close"), &[]),
        (Some("absent"), &[]),
    ];
    for (only, _) in filters {
        assert!(df.shared_stale_computed_columns(only).next().is_none(), "fresh filter {only:?}");
    }
    checkpoints::write_changed_input(&mut df, "close").unwrap();
    for (only, expected) in filters {
        let mut shared: Vec<_> = df.shared_stale_computed_columns(only).collect();
        shared.sort_unstable_by(|a, b| a.name.cmp(&b.name));
        assert_eq!(shared.len(), expected.len(), "stale filter {only:?}");
        for (actual, expected) in shared.iter().zip(expected) {
            assert_eq!(actual.name.as_ref(), expected.name);
            assert_eq!(actual.directive, expected.directive);
            assert_eq!(actual.reach, expected.reach);
            assert_eq!(actual.valid_rows, expected.valid_rows);
            assert_eq!(actual.since, expected.since);
            assert_eq!(actual.warm, expected.warm);
            assert_eq!(actual.state_ready, expected.state_ready);
            assert_eq!(actual.first_present, expected.first_present);
        }
    }
    let mut held = df.shared_stale_computed_columns(Some("ma"));
    let (published, res) =
        df.refresh_cached_reporting(Some("ma"), &mut volas_core::MemoryBudget::host_default());
    res.unwrap();
    assert!(published);
    assert_eq!(df.shared_stale_computed_columns(Some("ma")).count(), 0);
    drop(df);
    let before = held.next().unwrap();
    assert_eq!(
        (before.name.as_ref(), before.valid_rows, before.since),
        ("ma", 0, 0)
    );
    assert!(held.next().is_none());
}

#[test]
fn interleaved_raw_float_history_preserves_known_clean_facts_and_independent_ranges() {
    let mut values: Vec<_> = (0..1000).map(f64::from).collect();
    values[890] = -0.0;
    let raw = DataFrame::new(
        vec!["raw_a".into(), "ma".into(), "raw_b".into()],
        vec![
            Column::f64(values),
            Column::f64(vec![0.0; 1000]),
            Column::f64(vec![2.0; 1000]),
        ],
        None,
    )
    .unwrap();
    assert!(!raw.column("raw_a").unwrap().has_nan());
    assert!(!raw.column("raw_b").unwrap().has_nan());
    let mut df = LiveFrame::new(raw).unwrap();
    checkpoints::publish_fixture(&mut df, "ma", (*parse("ma:3@raw_a").unwrap()).clone(), reach(19, 20, 20, History::Window))
        .unwrap();
    let mut copied = df.slice_rows(900, 950, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(copied.lead_rows(), 20);
    let led = copied.led_in(&copied, 20, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        led.frame().column("raw_a").unwrap().as_f64().unwrap()[10].to_bits(),
        (-0.0f64).to_bits()
    );
    assert!(!led.frame().column("raw_a").unwrap().has_nan());
    assert!(!led.frame().column("raw_b").unwrap().has_nan());
    copied
        .apply_cell_writes(
            vec![CellWrite {
                col: 2,
                rows: vec![0],
                values: Column::f64(vec![9.0]),
            }],
            &mut MemoryBudget::host_default(),
        )
        .unwrap();
    assert_eq!(lead_of(&copied, "raw_b"), vec![2.0; 20]);
    assert_eq!(copied.frame().column("raw_a").unwrap().get_f64(0), 900.0);
    assert_eq!(df.frame().column("raw_b").unwrap().get_f64(900), 2.0);
}

#[test]
fn an_integer_replacement_must_share_a_lossless_dtype_with_its_float_lead() {
    let mut source = frame(4);
    let mut tail = source.slice_rows(2, 4, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let before = tail.frame().try_clone().unwrap();
    let replacement = Column::i64(vec![1 << 60, (1 << 53) + 1]);
    assert!(matches!(
        tail.assign_column_with_tf("close", replacement, None, &mut volas_core::MemoryBudget::host_default()),
        Err(VolasError::PrecisionLoss(_))
    ));
    assert!(tail.frame().equals(&before));
    // Sparse exact integers outside the contiguous math domain remain valid storage.
    tail.assign_column_with_tf("close", Column::i64(vec![1 << 60, -(1 << 60)]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let joined = tail.led_in(&tail, tail.lead_rows(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        joined
            .frame()
            .column("close")
            .unwrap()
            .get_f64(joined.height() - 2),
        (1u64 << 60) as f64
    );
    // A missing integer payload cannot make a lossless join fail.
    source.assign_column_with_tf("close", Column::f32(vec![0.0, 1.0, 2.0, 3.0]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let mut narrow = source.slice_rows(2, 4, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let values = Column::i64_with(
        vec![(1 << 53) + 1, 7],
        Validity::from_valid_iter(2, [false, true]).unwrap(),
    )
    .unwrap();
    narrow.assign_column_with_tf("close", values, None, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let joined = narrow.led_in(&narrow, narrow.lead_rows(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(!joined
        .frame()
        .column("close")
        .unwrap()
        .is_valid(joined.height() - 2));
}

#[test]
fn incoming_integer_rows_and_cells_must_remain_lossless_with_the_lead() {
    let mut tail = frame(4).slice_rows(2, 4, &mut volas_core::MemoryBudget::host_default()).unwrap();
    tail.assign_column_with_tf("close", Column::i64(vec![2, 3]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let before = tail.frame().try_clone().unwrap();
    let bad = (1 << 53) + 1;
    let src = DataFrame::new(vec!["close".into()], vec![Column::i64(vec![bad])], None).unwrap();
    assert!(matches!(
        tail.append_rows(&src, &mut volas_core::MemoryBudget::host_default()),
        Err(VolasError::PrecisionLoss(_))
    ));
    assert!(tail.frame().equals(&before));
    let rev = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![bad])],
        Some(Index::new(None, IndexKind::Range { start: 3, len: 1 }).unwrap()),
    )
    .unwrap();
    assert!(matches!(
        tail.append_folded(&rev, true, &mut volas_core::MemoryBudget::host_default()),
        Err(VolasError::PrecisionLoss(_))
    ));
    assert!(tail.frame().equals(&before));
    let writes = vec![
        CellWrite {
            col: 0,
            rows: vec![0],
            values: Column::i64(vec![7]),
        },
        CellWrite {
            col: 0,
            rows: vec![1],
            values: Column::i64(vec![bad]),
        },
    ];
    assert!(matches!(
        tail.apply_cell_writes(writes, &mut MemoryBudget::host_default()),
        Err(VolasError::PrecisionLoss(_))
    ));
    assert!(tail.frame().equals(&before));
    let exact =
        DataFrame::new(vec!["close".into()], vec![Column::i64(vec![1 << 60])], None).unwrap();
    tail.append_rows(&exact, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        tail.led_in(&tail, tail.lead_rows(), &mut volas_core::MemoryBudget::host_default()).unwrap().height(),
        tail.height() + tail.lead_rows()
    );
}

#[test]
fn an_integer_fold_cannot_make_the_float_lead_join_inexact() {
    let mut tail = frame(4).slice_rows(3, 4, &mut volas_core::MemoryBudget::host_default()).unwrap();
    tail.assign_column_with_tf("close", Column::i64(vec![1 << 53]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let before = tail.frame().try_clone().unwrap();
    // Checking an inexact integer (2^53 + 1) against a float lead fails with PrecisionLoss.
    assert!(matches!(
        tail.check_history_integer("close", (1 << 53) + 1),
        Err(VolasError::PrecisionLoss(_))
    ));
    let bad = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![(1 << 53) + 1])],
        Some(Index::new(None, IndexKind::Range { start: 3, len: 1 }).unwrap()),
    )
    .unwrap();
    assert!(matches!(
        tail.append_folded(&bad, true, &mut volas_core::MemoryBudget::host_default()),
        Err(VolasError::PrecisionLoss(_))
    ));
    assert!(tail.frame().equals(&before));
}

#[test]
fn exact_integer_folds_with_float_history_succeed_and_inexact_folds_are_atomic() {
    let mut tail = frame(4).slice_rows(2, 4, &mut volas_core::MemoryBudget::host_default()).unwrap();
    tail.assign_column_with_tf("close", Column::i64(vec![4, 3]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    // Folding 3 + 10 = 13 succeeds and joins cleanly with the float lead.
    tail.check_history_integer("close", 13).unwrap();
    let folded_ok = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![13])],
        Some(Index::new(None, IndexKind::Range { start: 3, len: 1 }).unwrap()),
    )
    .unwrap();
    tail.append_folded(&folded_ok, true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        tail.frame().column("close").unwrap().as_i64().unwrap()[1],
        13
    );
    assert_eq!(
        tail.led_in(&tail, tail.lead_rows(), &mut volas_core::MemoryBudget::host_default())
            .unwrap()
            .frame()
            .column("close")
            .unwrap()
            .get_f64(tail.lead_rows() + 1),
        13.0
    );
    // An inexact fold (13 + 2^53) is rejected atomically.
    let before = tail.frame().try_clone().unwrap();
    let bad = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![(1 << 53) + 13])],
        Some(Index::new(None, IndexKind::Range { start: 3, len: 1 }).unwrap()),
    )
    .unwrap();
    assert!(matches!(
        tail.append_folded(&bad, true, &mut volas_core::MemoryBudget::host_default()),
        Err(VolasError::PrecisionLoss(_))
    ));
    assert!(tail.frame().equals(&before));
}

#[test]
fn an_integer_history_keeps_native_integer_folds_outside_float_precision() {
    let raw = DataFrame::new(
        vec!["volume".into(), "ma".into()],
        vec![Column::i64(vec![1, 2, 4, 3]), Column::f64(vec![0.0; 4])],
        None,
    )
    .unwrap();
    let mut source = LiveFrame::new(raw).unwrap();
    checkpoints::publish_fixture(&mut source, "ma", ma_ast(), reach(2, 3, 2, History::Window))
        .unwrap();
    let mut tail = source.slice_rows(2, 4, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let folded = DataFrame::new(
        vec!["volume".into()],
        vec![Column::i64(vec![(1 << 53) + 3])],
        Some(Index::new(None, IndexKind::Range { start: 3, len: 1 }).unwrap()),
    )
    .unwrap();
    tail.append_folded(&folded, true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        tail.frame().column("volume").unwrap().as_i64().unwrap()[1],
        (1 << 53) + 3
    );
    let joined = tail.led_in(&tail, tail.lead_rows(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(joined.frame().column("volume").unwrap().dtype(), DType::I64);
    assert_eq!(
        joined.frame().column("volume").unwrap().as_i64().unwrap()[tail.lead_rows() + 1],
        (1 << 53) + 3
    );
}

#[test]
fn replacing_a_row_ignores_supplied_cached_values_and_invalidates_their_cursor() {
    let mut df = frame(4);
    let bar = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![7.0])],
        Some(Index::new(None, IndexKind::Range { start: 3, len: 1 }).unwrap()),
    )
    .unwrap();
    df.append_folded(&bar, true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(df.frame().column("close").unwrap().get_f64(3), 7.0);
    assert_eq!(df.frame().column("ma").unwrap().get_f64(3), 3.0);
    assert_eq!(df.frame().column("ema").unwrap().get_f64(3), 3.0);
    assert_eq!(meta(&df, "ma").valid_rows, 3);
    assert_eq!(meta(&df, "ema").valid_rows, 3);
}

#[test]
fn rows_by_position_continue_only_when_contiguous_in_order() {
    let df = frame(10);
    let run = df.slice_rows(4, 7, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!((run.origin(), run.is_computed("ema")), (4, true));
    for positions in [&[4usize, 6][..], &[5, 4]] {
        let new = LiveFrame::new(df.take_data_in_budget(positions, &mut volas_core::MemoryBudget::host_default()).unwrap()).unwrap();
        assert_eq!(new.origin(), 0);
        assert_eq!(new.frame().names(), &["close".to_string()]);
        assert_eq!(new.lead_rows(), 0);
    }
    // A plain DataFrame gather keeps every column's values, none cached.
    let read = LiveFrame::new(df.frame().take_in_budget(&[2, 9], &mut volas_core::MemoryBudget::host_default()).unwrap()).unwrap();
    assert_eq!((read.width(), read.computed_entries().count()), (3, 0));
}

#[test]
fn a_checkpoint_lead_keeps_raw_operands_but_does_not_duplicate_carried_tails() {
    let raw = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((0..100).map(|i| i as f64).collect())],
        None,
    )
    .unwrap();
    let mut source = LiveFrame::new(raw).unwrap();
    let ast = (*parse("ema:5 + ma:8").unwrap()).clone();
    source
        .install_computed(
            "ema:5 + ma:8",
            ast.clone(),
            IndicatorOptions::default(),
            &mut MemoryBudget::host_default(),
        )
        .unwrap();
    let cp = session::capture(
        &source.data_frame_in(&mut volas_core::MemoryBudget::host_default()).unwrap(),
        &ast,
        80,
        IndicatorOptions::default(),
    )
    .unwrap()
    .unwrap();
    let cp = checkpoints::rebind(&source, &ast, cp);
    source.publish_fixture_anchors("ema:5 + ma:8", vec![cp], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let tail = source.slice_rows(90, 100, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        tail.computed_checkpoint("ema:5 + ma:8").map(|c| c.at),
        Some(79)
    );
    // Lead holds raw rows from the checkpoint onward (not duplicating carried tails before 79 - raw_rows).
    assert!(tail.lead_rows() >= 10 && tail.lead_rows() < 90);
    assert_eq!(
        &lead(&tail)[tail.lead_rows() - 10..],
        &(80..90).map(f64::from).collect::<Vec<_>>()[..]
    );
}

#[test]
fn a_lazy_anchor_keeps_its_borrowed_raw_rows_in_the_lead() {
    let raw = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((0..700).map(|i| i as f64).collect())],
        None,
    )
    .unwrap();
    let mut source = LiveFrame::new(raw).unwrap();
    let mut budget = MemoryBudget::host_default();
    let ast = (*parse("ema:5 + ma:8").unwrap()).clone();
    source
        .install_computed("ma:3", ma_ast(), IndicatorOptions::default(), &mut budget)
        .unwrap();
    source
        .install_computed(
            "ema:5 + ma:8",
            ast.clone(),
            IndicatorOptions::default(),
            &mut budget,
        )
        .unwrap();
    let cp = session::capture(
        &source.data_frame_in(&mut volas_core::MemoryBudget::host_default()).unwrap(),
        &ast,
        600,
        IndicatorOptions::default(),
    )
    .unwrap()
    .unwrap();
    let cp = checkpoints::rebind(&source, &ast, cp);
    source.publish_fixture_anchors("ema:5 + ma:8", vec![cp], &mut volas_core::MemoryBudget::host_default())
        .unwrap();

    let tail = source.slice_rows(610, 700, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        tail.computed_checkpoint("ema:5 + ma:8").map(|c| c.at),
        Some(599)
    );
    let expected_lead = lead(&tail);
    assert!(expected_lead.len() >= 10);

    let dropped = tail.drop_columns(&["ma:3"], &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(lead(&dropped), expected_lead);

    let plain = LiveFrame::new(tail.frame().try_clone().unwrap()).unwrap();
    let restored = plain
        .with_continuation(
            tail.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap(),
            |name| {
                let m = meta(&tail, name);
                Ok(((*m.directive).clone(), m.reach))
            },
            |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()
        )
        .unwrap();
    let dropped_restored = restored.drop_columns(&["ma:3"], &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(lead(&dropped_restored), expected_lead);
}

#[test]
fn a_nested_slice_uses_an_earlier_anchor_when_the_latest_lacks_raw_coverage() {
    let raw = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((0..700).map(|i| i as f64).collect())],
        None,
    )
    .unwrap();
    let mut source = LiveFrame::new(raw).unwrap();
    let ast = (*parse("ema:5").unwrap()).clone();
    source
        .install_computed(
            "ema:5",
            ast.clone(),
            IndicatorOptions::default(),
            &mut MemoryBudget::host_default(),
        )
        .unwrap();
    for at in [599, 619, 639] {
        let cp = session::capture(
            &source.data_frame_in(&mut volas_core::MemoryBudget::host_default()).unwrap(),
            &ast,
            at + 1,
            IndicatorOptions::default(),
        )
        .unwrap()
        .unwrap();
        source.publish_fixture_anchors("ema:5", vec![checkpoints::rebind(&source, &ast, cp)], &mut MemoryBudget::host_default())
            .unwrap();
    }
    let tail = source.slice_rows(610, 700, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let nested = tail.slice_rows(35, 90, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(nested.origin(), 645);
    assert!(nested
        .computed_checkpoint("ema:5")
        .is_some_and(|cp| cp.at < 645));
    assert_eq!(lead(&nested).last().copied(), Some(644.0));
}

#[test]
fn a_nested_slice_seals_the_boundary_when_no_nearby_point_can_replay() {
    let raw = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((0..1400).map(|i| i as f64).collect())],
        None,
    )
    .unwrap();
    let mut source = LiveFrame::new(raw).unwrap();
    let vals =
        volas_directive::execute(source.frame(), &ema_ast(), IndicatorOptions::default()).unwrap();
    checkpoints::install_words(
        &mut source,
        "ema",
        &ema_ast(),
        vals,
        [None, None],
        Vec::new(),
    );
    let tail = source.slice_rows(610, 1400, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let nested = tail.slice_rows(630, 790, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(nested.origin(), 1240);
    assert_eq!(
        nested.computed_checkpoint("ema").map(|cp| cp.at),
        Some(1239)
    );
}

#[test]
fn compaction_keeps_the_raw_rows_borrowed_by_a_promoted_pending_point() {
    let raw = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((0..700).map(|i| i as f64).collect())],
        None,
    )
    .unwrap();
    let mut source = LiveFrame::new(raw).unwrap();
    let mut budget = MemoryBudget::host_default();
    let ast = (*parse("ema:5 + ma:8").unwrap()).clone();
    source
        .install_computed(
            "ema:5 + ma:8",
            ast,
            IndicatorOptions::default(),
            &mut budget,
        )
        .unwrap();
    source.compact_to(80, &mut budget).unwrap();
    assert_eq!(source.origin(), 620);
    assert!(source.computed_checkpoint("ema:5 + ma:8").is_some());
    assert!(!source.has_computed_pending("ema:5 + ma:8", 619));
}

#[test]
fn compaction_replaces_a_pending_point_with_its_sealed_record() {
    let raw = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((0..700).map(|i| i as f64).collect())],
        None,
    )
    .unwrap();
    let mut source = LiveFrame::new(raw).unwrap();
    let mut budget = MemoryBudget::host_default();
    let ast = (*parse("ema:5").unwrap()).clone();
    source
        .install_computed(
            "ema:5",
            ast.clone(),
            IndicatorOptions::default(),
            &mut budget,
        )
        .unwrap();
    let pending = session::capture(
        &source.data_frame_in(&mut volas_core::MemoryBudget::host_default()).unwrap(),
        &ast,
        620,
        IndicatorOptions::default(),
    )
    .unwrap()
    .unwrap();
    let pending = checkpoints::rebind(&source, &ast, pending);
    checkpoints::publish_pending(&mut source, "ema:5", pending, &mut MemoryBudget::host_default()).unwrap();
    assert!(source.has_computed_pending("ema:5", 619));
    source.compact_to(80, &mut budget).unwrap();
    assert_eq!(source.origin(), 620);
    assert_eq!(
        source.computed_checkpoint("ema:5").map(|cp| cp.at),
        Some(619)
    );
    assert!(!source.has_computed_pending("ema:5", 619));
}

#[test]
fn reusing_a_dropped_label_keeps_the_compacted_recursive_checkpoint() {
    let raw = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((0..10).map(|i| i as f64).collect())],
        None,
    )
    .unwrap();
    let mut target = LiveFrame::new(raw).unwrap();
    let mut budget = MemoryBudget::host_default();
    target
        .install_computed("ema:5", ema_ast(), IndicatorOptions::default(), &mut budget)
        .unwrap();
    target.compact_to(6, &mut budget).unwrap();
    assert_eq!((target.origin(), target.height()), (4, 6));
    assert_eq!(target.computed_checkpoint("ema:5").map(|cp| cp.at), Some(3));

    let rows = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![100.0, 101.0])],
        Some(Index::new(None, IndexKind::Int64(vec![1, 11].into())).unwrap()),
    )
    .unwrap();
    target.append_rows(&rows, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!((target.origin(), target.height()), (4, 8));
    assert_eq!(
        target.frame().index().to_i64_labels().unwrap(),
        vec![4, 5, 6, 7, 8, 9, 1, 11]
    );
    assert_eq!(target.computed_checkpoint("ema:5").map(|cp| cp.at), Some(3));
    assert!(target.is_computed("ema:5"));
    assert_eq!(meta(&target, "ema:5").valid_rows, 6);
}

use checkpoints::PublishAnchorFixture;
