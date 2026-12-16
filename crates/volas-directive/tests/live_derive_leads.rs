#[path = "support/checkpoints.rs"]
mod checkpoints;

#[path = "support/session.rs"]
mod session;

use volas_core::{CellWrite, Column, DType, DataFrame, MemoryBudget, Scalar, VolasError};
use volas_compute::IndicatorOptions;
use volas_directive::live::{
    CachePublication, CacheStates, Checkpoint, ComputedMeta, History, LiveFrame, Reach,
    StateBuffer, ANCHOR_SPACING,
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

fn state_words(buf: &Option<StateBuffer>) -> Option<Vec<f64>> {
    buf.as_ref().map(|w| w.words().unwrap().to_vec())
}

fn state_at(df: &LiveFrame, name: &str, at: usize, words: Vec<f64>) -> Checkpoint {
    let key = df.computed_binding_key(name).unwrap();
    let since = df.computed_since(name).unwrap();
    let opts = df.computed_options(name).unwrap();
    let binding = df
        .checkpoint_binding(key.into(), opts, since, at + 1)
        .unwrap();
    Checkpoint::with_state_in(binding, volas_compute::StateWords::from_vec_in(words, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap()
}

fn raw_at(df: &LiveFrame, name: &str, at: usize) -> Checkpoint {
    let key = df.computed_binding_key(name).unwrap();
    let since = df.computed_since(name).unwrap();
    let opts = df.computed_options(name).unwrap();
    let binding = df
        .checkpoint_binding(key.into(), opts, since, at + 1)
        .unwrap();
    Checkpoint::with_raw_in(binding, vec![], &mut volas_core::MemoryBudget::host_default()).unwrap()
}

fn set_states(df: &mut LiveFrame, name: &str, last: Option<Vec<f64>>, prev: Option<Vec<f64>>) {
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
            continues: true,
            states: CacheStates::Words([last, prev]),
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
    for (name, node, retention) in [
        ("ma", ma_ast(), reach(2, 3, 2, History::Window)),
        ("ema", ema_ast(), reach(4, 0, 4, History::Recursive)),
    ] {
        let pos = live.frame().column_pos(name).unwrap();
        let proof = checkpoints::binding(&live, &node, 0, rows);
        live.replace_column_role(
            pos, name, None,
            Some((node, retention, proof.key, Default::default())),
            0, &mut volas_core::MemoryBudget::host_default(),
        ).unwrap();
    }
    set_states(&mut live, "ma", None, None);
    let last = rows as f64 - 1.0;
    set_states(&mut live, "ema", Some(vec![last]), Some(vec![last - 1.0]));
    live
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

#[test]
fn a_multi_column_float_lead_keeps_copied_history_after_writes_and_drops() {
    for rows in [0, 5] {
        let mut df = frame(100);
        df.assign_column_with_tf("open", Column::f64((0..100).map(|i| 1000.0 + i as f64).collect()), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
        let ma_open = (*parse("ma:3@open").unwrap()).clone();
        checkpoints::publish_fixture(&mut df, "ma", ma_open, reach(2, 3, 2, History::Window))
            .unwrap();
        let cp = session::capture(
            &df.data_frame_in(&mut volas_core::MemoryBudget::host_default()).unwrap(),
            &ema_ast(),
            90,
            IndicatorOptions::default(),
        )
        .unwrap()
        .unwrap();
        df.publish_fixture_anchors("ema", vec![checkpoints::rebind(&df, &ema_ast(), cp)], &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        let mut tail = df.slice_rows(90, 90 + rows, &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert_eq!(tail.height(), rows);
        assert!(tail.lead_rows() >= 3);
        let n = tail.lead_rows();
        assert_eq!(&lead(&tail)[n - 3..], &[87.0, 88.0, 89.0]);
        assert_eq!(&lead_of(&tail, "open")[n - 3..], &[1087.0, 1088.0, 1089.0]);
        df.assign_column_with_tf("open", Column::f64(vec![0.0; 100]), None, &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        drop(df);
        tail.assign_column_with_tf("open", Column::f64(vec![7.0; rows]), None, &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        let dropped = tail.drop_columns(&["close"], &mut volas_core::MemoryBudget::host_default()).unwrap();
        let dn = dropped.lead_rows();
        assert_eq!(
            &lead_of(&dropped, "open")[dn - 3..],
            &[1087.0, 1088.0, 1089.0]
        );
        assert_eq!(
            dropped
                .frame()
                .column("open")
                .unwrap()
                .to_f64_vec()
                .unwrap(),
            vec![7.0; rows]
        );
    }
}

#[test]
fn a_joint_visible_and_lead_slab_preserves_float_bits_and_separate_nan_facts() {
    let payload = f64::from_bits(0x7ff8_0000_0000_0073);
    let mut x = vec![1.0; 100];
    x[88] = payload;
    x[91] = -0.0;
    let mut y = vec![2.0; 100];
    y[91] = payload;
    let raw = DataFrame::new(
        vec!["x".into(), "y".into(), "ma".into()],
        vec![Column::f64(x), Column::f64(y), Column::f64(vec![0.0; 100])],
        None,
    )
    .unwrap();
    assert!(raw.column("x").unwrap().has_nan());
    let mut df = LiveFrame::new(raw).unwrap();
    checkpoints::publish_fixture(&mut df, "ma", (*parse("ma:3@x").unwrap()).clone(), reach(2, 3, 2, History::Window))
        .unwrap();
    let copied = df.slice_rows(90, 95, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(copied.lead_rows(), 3);
    assert_eq!(lead_of(&copied, "x")[1].to_bits(), payload.to_bits());
    assert_eq!(
        copied.frame().column("x").unwrap().as_f64().unwrap()[1].to_bits(),
        (-0.0f64).to_bits()
    );
    assert_eq!(
        copied.frame().column("y").unwrap().as_f64().unwrap()[1].to_bits(),
        payload.to_bits()
    );
    assert!(!copied.frame().column("x").unwrap().has_nan());
    assert!(copied.frame().column("y").unwrap().has_nan());
}

#[test]
fn a_prefix_copy_writes_only_its_visible_range_and_releases_the_source() {
    let raw = DataFrame::new(
        vec!["x".into(), "y".into(), "ma".into()],
        vec![
            Column::f64((0..100).map(f64::from).collect()),
            Column::f64(vec![2.0; 100]),
            Column::f64(vec![0.0; 100]),
        ],
        None,
    )
    .unwrap();
    assert!(!raw.column("x").unwrap().has_nan());
    let mut df = LiveFrame::new(raw).unwrap();
    checkpoints::publish_fixture(&mut df, "ma", (*parse("ma:3@x").unwrap()).clone(), reach(2, 3, 2, History::Window))
        .unwrap();
    let mut copied = df.slice_rows(90, 95, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(lead_of(&copied, "x"), vec![87.0, 88.0, 89.0]);
    df.apply_cell_writes(
        vec![CellWrite {
            col: 0,
            rows: vec![90],
            values: Column::f64(vec![f64::NAN]),
        }],
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
    copied
        .apply_cell_writes(
            vec![CellWrite {
                col: 0,
                rows: vec![0],
                values: Column::f64(vec![8.0]),
            }],
            &mut MemoryBudget::host_default(),
        )
        .unwrap();
    assert_eq!(lead_of(&copied, "x"), vec![87.0, 88.0, 89.0]);
    assert_eq!(
        copied.frame().column("x").unwrap().to_f64_vec().unwrap(),
        vec![8.0, 91.0, 92.0, 93.0, 94.0]
    );
    assert_eq!(
        copied.frame().column("y").unwrap().to_f64_vec().unwrap(),
        vec![2.0; 5]
    );
}

#[test]
fn a_row_selection_keeps_only_the_first_present_value_before_its_end() {
    let raw = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((0..10).map(|i| i as f64).collect())],
        None,
    )
    .unwrap();
    let mut df = LiveFrame::new(raw).unwrap();
    // ma:5 has first valid value at row 4 (0..4 are NaN).
    let ast = (*parse("ma:5").unwrap()).clone();
    df.install_computed(
        "ma:5",
        ast,
        IndicatorOptions::default(),
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
    assert_eq!(checkpoints::published_first_present(&df, "ma:5"), Some(4));
    for (start, end, expected) in [
        (0, 0, None),
        (0, 4, None),
        (2, 5, Some(4)),
        (7, 10, Some(4)),
    ] {
        let copy = df.slice_rows(start, end, &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert_eq!(
            checkpoints::published_first_present(&copy, "ma:5"),
            expected,
            "({start}, {end})"
        );
    }
}

#[test]
fn a_tail_keeps_every_cached_column_with_its_states_and_lead() {
    let df = frame(10);
    let tail = df.slice_rows(7, 10, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!((tail.origin(), tail.height()), (7, 3));
    assert_eq!(df.computed_directive("ema"), tail.computed_directive("ema"));
    assert_eq!(
        (meta(&tail, "ma").valid_rows, meta(&tail, "ema").valid_rows),
        (3, 3)
    );
    assert_eq!(
        (
            state_words(&meta(&tail, "ema").state),
            state_words(&meta(&tail, "ema").state_before_last)
        ),
        (Some(vec![9.0]), Some(vec![8.0]))
    );
    assert_eq!(tail.computed_resume_buffer("ema").and_then(|state| state.words().map(|words| (words, tail.origin()))), Some((&[9.0][..], 7)));
    assert_eq!(lead(&tail), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(tail.lead_rows(), 7);
    assert_eq!(tail.led_in(&tail, 4, &mut volas_core::MemoryBudget::host_default()).unwrap().origin(), 3);
    assert!(lead_of(&tail, "ma").iter().all(|v| v.is_nan())); // data rows only
                                                              // A one-row tail keeps no state before its only row.
    let one = df.slice_rows(9, 10, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        (
            state_words(&meta(&one, "ema").state),
            state_words(&meta(&one, "ema").state_before_last)
        ),
        (Some(vec![9.0]), None)
    );
}

#[test]
fn a_recursion_without_a_state_keeps_its_whole_history() {
    let mut df = frame(10);
    df.assign_column_with_tf("kcw", Column::f64(vec![0.0; 10]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    checkpoints::publish_fixture(&mut df, "kcw", ema_ast(), reach(1, 0, 1, History::Recursive))
        .unwrap();
    let tail = df.slice_rows(6, 10, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(lead(&tail), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    let again = tail.slice_rows(3, 4, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(lead(&again), (0..9).map(f64::from).collect::<Vec<_>>());
    let mut stale = df.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    checkpoints::write_changed_input(&mut stale, "close").unwrap(); // every state dropped
    assert_eq!(stale.slice_rows(8, 10, &mut volas_core::MemoryBudget::host_default()).unwrap().lead_rows(), 8);
}

#[test]
fn a_lead_keeps_its_history_whatever_dtype_a_column_takes() {
    let mut df = frame(10);
    df.assign_column_with_tf("close", Column::f64((0..10).map(|i| i as f64 + 0.123456789).collect()), None, &mut volas_core::MemoryBudget::host_default())
    .unwrap();
    checkpoints::publish_fixture(&mut df, "ma", ma_ast(), reach(2, 3, 2, History::Window))
        .unwrap();
    let tail = df.slice_rows(7, 10, &mut volas_core::MemoryBudget::host_default()).unwrap();
    for col in [Column::i64(vec![7, 8, 9]), Column::f32(vec![7.5, 8.5, 9.5])] {
        let mut written = tail.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
        written.assign_column_with_tf("close", col, None, &mut volas_core::MemoryBudget::host_default()).unwrap();
        let led = written.led_in(&written, 3, &mut volas_core::MemoryBudget::host_default()).unwrap();
        let close = led.frame().column("close").unwrap();
        assert_eq!(
            (close.dtype(), close.to_f64_vec().unwrap()[0]),
            (DType::F64, 4.123456789)
        );
    }
    let mut text = tail.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let before = text.frame().column("close").unwrap().clone();
    assert!(matches!(
        text.assign_column_with_tf("close", Column::str(vec!["a".into(); 3]), None, &mut volas_core::MemoryBudget::host_default()),
        Err(VolasError::DType(_))
    ));
    assert!(text.frame().column("close").unwrap().equals(&before));
}

#[test]
fn a_lead_shrinks_with_the_columns_that_read_it() {
    let raw = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((0..100).map(|i| i as f64).collect())],
        None,
    )
    .unwrap();
    let mut df = LiveFrame::new(raw).unwrap();
    let mut budget = MemoryBudget::host_default();
    df.install_computed("ma:3", ma_ast(), IndicatorOptions::default(), &mut budget)
        .unwrap();
    df.install_computed("ema:5", ema_ast(), IndicatorOptions::default(), &mut budget)
        .unwrap();
    df.assign_column_with_tf("kcw", Column::f64(vec![0.0; 100]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    checkpoints::publish_fixture(&mut df, "kcw", ema_ast(), reach(1, 0, 1, History::Recursive))
        .unwrap();
    // Anchor ema:5 at row 89.
    let anchor = session::capture(
        &df.data_frame_in(&mut volas_core::MemoryBudget::host_default()).unwrap(),
        &ema_ast(),
        90,
        IndicatorOptions::default(),
    )
    .unwrap()
    .unwrap();
    let anchor = checkpoints::rebind(&df, &ema_ast(), anchor);
    df.publish_fixture_anchors("ema:5", vec![anchor], &mut volas_core::MemoryBudget::host_default()).unwrap();
    let tail = df.slice_rows(90, 100, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(tail.lead_rows(), 90);
    // Dropping kcw shrinks lead to what ma:3 + ema:5 need.
    let dropped = tail.drop_columns(&["kcw", "nope"], &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        (
            dropped.is_computed("ema:5"),
            dropped.frame().has_column("kcw")
        ),
        (true, false)
    );
    assert!(dropped.lead_rows() <= 3);
    assert_eq!(
        dropped.computed_checkpoint("ema:5").map(|cp| cp.at),
        Some(89)
    );
    // Writing kcw stops it being cached and shrinks lead.
    let mut written = tail.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    checkpoints::write_changed_input(&mut written, "kcw").unwrap();
    assert!(written.lead_rows() <= 3);
    // Dropping all computed columns releases the entire lead.
    let mut bare = dropped.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    checkpoints::write_changed_input(&mut bare, "ema:5").unwrap();
    checkpoints::write_changed_input(&mut bare, "ma:3").unwrap();
    assert_eq!(bare.lead_rows(), 0);
    // A data column the lead does not hold takes any dtype.
    let mut added = bare.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    added.assign_column_with_tf("x", Column::f64(vec![0.0; 10]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    added.assign_column_with_tf("x", Column::str(vec!["a".into(); 10]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
}

#[test]
fn anchors_follow_the_rows_and_a_write_drops_them() {
    let mut df = frame(10);
    for at in [2, 5, 8, 5] {
        let point = state_at(&df, "ema", at, vec![at as f64]);
        df.publish_fixture_anchors("ema", vec![point], &mut MemoryBudget::host_default()).unwrap();
    }
    let anchors = df.computed_anchors_ref("ema").unwrap();
    assert_eq!(anchors.nearest(6).map(|cp| cp.at), Some(5));
    assert_eq!(anchors.nearest(1), None);
    let copied_frame = df.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let copied = copied_frame.computed_anchors_ref("ema").unwrap();
    assert!(std::ptr::eq(
        &*copied.nearest(5).unwrap(),
        &*anchors.nearest(5).unwrap()
    ));
    let mut sub = df.slice_rows(4, 9, &mut MemoryBudget::host_default()).unwrap();
    let shared = sub.computed_anchors_ref("ema").unwrap();
    assert_eq!(shared.nearest(7).map(|cp| cp.at), Some(5));
    let point = state_at(&df, "ema", 6, vec![6.0]);
    sub.publish_fixture_anchors("ema", vec![point], &mut MemoryBudget::host_default()).unwrap();
    let shared = sub.computed_anchors_ref("ema").unwrap();
    let snapshot = shared.snapshot_in(&mut MemoryBudget::host_default()).unwrap();
    snapshot.keep_all_in(vec![raw_at(&df, "ema", 8)], &mut MemoryBudget::host_default()).unwrap();
    assert_eq!(snapshot.nearest(8).unwrap().at, 8);
    assert_eq!(anchors.nearest(7).map(|cp| cp.at), Some(5));
    assert_eq!(shared.nearest(7).map(|cp| cp.at), Some(6));
    checkpoints::write_changed_input(&mut df, "close").unwrap();
    assert!(df
        .computed_anchors_ref("ema")
        .unwrap()
        .nearest(usize::MAX)
        .is_none());
    assert!(df.computed_anchors_ref("close").is_none());
}

#[test]
fn a_selection_from_the_history_start_needs_no_lead() {
    let df = frame(10);
    assert_eq!(df.slice_rows(0, 10, &mut volas_core::MemoryBudget::host_default()).unwrap().lead_rows(), 0);
    assert_eq!(lead(&df.slice_rows(2, 10, &mut volas_core::MemoryBudget::host_default()).unwrap()), vec![0.0, 1.0]);
}

#[test]
fn a_middle_selection_carries_no_states_and_replays_nothing() {
    let df = frame(10);
    let mid = df.slice_rows(3, 6, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        (
            state_words(&meta(&mid, "ema").state),
            state_words(&meta(&mid, "ema").state_before_last)
        ),
        (None, None)
    );
    assert_eq!(
        (
            mid.computed_resume_buffer("ema").and_then(|state| state.words().map(|words| (words, mid.origin()))),
            meta(&mid, "ema").valid_rows
        ),
        (None, 3)
    );
    assert_eq!(state_words(&meta(&mid, "ma").state), None);
    assert_eq!(mid.lead_rows(), 3); // ema's whole history before it
}

#[test]
fn a_stale_source_keeps_its_valid_rows_and_its_state_where_it_is() {
    let mut df = frame(10);
    df.append_rows(
        &DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(vec![10.0, 11.0])],
            None,
        )
        .unwrap(),
     &mut volas_core::MemoryBudget::host_default())
    .unwrap();
    let tail = df.slice_rows(8, 12, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(meta(&tail, "ema").valid_rows, 2);
    assert_eq!(tail.computed_resume_buffer("ema").and_then(|state| state.words().map(|words| (words, tail.origin()))), Some((&[9.0][..], 8)));
    let after = df.slice_rows(10, 12, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        (
            meta(&after, "ema").valid_rows,
            state_words(&meta(&after, "ema").state)
        ),
        (0, None)
    );
    assert!(after.has_stale_computed());
}

#[test]
fn a_selection_of_a_selection_takes_its_lead_from_both() {
    let df = frame(10);
    let tail = df.slice_rows(6, 10, &mut volas_core::MemoryBudget::host_default()).unwrap(); // lead rows 0..6
    let again = tail.slice_rows(1, 4, &mut volas_core::MemoryBudget::host_default()).unwrap(); // rows 7..10: lead rows 0..7
    assert_eq!(again.origin(), 7);
    assert_eq!(lead(&again), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let mut wide = tail.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    wide.assign_column_with_tf("x", Column::f64(vec![1.0; 4]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let led = wide.slice_rows(1, 4, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let x = lead_of(&led, "x");
    assert!(x[..6].iter().all(|v| v.is_nan()) && x[6] == 1.0);
}

#[test]
fn the_led_frame_puts_the_lead_rows_before_row_0() {
    let df = frame(10);
    let tail = df.slice_rows(7, 10, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let led = tail.led_in(&tail, 2, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!((led.origin(), led.height()), (5, 5));
    assert_eq!(
        led.frame().column("close").unwrap().to_f64_vec().unwrap(),
        vec![5.0, 6.0, 7.0, 8.0, 9.0]
    );
    let led = tail.led_in(&tail, 9, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(led.height(), 10);
    assert!(led.frame().column("ma").unwrap().to_f64_vec().unwrap()[0].is_nan());
    assert!(df.led_in(&df, 3, &mut volas_core::MemoryBudget::host_default()).unwrap().frame().equals(df.frame()));
    assert_eq!(df.lead_rows(), 0);
}

#[test]
fn checkpoints_follow_the_rows_they_cover() {
    let raw = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((0..10).map(|i| i as f64).collect())],
        None,
    )
    .unwrap();
    let mut df = LiveFrame::new(raw).unwrap();
    df.install_computed(
        "ema:5",
        ema_ast(),
        IndicatorOptions::default(),
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
    let cp = session::capture(
        &df.data_frame_in(&mut volas_core::MemoryBudget::host_default()).unwrap(),
        &ema_ast(),
        5,
        IndicatorOptions::default(),
    )
    .unwrap()
    .unwrap();
    let cp = checkpoints::rebind(&df, &ema_ast(), cp);
    df.publish_fixture_anchors("ema:5", vec![cp.clone()], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let kept = df.slice_rows(5, 10, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(kept.computed_checkpoint("ema:5"), Some(&cp));
    let later = kept.slice_rows(1, 5, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(later.computed_checkpoint("ema:5"), Some(&cp));
}

#[test]
fn a_selection_keeps_the_nearest_point_of_a_history_within_the_anchor_spacing() {
    let n = ANCHOR_SPACING + 20;
    let raw = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((0..n).map(|i| i as f64).collect())],
        None,
    )
    .unwrap();
    let mut df = LiveFrame::new(raw).unwrap();
    let vals =
        volas_directive::execute(df.frame(), &ema_ast(), IndicatorOptions::default()).unwrap();
    checkpoints::install_words(&mut df, "ema", &ema_ast(), vals, [None, None], Vec::new());
    let first = ANCHOR_SPACING + 10;
    // Farther than ANCHOR_SPACING without an anchor -> boundary is replayed at first - 1.
    let far = df.slice_rows(first, n, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        far.computed_checkpoint("ema").map(|cp| cp.at),
        Some(first - 1)
    );
    // Install an anchor within ANCHOR_SPACING before `first`.
    let at = ANCHOR_SPACING - 1;
    let anchor = session::capture(
        &df.data_frame_in(&mut volas_core::MemoryBudget::host_default()).unwrap(),
        &ema_ast(),
        at + 1,
        IndicatorOptions::default(),
    )
    .unwrap()
    .unwrap();
    let anchor = checkpoints::rebind(&df, &ema_ast(), anchor);
    df.publish_fixture_anchors("ema", vec![anchor], &mut volas_core::MemoryBudget::host_default()).unwrap();
    let near = df.slice_rows(first, n, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(near.computed_checkpoint("ema").map(|cp| cp.at), Some(at));
    assert_eq!(near.lead_rows(), first - at - 1);
}

#[test]
fn a_selection_of_an_anchored_history_replays_no_boundary() {
    let n = 3 * ANCHOR_SPACING;
    let raw = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((0..n).map(|i| i as f64).collect())],
        None,
    )
    .unwrap();
    let mut df = LiveFrame::new(raw).unwrap();
    df.install_computed(
        "ema:5",
        ema_ast(),
        IndicatorOptions::default(),
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
    for k in 1..3 {
        let at = k * ANCHOR_SPACING - 1;
        let cp = session::capture(
            &df.data_frame_in(&mut volas_core::MemoryBudget::host_default()).unwrap(),
            &ema_ast(),
            at + 1,
            IndicatorOptions::default(),
        )
        .unwrap()
        .unwrap();
        df.publish_fixture_anchors("ema:5", vec![checkpoints::rebind(&df, &ema_ast(), cp)], &mut MemoryBudget::host_default())
            .unwrap();
    }
    for (start, end) in [
        (n - 100, n),
        (2 * ANCHOR_SPACING, n),
        (ANCHOR_SPACING + 5, n),
        (ANCHOR_SPACING + 9, n - 9),
    ] {
        let sub = df.slice_rows(start, end, &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert!(
            sub.computed_checkpoint("ema:5")
                .is_some_and(|cp| cp.at < start),
            "{start}"
        );
        let again = sub.slice_rows(3, sub.height(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert!(again.computed_checkpoint("ema:5").is_some(), "{start}");
    }
}

#[test]
fn a_selection_shares_immutable_states_and_continues_independently() {
    let source = frame(10);
    let mut tail = source.slice_rows(7, 10, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let source_state = source.computed_resume_buffer("ema").and_then(|state| state.words().map(|words| (words, source.origin()))).unwrap().0.as_ptr();
    assert_eq!(
        tail.computed_resume_buffer("ema").and_then(|state| state.words().map(|words| (words, tail.origin()))).unwrap().0.as_ptr(),
        source_state
    );
    let mut sibling = tail.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    for selected in [&mut tail, &mut sibling] {
        selected
            .append_rows(
                &DataFrame::new(vec!["close".into()], vec![Column::f64(vec![10.0])], None).unwrap(),
             &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        selected
            .advance_computed_in("ema", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
                session.step_words(frame, |_, prior, _, next| {
                    next.copy_from_slice(prior);
                    next[0] += 1.0;
                    Ok(Some(Scalar::F64(next[0])))
                })?;
                Ok(())
            })
            .unwrap();
        assert_eq!(
            selected.frame().column("ema").unwrap().as_f64().unwrap()[3],
            10.0
        );
        assert_eq!(selected.computed_resume_buffer("ema").and_then(|state| state.words().map(|words| (words, selected.origin()))).unwrap().0, &[10.0]);
    }
    assert_eq!(source.computed_resume_buffer("ema").and_then(|state| state.words().map(|words| (words, source.origin()))).unwrap().0, &[9.0]);
    assert_eq!(
        source.computed_resume_buffer("ema").and_then(|state| state.words().map(|words| (words, source.origin()))).unwrap().0.as_ptr(),
        source_state
    );
}

use checkpoints::PublishAnchorFixture;
