use super::*;
use crate::checkpoint_fixtures::{binding, retained, with_origin};
use crate::live::LiveFrame;
use std::collections::HashSet;
use volas_core::MemoryBudget;

fn admits_checkpoint(node: &Ast, checkpoint: &Checkpoint) -> bool {
    let binding = checkpoint.binding();
    validate_checkpoint_record(
        node,
        &binding.key,
        binding.options,
        binding.history_start,
        checkpoint,
    )
    .is_ok()
}

#[test]
fn replay_live_refuses_the_retained_copy_without_consuming_the_checkpoint() {
    let df = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((1..=12).map(f64::from).collect())],
        None,
    )
    .unwrap();
    let node = crate::parse("ema:3").unwrap();
    let state = super::super::initial_state(&df, &node, 8, Default::default())
        .unwrap()
        .unwrap();
    let live = LiveFrame::new(df.clone()).unwrap();
    let checkpoint = Checkpoint::with_state_in(
        binding(&live, &node, 0, 8),
        volas_compute::StateWords::from_vec_in(state.clone(), &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default())
    .unwrap();
    let cap = super::super::plan::test_workspace(size_of_val(state.as_slice()) * 2 - 1);
    let frame = Frame::live(&live, &cap);
    let replayed = replay_for(frame, &node, &checkpoint, 8, 0, 0)
        .unwrap()
        .unwrap();
    assert!(replayed.values.is_empty());
    assert_eq!(replayed.point.state.as_deref(), Some(state.as_slice()));
    assert!(matches!(
        replay_live_in(frame, &node, &checkpoint, 9, 0),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(checkpoint.state.as_deref(), Some(state.as_slice()));
    assert_eq!(df.column("close").unwrap().as_f64().unwrap()[8], 9.0);
}

#[test]
fn chain_live_refuses_to_grow_the_copy_beside_retained_words() {
    let df = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((1..=32).map(f64::from).collect())],
        None,
    )
    .unwrap();
    let node = crate::parse("ema:3@(ma:2)").unwrap();
    let state = super::super::initial_state(&df, &node, df.height(), Default::default())
        .unwrap()
        .unwrap();
    let live = LiveFrame::new(df.clone()).unwrap();
    let checkpoint = Checkpoint::with_state_in(
        binding(&live, &node, 0, df.height()),
        volas_compute::StateWords::from_vec_in(state.clone(), &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default())
    .unwrap();
    let words = checkpoint.state.as_deref().unwrap();
    let cap = super::super::plan::test_workspace(size_of_val(words) + size_of::<f64>());
    let frame = Frame::live(&live, &cap);
    assert!(matches!(
        super::super::chain::live(frame, &node, words),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(words, state.as_slice());
    assert_eq!(df.column("close").unwrap().as_f64().unwrap()[31], 32.0);
}

#[test]
fn a_wide_prefix_replay_publishes_a_checkpoint_on_its_final_grid_row() {
    let node = crate::parse("apo:2,100,8@(1)").unwrap();
    let grid = AnchorSchedule::new(&node);
    let end = grid.next_end(0, 0).unwrap();
    let df = DataFrame::from_columns(Vec::new(), Vec::new(), end + 2).unwrap();
    let mut budget = MemoryBudget::host_default();
    let ws = budget.workspace("test");
    let (last, anchors) = replay_anchored_prefix(Frame::new(&df, &ws), &node, 0, end - 1, end + 1, &mut budget)
        .unwrap()
        .unwrap();
    assert_eq!(last.at, end - 1);
    assert_eq!(anchors.len(), 1);
    let bits = |checkpoint: &Checkpoint| {
        checkpoint
            .state
            .as_deref()
            .unwrap()
            .iter()
            .map(|word| word.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(&last), bits(&anchors[0]));
    assert_eq!(
        grid.spacing,
        bits(&last).len().max(crate::live::ANCHOR_SPACING)
    );
    let published = checkpoints(
        &df,
        &node,
        vec![(end, last.state.clone().unwrap())],
        Default::default(),
    );
    assert_eq!(published[0].at, end - 1);
    assert_eq!(bits(&published[0]), bits(&last));
}

#[test]
fn raw_anchor_replay_declines_when_the_next_grid_point_overflows() {
    let origin = usize::MAX - 2;
    let col = Column::f64(vec![1.0, 2.0]);
    let df = with_origin(
        DataFrame::new(vec!["close".into()], vec![col.clone()], None).unwrap(),
        origin,
    );
    let node = crate::parse("ema:2").unwrap();
    let raw = Checkpoint::with_raw_in(
        binding(&df, &node, origin, origin + 1),
        vec![("close".into(), col.slice(0, 1).unwrap())], &mut volas_core::MemoryBudget::host_default())
    .unwrap();
    let mut budget = MemoryBudget::host_default();
    let ws = budget.workspace("test");
    assert!(join_raw(Frame::live(&df, &ws), &node, &raw, 2, RawMarks::None, 0, &mut budget)
        .unwrap()
        .is_some());
    assert!(
        replay_raw_anchors(Frame::live(&df, &ws), &node, &raw, origin + 1, origin + 1, &mut budget)
            .unwrap()
            .is_none()
    );
}

#[test]
fn checkpoint_rejects_an_end_outside_the_frame_before_offsetting_it() {
    let df = with_origin(
        DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0])], None).unwrap(),
        1,
    );
    let node = crate::parse("ema:5").unwrap();
    let ws = MemoryBudget::host_default().workspace("test");
    assert!(
        checkpoint_in(Frame::live(&df, &ws), &node, Some(vec![]), usize::MAX, true)
            .unwrap()
            .is_none()
    );
}

/// A checkpoint is a caller's: the row it names and the rows it holds are checked
/// against each other and the frame, never trusted — a row past every `usize`, or more
/// raw rows than the history has up to its row, is no checkpoint to replay.
#[test]
fn a_checkpoint_whose_row_and_rows_disagree_is_not_replayed() {
    let df = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((0..30).map(|i| 100.0 + i as f64).collect())],
        None,
    )
    .unwrap();
    let live = LiveFrame::new(df.clone()).unwrap();
    let node = crate::parse("ema:5").unwrap();
    let raw = |n| {
        vec![(
            "close".to_string(),
            df.column("close").unwrap().slice(0, n).unwrap(),
        )]
    };
    let own = Checkpoint::with_raw_in(binding(&live, &node, 0, 2), raw(2), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let ws = MemoryBudget::host_default().workspace("test");
    assert!(replay_in(Frame::live(&live, &ws), &node, &own, 20, 0)
        .unwrap()
        .is_some());
    let sealed = crate::session_fixtures::capture(&df, &node, 10, Default::default())
        .unwrap()
        .unwrap();
    assert!(sealed.state.is_some() && crate::owner_cases::CarriedReplay::new(&df, &node, &sealed).through(20, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().is_some());
    assert!(live
        .checkpoint_binding(own.binding().key.clone(), Default::default(), 0, usize::MAX)
        .is_err());
    assert!(Checkpoint::with_raw_in(binding(&live, &node, 0, 3), raw(10), &mut volas_core::MemoryBudget::host_default()).is_err());
    let mut raw_off_end = own;
    raw_off_end.at = usize::MAX;
    let mut state_off_end = sealed;
    state_off_end.at = usize::MAX;
    let mut wrong_row_count = raw_off_end.clone();
    wrong_row_count.at = 2;
    for cp in [raw_off_end, state_off_end, wrong_row_count] {
        assert!(
            crate::owner_cases::CarriedReplay::new(&df, &node, &cp).through(20, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().is_none(),
            "at {}",
            cp.at
        );
        assert!(
            standalone_terminal_replay(&df, &node, &cp, 20, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().is_none(),
            "at {}",
            cp.at
        );
    }
}

#[test]
fn checkpoint_admission_enforces_state_xor_raw_and_exact_column_set() {
    let df = DataFrame::new(
        vec!["high".into(), "low".into(), "close".into(), "extra".into()],
        vec![
            Column::f64(vec![2., 3., 4., 5., 6., 7.]),
            Column::f64(vec![0., 1., 2., 3., 4., 5.]),
            Column::f64(vec![1., 2., 3., 4., 5., 6.]),
            Column::f64(vec![9., 9., 9., 9., 9., 9.]),
        ],
        None,
    )
    .unwrap();
    let live = LiveFrame::new(df.clone()).unwrap();
    let bind = |expr: &str| {
        let parsed = crate::parse(expr).unwrap();
        crate::bind_frame_resolved(&parsed, &|n| df.has_column(n).then(|| n.to_string())).unwrap()
    };
    let col = || Column::f64(vec![1., 2., 3.]);

    // Single recursive directive (ema:3)
    let ema = bind("ema:3");
    let expected = checkpoint_raw_columns(&ema, Default::default()).unwrap();
    assert_eq!(expected, HashSet::from(["close".to_string()]));
    let sealed = crate::session_fixtures::capture(&df, &ema, 4, Default::default()).unwrap().unwrap();
    assert!(admits_checkpoint(&ema, &sealed));
    let mut mixed = sealed.clone();
    mixed.raw = Box::new([("close".into(), col())]);
    assert!(!admits_checkpoint(&ema, &mixed));
    assert!(!admits_checkpoint(
        &ema,
        &Checkpoint::with_state_in(binding(&live, &ema, 0, 4), volas_compute::StateWords::from_vec_in(vec![99.0], &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default())
            .unwrap()
    ));
    assert!(admits_checkpoint(
        &ema,
        &Checkpoint::with_raw_in(binding(&live, &ema, 0, 3), vec![("close".into(), col())], &mut volas_core::MemoryBudget::host_default()).unwrap()
    ));
    let ema_binding = binding(&live, &ema, 0, 3);
    let mut empty_extent = ema_binding.clone();
    empty_extent.covered.start = empty_extent.covered.end;
    assert!(Checkpoint::with_raw_in(empty_extent, Vec::new(), &mut volas_core::MemoryBudget::host_default()).is_err());
    assert!(!admits_checkpoint(
        &ema,
        &Checkpoint::with_raw_in(
            ema_binding.clone(),
            vec![("close".into(), col()), ("extra".into(), col())], &mut volas_core::MemoryBudget::host_default())
        .unwrap()
    ));
    assert!(Checkpoint::with_raw_in(
        ema_binding,
        vec![("close".into(), col()), ("close".into(), col())], &mut volas_core::MemoryBudget::host_default())
    .is_err());

    // Multi-column directive (atr:3)
    let atr = bind("atr:3");
    assert!(admits_checkpoint(
        &atr,
        &Checkpoint::with_raw_in(
            binding(&live, &atr, 0, 3),
            vec![
                ("high".into(), col()),
                ("low".into(), col()),
                ("close".into(), col())
            ], &mut volas_core::MemoryBudget::host_default())
        .unwrap()
    ));
    assert!(!admits_checkpoint(
        &atr,
        &Checkpoint::with_raw_in(
            binding(&live, &atr, 0, 3),
            vec![("high".into(), col()), ("low".into(), col())], &mut volas_core::MemoryBudget::host_default())
        .unwrap()
    ));

    // Stateless directive (close + 1)
    let plain = bind("close + 1");
    assert!(checkpoint_raw_columns(&plain, Default::default()).is_none());
    assert!(!admits_checkpoint(
        &plain,
        &Checkpoint::with_raw_in(binding(&live, &plain, 0, 3), vec![("close".into(), col())], &mut volas_core::MemoryBudget::host_default()).unwrap()
    ));
}

#[test]
fn raw_warmup_replay_handles_pending_anchors_and_deferred_prefix() {
    let full = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((1..=1040).map(f64::from).collect())],
        None,
    )
    .unwrap();
    let node = crate::parse("ema:3+wma:600+hhv:100@close").unwrap();
    let _raw_cp = crate::session_fixtures::raw_prefix(&full, &node, 550, Default::default())
        .unwrap()
        .unwrap();
    let prefix = LiveFrame::new(full.slice_data(0, 604).unwrap()).unwrap();
    let ws = MemoryBudget::host_default().workspace("test");
    let raw_cp = checkpoint_in(Frame::live(&prefix, &ws), &node, None, 550, true)
        .unwrap()
        .unwrap();
    let tail_short = retained(&prefix, 550);
    let expected = crate::execute(&full.slice_data(0, 604).unwrap(), &node, Default::default())
        .unwrap()
        .to_f64_vec()
        .unwrap();

    // Reject unsupported directives and state checkpoints
    assert!(replay_raw_in(
        Frame::live(&tail_short, &ws),
        &crate::parse("close + 1").unwrap(),
        &raw_cp,
        tail_short.height(),
        None
    )
    .unwrap()
    .is_none());
    let seeded_cp =
        Checkpoint::with_state_in(raw_cp.binding().clone(), volas_compute::StateWords::from_vec_in(vec![1.0], &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(replay_raw_in(
        Frame::live(&tail_short, &ws),
        &node,
        &seeded_cp,
        tail_short.height(),
        None
    )
    .unwrap()
    .is_none());

    // Pending before height-1 (both fallback and same-pass snapshot), at height-2, and at height-1
    for pending in [None, Some(600), Some(602), Some(603)] {
        let (values, last, before, kept) = replay_raw_in(
            Frame::live(&tail_short, &ws),
            &node,
            &raw_cp,
            tail_short.height(),
            pending,
        )
        .unwrap()
        .unwrap();
        let got = values.to_f64_vec().unwrap();
        assert_eq!(got.len(), 54);
        assert!(got
            .iter()
            .zip(&expected[550..])
            .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())));
        assert!(last.is_some() && before.is_some());
        assert_eq!(kept.as_ref().map(|cp| cp.at), pending);
    }
    let short_node = crate::parse("ema:3+wma:20").unwrap();
    let short_source = LiveFrame::new(full.slice_data(0, 80).unwrap()).unwrap();
    let short_raw = checkpoint_in(Frame::live(&short_source, &ws), &short_node, None, 15, true)
        .unwrap()
        .unwrap();
    let short_tail = retained(&short_source, 15);
    let (_, _, _, snap_kept) = replay_raw_in(
        Frame::live(&short_tail, &ws),
        &short_node,
        &short_raw,
        short_tail.height(),
        Some(60),
    )
    .unwrap()
    .unwrap();
    assert_eq!(snap_kept.as_ref().map(|cp| cp.at), Some(60));
    assert!(snap_kept.unwrap().state.is_some());

    // Single-pass state recovery from a raw warm-up checkpoint
    let bits = |v: Option<Vec<f64>>| v.map(|w| w.into_iter().map(f64::to_bits).collect::<Vec<_>>());
    let (after, before) = replay_raw_states(Frame::live(&tail_short, &ws), &node, &raw_cp, 603, true)
        .unwrap()
        .unwrap();
    assert_eq!(
        bits(Some(after)),
        bits(
            super::super::initial_state(
                &full.slice_data(0, 604).unwrap(),
                &node,
                604,
                Default::default()
            )
            .unwrap()
        )
    );
    assert_eq!(
        bits(before),
        bits(
            super::super::initial_state(
                &full.slice_data(0, 603).unwrap(),
                &node,
                603,
                Default::default()
            )
            .unwrap()
        )
    );

    // Cross the first adaptive boundary and stop both on and after it.
    let anchor = AnchorSchedule::new(&node).spacing - 1;
    let last = anchor + 226;
    let wide = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((1..=last + 1).map(|i| i as f64).collect())],
        None,
    )
    .unwrap();
    let seeded = super::super::initial_state(&wide, &node, wide.height(), Default::default())
        .unwrap()
        .unwrap();
    assert_eq!(anchor + 1, seeded.len().max(crate::live::ANCHOR_SPACING));
    let wide_live = LiveFrame::new(wide.clone()).unwrap();
    let raw_cp = checkpoint_in(Frame::live(&wide_live, &ws), &node, None, 550, true)
        .unwrap()
        .unwrap();
    let tail_long = retained(&wide_live, 550);
    let (pt_after, anchors_after) =
        replay_raw_anchors(Frame::live(&tail_long, &ws), &node, &raw_cp, anchor + 7, last, &mut MemoryBudget::host_default())
            .unwrap()
            .unwrap();
    assert_eq!(pt_after.at, anchor + 7);
    assert!(pt_after.state.is_some());
    assert_eq!(
        anchors_after.iter().map(|cp| cp.at).collect::<Vec<_>>(),
        vec![anchor]
    );
    let (pt_warm, anchors_warm) =
        replay_raw_anchors(Frame::live(&tail_long, &ws), &node, &raw_cp, anchor + 217, last, &mut MemoryBudget::host_default())
            .unwrap()
            .unwrap();
    assert_eq!(pt_warm.at, anchor + 217);
    assert_eq!(
        anchors_warm.iter().map(|cp| cp.at).collect::<Vec<_>>(),
        vec![anchor]
    );
    let (pt_exact, anchors_exact) =
        replay_raw_anchors(Frame::live(&tail_long, &ws), &node, &raw_cp, anchor, last, &mut MemoryBudget::host_default())
            .unwrap()
            .unwrap();
    assert_eq!(pt_exact.at, anchor);
    assert_eq!(
        anchors_exact.iter().map(|cp| cp.at).collect::<Vec<_>>(),
        vec![anchor]
    );
    let expected =
        super::super::initial_state(&wide, &node, anchor + 1, Default::default()).unwrap();
    assert_eq!(bits(Some(pt_exact.state.unwrap().to_vec())), bits(expected));

    // Deferred prefix checkpoint (recursive mavp) through replay_raw_anchors
    let mavp = crate::parse("ma:550@(mavp:2,10,1@close,p)").unwrap();
    let mavp_full = DataFrame::new(
        vec!["close".into(), "p".into()],
        vec![
            Column::f64((1..=560).map(f64::from).collect()),
            Column::f64(vec![3.0; 560]),
        ],
        None,
    )
    .unwrap();
    let mavp_live = LiveFrame::new(mavp_full).unwrap();
    let mavp_raw = checkpoint_in(Frame::live(&mavp_live, &ws), &mavp, None, 520, true)
        .unwrap()
        .unwrap();
    let mavp_tail = retained(&mavp_live, 520);
    let (mavp_pt, mavp_anchors) =
        replay_raw_anchors(Frame::live(&mavp_tail, &ws), &mavp, &mavp_raw, 555, 559, &mut MemoryBudget::host_default())
            .unwrap()
            .unwrap();
    assert_eq!(mavp_pt.at, 555);
    assert!(mavp_pt.state.is_some() && mavp_anchors.is_empty());
}

#[test]
fn replay_raw_seals_pending_checkpoint_for_deferred_prefix_directives() {
    let close: Vec<f64> = (1..=40).map(|i| 10.0 + (i as f64) * 0.25).collect();
    let periods: Vec<f64> = (0..40).map(|i| if i < 25 { 2.0 } else { 8.0 }).collect();
    let full = DataFrame::new(
        vec!["close".into(), "p".into()],
        vec![Column::f64(close.clone()), Column::f64(periods.clone())],
        None,
    )
    .unwrap();
    let full_live = LiveFrame::new(full.clone()).unwrap();
    let tail = retained(&full_live, 10);
    let node = crate::parse("mavp:2,10,1@close,p").unwrap();
    let ws = MemoryBudget::host_default().workspace("test");
    let raw_cp = checkpoint_in(Frame::live(&full_live, &ws), &node, None, 10, true)
        .unwrap()
        .unwrap();
    let expected = crate::execute(&full, &node, Default::default())
        .unwrap()
        .to_f64_vec()
        .unwrap();

    // Pending at row 24 (before period 8 first appears at row 25) must carry dormant seeds.
    for pending in [24, 38, 39] {
        let (values, _, _, kept) =
            replay_raw_in(Frame::live(&tail, &ws), &node, &raw_cp, tail.height(), Some(pending))
                .unwrap()
                .unwrap();
        assert_eq!(values.to_f64_vec().unwrap(), expected[10..]);
        let kept = kept.expect("pending checkpoint");
        assert_eq!(kept.at, pending);
        let (after, _) = replay_in(Frame::live(&tail, &ws), &node, &kept, tail.height(), 0)
            .unwrap()
            .expect("sealed pending checkpoint must replay newly selected period 8");
        assert_eq!(after.to_f64_vec().unwrap(), expected[pending + 1..]);
    }
}

#[test]
fn zero_column_raw_checkpoint_admits_and_replays_at_zero_and_nonzero_origin() {
    let ws = MemoryBudget::host_default().workspace("test");
    for origin in [0usize, 100] {
        for expr in ["ma:550@(mavp:2,3,1@(1),(2))", "mavp:2,3,1@(ma:550@(1)),(2)"] {
            let full = with_origin(
                DataFrame::new(
                    vec!["unused".into()],
                    vec![Column::f64((0..560).map(|i| i as f64).collect())],
                    None,
                )
                .unwrap(),
                origin,
            );
            let node = crate::parse(expr).unwrap();
            let expected = crate::execute(full.frame(), &node, Default::default())
                .unwrap()
                .to_f64_vec()
                .unwrap();

            let cp = checkpoint_in(Frame::live(&full, &ws), &node, None, 520, true)
                .unwrap()
                .unwrap();
            assert_eq!((cp.at, cp.raw_rows, cp.raw.len()), (origin + 519, 520, 0));
            assert!(admits_checkpoint(&node, &cp));
            let mut no_history = cp.clone();
            no_history.raw_rows = 0;
            assert!(!admits_checkpoint(&node, &no_history));
            let mut mixed = cp.clone();
            mixed.state = Some(volas_compute::StateWords::from_vec_in(vec![1.0], &mut volas_core::MemoryBudget::host_default()).unwrap());
            mixed.raw_rows = 1;
            assert!(!admits_checkpoint(&node, &mixed));

            let tail = retained(&full, 520);
            let (vals, next) = replay_in(Frame::live(&tail, &ws), &node, &cp, tail.height(), origin)
                .unwrap()
                .unwrap();
            assert_eq!(next.at, origin + 559);
            assert!(next.state.is_some() && next.raw_rows == 0 && next.raw.is_empty());
            assert!(vals
                .to_f64_vec()
                .unwrap()
                .iter()
                .zip(&expected[520..])
                .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())));

            let (live_vals, after, before) =
                replay_live_in(Frame::live(&tail, &ws), &node, &cp, tail.height(), origin)
                    .unwrap()
                    .unwrap();
            assert!(after.is_some() && before.is_some());
            assert!(live_vals
                .to_f64_vec()
                .unwrap()
                .iter()
                .zip(&expected[520..])
                .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())));

            let (raw_vals, _, _, kept) = replay_raw_in(
                Frame::live(&tail, &ws),
                &node,
                &cp,
                tail.height(),
                Some(origin + 555),
            )
            .unwrap()
            .unwrap();
            assert!(raw_vals
                .to_f64_vec()
                .unwrap()
                .iter()
                .zip(&expected[520..])
                .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())));
            assert_eq!(kept.as_ref().map(|c| c.at), Some(origin + 555));
            assert!(kept.unwrap().state.is_some());

            let (anchor_pt, _) =
                replay_raw_anchors(Frame::live(&tail, &ws), &node, &cp, origin + 555, origin + 559, &mut MemoryBudget::host_default())
                    .unwrap()
                    .unwrap();
            assert_eq!(anchor_pt.at, origin + 555);
            assert!(anchor_pt.state.is_some());

            let (st_after, st_before) =
                replay_raw_states(Frame::live(&tail, &ws), &node, &cp, origin + 559, true)
                    .unwrap()
                    .unwrap();
            assert!(!st_after.is_empty() && st_before.is_some());
        }
    }
    // Mismatched column length vs raw_rows declines cleanly in join_raw.
    let df = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0; 10])], None).unwrap();
    let live = LiveFrame::new(df.clone()).unwrap();
    let ema = crate::parse("ema:3").unwrap();
    let binding = binding(&live, &ema, 0, 5);
    let short_column = vec![("close".into(), Column::f64(vec![1.0; 3]))];
    assert!(Checkpoint::with_raw_in(binding.clone(), short_column.clone(), &mut volas_core::MemoryBudget::host_default()).is_err());
    let mut bad_cp =
        Checkpoint::with_raw_in(binding, vec![("close".into(), Column::f64(vec![1.0; 5]))], &mut volas_core::MemoryBudget::host_default()).unwrap();
    bad_cp.raw = short_column.into_boxed_slice();
    assert!(replay_raw(&df, &ema, &bad_cp, None).unwrap().is_none());
    assert!(replay_raw_states(Frame::new(&df, &ws), &ema, &bad_cp, 9, true)
        .unwrap()
        .is_none());
    assert!(!admits_checkpoint(&ema, &bad_cp));
}

#[path = "window_tests.rs"]
mod window_tests;
