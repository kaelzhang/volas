use super::*;

#[test]
fn raw_replay_plans_the_scalar_operand_and_its_output_together() {
    let node = crate::parse("ema:5@(1)").unwrap();
    let plan = DirectiveExecPlan::raw_replay_working_plan(&node, 10);
    assert!(plan.peak_bytes() >= 240);
    assert!(matches!(
        plan.admit(
            &mut MemoryBudget::with_cap(Some(239)),
            None::<std::iter::Empty<usize>>
        ),
        Err(VolasError::Memory(_)),
    ));
}

#[test]
fn oversized_raw_warmup_checkpoint_and_unbacked_frame_propagate_memory_error() {
    let host = volas_core::host_memory() as usize;
    // The literal fits alone. It coexists with an equal-width output.
    let over_work = host / (2 * size_of::<f64>()) + 16;
    assert!((over_work as u128) * 8 < host as u128);
    let over_raw = host / 8 + 1;

    let ema = crate::parse("ema:5@(1)").unwrap();
    let full =
        LiveFrame::new(DataFrame::from_columns(vec![], vec![], over_work + 1).unwrap()).unwrap();
    let tail = retained(&full, 5);
    let cp = Checkpoint::with_raw_in(binding(&full, &ema, 0, 5), vec![], &mut volas_core::MemoryBudget::host_default()).unwrap();

    let ws = MemoryBudget::host_default().workspace("test");
    for res in [
        replay_raw_in(Frame::live(&tail, &ws), &ema, &cp, tail.height(), None).map(|_| ()),
        replay_in(Frame::live(&tail, &ws), &ema, &cp, tail.height(), 0).map(|_| ()),
        replay_live_in(Frame::live(&tail, &ws), &ema, &cp, tail.height(), 0).map(|_| ()),
        replay_raw_anchors(Frame::live(&tail, &ws), &ema, &cp, over_work, over_work, &mut MemoryBudget::host_default()).map(|_| ()),
        replay_raw_states(Frame::live(&tail, &ws), &ema, &cp, over_work, true).map(|_| ()),
    ] {
        assert!(matches!(res, Err(VolasError::Memory(_))), "{res:?}");
    }

    // Deferred prefix directive over physical memory propagates MemoryError through replay_live_in_budget and replay_raw_anchors.
    let mavp = crate::parse("ma:550@(mavp:2,3,1@(1),(2))").unwrap();
    let full =
        LiveFrame::new(DataFrame::from_columns(vec![], vec![], over_raw + 1).unwrap()).unwrap();
    let tail_over = retained(&full, 5);
    let cp_over = Checkpoint::with_raw_in(binding(&full, &mavp, 0, 5), vec![], &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(matches!(
        replay_live_in(Frame::live(&tail_over, &ws), &mavp, &cp_over, tail_over.height(), 0),
        Err(VolasError::Memory(_))
    ));
    assert!(matches!(
        replay_raw_anchors(Frame::live(&tail_over, &ws), &mavp, &cp_over, over_raw, over_raw, &mut MemoryBudget::host_default()),
        Err(VolasError::Memory(_))
    ));

    // Unbacked zero-column frame over working-set budget refuses direct execution and state replay without allocating.
    let huge = DataFrame::from_columns(vec![], vec![], over_work).unwrap();
    assert!(matches!(
        crate::execute(&huge, &ema, Default::default()),
        Err(VolasError::Memory(_))
    ));
    assert!(matches!(
        crate::session_fixtures::execute_for_cache(&huge, &ema, Default::default()),
        Err(VolasError::Memory(_))
    ));
    let state_cp = crate::session_fixtures::capture(&huge, &ema, 1, Default::default())
        .unwrap()
        .unwrap();
    assert!(matches!(
        {
            let budget = &mut MemoryBudget::host_default();
            let workspace = budget.workspace("directive resume");
            let frame = crate::operands::Frame::new(&huge, &workspace).with_options(Default::default());
            crate::exec_resume::resume::execute_resume_in(frame, &ema, &state_cp, 1..over_work, 0, budget)
        },
        Err(VolasError::Memory(_))
    ));
    assert!(matches!(
        crate::owner_cases::CarriedReplay::new(&huge, &ema, &state_cp).through(over_work, 0, &mut volas_core::MemoryBudget::host_default()),
        Err(VolasError::Memory(_))
    ));

    // Semantic failures in join_raw / replay still decline cleanly as Ok(None).
    let df_f64 = LiveFrame::new(
        DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0; 5])], None).unwrap(),
    )
    .unwrap();
    let ema_close = crate::parse("ema:3").unwrap();
    let raw_binding = binding(&df_f64, &ema_close, 0, 2);
    let df_f64 = retained(&df_f64, 2);
    let missing_col_cp = Checkpoint::with_raw_in(
        raw_binding.clone(),
        vec![("other".into(), Column::f64(vec![1.0; 2]))], &mut volas_core::MemoryBudget::host_default())
    .unwrap();
    assert!(replay_raw_in(
        Frame::live(&df_f64, &ws),
        &ema_close,
        &missing_col_cp,
        df_f64.height(),
        None
    )
    .unwrap()
    .is_none());
    let bad_dtype_cp = Checkpoint::with_raw_in(
        raw_binding.clone(),
        vec![("close".into(), Column::datetime(vec![1, 2]).unwrap())], &mut volas_core::MemoryBudget::host_default())
    .unwrap();
    assert!(replay_raw_in(
        Frame::live(&df_f64, &ws),
        &ema_close,
        &bad_dtype_cp,
        df_f64.height(),
        None
    )
    .unwrap()
    .is_none());
    let duplicate = vec![
        ("close".into(), Column::f64(vec![1.0; 2])),
        ("close".into(), Column::f64(vec![1.0; 2])),
    ];
    assert!(Checkpoint::with_raw_in(raw_binding.clone(), duplicate.clone(), &mut volas_core::MemoryBudget::host_default()).is_err());
    let mut dup_col_cp = missing_col_cp;
    dup_col_cp.raw = duplicate.into_boxed_slice();
    assert!(replay_raw_in(
        Frame::live(&df_f64, &ws),
        &ema_close,
        &dup_col_cp,
        df_f64.height(),
        None
    )
    .unwrap()
    .is_none());
    // Missing required input column on an otherwise valid zero-column raw checkpoint declines cleanly.
    let no_col_cp = Checkpoint::with_raw_in(raw_binding, vec![], &mut volas_core::MemoryBudget::host_default()).unwrap();
    let empty_df = with_origin(DataFrame::from_columns(vec![], vec![], 3).unwrap(), 2);
    assert!(replay_raw_in(
        Frame::live(&empty_df, &ws),
        &ema_close,
        &no_col_cp,
        empty_df.height(),
        None
    )
    .unwrap()
    .is_none());
    assert!(
        replay_raw_anchors(Frame::live(&empty_df, &ws), &ema_close, &no_col_cp, 4, 4, &mut MemoryBudget::host_default())
            .unwrap()
            .is_none()
    );
    assert!(
        replay_raw_states(Frame::live(&empty_df, &ws), &ema_close, &no_col_cp, 4, true)
            .unwrap()
            .is_none()
    );
    assert!(replay_in(Frame::live(&empty_df, &ws), &ema_close, &no_col_cp, 3, 0)
        .unwrap()
        .is_none());
    assert!(replay_in(Frame::live(&empty_df, &ws), &ema_close, &no_col_cp, 0, 0)
        .unwrap()
        .is_none());
}

#[test]
fn replay_raw_anchors_refuses_huge_zero_column_frames_before_allocating_marks() {
    let huge_rows = (1usize << 53) - 10;
    let full = LiveFrame::new(DataFrame::from_columns(Vec::new(), Vec::new(), huge_rows).unwrap())
        .unwrap();
    let tail = retained(&full, 10);
    let ema = crate::parse("ema:10@(1)").unwrap();
    let raw_cp = Checkpoint::with_raw_in(binding(&full, &ema, 0, 10), Vec::new(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let ws = MemoryBudget::host_default().workspace("test");
    assert!(matches!(
        replay_raw_anchors(Frame::live(&tail, &ws), &ema, &raw_cp, huge_rows - 2, huge_rows - 1, &mut MemoryBudget::host_default()),
        Err(VolasError::Memory(_))
    ));
    let mavp = crate::parse("mavp:2,6,1@(1),(2)").unwrap();
    let warm_rows = crate::lookback::reach(&mavp).lead().min(10);
    let tail = retained(&full, warm_rows);
    let raw_cp = Checkpoint::with_raw_in(binding(&full, &mavp, 0, warm_rows), Vec::new(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(matches!(
        replay_raw_anchors(Frame::live(&tail, &ws), &mavp, &raw_cp, huge_rows - 2, huge_rows - 1, &mut MemoryBudget::host_default()),
        Err(VolasError::Memory(_))
    ));
}

#[test]
fn known_checkpoint_batches_allocate_only_their_proof_slots() {
    use std::sync::Arc;
    let frame = LiveFrame::new(
        DataFrame::new(
            vec!["input".into()],
            vec![Column::f64(vec![1.0; 392])],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    let other = LiveFrame::new(
        DataFrame::new(
            vec!["input".into()],
            vec![Column::f64(vec![2.0; 392])],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    let words = volas_compute::StateWords::from_vec_in(vec![1.25], &mut volas_core::MemoryBudget::host_default()).unwrap();
    let key: Arc<str> = Arc::from("ema");
    for count in [0usize, 1, 11, 32, 33, 391] {
        let records = (0..count)
            .map(|at| {
                let source = if at == 5 { &other } else { &frame };
                source
                    .checkpoint_binding(key.clone(), Default::default(), 0, at + 1)
                    .map(|binding| (binding, words.clone()))
            })
            .collect::<Vec<_>>();
        let output = Vec::with_capacity(count);
        let points = Checkpoint::with_state_batch_in(output, count, records, &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert_eq!(points.len(), count);
        assert_eq!(
            Checkpoint::binding_storage_for_batch(count),
            Checkpoint::binding_storage_for_points(&points)
        );
        let expected_binding_bytes = (count as u128)
            * volas_core::materialization::state::share_bytes::<crate::live::CheckpointBinding>()
                as u128;
        assert_eq!(
            Checkpoint::binding_storage_for_batch(count),
            expected_binding_bytes,
            "{count} proofs sized at {} bytes",
            Checkpoint::binding_storage_for_batch(count)
        );
        if count == 11 {
            #[cfg(target_pointer_width = "64")]
            assert_eq!(
                std::mem::size_of::<Checkpoint>(),
                9 * std::mem::size_of::<usize>()
            );
        }
        for (at, point) in points.iter().enumerate() {
            assert_eq!(point.at, at);
            assert_eq!(point.binding().covered, 0..at + 1);
            assert_eq!(
                point.state.as_ref().unwrap()[0].to_bits(),
                1.25_f64.to_bits()
            );
            assert_eq!(frame.proves_checkpoint(point.binding()), at != 5);
            assert_eq!(other.proves_checkpoint(point.binding()), at == 5);
        }
        if let Some(point) = points.last().cloned() {
            drop(points);
            assert_eq!(point.binding().covered, 0..count);
            assert!(frame.proves_checkpoint(point.binding()));
        }
    }
}

#[test]
fn checkpoint_batch_rejects_inconsistent_records() {
    use crate::live::{CheckpointBinding, CheckpointPhase, SourceGeneration};
    use std::sync::Arc;
    let state = volas_compute::StateWords::from_vec_in(vec![1.0], &mut volas_core::MemoryBudget::host_default()).unwrap();
    let proof = CheckpointBinding {
        key: Arc::from("ema"),
        options: Default::default(),
        source: SourceGeneration::from_words([0, 0, 1]).unwrap(),
        history_start: 0,
        covered: 0..8,
        phase: CheckpointPhase::Closed,
    };
    let key = proof.key.clone();
    let record = || Ok((proof.clone(), state.clone()));
    assert!(Checkpoint::with_state_batch_in(Vec::with_capacity(2), 2, [record()], &mut volas_core::MemoryBudget::host_default()).is_err());
    assert!(Checkpoint::with_state_batch_in(Vec::new(), 0, [record()], &mut volas_core::MemoryBudget::host_default()).is_err());
    assert!(Checkpoint::with_state_batch_in(Vec::new(), 1, [record()], &mut volas_core::MemoryBudget::host_default()).is_err());
    let mut invalid = proof.clone();
    invalid.history_start = 8;
    assert!(Checkpoint::with_state_batch_in(
        Vec::with_capacity(2),
        2,
        [record(), Ok((invalid, state))],
        &mut volas_core::MemoryBudget::host_default(),
    )
    .is_err());
    assert_eq!(
        Arc::strong_count(&key),
        2,
        "failed batches released their proofs"
    );
}

#[test]
fn replay_raw_pass_saturates_keep_when_end_below_resume_reach() {
    let df = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0])],
        None,
    )
    .unwrap();
    let live = LiveFrame::new(df.clone()).unwrap();
    let node = crate::bind_frame(&crate::parse("ema:5@(ma:10@close)").unwrap(), &|n| {
        df.has_column(n)
    })
    .unwrap();
    let ws = MemoryBudget::host_default().workspace("test");
    let raw_cp = checkpoint_in(Frame::live(&live, &ws), &node, None, 1, true)
        .unwrap()
        .unwrap();
    let tail = retained(&live, 1);
    let res = replay_raw_in(
        Frame::live(&tail, &ws),
        &node,
        &raw_cp,
        3,
        Some(2),
    );
    assert!(res.is_ok(), "replay_raw_in must not underflow when origin + end < resume: {res:?}");
}

#[test]
fn replay_anchored_prefix_includes_periodic_anchor_when_at_equals_last_row() {
    let node = crate::bind_frame(&crate::parse("ema:5").unwrap(), &|n| n == "close").unwrap();
    let spacing = AnchorSchedule::new(&node).spacing;
    let last_row = spacing;
    let df = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((1..=last_row + 1).map(|i| i as f64).collect())],
        None,
    )
    .unwrap();
    let live = LiveFrame::new(df).unwrap();
    let mut budget = MemoryBudget::host_default();
    let ws = budget.workspace("test");
    let (_, anchors) = replay_anchored_prefix(
        Frame::live(&live, &ws),
        &node,
        0,
        last_row,
        last_row,
        &mut budget,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        anchors.iter().map(|cp| cp.at).collect::<Vec<_>>(),
        vec![spacing - 1],
        "periodic anchor at spacing - 1 must not be dropped when at == last_row"
    );
}

#[test]
fn replay_reports_original_positions_of_packed_observations() {
    let raw = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![9., f64::NAN, f64::NAN, 8., f64::NAN, f64::NAN,
            f64::NAN, 7., f64::NAN, f64::NAN, 1., 2.])],
        None,
    ).unwrap();
    let live = LiveFrame::new(raw).unwrap();
    let node = crate::bind_frame(&crate::parse("maxindex:4").unwrap(), &|n| n == "close").unwrap();
    let mut budget = MemoryBudget::host_default();
    let point = Checkpoint::with_window_history_in(
        binding(&live, &node, 0, 10),
        vec![("close".into(), Column::f64(vec![9., 8., 7.]))],
        vec![0, 3, 7],
        Vec::new(),
        vec![crate::live::ObservationGeneration {
            end: 3, token: live.source_generation_at(0).unwrap(),
        }],
        &mut budget,
    ).unwrap();
    let workspace = budget.workspace("checkpoint replay");
    let frame = Frame::live(&live, &workspace);
    let (tail, _, _, _) = replay_raw_in(frame, &node, &point, 12, None).unwrap().unwrap();
    assert_eq!(tail.null_count(), 0);
    assert_eq!(tail.as_f64(), Some([0.0, 3.0].as_slice()));
    let (replayed, _) = replay_in(frame, &node, &point, 12, 0).unwrap().unwrap();
    assert_eq!(replayed.null_count(), 0);
    assert_eq!(replayed.as_f64(), Some([0.0, 3.0].as_slice()));
}
