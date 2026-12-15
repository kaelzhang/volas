use super::*;
use crate::live::{ComputedContinuation, LiveContinuation, SourceHistory};
use volas_core::DataFrame;

fn dummy_ast() -> crate::Ast {
    (*crate::parse("x").unwrap()).clone()
}

fn state_at(df: &LiveFrame, name: &str, at: usize, words: Vec<f64>) -> Checkpoint {
    let binding = df
        .checkpoint_binding(Arc::from(name), Default::default(), 0, at + 1)
        .unwrap();
    Checkpoint::with_state_in(binding, volas_compute::StateWords::from_vec_in(words, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap()
}

fn restored_binding(
    history: &SourceHistory,
    meta: &ComputedContinuation,
    at: usize,
) -> CheckpointBinding {
    CheckpointBinding {
        key: meta.binding_key.clone(),
        options: meta.options,
        source: history.spans[0].generation,
        history_start: meta.since,
        covered: meta.since..at + 1,
        phase: CheckpointPhase::Closed,
    }
}

#[test]
fn testing_a_pending_position_never_reads_its_cold_bank() {
    let mut frame = LiveFrame::new(
        DataFrame::new(vec!["ema".into()], vec![Column::f64(vec![1.0; 4])], None).unwrap(),
    )
    .unwrap();
    crate::checkpoint_fixtures::publish_fixture(&mut frame,
            "ema",
            dummy_ast(),
            Reach {
                lookback: 2,
                resume: 0,
                continuation: 2,
                history: History::Recursive,
            })
        .unwrap();
    let binding = frame
        .checkpoint_binding(Arc::from("ema"), Default::default(), 0, 3)
        .unwrap();
    let point = Checkpoint::with_state_in(binding, volas_compute::StateWords::from_vec_in(vec![42.0], &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    crate::checkpoint_fixtures::publish_pending(&mut frame, "ema", point, &mut volas_core::MemoryBudget::host_default()).unwrap();
    BANK_READS.with(|reads| reads.set(0));
    assert!(frame.has_computed_pending("ema", 2));
    assert!(!frame.has_computed_pending("ema", 3));
    assert!(!frame.has_computed_pending("missing", 2));
    assert_eq!(
        BANK_READS.with(std::cell::Cell::get),
        0,
        "pending positions belong to hot immutable metadata"
    );
    let selected = frame
        .slice_rows(0, 4, &mut MemoryBudget::host_default())
        .unwrap();
    BANK_READS.with(|reads| reads.set(0));
    assert!(selected.has_computed_pending("ema", 2));
    frame.invalidate_computed_forming_row(3);
    assert!(frame.has_computed_pending("ema", 2));
    assert_eq!(
        BANK_READS.with(std::cell::Cell::get),
        0,
        "pending positions belong to hot immutable metadata"
    );
}

#[test]
fn raw_checkpoint_maintenance_scales_linearly_across_compaction_and_updates() {
    let reach = Reach {
        lookback: 2,
        resume: 0,
        continuation: 2,
        history: History::Recursive,
    };
    let build_cached = |count: usize, origin: usize, height: usize| {
        let mut names = Vec::with_capacity(count + 1);
        let mut cols = Vec::with_capacity(count + 1);
        names.push("x".into());
        cols.push(Column::i64((0..height as i64).collect()));
        for i in 0..count {
            names.push(format!("c{i}"));
            cols.push(Column::f64(vec![1.0; height]));
        }
        let mut df = crate::checkpoint_fixtures::with_origin(
            DataFrame::new(names, cols, None).unwrap(),
            origin,
        );
        for i in 0..count {
            crate::checkpoint_fixtures::publish_fixture(&mut df, &format!("c{i}"), dummy_ast(), reach)
                .unwrap();
        }
        df
    };
    let take_checks = || RAW_CHECKPOINT_CHECKS.with(|c| c.replace(0));

    for count in [8usize, 16, 32] {
        let (loop_limit, compact_limit) = (2 * count, 3 * count);
        // 1. Compaction promoting pending state checkpoints (live EMA path).
        let mut df = build_cached(count, 0, 6);
        for i in 0..count {
            let name = format!("c{i}");
            {
                let boundary = state_at(&df, &name, 1, vec![1.0]);
                crate::live::active_boundary_fixtures::seed(&mut df, &name, boundary, &mut volas_core::MemoryBudget::host_default())
            }
                .unwrap();
            let pending = state_at(&df, &name, 2, vec![2.0]);
            crate::checkpoint_fixtures::publish_pending(&mut df, &name, pending, &mut MemoryBudget::host_default()).unwrap();
        }
        take_checks();
        df.compact_to(3, &mut MemoryBudget::host_default()).unwrap();
        let compact_checks = take_checks();
        assert!(
            compact_checks <= compact_limit,
            "compaction with pending promotion for {count} columns evaluated has_raw_rows {compact_checks} times (limit {compact_limit})",
        );
        for i in 0..count {
            assert_eq!(df.computed_checkpoint(&format!("c{i}")).unwrap().at, 2);
        }

        // 2. Compaction replacing existing state checkpoints.
        let mut df_set = build_cached(count, 0, 6);
        for i in 0..count {
            let name = format!("c{i}");
            {
                let boundary = state_at(&df_set, &name, 1, vec![1.0]);
                crate::live::active_boundary_fixtures::seed(&mut df_set, &name, boundary, &mut volas_core::MemoryBudget::host_default())
            }
                .unwrap();
        }
        take_checks();
        for i in 0..count {
            let name = format!("c{i}");
            {
                let boundary = state_at(&df_set, &name, 2, vec![2.0]);
                crate::live::active_boundary_fixtures::seed(&mut df_set, &name, boundary, &mut volas_core::MemoryBudget::host_default())
            }
                .unwrap();
        }
        let replace_checks = take_checks();
        assert!(
            replace_checks <= loop_limit,
            "checkpoint replacement loop for {count} columns evaluated has_raw_rows {replace_checks} times (limit {loop_limit})",
        );
        df_set
            .compact_to(3, &mut MemoryBudget::host_default())
            .unwrap();
        let set_compact_checks = replace_checks + take_checks();
        assert!(
            set_compact_checks <= compact_limit,
            "compaction after checkpoint replacement for {count} columns evaluated has_raw_rows {set_compact_checks} times (limit {compact_limit})",
        );

        // 3. Initial checkpointing from None across all carried columns.
        let mut df_init = build_cached(count, 0, 6);
        take_checks();
        for i in 0..count {
            let name = format!("c{i}");
            {
                let boundary = state_at(&df_init, &name, 2, vec![2.0]);
                crate::live::active_boundary_fixtures::seed(&mut df_init, &name, boundary, &mut volas_core::MemoryBudget::host_default())
            }
                .unwrap();
        }
        let init_checks = take_checks();
        assert!(
            init_checks <= count,
            "initial checkpoint loop for {count} columns evaluated has_raw_rows {init_checks} times (limit {count})",
        );

        // 4. Restarting one column's history from row 0 on a non-zero-origin frame clears its raw
        // checkpoint in O(1) without rescanning the other state-checkpointed columns.
        let shifted_seed = build_cached(count + 1, 2, 3);
        let mut carried = shifted_seed.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
        carried.source_history.spans[0].rows.start = 0;
        for meta in &mut carried.computed {
            meta.since = 0;
            meta.checkpoint = Some(
                Checkpoint::with_state_in(
                    restored_binding(&carried.source_history, meta, 1),
                    volas_compute::StateWords::from_vec_in(vec![1.0], &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default())
                .unwrap(),
            );
        }
        carried.computed[count].checkpoint = Some(
            Checkpoint::with_raw_in(
                restored_binding(&carried.source_history, &carried.computed[count], 1),
                vec![("x".into(), Column::f64(vec![1.0, 2.0]))], &mut volas_core::MemoryBudget::host_default())
            .unwrap(),
        );
        let raw_name = format!("c{count}");
        let mut shifted = LiveFrame::new(
            DataFrame::new(
                shifted_seed.frame().names().to_vec(),
                shifted_seed.frame().columns().to_vec(),
                None,
            )
            .unwrap(),
        )
        .unwrap()
        .with_continuation(carried, |_| Ok((dummy_ast(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
        .unwrap();
        let tail = Column::f64(vec![1.0, 2.0, 3.0]);
        let source_binding = shifted
            .checkpoint_binding(
                Arc::from(raw_name.as_str()),
                Default::default(),
                shifted.origin(),
                shifted.origin() + tail.len(),
            )
            .unwrap();
        take_checks();
        shifted
            .publish_computed_in(
                &raw_name,
                crate::live::CachePublication::Rows {
                    from: 0,
                    tail: &tail,
                    continues: false,
                    states: crate::live::CacheStates::Words([None, None]),
                    source_binding: Some(source_binding),
                    pending: None,
                    anchors: Vec::new(),
                },
                &mut MemoryBudget::host_default(),
            )
            .unwrap();
        let restart_checks = take_checks();
        assert!(
            restart_checks <= 1,
            "restarting one column alongside {count} state checkpoints evaluated has_raw_rows {restart_checks} times (limit 1)",
        );

        // 5. Removing or overwriting one cached column adjusts raw count in O(1) without rescanning.
        let mut df_inv = build_cached(count + 1, 0, 3);
        for i in 0..count {
            let name = format!("c{i}");
            {
                let boundary = state_at(&df_inv, &name, 1, vec![1.0]);
                crate::live::active_boundary_fixtures::seed(&mut df_inv, &name, boundary, &mut volas_core::MemoryBudget::host_default())
            }
                .unwrap();
        }
        let raw_binding = df_inv
            .checkpoint_binding(Arc::from(raw_name.as_str()), Default::default(), 0, 2)
            .unwrap();
        {
            let boundary = Checkpoint::with_raw_in(
                    raw_binding,
                    vec![("x".into(), Column::f64(vec![1.0, 2.0]))], &mut volas_core::MemoryBudget::host_default())
                .unwrap();
            crate::live::active_boundary_fixtures::seed(&mut df_inv, &raw_name, boundary, &mut volas_core::MemoryBudget::host_default())
        }
            .unwrap();
        let mut df_inv = df_inv
            .slice_rows(2, 3, &mut MemoryBudget::host_default())
            .unwrap();
        let mut df_col = df_inv.try_clone(&mut MemoryBudget::host_default()).unwrap();
        let mut df_rec = df_inv.try_clone(&mut MemoryBudget::host_default()).unwrap();

        take_checks();
        crate::checkpoint_fixtures::write_changed_input(&mut df_inv, &raw_name).unwrap();
        let inv_checks = take_checks();
        assert!(
            inv_checks <= 1,
            "invalidate_computed_on_write alongside {count} state checkpoints evaluated has_raw_rows {inv_checks} times (limit 1)",
        );

        take_checks();
        df_col.assign_column_with_tf(&raw_name, Column::f64(vec![9.0]), None, &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        let col_checks = take_checks();
        assert!(
            col_checks <= 1,
            "set_column alongside {count} state checkpoints evaluated has_raw_rows {col_checks} times (limit 1)",
        );

        take_checks();
        crate::checkpoint_fixtures::publish_fixture(&mut df_rec, &raw_name, dummy_ast(), reach).unwrap();
        let rec_checks = take_checks();
        assert!(
            rec_checks <= 1,
            "set_computed overwrite alongside {count} state checkpoints evaluated has_raw_rows {rec_checks} times (limit 1)",
        );
    }
}

#[test]
fn installing_a_computed_role_releases_only_its_raw_lead() {
    let reach = Reach {
        lookback: 2,
        resume: 2,
        continuation: 2,
        history: History::Window,
    };
    let mut base = LiveFrame::new(
        DataFrame::new(
            vec!["x".into(), "m".into()],
            vec![
                Column::f64((0..8).map(|i| i as f64).collect()),
                Column::f64((0..8).map(|i| i as f64 * 2.0).collect()),
            ],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    crate::checkpoint_fixtures::publish_fixture(&mut base, "m", dummy_ast(), reach).unwrap();
    let continued = base
        .slice_rows(4, 8, &mut MemoryBudget::host_default())
        .unwrap();

    let mut source = LiveFrame::new(
        DataFrame::new(
            continued.frame().names().to_vec(),
            continued.frame().columns().to_vec(),
            None,
        )
        .unwrap(),
    )
    .unwrap();
    source.assign_column_with_tf("peer", Column::f64(vec![20.0, 21.0, 22.0, 23.0]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let mut carried: LiveContinuation = continued.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let peer = Column::f64(vec![17.0, 18.0, 19.0]);
    carried.lead.push(("peer".into(), peer.clone()));
    carried.source_history.spans[0].rows.start = 0;
    let cp_binding = CheckpointBinding {
        key: carried.computed[0].binding_key.clone(),
        options: carried.computed[0].options,
        source: carried.source_history.spans[0].generation,
        history_start: carried.computed[0].since,
        covered: carried.computed[0].since..4,
        phase: CheckpointPhase::Closed,
    };
    let checkpoint = Checkpoint::with_raw_in(
        cp_binding,
        vec![("peer".into(), Column::f64(vec![16.0, 17.0, 18.0, 19.0]))], &mut volas_core::MemoryBudget::host_default())
    .unwrap();
    carried.computed[0].checkpoint = Some(checkpoint.clone());
    let mut df = source
        .with_continuation(carried, |_| Ok((dummy_ast(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
        .unwrap();

    df.set_computed_column(
        "x",
        Column::f64(vec![10.0, 11.0, 12.0, 13.0]),
        (dummy_ast(), reach, Arc::from("x"), Default::default()),
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
    let saved = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(df.is_computed("x") && df.is_computed("m"));
    assert_eq!(saved.lead, [("peer".into(), peer.clone())]);
    assert_eq!(df.computed_checkpoint("m"), Some(&checkpoint));

    df.assign_column_with_tf("x", Column::f64(vec![30.0, 31.0, 32.0, 33.0]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let saved = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(!df.is_computed("x") && df.is_computed("m"));
    assert_eq!(saved.lead, [("peer".into(), peer)]);
    assert_eq!(df.computed_checkpoint("m"), Some(&checkpoint));
}

#[test]
fn a_shared_empty_anchor_directory_exposes_later_publication_to_its_observer() {
    let mut budget = MemoryBudget::host_default();
    let owner = Anchors::default().try_share_in(&mut budget).unwrap();
    let observer = owner.clone();
    let independent = Anchors::default().try_share_in(&mut budget).unwrap();
    assert!(observer.nearest(usize::MAX).is_none());
    assert!(independent.nearest(usize::MAX).is_none());
    let proof = CheckpointBinding {
        key: Arc::from("ema"),
        options: Default::default(),
        source: SourceGeneration::from_words([0, 0, 1]).unwrap(),
        history_start: 0,
        covered: 0..512,
        phase: CheckpointPhase::Closed,
    };
    let point = Checkpoint::with_raw_in(proof, Vec::new(), &mut budget).unwrap();
    owner.keep_all_in(vec![point], &mut budget).unwrap();
    let from_owner = owner.nearest(usize::MAX).unwrap();
    let from_observer = observer.nearest(usize::MAX).unwrap();
    assert_eq!(from_owner.at, 511);
    assert!(std::ptr::eq(&*from_owner, &*from_observer));
    assert!(independent.nearest(usize::MAX).is_none());
}
