//! Checkpoint lifetime sharing, anchor pooling, and LiveFrame compaction allocation bounds.

use crate::test_allocation as allocation;

use std::sync::Arc;

use allocation::measure;
use volas_core::{Column, ColumnView, DataFrame, MemoryBudget, Scalar, VolasError};
use volas_compute::IndicatorOptions;
use volas_directive::live::{
    Anchors, CachePublication, CacheStates, Checkpoint, CheckpointBinding, CheckpointPhase,
    CheckpointRef, ComputedMeta, History, LiveFrame, Reach, SourceGeneration, ANCHOR_CHUNK_POINTS,
};
use volas_directive::parse;

fn dummy_ast() -> volas_directive::Ast {
    (*parse("ema:3@close").unwrap()).clone()
}

fn anchor_binding(at: usize) -> CheckpointBinding {
    CheckpointBinding {
        key: Arc::from("ema"),
        options: IndicatorOptions::default(),
        source: SourceGeneration::from_words([0, 0, 1]).unwrap(),
        history_start: 0,
        covered: 0..at + 1,
        phase: CheckpointPhase::Closed,
    }
}

fn state_at(frame: &LiveFrame, name: &str, at: usize, words: Vec<f64>) -> Checkpoint {
    let key: Arc<str> = Arc::from(frame.computed_binding_key(name).unwrap_or(name));
    let options = frame.computed_options(name).unwrap_or_default();
    let binding = frame.checkpoint_binding(key, options, 0, at + 1).unwrap();
    Checkpoint::with_state_in(binding, volas_compute::StateWords::from_vec_in(words, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap()
}

fn set_states(live: &mut LiveFrame, name: &str, state: Option<Vec<f64>>, prev: Option<Vec<f64>>) {
    let height = live.height();
    let tail = live
        .frame()
        .column(name)
        .unwrap()
        .slice(height - 1, height)
        .unwrap();
    let binding = live
        .checkpoint_binding(
            Arc::from(live.computed_binding_key(name).unwrap()),
            live.computed_options(name).unwrap(),
            live.computed_since(name).unwrap(),
            live.origin() + height,
        )
        .unwrap();
    live.publish_computed_in(
        name,
        CachePublication::Rows {
            from: height - 1,
            tail: &tail,
            continues: true,
            states: CacheStates::Words([state, prev]),
            anchors: vec![],
            pending: None,
            source_binding: Some(binding),
        },
     &mut volas_core::MemoryBudget::host_default())
    .unwrap();
}

#[test]
fn an_empty_history_owner_and_read_allocate_nothing() {
    let (anchors, calls, bytes) = measure(Anchors::default);
    assert_eq!(
        (calls, bytes),
        (0, 0),
        "an empty read-only cursor needs no publication owner"
    );
    let (point, calls, bytes) = measure(|| anchors.nearest(usize::MAX));
    assert!(point.is_none());
    assert_eq!((calls, bytes), (0, 0));
}

#[test]
fn cloning_an_empty_anchors_allocates_nothing() {
    let anchors = Anchors::default();
    let (cloned, calls, bytes) = measure(|| anchors.clone());
    assert!(cloned.nearest(usize::MAX).is_none());
    assert_eq!((calls, bytes), (0, 0), "cloning an empty Anchors must not allocate");
}

#[test]
fn selecting_many_float_inputs_copies_their_bounded_history_together() {
    let names = ["open", "high", "low", "close", "volume", "ma"]
        .map(str::to_owned)
        .to_vec();
    let columns = (0..6).map(|_| Column::f64(vec![1.0; 1000])).collect();
    let mut frame = LiveFrame::new(DataFrame::new(names, columns, None).unwrap()).unwrap();
    let node = volas_directive::live::bind_live_frame(&frame, &parse("ma:20@close").unwrap()).unwrap();
    role_fixtures::publish_fixture(&mut frame,
            "ma",
            node,
            Reach {
                lookback: 19,
                resume: 20,
                continuation: 20,
                history: History::Window,
            })
        .unwrap();
    let (tail, calls, _) = measure(|| frame.slice_rows(900, 1000, &mut volas_core::MemoryBudget::host_default()).unwrap());
    assert_eq!(tail.lead_rows(), 20);
    assert!(
        calls <= 20,
        "small selections should share one copied history allocation: {calls}"
    );
}

#[test]
fn an_interior_copy_and_its_raw_history_share_their_value_owner() {
    let names = ["open", "high", "low", "close", "volume", "ma"]
        .map(str::to_owned)
        .to_vec();
    let columns = (0..6).map(|_| Column::f64(vec![1.0; 1000])).collect();
    let mut frame = LiveFrame::new(DataFrame::new(names, columns, None).unwrap()).unwrap();
    let node = volas_directive::live::bind_live_frame(&frame, &parse("ma:20@close").unwrap()).unwrap();
    role_fixtures::publish_fixture(&mut frame,
            "ma",
            node,
            Reach {
                lookback: 19,
                resume: 20,
                continuation: 20,
                history: History::Window,
            })
        .unwrap();
    let mut budget = volas_core::MemoryBudget::host_default();
    let _ = frame.try_clone(&mut budget).unwrap();
    let (copy, calls, _) = measure(|| frame.slice_rows(900, 950, &mut budget).unwrap());
    assert_eq!(copy.lead_rows(), 20);
    assert_eq!(copy.height(), 50);
    assert!(
        calls <= 6,
        "visible values and lead should not need separate owners: {calls}"
    );
}

#[test]
fn a_single_shared_stale_snapshot_allocates_nothing() {
    let mut frame = LiveFrame::new(
        DataFrame::new(
            vec!["x".into(), "ema".into()],
            vec![Column::f64(vec![1.0; 4]), Column::f64(vec![2.0; 4])],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    role_fixtures::publish_fixture(&mut frame,
            "ema",
            dummy_ast(),
            Reach {
                lookback: 2,
                resume: 0,
                continuation: 2,
                history: History::Recursive,
            })
        .unwrap();
    role_fixtures::write_changed_input(&mut frame, "x").unwrap();
    let (old, calls, _) = measure(|| frame.shared_stale_computed_columns(None).map(|meta| meta.name.to_string()).collect::<Vec<_>>());
    assert_eq!(old.len(), 1);
    assert!(calls >= 2, "an owned snapshot allocates its name and Vec");
    let (mut shared, calls, _) = measure(|| frame.shared_stale_computed_columns(None));
    assert_eq!(
        calls, 0,
        "one shared snapshot needs neither a name allocation nor a Vec"
    );
    drop(frame);
    assert_eq!(shared.next().unwrap().name.as_ref(), "ema");
    assert!(shared.next().is_none());
}

#[test]
fn a_live_checkpoint_allocates_one_shared_owner() {
    let point = Checkpoint::with_raw_in(anchor_binding(7), vec![], &mut volas_core::MemoryBudget::host_default()).unwrap();
    let mut budget = volas_core::MemoryBudget::host_default();
    let (shared, calls, bytes) = measure(|| CheckpointRef::admit_owned(point, 0, &mut budget).unwrap());
    assert_eq!(shared.at, 7);
    assert_eq!(
        calls, 1,
        "a live checkpoint needs no intermediate one-element Vec"
    );
    assert_eq!(budget.committed(), bytes as u128);
    drop(shared);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn dropping_a_cold_checkpoint_frees_its_storage_while_the_budget_survives() {
    let mut budget = MemoryBudget::host_default();
    let (point, proof_bytes) = allocation::measure_retained(|| {
        Checkpoint::with_raw_in(anchor_binding(7), vec![], &mut MemoryBudget::host_default()).unwrap()
    });
    let (checkpoint, resident) = allocation::measure_retained(|| {
        CheckpointRef::admit_owned(point, 0, &mut budget).unwrap()
    });
    assert!(resident > 0);
    assert_eq!(budget.committed(), resident as u128);
    let ((), released) = allocation::measure_retained(|| drop(checkpoint));
    assert_eq!(released, -(resident + proof_bytes));
    assert_eq!(budget.committed(), 0);
}

#[test]
fn a_single_checkpoint_uses_the_admitted_one_point_page() {
    let seeded = volas_compute::StateWords::from_vec_in(vec![1.25], &mut volas_core::MemoryBudget::host_default()).unwrap();
    let binding = anchor_binding(7);
    let (one, calls, bytes) = measure(|| Checkpoint::with_state_in(binding.clone(), seeded, &mut volas_core::MemoryBudget::host_default()).unwrap());
    assert_eq!(calls, 1);
    let (raw, calls, raw_bytes) = measure(|| Checkpoint::with_raw_in(binding, Vec::new(), &mut volas_core::MemoryBudget::host_default()).unwrap());
    assert_eq!((calls, raw_bytes), (1, bytes));
    assert_eq!(one.at, 7);
    assert_eq!(raw.at, 7);
}

#[test]
fn a_computing_pass_pools_its_points_and_selections_allocate_nothing() {
    let anchors = Anchors::default();
    let points = (1..=2000)
        .map(|k| Checkpoint::with_raw_in(anchor_binding(k * 512 - 1), vec![], &mut volas_core::MemoryBudget::host_default()).unwrap())
        .collect();
    let (_, calls, _) = measure(|| anchors.keep_all_in(points, &mut volas_core::MemoryBudget::host_default()));
    // Independent immutable chunks replace the whole-pass owner. Two allocations
    // per chunk (Vec + Arc), plus the chunk index and memo lock publication.
    let chunks = 2000usize.div_ceil(ANCHOR_CHUNK_POINTS);
    assert!(
        calls <= 2 * chunks + 10,
        "publication allocated {calls} times for {chunks} chunks"
    );
    let (selected, calls, _) = measure(|| anchors.nearest(2000 * 512 - 2));
    assert_eq!(selected.unwrap().at, 1999 * 512 - 1);
    assert_eq!(calls, 0);
}

#[test]
fn another_full_frame_copy_reuses_the_published_anchor_directory() {
    let mut parent = LiveFrame::new(
        DataFrame::new(vec!["ema".into()], vec![Column::f64(vec![1.0; 1027])], None).unwrap(),
    )
    .unwrap();
    role_fixtures::publish_fixture(&mut parent,
            "ema",
            dummy_ast(),
            Reach {
                lookback: 0,
                resume: 0,
                continuation: 0,
                history: History::Recursive,
            })
        .unwrap();
    let (_, frame_calls, frame_bytes) = measure(|| parent.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap());
    let anchors = Anchors::default();
    let mut budget = MemoryBudget::host_default();
    for (at, value) in [(511, -0.0), (1023, 2.0)] {
        let point = state_at(&parent, "ema", at, vec![value]);
        anchors.keep_all_in(vec![point.clone()], &mut budget).unwrap();
        parent.publish_anchor_batch_for_fixture("ema", vec![point], &mut budget).unwrap();
    }
    let (first, first_calls, first_bytes) = measure(|| parent.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap());
    let (second, calls, bytes) = measure(|| parent.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap());
    eprintln!(
        "copies without anchors {frame_calls}/{frame_bytes} B, first {first_calls}/{first_bytes} B, repeat {calls}/{bytes} B"
    );
    assert_eq!(
        (calls, bytes),
        (frame_calls, frame_bytes),
        "another copy of the same publication must share its admitted directory"
    );

    let next = state_at(&parent, "ema", 1024, vec![3.0]);
    let next = CheckpointRef::admit_owned(next, 0, &mut budget).unwrap();
    let before = budget.committed();
    // A third bank grows the two-entry directory to four descriptors.
    let (declined, fired) =
        allocation::refuse_next_layout(12 * size_of::<usize>(), align_of::<usize>(), || {
            parent.publish_anchor_ref_for_fixture("ema", next.clone(), &mut budget)
        });
    assert!(fired, "the live publisher must attempt directory growth");
    assert!(matches!(declined, Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), before);
    assert_eq!(parent.computed_anchors_ref("ema").unwrap().nearest(1024).unwrap().at, 1023);
    let (_, calls, bytes) = measure(|| parent.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap());
    assert_eq!(
        (calls, bytes),
        (frame_calls, frame_bytes),
        "a declined append must keep sharing the original directory"
    );

    anchors.keep_ref_after(next.clone(), &mut budget, false, |_| Ok(())).unwrap();
    assert_eq!(anchors.nearest(1024).unwrap().at, 1024);
    parent.publish_anchor_ref_for_fixture("ema", next, &mut budget).unwrap();
    assert_eq!(parent.computed_anchors_ref("ema").unwrap().nearest(1024).unwrap().at, 1024);
    for child in [&first, &second] {
        let held = child.computed_anchors_ref("ema").unwrap();
        assert_eq!(held.nearest(1024).unwrap().at, 1023);
        assert_eq!(
            held.nearest(511).unwrap().state.as_ref().unwrap()[0].to_bits(),
            (-0.0f64).to_bits()
        );
    }

    // When the last snapshot goes away, the publisher can write its directory in place.
    drop((first, second));
    let open_bank = anchors.nearest(1024).unwrap();
    let last = state_at(&parent, "ema", 1025, vec![4.0]);
    let last = CheckpointRef::admit_owned(last, 0, &mut budget).unwrap();
    let (result, live_calls, live_bytes) =
        measure(|| parent.publish_anchor_ref_for_fixture("ema", last.clone(), &mut budget));
    result.unwrap();
    assert_eq!((live_calls, live_bytes), (0, 0), "a live append must reuse its admitted bank and directory");
    assert_eq!(parent.computed_anchors_ref("ema").unwrap().nearest(1025).unwrap().state.as_deref(),
        Some([4.0].as_slice()));
    let (_, calls, bytes) = measure(|| anchors.keep_ref_after(last, &mut budget, false, |_| Ok(())).unwrap());
    assert_eq!((calls, bytes), (0, 0), "an admitted reference needs no new bank or directory");
    assert_eq!(open_bank.at, 1024);
    assert_eq!(
        anchors.nearest(1025).unwrap().state.as_deref(),
        Some([4.0].as_slice())
    );
}

#[test]
fn extending_a_unique_directory_in_bulk_allocates_only_the_new_bank() {
    let anchors = Anchors::default();
    let raw = |at| Checkpoint::with_raw_in(
        anchor_binding(at), vec![], &mut MemoryBudget::host_default(),
    ).unwrap();
    let mut budget = MemoryBudget::host_default();
    for at in [511, 1023, 1024] {
        anchors.keep_all_in(vec![raw(at)], &mut budget).unwrap();
    }
    let open_bank = anchors.nearest(1024).unwrap();
    let last = raw(1025);
    let single = last.clone();
    let (_, bank_calls, bank_bytes) = measure(|| CheckpointRef::admit_owned(single, 0, &mut budget).unwrap());
    let points = vec![last];
    let (_, calls, bytes) = measure(|| anchors.keep_all_in(points, &mut budget).unwrap());
    assert_eq!((calls, bytes), (bank_calls, bank_bytes), "the new bank must be the only allocation");
    assert_eq!(open_bank.at, 1024);
    assert_eq!(anchors.nearest(1025).unwrap().at, 1025);
}

#[test]
fn grid_publication_and_append_do_not_allocate_per_anchor_handles() {
    let anchors = Anchors::default();
    let batch = |start: usize| {
        (start..start + 2000)
            .map(|k| Checkpoint::with_raw_in(anchor_binding(k * 512 - 1), vec![], &mut volas_core::MemoryBudget::host_default()).unwrap())
            .collect()
    };
    let first = batch(1);
    let (_, _, bytes) = measure(|| anchors.keep_all_in(first, &mut volas_core::MemoryBudget::host_default()));
    assert!(
        bytes < 2000 * 80,
        "publication should allocate chunks rather than per-point handles: {bytes} bytes"
    );
    let next = batch(2001);
    let (_, _, bytes) = measure(|| anchors.keep_all_in(next, &mut volas_core::MemoryBudget::host_default()));
    assert!(
        bytes < 2000 * 80,
        "grid append should allocate only new chunks: {bytes} bytes"
    );
    assert_eq!(anchors.nearest(2000 * 512).unwrap().at, 2000 * 512 - 1);
    assert_eq!(anchors.nearest(4000 * 512).unwrap().at, 4000 * 512 - 1);
}

#[test]
fn bounded_history_metadata_fits_the_original_hot_column_budget() {
    assert!(
        std::mem::size_of::<ComputedMeta>() <= 272,
        "chunk descriptors must not enlarge every cached column: {} bytes",
        std::mem::size_of::<ComputedMeta>()
    );
}

#[test]
fn first_publication_has_one_lazy_owner_and_one_chunk_index() {
    let platform_lock = std::sync::Mutex::new(());
    let (_, platform_calls, _) = measure(|| drop(platform_lock.lock().unwrap()));
    let anchors = Anchors::default();
    let point = Checkpoint::with_raw_in(anchor_binding(511), vec![], &mut volas_core::MemoryBudget::host_default()).unwrap();
    let mut admission = MemoryBudget::host_default();
    let point = CheckpointRef::admit_owned(point, 0, &mut admission).unwrap();
    let mut budget = MemoryBudget::host_default();
    let (result, calls, _) = measure(|| anchors.keep_ref_after(point, &mut budget, false, |_| Ok(())));
    result.unwrap();
    assert_eq!(anchors.nearest(511).unwrap().at, 511);
    assert!(
        calls <= platform_calls + 2,
        "first publication needs only its owner and chunk index beyond the platform lock: {calls} allocations, platform {platform_calls}"
    );
}

#[test]
fn promoting_a_pending_boundary_allocates_nothing_and_clears_only_its_loss() {
    let mut frame = LiveFrame::new(
        DataFrame::new(
            vec!["close".into(), "ema".into()],
            vec![Column::f64(vec![1.0; 2]); 2],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    role_fixtures::publish_fixture(&mut frame,
            "ema",
            dummy_ast(),
            Reach {
                lookback: 0,
                resume: 0,
                continuation: 0,
                history: History::Recursive,
            })
        .unwrap();
    crate::live::active_boundary_fixtures::transition(&mut frame, "ema", Some(VolasError::DType("old loss".into())), &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let state = volas_compute::StateWords::from_vec_in(vec![-0.0, f64::from_bits(0x7ff8000000000123)], &mut volas_core::MemoryBudget::host_default()).unwrap();
    let words = state.as_ptr();
    let binding = frame
        .checkpoint_binding(
            Arc::from(frame.computed_binding_key("ema").unwrap()),
            frame.computed_options("ema").unwrap(),
            0,
            1,
        )
        .unwrap();
    let pending = Checkpoint::with_state_in(binding, state, &mut MemoryBudget::host_default()).unwrap();
    role_fixtures::publish_pending(&mut frame, "ema", pending, &mut MemoryBudget::host_default()).unwrap();
    assert!(frame.computed_history_lost("ema").is_some());
    assert!(frame.has_computed_pending("ema", 0));

    // Compacting to the tail row promotes the pending boundary at row 0 without re-boxing its state words.
    let mut budget = MemoryBudget::host_default();
    frame.compact_to(1, &mut budget).unwrap();
    assert!(frame.computed_history_lost("ema").is_none());
    assert!(!frame.has_computed_pending("ema", 0));
    let promoted = frame
        .computed_checkpoint("ema")
        .unwrap()
        .state
        .as_ref()
        .unwrap();
    assert_eq!(promoted.as_ptr(), words);
    assert_eq!(promoted[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(promoted[1].to_bits(), 0x7ff8000000000123);
}

#[test]
fn large_float_row_selections_do_not_allocate_per_column() {
    let names = (0..12).map(|i| format!("input{i}")).collect();
    let columns = (0..12).map(|_| Column::f64(vec![1.0; 1_000_000])).collect();
    let mut frame = LiveFrame::new(DataFrame::new(names, columns, None).unwrap()).unwrap();
    let node = volas_directive::live::bind_live_frame(&frame, &parse("ma:20@input0").unwrap()).unwrap();
    for i in 5..12 {
        role_fixtures::publish_fixture(&mut frame,
                &format!("input{i}"),
                node.clone(),
                Reach {
                    lookback: 19,
                    resume: 20,
                    continuation: 20,
                    history: History::Window,
                })
            .unwrap();
    }
    for (start, end) in [(250_000, 500_000), (750_000, 1_000_000)] {
        let (mut copy, calls, bytes) = measure(|| frame.slice_rows(start, end, &mut volas_core::MemoryBudget::host_default()).unwrap());
        assert_eq!(
            (copy.height(), copy.width(), copy.lead_rows()),
            (250_000, 12, 20)
        );
        assert!(
            calls <= 8,
            "selection {start}..{end} must not allocate per column: {calls}"
        );
        assert!(
            bytes < 24_010_000,
            "copy only visible values, bounded lead and metadata: {bytes}"
        );
        copy.assign_column_with_tf("input0", Column::f64(vec![2.0; 250_000]), None, &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        assert_eq!(
            frame.frame().column("input0").unwrap().as_f64().unwrap()[start],
            1.0
        );
        assert_eq!(
            copy.frame().column("input1").unwrap().as_f64().unwrap()[0],
            1.0
        );
    }
}

#[test]
fn a_compacted_float_window_owns_writable_columns_until_its_next_drop() {
    for narrow in [false, true] {
        let raw = |len, value: f64| {
            if narrow {
                Column::f32(vec![value as f32; len])
            } else {
                Column::f64(vec![value; len])
            }
        };
        let mut frame = LiveFrame::new(
            DataFrame::new(
                vec!["close".into(), "ema".into()],
                vec![raw(32, 1.0), Column::f64(vec![2.0; 32])],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        role_fixtures::publish_fixture(&mut frame,
                "ema",
                dummy_ast(),
                Reach {
                    lookback: 11,
                    resume: 0,
                    continuation: 11,
                    history: History::Recursive,
                })
            .unwrap();
        set_states(&mut frame, "ema", Some(vec![1.0]), Some(vec![1.0]));
        {
            let boundary = state_at(&frame, "ema", 15, vec![1.0]);
            crate::live::active_boundary_fixtures::seed(&mut frame, "ema", boundary, &mut volas_core::MemoryBudget::host_default())
        }
            .unwrap();
        let mut budget = MemoryBudget::host_default();
        let mut kept = frame.try_clone(&mut budget).unwrap();
        let (_, retain_calls, retain_bytes) = measure(|| kept.compact_to(16, &mut budget).unwrap());
        let borrowed = ["close", "ema"]
            .iter()
            .filter(|name| {
                matches!(
                    kept.frame().column(name).unwrap().view(),
                    ColumnView::F64(values, _) if values.is_borrowed()
                )
            })
            .count();
        let row = DataFrame::new(vec!["close".into()], vec![raw(1, 3.0)], None).unwrap();
        let (_, calls, bytes) = measure(|| {
            for _ in 0..16 {
                kept.append_rows(&row, &mut budget).unwrap();
            }
        });
        eprintln!(
            "live compact f32={narrow}: retain {retain_calls}/{retain_bytes} B, append {calls}/{bytes} B"
        );
        assert!(
            retain_calls + calls <= 7,
            "the whole compaction cycle must not move its allocations elsewhere"
        );
        assert_eq!(
            (borrowed, calls),
            (0, 0),
            "live retention must not copy its slab into mutable columns or grow them again: {bytes} B"
        );
        assert_eq!(kept.height(), 32);
        assert_eq!(
            kept.frame().column("close").unwrap().to_f64_vec().unwrap()[16],
            3.0
        );
        assert_eq!(
            frame.frame().column("close").unwrap().to_f64_vec().unwrap()[16],
            1.0
        );
    }
}

#[test]
fn live_retention_keeps_the_recycled_resume_buffer() {
    let mut frame = LiveFrame::new(
        DataFrame::new(
            vec!["close".into(), "ema".into()],
            vec![Column::f64(vec![1.0; 32]); 2],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    role_fixtures::publish_fixture(&mut frame,
            "ema",
            dummy_ast(),
            Reach {
                lookback: 0,
                resume: 0,
                continuation: 0,
                history: History::Recursive,
            })
        .unwrap();
    set_states(&mut frame, "ema", Some(vec![2.0]), Some(vec![1.0]));
    let row = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![3.0])], None).unwrap();
    let step = |_: &LiveFrame, old: &[f64], _: usize, next: &mut [f64]| {
        next[0] = old[0] + 1.0;
        Ok(Some(Scalar::F64(next[0])))
    };
    frame.append_rows(&row, &mut volas_core::MemoryBudget::host_default()).unwrap();
    frame
        .advance_computed_in("ema", &mut volas_core::MemoryBudget::host_default(), |f, s| {
            s.step_words(f, step)?;
            Ok(())
        })
        .unwrap()
        .unwrap();
    let mut budget = MemoryBudget::host_default();
    frame.compact_to(16, &mut budget).unwrap();
    frame.append_rows(&row, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let (value, calls, bytes) = measure(|| {
        frame
            .advance_computed_in("ema", &mut volas_core::MemoryBudget::host_default(), |f, s| {
                s.step_words(f, step)?;
                Ok(())
            })
            .unwrap()
            .unwrap()
    });
    assert_eq!(value, Scalar::F64(4.0));
    assert_eq!(
        (calls, bytes),
        (0, 0),
        "retention must not discard the live resume scratch"
    );
}

#[test]
fn live_compaction_reuses_unique_float_column_capacity() {
    for narrow in [false, true] {
        let column = || {
            if narrow {
                Column::f32((0..32).map(|i| i as f32).collect())
            } else {
                Column::f64((0..32).map(|i| i as f64).collect())
            }
        };
        let mut frame = LiveFrame::new(
            DataFrame::new(
                vec!["close".into(), "open".into()],
                vec![column(), column()],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let mut budget = MemoryBudget::host_default();
        let empty = DataFrame::new(
            vec!["close".into(), "open".into()],
            vec![
                if narrow { Column::f32(vec![]) } else { Column::f64(vec![]) },
                if narrow { Column::f32(vec![]) } else { Column::f64(vec![]) },
            ],
            None,
        )
        .unwrap();
        frame.append_rows(&empty, &mut budget).unwrap();
        let (_, calls, bytes) = measure(|| frame.compact_to(16, &mut budget).unwrap());
        assert_eq!(frame.height(), 16);
        assert_eq!(
            frame.frame().column("close").unwrap().to_f64_vec().unwrap()[0],
            16.0
        );
        assert_eq!(
            (calls, bytes),
            (0, 0),
            "unique live columns and range index need no new owner"
        );
    }
}

#[test]
fn live_compaction_bounds_shared_borrowed_and_oversized_owners() {
    let mut budget = MemoryBudget::host_default();
    for size in [32, 65_536] {
        for (borrowed, shared) in [(false, false), (false, true), (true, false), (true, true)] {
            let column = || {
                Column::f64(
                    (0..size)
                        .map(|i| if i == 0 { f64::NAN } else { i as f64 })
                        .collect(),
                )
            };
            let mut frame = LiveFrame::new(
                DataFrame::new(
                    vec!["close".into(), "open".into()],
                    vec![column(), column()],
                    None,
                )
                .unwrap(),
            )
            .unwrap();
            assert!(frame.frame().column("close").unwrap().has_nan());
            if borrowed {
                frame = frame.slice_rows(0, size, &mut volas_core::MemoryBudget::host_default()).unwrap();
            }
            let parent = shared.then(|| frame.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap());
            let (_, _, bytes) = measure(|| frame.compact_to(16, &mut budget).unwrap());
            assert!(
                bytes < 4096,
                "copy only the bounded retained range: {bytes}"
            );
            assert_eq!(
                frame.frame().column("close").unwrap().to_f64_vec().unwrap()[0],
                (size - 16) as f64
            );
            assert!(!frame.frame().column("close").unwrap().has_nan());
            assert!(!frame.frame().column("close").unwrap().has_nonfinite());
            if let Some(parent) = &parent {
                assert!(parent
                    .frame()
                    .column("close")
                    .unwrap()
                    .to_f64_vec()
                    .unwrap()[0]
                    .is_nan());
            }
            drop(parent);
            frame.compact_to(16, &mut budget).unwrap();
            assert_eq!(frame.height(), 16);
            frame.compact_to(0, &mut budget).unwrap();
            assert_eq!(frame.height(), 0);
        }
    }
    let mut ints = LiveFrame::new(
        DataFrame::new(vec!["x".into()], vec![Column::i64((0..32).collect())], None).unwrap(),
    )
    .unwrap();
    let mut retained = ints.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    retained.compact_to(16, &mut budget).unwrap();
    assert_eq!((retained.origin(), retained.height()), (16, 16));
    assert_eq!(
        retained.frame().column("x").unwrap().to_f64_vec().unwrap(),
        (16..32).map(f64::from).collect::<Vec<_>>()
    );
    retained.assign_column_with_tf("x", Column::i64(vec![99; 16]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert_eq!(
        ints.frame().column("x").unwrap().to_f64_vec().unwrap()[16],
        16.0
    );
    ints.compact_to(16, &mut budget).unwrap();
    assert_eq!(
        ints.frame().column("x").unwrap().to_f64_vec().unwrap()[0],
        16.0
    );
}

use crate::checkpoint_fixtures as role_fixtures;

#[test]
fn a_foreign_anchor_batch_cannot_partially_publish_to_a_live_frame() {
    let make = || {
        let mut frame = LiveFrame::new(DataFrame::new(
            vec!["ema".into()], vec![Column::f64(vec![8.0; 20])], None,
        ).unwrap()).unwrap();
        role_fixtures::publish_fixture(&mut frame, "ema", dummy_ast(), Reach {
            lookback: 0, resume: 0, continuation: 0, history: History::Recursive,
        }).unwrap();
        frame
    };
    let mut live = make();
    let foreign = make();
    let mut budget = MemoryBudget::with_cap(Some(32 * 1024));
    let first = state_at(&live, "ema", 4, vec![8.0]);
    let rejected = state_at(&foreign, "ema", 8, vec![9.0]);
    let before = live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(matches!(live.publish_anchor_batch_for_fixture("ema", vec![first.clone(), rejected], &mut budget),
        Err(VolasError::Value(_))));
    assert!(live.computed_anchors_ref("ema").unwrap().nearest(usize::MAX).is_none());
    assert_eq!(live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap(), before);
    assert_eq!(budget.committed(), 0);

    live.publish_anchor_batch_for_fixture("ema", vec![first], &mut budget).unwrap();
    let found = live.computed_anchors_ref("ema").unwrap().nearest(usize::MAX).unwrap();
    assert_eq!(found.at, 4);
    assert_eq!(found.state.as_deref(), Some([8.0].as_slice()));
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
}
