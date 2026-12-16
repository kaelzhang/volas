//! Checkpoint publication, anchor sharing, chunk selection, and cursor continuation tests.

use std::sync::Arc;

use volas_core::{CellWrite, Column, DType, DataFrame, MemoryBudget, Scalar, VolasError};
use volas_directive::live::{
    Anchors, CachePublication, Checkpoint, History, LiveFrame, Reach, StateBuffer,
};

use super::fixtures::checkpoint_fixtures;
use super::fixtures::{
    anchor_frame, binding, checkpoint, continue_computed, directive_close, frame, nullable_f64,
    resume_computed_value, set_computed_states, state_at, update_computed_tail,
    update_computed_value, valid_rows,
};

#[test]
fn publishing_terminal_states_keeps_the_admitted_allocations() {
    let mut df = frame(4);
    let state = vec![7.0];
    let before = vec![6.0];
    let state_ptr = state.as_ptr();
    let before_ptr = before.as_ptr();
    set_computed_states(&mut df, "ema", Some(state), Some(before)).unwrap();
    let (_, meta) = df
        .computed_entries().find(|(n, _)| *n == "ema")
        .unwrap();
    assert_eq!(
        meta.state
            .as_ref()
            .and_then(StateBuffer::words)
            .unwrap()
            .as_ptr(),
        state_ptr
    );
    assert_eq!(
        meta.state_before_last
            .as_ref()
            .and_then(StateBuffer::words)
            .unwrap()
            .as_ptr(),
        before_ptr
    );
}

#[test]
fn a_recursion_is_any_history_but_a_window() {
    assert!(!History::Window.recursive());
    assert!(History::Recursive.recursive());
}

#[test]
fn a_checkpoint_moves_with_the_window_drop_only() {
    let mut df = frame(10);
    assert_eq!(df.computed_checkpoint("ema"), None);
    let point = state_at(&df, "ema", 5, vec![5.0]);
    {
        let boundary = point.clone();
        crate::live::active_boundary_fixtures::seed(&mut df, "ema", boundary, &mut volas_core::MemoryBudget::host_default())
    }
        .unwrap();
    {
        let boundary = checkpoint(5);
        crate::live::active_boundary_fixtures::seed(&mut df, "close", boundary, &mut volas_core::MemoryBudget::host_default())
    }
        .unwrap();
    df.publish_anchor_batch_for_fixture("close", vec![checkpoint(5)], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert_eq!(df.computed_checkpoint("close"), None);
    assert_eq!(df.computed_checkpoint("ema"), Some(&point));
    assert_eq!(
        df.slice_rows(6, 10, &mut volas_core::MemoryBudget::host_default()).unwrap().computed_checkpoint("ema"),
        Some(&point)
    );
    let later = df.slice_rows(7, 10, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(later.computed_checkpoint("ema"), Some(&point));
    assert_eq!(later.lead_rows(), 1);
    assert_eq!(df.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap().computed_checkpoint("ema"), Some(&point));
    df.apply_cell_writes(
        vec![CellWrite {
            col: 0,
            rows: vec![6],
            values: Column::f64(vec![66.0]),
        }],
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
    assert_eq!(df.computed_checkpoint("ema"), Some(&point));
    crate::live::active_boundary_fixtures::transition(&mut df, "ema", None, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        (
            df.computed_checkpoint("ema"),
            df.computed_history_lost("ema")
        ),
        (None, None)
    );
    let why = VolasError::Value("an input past 2^53".into());
    crate::live::active_boundary_fixtures::transition(&mut df, "ema", Some(why.clone()), &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert_eq!(
        df.slice_rows(6, 10, &mut volas_core::MemoryBudget::host_default()).unwrap().computed_history_lost("ema"),
        Some(&why)
    );
    assert_eq!(df.computed_history_lost("close"), None);
}

#[test]
fn a_replay_continues_the_column() {
    let mut df = frame(10).slice_rows(4, 10, &mut volas_core::MemoryBudget::host_default()).unwrap();
    super::fixtures::checkpoint_fixtures::write_changed_input(&mut df, "close").unwrap();
    let since = df.computed_since("ema").unwrap();
    continue_computed(
        &mut df,
        "ema",
        2,
        &Column::f64(vec![7.0, 8.0, 9.0, 10.0]),
        Some(vec![10.0]),
        Some(vec![9.0]),
    )
    .unwrap();
    let meta = df
        .computed_entries().find(|(n, _)| *n == "ema")
        .unwrap()
        .1;
    assert_eq!((meta.valid_rows, meta.since), (6, since));
    assert_eq!(
        (
            meta.state
                .as_ref()
                .map(|words| words.words().unwrap().to_vec()),
            meta.state_before_last
                .as_ref()
                .map(|words| words.words().unwrap().to_vec()),
        ),
        (Some(vec![10.0]), Some(vec![9.0]))
    );
    assert_eq!(df.computed_resume_buffer("ema").and_then(|state| state.words().map(|words| (words, df.origin()))), Some((&[10.0][..], 4)));
    assert_eq!(
        df.frame().column("ema").unwrap().to_f64_vec().unwrap(),
        vec![4.0, 5.0, 7.0, 8.0, 9.0, 10.0]
    );
    assert!(matches!(
        continue_computed(
            &mut df,
            "ema",
            5,
            &Column::f64(vec![1.0]),
            None,
            Some(vec![0.5])
        ),
        Err(VolasError::Value(_))
    ));
    continue_computed(&mut df, "ema", 5, &Column::f64(vec![1.0]), None, None).unwrap();
    let meta = df
        .computed_entries().find(|(n, _)| *n == "ema")
        .unwrap()
        .1;
    assert_eq!(
        (
            meta.state
                .as_ref()
                .map(|words| words.words().unwrap().to_vec()),
            meta.state_before_last
                .as_ref()
                .map(|words| words.words().unwrap().to_vec()),
        ),
        (None, None)
    );
}

#[test]
fn a_replay_that_does_not_reach_the_last_row_is_refused() {
    let mut df = frame(5);
    let before = df.frame().column("ema").unwrap().clone();
    let tail = Column::f64(vec![1.0, 2.0]);
    assert!(matches!(
        continue_computed(&mut df, "ema", 1, &tail, None, None),
        Err(VolasError::Shape(_))
    ));
    assert!(matches!(
        continue_computed(&mut df, "ema", usize::MAX, &tail, None, None),
        Err(VolasError::Shape(_))
    ));
    assert!(matches!(
        continue_computed(&mut df, "close", 3, &tail, None, None),
        Err(VolasError::ColumnNotFound(_))
    ));
    assert!(matches!(
        continue_computed(&mut df, "nope", 3, &tail, None, None),
        Err(VolasError::ColumnNotFound(_))
    ));
    assert!(continue_computed(&mut df, "ema", 4, &Column::bool(vec![true]), None, None).is_err());
    assert!(df.frame().column("ema").unwrap().equals(&before));
    let mut one = frame(1);
    assert!(matches!(
        continue_computed(
            &mut one,
            "ema",
            0,
            &Column::f64(vec![3.0]),
            Some(vec![3.0]),
            Some(vec![2.0])
        ),
        Err(VolasError::Value(_))
    ));
    continue_computed(
        &mut one,
        "ema",
        0,
        &Column::f64(vec![3.0]),
        Some(vec![3.0]),
        None,
    )
    .unwrap();
    let meta = one.computed_entries().next().unwrap().1.clone();
    assert_eq!(
        (
            meta.state
                .as_ref()
                .map(|words| words.words().unwrap().to_vec()),
            meta.state_before_last
                .as_ref()
                .map(|words| words.words().unwrap().to_vec()),
        ),
        (Some(vec![3.0]), None)
    );
}

#[test]
fn computed_boolean_scalars_preserve_nulls_and_copy_on_write() {
    let mut df = LiveFrame::new(
        DataFrame::new(
            vec!["signal".into(), "close".into()],
            vec![Column::bool(vec![false; 3]), Column::f64(vec![0.; 3])],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    super::fixtures::checkpoint_fixtures::publish_fixture(&mut df,
        "signal",
        directive_close(),
        Reach {
            lookback: 0,
            resume: 0,
            continuation: 0,
            history: History::Window,
        })
    .unwrap();
    super::fixtures::checkpoint_fixtures::write_changed_input(&mut df, "close").unwrap();
    let old = df.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    for (row, value) in [0.0, 1.0, f64::NAN].into_iter().enumerate() {
        update_computed_value(&mut df, "signal", row, value).unwrap();
        assert_eq!(valid_rows(&df, "signal"), row + 1);
    }
    let signal = df.frame().column("signal").unwrap();
    assert_eq!(signal.dtype(), DType::Bool);
    assert_eq!(
        (signal.truth_at(0), signal.truth_at(1), signal.truth_at(2)),
        (Some(false), Some(true), None)
    );
    update_computed_value(&mut df, "signal", 2, 0.0).unwrap();
    assert_eq!(
        df.frame().column("signal").unwrap().truth_at(2),
        Some(false)
    );
    assert_eq!(
        old.frame().column("signal").unwrap().as_bool().unwrap(),
        &[false; 3]
    );
    assert_eq!(valid_rows(&old, "signal"), 0);
}

#[test]
fn computed_scalar_rejects_an_integer_column_without_writing_or_advancing() {
    let mut df = LiveFrame::new(
        DataFrame::new(
            vec!["integer".into(), "close".into()],
            vec![Column::i64(vec![42]), Column::f64(vec![0.])],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    super::fixtures::checkpoint_fixtures::publish_fixture(&mut df,
        "integer",
        directive_close(),
        Reach {
            lookback: 0,
            resume: 0,
            continuation: 0,
            history: History::Window,
        })
    .unwrap();
    super::fixtures::checkpoint_fixtures::write_changed_input(&mut df, "close").unwrap();
    let err = update_computed_value(&mut df, "integer", 0, 1.5).unwrap_err();
    assert!(matches!(err, VolasError::DType(_)));
    assert!(
        err.to_string()
            .contains("computed tail dtype float64 does not match column \"integer\" dtype int64"),
        "{err}"
    );
    assert_eq!(
        df.frame().column("integer").unwrap().as_i64().unwrap()[0],
        42
    );
    assert_eq!(valid_rows(&df, "integer"), 0);
}

#[test]
fn an_empty_derived_directory_publishes_for_its_owner_and_leaves_siblings_empty() {
    let mut budget = MemoryBudget::host_default();
    let parent = anchor_frame(2000);
    let mut selected = parent.slice_rows(0, 2000, &mut budget).unwrap();
    assert!(selected.computed_anchors_ref("ema").unwrap().nearest(1000).is_none());
    let point = state_at(&selected, "ema", 511, vec![511.0]);
    selected.publish_anchor_batch_for_fixture("ema", vec![point], &mut budget).unwrap();
    assert_eq!(selected.computed_anchors_ref("ema").unwrap().nearest(1000).unwrap().at, 511);
    assert!(parent.computed_anchors_ref("ema").unwrap().nearest(1000).is_none());

    let mut empty = selected.slice_rows(1000, 1500, &mut budget).unwrap();
    assert!(empty.computed_anchors_ref("ema").unwrap().nearest(usize::MAX).is_none());
    assert!(empty.slice_rows(0, 200, &mut budget).unwrap()
        .computed_anchors_ref("ema").unwrap().nearest(usize::MAX).is_none());
    let sibling = selected.slice_rows(1000, 1500, &mut budget).unwrap();
    let other = selected.slice_rows(0, 1500, &mut budget).unwrap();
    let point = state_at(&empty, "ema", 1023, vec![1023.0]);
    empty.publish_anchor_batch_for_fixture("ema", vec![point], &mut budget).unwrap();
    let directory = empty.computed_anchors_ref("ema").unwrap();
    let from_empty = directory.nearest(usize::MAX).unwrap();
    let snapshot = directory.snapshot_in(&mut budget).unwrap();
    let from_copy = snapshot.nearest(usize::MAX).unwrap();
    assert_eq!(from_empty.at, 1023);
    assert!(std::ptr::eq(&*from_empty, &*from_copy));
    assert!(sibling.computed_anchors_ref("ema").unwrap().nearest(usize::MAX).is_none());
    assert_eq!(other.computed_anchors_ref("ema").unwrap().nearest(usize::MAX).unwrap().at, 511);
}

#[test]
fn derived_history_shares_checkpoint_and_word_chunks() {
    let mut df = anchor_frame(32 * 512 + 1);
    let points = (1..=32).map(|i| {
        let at = i * 512 - 1;
        state_at(&df, "ema", at, vec![at as f64])
    }).collect();
    df.publish_anchor_batch_for_fixture("ema", points, &mut MemoryBudget::host_default()).unwrap();
    let original = df.computed_anchors_ref("ema").unwrap().nearest(8191).unwrap();
    let selected_frame = df
        .slice_rows(8000, 9000, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let selected = selected_frame
        .computed_anchors_ref("ema")
        .unwrap();
    let derived = selected.nearest(8191).unwrap();
    assert!(std::ptr::eq(&*original, &*derived));
    assert_eq!(
        original.state.as_ref().unwrap().as_ptr(),
        derived.state.as_ref().unwrap().as_ptr()
    );
}

#[test]
fn chunk_selections_merge_later_publications_without_pinning_the_parent() {
    for sparse in [false, true] {
        let row = |i: usize| {
            if sparse {
                i * 513 + 11
            } else {
                (i + 1) * 512 - 1
            }
        };
        let parent = Anchors::default();
        parent
            .keep_all_in((0..80).map(|i| checkpoint(row(i))).collect(), &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        let selected = parent.bounded_in(row(8), row(32), &mut MemoryBudget::host_default()).unwrap();
        let original = parent.nearest(row(9)).unwrap();
        assert!(std::ptr::eq(
            &*original,
            &*selected.nearest(row(9)).unwrap()
        ));
        selected.keep_all_in(vec![checkpoint(row(9))], &mut volas_core::MemoryBudget::host_default()).unwrap();
        selected
            .keep_all_in(vec![checkpoint(row(8)), checkpoint(row(9))], &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        selected.keep_all_in(vec![checkpoint(row(9) + 1)], &mut volas_core::MemoryBudget::host_default()).unwrap();
        selected
            .keep_all_in(vec![checkpoint(row(10)), checkpoint(row(31) + 1)], &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        selected.keep_all_in(vec![checkpoint(row(7) + 1)], &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert_eq!(selected.nearest(row(7) + 1).unwrap().at, row(7) + 1);
        let nested = selected.bounded_in(row(8), row(32), &mut MemoryBudget::host_default()).unwrap();
        assert_eq!(nested.nearest(row(31) + 1).unwrap().at, row(31) + 1);
        assert_eq!(nested.nearest(row(9) + 1).unwrap().at, row(9) + 1);
        assert!(std::ptr::eq(&*original, &*nested.nearest(row(9)).unwrap()));
        let clipped = parent.bounded_in(row(0), row(3), &mut MemoryBudget::host_default()).unwrap();
        drop(parent);
        clipped.keep_all_in(vec![checkpoint(row(6) + 1)], &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert_eq!(clipped.nearest(row(5)).unwrap().at, row(2));
        assert_eq!(clipped.nearest(row(6) + 1).unwrap().at, row(6) + 1);
    }
}

#[test]
fn an_anchor_handle_keeps_empty_and_short_frame_metadata_compact() {
    let size = std::mem::size_of::<Anchors>();
    assert!(
        size <= 48,
        "cold chunk descriptors inflated every cached column's metadata to {size} bytes"
    );
}

#[test]
fn selection_keeps_the_boundary_and_only_its_rows_from_one_history_snapshot() {
    for sparse in [false, true] {
        let row = |i: usize| {
            if sparse {
                i * 513 + 11
            } else {
                (i + 1) * 512 - 1
            }
        };
        let parent = Anchors::default();
        parent
            .keep_all_in((0..300).map(|i| checkpoint(row(i))).collect(), &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        let selected = parent.bounded_in(row(8), row(180), &mut MemoryBudget::host_default()).unwrap();
        selected.keep_all_in(vec![checkpoint(row(181))], &mut volas_core::MemoryBudget::host_default()).unwrap();
        selected.keep_all_in(vec![checkpoint(row(7) + 1)], &mut volas_core::MemoryBudget::host_default()).unwrap();
        for (first, upto) in [(row(9), row(12)), (row(179), row(180))] {
            let range = selected.bounded_in(first, upto, &mut MemoryBudget::host_default()).unwrap();
            assert!(range.nearest(first - 1).is_none());
            assert_eq!(
                range.nearest(first).unwrap().at,
                selected.nearest(first).unwrap().at
            );
            assert_eq!(
                range.nearest(upto - 1).unwrap().at,
                selected.nearest(upto - 1).unwrap().at
            );
        }
        let empty = parent.bounded_in(0, 1, &mut MemoryBudget::host_default()).unwrap();
        assert!(empty.nearest(0).is_none());
    }
}

#[test]
fn regular_chunk_lookup_survives_clipping_and_irregular_later_publications() {
    for sparse in [false, true] {
        for growing in [false, true] {
            let row = |i: usize| {
                if sparse {
                    i * 513 + 11
                } else {
                    (i + 1) * 512 - 1
                }
            };
            let point = |i: usize| {
                let mut cp = checkpoint(row(i));
                cp.state = Some(
                    volas_compute::StateWords::from_vec_in(vec![i as f64; if growing && i >= 128 { 4097 } else { 1 }], &mut volas_core::MemoryBudget::host_default()).unwrap(),
                );
                cp
            };
            let parent = Anchors::default();
            parent.keep_all_in((0..300).map(point).collect(), &mut volas_core::MemoryBudget::host_default()).unwrap();
            let clipped = parent.bounded_in(row(64), row(300), &mut MemoryBudget::host_default()).unwrap();
            parent.keep_all_in(vec![point(300)], &mut volas_core::MemoryBudget::host_default()).unwrap();
            parent.keep_all_in((301..310).map(point).collect(), &mut volas_core::MemoryBudget::host_default()).unwrap();
            let nested = clipped.bounded_in(row(96), row(290), &mut MemoryBudget::host_default()).unwrap();
            for i in 0..310 {
                assert_eq!(
                    parent.nearest(row(i)).unwrap().state.as_ref().unwrap()[0],
                    i as f64
                );
                let expected = (i >= 96).then_some(i.min(289));
                assert_eq!(
                    nested
                        .nearest(row(i))
                        .map(|cp| cp.state.as_ref().unwrap()[0] as usize),
                    expected
                );
            }
        }
    }
}

#[test]
fn sliced_frames_select_only_their_anchors_and_share_checkpoint_banks() {
    fn seed(frame: &mut LiveFrame, entries: impl IntoIterator<Item = (usize, Vec<f64>)>, budget: &mut MemoryBudget) {
        let points = entries.into_iter().map(|(at, words)| state_at(frame, "ema", at, words)).collect();
        frame.publish_anchor_batch_for_fixture("ema", points, budget).unwrap();
    }

    for sparse in [false, true] {
        let row = |i: usize| if sparse { i * 513 + 11 } else { (i + 1) * 512 - 1 };
        let mut budget = MemoryBudget::host_default();
        let mut parent = anchor_frame(row(80) + 2);
        seed(&mut parent, (0..80).map(|i| (row(i), vec![i as f64])), &mut budget);
        let mut selected = parent.slice_rows(row(8), row(32), &mut budget).unwrap();
        let oldest = parent.computed_anchors_ref("ema").unwrap().nearest(row(9)).unwrap();
        seed(&mut selected, [
            (row(9), vec![-1.0]), (row(8), vec![-1.0]), (row(9), vec![-2.0]),
            (row(9) + 1, vec![90.0]), (row(10), vec![-1.0]), (row(31) + 1, vec![310.0]),
        ], &mut budget);
        let nested = selected.slice_rows(0, row(32) - row(8), &mut budget).unwrap();
        assert_eq!((nested.origin(), nested.height()), (row(8), row(32) - row(8)));
        let anchors = nested.computed_anchors_ref("ema").unwrap();
        assert!(anchors.nearest(row(8) - 1).is_none());
        assert_eq!(anchors.nearest(row(31) + 1).unwrap().at, row(31) + 1);
        assert_eq!(anchors.nearest(row(9) + 1).unwrap().at, row(9) + 1);
        assert!(std::ptr::eq(&*oldest, &*anchors.nearest(row(9)).unwrap()));
        assert_eq!(parent.computed_anchors_ref("ema").unwrap().nearest(row(9) + 1).unwrap().at, row(9));
        let clipped = parent.slice_rows(row(0), row(3), &mut budget).unwrap();
        drop(parent);
        assert_eq!(clipped.computed_anchors_ref("ema").unwrap().nearest(row(5)).unwrap().at, row(2));

        for growing in [false, true] {
            let mut parent = anchor_frame(row(310) + 2);
            let points = |from, to| (from..to).map(|i| (row(i), vec![i as f64; if growing && i >= 128 { 4097 } else { 1 }]));
            seed(&mut parent, points(0, 300), &mut budget);
            let selected = parent.slice_rows(row(8), row(180), &mut budget).unwrap();
            for (first, upto) in [(row(9), row(12)), (row(179), row(180))] {
                let sub = selected.slice_rows(first - selected.origin(), upto - selected.origin(), &mut budget).unwrap();
                assert_eq!((sub.origin(), sub.height()), (first, upto - first));
                let anchors = sub.computed_anchors_ref("ema").unwrap();
                let prior = selected.computed_anchors_ref("ema").unwrap();
                assert!(anchors.nearest(first - 1).is_none());
                for at in [first, upto - 1] {
                    assert!(std::ptr::eq(&*anchors.nearest(at).unwrap(), &*prior.nearest(at).unwrap()));
                }
            }
            let empty = parent.slice_rows(0, 1, &mut budget).unwrap();
            assert!(empty.computed_anchors_ref("ema").unwrap().nearest(0).is_none());

            let clipped = parent.slice_rows(row(64), row(300), &mut budget).unwrap();
            seed(&mut parent, points(300, 301), &mut budget);
            seed(&mut parent, points(301, 310), &mut budget);
            let nested = clipped.slice_rows(row(96) - clipped.origin(), row(290) - clipped.origin(), &mut budget).unwrap();
            assert_eq!((nested.origin(), nested.height()), (row(96), row(290) - row(96)));
            let anchors = nested.computed_anchors_ref("ema").unwrap();
            let parent_anchors = parent.computed_anchors_ref("ema").unwrap();
            for i in 0..310 {
                let parent_point = parent_anchors.nearest(row(i)).unwrap();
                assert_eq!(parent_point.state.as_ref().unwrap()[0], i as f64);
                let point = anchors.nearest(row(i));
                assert_eq!(point.as_ref().map(|p| p.at), (i >= 96).then(|| row(i.min(289))));
                if let Some(point) = point {
                    let retained = parent_anchors.nearest(point.at).unwrap();
                    assert!(std::ptr::eq(&*point, &*retained));
                    assert_eq!(point.state.as_ref().unwrap().len(), if growing && i.min(289) >= 128 { 4097 } else { 1 });
                }
            }
            let retained = anchors.nearest(row(310)).unwrap();
            drop(parent);
            assert!(std::ptr::eq(&*retained, &*anchors.nearest(row(310)).unwrap()));
        }
    }
}

#[test]
fn a_publication_identity_differs_from_an_unopened_independent_owner() {
    let owner = Anchors::default();
    let independent = Anchors::default();
    let mut budget = MemoryBudget::host_default();
    owner.keep_all_in(vec![checkpoint(7)], &mut budget).unwrap();
    let observer = owner.clone();
    owner.keep_all_in(vec![checkpoint(511)], &mut budget).unwrap();
    let from_owner = owner.nearest(1000).unwrap();
    let from_observer = observer.nearest(1000).unwrap();
    assert_eq!(from_owner.at, 511);
    assert!(std::ptr::eq(&*from_owner, &*from_observer));
    assert!(independent.nearest(1000).is_none());

    independent.keep_all_in(vec![checkpoint(1023)], &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(independent.nearest(2000).unwrap().at, 1023);
    assert_eq!(owner.nearest(2000).unwrap().at, 511);
    assert_eq!(observer.nearest(2000).unwrap().at, 511);
}

#[test]
fn promoting_a_pending_boundary_preserves_its_checkpoint_owner() {
    let mut df = frame(3);
    let cp =
        Checkpoint::with_state_in(binding(&df, "ema", 0, 0), volas_compute::StateWords::from_vec_in(vec![0.0], &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    checkpoint_fixtures::publish_pending(&mut df, "ema", cp, &mut MemoryBudget::host_default()).unwrap();
    assert!(df.has_computed_pending("ema", 0));
    let mut budget = MemoryBudget::host_default();
    df.compact_to(2, &mut budget).unwrap();
    assert_eq!(df.computed_checkpoint("ema").unwrap().at, 0);
    assert!(!df.has_computed_pending("ema", 0));
}

#[test]
fn stale_snapshots_vouch_for_the_exact_carried_cursor_without_owning_its_state() {
    for rows in [0, 5] {
        let mut df = frame(rows);
        let seeded = set_computed_states(&mut df, "ema", Some(vec![10.0]), Some(vec![9.0]));
        if rows == 0 {
            assert!(matches!(seeded, Err(VolasError::Value(_))));
        } else {
            seeded.unwrap();
        }
        let row = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![3.0])], None).unwrap();
        df.append_rows(&row, &mut volas_core::MemoryBudget::host_default()).unwrap();
        let snapshot = df
            .shared_stale_computed_columns(Some("ema"))
            .next()
            .unwrap();
        assert_eq!(snapshot.state_ready, rows > 0);
        assert_eq!(
            snapshot.state_ready,
            df.computed_resume_buffer("ema").and_then(|state| state.words().map(|words| (words, df.origin()))).is_some()
        );
        assert_eq!(
            df.shared_stale_computed_columns(Some("ema")).next().unwrap().state_ready,
            snapshot.state_ready
        );
        set_computed_states(&mut df, "ema", None, None).unwrap();
        assert!(
            !df.shared_stale_computed_columns(Some("ema"))
                .next()
                .unwrap()
                .state_ready
        );
        assert!(df.computed_resume_buffer("ema").and_then(|state| state.words().map(|words| (words, df.origin()))).is_none());
        assert_eq!(
            snapshot.state_ready,
            rows > 0,
            "a snapshot survives subsequent writes"
        );
        super::fixtures::checkpoint_fixtures::write_changed_input(&mut df, "close").unwrap();
        assert!(
            !df.shared_stale_computed_columns(Some("ema"))
                .next()
                .unwrap()
                .state_ready
        );
    }
}

#[test]
fn a_resumed_value_commits_through_its_already_borrowed_cursor() {
    let mut df = frame(5);
    set_computed_states(&mut df, "ema", Some(vec![10.0]), Some(vec![9.0])).unwrap();
    let row = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![3.0])], None).unwrap();
    df.append_rows(&row, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let value = resume_computed_value(&mut df, "ema", |_, prev, _, next| {
        next[0] = prev[0] + 1.0;
        Ok(Some(Scalar::F64(next[0])))
    })
    .unwrap();
    assert_eq!(value, Some(Scalar::F64(11.0)));
    assert_eq!(df.frame().column("ema").unwrap().as_f64().unwrap()[5], 11.0);
    assert!(!df.has_stale_computed());
    df.append_rows(&row, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        resume_computed_value(&mut df, "ema", |_, _, _, _| Ok(None)).unwrap(),
        None
    );
    assert_eq!(df.computed_resume_buffer("ema").and_then(|state| state.words().map(|words| (words, df.origin()))).unwrap().0, &[11.0]);
    assert!(!df.frame().column("ema").unwrap().is_valid(6));
    assert!(df.has_stale_computed());
    for name in ["missing", "close"] {
        let refused =
            resume_computed_value(&mut df, name, |_, _, _, _| panic!("not a cached column"));
        assert!(
            matches!(refused, Err(VolasError::ColumnNotFound(_))),
            "{name}"
        );
    }
}

#[test]
fn a_short_live_window_does_not_keep_a_unique_owned_seed_allocation() {
    let (seed, keep) = (65_536, 16);
    let mut df = LiveFrame::new(
        DataFrame::new(
            vec!["wide".into(), "narrow".into()],
            vec![
                Column::f64((0..seed).map(|i| i as f64).collect()),
                Column::f32((0..seed).map(|i| i as f32).collect()),
            ],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    let mut budget = MemoryBudget::host_default();
    df.compact_to(keep, &mut budget).unwrap();
    assert_eq!(df.height(), keep);
    assert_eq!(
        df.frame().column("wide").unwrap().to_f64_vec().unwrap()[0],
        (seed - keep) as f64
    );
    assert_eq!(
        df.frame().column("narrow").unwrap().to_f64_vec().unwrap()[0],
        (seed - keep) as f64
    );
    assert!(
        df.frame().column("wide").unwrap().allocated_bytes() <= (2 * keep * 8) as u128 + 256,
        "release the unique wide seed capacity"
    );
    assert!(
        df.frame().column("narrow").unwrap().allocated_bytes() <= (2 * keep * 4) as u128 + 256,
        "release the unique narrow seed capacity"
    );
}

#[test]
fn rewriting_a_cached_column_from_row_zero_keeps_a_first_present_position_before_it() {
    let mut source = LiveFrame::new(
        DataFrame::new(
            vec!["x".into()],
            vec![Column::f64(vec![1., 2., 3., 4.])],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    let key: Arc<str> = Arc::from("signal");
    let source_binding = source
        .checkpoint_binding(key.clone(), Default::default(), 0, 4)
        .unwrap();
    source
        .publish_computed_in(
            "signal",
            CachePublication::Install {
                values: Column::f64(vec![2.; 4]),
                directive: (*volas_directive::parse("x").unwrap()).clone(),
                reach: Reach {
                    lookback: 0,
                    resume: 0,
                    continuation: 0,
                    history: History::Window,
                },
                states: [None, None],
                anchors: Vec::new(),
                options: Default::default(),
                binding_key: key,
                source_binding: Some(source_binding),
            },
         &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let mut frame = source.slice_rows(2, 4, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().computed[0].first_present,
        Some(0)
    );
    update_computed_tail(&mut frame, "signal", 0, &nullable_f64([None, Some(7.)])).unwrap();
    let continuation = frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(continuation.computed[0].since, 2);
    assert_eq!(continuation.computed[0].first_present, Some(3));

    let fresh_slice = source.slice_rows(2, 4, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let mut carried = fresh_slice.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    carried.computed[0].first_present = None;
    let inner = fresh_slice.frame();
    let mut fresh = LiveFrame::new(
        DataFrame::new(inner.names().to_vec(), inner.columns().to_vec(), None).unwrap(),
    )
    .unwrap()
    .with_continuation(
        carried,
        |_| {
            Ok((
                (*volas_directive::parse("x").unwrap()).clone(),
                Reach {
                    lookback: 0,
                    resume: 0,
                    continuation: 0,
                    history: History::Window,
                },
            ))
        },
        |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()
    )
    .unwrap();
    update_computed_tail(&mut fresh, "signal", 0, &nullable_f64([None, Some(7.)])).unwrap();
    assert_eq!(
        fresh.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().computed[0].first_present,
        Some(3)
    );
}
