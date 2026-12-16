use std::sync::Arc;

use volas_core::{Column, DataFrame};
use volas_directive::live::{
    Anchors, Checkpoint, CheckpointBinding, CheckpointPhase, CheckpointRef, History, LiveFrame,
    Reach, SourceGeneration,
};
use volas_directive::parse;

fn anchor_binding(at: usize) -> CheckpointBinding {
    CheckpointBinding {
        key: Arc::from("ema:4@close"),
        options: Default::default(),
        source: SourceGeneration::from_words([0, 0, 1]).unwrap(),
        history_start: 0,
        covered: 0..at + 1,
        phase: CheckpointPhase::Closed,
    }
}

fn point(at: usize, value: f64) -> Checkpoint {
    Checkpoint::with_state_in(anchor_binding(at), volas_compute::StateWords::from_vec_in(vec![value], &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap()
}

fn anchor_frame(rows: usize) -> LiveFrame {
    let df = DataFrame::new(
        vec!["close".into(), "ema".into()],
        vec![
            Column::f64((0..rows).map(|i| i as f64).collect()),
            Column::f64((0..rows).map(|i| i as f64).collect()),
        ],
        None,
    )
    .unwrap();
    let mut live = LiveFrame::new(df).unwrap();
    role_fixtures::publish_fixture(&mut live,
        "ema",
        (*parse("close").unwrap()).clone(),
        Reach {
            lookback: 4,
            resume: 0,
            continuation: 4,
            history: History::Recursive,
        })
    .unwrap();
    live
}

#[test]
fn a_regular_batch_appends_to_sparse_history_without_replacing_existing_points() {
    let anchors = Anchors::default();
    anchors
        .keep_all_in(vec![point(10, 1.0), point(20, 2.0)], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    anchors
        .keep_all_in(vec![point(511, 3.0), point(1023, 4.0)], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    anchors
        .keep_all_in(vec![point(20, 99.0), point(1535, 5.0)], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert_eq!(
        anchors.nearest(10).unwrap().state,
        Some(volas_compute::StateWords::from_vec_in(vec![1.0], &mut volas_core::MemoryBudget::host_default()).unwrap())
    );
    assert_eq!(
        anchors.nearest(20).unwrap().state,
        Some(volas_compute::StateWords::from_vec_in(vec![2.0], &mut volas_core::MemoryBudget::host_default()).unwrap())
    );
    assert_eq!(
        anchors.nearest(510).unwrap().state,
        Some(volas_compute::StateWords::from_vec_in(vec![2.0], &mut volas_core::MemoryBudget::host_default()).unwrap())
    );
    assert_eq!(
        anchors.nearest(511).unwrap().state,
        Some(volas_compute::StateWords::from_vec_in(vec![3.0], &mut volas_core::MemoryBudget::host_default()).unwrap())
    );
    assert_eq!(
        anchors.nearest(1023).unwrap().state,
        Some(volas_compute::StateWords::from_vec_in(vec![4.0], &mut volas_core::MemoryBudget::host_default()).unwrap())
    );
    assert_eq!(
        anchors.nearest(usize::MAX).unwrap().state,
        Some(volas_compute::StateWords::from_vec_in(vec![5.0], &mut volas_core::MemoryBudget::host_default()).unwrap())
    );
}

#[test]
fn nearest_anchor_predicts_the_regular_grid_and_checks_sparse_or_irregular_rows() {
    let checkpoint = |at| point(at, at as f64);
    for rows in [vec![511, 1023, 1535], vec![511, 1535], vec![511, 515, 1023]] {
        let anchors = Anchors::default();
        for &at in &rows {
            anchors.keep_all_in(vec![checkpoint(at)], &mut volas_core::MemoryBudget::host_default()).unwrap();
        }
        for at in [
            0,
            510,
            511,
            512,
            514,
            515,
            516,
            1000,
            1023,
            1500,
            1535,
            1536,
            usize::MAX,
        ] {
            let expected = rows.iter().copied().filter(|&row| row <= at).max();
            assert_eq!(anchors.nearest(at).map(|cp| cp.at), expected);
        }
    }
}

#[test]
fn dense_anchor_bounds_survive_duplicates_batches_and_selection_limits() {
    let anchors = Anchors::default();
    anchors
        .keep_all_in(vec![point(1023, 1.0), point(1535, 2.0)], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    anchors.keep_all_in(vec![point(1535, 9.0)], &mut volas_core::MemoryBudget::host_default()).unwrap(); // old point wins; the grid remains intact
    anchors
        .keep_all_in(vec![point(2047, 3.0), point(2559, 4.0)], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert!(anchors.nearest(1022).is_none());
    assert_eq!(anchors.nearest(usize::MAX).unwrap().at, 2559);
    assert_eq!(
        anchors.nearest(1535).unwrap().state,
        Some(volas_compute::StateWords::from_vec_in(vec![2.0], &mut volas_core::MemoryBudget::host_default()).unwrap())
    );
    anchors.keep_all_in(vec![point(1200, 5.0)], &mut volas_core::MemoryBudget::host_default()).unwrap(); // invalidate the grid; ordered fallback finds it
    assert_eq!(anchors.nearest(1400).unwrap().at, 1200);
    anchors.keep_all_in(vec![point(511, 6.0)], &mut volas_core::MemoryBudget::host_default()).unwrap(); // a point before the initial bulk remains ordered
    assert_eq!(anchors.nearest(900).unwrap().at, 511);

    let high = Anchors::default();
    high.keep_all_in(vec![
        point(usize::MAX - 1024, 1.0),
        point(usize::MAX - 512, 2.0),
    ], &mut volas_core::MemoryBudget::host_default())
    .unwrap();
    assert_eq!(high.nearest(usize::MAX).unwrap().at, usize::MAX - 512);
    assert_eq!(
        high.nearest(usize::MAX - 513).unwrap().at,
        usize::MAX - 1024
    );

    // Selection bounds via LiveFrame::slice_rows keep only points inside the selected range.
    let mut df = anchor_frame(2600);
    let mut budget = volas_core::MemoryBudget::host_default();
    let points = [(1023, 1.0), (1535, 2.0)].into_iter().map(|(at, value)| {
        let key = df.computed_binding_key("ema").unwrap();
        let binding = df.checkpoint_binding(key.into(), Default::default(), 0, at + 1).unwrap();
        let words = volas_compute::StateWords::from_vec_in(vec![value], &mut budget).unwrap();
        Checkpoint::with_state_in(binding, words, &mut budget).unwrap()
    }).collect();
    df.publish_fixture_anchors("ema", points, &mut budget).unwrap();
    assert!(df
        .slice_rows(0, 0, &mut volas_core::MemoryBudget::host_default())
        .unwrap()
        .computed_anchors_ref("ema")
        .unwrap()
        .nearest(usize::MAX)
        .is_none());
    assert!(df
        .slice_rows(0, 1023, &mut volas_core::MemoryBudget::host_default())
        .unwrap()
        .computed_anchors_ref("ema")
        .unwrap()
        .nearest(usize::MAX)
        .is_none());
    assert_eq!(
        df.slice_rows(0, 1535, &mut volas_core::MemoryBudget::host_default())
            .unwrap()
            .computed_anchors_ref("ema")
            .unwrap()
            .nearest(usize::MAX)
            .unwrap()
            .at,
        1023
    );
}

#[test]
fn a_retained_batch_point_can_seed_another_grid_and_survive_sparse_conversion() {
    let source = Anchors::default();
    source
        .keep_all_in((1..=4).map(|k| point(k * 512 - 1, k as f64)).collect(), &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let borrowed = source.nearest(1023).unwrap();
    let target = Anchors::default();
    target.keep_all_in(vec![borrowed.into_owned_in(&mut volas_core::MemoryBudget::host_default()).unwrap()], &mut volas_core::MemoryBudget::host_default()).unwrap();
    target.keep_all_in(vec![point(1535, 5.0)], &mut volas_core::MemoryBudget::host_default()).unwrap();
    target.keep_all_in(vec![point(2047, 6.0)], &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        target.nearest(1023).unwrap().state,
        Some(volas_compute::StateWords::from_vec_in(vec![2.0], &mut volas_core::MemoryBudget::host_default()).unwrap())
    );
    let retained = target.nearest(2047).unwrap();
    // Overlap preserves the existing point while an off-grid insertion switches
    // to sparse order. Previously returned points retain their immutable bank.
    target
        .keep_all_in(vec![point(1535, 99.0), point(1600, 7.0)], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert_eq!(
        target.nearest(1535).unwrap().state,
        Some(volas_compute::StateWords::from_vec_in(vec![5.0], &mut volas_core::MemoryBudget::host_default()).unwrap())
    );
    assert_eq!(target.nearest(1700).unwrap().at, 1600);
    drop(source);
    drop(target);
    assert_eq!(
        retained.into_owned_in(&mut volas_core::MemoryBudget::host_default()).unwrap().state,
        Some(volas_compute::StateWords::from_vec_in(vec![6.0], &mut volas_core::MemoryBudget::host_default()).unwrap())
    );
}

#[test]
fn shared_checkpoint_row_metadata_matches_its_opaque_payload_across_owners() {
    let pt = |at: usize| point(at, at as f64);
    let single = CheckpointRef::admit_owned(pt(17), 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let mut external = Arc::new(pt(19));
    let shared = CheckpointRef::admit_owned(external.try_clone_in(&mut volas_core::MemoryBudget::host_default()).unwrap(), 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
    Arc::make_mut(&mut external).at = 20;
    assert_eq!(shared.at, 19);
    for cp in [single, shared] {
        let at = cp.at;
        assert_eq!(
            cp.into_owned_in(&mut volas_core::MemoryBudget::host_default()).unwrap().state,
            Some(volas_compute::StateWords::from_vec_in(vec![at as f64], &mut volas_core::MemoryBudget::host_default()).unwrap())
        );
    }
    let anchors = Anchors::default();
    anchors
        .keep_all_in((1..=4).map(|k| pt(k * 512 - 1)).collect(), &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    anchors
        .keep_all_in((5..=8).map(|k| pt(k * 512 - 1)).collect(), &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let moved = Anchors::default();
    moved.keep_all_in(vec![anchors.nearest(1535).unwrap().into_owned_in(&mut volas_core::MemoryBudget::host_default()).unwrap()], &mut volas_core::MemoryBudget::host_default()).unwrap(); // original bank's nonzero slot
    moved.keep_all_in(vec![pt(2047)], &mut volas_core::MemoryBudget::host_default()).unwrap();
    anchors.keep_all_in(vec![pt(1800)], &mut volas_core::MemoryBudget::host_default()).unwrap(); // convert the dense banks to sparse handles
    for store in [&anchors, &moved] {
        for row in [1535, 1800, 2047, 4095, usize::MAX] {
            let cp = store.nearest(row).unwrap();
            let at = cp.at;
            assert_eq!(
                cp.into_owned_in(&mut volas_core::MemoryBudget::host_default()).unwrap().state,
                Some(volas_compute::StateWords::from_vec_in(vec![at as f64], &mut volas_core::MemoryBudget::host_default()).unwrap())
            );
        }
    }
}

#[test]
fn irregular_anchor_batches_append_and_overlapping_grid_batches_keep_existing_values() {
    let irregular = Anchors::default();
    irregular
        .keep_all_in(vec![point(10, 1.0), point(20, 2.0)], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    irregular
        .keep_all_in(vec![point(30, 3.0), point(40, 4.0)], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert_eq!(
        irregular.nearest(35).unwrap().state,
        Some(volas_compute::StateWords::from_vec_in(vec![3.0], &mut volas_core::MemoryBudget::host_default()).unwrap())
    );
    assert_eq!(irregular.nearest(29).unwrap().at, 20);
    let grid = Anchors::default();
    grid.keep_all_in(vec![point(511, 1.0), point(1023, 2.0)], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    grid.keep_all_in(vec![point(511, 9.0), point(1023, 10.0)], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert_eq!(
        grid.nearest(1023).unwrap().state,
        Some(volas_compute::StateWords::from_vec_in(vec![2.0], &mut volas_core::MemoryBudget::host_default()).unwrap())
    );
    let gap = Anchors::default();
    gap.keep_all_in(vec![point(511, 1.0), point(1023, 2.0)], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    gap.keep_all_in(vec![point(2047, 3.0), point(2559, 4.0)], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert_eq!(gap.nearest(1535).unwrap().at, 1023);
    assert_eq!(
        gap.nearest(2047).unwrap().state,
        Some(volas_compute::StateWords::from_vec_in(vec![3.0], &mut volas_core::MemoryBudget::host_default()).unwrap())
    );
}

#[test]
fn batch_anchors_keep_sorted_sparse_and_duplicate_points_with_the_same_owner() {
    let anchors = Anchors::default();
    anchors
        .keep_all_in(vec![point(511, 1.0), point(1023, 2.0)], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    anchors
        .keep_all_in(vec![point(1535, 3.0), point(2047, 4.0)], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert_eq!(
        anchors.nearest(1600).unwrap().state,
        Some(volas_compute::StateWords::from_vec_in(vec![3.0], &mut volas_core::MemoryBudget::host_default()).unwrap())
    );
    // Unordered points are sorted stably; both old and intra-batch duplicates keep
    // the first value exactly as repeated `keep` calls do.
    anchors
        .keep_all_in(vec![
            point(1400, 5.0),
            point(700, 6.0),
            point(700, 7.0),
            point(1535, 8.0),
        ], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert_eq!(
        anchors.nearest(700).unwrap().state,
        Some(volas_compute::StateWords::from_vec_in(vec![6.0], &mut volas_core::MemoryBudget::host_default()).unwrap())
    );
    assert_eq!(
        anchors.nearest(1535).unwrap().state,
        Some(volas_compute::StateWords::from_vec_in(vec![3.0], &mut volas_core::MemoryBudget::host_default()).unwrap())
    );

    let selected = anchors.bounded_in(0, 1000, &mut volas_core::MemoryBudget::host_default()).unwrap();
    selected
        .keep_all_in(vec![point(800, 9.0), point(1100, 10.0)], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert_eq!(selected.nearest(2000).unwrap().at, 1100);
    assert_eq!(anchors.nearest(1100).unwrap().at, 1023);
    // Empty and future publications never expand the parent's owner.
    selected.keep_all_in(vec![], &mut volas_core::MemoryBudget::host_default()).unwrap();
    selected.keep_all_in(vec![point(1200, 11.0)], &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(anchors.nearest(1200).unwrap().at, 1023);
}

#[test]
fn live_slicing_preserves_sorted_sparse_and_duplicate_anchor_identity() {
    let mut live = anchor_frame(2100);
    let mut budget = volas_core::MemoryBudget::host_default();
    let seed = |live: &mut LiveFrame, entries: &[(usize, f64)], budget: &mut volas_core::MemoryBudget| {
        let points = entries.iter().map(|&(at, value)| {
            let key = live.computed_binding_key("ema").unwrap();
            let binding = live.checkpoint_binding(key.into(), Default::default(), 0, at + 1).unwrap();
            let words = volas_compute::StateWords::from_vec_in(vec![value], budget).unwrap();
            Checkpoint::with_state_in(binding, words, budget).unwrap()
        }).collect();
        live.publish_fixture_anchors("ema", points, budget).unwrap();
    };
    seed(&mut live, &[(511, 1.0), (1023, 2.0)], &mut budget);
    seed(&mut live, &[(1535, 3.0), (2047, 4.0)], &mut budget);
    seed(&mut live, &[(1400, 5.0), (700, 6.0), (700, 7.0), (1535, 8.0)], &mut budget);
    let parent = live.computed_anchors_ref("ema").unwrap();
    assert_eq!(parent.nearest(700).unwrap().state.as_deref(), Some([6.0].as_slice()));
    assert_eq!(parent.nearest(1600).unwrap().state.as_deref(), Some([3.0].as_slice()));
    let mut selected = live.slice_rows(0, 1000, &mut budget).unwrap();
    assert_eq!((selected.origin(), selected.height()), (0, 1000));
    seed(&mut selected, &[(800, 9.0)], &mut budget);
    let child = selected.computed_anchors_ref("ema").unwrap();
    let inherited = child.nearest(700).unwrap();
    assert!(std::ptr::eq(&*inherited, &*parent.nearest(700).unwrap()));
    assert_eq!(child.nearest(2000).unwrap().at, 800);
    assert_eq!(parent.nearest(800).unwrap().at, 700);
    assert_eq!(parent.nearest(1100).unwrap().at, 1023);
}

#[test]
fn batch_checkpoint_references_share_the_pool_and_keep_it_alive() {
    let anchors = Anchors::default();
    anchors
        .keep_all_in(vec![point(511, 1.0), point(1023, 2.0)], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let selected = anchors.nearest(600).unwrap();
    assert_eq!(
        std::ops::Deref::deref(&selected) as *const Checkpoint,
        std::ops::Deref::deref(&anchors.nearest(600).unwrap()) as *const Checkpoint
    );
    let clone = selected.clone();
    drop(anchors);
    assert_eq!(selected, clone);
    assert!(format!("{clone:?}").contains("511"));
    assert_eq!(
        clone.into_owned_in(&mut volas_core::MemoryBudget::host_default()).unwrap().state,
        Some(volas_compute::StateWords::from_vec_in(vec![1.0], &mut volas_core::MemoryBudget::host_default()).unwrap())
    );
    let cp = Arc::new(Checkpoint::with_raw_in(anchor_binding(7), vec![], &mut volas_core::MemoryBudget::host_default()).unwrap());
    let borrowed = CheckpointRef::admit_owned(cp.try_clone_in(&mut volas_core::MemoryBudget::host_default()).unwrap(), 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(borrowed.at, cp.at);
    assert_eq!(
        CheckpointRef::admit_owned(Arc::try_unwrap(cp).unwrap(), 0, &mut volas_core::MemoryBudget::host_default())
            .unwrap()
            .into_owned_in(&mut volas_core::MemoryBudget::host_default())
            .unwrap()
            .at,
        7
    );
    let one =
        CheckpointRef::admit_owned(Checkpoint::with_raw_in(anchor_binding(8), vec![], &mut volas_core::MemoryBudget::host_default()).unwrap(), 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let one_alias = one.clone();
    assert_eq!(one.into_owned_in(&mut volas_core::MemoryBudget::host_default()).unwrap().at, 8); // shared single-point owner
    assert_eq!(one_alias.into_owned_in(&mut volas_core::MemoryBudget::host_default()).unwrap().at, 8); // uniquely owned single point
    let pool = Anchors::default();
    pool.keep_all_in(vec![point(511, 3.0), point(1023, 4.0)], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let sole_point = pool.nearest(1023).unwrap();
    drop(pool);
    assert_eq!(
        sole_point.into_owned_in(&mut volas_core::MemoryBudget::host_default()).unwrap().state,
        Some(volas_compute::StateWords::from_vec_in(vec![4.0], &mut volas_core::MemoryBudget::host_default()).unwrap())
    ); // unique batch owner
}

#[test]
fn slice_rows_propagates_memory_error_from_checkpoint_retention() {
    let rows = 600usize;
    let base = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((0..rows).map(|i| (i + 1) as f64).collect())],
        None,
    )
    .unwrap();
    let mut live = LiveFrame::new(base).unwrap();
    let ast = (*parse("ema:5").unwrap()).clone();
    live.install_computed(
        "ema:5",
        ast,
        Default::default(),
        &mut volas_core::MemoryBudget::host_default(),
    )
    .unwrap();
    // Clear any anchors so slicing past ANCHOR_SPACING must call checkpoint_for_retention_in.
    role_fixtures::write_changed_input(&mut live, "close").unwrap();
    // Tight budget: enough for the 2-row slice (2 * 2 * 8 = 32 B + small metadata),
    // far too small for replaying 598 rows of ema:5 (~598 * 8 = 4784 B+).
    let mut tight = volas_core::MemoryBudget::with_cap(Some(2048));
    let err = match live.slice_rows(rows - 2, rows, &mut tight) {
        Err(err) => err,
        Ok(sliced) => panic!(
            "tight budget must propagate Memory error from checkpoint retention; got Ok with checkpoint={:?}",
            sliced.computed_checkpoint("ema:5").map(|cp| cp.at)
        ),
    };
    assert!(
        matches!(err, volas_core::VolasError::Memory(_)),
        "expected Memory error, got {err:?}"
    );
}

#[path = "support/checkpoints.rs"]
mod role_fixtures;

use role_fixtures::PublishAnchorFixture;
