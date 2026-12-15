use volas_core::{Column, DataFrame, MemoryBudget, VolasError};

use crate::checkpoint_fixtures as checkpoints;
use crate::live::{CachePublication, CacheStates, Checkpoint, LiveFrame};
use crate::operands::Frame;
use crate::replay::{stage_checkpoint_for_retention_in, usable_boundary};
use crate::test_allocation::{measure, refuse_nth_allocation};

#[path = "snapshot_fixtures.rs"]
mod snapshot_fixtures;
use snapshot_fixtures::{admit, continued, directive, full_source, raw, reach, rebuilt, round_trip_role_change};

#[test]
fn a_pending_raw_operand_cannot_become_computed_before_its_checkpoint_is_published() {
    let df = continued();
    let mut carried = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    full_source(&mut carried);
    let point = raw(&carried, 3, vec![("x".into(), Column::f64(vec![0.0, 1.0, 2.0, 3.0]))]);
    let mut df = rebuilt(&df).with_continuation(carried, |_| Ok((directive(), reach(2))), admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let mut budget = MemoryBudget::host_default();
    checkpoints::publish_pending(&mut df, "m", point.clone(), &mut budget).unwrap();
    let rejected = checkpoints::publish_fixture(&mut df, "x", directive(), reach(2));
    assert!(df.has_computed_pending("m", 3));
    assert_eq!(df.computed_pending_checkpoint("m", 3), Some(&point));
    df.publish_computed_in(
        "m",
        CachePublication::Rows {
            from: 0,
            tail: &Column::f64(Vec::new()),
            continues: false,
            states: CacheStates::Unchanged,
            anchors: Vec::new(),
            pending: Some(None),
            source_binding: None,
        },
        &mut budget,
    ).unwrap();
    assert!(!df.has_computed_pending("m", 3));
    assert!(matches!(rejected, Err(VolasError::Value(_))));
    round_trip_role_change(&df);
}

#[test]
fn failed_raw_name_copy_preserves_the_pending_checkpoint() {
    let mut frame = LiveFrame::new(
        DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0; 4])], None).unwrap(),
    )
    .unwrap();
    let node = crate::parse("ema:5").unwrap();
    let mut budget = MemoryBudget::host_default();
    frame.install_computed("ema", (*node).clone(), Default::default(), &mut budget).unwrap();
    let point = Checkpoint::with_raw_in(
        checkpoints::binding(&frame, &node, 0, 1),
        vec![("close".into(), Column::f64(vec![2.0]))], &mut volas_core::MemoryBudget::host_default())
    .unwrap();
    let receipt = checkpoints::publish_pending(&mut frame, "ema", point.clone(), &mut budget).unwrap();
    let alias = frame.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();

    // Capacity ledgers, then slots, then the raw name.
    let before = budget.committed();
    let workspace = budget.workspace("checkpoint retention");
    let node = frame.computed_directive("ema").unwrap();
    let (boundary, before_copy, _) = measure(|| {
        let pending = frame.computed_pending_checkpoint("ema", 0).unwrap();
        usable_boundary(Frame::live(&frame, &workspace), node, 0, pending)
    });
    assert!(matches!(boundary.unwrap(), Some(std::borrow::Cow::Borrowed(_))));
    for fail_at in 1..=4 {
        let (result, fired) = refuse_nth_allocation(before_copy + fail_at, || {
            stage_checkpoint_for_retention_in(&frame, "ema", 0, 1, &mut budget)
        });
        assert!(fired, "allocation {fail_at}");
        assert!(matches!(result, Err(VolasError::Memory(_))), "allocation {fail_at}: {result:?}");
        assert_eq!(frame.computed_pending_checkpoint("ema", 0), Some(&point));
        assert_eq!(budget.committed(), before);
    }
    let (staged, anchors) = stage_checkpoint_for_retention_in(&frame, "ema", 0, 1, &mut budget).unwrap().unwrap();
    assert_eq!(staged, point);
    assert!(anchors.is_empty());
    assert_eq!(receipt.into_owned_in(&mut budget).unwrap(), point);
    frame.compact_to(3, &mut budget).unwrap();
    assert_eq!(frame.computed_checkpoint("ema"), Some(&point));
    assert!(!frame.has_computed_pending("ema", 0));
    assert!(alias.has_computed_pending("ema", 0));
}
