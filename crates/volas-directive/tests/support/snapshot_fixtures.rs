use std::sync::Arc;

use volas_core::{Column, DataFrame};
use volas_directive::live::{
    CachePublication, Carried, Checkpoint, CheckpointBinding, CheckpointPhase,
    History, LiveContinuation, LiveFrame, Reach, StateBuffer,
};
use volas_directive::types::Ast;

use crate::checkpoint_fixtures as checkpoints;

#[allow(dead_code)]
pub(super) fn state(carried: &LiveContinuation, at: usize, words: Vec<f64>) -> Checkpoint {
    Checkpoint::with_state_in(proof(carried, at), volas_compute::StateWords::from_vec_in(words, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap()
}

pub(super) fn reach(lookback: usize) -> Reach {
    Reach { lookback, resume: lookback, continuation: lookback, history: History::Window }
}

pub(super) fn directive() -> Ast { (*volas_directive::parse("x").unwrap()).clone() }

/// Rows `[4, 8)` of an 8-row frame caching `m` (lookback 2): a frame with an origin,
/// a lead, a cursor and carried states.
pub(super) fn continued() -> LiveFrame {
    let mut df = LiveFrame::new(
        DataFrame::new(
            vec!["x".into(), "m".into()],
            vec![Column::f64((0..8).map(f64::from).collect()), Column::f64(vec![f64::NAN; 8])],
            None,
        ).unwrap(),
    ).unwrap();
    let states = StateBuffer::word_pair_in_budget(
        [Some(vec![1.0, 2.0]), Some(vec![0.5])],
        0,
        &mut volas_core::MemoryBudget::host_default(),
    ).unwrap();
    checkpoints::publish_fixture(&mut df, "m", directive(), reach(2)).unwrap();
    let key: Arc<str> = Arc::from("m");
    let source_binding = df.checkpoint_binding(key.clone(), Default::default(), 0, 8).unwrap();
    df.publish_computed_in(
        "m",
        CachePublication::Install {
            values: Column::f64(vec![f64::NAN; 8]),
            directive: directive(),
            reach: reach(2),
            states,
            anchors: Vec::new(),
            options: Default::default(),
            binding_key: key,
            source_binding: Some(source_binding),
        },
     &mut volas_core::MemoryBudget::host_default()).unwrap();
    df.slice_rows(4, 8, &mut volas_core::MemoryBudget::host_default()).unwrap()
}

pub(super) fn full_source(carried: &mut LiveContinuation) { carried.source_history.spans[0].rows.start = 0; }

pub(super) fn proof(carried: &LiveContinuation, at: usize) -> CheckpointBinding {
    let column = &carried.computed[0];
    let end = at.checked_add(1).unwrap_or(at);
    let held_end = carried.source_history.spans.last().unwrap().rows.end;
    CheckpointBinding {
        key: column.binding_key.clone(),
        options: column.options,
        source: carried.source_history.generation_at(at).unwrap_or(carried.source_history.spans[0].generation),
        history_start: column.since,
        covered: column.since..end,
        phase: if end == held_end && held_end > carried.origin { CheckpointPhase::Forming } else { CheckpointPhase::Closed },
    }
}

pub(super) fn raw(carried: &LiveContinuation, at: usize, columns: Vec<(String, Column)>) -> Checkpoint {
    Checkpoint::with_raw_in(proof(carried, at), columns, &mut volas_core::MemoryBudget::host_default()).unwrap()
}

pub(super) fn admit(_: &Ast, _: Carried<'_>) -> bool { true }

pub(super) fn rebuilt(df: &LiveFrame) -> LiveFrame {
    let inner = df.frame();
    LiveFrame::new(
        DataFrame::new(inner.names().to_vec(), inner.columns().to_vec(), Some((**inner.index()).clone())).unwrap(),
    ).unwrap()
}

pub(super) fn round_trip_role_change(df: &LiveFrame) -> LiveContinuation {
    let carried = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let cols = df.computed_columns();
    let bind = |name: &str| {
        let (_, meta) = cols.iter().find(|(n, _)| n == name).unwrap();
        Ok(((*meta.directive).clone(), meta.reach))
    };
    let back = rebuilt(df).with_continuation(carried.clone(), bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(back.frame().equals(df.frame()));
    assert_eq!(back.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap(), carried);
    carried
}
