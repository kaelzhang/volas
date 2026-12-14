//! Fold admission contracts for computed columns and retained history on LiveFrame.

use std::sync::Arc;

use volas_core::{CellWrite, Column, DataFrame, Index, IndexKind, MemoryBudget, Tz};
use volas_directive::live::{
    GenerationSpan, History, LiveContinuation, LiveFrame, Reach, SourceGeneration, SourceHistory,
    WindowState,
};
use volas_directive::{parse, Ast};
use volas_time::{Agg, AggSpec, Cumulator, TimeFrame};

fn reach() -> Reach {
    Reach {
        lookback: 0,
        resume: 0,
        continuation: 0,
        history: History::Window,
    }
}

fn dummy_ast() -> Ast {
    (*parse("x").unwrap()).clone()
}

fn projected_frame_with_lead() -> LiveFrame {
    let plain = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![3.])], None).unwrap();
    let history = LiveContinuation {
        source_history: SourceHistory {
            spans: vec![GenerationSpan {
                rows: 1..3,
                generation: SourceGeneration::from_words([0, 0, 1]).unwrap(),
            }],
        },
        origin: 2,
        stale_by_write: false,
        lead_rows: 1,
        lead: vec![("x".into(), Column::f64(vec![2.]))],
        computed: vec![],
    };
    LiveFrame::new(plain)
        .unwrap()
        .with_continuation(history, |_| unreachable!(), |_, _| unreachable!())
        .unwrap()
}

#[test]
fn dropping_a_computed_cell_retires_its_previous_fold_layout() {
    let mut target = LiveFrame::new(
        DataFrame::new(
            vec!["x".into(), "cache".into()],
            vec![Column::f64(vec![1.]), Column::f64(vec![2.])],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    role_fixtures::publish_fixture(&mut target, "cache", dummy_ast(), reach()).unwrap();
    let names_before = Arc::clone(target.frame().names_arc());
    assert_eq!(target.data_frame().unwrap().names(), &["x"]);
    let both = DataFrame::new(
        vec!["x".into(), "cache".into()],
        vec![Column::f64(vec![1.]), Column::f64(vec![2.])],
        None,
    )
    .unwrap();
    assert!(target.check_data_rows(&both).is_err());

    target
        .apply_cell_writes(
            vec![CellWrite {
                col: 1,
                rows: vec![0],
                values: Column::f64(vec![3.]),
            }],
            &mut MemoryBudget::host_default(),
        )
        .unwrap();

    assert!(!target.is_computed("cache"));
    assert!(!Arc::ptr_eq(&names_before, target.frame().names_arc()));
    assert_eq!(target.data_frame().unwrap().names(), &["x", "cache"]);
    target.check_data_rows(&both).unwrap();
    assert_eq!(target.frame().columns()[1].get_f64(0), 3.);
}

#[test]
fn incoming_computed_values_become_complete_admitted_data() {
    let source_idx = Index::new(None, IndexKind::Datetime(vec![0, 1].into(), Tz::Utc)).unwrap();
    let mut source = LiveFrame::new(
        DataFrame::new(
            vec!["x".into(), "y".into()],
            vec![Column::f64(vec![2., 3.]), Column::f64(vec![5., 7.])],
            Some(source_idx),
        )
        .unwrap(),
    )
    .unwrap();
    role_fixtures::publish_fixture(&mut source, "y", dummy_ast(), reach()).unwrap();

    let target_idx = Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap();
    let mut target = LiveFrame::new(
        DataFrame::new(
            vec!["x".into(), "y".into()],
            vec![Column::f64(vec![0.]), Column::f64(vec![0.])],
            Some(target_idx),
        )
        .unwrap(),
    )
    .unwrap();

    let folded = Cumulator::from_frame(source.frame(), TimeFrame::Min5, AggSpec::new(Agg::Sum, []))
        .unwrap()
        .into_frame(&mut MemoryBudget::host_default())
        .unwrap();
    target.append_folded(&folded, true, &mut volas_core::MemoryBudget::host_default()).unwrap();

    assert!(source.is_computed("y"));
    assert!(!target.is_computed("y"));
    assert_eq!(target.frame().columns()[0].get_f64(0), 5.);
    assert_eq!(target.frame().columns()[1].get_f64(0), 12.);
}

#[test]
fn projected_writes_admit_their_own_retained_history() {
    let mut before = projected_frame_with_lead();
    assert!(before.lead_rows() > 0);
    let mut current = before.try_clone(&mut MemoryBudget::host_default()).unwrap();

    let folded = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![7.])], None).unwrap();
    current.append_folded(&folded, true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(current.frame().columns()[0].get_f64(0), 7.);
    assert_eq!(current.lead_rows(), 1);

    let rows = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![4.])], None).unwrap();
    before.append_folded(&rows, false, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(before.height(), 2);

    let next = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![4.])],
        Some(Index::new(None, IndexKind::Range { start: 4, len: 1 }).unwrap()),
    )
    .unwrap();
    before.append_folded(&next, false, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(before.height(), 3);
}

#[test]
fn restoring_different_computed_roles_retires_fold_proofs() {
    let plain = DataFrame::new(
        vec!["x".into(), "y".into()],
        vec![Column::f64(vec![2.]), Column::f64(vec![5.])],
        None,
    )
    .unwrap();
    let restore = |name: &str| {
        let mut cached = LiveFrame::new(plain.clone()).unwrap();
        role_fixtures::publish_fixture(&mut cached, name, dummy_ast(), reach()).unwrap();
        LiveFrame::new(plain.clone())
            .unwrap()
            .with_continuation(
                cached.continuation().unwrap(),
                |_| Ok((dummy_ast(), reach())),
                |_, _| true,
            )
            .unwrap()
    };
    let left = restore("y");
    let mut right = restore("x");

    assert!(!Arc::ptr_eq(
        left.frame().names_arc(),
        right.frame().names_arc()
    ));

    let rows = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![3.])], None).unwrap();
    left.check_data_rows(&rows).unwrap();
    assert!(right.append_folded(&rows, true, &mut volas_core::MemoryBudget::host_default()).is_err());
    assert_eq!(right.frame().column("x").unwrap().get_f64(0), 2.);
    assert!(right.is_computed("x"));
}

#[test]
fn append_folded_compacts_dropped_prefix_when_tail_reuses_label() {
    let base_idx = Index::new(None, IndexKind::Int64(vec![10, 20, 30].into())).unwrap();
    let base = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0])],
        Some(base_idx),
    )
    .unwrap();
    let mut live = LiveFrame::with_window(base, WindowState::new(2, 0).unwrap()).unwrap();
    let incoming_idx = Index::new(None, IndexKind::Int64(vec![30, 10].into())).unwrap();
    let incoming = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![3.5, 4.0])],
        Some(incoming_idx),
    )
    .unwrap();
    live.append_folded(&incoming, true, &mut volas_core::MemoryBudget::host_default()).unwrap();

    assert_eq!(live.origin(), 1);
    assert_eq!(live.height(), 3);
    assert_eq!(
        live.frame().index().kind(),
        &IndexKind::Int64(vec![20, 30, 10].into())
    );
    assert_eq!(live.frame().column("close").unwrap().as_f64().unwrap(), &[2.0, 3.5, 4.0]);
}

#[path = "support/checkpoints.rs"]
mod role_fixtures;
