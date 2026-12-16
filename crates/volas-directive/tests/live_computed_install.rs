#[path = "support/checkpoints.rs"]
mod checkpoints;

use std::sync::Arc;

use checkpoints::with_origin;
use volas_core::{Column, DataFrame, VolasError};
use volas_directive::live::{CachePublication, History, LiveFrame, Reach, WindowState};
use volas_directive::{parse, Ast};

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

fn install_col(frame: &mut LiveFrame, name: &str, values: Column) -> volas_core::Result<()> {
    let source_binding = (frame.height() > 0)
        .then(|| {
            frame.checkpoint_binding(
                Arc::from(name),
                Default::default(),
                frame.origin(),
                frame.origin() + frame.height(),
            )
        })
        .transpose()?;
    frame.publish_computed_in(
        name,
        CachePublication::Install {
            values,
            directive: dummy_ast(),
            reach: reach(),
            states: [None, None],
            anchors: Vec::new(),
            options: Default::default(),
            binding_key: Arc::from(name),
            source_binding,
        },
     &mut volas_core::MemoryBudget::host_default())
}

#[test]
fn computed_installation_publishes_one_schema_change() {
    let mut frame = LiveFrame::new(
        DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.])], None).unwrap(),
    )
    .unwrap();
    let old_names = frame.frame().names_owner().clone();
    install_col(&mut frame, "signal", Column::f64(vec![2.])).unwrap();
    assert!(old_names.identity() != frame.frame().names_owner().identity());
    assert!(frame.is_computed("signal"));

    let installed_names = frame.frame().names_owner().clone();
    install_col(&mut frame, "signal", Column::f64(vec![3.])).unwrap();
    assert!(installed_names.identity() == frame.frame().names_owner().identity());

    let before = frame.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(install_col(&mut frame, "bad", Column::f64(vec![1., 2.])).is_err());
    assert!(frame.frame().equals(before.frame()));
    assert!(!frame.is_computed("bad"));

    checkpoints::publish_fixture(&mut frame, "x", dummy_ast(), reach()).unwrap();
    assert!(installed_names.identity() != frame.frame().names_owner().identity());
}

#[test]
fn installing_a_cache_rejects_inexact_positions_without_changing_the_schema() {
    let limit = 1usize << 53;
    let mut frame = with_origin(
        DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.])], None).unwrap(),
        limit,
    );
    assert!(matches!(
        install_col(&mut frame, "signal", Column::f64(vec![2.])),
        Err(VolasError::Overflow(_))
    ));
    assert_eq!(frame.frame().names(), &["x"]);
}

#[test]
fn marking_an_existing_column_computed_cannot_bypass_position_admission() {
    let limit = 1usize << 53;
    let mut frame = with_origin(
        DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.])], None).unwrap(),
        limit,
    );
    assert!(matches!(
        checkpoints::publish_fixture(&mut frame, "x", dummy_ast(), reach()),
        Err(VolasError::Overflow(_))
    ));
    assert!(!frame.is_computed("x"));
}

#[test]
fn appending_past_the_exact_position_limit_keeps_a_cached_frame_unchanged() {
    let limit = 1usize << 53;
    let rows = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.])], None).unwrap();
    let mut frame = with_origin(rows.clone(), limit - 1);
    install_col(&mut frame, "signal", Column::f64(vec![2.])).unwrap();
    assert!(matches!(
        frame.append_rows(&rows, &mut volas_core::MemoryBudget::host_default()),
        Err(VolasError::Overflow(_))
    ));
    assert_eq!(frame.height(), 1);
    assert_eq!(
        frame
            .frame()
            .column("signal")
            .unwrap()
            .to_f64_vec()
            .unwrap(),
        [2.]
    );
}

#[test]
fn rebasing_a_cached_frame_cannot_bypass_position_admission() {
    let mut frame = LiveFrame::new(
        DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.])], None).unwrap(),
    )
    .unwrap();
    install_col(&mut frame, "signal", Column::f64(vec![2.])).unwrap();
    let mut snapshot = frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    snapshot.origin = 1usize << 53;
    snapshot.source_history.spans[0].rows = (1usize << 53)..(1usize << 53) + 1;
    assert!(matches!(
        WindowState::admit_origin(1usize << 53, 1, true),
        Err(VolasError::Overflow(_))
    ));
    let rebased = LiveFrame::new(frame.frame().clone())
        .unwrap()
        .with_continuation(snapshot, |_| Ok((dummy_ast(), reach())), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default());
    assert!(matches!(
        rebased,
        Err(VolasError::Value(ref m)) if m.contains("1 rows at position 9007199254740992")
    ));
}

#[test]
fn a_cached_frame_keeps_its_origin() {
    let mut frame = LiveFrame::new(
        DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.])], None).unwrap(),
    )
    .unwrap();
    install_col(&mut frame, "signal", Column::f64(vec![2.])).unwrap();
    assert_eq!(frame.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap().origin(), 0);
    let mut snapshot = frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    snapshot.origin = 1;
    snapshot.source_history.spans[0].rows = 1..2;
    let rebased = frame.with_continuation(snapshot, |_| Ok((dummy_ast(), reach())), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default());
    assert!(matches!(rebased, Err(VolasError::Value(_))));
}
