use std::sync::Arc;
use volas_core::{Column, CombineOp, DataFrame, FoldLayout, History, Reach};
fn reach() -> Reach { Reach { lookback: 0, resume: 0, continuation: 0, history: History::Window } }
#[test]
fn computed_installation_publishes_one_schema_change() {
    let mut frame = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.])], None).unwrap();
    let old = FoldLayout::new(&frame, |_| CombineOp::Sum, Default::default()).unwrap();
    frame.set_computed_column("signal", Column::f64(vec![2.]), Arc::new(()), reach(), std::sync::Arc::from("signal"), Default::default()).unwrap();
    assert!(!old.matches(&frame));
    assert!(frame.is_computed("signal"));
    let installed = FoldLayout::new(&frame, |_| CombineOp::Sum, Default::default()).unwrap();
    frame.set_computed_column("signal", Column::f64(vec![3.]), Arc::new(()), reach(), std::sync::Arc::from("signal"), Default::default()).unwrap();
    assert!(installed.matches(&frame));
    let before = frame.clone();
    assert!(frame.set_computed_column("bad", Column::f64(vec![1., 2.]), Arc::new(()), reach(), std::sync::Arc::from("bad"), Default::default()).is_err());
    assert!(frame.equals(&before));
    assert!(!frame.is_computed("bad"));
    frame.set_computed_column("x", Column::f64(vec![1.]), Arc::new(()), reach(), std::sync::Arc::from("x"), Default::default()).unwrap();
    assert!(!installed.matches(&frame));
}

#[test]
fn installing_a_cache_rejects_inexact_positions_without_changing_the_schema() {
    let limit = 1usize << 53;
    let mut frame = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.])], None)
        .unwrap().with_origin(limit).unwrap();
    assert!(matches!(
        frame.set_computed_column("signal", Column::f64(vec![2.]), Arc::new(()), reach(), std::sync::Arc::from("signal"), Default::default()),
        Err(volas_core::VolasError::Overflow(_))
    ));
    assert_eq!(frame.names(), &["x"]);
}

#[test]
fn marking_an_existing_column_computed_cannot_bypass_position_admission() {
    let limit = 1usize << 53;
    let mut frame = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.])], None)
        .unwrap().with_origin(limit).unwrap();
    assert!(matches!(frame.set_computed("x", Arc::new(()), reach()), Err(volas_core::VolasError::Overflow(_))));
    assert!(!frame.is_computed("x"));
}

#[test]
fn appending_past_the_exact_position_limit_keeps_a_cached_frame_unchanged() {
    let limit = 1usize << 53;
    let rows = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.])], None).unwrap();
    let mut frame = rows.clone().with_origin(limit - 1).unwrap();
    frame.set_computed_column("signal", Column::f64(vec![2.]), Arc::new(()), reach(), std::sync::Arc::from("signal"), Default::default()).unwrap();
    assert!(matches!(frame.append(&rows), Err(volas_core::VolasError::Overflow(_))));
    assert_eq!(frame.height(), 1);
    assert_eq!(frame.column("signal").unwrap().to_f64_vec().unwrap(), [2.]);
}

#[test]
fn rebasing_a_cached_frame_cannot_bypass_position_admission() {
    let mut frame = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.])], None).unwrap();
    frame.set_computed_column("signal", Column::f64(vec![2.]), Arc::new(()), reach(), std::sync::Arc::from("signal"), Default::default()).unwrap();
    assert!(matches!(frame.with_origin(1usize << 53), Err(volas_core::VolasError::Overflow(_))));
}

#[test]
fn a_cached_frame_keeps_its_origin() {
    let mut frame = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.])], None).unwrap();
    frame.set_computed_column("signal", Column::f64(vec![2.]), Arc::new(()), reach(), std::sync::Arc::from("signal"), Default::default()).unwrap();
    assert_eq!(frame.clone().with_origin(frame.origin()).unwrap().origin(), 0);
    assert!(matches!(frame.with_origin(1), Err(volas_core::VolasError::Value(_))));
}
