use super::BOUNDARY_ADVANCES;
use volas_core::{Column, DataFrame};

fn check_terminal_replay_cost(text: &str, start: usize) {
    let node = crate::parse(text).unwrap();
    let mut frame = DataFrame::new(vec!["close".into(), "p".into()],
        vec![Column::f64((0..800).map(|x| 10. + f64::from(x).sin()).collect()),
             Column::f64(vec![2.; 800])], None).unwrap();
    let (values, state, before, _) = crate::exec::execute_for_cache(&frame, &node, volas_core::IndicatorOptions::default()).unwrap();
    frame.set_column(text, values).unwrap();
    frame.set_computed(text, std::sync::Arc::new((*node).clone()), crate::lookback::reach(&node)).unwrap();
    let tail = Column::f64(Vec::new());
    frame.publish_computed(text, volas_core::dataframe::CachePublication::Rows {
        from: frame.height(), tail: &tail, continues: false,
        states: volas_core::dataframe::CacheStates::Words([state, before].map(|words| words.map(|words| words.to_vec()))), anchors: Vec::new(), pending: None,
    }).unwrap();

    let slice = frame.rows(start, 700, &crate::Replayer).unwrap();
    let work = BOUNDARY_ADVANCES.replace(0);
    assert_eq!(work, 39 * start, "slice starting at {start}");
    let states = crate::replay::states_at(&slice, text, slice.height()).unwrap().unwrap();
    assert_eq!(BOUNDARY_ADVANCES.get(), 0, "terminal replay starting at {start}");
    let expected = crate::exec::execute_with_states(&frame.slice_data(0, 700).unwrap(), &node, volas_core::IndicatorOptions::default()).unwrap();
    assert_eq!(Some(states.0.as_slice()), expected.1.as_deref());
    assert_eq!(states.1.as_deref(), expected.2.as_deref());
}

#[test]
fn recovering_mavp_terminal_states_from_the_start_does_not_advance_the_boundary_bank() {
    check_terminal_replay_cost("mavp:2,40,1@close,p", 0);
}

#[test]
fn recovering_mavp_terminal_states_from_a_checkpoint_does_not_advance_the_boundary_bank() {
    check_terminal_replay_cost("mavp:2,40,1@close,p", 550);
}

#[test]
fn recovering_nested_mavp_terminal_states_only_advances_selected_periods() {
    check_terminal_replay_cost("ema:3@(mavp:2,40,1@close,p)", 550);
}
