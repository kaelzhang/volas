use super::BOUNDARY_ADVANCES;
use volas_core::{Column, DataFrame};

fn check_terminal_replay_cost(text: &str, start: usize) {
    let node = crate::parse(text).unwrap();
    let mut frame = crate::live::LiveFrame::new(DataFrame::new(vec!["close".into(), "p".into()],
        vec![Column::f64((0..800).map(|x| 10. + f64::from(x).sin()).collect()),
             Column::f64(vec![2.; 800])], None).unwrap()).unwrap();
    crate::frame_runtime::PreparedCache::prepare_in(&frame, &node, text, 0, Default::default(), &mut volas_core::MemoryBudget::host_default())
        .unwrap().publish_in(&mut frame, &mut volas_core::MemoryBudget::host_default()).unwrap();

    let slice = frame.slice_rows(start, 700).unwrap();
    let work = BOUNDARY_ADVANCES.replace(0);
    assert_eq!(work, 39 * start, "slice starting at {start}");
    let states = crate::replay::states_at(&slice, text, slice.height()).unwrap().unwrap();
    assert_eq!(BOUNDARY_ADVANCES.get(), 0, "terminal replay starting at {start}");
    let expected = crate::exec_resume::execute_with_states(&frame.frame().slice_data(0, 700).unwrap(), &node, volas_compute::IndicatorOptions::default()).unwrap();
    assert_eq!(states.last.as_deref(), expected.1.as_deref());
    assert_eq!(states.before_last.as_deref(), expected.2.as_deref());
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
