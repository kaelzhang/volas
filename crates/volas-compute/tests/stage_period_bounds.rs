use volas_compute::pass::States;
use volas_compute::raw::indicators::{self as ind, MaStage};

const CLOSE: [f64; 10] = [1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0, 2.0];
const PERIOD: usize = 256;

#[test]
fn stochrsi_state_storage_is_bounded_by_its_rows() {
    for matype in [0, 1, 2, 3, 4, 5, 6, 8] {
        let state = ind::stochrsi_final_state(&CLOSE, 5, 5, true, PERIOD, matype, 0);
        assert!(
            state.is_none(),
            "matype {matype}: {} allocated words",
            state.unwrap().capacity()
        );
    }
}

#[test]
fn an_unmet_recursive_average_does_not_publish_a_period_sized_state() {
    for matype in [1, 3, 4, 6, 8] {
        let stage = MaStage::new(PERIOD, matype).unwrap();
        let mut states = States {
            marks: vec![5],
            ..States::default()
        };
        let values = stage.pass(&CLOSE, 0, &mut states).unwrap();
        assert_eq!(values.len(), CLOSE.len());
        assert!(values.iter().all(|x| x.is_nan()));
        assert!(
            states.after.is_none(),
            "matype {matype}: {} allocated words",
            states.after.unwrap().capacity()
        );
        assert!(states.before.is_none() && states.points.at(5).is_none());
    }
}

#[test]
fn a_recursive_average_capture_does_not_allocate_beyond_its_rows() {
    assert!(ind::ma_state(&CLOSE, PERIOD, 1, 0).is_none());
}

#[test]
fn stochastic_capture_does_not_allocate_an_unmet_recursive_seed() {
    for stages in [&[(PERIOD, 1)][..], &[(3, 0), (PERIOD, 1)][..]] {
        assert!(
            ind::stoch_state(&CLOSE, &CLOSE, &CLOSE, 5, stages, 0).is_none(),
            "{stages:?}"
        );
    }
}

#[test]
fn smi_capture_does_not_allocate_an_unmet_recursive_seed() {
    for (d, signal) in [(PERIOD, None), (3, Some(PERIOD))] {
        assert!(
            ind::stoch_momentum_final_state(&CLOSE, &CLOSE, &CLOSE, 5, d, signal).is_none(),
            "{d}, {signal:?}"
        );
    }
}
