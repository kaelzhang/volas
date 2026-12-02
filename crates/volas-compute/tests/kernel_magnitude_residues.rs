use volas_compute::raw::indicators::{
    adosc_final_state, adosc_resume, kdj_resume, stoch_momentum, stoch_momentum_final_state,
    stoch_momentum_resume, KdjLine,
};

#[test]
fn adosc_cannot_capture_state_for_a_zero_period() {
    let prices = [1.0, 2.0, 3.0, 4.0];
    let volume = [1.0; 4];
    for (fast, slow) in [(0, 3), (2, 0)] {
        assert!(adosc_final_state(&prices, &prices, &prices, &volume, fast, slow).is_none());
    }
}

#[test]
fn adosc_cannot_append_rows_for_a_zero_period() {
    let prices = [1.0, 2.0, 3.0, 4.0];
    let volume = [1.0; 4];
    let state = adosc_final_state(&prices[..2], &prices[..2], &prices[..2], &volume[..2], 2, 3)
        .unwrap();
    for (fast, slow) in [(0, 3), (2, 0)] {
        let mut out = Vec::new();
        assert!(adosc_resume(&prices, &prices, &prices, &volume, fast, slow, 2, &state, &mut out).is_none());
        assert!(out.is_empty());
    }
}

#[test]
fn kdj_cannot_append_rows_for_a_zero_period() {
    let high = [2.0, 3.0, 4.0, 5.0];
    let low = [0.0, 1.0, 2.0, 3.0];
    let close = [1.0, 2.0, 3.0, 4.0];
    for (k, d) in [(0, 3), (3, 0)] {
        let mut out = Vec::new();
        assert!(kdj_resume(&high, &low, &close, 2, k, d, KdjLine::D, 2, &[50.0; 2], &mut out).is_none());
        assert!(out.is_empty());
    }
}

#[test]
fn raw_stochastic_momentum_resume_respects_missing_extrema() {
    let high = [4.0, f64::NAN, 6.0, 7.0, 8.0];
    let low = [0.0, 1.0, 2.0, 3.0, 4.0];
    let close = [3.0, 3.0, 5.0, 6.0, 7.0];
    let from = 2;
    let state =
        stoch_momentum_final_state(&high[..from], &low[..from], &close[..from], 2, 1, None).unwrap();
    let mut tail = Vec::new();
    stoch_momentum_resume(&high, &low, &close, 2, 1, None, from, &state, &mut tail).unwrap();
    let expected = stoch_momentum(&high, &low, &close, 2, 1);
    assert!(expected[from].is_nan());
    for (&actual, &expected) in tail.iter().zip(&expected[from..]) {
        assert!(actual.to_bits() == expected.to_bits() || (actual.is_nan() && expected.is_nan()),
            "resumed {actual}, batch {expected}");
    }
}
