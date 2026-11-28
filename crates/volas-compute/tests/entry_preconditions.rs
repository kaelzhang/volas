//! The public kernels at inputs outside their domain — a zero period, limits out of
//! order, a state of another shape, inputs of unequal length: a column of missing
//! values or a declined step, never a panic or an invented value.

use volas_compute::missing::{CompleteRows, Input};
use volas_compute::raw::indicators as ind;
use volas_compute::raw::kernels;

fn bars(n: usize) -> [Vec<f64>; 4] {
    let wave = |i: usize, k: usize| 100.0 + 9.0 * ((i * (k + 3)) as f64 * 0.37).sin() + (i % 7) as f64;
    let close: Vec<f64> = (0..n).map(|i| wave(i, 0)).collect();
    let high = close.iter().map(|c| c + 2.0).collect();
    let low = close.iter().map(|c| c - 2.0).collect();
    let volume = (0..n).map(|i| 500.0 + wave(i, 1)).collect();
    [high, low, close, volume]
}

fn all_missing(values: &[f64], rows: usize) -> bool {
    values.len() == rows && values.iter().all(|x| x.is_nan())
}

#[test]
fn a_zero_period_is_a_column_of_missing_values() {
    let [h, l, c, v] = bars(40);
    for direction in [false, true] {
        assert!(all_missing(&ind::supertrend(&h, &l, &c, 0, 3.0, direction), 40), "supertrend");
    }
    for (fast, slow) in [(0, 10), (3, 0), (0, 0)] {
        assert!(all_missing(&ind::adosc(&h, &l, &c, &v, fast, slow), 40), "adosc:{fast},{slow}");
    }
    assert!(all_missing(&kernels::ewma_with_init(&c, 0, 50.0), 40), "ewma_with_init");
    for (k, d, signal) in [(5, 0, None), (0, 3, None), (5, 3, Some(0)), (0, 0, Some(0))] {
        assert!(all_missing(&ind::stoch_momentum_pass(&h, &l, &c, k, d, signal, &mut ()), 40), "stoch_momentum:{k},{d},{signal:?}");
    }
    assert!(all_missing(&ind::stoch_momentum(&h, &l, &c, 5, 0), 40));
    assert!(all_missing(&ind::stoch_momentum_signal(&h, &l, &c, 5, 3, 0), 40));
}

#[test]
fn mavp_limits_out_of_order_select_no_period() {
    assert_eq!(ind::mavp_period(5.0, 10, 2), None);
    assert_eq!(ind::mavp_period(5.0, 2, 10), Some(5));
    assert_eq!(ind::mavp_period(50.0, 2, 10), Some(10));
    assert_eq!(ind::mavp_period(f64::NAN, 2, 10), None);
    // limits past the int64 range clamp like any other
    assert_eq!(ind::mavp_period(5.0, 1, usize::MAX), Some(5));
    assert_eq!(ind::mavp_period(1e300, 1, usize::MAX), Some(i64::MAX as usize));
}

#[test]
fn a_step_declines_a_state_of_another_shape_at_every_row() {
    let [h, l, c, v] = bars(40);
    for row in [0, 1, 20] {
        for len in [0, 1, 3, 40] {
            let state = vec![0.0; len];
            let mut right = ind::mfi_state(&h[..1], &l[..1], &c[..1], &v[..1], 5, 0).unwrap();
            if len != right.len() {
                assert_eq!(ind::mfi_step(&h, &l, &c, &v, 5, row, &state, &mut right), None, "mfi row {row} state {len}");
            }
            let mut right = ind::beta_state(&c[..1], &h[..1], 5, 0).unwrap();
            if len != right.len() {
                assert_eq!(ind::beta_step(&c, &h, 5, row, &state, &mut right), None, "beta row {row} state {len}");
            }
        }
    }
}

#[test]
fn inputs_of_unequal_length_line_up_their_common_rows() {
    let (long, short) = ([1.0, f64::NAN, 3.0, 4.0], [1.0, 2.0]);
    for inputs in [[Input::new(&long), Input::new(&short)], [Input::new(&short), Input::new(&long)]] {
        // the rows every input has: row 1 is missing in one of them
        let rows = CompleteRows::of(&inputs);
        assert_eq!(rows.before(4), 1, "{rows:?}");
        assert_eq!(rows.gather(&short).as_ref(), &[1.0]);
    }
}

#[test]
fn a_hilbert_resume_declines_a_state_outside_the_cycle_range() {
    let price: Vec<f64> = (0..200).map(|i| 100.0 + 9.0 * (i as f64 * 0.3).sin() + (i % 5) as f64).collect();
    let state = ind::ht_dcphase_state(&price[..150]).unwrap();
    let mut out = Vec::new();
    assert!(ind::ht_dcphase_resume(&price, 150, &state, &mut out).is_some());
    // the two cycle-period words, past the 50 bars the transform ever measures
    // (the core state's words 45 and 46: the period and its smoothing)
    assert!((6.0..=50.0).contains(&state[45]) && (6.0..=50.0).contains(&state[46]), "{:?}", &state[45..47]);
    for bad in [51.0, 1e6, f64::INFINITY] {
        for word in [45, 46] {
            let mut broken = state.clone();
            broken[word] = bad;
            let mut out = Vec::new();
            assert!(ind::ht_dcphase_resume(&price, 150, &broken, &mut out).is_none(), "word {word} = {bad}");
            assert!(ind::ht_sine_resume(&price, false, 150, &broken, &mut Vec::new()).is_none());
            assert!(ind::ht_trendline_resume(&price, 150, &broken, &mut Vec::new()).is_none());
            assert!(ind::ht_dcperiod_resume(&price, 150, &broken, &mut Vec::new()).is_none());
        }
    }
    // a period a non-finite price left undefined is a state the transform writes itself
    for word in [45, 46] {
        let mut undefined = state.clone();
        undefined[word] = f64::NAN;
        assert!(ind::ht_dcphase_resume(&price, 150, &undefined, &mut Vec::new()).is_some(), "word {word}");
    }
}
