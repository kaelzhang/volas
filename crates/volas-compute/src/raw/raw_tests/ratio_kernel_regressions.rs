use crate::indicators as prod;
use crate::pass::{KernelPass, States};
use crate::raw::indicators::test_support::{budget, col, prop_options, values};
use crate::raw::indicators::{boll_band_pass, bop_value, relative_vigor_pass, stddev_pass, BollLine};
use crate::raw::kernels::sma_pass;

#[test]
fn bop_repairs_overflowing_differences_without_changing_other_rows() {
    let m = f64::MAX;
    let open = [-m, 0.0, 0.0, f64::INFINITY];
    let high = [m, -m, 3.0, 3.0];
    let low = [-m, m, 1.0, 1.0];
    let close = [m, 0.0, 2.0, 2.0];
    let got = values(prod::bop(&col(&open), &col(&high), &col(&low), &col(&close), prop_options(), &mut budget()).unwrap());
    assert_eq!(got[..3], [1.0, 0.0, 1.0]);
    assert_eq!(got[3], f64::NEG_INFINITY);
    assert_eq!(bop_value(open[0], high[0], low[0], close[0]), 1.0);
}

#[test]
fn natr_keeps_the_sign_of_a_subnormal_divisor_with_an_overflowing_range() {
    let edge = 2.0_f64.powi(1023);
    let close = [1.0, -f64::from_bits(1)];
    // The range is 2^1024, and lowering the final close by 2^64 would round it to zero.
    let got = values(prod::natr(&col(&[1.0, edge]), &col(&[1.0, -edge]), &col(&close), 1, prop_options(), &mut budget()).unwrap());
    assert!(got[0].is_nan());
    assert_eq!(got[1], f64::NEG_INFINITY);
}

#[test]
fn bollinger_edges_with_infinite_multipliers_keep_their_ieee_result() {
    let prices = [1.0, 3.0];
    let pc = col(&prices);
    let opt = prop_options();
    assert!(prod::boll_upper(&pc, 2, f64::INFINITY, 0, opt, &mut budget()).is_err());
    assert!(prod::boll_lower(&pc, 2, f64::INFINITY, 0, opt, &mut budget()).is_err());
    let ws = crate::raw::codec_test_support::workspace();
    assert_eq!(crate::pass::ValueSink::run(Some(ws.clone()), |s| Ok(boll_band_pass(&prices, 2, f64::INFINITY, BollLine::Upper, 0, s))).unwrap()[1], f64::INFINITY);
    assert_eq!(crate::pass::ValueSink::run(Some(ws), |s| Ok(boll_band_pass(&prices, 2, f64::INFINITY, BollLine::Lower, 0, s))).unwrap()[1], f64::NEG_INFINITY);
}

#[test]
fn multiplied_standard_deviation_keeps_a_flat_window_at_zero_after_rescaling() {
    let ws = crate::raw::codec_test_support::workspace();
    assert_eq!(crate::pass::ValueSink::run(Some(ws), |s| Ok(stddev_pass(&[f64::MAX; 2], 2, f64::INFINITY, 0, s))).unwrap()[1], 0.0);
}

#[test]
fn squeeze_containment_propagates_nan_widths_with_an_overflowed_atr() {
    let high = [1e308; 3];
    let low = [-1e308; 3];
    let close = [0.0; 3];
    for (bb, kc) in [(f64::NAN, 1.5), (2.0, f64::NAN), (f64::INFINITY, 1.5)] {
        let values = super::ttm_squeeze_on_f64(&high, &low, &close, 2, bb, kc, 0);
        assert!(values[2].is_nan(), "bb={bb}, kc={kc}: {}", values[2]);
    }
    assert_eq!(super::ttm_squeeze_on_f64(&high, &low, &close, 2, 2.0, 1.5, 0)[2], 1.0);
}

#[test]
fn relative_vigor_pass_captures_the_row_before_its_first_ready_row() {
    let pass = KernelPass::run(|states| {
        volas_core::Column::f64(relative_vigor_pass(&[1.0; 4], &[3.0; 4], &[1.0; 4], &[2.0; 4], 1, 0, states))
    })
    .expect("both terminal states must be present on the first ready row");
    assert_eq!(pass.values.get_f64(3), 0.5);
}

#[test]
fn sma_pass_captures_marks_in_the_leading_missing_prefix() {
    let mut data = vec![f64::NAN; 520];
    data.extend([4.0; 40]);
    let pass = KernelPass::run_marked(&[256, 512, 520, 524], |states| {
        volas_core::Column::f64(sma_pass(&data, 5, 17, states))
    })
    .unwrap();
    for end in [256, 512, 520, 524] {
        let mut prefix = States::default();
        sma_pass(&data[..end], 5, 17, &mut prefix);
        assert_eq!(pass.points.at(end), prefix.after.as_deref(), "at {end}");
    }
}
