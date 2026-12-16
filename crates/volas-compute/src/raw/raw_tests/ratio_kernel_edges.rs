use crate::indicators as prod;
use crate::raw::indicators::test_support::{budget, col, prop_options, values};
use crate::raw::indicators::{boll_band_pass, bop_value, relative_vigor_pass, BollLine};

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
    assert_eq!(boll_band_pass(&prices, 2, f64::INFINITY, BollLine::Upper, &ws).unwrap()[1], f64::INFINITY);
    assert_eq!(boll_band_pass(&prices, 2, f64::INFINITY, BollLine::Lower, &ws).unwrap()[1], f64::NEG_INFINITY);
}

#[test]
fn squeeze_containment_propagates_nan_widths_with_an_overflowed_atr() {
    let high = [1e308; 3];
    let low = [-1e308; 3];
    let close = [0.0; 3];
    for (bb, kc) in [(f64::NAN, 1.5), (2.0, f64::NAN), (f64::INFINITY, 1.5)] {
        let values = super::ttm_squeeze_on_f64(&high, &low, &close, 2, bb, kc);
        assert!(values[2].is_nan(), "bb={bb}, kc={kc}: {}", values[2]);
    }
    assert_eq!(super::ttm_squeeze_on_f64(&high, &low, &close, 2, 2.0, 1.5)[2], 1.0);
}

#[test]
fn relative_vigor_pass_captures_the_row_before_its_first_ready_row() {
    let ws = crate::raw::codec_test_support::workspace();
    let got = relative_vigor_pass(&[1.0; 4], &[3.0; 4], &[1.0; 4], &[2.0; 4], 1, &ws).unwrap();
    assert_eq!(got[3], 0.5);
}

#[test]
fn sma_pass_captures_marks_in_the_leading_missing_prefix() {
    use crate::raw::codec_test_support::{capture_words_with, workspace};
    use crate::raw::indicators::MaStage;
    use crate::{IndicatorCodec, IndicatorKernel};
    let mut data = vec![f64::NAN; 520];
    data.extend([4.0; 40]);
    let dc = col(&data);
    let ws = workspace();
    let opt = prop_options();
    let kernel = IndicatorKernel::MovingAverage(MaStage::new(5, 0).unwrap());
    let codec = IndicatorCodec::new(kernel.clone(), opt).unwrap();
    let pass = codec.capture_pass(&[&dc], 17, 0..data.len(), &[256, 512, 520, 524], &ws).unwrap();
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for end in [256, 512, 520, 524] {
        let prefix = capture_words_with(kernel.clone(), opt, &[&data[..end]], 17).unwrap();
        assert_eq!(bits(pass.points.at(17 + end).unwrap()), bits(&prefix), "at {end}");
    }
}

#[test]
fn multiplied_standard_deviation_keeps_a_flat_window_at_zero_after_rescaling() {
    let prices = col(&[f64::MAX; 2]);
    let options = prop_options();
    let output = prod::stddev(&prices, 2, f64::MAX, 0, options, &mut budget()).unwrap();
    assert_eq!(output.get_f64(1), 0.0);
    assert!(matches!(
        prod::stddev(&prices, 2, f64::INFINITY, 0, options, &mut budget()),
        Err(volas_core::VolasError::Value(message)) if message == "invalid standard deviation multiplier"
    ));
}
