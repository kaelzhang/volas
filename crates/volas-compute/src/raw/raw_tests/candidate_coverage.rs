use crate::indicators as prod;
use crate::kernels as prod_kern;
use crate::raw::indicators::test_support::{budget, col, prop_options, values};
use crate::raw::indicators as ind;

const NAN: f64 = f64::NAN;

fn same(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (i, (&got, &want)) in got.iter().zip(want).enumerate() {
        assert!(got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()), "row {i}: {got:?} != {want:?}");
    }
}

#[test]
fn keltner_width_keeps_a_subnormal_multiplier_when_both_price_scales_are_extreme() {
    let big = 1.5 * 2f64.powi(1023);
    let close = [1.75 * 2f64.powi(-960); 3];
    let high = [big; 3];
    let low = [-big; 3];
    let mult = f64::from_bits(1);
    // ATR = 1.5·2^1024, EMA = 1.75·2^-960, 2·mult = 2^-1073.
    let expected = (1.5 / 1.75) * 2f64.powi(911);
    let opt = prop_options();
    same(&values(prod::kcw(&col(&close), &col(&high), &col(&low), 1, 1, mult, opt, &mut budget()).unwrap()), &[NAN, expected, expected]);
}

#[test]
fn raw_directional_and_stochastic_entries_match_their_compositions() {
    let high = [2.0, 3.0, 4.0, 5.0];
    let low = [1.0, 2.0, 3.0, 4.0];
    let close = [1.5, 2.5, 3.5, 4.5];
    let chop = 100.0 * 1.5_f64.log10() / 2.0_f64.log10();
    same(&super::chop_f64(&high, &low, &close, 2, 0), &[NAN, NAN, chop, chop]);
    for (plus, value) in [(true, 4.0 / 3.0), (false, 0.0)] {
        same(&super::vortex_f64(&high, &low, &close, 2, plus, 0), &[NAN, NAN, value, value]);
    }
    let close = [1.0, 3.0, 2.0, 4.0, 5.0, 3.0, 2.0];
    let opt = prop_options();
    let cc = col(&close);
    let k = prod::stochrsi_fastk(&cc, 2, 2, opt, &mut budget()).unwrap();
    let expected = values(prod_kern::sma(&k, 2, 0, opt, &mut budget()).unwrap());
    assert!(expected.iter().any(|value| value.is_finite()));
    same(&values(prod::stochrsi_d_sma(&cc, 2, 2, 2, 0, opt, &mut budget()).unwrap()), &expected);
}

#[test]
fn zero_period_has_no_mean_even_when_an_emv_term_cannot_fit() {
    let high = [0.0, 1e308];
    let low = [0.0, 0.0];
    let volume = [1e8; 2];
    let opt = prop_options();
    same(&values(prod::emv(&col(&high), &col(&low), &col(&volume), 1, 0, opt, &mut budget()).unwrap()), &[NAN, f64::INFINITY]);
    assert!(prod::emv(&col(&high), &col(&low), &col(&volume), 0, 0, opt, &mut budget()).is_err());
}

#[test]
fn tsi_warmup_has_no_state_when_a_difference_overflows_before_the_seed() {
    let close = [-1e308, 1e308];
    same(&values(prod::tsi(&col(&close), 2, 2, prop_options(), &mut budget()).unwrap()), &[NAN, NAN]);
    let kernel = crate::IndicatorKernel::Tsi { long: 2, short: 2 };
    let st = crate::raw::codec_test_support::capture_words(kernel.clone(), &[&close], 0).unwrap();
    let (tail, _) = crate::raw::codec_test_support::resume_batch(kernel, &[&[-1e308, 1e308, 0.0]], 0, 2, &st).unwrap();
    assert!(tail[0].is_nan());
}

#[test]
fn stochastic_momentum_rejects_zero_periods_and_keeps_a_wide_short_history_missing() {
    let high = [1e308; 3];
    let low = [-1e308; 3];
    let close = [0.5e308; 3];
    for (k, d, signal) in [(0, 1, None), (1, 0, None), (1, 1, Some(0))] {
        assert!(crate::IndicatorCodec::new(
            crate::IndicatorKernel::StochasticMomentum { period: k, smoothing: d, signal },
            crate::IndicatorOptions::default(),
        ).is_err());
    }
    for (d, signal) in [(4, None), (1, Some(4))] {
        let kernel = crate::IndicatorKernel::StochasticMomentum { period: 1, smoothing: d, signal };
        let values = crate::raw::codec_test_support::column_values(kernel, &[&high, &low, &close], 0).unwrap();
        same(&values, &[NAN; 3]);
    }
}

#[test]
fn supertrend_requires_full_destination_words_even_with_valid_source_state() {
    use crate::raw::codec_test_support::{capture_words, workspace};
    use crate::{IndicatorCodec, IndicatorKernel};
    use crate::{Clock, IndicatorOptions};
    let high = [2.0, 3.0, 4.0];
    let low = [1.0, 2.0, 3.0];
    let close = [1.5, 2.5, 3.5];
    let kernel = IndicatorKernel::Volatility(ind::VolatilityCodec::supertrend(1, 3.0, false));
    let codec = IndicatorCodec::new(kernel.clone(), IndicatorOptions::default()).unwrap();
    let ws = workspace();
    let state = capture_words(kernel, &[&high[..2], &low[..2], &close[..2]], 0).unwrap();
    let mut next = [42.0; 4];
    assert!(codec.advance_scalar_words(&state, &mut next, 2, &[Some(high[2]), Some(low[2]), Some(close[2])].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &ws).is_err());
    same(&next, &[42.0; 4]);
}

#[test]
fn bounded_sar_resuming_at_the_end_preserves_state_and_output() {
    use crate::raw::codec_test_support::{capture_words, resume_batch};
    use crate::IndicatorKernel;
    let high = [2.0, 3.0, 4.0];
    let low = [1.0, 2.0, 3.0];
    let kernel = IndicatorKernel::Sar { acceleration: 0.02, maximum: 0.2 };
    let state = capture_words(kernel.clone(), &[&high, &low], 0).unwrap();
    let (tail, resumed) = resume_batch(kernel, &[&high, &low], 0, high.len(), &state).unwrap();
    same(&resumed, &state);
    assert!(tail.is_empty());
}

#[test]
fn keltner_width_defers_overflow_of_twice_the_multiplier_until_projection() {
    let opt = prop_options();
    let mult = 2f64.powi(1023);
    let finite = [1.0; 2];
    same(&values(prod::kcw(&col(&finite), &col(&finite), &col(&[0.75; 2]), 1, 1, mult, opt, &mut budget()).unwrap()), &[NAN, mult / 2.0]);
    same(&[ind::kcw_value(1.0, 0.25, mult)], &[mult / 2.0]);

    let tiny = 1.75 * 2f64.powi(-960);
    let big = 1.5 * 2f64.powi(1023);
    for close in [tiny, -tiny] {
        let got = values(prod::kcw(&col(&[close; 2]), &col(&[big; 2]), &col(&[-big; 2]), 1, 1, mult, opt, &mut budget()).unwrap());
        same(&got, &[NAN, f64::INFINITY.copysign(close)]);
    }
}

#[test]
fn period_one_tsi_resumes_by_the_sign_of_each_change() {
    use crate::raw::codec_test_support::{capture_words, resume_batch, resume_one};
    use crate::IndicatorKernel;
    let kernel = IndicatorKernel::Tsi { long: 1, short: 1 };
    for prior in [2.0, 2f64.powi(600)] {
        let close = [1.0, prior, 1.0, 1.0, 3.0, 2.0];
        let expected = [NAN, 100.0, -100.0, NAN, 100.0, -100.0];
        same(&values(prod::tsi(&col(&close), 1, 1, prop_options(), &mut budget()).unwrap()), &expected);

        let initial = capture_words(kernel.clone(), &[&close[..2]], 0).unwrap();
        let expected_state = capture_words(kernel.clone(), &[&close], 0).unwrap();
        let (bulk, state) = resume_batch(kernel.clone(), &[&close], 0, 2, &initial).unwrap();
        same(&bulk, &expected[2..]);
        same(&state, &expected_state);

        let mut state = initial;
        for (row, want) in expected.into_iter().enumerate().skip(2) {
            let (got, next) = resume_one(kernel.clone(), &[&close], 0, row, &state).unwrap();
            same(&[got], &[want]);
            state = next;
        }
        same(&state, &expected_state);
    }
}

#[test]
fn raw_squeeze_on_compares_half_widths_only_after_true_range_warmup() {
    let [high, low, close] = [[4.0; 4], [0.0; 4], [2.0; 4]];
    // Constant closes give Bollinger width zero. The Keltner width is four
    // times its multiplier, and an equal width does not strictly contain it.
    for (mult, expected) in [(1.0, 1.0), (0.0, 0.0)] {
        let expected = [NAN, NAN, expected, expected];
        same(&super::ttm_squeeze_on_f64(&high, &low, &close, 2, 2.0, mult, 0), &expected);
    }
}
