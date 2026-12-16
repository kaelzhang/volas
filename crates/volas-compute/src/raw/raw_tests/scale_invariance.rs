use crate::indicators as prod;
use crate::raw::indicators::test_support::{budget, col, prop_options, values};

#[test]
fn wilder_decay_does_not_freeze_at_two_subnormal_units() {
    let base = f64::MIN_POSITIVE;
    let mut high = [base; 30];
    let low = [base; 30];
    high[1] = f64::from_bits(base.to_bits() + 50);
    // The seed is 10 ulps. After 24 decays, 10 * (4/5)^24 < 0.5 ulp.
    let lc = col(&low);
    assert_eq!(values(prod::atr(&col(&high), &lc, &lc, 5, prop_options(), &mut budget()).unwrap())[29].to_bits(), 0);
}

#[test]
fn underflowing_wilder_seed_is_multiplied_before_rounding() {
    let base = f64::MIN_POSITIVE;
    let close = [base; 6];
    let mut high = close;
    high[1] = f64::from_bits(base.to_bits() + 2);
    // 2 ulps divided by 5 rounds to zero until the multiplier is applied.
    let width = (2.0_f64.powi(-573) / 5.0 * 1e300) * 2.0_f64.powi(-500);
    let cc = col(&close);
    assert_eq!(values(prod::keltner_band(&cc, &col(&high), &cc, 5, 5, 1e300, true, prop_options(), &mut budget()).unwrap())[5], width);
}

#[test]
fn supertrend_reverses_after_the_subnormal_band_decays() {
    let base = f64::MIN_POSITIVE;
    let mut close = [base; 31];
    close[30] = f64::from_bits(base.to_bits() + 3);
    let mut high = close;
    high[1] = f64::from_bits(base.to_bits() + 50);
    let cc = col(&close);
    assert_eq!(values(prod::supertrend(&col(&high), &cc, &cc, 5, 3.0, true, prop_options(), &mut budget()).unwrap())[30], 1.0);
}

#[test]
fn period_one_keeps_a_tiny_range_for_the_keltner_multiplier() {
    let close = [f64::MIN_POSITIVE; 2];
    let high = [close[0], f64::from_bits(close[1].to_bits() + 1)];
    let expected = f64::from_bits(1) * 1e300;
    let cc = col(&close);
    assert_eq!(values(prod::keltner_band(&cc, &col(&high), &cc, 1, 1, 1e300, true, prop_options(), &mut budget()).unwrap())[1], expected);
}

#[test]
fn gain_and_loss_return_to_price_units_once_both_averages_fit() {
    use crate::column_kernel::gain_loss::GainLossCodec;
    use crate::raw::codec_test_support::{capture_words, resume_one};
    use crate::IndicatorKernel;

    let q = f64::from_bits(1);
    let move_ = 2.0_f64.powi(-1019);
    let close = [0.0, q, 0.0, move_, -move_];
    let kernel = IndicatorKernel::GainLoss(GainLossCodec::rsi(2));
    let st4 = capture_words(kernel.clone(), &[&close[..4]], 0).unwrap();
    let (val, st5) = resume_one(kernel.clone(), &[&close], 0, 4, &st4).unwrap();
    assert_eq!(val, 20.0);
    assert_eq!(values(prod::rsi(&col(&close), 2, prop_options(), &mut budget()).unwrap())[4], 20.0);
    assert_eq!(st5, capture_words(kernel, &[&close], 0).unwrap());
}

#[test]
fn stoch_momentum_returns_to_price_units_after_the_oversized_range_decays() {
    use crate::raw::codec_test_support::{capture_words, column_values, resume_batch};
    use crate::IndicatorKernel;

    let mut high = [1.0; 14];
    let mut low = [-1.0; 14];
    let close = [0.0; 14];
    high[0] = f64::MAX;
    low[0] = -f64::MAX;
    let kernel = IndicatorKernel::StochasticMomentum { period: 1, smoothing: 2, signal: None };
    let full = column_values(kernel.clone(), &[&high, &low, &close], 0).unwrap();
    let st2 = capture_words(kernel.clone(), &[&high[..2], &low[..2], &close[..2]], 0).unwrap();
    let (tail, st14) = resume_batch(kernel.clone(), &[&high, &low, &close], 0, 2, &st2).unwrap();
    assert_eq!(tail.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), full[2..].iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    assert_eq!(st14, capture_words(kernel, &[&high, &low, &close], 0).unwrap());
}

#[test]
fn finite_range_overflow_replays_only_the_rest_of_the_wilder_span() {
    use crate::raw::codec_test_support::{capture_words, resume_batch};
    use crate::raw::indicators::VolatilityCodec;
    use crate::IndicatorKernel;

    let range = 2.0_f64.powi(1022);
    let close = [1.0; 6];
    let low = [0.0; 6];
    let high = [range, range, range, range, range, 2.0 * range];
    let expected = [range, (2.0 * range) * (2.0 / 3.0)];
    let atr_k = IndicatorKernel::Volatility(VolatilityCodec::atr(3));
    let state = capture_words(atr_k.clone(), &[&high[..4], &low[..4], &close[..4]], 0).unwrap();
    let (tail, _) = resume_batch(atr_k, &[&high, &low, &close], 0, 4, &state).unwrap();
    assert_eq!(tail, expected);
    assert_eq!(values(prod::atr(&col(&high), &col(&low), &col(&close), 3, prop_options(), &mut budget()).unwrap())[4..], expected);

    let kcw_k = IndicatorKernel::Volatility(VolatilityCodec::width(2, 3, 0.5));
    let state = capture_words(kcw_k.clone(), &[&high[..4], &low[..4], &close[..4]], 0).unwrap();
    let (tail, _) = resume_batch(kcw_k, &[&high, &low, &close], 0, 4, &state).unwrap();
    assert_eq!(tail, expected);
}
