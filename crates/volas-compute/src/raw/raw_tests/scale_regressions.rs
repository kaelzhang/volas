use crate::raw::indicators::atr;

#[test]
fn wilder_decay_does_not_freeze_at_two_subnormal_units() {
    let base = f64::MIN_POSITIVE;
    let mut high = [base; 30];
    let low = [base; 30];
    high[1] = f64::from_bits(base.to_bits() + 50);
    // The seed is 10 ulps. After 24 decays, 10 * (4/5)^24 < 0.5 ulp.
    assert_eq!(atr(&high, &low, &low, 5)[29].to_bits(), 0);
}

#[test]
fn underflowing_wilder_seed_is_multiplied_before_rounding() {
    use crate::raw::indicators::keltner_band;

    let base = f64::MIN_POSITIVE;
    let close = [base; 6];
    let mut high = close;
    high[1] = f64::from_bits(base.to_bits() + 2);
    // 2 ulps divided by 5 rounds to zero until the multiplier is applied.
    let width = (2.0_f64.powi(-573) / 5.0 * 1e300) * 2.0_f64.powi(-500);
    assert_eq!(keltner_band(&close, &high, &close, 5, 5, 1e300, true)[5], width);
}

#[test]
fn supertrend_reverses_after_the_subnormal_band_decays() {
    use crate::raw::indicators::supertrend;

    let base = f64::MIN_POSITIVE;
    let mut close = [base; 31];
    close[30] = f64::from_bits(base.to_bits() + 3);
    let mut high = close;
    high[1] = f64::from_bits(base.to_bits() + 50);
    assert_eq!(supertrend(&high, &close, &close, 5, 3.0, true)[30], 1.0);
}

#[test]
fn kama_inexact_compensation_does_not_block_return_to_price_units() {
    use crate::raw::indicators::MaStage;
    let stage = MaStage::new(5, 6).unwrap();
    let data = [1.0, 0.0, 2.0_f64.powi(-60), 0.0, 2.0_f64.powi(-120), 0.0];
    let state = stage.state(data.len(), 0, |i| data[i]).unwrap();
    assert!(state[3].is_nan());
    assert!(stage.recursive_within_magnitude(&state, 2.0_f64.powi(20)));
}

#[test]
fn mama_magnitude_includes_its_lowered_prices() {
    use crate::raw::indicators::MaStage;
    let stage = MaStage::new(4, 7).unwrap();
    let data = [f64::MAX / 4.0; 34];
    let mut state = stage.state(data.len(), 0, |i| data[i]).unwrap();
    // Remove the raw input tail so only the live Hilbert and MAMA words are measured.
    let tail = state.len() - stage.carried_inputs();
    state[tail..].fill(0.0);
    assert!(!stage.recursive_within_magnitude(&state, 2.0_f64.powi(996)));
}

#[test]
fn period_one_keeps_a_tiny_range_for_the_keltner_multiplier() {
    use crate::raw::indicators::keltner_band;
    let close = [f64::MIN_POSITIVE; 2];
    let high = [close[0], f64::from_bits(close[1].to_bits() + 1)];
    let expected = f64::from_bits(1) * 1e300;
    assert_eq!(keltner_band(&close, &high, &close, 1, 1, 1e300, true)[1], expected);
}

#[test]
fn gain_and_loss_return_to_price_units_once_both_averages_fit() {
    use crate::column_kernel::gain_loss::GainLossCodec;
    use crate::raw::codec_test_support::{capture_words, resume_one};
    use crate::raw::indicators::rsi;
    use crate::IndicatorKernel;

    let q = f64::from_bits(1);
    let move_ = 2.0_f64.powi(-1019);
    let close = [0.0, q, 0.0, move_, -move_];
    let kernel = IndicatorKernel::GainLoss(GainLossCodec::rsi(2));
    let st4 = capture_words(kernel.clone(), &[&close[..4]], 0).unwrap();
    let (val, st5) = resume_one(kernel.clone(), &[&close], 0, 4, &st4).unwrap();
    assert_eq!(val, 20.0);
    assert_eq!(rsi(&close, 2)[4], 20.0);
    assert_eq!(st5, capture_words(kernel, &[&close], 0).unwrap());
}

#[test]
fn stoch_momentum_returns_to_price_units_after_the_oversized_range_decays() {
    use crate::raw::codec_test_support::{capture_words, resume_batch};
    use crate::raw::indicators::stoch_momentum;
    use crate::IndicatorKernel;

    let mut high = [1.0; 14];
    let mut low = [-1.0; 14];
    let close = [0.0; 14];
    high[0] = f64::MAX;
    low[0] = -f64::MAX;
    let kernel = IndicatorKernel::StochasticMomentum { period: 1, smoothing: 2, signal: None };
    let full = stoch_momentum(&high, &low, &close, 1, 2);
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
    assert_eq!(atr(&high, &low, &close, 3)[4..], expected);

    let kcw_k = IndicatorKernel::Volatility(VolatilityCodec::width(2, 3, 0.5));
    let state = capture_words(kcw_k.clone(), &[&high[..4], &low[..4], &close[..4]], 0).unwrap();
    let (tail, _) = resume_batch(kcw_k, &[&high, &low, &close], 0, 4, &state).unwrap();
    assert_eq!(tail, expected);
}
