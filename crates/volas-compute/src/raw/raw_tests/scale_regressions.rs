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
fn lowering_kama_marks_a_lost_compensation_word_inexact() {
    use crate::raw::indicators::MaStage;
    let stage = MaStage::new(2, 6).unwrap();
    let data = [1.0, 0.0, f64::from_bits(1)];
    let state = stage.state(data.len(), 0, |i| data[i]).unwrap();
    assert_eq!(state[3].to_bits(), 1);
    let lowered = stage.scale_chained_state(&state, -64).unwrap();
    assert!(lowered[3].is_nan());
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
fn wide_kama_seed_keeps_its_prior_and_skips_missing_inputs() {
    use crate::raw::indicators::MaStage;
    use volas_numeric::wide::Wide;

    let stage = MaStage::new(2, 6).unwrap();
    let mut state = stage.chained_initial(3, 0).unwrap();
    let mut extra = vec![0.0; stage.recursive_scale_words()];
    let mut next = state.clone();
    let mut next_extra = extra.clone();
    let huge = Wide::new(1.0, 1024);
    let mut step = |row, plain, wide| {
        let value = stage.step_recursive_line(
            row, plain, || Some(wide), false, &state, &extra, &mut next, &mut next_extra,
        ).unwrap();
        assert!(stage.admits_recursive_scale(&next, &next_extra));
        std::mem::swap(&mut state, &mut next);
        std::mem::swap(&mut extra, &mut next_extra);
        value
    };
    assert!(step(0, Some(0.0), Wide::of(0.0)).is_nan());
    assert!(step(1, None, huge).is_nan());
    assert!(step(2, Some(f64::NAN), Wide::of(f64::NAN)).is_nan());
    // The missing row does not enter the window. The endpoint change is zero,
    // so the coefficient is the squared slow smoothing constant.
    let stored = 2.0_f64.powi(960);
    let sc = (2.0_f64 / 31.0).powi(2);
    assert_eq!(step(3, Some(0.0), Wide::of(0.0)), (Wide::new(stored + (0.0 - stored) * sc, 64)).value());
}

#[test]
fn wide_kama_releases_its_scale_when_the_average_returns_below_headroom() {
    use crate::raw::indicators::MaStage;
    use volas_numeric::wide::Wide;

    let stage = MaStage::new(2, 6).unwrap();
    let mut state = stage.state(3, 0, |_| 0.0).unwrap();
    state[1] = 2.0_f64.powi(948); // 2^1012 in -64 units.
    let mut extra = vec![0.0; stage.recursive_scale_words()];
    extra[..2].copy_from_slice(&volas_numeric::scale::ScalePower::LOWERED.encode());
    assert!(stage.admits_recursive_scale(&state, &extra));
    assert!(!stage.admits_recursive_scale(&state, &extra[1..]));
    let mut next = state.clone();
    let mut next_extra = extra.clone();
    let got = stage.step_recursive_line(
        3, Some(0.0), || Some(Wide::of(0.0)), false, &state, &extra, &mut next, &mut next_extra,
    ).unwrap();
    let prior = 2.0_f64.powi(1012);
    // TA-Lib evaluates the slow constant on both sides of the weighted difference.
    let slow = 2.0_f64 / 31.0;
    let fast = (2.0_f64 / 3.0 - slow) + slow;
    assert_eq!(got, prior + (0.0 - prior) * (fast * fast));
    assert_eq!(next[1], got);
    assert_eq!(&next_extra[..2], &[0.0, 0.0]);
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
fn wide_kama_can_seed_from_a_finite_prior_after_an_overflowing_window_start() {
    use crate::raw::indicators::MaStage;
    use volas_numeric::wide::Wide;

    let stage = MaStage::new(2, 6).unwrap();
    let mut state = stage.chained_initial(3, 0).unwrap();
    let mut extra = vec![0.0; stage.recursive_scale_words()];
    let mut next = state.clone();
    let mut next_extra = extra.clone();
    for (row, (plain, wide)) in [
        (None, Wide::new(1.0, 1024)),
        (Some(0.0), Wide::of(0.0)),
        (Some(0.0), Wide::of(0.0)),
    ].into_iter().enumerate() {
        let value = stage.step_recursive_line(
            row, plain, || Some(wide), false, &state, &extra, &mut next, &mut next_extra,
        ).unwrap();
        if row < 2 {
            assert!(value.is_nan());
        } else {
            // Both the previous average and the current line are zero.
            assert_eq!(value, 0.0);
            assert_eq!(next[1], 0.0);
            assert_eq!(&next_extra[..2], &[0.0, 0.0]);
        }
        std::mem::swap(&mut state, &mut next);
        std::mem::swap(&mut extra, &mut next_extra);
    }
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
