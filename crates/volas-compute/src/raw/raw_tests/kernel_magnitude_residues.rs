use crate::raw::codec_test_support::{capture_words, capture_words_with, resume_batch, resume_batch_with};
use crate::raw::indicators::{
    candle_pattern, candle_pattern_with_input_fact, relative_vigor, relative_vigor_pass_with,
    relative_vigor_signal, relative_vigor_signal_pass_with, stoch_momentum, stoch_momentum_pass,
    CandlePattern, CumulativeVolume, KdjLine,
};
use crate::{IndicatorCodec, IndicatorKernel};
use volas_core::{IndicatorOptions, NanPolicy};
use crate::pass::States;
use volas_core::missing::{InputFact, INPUT_MAGNITUDE_FLOOR, INPUT_MAGNITUDE_LIMIT};

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn raw_and_in_band_relative_vigor_recover_the_same_weighted_cancellation() {
    let big = 2.0_f64.powi(54);
    let prices = [2.0, 2.0, 2.0, 2.0, 0.0, -big, big, 1.0];
    let zeros = [0.0; 8];
    let raw = relative_vigor(&zeros, &prices, &zeros, &prices, 1, 0);
    let bounded = relative_vigor_pass_with(&zeros, &prices, &zeros, &prices, 1, 0, true, &mut ());
    assert_eq!(bits(&raw[3..]), [1.0_f64.to_bits(); 5], "raw");
    assert_eq!(bits(&bounded[3..]), bits(&raw[3..]), "in band");
}

#[test]
fn in_band_relative_vigor_signal_publishes_the_recovered_value() {
    let big = 2.0_f64.powi(54);
    let prices = [2.0, 2.0, 2.0, 2.0, 0.0, -big, big, 1.0];
    let zeros = [0.0; 8];
    let raw = relative_vigor_signal(&zeros, &prices, &zeros, &prices, 1, 0);
    let mut states = States::default();
    let bounded = relative_vigor_signal_pass_with(&zeros, &prices, &zeros, &prices, 1, 0, true, &mut states);
    assert_eq!(bits(&raw[6..]), [1.0_f64.to_bits(); 2], "raw");
    assert_eq!(bits(&bounded[6..]), bits(&raw[6..]), "in band");
    let state = states.after.unwrap();
    assert_eq!(bits(&state[state.len() - 3..]), [1.0_f64.to_bits(); 3]);
}

#[test]
fn in_band_relative_vigor_preserves_flat_windows_and_infinite_quotients() {
    let zeros = [0.0; 9];
    let close = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let bounded = relative_vigor_pass_with(&zeros, &zeros, &zeros, &close, 1, 0, true, &mut ());
    assert!(bounded[..3].iter().all(|x| x.is_nan()));
    assert_eq!(bits(&bounded[3..7]), [f64::INFINITY.to_bits(); 4]);
    assert!(bounded[7..].iter().all(|x| x.is_nan()));
    let no_period = relative_vigor_pass_with(&zeros, &zeros, &zeros, &close, 0, 0, true, &mut ());
    assert!(no_period.iter().all(|x| x.is_nan()));
}

#[test]
fn adosc_cannot_capture_state_for_a_zero_period() {
    for (fast, slow) in [(0, 3), (2, 0)] {
        assert!(IndicatorCodec::new(
            IndicatorKernel::CumulativeVolume(CumulativeVolume::AdOsc { fast, slow }),
            IndicatorOptions::default(),
        ).is_err());
    }
}

#[test]
fn adosc_cannot_append_rows_for_a_zero_period() {
    let prices = [1.0, 2.0, 3.0, 4.0];
    let volume = [1.0; 4];
    let valid_k = IndicatorKernel::CumulativeVolume(CumulativeVolume::AdOsc { fast: 2, slow: 3 });
    let state = capture_words(valid_k, &[&prices[..2], &prices[..2], &prices[..2], &volume[..2]], 0).unwrap();
    for (fast, slow) in [(0, 3), (2, 0)] {
        let bad_k = IndicatorKernel::CumulativeVolume(CumulativeVolume::AdOsc { fast, slow });
        assert!(resume_batch(bad_k, &[&prices, &prices, &prices, &volume], 0, 2, &state).is_err());
    }
}

#[test]
fn kdj_cannot_append_rows_for_a_zero_period() {
    for (k, d) in [(0, 3), (3, 0)] {
        assert!(IndicatorCodec::new(
            IndicatorKernel::Kdj { period_rsv: 2, period_k: k, period_d: d, init: 50.0, line: KdjLine::D },
            IndicatorOptions::default(),
        ).is_err());
    }
}

#[test]
fn raw_stochastic_momentum_resume_respects_missing_extrema() {
    use crate::raw::codec_test_support::column_values_with;
    let high = [4.0, f64::NAN, 6.0, 7.0, 8.0];
    let low = [0.0, 1.0, 2.0, 3.0, 4.0];
    let close = [3.0, 3.0, 5.0, 6.0, 7.0];
    let from = 2;
    let raw_expected = stoch_momentum(&high, &low, &close, 2, 1);
    assert!(raw_expected[from].is_nan());
    let kernel = IndicatorKernel::StochasticMomentum { period: 2, smoothing: 1, signal: None };
    for policy in [NanPolicy::Propagate, NanPolicy::Omit] {
        let opts = IndicatorOptions { nan_policy: policy, ..IndicatorOptions::default() };
        let expected = column_values_with(kernel.clone(), opts, &[&high, &low, &close], 0).unwrap();
        let state = capture_words_with(kernel.clone(), opts, &[&high[..from], &low[..from], &close[..from]], 0).unwrap();
        let (tail, _) = resume_batch_with(kernel.clone(), opts, &[&high, &low, &close], 0, from, &state).unwrap();
        for (&actual, &expected) in tail.iter().zip(&expected[from..]) {
            assert!(actual.to_bits() == expected.to_bits() || (actual.is_nan() && expected.is_nan()),
                "{policy:?}: resumed {actual}, batch {expected}");
        }
    }
}

#[test]
fn stochastic_momentum_keeps_its_ratio_when_the_carried_state_cannot_be_raised() {
    let large = 2.0_f64.powi(1000);
    let unit = f64::from_bits(1);
    let high = [large, 8.0 * unit, 8.0 * unit];
    let low = [0.0; 3];
    let close = [large / 2.0, 6.0 * unit, 2.0 * unit];
    let kernel = IndicatorKernel::StochasticMomentum { period: 1, smoothing: 1, signal: None };
    let state = capture_words(kernel.clone(), &[&high[..1], &low[..1], &close[..1]], 0).unwrap();
    let (resumed, _) = resume_batch(kernel, &[&high, &low, &close], 0, 1, &state).unwrap();

    let full = stoch_momentum(&high, &low, &close, 1, 1);
    assert_eq!(bits(&full), [0.0_f64, 50.0, -50.0].map(f64::to_bits));
    assert_eq!(bits(&resumed), bits(&full[1..]));
}

#[test]
fn stochastic_momentum_preserves_the_midpoint_of_an_odd_subnormal_width() {
    let unit = f64::from_bits(1);
    let high = [2.0_f64.powi(1000), 3.0 * unit];
    let low = [0.0; 2];
    let close = [high[0] / 2.0, high[1]];
    let full = stoch_momentum(&high, &low, &close, 1, 1);
    let kernel = IndicatorKernel::StochasticMomentum { period: 1, smoothing: 1, signal: None };
    let state = capture_words(kernel.clone(), &[&high[..1], &low[..1], &close[..1]], 0).unwrap();
    let (resumed, _) = resume_batch(kernel, &[&high, &low, &close], 0, 1, &state).unwrap();
    assert_eq!(full[1].to_bits(), 100.0_f64.to_bits());
    assert_eq!(bits(&resumed), bits(&full[1..]));
}

#[test]
fn stochastic_momentum_period_one_preserves_small_normal_widths_across_paths() {
    let large = 2.0_f64.powi(1000);
    let small = 2.0_f64.powi(-500);
    let high = [large, small, small];
    let low = [0.0; 3];
    let close = [large / 2.0, small * 0.75, small * 0.25];
    let full = stoch_momentum(&high, &low, &close, 1, 1);
    let mut states = States::default();
    let captured = stoch_momentum_pass(&high, &low, &close, 1, 1, None, &mut states);
    let kernel = IndicatorKernel::StochasticMomentum { period: 1, smoothing: 1, signal: None };
    let state = capture_words(kernel.clone(), &[&high[..1], &low[..1], &close[..1]], 0).unwrap();
    let (resumed, _) = resume_batch(kernel, &[&high, &low, &close], 0, 1, &state).unwrap();
    assert_eq!(bits(&full), [0.0_f64, 50.0, -50.0].map(f64::to_bits));
    assert_eq!(bits(&captured), bits(&full));
    assert_eq!(bits(&resumed), bits(&full[1..]));
}

#[test]
fn stochastic_momentum_keeps_active_smoothing_when_its_state_cannot_be_raised() {
    let large = 2.0_f64.powi(1000);
    let tiny = 8.0 * f64::from_bits(1);
    let high = [large, large, tiny, tiny];
    let low = [0.0; 4];
    let close = high.map(|price| price / 2.0);
    let full = stoch_momentum(&high, &low, &close, 1, 2);
    let kernel = IndicatorKernel::StochasticMomentum { period: 1, smoothing: 2, signal: None };
    let state = capture_words(kernel.clone(), &[&high[..2], &low[..2], &close[..2]], 0).unwrap();
    let (resumed, _) = resume_batch(kernel, &[&high, &low, &close], 0, 2, &state).unwrap();
    assert!(full[..2].iter().all(|x| x.is_nan()));
    assert_eq!(bits(&full[2..]), [0; 2]);
    assert_eq!(bits(&resumed), bits(&full[2..]));
}

#[test]
fn morning_star_checks_penetration_even_when_prices_are_within_band() {
    let quiet = INPUT_MAGNITUDE_FLOOR;
    let body = 4.0 * quiet;
    let penetration = 2.0_f64.powi(450);
    let threshold = body * penetration;
    assert!(penetration > INPUT_MAGNITUDE_LIMIT);
    let (CandlePattern::Penetration { f, .. }, reach) =
        candle_pattern_with_input_fact("morningstar", Some(InputFact::WithinBand)).unwrap()
    else {
        panic!("morning star takes a penetration ratio");
    };
    assert_eq!(reach, 12);
    let mut open = [0.0_f64; 13];
    open[10] = body;
    open[11] = -body;
    let mut close = [quiet; 13];
    close[10] = 0.0;
    close[11] = -body;
    for (last_close, signal) in [(threshold, 0.0_f64), (2.0 * threshold, 100.0)] {
        close[12] = last_close;
        let high = std::array::from_fn::<_, 13, _>(|i| open[i].max(close[i]));
        let low = std::array::from_fn::<_, 13, _>(|i| open[i].min(close[i]));
        let actual = f(&open, &high, &low, &close, penetration, 0);
        let (CandlePattern::Penetration { f: full_fn, .. }, _) = candle_pattern("morningstar").unwrap() else {
            unreachable!()
        };
        let full = full_fn(&open, &high, &low, &close, penetration, 0);
        assert_eq!(bits(&actual), bits(&full));
        assert!(actual[..reach].iter().all(|x| x.is_nan()));
        assert_eq!(actual[reach].to_bits(), signal.to_bits());
    }
}
