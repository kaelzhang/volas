use crate::column_kernel::gain_loss::GainLossCodec;
use crate::raw::codec_test_support::{capture_words, capture_words_with, resume_batch, resume_one_with, workspace};
use crate::raw::indicators::*;
use crate::{IndicatorCodec, IndicatorKernel};
use volas_core::NanPolicy;
use crate::{Clock, IndicatorOptions};

#[test]
fn ema_and_smma_single_rows_require_the_full_checkpoint() {
    let ws = workspace();
    for codec_sm in [SmoothingCodec::ema(2), SmoothingCodec::wilder(2)] {
        let codec = IndicatorCodec::new(IndicatorKernel::Smoothing(codec_sm), IndicatorOptions::default()).unwrap();
        let mut cand = [123.0; 2];
        assert!(codec.advance_scalar_words(&[6.5, 0.0], &mut cand, 2, &[Some(8.0)].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &ws).is_err());
        assert_eq!(cand, [123.0; 2]);
    }
}

#[test]
fn tsi_with_one_unit_weight_continues_a_multirow_tail() {
    use crate::raw::indicators::test_support::{budget, col, obs_options, values};
    let close = [0.0, 1e20, 0.0, 1.0, 3.0, 2.0, 4.0, 1.0, 2.0];
    let cut = 5;
    for (long, short) in [(1, 3), (3, 1)] {
        let kernel = IndicatorKernel::Tsi { long, short };
        let state = capture_words(kernel.clone(), &[&close[..cut]], 0).unwrap();
        let (tail, after) = resume_batch(kernel.clone(), &[&close], 0, cut, &state).unwrap();
        let full = values(crate::indicators::tsi(&col(&close), long, short, obs_options(), &mut budget()).unwrap());
        assert_eq!(tail, full[cut..]);
        assert_eq!(after, capture_words(kernel, &[&close], 0).unwrap());
    }
}

#[test]
fn adosc_with_two_unit_periods_emits_on_the_first_row() {
    use crate::raw::indicators::test_support::{budget, col, prop_options, values};
    let high = [12.0, 15.0, 13.0];
    let low = [8.0, 9.0, 9.0];
    let close = [11.0, 10.0, 12.0];
    let volume = [8.0, 12.0, 16.0];
    let (hc, lc, cc, vc) = (col(&high), col(&low), col(&close), col(&volume));
    assert_eq!(values(crate::indicators::adosc(&hc, &lc, &cc, &vc, 1, 1, prop_options(), &mut budget()).unwrap()), [0.0; 3]);
    assert!(values(crate::indicators::adosc(&hc, &lc, &cc, &vc, 5, 7, prop_options(), &mut budget()).unwrap()).into_iter().all(f64::is_nan));
}

#[test]
fn asi_single_row_carries_an_observed_nan_open() {
    let prop = IndicatorOptions { nan_policy: NanPolicy::Propagate, ..IndicatorOptions::default() };
    let open = [10.0, f64::NAN];
    let high = [12.0, 12.0];
    let low = [8.0, 8.0];
    let close = [11.0, 11.0];
    let kernel = IndicatorKernel::AccumulativeSwing { limit: 3.0 };
    let state = capture_words_with(kernel.clone(), prop, &[&open[..1], &high[..1], &low[..1], &close[..1]], 0).unwrap();
    let (value, next) = resume_one_with(kernel.clone(), prop, &[&open, &high, &low, &close], 0, 1, &state).unwrap();
    assert!(value.is_nan());
    let expected = capture_words_with(kernel, prop, &[&open, &high, &low, &close], 0).unwrap();
    assert_eq!(next.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
}

fn check_hilbert_single_row(line: HilbertLine, evaluate: impl Fn(&[f64]) -> Vec<f64>) {
    let prop = IndicatorOptions { nan_policy: NanPolicy::Propagate, ..IndicatorOptions::default() };
    let kernel = IndicatorKernel::Hilbert { line, second: false };
    let price: Vec<_> = (0..40).map(|i| 100.0 + f64::sin(f64::from(i))).collect();
    let mut gapped = price.to_vec();
    gapped.insert(37, f64::NAN);
    let state = capture_words_with(kernel.clone(), prop, &[&price[..37]], 0).unwrap();
    let (val, next) = resume_one_with(kernel.clone(), prop, &[&gapped], 0, 37, &state).unwrap();
    assert!(val.is_nan());
    let bits = |words: &[f64]| words.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&next), bits(&capture_words_with(kernel.clone(), prop, &[&gapped[..38]], 0).unwrap()));

    let state = capture_words_with(kernel.clone(), prop, &[&price[..39]], 0).unwrap();
    let (value, expected) = resume_one_with(kernel.clone(), prop, &[&price], 0, 39, &state).unwrap();
    assert!(value.is_finite());
    assert_eq!(bits(&expected), bits(&capture_words_with(kernel.clone(), prop, &[&price], 0).unwrap()));
    let gapped_state = capture_words_with(kernel.clone(), prop, &[&gapped[..40]], 0).unwrap();
    let (value, next) = resume_one_with(kernel.clone(), prop, &[&gapped], 0, 40, &gapped_state).unwrap();
    assert_eq!(value.to_bits(), evaluate(&gapped)[40].to_bits());
    assert_eq!(bits(&next), bits(&capture_words_with(kernel, prop, &[&gapped], 0).unwrap()));
}

#[test]
fn ht_dcperiod_single_row_uses_complete_history() {
    use crate::raw::indicators::test_support::{budget, col, prop_options, values};
    check_hilbert_single_row(HilbertLine::DcPeriod, |p| {
        values(crate::indicators::ht_dcperiod(&col(p), prop_options(), &mut budget()).unwrap())
    });
}

#[test]
fn mama_single_row_uses_complete_history() {
    use crate::raw::indicators::test_support::{budget, col, prop_options, values};
    check_hilbert_single_row(HilbertLine::Mama { fast_limit: 0.5, slow_limit: 0.05 }, |p| {
        values(crate::indicators::mama(&col(p), 0.5, 0.05, prop_options(), &mut budget()).unwrap().0)
    });
}

#[test]
fn extrema_resume_keeps_expired_absolute_index_until_a_new_row() {
    for (maximum, expected_index) in [(true, 11.0), (false, 10.0)] {
        let kernel = IndicatorKernel::ExtremeIndex { period: 2, maximum };
        let state = capture_words(kernel.clone(), &[&[1.0]], 10).unwrap();
        let (empty, next_empty) = resume_batch(kernel.clone(), &[&[1.0]], 10, 1, &state).unwrap();
        assert!(empty.is_empty());
        assert_eq!(next_empty, state);
        let (tail, _) = resume_batch(kernel, &[&[1.0, 2.0]], 10, 1, &state).unwrap();
        assert_eq!(tail, [expected_index]);
    }
}

#[test]
fn kdj_j_does_not_overflow_before_subtraction() {
    use crate::raw::indicators::test_support::{budget, col, prop_options, values};
    let high = [2.0; 2];
    let low = [0.0; 2];
    let close = [1.0; 2];
    let (hc, lc, cc) = (col(&high), col(&low), col(&close));
    let k = values(crate::indicators::kdj_k(&hc, &lc, &cc, 1, 10, 1e308, prop_options(), &mut budget()).unwrap());
    let d = values(crate::indicators::kdj_d(&hc, &lc, &cc, 1, 10, 10, 1e308, prop_options(), &mut budget()).unwrap());
    let expected = (k[1] - d[1]) * 2.0 + k[1];
    assert_eq!(values(crate::indicators::kdj_j(&hc, &lc, &cc, 1, 10, 10, 1e308, prop_options(), &mut budget()).unwrap())[1], expected);
    let kernel = IndicatorKernel::Kdj { period_rsv: 1, period_k: 10, period_d: 10, init: 1e308, line: KdjLine::J };
    let st = capture_words(kernel.clone(), &[&high[..1], &low[..1], &close[..1]], 0).unwrap();
    let (out, _) = resume_batch(kernel, &[&high, &low, &close], 0, 1, &st).unwrap();
    assert_eq!(out, [expected]);
}

#[test]
fn missing_suffix_still_checks_recursive_state() {
    let kernel = IndicatorKernel::GainLoss(GainLossCodec::rsi(1));
    assert!(resume_batch(kernel, &[&[10.0, f64::NAN]], 0, 1, &[]).is_err());
}

#[test]
fn missing_step_still_checks_recursive_state() {
    let codec = IndicatorCodec::new(IndicatorKernel::GainLoss(GainLossCodec::rsi(1)), IndicatorOptions::default()).unwrap();
    let ws = workspace();
    let mut next = [123.0];
    assert!(codec.advance_scalar_words(&[0.0], &mut next, 1, &[Some(f64::NAN)].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &ws).is_err());
    assert_eq!(next, [123.0]);
}

#[test]
fn volume_index_step_declines_extra_state_words() {
    let codec = IndicatorCodec::new(
        IndicatorKernel::CumulativeVolume(CumulativeVolume::Nvi),
        IndicatorOptions::default(),
    )
    .unwrap();
    let ws = super::test_ws(1 << 14);
    let mut next = [123.0; 4];
    assert!(codec
        .advance_scalar_words(&[1000.0, 10.0, 2.0, 0.0], &mut next, 1, &[Some(11.0), Some(1.0)].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &ws)
        .is_err());
    assert_eq!(next, [123.0; 4]);
}

#[test]
fn directional_resume_rejects_zero_period() {
    for line in [
        DirectionalLine::PlusMovement,
        DirectionalLine::MinusMovement,
        DirectionalLine::PlusIndicator,
        DirectionalLine::MinusIndicator,
        DirectionalLine::Adx,
        DirectionalLine::Dx,
    ] {
        assert!(IndicatorCodec::new(
            IndicatorKernel::Directional { line, period: 0 },
            IndicatorOptions::default(),
        )
        .is_err());
    }
}

#[test]
fn directional_step_rejects_zero_period() {
    for line in [DirectionalLine::PlusMovement, DirectionalLine::PlusIndicator, DirectionalLine::Adx] {
        assert!(IndicatorCodec::new(
            IndicatorKernel::Directional { line, period: 0 },
            IndicatorOptions::default(),
        )
        .is_err());
    }
}

#[test]
fn atr_rejects_zero_period_in_resume_and_step() {
    assert!(IndicatorCodec::new(
        IndicatorKernel::Volatility(VolatilityCodec::atr(0)),
        IndicatorOptions::default(),
    ).is_err());
}

#[test]
fn empty_tail_still_checks_crsi_and_smi_state() {
    let bars = [10.0, 11.0, 12.0];
    assert!(resume_batch(IndicatorKernel::ConnorsRsi { rsi_len: 1, streak_len: 1, rank_len: 1 }, &[&bars], 0, 3, &[]).is_err());
    assert!(resume_batch(IndicatorKernel::StochasticMomentum { period: 1, smoothing: 1, signal: None }, &[&bars, &bars, &bars], 0, 3, &[]).is_err());
}

#[test]
fn kdj_resume_requires_exact_state_shape() {
    let bars = [10.0, 11.0, 12.0];
    for (line, len) in [(KdjLine::K, 2), (KdjLine::D, 3), (KdjLine::J, 3)] {
        let kernel = IndicatorKernel::Kdj { period_rsv: 1, period_k: 2, period_d: 2, init: 50.0, line };
        assert!(resume_batch(kernel, &[&bars, &bars, &bars], 0, 2, &vec![1.0; len]).is_err());
    }
}

#[test]
fn hilbert_resume_requires_exact_state_shape() {
    let bars: Vec<_> = (0..80).map(|i| 100.0 + f64::sin(f64::from(i))).collect();
    let from = 79;
    for (line, second) in [
        (HilbertLine::DcPeriod, false),
        (HilbertLine::DcPhase, false),
        (HilbertLine::Sine, false),
    ] {
        let kernel = IndicatorKernel::Hilbert { line, second };
        let mut st = capture_words(kernel.clone(), &[&bars[..from]], 0).unwrap();
        st.push(0.0);
        assert!(resume_batch(kernel, &[&bars], 0, from, &st).is_err());
    }
}

#[test]
fn stochrsi_k_resume_uses_only_k_parameters() {
    use crate::raw::indicators::test_support::{budget, col, prop_options, values};
    let close = [10.0, 11.0, 10.0, 12.0, 9.0, 14.0];
    let kernel = IndicatorKernel::Stochastic { period: 2, stages: [None, None], rsi_period: Some(1) };
    let state = capture_words(kernel.clone(), &[&close[..5]], 0).unwrap();
    let (out, _) = resume_batch(kernel, &[&close], 0, 5, &state).unwrap();
    assert_eq!(out, [values(crate::indicators::stochrsi_fastk(&col(&close), 1, 2, prop_options(), &mut budget()).unwrap())[5]]);
}

#[test]
fn mass_index_resume_declines_start_past_end() {
    let high: Vec<_> = (0..36).map(|i| 10.0 + f64::from(i % 8)).collect();
    let low = vec![9.0; high.len()];
    let kernel = IndicatorKernel::MassIndex { period: 3 };
    let state = capture_words(kernel.clone(), &[&high, &low], 0).unwrap();
    assert!(resume_batch(kernel, &[&high, &low], 0, high.len() + 1, &state).is_err());
}

#[test]
fn stochrsi_codec_rejects_corrupted_state() {
    let close = [10.0, 11.0, 10.0, 12.0, 9.0, 14.0];
    let from = 4;
    let kernel = IndicatorKernel::Stochastic {
        period: 3,
        stages: [Some(MaStage::new(2, 1).unwrap()), None],
        rsi_period: Some(1),
    };
    let mut state = capture_words(kernel.clone(), &[&close[..from]], 0).unwrap();
    state[31] = f64::NAN;
    assert!(resume_batch(kernel, &[&close], 0, from, &state).is_err());
}
