use crate::column_kernel::gain_loss::GainLossCodec;
use crate::raw::indicators::{self as ind, KdjLine, MaStage, VolatilityCodec};
use crate::raw::smoothing::SmoothingCodec;
use crate::{IndicatorCodec, IndicatorKernel};
use volas_core::IndicatorOptions;

#[test]
fn zero_period_resumes_decline_before_writing() {
    let data = [1., 2., 3., 4.];
    let mut rejected = Vec::new();
    let opts = IndicatorOptions::default();
    for (name, kernel) in [
        ("rsi", IndicatorKernel::GainLoss(GainLossCodec::rsi(0))),
        ("cmo", IndicatorKernel::GainLoss(GainLossCodec::cmo(0))),
        ("stochrsi fastk", IndicatorKernel::Stochastic { period: 0, stages: [None, None], rsi_period: Some(1) }),
        ("stochrsi rsi", IndicatorKernel::Stochastic { period: 1, stages: [None, None], rsi_period: Some(0) }),
        ("kcw EMA", IndicatorKernel::Volatility(VolatilityCodec::width(0, 2, 2.0))),
        ("keltner ATR", IndicatorKernel::Volatility(VolatilityCodec::keltner(2, 0, 2.0, false))),
        ("keltner upper ATR", IndicatorKernel::Volatility(VolatilityCodec::keltner(2, 0, 2.0, true))),
        ("ema", IndicatorKernel::Smoothing(SmoothingCodec::ema(0))),
        ("smma", IndicatorKernel::Smoothing(SmoothingCodec::wilder(0))),
        ("t3", IndicatorKernel::Tillson { period: 0, vfactor: 0.7 }),
        ("trix", IndicatorKernel::Trix { period: 0 }),
        ("macd fast", IndicatorKernel::Macd { fast: 0, slow: 2, signal: None, histogram: false }),
        ("macd slow", IndicatorKernel::Macd { fast: 2, slow: 0, signal: None, histogram: false }),
        ("macd_signal fast", IndicatorKernel::Macd { fast: 0, slow: 2, signal: Some(1), histogram: true }),
        ("macd_signal slow", IndicatorKernel::Macd { fast: 2, slow: 0, signal: Some(1), histogram: true }),
        ("macd_signal sig", IndicatorKernel::Macd { fast: 2, slow: 2, signal: Some(0), histogram: true }),
        ("efi", IndicatorKernel::ElderForce { period: 0 }),
        ("tsi long", IndicatorKernel::Tsi { long: 0, short: 2 }),
        ("tsi short", IndicatorKernel::Tsi { long: 2, short: 0 }),
        ("kdj RSV", IndicatorKernel::Kdj { period_rsv: 0, period_k: 2, period_d: 2, init: 50.0, line: KdjLine::K }),
        ("kdj K", IndicatorKernel::Kdj { period_rsv: 2, period_k: 0, period_d: 2, init: 50.0, line: KdjLine::K }),
        ("kdj D", IndicatorKernel::Kdj { period_rsv: 2, period_k: 2, period_d: 0, init: 50.0, line: KdjLine::K }),
        ("crsi rank", IndicatorKernel::ConnorsRsi { rsi_len: 1, streak_len: 1, rank_len: 0 }),
    ] {
        if !matches!(IndicatorCodec::new(kernel, opts), Err(volas_core::VolasError::Value(_))) {
            rejected.push(name);
        }
    }
    macro_rules! decline {
        ($fun:ident($($args:expr),*); $width:expr) => {{
            let mut next = [42.0; $width];
            if ind::$fun($($args,)* &[0.; $width], &mut next).is_some() || next != [42.0; $width] {
                rejected.push(stringify!($fun($($args),*)));
            }
        }};
    }
    decline!(ema_resume_one(&data, 0, 3); SmoothingCodec::WORDS);
    decline!(dema_resume_one(&data, 0, 3); 2);
    decline!(tema_resume_one(&data, 0, 3); 3);
    decline!(t3_resume_one(&data, 0, 0.7, 3); 6);
    let mut coppock_next = [42.0; 6];
    assert!(ind::coppock_step_in(&data, 0, 2, 1, 0, &[0.0; 6], &mut coppock_next, None, 0).unwrap().is_none());
    assert_eq!(coppock_next, [42.0; 6]);
    assert!(rejected.is_empty(), "invalid zero-period cases: {rejected:?}");
}

#[test]
fn zero_period_stages_decline_before_reading() {
    for stage in (0..=8).filter_map(|ty| MaStage::new(0, ty)).chain([MaStage::ema(0)]) {
        assert!(stage.initial(4, 0).is_none());
        let state = vec![0.; stage.state_len()];
        let mut next = vec![42.; state.len()];
        assert!(stage.step(0, |_| 1., &state, &mut next).is_none(), "{stage:?}");
        assert!(next.iter().all(|&x| x == 42.));
        let (own, tail) = state.split_at(state.len() - stage.carried_inputs());
        assert!(stage.step_over(own, tail, &mut next[..own.len()]).is_none(), "{stage:?}");
        assert!(next.iter().all(|&x| x == 42.));
    }
}

#[test]
fn ema_stage_declines_when_the_carried_seed_is_missing_a_value() {
    let stage = MaStage::ema(2);
    let initial = stage.initial(2, 0).unwrap();
    let mut state = initial.clone();
    assert!(stage.step(0, |_| 2., &initial, &mut state).unwrap().is_nan());
    let mut next = initial;
    assert_eq!(stage.step(1, |_| 4., &state, &mut next), Some(3.));

    *state.last_mut().unwrap() = f64::NAN;
    assert_eq!(stage.step(1, |_| 4., &state, &mut next), None);
}

#[test]
fn period_bank_declines_a_range_starting_at_zero() {
    assert!(MaStage::ema(usize::MAX).advance_periods(0, &[], None, &mut []).is_none());
}

#[test]
fn trima_reach_does_not_overflow() {
    assert_eq!(MaStage::new(usize::MAX, 5).unwrap().reach(), usize::MAX);
}

#[test]
fn chained_stage_declines_an_unrepresentable_state_length() {
    assert!(MaStage::new(usize::MAX, 0).unwrap().step_chained(0, 1., &[], &mut []).is_none());
}
