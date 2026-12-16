use crate::raw::raw_tests::kernel_contract_matrix::{step_with_retained_prices, step_from_shared_prices};
use crate::column_kernel::gain_loss::GainLossCodec;
use crate::raw::indicators::{self as ind, KdjLine, MaStage, VolatilityCodec};
use crate::raw::smoothing::SmoothingCodec;
use crate::{IndicatorCodec, IndicatorKernel};
use crate::IndicatorOptions;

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
        ("coppock roc1", IndicatorKernel::Coppock { period: 1, long: 0, short: 2 }),
        ("coppock roc2", IndicatorKernel::Coppock { period: 1, long: 2, short: 0 }),
        ("coppock wma", IndicatorKernel::Coppock { period: 0, long: 2, short: 1 }),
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
    assert!(rejected.is_empty(), "invalid zero-period cases: {rejected:?}");
}

#[test]
fn zero_period_stages_decline_before_reading() {
    for stage in (0..=8).filter_map(|ty| MaStage::new(0, ty)).chain([MaStage::ema(0)]) {
        assert!(stage.initial(4, 0).is_none());
        let state = vec![0.; stage.state_len()];
        let mut next = vec![42.; state.len()];
        let budget = volas_numeric::SpillBudget::new(1 << 20);
        assert!(stage.step(0, |_| 1., &state, &mut next, &budget).unwrap().is_none(), "{stage:?}");
        assert!(next.iter().all(|&x| x == 42.));
        let (own, tail) = state.split_at(state.len() - (if stage.kind().finite().is_some() { 0 } else { stage.lookback().saturating_add(2) }));
        assert!(step_from_shared_prices(&stage, own, tail, &mut next[..own.len()], &budget).unwrap().is_none(), "{stage:?}");
        assert!(next.iter().all(|&x| x == 42.));
    }
}

#[test]
fn ema_stage_declines_when_the_carried_seed_is_missing_a_value() {
    let stage = MaStage::ema(2);
    let initial = stage.initial(2, 0).unwrap();
    let mut state = initial.clone();
    let budget = volas_numeric::SpillBudget::new(1 << 20);
    assert!(stage.step(0, |_| 2., &initial, &mut state, &budget).unwrap().unwrap().is_nan());
    let mut next = initial;
    assert_eq!(stage.step(1, |_| 4., &state, &mut next, &budget).unwrap(), Some(3.));

    *state.last_mut().unwrap() = f64::NAN;
    assert_eq!(stage.step(1, |_| 4., &state, &mut next, &budget).unwrap(), None);
}

#[test]
fn trima_reach_does_not_overflow() {
    assert_eq!(MaStage::new(usize::MAX, 5).unwrap().reach(), usize::MAX);
}

#[test]
fn chained_stage_declines_an_unrepresentable_state_length() {
    let budget = volas_numeric::SpillBudget::new(1 << 20);
    assert!(step_with_retained_prices(&MaStage::new(usize::MAX, 0).unwrap(), 0, 1.0, &[], &mut [], &budget).unwrap().is_none());
}
