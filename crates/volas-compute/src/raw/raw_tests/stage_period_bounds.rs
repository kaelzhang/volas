use crate::raw::raw_tests::kernel_contract_matrix::{initial_with_retained_prices};
use crate::raw::indicators::{self as ind, MaStage};

const CLOSE: [f64; 10] = [1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0, 2.0];
const PERIOD: usize = 256;

#[test]
fn stochrsi_state_storage_is_bounded_by_its_rows() {
    use crate::raw::codec_test_support::capture_words;
    use crate::{IndicatorCodec, IndicatorKernel};
    use crate::IndicatorOptions;
    for matype in [0, 1, 2, 3, 4, 5, 6, 8] {
        let stage = MaStage::new(PERIOD, matype).unwrap();
        let kernel = IndicatorKernel::Stochastic { period: 5, stages: [Some(stage), None], rsi_period: Some(5) };
        let codec = IndicatorCodec::new(kernel.clone(), IndicatorOptions::default()).unwrap();
        let words = capture_words(kernel, &[&CLOSE], 0).unwrap();
        let max_prefix = codec.state_words_for_prefix(CLOSE.len()).unwrap();
        assert!(words.len() <= max_prefix, "matype {matype}: {} > {max_prefix}", words.len());
    }
}

#[test]
fn an_unmet_recursive_average_does_not_publish_a_period_sized_state() {
    let ws_budget = volas_core::test_support::ar7_tracked_budget();
    let mut ws = ws_budget.try_reserve(0, "indicator codec test").unwrap();
    for matype in [1, 3, 4, 6, 8] {
        let stage = MaStage::new(PERIOD, matype).unwrap();
        let values = stage.pass(&CLOSE, &mut ws).unwrap().unwrap();
        assert_eq!(values.len(), CLOSE.len());
        assert!(values.iter().all(|x| x.is_nan()));
        crate::buf::drop_vec(values, &mut ws);
    }
    drop(ws);
    volas_core::test_support::assert_ar7_reclaimed(&ws_budget, 0);
}

#[test]
fn a_recursive_average_capture_does_not_allocate_beyond_its_rows() {
    use crate::raw::codec_test_support::capture_words;
    use crate::{IndicatorCodec, IndicatorKernel};
    use crate::IndicatorOptions;
    let kernel = IndicatorKernel::MovingAverage(MaStage::new(PERIOD, 1).unwrap());
    let codec = IndicatorCodec::new(kernel.clone(), IndicatorOptions::default()).unwrap();
    let words = capture_words(kernel, &[&CLOSE], 0).unwrap();
    assert!(words.len() <= codec.state_words_for_prefix(CLOSE.len()).unwrap());
    assert!(words.len() < PERIOD);
}

#[test]
fn stochastic_capture_does_not_allocate_an_unmet_recursive_seed() {
    use crate::raw::codec_test_support::capture_words;
    use crate::{IndicatorCodec, IndicatorKernel};
    use crate::IndicatorOptions;
    for period in [PERIOD, 4096] {
        for stages in [
            [MaStage::new(period, 1), None],
            [MaStage::new(3, 0), MaStage::new(period, 1)],
        ] {
            let kernel = IndicatorKernel::Stochastic { period: 5, stages, rsi_period: None };
            let codec = IndicatorCodec::new(kernel.clone(), IndicatorOptions::default()).unwrap();
            let words = capture_words(kernel, &[&CLOSE, &CLOSE, &CLOSE], 0).unwrap();
            assert!(words.len() <= codec.state_words_for_prefix(CLOSE.len()).unwrap());
            if period > PERIOD {
                assert!(words.len() < period, "{stages:?}: {} >= {period}", words.len());
            }
        }
    }
}

#[test]
fn smi_capture_does_not_allocate_an_unmet_recursive_seed() {
    use crate::raw::codec_test_support::capture_words;
    use crate::{IndicatorCodec, IndicatorKernel};
    use crate::IndicatorOptions;
    for (d, signal) in [(PERIOD, None), (3, Some(PERIOD))] {
        let kernel = IndicatorKernel::StochasticMomentum { period: 5, smoothing: d, signal };
        let codec = IndicatorCodec::new(kernel.clone(), IndicatorOptions::default()).unwrap();
        let words = capture_words(kernel, &[&CLOSE, &CLOSE, &CLOSE], 0).unwrap();
        assert!(words.len() <= codec.state_words_for_prefix(CLOSE.len()).unwrap());
        assert!(words.len() < PERIOD, "{d}, {signal:?}: {} >= {PERIOD}", words.len());
    }
}

#[test]
fn short_histories_do_not_allocate_period_sized_state() {
    use crate::raw::codec_test_support::capture_words;
    use crate::IndicatorKernel;
    let c = &CLOSE[..3];
    let period = 8192;
    for (name, kernel, inputs) in [
        ("stoch", IndicatorKernel::Stochastic { period: 3, stages: [MaStage::new(3, 0), MaStage::new(period, 0)], rsi_period: None }, vec![c, c, c]),
        ("dkx", IndicatorKernel::FiniteComposition(ind::FiniteComposition::dkx(Some(period)).unwrap()), vec![c, c, c, c]),
        ("hma", IndicatorKernel::FiniteComposition(ind::FiniteComposition::hma(period).unwrap()), vec![c]),
    ] {
        let words = capture_words(kernel, &inputs, 0).unwrap();
        assert!(words.len() < period, "{name}: {} >= {period}", words.len());
    }
}

#[test]
fn stage_initializers_respect_the_available_rows() {
    let rows = CLOSE.len();
    let ema = MaStage::ema(8192);
    let sma = MaStage::new(8192, 0).unwrap();
    let unused = [ema.initial(rows, 0), initial_with_retained_prices(&sma, rows, 0)];
    assert!(
        unused.iter().all(Option::is_none),
        "cannot capture a seed or ring on {rows} rows: {:?}",
        unused
            .iter()
            .map(|state| state.as_ref().map(Vec::len))
            .collect::<Vec<_>>()
    );
}
