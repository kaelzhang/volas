use crate::pass::States;
use crate::raw::indicators::{self as ind, MaStage};

const CLOSE: [f64; 10] = [1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0, 2.0];
const PERIOD: usize = 256;

#[test]
fn stochrsi_state_storage_is_bounded_by_its_rows() {
    use crate::raw::codec_test_support::capture_words;
    use crate::{IndicatorCodec, IndicatorKernel};
    use volas_core::IndicatorOptions;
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
    for matype in [1, 3, 4, 6, 8] {
        let stage = MaStage::new(PERIOD, matype).unwrap();
        let mut states = States::with_marks(vec![5]);
        let values = stage.pass(&CLOSE, 0, &mut states).unwrap();
        assert_eq!(values.len(), CLOSE.len());
        assert!(values.iter().all(|x| x.is_nan()));
        assert!(
            states.after.is_none(),
            "matype {matype}: {} allocated words",
            states.after.unwrap().capacity()
        );
        assert!(states.before.is_none() && states.points.at(5).is_none());
    }
}

#[test]
fn a_recursive_average_capture_does_not_allocate_beyond_its_rows() {
    assert!(ind::ma_state(&CLOSE, PERIOD, 1, 0).is_none());
}

#[test]
fn stochastic_capture_does_not_allocate_an_unmet_recursive_seed() {
    for stages in [&[(PERIOD, 1)][..], &[(3, 0), (PERIOD, 1)][..]] {
        assert!(
            ind::stoch_state(&CLOSE, &CLOSE, &CLOSE, 5, stages, 0).is_none(),
            "{stages:?}"
        );
    }
}

#[test]
fn smi_capture_does_not_allocate_an_unmet_recursive_seed() {
    use crate::raw::codec_test_support::capture_words;
    use crate::{IndicatorCodec, IndicatorKernel};
    use volas_core::IndicatorOptions;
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
    let c = &CLOSE[..3];
    let period = 8192;
    let captures = [
        (
            "stoch",
            ind::stoch_state(c, c, c, 3, &[(3, 0), (period, 0)], 0),
        ),
        ("dkx", ind::dkx_state(c, c, c, c, Some(period), 0)),
        ("hma", ind::hma_state(c, period, 0)),
    ];
    let allocated: Vec<_> = captures
        .into_iter()
        .filter_map(|(name, v)| v.map(|v| (name, v.capacity())))
        .collect();
    assert!(allocated.is_empty(), "{allocated:?}");
}

#[test]
fn stage_initializers_respect_the_available_rows() {
    let rows = CLOSE.len();
    let ema = MaStage::ema(8192);
    let sma = MaStage::new(8192, 0).unwrap();
    let unused = [ema.initial(rows, 0), sma.chained_initial(rows, 0)];
    assert!(
        unused.iter().all(Option::is_none),
        "cannot capture a seed or ring on {rows} rows: {:?}",
        unused
            .iter()
            .map(|state| state.as_ref().map(Vec::len))
            .collect::<Vec<_>>()
    );
}
