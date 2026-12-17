//! The public kernels at inputs outside their domain — a zero period, limits out of
//! order, a state of another shape, inputs of unequal length: a column of missing
//! values or a declined step, never a panic or an invented value.

use crate::raw::raw_tests::kernel_contract_matrix::{capture_ppo_steps};
use crate::indicators;
use crate::raw::indicators as ind;
use crate::raw::kernels;
use volas_core::{Column, MemoryBudget};
use crate::IndicatorOptions;

fn bars(n: usize) -> [Vec<f64>; 4] {
    let wave = |i: usize, k: usize| 100.0 + 9.0 * ((i * (k + 3)) as f64 * 0.37).sin() + (i % 7) as f64;
    let close: Vec<f64> = (0..n).map(|i| wave(i, 0)).collect();
    let high = close.iter().map(|c| c + 2.0).collect();
    let low = close.iter().map(|c| c - 2.0).collect();
    let volume = (0..n).map(|i| 500.0 + wave(i, 1)).collect();
    [high, low, close, volume]
}

fn all_missing(values: &[f64], rows: usize) -> bool {
    values.len() == rows && values.iter().all(|x| x.is_nan())
}

#[test]
fn a_zero_period_is_a_column_of_missing_values() {
    let [h, l, c, v] = bars(40);
    let (hc, lc, cc, vc) = (Column::f64(h), Column::f64(l), Column::f64(c.clone()), Column::f64(v));
    let opt = IndicatorOptions::default();
    let mut budget = MemoryBudget::host_default();
    for direction in [false, true] {
        assert!(indicators::supertrend(&hc, &lc, &cc, 0, 3.0, direction, opt, &mut budget).is_err(), "supertrend");
    }
    for (fast, slow) in [(0, 10), (3, 0), (0, 0)] {
        assert!(indicators::adosc(&hc, &lc, &cc, &vc, fast, slow, opt, &mut budget).is_err(), "adosc:{fast},{slow}");
    }
    let ws = crate::raw::codec_test_support::workspace();
    assert!(all_missing(&kernels::ewma_with_init_in(&c, 0, 50.0, &ws, 0).unwrap(), 40), "ewma_with_init");
    for (k, d, signal) in [(5, 0, None), (0, 3, None), (5, 3, Some(0)), (0, 0, Some(0))] {
        assert!(crate::IndicatorCodec::new(
            crate::IndicatorKernel::StochasticMomentum { period: k, smoothing: d, signal },
            opt,
        ).is_err(), "stoch_momentum:{k},{d},{signal:?}");
    }
    assert!(indicators::stoch_momentum(&hc, &lc, &cc, 5, 0, opt, &mut budget).is_err());
    assert!(indicators::stoch_momentum_signal(&hc, &lc, &cc, 5, 3, 0, opt, &mut budget).is_err());
}

#[test]
fn mavp_rejects_reversed_bounds_and_clamps_admitted_selectors() {
    assert!(crate::IndicatorCodec::new(crate::IndicatorKernel::Mavp {
        min_period: 10, max_period: 2, matype: crate::resume::MaKind::from_matype(0).unwrap(),
    }, crate::IndicatorOptions::default()).is_err());
    assert_eq!(crate::resume::params::mavp_period(5.0, 2, 10), Some(5));
    assert_eq!(crate::resume::params::mavp_period(50.0, 2, 10), Some(10));
    assert_eq!(crate::resume::params::mavp_period(f64::NAN, 2, 10), None);
    // limits past the int64 range clamp like any other
    assert_eq!(crate::resume::params::mavp_period(5.0, 1, usize::MAX), Some(5));
    assert_eq!(crate::resume::params::mavp_period(1e300, 1, usize::MAX), Some(usize::MAX));
}

#[test]
fn a_step_declines_a_state_of_another_shape_at_every_row() {
    use crate::raw::codec_test_support::{capture_words, resume_one};
    let [h, l, c, v] = bars(40);
    let _ = (l, v);
    let kernel = crate::IndicatorKernel::Beta { period: 5 };
    let right = capture_words(kernel.clone(), &[&c[..1], &h[..1]], 0).unwrap();
    for row in [0, 1, 20] {
        for len in [0, 1, 3, 40] {
            if len != right.len() {
                let state = vec![0.0; len];
                assert!(resume_one(kernel.clone(), &[&c, &h], 0, row, &state).is_err(), "beta row {row} state {len}");
            }
        }
    }
}

#[test]
fn inputs_of_unequal_length_are_rejected_before_observation() {
    use crate::indicators;
    use volas_core::{Column, MemoryBudget, Validity, VolasError};
    use crate::IndicatorOptions;
    let long = Column::f64_with(vec![1.0, f64::NAN, 3.0, 4.0],
        Validity::from_valid_iter(4, [true, false, true, true]).unwrap()).unwrap();
    let short = Column::f64(vec![1.0, 2.0]);
    for [x, y] in [[&long, &short], [&short, &long]] {
        let mut budget = MemoryBudget::host_default();
        assert!(matches!(indicators::obv(x, y, IndicatorOptions::default(), &mut budget), Err(VolasError::Shape(_))));
        assert_eq!(budget.committed(), 0);
    }

    let aligned = Column::f64_with(vec![1.0, 2.0], Validity::from_valid_iter(2, [true, false]).unwrap()).unwrap();
    for [x, y] in [[&aligned, &short], [&short, &aligned]] {
        let output = indicators::obv(x, y, IndicatorOptions::default(), &mut MemoryBudget::host_default()).unwrap();
        assert_eq!((0..2).filter(|&i| output.is_valid(i)).count(), 1);
        assert_eq!(output.get_f64(0), 1.0);
    }
}

#[test]
fn a_hilbert_resume_declines_a_state_outside_the_cycle_range() {
    use crate::raw::codec_test_support::{capture_words_with, resume_batch_with};
    use crate::{IndicatorCodec, IndicatorKernel};
    use volas_core::NanPolicy;
    use crate::IndicatorOptions;
    let omit = IndicatorOptions { nan_policy: NanPolicy::Omit, ..IndicatorOptions::default() };
    let price: Vec<f64> = (0..200).map(|i| 100.0 + 9.0 * (i as f64 * 0.3).sin() + (i % 5) as f64).collect();
    let dcp_k = IndicatorKernel::Hilbert { line: ind::HilbertLine::DcPhase, second: false };
    let state = capture_words_with(dcp_k.clone(), omit, &[&price[..150]], 0).unwrap();
    assert!(resume_batch_with(dcp_k.clone(), omit, &[&price], 0, 150, &state).is_ok());
    // Core state sits at HEADER(31) + HilbertActivity::HEAD(55) = 86; cycle-period words are 45 and 46.
    const CORE_OFF: usize = 31 + 55;
    assert!((6.0..=50.0).contains(&state[CORE_OFF + 45]) && (6.0..=50.0).contains(&state[CORE_OFF + 46]));
    for line in [ind::HilbertLine::DcPhase, ind::HilbertLine::Sine, ind::HilbertLine::TrendLine, ind::HilbertLine::DcPeriod] {
        let kernel = IndicatorKernel::Hilbert { line, second: false };
        let codec = IndicatorCodec::new(kernel.clone(), omit).unwrap();
        let base = capture_words_with(kernel.clone(), omit, &[&price[..150]], 0).unwrap();
        for bad in [51.0, 1e6, f64::INFINITY, f64::NEG_INFINITY, -100.0, 0.0] {
            for word in [45, 46] {
                let mut broken = base.clone();
                broken[CORE_OFF + word] = bad;
                assert!(codec.inspect_words(broken.len(), |i| broken[i]).is_err(), "word {word} = {bad}");
                assert!(resume_batch_with(kernel.clone(), omit, &[&price], 0, 150, &broken).is_err(), "word {word} = {bad}");
            }
        }
    }
}

/// Words of any length other than a codec's own checkpoint width are declined without
/// mutating caller buffers, while a captured checkpoint of the codec's own length resumes.
#[test]
fn a_resume_declines_a_state_of_another_length() {
    use crate::raw::codec_test_support::{capture_words, resume_batch, workspace};
    use crate::{IndicatorCodec, IndicatorKernel as K};
    use crate::{Clock, IndicatorOptions};
    let [h, l, c, v] = bars(60);
    let (h, l, c, v) = (&h[..], &l[..], &c[..], &v[..]);
    let from = 40;
    let ws = workspace();
    let entries: Vec<(&str, K, Vec<&[f64]>)> = vec![
        ("ad", K::CumulativeVolume(ind::CumulativeVolume::Ad), vec![h, l, c, v]),
        ("adosc", K::CumulativeVolume(ind::CumulativeVolume::AdOsc { fast: 3, slow: 10 }), vec![h, l, c, v]),
        ("asi", K::AccumulativeSwing { limit: 3.0 }, vec![c, h, l, c]),
        ("dema", K::MovingAverage(ind::MaStage::new(5, 3).unwrap()), vec![c]),
        ("efi", K::ElderForce { period: 5 }, vec![c, v]),
        ("ema", K::Smoothing(ind::SmoothingCodec::ema(5)), vec![c]),
        ("macd", K::Macd { fast: 3, slow: 6, signal: None, histogram: false }, vec![c]),
        ("macd_signal", K::Macd { fast: 3, slow: 6, signal: Some(4), histogram: true }, vec![c]),
        ("obv", K::CumulativeVolume(ind::CumulativeVolume::Obv), vec![c, v]),
        ("smma", K::Smoothing(ind::SmoothingCodec::wilder(5)), vec![c]),
        ("t3", K::Tillson { period: 5, vfactor: 0.7 }, vec![c]),
        ("tema", K::MovingAverage(ind::MaStage::new(5, 4).unwrap()), vec![c]),
        ("trix", K::Trix { period: 5 }, vec![c]),
        ("tsi", K::Tsi { long: 6, short: 3 }, vec![c]),
        ("wad", K::CumulativeVolume(ind::CumulativeVolume::Wad), vec![h, l, c]),
        ("sar", K::Sar { acceleration: 0.02, maximum: 0.2 }, vec![h, l]),
        ("sarext", K::SarExt { start_value: 0.0, offset_on_reverse: 0.0, long: [0.02, 0.02, 0.2], short: [0.02, 0.02, 0.2] }, vec![h, l]),
        ("supertrend", K::Volatility(ind::VolatilityCodec::supertrend(5, 3.0, false)), vec![h, l, c]),
    ];
    for (name, kernel, inputs) in entries {
        let head: Vec<&[f64]> = inputs.iter().map(|s| &s[..from]).collect();
        let own = capture_words(kernel.clone(), &head, 0).unwrap();
        let (tail, next) = resume_batch(kernel.clone(), &inputs, 0, from, &own).unwrap();
        assert_eq!((next.len(), tail.len()), (own.len(), 60 - from), "{name}: own width");
        let codec = IndicatorCodec::new(kernel.clone(), IndicatorOptions::default()).unwrap();
        for len in [0, 1, own.len() - 1, own.len() + 1] {
            let bad = vec![1.0; len];
            assert!(resume_batch(kernel.clone(), &inputs, 0, from, &bad).is_err(), "{name}: {len} words");
            if codec.ring_node_count().unwrap() == 0 {
                let mut cand = vec![7.0; len];
                let row_vals: Vec<Option<f64>> = inputs.iter().map(|s| Some(s[from])).collect();
                assert!(codec.advance_scalar_words(&bad, &mut cand, from, &row_vals.iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &ws).is_err());
                assert_eq!(cand, vec![7.0; len], "{name}: {len} words mutated");
            }
        }
    }
}

/// A carried count is a whole number of rows; a state naming any other is declined at
/// the step that receives it, before a counter is advanced from it.
#[test]
fn a_step_declines_a_count_that_is_not_one() {
    use crate::raw::codec_test_support::{capture_words_with, resume_one_with};
    use crate::IndicatorKernel as K;
    let [h, l, c, v] = bars(40);
    let row = 20;
    let prop = IndicatorOptions { nan_policy: volas_core::NanPolicy::Propagate, ..IndicatorOptions::default() };
    let hostile = [-1.0, 0.5, f64::NAN, f64::INFINITY, 1.8446744073709552e19, 9007199254740994.0];
    let var_k = K::WindowReduction { period: 5, reduction: volas_core::Reduction::Var { ddof: 0 } };
    let correl_k = K::Correlation { period: 5 };
    let linreg_k = K::LinearRegression { period: 5, line: ind::LinregLine::Slope };
    let cog_k = K::CenterOfGravity { period: 5 };
    let sma_k = K::MovingAverage(ind::MaStage::new(5, 0).unwrap());
    let wma_k = K::MovingAverage(ind::MaStage::new(5, 2).unwrap());
    let cci_k = K::CommodityChannel { period: 5 };
    for bad in hostile {
        for (name, kernel) in [("var", &var_k), ("linreg", &linreg_k), ("cog", &cog_k), ("sma", &sma_k), ("wma", &wma_k)] {
            let base = capture_words_with(kernel.clone(), prop, &[&c[..row]], 0).unwrap();
            for word in [0, 1, 2, 3, base.len() - 1] {
                let mut state = base.clone();
                state[word] = bad;
                assert!(resume_one_with(kernel.clone(), prop, &[&c], 0, row, &state).is_err(), "{name}: word {word} = {bad}");
            }
        }
    }
    // Codec resume over a gap vs clean head still succeeds cleanly without underflow.
    let (mut gap, mut late) = (c.clone(), c.clone());
    gap[row - 5] = f64::NAN;
    late[row - 4] = f64::NAN;
    for kernel in [var_k, linreg_k, cog_k, sma_k, wma_k] {
        let st = capture_words_with(kernel.clone(), prop, &[&gap[..row]], 0).unwrap();
        assert!(resume_one_with(kernel, prop, &[&gap], 0, row, &st).is_ok());
    }
    let st = capture_words_with(correl_k.clone(), prop, &[&gap[..row], &h[..row]], 0).unwrap();
    assert!(resume_one_with(correl_k, prop, &[&gap, &h], 0, row, &st).is_ok());
    let st = capture_words_with(cci_k.clone(), prop, &[&h[..row], &l[..row], &late[..row]], 0).unwrap();
    assert!(resume_one_with(cci_k, prop, &[&h, &l, &late], 0, row, &st).is_ok());
    let _ = v;
}

#[test]
fn keltner_resumes_decline_invalid_extents() {
    use crate::raw::codec_test_support::{capture_words, resume_batch, resume_one};
    use crate::IndicatorKernel as K;
    let data = [1.0, 2.0, 3.0];
    let band_k = K::Volatility(ind::VolatilityCodec::keltner(2, 2, 2.0, true));
    let width_k = K::Volatility(ind::VolatilityCodec::width(2, 2, 2.0));
    let band_st = capture_words(band_k.clone(), &[&data[..2], &data[..2], &data[..2]], 0).unwrap();
    let width_st = capture_words(width_k.clone(), &[&data[..2], &data[..2], &data[..2]], 0).unwrap();
    for (h, l, c, from) in [(&data[..], &data[..], &data[..], 4), (&data[..], &data[..1], &data[..2], 2)] {
        assert!(resume_batch(band_k.clone(), &[h, l, c], 0, from, &band_st).is_err());
        assert!(resume_batch(width_k.clone(), &[h, l, c], 0, from, &width_st).is_err());
        assert!(resume_one(width_k.clone(), &[h, l, c], 0, from, &width_st).is_err());
    }
}

#[test]
fn sar_resume_reads_only_the_tail_after_the_validated_state() {
    use crate::raw::codec_test_support::{capture_words, resume_batch_with};
    use crate::IndicatorKernel as K;
    use volas_core::NanPolicy;
    use crate::IndicatorOptions;
    let data = [1.0, 1.0, 1.0, 1.0, f64::NAN];
    let sar_k = K::Sar { acceleration: 0.02, maximum: 0.2 };
    let prop = IndicatorOptions { nan_policy: NanPolicy::Propagate, ..IndicatorOptions::default() };
    let state = capture_words(sar_k.clone(), &[&data[..4], &data[..4]], 0).unwrap();
    let (empty, unchanged) = resume_batch_with(sar_k.clone(), prop, &[&data[..4], &data[..4]], 0, 4, &state).unwrap();
    assert_eq!(unchanged, state);
    assert!(empty.is_empty());
    let (tail, next) = resume_batch_with(sar_k, prop, &[&data, &data], 0, 4, &state).unwrap();
    assert_eq!(tail.len(), 1);
    assert_eq!(next.len(), state.len());
}

#[test]
fn adxr_declines_past_the_end() {
    let codec = crate::IndicatorCodec::new(
        crate::IndicatorKernel::Directional { line: ind::DirectionalLine::Adxr, period: 2 },
        crate::IndicatorOptions::default(),
    )
    .unwrap();
    let ws = super::test_ws(1 << 14);
    assert!(codec.restore(&[1.; 6], &ws).is_err());
}

#[test]
fn index_resume_declines_an_overflowing_last_position() {
    use crate::raw::codec_test_support::resume_batch;
    use crate::IndicatorKernel as K;
    let data = [1., 2., 3.];
    assert!(resume_batch(K::ExtremeIndex { period: 1, maximum: true }, &[&data], usize::MAX - 1, 1, &[0., 1.]).is_err());
    assert!(resume_batch(K::ExtremeIndex { period: 1, maximum: false }, &[&data], usize::MAX - 1, 1, &[0., 1.]).is_err());
}

#[test]
fn extrema_capture_declines_an_overflowing_last_position() {
    use crate::raw::codec_test_support::capture_words;
    use crate::IndicatorKernel as K;
    let data = [1.0; 3];
    for maximum in [true, false] {
        assert!(capture_words(K::ExtremeIndex { period: 1, maximum }, &[&data], usize::MAX - 1).is_err());
    }
}

#[test]
fn atr_and_smi_capture_decline_unequal_slices() {
    use crate::raw::codec_test_support::capture_words;
    use crate::IndicatorKernel as K;
    let data = [1., 2., 3., 4.];
    let short = [1.];
    for (name, kernel, inputs) in [
        ("atr", K::Volatility(ind::VolatilityCodec::atr(2)), [&data[..], &short[..], &data[..]]),
        ("keltner", K::Volatility(ind::VolatilityCodec::keltner(2, 2, 2.0, true)), [&data[..], &data[..], &short[..]]),
        ("smi", K::StochasticMomentum { period: 2, smoothing: 2, signal: None }, [&data[..], &short[..], &data[..]]),
    ] {
        assert!(capture_words(kernel, &inputs, 0).is_err(), "{name}");
    }
}

#[test]
fn recursive_ppo_declines_extreme_positions_without_panicking() {
    let ws = crate::raw::codec_test_support::workspace();

    for matype in [1, 3, 4, 6, 7, 8] {
        let ppo_id = ind::RecursivePpo::new(1, 2, matype).unwrap();
        let ppo_pair = ind::RecursivePpo::new(2, 3, matype).unwrap();

        // Batch pass at usize::MAX (finite near-decay input triggering wide_pass):
        // must yield NaN without panicking.
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ppo_id.pass(&[1e-300], usize::MAX, false, &ws).unwrap()
        }));
        let values = res.unwrap_or_else(|_| panic!("matype {matype}: pass panicked at usize::MAX"));
        assert!(all_missing(&values, 1), "matype {matype}: {values:?}");

        let res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ppo_pair.pass(&[1.0, 2.0], usize::MAX - 1, false, &ws).unwrap()
        }));
        let values2 = res2.unwrap_or_else(|_| panic!("matype {matype}: pass panicked at usize::MAX - 1"));
        assert!(all_missing(&values2, 2), "matype {matype}: {values2:?}");

        // State capture at extreme positions must decline, for both finite and missing inputs.
        assert!(capture_ppo_steps(ppo_id, &[1e-300], usize::MAX).is_none(), "matype {matype}: state finite at usize::MAX");
        assert!(capture_ppo_steps(ppo_pair, &[f64::NAN; 20], usize::MAX - 19).is_none(), "matype {matype}: state missing at usize::MAX");

        // Step at usize::MAX must decline unconditionally (finite AND missing inputs), leaving next untouched.
        let seed: Vec<f64> = (0..40).map(|i| 10.0 + (i % 5) as f64).collect();
        for ppo in [ppo_id, ppo_pair] {
            let state = capture_ppo_steps(ppo, &seed, 0).unwrap();
            for input in [1.0, 1e-300, f64::NAN, f64::INFINITY] {
                let mut next = vec![42.0; state.len()];
                assert_eq!(ppo.step(input, usize::MAX, &state, &mut next, &volas_numeric::SpillBudget::new(1 << 20)).unwrap(), None,
                    "matype {matype}: step({input}, usize::MAX) should decline");
                assert_eq!(next, vec![42.0; state.len()],
                    "matype {matype}: step({input}, usize::MAX) mutated next");
            }
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn mavp_period_keeps_unsigned_bounds() {
    let p = (i64::MAX as usize) + 1;
    assert_eq!(crate::resume::params::mavp_period(1.0, p, p), Some(p));
    assert_eq!(crate::resume::params::mavp_period(p as f64, 1, usize::MAX), Some(p));
    assert_eq!(crate::resume::params::mavp_period(1e300, 1, usize::MAX), Some(usize::MAX));
    assert_eq!(crate::resume::params::mavp_period(-5.0, 2, 10), Some(2));
    assert_eq!(crate::resume::params::mavp_period(-5.0, p, usize::MAX), Some(p));
    assert_eq!(crate::resume::params::mavp_period(7.9, 2, 10), Some(7));
    assert_eq!(crate::resume::params::mavp_period(f64::NAN, 2, 10), None);
    assert_eq!(crate::resume::params::mavp_period(f64::INFINITY, 2, 10), Some(10));
    assert_eq!(crate::resume::params::mavp_period(f64::NEG_INFINITY, 2, 10), Some(2));
    assert!(crate::IndicatorCodec::new(crate::IndicatorKernel::Mavp {
        min_period: p, max_period: p - 1, matype: crate::resume::MaKind::from_matype(0).unwrap(),
    }, crate::IndicatorOptions::default()).is_err());
}

fn bad_sarext_param_sets() -> Vec<(&'static str, [f64; 8])> {
    let ok = [0.0, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2];
    let mut sets = vec![(
        "negative long accel with large offset",
        [-1e308, 1e308, -1e308, 0.0, -1e308, 0.02, 0.02, 0.2],
    )];
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut p = ok;
        p[0] = bad;
        sets.push(("non-finite start_value", p));
    }
    let labels = [
        "offset_on_reverse",
        "accel_init_long",
        "accel_long",
        "accel_max_long",
        "accel_init_short",
        "accel_short",
        "accel_max_short",
    ];
    for (idx, label) in labels.into_iter().enumerate() {
        for bad in [-0.02, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut p = ok;
            p[idx + 1] = bad;
            sets.push((label, p));
        }
    }
    sets
}

fn bad_sarext_resume_param_sets() -> Vec<(&'static str, [f64; 7])> {
    let ok = [0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2];
    let mut sets = vec![(
        "negative long accel with large offset",
        [1e308, -1e308, 0.0, -1e308, 0.02, 0.02, 0.2],
    )];
    let labels = [
        "offset_on_reverse",
        "accel_init_long",
        "accel_long",
        "accel_max_long",
        "accel_init_short",
        "accel_short",
        "accel_max_short",
    ];
    for (idx, label) in labels.into_iter().enumerate() {
        for bad in [-0.02, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut p = ok;
            p[idx] = bad;
            sets.push((label, p));
        }
    }
    sets
}

#[test]
fn sarext_raw_series_entries_decline_invalid_parameters_without_panicking() {
    use crate::raw::indicators::test_support::{budget, col, prop_options};

    let high = col(&[1e308; 12]);
    let low = col(&[1e308; 12]);
    let opt = prop_options();
    for (label, p) in bad_sarext_param_sets() {
        assert!(
            indicators::sarext(&high, &low, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], opt, &mut budget()).is_err(),
            "indicators::sarext accepted {label}: {p:?}"
        );
    }
}

#[test]
fn sarext_raw_state_and_resume_entries_decline_invalid_parameters() {
    use crate::{IndicatorCodec, IndicatorKernel as K};
    use crate::IndicatorOptions;
    let opts = IndicatorOptions::default();
    for (label, p) in bad_sarext_param_sets() {
        let kernel = K::SarExt { start_value: p[0], offset_on_reverse: p[1], long: [p[2], p[3], p[4]], short: [p[5], p[6], p[7]] };
        assert!(IndicatorCodec::new(kernel, opts).is_err(), "SarExt accepted {label}: {p:?}");
    }
    for (label, p) in bad_sarext_resume_param_sets() {
        let kernel = K::SarExt { start_value: 0.0, offset_on_reverse: p[0], long: [p[1], p[2], p[3]], short: [p[4], p[5], p[6]] };
        assert!(IndicatorCodec::new(kernel, opts).is_err(), "SarExt resume accepted {label}: {p:?}");
    }
}

#[test]
fn sarext_complete_entries_decline_invalid_parameters() {
    use crate::raw::indicators::test_support::{budget, col, prop_options};
    let clean = [1e308; 12];
    let mut gapped = clean;
    gapped[2] = f64::NAN;
    let opt = prop_options();
    for (label, p) in bad_sarext_param_sets() {
        for low in [&clean[..], &gapped[..]] {
            assert!(
                indicators::sarext(&col(&clean), &col(low), p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], opt, &mut budget()).is_err(),
                "sarext accepted {label}: {p:?}"
            );
        }
    }
}

#[test]
fn sarext_wide_exponent_overflow_on_raw_missing_prices_propagates_instead_of_panicking() {
    use crate::raw::codec_test_support::{capture_words, workspace};
    use crate::raw::indicators::test_support::{budget, col, prop_options, values};
    use crate::{IndicatorCodec, IndicatorKernel as K};
    use crate::{Clock, IndicatorOptions};

    let opt = prop_options();
    let high = [1e308, 1e308, 1e308, 1.5e308, 1.5e308, 1.5e308, 1.5e308, 1.5e308, 1.5e308, 1.5e308, 1.5e308, 1.5e308];
    let low = [1e308, 1e308, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN];

    let full = values(indicators::sarext(&col(&high), &col(&low), -1e308, 1e308, 0.0, 1e308, 1e308, 0.02, 0.02, 0.2, opt, &mut budget()).unwrap());
    assert_eq!(full.len(), high.len());
    assert!(full[0].is_nan());
    assert_eq!(full[1], f64::NEG_INFINITY);
    assert!(full[2..].iter().all(|v| v.is_nan()));

    let inf_ep_h = [1e308, 1e308, 1e308];
    let inf_ep_l = [1e308, f64::NEG_INFINITY, 1e308];
    let inf_ep = values(indicators::sarext(&col(&inf_ep_h), &col(&inf_ep_l), 1e308, 1e308, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, opt, &mut budget()).unwrap());
    assert_eq!(inf_ep.len(), 3);
    assert!(inf_ep[0].is_nan() && inf_ep[1] == f64::NEG_INFINITY && inf_ep[2].is_nan());

    let unit_h = [1e300, 1e300 + 1e295, 1e300 + 2e295];
    let unit_l = [1e300, 1e300, 1e300 + 1e295];
    let unit = values(indicators::sarext(&col(&unit_h), &col(&unit_l), -1e300, 1e100, 1.0, 0.0, 1.0, 0.02, 0.02, 0.2, opt, &mut budget()).unwrap());
    assert_eq!(unit[2], 1e300);

    let bh = [10.0, 12.0, 14.0, 9.0, 8.0, 15.0];
    let bl = [8.0, 9.0, 11.0, 7.0, 6.0, 12.0];
    let general = values(indicators::sarext(&col(&bh), &col(&bl), 0.0, 0.05, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, opt, &mut budget()).unwrap());
    assert!(general[1..].iter().all(|v| v.is_finite()));

    // Short `next` slice is declined before stepping for both Sar and SarExt codecs.
    let ws = workspace();
    let sar_k = K::Sar { acceleration: 0.02, maximum: 0.2 };
    let ext_k = K::SarExt { start_value: 0.0, offset_on_reverse: 0.0, long: [0.02, 0.02, 0.2], short: [0.02, 0.02, 0.2] };
    let sar_valid = capture_words(sar_k.clone(), &[&bh[..2], &bl[..2]], 0).unwrap();
    let ext_valid = capture_words(ext_k.clone(), &[&bh[..2], &bl[..2]], 0).unwrap();
    let sar_codec = IndicatorCodec::new(sar_k, IndicatorOptions::default()).unwrap();
    let ext_codec = IndicatorCodec::new(ext_k, IndicatorOptions::default()).unwrap();
    let mut short = [42.0; 5];
    assert!(sar_codec.advance_scalar_words(&sar_valid, &mut short, 2, &[Some(bh[2]), Some(bl[2])].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &ws).is_err());
    assert!(ext_codec.advance_scalar_words(&ext_valid, &mut short, 2, &[Some(bh[2]), Some(bl[2])].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &ws).is_err());
    assert_eq!(short, [42.0; 5]);
}

#[test]
fn sar_raw_and_complete_entries_decline_invalid_parameters() {
    use crate::{IndicatorCodec, IndicatorKernel as K};
    use crate::IndicatorOptions;
    let high = [10.0, 12.0, 14.0, 13.0, 15.0];
    let low = [8.0, 9.0, 11.0, 10.0, 12.0];
    let mut gapped_low = low;
    gapped_low[2] = f64::NAN;

    let bad_pairs = [
        (-0.02, 0.2),
        (0.02, -0.2),
        (f64::NAN, 0.2),
        (0.02, f64::NAN),
        (f64::INFINITY, 0.2),
        (0.02, f64::INFINITY),
        (f64::NEG_INFINITY, 0.2),
        (0.02, f64::NEG_INFINITY),
    ];

    let hc = Column::f64(high.to_vec());
    let lc = Column::f64(low.to_vec());
    let glc = Column::f64(gapped_low.to_vec());
    let opt = IndicatorOptions::default();
    let mut budget = MemoryBudget::host_default();
    for (acc, max) in bad_pairs {
        assert!(IndicatorCodec::new(K::Sar { acceleration: acc, maximum: max }, opt).is_err());
        for l in [&lc, &glc] {
            assert!(indicators::sar(&hc, l, acc, max, opt, &mut budget).is_err(), "sar({acc}, {max})");
        }
    }
}
