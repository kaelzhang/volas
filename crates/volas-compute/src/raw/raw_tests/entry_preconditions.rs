//! The public kernels at inputs outside their domain — a zero period, limits out of
//! order, a state of another shape, inputs of unequal length: a column of missing
//! values or a declined step, never a panic or an invented value.

use crate::raw::indicators as ind;
use crate::raw::kernels;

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
    for direction in [false, true] {
        assert!(all_missing(&ind::supertrend(&h, &l, &c, 0, 3.0, direction), 40), "supertrend");
    }
    for (fast, slow) in [(0, 10), (3, 0), (0, 0)] {
        assert!(all_missing(&ind::adosc(&h, &l, &c, &v, fast, slow), 40), "adosc:{fast},{slow}");
    }
    let ws = crate::raw::codec_test_support::workspace();
    assert!(all_missing(&kernels::ewma_with_init_in(&c, 0, 50.0, &ws, 0).unwrap(), 40), "ewma_with_init");
    for (k, d, signal) in [(5, 0, None), (0, 3, None), (5, 3, Some(0)), (0, 0, Some(0))] {
        assert!(all_missing(&ind::stoch_momentum_pass(&h, &l, &c, k, d, signal, &mut ()), 40), "stoch_momentum:{k},{d},{signal:?}");
    }
    assert!(all_missing(&ind::stoch_momentum(&h, &l, &c, 5, 0), 40));
    assert!(all_missing(&ind::stoch_momentum_signal(&h, &l, &c, 5, 3, 0), 40));
}

#[test]
fn mavp_limits_out_of_order_select_no_period() {
    assert_eq!(ind::mavp_period(5.0, 10, 2), None);
    assert_eq!(ind::mavp_period(5.0, 2, 10), Some(5));
    assert_eq!(ind::mavp_period(50.0, 2, 10), Some(10));
    assert_eq!(ind::mavp_period(f64::NAN, 2, 10), None);
    // limits past the int64 range clamp like any other
    assert_eq!(ind::mavp_period(5.0, 1, usize::MAX), Some(5));
    assert_eq!(ind::mavp_period(1e300, 1, usize::MAX), Some(usize::MAX));
}

#[test]
fn a_step_declines_a_state_of_another_shape_at_every_row() {
    let [h, l, c, v] = bars(40);
    let _ = (l, v);
    for row in [0, 1, 20] {
        for len in [0, 1, 3, 40] {
            let state = vec![0.0; len];
            let mut right = ind::beta_state(&c[..1], &h[..1], 5, 0).unwrap();
            if len != right.len() {
                assert_eq!(ind::beta_step(&c, &h, 5, row, &state, &mut right), None, "beta row {row} state {len}");
            }
        }
    }
}

#[test]
fn inputs_of_unequal_length_are_rejected_before_observation() {
    use crate::indicators;
    use volas_core::{Column, IndicatorOptions, MemoryBudget, Validity, VolasError};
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
    use volas_core::{IndicatorOptions, NanPolicy};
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
    use volas_core::{Clock, IndicatorOptions};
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
                assert!(codec.advance_words(&bad, &mut cand, from, &row_vals, Clock::Observations, &ws).is_err());
                assert_eq!(cand, vec![7.0; len], "{name}: {len} words mutated");
            }
        }
    }
}

/// A carried count is a whole number of rows; a state naming any other is declined at
/// the step that receives it, before a counter is advanced from it.
#[test]
fn a_step_declines_a_count_that_is_not_one() {
    let [h, l, c, v] = bars(40);
    let row = 20;
    let hostile = [-1.0, 0.5, f64::NAN, f64::INFINITY, 1.8446744073709552e19, 9007199254740994.0];
    let own = ind::var_state(&c[..row], 5, 0).unwrap();
    let mut next = own.clone();
    assert!(ind::var_step(&c, 5, None, row, &own, &mut next).is_some());
    for bad in hostile {
        for word in [4, 5] {
            let mut state = own.clone();
            state[word] = bad;
            assert!(ind::var_step(&c, 5, None, row, &state, &mut next).is_none(), "var: word {word} = {bad}");
        }
        let mut state = ind::linreg_state(&c[..row], 5, 0).unwrap();
        for word in [4, 5, 6] {
            let kept = std::mem::replace(&mut state[word], bad);
            let mut next = state.clone();
            assert!(ind::linreg_step(&c, 5, ind::LinregLine::Slope, row, &state, &mut next).is_none(), "linreg: word {word} = {bad}");
            state[word] = kept;
        }
        let mut state = ind::cog_state(&c[..row], 5, 0).unwrap();
        for word in [4, 5] {
            let kept = std::mem::replace(&mut state[word], bad);
            let mut next = state.clone();
            assert!(ind::cog_step(&c, 5, row, &state, &mut next).is_none(), "cog: word {word} = {bad}");
            state[word] = kept;
        }
        for matype in [0, 2] {
            let mut state = ind::ma_state(&c[..row], 5, matype, 0).unwrap();
            let last = state.len() - 1;
            for word in [last - 1, last] {
                let kept = std::mem::replace(&mut state[word], bad);
                let mut next = state.clone();
                assert!(ind::ma_step(&c, 5, matype, row, &state, &mut next).is_none(), "ma {matype}: word {word} = {bad}");
                state[word] = kept;
            }
        }
    }
    // a state counting no missing row against one that leaves its window is not that
    // window's state: declined, never counted below zero. `gap` loses the row a kernel
    // that drops before it reads retires at `row`; `late` the row one that reads first does.
    let (mut gap, mut late) = (c.clone(), c.clone());
    gap[row - 5] = f64::NAN;
    late[row - 4] = f64::NAN;
    let clean = |state: Option<Vec<f64>>| state.unwrap();
    let (mut n2, mut n5, mut n7) = (vec![0.0; 6], vec![0.0; 12], vec![0.0; 7]);
    assert!(ind::var_step(&late, 5, None, row, &clean(ind::var_state(&c[..row], 5, 0)), &mut n2).is_none());
    assert!(ind::var_step(&late, 5, None, row, &clean(ind::var_state(&late[..row], 5, 0)), &mut n2).is_some());
    assert!(ind::correl_step(&gap, &h, 5, row, &clean(ind::correl_state(&c[..row], &h[..row], 5, 0)), &mut n5).is_none());
    assert!(ind::correl_step(&gap, &h, 5, row, &clean(ind::correl_state(&gap[..row], &h[..row], 5, 0)), &mut n5).is_some());
    assert!(ind::linreg_step(&gap, 5, ind::LinregLine::Slope, row, &clean(ind::linreg_state(&c[..row], 5, 0)), &mut n7).is_none());
    assert!(ind::cog_step(&gap, 5, row, &clean(ind::cog_state(&c[..row], 5, 0)), &mut n7).is_none());
    assert!(ind::cog_step(&gap, 5, row, &clean(ind::cog_state(&gap[..row], 5, 0)), &mut n7).is_some());
    for matype in [0, 2] {
        let state = clean(ind::ma_state(&c[..row], 5, matype, 0));
        let mut next = state.clone();
        assert!(ind::ma_step(&gap, 5, matype, row, &state, &mut next).is_none(), "ma {matype}");
    }
    let state = clean(ind::cci_state(&h[..row], &l[..row], &c[..row], 5, 0).unwrap());
    let mut next = state.clone();
    assert!(ind::cci_step_in(&h, &l, &late, 5, row, &state, &mut next, None, 0).unwrap().is_none());
    let _ = (v, &mut n2);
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
    use volas_core::{IndicatorOptions, NanPolicy};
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
        volas_core::IndicatorOptions::default(),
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
    use crate::pass::States;

    for matype in [1, 3, 4, 6, 7, 8] {
        let ppo_id = ind::RecursivePpo::new(1, 2, matype).unwrap();
        let ppo_pair = ind::RecursivePpo::new(2, 3, matype).unwrap();

        // Batch pass at usize::MAX (finite near-decay input triggering wide_pass, and checkpointed batch):
        // must yield NaN without panicking and without publishing any checkpoint.
        let mut sink = States::with_marks(vec![1]);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ppo_id.pass(&[1e-300], usize::MAX, false, &mut sink)
        }));
        let values = res.unwrap_or_else(|_| panic!("matype {matype}: pass panicked at usize::MAX"));
        assert!(all_missing(&values, 1), "matype {matype}: {values:?}");
        assert!(sink.after.is_none() && sink.before.is_none() && sink.points.at(1).is_none(),
            "matype {matype}: published checkpoint at usize::MAX");

        let mut sink2 = States::with_marks(vec![1]);
        let res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ppo_pair.pass(&[1.0, 2.0], usize::MAX - 1, false, &mut sink2)
        }));
        let values2 = res2.unwrap_or_else(|_| panic!("matype {matype}: pass panicked at usize::MAX - 1"));
        assert!(all_missing(&values2, 2), "matype {matype}: {values2:?}");
        assert!(sink2.after.is_none() && sink2.before.is_none() && sink2.points.at(1).is_none(),
            "matype {matype}: published checkpoint at usize::MAX - 1");

        // State capture at extreme positions must decline, for both finite and missing inputs.
        assert!(ppo_id.state(&[1e-300], usize::MAX).is_none(), "matype {matype}: state finite at usize::MAX");
        assert!(ppo_pair.state(&[f64::NAN; 20], usize::MAX - 19).is_none(), "matype {matype}: state missing at usize::MAX");

        // Step at usize::MAX must decline unconditionally (finite AND missing inputs), leaving next untouched.
        let seed: Vec<f64> = (0..40).map(|i| 10.0 + (i % 5) as f64).collect();
        for ppo in [ppo_id, ppo_pair] {
            let state = ppo.state(&seed, 0).unwrap();
            for input in [1.0, 1e-300, f64::NAN, f64::INFINITY] {
                let mut next = vec![42.0; state.len()];
                assert_eq!(ppo.step(input, usize::MAX, &state, &mut next), None,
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
    assert_eq!(ind::mavp_period(1.0, p, p), Some(p));
    assert_eq!(ind::mavp_period(p as f64, 1, usize::MAX), Some(p));
    assert_eq!(ind::mavp_period(1e300, 1, usize::MAX), Some(usize::MAX));
    assert_eq!(ind::mavp_period(-5.0, 2, 10), Some(2));
    assert_eq!(ind::mavp_period(-5.0, p, usize::MAX), Some(p));
    assert_eq!(ind::mavp_period(7.9, 2, 10), Some(7));
    assert_eq!(ind::mavp_period(f64::NAN, 2, 10), None);
    assert_eq!(ind::mavp_period(f64::INFINITY, 2, 10), Some(10));
    assert_eq!(ind::mavp_period(f64::NEG_INFINITY, 2, 10), Some(2));
    assert_eq!(ind::mavp_period(5.0, p, p - 1), None);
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
    use crate::pass::States;

    let high = [1e308; 12];
    let low = [1e308; 12];
    for (label, p) in bad_sarext_param_sets() {
        assert!(
            all_missing(&ind::sarext(&high, &low, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]), high.len()),
            "raw::sarext accepted {label}: {p:?}"
        );
        for bounded in [false, true] {
            assert!(
                all_missing(
                    &ind::sarext_with(&high, &low, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], bounded),
                    high.len()
                ),
                "raw::sarext_with(bounded={bounded}) accepted {label}: {p:?}"
            );
            let mut sink = States::with_marks(vec![4]);
            let values = ind::sarext_pass_with(
                &high, &low, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], bounded, &mut sink,
            );
            assert!(all_missing(&values, high.len()), "raw::sarext_pass_with accepted {label}: {p:?}");
            assert!(
                sink.after.is_none() && sink.before.is_none() && sink.points.at(4).is_none(),
                "raw::sarext_pass_with published state for {label}: {p:?}"
            );
        }
    }
}

#[test]
fn sarext_raw_state_and_resume_entries_decline_invalid_parameters() {
    use crate::{IndicatorCodec, IndicatorKernel as K};
    use volas_core::IndicatorOptions;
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
    let clean = [1e308; 12];
    let mut gapped = clean;
    gapped[2] = f64::NAN;
    for (label, p) in bad_sarext_param_sets() {
        for low in [&clean[..], &gapped[..]] {
            assert!(
                all_missing(&ind::sarext(&clean, low, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]), clean.len()),
                "sarext accepted {label}: {p:?}"
            );
        }
    }
}

#[test]
fn sarext_wide_exponent_overflow_on_raw_missing_prices_propagates_instead_of_panicking() {
    use crate::pass::States;
    use crate::raw::codec_test_support::{capture_words, workspace};
    use crate::{IndicatorCodec, IndicatorKernel as K};
    use volas_core::{Clock, IndicatorOptions};
    use volas_numeric::wide::Wide;

    let high = [1e308, 1e308, 1e308, 1.5e308, 1.5e308, 1.5e308, 1.5e308, 1.5e308, 1.5e308, 1.5e308, 1.5e308, 1.5e308];
    let low = [1e308, 1e308, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN];

    let full = ind::sarext(&high, &low, -1e308, 1e308, 0.0, 1e308, 1e308, 0.02, 0.02, 0.2);
    assert_eq!(full.len(), high.len());
    assert!(full[0].is_nan());
    let (neg, pos) = (f64::NEG_INFINITY, f64::INFINITY);
    assert_eq!(full[1..], [neg, neg, neg, pos, neg, pos, neg, pos, neg, pos, neg]);
    let mut sink = States::with_marks(vec![3]);
    let pass_vals = ind::sarext_pass_with(&high, &low, -1e308, 1e308, 0.0, 1e308, 1e308, 0.02, 0.02, 0.2, false, &mut sink);
    assert!(pass_vals[0].is_nan());
    assert_eq!(pass_vals[1..], full[1..]);
    assert!(sink.before.is_some() && sink.points.at(3).is_some());
    let after = sink.after.unwrap();
    let power = after[0] - 2.0;
    assert!(power > 8192.0 && Wide::admits_words([after[4], power]));
    assert!(after[6].is_nan());

    let inf_ep_h = [1e308, 1e308, 1e308];
    let inf_ep_l = [1e308, f64::NEG_INFINITY, 1e308];
    let inf_ep = ind::sarext(&inf_ep_h, &inf_ep_l, 1e308, 1e308, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    assert_eq!(inf_ep.len(), 3);
    assert!(inf_ep[0].is_nan() && inf_ep[1] == f64::NEG_INFINITY && inf_ep[2].is_nan());

    let unit_h = [1e300, 1e300 + 1e295, 1e300 + 2e295];
    let unit_l = [1e300, 1e300, 1e300 + 1e295];
    let unit = ind::sarext(&unit_h, &unit_l, -1e300, 1e100, 1.0, 0.0, 1.0, 0.02, 0.02, 0.2);
    assert_eq!(unit[2], 1e300);

    let bh = [10.0, 12.0, 14.0, 9.0, 8.0, 15.0];
    let bl = [8.0, 9.0, 11.0, 7.0, 6.0, 12.0];
    let general = ind::sarext_with(&bh, &bl, 0.0, 0.05, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, false);
    let proven = ind::sarext_with(&bh, &bl, 0.0, 0.05, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, true);
    assert_eq!(
        proven.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        general.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );

    // Short `next` slice is declined before stepping for both Sar and SarExt codecs.
    let ws = workspace();
    let sar_k = K::Sar { acceleration: 0.02, maximum: 0.2 };
    let ext_k = K::SarExt { start_value: 0.0, offset_on_reverse: 0.0, long: [0.02, 0.02, 0.2], short: [0.02, 0.02, 0.2] };
    let sar_valid = capture_words(sar_k.clone(), &[&bh[..2], &bl[..2]], 0).unwrap();
    let ext_valid = capture_words(ext_k.clone(), &[&bh[..2], &bl[..2]], 0).unwrap();
    let sar_codec = IndicatorCodec::new(sar_k, IndicatorOptions::default()).unwrap();
    let ext_codec = IndicatorCodec::new(ext_k, IndicatorOptions::default()).unwrap();
    let mut short = [42.0; 5];
    assert!(sar_codec.advance_words(&sar_valid, &mut short, 2, &[Some(bh[2]), Some(bl[2])], Clock::Observations, &ws).is_err());
    assert!(ext_codec.advance_words(&ext_valid, &mut short, 2, &[Some(bh[2]), Some(bl[2])], Clock::Observations, &ws).is_err());
    assert_eq!(short, [42.0; 5]);
}

#[test]
fn sar_raw_and_complete_entries_decline_invalid_parameters() {
    use crate::{IndicatorCodec, IndicatorKernel as K};
    use volas_core::IndicatorOptions;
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

    for (acc, max) in bad_pairs {
        assert!(all_missing(&ind::sar(&high, &low, acc, max), high.len()), "raw::sar({acc}, {max})");
        assert!(IndicatorCodec::new(K::Sar { acceleration: acc, maximum: max }, IndicatorOptions::default()).is_err());
        for bounded in [false, true] {
            assert!(all_missing(&ind::sar_with(&high, &low, acc, max, bounded), high.len()));
        }
        for l in [&low[..], &gapped_low[..]] {
            assert!(all_missing(&ind::sar(&high, l, acc, max), high.len()));
        }
    }
}
