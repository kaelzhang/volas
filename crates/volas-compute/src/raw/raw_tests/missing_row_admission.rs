//! Missing-row steps on `MaStage::step` and `RecursivePpo::step` must validate the carried
//! state through the same admission decoder as finite-row steps, leaving `next` untouched on
//! malformed input.

use crate::raw::raw_tests::kernel_contract_matrix::{capture_average_steps, capture_ppo_steps, step_from_shared_prices};
use crate::raw::indicators::{MaStage, RecursivePpo};

fn sample(n: usize) -> Vec<f64> {
    (0..n).map(|i| 100.0 + (i as f64 * 0.31).sin() * 4.0 + (i % 7) as f64).collect()
}

#[test]
fn ma_stage_step_rejects_malformed_state_on_missing_row() {
    let data = sample(48);
    let mut accepted = Vec::new();
    for matype in [1usize, 3, 4, 6, 7, 8] {
        let stage = MaStage::new(4, matype).unwrap();
        let budget = volas_numeric::SpillBudget::new(1 << 20);
        let valid = capture_average_steps(&stage, data.len(), 0, |i| data[i], &budget).unwrap();
        // Corrupt a kernel word (word 1) and a tail word (last word) separately.
        let last = valid.len() - 1;
        for (label, idx, bad) in [
            ("kernel_nan", 1usize, f64::NAN),
            ("tail_nan", last, f64::NAN),
            ("tail_inf", last, f64::INFINITY),
        ] {
            let mut tampered = valid.clone();
            tampered[idx] = bad;
            let mut next = vec![123.0; tampered.len()];
            let out = stage.step(data.len(), |_| f64::NAN, &tampered, &mut next, &budget).unwrap();
            if out.is_some() || next != vec![123.0; tampered.len()] {
                accepted.push(format!("matype={matype} {label}: out={out:?}"));
            }
        }
    }
    assert!(
        accepted.is_empty(),
        "MaStage::step accepted malformed state on missing row:\n{}",
        accepted.join("\n")
    );
}

#[test]
fn recursive_ppo_step_rejects_malformed_state_on_missing_row() {
    let data = sample(48);
    let mut accepted = Vec::new();
    for matype in [1usize, 3, 4, 6, 7, 8] {
        let ppo = RecursivePpo::new(2, 4, matype).unwrap();
        let valid = capture_ppo_steps(ppo, &data, 0).unwrap();
        let last_slow = valid.len() - 3; // last word of slow stage before the 2 scale words
        for (label, idx, bad) in [
            ("fast_kernel_nan", 1usize, f64::NAN),
            ("slow_tail_nan", last_slow, f64::NAN),
            ("slow_tail_inf", last_slow, f64::INFINITY),
        ] {
            let mut tampered = valid.clone();
            tampered[idx] = bad;
            let mut next = vec![123.0; tampered.len()];
            let out = ppo.step(f64::NAN, data.len(), &tampered, &mut next, &volas_numeric::SpillBudget::new(1 << 20)).unwrap();
            if out.is_some() || next != vec![123.0; tampered.len()] {
                accepted.push(format!("matype={matype} {label}: out={out:?}"));
            }
        }
        // Also test non-plain scale word on a missing row for EMA/DEMA/TEMA/KAMA/MAMA/T3.
        let mut tampered_scaled = valid.clone();
        tampered_scaled[1] = f64::NAN;
        let len = tampered_scaled.len();
        tampered_scaled[len - 2] = 512.0; // non-plain scale (BLOCK = 512) for fast stage
        let mut next = vec![123.0; len];
        let out = ppo.step(f64::NAN, data.len(), &tampered_scaled, &mut next, &volas_numeric::SpillBudget::new(1 << 20)).unwrap();
        if out.is_some() || next != vec![123.0; len] {
            accepted.push(format!("matype={matype} fast_scaled_kernel_nan: out={out:?}"));
        }
    }
    assert!(
        accepted.is_empty(),
        "RecursivePpo::step accepted malformed state on missing row:\n{}",
        accepted.join("\n")
    );
}

#[test]
fn wide_and_sar_direction_and_wide_exponent_admission() {
    use volas_numeric::wide::Wide;
    assert!(Wide::admits_words([1.5, 0.0]));
    assert!(Wide::admits_words([1.5, 2048.0]));
    assert!(!Wide::admits_words([f64::NAN, 0.0]));
    assert!(!Wide::admits_words([f64::INFINITY, 0.0]));
    assert!(!Wide::admits_words([0.5, 2048.0]));

    let high = [10.0, 12.0, 13.0, 14.0, 15.0];
    let low = [8.0, 9.0, 10.0, 11.0, 12.0];
    let sar_k = crate::IndicatorKernel::Sar { acceleration: 0.02, maximum: 0.2 };
    let sarext_k = crate::IndicatorKernel::SarExt {
        start_value: 0.0, offset_on_reverse: 0.0,
        long: [0.02, 0.02, 0.2], short: [0.02, 0.02, 0.2],
    };
    let sar = crate::raw::codec_test_support::capture_words(sar_k.clone(), &[&high[..3], &low[..3]], 0).unwrap();
    let sarext = crate::raw::codec_test_support::capture_words(sarext_k.clone(), &[&high[..3], &low[..3]], 0).unwrap();
    for bad_dir in [-1.0, 2.0, 500.0, f64::NAN, f64::INFINITY] {
        let mut s = sar.clone();
        s[32] = bad_dir;
        assert!(crate::raw::codec_test_support::resume_batch(sar_k.clone(), &[&high, &low], 0, 3, &s).is_err());
        assert!(crate::raw::codec_test_support::resume_one(sar_k.clone(), &[&high, &low], 0, 3, &s).is_err());

        let mut e = sarext.clone();
        e[32] = bad_dir;
        assert!(crate::raw::codec_test_support::resume_batch(sarext_k.clone(), &[&high, &low], 0, 3, &e).is_err());
        assert!(crate::raw::codec_test_support::resume_one(sarext_k.clone(), &[&high, &low], 0, 3, &e).is_err());
    }
    // Valid wide exponent encoding in SAREXT (long and short) is admitted; invalid mantissa is rejected.
    let mut wide_ok = sarext.clone();
    wide_ok[32] = 1026.0;
    wide_ok[36] = 1.5;
    assert!(crate::raw::codec_test_support::resume_one(sarext_k.clone(), &[&high, &low], 0, 3, &wide_ok).is_ok());
    wide_ok[32] = -1026.0;
    assert!(crate::raw::codec_test_support::resume_one(sarext_k.clone(), &[&high, &low], 0, 3, &wide_ok).is_ok());
    wide_ok[36] = 0.5;
    assert!(crate::raw::codec_test_support::resume_one(sarext_k, &[&high, &low], 0, 3, &wide_ok).is_err());
}

#[test]
fn flat_series_hilbert_states_admit_and_all_missing_index_stays_finite() {
    use crate::raw::indicators as ind;

    // Zero series where dominant-cycle period converges asymptotically from below 6.0.
    let flat = vec![0.0; 40];
    let dc_k = crate::IndicatorKernel::Hilbert { line: ind::HilbertLine::DcPeriod, second: false };
    let core = crate::raw::codec_test_support::capture_words(dc_k.clone(), &[&flat[..33]], 0).unwrap();
    let (out, _) = crate::raw::codec_test_support::resume_batch(dc_k, &[&flat], 0, 33, &core).unwrap();
    assert!(out.iter().all(|v| v.is_finite() && *v > 0.0));

    // All-missing window in maxindex/minindex produces finite carried state and resumes cleanly.
    let prop = crate::IndicatorOptions { nan_policy: volas_core::NanPolicy::Propagate, ..crate::IndicatorOptions::default() };
    let data = [f64::NAN, f64::NAN, f64::NAN, -5.0, -3.0, -4.0, -2.0];
    for (max, full) in [
        (true, crate::raw::indicators::test_support::values(crate::indicators::maxindex(&crate::raw::indicators::test_support::col(&data), 3, 0, crate::raw::indicators::test_support::prop_options(), &mut crate::raw::indicators::test_support::budget()).unwrap())),
        (false, crate::raw::indicators::test_support::values(crate::indicators::minindex(&crate::raw::indicators::test_support::col(&data), 3, 0, crate::raw::indicators::test_support::prop_options(), &mut crate::raw::indicators::test_support::budget()).unwrap())),
    ] {
        let kernel = crate::IndicatorKernel::ExtremeIndex { period: 3, maximum: max };
        let st = crate::raw::codec_test_support::capture_words_with(kernel.clone(), prop, &[&data[..3]], 0).unwrap();
        let (resumed, _) = crate::raw::codec_test_support::resume_batch_with(kernel.clone(), prop, &[&data], 0, 3, &st).unwrap();
        for (a, b) in resumed.iter().zip(&full[3..]) {
            assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
        }
        let mut cur = st;
        for (row, &expected) in full.iter().enumerate().take(data.len()).skip(3) {
            let (v, next) = crate::raw::codec_test_support::resume_one_with(kernel.clone(), prop, &[&data], 0, row, &cur).unwrap();
            assert!(v.to_bits() == expected.to_bits() || (v.is_nan() && expected.is_nan()));
            cur = next;
        }
        assert!(crate::raw::codec_test_support::resume_one_with(kernel, prop, &[&data], 0, 3, &[0.0, f64::INFINITY]).is_err());
    }
}

#[test]
fn step_over_and_window_count_bounds_reject_malformed_states() {
    use crate::raw::indicators as ind;

    let stage = MaStage::new(4, 1).unwrap();
    let mut next = vec![0.0; 2];
    let budget = volas_numeric::SpillBudget::new(0);
    assert!(!stage.admits_state(&[]));
    assert!(step_from_shared_prices(&stage, &[4.0, f64::NAN], &[1.0; 5], &mut next, &budget).unwrap().is_none());
    assert!(step_from_shared_prices(&stage, &[4.0, 10.0], &[1.0, 2.0, f64::NAN, 4.0, 5.0], &mut next, &budget).unwrap().is_none());
    assert!(step_from_shared_prices(&stage, &[2.0, 99.0], &[0.0, 0.0, 0.0, 1.0, 2.0], &mut next, &budget).unwrap().is_none());

    let data = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0];
    use crate::raw::codec_test_support::{capture_words, workspace};
    use crate::{IndicatorCodec, IndicatorKernel as K};
    use crate::{Clock, IndicatorOptions};
    let ws = workspace();
    let lr_k = K::LinearRegression { period: 5, line: ind::LinregLine::Value };
    let lr_codec = IndicatorCodec::new(lr_k.clone(), IndicatorOptions::default()).unwrap();
    let mut lr = capture_words(lr_k, &[&data[..5]], 0).unwrap();
    lr[36] = 999.0; // bad > seen
    assert!(lr_codec.inspect_words(lr.len(), |i| lr[i]).is_err());
    let mut lr_next = vec![0.0; lr.len()];
    assert!(lr_codec.advance_scalar_words(&lr, &mut lr_next, 5, &[Some(data[5])].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &ws).is_err());

    let wma_k = K::MovingAverage(ind::MaStage::new(5, 2).unwrap());
    let wma_codec = IndicatorCodec::new(wma_k.clone(), IndicatorOptions::default()).unwrap();
    let mut wma = capture_words(wma_k, &[&data[..5]], 0).unwrap();
    wma[36] = 999.0; // bad > seen
    assert!(wma_codec.inspect_words(wma.len(), |i| wma[i]).is_err());
    let mut wma_next = vec![0.0; wma.len()];
    assert!(wma_codec.advance_scalar_words(&wma, &mut wma_next, 5, &[Some(data[5])].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &ws).is_err());

    // Complete-domain resume rejections for non-finite carried words, and raw structural rejections.
    let reject = |kernel, state: &[f64]| {
        let codec = IndicatorCodec::new(kernel, IndicatorOptions::default()).unwrap();
        assert!(codec.inspect_words(state.len(), |i| state[i]).is_err());
    };
    reject(K::Smoothing(ind::SmoothingCodec::ema(3)), &[f64::NAN, 0.0, 0.0]);
    reject(K::Smoothing(ind::SmoothingCodec::ema(3)), &[f64::INFINITY]);
    reject(K::Smoothing(ind::SmoothingCodec::wilder(3)), &[f64::NAN, 0.0, 0.0]);
    reject(K::Smoothing(ind::SmoothingCodec::wilder(3)), &[f64::INFINITY]);
    reject(K::MovingAverage(MaStage::new(3, 3).unwrap()), &[1.0, f64::INFINITY]);
    reject(K::MovingAverage(MaStage::new(3, 3).unwrap()), &[1.0, f64::NAN]);
    reject(K::MovingAverage(MaStage::new(3, 4).unwrap()), &[1.0, f64::NAN, 1.0]);
    reject(K::MovingAverage(MaStage::new(3, 4).unwrap()), &[1.0, 1.0, f64::INFINITY]);
    reject(K::Tillson { period: 3, vfactor: 0.7 }, &[1.0, 1.0, 1.0, 1.0, 1.0, f64::NAN]);
    reject(K::Tillson { period: 3, vfactor: 0.7 }, &[f64::INFINITY, 1.0, 1.0, 1.0, 1.0, 1.0]);
    reject(K::Macd { fast: 2, slow: 4, signal: None, histogram: false }, &[f64::NAN, 1.0]);
    reject(K::Macd { fast: 2, slow: 4, signal: None, histogram: false }, &[1.0, f64::INFINITY]);
    reject(K::Macd { fast: 2, slow: 4, signal: Some(2), histogram: false }, &[1.0, 1.0, f64::NAN, 0.0, 0.0]);
    reject(K::Macd { fast: 2, slow: 4, signal: Some(2), histogram: false }, &[1.0, 1.0, f64::INFINITY, 0.0, 0.0]);
    reject(K::Kdj { period_rsv: 3, period_k: 2, period_d: 2, init: 50.0, line: ind::KdjLine::D }, &[50.0, f64::INFINITY]);
    reject(K::CumulativeVolume(ind::CumulativeVolume::Obv), &[10.0, 0.0, 0.0, f64::INFINITY]);
    reject(K::CumulativeVolume(ind::CumulativeVolume::Obv), &[10.0, 0.0, 0.0, f64::NAN]);
    reject(K::CumulativeVolume(ind::CumulativeVolume::Wad), &[10.0, 0.0, 0.0, f64::INFINITY]);
    reject(K::CumulativeVolume(ind::CumulativeVolume::Wad), &[10.0, 0.0, 0.0, f64::NAN]);
    reject(K::CumulativeVolume(ind::CumulativeVolume::Pvt), &[10.0, 0.0, 0.0, f64::INFINITY]);
    reject(K::CumulativeVolume(ind::CumulativeVolume::Pvt), &[10.0, 0.0, 0.0, f64::NAN]);
    reject(K::CumulativeVolume(ind::CumulativeVolume::Nvi), &[1000.0, 10.0, f64::INFINITY]);
    reject(K::CumulativeVolume(ind::CumulativeVolume::Nvi), &[1000.0, f64::NAN, 10.0]);
    reject(K::ElderForce { period: 3 }, &[10.0, 0.0, 0.0, f64::INFINITY]);
    reject(K::ElderForce { period: 3 }, &[f64::NAN, 0.0, 0.0, 10.0]);
    reject(K::AccumulativeSwing { limit: 3.0 }, &[10.0, 0.0, f64::INFINITY, 10.0]);
    reject(K::AccumulativeSwing { limit: 3.0 }, &[10.0, 0.0, 10.0, f64::NAN]);
    reject(K::Volatility(ind::VolatilityCodec::keltner(3, 3, 2.0, true)), &[f64::NAN, 0.0, 0.0, 1.0, 0.0, 0.0]);
    reject(K::Volatility(ind::VolatilityCodec::keltner(3, 3, 2.0, true)), &[f64::INFINITY, 0.0, 0.0, 1.0, 0.0, 0.0]);
    reject(K::Volatility(ind::VolatilityCodec::supertrend(3, 2.0, true)), &[0.0, 12.0, 8.0, 10.0, 1.0, 0.0, 0.0]);
    reject(K::Volatility(ind::VolatilityCodec::supertrend(3, 2.0, false)), &[1.0, f64::NAN, 8.0, 10.0, 1.0, 0.0, 0.0]);
    reject(K::Tsi { long: 3, short: 2 }, &[1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 10.0]);
    reject(K::MovingAverage(MaStage::new(3, 6).unwrap()), &[f64::NAN, 1.0, 0.0]);
    reject(K::MovingAverage(MaStage::new(3, 6).unwrap()), &[10.0, -1.0, 0.0]);
    reject(K::ConnorsRsi { rsi_len: 2, streak_len: 2, rank_len: 2 }, &[1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.5]);
    reject(K::ConnorsRsi { rsi_len: 2, streak_len: 2, rank_len: 2 }, &[1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, f64::INFINITY]);
    reject(K::Directional { line: ind::DirectionalLine::Dx, period: 2 }, &[1.0, 1.0, 1.0, 0.0, 0.0, -5.0]);
    reject(K::Directional { line: ind::DirectionalLine::Adxr, period: 2 }, &[1.0, 1.0, 1.0, 0.0, 0.0, 50.0, 150.0]);
    let mut bad_smi = [0.0; 30];
    bad_smi[1] = f64::NAN;
    reject(K::StochasticMomentum { period: 2, smoothing: 2, signal: None }, &bad_smi);
}
