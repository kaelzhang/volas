//! Missing-row steps on `MaStage::step` and `RecursivePpo::step` must validate the carried
//! state through the same admission decoder as finite-row steps, leaving `next` untouched on
//! malformed input.

use volas_compute::raw::indicators::{MaStage, RecursivePpo};

fn sample(n: usize) -> Vec<f64> {
    (0..n).map(|i| 100.0 + (i as f64 * 0.31).sin() * 4.0 + (i % 7) as f64).collect()
}

#[test]
fn ma_stage_step_rejects_malformed_state_on_missing_row() {
    let data = sample(48);
    let mut accepted = Vec::new();
    for matype in [1usize, 3, 4, 6, 7, 8] {
        let stage = MaStage::new(4, matype).unwrap();
        let valid = stage.state(data.len(), 0, |i| data[i]).unwrap();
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
            let out = stage.step(data.len(), |_| f64::NAN, &tampered, &mut next);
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
        let valid = ppo.state(&data, 0).unwrap();
        let last_slow = valid.len() - 3; // last word of slow stage before the 2 scale words
        for (label, idx, bad) in [
            ("fast_kernel_nan", 1usize, f64::NAN),
            ("slow_tail_nan", last_slow, f64::NAN),
            ("slow_tail_inf", last_slow, f64::INFINITY),
        ] {
            let mut tampered = valid.clone();
            tampered[idx] = bad;
            let mut next = vec![123.0; tampered.len()];
            let out = ppo.step(f64::NAN, data.len(), &tampered, &mut next);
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
        let out = ppo.step(f64::NAN, data.len(), &tampered_scaled, &mut next);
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
    let sar = volas_compute::raw::indicators::sar_final_state(&high[..3], &low[..3], 0.02, 0.2).unwrap();
    let sarext = volas_compute::raw::indicators::sarext_final_state(
        &high[..3], &low[..3], 0.0, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2,
    ).unwrap();
    for bad_dir in [-1.0, 2.0, 500.0, f64::NAN, f64::INFINITY] {
        let mut s = sar.clone();
        s[0] = bad_dir;
        assert!(!volas_compute::raw::indicators::sar_state_admits(&s));
        assert!(volas_compute::raw::indicators::sar_resume(&high, &low, 0.02, 0.2, 3, &s, &mut Vec::new()).is_none());
        assert!(volas_compute::raw::indicators::sar_resume_one(&high, &low, 0.02, 0.2, 3, &s, &mut [0.0; 6]).is_none());

        let mut e = sarext.clone();
        e[0] = bad_dir;
        assert!(!volas_compute::raw::indicators::sarext_state_admits(&e));
        assert!(volas_compute::raw::indicators::sarext_resume(
            &high, &low, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, 3, &e, &mut Vec::new(),
        ).is_none());
        assert!(volas_compute::raw::indicators::sarext_resume_one(
            &high, &low, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, 3, &e, &mut [0.0; 7],
        ).is_none());
    }
    // Valid wide exponent encoding in SAREXT (long and short) is admitted; invalid mantissa is rejected.
    let mut wide_ok = sarext.clone();
    wide_ok[0] = 1026.0;
    wide_ok[4] = 1.5;
    assert!(volas_compute::raw::indicators::sarext_state_admits(&wide_ok));
    wide_ok[0] = -1026.0;
    assert!(volas_compute::raw::indicators::sarext_state_admits(&wide_ok));
    wide_ok[4] = 0.5;
    assert!(!volas_compute::raw::indicators::sarext_state_admits(&wide_ok));
}

#[test]
fn flat_series_hilbert_states_admit_and_all_missing_index_stays_finite() {
    use volas_compute::raw::indicators as ind;

    // Zero series where dominant-cycle period converges asymptotically from below 6.0.
    let flat = vec![0.0; 40];
    let core = ind::ht_core_state(&flat[..33]).unwrap();
    assert!(core[45] < 6.0 && core[46] < 6.0 && ind::ht_core_state_admits(&core));
    let mut out = Vec::new();
    assert!(ind::ht_dcperiod_resume(&flat, 33, &core, &mut out).is_some());
    assert!(out.iter().all(|v| v.is_finite() && *v > 0.0));

    // All-missing window in maxindex/minindex produces finite carried state and resumes cleanly.
    let data = [f64::NAN, f64::NAN, f64::NAN, -5.0, -3.0, -4.0, -2.0];
    for (max, full, state_fn, resume_fn) in [
        (
            true,
            ind::maxindex(&data, 3, 0),
            ind::maxindex_final_state as fn(&[f64], usize, usize) -> Option<Vec<f64>>,
            ind::maxindex_resume as fn(&[f64], usize, usize, usize, &[f64], &mut Vec<f64>) -> Option<Vec<f64>>,
        ),
        (
            false,
            ind::minindex(&data, 3, 0),
            ind::minindex_final_state as fn(&[f64], usize, usize) -> Option<Vec<f64>>,
            ind::minindex_resume as fn(&[f64], usize, usize, usize, &[f64], &mut Vec<f64>) -> Option<Vec<f64>>,
        ),
    ] {
        let st = state_fn(&data[..3], 3, 0).unwrap();
        assert!(ind::index_state_admits(&st) && st[1].is_finite());
        let mut resumed = Vec::new();
        assert!(resume_fn(&data, 3, 3, 0, &st, &mut resumed).is_some());
        for (a, b) in resumed.iter().zip(&full[3..]) {
            assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
        }
        // Scalar step agrees and rejects non-finite carried extreme.
        let mut cur = st.clone();
        for (row, &expected) in full.iter().enumerate().take(data.len()).skip(3) {
            let mut next = [0.0; 2];
            let v = ind::index_resume_one(&data, 3, row, 0, max, &cur, &mut next).unwrap();
            assert!(v.to_bits() == expected.to_bits() || (v.is_nan() && expected.is_nan()));
            cur = next.to_vec();
        }
        assert!(!ind::index_state_admits(&[0.0, f64::NAN]));
        assert!(ind::index_resume_one(&data, 3, 3, 0, max, &[0.0, f64::INFINITY], &mut [0.0; 2]).is_none());
    }
}

#[test]
fn step_over_and_window_count_bounds_reject_malformed_states() {
    use volas_compute::raw::indicators as ind;

    let stage = MaStage::new(4, 1).unwrap();
    let mut next = vec![0.0; 2];
    assert!(!stage.admits_own(&[]));
    assert!(stage.step_over(&[4.0, f64::NAN], &[1.0; 5], &mut next).is_none());
    assert!(stage.step_over(&[4.0, 10.0], &[1.0, 2.0, f64::NAN, 4.0, 5.0], &mut next).is_none());
    assert!(stage.step_over(&[2.0, 99.0], &[0.0, 0.0, 0.0, 1.0, 2.0], &mut next).is_none());

    let data = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0];
    let mut lr = ind::linreg_state(&data[..5], 5, 0).unwrap();
    lr[4] = 999.0; // bad > seen
    assert!(!ind::linreg_state_admits(5, &lr));
    assert!(ind::linreg_step(&data, 5, ind::LinregLine::Value, 5, &lr, &mut [0.0; 7]).is_none());

    let mut wma = ind::ma_state(&data[..5], 5, 2, 0).unwrap();
    wma[4] = 999.0; // bad > seen
    assert!(!ind::ma_state_admits(5, 2, &wma));
    assert!(ind::ma_step(&data, 5, 2, 5, &wma, &mut [0.0; 6]).is_none());

    // Complete-domain resume rejections for non-finite carried words, and raw structural rejections.
    use volas_compute::indicators as comp;
    assert!(comp::ema_resume(&data, 3, 3, &[f64::NAN, 0.0, 0.0], &mut Vec::new()).is_none());
    assert!(comp::ema_resume_one(&data, 3, 3, &[f64::INFINITY], &mut [0.0]).is_none());
    assert!(comp::smma_resume(&data, 3, 3, &[f64::NAN, 0.0, 0.0], &mut Vec::new()).is_none());
    assert!(comp::smma_resume_one(&data, 3, 3, &[f64::INFINITY], &mut [0.0]).is_none());
    assert!(comp::dema_resume(&data, 3, 3, &[1.0, f64::INFINITY], &mut Vec::new()).is_none());
    assert!(comp::dema_resume_one(&data, 3, 3, &[1.0, f64::NAN], &mut [0.0; 2]).is_none());
    assert!(comp::tema_resume(&data, 3, 3, &[1.0, f64::NAN, 1.0], &mut Vec::new()).is_none());
    assert!(comp::tema_resume_one(&data, 3, 3, &[1.0, 1.0, f64::INFINITY], &mut [0.0; 3]).is_none());
    assert!(comp::t3_resume(&data, 3, 0.7, 3, &[1.0, 1.0, 1.0, 1.0, 1.0, f64::NAN], &mut Vec::new()).is_none());
    assert!(comp::t3_resume_one(&data, 3, 0.7, 3, &[f64::INFINITY, 1.0, 1.0, 1.0, 1.0, 1.0], &mut [0.0; 6]).is_none());
    assert!(comp::macd_resume(&data, 2, 4, 3, &[f64::NAN, 1.0], &mut Vec::new()).is_none());
    assert!(comp::macd_resume_one(&data, 2, 4, 3, &[1.0, f64::INFINITY], &mut [0.0; 2]).is_none());
    assert!(comp::macd_signal_resume(&data, 2, 4, 2, false, 3, &[1.0, 1.0, f64::NAN, 0.0, 0.0], &mut Vec::new()).is_none());
    assert!(comp::macd_signal_resume_one(&data, 2, 4, 2, false, 3, &[1.0, 1.0, f64::INFINITY, 0.0, 0.0], &mut [0.0; 5]).is_none());
    assert!(comp::kdj_resume(&data, &data, &data, 3, 2, 2, ind::KdjLine::D, 3, &[50.0, f64::INFINITY], &mut Vec::new()).is_none());
    assert!(comp::obv_resume(&data, &data, 3, &[10.0, 0.0, 0.0, f64::INFINITY], &mut Vec::new()).is_none());
    assert!(comp::obv_resume_one(&data, &data, 3, &[10.0, 0.0, 0.0, f64::NAN], &mut [0.0; 4]).is_none());
    assert!(comp::wad_resume(&data, &data, &data, 3, &[10.0, 0.0, 0.0, f64::INFINITY], &mut Vec::new()).is_none());
    assert!(comp::wad_resume_one(&data, &data, &data, 3, &[10.0, 0.0, 0.0, f64::NAN], &mut [0.0; 4]).is_none());
    assert!(comp::pvt_resume(&data, &data, 3, &[10.0, 0.0, 0.0, f64::INFINITY], &mut Vec::new()).is_none());
    assert!(comp::pvt_resume_one(&data, &data, 3, &[10.0, 0.0, 0.0, f64::NAN], &mut [0.0; 4]).is_none());
    assert!(comp::nvi_resume(&data, &data, 3, &[1000.0, 10.0, f64::INFINITY], &mut Vec::new()).is_none());
    assert!(comp::nvi_resume_one(&data, &data, 3, &[1000.0, f64::NAN, 10.0], &mut [0.0; 3]).is_none());
    assert!(comp::efi_resume(&data, &data, 3, 3, &[10.0, 0.0, 0.0, f64::INFINITY], &mut Vec::new()).is_none());
    assert!(comp::efi_resume_one(&data, &data, 3, 3, &[f64::NAN, 0.0, 0.0, 10.0], &mut [0.0; 4]).is_none());
    assert!(comp::asi_resume(&data, &data, &data, &data, 3.0, 3, &[10.0, 0.0, f64::INFINITY, 10.0], &mut Vec::new()).is_none());
    assert!(comp::asi_resume_one(&data, &data, &data, &data, 3.0, 3, &[10.0, 0.0, 10.0, f64::NAN], &mut [0.0; 4]).is_none());
    assert!(comp::keltner_band_resume(&data, &data, &data, 3, 3, 2.0, true, 3, &[f64::NAN, 0.0, 0.0, 1.0, 0.0, 0.0], &mut Vec::new()).is_none());
    assert!(comp::keltner_band_resume_one(&data, &data, &data, 3, 3, 2.0, true, 3, &[f64::INFINITY, 0.0, 0.0, 1.0, 0.0, 0.0], &mut [0.0; ind::KELTNER_BAND_WORDS]).is_none());
    assert!(ind::supertrend_resume(&data, &data, &data, 3, 2.0, true, 3, &[0.0, 12.0, 8.0, 10.0, 1.0, 0.0, 0.0], &mut Vec::new()).is_none());
    assert!(comp::supertrend_resume_one(&data, &data, &data, 3, 2.0, false, 3, &[1.0, f64::NAN, 8.0, 10.0, 1.0, 0.0, 0.0], &mut [0.0; 7]).is_none());
    assert!(ind::tsi_resume(&data, 3, 2, 3, &[1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 10.0], &mut Vec::new()).is_none());
    assert!(comp::tsi_resume_one(&data, 3, 2, 3, &[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, f64::INFINITY], &mut [0.0; 7]).is_none());
    assert!(comp::trix_resume(&data, 3, 3, &[1.0, f64::NAN, 1.0, 0.0, 0.0], &mut Vec::new()).is_none());
    assert!(comp::kama_resume(&data, 3, 4, &[f64::NAN, 1.0, 0.0], &mut Vec::new()).is_none());
    assert!(ind::kama_resume(&data, 3, 4, &[10.0, -1.0, 0.0], &mut Vec::new()).is_none());
    assert!(ind::crsi_resume(&data, 2, 2, 2, 3, &[1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.5], &mut Vec::new()).is_none());
    assert!(ind::crsi_resume_one(&data, 2, 2, 2, 3, &[1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, f64::INFINITY], &mut [0.0; 9]).is_none());
    assert!(ind::dx_resume(&data, &data, &data, 2, 3, &[1.0, 1.0, 1.0, 0.0, 0.0, -5.0], &mut Vec::new()).is_none());
    assert!(ind::adxr_resume(&data, &data, &data, 2, 3, &[1.0, 1.0, 1.0, 0.0, 0.0, 50.0, 150.0], &mut Vec::new()).is_none());
    assert!(ind::stoch_momentum_resume(&data, &data, &data, 2, 2, None, 3, &[0.0; 30], &mut Vec::new()).is_some());
    let mut bad_smi = [0.0; 30];
    bad_smi[1] = f64::NAN;
    assert!(ind::stoch_momentum_resume(&data, &data, &data, 2, 2, None, 3, &bad_smi, &mut Vec::new()).is_none());
    assert!(comp::stoch_momentum_resume(&data, &data, &data, 2, 2, None, 3, &bad_smi, &mut Vec::new()).is_none());
}
