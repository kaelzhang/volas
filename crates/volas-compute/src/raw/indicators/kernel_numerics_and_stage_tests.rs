//! Purpose-built edge-case tests for carried-state domain validation, composed
//! moving-average intermediate overflow, small-magnitude underflow/squeeze, and
//! public raw / stage entry admission and boundary consistency.

use crate::pass::States;
use crate::raw::indicators as raw;
use crate::window;
use crate::{IndicatorCodec, IndicatorKernel};
use volas_core::missing::InputFact;
use volas_core::{
    Clock, Column, IndicatorOptions, MaterializationPlan, MemoryBudget, NanPolicy, Validity,
};

const NORMAL_MIN: f64 = f64::MIN_POSITIVE; // 2^-1022
const SUBNORMAL_UNIT: f64 = f64::from_bits(1); // 2^-1074

fn ttm_squeeze_on_f64(
    h: &[f64], l: &[f64], c: &[f64], n: usize, bb_mult: f64, kc_mult: f64, origin: usize,
) -> Vec<f64> {
    raw::ttm_squeeze_on_with_workspace([h, l, c], n, [bb_mult, kc_mult], origin, None).unwrap()
}

fn assert_close(got: f64, want: f64, rel: f64, label: &str) {
    assert!(
        got.is_finite() && want.is_finite(),
        "{label}: expected finite {want:e}, got {got:e}"
    );
    let tol = rel * want.abs().max(f64::MIN_POSITIVE);
    assert!(
        (got - want).abs() <= tol,
        "{label}: got {got:e}, want {want:e} (diff {:e}, tol {tol:e})",
        (got - want).abs()
    );
}

// --- Carried-state domain validation ---

#[test]
fn atr_state_rejects_positive_infinity() {
    let high = [10.0, 12.0, 14.0, 13.0, 15.0];
    let low = [9.0, 10.0, 11.0, 11.0, 12.0];
    let close = [9.5, 11.0, 12.0, 12.0, 14.0];
    let bad = [f64::INFINITY];
    assert!(raw::VolatilityCodec::atr(1).decode::<true>(&bad, 0.0).is_none());
    assert!(raw::VolatilityCodec::natr(1).decode::<true>(&[f64::INFINITY, 0.0], 0.0).is_none());
    assert!(raw::VolatilityCodec::width(1, 1, 0.0).decode::<true>(&[f64::INFINITY, 0.0, 12.0, 0.0], 0.0).is_none());
    assert!(raw::VolatilityCodec::keltner(1, 1, 0.0, true).decode::<true>(&[12.0, f64::INFINITY, 0.0], 0.0).is_none());
    let atr_k = IndicatorKernel::Volatility(raw::VolatilityCodec::atr(2));
    assert!(crate::raw::codec_test_support::resume_batch(atr_k.clone(), &[&high, &low, &close], 0, 4, &bad).is_err());
    assert!(crate::raw::codec_test_support::resume_one(atr_k, &[&high, &low, &close], 0, 4, &bad).is_err());
}

#[test]
fn sar_and_sarext_validate_direction_and_wide_exponent() {
    use crate::raw::codec_test_support::{capture_words, resume_batch, resume_one, workspace};
    let high = [100.0, 99.0, 98.0, 97.0, 96.0, 95.5];
    let low = [95.0, 94.0, 93.0, 92.0, 91.0, 90.5];
    let ws = workspace();

    let sar_k = IndicatorKernel::Sar { acceleration: 0.02, maximum: 0.2 };
    let sar_codec = IndicatorCodec::new(sar_k.clone(), IndicatorOptions::default()).unwrap();
    let mut sar_st = capture_words(sar_k.clone(), &[&high[..5], &low[..5]], 0).unwrap();
    let sar_dir_idx = 32;
    for bad_dir in [f64::NAN, 2.0, -1.0, 0.5, f64::INFINITY] {
        sar_st[sar_dir_idx] = bad_dir;
        assert!(resume_batch(sar_k.clone(), &[&high, &low], 0, 5, &sar_st).is_err(), "sar dir={bad_dir}");
        assert!(resume_batch(sar_k.clone(), &[&high[..5], &low[..5]], 0, 5, &sar_st).is_err());
        let mut next = vec![42.0; sar_st.len()];
        assert!(sar_codec.advance_words(&sar_st, &mut next, 5, &[Some(high[5]), Some(low[5])], Clock::Observations, &ws).is_err());
        assert!(next.iter().all(|&x| x == 42.0));
    }

    let ext_k = IndicatorKernel::SarExt {
        start_value: 0.0, offset_on_reverse: 0.0,
        long: [0.02, 0.02, 0.2], short: [0.02, 0.02, 0.2],
    };
    let ext_codec = IndicatorCodec::new(ext_k.clone(), IndicatorOptions::default()).unwrap();
    let mut ext_st = capture_words(ext_k.clone(), &[&high[..5], &low[..5]], 0).unwrap();
    for bad_dir in [f64::NAN, 99999.0, -99999.0, 0.5, 5.0, -5.0, f64::INFINITY] {
        ext_st[sar_dir_idx] = bad_dir;
        assert!(resume_batch(ext_k.clone(), &[&high, &low], 0, 5, &ext_st).is_err(), "sarext dir={bad_dir}");
        assert!(resume_batch(ext_k.clone(), &[&high[..5], &low[..5]], 0, 5, &ext_st).is_err());
        let mut next = vec![42.0; ext_st.len()];
        assert!(ext_codec.advance_words(&ext_st, &mut next, 5, &[Some(high[5]), Some(low[5])], Clock::Observations, &ws).is_err());
        assert!(next.iter().all(|&x| x == 42.0));
    }
    // Valid sarext wide stop round-trip
    let wh = [1.7e308, 1.7e308, 1.7e308, -1.7e308, -1.7e308];
    let wl = [-1.7e308, -1.7e308, -1.7e308, -1.7e308, -1.7e308];
    let wide_k = IndicatorKernel::SarExt {
        start_value: 0.0, offset_on_reverse: 1.5,
        long: [0.02, 0.02, 0.2], short: [0.02, 0.02, 0.2],
    };
    let wst = capture_words(wide_k.clone(), &[&wh[..4], &wl[..4]], 0).unwrap();
    assert!(resume_one(wide_k, &[&wh, &wl], 0, 4, &wst).is_ok());
}

#[test]
fn efi_and_asi_reject_malformed_wide_exponents_on_all_paths() {
    use crate::raw::codec_test_support::{capture_words, resume_batch, workspace};
    let open = [10.0, 11.0, 12.0, 13.0, 14.0];
    let high = [12.0, 13.0, 14.0, 15.0, 16.0];
    let low = [9.0, 10.0, 11.0, 12.0, 13.0];
    let close = [11.0, 12.0, 13.0, 14.0, 15.0];
    let vol = [100.0, 120.0, 110.0, 130.0, 140.0];
    let ws = workspace();

    let efi3 = IndicatorKernel::ElderForce { period: 3 };
    let efi1 = IndicatorKernel::ElderForce { period: 1 };
    let efi3_codec = IndicatorCodec::new(efi3.clone(), IndicatorOptions::default()).unwrap();
    let efi1_codec = IndicatorCodec::new(efi1.clone(), IndicatorOptions::default()).unwrap();
    let efi3_base = capture_words(efi3.clone(), &[&close[..4], &vol[..4]], 0).unwrap();
    let efi1_base = capture_words(efi1.clone(), &[&close[..4], &vol[..4]], 0).unwrap();
    let asi_k = IndicatorKernel::AccumulativeSwing { limit: 3.0 };
    let asi_codec = IndicatorCodec::new(asi_k.clone(), IndicatorOptions::default()).unwrap();
    let asi_base = capture_words(asi_k.clone(), &[&open[..4], &high[..4], &low[..4], &close[..4]], 0).unwrap();

    for bad_exp in [99999.0, 0.5, -1.0, f64::NAN, 1024.0] {
        let mut efi3_bad = efi3_base.clone();
        efi3_bad[38] = bad_exp;
        let mut efi1_bad = efi1_base.clone();
        efi1_bad[38] = bad_exp;
        assert!(resume_batch(efi3.clone(), &[&close, &vol], 0, 4, &efi3_bad).is_err());
        assert!(resume_batch(efi3.clone(), &[&close[..4], &vol[..4]], 0, 4, &efi3_bad).is_err());
        assert!(resume_batch(efi1.clone(), &[&close, &vol], 0, 4, &efi1_bad).is_err());
        let mut next3 = vec![42.0; efi3_bad.len()];
        assert!(efi3_codec.advance_words(&efi3_bad, &mut next3, 4, &[Some(close[4]), Some(vol[4])], Clock::Observations, &ws).is_err());
        assert!(next3.iter().all(|&x| x == 42.0));
        let mut next1 = vec![42.0; efi1_bad.len()];
        assert!(efi1_codec.advance_words(&efi1_bad, &mut next1, 4, &[Some(close[4]), Some(vol[4])], Clock::Observations, &ws).is_err());
        assert!(next1.iter().all(|&x| x == 42.0));

        let mut asi_bad = asi_base.clone();
        asi_bad[32] = bad_exp;
        assert!(resume_batch(asi_k.clone(), &[&open, &high, &low, &close], 0, 4, &asi_bad).is_err());
        assert!(resume_batch(asi_k.clone(), &[&open[..4], &high[..4], &low[..4], &close[..4]], 0, 4, &asi_bad).is_err());
        let mut next_a = vec![42.0; asi_bad.len()];
        assert!(asi_codec.advance_words(&asi_bad, &mut next_a, 4, &[Some(open[4]), Some(high[4]), Some(low[4]), Some(close[4])], Clock::Observations, &ws).is_err());
        assert!(next_a.iter().all(|&x| x == 42.0));
    }
}

#[test]
fn sliding_linreg_and_wma_reject_impossible_bad_row_counts() {
    let close = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0];

    // SMA / Slide (AddDrop)
    let mut sma = raw::ma_state(&close[..5], 3, 0, 0).unwrap();
    sma[2] = 99.0;
    let mut next = vec![42.0; sma.len()];
    assert!(raw::ma_step(&close, 3, 0, 5, &sma, &mut next).is_none());
    assert_eq!(next, vec![42.0; sma.len()]);

    // SUM / Slide (AddReadDrop): holds at most period - 1 rows between steps
    let mut sum = raw::sum_state(&close[..5], 3, 0).unwrap().unwrap();
    sum[2] = 3.0; // > period - 1 = 2
    let mut next = vec![42.0; sum.len()];
    assert!(raw::sum_step_in(&close, 3, 5, &sum, &mut next, None, 0).unwrap().is_none());
    assert_eq!(next, vec![42.0; sum.len()]);

    // VAR / Slide (AddReadDrop)
    let mut var = raw::var_state(&close[..5], 3, 0).unwrap();
    var[4] = 99.0;
    let mut next = vec![42.0; var.len()];
    assert!(raw::var_step(&close, 3, None, 5, &var, &mut next).is_none());

    // WMA
    let mut wma = raw::ma_state(&close[..5], 3, 2, 0).unwrap();
    wma[4] = 99.0;
    let mut next = vec![42.0; wma.len()];
    assert!(raw::ma_step(&close, 3, 2, 5, &wma, &mut next).is_none());
    assert!(!raw::ma_state_admits(3, 2, &wma));

    // Linreg
    let mut lr = raw::linreg_state(&close[..5], 3, 0).unwrap();
    lr[4] = 99.0;
    let mut next = vec![42.0; lr.len()];
    assert!(raw::linreg_step(&close, 3, raw::LinregLine::Slope, 5, &lr, &mut next).is_none());
    assert!(!raw::linreg_state_admits(3, &lr));
}

// --- Composed-MA intermediate overflow ---

#[test]
fn hma_handles_intermediate_blend_overflow() {
    let xs = [-1.7e308, -1.7e308, 1.7e308, 1.7e308, -1.7e308];
    let scaled: Vec<f64> = xs.iter().map(|&x| x / 1024.0).collect();
    let expected = raw::hma(&scaled, 4, 0)[4] * 1024.0;
    assert!(expected.is_finite());

    let got = raw::hma(&xs, 4, 0);
    assert_close(got[4], expected, 1e-12, "hma batch");

    let mut st = raw::hma_state(&xs[..4], 4, 0).unwrap();
    let mut next = vec![0.0; st.len()];
    let step_val = raw::hma_step(&xs, 4, 4, &st, &mut next).unwrap();
    assert_close(step_val, expected, 1e-12, "hma step");
    st.copy_from_slice(&next);
    assert!(raw::hma_state_admits(4, &st));

    // Missing input inside the recovery window alongside an overflowing blend yields NaN
    let xs_nan = [-1.7e308, -1.7e308, 1.7e308, 1.7e308, f64::NAN];
    assert!(raw::hma(&xs_nan, 4, 0)[4].is_nan());
}

#[test]
fn macd_signal_and_histogram_survive_intermediate_line_overflow() {
    let mut xs = vec![-1.7e308; 10];
    xs.extend([1.7e308, -1.7e308, 100.0, 100.0, 100.0]);
    let scaled: Vec<f64> = xs.iter().map(|&x| x / 1024.0).collect();
    let exp_sig: Vec<f64> = raw::macd_signal(&scaled, 1, 10, 2)
        .into_iter()
        .map(|v| v * 1024.0)
        .collect();
    let exp_hist: Vec<f64> = raw::macd_histogram(&scaled, 1, 10, 2)
        .into_iter()
        .map(|v| v * 1024.0)
        .collect();

    let got_sig = raw::macd_signal(&xs, 1, 10, 2);
    let got_hist = raw::macd_histogram(&xs, 1, 10, 2);
    for i in 10..xs.len() {
        assert_close(got_sig[i], exp_sig[i], 1e-12, &format!("macd.signal row {i}"));
        if exp_hist[i].is_finite() {
            assert_close(got_hist[i], exp_hist[i], 1e-12, &format!("macd.hist row {i}"));
        }
    }

    // Signal seeded in plain mode before a later line overflow transitions plain -> lowered
    let mut xs_plain = vec![-1.7e308; 14];
    xs_plain.extend([1.7e308, -1.7e308, 100.0]);
    let scaled_p: Vec<f64> = xs_plain.iter().map(|&x| x / 1024.0).collect();
    let exp_p: Vec<f64> = raw::macd_signal(&scaled_p, 1, 10, 4).into_iter().map(|v| v * 1024.0).collect();
    let got_p = raw::macd_signal(&xs_plain, 1, 10, 4);
    assert_close(got_p[14], exp_p[14], 1e-12, "macd.signal plain seed then overflow");
    // Unseeded signal, zero signal period, and embedded NaN on overflowing line return all-NaN / Err
    assert!(raw::macd_signal(&xs, 1, 10, 20).iter().all(|v| v.is_nan()));
    assert!(raw::macd_signal(&xs, 1, 10, 0).iter().all(|v| v.is_nan()));
    assert!(IndicatorCodec::new(IndicatorKernel::Macd { fast: 1, slow: 10, signal: Some(0), histogram: false }, IndicatorOptions::default()).is_err());
    let mut xs_nan_sig = vec![-1.7e308; 10];
    xs_nan_sig.extend([1.7e308, f64::NAN, 1.0]);
    assert!(raw::macd_signal(&xs_nan_sig, 1, 10, 3).iter().all(|v| v.is_nan()));
}

#[test]
fn coppock_survives_intermediate_roc_sum_overflow() {
    let xs = [1e-306, 1e-306, 1.0, 1.0, 1.0];
    let scaled: Vec<f64> = xs
        .iter()
        .enumerate()
        .map(|(i, &x)| if i < 2 { x } else { x / 1024.0 })
        .collect();
    let expected = raw::coppock(&scaled, 2, 3, 2, 0)[4] * 1024.0;
    assert!(expected.is_finite(), "expected finite reference, got {expected}");
    let got = raw::coppock(&xs, 2, 3, 2, 0);
    assert_close(got[4], expected, 1e-12, "coppock batch");

    let st = raw::coppock_state(&xs[..4], 2, 3, 2, 0).unwrap().unwrap();
    let mut next = vec![0.0; st.len()];
    let step_val = raw::coppock_step_in(&xs, 2, 3, 2, 4, &st, &mut next, None, 0).unwrap().unwrap();
    assert_close(step_val, expected, 1e-12, "coppock step");
}

#[test]
fn recursive_ppo_handles_overshooting_mas_above_f64_max() {
    let mut xs = vec![-1.75e308; 35];
    xs.extend([1.75e308; 8]);
    xs.extend([-1.75e308; 8]);
    xs.extend([1.0; 20]);
    let scaled: Vec<f64> = xs.iter().map(|&x| x * 2.0_f64.powi(-10)).collect();

    for (matype, rows) in [(3usize, &[37usize, 38][..]), (4, &[36, 37]), (8, &[40, 42])] {
        let ppo = raw::RecursivePpo::new(3, 6, matype).unwrap();
        let got = ppo.pass(&xs, 0, false, &mut ());
        let ref_s = ppo.pass(&scaled, 0, false, &mut ());
        let mut st = ppo.state(&xs[..32], 0).unwrap();
        let mut next = vec![0.0; st.len()];
        let mut stepped = vec![f64::NAN; 32];
        for (row, &x) in xs.iter().enumerate().skip(32) {
            stepped.push(ppo.step(x, row, &st, &mut next).unwrap());
            std::mem::swap(&mut st, &mut next);
        }
        for &r in rows {
            assert_close(got[r], ref_s[r], 1e-12, &format!("ppo matype={matype} batch row={r}"));
            assert_close(
                stepped[r],
                ref_s[r],
                1e-12,
                &format!("ppo matype={matype} step row={r}"),
            );
        }
    }

    // Overshooting fast DEMA with exact-zero slow DEMA follows the zero-base PPO rule -> 0.0
    let ppo0 = raw::RecursivePpo::new(2, 3, 3).unwrap();
    let mut st0 = ppo0.state(&[-1.75e308; 10], 0).unwrap();
    let lf = raw::MaStage::new(2, 3).unwrap().state_len();
    st0[1] = 1.75e308;
    st0[2] = -1.75e308;
    st0[lf + 1] = -1.75e308;
    st0[lf + 2] = 0.0;
    let mut next0 = vec![0.0; st0.len()];
    let v0 = ppo0.step(1.75e308, 10, &st0, &mut next0).unwrap();
    assert_eq!(v0, 0.0, "overshooting fast with zero slow DEMA");
    assert!(raw::MaStage::new(3, 0).unwrap().scale_chained_state(&[], -10).is_none());
    let mama_stage = raw::MaStage::new(2, 7).unwrap();
    let mama_unseeded = mama_stage.chained_initial(40, 0).unwrap();
    assert!(mama_stage.scale_chained_state(&mama_unseeded, -10).is_some());
}

// --- Small-magnitude rounding/underflow & TTM Squeeze ---

#[test]
fn natr_and_kcw_preserve_normal_small_true_range() {
    let a = NORMAL_MIN;
    let q = SUBNORMAL_UNIT;
    let s = 2.0_f64.powi(1022);
    let h = [a, a, a + q];
    let l = [a, a, a];
    let c = [a, a, a];
    let hs: Vec<f64> = h.iter().map(|&x| x * s).collect();
    let ls: Vec<f64> = l.iter().map(|&x| x * s).collect();
    let cs: Vec<f64> = c.iter().map(|&x| x * s).collect();

    let natr_n = raw::natr(&h, &l, &c, 2)[2];
    let natr_s = raw::natr(&hs, &ls, &cs, 2)[2];
    assert_close(natr_n, natr_s, 1e-12, "natr normal small");

    let kcw_n = raw::kcw(&c, &h, &l, 2, 2, 2.0)[2];
    let kcw_s = raw::kcw(&cs, &hs, &ls, 2, 2, 2.0)[2];
    assert_close(kcw_n, kcw_s, 1e-12, "kcw normal small");
}

#[test]
fn ttm_squeeze_compares_half_widths_without_basis_absorption_or_underflow() {
    // 1. Small normal ATR side where std == 0
    let a = NORMAL_MIN;
    let q = SUBNORMAL_UNIT;
    let s = 2.0_f64.powi(1022);
    let h = [a, a, a, a + q];
    let l = [a; 4];
    let c = [a; 4];
    let hs: Vec<f64> = h.iter().map(|&x| x * s).collect();
    let ls: Vec<f64> = l.iter().map(|&x| x * s).collect();
    let cs: Vec<f64> = c.iter().map(|&x| x * s).collect();
    assert_eq!(
        ttm_squeeze_on_f64(&h, &l, &c, 3, 1.0, 6.0, 0)[3],
        ttm_squeeze_on_f64(&hs, &ls, &cs, 3, 1.0, 6.0, 0)[3],
        "ttm_squeeze.on small ATR"
    );

    // 2. Power-of-two scaling invariance when bb < kc both absorb into basis
    let u = 2.0_f64.powi(-52);
    let base = 2.0 - u;
    let big = 2.0_f64.powi(1023);
    let h1 = vec![base; 30];
    let mut l1 = vec![base; 30];
    l1[29] = base - 12.0 * u;
    let mut c1 = vec![base; 30];
    c1[29] = base - 2.0 * u;
    let h1s: Vec<f64> = h1.iter().map(|&x| x * big).collect();
    let l1s: Vec<f64> = l1.iter().map(|&x| x * big).collect();
    let c1s: Vec<f64> = c1.iter().map(|&x| x * big).collect();
    assert_eq!(ttm_squeeze_on_f64(&h1, &l1, &c1, 20, 2.0, 1.5, 0)[29], 1.0);
    assert_eq!(ttm_squeeze_on_f64(&h1s, &l1s, &c1s, 20, 2.0, 1.5, 0)[29], 1.0);

    // 3. Quiet consolidation absorbed into basis=100
    let mut hq = vec![100.0; 30];
    hq[29] = 100.0 + 6.0 * (100.0_f64.next_up() - 100.0);
    let lq = vec![100.0; 30];
    let cq = vec![100.0; 30];
    assert_eq!(ttm_squeeze_on_f64(&hq, &lq, &cq, 20, 2.0, 1.5, 0)[29], 1.0);

    // 4. Tiny multiplier product underflow
    let mut ht = vec![0.0; 30];
    ht[29] = 1e-10;
    let lt = vec![0.0; 30];
    let ct = vec![0.0; 30];
    assert_eq!(ttm_squeeze_on_f64(&ht, &lt, &ct, 20, 2.0, 1e-320, 0)[29], 1.0);

    // 5. Subnormal close stddev alongside subnormal TR (sd = 0.5*q, atr = 0.5*q)
    let h_sub = [0.0, 0.0, q];
    let l_sub = [0.0, 0.0, 0.0];
    let c_sub = [0.0, 0.0, q];
    assert_eq!(ttm_squeeze_on_f64(&h_sub, &l_sub, &c_sub, 2, 2.0, 1.5, 0)[2], 0.0);
    assert_eq!(ttm_squeeze_on_f64(&h_sub, &l_sub, &c_sub, 2, 1.0, 2.0, 0)[2], 1.0);
}

#[test]
fn cci_and_mfi_do_not_zero_subnormal_typical_price() {
    let q = SUBNORMAL_UNIT;
    let s = 2.0_f64.powi(1022);
    let h = [0.0, q];
    let l = [0.0, 0.0];
    let c = [0.0, 0.0];
    let v = [1e300, 1e300];
    let hs = [0.0, q * s];

    let cci_n = raw::cci(&h, &l, &c, 2, 0)[1];
    let cci_s = raw::cci(&hs, &l, &c, 2, 0)[1];
    assert_close(cci_n, cci_s, 1e-12, "cci subnormal tp");

    let mfi_n = raw::mfi(&h, &l, &c, &v, 1, 0)[1];
    let mfi_s = raw::mfi(&hs, &l, &c, &v, 1, 0)[1];
    assert_close(mfi_n, mfi_s, 1e-12, "mfi subnormal tp batch");

    let mfi_codec = IndicatorCodec::new(IndicatorKernel::MoneyFlowIndex { period: 1 }, IndicatorOptions::default()).unwrap();
    let mut plan = MaterializationPlan::new("mfi subnormal tp step", 2);
    let slot = plan.push_workspace(0, 1 << 16);
    let mut admitted = plan.admit(&mut MemoryBudget::host_default()).unwrap();
    let ws = admitted.workspace(slot).unwrap();
    admitted.finish();
    let (hc, lc, cc, vc) = (Column::f64(h.to_vec()), Column::f64(l.to_vec()), Column::f64(c.to_vec()), Column::f64(v.to_vec()));
    let mut st = mfi_codec.capture(&[&hc, &lc, &cc, &vc], 0, 0..1, &ws).unwrap();
    let crate::resume::StepOutcome::Value(Some(mfi_step)) = mfi_codec
        .advance_row(&mut st, 1, &[Some(h[1]), Some(l[1]), Some(c[1]), Some(v[1])], Clock::Observations, &ws).unwrap()
    else { panic!("expected mfi value at row 1"); };
    assert_close(mfi_step, mfi_s, 1e-12, "mfi subnormal tp step");
}

#[test]
fn wvad_asi_and_ewm_mean_preserve_subnormal_precision() {
    let q = SUBNORMAL_UNIT;

    // WVAD rolling sum must not divide by n and underflow to zero
    let o = [0.0, 0.0];
    let h = [1.0, 1.0];
    let l = [0.0, 0.0];
    let c = [1.0, 0.0];
    let v = [q, q];
    assert_eq!(raw::wvad(&o, &h, &l, &c, &v, 2, 0)[1], q, "wvad batch");
    let st = raw::wvad_state(&o[..1], &h[..1], &l[..1], &c[..1], &v[..1], 2, 0).unwrap();
    let mut next = vec![0.0; st.len()];
    assert_eq!(
        raw::wvad_step(&o, &h, &l, &c, &v, 2, 1, &st, &mut next).unwrap(),
        q,
        "wvad step"
    );
    assert_eq!(
        raw::wvad_pass_with(&[0.0, 0.0], &[2.0, 2.0], &[0.0, 0.0], &[1.0, 1.0], &[10.0, 10.0], 2, 0, Some(InputFact::WithinBand), &mut ())[1],
        10.0
    );

    // ASI tiny prices must not lose 0.5 / 0.25 terms
    let oa = [0.0, 0.0];
    let ha = [0.0, q];
    let la = [0.0, 0.0];
    let ca = [0.0, q];
    assert_close(raw::asi(&oa, &ha, &la, &ca, q)[1], 75.0, 1e-12, "asi batch");
    assert_eq!(raw::asi(&[q, q], &[q, q], &[q, q], &[q, q], q)[1], 0.0);
    let asi_k = IndicatorKernel::AccumulativeSwing { limit: q };
    let ast = crate::raw::codec_test_support::capture_words(asi_k.clone(), &[&oa[..1], &ha[..1], &la[..1], &ca[..1]], 0).unwrap();
    assert_close(
        crate::raw::codec_test_support::resume_one(asi_k, &[&oa, &ha, &la, &ca], 0, 1, &ast).unwrap().0,
        75.0,
        1e-12,
        "asi step",
    );
    // ASI with huge high/range alongside tiny close (n/r underflows before multiplying k/t)
    assert_close(
        raw::asi(&[0.0; 4], &[1e200; 4], &[0.0; 4], &[0.0, 0.0, 0.0, 1e-125], 1e-108)[3],
        7.5e-16,
        1e-12,
        "asi wide-span underflow ratio",
    );

    // window::ewm_mean on [q, 2q] with alpha=0.5:
    // adjust=False -> (0.5*q + 0.5*2q) = 1.5*q -> rounds to even = 2*q
    // adjust=True  -> (0.5*q + 1.0*2q) / 1.5 = (5/3)*q -> rounds to 2*q
    let e_f = window::ewm_mean(&Column::f64_with(vec![q, 2.0 * q], Validity::from_valid_iter(2, [true, true]).unwrap()).unwrap(), 0.5, false, Clock::Positions, 1, NanPolicy::Propagate, &mut MemoryBudget::host_default()).unwrap();
    let e_t = window::ewm_mean(&Column::f64_with(vec![q, 2.0 * q], Validity::from_valid_iter(2, [true, true]).unwrap()).unwrap(), 0.5, true, Clock::Positions, 1, NanPolicy::Propagate, &mut MemoryBudget::host_default()).unwrap();
    assert_eq!(e_f.get_f64(1), 2.0 * q, "ewm_mean adjust=false");
    assert_eq!(e_t.get_f64(1), 2.0 * q, "ewm_mean adjust=true");
    // Huge finite values overflowing weighted numerator recover cleanly; missing gaps after
    // promotion to Wide respect both ignore_na=false and ignore_na=true.
    let e_big = window::ewm_mean(&Column::f64_with(vec![1.7e308, 1.5e308], Validity::from_valid_iter(2, [true, true]).unwrap()).unwrap(), 0.5, true, Clock::Positions, 1, NanPolicy::Propagate, &mut MemoryBudget::host_default()).unwrap();
    assert!(e_big.get_f64(1).is_finite() && e_big.get_f64(1) > 1.5e308);
    let e_gap_f = window::ewm_mean(&Column::f64_with(vec![q, 2.0 * q, f64::NAN, 3.0 * q], Validity::from_valid_iter(4, [true, true, false, true]).unwrap()).unwrap(), 0.5, true, Clock::Positions, 1, NanPolicy::Propagate, &mut MemoryBudget::host_default()).unwrap();
    let e_gap_t = window::ewm_mean(&Column::f64_with(vec![q, 2.0 * q, f64::NAN, 3.0 * q], Validity::from_valid_iter(4, [true, true, false, true]).unwrap()).unwrap(), 0.5, true, Clock::Observations, 1, NanPolicy::Propagate, &mut MemoryBudget::host_default()).unwrap();
    assert_eq!(e_gap_f.get_f64(2), 2.0 * q);
    assert_eq!(e_gap_t.get_f64(2), 2.0 * q);
}

// --- Public raw / MaStage admission gaps ---

#[test]
fn zero_period_and_stoch_step_are_rejected() {
    let data = [10.0, 11.0, 12.0, 13.0];
    for matype in 0..9 {
        assert!(raw::MaStage::new(0, matype).is_none(), "MaStage::new(0, {matype})");
        assert!(raw::generic_ma(&data, 0, matype, 0).iter().all(|x| x.is_nan()));
    }
    let mut next = [42.0; 10];
    assert!(raw::stoch_step(&data, &data, &data, 0, &[(2, 0)], 2, &[0.0; 4], &mut next[..4]).is_none());
    assert!(raw::stoch_step_complete(&data, &data, &data, 0, &[(2, 0)], 2, &[0.0; 4], &mut next[..4]).is_none());
    assert!(raw::stoch_step(&data, &data, &data, 2, &[(0, 1), (2, 0)], 2, &[0.0; 10], &mut next).is_none());
}

#[test]
fn advance_periods_mama_rejects_missing_data() {
    let stage = raw::MaStage::new(2, 7).unwrap();
    let mut data = vec![10.0; 40];
    data[5] = f64::NAN;
    let mut states = vec![42.0; raw::MAMA_STATE_LEN];
    assert!(stage.advance_periods(2, &data, None, &mut states).is_none());
    assert_eq!(states, vec![42.0; raw::MAMA_STATE_LEN]);
}

#[test]
fn origin_and_position_precision_limits_are_enforced() {
    let exact_limit = 1usize << 53;
    let over = exact_limit + 1;
    let xs = [1.0, 2.0, 3.0];

    // Empty slice with origin > 2^53 must be declined
    assert!(raw::ma_state(&[], 2, 0, over).is_none());
    assert!(raw::linreg_state(&[], 2, over).is_none());
    assert!(crate::raw::codec_test_support::capture_words(IndicatorKernel::ExtremeIndex { period: 2, maximum: true }, &[&xs], over).is_err());
    assert!(crate::raw::codec_test_support::capture_words(IndicatorKernel::ExtremeIndex { period: 2, maximum: false }, &[&xs], over).is_err());
    assert!(crate::raw::codec_test_support::capture_words(IndicatorKernel::ExtremeIndex { period: 2, maximum: true }, &[&xs], usize::MAX - 2).is_err());

    // Advancing a state already at pos == 2^53 must be declined (next pos 2^53+1 is not exact)
    let mut st = raw::ma_state(&[1.0, 2.0], 2, 0, exact_limit - 2).unwrap();
    let mut next = vec![42.0; st.len()];
    assert!(raw::ma_step(&xs, 2, 0, 2, &st, &mut next).is_none());
    assert_eq!(next, vec![42.0; st.len()]);
    st[3] = exact_limit as f64;
    assert!(raw::ma_step(&xs, 2, 0, 2, &st, &mut next).is_none());

    let mut lr = raw::linreg_state(&[1.0, 2.0], 2, exact_limit - 2).unwrap();
    let mut lr_next = vec![42.0; lr.len()];
    assert!(raw::linreg_step(&xs, 2, raw::LinregLine::Slope, 2, &lr, &mut lr_next).is_none());
    lr[6] = exact_limit as f64;
    assert!(raw::linreg_step(&xs, 2, raw::LinregLine::Slope, 2, &lr, &mut lr_next).is_none());

    // Candle WithinBand fast path must check origin.checked_add(n)
    let o = [10.0; 15];
    let h = [12.0; 15];
    let l = [9.0; 15];
    let c = [11.0; 15];
    let (pat, _) = raw::candle_pattern_with_input_fact("doji", Some(InputFact::WithinBand)).unwrap();
    let out = match pat {
        raw::CandlePattern::Plain(f) => f(&o, &h, &l, &c, usize::MAX - 5),
        _ => panic!("expected plain pattern"),
    };
    assert!(out.iter().all(|v| v.is_nan()));
    let (pen_pat, _) =
        raw::candle_pattern_with_input_fact("darkcloudcover", Some(InputFact::WithinBand)).unwrap();
    let out_pen = match pen_pat {
        raw::CandlePattern::Penetration { f, default } => {
            f(&o, &h, &l, &c, default, usize::MAX - 5)
        }
        _ => panic!("expected penetration pattern"),
    };
    assert!(out_pen.iter().all(|v| v.is_nan()));
}

#[test]
fn paired_entry_guards_match_across_raw_and_complete_wrappers() {
    // 1. hv_state rejects period == 1 even on empty slice
    assert!(raw::hv_state(&[], 1, 0).is_none());

    // 2. StochRSI fastk needs no fastd stage
    let xs = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0];
    let srsi_k = IndicatorKernel::Stochastic { period: 2, stages: [None, None], rsi_period: Some(2) };
    let st = crate::raw::codec_test_support::capture_words(srsi_k.clone(), &[&xs[..5]], 0).unwrap();
    assert!(crate::raw::codec_test_support::resume_batch(srsi_k, &[&xs], 0, 5, &st).is_ok());

    // 3. Both period-one recurrences omit leading NaN and resume the identity.
    let omit = IndicatorOptions { nan_policy: NanPolicy::Omit, ..IndicatorOptions::default() };
    let seed = [f64::NAN, 5.0];
    let smma_k = IndicatorKernel::Smoothing(raw::SmoothingCodec::wilder(1));
    let ema_k = IndicatorKernel::Smoothing(raw::SmoothingCodec::ema(1));
    let wilder_snapshot = crate::raw::codec_test_support::capture_words_with(smma_k.clone(), omit, &[&seed[..1]], 0).unwrap();
    let ema_snapshot = crate::raw::codec_test_support::capture_words_with(ema_k.clone(), omit, &[&seed[..1]], 0).unwrap();
    let (wilder_tail, _) = crate::raw::codec_test_support::resume_batch_with(smma_k.clone(), omit, &[&seed], 0, 1, &wilder_snapshot).unwrap();
    let (ema_tail, _) = crate::raw::codec_test_support::resume_batch_with(ema_k, omit, &[&seed], 0, 1, &ema_snapshot).unwrap();
    assert_eq!(wilder_tail.len(), 1);
    assert_eq!(ema_tail.len(), 1);
    assert!(raw::smma(&seed[..1], 1)[0].is_nan());
    assert!(raw::ema(&seed[..1], 1)[0].is_nan());
    assert_eq!(wilder_tail[0].to_bits(), 5.0_f64.to_bits());
    assert_eq!(ema_tail[0].to_bits(), 5.0_f64.to_bits());
    let neg_zero_st = crate::raw::codec_test_support::capture_words(smma_k.clone(), &[&[-0.0]], 0).unwrap();
    assert_eq!(crate::raw::codec_test_support::resume_one(smma_k, &[&[-0.0, -0.0]], 0, 1, &neg_zero_st).unwrap().0.to_bits(), (-0.0f64).to_bits());

    // 4. crsi_pass aligns with IndicatorCodec on rank_len == 0 and boundary length rank_len + 2
    let mut states = States::default();
    let _ = raw::crsi_pass(&xs, 2, 2, 0, &mut states);
    assert!(states.after.is_none());
    assert!(IndicatorCodec::new(IndicatorKernel::ConnorsRsi { rsi_len: 2, streak_len: 2, rank_len: 0 }, IndicatorOptions::default()).is_err());
    let boundary = [10.0, 11.0, 12.0, 13.0, 14.0]; // len = 5 = rank_len(3) + 2
    assert!(crate::raw::codec_test_support::capture_words(IndicatorKernel::ConnorsRsi { rsi_len: 2, streak_len: 2, rank_len: 3 }, &[&boundary], 0).is_ok());
    let mut states_b = States::default();
    let _ = raw::crsi_pass(&boundary, 2, 2, 3, &mut states_b);
    assert!(states_b.after.is_some());

    // 5. Typed checkpoints reject forged legacy raw words without mutating candidate
    use raw::CumulativeVolume as Volume;
    let mut plan = MaterializationPlan::new("missing-row checkpoint rejection", 2);
    let scratch = plan.push_workspace(0, 1 << 20);
    let mut admitted = plan.admit(&mut MemoryBudget::host_default()).unwrap();
    let workspace = admitted.workspace(scratch).unwrap();
    admitted.finish();
    for (kernel, operands, old) in [
        (IndicatorKernel::ElderForce { period: 2 }, &[None, Some(100.0)][..], &[1.0, 0.0, 0.0, 10.0][..]),
        (IndicatorKernel::CumulativeVolume(Volume::Nvi), &[None, Some(100.0)], &[1.953125, 9.0, 0.0, 10.0, 10.0]),
        (IndicatorKernel::CumulativeVolume(Volume::Obv), &[None, Some(100.0)], &[0.0, 0.0, 0.0, 10.0]),
        (IndicatorKernel::CumulativeVolume(Volume::Pvi), &[None, Some(100.0)], &[1.953125, 9.0, 0.0, 10.0, 10.0]),
        (IndicatorKernel::CumulativeVolume(Volume::Pvt), &[None, Some(100.0)], &[0.0, 0.0, 0.0, 10.0]),
        (IndicatorKernel::CumulativeVolume(Volume::Wad), &[None, None, None], &[0.0, 0.0, 0.0, 10.0]),
        (IndicatorKernel::AccumulativeSwing { limit: 3.0 }, &[None, None, None, None], &[0.0, 0.0, 10.0, 10.0]),
        (IndicatorKernel::Tsi { long: 2, short: 2 }, &[Some(f64::NAN)], &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0]),
    ] {
        let codec = IndicatorCodec::new(kernel, IndicatorOptions::default()).unwrap();
        let mut candidate = vec![42.0; old.len()];
        assert!(codec.advance_words(old, &mut candidate, 1, operands, Clock::Observations, &workspace).is_err());
        assert_eq!(candidate, vec![42.0; old.len()]);
    }
}

// --- Boundary consistency tail items ---

#[test]
fn trima_pass_period_one_state_matches_trima_step() {
    let xs = [1.0, 2.0, 3.0, 4.0];
    let mut states = States::default();
    let _ = raw::trima_pass(&xs[..3], 1, 0, &mut states);
    let st = states.after.unwrap();
    let expected = raw::trima_state(&xs[..3], 1, 0).unwrap();
    assert_eq!(st.len(), expected.len());
    let mut next = vec![0.0; st.len()];
    assert_eq!(raw::trima_step(&xs, 1, 3, &st, &mut next), Some(4.0));
}

#[test]
fn kama_and_kama_final_state_agree_on_leading_nan() {
    let xs = [f64::NAN, 10.0, 11.0, 12.0, 13.0];
    let mut states = States::default();
    let vals = raw::kama_pass(&xs, 2, 0, &mut states);
    let final_st = raw::kama_final_state(&xs, 2, 0).unwrap();
    assert!(vals[3].is_finite() && vals[4].is_finite());
    assert_eq!(states.after.unwrap(), final_st);
}

#[test]
fn tsi_and_mass_index_wide_recovery_handles_embedded_nan() {
    use volas_core::{Column, IndicatorOptions, MemoryBudget, Validity};
    let with_gap = |values: &[f64]| {
        let valid = Validity::from_valid_iter(values.len(), values.iter().map(|value| !value.is_nan())).unwrap();
        Column::f64_with(values.to_vec(), valid).unwrap()
    };
    // An absent warm-up price is skipped before the later overflow recovery.
    let tsi_in = [10.0, 11.0, f64::NAN, 12.0, 13.0, 14.0, -1e308, 1e308, 1e308];
    let mut budget = MemoryBudget::host_default();
    let tsi_out = crate::indicators::tsi(&with_gap(&tsi_in), 2, 2, IndicatorOptions::default(), &mut budget).unwrap();
    assert!(tsi_out.get_f64(tsi_in.len() - 1).is_finite(), "tsi wide embedded NA: {tsi_out:?}");

    // Mass Index: embedded NaN during warmup + huge range later triggering mass_index_wide
    let mut h = vec![12.0; 25];
    let mut l = vec![10.0; 25];
    h[3] = f64::NAN;
    l[3] = f64::NAN;
    h[22] = 1e308;
    l[22] = -1e308;
    let mi = crate::indicators::mass_index(&with_gap(&h), &with_gap(&l), 3, 0, IndicatorOptions::default(), &mut budget).unwrap();
    assert!(mi.get_f64(h.len() - 1).is_finite(), "mass_index wide embedded NA: {mi:?}");
}

#[test]
fn kcw_and_asi_preserve_special_values() {
    // kcw: lowered ATR with EMA cancelling down below 2^-958 while still in plain scale,
    // and mult = +inf -> +inf (not NaN).
    let h = [1e308, 1e308, 1e308];
    let l = [-1e308, -1e308, -1e308];
    let c = [2.0_f64.powi(-980); 3];
    let got = raw::kcw(&c, &h, &l, 2, 2, f64::INFINITY)[2];
    assert_eq!(got, f64::INFINITY, "kcw infinite mult with lowered ATR");
    // Cancel EMA inside a plain span of `VolatilityCodec::width` down to 2^-961 so `lower(ema)` is
    // subnormal while `atr` is lowered and `mult = +inf` (exercises `Atr::read_ratio_wide`).
    let ep = (1usize << 52) - 1; // k = 2^-51
    let c_kcw = [2.0_f64.powi(-899), 2.0_f64.powi(-899), -2.0_f64.powi(-898) + 2.0_f64.powi(-910)];
    let h_kcw = [1.75e308; 3];
    let l_kcw = [-1.75e308; 3];
    let seed_atr = raw::VolatilityCodec::atr(1).capture([&[1.0; 2], &[0.0; 2], &[0.0; 2]]).unwrap();
    let mut atr_words = Vec::new();
    raw::VolatilityCodec::atr(1).snapshot_bound(seed_atr, &mut atr_words).unwrap();
    // bound layout for VolatilityCodec::width: [atr(3), ema(3), prior(1), binding(4)]
    let mut bound = atr_words[..3].to_vec();
    bound.extend(raw::ema_final_state(&[2.0_f64.powi(-950)], 1).unwrap());
    bound.push(0.0); // prior close
    bound.extend_from_slice(&[5.0, 2.0, ep as f64, f64::INFINITY]);
    let kcw_codec = raw::VolatilityCodec::width(ep, 2, f64::INFINITY);
    let mut kcw_st = kcw_codec.restore_bound(&bound).unwrap();
    let mut out_kcw = [0.0; 2];
    kcw_codec.advance_block(&mut kcw_st, [&h_kcw[1..], &l_kcw[1..], &c_kcw[1..]], &mut out_kcw).unwrap();
    assert_eq!(out_kcw[1], f64::INFINITY, "kcw infinite mult with lowered ATR and subnormal lowered EMA");

    // asi: r == 0 (h == l == cp == op) must still propagate NaN/inf in open/close or t == 0
    let o_nan = [10.0, f64::NAN];
    let h_flat = [10.0, 10.0];
    let l_flat = [10.0, 10.0];
    let c_flat = [10.0, 10.0];
    assert!(raw::asi(&o_nan, &h_flat, &l_flat, &c_flat, 3.0)[1].is_nan());
    let c_nan = [10.0, f64::NAN];
    assert!(raw::asi(&h_flat, &h_flat, &l_flat, &c_nan, 3.0)[1].is_nan());
    assert!(raw::asi(&h_flat, &h_flat, &l_flat, &c_flat, 0.0)[1].is_nan());
}

#[test]
fn macd_signal_and_histogram_prefix_invariant_before_later_overflow() {
    let head: Vec<f64> = (1..=4).map(|i| i as f64 * 2.0_f64.powi(-1020)).collect();
    let mut full = head.clone();
    full.extend([-1.7e308; 4]);
    full.push(1.7e308);

    let head_sig = raw::macd_signal(&head, 1, 4, 1);
    let full_sig = raw::macd_signal(&full, 1, 4, 1);
    assert_eq!(head_sig[3].to_bits(), (1.5 * 2.0_f64.powi(-1020)).to_bits());
    assert_eq!(full_sig[3].to_bits(), head_sig[3].to_bits(), "macd_signal prefix changed by future overflow");

    let head_hist = raw::macd_histogram(&head, 1, 4, 1);
    let full_hist = raw::macd_histogram(&full, 1, 4, 1);
    assert_eq!(full_hist[3].to_bits(), head_hist[3].to_bits(), "macd_histogram prefix changed by future overflow");

    // Multi-bar signal seed before a later overflow
    let mut head_long: Vec<f64> = (1..=14).map(|i| i as f64 * 2.0_f64.powi(-1020)).collect();
    let mut full_long = head_long.clone();
    full_long.extend([-1.7e308; 10]);
    full_long.push(1.7e308);
    let hs = raw::macd_signal(&head_long, 1, 10, 4);
    let fs = raw::macd_signal(&full_long, 1, 10, 4);
    let hh = raw::macd_histogram(&head_long, 1, 10, 4);
    let fh = raw::macd_histogram(&full_long, 1, 10, 4);
    for i in 12..14 {
        assert_eq!(fs[i].to_bits(), hs[i].to_bits(), "macd_signal:1,10,4 row {i}");
        assert_eq!(fh[i].to_bits(), hh[i].to_bits(), "macd_histogram:1,10,4 row {i}");
    }
    // Overflow inside a multi-bar signal seed that averages back to a finite plain state at `si`
    let seed_back = [-1.7e308, -1.7e308, -1.7e308, 1.7e308, -1.0e308, 100.0];
    let sb_sig = raw::macd_signal(&seed_back, 1, 4, 2);
    assert!(sb_sig[4].is_finite() && sb_sig[5].is_finite());
    head_long.clear();
}

#[test]
fn macd_signal_codec_overflow_resume_matches_batch() {
    let seed_back = [-1.7e308, -1.7e308, -1.7e308, 1.7e308, -1.0e308, 100.0];
    let sb_sig = raw::macd_signal(&seed_back, 1, 4, 2);
    let sb_k = IndicatorKernel::Macd { fast: 1, slow: 4, signal: Some(2), histogram: false };
    let sb_st = crate::raw::codec_test_support::capture_words(sb_k.clone(), &[&seed_back[..5]], 0).unwrap();
    assert_eq!(crate::raw::codec_test_support::resume_one(sb_k, &[&seed_back], 0, 5, &sb_st).unwrap().0.to_bits(), sb_sig[5].to_bits());
    let mut head_long: Vec<f64> = (1..=14).map(|i| i as f64 * 2.0_f64.powi(-1020)).collect();
    let mut full_long = head_long.clone();
    full_long.extend([-1.7e308; 10]);
    full_long.push(1.7e308);
    let fs = raw::macd_signal(&full_long, 1, 10, 4);
    let macd_k = IndicatorKernel::Macd { fast: 1, slow: 10, signal: Some(4), histogram: false };
    let st_head = crate::raw::codec_test_support::capture_words(macd_k.clone(), &[&head_long], 0).unwrap();
    let (out_sig, st_res) = crate::raw::codec_test_support::resume_batch(macd_k.clone(), &[&full_long], 0, head_long.len(), &st_head).unwrap();
    let st_full = crate::raw::codec_test_support::capture_words(macd_k.clone(), &[&full_long], 0).unwrap();
    assert_eq!(st_res, st_full, "macd_signal final state matches resumed state");
    for (i, (&got, &want)) in out_sig.iter().zip(&fs[head_long.len()..]).enumerate() {
        assert_eq!(got.to_bits(), want.to_bits(), "macd_signal resume row {i}");
    }
    let mut cur = st_head;
    for (row, &want) in fs.iter().enumerate().skip(head_long.len()) {
        let (v, nxt) = crate::raw::codec_test_support::resume_one(macd_k.clone(), &[&full_long], 0, row, &cur).unwrap();
        assert_eq!(v.to_bits(), want.to_bits(), "macd_signal_resume_one row {row}");
        cur = nxt;
    }
    assert_eq!(cur, st_full);
    head_long.clear();
}

#[test]
fn ttm_squeeze_on_wide_tr_uses_signed_high_minus_low() {
    for power in [0_i32, 1023, -1070] {
        let s = volas_numeric::ieee::shift(1.0, power);
        assert!(s > 0.0 && s.is_finite(), "power={power}: s={s:e}");
        // Inverted high < low: signed high - low = -3*s, gaps = 0.75*s and 2.25*s,
        // so true range is 2.25*s (not |high - low| = 3*s).
        // Bollinger half-width = 20 * 0.125*s = 2.5*s; 2.5*s < 2.25*s is false (0.0).
        let high = [-1.5 * s; 3];
        let low = [1.5 * s; 3];
        let close = [-0.75 * s, 0.75 * s, 1.0 * s];
        let got = ttm_squeeze_on_f64(&high, &low, &close, 2, 20.0, 1.0, 0);
        assert!(got[0].is_nan() && got[1].is_nan(), "power={power} warmup");
        assert_eq!(got[2], 0.0, "power={power} inverted high/low must give 0.0");

        // Normal high >= low: signed high - low = 3*s, so true range is 3*s,
        // and 2.5*s < 3.0*s is true (1.0).
        let got_norm = ttm_squeeze_on_f64(&low, &high, &close, 2, 20.0, 1.0, 0);
        assert!(got_norm[0].is_nan() && got_norm[1].is_nan(), "power={power} normal warmup");
        assert_eq!(got_norm[2], 1.0, "power={power} normal high/low must give 1.0");
    }
}

#[test]
fn ma_stage_read_wide_refuses_malformed_states() {
    for kind in [3_usize, 4, 8] {
        let stage = raw::MaStage::new(2, kind).unwrap();
        let full_len = stage.state_len();
        // Empty, truncated, and oversized states are declined with None (no panic).
        assert!(stage.read_wide(&[], f64::INFINITY).is_none(), "matype={kind} empty");
        assert!(stage.read_wide(&vec![0.0; full_len - 1], f64::INFINITY).is_none(), "matype={kind} short");
        assert!(stage.read_wide(&vec![0.0; full_len + 1], f64::INFINITY).is_none(), "matype={kind} long");
        // Invalid count words (negative, fractional, NaN, out-of-range) are declined.
        for bad_count in [-1.0, 0.5, f64::NAN, f64::INFINITY, (stage.lookback() + 2) as f64] {
            let mut st = vec![0.0; full_len];
            st[0] = bad_count;
            assert!(stage.read_wide(&st, f64::INFINITY).is_none(), "matype={kind} count={bad_count}");
        }
        // Valid unseeded state returns Wide::of(plain) instead of reading zero kernel words.
        let unseeded = stage.initial(20, 0).unwrap();
        let w_unseeded = stage.read_wide(&unseeded, f64::INFINITY).unwrap();
        assert_eq!(w_unseeded.value(), f64::INFINITY, "matype={kind} unseeded");
        assert!(stage.read_wide(&unseeded, f64::NAN).unwrap().is_nan(), "matype={kind} unseeded nan");

        // Valid seeded state recovers the exact overshooting Wide value.
        let mut xs = vec![-1.75e308; 20];
        xs.extend([1.75e308; 4]);
        let st = stage.state(xs.len(), 0, |i| xs[i]).unwrap();
        let scaled: Vec<f64> = xs.iter().map(|&x| x * 0.0625).collect();
        let want = raw::generic_ma(&scaled, 2, kind, 0).last().copied().unwrap();
        let got_wide = stage.read_wide(&st, f64::INFINITY).unwrap();
        assert_close(got_wide.at(4), want, 1e-12, &format!("matype={kind} wide recovery"));
        // Finite plain value passes through directly.
        assert_eq!(stage.read_wide(&st, 42.0).unwrap().value(), 42.0, "matype={kind} finite plain");
    }
    // Non-overshooting finite and recursive stages also admit state shape.
    let sma = raw::MaStage::new(3, 0).unwrap();
    assert!(sma.read_wide(&[], f64::INFINITY).is_none());
    let sma_st = sma.state(3, 0, |i| i as f64).unwrap();
    assert_eq!(sma.read_wide(&sma_st, f64::INFINITY).unwrap().value(), f64::INFINITY);
    let ema = raw::MaStage::new(2, 1).unwrap();
    let ema_st = ema.state(3, 0, |i| i as f64).unwrap();
    assert_eq!(ema.read_wide(&ema_st, f64::INFINITY).unwrap().value(), f64::INFINITY);

    // wide_finite_mean and recursive_within_magnitude reject mismatched kinds and shapes.
    assert!(ema.wide_finite_mean_in(&[1.0, 2.0], &[0.0, 0.0], 16, None, 0).unwrap().is_none());
    assert!(sma.wide_finite_mean_in(&[1.0], &[0.0, 0.0, 0.0], 16, None, 0).unwrap().is_none());
    assert!(sma.wide_finite_mean_in(&[f64::INFINITY, f64::NAN, 1.0], &[1.0, 0.0, 0.0], 16, None, 0).unwrap().is_none());
    assert!(sma.wide_finite_mean_in(&[f64::INFINITY, 1.0, 2.0], &[0.0, 0.0, 0.0], 16, None, 0).unwrap().is_none());
    assert!(sma.wide_finite_mean_in(&[f64::INFINITY, 1.0, 2.0], &[f64::NAN, 0.0, 0.0], 16, None, 0).unwrap().is_none());
    assert!(!sma.recursive_within_magnitude(&sma_st, 1e100));
    assert!(!ema.recursive_within_magnitude(&[], 1e100));
}

#[test]
fn mama_scale_chained_state_validates_exponent_range_and_resumes_accurately() {
    let stage = raw::MaStage::new(2, 7).unwrap();
    let state = stage.state(33, 0, |_| 0.0).unwrap();
    assert!(stage.admits_chained(&state));

    // Out-of-range shifts must be declined rather than returning an inadmissible state.
    for shift in [-1101, 1101, i32::MIN, i32::MAX] {
        assert!(
            stage.scale_chained_state(&state, shift).is_none(),
            "shift={shift} must be declined"
        );
    }

    // Boundary shifts +/-1100 remain admissible; a further shift of +/-1 must be declined.
    let hi = stage.scale_chained_state(&state, 600).unwrap();
    let hi = stage.scale_chained_state(&hi, 500).unwrap();
    assert!(stage.admits_chained(&hi));
    assert!(stage.scale_chained_state(&hi, 1).is_none());

    let lo = stage.scale_chained_state(&state, -600).unwrap();
    let lo = stage.scale_chained_state(&lo, -500).unwrap();
    assert!(stage.admits_chained(&lo));
    assert!(stage.scale_chained_state(&lo, -1).is_none());

    // Overflowing `spread + shift` in either direction must return None without panicking.
    let shifted_pos = stage.scale_chained_state(&state, 1).unwrap();
    let res = std::panic::catch_unwind(|| stage.scale_chained_state(&shifted_pos, i32::MAX));
    assert!(res.is_ok(), "1 + i32::MAX must not panic");
    assert!(res.unwrap().is_none(), "1 + i32::MAX must return None");

    let shifted_neg = stage.scale_chained_state(&state, -1).unwrap();
    let res = std::panic::catch_unwind(|| stage.scale_chained_state(&shifted_neg, i32::MIN));
    assert!(res.is_ok(), "-1 + i32::MIN must not panic");
    assert!(res.unwrap().is_none(), "-1 + i32::MIN must return None");

    // Valid scaling of an ordinary non-constant MAMA history followed by stepping on scaled
    // ordinary inputs must match direct MAMA evaluation on the scaled series.
    let prices: Vec<f64> = (0..50)
        .map(|i| 100.0 + 4.0 * (i as f64 * 0.37).sin() + 1.5 * (i as f64 * 0.13).cos())
        .collect();
    let scaled_prices: Vec<f64> = prices.iter().map(|&x| x * 2.0_f64.powi(-10)).collect();
    let want = stage.pass(&scaled_prices, 0, &mut ()).unwrap();

    let mut st = stage.state(36, 0, |i| prices[i]).unwrap();
    st = stage.scale_chained_state(&st, -10).unwrap();
    assert!(stage.admits_chained(&st));
    let mut next = vec![0.0; st.len()];
    for (row, &price) in scaled_prices.iter().enumerate().skip(36) {
        let got = stage.step_chained(row, price, &st, &mut next).unwrap();
        assert_close(got, want[row], 1e-12, &format!("scaled mama step row {row}"));
        std::mem::swap(&mut st, &mut next);
    }
}

#[test]
fn ttm_squeeze_on_handles_zero_multiplier_with_overflowed_atr_and_min_positive_edges() {
    // 1. kc_mult == 0.0 (and both 0.0) with finite OHLC whose TR overflows to +inf must stay
    //    invariant under power-of-two scaling (0.0, never NaN from 0.0 * inf).
    for exp in [0, 1022, 1023] {
        let s = 2.0_f64.powi(exp);
        let h = [1.5 * s; 4];
        let l = [-1.5 * s; 4];
        let c = [0.0; 4];
        for (bb_m, kc_m) in [(2.0, 0.0), (0.0, 0.0)] {
            let out = ttm_squeeze_on_f64(&h, &l, &c, 2, bb_m, kc_m, 0);
            assert!(out[0].is_nan() && out[1].is_nan());
            assert_eq!(out[2], 0.0, "exp={exp} bb={bb_m} kc={kc_m} row 2");
            assert_eq!(out[3], 0.0, "exp={exp} bb={bb_m} kc={kc_m} row 3");
        }
        // bb_mult == 0.0 with positive kc_mult and non-flat closes still detects containment.
        let c_var = [-s, s, -s, s];
        let out_bb0 = ttm_squeeze_on_f64(&h, &l, &c_var, 2, 0.0, 1.5, 0);
        assert_eq!(out_bb0[2], 1.0, "exp={exp} bb=0 kc=1.5 row 2");
        assert_eq!(out_bb0[3], 1.0, "exp={exp} bb=0 kc=1.5 row 3");
    }

    // 2. Subnormal stddev rounding up to MIN_POSITIVE (true sd = mp - 0.5*u < mp = atr) must
    //    match its power-of-two scaled twin (1.0, not 0.0).
    let mp = NORMAL_MIN;
    let u = SUBNORMAL_UNIT;
    let s = 2.0_f64.powi(500);
    let c_edge = [0.0, 0.0, 2.0 * mp - u];
    let h_edge = [0.0, mp, mp];
    let l_edge = [0.0, 0.0, 0.0];
    let got_edge = ttm_squeeze_on_f64(&h_edge, &l_edge, &c_edge, 2, 1.0, 1.0, 0)[2];
    let want_edge = ttm_squeeze_on_f64(
        &h_edge.map(|v| v * s),
        &l_edge.map(|v| v * s),
        &c_edge.map(|v| v * s),
        2,
        1.0,
        1.0,
        0,
    )[2];
    assert_eq!(want_edge, 1.0);
    assert_eq!(got_edge, want_edge, "sd rounding up to MIN_POSITIVE");

    // 3. Subnormal product bb_mult * sd rounding up to MIN_POSITIVE (true bb = mp - 0.5*u < mp = kc).
    let bb_m = 2.0_f64.powi(-500);
    let c_prod = [0.0, 0.0, (2.0 * mp - u) * s];
    let h_prod = [0.0, mp * s, mp * s];
    let got_prod = ttm_squeeze_on_f64(&h_prod, &l_edge, &c_prod, 2, bb_m, bb_m, 0)[2];
    let want_prod = ttm_squeeze_on_f64(&h_prod, &l_edge, &c_prod, 2, 1.0, 1.0, 0)[2];
    assert_eq!(want_prod, 1.0);
    assert_eq!(got_prod, want_prod, "bb product rounding up to MIN_POSITIVE");

    // 4. Infinite kc_mult with subnormal TR underflowing plain atr to 0.0 is +inf * (positive) = +inf -> 1.0,
    //    whereas truly zero TR keeps IEEE +inf * 0.0 = NaN.
    let h_tiny = [0.0, 0.0, u];
    let z = [0.0; 3];
    assert_eq!(ttm_squeeze_on_f64(&h_tiny, &z, &z, 2, 2.0, f64::INFINITY, 0)[2], 1.0);
    assert!(ttm_squeeze_on_f64(&z, &z, &z, 2, 2.0, f64::INFINITY, 0)[2].is_nan());
}
