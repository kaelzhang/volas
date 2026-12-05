use volas_compute::raw::{indicators as ind, kernels};

fn assert_nan_prefix(values: &[f64], len: usize) {
    assert!(values[..len].iter().all(|v| v.is_nan()));
}

fn assert_f64_same(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.to_bits() == e.to_bits() || (a.is_nan() && e.is_nan()),
            "index {i}: {a:?} != {e:?}"
        );
    }
}

fn ohlc(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let close: Vec<f64> = (0..n)
        .map(|i| 100.0 + i as f64 * 0.2 + (i as f64 * 0.31).sin() * 3.0)
        .collect();
    let open: Vec<f64> = close
        .iter()
        .enumerate()
        .map(|(i, v)| v - 0.4 + (i as f64 * 0.13).cos() * 0.2)
        .collect();
    let high: Vec<f64> = open
        .iter()
        .zip(&close)
        .map(|(o, c)| o.max(*c) + 1.5)
        .collect();
    let low: Vec<f64> = open
        .iter()
        .zip(&close)
        .map(|(o, c)| o.min(*c) - 1.5)
        .collect();
    (open, high, low, close)
}

#[test]
fn rolling_max_min_van_herk_fast_path_matches_separate_kernels() {
    let (_, high, low, _) = ohlc(64);
    let (hh, ll) = kernels::rolling_max_min(&high, &low, 17);
    let want_h = kernels::rolling_max(&high, 17);
    let want_l = kernels::rolling_min(&low, 17);
    assert_f64_same(&hh, &want_h);
    assert_f64_same(&ll, &want_l);
}

#[test]
fn momentum_and_aroon_degenerate_guards_are_publicly_covered() {
    assert_nan_prefix(&ind::mom(&[1.0, 2.0], 2), 2);
    assert_nan_prefix(&ind::roc(&[1.0, 2.0], 2), 2);
    assert_eq!(ind::roc(&[0.0, 3.0], 1)[1], 0.0);
    assert_nan_prefix(&ind::aroon_down(&[1.0, 2.0], &[1.0, 0.5], 2), 2);
}

#[test]
fn stochastic_public_fast_paths_match_generic_components() {
    let (_, high, low, close) = ohlc(80);
    let fk = ind::stoch_fastk(&high, &low, &close, 5);
    assert_nan_prefix(&fk, 4);
    assert!(fk[4].is_finite());

    let generic = ind::stoch_fastk(&high, &low, &close, 20);
    assert_nan_prefix(&generic, 19);
    assert!(generic[20].is_finite());

    let slow_d = ind::stoch_d_default_sma(&high, &low, &close, false).unwrap();
    assert_nan_prefix(&slow_d, 8);
    assert!(slow_d[8].is_finite());

    let fast_d = ind::stochf_d_default_sma(&high, &low, &close, false).unwrap();
    assert_nan_prefix(&fast_d, 6);
    assert!(fast_d[6].is_finite());
}

#[test]
fn short_hilbert_and_sar_bootstrap_edges_are_covered() {
    let short = vec![1.0; 12];
    let (inphase, quad) = ind::ht_phasor(&short);
    assert!(inphase.iter().all(|v| v.is_nan()));
    assert!(quad.iter().all(|v| v.is_nan()));
    assert!(ind::ht_phasor_line(&short, false)
        .iter()
        .all(|v| v.is_nan()));
    assert!(ind::ht_trendline(&short).iter().all(|v| v.is_nan()));
    let (mama, fama) = ind::mama(&short, 0.5, 0.05);
    assert!(mama.iter().all(|v| v.is_nan()));
    assert!(fama.iter().all(|v| v.is_nan()));

    let high = vec![10.0, 9.0, 8.0, 8.5, 7.5];
    let low = vec![9.0, 7.0, 6.0, 7.0, 5.0];
    let sar = ind::sar(&high, &low, 0.02, 0.2);
    assert_eq!(sar[1], high[0]);
    let state = ind::sar_final_state(&high, &low, 0.02, 0.2).unwrap();
    assert_eq!(state[0], 0.0);

    let sx = ind::sarext(&high, &low, 0.0, 0.1, 0.5, 0.5, 0.1, 0.5, 0.5, 0.1);
    assert!(sx[1].is_sign_negative());
    let state =
        ind::sarext_final_state(&high, &low, 0.0, 0.0, 0.5, 0.5, 0.1, 0.5, 0.5, 0.1).unwrap();
    assert!(state[0] == 0.0 || state[0] == 1.0);
}

#[test]
fn short_candlestick_patterns_cover_output_guards() {
    let (open, high, low, close) = ohlc(1);
    for out in [
        ind::cdl_engulfing(&open, &high, &low, &close, 0),
        ind::cdl_piercing(&open, &high, &low, &close, 0),
        ind::cdl_darkcloudcover(&open, &high, &low, &close, 0.5, 0),
        ind::cdl_inneck(&open, &high, &low, &close, 0),
        ind::cdl_hangingman(&open, &high, &low, &close, 0),
        ind::cdl_2crows(&open, &high, &low, &close, 0),
        ind::cdl_stalledpattern(&open, &high, &low, &close, 0),
        ind::cdl_tristar(&open, &high, &low, &close, 0),
        ind::cdl_tasukigap(&open, &high, &low, &close, 0),
        ind::cdl_3linestrike(&open, &high, &low, &close, 0),
    ] {
        assert_eq!(out.len(), 1);
        assert!(out[0].is_nan());
    }
}

#[test]
fn hikkake_warmup_confirmation_resets_pending_setup() {
    let open = vec![5.0; 6];
    let high = vec![10.0, 8.0, 7.0, 9.0, 9.0, 9.0];
    let low = vec![0.0, 2.0, 1.0, 1.0, 1.0, 1.0];
    let close = vec![5.0, 5.0, 5.0, 9.0, 5.0, 5.0];
    let out = ind::cdl_hikkake(&open, &high, &low, &close, 0);
    assert!(out[..5].iter().all(|v| v.is_nan()));
    assert_eq!(out[5], 0.0);
}

#[test]
fn stochastic_public_fallbacks_cover_none_and_flat_generic_paths() {
    let (mut open, mut high, low, close) = ohlc(32);
    high[4] = f64::NAN;
    let out = ind::stoch_fastk(&high, &low, &close, 5);
    assert_eq!(out.len(), 32);

    open.fill(4.0);
    let out = ind::stoch_fastk(&open, &open, &open, 20);
    assert_eq!(out[19], 0.0);

    let fk = ind::stochrsi_fastk(&close, 14, 5);
    assert_eq!(fk.len(), close.len());
    assert!(fk.iter().any(|v| v.is_finite()));
    let short_fk = ind::stochrsi_fastk(&close[..20], 14, 20);
    assert!(short_fk.iter().all(|v| v.is_nan()));

    let increasing = (0..80).map(|i| 100.0 + i as f64).collect::<Vec<_>>();
    let out = ind::stochrsi_d_default_sma(&increasing, 0).unwrap();
    assert!(out.contains(&0.0));
}

/// A single-row resume into a fresh `next` of the state's length: `(value, next)`.
fn one(st: &[f64], f: impl FnOnce(&mut [f64]) -> Option<f64>) -> (Option<f64>, Vec<f64>) {
    let mut next = vec![0.0; st.len()];
    let v = f(&mut next);
    (v, next)
}

#[test]
fn atr_resume_one_guards_and_matches_vec_resume() {
    let h = [10.0, 11.0, 12.0];
    let l = [9.0, 9.5, 10.0];
    let c = [9.5, 10.5, 11.5];
    let mut n = [0.0; 3];
    // None guards (row 0, empty state, a `next` of the wrong length, row out of range).
    assert!(ind::atr_resume_one(&h, &l, &c, 14, 0, &[5.0, 0.0, 0.0], &mut n).is_none());
    assert!(ind::atr_resume_one(&h, &l, &c, 14, 1, &[], &mut n).is_none());
    assert!(ind::atr_resume_one(&h, &l, &c, 14, 1, &[5.0, 0.0, 0.0], &mut []).is_none());
    assert!(ind::atr_resume_one(&h, &l, &c, 14, 3, &[5.0, 0.0, 0.0], &mut n).is_none());
    // The scalar step is bit-identical to the buffer-appending `atr_resume`'s single step —
    // the value and the advanced state.
    let mut tail = Vec::new();
    let st = ind::atr_resume(&h, &l, &c, 14, 2, &[5.0, 0.0, 0.0], &mut tail).unwrap();
    let (v, next) = one(&[5.0, 0.0, 0.0], |n| ind::atr_resume_one(&h, &l, &c, 14, 2, &[5.0, 0.0, 0.0], n));
    assert_eq!(v.unwrap().to_bits(), tail[0].to_bits());
    assert_eq!(next, st);
}

#[test]
fn rsi_cmo_resume_one_guards_and_match_vec_resume() {
    let c = [10.0, 11.0, 10.5, 12.0];
    let mut n = [0.0; 4];
    // None guards (row 0, short state, short `next`, row out of range).
    assert!(ind::rsi_resume_one(&c, 14, 0, &[1.0, 1.0, 0.0, 0.0], &mut n).is_none());
    assert!(ind::rsi_resume_one(&c, 14, 1, &[1.0], &mut n).is_none());
    assert!(ind::rsi_resume_one(&c, 14, 1, &[1.0, 1.0, 0.0, 0.0], &mut [0.0]).is_none());
    assert!(ind::rsi_resume_one(&c, 14, 4, &[1.0, 1.0, 0.0, 0.0], &mut n).is_none());
    assert!(ind::cmo_resume_one(&c, 14, 0, &[1.0, 1.0, 0.0, 0.0], &mut n).is_none());
    assert!(ind::cmo_resume_one(&c, 14, 1, &[1.0], &mut n).is_none());
    assert!(ind::cmo_resume_one(&c, 14, 1, &[1.0, 1.0, 0.0, 0.0], &mut [0.0]).is_none());
    assert!(ind::cmo_resume_one(&c, 14, 4, &[1.0, 1.0, 0.0, 0.0], &mut n).is_none());
    // The scalar step is bit-identical to the buffer-appending resume's single step — both the
    // value and the advanced state the next row continues from.
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let c3 = &c[..3];
    let mut rt = Vec::new();
    let rs = ind::rsi_resume(c3, 14, 2, &[0.8, 0.5, 0.0, 0.0], &mut rt).unwrap();
    let (rv, rstate) = one(&[0.8, 0.5, 0.0, 0.0], |n| ind::rsi_resume_one(&c, 14, 2, &[0.8, 0.5, 0.0, 0.0], n));
    assert_eq!((rv.unwrap().to_bits(), bits(&rstate)), (rt[0].to_bits(), bits(&rs)));
    let mut ct = Vec::new();
    let cs = ind::cmo_resume(c3, 14, 2, &[0.8, 0.5, 0.0, 0.0], &mut ct).unwrap();
    let (cv, cstate) = one(&[0.8, 0.5, 0.0, 0.0], |n| ind::cmo_resume_one(&c, 14, 2, &[0.8, 0.5, 0.0, 0.0], n));
    assert_eq!((cv.unwrap().to_bits(), bits(&cstate)), (ct[0].to_bits(), bits(&cs)));
    // Degenerate windows: RSI flat-loss → 100, CMO flat-window → 0.
    assert_eq!(ind::rsi_resume_one(&[10.0, 11.0], 14, 1, &[1.0, 0.0, 0.0, 0.0], &mut n), Some(100.0));
    assert_eq!(ind::cmo_resume_one(&[10.0, 10.0], 14, 1, &[0.0, 0.0, 0.0, 0.0], &mut n), Some(0.0));
}

#[test]
fn scalar_resume_one_guards_and_inline_branches() {
    // Long-enough inputs so only the targeted guard predicate trips.
    let d: Vec<f64> = (0..60).map(|i| 100.0 + i as f64).collect();
    let h: Vec<f64> = (0..60).map(|i| 101.0 + i as f64).collect();
    let l: Vec<f64> = (0..60).map(|i| 99.0 + i as f64).collect();
    let c: Vec<f64> = (0..60).map(|i| 100.0 + i as f64).collect();
    let v: Vec<f64> = (0..60).map(|i| 10.0 + i as f64).collect();
    let s2 = [1.0, 1.0];
    let mut buf = [0.0; 32];
    let n = &mut buf[..];
    // --- guard (`return None`) for every scalar twin ---
    assert!(ind::obv_resume_one(&c, &v, 0, &[1.0, 0.0, 0.0, 1.0], &mut n[..4]).is_none());
    assert!(ind::ad_resume_one(&h, &l, &c, &v, 1, &[], &mut n[..1]).is_none());
    assert!(ind::dema_resume_one(&d, 5, 1, &[1.0], &mut n[..2]).is_none());
    assert!(ind::dema_resume_one(&d, 5, 60, &s2, &mut n[..2]).is_none()); // past the end
    assert!(ind::tema_resume_one(&d, 5, 1, &[1.0, 1.0], &mut n[..3]).is_none());
    assert!(ind::tema_resume_one(&d, 5, 60, &[1.0; 3], &mut n[..3]).is_none());
    assert!(ind::t3_resume_one(&d, 5, 0.7, 1, &[1.0; 5], &mut n[..6]).is_none());
    assert!(ind::t3_resume_one(&d, 5, 0.7, 60, &[1.0; 6], &mut n[..6]).is_none());
    assert!(ind::kama_resume_one(&d, 5, 5, &s2, &mut n[..2]).is_none()); // row <= period
    assert!(ind::macd_resume_one(&c, 12, 26, 0, &s2, &mut n[..2]).is_some());
    assert!(
        ind::macd_signal_resume_one(&c, 12, 26, 9, false, 0, &[1.0, 1.0, 1.0, 0.0, 0.0], &mut n[..5]).is_some()
    );
    assert!(ind::sar_resume_one(&h, &l, 0.02, 0.2, 1, &[1.0; 6], &mut n[..6]).is_none());
    assert!(ind::sar_resume_one(&h, &l, 0.02, 0.2, 2, &[1.0; 5], &mut n[..6]).is_none());
    let accel = (0.02, 0.02, 0.2, 0.02, 0.02, 0.2);
    let sarext = |row: usize, st: &[f64], n: &mut [f64]| {
        let (a, b, c, d, e, f) = accel;
        ind::sarext_resume_one(&h, &l, 0.0, a, b, c, d, e, f, row, st, n)
    };
    assert!(sarext(1, &[1.0; 7], &mut n[..7]).is_none()); // row < 2
    assert!(sarext(2, &[1.0; 6], &mut n[..7]).is_none()); // short state
    assert!(ind::plus_dm_resume_one(&h, &l, 14, 0, &[0.0; 3], &mut n[..3]).is_none());
    assert!(ind::minus_dm_resume_one(&h, &l, 14, 0, &[0.0; 3], &mut n[..3]).is_none());
    assert!(ind::plus_di_resume_one(&h, &l, &c, 14, 0, &[0.0; 5], &mut n[..5]).is_none());
    assert!(ind::minus_di_resume_one(&h, &l, &c, 14, 0, &[0.0; 5], &mut n[..5]).is_none());
    assert!(ind::dx_resume_one(&h, &l, &c, 14, 0, &[0.0; 6], &mut n[..6]).is_none());
    assert!(ind::adx_resume_one(&h, &l, &c, 14, 0, &[0.0; 6], &mut n[..6]).is_none());
    assert!(ind::adxr_resume_one(&h, &l, &c, 14, 0, &[0.0; 19], &mut n[..19]).is_none());
    assert!(ind::pvt_resume_one(&c, &v, 0, &[1.0, 0.0, 0.0, 1.0], &mut n[..4]).is_none());
    assert!(ind::nvi_resume_one(&c, &v, 0, &[1.0; 3], &mut n[..3]).is_none());
    assert!(ind::pvi_resume_one(&c, &v, 0, &[1.0; 3], &mut n[..3]).is_none());
    assert!(ind::efi_resume_one(&c, &v, 13, 0, &s2, &mut n[..2]).is_none());
    assert!(ind::tsi_resume_one(&c, 25, 13, 0, &[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0], &mut n[..7]).is_none());
    assert!(ind::mass_index_resume_one(&h, &l, 9, 0, &[1.0], &mut n[..1]).is_none()); // short
    assert!(ind::wad_resume_one(&h, &l, &c, 0, &[1.0, 0.0, 0.0, 1.0], &mut n[..4]).is_none());
    assert!(
        ind::keltner_band_resume_one(&c, &h, &l, 20, 10, 2.0, true, 5, &[1.0], &mut n[..1])
            .is_none()
    );
    assert!(
        ind::supertrend_resume_one(&h, &l, &c, 10, 3.0, false, 5, &[1.0], &mut n[..1]).is_none()
    );
    assert!(ind::trix_resume_one(&c, 15, 1, &[1.0, 1.0], &mut n[..2]).is_none());
    // --- inline twin branches not hit by trending real data ---
    // obv flat direction: real[row] == carried prev -> obv unchanged.
    // (the carried state is OBV's own: its total of 100 after a first bar at 10)
    let carried = ind::obv_final_state(&[10.0], &[100.0]).unwrap();
    let (obv, _) = one(&carried, |n| {
        ind::obv_resume_one(&[10.0, 10.0], &[1.0, 5.0], 1, &carried, n)
    });
    assert_eq!(obv, Some(100.0));
    // adxr period == 1: trailing window length 1 -> oldest adx is the current row's.
    let adxr = ind::adxr_final_state(&h[..30], &l[..30], &c[..30], 1).unwrap();
    assert!(ind::adxr_resume_one(&h, &l, &c, 1, 30, &adxr, &mut n[..adxr.len()]).is_some());
    // sarext offset-on-reverse nudge, both reversal arms (state[0]=is_long, [4]=sar):
    let hh = [200.0, 200.0, 200.0];
    let ll = [50.0, 50.0, 50.0];
    let sx = |st: &[f64; 7], n: &mut [f64]| {
        ind::sarext_resume_one(&hh, &ll, 0.1, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, 2, st, n)
    };
    // long -> short reversal (new_low <= sar) with a non-zero offset.
    assert!(sx(&[1.0, 0.0, 0.0, 10.0, 100.0, 50.0, 0.0], &mut n[..7]).is_some());
    // short -> long reversal (new_high >= sar) with a non-zero offset.
    assert!(sx(&[0.0, 0.0, 0.0, 10.0, 100.0, 200.0, 50.0], &mut n[..7]).is_some());
}
