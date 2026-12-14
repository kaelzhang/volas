use crate::indicators as prod;
use crate::kernels as prod_kern;
use crate::raw::indicators::test_support::{budget, col, prop_options, values};
use crate::raw::{indicators as ind, kernels};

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
    let opt = prop_options();
    let ws = crate::raw::codec_test_support::workspace();
    let (hh, ll) = kernels::rolling_max_min_in(&high, &low, 17, &ws, 0).unwrap();
    let want_h = values(prod_kern::rolling_max(&col(&high), 17, opt, &mut budget()).unwrap());
    let want_l = values(prod_kern::rolling_min(&col(&low), 17, opt, &mut budget()).unwrap());
    assert_f64_same(&hh, &want_h);
    assert_f64_same(&ll, &want_l);
}

#[test]
fn momentum_and_aroon_degenerate_guards_are_publicly_covered() {
    let opt = prop_options();
    assert_nan_prefix(&values(prod::mom(&col(&[1.0, 2.0]), 2, opt, &mut budget()).unwrap()), 2);
    assert_nan_prefix(&values(prod::roc(&col(&[1.0, 2.0]), 2, opt, &mut budget()).unwrap()), 2);
    assert_eq!(values(prod::roc(&col(&[0.0, 3.0]), 1, opt, &mut budget()).unwrap())[1], 0.0);
    assert_nan_prefix(&values(prod::aroon_down(&col(&[1.0, 2.0]), &col(&[1.0, 0.5]), 2, 0, opt, &mut budget()).unwrap()), 2);
}

#[test]
fn stochastic_public_fast_paths_match_generic_components() {
    use crate::raw::codec_test_support::column_values_with;
    let (_, high, low, close) = ohlc(80);
    let opt = prop_options();
    let (hc, lc, cc) = (col(&high), col(&low), col(&close));
    let fk = values(prod::stoch_fastk(&hc, &lc, &cc, 5, opt, &mut budget()).unwrap());
    assert_nan_prefix(&fk, 4);
    assert!(fk[4].is_finite());

    let generic = values(prod::stoch_fastk(&hc, &lc, &cc, 20, opt, &mut budget()).unwrap());
    assert_nan_prefix(&generic, 19);
    assert!(generic[20].is_finite());

    let slow_d = column_values_with(
        crate::IndicatorKernel::Stochastic { period: 5, stages: [ind::MaStage::new(3, 0), ind::MaStage::new(3, 0)], rsi_period: None },
        opt, &[&high, &low, &close], 0,
    ).unwrap();
    assert_nan_prefix(&slow_d, 8);
    assert!(slow_d[8].is_finite());

    let fast_d = column_values_with(
        crate::IndicatorKernel::Stochastic { period: 5, stages: [ind::MaStage::new(3, 0), None], rsi_period: None },
        opt, &[&high, &low, &close], 0,
    ).unwrap();
    assert_nan_prefix(&fast_d, 6);
    assert!(fast_d[6].is_finite());
}

#[test]
fn short_hilbert_and_sar_bootstrap_edges_are_covered() {
    let opt = prop_options();
    let short = vec![1.0; 12];
    let sc = col(&short);
    let (inphase, quad) = prod::ht_phasor(&sc, opt, &mut budget()).unwrap();
    assert!(values(inphase).iter().all(|v| v.is_nan()));
    assert!(values(quad).iter().all(|v| v.is_nan()));
    assert!(values(prod::ht_phasor_line(&sc, false, opt, &mut budget()).unwrap())
        .iter()
        .all(|v| v.is_nan()));
    assert!(values(prod::ht_trendline(&sc, opt, &mut budget()).unwrap()).iter().all(|v| v.is_nan()));
    let (mama, fama) = prod::mama(&sc, 0.5, 0.05, opt, &mut budget()).unwrap();
    assert!(values(mama).iter().all(|v| v.is_nan()));
    assert!(values(fama).iter().all(|v| v.is_nan()));

    let high = vec![10.0, 9.0, 8.0, 8.5, 7.5];
    let low = vec![9.0, 7.0, 6.0, 7.0, 5.0];
    let (hc, lc) = (col(&high), col(&low));
    let sar = values(prod::sar(&hc, &lc, 0.02, 0.2, opt, &mut budget()).unwrap());
    assert_eq!(sar[1], high[0]);
    let sar_k = crate::IndicatorKernel::Sar { acceleration: 0.02, maximum: 0.2 };
    let state = crate::raw::codec_test_support::capture_words(sar_k.clone(), &[&high, &low], 0).unwrap();
    assert!(!state.is_empty());

    let sx = values(prod::sarext(&hc, &lc, 0.0, 0.1, 0.5, 0.5, 0.1, 0.5, 0.5, 0.1, opt, &mut budget()).unwrap());
    assert!(sx[1].is_sign_negative());
    let sx_k = crate::IndicatorKernel::SarExt {
        start_value: 0.0, offset_on_reverse: 0.0, long: [0.5, 0.5, 0.1], short: [0.5, 0.5, 0.1],
    };
    let state = crate::raw::codec_test_support::capture_words(sx_k, &[&high, &low], 0).unwrap();
    assert!(!state.is_empty());
}

#[test]
fn short_candlestick_patterns_cover_output_guards() {
    let opt = prop_options();
    let (open, high, low, close) = ohlc(1);
    let (oc, hc, lc, cc) = (col(&open), col(&high), col(&low), col(&close));
    for name in [
        "engulfing", "piercing", "darkcloudcover", "inneck", "hangingman",
        "2crows", "stalledpattern", "tristar", "tasukigap", "3linestrike",
    ] {
        let out = values(match prod::candle_column_pattern(name).unwrap().0 {
            prod::CandleColumnPattern::Plain(f) => f(&oc, &hc, &lc, &cc, 0, opt, &mut budget()).unwrap(),
            prod::CandleColumnPattern::Penetration { f, default } => f(&oc, &hc, &lc, &cc, default, 0, opt, &mut budget()).unwrap(),
        });
        assert_eq!(out.len(), 1);
        assert!(out[0].is_nan());
    }
}

#[test]
fn hikkake_warmup_confirmation_resets_pending_setup() {
    let opt = prop_options();
    let open = col(&[5.0; 6]);
    let high = col(&[10.0, 8.0, 7.0, 9.0, 9.0, 9.0]);
    let low = col(&[0.0, 2.0, 1.0, 1.0, 1.0, 1.0]);
    let close = col(&[5.0, 5.0, 5.0, 9.0, 5.0, 5.0]);
    let (prod::CandleColumnPattern::Plain(hikkake), _) = prod::candle_column_pattern("hikkake").unwrap() else { unreachable!() };
    let out = values(hikkake(&open, &high, &low, &close, 0, opt, &mut budget()).unwrap());
    assert!(out[..5].iter().all(|v| v.is_nan()));
    assert_eq!(out[5], 0.0);
}

#[test]
fn stochastic_public_fallbacks_cover_none_and_flat_generic_paths() {
    let opt = prop_options();
    let (mut open, mut high, low, close) = ohlc(32);
    high[4] = f64::NAN;
    let out = values(prod::stoch_fastk(&col(&high), &col(&low), &col(&close), 5, opt, &mut budget()).unwrap());
    assert_eq!(out.len(), 32);

    open.fill(4.0);
    let oc = col(&open);
    let out = values(prod::stoch_fastk(&oc, &oc, &oc, 20, opt, &mut budget()).unwrap());
    assert_eq!(out[19], 0.0);

    let cc = col(&close);
    let fk = values(prod::stochrsi_fastk(&cc, 14, 5, opt, &mut budget()).unwrap());
    assert_eq!(fk.len(), close.len());
    assert!(fk.iter().any(|v| v.is_finite()));
    let short_fk = values(prod::stochrsi_fastk(&col(&close[..20]), 14, 20, opt, &mut budget()).unwrap());
    assert!(short_fk.iter().all(|v| v.is_nan()));

    let increasing = (0..80).map(|i| 100.0 + i as f64).collect::<Vec<_>>();
    let out = values(prod::stochrsi_d_default_sma(&col(&increasing), 0, opt, &mut budget()).unwrap().unwrap());
    assert!(out.contains(&0.0));
}

#[test]
fn atr_resume_one_guards_and_matches_vec_resume() {
    use crate::raw::codec_test_support::{capture_words, resume_batch, resume_one, workspace};
    use crate::{IndicatorCodec, IndicatorKernel};
    use crate::{Clock, IndicatorOptions};
    let h = [10.0, 11.0, 12.0];
    let l = [9.0, 9.5, 10.0];
    let c = [9.5, 10.5, 11.5];
    let kernel = IndicatorKernel::Volatility(ind::VolatilityCodec::atr(14));
    let codec = IndicatorCodec::new(kernel.clone(), IndicatorOptions::default()).unwrap();
    let ws = workspace();
    let st = capture_words(kernel.clone(), &[&h[..2], &l[..2], &c[..2]], 0).unwrap();
    assert!(resume_one(kernel.clone(), &[&h, &l, &c], 0, 0, &st).is_err());
    assert!(resume_one(kernel.clone(), &[&h, &l, &c], 0, 2, &[]).is_err());
    assert!(codec.advance_scalar_words(&st, &mut [], 2, &[Some(h[2]), Some(l[2]), Some(c[2])].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &ws).is_err());
    assert!(resume_one(kernel.clone(), &[&h, &l, &c], 0, 3, &st).is_err());
    let (tail, next_batch) = resume_batch(kernel.clone(), &[&h, &l, &c], 0, 2, &st).unwrap();
    let (v, next) = resume_one(kernel, &[&h, &l, &c], 0, 2, &st).unwrap();
    assert_eq!(v.to_bits(), tail[0].to_bits());
    assert_eq!(next, next_batch);
}

#[test]
fn rsi_cmo_resume_one_guards_and_match_vec_resume() {
    use crate::column_kernel::gain_loss::GainLossCodec;
    use crate::raw::codec_test_support::{capture_words, resume_batch, resume_one, workspace};
    use crate::{IndicatorCodec, IndicatorKernel};
    use crate::{Clock, IndicatorOptions};
    let c: Vec<f64> = (0..20).map(|i| 10.0 + (i as f64) * 0.5 + (i % 3) as f64).collect();
    let ws = workspace();
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for kernel in [
        IndicatorKernel::GainLoss(GainLossCodec::rsi(14)),
        IndicatorKernel::GainLoss(GainLossCodec::cmo(14)),
    ] {
        let codec = IndicatorCodec::new(kernel.clone(), IndicatorOptions::default()).unwrap();
        let st = capture_words(kernel.clone(), &[&c[..18]], 0).unwrap();
        assert!(resume_one(kernel.clone(), &[&c], 0, 0, &st).is_err());
        assert!(resume_one(kernel.clone(), &[&c], 0, 18, &[1.0]).is_err());
        assert!(codec.advance_scalar_words(&st, &mut [0.0], 18, &[Some(c[18])].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &ws).is_err());
        assert!(resume_one(kernel.clone(), &[&c], 0, c.len(), &st).is_err());
        let (tail, batch_st) = resume_batch(kernel.clone(), &[&c[..19]], 0, 18, &st).unwrap();
        let (val, one_st) = resume_one(kernel, &[&c], 0, 18, &st).unwrap();
        assert_eq!((val.to_bits(), bits(&one_st)), (tail[0].to_bits(), bits(&batch_st)));
    }
    let up: Vec<f64> = (0..16).map(|i| 10.0 + i as f64).collect();
    let rsi_k = IndicatorKernel::GainLoss(GainLossCodec::rsi(14));
    let st = capture_words(rsi_k.clone(), &[&up[..15]], 0).unwrap();
    assert_eq!(resume_one(rsi_k, &[&up], 0, 15, &st).unwrap().0, 100.0);
    let flat = [10.0; 16];
    let cmo_k = IndicatorKernel::GainLoss(GainLossCodec::cmo(14));
    let st = capture_words(cmo_k.clone(), &[&flat[..15]], 0).unwrap();
    assert_eq!(resume_one(cmo_k, &[&flat], 0, 15, &st).unwrap().0, 0.0);
}

#[test]
fn scalar_resume_one_guards_and_inline_branches() {
    use crate::raw::codec_test_support::{capture_words, resume_one, workspace};
    use crate::{IndicatorCodec, IndicatorKernel};
    use crate::{Clock, IndicatorOptions};
    let d: Vec<f64> = (0..60).map(|i| 100.0 + i as f64).collect();
    let h: Vec<f64> = (0..60).map(|i| 101.0 + i as f64).collect();
    let l: Vec<f64> = (0..60).map(|i| 99.0 + i as f64).collect();
    let c: Vec<f64> = (0..60).map(|i| 100.0 + i as f64).collect();
    let v: Vec<f64> = (0..60).map(|i| 10.0 + i as f64).collect();
    let s2 = [1.0, 1.0];
    let mut buf = [0.0; 32];
    let n = &mut buf[..];
    // MaStage production primitives keep their direct guards.
    assert!(ind::dema_resume_one(&d, 5, 1, &[1.0], &mut n[..2]).is_none());
    assert!(ind::dema_resume_one(&d, 5, 60, &s2, &mut n[..2]).is_none());
    assert!(ind::tema_resume_one(&d, 5, 1, &[1.0, 1.0], &mut n[..3]).is_none());
    assert!(ind::tema_resume_one(&d, 5, 60, &[1.0; 3], &mut n[..3]).is_none());
    assert!(ind::t3_resume_one(&d, 5, 0.7, 1, &[1.0; 5], &mut n[..6]).is_none());
    assert!(ind::t3_resume_one(&d, 5, 0.7, 60, &[1.0; 6], &mut n[..6]).is_none());
    assert!(ind::kama_resume_one(&d, 5, 5, &s2, &mut n[..2], &volas_numeric::SpillBudget::new(1 << 20)).unwrap().is_none());
    // IndicatorCodec rejects short/forged states for every kernel.
    for (kernel, inputs, row) in [
        (IndicatorKernel::CumulativeVolume(ind::CumulativeVolume::Obv), vec![&c[..], &v[..]], 1usize),
        (IndicatorKernel::CumulativeVolume(ind::CumulativeVolume::Ad), vec![&h[..], &l[..], &c[..], &v[..]], 1),
        (IndicatorKernel::Macd { fast: 12, slow: 26, signal: None, histogram: false }, vec![&c[..]], 40),
        (IndicatorKernel::Macd { fast: 12, slow: 26, signal: Some(9), histogram: false }, vec![&c[..]], 40),
        (IndicatorKernel::Sar { acceleration: 0.02, maximum: 0.2 }, vec![&h[..], &l[..]], 2),
        (IndicatorKernel::SarExt { start_value: 0.0, offset_on_reverse: 0.0, long: [0.02, 0.02, 0.2], short: [0.02, 0.02, 0.2] }, vec![&h[..], &l[..]], 2),
        (IndicatorKernel::ElderForce { period: 13 }, vec![&c[..], &v[..]], 20),
        (IndicatorKernel::Tsi { long: 25, short: 13 }, vec![&c[..]], 40),
        (IndicatorKernel::MassIndex { period: 9 }, vec![&h[..], &l[..]], 30),
        (IndicatorKernel::CumulativeVolume(ind::CumulativeVolume::Wad), vec![&h[..], &l[..], &c[..]], 1),
        (IndicatorKernel::Volatility(ind::VolatilityCodec::keltner(20, 10, 2.0, true)), vec![&c[..], &h[..], &l[..]], 25),
        (IndicatorKernel::Volatility(ind::VolatilityCodec::supertrend(10, 3.0, false)), vec![&h[..], &l[..], &c[..]], 15),
        (IndicatorKernel::Trix { period: 15 }, vec![&c[..]], 45),
    ] {
        assert!(resume_one(kernel, &inputs, 0, row, &[1.0]).is_err());
    }
    // obv flat direction: real[row] == carried prev -> obv unchanged.
    let obv_k = IndicatorKernel::CumulativeVolume(ind::CumulativeVolume::Obv);
    let carried = capture_words(obv_k.clone(), &[&[10.0], &[100.0]], 0).unwrap();
    let (obv, _) = resume_one(obv_k, &[&[10.0, 10.0], &[100.0, 5.0]], 0, 1, &carried).unwrap();
    assert_eq!(obv, 100.0);
    // adxr period == 1: trailing window length 1 -> oldest adx is the current row's.
    let adxr_codec = IndicatorCodec::new(
        IndicatorKernel::Directional { line: crate::metadata::DirectionalLine::Adxr, period: 1 },
        IndicatorOptions::default(),
    )
    .unwrap();
    let ws = workspace();
    let hc = volas_core::Column::f64(h.clone());
    let lc = volas_core::Column::f64(l.clone());
    let cc = volas_core::Column::f64(c.clone());
    let mut adxr_state = adxr_codec.capture(&[&hc, &lc, &cc], 0, 0..30, &ws).unwrap();
    assert!(matches!(
        adxr_codec
            .advance_row(&mut adxr_state, 30, &[Some(h[30]), Some(l[30]), Some(c[30])], Clock::Observations, &ws)
            .unwrap(),
        crate::resume::StepOutcome::Value(Some(_))
    ));
    // sarext offset-on-reverse nudge, both reversal arms:
    for start in [100.0, -100.0] {
        let sx_k = IndicatorKernel::SarExt {
            start_value: start, offset_on_reverse: 0.1,
            long: [0.02, 0.02, 0.2], short: [0.02, 0.02, 0.2],
        };
        let hh = [120.0, 120.0, 200.0];
        let ll = [80.0, 80.0, 50.0];
        let st = capture_words(sx_k.clone(), &[&hh[..2], &ll[..2]], 0).unwrap();
        let (val, _) = resume_one(sx_k, &[&hh, &ll], 0, 2, &st).unwrap();
        assert!(val.is_finite());
    }
}
