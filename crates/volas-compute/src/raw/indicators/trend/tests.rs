use super::*;
use crate::raw::codec_test_support::{capture_words, resume_batch};
use crate::raw::indicators::test_support::*;
use crate::{IndicatorCodec, IndicatorKernel};
use crate::IndicatorOptions;

/// SAR resume, fed the carried state of a full compute over the head, reproduces the
/// tail of a full compute over the whole input — bit-for-bit.
#[test]
fn sar_resume_is_bit_identical_to_full() {
    let (high, low, _close) = ohlc(160);
    let (accel, max) = (0.02, 0.2);
    let full = values(crate::indicators::sar(&col(&high), &col(&low), accel, max, obs_options(), &mut budget()).unwrap());
    let kernel = IndicatorKernel::Sar { acceleration: accel, maximum: max };
    for &from in &[2usize, 3, 10, 40, 80, 120, 159] {
        let st = capture_words(kernel.clone(), &[&high[..from], &low[..from]], 0).unwrap();
        let (tail, _) = resume_batch(kernel.clone(), &[&high, &low], 0, from, &st).unwrap();
        assert_bits(&tail, &full[from..], "sar");
    }
    let mut saw_up = false;
    let mut saw_down = false;
    for w in full.windows(2) {
        if w[1] > w[0] { saw_up = true; }
        if w[1] < w[0] { saw_down = true; }
    }
    assert!(saw_up && saw_down, "fixture must swing both ways");
}

/// SAREXT resume (signed output) reproduces the full tail bit-for-bit, with a non-zero
/// `offset_on_reverse` so the reversal-offset nudges fire too.
#[test]
fn sarext_resume_is_bit_identical_to_full() {
    let (high, low, _close) = ohlc(160);
    let (offset, ail, al, aml, ais, as_, ams) = (0.1, 0.02, 0.02, 0.2, 0.03, 0.03, 0.25);
    for &start in &[0.0_f64, 1.0, -1.0] {
        let full = values(crate::indicators::sarext(&col(&high), &col(&low), start, offset, ail, al, aml, ais, as_, ams, obs_options(), &mut budget()).unwrap());
        let kernel = IndicatorKernel::SarExt {
            start_value: start, offset_on_reverse: offset,
            long: [ail, al, aml], short: [ais, as_, ams],
        };
        for &from in &[2usize, 5, 30, 70, 110, 159] {
            let st = capture_words(kernel.clone(), &[&high[..from], &low[..from]], 0).unwrap();
            let (tail, _) = resume_batch(kernel.clone(), &[&high, &low], 0, from, &st).unwrap();
            assert_bits(&tail, &full[from..], "sarext");
        }
    }
}

/// SAREXT bootstrap branches: positive start forces initial long, negative start forces
/// initial short, and non-zero offset nudges the stop on reversal.
#[test]
fn sarext_final_state_bootstrap_and_offset() {
    let (high, low, _close) = ohlc(80);
    let (al, aml, as_, ams) = (0.02, 0.2, 0.02, 0.2);
    let bootstrap = |start: f64, offset: f64| -> (Vec<f64>, Vec<f64>) {
        let full = values(crate::indicators::sarext(&col(&high), &col(&low), start, offset, al, al, aml, as_, as_, ams, obs_options(), &mut budget()).unwrap());
        let kernel = IndicatorKernel::SarExt {
            start_value: start, offset_on_reverse: offset,
            long: [al, al, aml], short: [as_, as_, ams],
        };
        let st = capture_words(kernel, &[&high, &low], 0).unwrap();
        (full, st)
    };
    let (full_zero, _) = bootstrap(0.0, 0.0);
    let (full_long, _) = bootstrap(5.0, 0.0);
    let (full_short, _) = bootstrap(-5.0, 0.0);
    assert_ne!(full_zero[1].to_bits(), full_long[1].to_bits(), "long bootstrap distinct");
    assert_ne!(full_zero[1].to_bits(), full_short[1].to_bits(), "short bootstrap distinct");
    assert_ne!(full_long[1].to_bits(), full_short[1].to_bits(), "long != short bootstrap");

    let (_, s_no_off) = bootstrap(0.0, 0.0);
    let (_, s_off) = bootstrap(0.0, 0.1);
    assert_ne!(s_no_off, s_off, "offset must move the stop");
}

/// SAR / SAREXT warm-up and misaligned-row resume guards.
#[test]
fn sar_guards_decline() {
    let (h, l, _c) = ohlc(20);
    let sar_k = IndicatorKernel::Sar { acceleration: 0.02, maximum: 0.2 };
    let st = capture_words(sar_k.clone(), &[&h[..2], &l[..2]], 0).unwrap();
    // Resuming at row 1 when state is at row 2 declines.
    assert!(resume_batch(sar_k.clone(), &[&h, &l], 0, 1, &st).is_err());
    // Capturing 1 bar (during warmup) succeeds and resumes to match full SAR.
    let st1 = capture_words(sar_k.clone(), &[&h[..1], &l[..1]], 0).unwrap();
    let (tail, _) = resume_batch(sar_k, &[&h, &l], 0, 1, &st1).unwrap();
    let sar_full = values(crate::indicators::sar(&col(&h), &col(&l), 0.02, 0.2, obs_options(), &mut budget()).unwrap());
    assert_bits(&tail, &sar_full[1..], "sar from warmup");

    let ext_k = IndicatorKernel::SarExt {
        start_value: 0.0, offset_on_reverse: 0.0,
        long: [0.02, 0.02, 0.2], short: [0.02, 0.02, 0.2],
    };
    let st7 = capture_words(ext_k.clone(), &[&h[..2], &l[..2]], 0).unwrap();
    assert!(resume_batch(ext_k.clone(), &[&h, &l], 0, 1, &st7).is_err());
    let st1 = capture_words(ext_k.clone(), &[&h[..1], &l[..1]], 0).unwrap();
    let (tail, _) = resume_batch(ext_k, &[&h, &l], 0, 1, &st1).unwrap();
    let ext_full = values(crate::indicators::sarext(&col(&h), &col(&l), 0.0, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, obs_options(), &mut budget()).unwrap());
    assert_bits(&tail, &ext_full[1..], "sarext from warmup");
}

/// The MA-family and ATR guards.
#[test]
fn ma_family_state_guards() {
    let data = series(60);
    assert!(SmoothingCodec::ema(0).capture(&data).is_none());

    let budget = volas_numeric::SpillBudget::new(1 << 20);
    assert!(kama_final_state(&data, 0, &budget).unwrap().is_none());
    assert!(kama_final_state(&data[..5], 30, &budget).unwrap().is_none());
    let mut nan_head = series(60);
    for x in nan_head.iter_mut().take(3) {
        *x = f64::NAN;
    }
    let via_head = kama_final_state(&nan_head, 10, &budget).unwrap().unwrap();
    let via_tail = kama_final_state(&nan_head[3..], 10, &budget).unwrap().unwrap();
    assert_eq!(via_head[0].to_bits(), via_tail[0].to_bits(), "kama leading-NaN recursion");
    assert_eq!(via_head[1].to_bits(), via_tail[1].to_bits());

    let kama_k = IndicatorKernel::MovingAverage(MaStage::new(10, 6).unwrap());
    let st = capture_words(kama_k.clone(), &[&data[..20]], 0).unwrap();
    assert!(resume_batch(kama_k.clone(), &[&data], 0, 10, &st).is_err());
    assert!(resume_batch(kama_k, &[&data], 0, 1000, &st).is_err());

    let (h, l, c) = ohlc(60);
    assert!(IndicatorCodec::new(IndicatorKernel::Volatility(VolatilityCodec::atr(0)), IndicatorOptions::default()).is_err());
    let atr_k = IndicatorKernel::Volatility(VolatilityCodec::atr(14));
    let st = capture_words(atr_k.clone(), &[&h, &l, &c], 0).unwrap();
    assert!(resume_batch(atr_k, &[&h, &l, &c], 0, 0, &st).is_err());
}
