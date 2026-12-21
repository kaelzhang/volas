use crate::resume::gain_loss::GainLossCodec;
use crate::indicators as prod;
use crate::raw::codec_test_support::{capture_words, resume_batch, resume_one};
use crate::raw::indicators::test_support::{budget, col, prop_options, values};
use crate::raw::indicators::{
    t3_activity, t3_pass, t3_resume_one, CumulativeVolume, KdjLine,
};
use crate::IndicatorKernel;

const Q: f64 = f64::from_bits(1);

#[test]
fn alma_preserves_a_price_weighted_by_a_gaussian_below_float_range() {
    for sign in [1.0, -1.0] {
        let close = col(&[0.0, sign * 1e308]);
        let expected = sign * 3.667874584178154e-40;
        let value = values(prod::alma(&close, 2, 0.0, 80.0, 0, prop_options(), &mut budget()).unwrap())[1];
        assert!((value / expected - 1.0).abs() < 2e-13, "ALMA returned {value}");
    }
}

#[test]
fn alma_preserves_a_constant_subnormal_window() {
    for q in [Q, -Q] {
        assert_eq!(values(prod::alma(&col(&[q; 2]), 2, 0.5, 6.0, 0, prop_options(), &mut budget()).unwrap())[1], q);
    }
}

#[test]
fn swma_preserves_a_constant_subnormal_window() {
    for q in [Q, -Q] {
        assert_eq!(values(prod::swma(&col(&[q; 4]), 0, prop_options(), &mut budget()).unwrap())[3], q);
    }
}

#[test]
fn t3_stages_preserve_subnormal_constants_in_batch_and_resume() {
    let ws_budget = volas_core::test_support::ar7_tracked_budget();
    let mut ws = ws_budget.try_reserve(0, "indicator codec test").unwrap();
    for q in [Q, -Q] {
        let close = [q; 16];
        let batch = t3_pass(&close, 3, 0.0, &mut ws).unwrap();
        assert_eq!(&batch[12..], &[q; 4]);
        crate::buf::drop_vec(batch, &mut ws);

        let state = t3_activity(&close[..13], 3).unwrap();
        assert_eq!(state, [q; 6]);
        let mut next = [0.0; 6];
        assert_eq!(t3_resume_one(&close, 3, 0.0, 13, &state, &mut next), Some(q));
        assert_eq!(next, [q; 6]);
        let t3_k = IndicatorKernel::Tillson { period: 3, vfactor: 0.0 };
        let st = capture_words(t3_k.clone(), &[&close[..13]], 0).unwrap();
        let (tail, terminal) = resume_batch(t3_k.clone(), &[&close], 0, 13, &st).unwrap();
        assert_eq!(tail, [q; 3]);
        assert_eq!(terminal, capture_words(t3_k, &[&close], 0).unwrap());
    }
}

#[test]
fn t3_combines_subnormal_stages_before_rounding() {
    for q in [Q, -Q] {
        assert_eq!(values(prod::t3(&col(&[q]), 1, 0.4, prop_options(), &mut budget()).unwrap())[0], q);
    }
}

#[test]
fn generic_t3_preserves_subnormal_constants() {
    for q in [Q, -Q] {
        assert_eq!(&values(prod::generic_ma(&col(&[q; 16]), 3, 8, 0, prop_options(), &mut budget()).unwrap())[12..], &[q; 4]);
    }
}

#[test]
fn adosc_keeps_a_constant_subnormal_ad_line_flat() {
    for q in [Q, -Q] {
        let high = [1.0; 5];
        let low = [0.0; 5];
        let volume = [q, 0.0, 0.0, 0.0, 0.0];
        let hc = col(&high);
        let batch = values(prod::adosc(&hc, &col(&low), &hc, &col(&volume), 3, 4, prop_options(), &mut budget()).unwrap());
        assert_eq!(&batch[3..], &[0.0; 2]);
        let adosc_k = IndicatorKernel::CumulativeVolume(CumulativeVolume::AdOsc { fast: 3, slow: 4 });
        let state = capture_words(adosc_k.clone(), &[&high[..3], &low[..3], &high[..3], &volume[..3]], 0).unwrap();
        let (tail, _) = resume_batch(adosc_k, &[&high, &low, &high, &volume], 0, 3, &state).unwrap();
        assert_eq!(tail, [0.0; 2]);
    }
}

#[test]
fn kdj_preserves_a_constant_subnormal_rsv_in_each_line() {
    let opt = prop_options();
    let high = [100.0; 4];
    let low = [0.0; 4];
    let close = [Q; 4];
    let (hc, lc, cc) = (col(&high), col(&low), col(&close));
    let lines = [
        (KdjLine::K, values(prod::kdj_k(&hc, &lc, &cc, 1, 2, Q, opt, &mut budget()).unwrap())),
        (KdjLine::D, values(prod::kdj_d(&hc, &lc, &cc, 1, 2, 2, Q, opt, &mut budget()).unwrap())),
        (KdjLine::J, values(prod::kdj_j(&hc, &lc, &cc, 1, 2, 2, Q, opt, &mut budget()).unwrap())),
    ];
    for (line, batch) in lines {
        assert_eq!(batch, [Q; 4]);
        let kdj_k = IndicatorKernel::Kdj { period_rsv: 1, period_k: 2, period_d: 2, init: Q, line };
        let state = capture_words(kdj_k.clone(), &[&high[..2], &low[..2], &close[..2]], 0).unwrap();
        let (tail, _) = resume_batch(kdj_k, &[&high, &low, &close], 0, 2, &state).unwrap();
        assert_eq!(tail, [Q; 2]);
    }
}

#[test]
fn rsi_seed_keeps_a_one_ulp_gain_between_normal_prices() {
    let a = f64::MIN_POSITIVE;
    let b = a + Q;
    assert_eq!(values(prod::rsi(&col(&[a, a, b]), 2, prop_options(), &mut budget()).unwrap())[2], 100.0);
}

#[test]
fn cmo_seed_keeps_a_one_ulp_move_in_either_direction() {
    let a = f64::MIN_POSITIVE;
    let b = a + Q;
    assert_eq!(values(prod::cmo(&col(&[a, a, b]), 2, prop_options(), &mut budget()).unwrap())[2], 100.0);
    assert_eq!(values(prod::cmo(&col(&[b, b, a]), 2, prop_options(), &mut budget()).unwrap())[2], -100.0);
}

#[test]
fn rsi_and_cmo_keep_the_ratio_during_a_long_flat_run() {
    let opt = prop_options();
    let from = 1074;
    for sign in [1.0, -1.0] {
        let mut close = vec![2.0 * sign; from + 600];
        close[0] = sign;
        let rsi_expected = if sign > 0.0 { 100.0 } else { 0.0 };
        let cmo_expected = 100.0 * sign;
        let cc = col(&close);
        let rsi_batch = values(prod::rsi(&cc, 2, opt, &mut budget()).unwrap());
        let cmo_batch = values(prod::cmo(&cc, 2, opt, &mut budget()).unwrap());
        assert!(rsi_batch[2..].iter().all(|&v| v == rsi_expected), "RSI at row 1076 = {}", rsi_batch[1076]);
        assert!(cmo_batch[2..].iter().all(|&v| v == cmo_expected), "CMO at row 1076 = {}", cmo_batch[1076]);

        let rsi_k = IndicatorKernel::GainLoss(GainLossCodec::rsi(2));
        let cmo_k = IndicatorKernel::GainLoss(GainLossCodec::cmo(2));
        let mut rsi_state = capture_words(rsi_k.clone(), &[&close[..from]], 0).unwrap();
        let mut cmo_state = capture_words(cmo_k.clone(), &[&close[..from]], 0).unwrap();
        let (rsi_tail, _) = resume_batch(rsi_k.clone(), &[&close], 0, from, &rsi_state).unwrap();
        let (cmo_tail, _) = resume_batch(cmo_k.clone(), &[&close], 0, from, &cmo_state).unwrap();
        assert_eq!(rsi_tail, rsi_batch[from..]);
        assert_eq!(cmo_tail, cmo_batch[from..]);
        for row in from..close.len() {
            let (rv, next_rsi) = resume_one(rsi_k.clone(), &[&close], 0, row, &rsi_state).unwrap();
            let (cv, next_cmo) = resume_one(cmo_k.clone(), &[&close], 0, row, &cmo_state).unwrap();
            assert_eq!(rv, rsi_expected);
            assert_eq!(cv, cmo_expected);
            rsi_state = next_rsi;
            cmo_state = next_cmo;
        }
    }
}
