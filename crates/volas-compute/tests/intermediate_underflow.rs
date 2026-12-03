use volas_compute::pass::States;
use volas_compute::raw::indicators::{
    adosc, adosc_final_state, adosc_resume, alma, cmo, cmo_final_state, cmo_pass_with,
    cmo_resume, cmo_resume_one, generic_ma, kdj_d, kdj_final_state, kdj_j, kdj_k,
    kdj_resume, rsi, rsi_final_state, rsi_pass_with, rsi_resume, rsi_resume_one, swma, t3,
    t3_final_state, t3_pass, t3_resume, t3_resume_one, KdjLine, MaStage,
};

const Q: f64 = f64::from_bits(1);

#[test]
fn alma_preserves_a_price_weighted_by_a_gaussian_below_float_range() {
    for sign in [1.0, -1.0] {
        let close = [0.0, sign * 1e308];
        let expected = sign * 3.667874584178154e-40;
        let value = alma(&close, 2, 0.0, 80.0)[1];
        assert!((value / expected - 1.0).abs() < 2e-13, "ALMA returned {value}");
    }
}

#[test]
fn alma_preserves_a_constant_subnormal_window() {
    for q in [Q, -Q] {
        assert_eq!(alma(&[q; 2], 2, 0.5, 6.0)[1], q);
    }
}

#[test]
fn swma_preserves_a_constant_subnormal_window() {
    for q in [Q, -Q] {
        assert_eq!(swma(&[q; 4])[3], q);
    }
}

#[test]
fn t3_stages_preserve_subnormal_constants_in_batch_and_resume() {
    for q in [Q, -Q] {
        let close = [q; 16];
        let mut states = States::default();
        let batch = t3_pass(&close, 3, 0.0, &mut states);
        assert_eq!(&batch[12..], &[q; 4]);
        assert_eq!(states.after.as_deref(), Some([q; 6].as_slice()));

        let state = t3_final_state(&close[..13], 3).unwrap();
        let mut tail = Vec::new();
        let terminal = t3_resume(&close, 3, 0.0, 13, &[q; 6], &mut tail).unwrap();
        assert_eq!(tail, [q; 3]);
        assert_eq!(terminal, [q; 6]);
        assert_eq!(state, [q; 6]);
        let mut next = [0.0; 6];
        assert_eq!(t3_resume_one(&close, 3, 0.0, 13, &state, &mut next), Some(q));
        assert_eq!(next, [q; 6]);
    }
}

#[test]
fn t3_combines_subnormal_stages_before_rounding() {
    for q in [Q, -Q] {
        assert_eq!(t3(&[q], 1, 0.4)[0], q);
    }
}

#[test]
fn generic_t3_preserves_subnormal_constants() {
    for q in [Q, -Q] {
        assert_eq!(&generic_ma(&[q; 16], 3, 8, 0)[12..], &[q; 4]);
    }
}

#[test]
fn t3_period_bank_preserves_subnormal_constants_in_seed_and_continuation() {
    let stage = MaStage::new(4, 8).unwrap();
    for q in [Q, -Q] {
        let data = [q; 21];
        let from = 19;
        let mut state = [0.0; 12];
        stage.advance_periods(3, &data[..from], None, &mut state).unwrap();
        assert_eq!(state, [q; 12]);
        stage.advance_periods(3, &data, Some(from), &mut state).unwrap();
        assert_eq!(state, [q; 12]);
    }
}

#[test]
fn adosc_keeps_a_constant_subnormal_ad_line_flat() {
    for q in [Q, -Q] {
        let high = [1.0; 5];
        let low = [0.0; 5];
        let volume = [q, 0.0, 0.0, 0.0, 0.0];
        let batch = adosc(&high, &low, &high, &volume, 3, 4);
        assert_eq!(&batch[3..], &[0.0; 2]);
        let state = adosc_final_state(&high[..3], &low[..3], &high[..3], &volume[..3], 3, 4).unwrap();
        let mut tail = Vec::new();
        adosc_resume(&high, &low, &high, &volume, 3, 4, 3, &state, &mut tail).unwrap();
        assert_eq!(tail, [0.0; 2]);
    }
}

#[test]
fn kdj_preserves_a_constant_subnormal_rsv_in_each_line() {
    let high = [100.0; 4];
    let low = [0.0; 4];
    let close = [Q; 4];
    let lines = [
        (KdjLine::K, kdj_k(&high, &low, &close, 1, 2, Q)),
        (KdjLine::D, kdj_d(&high, &low, &close, 1, 2, 2, Q)),
        (KdjLine::J, kdj_j(&high, &low, &close, 1, 2, 2, Q)),
    ];
    for (line, batch) in lines {
        assert_eq!(batch, [Q; 4]);
        let want_d = !matches!(line, KdjLine::K);
        let state = kdj_final_state(&high[..2], &low[..2], &close[..2], 1, 2, 2, Q, want_d).unwrap();
        let mut tail = Vec::new();
        kdj_resume(&high, &low, &close, 1, 2, 2, line, 2, &state, &mut tail).unwrap();
        assert_eq!(tail, [Q; 2]);
    }
}

#[test]
fn rsi_seed_keeps_a_one_ulp_gain_between_normal_prices() {
    let a = f64::MIN_POSITIVE;
    let b = a + Q;
    assert_eq!(rsi(&[a, a, b], 2)[2], 100.0);
}

#[test]
fn cmo_seed_keeps_a_one_ulp_move_in_either_direction() {
    let a = f64::MIN_POSITIVE;
    let b = a + Q;
    assert_eq!(cmo(&[a, a, b], 2)[2], 100.0);
    assert_eq!(cmo(&[b, b, a], 2)[2], -100.0);
}

#[test]
fn rsi_and_cmo_keep_the_ratio_during_a_long_flat_run() {
    let from = 1074;
    for sign in [1.0, -1.0] {
        let mut close = vec![2.0 * sign; from + 600];
        close[0] = sign;
        let rsi_expected = if sign > 0.0 { 100.0 } else { 0.0 };
        let cmo_expected = 100.0 * sign;
        let mut states = States::default();
        let rsi_batch = rsi_pass_with(&close, 2, true, &mut states);
        let cmo_batch = cmo_pass_with(&close, 2, true, &mut states);
        assert!(rsi_batch[2..].iter().all(|&v| v == rsi_expected), "RSI at row 1076 = {}", rsi_batch[1076]);
        assert!(cmo_batch[2..].iter().all(|&v| v == cmo_expected), "CMO at row 1076 = {}", cmo_batch[1076]);
        assert_eq!(&rsi(&close, 2)[2..], &rsi_batch[2..]);
        assert_eq!(&cmo(&close, 2)[2..], &cmo_batch[2..]);

        let rsi_state = rsi_final_state(&close[..from], 2).unwrap();
        let cmo_state = cmo_final_state(&close[..from], 2).unwrap();
        let mut rsi_tail = Vec::new();
        let mut cmo_tail = Vec::new();
        rsi_resume(&close, 2, from, &rsi_state, &mut rsi_tail).unwrap();
        cmo_resume(&close, 2, from, &cmo_state, &mut cmo_tail).unwrap();
        assert_eq!(rsi_tail, rsi_batch[from..]);
        assert_eq!(cmo_tail, cmo_batch[from..]);
        let (mut rsi_state, mut cmo_state) = (rsi_state, cmo_state);
        let (mut next_rsi, mut next_cmo) = (rsi_state.clone(), cmo_state.clone());
        for row in from..close.len() {
            assert_eq!(rsi_resume_one(&close, 2, row, &rsi_state, &mut next_rsi), Some(rsi_expected));
            assert_eq!(cmo_resume_one(&close, 2, row, &cmo_state, &mut next_cmo), Some(cmo_expected));
            std::mem::swap(&mut rsi_state, &mut next_rsi);
            std::mem::swap(&mut cmo_state, &mut next_cmo);
        }
    }
}
