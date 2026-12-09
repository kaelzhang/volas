use volas_compute::raw::indicators::*;

#[test]
fn ema_and_smma_single_rows_require_the_full_checkpoint() {
    let observed = [ema_resume_one, smma_resume_one].map(|step| {
        let mut next = [123.0; SmoothingCodec::WORDS];
        let value = step(&[6.0, 7.0, 8.0], 2, 2, &[6.5, 0.0], &mut next);
        (value, next)
    });
    assert_eq!(observed, [(None, [123.0; SmoothingCodec::WORDS]); 2]);
}

#[test]
fn tsi_with_one_unit_weight_continues_a_multirow_tail() {
    let close = [0.0, 1e20, 0.0, 1.0, 3.0, 2.0, 4.0, 1.0, 2.0];
    let cut = 5;
    for (long, short) in [(1, 3), (3, 1)] {
        let state = tsi_final_state(&close[..cut], long, short).unwrap();
        let mut tail = Vec::new();
        let after = tsi_resume(&close, long, short, cut, state.as_slice().try_into().unwrap(), &mut tail).unwrap();
        assert_eq!(tail, tsi(&close, long, short)[cut..]);
        assert_eq!(after, tsi_final_state(&close, long, short).unwrap());
    }
}

#[test]
fn adosc_with_two_unit_periods_emits_on_the_first_row() {
    let high = [12.0, 15.0, 13.0];
    let low = [8.0, 9.0, 9.0];
    let close = [11.0, 10.0, 12.0];
    let volume = [8.0, 12.0, 16.0];
    assert_eq!(adosc(&high, &low, &close, &volume, 1, 1), [0.0; 3]);
    assert!(adosc(&high, &low, &close, &volume, 5, 7).into_iter().all(f64::is_nan));
}

#[test]
fn asi_single_row_carries_an_observed_nan_open() {
    let open = [10.0, f64::NAN];
    let high = [12.0, 12.0];
    let low = [8.0, 8.0];
    let close = [11.0, 11.0];
    let state = asi_final_state(&open[..1], &high[..1], &low[..1], &close[..1], 3.0).unwrap();
    let mut next = vec![0.0; state.len()];
    let value = asi_resume_one(&open, &high, &low, &close, 3.0, 1, &state, &mut next).unwrap();
    assert!(value.is_nan());
    let expected = asi_final_state(&open, &high, &low, &close, 3.0).unwrap();
    assert_eq!(next.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
}

fn check_hilbert_single_row(
    capture: impl Fn(&[f64]) -> Option<Vec<f64>>,
    step: impl Fn(&[f64], usize, &[f64], &mut [f64]) -> Option<f64>,
    evaluate: impl Fn(&[f64]) -> Vec<f64>,
) {
    let price: Vec<_> = (0..40).map(|i| 100.0 + f64::sin(f64::from(i))).collect();
    let mut gapped = price.to_vec();
    gapped.insert(37, f64::NAN);
    let state = capture(&price[..37]).unwrap();
    let mut next = vec![0.0; state.len()];
    assert!(step(&gapped, 37, &state, &mut next).unwrap().is_nan());
    let bits = |words: &[f64]| words.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&next), bits(&capture(&gapped[..38]).unwrap()));

    let state = capture(&price[..39]).unwrap();
    let mut expected = vec![0.0; state.len()];
    let value = step(&price, 39, &state, &mut expected).unwrap();
    assert!(value.is_finite());
    assert_eq!(bits(&expected), bits(&capture(&price).unwrap()));
    let gapped_state = capture(&gapped[..40]).unwrap();
    let value = step(&gapped, 40, &gapped_state, &mut next).unwrap();
    assert_eq!(value.to_bits(), evaluate(&gapped)[40].to_bits());
    assert_eq!(bits(&next), bits(&capture(&gapped).unwrap()));
}

#[test]
fn ht_dcperiod_single_row_uses_complete_history() {
    check_hilbert_single_row(ht_core_state, ht_dcperiod_resume_one, ht_dcperiod);
}

#[test]
fn mama_single_row_uses_complete_history() {
    check_hilbert_single_row(
        |p| mama_state(p, 0.5, 0.05),
        |p, i, s, n| mama_resume_one(p, 0.5, 0.05, false, i, s, n),
        |p| mama(p, 0.5, 0.05).0,
    );
}

#[test]
fn extrema_resume_keeps_expired_absolute_index_until_a_new_row() {
    type ExtremaResume = fn(&[f64], usize, usize, usize, &[f64], &mut Vec<f64>) -> Option<Vec<f64>>;
    for (resume, value, expected_index) in [
        (maxindex_resume as ExtremaResume, 99.0, 11.0),
        (minindex_resume, -99.0, 10.0),
    ] {
        let mut out = vec![123.0];
        let state = resume(&[1.0], 2, 1, 10, &[9.0, value], &mut out).unwrap();
        assert_eq!(state, [9.0, value]);
        assert_eq!(out, [123.0]);
        resume(&[1.0, 2.0], 2, 1, 10, &state, &mut out).unwrap();
        assert_eq!(out, [123.0, expected_index]);
    }
}

#[test]
fn kdj_j_does_not_overflow_before_subtraction() {
    let high = [2.0; 2];
    let low = [0.0; 2];
    let close = [1.0; 2];
    let k = kdj_k(&high, &low, &close, 1, 10, 1e308);
    let d = kdj_d(&high, &low, &close, 1, 10, 10, 1e308);
    let expected = (k[1] - d[1]) * 2.0 + k[1];
    assert_eq!(kdj_j(&high, &low, &close, 1, 10, 10, 1e308)[1], expected);
    let mut out = vec![];
    kdj_resume(
        &high,
        &low,
        &close,
        1,
        10,
        10,
        KdjLine::J,
        1,
        &[k[0], d[0]],
        &mut out,
    )
    .unwrap();
    assert_eq!(out, [expected]);
}

#[test]
fn missing_suffix_still_checks_recursive_state() {
    let mut out = vec![123.0];
    assert_eq!(rsi_resume(&[10.0, f64::NAN], 1, 1, &[], &mut out), None);
    assert_eq!(out, [123.0]);
}

#[test]
fn missing_step_still_checks_recursive_state() {
    let mut next = [123.0];
    assert_eq!(
        rsi_resume_one(&[10.0, f64::NAN], 1, 1, &[0.0], &mut next),
        None
    );
    assert_eq!(next, [123.0]);
}

#[test]
fn volume_index_step_declines_extra_state_words() {
    let mut next = [123.0; 4];
    assert_eq!(
        nvi_resume_one(
            &[10.0, 11.0],
            &[2.0, 1.0],
            1,
            &[1000.0, 10.0, 2.0, 0.0],
            &mut next
        ),
        None
    );
    assert_eq!(next, [123.0; 4]);
}

#[test]
fn directional_resume_rejects_zero_period() {
    let bars = [10.0, 11.0, 12.0];
    let mut out = vec![123.0];
    for resume in [plus_dm_resume, minus_dm_resume] {
        assert!(resume(&bars, &bars, 0, 2, &[1.0; 2], &mut out).is_none());
    }
    type Resume =
        fn(&[f64], &[f64], &[f64], usize, usize, &[f64], &mut Vec<f64>) -> Option<Vec<f64>>;
    for (resume, state_len) in [
        (plus_di_resume as Resume, 5),
        (minus_di_resume, 5),
        (adx_resume, 6),
        (dx_resume, 6),
    ] {
        assert!(resume(&bars, &bars, &bars, 0, 2, &vec![1.0; state_len], &mut out).is_none());
    }
    assert_eq!(out, [123.0]);
}

#[test]
fn directional_step_rejects_zero_period() {
    let bars = [10.0, 11.0, 12.0];
    let mut next = [123.0; 3];
    assert!(plus_dm_resume_one(&bars, &bars, 0, 2, &[1.0, 0.0, 0.0], &mut next).is_none());
    assert_eq!(next, [123.0; 3]);
    type Step = fn(&[f64], &[f64], &[f64], usize, usize, &[f64], &mut [f64]) -> Option<f64>;
    for (step, len) in [(plus_di_resume_one as Step, 5), (adx_resume_one, 6)] {
        let mut next = vec![123.0; len];
        assert!(step(&bars, &bars, &bars, 0, 2, &vec![1.0; len], &mut next).is_none());
        assert_eq!(next, vec![123.0; len]);
    }
}

#[test]
fn atr_rejects_zero_period_in_resume_and_step() {
    let bars = [10.0, 11.0, 12.0];
    let mut out = vec![123.0];
    let mut next = [123.0; 3];
    assert!(atr_resume(&bars, &bars, &bars, 0, 2, &[1.0, 0.0, 0.0], &mut out).is_none());
    assert!(atr_resume_one(&bars, &bars, &bars, 0, 2, &[1.0, 0.0, 0.0], &mut next).is_none());
    assert_eq!(out, [123.0]);
    assert_eq!(next, [123.0; 3]);
}

#[test]
fn empty_tail_still_checks_crsi_and_smi_state() {
    let bars = [10.0, 11.0, 12.0];
    let mut out = vec![123.0];
    assert!(crsi_resume(&bars, 1, 1, 1, 3, &[], &mut out).is_none());
    assert!(stoch_momentum_resume(&bars, &bars, &bars, 1, 1, None, 3, &[], &mut out).is_none());
    assert_eq!(out, [123.0]);
}

#[test]
fn kdj_resume_requires_exact_state_shape() {
    let bars = [10.0, 11.0, 12.0];
    let mut out = vec![123.0];
    for (line, len) in [(KdjLine::K, 2), (KdjLine::D, 3), (KdjLine::J, 3)] {
        assert!(kdj_resume(
            &bars,
            &bars,
            &bars,
            1,
            2,
            2,
            line,
            2,
            &vec![1.0; len],
            &mut out
        )
        .is_none());
        assert_eq!(out, [123.0]);
    }
}

#[test]
fn hilbert_resume_requires_exact_state_shape() {
    let bars: Vec<_> = (0..80).map(|i| 100.0 + f64::sin(f64::from(i))).collect();
    let from = 79;
    let mut out = vec![123.0];
    let mut period_state = ht_core_state(&bars[..from]).unwrap();
    period_state.push(0.0);
    assert!(ht_dcperiod_resume(&bars, from, &period_state, &mut out).is_none());
    let mut phase_state = ht_dcphase_state(&bars[..from]).unwrap();
    phase_state.push(0.0);
    assert!(ht_dcphase_resume(&bars, from, &phase_state, &mut out).is_none());
    assert!(ht_sine_resume(&bars, false, from, &phase_state, &mut out).is_none());
    assert_eq!(out, [123.0]);
}

#[test]
fn stochrsi_k_resume_uses_only_k_parameters() {
    let close = [10.0, 11.0, 10.0, 12.0, 9.0, 14.0];
    let state = stochrsi_final_state(&close[..5], 1, 2, false, 1, 0, 0).unwrap();
    let mut out = vec![123.0];
    stochrsi_resume(&close, 1, 2, false, 0, usize::MAX, 5, &state, &mut out).unwrap();
    assert_eq!(out, [123.0, stochrsi_fastk(&close, 1, 2)[5]]);
}

#[test]
fn mass_index_resume_declines_start_past_end() {
    let high: Vec<_> = (0..36).map(|i| 10.0 + f64::from(i % 8)).collect();
    let low = vec![9.0; high.len()];
    let state = mass_index_final_state(&high, &low, 3, 0).unwrap();
    let mut out = vec![123.0];
    assert!(mass_index_resume(&high, &low, 3, high.len() + 1, &state, &mut out).is_none());
    assert_eq!(out, [123.0]);
}

#[test]
fn stochrsi_raw_resume_rolls_back_d_output_after_declining() {
    use volas_compute::raw::indicators::{stochrsi_final_state, stochrsi_resume};
    let close = [10.0, 11.0, 10.0, 12.0, 9.0, 14.0];
    let from = 4;
    let (rsi_period, fastk_period, fastd_period, ema) = (1, 3, 2, 1);
    let mut state = stochrsi_final_state(
        &close[..from],
        rsi_period,
        fastk_period,
        true,
        fastd_period,
        ema,
        0,
    )
    .unwrap();
    // The old K window makes just the first new K value missing. A recursive D stage
    // skips that input and declines its invalid count only on the following finite K.
    const RSI_WORDS: usize = 3;
    state[RSI_WORDS] = f64::NAN;
    state[RSI_WORDS + fastk_period - 1] = f64::NAN;
    let mut out = vec![123.0];
    let resumed = stochrsi_resume(
        &close,
        rsi_period,
        fastk_period,
        true,
        fastd_period,
        ema,
        from,
        &state,
        &mut out,
    );
    assert!(resumed.is_none());
    assert_eq!(out, [123.0]);
}
