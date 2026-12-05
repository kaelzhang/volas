use crate::raw::indicators as ind;
use volas_numeric::exact::work::measure_work;

const N: usize = 192;
const W: usize = 32;

fn alternating(a: f64, b: f64) -> Vec<f64> {
    (0..N).map(|i| if i % 2 == 0 { a } else { b }).collect()
}

#[test]
fn remainder_dpo_overflow_does_not_reanchor_every_window() {
    let close = [f64::MAX; N];
    let (out, used) = measure_work(8 * N, || ind::dpo(&close, W, 0));
    assert_eq!(out[N - 1].to_bits(), 0.0_f64.to_bits());
    eprintln!("DPO: {used}");
}

#[test]
fn remainder_cmf_overflowing_volume_slides() {
    let high = [2.0; N];
    let low = [0.0; N];
    let volume = [f64::MAX; N];
    let (out, used) = measure_work(24 * N, || ind::cmf(&high, &low, &high, &volume, W, 0));
    assert_eq!(out[N - 1].to_bits(), 1.0_f64.to_bits());
    eprintln!("CMF: {used}");
}

#[test]
fn remainder_mfi_overflowing_flows_slide() {
    let price = alternating(1.0, 2.0);
    let volume = [f64::MAX; N];
    let (out, used) = measure_work(16 * N, || ind::mfi(&price, &price, &price, &volume, W, 0));
    assert_eq!(out[N - 1].to_bits(), (200.0_f64 / 3.0).to_bits());
    eprintln!("MFI: {used}");
}

#[test]
fn remainder_imi_overflowing_moves_slide() {
    let open = alternating(f64::MAX, -f64::MAX);
    let close = alternating(-f64::MAX, f64::MAX);
    let (out, used) = measure_work(16 * N, || ind::imi(&open, &close, W, 0));
    assert_eq!(out[N - 1].to_bits(), 50.0_f64.to_bits());
    eprintln!("IMI: {used}");
}

#[test]
fn remainder_ultosc_overflowing_ranges_slide() {
    let price = alternating(-f64::MAX, f64::MAX);
    let (out, used) = measure_work(24 * N, || {
        ind::ultosc(&price, &price, &price, W - 4, W - 2, W, 0)
    });
    assert_eq!(out[N - 1].to_bits(), 50.0_f64.to_bits());
    eprintln!("ULTOSC: {used}");
}

#[test]
fn remainder_coppock_overflowing_roc_slides() {
    let close = alternating(f64::MIN_POSITIVE, f64::MAX);
    let (out, used) = measure_work(8 * N, || ind::coppock(&close, W, 1, 1, 0));
    assert_eq!(out[N - 1].to_bits(), f64::INFINITY.to_bits());
    eprintln!("Coppock: {used}");
}

#[test]
fn remainder_squeeze_overflowing_atr_slides() {
    let high = [f64::MAX; N];
    let low = [-f64::MAX; N];
    let close = [0.0; N];
    let (out, used) = measure_work(24 * N, || {
        ind::ttm_squeeze_on(&high, &low, &close, W, 1.0, 1.0, 0)
    });
    assert_eq!(out[N - 1].to_bits(), 1.0_f64.to_bits());
    eprintln!("Squeeze: {used}");
}

#[test]
fn remainder_squeeze_subnormal_deviation_slides() {
    let unit = f64::from_bits(1);
    let close = alternating(unit, 3.0 * unit);
    let (out, used) = measure_work(24 * N, || {
        ind::ttm_squeeze_on(&close, &close, &close, W, 1.0, 1.0, 0)
    });
    assert_eq!(out[N - 1].to_bits(), 1.0_f64.to_bits());
    eprintln!("Squeeze deviation: {used}");
}

#[test]
fn remainder_dpo_resumes_overflowing_sums_without_rescanning() {
    let close = [f64::MAX; N];
    let mut state = ind::dpo_state(&close[..W], W, 0).unwrap();
    let mut next = vec![0.0; state.len()];
    let ((), used) = measure_work(8 * N, || {
        for row in W..N {
            let value = ind::dpo_step(&close, W, row, &state, &mut next).unwrap();
            assert_eq!(value.to_bits(), 0.0_f64.to_bits());
            std::mem::swap(&mut state, &mut next);
        }
    });
    eprintln!("DPO resume: {used}");
}

#[test]
fn remainder_squeeze_preserves_the_scaled_read_at_the_band_boundary() {
    // A true range and deviation near the subnormal recovery scale. The
    // multiplier makes the rounded bands touch in the scaled window.
    let close = [1.0, 0.1, 0.1, 0.3].map(|value| value * 2.0_f64.powi(-1000));
    let multiplier = 0.25712973861328997;
    let out = ind::ttm_squeeze_on(&close, &close, &close, 3, 1.0, multiplier, 0);
    assert_eq!(out[3].to_bits(), 0.0_f64.to_bits());
}

#[test]
fn cmf_recovers_after_missing_volume_leaves_an_overflowing_window() {
    let high = [2.0; 5];
    let low = [0.0; 5];
    let volume = [f64::MAX, f64::MAX, f64::NAN, f64::MAX, f64::MAX];
    let out = ind::cmf(&high, &low, &high, &volume, 2, 0);
    assert_eq!(out[1].to_bits(), 1.0_f64.to_bits());
    assert!(out[2..4].iter().all(|x| x.is_nan()));
    assert_eq!(out[4].to_bits(), 1.0_f64.to_bits());
}

#[test]
fn dpo_can_resume_before_its_first_full_window() {
    let prices = [2.0, 4.0, 6.0];
    assert!(ind::dpo_state(&prices, 0, 0).is_none());
    let state = ind::dpo_state(&prices[..2], 3, 5).unwrap();
    let mut next = vec![0.0; state.len()];
    let value = ind::dpo_step(&prices, 3, 2, &state, &mut next).unwrap();
    assert_eq!(value.to_bits(), (-2.0_f64).to_bits());
}

#[test]
fn squeeze_reads_plain_atr_when_only_the_deviation_needs_recovery() {
    let unit = f64::from_bits(1);
    let close = [unit, 3.0 * unit, unit];
    let out = ind::ttm_squeeze_on(&[1.0; 3], &[0.0; 3], &close, 2, 1.0, 1.0, 0);
    assert_eq!(out[2].to_bits(), 1.0_f64.to_bits());
}

#[test]
fn imi_restores_a_finite_sum_losing_three_separated_words() {
    let close = [2.0_f64.powi(300), 1.0, 2.0_f64.powi(-300)];
    let out = ind::imi(&[0.0; 3], &close, 3, 0);
    assert_eq!(out[2].to_bits(), 100.0_f64.to_bits());
}

#[test]
fn mfi_keeps_three_separated_flow_words_on_the_careful_path() {
    let price = [1.0, 2.0, 4.0, 8.0];
    let volume = [0.0, 2.0_f64.powi(299), 0.25, 2.0_f64.powi(-303)];
    let out = ind::mfi(&price, &price, &price, &volume, 3, 0);
    assert_eq!(out[3].to_bits(), 100.0_f64.to_bits());
}

#[test]
fn mfi_keeps_a_flat_bar_out_of_overflowing_money_flows() {
    let price = [1.0, 2.0, 2.0, 1.0];
    let volume = [0.0, f64::MAX, f64::MAX, f64::MAX];
    let out = ind::mfi(&price, &price, &price, &volume, 3, 0);
    assert_eq!(out[3].to_bits(), (200.0_f64 / 3.0).to_bits());
}
