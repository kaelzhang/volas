use crate::indicators as prod;
use crate::raw::indicators as ind;
use crate::raw::indicators::test_support::{budget, col, prop_options, values};
use volas_numeric::exact::work::measure_work;

const N: usize = 192;
const W: usize = 32;

fn alternating(a: f64, b: f64) -> Vec<f64> {
    (0..N).map(|i| if i % 2 == 0 { a } else { b }).collect()
}

#[test]
fn remainder_dpo_overflow_does_not_reanchor_every_window() {
    let close = col(&[f64::MAX; N]);
    let opt = prop_options();
    let (out, used) = measure_work(8 * N, || values(prod::dpo(&close, W, 0, opt, &mut budget()).unwrap()));
    assert_eq!(out[N - 1].to_bits(), 0.0_f64.to_bits());
    eprintln!("DPO: {used}");
}

#[test]
fn remainder_cmf_overflowing_volume_slides() {
    let high = col(&[2.0; N]);
    let low = col(&[0.0; N]);
    let volume = col(&[f64::MAX; N]);
    let opt = prop_options();
    let (out, used) = measure_work(24 * N, || values(prod::cmf(&high, &low, &high, &volume, W, 0, opt, &mut budget()).unwrap()));
    assert_eq!(out[N - 1].to_bits(), 1.0_f64.to_bits());
    eprintln!("CMF: {used}");
}

#[test]
fn remainder_mfi_overflowing_flows_slide() {
    let price = col(&alternating(1.0, 2.0));
    let volume = col(&[f64::MAX; N]);
    let opt = prop_options();
    let (out, used) = measure_work(16 * N, || values(prod::mfi(&price, &price, &price, &volume, W, 0, opt, &mut budget()).unwrap()));
    assert_eq!(out[N - 1].to_bits(), (200.0_f64 / 3.0).to_bits());
    eprintln!("MFI: {used}");
}

#[test]
fn remainder_imi_overflowing_moves_slide() {
    let open = col(&alternating(f64::MAX, -f64::MAX));
    let close = col(&alternating(-f64::MAX, f64::MAX));
    let opt = prop_options();
    let (out, used) = measure_work(16 * N, || values(prod::imi(&open, &close, W, 0, opt, &mut budget()).unwrap()));
    assert_eq!(out[N - 1].to_bits(), 50.0_f64.to_bits());
    eprintln!("IMI: {used}");
}

#[test]
fn remainder_ultosc_overflowing_ranges_slide() {
    let price = col(&alternating(-f64::MAX, f64::MAX));
    let opt = prop_options();
    let (out, used) = measure_work(24 * N, || {
        values(prod::ultosc(&price, &price, &price, W - 4, W - 2, W, 0, opt, &mut budget()).unwrap())
    });
    assert_eq!(out[N - 1].to_bits(), 50.0_f64.to_bits());
    eprintln!("ULTOSC: {used}");
}

#[test]
fn remainder_coppock_overflowing_roc_slides() {
    let close = col(&alternating(f64::MIN_POSITIVE, f64::MAX));
    let opt = prop_options();
    let (out, used) = measure_work(8 * N, || values(prod::coppock(&close, W, 1, 1, 0, opt, &mut budget()).unwrap()));
    assert_eq!(out[N - 1].to_bits(), f64::INFINITY.to_bits());
    eprintln!("Coppock: {used}");
}

#[test]
fn remainder_squeeze_overflowing_atr_slides() {
    let high = [f64::MAX; N];
    let low = [-f64::MAX; N];
    let close = [0.0; N];
    let (out, used) = measure_work(24 * N, || {
        let ws = crate::raw::codec_test_support::workspace();
        ind::ttm_squeeze_on_with_workspace([&high, &low, &close], W, [1.0, 1.0], 0, Some(&ws)).unwrap()
    });
    assert_eq!(out[N - 1].to_bits(), 1.0_f64.to_bits());
    eprintln!("Squeeze: {used}");
}

#[test]
fn remainder_squeeze_subnormal_deviation_slides() {
    let unit = f64::from_bits(1);
    let close = alternating(unit, 3.0 * unit);
    let (out, used) = measure_work(24 * N, || {
        let ws = crate::raw::codec_test_support::workspace();
        ind::ttm_squeeze_on_with_workspace([&close, &close, &close], W, [1.0, 1.0], 0, Some(&ws)).unwrap()
    });
    assert_eq!(out[N - 1].to_bits(), 1.0_f64.to_bits());
    eprintln!("Squeeze deviation: {used}");
}

#[test]
fn remainder_squeeze_preserves_the_scaled_read_at_the_band_boundary() {
    // A true range and deviation near the subnormal recovery scale. The
    // multiplier makes the rounded bands touch in the scaled window.
    let close = [1.0, 0.1, 0.1, 0.3].map(|value| value * 2.0_f64.powi(-1000));
    let multiplier = 0.25712973861328997;
    let ws = crate::raw::codec_test_support::workspace();
    let out = ind::ttm_squeeze_on_with_workspace([&close, &close, &close], 3, [1.0, multiplier], 0, Some(&ws)).unwrap();
    assert_eq!(out[3].to_bits(), 0.0_f64.to_bits());
}

#[test]
fn cmf_recovers_after_missing_volume_leaves_an_overflowing_window() {
    let high = col(&[2.0; 5]);
    let low = col(&[0.0; 5]);
    let volume = col(&[f64::MAX, f64::MAX, f64::NAN, f64::MAX, f64::MAX]);
    let out = values(prod::cmf(&high, &low, &high, &volume, 2, 0, prop_options(), &mut budget()).unwrap());
    assert_eq!(out[1].to_bits(), 1.0_f64.to_bits());
    assert!(out[2..4].iter().all(|x| x.is_nan()));
    assert_eq!(out[4].to_bits(), 1.0_f64.to_bits());
}

#[test]
fn squeeze_reads_plain_atr_when_only_the_deviation_needs_recovery() {
    let unit = f64::from_bits(1);
    let close = [unit, 3.0 * unit, unit];
    let ws = crate::raw::codec_test_support::workspace();
    let out = ind::ttm_squeeze_on_with_workspace([&[1.0; 3], &[0.0; 3], &close], 2, [1.0, 1.0], 0, Some(&ws)).unwrap();
    assert_eq!(out[2].to_bits(), 1.0_f64.to_bits());
}

#[test]
fn imi_restores_a_finite_sum_losing_three_separated_words() {
    let close = col(&[2.0_f64.powi(300), 1.0, 2.0_f64.powi(-300)]);
    let out = values(prod::imi(&col(&[0.0; 3]), &close, 3, 0, prop_options(), &mut budget()).unwrap());
    assert_eq!(out[2].to_bits(), 100.0_f64.to_bits());
}

#[test]
fn mfi_keeps_three_separated_flow_words_on_the_careful_path() {
    let price = col(&[1.0, 2.0, 4.0, 8.0]);
    let volume = col(&[0.0, 2.0_f64.powi(299), 0.25, 2.0_f64.powi(-303)]);
    let out = values(prod::mfi(&price, &price, &price, &volume, 3, 0, prop_options(), &mut budget()).unwrap());
    assert_eq!(out[3].to_bits(), 100.0_f64.to_bits());
}

#[test]
fn mfi_keeps_a_flat_bar_out_of_overflowing_money_flows() {
    let price = col(&[1.0, 2.0, 2.0, 1.0]);
    let volume = col(&[0.0, f64::MAX, f64::MAX, f64::MAX]);
    let out = values(prod::mfi(&price, &price, &price, &volume, 3, 0, prop_options(), &mut budget()).unwrap());
    assert_eq!(out[3].to_bits(), (200.0_f64 / 3.0).to_bits());
}
