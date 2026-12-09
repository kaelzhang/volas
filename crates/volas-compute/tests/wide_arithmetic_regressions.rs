//! Purpose-built regressions for extended-exponent candle means, subnormal
//! binary-exponent normalization, and wide-stop state encoding past 8192.

use volas_compute::raw::indicators as ind;
use volas_numeric::wide::Wide;

#[test]
fn candle_wide_mean_retains_subnormal_ranges_when_overflowing_bars_cancel() {
    let big = 1.5 * 2.0_f64.powi(1023);
    let sm = f64::from_bits(1u64 << 4); // exact 2^-1070 subnormal
    let open = [0.0; 11];
    let mut high = [sm; 11];
    high[0] = big;
    high[1] = -big;
    let mut low = [0.0; 11];
    low[0] = -big;
    low[1] = big;
    let mut close = [0.0; 11];
    close[10] = 0.05 * sm;

    let doji = ind::cdl_doji(&open, &high, &low, &close, 0);
    let long_legged = ind::cdl_longleggeddoji(&open, &high, &low, &close, 0);
    assert_eq!(doji[10], 100.0);
    assert_eq!(long_legged[10], 100.0);
}

#[test]
fn sarext_wide_stop_above_exponent_8192_does_not_panic_and_resumes() {
    let mut high = [1.6e308; 12];
    high[0] = 1.2e308;
    high[1] = 1.2e308;
    let mut low = [0.5e308; 12];
    low[0] = 1.0e308;
    low[1] = 1.0e308;

    // Row 2 reverses to long with a negative wide stop and zero acceleration.
    // Row 3 raises the high, ramping acceleration to 1e308. Missing lows leave
    // the alternating projections unclamped as their exponent passes 8192.
    let mut batch_high = high;
    batch_high[2] = 1.5e308;
    let mut batch_low = low;
    batch_low[2..].fill(f64::NAN);
    let full = ind::sarext(
        &batch_high, &batch_low, -1.5e308, 1.0e308, 0.0, 1.0e308, 1.0e308, 0.02, 0.02, 0.2,
    );
    assert_eq!(full.len(), high.len());

    let split = 10;
    assert_eq!(full[split..], [f64::INFINITY, f64::NEG_INFINITY]);
    let state = ind::sarext_final_state(
        &batch_high[..split], &batch_low[..split], -1.5e308, 1.0e308,
        0.0, 1.0e308, 1.0e308, 0.02, 0.02, 0.2,
    )
    .expect("wide stop state");
    assert!(state[0].abs() > 8194.0, "expected exponent > 8192, got dir={}", state[0]);
    assert!(Wide::admits_words([state[4], state[0].abs() - 2.0]));
    let mut batch_resumed = Vec::new();
    ind::sarext_resume(
        &batch_high, &batch_low, 1.0e308, 0.0, 1.0e308, 1.0e308, 0.02, 0.02, 0.2,
        split, &state, &mut batch_resumed,
    )
    .expect("resume from the captured wide stop");
    assert_eq!(batch_resumed, full[split..]);

    // Valid non-negative acceleration state carrying an exponent above 8192 admits and resumes.
    let valid_wide = [10_002.0, 0.02, 0.02, 1.6e308, -1.5, 1.6e308, 0.5e308];
    assert!(ind::sarext_state_admits(&valid_wide));
    let mut resumed = Vec::new();
    let next_state = ind::sarext_resume(
        &high, &low, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2,
        split, &valid_wide, &mut resumed,
    )
    .expect("resumed wide stop");
    assert_eq!(resumed.len(), high.len() - split);
    assert!(resumed[0].is_infinite() && resumed[0].is_sign_negative());
    let mut step_state = [0.0; 7];
    let one = ind::sarext_resume_one(
        &high, &low, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2,
        split, &valid_wide, &mut step_state,
    )
    .expect("step wide stop");
    assert_eq!(one.to_bits(), resumed[0].to_bits());
    assert!(ind::sarext_state_admits(&next_state));
    assert!(ind::sarext_state_admits(&step_state));

    // Sibling wide states in EFI and ASI also admit and step cleanly past exponent 8192.
    let scale_tag = f64::from(u32::MAX) + 1.0;
    let efi_wide = [1.5 * 2.0_f64.powi(-784), 9216.0, scale_tag, 10.0];
    assert!(ind::efi_state_admits(&efi_wide));
    let mut efi_out = Vec::new();
    let efi_next = ind::efi_resume(&[10.0, 10.0, 10.0], &[1.0, 0.0, 0.0], 3, 1, &efi_wide, &mut efi_out)
        .expect("efi wide resume");
    assert!(ind::efi_state_admits(&efi_next));
    let mut efi_one = [0.0; 4];
    assert_eq!(
        ind::efi_resume_one(&[10.0, 10.0, 10.0], &[1.0, 0.0, 0.0], 3, 1, &efi_wide, &mut efi_one),
        Some(efi_out[0]),
    );

    let asi_wide = [1.5, 10_000.0, 10.0, 10.0];
    assert!(ind::asi_state_admits(&asi_wide));
    let mut asi_out = Vec::new();
    let asi_next = ind::asi_resume(
        &[10.0, 10.0], &[10.0, 10.0], &[10.0, 10.0], &[10.0, 10.0], 3.0, 1, &asi_wide, &mut asi_out,
    )
    .expect("asi wide resume");
    assert!(ind::asi_state_admits(&asi_next));
    assert!(asi_out[0].is_infinite() && asi_out[0].is_sign_positive());
}

#[test]
fn subnormal_binary_exponent_reaches_true_unbiased_exponent() {
    let min_sub = f64::from_bits(1);
    let max_sub = f64::from_bits((1u64 << 52) - 1);
    assert_eq!(volas_numeric::ieee::unbiased_exponent(min_sub), Some(-1074));
    assert_eq!(volas_numeric::ieee::unbiased_exponent(2.0 * min_sub), Some(-1073));
    assert_eq!(volas_numeric::ieee::unbiased_exponent(max_sub), Some(-1023));
    let close = [min_sub, 2.0 * min_sub, min_sub, 2.0 * min_sub, min_sub];
    let high = [4.0 * min_sub; 5];
    let low = [0.0; 5];
    let squeeze = ind::ttm_squeeze_on(&high, &low, &close, 3, 2.0, 1.5, 0);
    assert_eq!(squeeze[3], 1.0);
    assert_eq!(squeeze[4], 1.0);
}
