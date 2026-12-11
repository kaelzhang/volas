//! Purpose-built regressions for extended-exponent candle means, subnormal
//! binary-exponent normalization, and wide-stop state encoding past 8192.

use crate::indicators as prod;
use crate::raw::indicators::test_support::{budget, col, prop_options, values};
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

    let opt = prop_options();
    let (oc, hc, lc, cc) = (col(&open), col(&high), col(&low), col(&close));
    let (prod::CandleColumnPattern::Plain(doji_fn), _) = prod::candle_column_pattern("doji").unwrap() else { unreachable!() };
    let (prod::CandleColumnPattern::Plain(long_legged_fn), _) = prod::candle_column_pattern("longleggeddoji").unwrap() else { unreachable!() };
    let doji = values(doji_fn(&oc, &hc, &lc, &cc, 0, opt, &mut budget()).unwrap());
    let long_legged = values(long_legged_fn(&oc, &hc, &lc, &cc, 0, opt, &mut budget()).unwrap());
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
    // Row 3 raises the high, ramping acceleration to 1e308. Infinite lows remain
    // non-missing in production SAREXT and produce wide stops without panicking;
    // NaN lows are skipped as missing rows by production SAREXT.
    let mut batch_high = high;
    batch_high[2] = 1.5e308;
    let mut batch_low = low;
    batch_low[2..].fill(f64::INFINITY);
    let full = values(prod::sarext(
        &col(&batch_high), &col(&batch_low), -1.5e308, 1.0e308, 0.0, 1.0e308, 1.0e308, 0.02, 0.02, 0.2,
        prop_options(), &mut budget(),
    ).unwrap());
    assert_eq!(full.len(), high.len());

    let split = 10;
    assert_eq!(full[split..], [f64::NEG_INFINITY, f64::NEG_INFINITY]);
    let mut missing_low = low;
    missing_low[2..].fill(f64::NAN);
    let missing_full = values(prod::sarext(
        &col(&batch_high), &col(&missing_low), -1.5e308, 1.0e308, 0.0, 1.0e308, 1.0e308, 0.02, 0.02, 0.2,
        prop_options(), &mut budget(),
    ).unwrap());
    assert!(missing_full[split..].iter().all(|v| v.is_nan()));
    use crate::raw::codec_test_support::{capture_words, resume_batch, resume_one};
    use crate::IndicatorKernel;
    assert!(Wide::admits_words([-1.5, 10_000.0]));

    // Valid non-negative acceleration state carrying an exponent above 8192 admits and resumes.
    let norm_k = IndicatorKernel::SarExt {
        start_value: 0.0, offset_on_reverse: 0.0,
        long: [0.02, 0.02, 0.2], short: [0.02, 0.02, 0.2],
    };
    let mut valid_wide = capture_words(norm_k.clone(), &[&high[..split], &low[..split]], 0).unwrap();
    valid_wide[32..39].copy_from_slice(&[10_002.0, 0.02, 0.02, 1.6e308, -1.5, 1.6e308, 0.5e308]);
    let (resumed, _) = resume_batch(norm_k.clone(), &[&high, &low], 0, split, &valid_wide).unwrap();
    assert_eq!(resumed.len(), high.len() - split);
    assert!(resumed[0].is_infinite() && resumed[0].is_sign_negative());
    let (one, _) = resume_one(norm_k, &[&high, &low], 0, split, &valid_wide).unwrap();
    assert_eq!(one.to_bits(), resumed[0].to_bits());

    // Sibling wide states in EFI and ASI also admit and step cleanly past exponent 8192.
    let scale_tag = f64::from(u32::MAX) + 1.0;
    let efi_k = IndicatorKernel::ElderForce { period: 3 };
    let mut efi_wide = capture_words(efi_k.clone(), &[&[10.0; 4], &[1.0; 4]], 0).unwrap();
    efi_wide[37..40].copy_from_slice(&[1.5 * 2.0_f64.powi(-784), 9216.0, scale_tag]);
    let (efi_out, _) = resume_batch(efi_k.clone(), &[&[10.0; 6], &[1.0, 1.0, 1.0, 1.0, 0.0, 0.0]], 0, 4, &efi_wide).unwrap();
    let (efi_one, _) = resume_one(efi_k, &[&[10.0; 6], &[1.0, 1.0, 1.0, 1.0, 0.0, 0.0]], 0, 4, &efi_wide).unwrap();
    assert_eq!(efi_one, efi_out[0]);

    let asi_k = IndicatorKernel::AccumulativeSwing { limit: 3.0 };
    let mut asi_wide = capture_words(asi_k.clone(), &[&[10.0], &[10.0], &[10.0], &[10.0]], 0).unwrap();
    asi_wide[31..33].copy_from_slice(&[1.5, 10_000.0]);
    let (asi_out, _) = resume_batch(asi_k, &[&[10.0, 10.0], &[10.0, 10.0], &[10.0, 10.0], &[10.0, 10.0]], 0, 1, &asi_wide).unwrap();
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
    let squeeze = super::ttm_squeeze_on_f64(&high, &low, &close, 3, 2.0, 1.5, 0);
    assert_eq!(squeeze[3], 1.0);
    assert_eq!(squeeze[4], 1.0);
}
