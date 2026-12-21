use crate::indicators as prod;
use crate::raw::indicators::test_support::{col, prop_options, values};
use volas_core::budget::MemoryBudget;
use volas_core::test_support::{
    ar7_capped_budget_with_quantum, ar7_tracked_budget, assert_ar7_reclaimed,
};
use volas_core::VolasError;

fn assert_bits(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (row, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.to_bits(), expected.to_bits(), "row {row}");
    }
}

fn minimal_cap(mut run: impl FnMut(&mut MemoryBudget) -> volas_core::Result<volas_core::Column>) -> u64 {
    let (mut lo, mut hi) = (0u64, 64 * 1024);
    assert!(run(&mut ar7_capped_budget_with_quantum(hi, 1)).is_ok());
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if run(&mut ar7_capped_budget_with_quantum(mid, 1)).is_ok() {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

#[test]
fn large_stochrsi_k_fits_the_output_and_one_suffix() {
    let mut rsi: Vec<_> = (0..256).map(|i| (i % 31) as f64).collect();
    for i in [0, 31, 32, 91] { rsi[i] = f64::NAN; }
    let rc = col(&rsi);
    let opt = prop_options();
    let period = 13;
    let cap = minimal_cap(|b| prod::stochrsi_from_rsi(&rc, period, opt, b));
    let mut tight = ar7_capped_budget_with_quantum(cap, 1);
    let actual_col = prod::stochrsi_from_rsi(&rc, period, opt, &mut tight).unwrap();
    let actual = values(actual_col);
    assert_ar7_reclaimed(&tight, 0);
    let expected = values(prod::stochrsi_from_rsi(&rc, period, opt, &mut ar7_tracked_budget()).unwrap());
    assert_bits(&actual, &expected);
    assert_eq!(actual.len(), 256);
    assert!(actual[..period].iter().all(|value| value.is_nan()));
    assert!(actual[31..45].iter().all(|value| value.is_nan()));
    assert!(actual[45].is_finite());
    let mut short = ar7_capped_budget_with_quantum(cap - 1, 1);
    assert!(matches!(
        prod::stochrsi_from_rsi(&rc, period, opt, &mut short),
        Err(VolasError::Memory(_)),
    ));
    assert_eq!(short.report().reserved_bytes, 0);
    assert!(short.report().refusal_count >= 1);
}

#[test]
fn stochrsi_k_empty_and_short_windows_keep_their_values() {
    let clean = [f64::NAN, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0];
    let all_missing = [f64::NAN; 16];
    let opt = prop_options();
    assert!(matches!(
        prod::stochrsi_from_rsi(&col(&clean), 0, opt, &mut ar7_tracked_budget()),
        Err(VolasError::Value(_)),
    ));
    for (rsi, period, last) in [
        (&all_missing[..], 13, f64::NAN),
        (&clean[..], 8, 100.0),
        (&clean[..], 9, f64::NAN),
    ] {
        let rc = col(rsi);
        let cap = minimal_cap(|b| prod::stochrsi_from_rsi(&rc, period, opt, b));
        let mut tight = ar7_capped_budget_with_quantum(cap, 1);
        let actual = values(prod::stochrsi_from_rsi(&rc, period, opt, &mut tight).unwrap());
        assert_ar7_reclaimed(&tight, 0);
        let expected = values(prod::stochrsi_from_rsi(&rc, period, opt, &mut ar7_tracked_budget()).unwrap());
        assert_bits(&actual, &expected);
        assert!(actual[..rsi.len() - 1].iter().all(|value| value.is_nan()));
        assert_eq!(actual.last().unwrap().to_bits(), last.to_bits());
    }
}
