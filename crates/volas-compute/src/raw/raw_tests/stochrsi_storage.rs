use crate::indicators as prod;
use crate::raw::indicators::test_support::{col, prop_options, values};
use volas_core::{MemoryBudget, VolasError};

fn assert_bits(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (row, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.to_bits(), expected.to_bits(), "row {row}");
    }
}

fn minimal_cap(mut run: impl FnMut(&mut MemoryBudget) -> volas_core::Result<volas_core::Column>) -> u64 {
    let (mut lo, mut hi) = (0u64, 64 * 1024);
    assert!(run(&mut MemoryBudget::with_cap(Some(hi))).is_ok());
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if run(&mut MemoryBudget::with_cap(Some(mid))).is_ok() {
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
    let actual = values(prod::stochrsi_from_rsi(&rc, period, opt, &mut MemoryBudget::with_cap(Some(cap))).unwrap());
    let expected = values(prod::stochrsi_from_rsi(&rc, period, opt, &mut MemoryBudget::host_default()).unwrap());
    assert_bits(&actual, &expected);
    assert_eq!(actual.len(), 256);
    assert!(actual[..period].iter().all(|value| value.is_nan()));
    assert!(actual[31..45].iter().all(|value| value.is_nan()));
    assert!(actual[45].is_finite());
    assert!(matches!(
        prod::stochrsi_from_rsi(&rc, period, opt, &mut MemoryBudget::with_cap(Some(cap - 1))),
        Err(VolasError::Memory(_)),
    ));
}

#[test]
fn stochrsi_k_empty_and_short_windows_keep_their_values() {
    let clean = [f64::NAN, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0];
    let all_missing = [f64::NAN; 16];
    let opt = prop_options();
    assert!(matches!(
        prod::stochrsi_from_rsi(&col(&clean), 0, opt, &mut MemoryBudget::host_default()),
        Err(VolasError::Value(_)),
    ));
    for (rsi, period, last) in [
        (&all_missing[..], 13, f64::NAN),
        (&clean[..], 8, 100.0),
        (&clean[..], 9, f64::NAN),
    ] {
        let rc = col(rsi);
        let cap = minimal_cap(|b| prod::stochrsi_from_rsi(&rc, period, opt, b));
        let actual = values(prod::stochrsi_from_rsi(&rc, period, opt, &mut MemoryBudget::with_cap(Some(cap))).unwrap());
        let expected = values(prod::stochrsi_from_rsi(&rc, period, opt, &mut MemoryBudget::host_default()).unwrap());
        assert_bits(&actual, &expected);
        assert!(actual[..rsi.len() - 1].iter().all(|value| value.is_nan()));
        assert_eq!(actual.last().unwrap().to_bits(), last.to_bits());
    }
}
