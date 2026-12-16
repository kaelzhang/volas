//! The closed-form sums over a window's positions hold for every period: the
//! linear-regression `Σx²` once overflowed `usize` from period 2,097,153.

use crate::indicators as prod;
use crate::raw::indicators::test_support::{budget, col, prop_options, values};

#[test]
fn a_huge_period_regression_keeps_its_slope() {
    let period = 2_100_000;
    let y: Vec<f64> = (0..period + 3).map(|i| i as f64).collect();
    let opt = prop_options();
    let want = values(prod::linearreg_slope(&col(&y[..10]), 5, 0, opt, &mut budget()).unwrap())[9];
    let got = values(prod::linearreg_slope(&col(&y), period, 0, opt, &mut budget()).unwrap());
    assert!(got[period - 2].is_nan());
    for v in &got[period - 1..] {
        assert!((v - want).abs() < 1e-6, "{v} vs {want}");
    }
    // the weighted average's weight sum too: a WMA of a constant is the constant
    let c = vec![3.25; 70_000];
    assert_eq!(values(prod::wma(&col(&c), 65_536, 0, opt, &mut budget()).unwrap())[69_999], 3.25);
}
