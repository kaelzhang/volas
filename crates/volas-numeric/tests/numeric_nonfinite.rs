use volas_numeric::exact::{Accumulator, Exact};
use volas_numeric::moments::mean;

#[test]
fn exact_add_prod_preserves_ieee_infinities_and_finite_overflows() {
    let mut pos = Exact::default();
    pos.add_prod(1.0, f64::INFINITY);
    assert_eq!(pos.total(), f64::INFINITY);

    let mut neg = Exact::default();
    neg.add_prod(-2.0, f64::INFINITY);
    assert_eq!(neg.total(), f64::NEG_INFINITY);

    let mut zero_inf = Exact::default();
    zero_inf.add_prod(0.0, f64::INFINITY);
    assert!(zero_inf.total().is_nan());

    let mut mixed = Exact::default();
    mixed.add_prod(1.0, f64::INFINITY);
    mixed.add_prod(-1.0, f64::INFINITY);
    assert!(mixed.total().is_nan());

    let mut finite_cancel = Exact::default();
    finite_cancel.add_prod(1e308, 1e10);
    finite_cancel.add_prod(-1e308, 1e10);
    finite_cancel.add_prod(3.0, 4.0);
    assert_eq!(finite_cancel.total(), 12.0);
}

#[test]
fn moments_mean_keeps_infinity_despite_finite_overflow() {
    assert_eq!(mean(&[1e308, 1e308, f64::NEG_INFINITY]), f64::NEG_INFINITY);
    assert_eq!(mean(&[-1e308, -1e308, f64::INFINITY]), f64::INFINITY);
    assert_eq!(mean(&[1e308, 1e308, f64::INFINITY]), f64::INFINITY);
    assert!(mean(&[1e308, f64::INFINITY, f64::NEG_INFINITY]).is_nan());
    assert!(mean(&[1e308, 1e308, f64::NAN]).is_nan());
    assert_eq!(mean(&[1e308, 1e308]), 1e308);
}
