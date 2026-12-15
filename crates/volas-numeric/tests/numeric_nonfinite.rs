use volas_numeric::exact::ExactExpansion;
use volas_numeric::moments::mean;

#[test]
fn exact_add_prod_preserves_ieee_infinities_and_finite_overflows() {
    let exact_budget = volas_numeric::SpillBudget::new(1 << 20);
    let mut pos = ExactExpansion::with_budget(&exact_budget);
    pos.try_add_product(1.0, f64::INFINITY).unwrap();
    assert_eq!(pos.try_total().unwrap(), f64::INFINITY);

    let mut neg = ExactExpansion::with_budget(&exact_budget);
    neg.try_add_product(-2.0, f64::INFINITY).unwrap();
    assert_eq!(neg.try_total().unwrap(), f64::NEG_INFINITY);

    let mut zero_inf = ExactExpansion::with_budget(&exact_budget);
    zero_inf.try_add_product(0.0, f64::INFINITY).unwrap();
    assert!(zero_inf.try_total().unwrap().is_nan());

    let mut mixed = ExactExpansion::with_budget(&exact_budget);
    mixed.try_add_product(1.0, f64::INFINITY).unwrap();
    mixed.try_add_product(-1.0, f64::INFINITY).unwrap();
    assert!(mixed.try_total().unwrap().is_nan());

    let mut finite_cancel = ExactExpansion::with_budget(&exact_budget);
    finite_cancel.try_add_product(1e308, 1e10).unwrap();
    finite_cancel.try_add_product(-1e308, 1e10).unwrap();
    finite_cancel.try_add_product(3.0, 4.0).unwrap();
    assert_eq!(finite_cancel.try_total().unwrap(), 12.0);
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
