use super::*;
use crate::wide::expansion_power;

#[test]
fn exact_slice_mean_divides_before_narrowing() {
    let exact_budget = crate::SpillBudget::new(1 << 20);
    let mut sum = ExactExpansion::with_budget(&exact_budget);
    sum.try_add(f64::MAX).unwrap();
    sum.try_add(f64::MAX).unwrap();
    assert_eq!(sum.try_clone().unwrap().try_total().unwrap(), f64::INFINITY);
    assert_eq!(sum.try_divided_by(crate::wide::Wide::of(2.0)).unwrap(), f64::MAX);
    assert!(ExactExpansion::with_budget(&exact_budget).try_divided_by(crate::wide::Wide::of(0.0)).unwrap().is_nan());
}

#[test]
fn exact_dot_cancels_individually_overflowing_products() {
    let exact_budget = crate::SpillBudget::new(1 << 20);
    let mut sum = ExactExpansion::with_budget(&exact_budget);
    for (&x, &y) in [f64::MAX, f64::MAX, 1.0].iter().zip(&[2.0, -2.0, f64::from_bits(1)]) {
        sum.try_add_product(x, y).unwrap();
    }
    assert_eq!(sum.try_total().unwrap().to_bits(), 1);
}

#[test]
fn divides_an_exact_expansion_at_float64_rounding_boundaries() {
    let exact_budget = crate::SpillBudget::new(1 << 20);
    let unit = f64::from_bits(1);
    let quotient = |rows: &[f64], divisor| {
        let mut sum = ExactExpansion::with_budget(&exact_budget);
        for &row in rows {
            sum.try_add(row).unwrap();
        }
        sum.try_divided_by(Wide::of(divisor)).unwrap().to_bits()
    };
    assert_eq!(quotient(&[1.0, 2.0f64.powi(-53)], 1.0), 1.0f64.to_bits());
    assert_eq!(quotient(&[1.0, 2.0f64.powi(-53), unit], 1.0), 1.0f64.next_up().to_bits());
    assert_eq!(quotient(&[-unit], 2.0), (-0.0f64).to_bits());
    assert_eq!(quotient(&[3.0 * unit], 2.0), (2.0 * unit).to_bits());
    assert_eq!(quotient(&[f64::MAX, 2.0f64.powi(969)], 1.0), f64::MAX.to_bits());
    assert_eq!(quotient(&[f64::MAX, 2.0f64.powi(970)], 1.0), f64::INFINITY.to_bits());
    assert_eq!(quotient(&[1.0, -1.0], 1.0), 0.0f64.to_bits());

    // Restoring the exponent rounds the estimate up at 1.5 subnormal
    // units. The exact negative tail puts the quotient below that midpoint.
    let mut sum = ExactExpansion::with_budget(&exact_budget);
    sum.try_add_product(3.0 * unit, 0.5).unwrap();
    sum.try_add_product(-2.0f64.powi(-600), 2.0f64.powi(-600)).unwrap();
    assert_eq!(sum.try_divided_by(Wide::of(1.0)).unwrap().to_bits(), unit.to_bits());
}

#[test]
fn weighted_quotient_preserves_nonfinite_arithmetic() {
    let exact_budget = crate::SpillBudget::new(1 << 20);
    let mut sum = ExactExpansion::with_budget(&exact_budget);
    sum.try_add_product(f64::INFINITY, -2.0).unwrap();
    assert_eq!(sum.try_clone().unwrap().try_divided_by(Wide::of(1.0)).unwrap(), f64::NEG_INFINITY);
    assert!(sum.try_divided_by(Wide::of(0.0)).unwrap().is_nan());
}

#[test]
fn exact_divisors_preserve_their_low_word_and_reject_invalid_values() {
    let exact_budget = crate::SpillBudget::new(1 << 20);
    let make = |rows: &[f64]| {
        let mut sum = ExactExpansion::with_budget(&exact_budget);
        for &row in rows {
            sum.try_add(row).unwrap();
        }
        sum
    };
    let n = make(&[1.0]);
    let u = f64::EPSILON * 0.5;
    assert_eq!(n.try_clone().unwrap().try_divided_by_exact(make(&[1.0, u])).unwrap(), Some(1.0_f64.next_down()));
    for rows in [&[0.0][..], &[-1.0], &[f64::INFINITY]] {
        assert_eq!(n.try_clone().unwrap().try_divided_by_exact(make(rows)).unwrap(), None);
    }
}

#[test]
fn divides_overlapping_words_left_by_opposite_product_overflows() {
    let exact_budget = crate::SpillBudget::new(1 << 20);
    for sign in [1.0, -1.0] {
        let big = sign * 2.0f64.powi(1023);
        let small = sign * 2.0f64.powi(969);
        let mut sum = ExactExpansion::with_budget(&exact_budget);
        sum.try_add_product(1.0, small).unwrap();
        sum.try_add_product(2.0, -1.5 * big).unwrap();
        sum.try_add_product(3.0, big + 8.0 * small).unwrap();
        let terms = sum.try_wide_terms().unwrap();
        let divisor = &[Wide::of(6.0)];
        let estimate = try_quotient_estimate(terms, expansion_power(terms), divisor, &exact_budget).unwrap();
        let mut residual = Partials::new(&exact_budget);
        let rounded = try_quotient_at_midpoint(terms, divisor, estimate, &mut residual).unwrap();
        assert_eq!(try_quotient_at_midpoint(terms, divisor, rounded, &mut residual).unwrap(), rounded);
        assert_eq!(sum.try_divided_by(Wide::of(6.0)).unwrap(), (25.0 * small) / 6.0);
    }
    let mut exact_cancel = ExactExpansion::with_budget(&exact_budget);
    exact_cancel.try_add(2.0_f64.powi(-54)).unwrap();
    exact_cancel.try_add(1.0).unwrap();
    exact_cancel.try_add(-1.0).unwrap();
    assert_eq!(exact_cancel.try_csum_words().unwrap(), (2.0_f64.powi(-54), 0.0, true));

    let mut exact_inf = ExactExpansion::with_budget(&exact_budget);
    exact_inf.try_add(f64::INFINITY).unwrap();
    assert_eq!(exact_inf.try_csum_words().unwrap(), (f64::INFINITY, 0.0, false));
}
