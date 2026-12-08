use super::*;

#[test]
fn exact_slice_mean_divides_before_narrowing() {
    let xs = [f64::MAX, f64::MAX];
    assert_eq!(Exact::sum_slice(&xs), f64::INFINITY);
    assert_eq!(Exact::mean_slice(&xs), f64::MAX);
    assert!(Exact::mean_slice(&[]).is_nan());
}

#[test]
fn wide_total_preserves_an_overflowed_exponent() {
    let mut sum = Exact::default();
    sum.add(f64::MAX);
    assert_eq!(sum.total_wide(), Wide::of(f64::MAX));
    sum.add(f64::MAX);
    assert_eq!(sum.total_wide(), Wide::of(f64::MAX).scale_pow2(1));
    sum.add(f64::INFINITY);
    assert_eq!(sum.total_wide(), Wide::of(f64::INFINITY));
}

#[test]
fn slice_dot_cancels_individually_overflowing_products() {
    let xs = [f64::MAX, f64::MAX, 1.0];
    let ys = [2.0, -2.0, f64::from_bits(1)];
    assert_eq!(Exact::dot_slice(&xs, &ys).to_bits(), 1);
}
use crate::wide::expansion_power;

#[test]
fn divides_an_exact_expansion_at_float64_rounding_boundaries() {
    let unit = f64::from_bits(1);
    let quotient = |rows: &[f64], divisor| {
        let mut sum = Exact::default();
        for &row in rows {
            sum.add(row);
        }
        sum.divided_by(Wide::of(divisor)).to_bits()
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
    let mut sum = Exact::default();
    sum.add_product(3.0 * unit, 0.5);
    sum.add_product(-2.0f64.powi(-600), 2.0f64.powi(-600));
    assert_eq!(sum.divided_by(Wide::of(1.0)).to_bits(), unit.to_bits());
}

#[test]
fn weighted_quotient_preserves_nonfinite_arithmetic() {
    let mut sum = Exact::default();
    sum.add_product(f64::INFINITY, -2.0);
    assert_eq!(sum.clone().divided_by(Wide::of(1.0)), f64::NEG_INFINITY);
    assert!(sum.divided_by(Wide::of(0.0)).is_nan());
}

#[test]
fn exact_divisors_preserve_their_low_word_and_reject_invalid_values() {
    let make = |rows: &[f64]| {
        let mut sum = Exact::default();
        for &row in rows {
            sum.add(row);
        }
        sum
    };
    let n = make(&[1.0]);
    let u = f64::EPSILON * 0.5;
    assert_eq!(n.clone().divided_by_exact(make(&[1.0, u])), Some(1.0_f64.next_down()));
    for rows in [&[0.0][..], &[-1.0], &[f64::INFINITY]] {
        assert_eq!(n.clone().divided_by_exact(make(rows)), None);
    }
}

#[test]
fn divides_overlapping_words_left_by_opposite_product_overflows() {
    for sign in [1.0, -1.0] {
        let big = sign * 2.0f64.powi(1023);
        let small = sign * 2.0f64.powi(969);
        let mut sum = Exact::default();
        sum.add_product(1.0, small);
        sum.add_product(2.0, -1.5 * big);
        sum.add_product(3.0, big + 8.0 * small);
        let terms = sum.try_wide_terms().unwrap();
        let divisor = &[Wide::of(6.0)];
        let estimate = quotient_estimate(terms, expansion_power(terms), divisor);
        let mut residual = Vec::new();
        let rounded = quotient_at_midpoint(terms, divisor, estimate, &mut residual);
        assert_eq!(quotient_at_midpoint(terms, divisor, rounded, &mut residual), rounded);
        assert_eq!(sum.divided_by(Wide::of(6.0)), (25.0 * small) / 6.0);
    }
    let mut exact_cancel = Exact::default();
    exact_cancel.add(2.0_f64.powi(-54));
    exact_cancel.add(1.0);
    exact_cancel.add(-1.0);
    assert_eq!(exact_cancel.csum_words(), (2.0_f64.powi(-54), 0.0, true));

    let mut exact_inf = Exact::default();
    exact_inf.add(f64::INFINITY);
    assert_eq!(exact_inf.csum_words(), (f64::INFINITY, 0.0, false));
}
