use super::*;

#[test]
fn weighted_average_restores_a_subnormal_ratio_before_applying_its_factor() {
    let scale = 2.0_f64.powi(1023);
    let terms = [(1.0, scale, 2.0), (0.0, 0.0, 1.0), (0.0, 1.0, 1.0)];
    assert_eq!(weighted_average_ratio_product(terms, 2.0, scale), 1.0);
}

#[test]
fn a_checked_product_keeps_a_representable_signed_value() {
    assert_eq!(checked_product(-2.0, 4.0), -8.0);
}

#[test]
fn a_checked_product_marks_a_subnormal_tie_that_rounds_to_zero() {
    assert!(checked_product(f64::from_bits(1), 0.5).is_nan());
}

#[test]
fn weighted_ratio_recovers_across_both_multiplications() {
    let large = 2.0_f64.powi(700);
    assert_eq!(weighted_ratio_product(2.0, 4.0, 3.0, 4.0), 6.0);
    assert_eq!(
        weighted_ratio_product(large, 1.0, large, 1.0 / large),
        large
    );
    assert_eq!(
        weighted_ratio_product(1.0 / large, large, large, 1.0),
        1.0 / large
    );
}

#[test]
fn midpoint_difference_keeps_subnormals_until_the_result_is_read() {
    let q = f64::from_bits(1);
    assert_eq!(midpoint_diff(3.0 * q, q, q, q).to_bits(), q.to_bits());
    let half = midpoint_diff_wide(2.0 * q, q, q, q).rounded_wide();
    assert_eq!((half / Wide::of(q)).value(), 0.5);
    assert_eq!(midpoint_diff(2.0 * q, q, q, q).to_bits(), 0);
}

#[test]
fn midpoint_ratio_distinguishes_exact_zero_and_a_rounded_tail() {
    let q = f64::from_bits(1);
    assert_eq!(midpoint_diff_for_ratio(3.0, 1.0, 2.0, 2.0), (0.0, true));
    assert_eq!(midpoint_diff_for_ratio(2.0 * q, q, q, q), (0.0, false));
    let normal = f64::MIN_POSITIVE;
    assert_eq!(midpoint_diff_for_ratio(normal, normal.next_down(), 0.0, 0.0), (normal, false));
}

#[test]
fn midpoint_difference_recovers_overflowing_sums_and_propagates_nonfinite_operands() {
    assert_eq!(midpoint_diff(f64::MAX, f64::MAX, 0.0, 0.0), f64::MAX);
    assert_eq!(
        midpoint_diff(f64::MAX, f64::MAX, f64::INFINITY, 0.0),
        f64::NEG_INFINITY
    );
}

#[test]
fn relative_change_retains_the_difference_between_adjacent_prices() {
    let prior = 1.0_f64.next_down();
    assert_eq!(relative_change(1.0, prior).to_bits(), 0x3ca0_0000_0000_0001);
    assert_eq!(
        relative_change_rounded(1.0, prior).to_bits(),
        0x3ca0_0000_0000_0001
    );
    let q = f64::from_bits(1);
    assert_eq!(relative_change(2.0 * q, q), 1.0);
}

#[test]
fn relative_change_recovers_finite_opposite_sign_prices_and_keeps_ieee_specials() {
    assert_eq!(relative_change(1e308, -1.5e308), -1.6666666666666667);
    assert_eq!(relative_change(1e308, 1e-320), f64::INFINITY);
    assert_eq!(relative_change(1e-320, 1e308), -1.0);
    assert_eq!(relative_change(1.0, -0.0), f64::NEG_INFINITY);
    assert!(relative_change(0.0, 0.0).is_nan());
    assert_eq!(relative_change(f64::NEG_INFINITY, 1.0), f64::NEG_INFINITY);
    assert!(relative_change(1.0, f64::INFINITY).is_nan());
    assert!(relative_change(f64::NAN, 1.0).is_nan());
}

#[test]
fn exact_mean_differences_keep_tails_smaller_than_the_unit_in_the_last_place() {
    let q = f64::from_bits(1);
    let mut sum = WideSum::of(2.0);
    sum.add_f64(q + q);
    assert_eq!(value_minus_mean(1.0, &sum, 2).to_bits(), (-q).to_bits());
    assert_eq!(
        value_minus_midpoint_mean(1.0, &sum, &sum, 2).to_bits(),
        (-q).to_bits()
    );
}

#[test]
fn compare_sum3_resolves_a_single_subnormal_after_cancellation() {
    let q = f64::from_bits(1);
    assert_eq!(
        compare_sum3([1.0, -1.0, q], [0.0; 3]),
        Some(Ordering::Greater)
    );
    assert_eq!(compare_sum3([f64::NAN, 0.0, 0.0], [0.0; 3]), None);
}

#[test]
fn overflowing_ratio_products_keep_ieee_zero_divisors_and_nonfinite_inputs() {
    assert_eq!(ratio_product(1.0, 0.0, 1.0), f64::INFINITY);
    assert!(ratio_product(1.0, -0.0, 0.0).is_nan());
    assert!(ratio_product(f64::INFINITY, 1.0, 0.0).is_nan());
    assert!(ratio_product(1.0, f64::from_bits(1), f64::NAN).is_nan());
    assert_eq!(ratio_product(4.0, -f64::MIN_POSITIVE, 0.25), -2f64.powi(1022));
}

#[test]
fn ratio_products_restore_precision_after_quotient_underflow() {
    let large = 2f64.powi(700);
    for a in [2f64.powi(-700), -2f64.powi(-376), f64::from_bits(1)] {
        assert_eq!(ratio_product(a, large, large), a);
    }
    let a = 3.0 * 2f64.powi(-375);
    assert_eq!(ratio_product(a, large, large), a);
    assert_eq!(ratio_product(0.0, -large, large).to_bits(), (-0.0f64).to_bits());
    assert_eq!(ratio_product(-2f64.powi(-700), large, 0.0).to_bits(), (-0.0f64).to_bits());
    assert!(ratio_product(1.0, f64::INFINITY, f64::INFINITY).is_nan());
    assert_eq!(ratio_product(1.0, f64::INFINITY, large), 0.0);
    assert!(ratio_product(2f64.powi(-700), large, f64::INFINITY).is_nan());
}

#[test]
fn scaled_ratio_product_cancels_opposite_quotient_exponents() {
    let low = 2f64.powi(-700);
    let high = 2f64.powi(700);
    // The two quotients would round to zero and infinity separately.
    assert_eq!(scaled_ratio_product(low, high, high, low, 1.0), 1.0);
}

#[test]
fn symmetric_mean_cancels_opposite_pairs_after_plain_rounding() {
    let large = 2.0_f64.powi(54);
    let rows = [1.0, large, -large, -1.0];
    let plain = |[a, b, c, d]: [f64; 4]| (a + 2.0 * b + 2.0 * c + d) / 6.0;
    assert_eq!(plain(rows), -1.0 / 6.0);
    assert_eq!(symmetric_four_mean(rows, plain, f64::is_finite).to_bits(), 0);
}
