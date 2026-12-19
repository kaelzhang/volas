use super::sum::{COMPRESS_THRESHOLD, TOP_WORDS, is_strictly_nonoverlapping};
use super::*;
use crate::exact::{Compensated, ExactExpansion};

#[test]
fn wide_preserves_ratio_at_max_decay_scale() {
    let max_scale = 2_147_483_136i64;
    let ratio = (Wide::new(2.0_f64.powi(-800), -max_scale)
        / Wide::new(2.0_f64.powi(-600), -max_scale))
    .value();
    assert_eq!(ratio, 2.0_f64.powi(-200));
    assert_eq!(Wide::new(1.0, -max_scale).value().to_bits(), 0.0_f64.to_bits());
    assert_eq!(Wide::new(-1.0, -max_scale).value().to_bits(), (-0.0_f64).to_bits());
    let words = Wide::new(1.5, 2048).try_words().unwrap();
    assert_eq!(words, [1.5, 2048.0]);
    assert_eq!((Wide::from_words(words).unwrap() / Wide::new(1.0, 2048)).value(), 1.5);
    // Exponents beyond +/-2^40, non-integral powers, in-range powers, and unnormalized significands are rejected.
    assert!(Wide::from_words([1.5, (MAX_WORD_POWER + 1) as f64]).is_none());
    assert!(Wide::from_words([1.5, -(MAX_WORD_POWER + 1) as f64]).is_none());
    assert!(Wide::from_words([1.5, 0.5]).is_none());
    assert!(Wide::from_words([1.5, 500.0]).is_none());
    assert!(Wide::from_words([3.0, 2048.0]).is_none());
}

#[test]
fn wide_try_words_round_trips_full_power_range_without_panic() {
    for power in [1024_i64, 9216, 99_999, MAX_WORD_POWER, -1075, -9216, -MAX_WORD_POWER] {
        let w = Wide::new(-1.75, power);
        let words = w.try_words().expect("power within MAX_WORD_POWER");
        assert_eq!(words, [-1.75, power as f64]);
        assert!(Wide::admits_words(words));
        assert_eq!(Wide::from_words(words), Some(w));
    }
    for out_of_range in [MAX_WORD_POWER + 1, -MAX_WORD_POWER - 1, i64::MAX, i64::MIN] {
        assert_eq!(Wide::new(1.5, out_of_range).try_words(), None);
    }
    assert_eq!(Wide::of(0.0).try_words(), Some([0.0, 0.0]));
    assert_eq!(Wide::of(-0.0).try_words().unwrap()[0].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(Wide::of(f64::INFINITY).try_words(), Some([f64::INFINITY, 0.0]));
    assert!(Wide::of(f64::NAN).try_words().unwrap()[0].is_nan());
}

#[test]
fn wide_parts_always_returns_normalized_significand_and_exponent() {
    let normal = Wide::of(1.5 * 2.0_f64.powi(600));
    assert_eq!(normal.parts(), (1.5, 600));
    assert_eq!(normal.exponent(), Some(600));
    assert_eq!(normal.try_words(), Some([1.5 * 2.0_f64.powi(600), 0.0]));
    assert_eq!(normal.at(600), 1.5);

    let neg_sub = Wide::of(-f64::from_bits(1));
    assert_eq!(neg_sub.parts(), (-1.0, -1074));
    assert_eq!(neg_sub.exponent(), Some(-1074));
    assert_eq!(neg_sub.at(-1074), -1.0);

    let zero = Wide::of(0.0);
    assert_eq!(zero.parts(), (0.0, 0));
    assert_eq!(zero.exponent(), None);
    assert_eq!(Wide::of(f64::INFINITY).parts(), (f64::INFINITY, 0));
    assert_eq!(Wide::of(f64::INFINITY).exponent(), None);
    assert!(Wide::of(f64::NAN).parts().0.is_nan());

    let max_scale = 2_147_483_136i64;
    let deep = Wide::new(2.0_f64.powi(-800), -max_scale);
    assert_eq!(deep.parts(), (1.0, -max_scale - 800));
    assert_eq!(deep.at(-max_scale - 800), 1.0);

    // The centered cross-product uses the exact carried first and cross sums.
    let budget = SpillBudget::new(1 << 20);
    let (mut xs, mut ys, mut sxy) = (
        WideExpansion::with_budget(&budget),
        WideExpansion::with_budget(&budget),
        WideExpansion::with_budget(&budget),
    );
    for (x, y) in [(1.0, 2.0), (3.0, 6.0)] {
        xs.try_add_f64(x).unwrap();
        ys.try_add_f64(y).unwrap();
        sxy.try_add_float_product(Wide::of(x), Wide::of(y)).unwrap();
    }
    assert_eq!(sxy.try_comoment_numerator(&xs, &ys, 2.0).unwrap().try_divided_by(Wide::of(2.0)).unwrap(), 4.0);
}

#[test]
fn wide_arithmetic_ordering_and_compensated_traits_are_exact() {
    let a = Wide::new(1.5, 2000);
    let b = Wide::new(1.25, 2000);
    assert_eq!(Wide::product(2.0_f64.powi(800), 2.0_f64.powi(800)).parts(), (1.0, 1600));
    assert_eq!(a.scale_pow2(500).parts(), (1.5, 2500));
    assert_eq!(Wide::of(0.0).scale_pow2(500).parts(), (0.0, 0));
    assert_eq!(Wide::of(f64::INFINITY).scale_pow2(500).parts(), (f64::INFINITY, 0));

    assert!(b < a && -a < -b && Wide::new(1.0, 1999) < b && -b < Wide::new(-1.0, 1999));
    assert!(Wide::of(0.0) < Wide::new(1.0, -5000));
    assert!(a < Wide::of(f64::INFINITY));
    assert!(Wide::of(f64::NEG_INFINITY) < -a);
    assert!(a.partial_cmp(&Wide::of(f64::NAN)).is_none());
    assert_eq!(a.min(b), b);
    assert_eq!(a.max(b), a);
    assert_eq!(a.min(Wide::of(f64::NAN)), a);
    assert_eq!(a.max(Wide::of(f64::NAN)), a);
    assert_eq!(Wide::of(f64::NAN).min(a), a);
    assert_eq!(Wide::of(f64::NAN).max(a), a);

    assert_eq!((a * 2.0).parts(), (1.5, 2001));
    assert_eq!((a / 3.0).parts(), (1.0, 1999));
    assert_eq!(Wide::new(1.0, 2000).sqrt().parts(), (1.0, 1000));
    assert_eq!(Wide::new(1.0, 2001).sqrt().parts(), (2.0_f64.sqrt(), 1000));
    assert!(Wide::new(-1.0, 2000).sqrt().is_nan());
    assert_eq!(Wide::new(1.0, 10).log10(), 1024.0_f64.log10());
    assert!((Wide::new(1.0, 2000).log10() - 2000.0 * std::f64::consts::LOG10_2).abs() < 1e-12);

    // Compensated trait on Wide across zero, wide-gap, normal-gap, and non-finite paths.
    let big = Wide::new(1.0, 2000);
    let tiny = Wide::new(1.0, 1900);
    assert_eq!(Wide::two_sum(Wide::of(0.0), big), (big, Wide::of(0.0)));
    assert_eq!(Wide::two_sum(big, Wide::of(0.0)), (big, Wide::of(0.0)));
    assert_eq!(Wide::two_sum(big, tiny), (big, tiny));
    assert_eq!(Wide::two_sum(tiny, big), (big, tiny));
    let near = Wide::new(1.0, 1946);
    let (s, e) = Wide::two_sum(big, near);
    assert_eq!((s, e), (big, near));
    let (d, de) = Wide::two_diff(big, near);
    assert_eq!((d, de), (big, -near));

    let f = Wide::new(1.0 + 2.0_f64.powi(-52), 1000);
    let (p, pe) = Wide::two_prod(f, f);
    assert_eq!(p.parts(), (1.0 + 2.0_f64.powi(-51), 2000));
    assert_eq!(pe.parts(), (1.0, 1896));

    assert_eq!(Wide::mul_add(Wide::of(0.0), big, tiny), tiny);
    assert_eq!(Wide::mul_add(big, Wide::of(0.0), tiny), tiny);
    assert_eq!(Wide::mul_add(f, f, Wide::of(0.0)), f * f);
    assert_eq!(Wide::mul_add(Wide::new(1.0, 1000), Wide::new(1.0, 1000), Wide::new(1.0, 2200)), Wide::new(1.0, 2200));
    assert_eq!(Wide::mul_add(f, f, -p), pe);
    assert!(Wide::mul_add(Wide::of(f64::INFINITY), Wide::of(0.0), Wide::of(1.0)).is_nan());
    assert_eq!(Wide::mul_add(Wide::of(1.0), Wide::of(2.0), Wide::of(f64::INFINITY)), Wide::of(f64::INFINITY));
}

#[test]
fn wide_mean_keeps_subnormal_terms_after_opposite_overflow_cancellation() {
    let big = Wide::new(1.5, 1024);
    let sm = Wide::of(f64::from_bits(1u64 << 4)); // exact 2^-1070 subnormal
    let mut terms = vec![big, -big];
    terms.extend(std::iter::repeat_n(sm, 8));
    let budget = SpillBudget::new(1 << 20);
    let mean = try_wide_mean_in(terms, 10, &budget).unwrap();
    let expected = Wide::new(1.6, -1071); // 0.8 * 2^-1070 == 1.6 * 2^-1071
    assert_eq!(mean, expected);

    // Order-independent when subnormals precede the cancelling overflowing pair.
    let mut reversed = vec![sm; 8];
    reversed.extend([big, -big]);
    assert_eq!(try_wide_mean_in(reversed, 10, &budget).unwrap(), expected);

    assert!(try_wide_mean_in([Wide::of(f64::NAN), Wide::of(1.0)], 2, &budget).unwrap().is_nan());
}

#[test]
fn compress_preserves_exact_value_and_bounds_word_count() {
    let budget = SpillBudget::new(1 << 20);
    let mut s = WideExpansion::with_budget(&budget);
    for i in 0..200 {
        let big = Wide::new(1.0 + (i % 7) as f64 * f64::EPSILON, 100);
        let small = Wide::new(1.0 + (i % 5) as f64 * 0.125, i % 40);
        s.try_add_bounded(big).unwrap();
        s.try_add_bounded(small).unwrap();
        if i >= 10 {
            let old_big = Wide::new(1.0 + ((i - 10) % 7) as f64 * f64::EPSILON, 100);
            s.try_add_bounded(-old_big).unwrap();
        }
    }
    let before = s.try_clone().unwrap().try_divided_by(Wide::of(1.0)).unwrap();
    s.compress();
    assert!(s.word_count() <= 16, "compressed to {}", s.word_count());
    assert_eq!(s.try_divided_by_wide(Wide::of(1.0)).unwrap().to_bits(), before.to_bits());
    assert_eq!(s.try_rounded_value().unwrap().to_bits(), before.to_bits());
}

#[test]
fn divided_by_wide_matches_full_exact_division_at_ties() {
    let budget = SpillBudget::new(1 << 20);
    let mut s = WideExpansion::with_budget(&budget);
    for exp in [-500, -300, -120, -53, 0] {
        s.try_add(Wide::new(1.0, exp)).unwrap();
    }
    s.compress();
    assert_eq!(s.word_count(), 5);
    assert_eq!(
        s.try_divided_by_wide(Wide::of(1.0)).unwrap().to_bits(),
        s.try_clone().unwrap().try_divided_by(Wide::of(1.0)).unwrap().to_bits()
    );
    let mut neg_tail = WideExpansion::with_budget(&budget);
    neg_tail.try_add(Wide::new(1.0, 0)).unwrap();
    neg_tail.try_add(Wide::new(1.0, -53)).unwrap();
    neg_tail.try_add(Wide::new(1.0, -200)).unwrap();
    neg_tail.try_add(Wide::new(1.0, -400)).unwrap();
    neg_tail.try_add(Wide::new(-1.0, -600)).unwrap();
    neg_tail.compress();
    assert_eq!(
        neg_tail.try_divided_by_wide(Wide::of(1.0)).unwrap().to_bits(),
        neg_tail.try_clone().unwrap().try_divided_by(Wide::of(1.0)).unwrap().to_bits()
    );
    assert!(s.try_divided_by_wide(Wide::of(0.0)).unwrap().is_nan());
    assert_eq!(WideExpansion::with_budget(&budget).try_divided_by_wide(Wide::of(3.0)).unwrap(), 0.0);
    assert_eq!(WideExpansion::with_budget(&budget).try_divided_by_exact_ref(&s).unwrap(), Some(0.0));
    assert_eq!(s.try_divided_by_exact_ref(&WideExpansion::with_budget(&budget)).unwrap(), None);
}

#[test]
fn a_wide_quotient_keeps_the_ieee_special_from_its_numerator() {
    let budget = SpillBudget::new(1 << 20);
    let divisor = Wide::of(1.0);
    for special in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let mut sum = WideExpansion::with_budget(&budget);
        sum.try_add(Wide::new(1.2307692307692308, -56)).unwrap();
        sum.try_add_float_product_bounded(Wide::of(special), Wide::of(1.0)).unwrap();
        let rounded = sum.try_clone().unwrap().try_divided_by(divisor).unwrap();
        let borrowed = sum.try_divided_by_wide(divisor).unwrap();
        if special.is_nan() {
            assert!(rounded.is_nan() && borrowed.is_nan());
        } else {
            assert_eq!(rounded, special);
            assert_eq!(borrowed, special);
        }
    }
}

#[test]
fn bounded_comoment_matches_full_comoment_for_multi_band_expansions() {
    let budget = SpillBudget::new(1 << 20);
    let mut a = WideExpansion::with_budget(&budget);
    let mut s = WideExpansion::with_budget(&budget);
    let xs = [
        2.0_f64.powi(600),
        2.0_f64.powi(400),
        2.0_f64.powi(200),
        2.0_f64.powi(0),
        2.0_f64.powi(-200),
        2.0_f64.powi(-400),
    ];
    for &x in &xs {
        let w = Wide::of(x);
        a.try_add_bounded(w).unwrap();
        s.try_add_float_product_bounded(w, w).unwrap();
    }
    a.compress();
    s.compress();
    assert!(a.word_count() > TOP_WORDS);
    let bounded = s.try_comoment_wide_bounded(&a, &a, xs.len() as f64).unwrap();
    let exact = s.try_comoment_numerator(&a, &a, xs.len() as f64).unwrap().try_rounded_wide().unwrap();
    assert_eq!(bounded.parts(), exact.parts());
}

#[test]
fn csum_words_matches_exact_words_across_scales_and_ties() {
    let exact_budget = crate::SpillBudget::new(1 << 20);
    let cases: &[&[f64]] = &[
        &[],
        &[1.0, 2.0, 3.0],
        &[1e34, 1e-12, 1e34, 2e-12],
        &[1.0, f64::EPSILON * 0.5, f64::EPSILON * 0.25],
        &[f64::MIN_POSITIVE * 0.25, f64::MIN_POSITIVE * 0.5],
        &[f64::MAX, f64::MAX],
        &[1e308, 1e308, -1e308],
    ];
    for rows in cases {
        let mut ex = ExactExpansion::with_budget(&exact_budget);
        let mut ws = WideExpansion::with_budget(&exact_budget);
        for &x in *rows {
            ex.try_add(x).unwrap();
            ws.try_add_bounded(Wide::of(x)).unwrap();
        }
        ws.compress();
        let (eh, el, e_exact) = ex.try_csum_words().unwrap();
        let (wh, wl, w_exact) = ws.try_csum_words().unwrap();
        assert_eq!(wh.to_bits(), eh.to_bits(), "hi mismatch for {rows:?}");
        assert_eq!(wl.to_bits(), el.to_bits(), "lo mismatch for {rows:?}");
        assert_eq!(w_exact, e_exact, "exact mismatch for {rows:?}");
    }
    let tiny = FixedWide::<1>::from_wide(Wide::new(1.0, -2000));
    assert_eq!(tiny.csum_words(), (0.0, 0.0, false));
    let wide_res = FixedWide::<2>::from_terms([Wide::new(1.5, 1023), Wide::of(1.0)]);
    assert_eq!(wide_res.as_expansion().try_shifted_csum_words(1022).unwrap(), (3.0, f64::MIN_POSITIVE));
    assert_eq!(wide_res.as_expansion().try_shifted_csum_words(-1022).unwrap(), (f64::INFINITY, 0.0));
    let nudge = FixedWide::<4>::from_terms([
        Wide::new(1.0_f64.next_up(), 1023),
        Wide::new(1.0, 970),
        Wide::new(-1.0, 915),
        Wide::new(-1.0, 0),
    ]);
    let (nh, nl) = nudge.as_expansion().try_shifted_csum_words(1023).unwrap();
    assert_eq!(nh, 1.0_f64.next_up());
    assert_eq!(nh + nl, nh);
    assert_eq!(nl, (0.5 * f64::EPSILON).next_down());
}

#[test]
fn compress_cancellation_threshold_and_fallback_edges() {
    let budget = SpillBudget::new(1 << 20);
    let empty = FixedWide::<0>::default();
    assert_eq!(empty.rounded_wide().parts(), Wide::of(0.0).parts());
    assert_eq!(empty.as_expansion().try_shifted_csum_words(0).unwrap(), (0.0, 0.0));
    let neg = FixedWide::<1>::of(-1.0);
    assert_eq!(FixedWide::<1>::of(1.0).as_expansion().try_divided_by_exact_ref(neg.as_expansion()).unwrap(), None);
    let mut cancel = WideExpansion::with_budget(&budget);
    cancel.0.try_push(Wide::of(1.0)).unwrap();
    cancel.0.try_push(Wide::of(-1.0)).unwrap();
    cancel.compress();
    assert_eq!(cancel.word_count(), 0);
    let mut partial = WideExpansion::with_budget(&budget);
    partial.0.try_push(Wide::new(1.0, -200)).unwrap();
    partial.0.try_push(Wide::of(1.0)).unwrap();
    partial.0.try_push(Wide::of(-1.0)).unwrap();
    partial.compress();
    assert_eq!(partial.try_rounded_value().unwrap(), 2.0_f64.powi(-200));
    let mut wide = WideExpansion::with_budget(&budget);
    for k in 0..100 {
        wide.try_add_bounded(Wide::new(1.0 + (k as f64) * 1e-6, -2000 + k * 40)).unwrap();
    }
    assert!(wide.word_count() <= COMPRESS_THRESHOLD);
    let mut a = WideExpansion::with_budget(&budget);
    let mut s = WideExpansion::with_budget(&budget);
    for k in 0..6 {
        let w = Wide::new(1.0, 600 - k * 200);
        a.try_add_bounded(w).unwrap();
    }
    s.try_add_product(&a, &a, 1.0).unwrap();
    a.compress();
    s.compress();
    assert_eq!(s.try_comoment_wide_bounded(&a, &a, 1.0).unwrap().parts(), Wide::of(0.0).parts());
    let one = WideExpansion::of_in(1.0, &budget);
    let mixed_m = s.try_comoment_wide_bounded(&a, &one, 2.0).unwrap();
    assert!(mixed_m.parts().0 != 0.0);

    let mut ub = WideExpansion::with_budget(&budget);
    assert!(ub.upper_bound_wide().is_zero());
    ub.try_add(Wide::new(1.5, 400)).unwrap();
    assert_eq!(ub.upper_bound_wide().parts(), (1.5, 400));
    ub.try_add(Wide::new(1.0, 200)).unwrap();
    assert_eq!(ub.upper_bound_wide().parts(), (1.5_f64.next_up(), 400));
}

#[test]
fn compress_skips_zero_accumulator_in_bottom_up_pass_preserving_ascending_order() {
    let budget = SpillBudget::new(1 << 20);
    let mut asc_case = WideExpansion::with_budget(&budget);
    for (sig, pow) in [
        (1.0, 20),
        (-1.0, 47),
        (-1.5, 98),
        (-1.5, 98),
        (-1.5, 98),
        (-1.5, 98),
        (1.0 + f64::EPSILON, 99),
        (1.0, 100),
        (1.0, 1023),
    ] {
        asc_case.0.try_push(Wide::new(sig, pow)).unwrap();
    }
    asc_case.compress();
    assert!(is_strictly_nonoverlapping(&asc_case.0), "bottom-up zero cancel broke postcondition: {:?}", &*asc_case.0);
    assert_eq!(asc_case.word_count(), 2);
    assert_eq!(asc_case.0[0].parts(), (1.0, 20));
    assert_eq!(asc_case.0[1].parts(), (1.0, 1023));
}

#[test]
fn compress_does_not_inject_zero_word_that_flips_divided_by_wide_sticky_sign() {
    let budget = SpillBudget::new(1 << 20);
    let mut sticky_case = WideExpansion::with_budget(&budget);
    for (sig, pow) in [
        (-1.0, -60),
        (-1.0, 47),
        (-1.5, 98),
        (-1.5, 98),
        (-1.5, 98),
        (-1.5, 98),
        (1.0 + f64::EPSILON, 99),
        (1.0, 100),
        (1.0, 195),
        (-1.5, 249),
        (1.0, 302),
    ] {
        sticky_case.0.try_push(Wide::new(sig, pow)).unwrap();
    }
    let divisor = Wide::new(2.0 - f64::EPSILON, 300);
    let exact_sticky = FixedWide::<4>::from_terms([
        Wide::new(-1.0, -60),
        Wide::new(1.0, 195),
        Wide::new(-1.5, 249),
        Wide::new(1.0, 302),
    ]);
    sticky_case.compress();
    assert!(is_strictly_nonoverlapping(&sticky_case.0), "bottom-up zero slipped into non-overlap check: {:?}", &*sticky_case.0);
    assert_eq!(sticky_case.try_divided_by_wide(divisor).unwrap().to_bits(), exact_sticky.divided_by(divisor).to_bits());
    assert_eq!(
        sticky_case.try_divided_by_wide(divisor).unwrap().to_bits(),
        (2.0 - f64::EPSILON).to_bits()
    );
}

#[test]
fn compress_eliminates_residual_overlap_after_first_pass() {
    let budget = SpillBudget::new(1 << 20);
    let overlap_words = [
        (1.0, 1),
        (-1.0000000000000036, 51),
        (-1.0, 54),
        (1.1249999999999996, 107),
        (-1.6249999999999998, 161),
        (1.5, 1199),
    ];
    let mut overlap = WideExpansion::with_budget(&budget);
    for (sig, pow) in overlap_words {
        overlap.0.try_push(Wide::new(sig, pow)).unwrap();
    }
    let expected_before = overlap.try_clone().unwrap().try_divided_by(Wide::new(1.0, 1199)).unwrap();
    overlap.compress();
    assert!(is_strictly_nonoverlapping(&overlap.0), "single-pass overlap remained after compress: {:?}", &*overlap.0);
    assert_eq!(overlap.try_divided_by_wide(Wide::new(1.0, 1199)).unwrap().to_bits(), expected_before.to_bits());
}

#[test]
fn bounded_comoment_resolves_exact_half_ulp_tie_from_omitted_tail() {
    let big_a = 2.0_f64.powi(600);
    let big_b = 2.0_f64.powi(548);
    let band_hi = 2.0_f64.powi(400);
    let band_mid = 2.0_f64.powi(300);
    let band_lo = 2.0_f64.powi(100);
    let xs = [1.0; 8].into_iter().chain([0.0; 8]).collect::<Vec<_>>();
    let ys_pos = [
        big_a, big_a, big_b, band_hi, band_mid, band_lo, 0.0, 0.0,
        -big_a, -big_a, -big_b, band_hi, band_mid, -band_lo, 0.0, 0.0,
    ];
    let ys_neg = [
        big_a, big_a, big_b, band_hi, band_mid, -band_lo, 0.0, 0.0,
        -big_a, -big_a, -big_b, band_hi, band_mid, band_lo, 0.0, 0.0,
    ];

    let budget = SpillBudget::new(1 << 20);
    for (ys, expected_hex_bits) in [
        (&ys_pos, (0.5_f64.next_up()).to_bits()),
        (&ys_neg, 0.5_f64.to_bits()),
    ] {
        let (mut sx, mut sy, mut sxy) = (
            WideExpansion::with_budget(&budget),
            WideExpansion::with_budget(&budget),
            WideExpansion::with_budget(&budget),
        );
        for (&x, &y) in xs.iter().zip(ys.iter()) {
            let (wx, wy) = (Wide::of(x), Wide::of(y));
            sx.try_add_bounded(wx).unwrap();
            sy.try_add_bounded(wy).unwrap();
            sxy.try_add_float_product_bounded(wx, wy).unwrap();
        }
        sx.compress();
        sy.compress();
        sxy.compress();
        assert_eq!(sxy.word_count(), 5);
        let divisor = Wide::new(1.0, 606);
        let exact = sxy.try_comoment_numerator(&sx, &sy, 16.0).unwrap().try_divided_by_wide(divisor).unwrap();
        assert_eq!(exact.to_bits(), expected_hex_bits);

        let exact_wide = sxy.try_comoment_numerator(&sx, &sy, 16.0).unwrap().try_rounded_wide().unwrap();
        let bounded_wide = sxy.try_comoment_wide_bounded(&sx, &sy, 16.0).unwrap();
        assert_eq!(bounded_wide.parts(), exact_wide.parts());
    }

    let mut five = WideExpansion::with_budget(&budget);
    for exp in [-400, -300, -200, -100, 0] {
        five.try_add(Wide::new(1.0, exp)).unwrap();
    }
    five.compress();
    let single = WideExpansion::of_in(3.0, &budget);
    let empty = WideExpansion::with_budget(&budget);
    assert_eq!(single.try_comoment_wide_bounded(&empty, &five, 2.0).unwrap().parts(), (1.5, 2));
    let mut only_zero = WideExpansion::with_budget(&budget);
    only_zero.0.try_push(Wide::of(0.0)).unwrap();
    only_zero.compress();
    assert!(only_zero.is_empty());
    let mut zero_and_one = WideExpansion::with_budget(&budget);
    zero_and_one.0.try_push(Wide::of(0.0)).unwrap();
    zero_and_one.0.try_push(Wide::of(1.0)).unwrap();
    zero_and_one.compress();
    assert!(is_strictly_nonoverlapping(&zero_and_one.0));
    assert_eq!(zero_and_one.word_count(), 1);
    let (mut zero_a, mut zero_b, mut zero_s) = (
        WideExpansion::with_budget(&budget),
        WideExpansion::with_budget(&budget),
        WideExpansion::with_budget(&budget),
    );
    zero_a.try_add(Wide::new(1.0, 200)).unwrap();
    zero_a.try_add(Wide::new(1.0, 0)).unwrap();
    zero_b.try_add(Wide::new(1.0, 200)).unwrap();
    zero_b.try_add(Wide::new(1.0, 100)).unwrap();
    zero_s.try_add_product(&zero_a, &zero_b, 1.0).unwrap();
    zero_s.try_add(Wide::new(1.0, -100)).unwrap();
    zero_s.compress();
    assert_eq!(zero_s.word_count(), 5);
    assert_eq!(zero_s.try_comoment_wide_bounded(&zero_a, &zero_b, 1.0).unwrap().parts(), (1.0, -100));
    let mut cancel_a = WideExpansion::with_budget(&budget);
    for exp in [-200, -100, 0, 100, 200] {
        cancel_a.try_add(Wide::new(1.0, exp)).unwrap();
    }
    cancel_a.compress();
    let mut cancel_s = WideExpansion::with_budget(&budget);
    cancel_s.try_add_product(&cancel_a, &cancel_a, 1.0).unwrap();
    cancel_s.try_add(Wide::new(1.0, 30)).unwrap();
    cancel_s.compress();
    let exact_cancel = cancel_s.try_comoment_numerator(&cancel_a, &cancel_a, 1.0).unwrap();
    assert_eq!(
        cancel_s.try_comoment_wide_bounded(&cancel_a, &cancel_a, 1.0).unwrap().parts(),
        exact_cancel.try_rounded_wide().unwrap().parts()
    );
    let mut carry_swap = WideExpansion::with_budget(&budget);
    for (sig, pow) in [
        (1.5, 98),
        (1.5, 98),
        (1.5, 98),
        (1.5, 98),
        (1.5, 98),
        (1.0 + f64::EPSILON, 99),
        (1.0, 100),
    ] {
        carry_swap.0.try_push(Wide::new(sig, pow)).unwrap();
    }
    let carry_exact = carry_swap.try_clone().unwrap().try_divided_by(Wide::new(1.0, 100)).unwrap();
    carry_swap.compress();
    assert!(is_strictly_nonoverlapping(&carry_swap.0));
    assert_eq!(carry_swap.try_divided_by_wide(Wide::new(1.0, 100)).unwrap().to_bits(), carry_exact.to_bits());
}

#[test]
fn wide_and_widesum_preserve_order_and_quotient_signs() {
    use crate::exact::Compensated;
    use std::cmp::Ordering;
    let budget = SpillBudget::new(1 << 20);

    // Wide::difference (overflowing and ordinary), From<f64>, Sub, common_power, from_words, Compensated::mul_add.
    let overflow_diff = Wide::difference(1.5e308, -1.5e308);
    assert_eq!((overflow_diff / Wide::of(3.0)).value(), 1.0e308);
    assert_eq!(Wide::difference(5.0, 2.0), Wide::of(3.0));
    assert_eq!(Wide::from(4.0) - Wide::of(0.0), Wide::of(4.0));
    assert_eq!(Wide::of(0.0) - Wide::of(4.0), Wide::of(-4.0));
    assert_eq!(Wide::of(2.0) + Wide::of(3.0), Wide::of(5.0));
    assert_eq!(Wide::from_words([1.5, 0.0]), Some(Wide::of(1.5)));
    assert_eq!(<Wide as Compensated>::mul_add(Wide::of(2.0), Wide::of(3.0), Wide::of(4.0)), Wide::of(10.0));

    // WideExpansion cmp_zero, mean (empty & non-empty), comoment, centered_cube,
    // mean_floor (both branches), mean_abs_deviation, try_add_signed_sum, try_add_scaled.
    let empty = FixedWide::<0>::default();
    assert_eq!(empty.cmp_zero(), Ordering::Equal);
    assert_eq!(empty.mean(3), Wide::of(0.0));
    let mut pos = WideExpansion::of_in(3.0, &budget);
    let neg = WideExpansion::of_in(-5.0, &budget);
    assert_eq!(pos.cmp_zero(), Ordering::Greater);
    assert_eq!(neg.cmp_zero(), Ordering::Less);
    pos.try_add_signed_sum(&neg, -1.0).unwrap();
    pos.try_add_signed_sum(&WideExpansion::of_in(2.0, &budget), 1.0).unwrap();
    assert_eq!(pos.try_mean(2).unwrap(), Wide::of(5.0));

    let mut s1 = WideExpansion::with_budget(&budget);
    let mut s2 = WideExpansion::with_budget(&budget);
    let mut s3 = WideExpansion::with_budget(&budget);
    for x in [1.0, 2.0, 6.0] {
        let wx = WideExpansion::of_in(x, &budget);
        let mut sq = WideExpansion::with_budget(&budget);
        sq.try_add_product(&wx, &wx, 1.0).unwrap();
        s1.try_add_signed_sum(&wx, 1.0).unwrap();
        s2.try_add_scaled(&sq, 1.0).unwrap();
        s3.try_add_product(&sq, &wx, 1.0).unwrap();
    }
    let mut ss = WideExpansion::with_budget(&budget);
    ss.try_add_product(&s1, &s1, 1.0).unwrap();
    let second = s2.try_scaled(3.0).unwrap();
    let cube = s3.try_centered_cube(&s1, &second, &ss, 3.0).unwrap();
    assert_eq!(cube.try_mean(1).unwrap(), Wide::of(162.0));
    assert_eq!(s2.try_comoment(&s1, &s1, 3).unwrap().value(), 14.0);

    // mean_floor: exact tie (pivot kept) and rounded-up mean (pivot.next_down()).
    assert_eq!(WideExpansion::of_in(6.0, &budget).try_mean_floor(3).unwrap(), 2.0);
    assert_eq!(WideExpansion::of_in(5.0, &budget).try_mean_floor(3).unwrap(), (5.0_f64 / 3.0).next_down());
    assert_eq!(WideExpansion::of_in(6.0, &budget).try_mean_abs_deviation(3, &WideExpansion::of_in(1.0, &budget), 1).unwrap(), 2.0 / 3.0);

    // try_shifted_csum_words with residual > 1022 bits below top word.
    let wide_span = FixedWide::<2>::from_terms([Wide::new(1.0, 500), Wide::new(1.0, -600)]);
    let (sh_hi, sh_lo) = wide_span.as_expansion().try_shifted_csum_words(0).unwrap();
    assert_eq!(sh_hi, 2.0_f64.powi(500));
    assert_eq!(sh_lo, 2.0_f64.powi(-600));
    assert_eq!(FixedWide::<1>::of(3.0).as_expansion().try_shifted_csum_words(0).unwrap(), (3.0, 0.0));
    assert_eq!(s2.try_comoment_wide_bounded(&s1, &s1, 3.0).unwrap(), Wide::of(42.0));

    // try_divided_by_exact_ref when numerator and divisor have overlapping words (not strictly non-overlapping).
    let mut num_ov = WideExpansion::with_budget(&budget);
    num_ov.0.try_push(Wide::new(1.0, 10)).unwrap();
    num_ov.0.try_push(Wide::new(1.0, 10)).unwrap();
    let mut den_ov = WideExpansion::with_budget(&budget);
    den_ov.0.try_push(Wide::new(1.0, 9)).unwrap();
    den_ov.0.try_push(Wide::new(1.0, 9)).unwrap();
    assert_eq!(num_ov.try_divided_by_exact_ref(&den_ov).unwrap(), Some(2.0));
    assert_eq!(WideExpansion::with_budget(&budget).try_divided_by_exact_ref(&den_ov).unwrap(), Some(0.0));
    assert_eq!(num_ov.try_divided_by_exact_ref(&WideExpansion::of_in(-1.0, &budget)).unwrap(), None);
}
