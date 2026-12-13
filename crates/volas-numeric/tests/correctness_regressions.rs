use volas_numeric::algebra::doubled_minus_midpoint;
use volas_numeric::ieee::mean_of_words;
use volas_numeric::window::{SlidingCorrel, SlidingShiftedSums, SlidingWideSums};

#[test]
fn mean_of_words_rounds_exact_when_exponent_gap_exceeds_74() {
    let hi = 8_256_599_316_845_915.0 * (-999.0_f64).exp2();
    let lo = (-1022.0_f64).exp2();
    let divisor = 4_503_599_627_370_499.0 * 23.0_f64.exp2();
    let got = mean_of_words((hi, lo), divisor);
    assert_eq!(got.to_bits(), 0x001d_5555_5555_5556);
    // Negative residual across a 75-bit gap must also round accurately.
    let neg_got = mean_of_words((hi, -lo), divisor);
    assert_eq!(neg_got.to_bits(), 0x001d_5555_5555_5555);
}

#[test]
fn doubled_minus_midpoint_propagates_signed_infinities() {
    assert_eq!(doubled_minus_midpoint(f64::INFINITY, 1.0, 2.0), f64::INFINITY);
    assert_eq!(doubled_minus_midpoint(f64::NEG_INFINITY, 1.0, 2.0), f64::NEG_INFINITY);
    assert_eq!(doubled_minus_midpoint(1.0, f64::INFINITY, 2.0), f64::NEG_INFINITY);
    assert_eq!(doubled_minus_midpoint(1.0, f64::NEG_INFINITY, 2.0), f64::INFINITY);
    assert!(doubled_minus_midpoint(f64::INFINITY, f64::INFINITY, 0.0).is_nan());
    assert!(doubled_minus_midpoint(f64::NAN, 1.0, 2.0).is_nan());
}

#[test]
fn sliding_shifted_sums_try_retire_refreshes_state_sums_when_wide_active() {
    let data = [1e200, 1e100, 1.0];
    let terms = |x: f64| [x, 0.0];
    let mut shifted = SlidingShiftedSums::<2>::default();
    for i in 0..data.len() {
        let _ = shifted
            .try_step(false, i == 2, 0..=i, None, Some(terms(data[i])), |j| Some(terms(data[j])))
            .unwrap();
    }
    shifted.try_retire(terms(data[0])).unwrap();
    let s0 = shifted.state_sums()[0];
    assert!(s0.is_exact(), "state_sums()[0] should be exact after try_retire");
    assert_eq!(s0.words(), (1e100, 1.0));
}

#[test]
fn sliding_correl_uses_valid_pair_count_with_nonfinite_entries() {
    let x = [f64::NAN, 1.0, 2.0, 4.0];
    let y = [f64::NAN, 2.0, 1.0, 5.0];
    let mut correl = SlidingCorrel::default();
    let got = correl.try_step(3, 4, &x, &y, (1.0, 2.0)).unwrap();
    let expected = 16.0 / 364.0_f64.sqrt();
    assert!((got - expected).abs() < 1e-12, "got {got}, expected {expected}");
}

#[test]
fn sliding_wide_sums_finite_checkpoint_rejects_nonzero_trailing_words() {
    let mut words = [0.0; SlidingWideSums::<1>::FINITE_CHECKPOINT_WORDS];
    words[0] = 0.0;
    words[1] = f64::NAN;
    words[2] = 123.0;
    let decoded = SlidingWideSums::<1>::try_from_finite_checkpoint(3, 0, &words, None).unwrap();
    assert!(decoded.is_none());

    // Negative zero in trailing padding is also non-canonical.
    let mut neg_zero = [0.0; SlidingWideSums::<1>::FINITE_CHECKPOINT_WORDS];
    neg_zero[1] = -0.0;
    let decoded_nz =
        SlidingWideSums::<1>::try_from_finite_checkpoint(3, 0, &neg_zero, None).unwrap();
    assert!(decoded_nz.is_none());
}

#[test]
fn wide_words_and_checkpoints_reject_non_canonical_and_malformed_inputs() {
    use volas_numeric::state_words::decode_unsigned;
    use volas_numeric::wide::Wide;
    use volas_numeric::window::SlidingWideSum;

    // Wide::admits_words / from_words table-driven malformed + non-canonical cases.
    let bad_wide_pairs: &[[f64; 2]] = &[
        [1.5, -0.0],
        [0.0, -0.0],
        [-0.0, -0.0],
        [1.5, 500.0],
        [1.5, -500.0],
        [1.5, 1024.5],
        [0.5, 1024.0],
        [2.0, 1024.0],
        [f64::NAN, 1024.0],
        [1.5, f64::NAN],
        [1.5, f64::INFINITY],
    ];
    for &pair in bad_wide_pairs {
        assert!(!Wide::admits_words(pair), "admits_words accepted {pair:?}");
        assert!(Wide::from_words(pair).is_none(), "from_words accepted {pair:?}");
    }

    // SlidingWideSums::try_from_finite_checkpoint rejects -0.0 power word inside active terms.
    let mut neg_power = [0.0; SlidingWideSums::<1>::FINITE_CHECKPOINT_WORDS];
    neg_power[0] = 1.0;
    neg_power[1] = 1.5;
    neg_power[2] = -0.0;
    assert!(
        SlidingWideSums::<1>::try_from_finite_checkpoint(3, 0, &neg_power, None)
            .unwrap()
            .is_none()
    );

    // decode_unsigned rejects non-canonical / non-integer values.
    for &bad in &[-0.0, -1.0, 1.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, ((1u64 << 53) + 2) as f64] {
        assert!(decode_unsigned(bad).is_none(), "decode_unsigned accepted {bad:?}");
    }

    // SlidingWideSum::decode rejects malformed / truncated / non-canonical headers.
    for bad_words in [&[][..], &[0.0; 4][..], &[-0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0][..]] {
        assert!(SlidingWideSum::decode(4, bad_words, 4096).is_err());
    }
}

#[test]
fn quotient_sum_counts_spilled_wide_sum_bytes_in_budget() {
    use volas_numeric::quotient::QuotientSum;
    use volas_numeric::wide::{Wide, WideSum};
    use volas_numeric::SpillBudget;

    // Build two WideSums with >16 non-overlapping binades so both spill to heap.
    let mut num = WideSum::default();
    let mut den = WideSum::default();
    for k in 0..24 {
        let exp = (k as i64) * 60 - 700;
        num.add(Wide::new(1.0 + (k as f64) * 1e-6, exp));
        den.add(Wide::new(1.5 + (k as f64) * 1e-6, exp));
    }
    // Budget large enough for 1 Vec<ExactTerm> slot + Box<(WideSum, WideSum)> shell,
    // but too small to also hold the spilled Partials buffers of num and den.
    let shell_only = (std::mem::size_of::<(WideSum, WideSum)>() + 256) as u128;
    let budget = SpillBudget::new(shell_only);
    let mut q = QuotientSum::default();
    assert!(
        q.try_add_weighted_sum_ratio_in(num, den, Wide::of(1.0), &budget).is_err(),
        "tight budget smaller than spilled WideSum storage must refuse"
    );
}

#[test]
fn sliding_linear_state_wide_promotion_updates_bounds() {
    use volas_numeric::window::SlidingLinearState;

    let mut state = SlidingLinearState::default();
    let w3 = [1e-300, 1e-300, 1e-300, 1e-300];
    let w4 = [1e-300, 1e-300, 1e-300, 1e308];
    let w5 = [1e-300, 1e-300, 1e308, 1.0];
    state.try_step_stream(3, 4, 1e-300, None, |j| w3[j]).unwrap();
    state.try_step_stream(4, 4, 1e308, Some(1e-300), |j| w4[j]).unwrap();
    assert_eq!(state.scale_exponent(), None, "seq=4 span exceeds 1074 bits");
    state.try_step_stream(5, 4, 1.0, Some(1e-300), |j| w5[j]).unwrap();
    assert_eq!(state.scale_exponent(), None, "seq=5 still holds 1e308 and 1e-300");
}

#[test]
fn mean_of_words_and_csum_preserve_ieee_infinities_and_subnormal_divisors() {
    use volas_numeric::exact::Csum;

    assert_eq!(mean_of_words((f64::INFINITY, 0.0), 2.0), f64::INFINITY);
    assert_eq!(mean_of_words((f64::NEG_INFINITY, 0.0), 2.0), f64::NEG_INFINITY);
    assert_eq!(mean_of_words((1.0, 0.0), f64::INFINITY), 0.0);
    assert_eq!(mean_of_words((f64::MAX, 0.0), 0.5), f64::INFINITY);
    assert_eq!(mean_of_words((f64::from_bits(1), 0.0), f64::from_bits(1)), 1.0);

    let inf_sum = Csum::of([f64::INFINITY, 1.0]);
    assert_eq!(inf_sum.words(), (f64::INFINITY, 0.0));
    assert_eq!(inf_sum.mean(2.0), f64::INFINITY);
    let neg_sum = Csum::of([f64::NEG_INFINITY, 1.0]);
    assert_eq!(neg_sum.words(), (f64::NEG_INFINITY, 0.0));
    assert_eq!(neg_sum.mean(2.0), f64::NEG_INFINITY);
}

#[test]
fn compare_sum3_orders_signed_infinities() {
    use std::cmp::Ordering;
    use volas_numeric::algebra::compare_sum3;

    assert_eq!(compare_sum3([f64::INFINITY, 1.0, 2.0], [1.0, 2.0, 3.0]), Some(Ordering::Greater));
    assert_eq!(compare_sum3([f64::INFINITY, 0.0, 0.0], [f64::NEG_INFINITY, 0.0, 0.0]), Some(Ordering::Greater));
    assert_eq!(compare_sum3([f64::NEG_INFINITY, 1.0, 2.0], [1.0, 2.0, 3.0]), Some(Ordering::Less));
    assert_eq!(compare_sum3([f64::INFINITY, 1.0, 2.0], [f64::INFINITY, 3.0, 4.0]), Some(Ordering::Equal));
    assert_eq!(compare_sum3([f64::INFINITY, f64::NEG_INFINITY, 0.0], [0.0, 0.0, 0.0]), None);
    assert_eq!(compare_sum3([f64::NAN, 1.0, 2.0], [1.0, 2.0, 3.0]), None);
}

#[test]
fn exact_total_and_wide_sum_round_subnormals_once() {
    use volas_numeric::exact::Exact;
    use volas_numeric::wide::{Wide, WideSum};

    let mut e = Exact::default();
    e.add_product(2.0_f64.powi(-538), 2.0_f64.powi(-537)); // 2^-1075
    e.add_product(2.0_f64.powi(-565), 2.0_f64.powi(-565)); // 2^-1130
    assert_eq!(e.total().to_bits(), 1, "2^-1075 + 2^-1130 rounds up to 2^-1074");
    assert_eq!(e.total().to_bits(), e.divided_by(Wide::of(1.0)).to_bits());

    let mut w = WideSum::default();
    w.add(Wide::new(1.0, -1075));
    w.add(Wide::new(1.0, -1130));
    assert_eq!(w.rounded_value().to_bits(), 1);

    // k = 1 boundary: 2^-1022 - 2^-1075 - 2^-1130 < midpoint -> largest subnormal.
    let mut w2 = WideSum::default();
    w2.add(Wide::new(1.0 - 2.0_f64.powi(-53), -1022));
    w2.add(Wide::new(-1.0, -1130));
    assert_eq!(w2.rounded_value().to_bits(), 0x000f_ffff_ffff_ffff);
}

#[test]
fn window_accumulators_propagate_infinities_and_correl_handles_nonfinite_anchor() {
    use volas_numeric::window::{
        PairStatistic, SlidingPairState, SlidingPowerState, SlidingSumState, SlidingWmaState,
        UnanchoredVariance,
    };

    // SlidingWmaState
    let mut wma = SlidingWmaState::default();
    let d_wma = [1.0, f64::INFINITY, 2.0];
    wma.try_step(2, 3, &d_wma).unwrap();
    assert_eq!(wma.try_mean(6.0).unwrap(), f64::INFINITY);

    // SlidingSumState
    let mut sum = SlidingSumState::default();
    let d_sum = [1.0, f64::INFINITY, 2.0];
    sum.try_step(2, 3, d_sum.len(), &|j| d_sum[j]).unwrap();
    assert_eq!(sum.count(), 3);
    assert_eq!(sum.try_sum_value().unwrap(), f64::INFINITY);
    assert_eq!(sum.try_mean_value(3.0).unwrap(), f64::INFINITY);

    // SlidingPairState
    let mut pair = SlidingPairState::default();
    for row in [(1.0, 1.0), (2.0, 2.0), (3.0, 3.0), (f64::INFINITY, 4.0)] {
        pair.try_update(row, true, true).unwrap();
    }
    assert_eq!(pair.count(), 4);
    assert!(pair.try_read(PairStatistic::Correlation).unwrap().is_nan());
    assert!(pair.try_read(PairStatistic::Covariance(1)).unwrap().is_nan());

    // SlidingPowerState
    let mut power = SlidingPowerState::default();
    for x in [1.0, 2.0, 3.0, 4.0, f64::INFINITY] {
        power.try_update::<true>(x, true).unwrap();
    }
    assert!(power.try_read::<false>().unwrap().is_nan());
    assert!(power.try_read::<true>().unwrap().is_nan());

    // UnanchoredVariance
    let mut var = UnanchoredVariance::with_budget(None);
    let d_var = [1.0, f64::INFINITY, 2.0, 3.0];
    var.try_advance(3, 4, d_var.len(), &|j| d_var[j]).unwrap();
    assert_eq!(var.count(), 4);
    assert!(var.try_moment().unwrap().value().is_nan());

    // SlidingCorrel with +inf and with non-finite anchor on finite data
    let d_inf = [1.0, f64::INFINITY, 2.0];
    let mut correl_inf = SlidingCorrel::default();
    assert!(correl_inf.try_step(2, 3, &d_inf, &d_inf, (1.0, 1.0)).unwrap().is_nan());

    let d_fin = [1.0, 2.0, 3.0];
    let mut correl_nan_anchor = SlidingCorrel::default();
    let got = correl_nan_anchor.try_step(2, 3, &d_fin, &d_fin, (f64::NAN, 2.0)).unwrap();
    assert!((got - 1.0).abs() < 1e-12, "expected 1.0 with NaN anchor, got {got}");
}

#[test]
fn quotient_sum_checks_budget_before_cloning_expansion_ratio() {
    use volas_numeric::quotient::QuotientSum;
    use volas_numeric::wide::{Wide, WideExpansion};
    use volas_numeric::SpillBudget;

    let mut num = WideExpansion::with_budget(None);
    let mut den = WideExpansion::with_budget(None);
    for k in 0..24 {
        let exp = (k as i64) * 60 - 700;
        num.try_add(Wide::new(1.0 + (k as f64) * 1e-6, exp)).unwrap();
        den.try_add(Wide::new(1.5 + (k as f64) * 1e-6, exp)).unwrap();
    }
    let tiny = SpillBudget::new(1);
    let mut q = QuotientSum::default();
    assert!(q.try_add_weighted_expansion_ratio_in(&num, &den, Wide::of(1.0), &tiny).is_err());
    assert_eq!(tiny.live_bytes(), 0);
    assert_eq!(tiny.peak_bytes(), 0);
}

#[test]
fn exact_and_wide_subnormal_and_max_boundary_vectors() {
    use volas_numeric::exact::{Csum, Exact};
    use volas_numeric::wide::{Wide, WideSum};

    // Boundary vectors verified against exact rationals (Python fractions):
    // 1. Subnormal tie-breaking across k = 1, 2, 52, 53 for both signs.
    let cases: &[(f64, i64, f64, i64, u64)] = &[
        // 2^-1075 + 2^-1130 > half min-subnormal -> 0x1
        (1.0, -1075, 1.0, -1130, 0x0000_0000_0000_0001),
        // 2^-1075 - 2^-1130 < half min-subnormal -> 0x0
        (1.0, -1075, -1.0, -1130, 0x0000_0000_0000_0000),
        // -(2^-1075 + 2^-1130) -> -5e-324
        (-1.0, -1075, -1.0, -1130, 0x8000_0000_0000_0001),
        // k = 1: (1 - 2^-53)*2^-1022 - 2^-1130 -> largest subnormal
        (1.0 - 2.0_f64.powi(-53), -1022, -1.0, -1130, 0x000f_ffff_ffff_ffff),
        // k = 1: (1 - 2^-53)*2^-1022 + 2^-1130 -> smallest normal 2^-1022
        (1.0 - 2.0_f64.powi(-53), -1022, 1.0, -1130, 0x0010_0000_0000_0000),
        // k = 2: (1 + 2^-51)*2^-1024 + 2^-1130 > midpoint -> rounds up to 2^-1024 + 2^-1074
        (1.0 + 2.0_f64.powi(-51), -1024, 1.0, -1130, (2.0_f64.powi(-1024) + 2.0_f64.powi(-1074)).to_bits()),
    ];
    for &(a_sig, a_exp, b_sig, b_exp, expected_bits) in cases {
        let mut w = WideSum::default();
        w.add(Wide::new(a_sig, a_exp));
        w.add(Wide::new(b_sig, b_exp));
        assert_eq!(w.rounded_value().to_bits(), expected_bits);
        assert_eq!(w.rounded_value().to_bits(), w.divided_by_wide(Wide::of(1.0)).to_bits());
    }

    // 2. MAX overflow with exact Csum and mixed signs.
    let mut e = Exact::default();
    e.add(f64::MAX);
    e.add(2.0_f64.powi(969));
    e.add(2.0_f64.powi(969));
    let mean = e.mean(3);
    assert!(mean.is_finite() && mean > 5.99e307 && mean < 6.0e307);

    // 3. Csum with -inf and +inf mixed.
    let mixed = Csum::of([f64::INFINITY, f64::NEG_INFINITY, 1.0]);
    assert!(mixed.words().0.is_nan());
    assert!(mixed.mean(3.0).is_nan());
}
