//! Independent moment, quotient, and spill accounting oracles.

/// Independent exact variance reference via `n * Σx² - (Σx)² = (n - 1) * Σx² - 2 * Σ_{i<j} x_i x_j`.
fn exact_variance_reference(window: &[f64], ddof: usize) -> f64 {
    use volas_numeric::wide::{Wide, WideExpansion};
    let budget = volas_numeric::SpillBudget::new(1 << 20);
    let n = window.len();
    let mut total = WideExpansion::with_budget(&budget);
    for (i, &xi) in window.iter().enumerate() {
        let wx = Wide::of(xi);
        for _ in 1..n {
            total.try_add_float_product_bounded(wx, wx).unwrap();
        }
        let neg_two_x = (-wx).scale_pow2(1);
        for &xj in &window[i + 1..] {
            total.try_add_float_product_bounded(neg_two_x, Wide::of(xj)).unwrap();
        }
    }
    total.compress();
    total.try_divided_by(Wide::of((n * (n - ddof)) as f64)).unwrap()
}

#[test]
fn unanchored_variance_matches_exact_wide_reference_across_mixed_scales() {
    use volas_numeric::moments::Dispersion;
    use volas_numeric::window::UnanchoredVariance;
    use volas_numeric::SpillBudget;

    let budget = SpillBudget::new(1 << 20);
    let mut rng = 0xd1b5_4a32_d192_ed03_u64;
    let mut next_f64 = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mant = ((rng >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        mant * 2.0 - 1.0
    };
    let scale_exps = [-120i32, -52, -16, -5, 0, 5, 16, 52, 120];

    for window in [2usize, 3, 5, 7] {
        let mut series = Vec::with_capacity(32);
        for k in 0..32 {
            let exp = scale_exps[(k * 3 + window) % scale_exps.len()];
            series.push(next_f64() * 2.0_f64.powi(exp));
        }
        // Inject a near-constant cluster to test cancellation fallback.
        series[12] = 12345.6789;
        series[13] = 12345.6789 + 1e-11;
        series[14] = 12345.6789 - 1e-11;
        series[15] = 12345.6789;

        let mut full = UnanchoredVariance::with_budget(&budget);
        for i in (window - 1)..series.len() {
            full.try_advance(i, window, series.len(), &|j| series[j]).unwrap();
            let got_full = full.try_certified().unwrap().unwrap();

            let slice = &series[i + 1 - window..=i];
            let mut solo = UnanchoredVariance::with_budget(&budget);
            solo.try_advance(window - 1, window, slice.len(), &|j| slice[j]).unwrap();
            let got_solo = solo.try_certified().unwrap().unwrap();

            for ddof in [0, 1] {
                let expected = exact_variance_reference(slice, ddof).to_bits();
                let full = got_full.project(ddof, Dispersion::Variance).unwrap().to_bits();
                let solo = got_solo.project(ddof, Dispersion::Variance).unwrap().to_bits();
                assert_eq!(full, expected, "carried window={window}, row={i}, ddof={ddof}");
                assert_eq!(solo, expected, "standalone window={window}, row={i}, ddof={ddof}");
            }
        }
    }
    assert_eq!(budget.report().live_bytes, 0);
}


#[test]
fn sliding_pair_moments_match_rational_populations_and_sample_covariances() {
    use volas_numeric::{SpillBudget, window::{PairStatistic, SlidingPairState}};

    let budget = SpillBudget::new(4 << 10);
    let mut pair = SlidingPairState::with_budget(&budget);
    pair.try_update((2.0, 6.0), true, true).unwrap();
    assert_eq!(pair.count(), 1);
    assert_eq!(pair.try_read(PairStatistic::Covariance(0)).unwrap(), 0.0);
    pair.try_update((5.0, 0.0), true, true).unwrap();
    pair.try_update((f64::NAN, 999.0), true, true).unwrap();
    assert_eq!(pair.count(), 2);
    // Deviations are (-1.5, 3) and (1.5, -3).
    assert_eq!(pair.try_read(PairStatistic::Covariance(0)).unwrap(), -4.5);
    assert_eq!(pair.try_read(PairStatistic::Covariance(1)).unwrap(), -9.0);
    assert_eq!(pair.try_read(PairStatistic::Correlation).unwrap(), -1.0);
    pair.try_update((2.0, 6.0), false, true).unwrap();
    pair.try_update((8.0, 9.0), true, true).unwrap();
    // The retained deviations are (-1.5, -4.5) and (1.5, 4.5).
    assert_eq!(pair.try_read(PairStatistic::Covariance(1)).unwrap(), 13.5);
    assert_eq!(pair.try_read(PairStatistic::Correlation).unwrap(), 1.0);
}

#[test]
fn simultaneous_expansions_share_one_allowance_and_refund_each_owner() {
    use volas_numeric::{SpillBudget, SpillExhausted, wide::{Wide, WideExpansion}};

    let fill = |sum: &mut WideExpansion<'_>| {
        for i in 0..17 {
            sum.try_add_bounded(Wide::new(1.0, 60 * i))?;
        }
        Ok::<_, SpillExhausted>(())
    };
    let measured = SpillBudget::new(4 << 10);
    let mut baseline = WideExpansion::with_budget(&measured);
    fill(&mut baseline).unwrap();
    let one = measured.report().live_bytes;
    assert!(one >= 17 * size_of::<Wide>() as u128);
    assert_eq!(baseline.try_rounded_wide().unwrap().parts(), (1.0, 960));
    drop(baseline);
    assert_eq!(measured.report().live_bytes, 0);

    let shared = SpillBudget::new(2 * one - 1);
    let mut first = WideExpansion::with_budget(&shared);
    let mut second = WideExpansion::with_budget(&shared);
    fill(&mut first).unwrap();
    assert_eq!(fill(&mut second), Err(SpillExhausted));
    assert_eq!(shared.report().live_bytes, one);
    assert_eq!(first.try_rounded_wide().unwrap().parts(), (1.0, 960));
    drop(first);
    assert_eq!(shared.report().live_bytes, 0);
    let mut retry = WideExpansion::with_budget(&shared);
    fill(&mut retry).unwrap();
    assert_eq!(retry.try_rounded_wide().unwrap().parts(), (1.0, 960));
    drop(retry);
    assert_eq!(shared.report().live_bytes, 0);
}

#[test]
fn wide_window_capacity_errors_are_distinct_from_small_storage_allowances() {
    use volas_numeric::SpillBudget;
    use volas_numeric::window::{SlidingWideSum, WideWindowError};

    let budget = SpillBudget::new(u128::MAX);
    let compact = SlidingWideSum::compact_storage(4).unwrap();
    assert!(matches!(SlidingWideSum::try_new(4, compact - 1, &budget), Err(WideWindowError::Memory)));
    assert!(matches!(SlidingWideSum::try_new(0, compact, &budget), Err(WideWindowError::Invalid)));
    #[cfg(target_pointer_width = "64")]
    {
        let count = 1usize << f64::MANTISSA_DIGITS;
        assert!(SlidingWideSum::compact_storage(count).is_some());
        assert!(matches!(SlidingWideSum::try_new(count, compact, &budget), Err(WideWindowError::Capacity)));
    }
}

#[test]
fn fixed_variance_payload_resumes_the_same_sample_and_rounds_at_scale_extremes() {
    use volas_numeric::moments::{try_dispersion, Dispersion, FixedVariance};
    use volas_numeric::SpillBudget;

    let budget = SpillBudget::new(1 << 20);
    let subnormal = f64::from_bits(1);
    for (step, expected) in [(1, 0), (3, 2), (5, 2), (7, 4)] {
        let rows = [f64::MAX, 0.0, f64::from_bits(step)];
        let mut prefix = FixedVariance::new();
        for &value in &rows[..2] {
            prefix.update(value, true);
        }
        let mut bytes = [0; FixedVariance::ENCODED_LEN];
        assert!(prefix.encode(&mut bytes));
        assert!(FixedVariance::decode(&bytes[..bytes.len() - 1]).is_none());
        let mut resumed = FixedVariance::decode(&bytes).unwrap();
        resumed.update(rows[0], false);
        resumed.update(rows[2], true);
        let result = resumed.readout(2).unwrap();
        assert_eq!(result.project(0, Dispersion::StandardDeviation).unwrap().to_bits(), expected);
        assert_eq!(
            try_dispersion(&rows[1..], 0, Dispersion::StandardDeviation, &budget).unwrap().to_bits(),
            expected
        );
        assert!(result.project(2, Dispersion::Variance).is_none());
        assert!(result.variance_wide(2).is_none());
    }
    let scale = 2.0_f64.powi(-537);
    assert_eq!(try_dispersion(&[-scale, scale], 0, Dispersion::Variance, &budget).unwrap(), subnormal);
    assert_eq!(try_dispersion(&[0.0, scale], 1, Dispersion::Variance, &budget).unwrap().to_bits(), 0);
    assert_eq!(
        try_dispersion(&[-f64::MAX, f64::MAX], 0, Dispersion::StandardDeviation, &budget).unwrap(),
        f64::MAX
    );
    assert!(FixedVariance::new().readout(0).is_none());
}

#[test]
fn fixed_pair_and_power_payloads_resume_reversible_samples() {
    use volas_numeric::moments::{FixedPairMoments, FixedPowerSums};
    use volas_numeric::{SpillBudget, Wide};

    let mut pairs = FixedPairMoments::new();
    pairs.update([2.0, 6.0], true);
    pairs.update([5.0, 0.0], true);
    let mut bytes = [0; FixedPairMoments::ENCODED_LEN];
    assert!(pairs.encode(&mut bytes));
    let mut pairs = FixedPairMoments::decode(&bytes).unwrap();
    assert_eq!(pairs.comoments(2, true), [9.0, 36.0, -18.0].map(Wide::of));
    pairs.update([2.0, 6.0], false);
    pairs.update([8.0, 9.0], true);
    assert_eq!(pairs.comoments(2, true), [9.0, 81.0, 27.0].map(Wide::of));
    assert_eq!(pairs.comoments(2, false), [0.0, 0.0, 27.0].map(Wide::of));

    let budget = SpillBudget::new(1 << 20);
    for (kurtosis, expected) in [(false, 2.0), (true, 4.0)] {
        let mut sums = FixedPowerSums::new(kurtosis);
        for value in [3.0, 0.0, 0.0, 0.0] {
            sums.update(value, true);
        }
        let mut bytes = vec![0; FixedPowerSums::encoded_len(kurtosis)];
        assert!(sums.encode(&mut bytes));
        assert!(FixedPowerSums::decode(&bytes, !kurtosis).is_none());
        let mut resumed = FixedPowerSums::decode(&bytes, kurtosis).unwrap();
        resumed.update(3.0, false);
        resumed.update(4.0, true);
        assert!((resumed.project(4, &budget).unwrap() - expected).abs() < 1e-14);
    }
}

#[test]
fn fixed_numerator_signed_int_and_wide_preserve_sign_subnormals_extremes_and_zero() {
    use volas_numeric::moments::{FixedNumerator, FIXED_NUMERATOR_LIMBS};
    use volas_numeric::quotient::fixed::{round_ratio_f64, round_ratio_wide, FixedInt, FixedUint};
    use volas_numeric::Wide;

    // Zero (fresh and after exact cancellation)
    let zero = FixedNumerator::new();
    assert_eq!(zero.signed_int(), FixedInt::<FIXED_NUMERATOR_LIMBS>::ZERO);
    assert!(!zero.signed_int().negative);
    assert_eq!(zero.wide().parts(), (0.0, 0));
    assert_eq!(zero.wide().value().to_bits(), 0.0_f64.to_bits());

    let mut cancelled = FixedNumerator::new();
    for x in [f64::MAX, 1.5, f64::from_bits(1)] {
        cancelled.add_product(x, 1);
        cancelled.add_product(-x, 1);
    }
    assert_eq!(cancelled.signed_int(), FixedInt::<FIXED_NUMERATOR_LIMBS>::ZERO);
    assert!(!cancelled.signed_int().negative);
    assert_eq!(cancelled.wide().value().to_bits(), 0.0_f64.to_bits());

    // Positive, negative, and sign flip via sub
    let mut pos = FixedNumerator::new();
    pos.add_product(3.5, 1);
    let mut neg = FixedNumerator::new();
    neg.add_product(-3.5, 1);
    let pos_int = pos.signed_int();
    let neg_int = neg.signed_int();
    assert!(!pos_int.negative);
    assert!(neg_int.negative);
    assert_eq!(pos_int.magnitude, neg_int.magnitude);
    assert_eq!(round_ratio_f64(&pos_int, &FixedUint::ONE, FixedNumerator::BINARY_UNITS), 3.5);
    assert_eq!(round_ratio_f64(&neg_int, &FixedUint::ONE, FixedNumerator::BINARY_UNITS), -3.5);
    assert_eq!(pos.wide().parts(), (1.75, 1));
    assert_eq!(neg.wide().parts(), (-1.75, 1));

    let mut flipped = FixedNumerator::new();
    flipped.add_product(1.0, 1);
    let mut four = FixedNumerator::new();
    four.add_product(4.0, 1);
    flipped.sub(four);
    assert!(flipped.signed_int().negative);
    assert_eq!(flipped.wide().parts(), (-1.5, 1));

    // Subnormal and sub-subnormal unit at 2^BINARY_UNITS
    let sub = f64::from_bits(1);
    let sub_shift = (-1074 - FixedNumerator::BINARY_UNITS) as usize;
    for sign in [1.0, -1.0] {
        let mut num = FixedNumerator::new();
        num.add_product(sign * sub, 1);
        let int = num.signed_int();
        assert_eq!(int.negative, sign < 0.0);
        assert_eq!(int.magnitude, FixedUint::<FIXED_NUMERATOR_LIMBS>::ONE.shifted(sub_shift));
        assert_eq!(num.wide().parts(), (sign, -1074));
        assert_eq!(num.wide().value().to_bits(), (sign * sub).to_bits());

        let mut unit = FixedNumerator::new();
        unit.add_wide_product(Wide::new(sign, FixedNumerator::BINARY_UNITS), 1);
        assert_eq!(
            unit.signed_int(),
            FixedInt::<FIXED_NUMERATOR_LIMBS>::new(FixedUint::ONE, sign < 0.0)
        );
        assert_eq!(unit.wide().parts(), (sign, FixedNumerator::BINARY_UNITS));
    }

    // Extreme exponent past f64::MAX (stays finite in Wide, overflows in divide(1))
    let max_sig = 2.0_f64.next_down();
    for sign in [1.0, -1.0] {
        let mut extreme = FixedNumerator::new();
        extreme.add_product(sign * f64::MAX, 4);
        let int = extreme.signed_int();
        assert_eq!(int.negative, sign < 0.0);
        assert_eq!(
            extreme.wide().parts(),
            round_ratio_wide(&int, &FixedUint::ONE, FixedNumerator::BINARY_UNITS).parts()
        );
        assert_eq!(extreme.wide().parts(), (sign * max_sig, 1025));
        assert_eq!(extreme.divide(1), sign * f64::INFINITY);
    }

    // Tie-to-even rounding and carry across the significand (ordinary and extreme scale)
    let mut even_tie = FixedNumerator::new();
    even_tie.add_product(1.0, 1);
    even_tie.add_product(2.0_f64.powi(-53), 1);
    assert_eq!(even_tie.wide().parts(), (1.0, 0));

    let mut above_tie = even_tie;
    above_tie.add_product(sub, 1);
    assert_eq!(above_tie.wide().parts(), (1.0 + 2.0_f64.powi(-52), 0));

    let mut odd_tie = FixedNumerator::new();
    odd_tie.add_product(1.0 + 2.0_f64.powi(-52), 1);
    odd_tie.add_product(2.0_f64.powi(-53), 1);
    assert_eq!(odd_tie.wide().parts(), (1.0 + 2.0_f64.powi(-51), 0));

    let mut carry = FixedNumerator::new();
    carry.add_product(max_sig, 1);
    carry.add_product(2.0_f64.powi(-53), 1);
    assert_eq!(carry.wide().parts(), (1.0, 1));

    let mut extreme_carry = FixedNumerator::new();
    extreme_carry.add_product(f64::MAX, 4);
    extreme_carry.add_wide_product(Wide::new(1.0, 972), 1);
    assert_eq!(extreme_carry.wide().parts(), (1.0, 1026));
}
