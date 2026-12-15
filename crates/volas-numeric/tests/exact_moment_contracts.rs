//! Independent moment, quotient, and spill accounting oracles.

/// Independent exact `Wide` reference for `n * Σx² - (Σx)² = (n - 1) * Σx² - 2 * Σ_{i<j} x_i x_j`.
fn exact_wide_comoment_reference(window: &[f64]) -> volas_numeric::wide::Wide {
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
    total.try_rounded_wide().unwrap()
}

#[test]
fn unanchored_variance_try_moment_matches_exact_wide_reference_across_mixed_scales() {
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
            let got_full = full.try_moment().unwrap();

            let slice = &series[i + 1 - window..=i];
            let mut solo = UnanchoredVariance::with_budget(&budget);
            solo.try_advance(window - 1, window, slice.len(), &|j| slice[j]).unwrap();
            let got_solo = solo.try_moment().unwrap();

            let expected = exact_wide_comoment_reference(slice);
            assert_eq!(
                (got_full.parts().0.to_bits(), got_full.parts().1),
                (expected.parts().0.to_bits(), expected.parts().1),
                "full mismatch at window={window}, row={i}"
            );
            assert_eq!(
                (got_solo.parts().0.to_bits(), got_solo.parts().1),
                (expected.parts().0.to_bits(), expected.parts().1),
                "solo mismatch at window={window}, row={i}"
            );
        }
    }
    assert_eq!(budget.live_bytes(), 0);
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
    let one = measured.live_bytes();
    assert!(one >= 17 * size_of::<Wide>() as u128);
    assert_eq!(baseline.try_rounded_wide().unwrap().parts(), (1.0, 960));
    drop(baseline);
    assert_eq!(measured.live_bytes(), 0);

    let shared = SpillBudget::new(2 * one - 1);
    let mut first = WideExpansion::with_budget(&shared);
    let mut second = WideExpansion::with_budget(&shared);
    fill(&mut first).unwrap();
    assert_eq!(fill(&mut second), Err(SpillExhausted));
    assert_eq!(shared.live_bytes(), one);
    assert_eq!(first.try_rounded_wide().unwrap().parts(), (1.0, 960));
    drop(first);
    assert_eq!(shared.live_bytes(), 0);
    let mut retry = WideExpansion::with_budget(&shared);
    fill(&mut retry).unwrap();
    assert_eq!(retry.try_rounded_wide().unwrap().parts(), (1.0, 960));
    drop(retry);
    assert_eq!(shared.live_bytes(), 0);
}

#[test]
fn wide_window_capacity_errors_are_distinct_from_small_storage_allowances() {
    use volas_numeric::window::{SlidingWideSum, WideWindowError};

    let compact = SlidingWideSum::compact_storage(4).unwrap();
    assert!(matches!(SlidingWideSum::try_new(4, compact - 1), Err(WideWindowError::Memory)));
    assert!(matches!(SlidingWideSum::try_new(0, compact), Err(WideWindowError::Invalid)));
    #[cfg(target_pointer_width = "64")]
    {
        let count = 1usize << f64::MANTISSA_DIGITS;
        assert!(SlidingWideSum::compact_storage(count).is_some());
        assert!(matches!(SlidingWideSum::try_new(count, compact), Err(WideWindowError::Capacity)));
    }
}
