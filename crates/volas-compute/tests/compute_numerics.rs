use volas_core::{Clock, Column, MemoryBudget, NanPolicy, ReductionOptions};
use volas_compute::{raw::indicators as raw, window};

fn assert_same_bits(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (row, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
            "row {row}: {a:?} != {b:?}"
        );
    }
}

#[test]
fn window_correlation_recovers_underflowed_cross_products() {
    let x = [3e-154, -3e-154, 1e-171, -1e-171];
    let y = [1e-171, -1e-171, 3e-154, -3e-154];
    let expected = volas_numeric::moments::corr(&x, &y);
    assert_ne!(expected, 0.0);
    for window in [4, usize::MAX] {
        let actual = window::corr(&Column::f64(x.to_vec()), &Column::f64(y.to_vec()), window, 4, ReductionOptions::default(), &mut MemoryBudget::host_default()).unwrap();
        assert!((0..3).all(|row| !actual.is_valid(row)));
        assert!(actual.is_valid(3));
        assert_same_bits(&[actual.get_f64(3)], &[expected]);
    }
}

#[test]
fn brar_ar_recovers_both_sides_of_a_wide_cancellation() {
    let tiny = f64::MIN_POSITIVE;
    let open = [-1e308, 1e308, 0.0, 0.0];
    let high = [1e308, -1e308, tiny, tiny];
    let low = [-1e308, 1e308, -tiny, -tiny];
    let full = raw::brar_ar(&open, &high, &low, 3, 0);
    assert_same_bits(&full[..3], &[f64::NAN, f64::NAN, 100.0]);
    assert_same_bits(
        &raw::brar_ar(&open[..3], &high[..3], &low[..3], 3, 0),
        &full[..3],
    );
}

#[test]
fn brar_br_keeps_a_subnormal_ratio_when_a_difference_overflows() {
    // Use a positive prior close near MAX so the denominator overflows, while
    // the numerator comes from a different bar. The clamp leaves that bar's
    // denominator at zero.
    let high = [0.0, 1e308, 0.00390625];
    let low = [0.0, -f64::MAX, 0.0];
    let close = [1e308, 0.0, 0.0];
    let expected = (0.00390625 / (1e308 * 0.5 + f64::MAX * 0.5)) * 50.0;
    assert!(expected.is_subnormal());
    let actual = raw::brar_br(&high, &low, &close, 2, 0);
    assert!(
        (actual[2] / expected - 1.0).abs() < 1e-11,
        "{actual:?} vs {expected}"
    );
}

#[test]
fn tsi_seeds_after_leading_nan_with_wide_momentum() {
    for close in [
        [f64::NAN, 0.0, 1e308, -1e308, 1e308, -1e308, 1e308],
        [f64::NAN, 0.0, 1e307, 2e307, 1e308, -1e308, 1e308],
    ] {
        let scaled = close.map(|x| x * 0.25);
        let full = raw::tsi(&close, 2, 2);
        let reference = raw::tsi(&scaled, 2, 2);
        assert!(reference[4].is_finite());
        assert_same_bits(&full, &reference);
        assert!(raw::tsi_final_state(&close[..4], 2, 2).is_none());
        for (long, short) in [(0, 2), (2, 0)] {
            assert_same_bits(&raw::tsi(&close, long, short), &[f64::NAN; 7]);
            assert!(raw::tsi_final_state(&close, long, short).is_none());
        }
        for cut in 5..close.len() {
            let mut prefix = raw::tsi(&close[..cut], 2, 2);
            assert_same_bits(&prefix, &full[..cut]);
            let state = raw::tsi_final_state(&close[..cut], 2, 2).unwrap();
            let mut next = vec![0.0; state.len()];
            let one = raw::tsi_resume_one(&close, 2, 2, cut, &state, &mut next).unwrap();
            assert_same_bits(&[one], &full[cut..cut + 1]);
            assert_same_bits(
                &next,
                &raw::tsi_final_state(&close[..cut + 1], 2, 2).unwrap(),
            );
            let final_state = raw::tsi_resume(
                &close,
                2,
                2,
                cut,
                state.as_slice().try_into().unwrap(),
                &mut prefix,
            )
            .unwrap();
            assert_same_bits(&prefix, &full);
            assert_same_bits(&final_state, &raw::tsi_final_state(&close, 2, 2).unwrap());
        }
    }
}

#[test]
fn mass_index_seeds_after_leading_nan_with_wide_ranges() {
    for first_overflow in [2, 20] {
        let mut high = [1e307; 24];
        let mut low = [-1e307; 24];
        high[0] = f64::NAN;
        low[0] = f64::NAN;
        high[first_overflow..].fill(1e308);
        low[first_overflow..].fill(-1e308);
        let full = raw::mass_index(&high, &low, 2, 0);
        let reference = raw::mass_index(&high.map(|x| x * 0.25), &low.map(|x| x * 0.25), 2, 0);
        assert!(reference[18].is_finite());
        assert_same_bits(&full, &reference);
        assert!(raw::mass_index_final_state(&high[..18], &low[..18], 2, 0).is_none());
        for cut in 19..high.len() {
            let mut prefix = raw::mass_index(&high[..cut], &low[..cut], 2, 0);
            assert_same_bits(&prefix, &full[..cut]);
            let state = raw::mass_index_final_state(&high[..cut], &low[..cut], 2, 0).unwrap();
            let mut next = vec![0.0; state.len()];
            let one = raw::mass_index_resume_one(&high, &low, 2, cut, &state, &mut next).unwrap();
            assert_same_bits(&[one], &full[cut..cut + 1]);
            assert_same_bits(
                &next,
                &raw::mass_index_final_state(&high[..cut + 1], &low[..cut + 1], 2, 0).unwrap(),
            );
            let final_state =
                raw::mass_index_resume(&high, &low, 2, cut, &state, &mut prefix).unwrap();
            assert_same_bits(&prefix, &full);
            assert_same_bits(
                &final_state,
                &raw::mass_index_final_state(&high, &low, 2, 0).unwrap(),
            );
        }
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn natr_resume_can_smooth_a_lowered_atr_at_the_largest_period() {
    let high = [0.0, f64::MAX, f64::MAX];
    let low = [0.0, -f64::MAX, -f64::MAX];
    let close = [0.0, f64::MAX, f64::MAX];
    // Produce the encoded wide ATR through its native seed. Resume only
    // visits the supplied tail, regardless of the smoothing period.
    let state = raw::natr_final_state(&high[..2], &low[..2], &close[..2], 1).unwrap();
    let mut next = [0.0; 3];
    let mut out = Vec::new();
    let resumed = raw::natr_resume(&high, &low, &close, usize::MAX, 2, &state, &mut out).unwrap();
    assert_same_bits(&out, &[200.0]);
    let one = raw::natr_resume_one(&high, &low, &close, usize::MAX, 2, &state, &mut next).unwrap();
    assert_same_bits(&[one], &out);
    assert_same_bits(&next, &resumed);
}

#[test]
fn ewm_sum_recovers_after_overflow_and_decay() {
    let max = f64::MAX;
    let data = [max, max, 0.0, 0.0];
    let actual = window::ewm_sum(&Column::f64(data.to_vec()), 0.5, Clock::Positions, 1, NanPolicy::Propagate, &mut MemoryBudget::host_default()).unwrap();
    assert_same_bits(actual.as_f64().unwrap(), &[max, f64::INFINITY, max * 0.75, max * 0.375]);
}
