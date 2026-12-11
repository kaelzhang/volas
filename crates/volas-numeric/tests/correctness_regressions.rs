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
