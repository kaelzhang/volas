//! Round-3 red-first regression tests for `volas-numeric` (`CA-I1`).
//!
//! `SlidingPowerState::try_read` must guard sample-size domains (`n < 3` for
//! skewness, `n < 4` for excess kurtosis) before checking `variance.is_zero()`
//! or evaluating bias-correction denominators `(n - 2)` / `(n - 3)`.

use volas_numeric::moments::{try_kurt, try_skew};
use volas_numeric::window::SlidingPowerState;
use volas_numeric::SpillBudget;

fn feed_power_state<'a, const KURTOSIS: bool>(budget: &'a SpillBudget, values: &[f64]) -> SlidingPowerState<'a> {
    let mut state = SlidingPowerState::with_budget(budget);
    for &x in values {
        state.try_update::<KURTOSIS>(x, true).unwrap();
    }
    assert_eq!(state.count(), values.len());
    state
}

#[test]
fn ca_i1_skew_try_read_returns_nan_when_n_below_3() {
    let budget = SpillBudget::new(1 << 20);

    // n = 0 (empty)
    let empty = feed_power_state::<false>(&budget, &[]);
    let empty_skew = empty.try_read::<false>().unwrap();
    assert!(empty_skew.is_nan(), "skew(n=0) must be NaN, got {empty_skew}");

    // n = 1 (singleton constant)
    let one = feed_power_state::<false>(&budget, &[5.0]);
    let one_skew = one.try_read::<false>().unwrap();
    assert!(one_skew.is_nan(), "skew([5.0]) must be NaN, got {one_skew}");

    // n = 2 (constant sample — previously hit variance.is_zero() and returned 0.0)
    let two_const = feed_power_state::<false>(&budget, &[5.0, 5.0]);
    let two_const_skew = two_const.try_read::<false>().unwrap();
    assert!(
        two_const_skew.is_nan(),
        "skew([5.0, 5.0]) must be NaN (n < 3), got {two_const_skew}"
    );

    // n = 2 (non-constant sample)
    let two_varied = feed_power_state::<false>(&budget, &[1.0, 4.0]);
    let two_varied_skew = two_varied.try_read::<false>().unwrap();
    assert!(
        two_varied_skew.is_nan(),
        "skew([1.0, 4.0]) must be NaN (n < 3), got {two_varied_skew}"
    );

    // Sliding removal from n = 3 back down to n = 2 must return NaN
    let mut sliding = feed_power_state::<false>(&budget, &[5.0, 5.0, 5.0]);
    assert_eq!(sliding.try_read::<false>().unwrap(), 0.0);
    sliding.try_update::<false>(5.0, false).unwrap();
    assert_eq!(sliding.count(), 2);
    let after_remove = sliding.try_read::<false>().unwrap();
    assert!(
        after_remove.is_nan(),
        "skew after sliding down to n = 2 constant must be NaN, got {after_remove}"
    );
}

#[test]
fn ca_i1_kurt_try_read_returns_nan_when_n_below_4_constant_samples() {
    let budget = SpillBudget::new(1 << 20);

    for sample in [&[][..], &[5.0][..], &[5.0, 5.0][..], &[5.0, 5.0, 5.0][..]] {
        let state = feed_power_state::<true>(&budget, sample);
        let got = state.try_read::<true>().unwrap();
        assert!(
            got.is_nan(),
            "kurt({sample:?}) must be NaN (n = {} < 4), got {got}",
            sample.len()
        );
    }
}

#[test]
fn ca_i1_kurt_try_read_returns_nan_when_n_below_4_nonconstant_samples() {
    let budget = SpillBudget::new(1 << 20);

    // n = 2 non-constant (denominator n - 2 == 0 previously produced ±Inf)
    let two = feed_power_state::<true>(&budget, &[1.0, 2.0]);
    let two_kurt = two.try_read::<true>().unwrap();
    assert!(
        two_kurt.is_nan(),
        "kurt([1.0, 2.0]) must be NaN (n < 4), got {two_kurt}"
    );

    // n = 3 non-constant (denominator n - 3 == 0 previously produced ±Inf)
    let three = feed_power_state::<true>(&budget, &[1.0, 2.0, 4.0]);
    let three_kurt = three.try_read::<true>().unwrap();
    assert!(
        three_kurt.is_nan(),
        "kurt([1.0, 2.0, 4.0]) must be NaN (n < 4), got {three_kurt}"
    );

    // Sliding removal from n = 4 back down to n = 3 must return NaN
    let mut sliding = feed_power_state::<true>(&budget, &[1.0, 2.0, 4.0, 8.0]);
    assert!(sliding.try_read::<true>().unwrap().is_finite());
    sliding.try_update::<true>(8.0, false).unwrap();
    assert_eq!(sliding.count(), 3);
    let after_remove = sliding.try_read::<true>().unwrap();
    assert!(
        after_remove.is_nan(),
        "kurt after sliding down to n = 3 must be NaN, got {after_remove}"
    );
}

#[test]
fn ca_i1_skew_and_kurt_remain_valid_at_minimum_sample_sizes() {
    let budget = SpillBudget::new(1 << 20);

    let skew_sample = [1.0, 2.0, 4.0];
    let skew_state = feed_power_state::<false>(&budget, &skew_sample);
    let got_skew = skew_state.try_read::<false>().unwrap();
    let expected_skew = try_skew(&skew_sample, &budget).unwrap();
    assert!(
        got_skew.is_finite() && (got_skew - expected_skew).abs() <= 16.0 * f64::EPSILON,
        "skew(n=3) mismatch: got {got_skew}, expected {expected_skew}"
    );

    let kurt_sample = [1.0, 2.0, 4.0, 8.0];
    let kurt_state = feed_power_state::<true>(&budget, &kurt_sample);
    let got_kurt = kurt_state.try_read::<true>().unwrap();
    let expected_kurt = try_kurt(&kurt_sample, &budget).unwrap();
    assert!(
        got_kurt.is_finite() && (got_kurt - expected_kurt).abs() <= 16.0 * f64::EPSILON,
        "kurt(n=4) mismatch: got {got_kurt}, expected {expected_kurt}"
    );
}
