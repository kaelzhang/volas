//! Spill refusal preserves the published endpoint and its resident debit.

use volas_numeric::quotient::{Quotient, QuotientSum};
use volas_numeric::wide::{Wide, WideExpansion, WideSum};
use volas_numeric::window::{SlidingBetaState, SlidingPowerState, SlidingQuotientSum};
use volas_numeric::{SpillBudget, SpillExhausted};

#[test]
fn a_refused_power_update_preserves_every_preceding_observation() {
    let allowance = SpillBudget::new(0);
    let mut powers = SlidingPowerState::with_budget(&allowance);
    let price = |i| 2.0_f64.powi(1000 - 120 * i);
    for i in 0..16 {
        powers.try_update::<false>(price(i), true).unwrap();
    }
    for _ in 0..2 {
        assert_eq!(powers.try_update::<false>(price(16), true), Err(SpillExhausted));
        assert_eq!(powers.count(), 16);
        assert_eq!(allowance.live_bytes(), 0);
    }
    allowance.set_limit(1 << 20).unwrap();
    // With one dominant observation and a relative tail below 2^-119, the
    // bias-corrected skew rounds close to sqrt(n).
    assert!((powers.try_read::<false>().unwrap() - 4.0).abs() <= 16.0 * f64::EPSILON);
    powers.try_update::<false>(price(16), true).unwrap();
    assert_eq!(powers.count(), 17);
    assert!((powers.try_read::<false>().unwrap() - 17.0_f64.sqrt()).abs() <= 16.0 * f64::EPSILON);
    powers.try_update::<false>(price(16), false).unwrap();
    assert_eq!(powers.count(), 16);
    assert!((powers.try_read::<false>().unwrap() - 4.0).abs() <= 16.0 * f64::EPSILON);
    drop(powers);
    assert_eq!(allowance.live_bytes(), 0);
}

#[test]
fn a_refused_expansion_clone_leaves_the_original_sum_and_can_be_retried() {
    let allowance = SpillBudget::new(1 << 16);
    let mut sum = WideExpansion::with_budget(&allowance);
    for i in 0..20 {
        sum.try_add_bounded(Wide::new(1.0, 500 - 60 * i)).unwrap();
    }
    let resident = allowance.live_bytes();
    assert!(resident > 0);
    allowance.set_limit(resident).unwrap();
    assert!(matches!(sum.try_clone(), Err(SpillExhausted)));
    assert_eq!(allowance.live_bytes(), resident);
    allowance.set_limit(1 << 16).unwrap();
    let other = sum.try_clone().unwrap();
    // The tail is below half an ulp of the leading power.
    assert_eq!(sum.try_rounded_value().unwrap().to_bits(), (2.0_f64.powi(500)).to_bits());
    assert_eq!(other.try_rounded_value().unwrap().to_bits(), (2.0_f64.powi(500)).to_bits());
    drop(other);
    assert_eq!(allowance.live_bytes(), resident);
    drop(sum);
    assert_eq!(allowance.live_bytes(), 0);
}

fn quotient(row: usize, budget: &SpillBudget) -> Result<Option<QuotientSum<'_>>, SpillExhausted> {
    let mut term = QuotientSum::default();
    term.try_add_weighted_ratio_in(Wide::of((row + 1) as f64), Wide::of(3.0), Wide::of(1.0), budget)?;
    Ok(Some(term))
}

#[test]
fn quotient_sliders_keep_debits_between_calls_and_refund_only_their_own_rows() {
    let allowance = SpillBudget::new(1 << 20);
    let mut first = SlidingQuotientSum::<false, _>::new(8, &allowance);
    {
        let mut second = SlidingQuotientSum::<false, _>::new(8, &allowance);
        for row in 0..16 {
            first.try_step_in(row, quotient).unwrap();
            second.try_step_in(row, quotient).unwrap();
            assert_eq!(allowance.live_bytes(), first.resident_bytes() + second.resident_bytes());
        }

        let first_bytes = first.resident_bytes();
        let resident = allowance.live_bytes();
        allowance.set_limit(resident).unwrap();
        assert_eq!(first.try_step_in(16, quotient), Err(SpillExhausted));
        assert_eq!(first.resident_bytes(), first_bytes);
        assert_eq!(allowance.live_bytes(), resident);

        allowance.set_limit(1 << 20).unwrap();
        assert_eq!(first.try_divided_by_in(WideSum::of(1.0)), Ok(Some(100.0 / 3.0)));
        first.try_step_in(16, quotient).unwrap();
        assert_eq!(first.try_divided_by_in(WideSum::of(1.0)), Ok(Some(36.0)));
        assert_eq!(second.try_divided_by_in(WideSum::of(1.0)), Ok(Some(100.0 / 3.0)));
        assert_eq!(allowance.live_bytes(), first.resident_bytes() + second.resident_bytes());
    }
    assert_eq!(allowance.live_bytes(), first.resident_bytes());
    drop(first);
    assert_eq!(allowance.live_bytes(), 0);
}

#[test]
fn beta_retry_keeps_the_preceding_centered_returns() {
    let allowance = SpillBudget::new(1 << 20);
    let mut beta = SlidingBetaState::with_budget(&allowance);
    let plain = |_: usize| (f64::INFINITY, f64::INFINITY, true);
    let wide = |row: usize| {
        let x = 2.0_f64.powi(430 - 60 * row as i32);
        (Quotient::of(x), Quotient::of(2.0 * x))
    };
    const PERIOD: usize = 16;
    assert_eq!(beta.try_step(PERIOD - 1, PERIOD, 40, &plain, &wide), Ok(2.0));
    let resident = allowance.live_bytes();
    assert!(resident > 0);
    allowance.set_limit(resident).unwrap();
    assert_eq!(beta.try_step(PERIOD, PERIOD, 40, &plain, &wide), Err(SpillExhausted));
    assert_eq!(allowance.live_bytes(), resident);
    allowance.set_limit(1 << 20).unwrap();
    assert_eq!(beta.try_step(PERIOD - 1, PERIOD, 40, &plain, &wide), Ok(2.0));
    assert_eq!(beta.try_step(PERIOD, PERIOD, 40, &plain, &wide), Ok(2.0));
    drop(beta);
    assert_eq!(allowance.live_bytes(), 0);
}
