//! Spill refusal preserves the published endpoint and its resident debit.

use volas_numeric::moments::Dispersion;
use volas_numeric::quotient::{Quotient, QuotientSum};
use volas_numeric::wide::{FixedWide, Wide, WideExpansion};
use volas_numeric::window::{SlidingBetaState, SlidingPowerState, SlidingQuotientSum};
use volas_numeric::{SpillAccount, SpillAccountHandle, SpillBudget, SpillExhausted};

#[path = "support/spill_account.rs"]
mod spill_account;
use spill_account::allowance as test_allowance;

#[test]
fn a_refused_power_update_preserves_every_preceding_observation() {
    let (allowance, account) = test_allowance(0);
    let mut powers = SlidingPowerState::with_budget(&allowance);
    let price = |i| 2.0_f64.powi(1000 - 120 * i);
    for i in 0..16 {
        powers.try_update::<false>(price(i), true).unwrap();
    }
    for _ in 0..2 {
        assert_eq!(powers.try_update::<false>(price(16), true), Err(SpillExhausted));
        assert_eq!(powers.count(), 16);
        assert_eq!(allowance.report().live_bytes, 0);
    }
    account.set_cap(1 << 20);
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
    assert_eq!(allowance.report().live_bytes, 0);
}

#[test]
fn a_refused_expansion_clone_leaves_the_original_sum_and_can_be_retried() {
    let (allowance, account) = test_allowance(1 << 16);
    let mut sum = WideExpansion::with_budget(&allowance);
    for i in 0..20 {
        sum.try_add_bounded(Wide::new(1.0, 500 - 60 * i)).unwrap();
    }
    let resident = allowance.report().live_bytes;
    assert!(resident > 0);
    account.set_cap(resident);
    assert!(matches!(sum.try_clone(), Err(SpillExhausted)));
    assert_eq!(allowance.report().live_bytes, resident);
    account.set_cap(1 << 16);
    let other = sum.try_clone().unwrap();
    // The tail is below half an ulp of the leading power.
    assert_eq!(sum.try_rounded_value().unwrap().to_bits(), (2.0_f64.powi(500)).to_bits());
    assert_eq!(other.try_rounded_value().unwrap().to_bits(), (2.0_f64.powi(500)).to_bits());
    drop(other);
    assert_eq!(allowance.report().live_bytes, resident);
    drop(sum);
    assert_eq!(allowance.report().live_bytes, 0);
}

fn quotient(row: usize, budget: &SpillBudget) -> Result<Option<QuotientSum<'_>>, SpillExhausted> {
    let mut term = QuotientSum::default();
    term.try_add_weighted_ratio_in(Wide::of((row + 1) as f64), Wide::of(3.0), Wide::of(1.0), budget)?;
    Ok(Some(term))
}

#[test]
fn quotient_sliders_keep_debits_between_calls_and_refund_only_their_own_rows() {
    let (allowance, account) = test_allowance(1 << 20);
    let mut first = SlidingQuotientSum::<false, _>::new(8, &allowance);
    {
        let mut second = SlidingQuotientSum::<false, _>::new(8, &allowance);
        for row in 0..16 {
            first.try_step_in(row, quotient).unwrap();
            second.try_step_in(row, quotient).unwrap();
            assert_eq!(allowance.report().live_bytes, first.resident_bytes() + second.resident_bytes());
        }

        let first_bytes = first.resident_bytes();
        let resident = allowance.report().live_bytes;
        account.set_cap(resident);
        assert_eq!(first.try_step_in(16, quotient), Err(SpillExhausted));
        assert_eq!(first.resident_bytes(), first_bytes);
        assert_eq!(allowance.report().live_bytes, resident);

        account.set_cap(1 << 20);
        assert_eq!(first.try_divided_by_in(FixedWide::<1>::of(1.0).as_expansion()), Ok(Some(100.0 / 3.0)));
        first.try_step_in(16, quotient).unwrap();
        assert_eq!(first.try_divided_by_in(FixedWide::<1>::of(1.0).as_expansion()), Ok(Some(36.0)));
        assert_eq!(second.try_divided_by_in(FixedWide::<1>::of(1.0).as_expansion()), Ok(Some(100.0 / 3.0)));
        assert_eq!(allowance.report().live_bytes, first.resident_bytes() + second.resident_bytes());
    }
    assert_eq!(allowance.report().live_bytes, first.resident_bytes());
    drop(first);
    assert_eq!(allowance.report().live_bytes, 0);
}

#[test]
fn beta_retry_keeps_the_preceding_centered_returns() {
    let (allowance, account) = test_allowance(1 << 20);
    let mut beta = SlidingBetaState::with_budget(&allowance);
    let plain = |_: usize| (f64::INFINITY, f64::INFINITY, true);
    let wide = |row: usize| {
        let x = 2.0_f64.powi(430 - 60 * row as i32);
        (Quotient::of(x), Quotient::of(2.0 * x))
    };
    const PERIOD: usize = 16;
    assert_eq!(beta.try_step(PERIOD - 1, PERIOD, 40, &plain, &wide), Ok(2.0));
    let resident = allowance.report().live_bytes;
    assert!(resident > 0);
    account.set_cap(resident);
    assert_eq!(beta.try_step(PERIOD, PERIOD, 40, &plain, &wide), Err(SpillExhausted));
    assert_eq!(allowance.report().live_bytes, resident);
    account.set_cap(1 << 20);
    assert_eq!(beta.try_step(PERIOD - 1, PERIOD, 40, &plain, &wide), Ok(2.0));
    assert_eq!(beta.try_step(PERIOD, PERIOD, 40, &plain, &wide), Ok(2.0));
    drop(beta);
    assert_eq!(allowance.report().live_bytes, 0);
}

#[test]
fn sum_and_variance_keep_counts_and_values_when_promotion_is_refused() {
    use volas_numeric::window::{SlidingSumState, UnanchoredVariance};

    let data = [0.0, 1.0, 2.0_f64.powi(-60), 2.0_f64.powi(-120), 2.0_f64.powi(-180)];
    let at = |i: usize| data[i];
    let (budget, account) = test_allowance(0);
    let mut sum = SlidingSumState::with_budget(&budget);
    let mut variance = UnanchoredVariance::with_budget(&budget);
    for row in 0..3 {
        sum.try_step(row, 5, data.len(), &at).unwrap();
        variance.try_advance(row, 5, data.len(), &at).unwrap();
    }
    for _ in 0..2 {
        assert_eq!(sum.try_step(3, 5, data.len(), &at), Err(SpillExhausted));
        assert_eq!(variance.try_advance(3, 5, data.len(), &at), Err(SpillExhausted));
        assert_eq!(sum.count(), 3);
        assert_eq!(variance.count(), 3);
        assert_eq!(sum.try_sum_value(), Ok(1.0));
        let certified = variance.try_certified().unwrap().unwrap();
        assert_eq!(certified.mean_wide().value().to_bits(), (1.0_f64 / 3.0).to_bits());
        assert_eq!(certified.project(0, Dispersion::Variance), Some(2.0 / 9.0));
        assert_eq!(budget.report().live_bytes, 0);
    }
    account.set_cap(1 << 20);
    sum.try_step(3, 5, data.len(), &at).unwrap();
    variance.try_advance(3, 5, data.len(), &at).unwrap();
    assert_eq!(sum.count(), 4);
    assert_eq!(sum.try_sum_value(), Ok(1.0));
    assert_eq!(variance.count(), 4);
    let certified = variance.try_certified().unwrap().unwrap();
    assert_eq!(certified.project(0, Dispersion::Variance), Some(3.0 / 16.0));
    drop((sum, variance));
    assert_eq!(budget.report().live_bytes, 0);
}

#[test]
fn weighted_and_linear_sums_are_unchanged_after_refused_promotion() {
    use volas_numeric::window::{SlidingLinearState, SlidingWmaState};

    let data = [0.0, 1.0, 2.0_f64.powi(-60), 2.0_f64.powi(-120), 2.0_f64.powi(-180)];
    let (budget, account) = test_allowance(0);
    let mut weighted = SlidingWmaState::with_budget(&budget);
    let mut linear = SlidingLinearState::with_budget(&budget);
    weighted.try_step(2, 3, &data).unwrap();
    linear.try_step(2, 3, &data).unwrap();
    for _ in 0..2 {
        assert_eq!(weighted.try_step(3, 3, &data), Err(SpillExhausted));
        assert_eq!(linear.try_step(3, 3, &data), Err(SpillExhausted));
        let (plain, weights) = weighted.try_csum_states().unwrap();
        assert_eq!((plain.value().to_bits(), weights.value().to_bits()), (1.0_f64.to_bits(), 2.0_f64.to_bits()));
        let (plain, weights) = linear.try_csum_states().unwrap();
        assert_eq!((plain.value().to_bits(), weights.value().to_bits()), (1.0_f64.to_bits(), 1.0_f64.to_bits()));
        assert_eq!(budget.report().live_bytes, 0);
    }
    account.set_cap(1 << 20);
    weighted.try_step(3, 3, &data).unwrap();
    linear.try_step(3, 3, &data).unwrap();
    let (plain, weights) = weighted.try_csum_states().unwrap();
    assert_eq!((plain.value(), weights.value()), (1.0, 1.0));
    let (plain, weights) = linear.try_csum_states().unwrap();
    assert_eq!((plain.value(), weights.value()), (1.0, 2.0));
    drop((weighted, linear));
    assert_eq!(budget.report().live_bytes, 0);
}

#[test]
fn a_refused_later_channel_does_not_publish_an_earlier_channels_sum() {
    use volas_numeric::window::{SlidingShiftedSums, SlidingWideSums};

    let (budget, account) = test_allowance(0);
    let mut indexed = SlidingWideSums::<2>::with_budget(25, &budget);
    let mut shifted = SlidingShiftedSums::<2>::with_budget(&budget);
    let values = |row| [1.0, 2.0_f64.powi(-60 * row as i32)];
    let term = |row| Some(values(row));
    let mut indexed_refusal = None;
    let mut shifted_refusal = None;
    for row in 0..18 {
        if indexed_refusal.is_none() && indexed.try_step_values(row, values).is_err() {
            indexed_refusal = Some(row);
        }
        if shifted_refusal.is_none() && shifted.try_step(false, true, 0..=row, None, term(row), term).is_err() {
            shifted_refusal = Some(row);
        }
    }
    let indexed_row = indexed_refusal.expect("wide channel must reach its inline bound");
    let shifted_row = shifted_refusal.expect("shifted channel must reach its inline bound");
    assert_eq!(indexed.try_values().unwrap(), [indexed_row as f64, 1.0]);
    assert_eq!(shifted.state_sums().map(|sum| sum.value()), [shifted_row as f64, 1.0]);
    assert_eq!(budget.report().live_bytes, 0);
    account.set_cap(1 << 20);
    indexed.try_step_values(indexed_row, values).unwrap();
    shifted.try_step(false, true, 0..=shifted_row, None, term(shifted_row), term).unwrap();
    assert_eq!(indexed.try_values().unwrap(), [(indexed_row + 1) as f64, 1.0]);
    assert_eq!(shifted.state_sums().map(|sum| sum.value()), [(shifted_row + 1) as f64, 1.0]);
    drop((indexed, shifted));
    assert_eq!(budget.report().live_bytes, 0);
}

#[test]
fn peak_rebuild_refusal_preserves_the_old_deque_and_can_retry() {
    use volas_numeric::window::PeakWindow;
    use volas_numeric::SpillDeque;

    let old_bytes = SpillDeque::<(usize, f64)>::capacity_bytes(1) as u128;
    let (budget, account) = test_allowance(old_bytes);
    let mut peak = PeakWindow::with_budget(&budget);
    peak.try_advance(0, 5, 9.0).unwrap();
    assert_eq!(budget.report().live_bytes, old_bytes);
    assert_eq!(peak.try_rebuild(1, 5, |row| (6 - row) as f64), Err(SpillExhausted));
    assert_eq!(peak.peak(), 9.0);
    assert_eq!(budget.report().live_bytes, old_bytes);
    account.set_cap(4 * old_bytes);
    peak.try_rebuild(1, 5, |row| (6 - row) as f64).unwrap();
    assert_eq!(peak.peak(), 5.0);
    peak.try_advance(6, 5, 1.0).unwrap();
    assert_eq!(peak.peak(), 4.0);
    drop(peak);
    assert_eq!(budget.report().live_bytes, 0);
}
