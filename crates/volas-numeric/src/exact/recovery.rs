//! Heap-backed exact recovery and its live spill charge.

#[cfg(any(test, volas_test_work))]
use super::work;
use super::ExactExpansion;
use crate::partials::{Charge, try_box};
use crate::wide::Wide;
use crate::{SpillBudget, SpillExhausted};

/// A boxed recovery value and its charge, released after the value is freed.
#[doc(hidden)]
#[derive(Debug)]
pub struct RecoveryBox<'a, T> {
    value: Box<T>,
    _charge: Charge<'a>,
}

impl<'a, T> RecoveryBox<'a, T> {
    pub fn try_new(value: T, budget: &'a SpillBudget) -> Result<Self, SpillExhausted> {
        let charge = budget.hold(size_of::<T>() as u128)?;
        let value = try_box(value)?;
        Ok(Self { value, _charge: charge })
    }
}

impl<T> std::ops::Deref for RecoveryBox<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.value
    }
}

impl<T> std::ops::DerefMut for RecoveryBox<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.value
    }
}

impl<'a> ExactExpansion<'a> {
    /// Read a mean that could not be rounded from the carried sum.
    #[doc(hidden)]
    pub fn try_mean_of_unit_terms(
        rows: impl Iterator<Item = f64>,
        divisor: f64,
        budget: &'a SpillBudget,
    ) -> Result<f64, SpillExhausted> {
        let mut sum = Self::with_budget(budget);
        for value in rows {
            #[cfg(any(test, volas_test_work))]
            work::count_work(1);
            sum.try_add_wide_product(Wide::of(1.0), Wide::of(value))?;
        }
        sum.try_divided_by(Wide::of(divisor))
    }
}

#[test]
fn native_overflow_box_stays_charged_until_drop() {
    let probe = SpillBudget::new(u128::MAX);
    let mut measured = ExactExpansion::with_budget(&probe);
    measured.try_add(f64::MAX).unwrap();
    measured.try_add(f64::MAX).unwrap();
    let box_bytes = probe.live_bytes();
    assert!(box_bytes > 0);
    drop(measured);
    let (budget, account) = crate::partials::spill_account::allowance(box_bytes - 1);
    let mut sum = ExactExpansion::with_budget(&budget);
    sum.try_add(f64::MAX).unwrap();
    assert_eq!(sum.try_add(f64::MAX), Err(SpillExhausted));
    assert_eq!(
        sum.try_csum_words().unwrap().0.to_bits(),
        f64::MAX.to_bits()
    );
    assert_eq!(budget.live_bytes(), 0);

    account.set_cap(box_bytes);
    sum.try_add(f64::MAX).unwrap();
    assert_eq!(budget.live_bytes(), box_bytes);
    assert_eq!(budget.peak_bytes(), box_bytes);
    drop(sum);
    assert_eq!(budget.live_bytes(), 0);
}
