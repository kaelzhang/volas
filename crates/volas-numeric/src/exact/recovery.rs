//! Heap-backed exact recovery and its live spill charge.

#[cfg(any(test, volas_test_work))]
use super::work;
use super::{Exact, ExactExpansion};
use crate::partials::{BudgetRef, ordinary, try_box};
use crate::wide::Wide;
use crate::{SpillBudget, SpillExhausted};

/// A boxed recovery value and its charge, released after the value is freed.
#[doc(hidden)]
#[derive(Debug)]
pub struct RecoveryBox<'a, T> {
    value: Option<Box<T>>,
    budget: Option<BudgetRef<'a>>,
}

impl<'a, T> RecoveryBox<'a, T> {
    pub fn try_new(value: T, budget: Option<&'a SpillBudget>) -> Result<Self, SpillExhausted> {
        Self::try_new_ref(value, budget.map(BudgetRef::Borrowed))
    }

    pub(crate) fn try_new_ref(value: T, budget: Option<BudgetRef<'a>>) -> Result<Self, SpillExhausted> {
        let charge = budget
            .as_deref()
            .map(|budget| budget.hold(size_of::<T>() as u128))
            .transpose()?;
        let value = try_box(value)?;
        // Transfer the charge to the new owner.
        std::mem::forget(charge);
        Ok(Self {
            value: Some(value),
            budget,
        })
    }
}

impl<T> Drop for RecoveryBox<'_, T> {
    fn drop(&mut self) {
        drop(self.value.take());
        if let Some(budget) = self.budget.as_deref() {
            budget.release(size_of::<T>() as u128);
        }
    }
}

impl<T> std::ops::Deref for RecoveryBox<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.value.as_deref().expect("live recovery box")
    }
}

impl<T> std::ops::DerefMut for RecoveryBox<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        self.value.as_deref_mut().expect("live recovery box")
    }
}

impl Clone for Exact {
    fn clone(&self) -> Self {
        let wide = self
            .wide
            .as_deref()
            .map(|words| ordinary(RecoveryBox::try_new_ref(words.clone(), words.budget_ref())));
        Self {
            partials: self.partials.clone(),
            special: self.special,
            wide,
        }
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
        let mut sum = Self::with_budget(Some(budget));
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
    use crate::partials::Partials;

    let box_bytes = size_of::<Partials<'_, Wide>>() as u128;
    let budget = SpillBudget::new(box_bytes - 1);
    let mut sum = ExactExpansion::with_budget(Some(&budget));
    sum.try_add(f64::MAX).unwrap();
    assert_eq!(sum.try_add(f64::MAX), Err(SpillExhausted));
    assert_eq!(
        sum.try_csum_words().unwrap().0.to_bits(),
        f64::MAX.to_bits()
    );
    assert_eq!(budget.live_bytes(), 0);

    budget.set_limit(box_bytes).unwrap();
    sum.try_add(f64::MAX).unwrap();
    assert_eq!(budget.live_bytes(), box_bytes);
    assert_eq!(budget.peak_bytes(), box_bytes);
    drop(sum);
    assert_eq!(budget.live_bytes(), 0);
}
