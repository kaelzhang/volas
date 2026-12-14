use crate::exact::Csum;
use crate::wide::{Wide, WideExpansion, WideSum};
use crate::{SpillBudget, SpillExhausted};

use super::super::charge;
use super::super::shifted::NonFinite;

/// Removable exact expansions for a fixed number of channels. Re-read only the
/// entering and leaving rows, and keep a separate missing count per channel.
pub struct SlidingWideSums<'a, const K: usize> {
    window: usize,
    next: Option<usize>,
    budget: Option<&'a SpillBudget>,
    sums: [WideExpansion<'a>; K],
    missing: [usize; K],
    nonfinite: [NonFinite; K],
}

impl<'a, const K: usize> SlidingWideSums<'a, K> {
    /// Create a window with no retained rows under an optional spill budget.
    pub fn with_budget(window: usize, budget: Option<&'a SpillBudget>) -> Self {
        assert!(window > 0);
        Self {
            window,
            next: None,
            budget,
            sums: std::array::from_fn(|_| WideExpansion::with_budget(budget)),
            missing: [0; K],
            nonfinite: [NonFinite::default(); K],
        }
    }

    /// Create an unbudgeted window for test consumers.
    #[cfg(any(test, volas_test_work))]
    pub fn new(window: usize) -> Self {
        Self::with_budget(window, None)
    }

    fn try_advance(
        &mut self,
        row: usize,
        mut apply: impl FnMut(&mut Self, usize, bool) -> Result<(), SpillExhausted>,
    ) -> Result<(), SpillExhausted> {
        let start = (row + 1).saturating_sub(self.window);
        let next = match self.next {
            Some(next) if (start + 1..=row + 1).contains(&next) => next,
            _ => {
                let budget = self.budget;
                self.sums = std::array::from_fn(|_| WideExpansion::with_budget(budget));
                self.missing = [0; K];
                self.nonfinite = [NonFinite::default(); K];
                self.next = None;
                for i in start..=row {
                    apply(self, i, true)?;
                }
                row + 1
            }
        };
        for i in next..=row {
            if let Some(old) = i.checked_sub(self.window) {
                if let Err(err) = apply(self, old, false) {
                    self.next = None;
                    return Err(err);
                }
            }
            if let Err(err) = apply(self, i, true) {
                self.next = None;
                return Err(err);
            }
        }
        self.next = Some(row + 1);
        Ok(())
    }

    /// Read at most the intervening rows and their evictions under the spill budget.
    pub fn try_step(
        &mut self,
        row: usize,
        mut at: impl FnMut(usize) -> [Option<WideSum>; K],
    ) -> Result<(), SpillExhausted> {
        self.try_advance(row, |this, i, entering| this.try_update(at(i), entering))
    }

    /// Advance through float64 terms under the spill budget, tracking `±inf`
    /// via IEEE arithmetic and `NaN` as missing.
    pub fn try_step_values(
        &mut self,
        row: usize,
        at: impl Fn(usize) -> [f64; K],
    ) -> Result<(), SpillExhausted> {
        self.try_advance(row, |this, i, entering| this.try_update_values(at(i), entering))
    }

    fn try_update(&mut self, terms: [Option<WideSum>; K], entering: bool) -> Result<(), SpillExhausted> {
        charge(1);
        for (k, term) in terms.into_iter().enumerate() {
            if let Some(term) = term {
                self.sums[k].try_add_signed_sum(&term, if entering { 1.0 } else { -1.0 })?;
            } else if entering {
                self.missing[k] += 1;
            } else {
                self.missing[k] -= 1;
            }
        }
        Ok(())
    }

    fn try_update_values(&mut self, terms: [f64; K], entering: bool) -> Result<(), SpillExhausted> {
        charge(1);
        for (k, value) in terms.into_iter().enumerate() {
            if value.is_finite() {
                self.sums[k].try_add_bounded(Wide::of(if entering { value } else { -value }))?;
            } else if entering {
                self.nonfinite[k].add(value);
            } else {
                self.nonfinite[k].sub(value);
            }
        }
        Ok(())
    }

    /// The exact finite sum of one channel, absent while it holds missing or non-finite rows.
    pub fn sum(&self, channel: usize) -> Option<&WideExpansion<'a>> {
        (self.missing[channel] == 0 && !self.nonfinite[channel].any())
            .then_some(&self.sums[channel])
    }

    /// Round each complete channel once to float64 under the spill budget.
    pub fn try_values(&self) -> Result<[f64; K], SpillExhausted> {
        let mut out = [f64::NAN; K];
        for (k, slot) in out.iter_mut().enumerate() {
            if self.missing[k] != 0 {
                continue;
            }
            *slot = if self.nonfinite[k].any() {
                self.nonfinite[k].special()
            } else {
                self.sums[k].try_rounded_value()?
            };
        }
        Ok(out)
    }

    /// Canonical compensated words of complete finite channels under the spill budget.
    pub fn try_csum_states(&self) -> Result<[Csum; K], SpillExhausted> {
        let mut out = [Csum::default(); K];
        for (k, slot) in out.iter_mut().enumerate() {
            if self.missing[k] != 0 {
                *slot = Csum::from_parts(f64::NAN, 0.0, false);
            } else if self.nonfinite[k].any() {
                *slot = Csum::from_parts(self.nonfinite[k].special(), 0.0, false);
            } else {
                let (hi, lo, exact) = self.sums[k].try_csum_words()?;
                *slot = Csum::from_parts(hi, lo, exact);
            }
        }
        Ok(out)
    }
}
