use std::collections::VecDeque;
use std::mem::size_of;

use crate::partials::BudgetRef;
use crate::{SpillBudget, SpillExhausted};

use super::charge;

struct BudgetedDeque<'a, T> {
    deque: VecDeque<T>,
    budget: Option<BudgetRef<'a>>,
    charged: u128,
}

impl<'a, T> BudgetedDeque<'a, T> {
    fn new(budget: Option<BudgetRef<'a>>) -> Self {
        Self { deque: VecDeque::new(), budget, charged: 0 }
    }

    fn clear(&mut self) {
        self.deque.clear();
    }

    #[inline]
    fn front(&self) -> Option<&T> {
        self.deque.front()
    }

    #[inline]
    fn back(&self) -> Option<&T> {
        self.deque.back()
    }

    #[inline]
    fn pop_front(&mut self) -> Option<T> {
        self.deque.pop_front()
    }

    #[inline]
    fn pop_back(&mut self) -> Option<T> {
        self.deque.pop_back()
    }

    #[inline]
    fn try_push_back(&mut self, value: T) -> Result<(), SpillExhausted> {
        if self.deque.len() == self.deque.capacity() {
            self.grow()?;
        }
        self.deque.push_back(value);
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self) -> Result<(), SpillExhausted> {
        let next_cap = self.deque.capacity().checked_mul(2).ok_or(SpillExhausted)?.max(4);
        let next_bytes = next_cap as u128 * size_of::<T>() as u128;
        let guard = self.budget.as_deref().map(|b| b.hold(next_bytes)).transpose()?;
        let mut grown = VecDeque::new();
        grown.try_reserve_exact(next_cap).map_err(|_| SpillExhausted)?;
        let actual_bytes = grown.capacity() as u128 * size_of::<T>() as u128;
        let extra = actual_bytes.saturating_sub(next_bytes);
        let extra_guard = if extra > 0 {
            self.budget.as_deref().map(|b| b.hold(extra)).transpose()?
        } else {
            None
        };
        grown.extend(self.deque.drain(..));
        let old = std::mem::replace(&mut self.deque, grown);
        drop(old);
        std::mem::forget(guard);
        std::mem::forget(extra_guard);
        if let Some(budget) = self.budget.as_deref() {
            let old_charged = self.charged;
            self.charged = actual_bytes;
            budget.release(old_charged);
        }
        Ok(())
    }
}

impl<T> Drop for BudgetedDeque<'_, T> {
    fn drop(&mut self) {
        self.deque = VecDeque::new();
        if let Some(budget) = self.budget.as_deref() {
            budget.release(self.charged);
            self.charged = 0;
        }
    }
}

/// Monotone maximum of the current finite window.
pub struct PeakWindow<'a> {
    deque: BudgetedDeque<'a, (usize, f64)>,
}

impl Default for PeakWindow<'_> {
    fn default() -> Self {
        Self::with_budget(None)
    }
}

impl<'a> PeakWindow<'a> {
    pub fn with_budget(budget: Option<&'a SpillBudget>) -> Self {
        Self { deque: BudgetedDeque::new(budget.map(BudgetRef::Borrowed)) }
    }

    pub fn try_rebuild(
        &mut self,
        start: usize,
        end_inclusive: usize,
        sq: impl Fn(usize) -> f64,
    ) -> Result<(), SpillExhausted> {
        self.deque.clear();
        charge(end_inclusive + 1 - start);
        for j in start..=end_inclusive {
            self.try_push(j, sq(j))?;
        }
        Ok(())
    }

    #[inline]
    pub fn try_advance(&mut self, j: usize, period: usize, sq: f64) -> Result<(), SpillExhausted> {
        let start = (j + 1).saturating_sub(period);
        while self.deque.front().is_some_and(|&(idx, _)| idx < start) {
            self.deque.pop_front();
        }
        self.try_push(j, sq)
    }

    #[inline]
    fn try_push(&mut self, j: usize, sq: f64) -> Result<(), SpillExhausted> {
        let sq = if sq.is_nan() { f64::INFINITY } else { sq };
        while self.deque.back().is_some_and(|&(_, back)| back <= sq) {
            self.deque.pop_back();
        }
        self.deque.try_push_back((j, sq))
    }

    #[inline]
    pub fn peak(&self) -> f64 {
        self.deque.front().map_or(0.0, |&(_, v)| v)
    }
}

