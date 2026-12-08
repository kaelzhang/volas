//! Removable sums of rational row expressions.

use std::collections::VecDeque;

use crate::quotient::{LimbRational, LimbTotals, QuotientSum, limbs};
use crate::wide::WideSum;
use crate::{SpillBudget, SpillExhausted};

use super::charge;

struct Factor {
    words: Vec<u64>,
    count: usize,
}

/// A fixed window of exact quotient sums. The weighted form gives the
/// oldest row weight one and adds one per following row.
pub struct SlidingQuotientSum<const WEIGHTED: bool> {
    window: usize,
    next: Option<usize>,
    rows: VecDeque<Option<LimbRational>>,
    totals: LimbTotals,
    factors: Vec<Factor>,
    limb_bytes: u128,
    missing: usize,
}

impl<const WEIGHTED: bool> SlidingQuotientSum<WEIGHTED> {
    /// Create an empty window of positive length.
    pub fn new(window: usize) -> Self {
        assert!(window > 0);
        Self {
            window,
            next: None,
            rows: VecDeque::new(),
            totals: LimbTotals::default(),
            factors: Vec::new(),
            limb_bytes: 0,
            missing: 0,
        }
    }

    /// Advance to `row`. Each visited row contributes one exact expression
    /// or is marked missing. A disjoint window retires the entire old state.
    pub fn step(&mut self, row: usize, at: impl FnMut(usize) -> Option<QuotientSum>) {
        self.try_step(row, |_| Ok(()), at).expect("cannot grow quotient window");
    }

    /// The row table required to process `row` from an empty window.
    pub fn empty_row_storage(window: usize, row: usize) -> u128 {
        Self::storage_bytes(row.saturating_add(1).min(window))
    }

    /// Allowance for the old and new quotient row tables during a growth.
    pub fn row_storage(&self, row: usize) -> u128 {
        let need = row.saturating_add(1).min(self.window);
        let old = self.rows.capacity();
        let target = need.max(old.saturating_mul(2).min(self.window));
        let replacement = if self.next == Some(row) && need > old {
            target
        } else if self.next != Some(row) && self.next != row.checked_add(1) {
            need
        } else {
            0
        };
        Self::storage_bytes(old) + Self::storage_bytes(replacement)
    }

    fn storage_bytes(slots: usize) -> u128 {
        limbs::storage::<Option<LimbRational>>(slots)
    }

    #[doc(hidden)]
    pub fn resident_bytes(&self) -> u128 {
        self.limb_bytes + self.totals.bytes() + Self::storage_bytes(self.rows.capacity())
            + limbs::storage::<Factor>(self.factors.capacity())
    }

    /// Admit a row-table growth before reading any new row or evicting old
    /// terms. If the requested storage is refused, the state is unchanged.
    pub fn try_step(
        &mut self,
        row: usize,
        admit_rows: impl FnOnce(u128) -> Result<(), SpillExhausted>,
        mut at: impl FnMut(usize) -> Option<QuotientSum>,
    ) -> Result<(), SpillExhausted> {
        admit_rows(self.row_storage(row))?;
        self.try_step_in(row, &SpillBudget::new(u128::MAX), |i| Ok(at(i)))
    }

    /// Stage new limbs and table growth while the previous endpoint is live.
    #[doc(hidden)]
    pub fn try_step_in(
        &mut self, row: usize, budget: &SpillBudget,
        mut at: impl FnMut(usize) -> Result<Option<QuotientSum>, SpillExhausted>,
    ) -> Result<(), SpillExhausted> {
        let end = row.checked_add(1).ok_or(SpillExhausted)?;
        let start = end.saturating_sub(self.window);
        if self.next == Some(end) {
            return Ok(());
        }
        if self.next == Some(row) {
            let old = self.rows.capacity();
            let needed = end - start;
            let capacity = if needed > old { needed.max(old.saturating_mul(2).min(self.window)) } else { old };
            return self.push(row, capacity, budget, || {
                at(row)?.map(|term| term.try_into_limb_rational(budget)).transpose()
            });
        }

        let _old = budget.hold(self.resident_bytes())?;
        let mut replacement = Self::new(self.window);
        let overlap = self.next.filter(|next| (start..end).contains(next));
        for i in start..end {
            replacement.push(i, end - start, budget, || {
                if let Some(next) = overlap.filter(|&next| i < next) {
                    let first = next - self.rows.len();
                    self.rows[i - first].as_ref().map(|old| old.try_clone_in(budget)).transpose()
                } else {
                    at(i)?.map(|term| term.try_into_limb_rational(budget)).transpose()
                }
            })?;
        }
        *self = replacement;
        Ok(())
    }

    fn find_factor(&self, words: &[u64]) -> Result<usize, usize> {
        self.factors.binary_search_by(|factor| limbs::cmp(&factor.words, words))
    }

    fn push(
        &mut self, row: usize, capacity: usize, budget: &SpillBudget,
        incoming: impl FnOnce() -> Result<Option<LimbRational>, SpillExhausted>,
    ) -> Result<(), SpillExhausted> {
        let _old = budget.hold(self.resident_bytes())?;
        let mut new_table = if capacity > self.rows.capacity() {
            Some(limbs::Buffer::new(budget, capacity)?)
        } else {
            None
        };
        charge(1);
        let incoming = incoming()?;
        let added_bytes = incoming.as_ref().map_or(0, LimbRational::bytes);
        let _incoming = budget.hold(added_bytes)?;
        let full = self.rows.len() == self.window;
        let outgoing = if full { self.rows.front().and_then(Option::as_ref) } else { None };
        let old_factor = outgoing.and_then(LimbRational::factor);
        let new_factor = incoming.as_ref().and_then(LimbRational::factor);
        let same = old_factor == new_factor;
        let old_index = old_factor.filter(|_| !same).map(|words| self.find_factor(words).expect("retained factor"));
        let drop_factor = old_index.is_some_and(|index| self.factors[index].count == 1);
        let new_index = new_factor.filter(|_| !same).map(|words| self.find_factor(words));
        let add_factor = new_index.is_some_and(|position| position.is_err());
        let new_key = if add_factor { Some(limbs::copy(budget, new_factor.unwrap())?) } else { None };
        let factor_capacity = self.factors.capacity();
        let mut new_factors = if add_factor && !drop_factor && self.factors.len() == factor_capacity {
            let capacity = factor_capacity.checked_mul(2).ok_or(SpillExhausted)?.max(1);
            Some(limbs::Buffer::new(budget, capacity)?)
        } else {
            None
        };
        let removed_bytes = outgoing.map_or(0, LimbRational::bytes);
        let weight = if WEIGHTED { (self.rows.len() + 1).min(self.window) } else { 0 };
        let totals = self.totals.updated(
            budget, (outgoing.filter(|row| row.factor().is_some()), drop_factor),
            (incoming.as_ref().filter(|row| row.factor().is_some()), add_factor),
            weight, WEIGHTED && full,
        )?;

        if full && self.rows.pop_front().unwrap().is_none() {
            self.missing -= 1;
        }
        if let Some(table) = &mut new_table {
            for row in self.rows.drain(..) {
                table.push(row);
            }
        }
        if let Some(table) = new_table {
            self.rows = table.into_vec().into();
        }
        if let Some(table) = &mut new_factors {
            for factor in self.factors.drain(..) {
                table.push(factor);
            }
        }
        if let Some(table) = new_factors {
            self.factors = table.into_vec();
        }
        self.limb_bytes = self.limb_bytes + added_bytes - removed_bytes;
        if let Some(index) = old_index {
            if drop_factor {
                let factor = self.factors.remove(index);
                self.limb_bytes -= limbs::storage::<u64>(factor.words.capacity());
            } else {
                self.factors[index].count -= 1;
            }
        }
        if let Some(words) = new_factor.filter(|_| !same) {
            match self.find_factor(words) {
                Ok(index) => self.factors[index].count += 1,
                Err(index) => {
                    let words = new_key.expect("admitted factor storage").into_vec();
                    self.limb_bytes += limbs::storage::<u64>(words.capacity());
                    self.factors.insert(index, Factor { words, count: 1 });
                }
            }
        }
        self.missing += usize::from(incoming.is_none());
        self.rows.push_back(incoming);
        self.totals = totals;
        self.next = Some(row + 1);
        Ok(())
    }

    /// Divide by an exact finite binary sum and round once. A window holding
    /// missing data has no result. A zero divisor follows IEEE semantics.
    pub fn divided_by(&self, divisor: &WideSum) -> Option<f64> {
        self.try_divided_by_in(divisor, &SpillBudget::new(u128::MAX))
            .expect("cannot allocate quotient projection")
    }

    /// Admit the projection with the row table and all exact totals live.
    #[doc(hidden)]
    pub fn try_divided_by_in(&self, divisor: &WideSum, budget: &SpillBudget) -> Result<Option<f64>, SpillExhausted> {
        if self.missing != 0 {
            return Ok(None);
        }
        let _old = budget.hold(self.resident_bytes())?;
        self.totals.divided_by(WEIGHTED, divisor, budget).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wide::Wide;

    fn check_quotient_window<const WEIGHTED: bool>() {
        // Distinct odd denominators enter, leave, and recur after the
        // missing term. The same row weights can be read independently.
        let rows = [
            Some((1.0, 3.0)),
            Some((-2.0, 5.0)),
            Some((7.0, 11.0)),
            None,
            Some((2.0, 3.0)),
            Some((1.0, 7.0)),
            Some((-1.0, 2.0)),
            Some((4.0, 9.0)),
        ];
        let mut sum = SlidingQuotientSum::<WEIGHTED>::new(3);
        let budget = SpillBudget::new(1 << 20);
        for i in [2usize, 3, 4, 7] {
            sum.try_step_in(i, &budget, |j| {
                rows[j].map(|(num, den)| {
                    let mut q = QuotientSum::default();
                    q.try_add_weighted_ratio_in(Wide::of(num), Wide::of(den), Wide::of(1.0), &budget)?;
                    Ok(q)
                }).transpose()
            }).unwrap();
            for divisor in [Wide::of(0.0), Wide::of(1.0), Wide::of(-3.0)] {
                let got = sum
                    .try_divided_by_in(&WideSum::from_wide(divisor), &budget).unwrap()
                    .map(f64::to_bits);
                let mut reference = QuotientSum::default();
                let complete = rows[i - 2..=i].iter().enumerate().all(|(j, row)| {
                    let Some((num, den)) = row else {
                        return false;
                    };
                    let weight = if WEIGHTED { (j + 1) as f64 } else { 1.0 };
                    reference.add_weighted_ratio(Wide::of(*num), Wide::of(*den), Wide::of(weight));
                    true
                });
                assert_eq!(
                    got,
                    complete.then(|| reference.divided_by(divisor).to_bits())
                );
            }
        }
    }

    #[test]
    fn quotient_slides_match_exact_weighted_and_unweighted_reads() {
        check_quotient_window::<false>();
        check_quotient_window::<true>();
    }
}

#[cfg(test)]
#[test]
fn zero_divisor_retains_the_sign_of_an_exact_quotient_sum() {
    use crate::wide::Wide;
    let mut sum = SlidingQuotientSum::<false>::new(2);
    let rows = [-1.0, 1.0, -1.0, -1.0];
    let at = |i: usize| {
        let mut term = QuotientSum::default();
        term.add_weighted_ratio(Wide::of(rows[i]), Wide::of(3.0), Wide::of(1.0));
        Some(term)
    };
    let zero = WideSum::default();
    sum.step(0, at);
    assert_eq!(sum.divided_by(&zero), Some(f64::NEG_INFINITY));
    sum.step(1, at);
    assert!(sum.divided_by(&zero).unwrap().is_nan());
}

#[cfg(test)]
#[test]
fn quotient_window_refuses_unadmitted_growth_before_visiting_rows() {
    let mut window = SlidingQuotientSum::<false>::new(16);
    let bytes = window.row_storage(3);
    assert!(bytes > 0);
    assert_eq!(window.try_step(3, |needed| {
        assert_eq!(needed, bytes);
        Err(SpillExhausted)
    }, |_| panic!("a refused growth must not read the source")), Err(SpillExhausted));
    assert_eq!(window.next, None);
    assert_eq!(window.rows.capacity(), 0);
    let mut visited = 0;
    window.try_step(3, |needed| {
        assert_eq!(needed, bytes);
        Ok(())
    }, |_| {
        visited += 1;
        None
    }).unwrap();
    assert_eq!(visited, 4);
    assert_eq!(window.next, Some(4));
}
