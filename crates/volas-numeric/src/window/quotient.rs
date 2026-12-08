//! Removable sums of rational row expressions.

use std::collections::VecDeque;

use num_bigint::BigUint;

use crate::quotient::{rational_ratio, wide_sum_to_dyadic, QuotientSum, RollingRationals};
use crate::wide::WideSum;
use crate::SpillExhausted;

use super::charge;

/// A fixed window of exact quotient sums. The weighted form gives the
/// oldest row weight one and adds one per following row.
pub struct SlidingQuotientSum<const WEIGHTED: bool> {
    window: usize,
    next: Option<usize>,
    rows: VecDeque<Option<crate::quotient::Rational>>,
    totals: RollingRationals<2>,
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
            totals: RollingRationals::default(),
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
        let slots = row.saturating_add(1).min(window);
        Self::storage_bytes(slots as u128)
    }

    /// Allowance for the old and new quotient row tables during a growth.
    /// The caller budgets the exact arithmetic and the row expressions in
    /// addition to this storage.
    pub fn row_storage(&self, row: usize) -> u128 {
        let need = row.saturating_add(1).min(self.window);
        let old = self.rows.capacity();
        let target = need.max(old.saturating_mul(2).min(self.window));
        let slots = if need > old { old as u128 + target as u128 } else { old as u128 };
        Self::storage_bytes(slots)
    }

    fn storage_bytes(slots: u128) -> u128 {
        slots * size_of::<Option<crate::quotient::Rational>>() as u128
    }

    /// Admit a row-table growth before reading any new row or evicting old
    /// terms. If the requested storage is refused, the state is unchanged.
    pub fn try_step(
        &mut self,
        row: usize,
        admit_rows: impl FnOnce(u128) -> Result<(), SpillExhausted>,
        mut at: impl FnMut(usize) -> Option<QuotientSum>,
    ) -> Result<(), SpillExhausted> {
        let end = row.checked_add(1).ok_or(SpillExhausted)?;
        let start = end.saturating_sub(self.window);
        let needed = end - start;
        let old = self.rows.capacity();
        admit_rows(self.row_storage(row))?;
        if needed > old {
            let target = needed.max(old.saturating_mul(2).min(self.window));
            self.rows.try_reserve_exact(target - self.rows.len()).map_err(|_| SpillExhausted)?;
        }
        let from = match self.next {
            Some(next) if (start..=end).contains(&next) => next,
            _ => {
                self.rows.clear();
                self.totals = RollingRationals::default();
                self.missing = 0;
                start
            }
        };
        for j in from..=row {
            self.push(at(j));
        }
        self.next = Some(end);
        Ok(())
    }

    fn push(&mut self, row: Option<QuotientSum>) {
        charge(1);
        if self.rows.len() == self.window {
            if WEIGHTED {
                self.totals.subtract_channel(1, 0);
            }
            if let Some(old) = self.rows.pop_front().unwrap() {
                self.totals.remove(&old, [1, 0]);
            } else {
                self.missing -= 1;
            }
        }
        let row = row.map(QuotientSum::into_rational);
        if let Some(row) = &row {
            let weight = if WEIGHTED {
                self.rows.len() as i64 + 1
            } else {
                0
            };
            self.totals.add(row, [1, weight]);
        } else {
            self.missing += 1;
        }
        self.rows.push_back(row);
    }

    /// Divide by an exact finite binary sum and round once. A window holding
    /// missing data has no result. A zero divisor follows IEEE semantics.
    pub fn divided_by(&self, divisor: &WideSum) -> Option<f64> {
        if self.missing != 0 {
            return None;
        }
        let (div, exp) = wide_sum_to_dyadic(divisor);
        Some(rational_ratio(
            self.totals.value(usize::from(WEIGHTED)),
            (div, BigUint::from(1u64), exp),
        ))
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
        for i in [2usize, 3, 4, 7] {
            sum.step(i, |j| {
                rows[j].map(|(num, den)| {
                    let mut q = QuotientSum::default();
                    q.add_weighted_ratio(Wide::of(num), Wide::of(den), Wide::of(1.0));
                    q
                })
            });
            for divisor in [Wide::of(0.0), Wide::of(1.0), Wide::of(-3.0)] {
                let got = sum
                    .divided_by(&WideSum::from_wide(divisor))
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
