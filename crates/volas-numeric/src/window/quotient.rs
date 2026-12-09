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

enum Row {
    Missing,
    Finite(LimbRational),
    Special(f64),
}

impl Row {
    fn try_new(term: Option<QuotientSum>, budget: &SpillBudget) -> Result<Self, SpillExhausted> {
        let Some(term) = term else { return Ok(Self::Missing); };
        if let Some(value) = term.special() {
            return Ok(Self::Special(value));
        }
        Ok(Self::Finite(term.try_into_limb_rational(budget)?))
    }

    fn finite(&self) -> Option<&LimbRational> {
        if let Self::Finite(value) = self { Some(value) } else { None }
    }

    fn try_copy(&self, budget: &SpillBudget) -> Result<Self, SpillExhausted> {
        Ok(match self {
            Self::Missing => Self::Missing,
            Self::Finite(value) => Self::Finite(value.try_clone_in(budget)?),
            Self::Special(value) => Self::Special(*value),
        })
    }

    fn special_index(&self) -> Option<usize> {
        match self {
            Self::Special(value) if value.is_nan() => Some(0),
            Self::Special(value) => Some(if value.is_sign_negative() { 1 } else { 2 }),
            _ => None,
        }
    }
}

/// A fixed window of exact quotient sums. The weighted form gives the
/// oldest row weight one and adds one per following row.
pub struct SlidingQuotientSum<const WEIGHTED: bool> {
    window: usize,
    next: Option<usize>,
    rows: VecDeque<Row>,
    totals: LimbTotals,
    factors: Vec<Factor>,
    limb_bytes: u128,
    missing: usize,
    // NaN, negative infinity, positive infinity. Positive weights do not
    // change which special a row contributes as its position changes.
    specials: [usize; 3],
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
            specials: [0; 3],
        }
    }

    fn storage_bytes(slots: usize) -> u128 {
        limbs::storage::<Row>(slots)
    }

    #[doc(hidden)]
    pub fn resident_bytes(&self) -> u128 {
        self.limb_bytes + self.totals.bytes() + Self::storage_bytes(self.rows.capacity())
            + limbs::storage::<Factor>(self.factors.capacity())
    }

    /// Advance to `row` under the caller’s budget, holding the previous endpoint
    /// live until the new row, exact limbs, and table growth succeed.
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
            return self.push(row, capacity, budget, || Row::try_new(at(row)?, budget));
        }

        let _old = budget.hold(self.resident_bytes())?;
        let mut replacement = Self::new(self.window);
        let overlap = self.next.filter(|next| (start..end).contains(next));
        for i in start..end {
            replacement.push(i, end - start, budget, || {
                if let Some(next) = overlap.filter(|&next| i < next) {
                    let first = next - self.rows.len();
                    self.rows[i - first].try_copy(budget)
                } else {
                    Row::try_new(at(i)?, budget)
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
        incoming: impl FnOnce() -> Result<Row, SpillExhausted>,
    ) -> Result<(), SpillExhausted> {
        let _old = budget.hold(self.resident_bytes())?;
        let mut new_table = if capacity > self.rows.capacity() {
            Some(limbs::Buffer::new(budget, capacity)?)
        } else {
            None
        };
        charge(1);
        let incoming = incoming()?;
        let added_bytes = incoming.finite().map_or(0, LimbRational::bytes);
        let _incoming = budget.hold(added_bytes)?;
        let full = self.rows.len() == self.window;
        let outgoing = if full { self.rows.front().and_then(Row::finite) } else { None };
        let old_factor = outgoing.and_then(LimbRational::factor);
        let new_factor = incoming.finite().and_then(LimbRational::factor);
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
            (incoming.finite().filter(|row| row.factor().is_some()), add_factor),
            weight, WEIGHTED && full,
        )?;

        if full {
            let outgoing = self.rows.pop_front().expect("full quotient window");
            self.missing -= usize::from(matches!(outgoing, Row::Missing));
            if let Some(kind) = outgoing.special_index() {
                self.specials[kind] -= 1;
            }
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
        self.missing += usize::from(matches!(incoming, Row::Missing));
        if let Some(kind) = incoming.special_index() {
            self.specials[kind] += 1;
        }
        self.rows.push_back(incoming);
        self.totals = totals;
        self.next = Some(row + 1);
        Ok(())
    }

    /// Divide by an exact finite binary sum and round once. Missing rows
    /// give no result. The row table and exact totals stay live under the budget.
    pub fn try_divided_by_in(&self, divisor: &WideSum, budget: &SpillBudget) -> Result<Option<f64>, SpillExhausted> {
        if self.missing != 0 {
            return Ok(None);
        }
        let [nan, negative_inf, positive_inf] = self.specials;
        if nan != 0 || negative_inf != 0 && positive_inf != 0 {
            return Ok(Some(f64::NAN));
        }
        if negative_inf != 0 || positive_inf != 0 {
            let special = if negative_inf != 0 { f64::NEG_INFINITY } else { f64::INFINITY };
            return Ok(Some(special / divisor.sign_f64()));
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

    #[test]
    fn special_quotient_rows_leave_the_window_without_poisoning_finite_totals() {
        let mut sum = SlidingQuotientSum::<true>::new(2);
        let budget = SpillBudget::new(1 << 20);
        let rows = [f64::INFINITY, f64::NEG_INFINITY, 2.0, 1.0];
        let at = |row: usize| {
            let mut term = QuotientSum::default();
            term.try_add_weighted_ratio_in(Wide::of(rows[row]), Wide::of(1.0), Wide::of(1.0), &budget)?;
            Ok(Some(term))
        };
        let divisor = WideSum::of(1.0);
        sum.try_step_in(0, &budget, at).unwrap();
        assert_eq!(sum.try_divided_by_in(&divisor, &budget), Ok(Some(f64::INFINITY)));
        sum.try_step_in(1, &budget, at).unwrap();
        assert!(sum.try_divided_by_in(&divisor, &budget).unwrap().unwrap().is_nan());
        sum.try_step_in(2, &budget, at).unwrap();
        assert_eq!(sum.try_divided_by_in(&divisor, &budget), Ok(Some(f64::NEG_INFINITY)));
        sum.try_step_in(3, &budget, at).unwrap();
        assert_eq!(sum.try_divided_by_in(&divisor, &budget), Ok(Some(4.0)));
    }
}

#[cfg(test)]
#[test]
fn zero_divisor_retains_the_sign_of_an_exact_quotient_sum() {
    use crate::wide::Wide;
    let mut sum = SlidingQuotientSum::<false>::new(2);
    let rows = [-1.0, 1.0, -1.0, -1.0];
    let budget = SpillBudget::new(1 << 20);
    let at = |i: usize| {
        let mut term = QuotientSum::default();
        term.try_add_weighted_ratio_in(Wide::of(rows[i]), Wide::of(3.0), Wide::of(1.0), &budget)?;
        Ok(Some(term))
    };
    let zero = WideSum::default();
    sum.try_step_in(0, &budget, at).unwrap();
    assert_eq!(sum.try_divided_by_in(&zero, &budget), Ok(Some(f64::NEG_INFINITY)));
    sum.try_step_in(1, &budget, at).unwrap();
    assert!(sum.try_divided_by_in(&zero, &budget).unwrap().unwrap().is_nan());
}

#[cfg(test)]
#[test]
fn quotient_window_refuses_unadmitted_growth_before_visiting_rows() {
    let mut window = SlidingQuotientSum::<false>::new(16);
    let bytes = SlidingQuotientSum::<false>::storage_bytes(4);
    assert!(bytes > 0);
    let short = SpillBudget::new(bytes - 1);
    assert_eq!(window.try_step_in(3, &short, |_| {
        panic!("a refused growth must not read the source")
    }), Err(SpillExhausted));
    assert_eq!(window.next, None);
    assert_eq!(window.rows.capacity(), 0);
    let mut visited = 0;
    let budget = SpillBudget::new(bytes + 1024);
    window.try_step_in(3, &budget, |_| {
        visited += 1;
        Ok(None)
    }).unwrap();
    assert_eq!(SlidingQuotientSum::<false>::storage_bytes(window.rows.capacity()), bytes);
    assert_eq!(visited, 4);
    assert_eq!(window.next, Some(4));
}
