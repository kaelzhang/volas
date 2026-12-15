//! Removable sums of rational row expressions.

use std::borrow::Borrow;
use std::collections::VecDeque;

use crate::quotient::{LimbRational, LimbTotals, QuotientSum, limbs};
#[cfg(test)]
use crate::wide::WideSum;
use crate::{SpillBudget, SpillExhausted};

use super::{charge, shifted::NonFinite};

enum Row {
    Missing,
    Finite(LimbRational),
    Special(f64),
}

impl Row {
    fn try_new(term: Option<QuotientSum<'_>>, budget: &SpillBudget) -> Result<Self, SpillExhausted> {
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

    fn special(&self) -> Option<f64> {
        if let Self::Special(value) = *self { Some(value) } else { None }
    }
}

/// A fixed window of exact quotient sums. The weighted form gives the
/// oldest row weight one and adds one per following row.
pub struct SlidingQuotientSum<const WEIGHTED: bool, B: Borrow<SpillBudget> = SpillBudget> {
    data: WindowData,
    budget: B,
}

struct WindowData {
    window: usize,
    next: Option<usize>,
    rows: VecDeque<Row>,
    totals: LimbTotals,
    factors: limbs::FactorTable,
    limb_bytes: u128,
    missing: usize,
    // Positive weights do not change which non-finite special a row contributes.
    specials: NonFinite,
}

impl<const WEIGHTED: bool, B: Borrow<SpillBudget>> Drop for SlidingQuotientSum<WEIGHTED, B> {
    fn drop(&mut self) {
        let bytes = self.data.resident_bytes();
        self.data = WindowData::new(self.data.window);
        self.budget.borrow().release(bytes);
    }
}

impl<const WEIGHTED: bool, B: Borrow<SpillBudget>> SlidingQuotientSum<WEIGHTED, B> {
    /// Create a window tied to one spill allowance for its entire lifetime.
    pub fn new(window: usize, budget: B) -> Self {
        assert!(window > 0);
        Self { data: WindowData::new(window), budget }
    }

    #[doc(hidden)]
    pub fn budget(&self) -> &SpillBudget { self.budget.borrow() }

    #[doc(hidden)]
    pub fn resident_bytes(&self) -> u128 { self.data.resident_bytes() }

    /// Advance while the previous endpoint remains funded.
    pub fn try_step_in(
        &mut self, row: usize,
        mut at: impl for<'a> FnMut(usize, &'a SpillBudget) -> Result<Option<QuotientSum<'a>>, SpillExhausted>,
    ) -> Result<(), SpillExhausted> {
        let budget = self.budget.borrow();
        let data = &mut self.data;
        let end = row.checked_add(1).ok_or(SpillExhausted)?;
        let start = end.saturating_sub(data.window);
        if data.next == Some(end) {
            return Ok(());
        }
        if data.next == Some(row) {
            let old = data.rows.capacity();
            let needed = end - start;
            let capacity = if needed > old { needed.max(old.saturating_mul(2).min(data.window)) } else { old };
            return data.push::<WEIGHTED>(row, capacity, budget, || Row::try_new(at(row, budget)?, budget));
        }

        let mut replacement = SlidingQuotientSum::<WEIGHTED, _>::new(data.window, budget);
        let overlap = data.next.filter(|next| (start..end).contains(next));
        for i in start..end {
            replacement.data.push::<WEIGHTED>(i, end - start, budget, || {
                if let Some(next) = overlap.filter(|&next| i < next) {
                    let first = next - data.rows.len();
                    data.rows[i - first].try_copy(budget)
                } else {
                    Row::try_new(at(i, budget)?, budget)
                }
            })?;
        }
        std::mem::swap(data, &mut replacement.data);
        Ok(())
    }

    /// Divide by an exact binary sum and round once. Missing rows give no result.
    pub fn try_divided_by_in(&self, divisor: impl AsRef<[crate::Wide]>) -> Result<Option<f64>, SpillExhausted> {
        if self.data.missing != 0 {
            return Ok(None);
        }
        let divisor = divisor.as_ref();
        if self.data.specials.any() {
            let special = self.data.specials.special();
            return Ok(Some(if special.is_nan() { f64::NAN } else { special / crate::wide::expansion_sign(divisor) }));
        }
        self.data.totals.divided_by(WEIGHTED, divisor, self.budget()).map(Some)
    }
}

impl WindowData {
    fn new(window: usize) -> Self {
        Self {
            window,
            next: None,
            rows: VecDeque::new(),
            totals: LimbTotals::default(),
            factors: limbs::FactorTable::default(),
            limb_bytes: 0,
            missing: 0,
            specials: NonFinite::default(),
        }
    }

    fn storage_bytes(slots: usize) -> u128 {
        limbs::storage::<Row>(slots)
    }

    #[doc(hidden)]
    pub fn resident_bytes(&self) -> u128 {
        self.limb_bytes + self.totals.bytes() + Self::storage_bytes(self.rows.capacity())
            + self.factors.bytes()
    }

    fn push<const WEIGHTED: bool>(
        &mut self, row: usize, capacity: usize, budget: &SpillBudget,
        incoming: impl FnOnce() -> Result<Row, SpillExhausted>,
    ) -> Result<(), SpillExhausted> {
        let new_table = if capacity > self.rows.capacity() {
            Some(limbs::Buffer::new(budget, capacity)?)
        } else {
            None
        };
        charge(1);
        let incoming = incoming()?;
        let added_bytes = incoming.finite().map_or(0, LimbRational::bytes);
        let incoming_charge = budget.hold(added_bytes)?;
        let full = self.rows.len() == self.window;
        let outgoing = if full { self.rows.front().and_then(Row::finite) } else { None };
        let old_factor = outgoing.and_then(LimbRational::factor);
        let new_factor = incoming.finite().and_then(LimbRational::factor);
        let factor_plan = self.factors.plan_replace(budget, old_factor, new_factor)?;
        let removed_bytes = outgoing.map_or(0, LimbRational::bytes);
        let weight = if WEIGHTED { (self.rows.len() + 1).min(self.window) } else { 0 };
        let totals = self.totals.updated(
            budget, (outgoing.filter(|row| row.factor().is_some()), factor_plan.drop_factor()),
            (incoming.finite().filter(|row| row.factor().is_some()), factor_plan.add_factor()),
            weight, WEIGHTED && full,
        )?;

        let totals_charge = budget.hold(totals.bytes())?;
        let new_table = new_table.map(limbs::Buffer::into_vec);
        let table_charge = new_table.as_ref().map(|table| budget.hold(Self::storage_bytes(table.capacity()))).transpose()?;
        let mut released = removed_bytes + self.totals.bytes();
        if full {
            let outgoing = self.rows.pop_front().expect("full quotient window");
            self.missing -= usize::from(matches!(outgoing, Row::Missing));
            if let Some(special) = outgoing.special() {
                self.specials.sub(special);
            }
        }
        if let Some(mut table) = new_table {
            released += Self::storage_bytes(self.rows.capacity());
            table.extend(self.rows.drain(..));
            self.rows = table.into();
        }
        self.limb_bytes = self.limb_bytes + added_bytes - removed_bytes;
        let (_, factor_released) = self.factors.commit(factor_plan, new_factor, true);
        released += factor_released;
        self.missing += usize::from(matches!(incoming, Row::Missing));
        if let Some(special) = incoming.special() {
            self.specials.add(special);
        }
        self.rows.push_back(incoming);
        self.totals = totals;
        self.next = Some(row + 1);
        std::mem::forget((totals_charge, table_charge, incoming_charge));
        budget.release(released);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wide::Wide;

    pub(super) fn ratio(num: f64, den: f64, budget: &SpillBudget) -> Result<Option<QuotientSum<'_>>, SpillExhausted> {
        let mut term = QuotientSum::default();
        term.try_add_weighted_ratio_in(Wide::of(num), Wide::of(den), Wide::of(1.0), budget)?;
        Ok(Some(term))
    }

    fn check_quotient_window<const WEIGHTED: bool>() {
        let spill = SpillBudget::new(1 << 20);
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
        let budget = SpillBudget::new(1 << 20);
        let mut sum = SlidingQuotientSum::<WEIGHTED, _>::new(3, &budget);
        for i in [2usize, 3, 4, 7] {
            sum.try_step_in(i, |j, budget| {
                rows[j].map(|(num, den)| {
                    let mut q = QuotientSum::default();
                    q.try_add_weighted_ratio_in(Wide::of(num), Wide::of(den), Wide::of(1.0), budget)?;
                    Ok(q)
                }).transpose()
            }).unwrap();
            for divisor in [Wide::of(0.0), Wide::of(1.0), Wide::of(-3.0)] {
                let got = sum
                    .try_divided_by_in(WideSum::from_wide(divisor)).unwrap()
                    .map(f64::to_bits);
                let mut reference = QuotientSum::default();
                let complete = rows[i - 2..=i].iter().enumerate().all(|(j, row)| {
                    let Some((num, den)) = row else {
                        return false;
                    };
                    let weight = if WEIGHTED { (j + 1) as f64 } else { 1.0 };
                    reference.try_add_weighted_ratio_in(Wide::of(*num), Wide::of(*den), Wide::of(weight), &budget).unwrap();
                    true
                });
                assert_eq!(
                    got,
                    complete.then(|| reference.divided_by(divisor, &spill).unwrap().to_bits())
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
        let budget = SpillBudget::new(1 << 20);
        let mut sum = SlidingQuotientSum::<true, _>::new(2, &budget);
        let rows = [f64::INFINITY, f64::NEG_INFINITY, 2.0, 1.0];
        let divisor = WideSum::of(1.0);
        sum.try_step_in(0, |i, budget| tests::ratio(rows[i], 1.0, budget)).unwrap();
        assert_eq!(sum.try_divided_by_in(&divisor), Ok(Some(f64::INFINITY)));
        sum.try_step_in(1, |i, budget| tests::ratio(rows[i], 1.0, budget)).unwrap();
        assert!(sum.try_divided_by_in(&divisor).unwrap().unwrap().is_nan());
        sum.try_step_in(2, |i, budget| tests::ratio(rows[i], 1.0, budget)).unwrap();
        assert_eq!(sum.try_divided_by_in(&divisor), Ok(Some(f64::NEG_INFINITY)));
        sum.try_step_in(3, |i, budget| ratio(rows[i], 1.0, budget)).unwrap();
        assert_eq!(sum.try_divided_by_in(&divisor), Ok(Some(4.0)));
    }
}

#[cfg(test)]
#[test]
fn zero_divisor_retains_the_sign_of_an_exact_quotient_sum() {
    let rows = [-1.0, 1.0, -1.0, -1.0];
    let budget = SpillBudget::new(1 << 20);
    let mut sum = SlidingQuotientSum::<false, _>::new(2, &budget);
    let zero = WideSum::default();
    sum.try_step_in(0, |i, budget| tests::ratio(rows[i], 3.0, budget)).unwrap();
    assert_eq!(sum.try_divided_by_in(&zero), Ok(Some(f64::NEG_INFINITY)));
    sum.try_step_in(1, |i, budget| tests::ratio(rows[i], 3.0, budget)).unwrap();
    assert!(sum.try_divided_by_in(&zero).unwrap().unwrap().is_nan());
}

#[cfg(test)]
#[test]
fn quotient_window_refuses_unadmitted_growth_before_visiting_rows() {
    let bytes = WindowData::storage_bytes(4);
    assert!(bytes > 0);
    let budget = SpillBudget::new(bytes - 1);
    let mut window = SlidingQuotientSum::<false, _>::new(16, &budget);
    assert_eq!(window.try_step_in(3, |_, _| {
        panic!("a refused growth must not read the source")
    }), Err(SpillExhausted));
    assert_eq!(window.data.next, None);
    assert_eq!(window.data.rows.capacity(), 0);
    let mut visited = 0;
    budget.set_limit(bytes + 1024).unwrap();
    window.try_step_in(3, |_, _| {
        visited += 1;
        Ok(None)
    }).unwrap();
    assert_eq!(WindowData::storage_bytes(window.data.rows.capacity()), bytes);
    assert_eq!(visited, 4);
    assert_eq!(window.data.next, Some(4));
}

#[cfg(test)]
#[test]
fn sliding_quotient_sum_preserves_ieee_non_finite_divisors() {
    use crate::wide::Wide;
    let budget = SpillBudget::new(1 << 20);
    for special in [f64::INFINITY, f64::NEG_INFINITY] {
        let mut sum = SlidingQuotientSum::<false, _>::new(1, &budget);
        sum.try_step_in(0, |_, budget| {
            let mut term = QuotientSum::default();
            term.try_add_wide_in(Wide::of(special), budget)?;
            Ok(Some(term))
        }).unwrap();
        for divisor in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                sum.try_divided_by_in(WideSum::of(divisor)).unwrap().unwrap().is_nan()
            );
        }
        assert_eq!(
            sum.try_divided_by_in(WideSum::of(-2.0)),
            Ok(Some(-special))
        );
        assert_eq!(
            sum.try_divided_by_in(WideSum::default()),
            Ok(Some(special))
        );
    }

    let mut finite = SlidingQuotientSum::<false, _>::new(1, &budget);
    finite.try_step_in(0, |_, budget| {
        let mut term = QuotientSum::default();
        term.try_add_weighted_ratio_in(Wide::of(1.0), Wide::of(3.0), Wide::of(1.0), budget)?;
        Ok(Some(term))
    }).unwrap();
    assert!(finite.try_divided_by_in(WideSum::of(f64::NAN)).unwrap().unwrap().is_nan());
    assert_eq!(
        finite.try_divided_by_in(WideSum::of(f64::INFINITY)).unwrap().unwrap().to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        finite.try_divided_by_in(WideSum::of(f64::NEG_INFINITY)).unwrap().unwrap().to_bits(),
        (-0.0_f64).to_bits()
    );
}
