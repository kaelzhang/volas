//! Removable sums of rational row expressions.

use std::borrow::Borrow;
use std::collections::VecDeque;

use crate::partials::{Charge, Charged};
use crate::quotient::{LimbRational, LimbTotals, QuotientSum, limbs};
#[cfg(test)]
use crate::wide::FixedWide;
use crate::{SpillBudget, SpillExhausted, SpillVec};

use super::shifted::NonFinite;

enum Row {
    Missing,
    Finite(LimbRational),
    Special(f64),
}

impl Row {
    fn try_new<'a>(
        term: Option<QuotientSum<'_>>,
        budget: &'a SpillBudget,
    ) -> Result<Charged<'a, Self>, SpillExhausted> {
        let Some(term) = term else { return Ok(Charged::zero(Self::Missing, budget)); };
        if let Some(value) = term.special() {
            return Ok(Charged::zero(Self::Special(value), budget));
        }
        let (rational, bytes) = term.try_into_limb_rational(budget)?.commit();
        Ok(Charged::new(Self::Finite(rational), Charge::from_charged(budget, bytes)))
    }

    fn finite(&self) -> Option<&LimbRational> {
        if let Self::Finite(value) = self { Some(value) } else { None }
    }

    fn try_copy<'a>(&self, budget: &'a SpillBudget) -> Result<Charged<'a, Self>, SpillExhausted> {
        Ok(match self {
            Self::Missing => Charged::zero(Self::Missing, budget),
            Self::Finite(value) => {
                let (rational, bytes) = value.try_clone_in(budget)?.commit();
                Charged::new(Self::Finite(rational), Charge::from_charged(budget, bytes))
            }
            Self::Special(value) => Charged::zero(Self::Special(*value), budget),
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

    /// Bytes currently charged by this window against its [`SpillBudget`].
    pub fn resident_bytes(&self) -> u128 {
        self.data.resident_bytes()
    }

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
        self.data.totals.divided_by(WEIGHTED, divisor, self.budget.borrow()).map(Some)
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

    fn resident_bytes(&self) -> u128 {
        self.limb_bytes + self.totals.bytes() + Self::storage_bytes(self.rows.capacity())
            + self.factors.bytes()
    }

    fn push<'a, const WEIGHTED: bool>(
        &mut self, row: usize, capacity: usize, budget: &'a SpillBudget,
        incoming: impl FnOnce() -> Result<Charged<'a, Row>, SpillExhausted>,
    ) -> Result<(), SpillExhausted> {
        let new_table = if capacity > self.rows.capacity() {
            Some(SpillVec::try_with_capacity(capacity, budget)?)
        } else {
            None
        };
        let incoming = incoming()?;
        let full = self.rows.len() == self.window;
        let outgoing = if full { self.rows.front().and_then(Row::finite) } else { None };
        let old_factor = outgoing.and_then(LimbRational::factor);
        let new_factor = incoming.as_ref().finite().and_then(LimbRational::factor);
        let factor_plan = self.factors.plan_replace(budget, old_factor, new_factor)?;
        let removed_bytes = outgoing.map_or(0, LimbRational::bytes);
        let weight = if WEIGHTED { (self.rows.len() + 1).min(self.window) } else { 0 };
        let totals = self.totals.updated(
            budget, (outgoing.filter(|row| row.factor().is_some()), factor_plan.drop_factor()),
            (incoming.as_ref().finite().filter(|row| row.factor().is_some()), factor_plan.add_factor()),
            weight, WEIGHTED && full,
        )?;

        let mut released = removed_bytes + self.totals.bytes();
        if full {
            let outgoing = self.rows.pop_front().expect("full quotient window");
            self.missing -= usize::from(matches!(outgoing, Row::Missing));
            if let Some(special) = outgoing.special() {
                self.specials.sub(special);
            }
        }
        if let Some(table) = new_table {
            let (mut table, _) = table.into_vec_charged();
            released += Self::storage_bytes(self.rows.capacity());
            table.extend(self.rows.drain(..));
            self.rows = table.into();
        }
        let (incoming, added_bytes) = incoming.commit();
        let (totals, _) = totals.commit();
        self.limb_bytes = self.limb_bytes + added_bytes - removed_bytes;
        let new_factor = incoming.finite().and_then(LimbRational::factor);
        let (_, factor_released) = self.factors.commit(factor_plan, new_factor);
        released += factor_released;
        self.missing += usize::from(matches!(incoming, Row::Missing));
        if let Some(special) = incoming.special() {
            self.specials.add(special);
        }
        self.rows.push_back(incoming);
        self.totals = totals;
        self.next = Some(row + 1);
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
                    .try_divided_by_in(FixedWide::<1>::from_wide(divisor)).unwrap()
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
        let divisor = FixedWide::<1>::of(1.0);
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
    let zero = FixedWide::<0>::default();
    sum.try_step_in(0, |i, budget| tests::ratio(rows[i], 3.0, budget)).unwrap();
    assert_eq!(sum.try_divided_by_in(&zero), Ok(Some(f64::NEG_INFINITY)));
    sum.try_step_in(1, |i, budget| tests::ratio(rows[i], 3.0, budget)).unwrap();
    assert!(sum.try_divided_by_in(&zero).unwrap().unwrap().is_nan());
}

#[cfg(test)]
#[test]
fn quotient_window_refuses_unadmitted_growth_and_can_retry() {
    let bytes = WindowData::storage_bytes(4);
    assert!(bytes > 0);
    let (budget, account) = crate::partials::spill_account::allowance(bytes - 1);
    let mut window = SlidingQuotientSum::<false, _>::new(16, &budget);
    assert_eq!(window.try_step_in(3, |_, _| Ok(None)), Err(SpillExhausted));
    assert_eq!(budget.report().live_bytes, 0);
    account.set_cap(bytes + 1024);
    window.try_step_in(3, |_, _| Ok(None)).unwrap();
    assert_eq!(budget.report().live_bytes, window.data.resident_bytes());
    drop(window);
    assert_eq!(budget.report().live_bytes, 0);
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
                sum.try_divided_by_in(FixedWide::<1>::of(divisor)).unwrap().unwrap().is_nan()
            );
        }
        assert_eq!(
            sum.try_divided_by_in(FixedWide::<1>::of(-2.0)),
            Ok(Some(-special))
        );
        assert_eq!(
            sum.try_divided_by_in(FixedWide::<0>::default()),
            Ok(Some(special))
        );
    }

    let mut finite = SlidingQuotientSum::<false, _>::new(1, &budget);
    finite.try_step_in(0, |_, budget| {
        let mut term = QuotientSum::default();
        term.try_add_weighted_ratio_in(Wide::of(1.0), Wide::of(3.0), Wide::of(1.0), budget)?;
        Ok(Some(term))
    }).unwrap();
    assert!(finite.try_divided_by_in(FixedWide::<1>::of(f64::NAN)).unwrap().unwrap().is_nan());
    assert_eq!(
        finite.try_divided_by_in(FixedWide::<1>::of(f64::INFINITY)).unwrap().unwrap().to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        finite.try_divided_by_in(FixedWide::<1>::of(f64::NEG_INFINITY)).unwrap().unwrap().to_bits(),
        (-0.0_f64).to_bits()
    );
}

#[test]
fn quotient_push_and_total_keep_continuous_non_zero_credit() {
    use std::sync::{Arc, Mutex};
    use crate::{SpillAccount, SpillAccountHandle, Wide};

    struct RecordingAccount {
        cap: Mutex<u128>,
        live: Mutex<u128>,
        min_live_during_op: Mutex<Option<u128>>,
    }

    impl SpillAccount for RecordingAccount {
        fn try_acquire(&self, bytes: u128) -> Result<(), SpillExhausted> {
            let cap = *self.cap.lock().unwrap();
            let mut live = self.live.lock().unwrap();
            let next = live.checked_add(bytes).filter(|&v| v <= cap).ok_or(SpillExhausted)?;
            *live = next;
            let mut min = self.min_live_during_op.lock().unwrap();
            *min = Some(min.map_or(next, |m| m.min(next)));
            Ok(())
        }

        fn release(&self, bytes: u128) {
            let mut live = self.live.lock().unwrap();
            *live -= bytes;
            let mut min = self.min_live_during_op.lock().unwrap();
            *min = Some(min.map_or(*live, |m| m.min(*live)));
        }
    }

    struct Forward(Arc<RecordingAccount>);
    impl SpillAccount for Forward {
        fn try_acquire(&self, bytes: u128) -> Result<(), SpillExhausted> {
            self.0.try_acquire(bytes)
        }
        fn release(&self, bytes: u128) {
            self.0.release(bytes);
        }
    }

    let recorder = Arc::new(RecordingAccount {
        cap: Mutex::new(1 << 20),
        live: Mutex::new(0),
        min_live_during_op: Mutex::new(None),
    });
    let handle = SpillAccountHandle::try_new(Forward(Arc::clone(&recorder))).unwrap();
    let budget = SpillBudget::with_account_handle(handle);

    // 1. QuotientSum::try_total_in must never drop live credit to 0 while LimbRational lives.
    let mut multi = QuotientSum::default();
    multi.try_add_weighted_ratio_in(Wide::of(1.0), Wide::of(3.0), Wide::of(1.0), &budget).unwrap();
    multi.try_add_weighted_ratio_in(Wide::of(1.0), Wide::of(7.0), Wide::of(1.0), &budget).unwrap();
    *recorder.min_live_during_op.lock().unwrap() = None;
    let rounded = multi.try_total_in(&budget).unwrap();
    assert!((rounded - (10.0 / 21.0)).abs() < 1e-15);
    assert_eq!(*recorder.live.lock().unwrap(), 0);

    // 2. SlidingQuotientSum::try_step_in keeps live credit continuously >= prior resident bytes.
    let mut window = SlidingQuotientSum::<false, _>::new(2, &budget);
    for (row, den) in [(0usize, 3.0), (1, 5.0), (2, 7.0)] {
        let before = window.resident_bytes();
        *recorder.min_live_during_op.lock().unwrap() = None;
        window
            .try_step_in(row, |_, b| {
                let mut term = QuotientSum::default();
                term.try_add_weighted_ratio_in(Wide::of(1.0), Wide::of(den), Wide::of(1.0), b)?;
                Ok(Some(term))
            })
            .unwrap();
        let min_seen = recorder.min_live_during_op.lock().unwrap().unwrap();
        assert!(
            min_seen >= before,
            "row {row}: live credit dipped below prior resident {before} (min_seen={min_seen})"
        );
        assert_eq!(*recorder.live.lock().unwrap(), window.resident_bytes());
    }

    // 3. Mid-step refusal rolls back cleanly to exact prior resident bytes.
    let before = window.resident_bytes();
    *recorder.cap.lock().unwrap() = before + 16;
    let err = window.try_step_in(3, |_, b| {
        let mut term = QuotientSum::default();
        term.try_add_weighted_ratio_in(Wide::of(1.0), Wide::of(11.0), Wide::of(1.0), b)?;
        Ok(Some(term))
    });
    assert_eq!(err, Err(SpillExhausted));
    assert_eq!(window.resident_bytes(), before);
    assert_eq!(*recorder.live.lock().unwrap(), before);

    drop(window);
    assert_eq!(*recorder.live.lock().unwrap(), 0);
}
